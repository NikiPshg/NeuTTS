"""
Fine-tune NeuTTS on a LJSpeech-style dataset (pipe-separated CSV: audio_file|text|speaker).

Two modes:
  1. --encode_only   : pre-encode all audio files to NeuCodec codes (run first)
  2. normal          : train using cached codes + text

Usage:
  # Step 1: encode audio to codes (GPU recommended, can be interrupted & resumed)
  python examples/finetune_ljspeech.py examples/finetune_ljspeech_config.yaml --encode_only

  # Step 2: train
  python examples/finetune_ljspeech.py examples/finetune_ljspeech_config.yaml
"""

import warnings
import csv
import os
import re
import hashlib
from pathlib import Path

import torch
import phonemizer
from fire import Fire
from omegaconf import OmegaConf
from functools import partial
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    default_data_collator,
)
from loguru import logger as LOGGER
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def load_meta_csv(csv_path: str, root_path: str, max_samples: int = 0):
    """Load the LJSpeech-format CSV and return list of (audio_path, text, speaker)."""
    samples = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="|")
        header = next(reader)  # skip header
        for row in reader:
            if len(row) < 2:
                continue
            audio_rel, text = row[0], row[1]
            speaker = row[2] if len(row) > 2 else "default"
            audio_path = os.path.join(root_path, audio_rel)
            if not os.path.isfile(audio_path):
                continue
            samples.append((audio_path, text, speaker))
            if 0 < max_samples <= len(samples):
                break
    LOGGER.info(f"Loaded {len(samples)} samples from {csv_path}")
    return samples


def audio_path_to_cache_path(audio_path: str, cache_dir: str) -> str:
    """Deterministic cache path for encoded codes."""
    h = hashlib.md5(audio_path.encode()).hexdigest()
    return os.path.join(cache_dir, f"{h}.pt")


# ---------------------------------------------------------------------------
# Step 1: pre-encode audio -> NeuCodec codes  (DataLoader + batched GPU)
# ---------------------------------------------------------------------------

class AudioEncodeDataset(Dataset):
    """Map-style dataset for DataLoader: loads & resamples audio in worker processes."""

    def __init__(self, items):
        self.items = items  # [(audio_path, cache_path), ...]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        import torchaudio

        audio_path, cache_path = self.items[idx]
        try:
            wav, sr = torchaudio.load(audio_path)
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
            if sr != 16000:
                wav = torchaudio.functional.resample(wav, sr, 16000)
            wav = wav.squeeze(0)
            return cache_path, wav, torch.tensor(wav.shape[0])
        except Exception:
            return cache_path, torch.zeros(1), torch.tensor(0)


def _collate_audio(batch):
    """Pad variable-length waveforms into a single [B, 1, T] tensor."""
    cache_paths, wavs, lengths = zip(*batch)
    lengths = torch.stack(lengths)
    max_len = lengths.max().item()

    if max_len == 0:
        return list(cache_paths), None, lengths

    padded = torch.zeros(len(wavs), 1, max_len)
    for i, w in enumerate(wavs):
        n = lengths[i].item()
        if n > 0:
            padded[i, 0, :n] = w[:n]

    return list(cache_paths), padded, lengths


def encode_all_audio(samples, cache_dir: str, device: str = "cuda",
                     num_io_workers: int = 16, gpu_batch_size: int = 24):
    """
    Parallel encoding pipeline using torch DataLoader:
      - num_io_workers subprocesses (real multiprocessing, no GIL)
        load + decode + resample audio on CPU
      - pin_memory + non_blocking for async CPU→GPU transfer
      - prefetch_factor=3 keeps workers busy while GPU encodes
      - Batched GPU forward pass through NeuCodec
    """
    from neucodec import NeuCodec

    os.makedirs(cache_dir, exist_ok=True)

    to_encode = []
    skipped = 0
    for audio_path, text, speaker in samples:
        cache_path = audio_path_to_cache_path(audio_path, cache_dir)
        if os.path.isfile(cache_path):
            skipped += 1
        else:
            to_encode.append((audio_path, cache_path))

    LOGGER.info(f"Already cached: {skipped} | To encode: {len(to_encode)}")
    if not to_encode:
        LOGGER.info("Nothing to encode, all cached.")
        return

    codec = NeuCodec.from_pretrained("neuphonic/neucodec")
    codec.eval().to(device)

    encode_ds = AudioEncodeDataset(to_encode)
    loader = DataLoader(
        encode_ds,
        batch_size=gpu_batch_size,
        num_workers=num_io_workers,
        collate_fn=_collate_audio,
        pin_memory=(device != "cpu"),
        prefetch_factor=12,
        persistent_workers=True,
        drop_last=False,
    )

    encoded = 0
    errors = 0
    pbar = tqdm(
        total=len(to_encode),
        desc=f"Encoding (workers={num_io_workers}, batch={gpu_batch_size})",
    )

    for cache_paths, padded_wav, lengths in loader:
        valid_mask = lengths > 0
        n_invalid = (~valid_mask).sum().item()
        errors += n_invalid

        if padded_wav is None or valid_mask.sum() == 0:
            pbar.update(len(cache_paths))
            continue

        padded_wav = padded_wav.to(device, non_blocking=True)

        try:
            with torch.no_grad():
                all_codes = codec.encode_code(audio_or_path=padded_wav)
        except Exception:
            for i in range(len(cache_paths)):
                if not valid_mask[i]:
                    continue
                try:
                    t = padded_wav[i:i+1, :, :lengths[i].item()]
                    with torch.no_grad():
                        c = codec.encode_code(audio_or_path=t).squeeze(0).squeeze(0).cpu()
                    torch.save(c, cache_paths[i])
                    encoded += 1
                except Exception as e:
                    LOGGER.warning(f"Encode error: {cache_paths[i]}: {e}")
                    errors += 1
            pbar.update(len(cache_paths))
            continue

        max_t = padded_wav.shape[2]
        for i, cp in enumerate(cache_paths):
            if not valid_mask[i]:
                continue
            codes_i = all_codes[i].squeeze(0).cpu()
            n_frames = int((lengths[i].item() / max_t) * codes_i.shape[0])
            codes_i = codes_i[:n_frames]
            torch.save(codes_i, cp)
            encoded += 1

        pbar.update(len(cache_paths))

    pbar.close()
    LOGGER.info(f"Encoding done: {encoded} new, {skipped} cached, {errors} errors")


# ---------------------------------------------------------------------------
# Step 2: training dataset
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Remove stress marks (+) and clean up the text for phonemizer."""
    text = text.replace("+", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_sample(sample, tokenizer, max_len, g2p):
    """Convert (codes, text) into model input_ids / labels / attention_mask."""
    speech_gen_start = tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_START|>")
    ignore_index = -100

    vq_codes = sample["codes"]
    text = sample["text"]

    cleaned = clean_text(text)
    phones = g2p.phonemize([cleaned])

    if not phones or not phones[0]:
        return None

    phones = phones[0].split()
    phones = " ".join(phones)

    codes_str = "".join([f"<|speech_{i}|>" for i in vq_codes])

    chat = (
        f"user: Convert the text to speech:"
        f"<|TEXT_PROMPT_START|>{phones}<|TEXT_PROMPT_END|>\n"
        f"assistant:<|SPEECH_GENERATION_START|>{codes_str}<|SPEECH_GENERATION_END|>"
    )
    ids = tokenizer.encode(chat)

    if len(ids) < max_len:
        ids = ids + [tokenizer.pad_token_id] * (max_len - len(ids))
    else:
        ids = ids[:max_len]

    input_ids = torch.tensor(ids, dtype=torch.long)

    labels = torch.full_like(input_ids, ignore_index)
    speech_gen_start_idx = (input_ids == speech_gen_start).nonzero(as_tuple=True)[0]
    if len(speech_gen_start_idx) > 0:
        speech_gen_start_idx = speech_gen_start_idx[0]
        labels[speech_gen_start_idx:] = input_ids[speech_gen_start_idx:]

    attention_mask = (input_ids != tokenizer.pad_token_id).long()

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


class LJSpeechCodeDataset(Dataset):
    """PyTorch dataset that loads pre-encoded codes from cache."""

    def __init__(self, samples, cache_dir, tokenizer, max_len, g2p):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.g2p = g2p

        self.valid_samples = []
        for audio_path, text, speaker in tqdm(samples, desc="Filtering cached samples"):
            cache_path = audio_path_to_cache_path(audio_path, cache_dir)
            if os.path.isfile(cache_path):
                self.valid_samples.append((cache_path, text, speaker))

        LOGGER.info(f"Dataset has {len(self.valid_samples)} valid samples with cached codes")

    def __len__(self):
        return len(self.valid_samples)

    def __getitem__(self, idx):
        cache_path, text, speaker = self.valid_samples[idx]
        codes = torch.load(cache_path, weights_only=True)

        result = preprocess_sample(
            {"codes": codes.tolist(), "text": text},
            tokenizer=self.tokenizer,
            max_len=self.max_len,
            g2p=self.g2p,
        )

        if result is None:
            return self.__getitem__((idx + 1) % len(self))

        return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(config_fpath: str, encode_only: bool = False):
    config = OmegaConf.load(config_fpath)

    LOGGER.info(f"Loading metadata from {config.meta_csv}")
    samples = load_meta_csv(
        config.meta_csv,
        config.root_path,
        max_samples=getattr(config, "max_samples", 0),
    )

    if encode_only:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        n_io = getattr(config, "num_io_workers", 16)
        g_bs = getattr(config, "gpu_batch_size", 24)
        LOGGER.info(f"Encode-only mode | device={device} | IO workers={n_io} | GPU batch={g_bs}")
        encode_all_audio(
            samples, config.codes_cache_dir,
            device=device,
            num_io_workers=n_io,
            gpu_batch_size=g_bs,
        )
        return

    # --- Training mode ---
    checkpoints_dir = os.path.join(config.save_root, config.run_name)
    LOGGER.info(f"Checkpoints: {checkpoints_dir}")

    restore_from = config.restore_from
    LOGGER.info(f"Loading model from {restore_from}")
    tokenizer = AutoTokenizer.from_pretrained(restore_from)
    model = AutoModelForCausalLM.from_pretrained(restore_from, torch_dtype="auto")

    lang = getattr(config, "language", "ru")
    g2p = phonemizer.backend.EspeakBackend(
        language=lang,
        preserve_punctuation=True,
        with_stress=True,
        words_mismatch="ignore",
        language_switch="remove-flags",
    )

    dataset = LJSpeechCodeDataset(
        samples=samples,
        cache_dir=config.codes_cache_dir,
        tokenizer=tokenizer,
        max_len=config.max_seq_len,
        g2p=g2p,
    )

    LOGGER.info(f"Training on {len(dataset)} samples")

    training_args = TrainingArguments(
        output_dir=checkpoints_dir,
        do_train=True,
        learning_rate=config.lr,
        lr_scheduler_type=getattr(config, "lr_scheduler_type", "cosine"),
        max_steps=config.max_steps,
        bf16=True,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=getattr(config, "gradient_accumulation_steps", 1),
        warmup_ratio=config.warmup_ratio,
        save_steps=config.save_steps,
        logging_steps=config.logging_steps,
        save_strategy="steps",
        ignore_data_skip=True,
        dataloader_drop_last=True,
        remove_unused_columns=False,
        torch_compile=True,
        dataloader_num_workers=getattr(config, "dataloader_num_workers", 8),
        seed=getattr(config, "seed", 1337),
    )

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=dataset,
        data_collator=default_data_collator,
    )
    trainer.train()
    trainer.save_model(checkpoints_dir)
    LOGGER.info(f"Model saved to {checkpoints_dir}")


if __name__ == "__main__":
    Fire(main)
