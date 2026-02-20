"""
Generate test audio samples from a finetuned NeuTTS checkpoint.

Usage:
  cd /root/neutts
  python examples/generate_test.py \
      --checkpoint /root/neutts/checkpoints/neutts-ljspeech-ru/checkpoint-1500 \
      --ref_audio /root/datasets/11lab/elevenlab-key-burner-bot/2025-11-29/20251129_075003_Kari_sk_63065.mp3 \
      --ref_text "Рисуем неподелённые электронные пары вот так." \
      --output_dir /root/neutts/examples/generated_1500

  # or with defaults (uses built-in test phrases):
  python examples/generate_test.py \
      --checkpoint /root/neutts/checkpoints/neutts-ljspeech-ru/checkpoint-1500
"""

import os
import argparse

import torch
import soundfile as sf
from neutts import NeuTTS


TEST_PHRASES = [
    "Привет, это тестовая генерация голоса с помощью нейронной сети.",
    "Сегодня прекрасная погода, и я хочу прогуляться по парку.",
    "Искусственный интеллект меняет наш мир быстрее, чем мы думали.",
    "Добрый день, меня зовут Кари, и я рада вас приветствовать.",
    "Технологии синтеза речи достигли невероятного уровня качества.",
    "В этом примере мы проверяем, как модель справляется с длинными предложениями и сложными конструкциями русского языка.",
    "Один, два, три, четыре, пять — вышел зайчик погулять.",
    "Московский государственный университет имени Ломоносова.",
]


def main():
    parser = argparse.ArgumentParser(description="Generate test audio from finetuned NeuTTS")
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to finetuned checkpoint directory",
    )
    parser.add_argument(
        "--ref_audio", type=str, default=None,
        help="Path to reference audio file (mp3/wav). If not given, uses first dataset sample.",
    )
    parser.add_argument(
        "--ref_text", type=str, default=None,
        help="Transcription of reference audio (plain text, no stress marks).",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory for generated .wav files. Defaults to <checkpoint>/generated/",
    )
    parser.add_argument(
        "--phrases", type=str, nargs="*", default=None,
        help="Custom phrases to generate. If not given, uses built-in test set.",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device for backbone model")
    parser.add_argument("--codec_device", type=str, default="cpu", help="Device for codec")
    parser.add_argument("--language", type=str, default="ru", help="eSpeak language code")
    args = parser.parse_args()

    if not args.ref_audio:
        args.ref_audio = "/root/datasets/11lab/elevenlab-key-burner-bot/2025-11-29/20251129_075003_Kari_sk_63065.mp3"
        args.ref_text = "Рисуем неподелённые электронные пары вот так, и не забываем изобразить у этого углерода метильную группу, расположенную под плоскостью пространства."

    if not args.ref_text:
        print("ERROR: --ref_text is required when using custom --ref_audio")
        return

    output_dir = args.output_dir or os.path.join(args.checkpoint, "generated")
    os.makedirs(output_dir, exist_ok=True)

    phrases = args.phrases or TEST_PHRASES

    print(f"Checkpoint : {args.checkpoint}")
    print(f"Reference  : {args.ref_audio}")
    print(f"Output dir : {output_dir}")
    print(f"Phrases    : {len(phrases)}")
    print()

    tts = NeuTTS(
        backbone_repo=args.checkpoint,
        backbone_device=args.device,
        codec_repo="neuphonic/neucodec",
        codec_device=args.codec_device,
        language=args.language,
    )

    ref_pt = args.ref_audio.rsplit(".", 1)[0] + ".pt"
    if os.path.exists(ref_pt):
        print(f"Loading cached reference codes: {ref_pt}")
        ref_codes = torch.load(ref_pt, weights_only=True)
    else:
        print("Encoding reference audio...")
        ref_codes = tts.encode_reference(args.ref_audio)
        torch.save(ref_codes, ref_pt)
        print(f"Saved reference codes to {ref_pt}")

    for i, phrase in enumerate(phrases):
        print(f"\n[{i+1}/{len(phrases)}] {phrase[:80]}...")
        try:
            wav = tts.infer(phrase, ref_codes, args.ref_text)
            out_path = os.path.join(output_dir, f"gen_{i:03d}.wav")
            sf.write(out_path, wav, 24000)
            print(f"  -> {out_path}  ({len(wav)/24000:.1f}s)")
        except Exception as e:
            print(f"  ERROR: {e}")

    print(f"\nDone! {len(phrases)} files in {output_dir}")


if __name__ == "__main__":
    main()
