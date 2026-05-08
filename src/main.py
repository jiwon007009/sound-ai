from __future__ import annotations

import argparse
from pathlib import Path

from download_video import download_video
from extract_audio import extract_audio
from transcribe import save_result, transcribe


def run_pipeline(
    video_path: str | Path | None,
    audio_path: str | Path,
    output_path: str | Path,
    model_name: str = "base",
    language: str | None = None,
    batch_size: int = 16,
    input_url: str | None = None,
    download_path: str | Path = "data/input/lecture.mp4",
    accuracy: str = "balanced",
    initial_prompt: str | None = None,
    hotwords: str | None = None,
    enhance_audio: bool = True,
) -> Path:
    if input_url:
        video_path = download_video(input_url, download_path)

    if video_path is None:
        raise ValueError("Either video_path or input_url must be provided.")

    extract_audio(video_path, audio_path, enhance=enhance_audio)
    result = transcribe(
        audio_path=audio_path,
        model_name=model_name,
        language=language,
        batch_size=batch_size,
        accuracy=accuracy,
        initial_prompt=initial_prompt,
        hotwords=hotwords,
    )
    return save_result(result, output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the first lecture-ai MVP pipeline: video -> audio -> transcript JSON."
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Path to the local lecture video file.",
    )
    parser.add_argument(
        "--input-url",
        default=None,
        help="Lecture video URL to download before transcription.",
    )
    parser.add_argument(
        "--download-output",
        default="data/input/lecture.mp4",
        help="Path to save the downloaded video when --input-url is used.",
    )
    parser.add_argument(
        "--audio-output",
        default="data/audio/lecture.wav",
        help="Path to the extracted WAV audio.",
    )
    parser.add_argument(
        "--json-output",
        default="data/output/transcript.json",
        help="Path to the transcript JSON file.",
    )
    parser.add_argument(
        "--model",
        default="base",
        help="WhisperX model name.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional language code such as ko or en.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Transcription batch size.",
    )
    parser.add_argument(
        "--accuracy",
        choices=["accurate", "balanced", "fast"],
        default="balanced",
        help="Accuracy/speed preset for decoding and VAD.",
    )
    parser.add_argument(
        "--initial-prompt",
        default=None,
        help="Optional prompt to guide the first transcription window.",
    )
    parser.add_argument(
        "--hotwords",
        default=None,
        help="Comma-separated terms that should be recognized more reliably.",
    )
    parser.add_argument(
        "--no-enhance-audio",
        action="store_true",
        help="Disable light ASR-oriented filtering and loudness normalization.",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    video_input = args.input
    if video_input is None and args.input_url is None:
        video_input = "data/input/lecture.mp4"

    output = run_pipeline(
        video_path=video_input,
        audio_path=args.audio_output,
        output_path=args.json_output,
        model_name=args.model,
        language=args.language,
        batch_size=args.batch_size,
        input_url=args.input_url,
        download_path=args.download_output,
        accuracy=args.accuracy,
        initial_prompt=args.initial_prompt,
        hotwords=args.hotwords,
        enhance_audio=not args.no_enhance_audio,
    )
    print(f"Pipeline completed: {output}")
