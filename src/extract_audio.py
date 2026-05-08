from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from ffmpeg_utils import find_ffmpeg


def extract_audio(
    video_path: str | Path,
    output_path: str | Path,
    enhance: bool = True,
) -> Path:
    video_path = Path(video_path)
    output_path = Path(output_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        raise FileNotFoundError(
            "ffmpeg executable was not found. Install FFmpeg or set "
            "LECTURE_AI_FFMPEG to the full ffmpeg.exe path."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
    ]
    if enhance:
        command.extend(
            [
                "-af",
                "highpass=f=80,lowpass=f=8000,loudnorm=I=-16:TP=-1.5:LRA=11",
            ]
        )
    command.append(str(output_path))
    subprocess.run(command, check=True)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract mono 16kHz WAV audio from a lecture video."
    )
    parser.add_argument(
        "--input",
        default="data/input/lecture.mp4",
        help="Path to the source video file.",
    )
    parser.add_argument(
        "--output",
        default="data/audio/lecture.wav",
        help="Path to the generated WAV file.",
    )
    parser.add_argument(
        "--no-enhance",
        action="store_true",
        help="Disable light ASR-oriented filtering and loudness normalization.",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    output = extract_audio(args.input, args.output, enhance=not args.no_enhance)
    print(f"Audio extracted: {output}")
