from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from yt_dlp import YoutubeDL

from ffmpeg_utils import find_ffmpeg_dir


def _node_runtime_arg() -> str:
    node_path = shutil.which("node")
    if node_path:
        return f"node:{node_path}"
    return "node"


def download_video(url: str, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    template = str(output_path.with_suffix(".%(ext)s"))
    node_runtime = _node_runtime_arg()
    options = {
        "outtmpl": template,
        "format": "bv*+ba/b",
        "merge_output_format": output_path.suffix.lstrip(".") or "mp4",
        "noplaylist": True,
        "quiet": False,
        "socket_timeout": 30,
        "retries": 10,
        "fragment_retries": 10,
        "extractor_args": {"youtube": {"js_runtimes": [node_runtime]}},
        "compat_opts": set(),
    }
    if node_runtime != "node":
        options["remote_components"] = ["ejs:github"]
    ffmpeg_dir = find_ffmpeg_dir()
    if ffmpeg_dir:
        options["ffmpeg_location"] = ffmpeg_dir

    with YoutubeDL(options) as downloader:
        downloader.extract_info(url, download=True)

    if output_path.exists():
        return output_path

    candidates = sorted(output_path.parent.glob(f"{output_path.stem}.*"))
    if not candidates:
        raise FileNotFoundError(
            f"Video download completed but no output file was found for: {output_path.stem}"
        )

    return candidates[0]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download a lecture video from a URL to a local file."
    )
    parser.add_argument(
        "--url",
        required=True,
        help="Lecture video URL such as a YouTube link.",
    )
    parser.add_argument(
        "--output",
        default="data/input/lecture.mp4",
        help="Path to the downloaded video file.",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    output = download_video(args.url, args.output)
    print(f"Video downloaded: {output}")
