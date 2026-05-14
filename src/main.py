from __future__ import annotations

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

from download_video import download_video
from extract_audio import extract_audio
from transcribe import save_result, transcribe
from correct_transcript import correct_transcript
from chunk_transcript import chunk_transcript
from analyze_chunks import analyze_chunks
from summarize_lecture import summarize_lecture
from export_markdown import export_markdown


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SAFE_CLEANUP_DIRS = (
    DATA_DIR / "input",
    DATA_DIR / "audio",
)


def cleanup_intermediate_files(*paths: str | Path | None) -> list[str]:
    removed = []
    for path in paths:
        if path is None:
            continue
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = ROOT_DIR / candidate
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if not resolved.exists() or not resolved.is_file():
            continue
        if not _is_in_safe_cleanup_dir(resolved):
            continue
        resolved.unlink()
        removed.append(str(resolved.relative_to(ROOT_DIR)))
    return removed


def _is_in_safe_cleanup_dir(path: Path) -> bool:
    safe_dirs = [d.resolve() for d in SAFE_CLEANUP_DIRS]
    return any(path == d or d in path.parents for d in safe_dirs)


def run_transcribe_phase(
    video_path: str | Path | None,
    audio_path: str | Path,
    transcript_path: str | Path,
    model_name: str = "base",
    language: str | None = None,
    batch_size: int = 16,
    input_url: str | None = None,
    download_path: str | Path = "data/input/lecture.mp4",
    accuracy: str = "balanced",
    initial_prompt: str | None = None,
    hotwords: str | None = None,
    enhance_audio: bool = True,
    keep_media: bool = True,
) -> Path:
    if input_url:
        video_path = download_video(input_url, download_path)

    if video_path is None:
        raise ValueError("Either video_path or input_url must be provided.")

    extract_audio(video_path, audio_path, enhance=enhance_audio)
    try:
        result = transcribe(
            audio_path=audio_path,
            model_name=model_name,
            language=language,
            batch_size=batch_size,
            accuracy=accuracy,
            initial_prompt=initial_prompt,
            hotwords=hotwords,
        )
    finally:
        if not keep_media:
            cleanup_intermediate_files(video_path, audio_path)

    if not keep_media:
        result["storage"] = {"policy": "json_only", "deleted": [str(video_path), str(audio_path)]}
    else:
        result["storage"] = {"policy": "keep_media", "deleted": []}

    return save_result(result, transcript_path)


def run_analyze_phase(
    transcript_path: str | Path,
    chunks_path: str | Path,
    analysis_path: str | Path,
    summary_path: str | Path,
    report_path: str | Path,
    openai_model: str = "gpt-4o-mini",
    target_sec: float = 90.0,
    max_sec: float = 150.0,
    min_sec: float = 30.0,
    pause_threshold: float = 2.0,
    resume: bool = True,
) -> Path:
    logger.info("Phase 2: Chunking transcript")
    chunk_transcript(
        transcript_path,
        chunks_path,
        target_sec=target_sec,
        max_sec=max_sec,
        min_sec=min_sec,
        pause_threshold=pause_threshold,
    )

    logger.info("Phase 3: Analyzing chunks with LLM")
    analyze_chunks(chunks_path, analysis_path, model=openai_model, resume=resume)

    logger.info("Phase 4: Summarizing full lecture")
    summarize_lecture(analysis_path, summary_path, model=openai_model)

    logger.info("Phase 5: Exporting Markdown report")
    return export_markdown(summary_path, analysis_path, report_path)


def run_correction_phase(
    transcript_path: str | Path,
    corrected_path: str | Path,
    openai_model: str = "gpt-4o-mini",
) -> Path:
    logger.info("Phase 2: Correcting transcript with LLM")
    return correct_transcript(transcript_path, corrected_path, model=openai_model)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tilon Lecture AI: video → transcript → analysis → report"
    )

    # Phase control
    parser.add_argument(
        "--phase",
        choices=["all", "transcribe", "analyze"],
        default="all",
        help=(
            "all: run full pipeline (default). "
            "transcribe: video→transcript only. "
            "analyze: transcript→report only (needs existing transcript.json)."
        ),
    )

    # Input
    parser.add_argument("--input", default=None, help="Path to local video file.")
    parser.add_argument("--input-url", default=None, help="Video URL to download.")
    parser.add_argument("--download-output", default="data/input/lecture.mp4")

    # Paths
    parser.add_argument("--audio-output", default="data/audio/lecture.wav")
    parser.add_argument("--transcript-output", default="data/output/transcript.json")
    parser.add_argument("--chunks-output", default="data/output/chunks.json")
    parser.add_argument("--analysis-output", default="data/output/analysis.json")
    parser.add_argument("--summary-output", default="data/output/lecture_summary.json")
    parser.add_argument("--report-output", default="data/output/lecture_report.md")

    # WhisperX options
    parser.add_argument("--model", default="large-v3", help="WhisperX model name.")
    parser.add_argument("--language", default=None, help="Language code e.g. ko, en.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--accuracy",
        choices=["accurate", "balanced", "fast"],
        default="balanced",
    )
    parser.add_argument("--initial-prompt", default=None)
    parser.add_argument("--hotwords", default=None)
    parser.add_argument("--no-enhance-audio", action="store_true")
    parser.add_argument("--delete-media", action="store_true")

    # Chunking options
    parser.add_argument("--target-sec", type=float, default=90.0)
    parser.add_argument("--max-sec", type=float, default=150.0)
    parser.add_argument("--min-sec", type=float, default=30.0)
    parser.add_argument("--pause-threshold", type=float, default=2.0)

    # LLM options
    parser.add_argument("--openai-model", default="gpt-4o-mini", help="OpenAI model name.")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-analyze all chunks even if analysis.json already exists.",
    )

    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()

    if args.phase in ("all", "transcribe"):
        video_input = args.input
        if video_input is None and args.input_url is None:
            video_input = "data/input/lecture.mp4"

        print("--- Phase 1: Transcription ---")
        transcript_out = run_transcribe_phase(
            video_path=video_input,
            audio_path=args.audio_output,
            transcript_path=args.transcript_output,
            model_name=args.model,
            language=args.language,
            batch_size=args.batch_size,
            input_url=args.input_url,
            download_path=args.download_output,
            accuracy=args.accuracy,
            initial_prompt=args.initial_prompt,
            hotwords=args.hotwords,
            enhance_audio=not args.no_enhance_audio,
            keep_media=not args.delete_media,
        )
        print(f"Transcript saved: {transcript_out}")

    if args.phase in ("all", "analyze"):
        report_out = run_analyze_phase(
            transcript_path=args.transcript_output,
            chunks_path=args.chunks_output,
            analysis_path=args.analysis_output,
            summary_path=args.summary_output,
            report_path=args.report_output,
            openai_model=args.openai_model,
            target_sec=args.target_sec,
            max_sec=args.max_sec,
            min_sec=args.min_sec,
            pause_threshold=args.pause_threshold,
            resume=not args.no_resume,
        )
        print(f"\nPipeline complete. Report: {report_out}")
