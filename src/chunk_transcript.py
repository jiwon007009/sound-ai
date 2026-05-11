from __future__ import annotations

import argparse
import json
from pathlib import Path


def _flush(bucket: list[dict], chunk_id: int) -> dict:
    text = " ".join(s["text"].strip() for s in bucket)
    words: list[dict] = []
    for s in bucket:
        words.extend(s.get("words", []))
    return {
        "chunk_id": chunk_id,
        "start": bucket[0]["start"],
        "end": bucket[-1]["end"],
        "text": text,
        "segments": bucket,
        "words": words,
    }


def chunk_by_time(
    segments: list[dict],
    target_sec: float = 90.0,
    max_sec: float = 150.0,
    min_sec: float = 30.0,
    pause_threshold: float = 2.0,
) -> list[dict]:
    if not segments:
        return []

    chunks: list[dict] = []
    bucket: list[dict] = []
    bucket_end: float = 0.0

    for seg in segments:
        seg_start: float = seg["start"]
        seg_end: float = seg["end"]

        if not bucket:
            bucket.append(seg)
            bucket_end = seg_end
            continue

        elapsed = bucket_end - bucket[0]["start"]
        pause = seg_start - bucket_end
        projected = seg_end - bucket[0]["start"]

        natural_break = pause >= pause_threshold and elapsed >= min_sec
        hard_break = projected > max_sec and elapsed >= min_sec

        if natural_break or hard_break:
            chunks.append(_flush(bucket, len(chunks) + 1))
            bucket = [seg]
            bucket_end = seg_end
        else:
            bucket.append(seg)
            bucket_end = seg_end

    if bucket:
        chunks.append(_flush(bucket, len(chunks) + 1))

    return chunks


def chunk_transcript(
    input_path: str | Path,
    output_path: str | Path,
    target_sec: float = 90.0,
    max_sec: float = 150.0,
    min_sec: float = 30.0,
    pause_threshold: float = 2.0,
) -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path)

    with input_path.open(encoding="utf-8") as f:
        data = json.load(f)

    segments = data.get("segments", [])
    if not segments:
        raise ValueError(f"No segments found in {input_path}")

    chunks = chunk_by_time(segments, target_sec, max_sec, min_sec, pause_threshold)
    print(f"Created {len(chunks)} chunks from {len(segments)} segments")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "chunk_count": len(chunks),
        "settings": {
            "target_sec": target_sec,
            "max_sec": max_sec,
            "min_sec": min_sec,
            "pause_threshold": pause_threshold,
        },
        "chunks": chunks,
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Split transcript.json into time-based chunks."
    )
    parser.add_argument("--input", default="data/output/transcript.json")
    parser.add_argument("--output", default="data/output/chunks.json")
    parser.add_argument("--target-sec", type=float, default=90.0)
    parser.add_argument("--max-sec", type=float, default=150.0)
    parser.add_argument("--min-sec", type=float, default=30.0)
    parser.add_argument("--pause-threshold", type=float, default=2.0)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    output = chunk_transcript(
        args.input,
        args.output,
        target_sec=args.target_sec,
        max_sec=args.max_sec,
        min_sec=args.min_sec,
        pause_threshold=args.pause_threshold,
    )
    print(f"Chunks saved: {output}")
