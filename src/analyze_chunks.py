from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from openai import OpenAI


_SYSTEM_PROMPT = """당신은 대학 강의 내용을 분석하는 AI 어시스턴트입니다.
주어진 강의 텍스트 구간을 분석하여 반드시 아래 JSON 형식으로만 응답하세요.

{
  "title": "이 구간의 핵심 주제 (10단어 이내)",
  "summary": "이 구간의 핵심 내용 (2~3문장)",
  "tags": ["태그1", "태그2", "태그3"],
  "key_concepts": ["개념1", "개념2"],
  "importance_score": 0.85,
  "is_key_moment": true
}

importance_score: 0.0~1.0 (강의 전체에서 얼마나 중요한 내용인지)
is_key_moment: importance_score >= 0.7이면 true, 그 미만이면 false"""


def _analyze_single(client: OpenAI, chunk: dict, model: str) -> dict:
    start = chunk["start"]
    end = chunk["end"]
    text = chunk["text"]
    prompt = (
        f"강의 구간 [{start:.1f}s ~ {end:.1f}s ({end - start:.0f}초)]:\n\n{text}\n\n"
        "위 강의 내용을 분석하세요."
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.3,
    )
    return json.loads(response.choices[0].message.content)


def _fallback(chunk: dict) -> dict:
    return {
        "title": f"구간 {chunk['chunk_id']}",
        "summary": chunk["text"][:300],
        "tags": [],
        "key_concepts": [],
        "importance_score": 0.5,
        "is_key_moment": False,
    }


def analyze_chunks(
    input_path: str | Path,
    output_path: str | Path,
    model: str = "gpt-4o-mini",
    delay: float = 0.5,
    resume: bool = True,
) -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path)

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY environment variable is not set")

    client = OpenAI(api_key=api_key)

    with input_path.open(encoding="utf-8") as f:
        data = json.load(f)

    chunks = data.get("chunks", [])
    if not chunks:
        raise ValueError(f"No chunks found in {input_path}")

    # Resume: load already-completed chunk_ids
    done_ids: set[int] = set()
    existing_results: list[dict] = []
    if resume and output_path.exists():
        with output_path.open(encoding="utf-8") as f:
            existing = json.load(f)
        existing_results = existing.get("analysis", [])
        done_ids = {r["chunk_id"] for r in existing_results}
        if done_ids:
            print(f"Resuming: {len(done_ids)} chunks already done, skipping them")

    results: list[dict] = list(existing_results)

    for i, chunk in enumerate(chunks):
        chunk_id = chunk["chunk_id"]
        if chunk_id in done_ids:
            continue

        print(f"  [{i+1}/{len(chunks)}] chunk {chunk_id} [{chunk['start']:.1f}s ~ {chunk['end']:.1f}s]")
        try:
            analysis = _analyze_single(client, chunk, model)
        except Exception as exc:
            print(f"    Warning: API call failed ({exc}), using fallback")
            analysis = _fallback(chunk)

        results.append({
            "chunk_id": chunk_id,
            "start": chunk["start"],
            "end": chunk["end"],
            "text": chunk["text"],
            **analysis,
        })

        # Save after each chunk so we can resume on failure
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump({"model": model, "analysis": sorted(results, key=lambda r: r["chunk_id"])}, f, ensure_ascii=False, indent=2)

        if i < len(chunks) - 1:
            time.sleep(delay)

    results.sort(key=lambda r: r["chunk_id"])
    print(f"Analysis complete: {len(results)} chunks")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze lecture chunks with OpenAI and produce analysis.json."
    )
    parser.add_argument("--input", default="data/output/chunks.json")
    parser.add_argument("--output", default="data/output/analysis.json")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds between API calls")
    parser.add_argument("--no-resume", action="store_true", help="Re-analyze all chunks even if output exists")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    output = analyze_chunks(
        args.input,
        args.output,
        model=args.model,
        delay=args.delay,
        resume=not args.no_resume,
    )
    print(f"Analysis saved: {output}")
