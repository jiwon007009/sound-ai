from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI


SYSTEM_PROMPT = """You correct Korean lecture transcripts.
Return only JSON in this exact shape:
{"segments":[{"index":0,"text":"corrected text"}]}

Rules:
- Preserve the speaker's meaning. Do not add new information.
- Fix obvious ASR mistakes, broken words, spacing, punctuation, and technical terms.
- Use nearby context to correct nonsensical words.
- Keep timestamps out of the text.
- If uncertain, keep the original wording.
- Keep the same number of segments and the same indexes.
"""


def _correct_batch(client: OpenAI, segments: list[dict], model: str) -> dict[int, str]:
    payload = [
        {
            "index": segment["index"],
            "start": segment.get("start"),
            "end": segment.get("end"),
            "text": segment.get("text", ""),
        }
        for segment in segments
    ]
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "다음은 강의 전사 segment입니다. 앞뒤 문맥을 보고 명백한 전사 오류만 교정하세요.\n\n"
                    + json.dumps({"segments": payload}, ensure_ascii=False)
                ),
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    data = json.loads(response.choices[0].message.content)
    corrections: dict[int, str] = {}
    for item in data.get("segments", []):
        try:
            index = int(item["index"])
        except (KeyError, TypeError, ValueError):
            continue
        text = str(item.get("text", "")).strip()
        if text:
            corrections[index] = text
    return corrections


def correct_transcript(
    input_path: str | Path,
    output_path: str | Path,
    model: str = "gpt-4o-mini",
    batch_segments: int = 24,
) -> Path:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY environment variable is not set")

    input_path = Path(input_path)
    output_path = Path(output_path)
    with input_path.open(encoding="utf-8") as f:
        data = json.load(f)

    segments = data.get("segments", [])
    if not segments:
        raise ValueError(f"No segments found in {input_path}")

    indexed_segments = [{**segment, "index": i} for i, segment in enumerate(segments)]
    client = OpenAI(api_key=api_key)

    corrected_segments = [dict(segment) for segment in segments]
    batches = [indexed_segments[s : s + batch_segments] for s in range(0, len(indexed_segments), batch_segments)]
    print(f"Correcting {len(segments)} segments in {len(batches)} parallel batches...")
    with ThreadPoolExecutor(max_workers=min(4, len(batches))) as pool:
        futures = {pool.submit(_correct_batch, client, batch, model): batch for batch in batches}
        for future in as_completed(futures):
            corrections = future.result()
            for index, text in corrections.items():
                if 0 <= index < len(corrected_segments):
                    corrected_segments[index]["text"] = text

    result = dict(data)
    result["segments"] = corrected_segments
    result["correction"] = {
        "enabled": True,
        "model": model,
        "source": str(input_path),
        "scope": "segment_text_only",
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Correct transcript text with OpenAI while preserving timestamps.")
    parser.add_argument("--input", default="data/output/transcript.json")
    parser.add_argument("--output", default="data/output/corrected_transcript.json")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--batch-segments", type=int, default=24)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    output = correct_transcript(
        args.input,
        args.output,
        model=args.model,
        batch_segments=args.batch_segments,
    )
    print(f"Corrected transcript saved: {output}")
