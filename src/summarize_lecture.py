from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from openai import OpenAI


_SYSTEM_PROMPT = """당신은 대학 강의 전체를 종합하여 요약하는 AI입니다.
강의 구간별 분석 결과를 바탕으로 전체 강의를 요약하세요.
반드시 아래 JSON 형식으로만 응답하세요.

{
  "lecture_title": "강의 전체 제목 (15단어 이내)",
  "overall_summary": "강의 전체 요약 (5~7문장, 핵심 흐름 포함)",
  "key_concepts": ["핵심 개념1", "핵심 개념2", "..."],
  "topics": ["주제1", "주제2", "주제3"],
  "key_moments": [
    {
      "chunk_id": 1,
      "title": "핵심 구간 제목",
      "reason": "이 구간이 중요한 이유 (1문장)"
    }
  ]
}

key_moments는 importance_score가 높은 상위 구간들 중 실제로 중요하다고 판단되는 것만 포함하세요."""


def summarize_lecture(
    input_path: str | Path,
    output_path: str | Path,
    model: str = "gpt-4o-mini",
) -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path)

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY environment variable is not set")

    client = OpenAI(api_key=api_key)

    with input_path.open(encoding="utf-8") as f:
        data = json.load(f)

    analysis = data.get("analysis", [])
    if not analysis:
        raise ValueError(f"No analysis data found in {input_path}")
    lecture_context = data.get("lecture_context") or {}

    # Build compact chunk summaries for the prompt
    chunk_lines = []
    for item in analysis:
        start = item["start"]
        end = item["end"]
        title = item.get("title", f"구간 {item['chunk_id']}")
        summary = item.get("summary", "")
        score = item.get("importance_score", 0)
        chunk_lines.append(
            f"[chunk {item['chunk_id']} | {start:.1f}s~{end:.1f}s | 중요도 {score:.2f}] {title}: {summary}"
        )

    prompt = "다음은 강의 구간별 분석 결과입니다:\n\n"
    if lecture_context:
        prompt += "Global lecture context:\n"
        prompt += json.dumps(lecture_context, ensure_ascii=False, indent=2)
        prompt += "\n\n"
    prompt += "\n".join(chunk_lines)
    prompt += "\n\n위 내용을 바탕으로 전체 강의를 종합 요약하세요."

    print(f"Summarizing {len(analysis)} chunks with {model}...")
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.3,
    )

    summary = json.loads(response.choices[0].message.content)

    # Enrich key_moments with timestamps from analysis
    analysis_map = {item["chunk_id"]: item for item in analysis}
    enriched: list[dict] = []
    for moment in summary.get("key_moments", []):
        cid = moment.get("chunk_id")
        orig = analysis_map.get(cid)
        if orig:
            enriched.append({
                **moment,
                "start": orig["start"],
                "end": orig["end"],
                "tags": orig.get("tags", []),
                "importance_score": orig.get("importance_score", 0),
            })
    summary["key_moments"] = enriched

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Summary complete: {len(enriched)} key moments identified")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize the full lecture from analysis.json."
    )
    parser.add_argument("--input", default="data/output/analysis.json")
    parser.add_argument("--output", default="data/output/lecture_summary.json")
    parser.add_argument("--model", default="gpt-4o-mini")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    output = summarize_lecture(args.input, args.output, model=args.model)
    print(f"Summary saved: {output}")
