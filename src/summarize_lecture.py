from __future__ import annotations

import argparse
import json
import os
import re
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


PINPOINT_IMPORTANT_PATTERNS = [
    r"\uC911\uC694",
    r"\uD575\uC2EC",
    r"\uACB0\uB860",
    r"\uC694\uC57D",
    r"\uC815\uB9AC",
    r"\uBC18\uB4DC\uC2DC",
    r"\uAE30\uC5B5",
    r"\uC2DC\uD5D8",
    r"\uCD9C\uC81C",
    r"takeaway",
]

PINPOINT_FILLER_PATTERNS = [
    r"\uC548\uB155\uD558\uC138\uC694",
    r"\uB4E4\uB9AC\uC2DC\uB098\uC694",
    r"\uC7A0\uC2DC\uB9CC\uC694",
    r"\uC5EC\uBCF4\uC138\uC694",
]


def _pattern_hits(text: str, patterns: list[str]) -> int:
    return sum(1 for pattern in patterns if re.search(pattern, text, flags=re.IGNORECASE))


def _choose_best_segment(chunk: dict, moment: dict, lecture_context: dict) -> dict:
    segments = chunk.get("segments") or []
    if not segments:
        return {
            "start": chunk.get("start", 0),
            "end": chunk.get("end", chunk.get("start", 0)),
            "anchor_text": "",
            "segment_index": None,
            "confidence": 0.0,
            "method": "chunk_fallback",
        }

    keywords = [
        str(value).strip().lower()
        for value in lecture_context.get("core_keywords", [])
        if str(value).strip()
    ]
    moment_text = " ".join(str(moment.get(key, "")) for key in ("title", "reason")).lower()
    moment_tokens = re.findall(r"[\w\uAC00-\uD7A3]{2,}", moment_text)

    scored: list[tuple[float, int, dict]] = []
    total = max(1, len(segments))
    for index, segment in enumerate(segments):
        text = str(segment.get("text", "")).strip()
        text_lower = text.lower()
        length_score = min(1.0, len(text) / 120)
        important_hits = _pattern_hits(text, PINPOINT_IMPORTANT_PATTERNS)
        filler_hits = _pattern_hits(text, PINPOINT_FILLER_PATTERNS)
        keyword_hits = sum(1 for keyword in keywords if keyword in text_lower)
        moment_hits = sum(1 for token in moment_tokens if token in text_lower)
        early_intro_penalty = 0.12 if index == 0 and total > 1 else 0.0
        position_bonus = max(0.0, 0.08 * (1 - abs((index / total) - 0.35)))

        score = (
            important_hits * 0.45
            + keyword_hits * 0.16
            + min(3, moment_hits) * 0.08
            + length_score * 0.18
            + position_bonus
            - filler_hits * 0.35
            - early_intro_penalty
        )
        scored.append((score, index, segment))

    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_index, best_segment = scored[0]
    best_text = str(best_segment.get("text", "")).strip()
    return {
        "start": best_segment.get("start", chunk.get("start", 0)),
        "end": best_segment.get("end", chunk.get("end", chunk.get("start", 0))),
        "anchor_text": best_text,
        "segment_index": best_index,
        "confidence": round(max(0.2, min(0.95, best_score / 1.4)), 2),
        "method": "heuristic_segment_pinpoint",
    }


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
            pinpoint = _choose_best_segment(orig, moment, lecture_context)
            enriched.append({
                **moment,
                "start": pinpoint["start"],
                "end": pinpoint["end"],
                "chunk_start": orig["start"],
                "chunk_end": orig["end"],
                "anchor_text": pinpoint["anchor_text"],
                "pinpoint": pinpoint,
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
