from __future__ import annotations

import argparse
import json
from pathlib import Path


def _fmt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def export_markdown(
    summary_path: str | Path,
    analysis_path: str | Path,
    output_path: str | Path,
) -> Path:
    summary_path = Path(summary_path)
    analysis_path = Path(analysis_path)
    output_path = Path(output_path)

    with summary_path.open(encoding="utf-8") as f:
        summary = json.load(f)

    with analysis_path.open(encoding="utf-8") as f:
        analysis_data = json.load(f)

    analysis = analysis_data.get("analysis", [])
    lines: list[str] = []

    # Title
    title = summary.get("lecture_title", "강의 요약 보고서")
    lines += [f"# {title}", ""]

    # Overall summary
    lines += ["## 전체 요약", ""]
    lines += [summary.get("overall_summary", ""), ""]

    # Key concepts
    key_concepts = summary.get("key_concepts", [])
    if key_concepts:
        lines += ["## 핵심 개념", ""]
        lines += [f"- {c}" for c in key_concepts]
        lines += [""]

    # Topics
    topics = summary.get("topics", [])
    if topics:
        lines += ["## 강의 주제", ""]
        lines += [f"- {t}" for t in topics]
        lines += [""]

    # Key moments table
    key_moments = summary.get("key_moments", [])
    if key_moments:
        lines += ["## 핵심 구간", ""]
        lines += ["| 시간 | 제목 | 중요도 | 설명 |"]
        lines += ["|------|------|--------|------|"]
        for m in key_moments:
            t = _fmt_time(m.get("start", 0))
            title_m = m.get("title", "")
            score = m.get("importance_score", 0)
            reason = m.get("reason", "")
            lines += [f"| `{t}` | {title_m} | {score:.2f} | {reason} |"]
        lines += [""]

    # Timeline
    lines += ["## 시간대별 요약", ""]
    for item in analysis:
        start_s = _fmt_time(item["start"])
        end_s = _fmt_time(item["end"])
        chunk_title = item.get("title", f"구간 {item['chunk_id']}")
        chunk_summary = item.get("summary", "")
        tags = item.get("tags", [])
        key_concepts_c = item.get("key_concepts", [])
        score = item.get("importance_score", 0)
        is_key = item.get("is_key_moment", False)

        star = " ⭐" if is_key else ""
        lines += [f"### `{start_s}` ~ `{end_s}`  {chunk_title}{star}", ""]

        meta_parts = [f"**중요도:** {score:.2f}"]
        if tags:
            meta_parts.append("**태그:** " + " ".join(f"`{t}`" for t in tags))
        lines += ["  ".join(meta_parts), ""]

        if key_concepts_c:
            lines += ["**핵심 개념:** " + ", ".join(key_concepts_c), ""]

        lines += [chunk_summary, ""]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Markdown report generated: {output_path}")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export lecture summary and analysis to a Markdown report."
    )
    parser.add_argument("--summary", default="data/output/lecture_summary.json")
    parser.add_argument("--analysis", default="data/output/analysis.json")
    parser.add_argument("--output", default="data/output/lecture_report.md")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    output = export_markdown(args.summary, args.analysis, args.output)
    print(f"Report saved: {output}")
