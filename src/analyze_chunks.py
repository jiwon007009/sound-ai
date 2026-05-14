from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI


CONTEXT_SYSTEM_PROMPT = """You analyze a full Korean lecture transcript.
Return only JSON in this shape:
{
  "lecture_title": "short title",
  "overall_summary": "5-7 sentence summary of the lecture flow",
  "core_topic": "the single most central topic",
  "learning_goals": ["goal1", "goal2", "goal3"],
  "core_keywords": ["keyword1", "keyword2", "keyword3", "keyword4", "keyword5"],
  "low_value_patterns": ["examples of greetings, filler, unrelated talk to discount"]
}

Focus on what should be considered important when scoring individual chunks later."""


CHUNK_SYSTEM_PROMPT = """You score one lecture chunk using the provided global lecture context.
Return only JSON in this exact shape:
{
  "title": "chunk title within 10 words",
  "summary": "2-3 sentence summary",
  "tags": ["tag1", "tag2", "tag3"],
  "key_concepts": ["concept1", "concept2"],
  "concept_definition_score": 0.0,
  "core_relevance_score": 0.0,
  "procedural_importance_score": 0.0,
  "exam_or_actionability_score": 0.0,
  "example_or_filler_score": 0.0,
  "reason": "one sentence explaining the scores"
}

Scoring guide:
- concept_definition_score: defines a new concept, term, principle, or distinction.
- core_relevance_score: directly supports the global lecture topic and goals.
- procedural_importance_score: explains steps, methods, decision rules, or workflows.
- exam_or_actionability_score: explicitly important, test-worthy, actionable, or a key takeaway.
- example_or_filler_score: simple example, greeting, aside, repeated filler, or low-value talk.
Use 0.0-1.0 numbers. Do not calculate final importance_score."""


IMPORTANT_PATTERNS = [
    r"중요(?:한|하게|합니다|하다|한 건|한 것은)?",
    r"핵심(?:은|입니다|적으로)?",
    r"결론적으로",
    r"요약하자면",
    r"정리하면",
    r"반드시",
    r"기억(?:하세요|해야|해)",
    r"시험(?:에|에서|문제|출제)",
    r"포인트",
    r"takeaway",
]

FILLER_PATTERNS = [
    r"안녕하세요",
    r"들리시나요",
    r"잠시만요",
    r"어\b",
    r"음\b",
    r"뭐\b",
    r"네\b",
    r"잡담",
]

SCORE_WEIGHTS = {
    "concept_definition_score": 0.35,
    "core_relevance_score": 0.40,
    "procedural_importance_score": 0.15,
    "exam_or_actionability_score": 0.20,
    "example_or_filler_score": -0.25,
    "semantic_similarity": 0.15,
}


def _clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, value))


def _as_score(value: object, default: float = 0.0) -> float:
    try:
        return _clamp(float(value))
    except (TypeError, ValueError):
        return default


def _cosine_similarity(left: list[float], right: list[float]) -> float | None:
    if not left or not right or len(left) != len(right):
        return None
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return None
    return _clamp((dot / (left_norm * right_norm) + 1) / 2)


def _match_patterns(text: str, patterns: list[str]) -> list[str]:
    matches: list[str] = []
    for pattern in patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            matches.append(pattern)
    return matches


def _heuristic_features(chunk: dict, context: dict) -> dict:
    text = str(chunk.get("text", ""))
    keywords = [str(k).strip() for k in context.get("core_keywords", []) if str(k).strip()]
    keyword_hits = [keyword for keyword in keywords if keyword.lower() in text.lower()]
    important_hits = _match_patterns(text, IMPORTANT_PATTERNS)
    filler_hits = _match_patterns(text, FILLER_PATTERNS)

    duration = max(0.0, float(chunk.get("end", 0)) - float(chunk.get("start", 0)))
    text_len = len(text.strip())

    bonus = min(0.18, 0.04 * len(important_hits) + 0.03 * len(keyword_hits))
    penalty = min(0.18, 0.04 * len(filler_hits))
    if duration < 20 or text_len < 80:
        penalty += 0.05

    return {
        "keyword_hits": keyword_hits,
        "important_pattern_hits": important_hits,
        "filler_pattern_hits": filler_hits,
        "duration_seconds": round(duration, 1),
        "text_length": text_len,
        "heuristic_bonus": round(_clamp(bonus, 0.0, 0.25), 3),
        "heuristic_penalty": round(_clamp(penalty, 0.0, 0.25), 3),
    }


def _build_context_prompt(chunks: list[dict]) -> str:
    lines = []
    budget = 50000
    used = 0
    for chunk in chunks:
        text = str(chunk.get("text", "")).strip()
        remaining = budget - used
        if remaining <= 0:
            lines.append(f"... {len(chunks) - len(lines)} later chunks omitted for prompt budget ...")
            break
        text = text[: min(1800, remaining)]
        used += len(text)
        lines.append(
            f"[chunk {chunk['chunk_id']} | {chunk['start']:.1f}s~{chunk['end']:.1f}s]\n{text}"
        )
    return "Analyze this full lecture transcript and produce the global scoring context.\n\n" + "\n\n".join(lines)


def _build_chunk_prompt(chunk: dict, context: dict, features: dict) -> str:
    context_payload = {
        "lecture_title": context.get("lecture_title", ""),
        "overall_summary": context.get("overall_summary", ""),
        "core_topic": context.get("core_topic", ""),
        "learning_goals": context.get("learning_goals", []),
        "core_keywords": context.get("core_keywords", []),
        "low_value_patterns": context.get("low_value_patterns", []),
    }
    return (
        "Global lecture context:\n"
        + json.dumps(context_payload, ensure_ascii=False, indent=2)
        + "\n\nBackend precomputed features:\n"
        + json.dumps(features, ensure_ascii=False, indent=2)
        + f"\n\nChunk [{chunk['start']:.1f}s ~ {chunk['end']:.1f}s]:\n"
        + str(chunk.get("text", ""))
        + "\n\nScore this chunk against the global context. Do not calculate final importance_score."
    )


def _create_lecture_context(client: OpenAI, chunks: list[dict], model: str) -> dict:
    print(f"Creating lecture context from {len(chunks)} chunks with {model}...")
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": CONTEXT_SYSTEM_PROMPT},
            {"role": "user", "content": _build_context_prompt(chunks)},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    context = json.loads(response.choices[0].message.content)
    return {
        "lecture_title": str(context.get("lecture_title", "")).strip(),
        "overall_summary": str(context.get("overall_summary", "")).strip(),
        "core_topic": str(context.get("core_topic", "")).strip(),
        "learning_goals": list(context.get("learning_goals", []))[:6],
        "core_keywords": list(context.get("core_keywords", []))[:10],
        "low_value_patterns": list(context.get("low_value_patterns", []))[:8],
    }


def _fallback_context(chunks: list[dict]) -> dict:
    joined = " ".join(str(chunk.get("text", "")) for chunk in chunks)
    words = re.findall(r"[가-힣A-Za-z0-9]{2,}", joined)
    counts: dict[str, int] = {}
    for word in words:
        counts[word] = counts.get(word, 0) + 1
    keywords = [word for word, _ in sorted(counts.items(), key=lambda item: item[1], reverse=True)[:8]]
    return {
        "lecture_title": "강의 분석",
        "overall_summary": joined[:1200],
        "core_topic": keywords[0] if keywords else "강의 핵심 주제",
        "learning_goals": [],
        "core_keywords": keywords,
        "low_value_patterns": ["인사", "잡담", "반복 설명"],
    }


def _embedding_similarities(client: OpenAI, chunks: list[dict], context: dict, model: str) -> dict[int, float | None]:
    basis = " ".join(
        [
            str(context.get("core_topic", "")),
            str(context.get("overall_summary", "")),
            " ".join(str(k) for k in context.get("core_keywords", [])),
        ]
    ).strip()
    if not basis:
        return {chunk["chunk_id"]: None for chunk in chunks}

    inputs = [basis] + [str(chunk.get("text", ""))[:8000] for chunk in chunks]
    response = client.embeddings.create(model=model, input=inputs)
    vectors = [item.embedding for item in response.data]
    context_vector = vectors[0]
    return {
        chunk["chunk_id"]: _cosine_similarity(context_vector, vector)
        for chunk, vector in zip(chunks, vectors[1:])
    }


def _analyze_single(client: OpenAI, chunk: dict, context: dict, features: dict, model: str) -> dict:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": CHUNK_SYSTEM_PROMPT},
            {"role": "user", "content": _build_chunk_prompt(chunk, context, features)},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    return json.loads(response.choices[0].message.content)


def _calculate_importance(analysis: dict, features: dict) -> float:
    score = 0.0
    for key, weight in SCORE_WEIGHTS.items():
        if key == "semantic_similarity":
            value = features.get("semantic_similarity")
            if value is None:
                continue
            score += _as_score(value) * weight
        else:
            score += _as_score(analysis.get(key)) * weight

    score += _as_score(features.get("heuristic_bonus"))
    score -= _as_score(features.get("heuristic_penalty"))
    return round(_clamp(score), 3)


def _normalize_analysis(chunk: dict, analysis: dict, features: dict) -> dict:
    normalized = {
        "title": str(analysis.get("title") or f"구간 {chunk['chunk_id']}").strip(),
        "summary": str(analysis.get("summary") or str(chunk.get("text", ""))[:300]).strip(),
        "tags": list(analysis.get("tags", []))[:6] if isinstance(analysis.get("tags", []), list) else [],
        "key_concepts": (
            list(analysis.get("key_concepts", []))[:8]
            if isinstance(analysis.get("key_concepts", []), list)
            else []
        ),
        "concept_definition_score": _as_score(analysis.get("concept_definition_score")),
        "core_relevance_score": _as_score(analysis.get("core_relevance_score")),
        "procedural_importance_score": _as_score(analysis.get("procedural_importance_score")),
        "exam_or_actionability_score": _as_score(analysis.get("exam_or_actionability_score")),
        "example_or_filler_score": _as_score(analysis.get("example_or_filler_score")),
        "reason": str(analysis.get("reason", "")).strip(),
    }
    importance = _calculate_importance(normalized, features)
    normalized["importance_score"] = importance
    normalized["is_key_moment"] = importance >= 0.7
    normalized["scoring"] = {
        "method": "weighted_sum_v2",
        "weights": SCORE_WEIGHTS,
        "features": features,
    }
    return normalized


def _fallback(chunk: dict, context: dict, features: dict) -> dict:
    analysis = {
        "title": f"구간 {chunk['chunk_id']}",
        "summary": str(chunk.get("text", ""))[:300],
        "tags": [],
        "key_concepts": features.get("keyword_hits", [])[:4],
        "concept_definition_score": 0.2 if features.get("keyword_hits") else 0.1,
        "core_relevance_score": features.get("semantic_similarity") or 0.35,
        "procedural_importance_score": 0.1,
        "exam_or_actionability_score": 0.2 if features.get("important_pattern_hits") else 0.0,
        "example_or_filler_score": 0.55 if features.get("filler_pattern_hits") else 0.25,
        "reason": "Fallback scoring was used because the chunk analysis call failed.",
    }
    if context.get("core_keywords"):
        analysis["tags"] = context["core_keywords"][:3]
    return _normalize_analysis(chunk, analysis, features)


def _load_existing(output_path: Path, resume: bool) -> tuple[dict | None, list[dict], set[int]]:
    if not resume or not output_path.exists():
        return None, [], set()
    with output_path.open(encoding="utf-8") as f:
        existing = json.load(f)
    existing_results = existing.get("analysis", [])
    done_ids = {r["chunk_id"] for r in existing_results}
    if done_ids:
        print(f"Resuming: {len(done_ids)} chunks already done, skipping them")
    return existing.get("lecture_context"), existing_results, done_ids


def _save_analysis(output_path: Path, model: str, embedding_model: str, context: dict, results: list[dict]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "embedding_model": embedding_model,
        "scoring_version": "two_pass_weighted_v2",
        "lecture_context": context,
        "analysis": sorted(results, key=lambda r: r["chunk_id"]),
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def analyze_chunks(
    input_path: str | Path,
    output_path: str | Path,
    model: str = "gpt-4o-mini",
    delay: float = 0.5,
    resume: bool = True,
    embedding_model: str = "text-embedding-3-small",
    use_embeddings: bool = True,
    max_workers: int = 5,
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

    existing_context, existing_results, done_ids = _load_existing(output_path, resume)
    if existing_context:
        context = existing_context
    else:
        try:
            context = _create_lecture_context(client, chunks, model)
        except Exception as exc:
            print(f"Warning: context pass failed ({exc}), using fallback context")
            context = _fallback_context(chunks)

    if use_embeddings:
        try:
            similarities = _embedding_similarities(client, chunks, context, embedding_model)
        except Exception as exc:
            print(f"Warning: embedding similarity failed ({exc}), continuing without embeddings")
            similarities = {chunk["chunk_id"]: None for chunk in chunks}
    else:
        similarities = {chunk["chunk_id"]: None for chunk in chunks}

    results: list[dict] = list(existing_results)

    todo = [c for c in chunks if c["chunk_id"] not in done_ids]
    print(f"Analyzing {len(todo)} chunks with {max_workers} workers...")

    def _process(chunk: dict) -> dict:
        chunk_id = chunk["chunk_id"]
        features = _heuristic_features(chunk, context)
        features["semantic_similarity"] = similarities.get(chunk_id)
        try:
            raw = _analyze_single(client, chunk, context, features, model)
            analysis = _normalize_analysis(chunk, raw, features)
        except Exception as exc:
            print(f"  Warning: chunk {chunk_id} failed ({exc}), using fallback")
            analysis = _fallback(chunk, context, features)
        return {"chunk_id": chunk_id, "start": chunk["start"], "end": chunk["end"], "text": chunk["text"], "segments": chunk.get("segments", []), **analysis}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_process, c): c for c in todo}
        done_count = 0
        for future in as_completed(futures):
            done_count += 1
            result = future.result()
            print(f"  [{done_count}/{len(todo)}] chunk {result['chunk_id']} done (score={result.get('importance_score', 0):.2f})")
            results.append(result)
            _save_analysis(output_path, model, embedding_model, context, results)

    results.sort(key=lambda r: r["chunk_id"])
    _save_analysis(output_path, model, embedding_model, context, results)
    print(f"Analysis complete: {len(results)} chunks")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze lecture chunks with two-pass context and controlled scoring."
    )
    parser.add_argument("--input", default="data/output/chunks.json")
    parser.add_argument("--output", default="data/output/analysis.json")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds between API calls")
    parser.add_argument("--embedding-model", default="text-embedding-3-small")
    parser.add_argument("--no-embeddings", action="store_true", help="Disable embedding similarity features")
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
        embedding_model=args.embedding_model,
        use_embeddings=not args.no_embeddings,
    )
    print(f"Analysis saved: {output}")
