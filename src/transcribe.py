from __future__ import annotations

import argparse
import json
import logging
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any

import torch
import whisperx

logger = logging.getLogger(__name__)

# PyTorch 2.6+ changed torch.load weights_only default to True, which breaks
# WhisperX/speechbrain/pyannote checkpoints.
import functools as _functools
_orig_torch_load = torch.load

@_functools.wraps(_orig_torch_load)
def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _orig_torch_load(*args, **kwargs)

torch.load = _patched_torch_load


ACCURACY_PRESETS = {
    "fast": {
        "beam_size": 3,
        "best_of": 3,
        "patience": 1,
        "condition_on_previous_text": False,
        "vad_onset": 0.5,
        "vad_offset": 0.363,
        "chunk_size": 30,
    },
    "balanced": {
        "beam_size": 5,
        "best_of": 5,
        "patience": 1,
        "condition_on_previous_text": False,
        "vad_onset": 0.45,
        "vad_offset": 0.3,
        "chunk_size": 25,
    },
    "accurate": {
        "beam_size": 8,
        "best_of": 8,
        "patience": 1.2,
        "condition_on_previous_text": True,
        "vad_onset": 0.35,
        "vad_offset": 0.25,
        "chunk_size": 20,
    },
}

# ---------------------------------------------------------------------------
# 모델 캐시
# ---------------------------------------------------------------------------
_model_lock = threading.Lock()
_cached_asr: dict[str, Any] = {}
_cached_align: dict[str, tuple] = {}


def _asr_cache_key(model_name: str, language: str | None, compute_type: str, accuracy: str) -> tuple:
    return (model_name, language or "", compute_type, accuracy)


def _get_asr_model(model_name: str, language: str | None, compute_type: str,
                   device: str, asr_options: dict, vad_options: dict, accuracy: str):
    key = _asr_cache_key(model_name, language, compute_type, accuracy)
    with _model_lock:
        if _cached_asr.get("key") == key:
            logger.debug("ASR model cache hit: %s", key)
            return _cached_asr["model"]
        if "model" in _cached_asr:
            del _cached_asr["model"]
        if device == "cuda":
            torch.cuda.empty_cache()
        logger.info("Loading ASR model: %s (lang=%s, compute=%s)", model_name, language, compute_type)
        model = whisperx.load_model(
            model_name,
            device=device,
            compute_type=compute_type,
            asr_options=asr_options,
            language=language,
            vad_options=vad_options,
        )
        _cached_asr["key"] = key
        _cached_asr["model"] = model
        return model


def _get_align_model(language_code: str, device: str) -> tuple:
    with _model_lock:
        if language_code in _cached_align:
            return _cached_align[language_code]
        align_model, align_metadata = whisperx.load_align_model(
            language_code=language_code,
            device=device,
        )
        _cached_align[language_code] = (align_model, align_metadata)
        return align_model, align_metadata


# ---------------------------------------------------------------------------
# 에러 타입
# ---------------------------------------------------------------------------
class OOMError(RuntimeError):
    pass


class UnsupportedLanguageError(ValueError):
    pass


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


# ---------------------------------------------------------------------------
# 세그먼트 텍스트 후처리
# ---------------------------------------------------------------------------
def _clean_segment_text(text: str) -> str:
    """전사 세그먼트 텍스트를 정규화한다."""
    # NFC 유니코드 정규화
    text = unicodedata.normalize("NFC", text)
    # Zero-width 문자 제거 (ZWSP, ZWNJ, ZWJ, BOM 등)
    text = re.sub(r"[​‌‍﻿]", "", text)
    # 탭·연속 공백 → 단일 공백
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _clean_segments(segments: list[dict]) -> list[dict]:
    for seg in segments:
        if "text" in seg:
            seg["text"] = _clean_segment_text(seg["text"])
        for word in seg.get("words", []):
            if "word" in word:
                word["word"] = _clean_segment_text(word["word"])
    return segments


# ---------------------------------------------------------------------------
# 다국어: 세그먼트별 언어 감지
# ---------------------------------------------------------------------------
def _detect_text_language(text: str) -> str | None:
    """유니코드 문자 구성으로 언어를 추정한다."""
    if not text.strip():
        return None
    alpha = sum(1 for c in text if c.isalpha())
    if not alpha:
        return None

    korean   = sum(1 for c in text if '가' <= c <= '힣' or 'ᄀ' <= c <= 'ᇿ')
    hiragana = sum(1 for c in text if '぀' <= c <= 'ゟ')
    katakana = sum(1 for c in text if '゠' <= c <= 'ヿ')
    cjk      = sum(1 for c in text if '一' <= c <= '鿿')

    if korean / alpha > 0.15:
        return "ko"
    if (hiragana + katakana) / alpha > 0.10:
        return "ja"
    if cjk / alpha > 0.15:
        return "zh"
    return "en"


def _align_multilingual(
    segments: list,
    audio,
    device: str,
    fallback_language: str | None,
) -> tuple[list, list[str]]:
    """
    세그먼트를 언어별로 분류한 뒤 각 언어의 정렬 모델로 따로 정렬하고,
    원래 순서로 재조합해 반환한다.
    """
    # 언어별로 (원본 인덱스, 세그먼트) 묶기
    buckets: dict[str, list[tuple[int, dict]]] = {}
    for idx, seg in enumerate(segments):
        lang = _detect_text_language(seg.get("text", "")) or fallback_language or "en"
        buckets.setdefault(lang, []).append((idx, seg))

    result_segs: list[tuple[int, dict]] = []
    detected_langs: list[str] = []

    for lang, indexed in buckets.items():
        detected_langs.append(lang)
        raw = [s for _, s in indexed]
        indices = [i for i, _ in indexed]

        try:
            align_model, align_metadata = _get_align_model(lang, device)
            aligned = whisperx.align(
                raw, align_model, align_metadata, audio, device,
                return_char_alignments=False,
            )
            for i, seg in zip(indices, aligned.get("segments", raw)):
                result_segs.append((i, seg))
        except Exception as exc:
            if _is_oom(exc):
                with _model_lock:
                    _cached_align.pop(lang, None)
                    if device == "cuda":
                        torch.cuda.empty_cache()
            # 정렬 실패 시 원본 세그먼트 유지
            for i, seg in zip(indices, raw):
                result_segs.append((i, seg))

    result_segs.sort(key=lambda x: x[0])
    return [s for _, s in result_segs], detected_langs


# ---------------------------------------------------------------------------
# 단일 언어 정렬 (기존 경로)
# ---------------------------------------------------------------------------
def _align_single(
    result: dict,
    audio,
    device: str,
    detected_language: str,
) -> dict:
    try:
        align_model, align_metadata = _get_align_model(detected_language, device)
        result = whisperx.align(
            result["segments"], align_model, align_metadata, audio, device,
            return_char_alignments=False,
        )
        result["language"] = detected_language
    except Exception as exc:
        err_msg = str(exc).lower()
        if "no alignment" in err_msg or "not supported" in err_msg or "no model" in err_msg:
            result["language"] = detected_language
            result["align_warning"] = (
                f"언어 '{detected_language}'에 대한 정렬 모델이 없어 "
                "타임스탬프 정확도가 낮을 수 있습니다."
            )
        elif _is_oom(exc):
            with _model_lock:
                _cached_align.pop(detected_language, None)
                if device == "cuda":
                    torch.cuda.empty_cache()
            result["language"] = detected_language
            result["align_warning"] = "GPU 메모리 부족으로 타임스탬프 정렬을 건너뜁니다."
        else:
            raise
    return result


# ---------------------------------------------------------------------------
# 메인 전사 함수
# ---------------------------------------------------------------------------
def transcribe(
    audio_path: str | Path,
    model_name: str = "base",
    language: str | None = None,
    batch_size: int = 16,
    accuracy: str = "balanced",
    initial_prompt: str | None = None,
    hotwords: str | None = None,
) -> dict:
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Input audio not found: {audio_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "int8_float16" if device == "cuda" else "int8"
    preset = ACCURACY_PRESETS.get(accuracy, ACCURACY_PRESETS["balanced"])

    asr_options: dict = {
        "beam_size": preset["beam_size"],
        "best_of": preset["best_of"],
        "patience": preset["patience"],
        "condition_on_previous_text": preset["condition_on_previous_text"],
    }
    if initial_prompt:
        asr_options["initial_prompt"] = initial_prompt
    if hotwords:
        asr_options["hotwords"] = hotwords

    vad_options = {
        "vad_onset": preset["vad_onset"],
        "vad_offset": preset["vad_offset"],
        "chunk_size": preset["chunk_size"],
    }

    try:
        model = _get_asr_model(
            model_name, language, compute_type, device, asr_options, vad_options, accuracy
        )
    except Exception as exc:
        if _is_oom(exc):
            raise OOMError(
                f"GPU 메모리 부족으로 모델을 로드할 수 없습니다 (모델: {model_name}). "
                "더 작은 모델을 선택하거나 배치 크기를 줄여 보세요."
            ) from exc
        raise

    audio = whisperx.load_audio(str(audio_path))

    transcribe_kwargs: dict = {"chunk_size": preset["chunk_size"]}
    if language:
        transcribe_kwargs["language"] = language

    # OOM 시 배치 크기를 절반씩 줄이며 자동 재시도
    current_batch = batch_size
    result = None
    last_exc: Exception | None = None
    while current_batch >= 1:
        try:
            if device == "cuda":
                torch.cuda.empty_cache()
            result = model.transcribe(audio, batch_size=current_batch, **transcribe_kwargs)
            break
        except Exception as exc:
            if not _is_oom(exc):
                raise
            last_exc = exc
            logger.warning("OOM at batch_size=%d, retrying with %d", current_batch, current_batch // 2)
            with _model_lock:
                if device == "cuda":
                    torch.cuda.empty_cache()
            current_batch //= 2

    if result is None:  # noqa: RET505
        # batch_size=1 에서도 OOM — 모델 캐시 비우고 에러 반환
        with _model_lock:
            _cached_asr.pop("key", None)
            _cached_asr.pop("model", None)
            if device == "cuda":
                torch.cuda.empty_cache()
        raise OOMError(
            f"배치 크기를 1까지 줄였지만 GPU 메모리가 부족합니다 (모델: {model_name}). "
            "더 작은 모델을 선택하거나 다른 GPU 프로세스를 종료해 보세요."
        ) from last_exc

    dominant_language = result.get("language") or language
    logger.info("Transcription done: language=%s, segments=%d, batch_size=%d",
                dominant_language, len(result.get("segments", [])), current_batch)

    # 세그먼트 텍스트 정제
    result["segments"] = _clean_segments(result.get("segments", []))

    if language:
        # ── 단일 언어 모드: 기존 동작 ──────────────────────────────────────
        result = _align_single(result, audio, device, dominant_language or language)
        result["multilingual"] = False
        result["languages"] = [dominant_language] if dominant_language else []
    else:
        # ── 다국어 모드: 세그먼트별 언어 감지 후 각각 정렬 ─────────────────
        segments = result.get("segments", [])
        aligned_segments, detected_languages = _align_multilingual(
            segments, audio, device, dominant_language
        )
        result["segments"] = aligned_segments
        result["languages"] = detected_languages
        # language 필드는 WhisperX가 감지한 지배적 언어 유지
        result["language"] = dominant_language
        result["multilingual"] = len(set(detected_languages)) > 1

    result["settings"] = {
        "model": model_name,
        "language": language,
        "detected_language": dominant_language,
        "device": device,
        "compute_type": compute_type,
        "accuracy": accuracy,
        "batch_size": batch_size,
        "audio": str(audio_path),
        "hotwords": hotwords or None,
        "multilingual": result.get("multilingual", False),
    }
    return result


def save_result(result: dict, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe lecture audio with WhisperX and save JSON output."
    )
    parser.add_argument("--input", default="data/audio/lecture.wav")
    parser.add_argument("--output", default="data/output/transcript.json")
    parser.add_argument("--model", default="base")
    parser.add_argument("--language", default=None,
                        help="언어 코드(ko, en 등). 미지정 시 다국어 자동 감지.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--accuracy", choices=sorted(ACCURACY_PRESETS), default="balanced")
    parser.add_argument("--initial-prompt", default=None)
    parser.add_argument("--hotwords", default=None)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    result = transcribe(
        audio_path=args.input,
        model_name=args.model,
        language=args.language,
        batch_size=args.batch_size,
        accuracy=args.accuracy,
        initial_prompt=args.initial_prompt,
        hotwords=args.hotwords,
    )
    output = save_result(result, args.output)

    multilingual = result.get("multilingual", False)
    langs = result.get("languages", [])
    print(f"감지 언어: {', '.join(langs)}" + (" (다국어)" if multilingual else ""))

    for segment in result.get("segments", []):
        start = segment.get("start")
        end = segment.get("end")
        text = segment.get("text", "").strip()
        print(f"{start:.2f} {end:.2f} {text}")

    print(f"Transcript saved: {output}")
