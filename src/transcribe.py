from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path
from typing import Any

import torch
import whisperx

# PyTorch 2.6+ changed torch.load weights_only default to True, which breaks
# WhisperX/speechbrain/pyannote checkpoints that contain omegaconf/typing globals.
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
# 모델 캐시 — 서버 수명 동안 모델을 한 번만 로드하고 재사용
# ---------------------------------------------------------------------------
_model_lock = threading.Lock()
_cached_asr: dict[str, Any] = {}   # {"key": ..., "model": ...}
_cached_align: dict[str, Any] = {}  # {language_code: (align_model, align_metadata)}


def _asr_cache_key(model_name: str, language: str | None, compute_type: str, accuracy: str) -> tuple:
    return (model_name, language or "", compute_type, accuracy)


def _get_asr_model(model_name: str, language: str | None, compute_type: str,
                   device: str, asr_options: dict, vad_options: dict, accuracy: str):
    key = _asr_cache_key(model_name, language, compute_type, accuracy)
    with _model_lock:
        if _cached_asr.get("key") == key:
            return _cached_asr["model"]

        # 기존 모델 GPU 메모리 해제
        if "model" in _cached_asr:
            del _cached_asr["model"]
            if device == "cuda":
                torch.cuda.empty_cache()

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


def _get_align_model(language_code: str, device: str):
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
# 에러 타입 분류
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
# 메인 전사 함수 (시그니처 변경 없음)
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

    # 캐시에서 ASR 모델 가져오기 (없으면 로드)
    try:
        model = _get_asr_model(model_name, language, compute_type, device, asr_options, vad_options, accuracy)
    except Exception as exc:
        if _is_oom(exc):
            raise OOMError(
                f"GPU 메모리 부족으로 모델을 로드할 수 없습니다 (모델: {model_name}). "
                "더 작은 모델을 선택하거나 배치 크기를 줄여 보세요."
            ) from exc
        raise

    audio = whisperx.load_audio(str(audio_path))

    transcribe_kwargs: dict = {"batch_size": batch_size, "chunk_size": preset["chunk_size"]}
    if language:
        transcribe_kwargs["language"] = language

    try:
        result = model.transcribe(audio, **transcribe_kwargs)
    except Exception as exc:
        if _is_oom(exc):
            # OOM 시 캐시 무효화 — 다음 요청에서 재로드
            with _model_lock:
                _cached_asr.pop("key", None)
                _cached_asr.pop("model", None)
                if device == "cuda":
                    torch.cuda.empty_cache()
            raise OOMError(
                f"전사 중 GPU 메모리가 부족합니다. "
                f"배치 크기({batch_size})를 줄이거나 더 작은 모델을 사용해 보세요."
            ) from exc
        raise

    detected_language = result.get("language") or language

    if detected_language:
        try:
            align_model, align_metadata = _get_align_model(detected_language, device)
            result = whisperx.align(
                result["segments"],
                align_model,
                align_metadata,
                audio,
                device,
                return_char_alignments=False,
            )
            result["language"] = detected_language
        except Exception as exc:
            # 정렬 모델이 없는 언어 — 전사 결과는 살리고 경고만 추가
            err_msg = str(exc).lower()
            if "no alignment" in err_msg or "not supported" in err_msg or "no model" in err_msg:
                result["language"] = detected_language
                result["align_warning"] = (
                    f"언어 '{detected_language}'에 대한 정렬 모델이 없어 "
                    "타임스탬프 정확도가 낮을 수 있습니다."
                )
            elif _is_oom(exc):
                # 정렬 OOM — 정렬 캐시만 제거하고 전사 결과는 반환
                with _model_lock:
                    _cached_align.pop(detected_language, None)
                    if device == "cuda":
                        torch.cuda.empty_cache()
                result["language"] = detected_language
                result["align_warning"] = "GPU 메모리 부족으로 타임스탬프 정렬을 건너뜁니다."
            else:
                raise

    result["settings"] = {
        "model": model_name,
        "language": detected_language,
        "device": device,
        "compute_type": compute_type,
        "accuracy": accuracy,
        "batch_size": batch_size,
        "audio": str(audio_path),
        "hotwords": hotwords or None,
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
    parser.add_argument("--language", default=None)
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

    for segment in result.get("segments", []):
        start = segment.get("start")
        end = segment.get("end")
        text = segment.get("text", "").strip()
        print(f"{start:.2f} {end:.2f} {text}")

    print(f"Transcript saved: {output}")
