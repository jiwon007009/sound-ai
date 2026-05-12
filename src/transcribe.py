from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import whisperx

# PyTorch 2.6+ changed torch.load weights_only default to True, which breaks
# WhisperX/speechbrain/pyannote checkpoints that contain omegaconf/typing globals.
# Patching torch.load to keep weights_only=False for all internal model loads.
import functools as _functools
_orig_torch_load = torch.load

@_functools.wraps(_orig_torch_load)
def _patched_torch_load(*args, **kwargs):
    # Force weights_only=False: lightning_fabric passes weights_only=None which
    # PyTorch 2.6+ treats as True. setdefault doesn't help when the key exists.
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

    asr_options = {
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

    model = whisperx.load_model(
        model_name,
        device=device,
        compute_type=compute_type,
        asr_options=asr_options,
        language=language,
        vad_options=vad_options,
    )

    audio = whisperx.load_audio(str(audio_path))

    transcribe_kwargs = {"batch_size": batch_size, "chunk_size": preset["chunk_size"]}
    if language:
        transcribe_kwargs["language"] = language

    result = model.transcribe(audio, **transcribe_kwargs)
    detected_language = result.get("language") or language

    # Free ASR model from GPU before loading align model
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    if detected_language:
        align_model, align_metadata = whisperx.load_align_model(
            language_code=detected_language,
            device=device,
        )
        result = whisperx.align(
            result["segments"],
            align_model,
            align_metadata,
            audio,
            device,
            return_char_alignments=False,
        )
        result["language"] = detected_language

        # Free align model from GPU
        del align_model
        if device == "cuda":
            torch.cuda.empty_cache()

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
    parser.add_argument(
        "--input",
        default="data/audio/lecture.wav",
        help="Path to the WAV audio file.",
    )
    parser.add_argument(
        "--output",
        default="data/output/transcript.json",
        help="Path to the JSON transcript output.",
    )
    parser.add_argument(
        "--model",
        default="base",
        help="WhisperX model name, for example tiny, base, small, medium, large-v3.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional language code such as ko or en.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Transcription batch size. Lower this if you run out of GPU memory.",
    )
    parser.add_argument(
        "--accuracy",
        choices=sorted(ACCURACY_PRESETS),
        default="balanced",
        help="Accuracy/speed preset for decoding and VAD.",
    )
    parser.add_argument(
        "--initial-prompt",
        default=None,
        help="Optional prompt to guide the first transcription window.",
    )
    parser.add_argument(
        "--hotwords",
        default=None,
        help="Comma-separated terms that should be recognized more reliably.",
    )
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
