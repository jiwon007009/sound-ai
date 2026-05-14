from __future__ import annotations

import argparse
import logging
import multiprocessing
import socket
import threading
import warnings
import uuid

warnings.filterwarnings("ignore", category=DeprecationWarning, module="cgi")

import cgi
import html
import json
import mimetypes
import os
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

logger = logging.getLogger(__name__)

from ffmpeg_utils import find_ffmpeg_dir


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
INPUT_DIR = DATA_DIR / "input"
AUDIO_DIR = DATA_DIR / "audio"
OUTPUT_DIR = DATA_DIR / "output"
CACHE_DIR = DATA_DIR / "cache"
JOBS_DIR = DATA_DIR / "jobs"

MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024
JOB_LOCK = threading.Lock()


class JobCancelled(Exception):
    pass


def ensure_runtime_environment() -> None:
    ffmpeg_dir = find_ffmpeg_dir()
    if ffmpeg_dir:
        path_parts = os.environ.get("PATH", "").split(os.pathsep)
        if ffmpeg_dir not in path_parts:
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")

    os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
    os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))

    for directory in (INPUT_DIR, AUDIO_DIR, OUTPUT_DIR, CACHE_DIR, JOBS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def safe_name(name: str, default: str = "lecture.mp4") -> str:
    cleaned = Path(name or default).name.replace(" ", "_")
    allowed = [c for c in cleaned if c.isalnum() or c in {".", "-", "_"}]
    result = "".join(allowed).strip("._")
    return result or default


def unique_stem(source: str) -> str:
    stem = Path(source).stem or "lecture"
    return f"{safe_name(stem, 'lecture')}_{int(time.time())}"


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def job_state_path(job_id: str) -> Path:
    return JOBS_DIR / f"{safe_name(job_id, '')}.json"


def job_result_path(job_id: str) -> Path:
    return JOBS_DIR / f"{safe_name(job_id, '')}_result.json"


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def update_job(job_id: str, **updates: object) -> dict:
    state_path = job_state_path(job_id)
    with JOB_LOCK:
        state = read_json(state_path) if state_path.exists() else {"job_id": job_id}
        state.update(updates)
        state["updated_at"] = time.time()
        write_json_atomic(state_path, state)
    return state


def read_job(job_id: str) -> dict | None:
    path = job_state_path(job_id)
    if not path.exists():
        return None
    return read_json(path)


def raise_if_cancelled(job_id: str) -> None:
    state = read_job(job_id)
    if state and state.get("cancel_requested"):
        raise JobCancelled("작업이 취소되었습니다.")



def terminate_process(pid: object) -> bool:
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    try:
        os.kill(pid_int, 15)
        return True
    except OSError:
        return False
def field_value(form: cgi.FieldStorage, name: str, default: str = "") -> str:
    if name not in form:
        return default
    item = form[name]
    if isinstance(item, list):
        item = item[0]
    return str(getattr(item, "value", default))


class LectureAIHandler(BaseHTTPRequestHandler):
    server_version = "tilon-lecture-ai/0.2"
    timeout = None  # 처리 중 소켓 타임아웃 없음

    def do_GET(self) -> None:
        parsed = urlparse(self.path)

        if parsed.path == "/":
            self.send_html(INDEX_HTML)
            return

        if parsed.path.startswith("/jobs/"):
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) not in {2, 3}:
                self.send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)
                return
            job_id = safe_name(parts[1], "")
            state = read_job(job_id) if job_id else None
            if not state:
                self.send_json({"error": "Job not found."}, HTTPStatus.NOT_FOUND)
                return
            if len(parts) == 3 and parts[2] == "result":
                result_path = job_result_path(job_id)
                if state.get("status") != "done" or not result_path.exists():
                    self.send_json({"error": "Job result is not ready."}, HTTPStatus.ACCEPTED)
                    return
                self.send_json(read_json(result_path))
                return
            if len(parts) == 2:
                self.send_json(state)
                return
            self.send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)
            return

        if parsed.path == "/result":
            params = parse_qs(parsed.query)
            file_name = safe_name(params.get("file", [""])[0], "")
            output_path = OUTPUT_DIR / file_name
            if not file_name or not output_path.exists():
                self.send_json({"error": "Result file not found."}, HTTPStatus.NOT_FOUND)
                return
            self.send_json(read_json(output_path))
            return

        if parsed.path == "/video":
            params = parse_qs(parsed.query)
            file_name = safe_name(params.get("file", [""])[0], "")
            target = INPUT_DIR / file_name
            if not file_name or not target.exists():
                self.send_json({"error": "Video not found."}, HTTPStatus.NOT_FOUND)
                return
            self._serve_video(target)
            return

        if parsed.path == "/download":
            params = parse_qs(parsed.query)
            file_name = safe_name(params.get("file", [""])[0], "")
            target = OUTPUT_DIR / file_name
            if not file_name or not target.exists():
                self.send_json({"error": "File not found."}, HTTPStatus.NOT_FOUND)
                return
            content = target.read_bytes()
            mime = mimetypes.guess_type(file_name)[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Content-Disposition", f'attachment; filename="{file_name}"')
            self.end_headers()
            self.wfile.write(content)
            return

        self.send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.startswith("/jobs/"):
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) == 3 and parts[2] == "cancel":
                self._handle_job_cancel(safe_name(parts[1], ""))
                return
            self.send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)
            return

        if self.path not in {"/run", "/jobs"}:
            self.send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)
            return
        try:
            self._handle_job_create()
        except Exception as exc:
            self.send_json(
                {"ok": False, "error": str(exc), "trace": traceback.format_exc(limit=8)},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def _handle_job_cancel(self, job_id: str) -> None:
        state = read_job(job_id) if job_id else None
        if not state:
            self.send_json({"ok": False, "error": "Job not found."}, HTTPStatus.NOT_FOUND)
            return
        if state.get("status") in {"done", "error", "canceled"}:
            self.send_json({"ok": True, "job_id": job_id, "status": state.get("status")})
            return
        terminated = terminate_process(state.get("worker_pid"))
        state = update_job(
            job_id,
            cancel_requested=True,
            status="canceled" if terminated else "canceling",
            phase="canceled" if terminated else state.get("phase", "canceling"),
            progress=100 if terminated else state.get("progress", 0),
            message="취소됨" if terminated else "취소 요청됨",
            error="작업이 취소되었습니다." if terminated else None,
            error_type="canceled" if terminated else None,
        )
        self.send_json({"ok": True, "job_id": job_id, "status": state.get("status")})

    def _handle_job_create(self) -> None:
        request_started = time.perf_counter()
        job_id = uuid.uuid4().hex[:12]
        config = self._parse_job_request()
        result_path = job_result_path(job_id)
        update_job(
            job_id,
            ok=True,
            status="queued",
            phase="queued",
            progress=0,
            cancel_requested=False,
            message="작업 대기 중",
            created_at=time.time(),
            result_url=f"/jobs/{job_id}/result",
            error=None,
            error_type=None,
        )
        worker = multiprocessing.Process(
            target=run_job,
            args=(job_id, config, result_path, request_started),
            daemon=True,
        )
        worker.start()
        update_job(job_id, worker_pid=worker.pid)
        self.send_json(
            {
                "ok": True,
                "job_id": job_id,
                "status_url": f"/jobs/{job_id}",
                "result_url": f"/jobs/{job_id}/result",
            },
            HTTPStatus.ACCEPTED,
        )

    def _parse_job_request(self) -> dict:
        request_started = time.perf_counter()
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length > MAX_UPLOAD_BYTES:
            raise ValueError("Upload is larger than 2GB.")

        form = cgi.FieldStorage(
            fp=self.rfile,
            headers=self.headers,
            environ={
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                "CONTENT_LENGTH": str(content_length),
            },
        )

        model_name = field_value(form, "model", "small")
        language = field_value(form, "language", "ko").strip() or None
        batch_size = int(field_value(form, "batch_size", "16") or "16")
        accuracy = field_value(form, "accuracy", "balanced")
        initial_prompt = field_value(form, "initial_prompt", "").strip() or None
        hotwords = field_value(form, "hotwords", "").strip() or None
        enhance_audio = field_value(form, "enhance_audio", "") == "on"
        full_pipeline = field_value(form, "full_pipeline", "") == "on"
        correct_transcript_enabled = field_value(form, "correct_transcript", "") == "on"
        openai_model = field_value(form, "openai_model", "gpt-4o-mini")

        input_url = field_value(form, "input_url", "").strip()
        upload = form["video_file"] if "video_file" in form else None

        has_upload = upload is not None and getattr(upload, "filename", "")
        if input_url and has_upload:
            raise ValueError("Use either a video file or a URL. Clear the current selection before switching.")

        if input_url:
            stem = unique_stem("url_video")
            download_path = INPUT_DIR / f"{stem}.mp4"
            video_path = None
        elif has_upload:
            upload_name = safe_name(upload.filename)
            stem = unique_stem(upload_name)
            extension = Path(upload_name).suffix or ".mp4"
            video_path = INPUT_DIR / f"{stem}{extension}"
            with video_path.open("wb") as f:
                while True:
                    chunk = upload.file.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            download_path = INPUT_DIR / f"{stem}.mp4"
        else:
            raise ValueError("파일을 업로드하거나 URL을 입력하세요.")

        return {
            "request_started": request_started,
            "stem": stem,
            "video_path": str(video_path) if video_path else None,
            "download_path": str(download_path),
            "model_name": model_name,
            "language": language,
            "batch_size": batch_size,
            "accuracy": accuracy,
            "initial_prompt": initial_prompt,
            "hotwords": hotwords,
            "enhance_audio": enhance_audio,
            "full_pipeline": full_pipeline,
            "correct_transcript_enabled": correct_transcript_enabled,
            "openai_model": openai_model,
            "input_url": input_url or None,
        }

    def send_html(self, content: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = content.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_video(self, path: Path) -> None:
        file_size = path.stat().st_size
        mime = mimetypes.guess_type(path.name)[0] or "video/mp4"
        range_header = self.headers.get("Range", "")
        if range_header.startswith("bytes="):
            parts = range_header[6:].split("-", 1)
            start = int(parts[0]) if parts[0] else 0
            end = int(parts[1]) if len(parts) > 1 and parts[1] else file_size - 1
            end = min(end, file_size - 1)
            length = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            with path.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        else:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(file_size))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            with path.open("rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

    def log_message(self, format: str, *args: object) -> None:
        logger.info("%s - %s", self.address_string(), format % args)


def run_job(job_id: str, config: dict, result_path: Path, request_started: float) -> None:
    from main import run_analyze_phase, run_correction_phase, run_transcribe_phase
    from transcribe import OOMError, UnsupportedLanguageError

    try:
        stem = config["stem"]
        video_path = Path(config["video_path"]) if config.get("video_path") else None
        download_path = Path(config["download_path"])
        audio_path = AUDIO_DIR / f"{stem}.wav"
        transcript_path = OUTPUT_DIR / f"{stem}_transcript.json"
        corrected_transcript_path = OUTPUT_DIR / f"{stem}_corrected_transcript.json"
        chunks_path = OUTPUT_DIR / f"{stem}_chunks.json"
        analysis_path = OUTPUT_DIR / f"{stem}_analysis.json"
        summary_path = OUTPUT_DIR / f"{stem}_summary.json"
        report_path = OUTPUT_DIR / f"{stem}_report.md"

        raise_if_cancelled(job_id)
        update_job(job_id, status="running", phase="transcribing", progress=8, message="전사 준비 중")
        raise_if_cancelled(job_id)
        transcribe_started = time.perf_counter()
        run_transcribe_phase(
            video_path=video_path,
            audio_path=audio_path,
            transcript_path=transcript_path,
            model_name=config["model_name"],
            language=config["language"],
            batch_size=config["batch_size"],
            input_url=config["input_url"],
            download_path=download_path,
            accuracy=config["accuracy"],
            initial_prompt=config["initial_prompt"],
            hotwords=config["hotwords"],
            enhance_audio=config["enhance_audio"],
            keep_media=True,
        )
        transcribe_seconds = time.perf_counter() - transcribe_started
        raise_if_cancelled(job_id)
        update_job(job_id, phase="transcribed", progress=48, message="전사 완료")

        video_exts = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
        saved_video = next(
            (f for f in INPUT_DIR.glob(f"{stem}.*") if f.suffix.lower() in video_exts),
            None,
        )

        display_transcript_path = transcript_path
        correction_seconds = None
        if config["correct_transcript_enabled"]:
            if not os.environ.get("OPENAI_API_KEY"):
                raise EnvironmentError("OPENAI_API_KEY가 설정되지 않았습니다.")
            raise_if_cancelled(job_id)
            update_job(job_id, phase="correcting", progress=55, message="전사 교정 중")
            correction_started = time.perf_counter()
            run_correction_phase(
                transcript_path=transcript_path,
                corrected_path=corrected_transcript_path,
                openai_model=config["openai_model"],
            )
            correction_seconds = time.perf_counter() - correction_started
            raise_if_cancelled(job_id)
            display_transcript_path = corrected_transcript_path
            update_job(job_id, phase="corrected", progress=62, message="전사 교정 완료")

        transcript_data = read_json(display_transcript_path)
        segments = transcript_data.get("segments", [])
        align_warning = transcript_data.get("align_warning")
        response_payload: dict = {
            "ok": True,
            "mode": "transcribe_only",
            "paths": {"transcript": str(transcript_path.relative_to(ROOT_DIR))},
            "transcript_url": f"/result?file={html.escape(display_transcript_path.name)}",
            "corrected_transcript_url": (
                f"/result?file={html.escape(corrected_transcript_path.name)}"
                if config["correct_transcript_enabled"]
                else None
            ),
            "correction_enabled": config["correct_transcript_enabled"],
            "transcript_preview": [
                {"start": s.get("start"), "end": s.get("end"), "text": str(s.get("text", "")).strip()}
                for s in segments
            ],
            "segment_count": len(segments),
            "language": transcript_data.get("language"),
            "languages": transcript_data.get("languages", []),
            "multilingual": transcript_data.get("multilingual", False),
            "align_warning": align_warning,
            "video_url": f"/video?file={html.escape(saved_video.name)}" if saved_video else None,
            "timing": {
                "transcribe_seconds": round(transcribe_seconds, 1),
                "correction_seconds": round(correction_seconds, 1) if correction_seconds is not None else None,
                "analysis_seconds": None,
                "total_seconds": None,
            },
        }
        if config["correct_transcript_enabled"]:
            response_payload["paths"]["corrected_transcript"] = str(corrected_transcript_path.relative_to(ROOT_DIR))

        if config["full_pipeline"]:
            if not os.environ.get("OPENAI_API_KEY"):
                raise EnvironmentError("OPENAI_API_KEY가 설정되지 않았습니다.")
            raise_if_cancelled(job_id)
            update_job(job_id, phase="analyzing", progress=68, message="강의 분석 중")
            analysis_started = time.perf_counter()
            run_analyze_phase(
                transcript_path=display_transcript_path,
                chunks_path=chunks_path,
                analysis_path=analysis_path,
                summary_path=summary_path,
                report_path=report_path,
                openai_model=config["openai_model"],
            )
            analysis_seconds = time.perf_counter() - analysis_started

            raise_if_cancelled(job_id)
            update_job(job_id, phase="summarizing", progress=92, message="결과 정리 중")
            summary_data = read_json(summary_path)
            analysis_data = read_json(analysis_path)

            response_payload["mode"] = "full_pipeline"
            response_payload["paths"].update({
                "chunks": str(chunks_path.relative_to(ROOT_DIR)),
                "analysis": str(analysis_path.relative_to(ROOT_DIR)),
                "summary": str(summary_path.relative_to(ROOT_DIR)),
                "report": str(report_path.relative_to(ROOT_DIR)),
            })
            response_payload["report_download"] = f"/download?file={html.escape(report_path.name)}"
            response_payload["lecture_title"] = summary_data.get("lecture_title", "")
            response_payload["overall_summary"] = summary_data.get("overall_summary", "")
            response_payload["key_concepts"] = summary_data.get("key_concepts", [])
            response_payload["key_moments"] = summary_data.get("key_moments", [])
            response_payload["chunk_count"] = len(analysis_data.get("analysis", []))
            response_payload["timing"]["analysis_seconds"] = round(analysis_seconds, 1)

        raise_if_cancelled(job_id)
        response_payload["timing"]["total_seconds"] = round(time.perf_counter() - request_started, 1)
        write_json_atomic(result_path, response_payload)
        update_job(
            job_id,
            status="done",
            phase="done",
            progress=100,
            message="완료",
            result_url=f"/jobs/{job_id}/result",
        )
    except JobCancelled as exc:
        update_job(
            job_id,
            status="canceled",
            phase="canceled",
            progress=100,
            message="취소됨",
            error=str(exc),
            error_type="canceled",
        )
    except Exception as exc:
        error_type = None
        if isinstance(exc, OOMError):
            error_type = "oom"
        elif isinstance(exc, UnsupportedLanguageError):
            error_type = "unsupported_language"
        update_job(
            job_id,
            status="error",
            phase="error",
            progress=100,
            message="오류",
            error=str(exc),
            error_type=error_type,
            trace=traceback.format_exc(limit=8),
        )


INDEX_HTML = """<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Tilon Lecture AI</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:ital,opsz,wght@0,14..32,400;0,14..32,500;0,14..32,600;0,14..32,700&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #f5f6fa;
      --white: #ffffff;
      --border: #e5e7eb;
      --border-focus: #6366f1;
      --text: #111827;
      --text-muted: #6b7280;
      --text-subtle: #9ca3af;
      --accent: #6366f1;
      --accent-dark: #4f46e5;
      --accent-light: #eef2ff;
      --green: #059669;
      --green-light: #ecfdf5;
      --red: #dc2626;
      --red-light: #fef2f2;
      --shadow-sm: 0 1px 3px rgba(0,0,0,.06), 0 1px 2px rgba(0,0,0,.04);
      --shadow: 0 4px 6px -1px rgba(0,0,0,.07), 0 2px 4px -1px rgba(0,0,0,.04);
      --radius: 10px;
      --radius-sm: 7px;
    }
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: 'Inter', -apple-system, "Malgun Gothic", sans-serif;
      font-size: 14px;
      line-height: 1.5;
      min-height: 100vh;
    }

    /* NAV */
    .nav {
      background: var(--white);
      border-bottom: 1px solid var(--border);
      position: sticky;
      top: 0;
      z-index: 100;
    }
    .nav-inner {
      max-width: 1180px;
      margin: 0 auto;
      padding: 0 24px;
      height: 56px;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .nav-brand {
      display: flex;
      align-items: center;
      gap: 9px;
      font-weight: 700;
      font-size: 16px;
      color: var(--text);
      text-decoration: none;
      letter-spacing: -0.4px;
    }
    .nav-icon {
      width: 30px; height: 30px;
      border-radius: 7px;
      display: flex; align-items: center; justify-content: center;
      overflow: hidden;
      flex-shrink: 0;
    }
    .nav-right {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .nav-badge {
      font-size: 11px;
      font-weight: 600;
      color: var(--accent);
      background: var(--accent-light);
      border-radius: 999px;
      padding: 2px 9px;
    }
    #status-pill {
      display: flex;
      align-items: center;
      gap: 6px;
      font-size: 12px;
      font-weight: 500;
      color: var(--text-muted);
    }
    .pill-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--border); }
    .pill-dot.active { background: var(--green); }
    .pill-dot.error { background: var(--red); }

    /* PAGE WRAPPER */
    .page {
      max-width: 1200px;
      margin: 0 auto;
      padding: 24px 24px 60px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }

    /* FORM CARD — horizontal */
    .form-card {
      background: var(--white);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow-sm);
      display: flex;
      align-items: stretch;
    }
    .form-group {
      flex: 1;
      padding: 16px 18px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      min-width: 0;
    }
    .form-sep {
      width: 1px;
      background: var(--border);
      margin: 12px 0;
      flex-shrink: 0;
    }
    .form-action {
      padding: 16px 18px;
      display: flex;
      flex-direction: column;
      justify-content: center;
      flex-shrink: 0;
      width: 130px;
    }

    .section-label {
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--text-subtle);
      margin-bottom: 2px;
    }

    /* UPLOAD — compact */
    .upload-zone {
      border: 1.5px dashed var(--border);
      border-radius: var(--radius-sm);
      padding: 10px 12px;
      text-align: center;
      cursor: pointer;
      transition: border-color 0.15s, background 0.15s;
      background: var(--bg);
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .upload-zone:hover { border-color: var(--accent); background: var(--accent-light); }
    .upload-zone.has-file { border-color: var(--green); background: var(--green-light); }
    .upload-zone.is-disabled {
      opacity: 0.48;
      cursor: not-allowed;
      pointer-events: none;
      background: var(--bg);
    }
    .upload-icon { font-size: 16px; flex-shrink: 0; }
    .upload-text { min-width: 0; text-align: left; }
    .upload-label { font-size: 12px; font-weight: 500; color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .upload-sub { font-size: 11px; color: var(--text-subtle); }
    #video_file { display: none; }
    .input-reset-btn {
      margin-top: 10px;
      width: 100%;
      padding: 8px 12px;
      background: var(--white);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      color: var(--text-muted);
      font: inherit;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
    }
    .input-reset-btn:hover:not(:disabled) { border-color: var(--accent); color: var(--accent); }
    .input-reset-btn:disabled { opacity: 0.45; cursor: not-allowed; }

    .divider-or {
      display: flex; align-items: center; gap: 8px;
      color: var(--text-subtle); font-size: 11px;
    }
    .divider-or::before, .divider-or::after { content: ""; flex: 1; height: 1px; background: var(--border); }

    /* FIELDS */
    .field { display: flex; flex-direction: column; gap: 4px; }
    .field > label { font-size: 11px; font-weight: 600; color: var(--text-muted); }
    input[type="url"], input[type="number"], select {
      width: 100%;
      background: var(--white);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      color: var(--text);
      font: inherit;
      font-size: 13px;
      padding: 7px 10px;
      outline: none;
      transition: border-color 0.15s, box-shadow 0.15s;
      appearance: none;
      -webkit-appearance: none;
    }
    input[type="url"]:focus, input[type="number"]:focus, select:focus {
      border-color: var(--border-focus);
      box-shadow: 0 0 0 3px rgba(99,102,241,0.12);
    }
    input::placeholder { color: var(--text-subtle); }
    select {
      background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8' viewBox='0 0 12 8'%3E%3Cpath d='M1 1l5 5 5-5' stroke='%239ca3af' stroke-width='1.5' fill='none' stroke-linecap='round'/%3E%3C/svg%3E");
      background-repeat: no-repeat;
      background-position: right 10px center;
      padding-right: 28px;
    }
    .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .row3 { display: grid; grid-template-columns: 1fr 1fr 64px; gap: 8px; }

    /* TOGGLE */
    .toggle-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 8px 10px;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      cursor: pointer;
      user-select: none;
      transition: border-color 0.15s;
    }
    .toggle-row:hover { border-color: var(--accent); }
    .toggle-left { display: flex; flex-direction: column; gap: 1px; min-width: 0; }
    .toggle-title { font-size: 12px; font-weight: 600; color: var(--text); }
    .toggle-sub { font-size: 11px; color: var(--text-muted); }
    .toggle-switch {
      width: 32px; height: 18px; flex-shrink: 0;
      background: var(--border);
      border-radius: 999px;
      position: relative;
      transition: background 0.2s;
    }
    .toggle-switch::after {
      content: "";
      position: absolute;
      width: 12px; height: 12px;
      background: #fff;
      border-radius: 50%;
      top: 3px; left: 3px;
      transition: transform 0.2s;
      box-shadow: 0 1px 3px rgba(0,0,0,.2);
    }
    input[type="checkbox"].toggle-cb { display: none; }
    input[type="checkbox"].toggle-cb:checked + .toggle-switch { background: var(--accent); }
    input[type="checkbox"].toggle-cb:checked + .toggle-switch::after { transform: translateX(14px); }

    /* SUBMIT */
    .submit-btn {
      width: 100%;
      padding: 10px 8px;
      background: var(--accent);
      color: #fff;
      border: 0;
      border-radius: var(--radius-sm);
      font: inherit;
      font-size: 14px;
      font-weight: 600;
      letter-spacing: -0.1px;
      cursor: pointer;
      transition: background 0.15s, opacity 0.15s;
      box-shadow: 0 1px 3px rgba(99,102,241,.4);
      white-space: nowrap;
    }
    .submit-btn:hover:not(:disabled) { background: var(--accent-dark); }
    .submit-btn:disabled { opacity: 0.5; cursor: wait; }

    /* RESULT PANEL */
    .result-panel {
      background: var(--white);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow-sm);
      overflow: hidden;
    }
    .result-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 16px 20px;
      border-bottom: 1px solid var(--border);
    }
    .result-controls {
      padding: 12px 20px;
      border-bottom: 1px solid var(--border);
      background: var(--bg);
    }
    .result-controls .toggle-row {
      max-width: 320px;
      background: var(--white);
      margin-left: auto;
    }
    .result-title { font-size: 15px; font-weight: 700; letter-spacing: -0.3px; }
    .btn-sm {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 12px;
      border-radius: var(--radius-sm);
      background: var(--bg);
      border: 1px solid var(--border);
      color: var(--text-muted);
      font: inherit;
      font-size: 12px;
      font-weight: 600;
      text-decoration: none;
      cursor: pointer;
      transition: border-color 0.15s, color 0.15s;
    }
    .btn-sm:hover { border-color: var(--accent); color: var(--accent); }
    .hidden { display: none !important; }
    #result-body { padding: 20px; }

    /* STATS */
    .stats-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      margin-bottom: 20px;
    }
    .stat-card {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 13px 15px;
    }
    .stat-label {
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--text-subtle);
      margin-bottom: 5px;
    }
    .stat-value { font-size: 19px; font-weight: 700; letter-spacing: -0.5px; color: var(--text); }
    .stat-value.c-accent { color: var(--accent); }
    .stat-value.c-green { color: var(--green); }

    /* SUMMARY */
    .summary-card {
      background: var(--accent-light);
      border: 1px solid rgba(99,102,241,.18);
      border-radius: var(--radius-sm);
      padding: 18px;
      margin-bottom: 14px;
    }
    .summary-title { font-size: 15px; font-weight: 700; letter-spacing: -0.3px; margin-bottom: 8px; }
    .summary-text { color: var(--text-muted); line-height: 1.7; font-size: 13px; }

    /* TAGS */
    .tags { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 18px; }
    .tag {
      background: var(--white);
      border: 1px solid var(--border);
      color: var(--accent);
      border-radius: 999px;
      padding: 3px 11px;
      font-size: 12px;
      font-weight: 500;
    }

    /* SECTION HEADING */
    .section-heading {
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--text-subtle);
      margin-bottom: 10px;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .section-heading::after { content: ""; flex: 1; height: 1px; background: var(--border); }

    /* KEY MOMENTS */
    .moments-list { display: flex; flex-direction: column; gap: 8px; margin-bottom: 22px; }
    .moment-card {
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 13px 15px;
      display: grid;
      grid-template-columns: 64px 1fr auto;
      gap: 12px;
      align-items: start;
      transition: border-color 0.15s, box-shadow 0.15s;
    }
    .moment-card:hover { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(99,102,241,.08); }
    .moment-time { font-size: 13px; font-weight: 700; color: var(--accent); font-variant-numeric: tabular-nums; }
    .moment-title { font-size: 13px; font-weight: 600; color: var(--text); margin-bottom: 3px; }
    .moment-reason { font-size: 12px; color: var(--text-muted); line-height: 1.5; }
    .score-badge {
      font-size: 12px; font-weight: 700;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 3px 8px;
      white-space: nowrap;
    }
    .star-filled { color: #f5c518; }
    .star-empty { color: #d1d5db; }

    /* DOWNLOAD */
    .download-btn {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 8px 16px;
      background: var(--white);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      color: var(--text);
      font: inherit;
      font-size: 13px;
      font-weight: 600;
      text-decoration: none;
      cursor: pointer;
      transition: border-color 0.15s, color 0.15s;
      margin-bottom: 20px;
    }
    .download-btn:hover { border-color: var(--green); color: var(--green); }

    /* TRANSCRIPT */
    .transcript-scroll {
      display: flex; flex-direction: column; gap: 6px;
      max-height: 480px; overflow-y: auto; padding-right: 4px;
    }
    .transcript-scroll::-webkit-scrollbar { width: 4px; }
    .transcript-scroll::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }
    .segment {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 9px 12px;
      display: grid;
      grid-template-columns: 106px 1fr auto;
      gap: 10px;
      align-items: start;
    }
    .seg-time { font-size: 11px; color: var(--text-subtle); font-variant-numeric: tabular-nums; }
    .seg-text { font-size: 13px; color: var(--text); line-height: 1.5; }

    /* LOADING */
    .loading-panel { padding: 28px 0 8px; }
    .loading-stage {
      font-size: 15px; font-weight: 600; color: var(--text);
      margin-bottom: 14px;
      display: flex; align-items: center; gap: 10px;
    }
    .spinner {
      width: 16px; height: 16px;
      border: 2.5px solid var(--border);
      border-top-color: var(--accent);
      border-radius: 50%;
      animation: spin 0.7s linear infinite;
      flex-shrink: 0;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    .progress-track {
      height: 5px; background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 999px; overflow: hidden; margin-bottom: 20px;
    }
    .progress-fill {
      height: 100%;
      background: linear-gradient(90deg, var(--accent), #818cf8);
      border-radius: inherit;
      transition: width 0.5s ease;
    }
    .loading-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 14px; }
    .loading-stat { background: var(--bg); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 10px 12px; }
    .loading-stat-label { font-size: 11px; color: var(--text-subtle); font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase; margin-bottom: 4px; }
    .loading-stat-value { font-size: 16px; font-weight: 700; color: var(--text); }
    .loading-note { font-size: 12px; color: var(--text-subtle); line-height: 1.5; }

    /* EMPTY */
    .empty {
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      min-height: 340px; gap: 10px; text-align: center;
    }
    .empty-icon { font-size: 40px; opacity: 0.25; }
    .empty-text { font-size: 14px; font-weight: 600; color: var(--text-muted); }
    .empty-sub { font-size: 13px; color: var(--text-subtle); }

    /* ERROR */
    .error-panel {
      background: var(--red-light);
      border: 1px solid rgba(220,38,38,.2);
      border-radius: var(--radius-sm);
      padding: 14px 16px;
      color: var(--red);
      font-size: 13px;
      white-space: pre-wrap;
    }

    /* VIDEO PLAYER */
    .video-section { margin-bottom: 16px; }
    .video-player {
      width: 100%; max-height: 55vh;
      border-radius: var(--radius-sm);
      background: #000; display: block;
    }

    /* TWO-COLUMN LAYOUT */
    .result-main {
      display: grid;
      grid-template-columns: 1fr 300px;
      gap: 16px;
      align-items: start;
    }

    /* BOOKMARKS PANEL */
    .bookmarks-panel {
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      overflow: hidden;
      position: sticky;
      top: 72px;
      background: var(--white);
    }
    .bookmarks-panel-header {
      padding: 10px 14px;
      display: flex; align-items: center; justify-content: space-between;
      border-bottom: 1px solid var(--border);
      background: var(--bg);
    }
    .bookmarks-panel-title {
      font-size: 11px; font-weight: 700; letter-spacing: 0.05em;
      text-transform: uppercase; color: var(--text-subtle);
    }
    .bookmarks-export-btn {
      background: none; border: 1px solid var(--border);
      border-radius: 4px; padding: 2px 8px;
      font: inherit; font-size: 11px; color: var(--text-muted); cursor: pointer;
    }
    .bookmarks-export-btn:hover { border-color: var(--accent); color: var(--accent); }
    .bookmarks-list { max-height: 420px; overflow-y: auto; }
    .bookmark-item {
      padding: 10px 12px; border-bottom: 1px solid var(--border);
      display: flex; flex-direction: column; gap: 5px;
    }
    .bookmark-item:last-child { border-bottom: none; }
    .bookmark-item-top { display: flex; align-items: center; gap: 6px; }
    .bookmark-time-btn {
      font-size: 12px; font-weight: 700; color: var(--accent);
      background: none; border: none; cursor: pointer; padding: 0;
      font-variant-numeric: tabular-nums; white-space: nowrap; flex-shrink: 0;
    }
    .bookmark-time-btn:hover { text-decoration: underline; }
    .bookmark-label-input {
      flex: 1; font: inherit; font-size: 11px;
      border: 1px solid var(--border); border-radius: 4px;
      padding: 2px 6px; color: var(--text); background: var(--white); min-width: 0;
    }
    .bookmark-label-input:focus { outline: none; border-color: var(--border-focus); }
    .bookmark-label-input::placeholder { color: var(--text-subtle); }
    .bookmark-del-btn {
      background: none; border: none; cursor: pointer;
      color: var(--text-subtle); font-size: 16px; line-height: 1; padding: 0 2px; flex-shrink: 0;
    }
    .bookmark-del-btn:hover { color: var(--red); }
    .bookmark-preview {
      font-size: 11px; color: var(--text-subtle); line-height: 1.4;
      display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
    }
    .bookmarks-empty {
      padding: 24px 16px; text-align: center;
      font-size: 12px; color: var(--text-subtle); line-height: 1.6;
    }

    /* SEGMENT — bookmark button & click-to-seek */
    .seg-time-link {
      background: none; border: none; cursor: pointer;
      color: var(--text-subtle); font: inherit; font-size: 11px;
      font-variant-numeric: tabular-nums; text-align: left; padding: 0; line-height: 1.5;
    }
    .seg-time-link:hover { color: var(--accent); }
    .seg-bookmark-btn {
      background: none; border: none; cursor: pointer;
      color: var(--border); font-size: 13px; padding: 0 2px;
      transition: color 0.15s; align-self: center;
    }
    .seg-bookmark-btn:hover, .seg-bookmark-btn.bookmarked { color: var(--accent); }
    .segment.active-seg { border-color: var(--accent); background: var(--accent-light); }

    @media (max-width: 860px) {
      .form-card { flex-direction: column; }
      .form-sep { width: auto; height: 1px; margin: 0 12px; }
      .form-action { width: auto; }
      .stats-grid, .loading-stats { grid-template-columns: 1fr 1fr; }
      .moment-card { grid-template-columns: 1fr; }
      .result-main { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>

<nav class="nav">
  <div class="nav-inner">
    <a class="nav-brand" href="#">
      <div class="nav-icon">
        <svg width="30" height="30" viewBox="0 0 1024 1024" xmlns="http://www.w3.org/2000/svg">
          <path d="M236.267 472.64C366.827 472.64 472.533 366.827 472.533 236.373C472.533 105.92 366.827 0 236.267 0C105.707 0 0 105.813 0 236.267C0 366.72 105.813 472.533 236.267 472.533V472.64Z" fill="url(#ni0)"/>
          <path d="M787.733 472.64C918.293 472.64 1024 366.827 1024 236.373C1024 105.92 918.187 0 787.733 0C657.28 0 551.467 105.813 551.467 236.267C551.467 366.72 657.28 472.533 787.733 472.533V472.64Z" fill="url(#ni1)"/>
          <path d="M236.267 1024C366.827 1024 472.533 918.186 472.533 787.733C472.533 657.28 366.72 551.467 236.267 551.467C105.813 551.467 0 657.173 0 787.733C0 918.293 105.813 1024 236.267 1024Z" fill="url(#ni2)"/>
          <path d="M787.733 1024C918.293 1024 1024 918.186 1024 787.733C1024 657.28 918.187 551.467 787.733 551.467C657.28 551.467 551.467 657.28 551.467 787.733C551.467 918.186 657.28 1024 787.733 1024Z" fill="url(#ni3)"/>
          <defs>
            <radialGradient id="ni0" cx="0" cy="0" r="1" gradientUnits="userSpaceOnUse" gradientTransform="translate(245.795 216.52) rotate(90) scale(235.267)">
              <stop offset="0.5" stop-color="#E05C10"/><stop offset="1" stop-color="#D44516"/>
            </radialGradient>
            <radialGradient id="ni1" cx="0" cy="0" r="1" gradientUnits="userSpaceOnUse" gradientTransform="translate(798.554 216.52) rotate(90) scale(235.267)">
              <stop offset="0.5" stop-color="#F3D623"/><stop offset="1" stop-color="#F5BE1C"/>
            </radialGradient>
            <radialGradient id="ni2" cx="0" cy="0" r="1" gradientUnits="userSpaceOnUse" gradientTransform="translate(245.795 770.559) rotate(90) scale(235.267)">
              <stop offset="0.5" stop-color="#0767AD"/><stop offset="1" stop-color="#015086"/>
            </radialGradient>
            <radialGradient id="ni3" cx="0" cy="0" r="1" gradientUnits="userSpaceOnUse" gradientTransform="translate(799.727 769.279) rotate(90) scale(235.267)">
              <stop offset="0.5" stop-color="#0E8C41"/><stop offset="1" stop-color="#0E7A3B"/>
            </radialGradient>
          </defs>
        </svg>
      </div>
      Tilon Lecture AI
    </a>
    <div class="nav-right">
      <span class="nav-badge">beta</span>
      <div id="status-pill">
        <div class="pill-dot" id="pill-dot"></div>
        <span id="pill-text">대기 중</span>
      </div>
    </div>
  </div>
</nav>

<div class="page">

  <form id="run-form" class="form-card" novalidate>

    <!-- 입력 -->
    <div class="form-group">
      <div class="section-label">입력</div>
      <label for="video_file" class="upload-zone" id="upload-zone">
        <div class="upload-icon">📂</div>
        <div class="upload-text">
          <div class="upload-label" id="upload-label">파일 선택</div>
          <div class="upload-sub">MP4 · MKV · MOV · WEBM</div>
        </div>
        <input id="video_file" name="video_file" type="file" accept="video/*,.mp4,.mov,.mkv,.webm">
      </label>
      <div class="divider-or">또는 URL</div>
      <div class="field">
        <label for="input_url">영상 URL</label>
        <input id="input_url" name="input_url" type="url" placeholder="https://youtube.com/watch?v=...">
      </div>
      <button id="clear-input-btn" class="input-reset-btn" type="button" disabled>선택 초기화</button>
    </div>

    <div class="form-sep"></div>

    <!-- 전사 설정 -->
    <div class="form-group">
      <div class="section-label">전사 설정</div>
      <div class="row3">
        <div class="field">
          <label for="model">모델</label>
          <select id="model" name="model">
            <option value="base">base</option>
            <option value="small" selected>small</option>
            <option value="large-v3">large-v3</option>
          </select>
        </div>
        <div class="field">
          <label for="language">언어</label>
          <select id="language" name="language">
            <option value="ko">한국어</option>
            <option value="en">영어</option>
            <option value="">자동</option>
          </select>
        </div>
        <div class="field">
          <label for="batch_size">배치</label>
          <input id="batch_size" name="batch_size" type="number" min="1" max="64" value="16">
        </div>
      </div>
      <div class="field">
        <label for="accuracy">정확도</label>
        <select id="accuracy" name="accuracy">
          <option value="balanced" selected>균형</option>
          <option value="accurate">정확도 우선</option>
          <option value="fast">속도 우선</option>
        </select>
      </div>
    </div>

    <div class="form-sep"></div>

    <!-- 옵션 -->
    <div class="form-group">
      <div class="section-label">옵션</div>
      <label class="toggle-row">
        <div class="toggle-left">
          <div class="toggle-title">오디오 보정</div>
          <div class="toggle-sub">노이즈 제거 · 볼륨 정규화</div>
        </div>
        <input id="enhance_audio" name="enhance_audio" type="checkbox" class="toggle-cb" checked>
        <div class="toggle-switch"></div>
      </label>
      <label class="toggle-row">
        <div class="toggle-left">
          <div class="toggle-title">전체 분석</div>
          <div class="toggle-sub">LLM 요약 · 핵심 구간 · 보고서</div>
        </div>
        <input id="full_pipeline" name="full_pipeline" type="checkbox" class="toggle-cb" checked>
        <div class="toggle-switch"></div>
      </label>
      <label class="toggle-row">
        <div class="toggle-left">
          <div class="toggle-title">전사 교정</div>
          <div class="toggle-sub">문맥 기반 오타 · 용어 보정</div>
        </div>
        <input id="correct_transcript" name="correct_transcript" type="checkbox" class="toggle-cb" checked>
        <div class="toggle-switch"></div>
      </label>
      <div id="llm-options" class="field hidden">
        <label for="openai_model">OpenAI 모델</label>
        <select id="openai_model" name="openai_model">
          <option value="gpt-4o-mini" selected>gpt-4o-mini (빠름)</option>
          <option value="gpt-4o">gpt-4o (고품질)</option>
        </select>
      </div>
    </div>

    <div class="form-sep"></div>

    <!-- 실행 -->
    <div class="form-action">
      <button id="submit-btn" class="submit-btn" type="submit">실행</button>
    </div>

  </form>

  <div class="result-panel">
    <div class="result-header">
      <div class="result-title">결과</div>
      <a id="json-link" href="#" target="_blank" class="btn-sm hidden">JSON 열기</a>
    </div>
    <div id="result-controls" class="result-controls hidden">
      <label class="toggle-row">
        <div class="toggle-left">
          <div class="toggle-title">전사 보기</div>
          <div class="toggle-sub">결과 화면에 전사 문단 표시</div>
        </div>
        <input id="result_transcript_toggle" type="checkbox" class="toggle-cb" checked>
        <div class="toggle-switch"></div>
      </label>
    </div>
    <div id="result-body">
      <div class="empty">
        <div class="empty-icon">🎙️</div>
        <div class="empty-text">분석 결과가 여기에 표시됩니다</div>
        <div class="empty-sub">영상을 업로드하거나 URL을 입력하고 실행하세요</div>
      </div>
    </div>
  </div>

</div>

<script>
const form = document.querySelector("#run-form");
const btn = document.querySelector("#submit-btn");
const resultBody = document.querySelector("#result-body");
const resultControls = document.querySelector("#result-controls");
const resultTranscriptToggle = document.querySelector("#result_transcript_toggle");
const jsonLink = document.querySelector("#json-link");
const videoInput = document.querySelector("#video_file");
const inputUrl = document.querySelector("#input_url");
const modelSel = document.querySelector("#model");
const accuracySel = document.querySelector("#accuracy");
const fullPipelineCb = document.querySelector("#full_pipeline");
const correctTranscriptCb = document.querySelector("#correct_transcript");
const llmOptions = document.querySelector("#llm-options");
const uploadZone = document.querySelector("#upload-zone");
const uploadLabel = document.querySelector("#upload-label");
const clearInputBtn = document.querySelector("#clear-input-btn");
const pillDot = document.querySelector("#pill-dot");
const pillText = document.querySelector("#pill-text");
let videoDuration = null;
let submitTime = null;
let latestResult = null;
let latestElapsedMs = null;
let bookmarks = [];
let bookmarkIdCounter = 0;
let currentVideoEl = null;
let activeSegIndex = -1;
let currentJobId = null;

function setStatus(text, state) {
  pillText.textContent = text;
  pillDot.className = "pill-dot" + (state === "active" ? " active" : state === "error" ? " error" : "");
}

function hasSelectedFile() {
  return !!(videoInput.files && videoInput.files[0]);
}

function updateInputLock() {
  const hasFile = hasSelectedFile();
  const hasUrl = inputUrl.value.trim().length > 0;
  inputUrl.disabled = hasFile;
  videoInput.disabled = hasUrl;
  uploadZone.classList.toggle("is-disabled", hasUrl);
  clearInputBtn.disabled = !hasFile && !hasUrl;
}

function clearInputSelection() {
  videoInput.value = "";
  inputUrl.value = "";
  videoDuration = null;
  uploadLabel.textContent = "파일 선택";
  uploadZone.classList.remove("has-file");
  updateInputLock();
}

videoInput.addEventListener("change", () => {
  videoDuration = null;
  const file = videoInput.files && videoInput.files[0];
  if (!file) {
    uploadLabel.textContent = "파일을 드래그하거나 클릭해서 업로드";
    uploadZone.classList.remove("has-file");
    updateInputLock();
    return;
  }
  uploadLabel.textContent = file.name;
  uploadZone.classList.add("has-file");
  updateInputLock();
  const vid = document.createElement("video");
  const url = URL.createObjectURL(file);
  vid.preload = "metadata";
  vid.onloadedmetadata = () => { videoDuration = isFinite(vid.duration) ? vid.duration : null; URL.revokeObjectURL(url); };
  vid.onerror = () => URL.revokeObjectURL(url);
  vid.src = url;
});

inputUrl.addEventListener("input", updateInputLock);
clearInputBtn.addEventListener("click", clearInputSelection);
updateInputLock();

fullPipelineCb.addEventListener("change", () => {
  updateLlmOptions();
});

correctTranscriptCb.addEventListener("change", updateLlmOptions);

function updateLlmOptions() {
  llmOptions.classList.toggle("hidden", !fullPipelineCb.checked && !correctTranscriptCb.checked);
}
updateLlmOptions();

resultTranscriptToggle.addEventListener("change", () => {
  if (latestResult) renderResult(latestResult, latestElapsedMs);
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  btn.disabled = true;
  jsonLink.classList.add("hidden");
  resultControls.classList.add("hidden");
  latestResult = null;
  latestElapsedMs = null;
  bookmarks = [];
  bookmarkIdCounter = 0;
  activeSegIndex = -1;
  currentVideoEl = null;
  currentJobId = null;
  setStatus("처리 중...", "active");
  submitTime = Date.now();
  renderJobLoading({ progress: 0, message: "작업 등록 중", phase: "queued" });

  try {
    const resp = await fetch("/jobs", { method: "POST", body: new FormData(form) });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "작업 등록 실패");
    currentJobId = data.job_id;
    await pollJob(data.job_id);
  } catch (err) {
    setStatus("오류", "error");
    resultBody.innerHTML = `<div class="error-panel" style="font-size:14px;padding:18px 20px"><strong>오류가 발생했습니다</strong><br><br>${esc(err.message)}</div>`;
    resultBody.scrollIntoView({ behavior: "smooth", block: "start" });
  } finally {
    btn.disabled = false;
  }
});

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

async function pollJob(jobId) {
  while (true) {
    const resp = await fetch(`/jobs/${jobId}`);
    const job = await resp.json();
    if (!resp.ok) throw new Error(job.error || "작업 상태 조회 실패");
    renderJobLoading(job);

    if (job.status === "done") {
      const resultResp = await fetch(`/jobs/${jobId}/result`);
      const data = await resultResp.json();
      if (!resultResp.ok || !data.ok) throw new Error(data.error || "결과 조회 실패");
      latestResult = data;
      latestElapsedMs = Date.now() - submitTime;
      resultTranscriptToggle.checked = true;
      resultControls.classList.remove("hidden");
      renderResult(data, latestElapsedMs);
      setStatus("완료", "active");
      return;
    }

    if (job.status === "error") {
      const hint = job.error_type === "oom" ? "\\n\\n배치 크기를 낮추거나 더 작은 모델을 선택해 보세요."
                 : job.error_type === "unsupported_language" ? "\\n\\n언어를 '자동'으로 바꾸거나 다른 언어를 시도해 보세요."
                 : "";
      throw new Error((job.error || "작업 실패") + hint);
    }

    if (job.status === "canceled") {
      setStatus("취소됨", "error");
      resultBody.innerHTML = `<div class="error-panel">작업이 취소되었습니다.</div>`;
      return;
    }

    await sleep(1500);
  }
}

async function cancelCurrentJob() {
  if (!currentJobId) return;
  const jobId = currentJobId;
  const btn = document.getElementById("cancel-job-btn");
  if (btn) btn.disabled = true;
  try {
    const resp = await fetch(`/jobs/${jobId}/cancel`, { method: "POST" });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "취소 요청 실패");
    renderJobLoading({ progress: 100, message: "취소 요청됨", phase: "canceling" });
  } catch (err) {
    resultBody.insertAdjacentHTML("afterbegin", `<div class="error-panel">${esc(err.message)}</div>`);
  }
}

function renderJobLoading(job) {
  const elapsed = submitTime ? Math.floor((Date.now() - submitTime) / 1000) : 0;
  const pct = Math.max(0, Math.min(100, Math.round(job.progress || 0)));
  const stage = job.message || job.phase || "처리 중";
  resultBody.innerHTML = `
    <div class="loading-panel">
      <div class="loading-stage"><div class="spinner"></div>${esc(stage)}</div>
      <div class="progress-track"><div class="progress-fill" style="width:${pct}%"></div></div>
      <div class="loading-stats">
        <div class="loading-stat">
          <div class="loading-stat-label">경과</div>
          <div class="loading-stat-value">${fmtDur(elapsed)}</div>
        </div>
        <div class="loading-stat">
          <div class="loading-stat-label">진행률</div>
          <div class="loading-stat-value">${pct}%</div>
        </div>
        <div class="loading-stat">
          <div class="loading-stat-label">단계</div>
          <div class="loading-stat-value" style="font-size:13px">${esc(job.phase || "-")}</div>
        </div>
      </div>
      <div class="loading-note">작업은 서버 백그라운드에서 계속 실행됩니다. 이 화면은 서버 상태를 주기적으로 확인합니다.</div>
      <button class="download-btn" id="cancel-job-btn" type="button" style="margin-top:14px;margin-bottom:0;color:var(--red);border-color:rgba(220,38,38,.25)">작업 취소</button>
    </div>`;
}
function seekVideo(time) {
  if (currentVideoEl) { currentVideoEl.currentTime = time; currentVideoEl.play(); }
}

function addBookmark(start, end, text) {
  const id = ++bookmarkIdCounter;
  bookmarks.push({ id, start, end, text, label: "" });
  const btn = resultBody.querySelector(`.seg-bookmark-btn[data-start="${start}"]`);
  if (btn) btn.classList.add("bookmarked");
  renderBookmarks();
}

function removeBookmark(id) {
  const bm = bookmarks.find(b => b.id === id);
  bookmarks = bookmarks.filter(b => b.id !== id);
  if (bm) {
    const btn = resultBody.querySelector(`.seg-bookmark-btn[data-start="${bm.start}"]`);
    if (btn) btn.classList.remove("bookmarked");
  }
  renderBookmarks();
}

function renderBookmarks() {
  const container = document.getElementById("bookmarks-list");
  if (!container) return;
  if (!bookmarks.length) {
    container.innerHTML = `<div class="bookmarks-empty">세그먼트의 🔖 버튼을<br>클릭해서 태그를 추가하세요</div>`;
    return;
  }
  container.innerHTML = bookmarks.map(bm => `
    <div class="bookmark-item">
      <div class="bookmark-item-top">
        <button class="bookmark-time-btn" data-time="${bm.start}">${fmtTime(bm.start)}</button>
        <input class="bookmark-label-input" type="text" placeholder="태그 이름..." value="${esc(bm.label)}" data-id="${bm.id}">
        <button class="bookmark-del-btn" data-del="${bm.id}">×</button>
      </div>
      <div class="bookmark-preview">${esc(bm.text)}</div>
    </div>
  `).join("");
}

function exportBookmarks() {
  if (!bookmarks.length) return;
  const rows = [["ID","Start(s)","End(s)","Label","Text"]];
  for (const bm of bookmarks) rows.push([bm.id, bm.start, bm.end, bm.label, bm.text]);
  const csv = rows.map(r => r.map(v => `"${String(v).replace(/"/g,'""')}"`).join(",")).join("\\n");
  const a = document.createElement("a");
  a.href = "data:text/csv;charset=utf-8," + encodeURIComponent(csv);
  a.download = "bookmarks.csv";
  a.click();
}

function setupVideoPlayer(videoEl) {
  currentVideoEl = videoEl;
  videoEl.addEventListener("timeupdate", () => {
    const t = videoEl.currentTime;
    const allSegs = resultBody.querySelectorAll(".segment[data-start]");
    let found = -1;
    allSegs.forEach((el, i) => {
      if (t >= parseFloat(el.dataset.start) && t < parseFloat(el.dataset.end)) found = i;
    });
    if (found !== activeSegIndex) {
      allSegs.forEach((el, i) => el.classList.toggle("active-seg", i === found));
      activeSegIndex = found;
      if (found >= 0) allSegs[found].scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  });
}

function buildTranscriptHtml(d, hasVideo) {
  if (!resultTranscriptToggle.checked) {
    return `<div><div class="section-heading">전사</div>
      <div class="empty">
        <div class="empty-text">전사 화면 표시가 꺼져 있습니다.</div>
        <div class="empty-sub">전체 전사는 JSON 열기에서 확인할 수 있습니다.</div>
      </div></div>`;
  }
  const segs = d.transcript_preview || [];
  let h = `<div><div class="section-heading">전사 전체 (${segs.length}개 구간)</div>`;
  if (segs.length) {
    h += `<div class="transcript-scroll">`;
    for (const s of segs) {
      const timeEl = hasVideo
        ? `<button class="seg-time-link" data-time="${s.start}">${fmtTime2(s.start)} → ${fmtTime2(s.end)}</button>`
        : `${fmtTime2(s.start)} → ${fmtTime2(s.end)}`;
      const bookmarkBtn = hasVideo
        ? `<button class="seg-bookmark-btn" data-start="${s.start}" data-end="${s.end}" data-text="${esc(s.text)}">🔖</button>`
        : "";
      h += `<div class="segment" data-start="${s.start}" data-end="${s.end}">
        <div class="seg-time">${timeEl}</div>
        <div class="seg-text">${esc(s.text)}</div>
        ${bookmarkBtn}
      </div>`;
    }
    h += `</div>`;
  } else {
    h += `<div class="empty"><div class="empty-text">표시할 segment가 없습니다.</div></div>`;
  }
  h += `</div>`;
  return h;
}

function renderResult(d, elapsedMs) {
  if (d.paths && d.paths.transcript) {
    jsonLink.href = d.transcript_url;
    jsonLink.classList.remove("hidden");
  }

  const timing = d.timing || {};
  const elapsedSec = timing.total_seconds != null ? Math.round(timing.total_seconds) : (elapsedMs != null ? Math.floor(elapsedMs / 1000) : null);
  const modeLabel = d.mode === "full_pipeline" ? "전체 분석" : "전사만";
  const hasVideo = !!d.video_url;

  if (d.align_warning) {
    resultBody.insertAdjacentHTML("afterbegin",
      `<div class="error-panel" style="background:#fffbeb;border-color:#fcd34d;color:#92400e;margin-bottom:12px">⚠️ ${esc(d.align_warning)}</div>`);
  }
  const langDisplay = (d.multilingual && d.languages && d.languages.length > 1)
    ? d.languages.map(l => `<span style="display:inline-block;background:var(--accent-light);color:var(--accent);border-radius:4px;padding:0 5px;font-size:12px;font-weight:700;margin-right:3px">${esc(l)}</span>`).join("")
    : esc(d.language || "—");

  let html = `<div class="stats-grid">
    <div class="stat-card"><div class="stat-label">언어</div><div class="stat-value c-accent" style="font-size:${d.multilingual ? "14px" : "19px"}">${langDisplay}</div></div>
    <div class="stat-card"><div class="stat-label">Segments</div><div class="stat-value">${d.segment_count ?? 0}</div></div>
    <div class="stat-card"><div class="stat-label">모드</div><div class="stat-value" style="font-size:15px">${modeLabel}</div></div>
    <div class="stat-card"><div class="stat-label">소요시간</div><div class="stat-value c-green">${elapsedSec != null ? fmtDur(elapsedSec) : "—"}</div></div>
  </div>`;

  if (hasVideo) {
    html += `<div class="video-section"><video class="video-player" id="result-video" controls src="${d.video_url}"></video></div>`;
  }

  let pipelineHtml = "";
  if (d.mode === "full_pipeline") {
    pipelineHtml += `<div class="summary-card">
      <div class="summary-title">${esc(d.lecture_title || "강의 요약")}</div>
      <div class="summary-text">${esc(d.overall_summary || "")}</div>
    </div>`;
    if (d.key_concepts && d.key_concepts.length) {
      pipelineHtml += `<div class="tags">${d.key_concepts.map(c => `<span class="tag">${esc(c)}</span>`).join("")}</div>`;
    }
    if (d.key_moments && d.key_moments.length) {
      pipelineHtml += `<div class="section-heading">핵심 구간</div><div class="moments-list">`;
      for (const m of d.key_moments) {
        const score = m.importance_score || 0;
        const timeEl = hasVideo
          ? `<button class="seg-time-link" data-time="${m.start}" style="font-size:13px;font-weight:700;color:var(--accent)">${fmtTime(m.start)}</button>`
          : fmtTime(m.start);
        pipelineHtml += `<div class="moment-card">
          <div class="moment-time">${timeEl}</div>
          <div class="moment-body">
            <div class="moment-title">${esc(m.title || "")}</div>
            <div class="moment-reason">${esc(m.reason || "")}</div>
          </div>
          <div class="score-badge" title="importance ${score.toFixed(2)}">${fmtStars(score)}</div>
        </div>`;
      }
      pipelineHtml += `</div>`;
    }
    if (d.report_download) {
      pipelineHtml += `<a href="${d.report_download}" class="download-btn">⬇ Markdown 보고서 다운로드</a>`;
    }
  }

  const transcriptHtml = buildTranscriptHtml(d, hasVideo);
  const bookmarksPanelHtml = `<div class="bookmarks-panel">
    <div class="bookmarks-panel-header">
      <span class="bookmarks-panel-title">태그 목록</span>
      <button class="bookmarks-export-btn" id="export-btn">CSV 내보내기</button>
    </div>
    <div class="bookmarks-list" id="bookmarks-list"></div>
  </div>`;

  if (hasVideo) {
    html += `<div class="result-main">${transcriptHtml}${bookmarksPanelHtml}</div>`;
    html += pipelineHtml;
  } else {
    html += pipelineHtml;
    html += transcriptHtml;
  }

  resultBody.innerHTML = html;

  renderBookmarks();
  for (const bm of bookmarks) {
    const btn = resultBody.querySelector(`.seg-bookmark-btn[data-start="${bm.start}"]`);
    if (btn) btn.classList.add("bookmarked");
  }

  const videoEl = document.getElementById("result-video");
  if (videoEl) setupVideoPlayer(videoEl);

  const exportBtn = document.getElementById("export-btn");
  if (exportBtn) exportBtn.addEventListener("click", exportBookmarks);
}

resultBody.addEventListener("click", (e) => {
  const cancelBtn = e.target.closest("#cancel-job-btn");
  if (cancelBtn) { cancelCurrentJob(); return; }
  const timeLink = e.target.closest(".seg-time-link");
  if (timeLink) { seekVideo(parseFloat(timeLink.dataset.time)); return; }
  const bmBtn = e.target.closest(".seg-bookmark-btn");
  if (bmBtn) {
    const start = parseFloat(bmBtn.dataset.start);
    const end = parseFloat(bmBtn.dataset.end);
    const text = bmBtn.dataset.text || "";
    const existing = bookmarks.find(b => b.start === start);
    if (existing) removeBookmark(existing.id);
    else addBookmark(start, end, text);
    return;
  }
  const timeBtn = e.target.closest(".bookmark-time-btn");
  if (timeBtn) { seekVideo(parseFloat(timeBtn.dataset.time)); return; }
  const delBtn = e.target.closest("[data-del]");
  if (delBtn) { removeBookmark(parseInt(delBtn.dataset.del, 10)); return; }
});

resultBody.addEventListener("input", (e) => {
  const input = e.target.closest(".bookmark-label-input");
  if (input) {
    const id = parseInt(input.dataset.id, 10);
    const bm = bookmarks.find(b => b.id === id);
    if (bm) bm.label = input.value;
  }
});

function fmtTime(sec) {
  if (typeof sec !== "number") return "—";
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = Math.floor(sec % 60);
  return h > 0 ? `${pad(h)}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}
function fmtTime2(sec) {
  if (typeof sec !== "number") return "—";
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = (sec % 60).toFixed(1);
  return h > 0 ? `${pad(h)}:${pad(m)}:${String(s).padStart(4,"0")}` : `${pad(m)}:${String(s).padStart(4,"0")}`;
}
function fmtSeconds(sec) {
  if (typeof sec !== "number") return "-";
  const rounded = Math.round(sec);
  const h = Math.floor(rounded / 3600), m = Math.floor((rounded % 3600) / 60), s = rounded % 60;
  if (h > 0) return `${h}시간 ${m}분 ${s}초`;
  if (m > 0) return `${m}분 ${s}초`;
  return `${s}초`;
}
function fmtDur(sec) { const m = Math.floor(sec/60), s = sec%60; return m > 0 ? `${m}분 ${String(s).padStart(2,"0")}초` : `${s}초`; }
function fmtStars(score) {
  const filled = Math.max(0, Math.min(5, Math.round((Number(score) || 0) * 5)));
  return `<span class="star-filled">${"★".repeat(filled)}</span><span class="star-empty">${"★".repeat(5 - filled)}</span>`;
}
function pad(n) { return String(n).padStart(2, "0"); }
function esc(v) { return String(v).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#039;"); }
</script>
</body>
</html>
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Tilon Lecture AI web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    return parser


class KeepaliveHTTPServer(ThreadingHTTPServer):
    """장시간 처리 요청에서 브라우저 NetworkError를 막기 위해
    각 연결 소켓에 TCP keepalive를 적용한다."""

    def get_request(self):
        conn, addr = super().get_request()
        try:
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 30)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 10)
        except OSError:
            pass
        return conn, addr


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    ensure_runtime_environment()
    server = KeepaliveHTTPServer((args.host, args.port), LectureAIHandler)
    logger.info("Tilon Lecture AI UI: http://%s:%s", args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
