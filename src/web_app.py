from __future__ import annotations

import argparse
import warnings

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

from ffmpeg_utils import find_ffmpeg_dir
from main import run_transcribe_phase, run_analyze_phase


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
INPUT_DIR = DATA_DIR / "input"
AUDIO_DIR = DATA_DIR / "audio"
OUTPUT_DIR = DATA_DIR / "output"
CACHE_DIR = DATA_DIR / "cache"

MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024


def ensure_runtime_environment() -> None:
    ffmpeg_dir = find_ffmpeg_dir()
    if ffmpeg_dir:
        path_parts = os.environ.get("PATH", "").split(os.pathsep)
        if ffmpeg_dir not in path_parts:
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")

    os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
    os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))

    for directory in (INPUT_DIR, AUDIO_DIR, OUTPUT_DIR, CACHE_DIR):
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


def field_value(form: cgi.FieldStorage, name: str, default: str = "") -> str:
    if name not in form:
        return default
    item = form[name]
    if isinstance(item, list):
        item = item[0]
    return str(getattr(item, "value", default))


class LectureAIHandler(BaseHTTPRequestHandler):
    server_version = "lecture-ai/0.2"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)

        if parsed.path == "/":
            self.send_html(INDEX_HTML)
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
        if self.path != "/run":
            self.send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)
            return
        try:
            self._handle_run()
        except Exception as exc:
            self.send_json(
                {"ok": False, "error": str(exc), "trace": traceback.format_exc(limit=8)},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def _handle_run(self) -> None:
        request_started = time.perf_counter()
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length > MAX_UPLOAD_BYTES:
            self.send_json({"ok": False, "error": "Upload is larger than 2GB."}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return

        form = cgi.FieldStorage(
            fp=self.rfile,
            headers=self.headers,
            environ={
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                "CONTENT_LENGTH": str(content_length),
            },
        )

        # Transcription settings
        model_name = field_value(form, "model", "small")
        language = field_value(form, "language", "ko").strip() or None
        batch_size = int(field_value(form, "batch_size", "4") or "4")
        accuracy = field_value(form, "accuracy", "balanced")
        initial_prompt = field_value(form, "initial_prompt", "").strip() or None
        hotwords = field_value(form, "hotwords", "").strip() or None
        enhance_audio = field_value(form, "enhance_audio", "") == "on"
        full_pipeline = field_value(form, "full_pipeline", "") == "on"
        openai_model = field_value(form, "openai_model", "gpt-4o-mini")

        input_url = field_value(form, "input_url", "").strip()
        upload = form["video_file"] if "video_file" in form else None

        if input_url:
            stem = unique_stem("url_video")
            download_path = INPUT_DIR / f"{stem}.mp4"
            video_path = None
        elif upload is not None and getattr(upload, "filename", ""):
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
            self.send_json({"ok": False, "error": "파일을 업로드하거나 URL을 입력하세요."}, HTTPStatus.BAD_REQUEST)
            return

        audio_path = AUDIO_DIR / f"{stem}.wav"
        transcript_path = OUTPUT_DIR / f"{stem}_transcript.json"
        chunks_path = OUTPUT_DIR / f"{stem}_chunks.json"
        analysis_path = OUTPUT_DIR / f"{stem}_analysis.json"
        summary_path = OUTPUT_DIR / f"{stem}_summary.json"
        report_path = OUTPUT_DIR / f"{stem}_report.md"

        # Phase 1: Transcription
        transcribe_started = time.perf_counter()
        run_transcribe_phase(
            video_path=video_path,
            audio_path=audio_path,
            transcript_path=transcript_path,
            model_name=model_name,
            language=language,
            batch_size=batch_size,
            input_url=input_url or None,
            download_path=download_path,
            accuracy=accuracy,
            initial_prompt=initial_prompt,
            hotwords=hotwords,
            enhance_audio=enhance_audio,
            keep_media=False,
        )
        transcribe_seconds = time.perf_counter() - transcribe_started

        transcript_data = read_json(transcript_path)
        segments = transcript_data.get("segments", [])
        response_payload: dict = {
            "ok": True,
            "mode": "transcribe_only",
            "paths": {"transcript": str(transcript_path.relative_to(ROOT_DIR))},
            "transcript_url": f"/result?file={html.escape(transcript_path.name)}",
            "transcript_preview": [
                {"start": s.get("start"), "end": s.get("end"), "text": str(s.get("text", "")).strip()}
                for s in segments
            ],
            "segment_count": len(segments),
            "language": transcript_data.get("language"),
            "timing": {
                "transcribe_seconds": round(transcribe_seconds, 1),
                "analysis_seconds": None,
                "total_seconds": None,
            },
        }

        # Phase 2-5: Full analysis
        if full_pipeline:
            if not os.environ.get("OPENAI_API_KEY"):
                self.send_json({"ok": False, "error": "OPENAI_API_KEY가 설정되지 않았습니다."}, HTTPStatus.BAD_REQUEST)
                return

            analysis_started = time.perf_counter()
            run_analyze_phase(
                transcript_path=transcript_path,
                chunks_path=chunks_path,
                analysis_path=analysis_path,
                summary_path=summary_path,
                report_path=report_path,
                openai_model=openai_model,
            )
            analysis_seconds = time.perf_counter() - analysis_started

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

        response_payload["timing"]["total_seconds"] = round(time.perf_counter() - request_started, 1)

        self.send_json(response_payload)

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

    def log_message(self, format: str, *args: object) -> None:
        print(f"[web] {self.address_string()} - {format % args}")


INDEX_HTML = """<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>lecture-ai 테스트</title>
  <style>
    :root {
      --ink: #1e2329; --muted: #64707d; --line: #d9dee5;
      --panel: #ffffff; --page: #f4f6f8;
      --accent: #0d7f7a; --accent-dark: #095c58; --error: #a43131;
      --star: #c9860a;
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--page); color: var(--ink); font-family: Arial, "Malgun Gothic", sans-serif; font-size: 15px; }
    main { max-width: 1100px; margin: 0 auto; padding: 32px 20px; }
    header { display: flex; align-items: end; justify-content: space-between; gap: 16px; margin-bottom: 20px; }
    h1 { margin: 0; font-size: 28px; font-weight: 700; }
    h2 { margin: 0 0 12px; font-size: 18px; }
    h3 { margin: 16px 0 8px; font-size: 15px; }
    .status { min-height: 22px; color: var(--muted); text-align: right; }
    .workspace { display: grid; grid-template-columns: minmax(320px, 400px) 1fr; gap: 18px; align-items: start; }
    .card { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 18px; }
    .results { min-height: 430px; }
    label { display: block; margin-bottom: 8px; color: #313941; font-weight: 700; }
    input, select, textarea { width: 100%; min-height: 42px; border: 1px solid var(--line); border-radius: 6px; padding: 9px 10px; color: var(--ink); background: #fff; font: inherit; }
    input[type="file"] { padding: 8px; }
    textarea { min-height: 72px; resize: vertical; }
    .field { margin-bottom: 16px; }
    .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .row3 { display: grid; grid-template-columns: 1fr 1fr 90px; gap: 10px; }
    .check-row { display: flex; align-items: center; gap: 8px; font-weight: 700; color: #313941; }
    .check-row input[type="checkbox"] { width: auto; min-height: 0; }
    .divider { border: none; border-top: 1px solid var(--line); margin: 16px 0; }
    button { width: 100%; min-height: 44px; border: 0; border-radius: 6px; background: var(--accent); color: #fff; font: inherit; font-weight: 700; cursor: pointer; }
    button:hover { background: var(--accent-dark); }
    button:disabled { cursor: wait; opacity: 0.65; }
    .hint { margin-top: 6px; color: var(--muted); font-size: 13px; line-height: 1.4; }
    .hidden { display: none !important; }
    .result-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 12px; }
    .btn-sm { display: inline-block; padding: 6px 14px; border-radius: 6px; background: var(--accent); color: #fff; font-size: 13px; font-weight: 700; text-decoration: none; cursor: pointer; }
    .meta { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin-bottom: 14px; }
    .metric { border: 1px solid var(--line); border-radius: 6px; padding: 10px; background: #fbfcfd; }
    .metric span { display: block; color: var(--muted); font-size: 12px; margin-bottom: 5px; }
    .segment { border: 1px solid var(--line); border-radius: 6px; padding: 10px; background: #fff; line-height: 1.45; margin-bottom: 8px; }
    .time { color: var(--muted); font-size: 12px; margin-bottom: 4px; }
    .summary-box { background: #f0f9f8; border: 1px solid #b8e0dd; border-radius: 6px; padding: 14px; margin-bottom: 14px; line-height: 1.6; }
    .tags { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
    .tag { background: #e8f5f4; border: 1px solid #b8e0dd; border-radius: 999px; padding: 3px 10px; font-size: 13px; color: var(--accent-dark); }
    table { width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 14px; }
    th { background: #f4f6f8; text-align: left; padding: 8px 10px; border-bottom: 2px solid var(--line); font-size: 12px; color: var(--muted); }
    td { padding: 8px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
    .star { color: var(--star); }
    .score-bar { display: inline-block; width: 48px; height: 6px; border-radius: 999px; background: #dce3ea; vertical-align: middle; margin-left: 6px; }
    .score-fill { height: 100%; border-radius: inherit; background: var(--accent); }
    .progress { height: 10px; overflow: hidden; border-radius: 999px; background: #dce3ea; }
    .progress-bar { width: 8%; height: 100%; border-radius: inherit; background: var(--accent); transition: width 0.45s ease; }
    .loading-panel { border: 1px solid var(--line); border-radius: 6px; padding: 14px; background: #fbfcfd; }
    .loading-title { margin-bottom: 10px; font-weight: 700; }
    .loading-meta { display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 8px; margin-top: 12px; }
    .loading-note { margin-top: 12px; color: var(--muted); font-size: 13px; line-height: 1.45; }
    .error { color: var(--error); white-space: pre-wrap; }
    pre { max-height: 200px; overflow: auto; margin: 0; border: 1px solid var(--line); border-radius: 6px; padding: 12px; background: #111820; color: #edf4f4; font-size: 12px; line-height: 1.45; white-space: pre-wrap; }
    .transcript-scroll { max-height: 520px; overflow-y: auto; display: grid; gap: 8px; padding-right: 4px; }
    @media (max-width: 820px) { header, .workspace { display: block; } .status { text-align: left; margin-top: 8px; } .card { margin-bottom: 14px; } .row2, .row3, .meta, .loading-meta { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
<main>
  <header>
    <h1>lecture-ai 테스트</h1>
    <div id="status" class="status">대기 중</div>
  </header>

  <div class="workspace">
    <form id="run-form" class="card">
      <div class="field">
        <label for="video_file">파일 업로드</label>
        <input id="video_file" name="video_file" type="file" accept="video/*,.mp4,.mov,.mkv,.webm">
      </div>

      <div class="field">
        <label for="input_url">영상 URL</label>
        <input id="input_url" name="input_url" type="url" placeholder="https://www.youtube.com/watch?v=...">
        <div class="hint">파일과 URL 둘 다 있으면 URL 우선</div>
      </div>

      <div class="field row3">
        <div>
          <label for="model">Whisper 모델</label>
          <select id="model" name="model">
            <option value="tiny">tiny</option>
            <option value="base">base</option>
            <option value="small" selected>small</option>
            <option value="medium">medium</option>
            <option value="large-v3">large-v3</option>
          </select>
        </div>
        <div>
          <label for="language">언어</label>
          <select id="language" name="language">
            <option value="ko">ko</option>
            <option value="en">en</option>
            <option value="">자동</option>
          </select>
        </div>
        <div>
          <label for="batch_size">배치</label>
          <input id="batch_size" name="batch_size" type="number" min="1" max="64" value="4">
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

      <div class="field">
        <label for="hotwords">전문용어 힌트</label>
        <textarea id="hotwords" name="hotwords" placeholder="예: CNN, Transformer, PyTorch"></textarea>
      </div>

      <div class="field">
        <label for="initial_prompt">문맥 프롬프트</label>
        <textarea id="initial_prompt" name="initial_prompt" placeholder="예: 이 음성은 한국어 AI 강의입니다."></textarea>
      </div>

      <div class="field">
        <label class="check-row">
          <input id="enhance_audio" name="enhance_audio" type="checkbox" checked>
          오디오 보정 적용
        </label>
      </div>

      <hr class="divider">

      <div class="field">
        <label class="check-row">
          <input id="full_pipeline" name="full_pipeline" type="checkbox">
          전체 분석 실행 (LLM 요약 포함)
        </label>
        <div class="hint">체크하면 전사 후 자동으로 청킹 → GPT 분석 → 요약 → MD 보고서까지 생성합니다.</div>
      </div>

      <div id="llm-options" class="field hidden">
        <label for="openai_model">OpenAI 모델</label>
        <select id="openai_model" name="openai_model">
          <option value="gpt-4o-mini" selected>gpt-4o-mini (빠름 / 저비용)</option>
          <option value="gpt-4o">gpt-4o (고품질)</option>
        </select>
      </div>

      <button id="submit-btn" type="submit">실행</button>
    </form>

    <section class="card results">
      <div class="result-head">
        <h2>결과</h2>
        <a id="json-link" href="#" target="_blank" class="btn-sm hidden">JSON 열기</a>
      </div>
      <div id="result-body">
        <div class="hint">영상 파일을 업로드하거나 URL을 입력하고 실행하면 결과가 여기에 표시됩니다.</div>
      </div>
    </section>
  </div>
</main>

<script>
const form = document.querySelector("#run-form");
const btn = document.querySelector("#submit-btn");
const statusBox = document.querySelector("#status");
const resultBody = document.querySelector("#result-body");
const jsonLink = document.querySelector("#json-link");
const videoInput = document.querySelector("#video_file");
const inputUrl = document.querySelector("#input_url");
const modelSel = document.querySelector("#model");
const accuracySel = document.querySelector("#accuracy");
const fullPipelineCb = document.querySelector("#full_pipeline");
const llmOptions = document.querySelector("#llm-options");
let videoDuration = null;

videoInput.addEventListener("change", () => {
  videoDuration = null;
  const file = videoInput.files && videoInput.files[0];
  if (!file) return;
  const vid = document.createElement("video");
  const url = URL.createObjectURL(file);
  vid.preload = "metadata";
  vid.onloadedmetadata = () => { videoDuration = isFinite(vid.duration) ? vid.duration : null; URL.revokeObjectURL(url); };
  vid.onerror = () => URL.revokeObjectURL(url);
  vid.src = url;
});

fullPipelineCb.addEventListener("change", () => {
  llmOptions.classList.toggle("hidden", !fullPipelineCb.checked);
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  btn.disabled = true;
  jsonLink.classList.add("hidden");
  statusBox.textContent = "처리 중...";
  const isFull = fullPipelineCb.checked;
  const timer = startLoading(isFull);

  try {
    const resp = await fetch("/run", { method: "POST", body: new FormData(form) });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "실행 실패");
    renderResult(data);
    statusBox.textContent = "완료";
  } catch (err) {
    statusBox.textContent = "오류";
    resultBody.innerHTML = `<div class="error">${esc(err.message)}</div>`;
  } finally {
    clearInterval(timer);
    btn.disabled = false;
  }
});

function startLoading(isFull) {
  const start = Date.now();
  const modelFactor = { tiny: 0.35, base: 0.6, small: 1.0, medium: 1.8, "large-v3": 3.2 }[modelSel.value] || 1.0;
  const accFactor = { fast: 0.75, balanced: 1.0, accurate: 1.35 }[accuracySel.value] || 1.0;
  const hasUrl = inputUrl.value.trim().length > 0;
  const baseSec = videoDuration ? Math.max(45, Math.round(videoDuration * modelFactor * accFactor + 30)) : null;
  const totalSec = baseSec ? (isFull ? baseSec + Math.round(baseSec * 0.4) : baseSec) : null;

  function update() {
    const elapsed = Math.floor((Date.now() - start) / 1000);
    const pct = totalSec ? Math.min(95, Math.round((elapsed / totalSec) * 100)) : Math.min(88, 12 + elapsed * 2);
    const rem = totalSec ? Math.max(0, totalSec - elapsed) : null;
    const stage = getStage(pct, hasUrl, isFull);
    resultBody.innerHTML = `
      <div class="loading-panel">
        <div class="loading-title">${stage}</div>
        <div class="progress"><div class="progress-bar" style="width:${pct}%"></div></div>
        <div class="loading-meta">
          <div class="metric"><span>경과 시간</span>${fmtDur(elapsed)}</div>
          <div class="metric"><span>예상 남은 시간</span>${rem === null ? "계산 중" : fmtDur(rem)}</div>
          <div class="metric"><span>진행률</span>${totalSec ? pct + "%" : "처리 중"}</div>
        </div>
        <div class="loading-note">첫 실행 또는 새 모델 선택 시 모델 다운로드로 더 오래 걸릴 수 있습니다.</div>
      </div>`;
  }
  update();
  return setInterval(update, 1000);
}

function getStage(pct, hasUrl, isFull) {
  if (hasUrl && pct < 20) return "영상 다운로드 중";
  if (pct < 35) return "오디오 추출 및 보정 중";
  if (pct < 80) return "WhisperX 전사 실행 중 (GPU)";
  if (!isFull || pct < 85) return "타임스탬프 정렬 및 저장 중";
  if (pct < 90) return "청크 분리 및 LLM 분석 중";
  return "강의 요약 및 보고서 생성 중";
}

function renderResult(d) {
  if (d.paths && d.paths.transcript) {
    jsonLink.href = d.transcript_url;
    jsonLink.classList.remove("hidden");
  }

  let html = "";
  const timing = d.timing || {};

  // Meta row
  html += `<div class="meta">
    <div class="metric"><span>언어</span>${esc(d.language || "-")}</div>
    <div class="metric"><span>Segments</span>${d.segment_count ?? 0}</div>
    <div class="metric"><span>모드</span>${d.mode === "full_pipeline" ? "전체 분석" : "전사만"}</div>
  </div>`;

  html += `<div class="meta">
    <div class="metric"><span>전사 시간</span>${fmtSeconds(timing.transcribe_seconds)}</div>
    <div class="metric"><span>분석 시간</span>${fmtSeconds(timing.analysis_seconds)}</div>
    <div class="metric"><span>전체 시간</span>${fmtSeconds(timing.total_seconds)}</div>
  </div>`;

  if (d.mode === "full_pipeline") {
    // Lecture title + summary
    html += `<div class="summary-box"><strong>${esc(d.lecture_title || "강의 요약")}</strong><br><br>${esc(d.overall_summary || "")}</div>`;

    // Key concepts
    if (d.key_concepts && d.key_concepts.length) {
      html += `<div class="tags">${d.key_concepts.map(c => `<span class="tag">${esc(c)}</span>`).join("")}</div>`;
    }

    // Key moments table
    if (d.key_moments && d.key_moments.length) {
      html += `<h3>핵심 구간</h3><table>
        <thead><tr><th>시간</th><th>제목</th><th>중요도</th><th>설명</th></tr></thead><tbody>`;
      for (const m of d.key_moments) {
        const t = fmtTime(m.start);
        const score = m.importance_score || 0;
        const bar = `<span class="score-bar"><span class="score-fill" style="width:${Math.round(score*100)}%"></span></span>`;
        html += `<tr>
          <td><code>${t}</code></td>
          <td><span class="star">⭐</span> ${esc(m.title || "")}</td>
          <td>${score.toFixed(2)}${bar}</td>
          <td>${esc(m.reason || "")}</td>
        </tr>`;
      }
      html += `</tbody></table>`;
    }

    // Download report
    if (d.report_download) {
      html += `<div style="margin-bottom:14px"><a href="${d.report_download}" class="btn-sm">📄 Markdown 보고서 다운로드</a></div>`;
    }
  }

  // Full transcript
  const segs = d.transcript_preview || [];
  html += `<h3>전사 전체 (${segs.length}개 구간)</h3>`;
  if (segs.length) {
    html += `<div class="transcript-scroll">`;
    for (const s of segs) {
      html += `<div class="segment"><div class="time">${fmtTime2(s.start)} ~ ${fmtTime2(s.end)}</div><div>${esc(s.text)}</div></div>`;
    }
    html += `</div>`;
  } else {
    html += `<div class="hint">표시할 segment가 없습니다.</div>`;
  }

  resultBody.innerHTML = html;
}

function fmtTime(sec) {
  if (typeof sec !== "number") return "-";
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = Math.floor(sec % 60);
  return h > 0 ? `${pad(h)}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}
function fmtTime2(sec) {
  if (typeof sec !== "number") return "-";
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
function pad(n) { return String(n).padStart(2, "0"); }
function esc(v) { return String(v).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#039;"); }
</script>
</body>
</html>
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the lecture-ai web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ensure_runtime_environment()
    server = ThreadingHTTPServer((args.host, args.port), LectureAIHandler)
    print(f"lecture-ai UI: http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
