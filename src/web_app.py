from __future__ import annotations

import argparse
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning, module="cgi")

import cgi
import html
import json
import os
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ffmpeg_utils import find_ffmpeg_dir
from main import run_pipeline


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
    allowed = []
    for char in cleaned:
        if char.isalnum() or char in {".", "-", "_"}:
            allowed.append(char)
    result = "".join(allowed).strip("._")
    return result or default


def unique_stem(source: str) -> str:
    stem = Path(source).stem or "lecture"
    return f"{safe_name(stem, 'lecture')}_{int(time.time())}"


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def summarize_result(result: dict) -> dict:
    segments = result.get("segments", [])
    preview = []
    for segment in segments[:8]:
        preview.append(
            {
                "start": segment.get("start"),
                "end": segment.get("end"),
                "text": str(segment.get("text", "")).strip(),
            }
        )
    return {
        "language": result.get("language"),
        "segment_count": len(segments),
        "settings": result.get("settings", {}),
        "preview": preview,
    }


class LectureAIHandler(BaseHTTPRequestHandler):
    server_version = "lecture-ai-ui/0.1"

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

        self.send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path != "/run":
            self.send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)
            return

        try:
            self.run_transcription()
        except Exception as exc:
            self.send_json(
                {
                    "ok": False,
                    "error": str(exc),
                    "trace": traceback.format_exc(limit=8),
                },
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def run_transcription(self) -> None:
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length > MAX_UPLOAD_BYTES:
            self.send_json(
                {"ok": False, "error": "Upload is larger than 2GB."},
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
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

        model_name = field_value(form, "model", "small")
        language = field_value(form, "language", "ko").strip() or None
        batch_size = int(field_value(form, "batch_size", "4") or "4")
        accuracy = field_value(form, "accuracy", "balanced")
        initial_prompt = field_value(form, "initial_prompt", "").strip() or None
        hotwords = field_value(form, "hotwords", "").strip() or None
        enhance_audio = field_value(form, "enhance_audio", "") == "on"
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
            with video_path.open("wb") as file:
                while True:
                    chunk = upload.file.read(1024 * 1024)
                    if not chunk:
                        break
                    file.write(chunk)
            download_path = INPUT_DIR / f"{stem}.mp4"
        else:
            self.send_json(
                {"ok": False, "error": "Upload a video file or enter a video URL."},
                HTTPStatus.BAD_REQUEST,
            )
            return

        audio_path = AUDIO_DIR / f"{stem}.wav"
        output_path = OUTPUT_DIR / f"{stem}.json"

        result_path = run_pipeline(
            video_path=video_path,
            audio_path=audio_path,
            output_path=output_path,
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

        result = read_json(result_path)
        self.send_json(
            {
                "ok": True,
                "paths": {
                    "json": str(result_path.relative_to(ROOT_DIR)),
                },
                "storage": result.get("storage", {}),
                "summary": summarize_result(result),
                "result_url": f"/result?file={html.escape(result_path.name)}",
            }
        )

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


def field_value(form: cgi.FieldStorage, name: str, default: str = "") -> str:
    if name not in form:
        return default
    item = form[name]
    if isinstance(item, list):
        item = item[0]
    value = getattr(item, "value", default)
    return str(value)


INDEX_HTML = """<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>강의 전사 테스트</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #1e2329;
      --muted: #64707d;
      --line: #d9dee5;
      --panel: #ffffff;
      --page: #f4f6f8;
      --accent: #0d7f7a;
      --accent-dark: #095c58;
      --error: #a43131;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      background: var(--page);
      color: var(--ink);
      font-family: Arial, "Malgun Gothic", sans-serif;
      font-size: 15px;
    }

    main {
      max-width: 1040px;
      margin: 0 auto;
      padding: 32px 20px;
    }

    header {
      display: flex;
      align-items: end;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 20px;
    }

    h1 {
      margin: 0;
      font-size: 28px;
      font-weight: 700;
    }

    .status {
      min-height: 22px;
      color: var(--muted);
      text-align: right;
    }

    .workspace {
      display: grid;
      grid-template-columns: minmax(320px, 420px) 1fr;
      gap: 18px;
      align-items: start;
    }

    form, .results {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px;
    }

    label {
      display: block;
      margin-bottom: 8px;
      color: #313941;
      font-weight: 700;
    }

    input, select, textarea {
      width: 100%;
      min-height: 42px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 9px 10px;
      color: var(--ink);
      background: #fff;
      font: inherit;
    }

    input[type="file"] {
      padding: 8px;
    }

    textarea {
      min-height: 76px;
      resize: vertical;
    }

    .field {
      margin-bottom: 16px;
    }

    .row {
      display: grid;
      grid-template-columns: 1fr 1fr 96px;
      gap: 10px;
    }

    .check {
      display: flex;
      align-items: center;
      gap: 8px;
      color: #313941;
      font-weight: 700;
    }

    .check input {
      width: auto;
      min-height: 0;
    }

    button {
      width: 100%;
      min-height: 44px;
      border: 0;
      border-radius: 6px;
      background: var(--accent);
      color: #fff;
      font: inherit;
      font-weight: 700;
      cursor: pointer;
    }

    button:hover { background: var(--accent-dark); }
    button:disabled { cursor: wait; opacity: 0.65; }

    .hint {
      margin-top: 6px;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.4;
    }

    .results {
      min-height: 430px;
    }

    .result-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
    }

    h2 {
      margin: 0;
      font-size: 18px;
    }

    .meta {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
      margin-bottom: 14px;
    }

    .metric {
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 10px;
      background: #fbfcfd;
    }

    .metric span {
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 5px;
    }

    .segments {
      display: grid;
      gap: 8px;
      margin-bottom: 14px;
    }

    .loading-panel {
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 14px;
      background: #fbfcfd;
    }

    .loading-title {
      margin-bottom: 10px;
      font-weight: 700;
    }

    .progress {
      height: 10px;
      overflow: hidden;
      border-radius: 999px;
      background: #dce3ea;
    }

    .progress-bar {
      width: 8%;
      height: 100%;
      border-radius: inherit;
      background: var(--accent);
      transition: width 0.45s ease;
    }

    .loading-meta {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
      margin-top: 12px;
    }

    .loading-note {
      margin-top: 12px;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.45;
    }

    .segment {
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 10px;
      background: #fff;
      line-height: 1.45;
    }

    .time {
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 4px;
    }

    pre {
      max-height: 260px;
      overflow: auto;
      margin: 0;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 12px;
      background: #111820;
      color: #edf4f4;
      font-size: 12px;
      line-height: 1.45;
      white-space: pre-wrap;
    }

    .error {
      color: var(--error);
      white-space: pre-wrap;
    }

    @media (max-width: 820px) {
      header, .workspace { display: block; }
      .status { text-align: left; margin-top: 8px; }
      form { margin-bottom: 14px; }
      .row, .meta, .loading-meta { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>강의 전사 테스트</h1>
      <div id="status" class="status">대기 중</div>
    </header>

    <div class="workspace">
      <form id="run-form">
        <div class="field">
          <label for="video_file">파일 업로드</label>
          <input id="video_file" name="video_file" type="file" accept="video/*,.mp4,.mov,.mkv,.webm">
          <div class="hint">파일과 URL을 둘 다 넣으면 URL을 우선 사용합니다.</div>
        </div>

        <div class="field">
          <label for="input_url">영상 URL</label>
          <input id="input_url" name="input_url" type="url" placeholder="https://www.youtube.com/watch?v=...">
        </div>

        <div class="field row">
          <div>
            <label for="model">모델</label>
            <select id="model" name="model">
              <option value="tiny">tiny - 빠름</option>
              <option value="base">base - 기본</option>
              <option value="small" selected>small - 권장</option>
              <option value="medium">medium - 정확도 높음</option>
              <option value="large-v3">large-v3 - 최고 정확도</option>
            </select>
          </div>
          <div>
            <label for="language">언어</label>
            <select id="language" name="language">
              <option value="ko">ko</option>
              <option value="en">en</option>
              <option value="">자동 감지</option>
            </select>
          </div>
          <div>
            <label for="batch_size">배치</label>
            <input id="batch_size" name="batch_size" type="number" min="1" max="64" value="4">
          </div>
        </div>

        <div class="field">
          <label for="accuracy">정확도 설정</label>
          <select id="accuracy" name="accuracy">
            <option value="balanced" selected>균형</option>
            <option value="accurate">정확도 우선</option>
            <option value="fast">속도 우선</option>
          </select>
          <div class="hint">정확도 우선은 더 느리지만 발화 감지와 문장 인식을 더 꼼꼼하게 처리합니다.</div>
        </div>

        <div class="field">
          <label for="hotwords">전문용어 힌트</label>
          <textarea id="hotwords" name="hotwords" placeholder="예: CNN, Transformer, WhisperX, PyTorch"></textarea>
        </div>

        <div class="field">
          <label for="initial_prompt">문맥 프롬프트</label>
          <textarea id="initial_prompt" name="initial_prompt" placeholder="예: 이 음성은 한국어 인공지능 강의입니다. 영어 약어와 기술 용어를 그대로 전사합니다."></textarea>
        </div>

        <div class="field">
          <label class="check">
            <input id="enhance_audio" name="enhance_audio" type="checkbox" checked>
            전사용 오디오 보정 적용
          </label>
        </div>
        <button id="submit-button" type="submit">실행</button>
      </form>

      <section class="results">
        <div class="result-head">
          <h2>결과</h2>
          <a id="json-link" href="#" target="_blank" hidden>JSON 열기</a>
        </div>
        <div id="result-body">
          <div class="hint">업로드하거나 URL을 입력하고 실행하면 결과가 여기에 표시됩니다.</div>
        </div>
      </section>
    </div>
  </main>

  <script>
    const form = document.querySelector("#run-form");
    const button = document.querySelector("#submit-button");
    const statusBox = document.querySelector("#status");
    const resultBody = document.querySelector("#result-body");
    const jsonLink = document.querySelector("#json-link");
    const videoInput = document.querySelector("#video_file");
    const inputUrl = document.querySelector("#input_url");
    const modelSelect = document.querySelector("#model");
    const accuracySelect = document.querySelector("#accuracy");
    let selectedVideoDuration = null;

    videoInput.addEventListener("change", () => {
      selectedVideoDuration = null;
      const file = videoInput.files && videoInput.files[0];
      if (!file) return;

      const video = document.createElement("video");
      const objectUrl = URL.createObjectURL(file);
      video.preload = "metadata";
      video.onloadedmetadata = () => {
        selectedVideoDuration = Number.isFinite(video.duration) ? video.duration : null;
        URL.revokeObjectURL(objectUrl);
      };
      video.onerror = () => URL.revokeObjectURL(objectUrl);
      video.src = objectUrl;
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      button.disabled = true;
      statusBox.textContent = "처리 중";
      jsonLink.hidden = true;
      const loadingTimer = startLoadingView(buildEstimate());

      try {
        const response = await fetch("/run", {
          method: "POST",
          body: new FormData(form),
        });
        const payload = await response.json();
        if (!response.ok || !payload.ok) {
          throw new Error(payload.error || "실행에 실패했습니다.");
        }
        renderResult(payload);
        statusBox.textContent = "완료";
      } catch (error) {
        statusBox.textContent = "오류";
        resultBody.innerHTML = `<div class="error">${escapeHtml(error.message)}</div>`;
      } finally {
        clearInterval(loadingTimer);
        button.disabled = false;
      }
    });

    function buildEstimate() {
      const hasUrl = inputUrl.value.trim().length > 0;
      const duration = hasUrl ? null : selectedVideoDuration;
      const modelFactor = {
        tiny: 0.35,
        base: 0.6,
        small: 1.0,
        medium: 1.8,
        "large-v3": 3.2,
      }[modelSelect.value] || 1.0;
      const accuracyFactor = {
        fast: 0.75,
        balanced: 1.0,
        accurate: 1.35,
      }[accuracySelect.value] || 1.0;

      if (!duration) {
        return { totalSeconds: null, hasUrl };
      }

      const totalSeconds = Math.max(45, Math.round(duration * modelFactor * accuracyFactor + 30));
      return { totalSeconds, hasUrl };
    }

    function startLoadingView(estimate) {
      const startedAt = Date.now();

      function update() {
        const elapsed = Math.floor((Date.now() - startedAt) / 1000);
        const total = estimate.totalSeconds;
        const percent = total ? Math.min(95, Math.round((elapsed / total) * 100)) : Math.min(88, 12 + elapsed * 2);
        const remaining = total ? Math.max(0, total - elapsed) : null;
        const stage = currentStage(percent, estimate.hasUrl);

        resultBody.innerHTML = `
          <div class="loading-panel">
            <div class="loading-title">${stage}</div>
            <div class="progress" aria-label="처리 진행률">
              <div class="progress-bar" style="width: ${percent}%"></div>
            </div>
            <div class="loading-meta">
              <div class="metric"><span>경과 시간</span>${formatDuration(elapsed)}</div>
              <div class="metric"><span>예상 남은 시간</span>${remaining === null ? "계산 중" : formatDuration(remaining)}</div>
              <div class="metric"><span>예상 진행률</span>${total ? `${percent}%` : "대략 처리 중"}</div>
            </div>
            <div class="loading-note">첫 실행이거나 새 모델을 선택한 경우 모델 다운로드 때문에 예상보다 오래 걸릴 수 있습니다.</div>
          </div>
        `;
      }

      update();
      return setInterval(update, 1000);
    }

    function currentStage(percent, hasUrl) {
      if (hasUrl && percent < 25) return "영상 다운로드 및 준비 중";
      if (percent < 20) return "업로드 파일 확인 및 오디오 추출 준비 중";
      if (percent < 40) return "오디오 보정 및 변환 중";
      if (percent < 85) return "WhisperX 전사 실행 중";
      return "타임스탬프 정렬 및 JSON 저장 중";
    }

    function renderResult(payload) {
      const summary = payload.summary || {};
      const paths = payload.paths || {};
      const storage = payload.storage || {};
      const segments = summary.preview || [];
      jsonLink.href = payload.result_url;
      jsonLink.hidden = false;

      const segmentHtml = segments.length
        ? segments.map((segment) => `
            <div class="segment">
              <div class="time">${formatTime(segment.start)} - ${formatTime(segment.end)}</div>
              <div>${escapeHtml(segment.text || "")}</div>
            </div>
          `).join("")
        : '<div class="hint">표시할 segment가 없습니다.</div>';

      resultBody.innerHTML = `
        <div class="meta">
          <div class="metric"><span>언어</span>${escapeHtml(summary.language || "-")}</div>
          <div class="metric"><span>Segments</span>${summary.segment_count ?? 0}</div>
          <div class="metric"><span>JSON</span>${escapeHtml(paths.json || "-")}</div>
        </div>
        <div class="hint">저장 공간 절약을 위해 원본 영상과 추출 오디오는 처리 후 삭제했고, 전사 JSON만 보관했습니다.</div>
        <div class="segments">${segmentHtml}</div>
        <pre>${escapeHtml(JSON.stringify({ paths, storage }, null, 2))}</pre>
      `;
    }

    function formatTime(value) {
      if (typeof value !== "number") return "-";
      return `${value.toFixed(2)}s`;
    }

    function formatDuration(seconds) {
      const minutes = Math.floor(seconds / 60);
      const rest = seconds % 60;
      if (minutes <= 0) return `${rest}초`;
      return `${minutes}분 ${String(rest).padStart(2, "0")}초`;
    }

    function escapeHtml(value) {
      return String(value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
    }
  </script>
</body>
</html>
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the lecture-ai upload/URL test UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind.")
    parser.add_argument("--port", type=int, default=8001, help="Port to bind.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ensure_runtime_environment()
    server = ThreadingHTTPServer((args.host, args.port), LectureAIHandler)
    print(f"lecture-ai UI: http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
