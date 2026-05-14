# Tilon Lecture AI Architecture

## 개요

이 프로젝트는 강의 영상 또는 영상 URL을 입력받아 전사 결과를 만들고, 선택적으로 LLM 기반 분석과 요약 보고서까지 생성하는 파이프라인형 애플리케이션이다.

핵심 흐름은 아래와 같다.

`video/url -> download -> audio extraction -> WhisperX transcription -> chunking -> chunk analysis -> lecture summary -> markdown report`

## 실행 모드

### 1. 웹 UI

- 진입점: `src/web_app.py`
- 서버: Python 표준 라이브러리 `ThreadingHTTPServer`
- 기본 주소: `http://127.0.0.1:8001`
- 기능:
  - 파일 업로드 또는 URL 입력
  - 전사만 실행
  - 전체 분석 파이프라인 실행
  - JSON 결과 조회
  - Markdown 보고서 다운로드

### 2. CLI 파이프라인

- 진입점: `src/main.py`
- `--phase transcribe`: 전사까지만 수행
- `--phase analyze`: 기존 transcript를 기반으로 분석부터 수행
- `--phase all`: 전체 파이프라인 수행

## 주요 컴포넌트

### `src/web_app.py`

- 웹 요청 라우팅과 HTML UI 제공
- 런타임 디렉터리 생성
- FFmpeg/Hugging Face/Torch 캐시 경로 설정
- 업로드 파일 저장 및 파이프라인 실행 orchestration
- 결과 JSON/Markdown 응답 제공

### `src/main.py`

- 전체 파이프라인 오케스트레이션 담당
- 전사 단계와 분석 단계를 분리된 함수로 제공
- 중간 산출물 정리 정책(`keep_media`) 관리

### `src/download_video.py`

- `yt-dlp`를 사용해 URL 영상을 로컬 파일로 다운로드
- FFmpeg 위치를 찾아 merge output 처리

### `src/extract_audio.py`

- `ffmpeg`로 영상에서 mono 16kHz WAV 추출
- 선택적으로 high-pass, low-pass, loudness normalization 적용

### `src/transcribe.py`

- `WhisperX` 기반 전사 수행
- `torch.cuda.is_available()` 기준으로 CPU/GPU 선택
- 정확도 프리셋별 ASR/VAD 옵션 적용
- 정렬(alignment)로 word-level timestamp 보강
- JSON 결과 저장

### `src/chunk_transcript.py`

- segment 리스트를 시간 기준 chunk로 재구성
- pause threshold와 max/min seconds를 기준으로 자연 분할

### `src/analyze_chunks.py`

- 각 chunk를 OpenAI Chat Completions API로 분석
- JSON 형식 결과 강제
- chunk별 즉시 저장으로 resume 지원
- API 실패 시 fallback 분석값 사용

### `src/summarize_lecture.py`

- chunk 분석 결과를 종합해 강의 전체 요약 생성
- 핵심 구간(`key_moments`)에 timestamp/태그/중요도 보강

### `src/export_markdown.py`

- summary + analysis JSON을 Markdown 보고서로 변환
- 전체 요약, 핵심 개념, 핵심 구간, 시간대별 요약 생성

### `src/ffmpeg_utils.py`

- 시스템 PATH 또는 환경변수에서 FFmpeg 실행 파일 탐색

## 데이터 흐름

### 전사 단계

1. 입력 수집
2. URL이면 `download_video.py`로 다운로드
3. `extract_audio.py`로 WAV 생성
4. `transcribe.py`로 transcript JSON 생성

산출물:

- `data/input/*.mp4`
- `data/audio/*.wav`
- `data/output/*_transcript.json`

### 분석 단계

1. `chunk_transcript.py`로 chunk JSON 생성
2. `analyze_chunks.py`로 chunk별 의미 분석
3. `summarize_lecture.py`로 강의 전체 요약 생성
4. `export_markdown.py`로 Markdown 보고서 생성

산출물:

- `data/output/*_chunks.json`
- `data/output/*_analysis.json`
- `data/output/*_summary.json`
- `data/output/*_report.md`

## 디렉터리 구조

```text
sound-ai/
├─ src/
│  ├─ web_app.py
│  ├─ main.py
│  ├─ download_video.py
│  ├─ extract_audio.py
│  ├─ transcribe.py
│  ├─ chunk_transcript.py
│  ├─ analyze_chunks.py
│  ├─ summarize_lecture.py
│  ├─ export_markdown.py
│  └─ ffmpeg_utils.py
├─ data/
│  ├─ input/
│  ├─ audio/
│  ├─ output/
│  └─ cache/
├─ requirements.txt
└─ ARCHITECTURE.md
```

## 외부 의존성

- `ffmpeg`
- `whisperx`
- `yt-dlp`
- `openai`
- `torch`

## 환경 변수

- `OPENAI_API_KEY`
  - 전체 분석 파이프라인 실행 시 필요
- `LECTURE_AI_FFMPEG`
  - 시스템 PATH에 FFmpeg가 없을 때 직접 경로 지정 가능
- `HF_HOME`, `TORCH_HOME`, `MPLCONFIGDIR`
  - `web_app.py`에서 `data/cache/` 하위로 기본 설정

## API / 엔드포인트

웹 서버는 아래 엔드포인트를 제공한다.

- `GET /`
  - 웹 UI HTML 반환
- `POST /run`
  - 전사 또는 전체 분석 실행
- `GET /result?file=...`
  - JSON 결과 파일 조회
- `GET /download?file=...`
  - 결과 파일 다운로드

## 설계 포인트

- Python 표준 라이브러리 기반 서버라 배포가 단순하다.
- 파이프라인 단계가 파일 기반으로 분리되어 있어 재실행과 디버깅이 쉽다.
- 분석 단계는 chunk별 저장을 지원해 긴 강의에서도 복구가 가능하다.
- 모델/URL 다운로드/API 호출 등 외부 의존성이 많아 네트워크와 캐시 전략이 중요하다.

## 현재 한계

- 비동기 작업 큐나 백그라운드 잡 관리가 없다.
- 상태 저장소가 파일 시스템 중심이라 동시 작업 수가 많아지면 관리가 어려울 수 있다.
- 인증, 사용자 관리, DB 계층이 아직 없다.
- 장시간 전사 작업에 대한 진행률은 추정치이며 실제 작업 상태와 완전히 동기화되지는 않는다.

## 확장 방향

- FastAPI 같은 API 서버로 분리
- 작업 큐(Celery/RQ/Redis) 도입
- 결과 메타데이터 DB 저장
- S3 등 외부 스토리지 연동
- 프론트엔드와 백엔드 분리
