"""순수 함수 유닛 테스트 — 외부 의존성(GPU, 네트워크) 없음."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# src 디렉터리를 경로에 추가
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


# ---------------------------------------------------------------------------
# web_app — safe_name, unique_stem
# ---------------------------------------------------------------------------
from web_app import safe_name, unique_stem


class TestSafeName:
    def test_spaces_replaced_with_underscore(self):
        assert safe_name("my video.mp4") == "my_video.mp4"

    def test_empty_returns_default(self):
        assert safe_name("", "fallback.mp4") == "fallback.mp4"

    def test_none_like_empty_returns_default(self):
        assert safe_name("   ", "fallback.mp4") == "fallback.mp4"

    def test_dangerous_path_traversal_stripped(self):
        # 경로 구분자와 .. 은 허용 문자가 아니므로 제거됨
        result = safe_name("../../etc/passwd")
        assert ".." not in result
        assert "/" not in result

    def test_allowed_chars_preserved(self):
        assert safe_name("lecture-01_final.mp4") == "lecture-01_final.mp4"

    def test_only_basename_used(self):
        # Path.name 으로 basename 만 취함
        result = safe_name("some/nested/video.mp4")
        assert "/" not in result


class TestUniqueStem:
    def test_returns_string(self):
        assert isinstance(unique_stem("video.mp4"), str)

    def test_contains_timestamp(self):
        import time
        before = int(time.time()) - 1
        stem = unique_stem("video.mp4")
        # 마지막 _숫자 부분이 현재 타임스탬프 범위 안에 있어야 함
        ts = int(stem.rsplit("_", 1)[-1])
        assert before <= ts <= int(time.time()) + 1

    def test_stem_from_source_included(self):
        stem = unique_stem("lecture_intro.mp4")
        assert "lecture_intro" in stem

    def test_no_extension_in_result(self):
        stem = unique_stem("video.mp4")
        assert not stem.endswith(".mp4")


# ---------------------------------------------------------------------------
# transcribe — _detect_text_language, _clean_segment_text
# ---------------------------------------------------------------------------
from transcribe import _clean_segment_text, _detect_text_language


class TestDetectTextLanguage:
    def test_korean_detected(self):
        assert _detect_text_language("안녕하세요 반갑습니다") == "ko"

    def test_english_detected(self):
        assert _detect_text_language("Hello world this is a test") == "en"

    def test_mixed_mostly_korean(self):
        assert _detect_text_language("안녕하세요 Hello") == "ko"

    def test_empty_returns_none(self):
        assert _detect_text_language("") is None

    def test_whitespace_only_returns_none(self):
        assert _detect_text_language("   ") is None

    def test_numbers_only_returns_none(self):
        assert _detect_text_language("1234 5678") is None

    def test_japanese_hiragana_detected(self):
        assert _detect_text_language("こんにちは世界") == "ja"


class TestCleanSegmentText:
    def test_strips_whitespace(self):
        assert _clean_segment_text("  hello  ") == "hello"

    def test_collapses_multiple_spaces(self):
        assert _clean_segment_text("hello   world") == "hello world"

    def test_removes_zero_width_space(self):
        assert _clean_segment_text("hello​world") == "helloworld"

    def test_nfc_normalization(self):
        # NFC vs NFD 동일 문자
        nfd = "가"   # ᄀ + ᅡ (NFD 형태의 '가')
        result = _clean_segment_text(nfd)
        import unicodedata
        assert unicodedata.is_normalized("NFC", result)

    def test_empty_string(self):
        assert _clean_segment_text("") == ""

    def test_tab_replaced_with_space(self):
        assert _clean_segment_text("hello\tworld") == "hello world"
