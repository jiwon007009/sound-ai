from __future__ import annotations

import os
import shutil
from pathlib import Path


def find_ffmpeg() -> str | None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin

    configured = os.environ.get("LECTURE_AI_FFMPEG")
    if configured and Path(configured).exists():
        return configured

    local_app_data = os.environ.get("LOCALAPPDATA")
    search_roots = []
    if local_app_data:
        search_roots.append(Path(local_app_data) / "Microsoft" / "WinGet" / "Packages")

    user_profile = os.environ.get("USERPROFILE")
    if user_profile:
        search_roots.append(
            Path(user_profile) / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
        )

    for winget_packages in search_roots:
        candidates = sorted(
            winget_packages.glob("Gyan.FFmpeg_*/*/bin/ffmpeg.exe"),
            reverse=True,
        )
        for candidate in candidates:
            if _is_accessible_file(candidate):
                return str(candidate)

    capcut_root = Path.home() / "AppData" / "Local" / "CapCut" / "Apps"
    candidates = sorted(capcut_root.glob("*/ffmpeg.exe"), reverse=True)
    for candidate in candidates:
        if _is_accessible_file(candidate):
            return str(candidate)

    return None


def find_ffmpeg_dir() -> str | None:
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        return None
    return str(Path(ffmpeg_bin).parent)


def _is_accessible_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False
