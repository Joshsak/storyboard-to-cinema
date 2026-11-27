"""
Filmmaker Pipeline — Utils: FFmpeg Wrappers
"""

from __future__ import annotations

import shutil
import subprocess
from typing import Optional


def run_ffmpeg(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    """Run FFmpeg command with error handling."""
    res = subprocess.run(cmd, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr}")
    return res


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def has_ffprobe() -> bool:
    return shutil.which("ffprobe") is not None


def has_nvenc() -> bool:
    """Check if h264_nvenc encoder is available."""
    if not has_ffmpeg():
        return False
    res = subprocess.run(["ffmpeg", "-encoders"], capture_output=True, text=True)
    return "h264_nvenc" in res.stdout


def get_ffmpeg_version() -> str:
    """Get FFmpeg version string."""
    if not has_ffmpeg():
        return "not found"
    res = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
    return res.stdout.split("\n")[0] if res.stdout else "unknown"


def probe_video_info(path: str) -> dict:
    """Get video stream info via ffprobe."""
    if not has_ffprobe():
        return {}
    res = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,codec_name,pix_fmt",
        "-of", "json", path
    ], capture_output=True, text=True)
    try:
        import json
        data = json.loads(res.stdout)
        return data.get("streams", [{}])[0]
    except Exception:
        return {}


def probe_audio_info(path: str) -> dict:
    """Get audio stream info via ffprobe."""
    if not has_ffprobe():
        return {}
    res = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate,channels,codec_name,bit_rate",
        "-of", "json", path
    ], capture_output=True, text=True)
    try:
        import json
        data = json.loads(res.stdout)
        return data.get("streams", [{}])[0]
    except Exception:
        return {}