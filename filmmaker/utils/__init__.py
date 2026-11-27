"""
Filmmaker Pipeline — Utils Package

Shared utilities for audio, video, subtitles, GPU, caching, logging, validation.
"""

from filmmaker.utils.audio import probe_duration, write_wav_stereo, read_wav_stereo
from filmmaker.utils.ffmpeg import run_ffmpeg, has_ffmpeg, has_ffprobe, has_nvenc, get_ffmpeg_version
from filmmaker.utils.subtitle import fmt_srt_time, escape_filter_path, find_ethiopic_font, build_subtitles_srt, build_subtitle_filter
from filmmaker.utils.gpu import detect_gpu, detect_ffmpeg_caps, setup_gpu_environment, clear_gpu_memory, get_gpu_memory_info
from filmmaker.utils.cache import CacheManager
from filmmaker.utils.logging import format_experiments_md, format_failures_md, generate_telemetry_json, write_reports
from filmmaker.utils.validate_storyboard import validate_storyboard

__all__ = [
    # audio
    "probe_duration",
    "write_wav_stereo",
    "read_wav_stereo",
    # ffmpeg
    "run_ffmpeg",
    "has_ffmpeg",
    "has_ffprobe",
    "has_nvenc",
    "get_ffmpeg_version",
    # subtitle
    "fmt_srt_time",
    "escape_filter_path",
    "find_ethiopic_font",
    "build_subtitles_srt",
    "build_subtitle_filter",
    # gpu
    "detect_gpu",
    "detect_ffmpeg_caps",
    "setup_gpu_environment",
    "clear_gpu_memory",
    "get_gpu_memory_info",
    # cache
    "CacheManager",
    # logging
    "format_experiments_md",
    "format_failures_md",
    "generate_telemetry_json",
    "write_reports",
    # validation
    "validate_storyboard",
]