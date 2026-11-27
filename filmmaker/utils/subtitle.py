"""
Filmmaker Pipeline — Utils: Subtitle Generation & Ethiopic Font Handling

Improved Ethiopic font detection using fontconfig (fc-list) for reliable
font discovery on Linux systems.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional, Tuple

from filmmaker.core.models import Scene, Storyboard
from filmmaker.utils.audio import probe_duration


def fmt_srt_time(seconds: float) -> str:
    """Format seconds as SRT timestamp: HH:MM:SS,mmm"""
    ms = max(0, int(round(seconds * 1000)))
    h = ms // 3_600_000
    ms %= 3_600_000
    m = ms // 60_000
    ms %= 60_000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def escape_filter_path(p: Path) -> str:
    """Escape path for FFmpeg filtergraph (colons, single quotes)."""
    s = p.as_posix().replace("\\", "/")
    s = s.replace(":", "\\:").replace("'", "\\'")
    return f"'{s}'"


def find_ethiopic_font(preferred_fonts: list[str], fonts_dir: Optional[Path] = None) -> Tuple[Optional[str], Optional[str]]:
    """
    Search for installed Ethiopic fonts using fontconfig (fc-list).
    
    Returns (font_family, font_directory) for libass subtitles filter,
    or (None, None) if no Ethiopic font found.
    
    Priority:
    1. fontconfig query for Amharic (lang=am)
    2. Preferred font list in known directories
    3. Fallback to DejaVu Sans
    """
    # 1. Try fontconfig for Amharic fonts
    try:
        result = subprocess.run(
            ["fc-list", ":lang=am", "family", "file"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        for line in result.stdout.splitlines():
            parts = line.split(":")
            if len(parts) >= 2:
                font_file = Path(parts[0].strip())
                family = parts[1].split(",")[0].strip()
                if font_file.suffix.lower() in {".ttf", ".otf", ".TTF", ".OTF"} and font_file.exists() and family:
                    return family, str(font_file.parent)
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        pass
    
    # 2. Check custom fonts directory
    if fonts_dir and fonts_dir.exists():
        for ext in (".ttf", ".otf", ".TTF", ".OTF"):
            for font_file in fonts_dir.rglob(f"*{ext}"):
                stem = font_file.stem
                for pref in preferred_fonts:
                    if pref.lower().replace(" ", "") in stem.lower().replace(" ", "").replace("-", "").replace("_", ""):
                        return stem, str(fonts_dir)
    
    # 3. Check known system directories for preferred fonts
    system_dirs = [
        Path("/usr/share/fonts/truetype/abyssinica"),
        Path("/usr/share/fonts/opentype/noto"),
        Path("/usr/share/fonts/truetype/noto"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/local/share/fonts"),
        Path.home() / ".fonts",
        Path.home() / ".local/share/fonts",
    ]
    
    for font_dir in system_dirs:
        if not font_dir.exists():
            continue
        for ext in (".ttf", ".otf", ".TTF", ".OTF"):
            for font_file in font_dir.rglob(f"*{ext}"):
                stem = font_file.stem
                for pref in preferred_fonts:
                    if pref.lower().replace(" ", "") in stem.lower().replace(" ", "").replace("-", "").replace("_", ""):
                        return stem, str(font_dir)
    
    # 4. Fallback to DejaVu Sans (widely available)
    try:
        result = subprocess.run(
            ["fc-list", "DejaVu Sans", "file"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.stdout.strip():
            font_file = Path(result.stdout.split(":")[0].strip())
            if font_file.exists():
                return "DejaVu Sans", str(font_file.parent)
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        pass
    
    return None, None


def build_subtitles_srt(storyboard: Storyboard, clips: list[Path], 
                        output_path: Path, font_name: Optional[str] = None) -> Path:
    """
    Build SRT subtitle file from scene narrations and clip durations.
    
    Each scene becomes one subtitle block spanning its clip duration.
    Includes font override if Ethiopic font found.
    """
    scenes = storyboard.scenes
    cursor = 0.0
    blocks = []
    count = max(len(clips), len(scenes))
    
    for i in range(count):
        clip_dur = probe_duration(clips[i]) if i < len(clips) else 0.0
        scene_dur = scenes[i].duration if i < len(scenes) else 6.0
        dur = clip_dur if clip_dur > 0 else scene_dur
        
        scene_id = scenes[i].id if i < len(scenes) else f"SCENE_{i+1:02d}"
        narration = scenes[i].narration.strip() if i < len(scenes) and scenes[i].narration else ""
        caption = narration if narration else f"{scene_id}: The Ethiopian Who Changed the World by Accident"
        caption = caption.replace("\r\n", " ").replace("\n", " ").replace("\r", " ").strip()
        
        # Add font override if Ethiopic font found
        style = f"{{\\fn{font_name}}}" if font_name else ""
        
        start_s = cursor
        end_s = cursor + dur
        blocks.append(f"{i+1}\n{fmt_srt_time(start_s)} --> {fmt_srt_time(end_s)}\n{style}{caption}\n")
        cursor = end_s
    
    output_path.write_text("\n".join(blocks), encoding="utf-8")
    return output_path


def build_subtitle_filter(srt_path: Path, font_name: Optional[str], 
                          font_dir: Optional[str], sub_config) -> str:
    """
    Build FFmpeg subtitles filter with font styling.
    
    Uses fontsdir parameter for reliable font loading with libass.
    """
    style_parts = [
        f"FontSize={sub_config.font_size}",
        f"PrimaryColour={sub_config.primary_color}",
        f"OutlineColour={sub_config.outline_color}",
        f"Outline={sub_config.outline_width}",
        f"Shadow={sub_config.shadow}",
        f"Alignment={sub_config.alignment}",
        "BorderStyle=3",
        "MarginV=24",
    ]
    if font_name:
        style_parts.insert(0, f"FontName={font_name}")
    
    style = ",".join(style_parts)
    
    srt_esc = escape_filter_path(srt_path)
    filter_str = f"subtitles=filename={srt_esc}:charenc=UTF-8:force_style='{style}'"
    
    if font_dir:
        fdir_esc = Path(font_dir).as_posix().replace(":", "\\:").replace("'", "\\'")
        filter_str += f":fontsdir='{fdir_esc}'"
    
    return filter_str