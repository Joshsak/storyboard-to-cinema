"""
Filmmaker Pipeline — Stage 1: Storyboard Reader

Loads and repairs malformed storyboard JSON from read-only input.
Writes clean UTF-8 copy to working directory.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from filmmaker.core.config import get_config
from filmmaker.core.models import Scene, Storyboard
from filmmaker.core.state import PipelineState


def normalize_text(raw: str) -> str:
    """Normalize text by fixing line endings and replacing control characters."""
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    return "".join(ch if (ch == "\n" or ord(ch) >= 32) else " " for ch in raw)


def salvage_scenes(text: str) -> dict | None:
    """
    Structural salvage: extract scenes from malformed JSON using regex.
    Used as last resort when json.loads fails completely.
    """
    title_match = re.search(r'"title"\s*:\s*"([^"\n]+)"', text)
    aspect_match = re.search(r'"aspect_ratio"\s*:\s*"([^"\n]+)"', text)
    
    # Find scene object starts
    starts = [m.start() for m in re.finditer(r'\{\s*(?:"[^"]+"\s*:|\n)', text)]
    if not starts:
        return None
    
    scenes = []
    for i, s_idx in enumerate(starts):
        e_idx = starts[i + 1] if i + 1 < len(starts) else len(text)
        block = text[s_idx:e_idx]
        
        id_match = re.search(r'"id"\s*:\s*"?([A-Za-z0-9_.-]+)"?', block)
        if not id_match:
            continue
            
        dur_match = re.search(r'"duration"\s*:\s*([0-9]+(?:\.[0-9]+)?)', block)
        duration = float(dur_match.group(1)) if dur_match else 6.0
        
        def extract_field(name: str) -> str:
            pattern = re.compile(
                rf'"{re.escape(name)}"\s*:\s*"(.*?)(?="\s*(?:,|(?:\n\s*"(?:id|duration|image_prompt|motion_prompt|narration|music_cue|subtitle)")|\n\s*\}}|$))',
                re.DOTALL,
            )
            match = pattern.search(block)
            if not match:
                return ""
            val = match.group(1)
            return val.replace('\\"', '"').replace('"', "'").replace("\n", " ").strip()
        
        scenes.append({
            "id": id_match.group(1),
            "duration": duration,
            "image_prompt": extract_field("image_prompt"),
            "motion_prompt": extract_field("motion_prompt") or "Smooth slow camera movement.",
            "narration": extract_field("narration") or extract_field("subtitle"),
            "music_cue": extract_field("music_cue"),
        })
    
    if not scenes:
        return None
    
    return {
        "title": title_match.group(1) if title_match else "The Ethiopian Who Changed the World by Accident",
        "aspect_ratio": aspect_match.group(1) if aspect_match else "16:9",
        "scenes": scenes,
    }


def run_storyboard_stage(state: PipelineState, config) -> Storyboard:
    """
    Load storyboard with robust parsing and caching.
    
    Strategy:
    1. Try cached clean JSON
    2. Try strict JSON parse of raw
    3. Try non-strict parse of normalized raw
    4. Structural salvage via regex
    """
    config_obj = get_config()
    raw_path = config_obj.get_raw_json_path()
    clean_path = config_obj.get_working_dir() / "storyboard_clean.json"
    
    # Cache key based on raw content
    raw_content = raw_path.read_text(encoding="utf-8-sig") if raw_path.exists() else ""
    cache_key = state.cache_key("storyboard", raw_content[:1000])
    
    if state.is_cached("storyboard", cache_key, [clean_path]):
        state.record_event("Storyboard", "cache_hit", 0.0)
        data = json.loads(clean_path.read_text(encoding="utf-8"))
        return Storyboard.from_dict(data)
    
    t0 = time.perf_counter()
    
    if not raw_path.exists():
        raise FileNotFoundError(f"Storyboard not found: {raw_path}")
    
    raw_text = raw_path.read_text(encoding="utf-8-sig")
    norm_text = normalize_text(raw_text)
    
    # Attempt 1: Strict parse
    for mode, text, strict in [("strict", raw_text, True), ("non_strict", norm_text, False)]:
        try:
            data = json.loads(text, strict=strict)
            clean_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            state.record_event("Storyboard", f"parsed_{mode}", time.perf_counter() - t0, 
                             scenes=len(data.get("scenes", [])))
            state.mark_cached("storyboard", cache_key, [clean_path])
            return Storyboard.from_dict(data)
        except json.JSONDecodeError:
            continue
    
    # Attempt 2: Structural salvage
    salvaged = salvage_scenes(norm_text)
    if salvaged:
        clean_path.write_text(json.dumps(salvaged, ensure_ascii=False, indent=2), encoding="utf-8")
        state.record_failure(
            "Malformed JSON in storyboard.json",
            "json.loads raised Invalid control character / Unterminated string.",
            "Unescaped control characters or inner quotes in read-only input file.",
            "Applied structural scene salvage → storyboard_clean.json",
        )
        state.record_event("Storyboard", "salvaged_scenes", time.perf_counter() - t0,
                         scenes=len(salvaged["scenes"]))
        state.mark_cached("storyboard", cache_key, [clean_path])
        return Storyboard.from_dict(salvaged)
    
    raise RuntimeError(f"Failed to parse storyboard from {raw_path}")