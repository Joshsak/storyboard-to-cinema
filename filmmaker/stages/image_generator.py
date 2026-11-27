"""
Filmmaker Pipeline — Stage 2: Image Generator

Discovers scene images (shot_01.png–shot_12.png) under input directory,
or provides T2I generation placeholder for missing scenes.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from filmmaker.core.config import get_config
from filmmaker.core.models import Scene, Storyboard
from filmmaker.core.state import PipelineState


def resolve_images_dir(configured: Optional[Path]) -> tuple[Path, list[Path]]:
    """Resolve the directory containing scene PNG images."""
    if configured and configured.exists():
        pngs = sorted(configured.glob("*.png"))
        if pngs:
            return configured, pngs
    
    # Auto-detect under /kaggle/input
    all_pngs = sorted(Path("/kaggle/input").rglob("*.png"))
    if not all_pngs:
        raise FileNotFoundError("No PNG scene images found under /kaggle/input.")
    
    # Prefer directory containing shot_01.png
    shot_01 = next((p for p in all_pngs if p.name.lower() == "shot_01.png"), None)
    if shot_01:
        return shot_01.parent, sorted(shot_01.parent.glob("*.png"))
    
    # Fallback: directory with most PNGs
    from collections import Counter
    counts = Counter(p.parent for p in all_pngs)
    target_dir = max(counts, key=counts.get)
    return target_dir, sorted(target_dir.glob("*.png"))


def find_scene_image(images_dir: Path, stem: str, index: int, sorted_pngs: list[Path]) -> Optional[Path]:
    """Find the PNG matching a scene stem."""
    # Exact match
    exact = images_dir / f"{stem}.png"
    if exact.exists():
        return exact
    
    # Fuzzy match by number
    num_match = re.search(r"(\d+)$", stem)
    num_str = str(int(num_match.group(1))) if num_match else str(index)
    pad_str = f"{int(num_str):02d}" if num_str.isdigit() else num_str
    
    for p in sorted_pngs:
        low = p.stem.lower()
        if low in (f"shot_{pad_str}", f"shot_{num_str}", 
                   f"scene_{pad_str}", f"scene_{num_str}", 
                   pad_str, num_str):
            return p
    
    # Fallback: by index
    if 1 <= index <= len(sorted_pngs):
        return sorted_pngs[index - 1]
    
    return None


def run_image_stage(state: PipelineState, config) -> list[Path]:
    """
    Discover and assign scene images.
    
    For missing images, records a failure (T2I generation not implemented).
    Returns list of resolved image paths.
    """
    config_obj = get_config()
    images_dir = config_obj.get_images_dir()
    
    t0 = time.perf_counter()
    resolved_dir, sorted_pngs = resolve_images_dir(images_dir)
    state.record_event("Image Discovery", "completed", time.perf_counter() - t0,
                      dir=str(resolved_dir), count=len(sorted_pngs))
    
    resolved = []
    for idx, scene in enumerate(state.storyboard.scenes, start=1):
        img_path = find_scene_image(resolved_dir, scene.stem, idx, sorted_pngs)
        
        if img_path and img_path.exists():
            scene.image_path = img_path
            resolved.append(img_path)
        else:
            state.record_failure(
                f"Missing Scene Image: {scene.stem}",
                f"No PNG found for {scene.stem} under {resolved_dir}",
                "Input dataset does not contain all 12 shot_XX.png files",
                "Provide images or implement T2I generation in run_image_stage()",
            )
            print(f"[{scene.id}] WARNING: No image found for {scene.stem}")
    
    state.record_event("Image Assignment", "completed", 0.0,
                      resolved=len(resolved), total=len(state.storyboard.scenes))
    return resolved


# Placeholder for future T2I integration
def generate_scene_image_t2i(prompt: str, output_path: Path, width: int = 1024, height: int = 576) -> Path:
    """
    Placeholder for text-to-image generation.
    
    Integrate with:
    - Stable Diffusion XL / SD 3.5
    - FLUX.1
    - Midjourney API
    - DALL-E 3 API
    """
    raise NotImplementedError(
        "T2I generation not implemented. "
        "Install diffusers and integrate your preferred model here."
    )