"""
Filmmaker Pipeline — Stages Package

Seven pipeline stages:
1. storyboard_reader — Load & repair JSON
2. image_generator — Discover/generate scene images
3. narration_generator — Resolve/synthesize narration
4. video_generator — Wan I2V or FFmpeg clips
5. music_generator — ACE-Step or harmonic BGM
6. ffmpeg_editor — Assembly, mixing, subtitles
"""

# Lazy imports to avoid diffusers dependency at import time
def _get_stage_functions():
    from filmmaker.stages.storyboard_reader import run_storyboard_stage
    from filmmaker.stages.image_generator import run_image_stage
    from filmmaker.stages.narration_generator import run_narration_stage
    from filmmaker.stages.music_generator import run_music_stage
    from filmmaker.stages.ffmpeg_editor import run_assembly_stage
    # video_generator requires diffusers, import lazily
    return {
        'storyboard': run_storyboard_stage,
        'images': run_image_stage,
        'narration': run_narration_stage,
        'music': run_music_stage,
        'assembly': run_assembly_stage,
    }


def _get_video_stage():
    """Lazy import for video_generator (requires diffusers)."""
    from filmmaker.stages.video_generator import run_video_stage
    return run_video_stage


# Export functions that don't require diffusers
from filmmaker.stages.storyboard_reader import run_storyboard_stage
from filmmaker.stages.image_generator import run_image_stage
from filmmaker.stages.narration_generator import run_narration_stage
from filmmaker.stages.music_generator import run_music_stage
from filmmaker.stages.ffmpeg_editor import run_assembly_stage

__all__ = [
    "run_storyboard_stage",
    "run_image_stage",
    "run_narration_stage",
    "run_music_stage",
    "run_assembly_stage",
    "_get_video_stage",
]