"""
Filmmaker Pipeline — Automated End-to-End Filmmaking

An end-to-end pipeline that generates a complete documentary-style video
from storyboard to final film with narration, music, and subtitles.

Project: "The Ethiopian Who Changed the World by Accident" (12 Scenes)

Main Components:
- Core: Configuration, State, Models, Orchestrator
- Stages: 7 pipeline stages (storyboard → images → narration → video → music → assembly)
- Utils: Audio, FFmpeg, Subtitles, GPU, Cache, Logging, Validation

Usage:
    from filmmaker.core.orchestrator import PipelineOrchestrator
    
    orchestrator = PipelineOrchestrator()
    orchestrator.run()
"""

from filmmaker.core.config import get_config, Config
from filmmaker.core.models import Scene, Storyboard, MusicCandidate, AssemblyResult, StageResult
from filmmaker.core.state import PipelineState, PipelineEvent, PipelineFailure
from filmmaker.core.orchestrator import PipelineOrchestrator

# Stages that don't require diffusers
from filmmaker.stages.storyboard_reader import run_storyboard_stage
from filmmaker.stages.image_generator import run_image_stage
from filmmaker.stages.narration_generator import run_narration_stage
from filmmaker.stages.music_generator import run_music_stage
from filmmaker.stages.ffmpeg_editor import run_assembly_stage

# Lazy accessor for video stage (requires diffusers)
def get_video_stage():
    """Get video generation stage function (lazy import, requires diffusers)."""
    from filmmaker.stages.video_generator import run_video_stage
    return run_video_stage

__version__ = "1.0.0"
__author__ = "Filmmaker Pipeline Team"

__all__ = [
    # Core
    "get_config",
    "Config",
    "PipelineOrchestrator",
    "PipelineState",
    "PipelineEvent",
    "PipelineFailure",
    "Scene",
    "Storyboard",
    "MusicCandidate",
    "AssemblyResult",
    "StageResult",
    # Stages (non-diffusers)
    "run_storyboard_stage",
    "run_image_stage",
    "run_narration_stage",
    "run_music_stage",
    "run_assembly_stage",
    # Lazy accessor
    "get_video_stage",
]