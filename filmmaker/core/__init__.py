"""
Filmmaker Core Package

Core pipeline infrastructure: configuration, state management, data models, orchestration.
"""

from filmmaker.core.config import Config, get_config, reset_config
from filmmaker.core.models import Scene, Storyboard, MusicCandidate, AssemblyResult, StageResult
from filmmaker.core.state import PipelineState, PipelineEvent, PipelineFailure
from filmmaker.core.orchestrator import PipelineOrchestrator

__all__ = [
    "Config",
    "get_config",
    "reset_config",
    "Scene",
    "Storyboard", 
    "MusicCandidate",
    "AssemblyResult",
    "StageResult",
    "PipelineState",
    "PipelineEvent",
    "PipelineFailure",
    "PipelineOrchestrator",
]

__version__ = "1.0.0"