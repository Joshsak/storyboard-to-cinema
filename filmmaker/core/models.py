"""
Filmmaker Pipeline — Core Data Models

Data classes for Scene, Storyboard, and pipeline artifacts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Scene:
    """Represents a single scene in the storyboard."""
    id: str
    duration: float
    image_prompt: str
    motion_prompt: str
    narration: str
    music_cue: str

    # Runtime-resolved paths (populated by pipeline stages)
    image_path: Optional[Path] = None
    narration_path: Optional[Path] = None
    video_path: Optional[Path] = None

    # Derived properties
    @property
    def stem(self) -> str:
        """Extract shot stem from scene ID (e.g., 'SCENE_01' -> 'shot_01')."""
        match = re.search(r"(\d+)$", self.id)
        num = int(match.group(1)) if match else 1
        return f"shot_{num:02d}"

    @property
    def output_video_path(self) -> Path:
        """Standard output path for this scene's video clip."""
        return Path("videos") / f"{self.stem}.mp4"

    @property
    def output_audio_path(self) -> Path:
        """Standard output path for this scene's narration audio."""
        return Path("audio") / f"{self.stem}.wav"

    def to_dict(self) -> dict:
        """Serialize to dictionary for JSON storage."""
        return {
            "id": self.id,
            "duration": self.duration,
            "image_prompt": self.image_prompt,
            "motion_prompt": self.motion_prompt,
            "narration": self.narration,
            "music_cue": self.music_cue,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Scene":
        """Deserialize from dictionary."""
        return cls(
            id=data.get("id", ""),
            duration=float(data.get("duration", 6.0)),
            image_prompt=data.get("image_prompt", ""),
            motion_prompt=data.get("motion_prompt", "Smooth camera movement."),
            narration=data.get("narration", ""),
            music_cue=data.get("music_cue", ""),
        )


@dataclass
class Storyboard:
    """Complete storyboard with metadata and scenes."""
    title: str
    aspect_ratio: str
    scenes: list[Scene] = field(default_factory=list)

    @property
    def total_duration(self) -> float:
        """Sum of all scene durations."""
        return sum(s.duration for s in self.scenes)

    @property
    def scene_count(self) -> int:
        return len(self.scenes)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "aspect_ratio": self.aspect_ratio,
            "scenes": [s.to_dict() for s in self.scenes],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Storyboard":
        return cls(
            title=data.get("title", "Untitled"),
            aspect_ratio=data.get("aspect_ratio", "16:9"),
            scenes=[Scene.from_dict(s) for s in data.get("scenes", [])],
        )


@dataclass
class MusicCandidate:
    """Background music candidate metadata."""
    filename: str
    prompt: str
    bpm: int
    seed: int
    path: Optional[Path] = None
    generated_by: str = "unknown"  # "ace_step" | "harmonic_fallback"

    @property
    def full_path(self) -> Path:
        return Path("music") / self.filename


@dataclass
class AssemblyResult:
    """Result of the final assembly stage."""
    rough_cut: Path
    final_film: Path
    subtitles_srt: Path
    duration_seconds: float
    file_size_mb: float
    ethiopic_font_used: Optional[str] = None


@dataclass
class StageResult:
    """Generic result container for pipeline stages."""
    stage_name: str
    success: bool
    outputs: list[Path] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    error: Optional[str] = None
    elapsed_seconds: float = 0.0