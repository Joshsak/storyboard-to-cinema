"""
Filmmaker Pipeline — Core Configuration Management

Centralized configuration loading from config.yaml with environment variable overrides.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class PipelineConfig:
    enable_wan_i2v: bool = True
    overwrite_clips: bool = False
    overwrite_images: bool = False
    overwrite_narration: bool = False
    overwrite_music: bool = False
    force_rebuild: bool = False
    use_static_fallback: bool = True
    target_scenes: Optional[list[str]] = None
    max_wan_scenes_per_run: Optional[int] = None
    stages: list[str] = field(default_factory=lambda: [
        "storyboard", "images", "narration", "video", "music", "assembly"
    ])


@dataclass
class ModelConfig:
    wan_model_id: str = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    ace_model_id: str = "ACE-Step/acestep-v15-xl-turbo-diffusers"
    wan_num_inference_steps: int = 20
    wan_guidance_scale: float = 4.5
    ace_num_inference_steps: int = 8
    ace_shift: float = 3.0


@dataclass
class VideoConfig:
    fps: int = 24
    i2v_width: int = 832
    i2v_height: int = 480
    ffmpeg_width: int = 1280
    ffmpeg_height: int = 720
    min_frames: int = 17
    use_interpolation: bool = True
    target_scenes: Optional[list[str]] = None
    max_wan_scenes_per_run: Optional[int] = None
    use_static_fallback: bool = True


@dataclass
class AudioConfig:
    sample_rate: int = 48000
    duration_tolerance: float = 0.15
    bgm_base_volume: float = 0.35
    sidechain_threshold: float = 0.025
    sidechain_ratio: float = 6.0
    sidechain_attack: int = 15
    sidechain_release: int = 350
    loudnorm_i: int = -16
    loudnorm_tp: float = -1.5
    loudnorm_lra: int = 11


@dataclass
class PathConfig:
    raw_json: str = "/kaggle/input/datasets/eyasusaketa1/vgeneration/storyboard.json"
    working_dir: str = "/kaggle/working"
    images_dir: Optional[str] = None
    narration_dir: Optional[str] = None
    fonts_dir: str = "/kaggle/working/fonts"


@dataclass
class GPUConfig:
    pytorch_cuda_alloc_conf: str = "expandable_segments:True"
    enable_cpu_offload: bool = True
    enable_vae_slicing: bool = True
    enable_vae_tiling: bool = True
    empty_cache_between_scenes: bool = True


@dataclass
class SubtitleConfig:
    font_size: int = 22
    primary_color: str = "&H00FFFFFF"
    outline_color: str = "&H80000000"
    outline_width: int = 2
    shadow: int = 1
    alignment: int = 2
    ethiopic_fonts: list[str] = field(default_factory=lambda: [
        "Noto Sans Ethiopic",
        "Abyssinica SIL",
        "NotoSansEthiopic-Regular",
        "AbyssinicaSIL-Regular",
    ])


@dataclass
class CacheConfig:
    enabled: bool = True
    manifest_path: str = ".cache/cache_manifest.json"
    key_length: int = 16


@dataclass
class OutputConfig:
    rough_cut: str = "rough_cut.mp4"
    final_film: str = "final_film.mp4"
    subtitles_srt: str = "subtitles.srt"
    experiments_md: str = "EXPERIMENTS.md"
    failures_md: str = "FAILURES.md"
    telemetry_json: str = "orchestrator_run.json"


@dataclass
class LoggingConfig:
    level: str = "INFO"
    console_colors: bool = True
    progress_bars: bool = True


@dataclass
class Config:
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    gpu: GPUConfig = field(default_factory=GPUConfig)
    subtitles: SubtitleConfig = field(default_factory=SubtitleConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Config":
        """Load config from YAML file with environment variable overrides."""
        config = cls()
        if path and path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            config._update_from_dict(data)
        config._apply_env_overrides()
        config._setup_environment()
        return config

    def _update_from_dict(self, data: dict[str, Any]) -> None:
        for section, value in data.items():
            if hasattr(self, section) and isinstance(value, dict):
                section_obj = getattr(self, section)
                for key, val in value.items():
                    if hasattr(section_obj, key):
                        setattr(section_obj, key, val)

    def _apply_env_overrides(self) -> None:
        """Apply environment variable overrides (FILMMAKER_<SECTION>_<KEY>)."""
        prefix = "FILMMAKER_"
        for key, value in os.environ.items():
            if not key.startswith(prefix):
                continue
            parts = key[len(prefix):].lower().split("_", 1)
            if len(parts) != 2:
                continue
            section, field_name = parts
            if hasattr(self, section):
                section_obj = getattr(self, section)
                if hasattr(section_obj, field_name):
                    # Type conversion
                    current = getattr(section_obj, field_name)
                    if isinstance(current, bool):
                        value = value.lower() in ("true", "1", "yes", "on")
                    elif isinstance(current, int):
                        value = int(value)
                    elif isinstance(current, float):
                        value = float(value)
                    elif isinstance(current, list):
                        value = [v.strip() for v in value.split(",")]
                    setattr(section_obj, field_name, value)

    def _setup_environment(self) -> None:
        """Set environment variables from config."""
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", self.gpu.pytorch_cuda_alloc_conf)

    def get_working_dir(self) -> Path:
        return Path(self.paths.working_dir).expanduser().resolve()

    def get_raw_json_path(self) -> Path:
        return Path(self.paths.raw_json).expanduser().resolve()

    def get_images_dir(self) -> Optional[Path]:
        if self.paths.images_dir:
            return Path(self.paths.images_dir).expanduser().resolve()
        return None

    def get_narration_dir(self) -> Optional[Path]:
        if self.paths.narration_dir:
            return Path(self.paths.narration_dir).expanduser().resolve()
        return None

    def get_fonts_dir(self) -> Path:
        return Path(self.paths.fonts_dir).expanduser().resolve()


# Global config instance (lazy-loaded)
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        config_path = Path(os.environ.get("FILMMAKER_CONFIG", "config.yaml"))
        _config = Config.load(config_path)
    return _config


def reset_config() -> None:
    """Reset global config (for testing)."""
    global _config
    _config = None