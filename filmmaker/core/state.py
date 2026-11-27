"""
Filmmaker Pipeline — Pipeline State & Caching

Manages pipeline execution state, caching manifest, and telemetry collection.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from filmmaker.core.models import Storyboard, StageResult


@dataclass
class PipelineEvent:
    """Structured pipeline event for telemetry."""
    step: str
    status: str  # "started" | "completed" | "failed" | "cache_hit" | "skipped"
    elapsed_seconds: float
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "status": self.status,
            "elapsed_s": round(self.elapsed_seconds, 3),
            "timestamp_utc": self.timestamp_utc,
            **self.metadata,
        }


@dataclass
class PipelineFailure:
    """Structured failure record for FAILURES.md."""
    title: str
    symptom: str
    root_cause: str
    resolution: str
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "symptom": self.symptom,
            "root_cause": self.root_cause,
            "resolution": self.resolution,
            "timestamp_utc": self.timestamp_utc,
        }


class PipelineState:
    """
    Central pipeline state manager.
    
    Handles:
    - Storyboard and resolved artifacts
    - GPU/FFmpeg capabilities
    - Content-addressable caching (SHA-256)
    - Event logging for EXPERIMENTS.md
    - Failure tracking for FAILURES.md
    - Telemetry for orchestrator_run.json
    """
    
    def __init__(self, config) -> None:
        self.config = config
        self.working_dir = config.get_working_dir()
        self.cache_dir = self.working_dir / ".cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.cache_dir / "cache_manifest.json"
        
        # Core artifacts
        self.storyboard: Optional[Storyboard] = None
        self.device = None
        self.gpu_description = ""
        self.ffmpeg_caps: dict = {}
        
        # Telemetry
        self.events: list[PipelineEvent] = []
        self.failures: list[PipelineFailure] = []
        self.stage_results: dict[str, StageResult] = {}
        self.cache_manifest: dict = {}
        self._stage_timers: dict[str, float] = {}
        
        # Load existing cache
        self._load_cache()

    # -------------------------------------------------------------------------
    # Cache Management
    # -------------------------------------------------------------------------
    def _load_cache(self) -> None:
        if self.manifest_path.exists():
            try:
                self.cache_manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except Exception:
                self.cache_manifest = {}

    def save_cache(self) -> None:
        self.manifest_path.write_text(
            json.dumps(self.cache_manifest, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    def _content_hash(self, *parts: str) -> str:
        """Generate SHA-256 hash from content parts."""
        content = "|".join(parts)
        return hashlib.sha256(content.encode()).hexdigest()[:self.config.cache.key_length]

    def cache_key(self, stage: str, *content_parts: str) -> str:
        """Generate cache key: stage | content_hash | config_hash."""
        content_hash = self._content_hash(*content_parts)
        config_hash = self._config_hash(stage)
        return f"{stage}:{content_hash}:{config_hash}"

    def _config_hash(self, stage: str) -> str:
        """Hash relevant config for a stage."""
        if stage == "video":
            relevant = {
                "wan_model_id": self.config.models.wan_model_id,
                "enable_wan_i2v": self.config.pipeline.enable_wan_i2v,
                "i2v_width": self.config.video.i2v_width,
                "i2v_height": self.config.video.i2v_height,
                "fps": self.config.video.fps,
                "wan_steps": self.config.models.wan_num_inference_steps,
                "wan_guidance": self.config.models.wan_guidance_scale,
            }
        elif stage == "music":
            relevant = {
                "ace_model_id": self.config.models.ace_model_id,
                "total_duration": getattr(self, '_music_duration', 0),
            }
        elif stage == "assembly":
            relevant = {
                "ffmpeg_width": self.config.video.ffmpeg_width,
                "ffmpeg_height": self.config.video.ffmpeg_height,
                "bgm_volume": self.config.audio.bgm_base_volume,
                "loudnorm_i": self.config.audio.loudnorm_i,
            }
        else:
            relevant = {}
        return self._content_hash(json.dumps(relevant, sort_keys=True))

    def is_cached(self, stage: str, key: str, output_paths: list[Path]) -> bool:
        """Check if stage outputs are cached and valid."""
        if self.config.pipeline.force_rebuild:
            return False
        if not self.config.cache.enabled:
            return False
            
        entry = self.cache_manifest.get(stage, {}).get(key)
        if not entry:
            return False
            
        # Verify all output files exist and are non-empty
        for p in output_paths:
            if not p.exists() or p.stat().st_size == 0:
                return False
                
        return True

    def mark_cached(self, stage: str, key: str, output_paths: list[Path], metadata: dict = None) -> None:
        """Record successful stage completion in cache."""
        if not self.config.cache.enabled:
            return
        self.cache_manifest.setdefault(stage, {})[key] = {
            "outputs": [str(p) for p in output_paths],
            "metadata": metadata or {},
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.save_cache()

    # -------------------------------------------------------------------------
    # Timing & Events
    # -------------------------------------------------------------------------
    def start_stage(self, stage_name: str) -> None:
        self._stage_timers[stage_name] = time.perf_counter()

    def end_stage(self, stage_name: str, status: str, **metadata) -> float:
        """Record stage completion and return elapsed time."""
        start = self._stage_timers.pop(stage_name, time.perf_counter())
        elapsed = time.perf_counter() - start
        
        event = PipelineEvent(
            step=stage_name,
            status=status,
            elapsed_seconds=elapsed,
            metadata=metadata,
        )
        self.events.append(event)
        return elapsed

    def record_event(self, step: str, status: str, elapsed: float, **metadata) -> None:
        """Record a standalone event."""
        self.events.append(PipelineEvent(step, status, elapsed, metadata=metadata))

    def record_failure(self, title: str, symptom: str, root_cause: str, resolution: str) -> None:
        """Record a failure for FAILURES.md."""
        self.failures.append(PipelineFailure(title, symptom, root_cause, resolution))

    def record_stage_result(self, result: StageResult) -> None:
        """Record structured stage result."""
        self.stage_results[result.stage_name] = result
        self.record_event(result.stage_name, "completed" if result.success else "failed", result.elapsed_seconds,
                         outputs=[str(p) for p in result.outputs], **result.metadata)
        if not result.success and result.error:
            self.record_failure(
                f"{result.stage_name} Failed",
                result.error,
                result.metadata.get("root_cause", "Unknown"),
                result.metadata.get("resolution", "Manual intervention required"),
            )

    # -------------------------------------------------------------------------
    # Report Generation
    # -------------------------------------------------------------------------
    def generate_experiments_md(self, assembly_info: dict) -> str:
        """Generate EXPERIMENTS.md content."""
        lines = [
            "# EXPERIMENTS.md — End-to-End Filmmaking Log",
            "",
            f"- **Updated (UTC):** {datetime.now(timezone.utc).isoformat()}",
            "- **Project:** The Ethiopian Who Changed the World by Accident (12 Scenes)",
            f"- **GPU:** {self.gpu_description}",
            f"- **FFmpeg:** {self.ffmpeg_caps}",
            "",
            "## Pipeline Stages",
            "",
            "| Stage | Status | Outputs / Metrics |",
            "| --- | --- | --- |",
        ]
        
        for stage in self.config.pipeline.stages:
            result = self.stage_results.get(stage)
            if result:
                status = "✅" if result.success else "❌"
                outputs = f"{len(result.outputs)} files" if result.outputs else "none"
                lines.append(f"| {stage.title()} | {status} | {outputs} |")
            else:
                lines.append(f"| {stage.title()} | ⏭️ | skipped |")
        
        lines.extend([
            "",
            "## Assembly Output",
            "",
            f"- **Rough Cut:** {assembly_info.get('rough_cut', 'N/A')}",
            f"- **Final Film:** {assembly_info.get('final_film', 'N/A')}",
            f"- **Duration:** {assembly_info.get('duration_seconds', 0):.1f}s",
            f"- **Size:** {assembly_info.get('file_size_mb', 0):.1f} MB",
            f"- **Ethiopic Font:** {assembly_info.get('ethiopic_font_used', 'default')}",
            "",
            "## Execution Events",
            "",
        ])
        
        for ev in self.events:
            meta = {k: v for k, v in ev.metadata.items() if k not in ("outputs",)}
            lines.append(f"- **{ev.step}** (`{ev.status}`, {ev.elapsed_seconds:.2f}s): {meta}")
        
        return "\n".join(lines) + "\n"

    def generate_failures_md(self) -> str:
        """Generate FAILURES.md content."""
        lines = [
            "# FAILURES.md — Pipeline Issues & Mitigations",
            "",
            f"- **Updated (UTC):** {datetime.now(timezone.utc).isoformat()}",
            "",
        ]
        
        if self.failures:
            for i, f in enumerate(self.failures, 1):
                lines.extend([
                    f"## {i}. {f.title}",
                    f"- **Symptom:** {f.symptom}",
                    f"- **Root Cause:** {f.root_cause}",
                    f"- **Resolution:** {f.resolution}",
                    "",
                ])
        else:
            lines.append("No failures recorded in this run.\n")
        
        return "\n".join(lines)

    def generate_telemetry_json(self, assembly_info: dict) -> dict:
        """Generate full telemetry dictionary."""
        return {
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "project": "The Ethiopian Who Changed the World by Accident",
            "gpu": self.gpu_description,
            "ffmpeg_caps": self.ffmpeg_caps,
            "config": {
                "wan_model": self.config.models.wan_model_id,
                "ace_model": self.config.models.ace_model_id,
                "enable_wan_i2v": self.config.pipeline.enable_wan_i2v,
                "force_rebuild": self.config.pipeline.force_rebuild,
            },
            "events": [e.to_dict() for e in self.events],
            "failures": [f.to_dict() for f in self.failures],
            "stage_results": {
                name: {
                    "success": r.success,
                    "outputs": [str(p) for p in r.outputs],
                    "metadata": r.metadata,
                    "error": r.error,
                    "elapsed_seconds": r.elapsed_seconds,
                }
                for name, r in self.stage_results.items()
            },
            "assembly": assembly_info,
            "cache_manifest": self.cache_manifest,
        }

    def write_reports(self, assembly_info: dict) -> None:
        """Write all report files to working directory."""
        # EXPERIMENTS.md
        (self.working_dir / self.config.output.experiments_md).write_text(
            self.generate_experiments_md(assembly_info), encoding="utf-8"
        )
        
        # FAILURES.md
        (self.working_dir / self.config.output.failures_md).write_text(
            self.generate_failures_md(), encoding="utf-8"
        )
        
        # orchestrator_run.json
        (self.working_dir / self.config.output.telemetry_json).write_text(
            json.dumps(self.generate_telemetry_json(assembly_info), ensure_ascii=False, indent=2),
            encoding="utf-8"
        )