"""
Filmmaker Pipeline — Utils: Logging & Report Generation
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from filmmaker.core.state import PipelineState, PipelineEvent, PipelineFailure


def format_experiments_md(state: PipelineState, assembly_info: dict) -> str:
    """Generate EXPERIMENTS.md content."""
    lines = [
        "# EXPERIMENTS.md — End-to-End Filmmaking Log",
        "",
        f"- **Updated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        "- **Project:** The Ethiopian Who Changed the World by Accident (12 Scenes)",
        f"- **GPU:** {state.gpu_description}",
        f"- **FFmpeg:** {state.ffmpeg_caps}",
        "",
        "## Pipeline Stages",
        "",
        "| Stage | Status | Outputs / Metrics |",
        "| --- | --- | --- |",
    ]
    
    for stage in ["storyboard", "images", "narration", "video", "music", "assembly"]:
        result = state.stage_results.get(stage)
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
    
    for ev in state.events:
        meta = {k: v for k, v in ev.metadata.items() if k not in ("outputs",)}
        lines.append(f"- **{ev.step}** (`{ev.status}`, {ev.elapsed_seconds:.2f}s): {meta}")
    
    return "\n".join(lines) + "\n"


def format_failures_md(state: PipelineState) -> str:
    """Generate FAILURES.md content."""
    lines = [
        "# FAILURES.md — Pipeline Issues & Mitigations",
        "",
        f"- **Updated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        "",
    ]
    
    if state.failures:
        for i, f in enumerate(state.failures, 1):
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


def generate_telemetry_json(state: PipelineState, assembly_info: dict) -> dict:
    """Generate full telemetry dictionary for orchestrator_run.json."""
    return {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "project": "The Ethiopian Who Changed the World by Accident",
        "gpu": state.gpu_description,
        "ffmpeg_caps": state.ffmpeg_caps,
        "config": {
            "wan_model": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "ace_model": "ACE-Step/acestep-v15-xl-turbo-diffusers",
        },
        "events": [e.to_dict() for e in state.events],
        "failures": [f.to_dict() for f in state.failures],
        "stage_results": {
            name: {
                "success": r.success,
                "outputs": [str(p) for p in r.outputs],
                "metadata": r.metadata,
                "error": r.error,
                "elapsed_seconds": r.elapsed_seconds,
            }
            for name, r in state.stage_results.items()
        },
        "assembly": assembly_info,
        "cache_manifest": state.cache_manifest,
    }


def write_reports(state: PipelineState, assembly_info: dict, output_dir: Path) -> None:
    """Write all report files to output directory."""
    # EXPERIMENTS.md
    (output_dir / "EXPERIMENTS.md").write_text(
        format_experiments_md(state, assembly_info), encoding="utf-8"
    )
    
    # FAILURES.md
    (output_dir / "FAILURES.md").write_text(
        format_failures_md(state), encoding="utf-8"
    )
    
    # orchestrator_run.json
    (output_dir / "orchestrator_run.json").write_text(
        json.dumps(generate_telemetry_json(state, assembly_info), ensure_ascii=False, indent=2),
        encoding="utf-8"
    )