"""
Filmmaker Pipeline — Main Orchestrator

Coordinates all 7 pipeline stages with caching, error handling, and reporting.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import torch

from filmmaker.core.config import get_config
from filmmaker.core.models import Storyboard, StageResult
from filmmaker.core.state import PipelineState
from filmmaker.utils.gpu import detect_gpu, detect_ffmpeg_caps, setup_gpu_environment


# Lazy imports for stages (to avoid diffusers dependency at import time)
def _import_stages(include_video: bool = False):
    from filmmaker.stages.storyboard_reader import run_storyboard_stage
    from filmmaker.stages.image_generator import run_image_stage
    from filmmaker.stages.narration_generator import run_narration_stage
    from filmmaker.stages.music_generator import run_music_stage
    from filmmaker.stages.ffmpeg_editor import run_assembly_stage
    
    funcs = {
        'storyboard': run_storyboard_stage,
        'images': run_image_stage,
        'narration': run_narration_stage,
        'music': run_music_stage,
        'assembly': run_assembly_stage,
    }
    
    if include_video:
        from filmmaker.stages.video_generator import run_video_stage
        funcs['video'] = run_video_stage
    
    return funcs


class PipelineOrchestrator:
    """
    Main pipeline orchestrator.
    
    Executes stages in dependency order:
    1. Storyboard → clean JSON
    2. Images → scene PNGs
    3. Narration → audio tracks
    4. Video → scene MP4s (Wan I2V or FFmpeg)
    5. Music → BGM candidates + selection
    6. Assembly → rough_cut + final_film with subtitles
    
    Each stage is cached via content-addressable SHA-256 keys.
    """
    
    def __init__(self, config_path: Optional[Path] = None) -> None:
        self.config = get_config()
        if config_path:
            # Reload with specific config file
            from filmmaker.core.config import Config
            self.config = Config.load(config_path)
        self.state = PipelineState(self.config)
        
    def run(self, stages: Optional[list[str]] = None, dry_run: bool = False) -> dict:
        """
        Run the full pipeline or selected stages.
        
        Args:
            stages: List of stage names to run (default: all from config)
            dry_run: If True, only show what would execute without running
            
        Returns:
            Assembly info dictionary with output paths and metrics
        """
        stages = stages or self.config.pipeline.stages
        
        # Lazy import stages to avoid diffusers dependency at import time
        # Only import video_generator if video stage is requested
        include_video = "video" in stages
        stage_funcs = _import_stages(include_video=include_video)
        
        print("=" * 70)
        print("FILMMAKER PIPELINE — The Ethiopian Who Changed the World by Accident")
        print("=" * 70)
        print(f"Stages: {', '.join(stages)}")
        print(f"Force Rebuild: {self.config.pipeline.force_rebuild}")
        print(f"Dry Run: {dry_run}")
        print()
        
        # Initialize GPU & FFmpeg
        self._initialize_hardware()
        
        if dry_run:
            self._print_dry_run_plan(stages)
            return {}
        
        # Execute stages in order
        assembly_info = {}
        try:
            if "storyboard" in stages:
                self._run_stage("storyboard", stage_funcs['storyboard'])
            
            if "images" in stages:
                self._run_stage("images", stage_funcs['images'])
            
            if "narration" in stages:
                self._run_stage("narration", stage_funcs['narration'])
            
            if "video" in stages:
                self._run_stage("video", stage_funcs['video'])
            
            if "music" in stages:
                bgm_path = self._run_stage("music", stage_funcs['music'])
                assembly_info["bgm_path"] = bgm_path
            
            if "assembly" in stages:
                assembly_info = self._run_stage("assembly", stage_funcs['assembly'])
                
        except Exception as e:
            self.state.record_failure(
                "Pipeline Execution Failed",
                str(e),
                "Unhandled exception in stage execution",
                "Check traceback and resolve upstream issue"
            )
            raise
        finally:
            # Always write reports
            self.state.write_reports(assembly_info)
            self._print_summary(assembly_info)
        
        return assembly_info

    def _initialize_hardware(self) -> None:
        """Detect GPU and FFmpeg capabilities."""
        # GPU
        self.state.device, self.state.gpu_description = detect_gpu()
        setup_gpu_environment(self.config.gpu)
        
        # FFmpeg
        self.state.ffmpeg_caps = detect_ffmpeg_caps()
        
        print(f"[INIT] GPU: {self.state.gpu_description}")
        print(f"[INIT] FFmpeg: {self.state.ffmpeg_caps}")
        print()

    def _run_stage(self, stage_name: str, stage_func) -> any:
        """Execute a single stage with timing and error handling."""
        print(f"\n{'='*20} STAGE: {stage_name.upper()} {'='*20}")
        self.state.start_stage(stage_name)
        
        try:
            result = stage_func(self.state, self.config)
            elapsed = self.state.end_stage(stage_name, "completed", 
                                          outputs=getattr(result, 'outputs', []))
            
            stage_result = StageResult(
                stage_name=stage_name,
                success=True,
                outputs=getattr(result, 'outputs', []) if hasattr(result, 'outputs') else [],
                metadata=getattr(result, 'metadata', {}),
                elapsed_seconds=elapsed,
            )
            self.state.record_stage_result(stage_result)
            print(f"[{stage_name}] ✅ Completed in {elapsed:.2f}s")
            return result
            
        except Exception as e:
            elapsed = self.state.end_stage(stage_name, "failed", error=str(e))
            stage_result = StageResult(
                stage_name=stage_name,
                success=False,
                error=str(e),
                metadata={"root_cause": "Exception during execution", "resolution": "Check logs"},
                elapsed_seconds=elapsed,
            )
            self.state.record_stage_result(stage_result)
            print(f"[{stage_name}] ❌ Failed after {elapsed:.2f}s: {e}")
            raise

    def _print_dry_run_plan(self, stages: list[str]) -> None:
        """Show what would be executed without running."""
        print("\nDRY RUN — Execution Plan:")
        print("-" * 40)
        for stage in stages:
            print(f"  ▶ {stage}")
        print("\nNo stages executed. Run without --dry-run to execute.")
        print()

    def _print_summary(self, assembly_info: dict) -> None:
        """Print final summary."""
        print("\n" + "=" * 70)
        print("PIPELINE COMPLETE")
        print("=" * 70)
        
        if assembly_info:
            print(f"🎬 Final Film: {assembly_info.get('final_film', 'N/A')}")
            print(f"📹 Rough Cut:  {assembly_info.get('rough_cut', 'N/A')}")
            print(f"📝 Subtitles:  {assembly_info.get('subtitles_srt', 'N/A')}")
            print(f"⏱️  Duration:   {assembly_info.get('duration_seconds', 0):.1f}s")
            print(f"💾 Size:       {assembly_info.get('file_size_mb', 0):.1f} MB")
            print(f"🔤 Font:       {assembly_info.get('ethiopic_font_used', 'default')}")
        
        print(f"\n📊 Reports:")
        print(f"  - {self.config.output.experiments_md}")
        print(f"  - {self.config.output.failures_md}")
        print(f"  - {self.config.output.telemetry_json}")
        print(f"  - {self.config.cache.manifest_path}")
        print("=" * 70)


def main():
    """CLI entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Filmmaker Pipeline Orchestrator")
    parser.add_argument("--config", type=Path, help="Path to config.yaml")
    parser.add_argument("--stages", nargs="+", help="Specific stages to run")
    parser.add_argument("--force-rebuild", action="store_true", help="Ignore cache")
    parser.add_argument("--dry-run", action="store_true", help="Show plan only")
    parser.add_argument("--list-stages", action="store_true", help="List available stages")
    
    args = parser.parse_args()
    
    if args.list_stages:
        config = get_config()
        print("Available stages:")
        for s in config.pipeline.stages:
            print(f"  {s}")
        return
    
    if args.force_rebuild:
        # This will be picked up by config loading
        import os
        os.environ["FILMMAKER_PIPELINE_FORCE_REBUILD"] = "true"
    
    orchestrator = PipelineOrchestrator(args.config)
    orchestrator.run(stages=args.stages, dry_run=args.dry_run)


if __name__ == "__main__":
    main()