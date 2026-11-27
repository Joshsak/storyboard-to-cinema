#!/usr/bin/env python3
"""
Filmmaker Pipeline — Command Line Interface

Entry point for running the automated filmmaking pipeline.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from filmmaker.core.orchestrator import PipelineOrchestrator


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Filmmaker Pipeline — End-to-End Automated Filmmaking",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline
  python -m filmmaker.cli run
  
  # Run specific stages
  python -m filmmaker.cli run --stages storyboard images
  
  # Force rebuild (ignore cache)
  python -m filmmaker.cli run --force-rebuild
  
  # Dry run (show plan only)
  python -m filmmaker.cli run --dry-run
  
  # Custom config
  python -m filmmaker.cli run --config my_config.yaml
  
  # List available stages
  python -m filmmaker.cli list-stages
  
  # Validate storyboard
  python -m filmmaker.cli validate /path/to/storyboard.json
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # Run command
    run_parser = subparsers.add_parser("run", help="Run pipeline stages")
    run_parser.add_argument(
        "--config", type=Path, help="Path to config.yaml"
    )
    run_parser.add_argument(
        "--stages", nargs="+", 
        choices=["storyboard", "images", "narration", "video", "music", "assembly"],
        help="Specific stages to run (default: all)"
    )
    run_parser.add_argument(
        "--force-rebuild", action="store_true",
        help="Ignore cache and rebuild all stages"
    )
    run_parser.add_argument(
        "--dry-run", action="store_true",
        help="Show execution plan without running"
    )
    run_parser.add_argument(
        "--list-stages", action="store_true",
        help="List available stages and exit"
    )
    
    # Validate command
    validate_parser = subparsers.add_parser("validate", help="Validate storyboard.json")
    validate_parser.add_argument("path", type=Path, nargs="?", default=Path("storyboard.json"))
    
    # Cache command
    cache_parser = subparsers.add_parser("cache", help="Cache management")
    cache_sub = cache_parser.add_subparsers(dest="cache_action", required=True)
    cache_sub.add_parser("clear", help="Clear all cache")
    cache_sub.add_parser("stats", help="Show cache statistics")
    cache_clear = cache_sub.add_parser("clear-stage", help="Clear specific stage cache")
    cache_clear.add_argument("stage", help="Stage name to clear")
    
    args = parser.parse_args()
    
    if args.command == "run":
        if args.list_stages:
            from filmmaker.core.config import get_config
            config = get_config()
            print("Available stages (in order):")
            for i, s in enumerate(config.pipeline.stages, 1):
                print(f"  {i}. {s}")
            return 0
        
        if args.force_rebuild:
            os.environ["FILMMAKER_PIPELINE_FORCE_REBUILD"] = "true"
            os.environ["FILMMAKER_FORCE_REBUILD"] = "true"
        
        try:
            orchestrator = PipelineOrchestrator(args.config)
            orchestrator.run(stages=args.stages, dry_run=args.dry_run)
            return 0
        except Exception as e:
            print(f"\n[FATAL] Pipeline failed: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            return 1
    
    elif args.command == "validate":
        from filmmaker.utils.validate_storyboard import validate_storyboard
        errors = validate_storyboard(args.path)
        if errors:
            print(f"VALIDATION FAILED for '{args.path}' ({len(errors)} error(s)):")
            for err in errors:
                print(f"  - {err}")
            return 1
        print(f"VALIDATION PASSED: '{args.path}' follows the storyboard schema.")
        return 0
    
    elif args.command == "cache":
        from filmmaker.utils.cache import CacheManager
        from filmmaker.core.config import get_config
        config = get_config()
        cache = CacheManager(config.get_working_dir() / ".cache" / "cache_manifest.json")
        
        if args.cache_action == "clear":
            cache.clear_all()
            print("Cache cleared.")
        elif args.cache_action == "stats":
            stats = cache.stats()
            print(f"Cache Stats:")
            print(f"  Stages: {stats['stages']}")
            print(f"  Total Entries: {stats['total_entries']}")
            print(f"  Manifest Size: {stats['manifest_size_bytes']} bytes")
        elif args.cache_action == "clear-stage":
            cache.clear_stage(args.stage)
            print(f"Cleared cache for stage: {args.stage}")
        return 0
    
    return 0


if __name__ == "__main__":
    sys.exit(main())