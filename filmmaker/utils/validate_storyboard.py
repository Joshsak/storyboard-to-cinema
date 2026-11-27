"""
Filmmaker Pipeline — Utils: Storyboard Validation

Validates storyboard.json against schema requirements.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any


REQUIRED_TOP_LEVEL = {
    "project_title": str,
    "total_duration_seconds": (int, float),
    "aspect_ratio": str,
    "scenes": list,
}

ALLOWED_ASPECT_RATIOS = {"16:9", "9:16", "1:1", "4:5", "2.39:1"}

REQUIRED_SCENE_FIELDS = {
    "id": str,
    "duration": (int, float),
    "image_prompt": str,
    "motion_prompt": str,
    "narration": str,
    "music_cue": str,
}

SCENE_ID_PATTERN = re.compile(r"^SCENE_[0-9]{2,3}$")


def validate_storyboard(storyboard_path: Path) -> list[str]:
    """Validate storyboard.json and return list of errors (empty if valid)."""
    errors: list[str] = []

    if not storyboard_path.exists():
        return [f"File not found: {storyboard_path}"]

    try:
        data = json.loads(storyboard_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"Invalid JSON syntax: {exc}"]

    if not isinstance(data, dict):
        return ["Root of storyboard.json must be a JSON object."]

    # Check required top-level keys and types
    for field, expected_type in REQUIRED_TOP_LEVEL.items():
        if field not in data:
            errors.append(f"Missing required top-level field: '{field}'")
        elif not isinstance(data[field], expected_type) or isinstance(data[field], bool):
            errors.append(
                f"Top-level field '{field}' must be of type {expected_type}, got {type(data[field]).__name__}."
            )

    if "project_title" in data and isinstance(data["project_title"], str) and not data["project_title"].strip():
        errors.append("Top-level field 'project_title' cannot be empty.")

    if "total_duration_seconds" in data and isinstance(data["total_duration_seconds"], (int, float)) and not isinstance(data["total_duration_seconds"], bool):
        if data["total_duration_seconds"] <= 0:
            errors.append("Top-level field 'total_duration_seconds' must be greater than 0.")

    if "aspect_ratio" in data and isinstance(data["aspect_ratio"], str):
        if data["aspect_ratio"] not in ALLOWED_ASPECT_RATIOS:
            errors.append(
                f"Invalid 'aspect_ratio': '{data['aspect_ratio']}'. Allowed: {sorted(ALLOWED_ASPECT_RATIOS)}"
            )

    scenes = data.get("scenes")
    if isinstance(scenes, list):
        if len(scenes) == 0:
            errors.append("'scenes' must contain at least one scene.")

        seen_ids: set[str] = set()
        calculated_duration = 0.0

        for idx, scene in enumerate(scenes):
            label = f"scenes[{idx}]"
            if not isinstance(scene, dict):
                errors.append(f"{label} must be a JSON object.")
                continue

            for field, expected_type in REQUIRED_SCENE_FIELDS.items():
                if field not in scene:
                    errors.append(f"{label}: missing required field '{field}'")
                elif not isinstance(scene[field], expected_type) or isinstance(scene[field], bool):
                    errors.append(
                        f"{label}.{field}: expected {expected_type}, got {type(scene[field]).__name__}."
                    )

            scene_id = scene.get("id")
            if isinstance(scene_id, str):
                if not SCENE_ID_PATTERN.match(scene_id):
                    errors.append(f"{label}.id: '{scene_id}' must match pattern ^SCENE_[0-9]{{2,3}}$.")
                elif scene_id in seen_ids:
                    errors.append(f"{label}.id: duplicate scene ID '{scene_id}'.")
                else:
                    seen_ids.add(scene_id)

            duration = scene.get("duration")
            if isinstance(duration, (int, float)) and not isinstance(duration, bool):
                if duration < 1 or duration > 60:
                    errors.append(f"{label}.duration: {duration} must be between 1 and 60 seconds.")
                else:
                    calculated_duration += duration

            for prompt_field, min_len in [("image_prompt", 10), ("motion_prompt", 5), ("music_cue", 3)]:
                val = scene.get(prompt_field)
                if isinstance(val, str) and len(val.strip()) < min_len:
                    errors.append(
                        f"{label}.{prompt_field}: too short (minimum {min_len} non-whitespace characters)."
                    )

        # Check total duration consistency
        total_dur = data.get("total_duration_seconds")
        if (
            isinstance(total_dur, (int, float))
            and not isinstance(total_dur, bool)
            and calculated_duration > 0
            and abs(total_dur - calculated_duration) > 1e-6
        ):
            errors.append(
                f"Duration mismatch: total_duration_seconds is {total_dur}, "
                f"but sum of scene durations is {calculated_duration}."
            )

    return errors


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Validate storyboard.json schema")
    parser.add_argument("path", type=Path, nargs="?", default=Path("storyboard.json"))
    args = parser.parse_args()

    errors = validate_storyboard(args.path)

    if errors:
        print(f"VALIDATION FAILED for '{args.path}' ({len(errors)} error(s)):")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(f"VALIDATION PASSED: '{args.path}' follows the storyboard schema.")
    return 0


if __name__ == "__main__":
    sys.exit(main())