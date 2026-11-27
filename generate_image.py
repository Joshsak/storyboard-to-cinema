import argparse
import base64
import json
import os
import re
import sys
import time
from pathlib import Path

import requests


def extract_shot_filename(scene_id: str, index: int) -> str:
    """Maps SCENE_01 -> shot_01.png (or falls back to 1-based index)."""
    match = re.search(r"(\d+)$", scene_id)
    num = int(match.group(1)) if match else index
    return f"shot_{num:02d}.png"


def extract_image_bytes(resp: requests.Response) -> bytes:
    """Handles both raw image bytes and JSON base64 responses from Workers AI."""
    content_type = (resp.headers.get("Content-Type") or "").lower()
    if (
        "image/" in content_type
        or resp.content[:8] == b"\x89PNG\r\n\x1a\n"
        or resp.content[:2] == b"\xff\xd8"
    ):
        return resp.content

    payload = resp.json()
    result = payload.get("result") if isinstance(payload, dict) else None
    b64_img = None
    if isinstance(result, dict):
        b64_img = result.get("image")
    elif isinstance(payload, dict):
        b64_img = payload.get("image")

    if not b64_img or not isinstance(b64_img, str):
        raise RuntimeError(f"Unexpected Workers AI response format: {payload}")

    return base64.b64decode(b64_img)


def generate_images(
    storyboard_path: Path,
    output_dir: Path,
    model: str = "@cf/black-forest-labs/flux-1-schnell",
    skip_existing: bool = False,
    start_from: int = 1,
    delay_seconds: float = 1.5,
    max_retries: int = 6,
    steps: int = 4,
) -> int:
    if start_from < 1:
        print("Error: --start-from must be 1 or greater.", file=sys.stderr)
        return 1

    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not account_id or not api_token:
        print(
            "Error: Set both CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN environment variables.",
            file=sys.stderr,
        )
        return 1

    if not storyboard_path.exists():
        print(f"Error: Storyboard not found at '{storyboard_path}'.", file=sys.stderr)
        return 1

    try:
        data = json.loads(storyboard_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"Error: Invalid JSON in '{storyboard_path}': {exc}", file=sys.stderr)
        return 1

    scenes = data.get("scenes", [])
    if not isinstance(scenes, list) or not scenes:
        print("Error: No scenes found in storyboard.", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }

    generated_count = 0
    for idx, scene in enumerate(scenes, start=1):
        scene_id = str(scene.get("id", f"SCENE_{idx:02d}"))
        image_prompt = str(scene.get("image_prompt", "")).strip()
        filename = extract_shot_filename(scene_id, idx)
        out_path = output_dir / filename

        if idx < start_from:
            print(f"[{scene_id}] Before --start-from {start_from}, skipping -> {out_path}")
            continue

        if not image_prompt:
            print(f"[{scene_id}] Skipping empty image_prompt -> {out_path}")
            continue

        if skip_existing and out_path.exists():
            print(f"[{scene_id}] Exists, skipping -> {out_path}")
            continue

        print(f"[{scene_id}] Generating via Cloudflare Workers AI ({model}, steps={steps}) -> {out_path}")

        attempt = 0
        while True:
            try:
                resp = requests.post(
                    url,
                    headers=headers,
                    json={
                        "prompt": image_prompt,
                        "steps": steps,
                    },
                    timeout=120,
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"{resp.status_code}: {resp.text}", response=resp)

                if resp.status_code >= 400:
                    print(f"[{scene_id}] HTTP {resp.status_code}: {resp.text}", file=sys.stderr)
                    resp.raise_for_status()

                img_bytes = extract_image_bytes(resp)
                out_path.write_bytes(img_bytes)
                break
            except Exception as exc:
                attempt += 1
                status_code = getattr(getattr(exc, "response", None), "status_code", None)
                if (
                    status_code in (429, 500, 502, 503, 504)
                    or isinstance(exc, requests.Timeout)
                ) and attempt <= max_retries:
                    wait_sec = 5.0 * attempt
                    print(
                        f"[{scene_id}] Transient error ({exc}). Retry {attempt}/{max_retries} in {wait_sec:.1f}s...",
                        file=sys.stderr,
                    )
                    time.sleep(wait_sec)
                else:
                    print(f"[{scene_id}] Cloudflare error: {exc}", file=sys.stderr)
                    return 1

        generated_count += 1

        if delay_seconds > 0 and idx < len(scenes):
            time.sleep(delay_seconds)

    print(f"Done. Generated {generated_count} image(s) in '{output_dir}'.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate per-scene PNG images via Cloudflare Workers AI.")
    parser.add_argument("--storyboard", type=Path, default=Path("storyboard.json"), help="Path to storyboard.json")
    parser.add_argument("--out-dir", type=Path, default=Path("assets/images"), help="Output directory for PNG files")
    parser.add_argument(
        "--model",
        type=str,
        default="@cf/black-forest-labs/flux-1-schnell",
        help="Cloudflare Workers AI model ID",
    )
    parser.add_argument("--skip-existing", action="store_true", help="Skip shots whose PNG file already exists")
    parser.add_argument(
        "--start-from",
        type=int,
        default=1,
        help="1-based scene index to start generating from (e.g., 4 starts at SCENE_04)",
    )
    parser.add_argument("--delay", type=float, default=1.5, help="Seconds to pause between scene calls")
    parser.add_argument("--max-retries", type=int, default=6, help="Max retry attempts on transient errors")
    parser.add_argument("--steps", type=int, default=4, help="Inference steps (1-8 for flux-1-schnell)")
    args = parser.parse_args()

    return generate_images(
        storyboard_path=args.storyboard,
        output_dir=args.out_dir,
        model=args.model,
        skip_existing=args.skip_existing,
        start_from=args.start_from,
        delay_seconds=args.delay,
        max_retries=args.max_retries,
        steps=args.steps,
    )


if __name__ == "__main__":
    raise SystemExit(main())