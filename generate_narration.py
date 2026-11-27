import argparse
import json
import os
import re
import sys
import time
import wave
from pathlib import Path

from google import genai
from google.genai import errors, types


def extract_shot_filename(scene_id: str, index: int) -> str:
    """Maps SCENE_01 -> shot_01.wav (or falls back to 1-based index)."""
    match = re.search(r"(\d+)$", scene_id)
    num = int(match.group(1)) if match else index
    return f"shot_{num:02d}.wav"


def write_audio_part(out_path: Path, inline_data: types.Blob) -> None:
    """Writes WAV bytes directly or wraps raw PCM (24kHz, 16-bit, mono) into a WAV file."""
    data = inline_data.data
    if not data:
        raise ValueError("Empty audio bytes returned by Gemini TTS.")

    mime = (inline_data.mime_type or "").lower()
    if data[:4] == b"RIFF" or "wav" in mime:
        out_path.write_bytes(data)
        return

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(data)


def parse_retry_delay_seconds(exc: errors.APIError, default_wait: float = 26.0) -> float:
    """Extracts server retry delay if present, otherwise returns default_wait."""
    message = str(exc)
    match = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", message, re.IGNORECASE)
    if match:
        return max(default_wait, float(match.group(1)) + 2.0)
    return default_wait


def generate_narration(
    storyboard_path: Path,
    output_dir: Path,
    model: str = "gemini-3.8-flash-tts",
    voice_name: str = "Aoede",
    skip_existing: bool = False,
    start_from: int = 1,
    delay_seconds: float = 21.0,
    max_retries: int = 5,
) -> int:
    if start_from < 1:
        print("Error: --start-from must be 1 or greater.", file=sys.stderr)
        return 1

    if not os.environ.get("GEMINI_API_KEY"):
        print("Error: GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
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
    client = genai.Client()

    generated_count = 0
    for idx, scene in enumerate(scenes, start=1):
        scene_id = str(scene.get("id", f"SCENE_{idx:02d}"))
        narration = str(scene.get("narration", "")).strip()
        filename = extract_shot_filename(scene_id, idx)
        out_path = output_dir / filename

        if idx < start_from:
            print(f"[{scene_id}] Before --start-from {start_from}, skipping -> {out_path}")
            continue

        if not narration:
            print(f"[{scene_id}] Skipping empty narration -> {out_path}")
            continue

        if skip_existing and out_path.exists():
            print(f"[{scene_id}] Exists, skipping -> {out_path}")
            continue

        print(f"[{scene_id}] Generating narration -> {out_path}")

        attempt = 0
        response = None
        while True:
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=narration,
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=types.SpeechConfig(
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                    voice_name=voice_name
                                )
                            )
                        ),
                    ),
                )
                break
            except errors.APIError as exc:
                attempt += 1
                if exc.code == 429 and attempt <= max_retries:
                    wait_sec = parse_retry_delay_seconds(exc, default_wait=26.0)
                    print(
                        f"[{scene_id}] Rate limit (429). Retry {attempt}/{max_retries} after {wait_sec:.1f}s...",
                        file=sys.stderr,
                    )
                    time.sleep(wait_sec)
                else:
                    print(f"[{scene_id}] API error ({exc.code}): {exc.message}", file=sys.stderr)
                    return 1

        audio_saved = False
        for candidate in response.candidates or []:
            content = candidate.content
            if not content:
                continue
            for part in content.parts or []:
                if part.inline_data and part.inline_data.data:
                    write_audio_part(out_path, part.inline_data)
                    audio_saved = True
                    break
            if audio_saved:
                break

        if not audio_saved:
            print(f"[{scene_id}] Warning: No audio part returned for {scene_id}.", file=sys.stderr)
            return 1

        generated_count += 1

        if delay_seconds > 0 and idx < len(scenes):
            print(f"[{scene_id}] Waiting {delay_seconds:.1f}s to respect rate limits...")
            time.sleep(delay_seconds)

    print(f"Done. Generated {generated_count} audio file(s) in '{output_dir}'.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate per-scene narration WAV files from storyboard.json.")
    parser.add_argument("--storyboard", type=Path, default=Path("storyboard.json"), help="Path to storyboard.json")
    parser.add_argument("--out-dir", type=Path, default=Path("assets/audio"), help="Output directory for WAV files")
    parser.add_argument("--model", type=str, default="gemini-3.8-flash-tts", help="Gemini TTS model ID")
    parser.add_argument("--voice", type=str, default="Aoede", help="Prebuilt voice name")
    parser.add_argument("--skip-existing", action="store_true", help="Skip shots whose WAV file already exists")
    parser.add_argument(
        "--start-from",
        type=int,
        default=1,
        help="1-based scene index to start generating from (e.g., 4 starts at SCENE_04)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=21.0,
        help="Seconds to pause between API calls (21s fits ~3 RPM free tier; set 0 on paid tier)",
    )
    parser.add_argument("--max-retries", type=int, default=5, help="Max retry attempts on 429 rate limit")
    args = parser.parse_args()

    return generate_narration(
        storyboard_path=args.storyboard,
        output_dir=args.out_dir,
        model=args.model,
        voice_name=args.voice,
        skip_existing=args.skip_existing,
        start_from=args.start_from,
        delay_seconds=args.delay,
        max_retries=args.max_retries,
    )


if __name__ == "__main__":
    raise SystemExit(main())
