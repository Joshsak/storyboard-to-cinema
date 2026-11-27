import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

ASPECT_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
    "2.39:1": (1920, 804),
}


def resolve_shot_path(audio_dir: Path, scene_id: str, index: int) -> Path:
    match = re.search(r"(\d+)$", scene_id)
    num = int(match.group(1)) if match else index
    return audio_dir / f"shot_{num:02d}.wav"


def get_wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate) if rate else 0.0


def run_cmd(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")


def create_radio_cut(
    storyboard_path: Path,
    audio_dir: Path,
    output_path: Path,
    music_path: Path | None = None,
    music_volume: float = 0.15,
    fit_to_storyboard: bool = False,
    pad_seconds: float = 0.5,
) -> int:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("Error: 'ffmpeg' and 'ffprobe' must be installed and on PATH.", file=sys.stderr)
        return 1

    if not storyboard_path.exists():
        print(f"Error: Storyboard not found at '{storyboard_path}'.", file=sys.stderr)
        return 1

    data = json.loads(storyboard_path.read_text(encoding="utf-8"))
    scenes = data.get("scenes", [])
    if not isinstance(scenes, list) or not scenes:
        print("Error: No scenes found in storyboard.", file=sys.stderr)
        return 1

    aspect_ratio = str(data.get("aspect_ratio", "16:9"))
    width, height = ASPECT_RESOLUTIONS.get(aspect_ratio, (1920, 1080))

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        scene_audio_clips: list[Path] = []
        total_seconds = 0.0

        for idx, scene in enumerate(scenes, start=1):
            scene_id = str(scene.get("id", f"SCENE_{idx:02d}"))
            storyboard_dur = float(scene.get("duration", 5.0))
            wav_path = resolve_shot_path(audio_dir, scene_id, idx)
            padded_wav = tmp_dir / f"narration_{idx:02d}.wav"

            if wav_path.exists():
                actual_dur = get_wav_duration(wav_path)
                if fit_to_storyboard:
                    target_dur = storyboard_dur
                    if actual_dur > target_dur + 0.15:
                        print(
                            f"[{scene_id}] Warning: narration ({actual_dur:.2f}s) exceeds storyboard duration ({target_dur:.2f}s); trimming."
                        )
                else:
                    target_dur = max(storyboard_dur, actual_dur + pad_seconds)

                run_cmd([
                    "ffmpeg", "-y",
                    "-i", str(wav_path),
                    "-af", f"apad=whole_dur={target_dur},atrim=0:{target_dur},asetpts=PTS-STARTPTS,aresample=24000",
                    "-ac", "1",
                    "-c:a", "pcm_s16le",
                    str(padded_wav),
                ])
            else:
                target_dur = storyboard_dur
                print(f"[{scene_id}] Missing {wav_path}; inserting {target_dur:.2f}s silence.")
                run_cmd([
                    "ffmpeg", "-y",
                    "-f", "lavfi",
                    "-i", f"anullsrc=r=24000:cl=mono:d={target_dur}",
                    "-c:a", "pcm_s16le",
                    str(padded_wav),
                ])

            total_seconds += target_dur
            scene_audio_clips.append(padded_wav)

        concat_list = tmp_dir / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in scene_audio_clips) + "\n",
            encoding="utf-8",
        )
        merged_narration = tmp_dir / "full_narration.wav"
        run_cmd([
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_list),
            "-c:a", "pcm_s16le",
            str(merged_narration),
        ])

        # Input indices:
        # 0: black video (color lavfi)
        # 1: merged_narration.wav
        # 2+: background music input(s)
        fade_out_start = max(0.0, total_seconds - 2.0)
        if music_path and music_path.exists():
            music_input_args = ["-stream_loop", "-1", "-i", str(music_path)]
            music_filter = (
                f"[2:a]atrim=0:{total_seconds},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d=1.5,afade=t=out:st={fade_out_start}:d=2.0,"
                f"volume={music_volume}[bgm]"
            )
        else:
            if music_path:
                print(f"Warning: Music file '{music_path}' not found; generating temporary ambient bed.")
            music_input_args = [
                "-f", "lavfi",
                "-i", f"sine=frequency=146.83:sample_rate=24000:duration={total_seconds}",
                "-f", "lavfi",
                "-i", f"sine=frequency=220.00:sample_rate=24000:duration={total_seconds}",
            ]
            music_filter = (
                f"[2:a][3:a]amix=inputs=2:duration=first,"
                f"lowpass=f=450,"
                f"afade=t=in:st=0:d=2.0,afade=t=out:st={fade_out_start}:d=2.0,"
                f"volume={min(music_volume, 0.06)}[bgm]"
            )

        filter_complex = (
            f"{music_filter};"
            f"[1:a][bgm]amix=inputs=2:duration=first:weights=1.0 1.0,loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
        )

        run_cmd([
            "ffmpeg", "-y",
            "-f", "lavfi",
            "-i", f"color=c=black:s={width}x{height}:r=24:d={total_seconds}",
            "-i", str(merged_narration),
            *music_input_args,
            "-map", "0:v:0",
            "-filter_complex", filter_complex,
            "-map", "[aout]",
            "-c:v", "libx264",
            "-tune", "stillimage",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            str(output_path),
        ])

    print(f"Created radio cut: {output_path} ({total_seconds:.1f}s, {width}x{height})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a radio cut MP4 with black video, narration, and temp music.")
    parser.add_argument("--storyboard", type=Path, default=Path("storyboard.json"), help="Path to storyboard.json")
    parser.add_argument("--audio-dir", type=Path, default=Path("assets/audio"), help="Directory containing shot_XX.wav")
    parser.add_argument("--music", type=Path, default=None, help="Optional temporary music audio file")
    parser.add_argument("--music-volume", type=float, default=0.15, help="Background music volume level")
    parser.add_argument("--pad", type=float, default=0.5, help="Silence padding after each narration clip in seconds")
    parser.add_argument(
        "--fit-to-storyboard",
        action="store_true",
        help="Trim/pad narration strictly to storyboard scene durations instead of fitting full audio",
    )
    parser.add_argument("--out", type=Path, default=Path("output/radio_cut.mp4"), help="Output MP4 path")
    args = parser.parse_args()

    return create_radio_cut(
        storyboard_path=args.storyboard,
        audio_dir=args.audio_dir,
        output_path=args.out,
        music_path=args.music,
        music_volume=args.music_volume,
        fit_to_storyboard=args.fit_to_storyboard,
        pad_seconds=args.pad,
    )


if __name__ == "__main__":
    raise SystemExit(main())
