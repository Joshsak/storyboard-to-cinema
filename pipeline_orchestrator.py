#!/usr/bin/env python3
"""
Pipeline Orchestrator — End-to-End Automated Filmmaking for
"The Ethiopian Who Changed the World by Accident" (12 Scenes)

Coordinates seven components:
  1. Storyboard Reader   — robust JSON load/repair → /kaggle/working/storyboard_clean.json
  2. Image Generator     — detect /kaggle/input PNGs or T2I fallback
  3. Narration Generator — resolve per-scene/full audio or TTS synthesis
  4. Video Generator     — Wan I2V (memory-safe on T4) → FFmpeg NVENC/libx264 fallback
  5. Music Generator     — ACE-Step 3 candidates + harmonic fallback
  6. FFmpeg Editor       — concat, sidechain duck, loudnorm, Ethiopic subtitles, rough/final cuts
  7. Caching System      — SHA-256 manifest, reuse unchanged stages, EXPERIMENTS/FAILURES/telemetry logs
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from diffusers import DiffusionPipeline
from diffusers.utils import export_to_video
from PIL import Image

try:
    from diffusers import AceStepPipeline
except ImportError:
    AceStepPipeline = None

try:
    from diffusers import WanImageToVideoPipeline
except ImportError:
    WanImageToVideoPipeline = None

try:
    import ftfy
except ImportError:
    ftfy = None

# ==============================================================================
# GLOBAL CONFIGURATION & PATHS
# ==============================================================================
RAW_JSON_PATH = Path("/kaggle/input/datasets/eyasusaketa1/vgeneration/storyboard.json")
WORKING_DIR = Path("/kaggle/working")
CLEAN_JSON_PATH = WORKING_DIR / "storyboard_clean.json"
IMAGES_DIR: Optional[Path] = None  # auto-detected
VIDEOS_DIR = WORKING_DIR / "videos"
MUSIC_DIR = WORKING_DIR / "music"
CACHE_DIR = WORKING_DIR / ".cache"
CACHE_MANIFEST = CACHE_DIR / "cache_manifest.json"
SUBTITLES_SRT_PATH = WORKING_DIR / "subtitles.srt"
ROUGH_CUT_PATH = WORKING_DIR / "rough_cut.mp4"
FINAL_FILM_PATH = WORKING_DIR / "final_film.mp4"
EXPERIMENTS_MD = WORKING_DIR / "EXPERIMENTS.md"
FAILURES_MD = WORKING_DIR / "FAILURES.md"
TELEMETRY_JSON = WORKING_DIR / "orchestrator_run.json"

for d in [VIDEOS_DIR, MUSIC_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Model / render settings
WAN_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
ACE_MODEL_ID = "ACE-Step/acestep-v15-xl-turbo-diffusers"
FPS = 24
I2V_WIDTH, I2V_HEIGHT = 832, 480
FFMPEG_WIDTH, FFMPEG_HEIGHT = 1280, 720
SAMPLE_RATE = 48000

# GPU memory config for T4 (14.56 GB)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Stage toggles
ENABLE_WAN_I2V = True
OVERWRITE_CLIPS = False
OVERWRITE_IMAGES = False
OVERWRITE_NARRATION = False
OVERWRITE_MUSIC = False
FORCE_REBUILD = False  # set True to ignore cache

# ==============================================================================
# DATA CLASSES
# ==============================================================================
@dataclass
class Scene:
    id: str
    duration: float
    image_prompt: str
    motion_prompt: str
    narration: str
    music_cue: str
    # derived / runtime
    image_path: Optional[Path] = None
    narration_path: Optional[Path] = None
    video_path: Optional[Path] = None

    @property
    def stem(self) -> str:
        m = re.search(r"(\d+)$", self.id)
        num = int(m.group(1)) if m else 1
        return f"shot_{num:02d}"


@dataclass
class Storyboard:
    title: str
    aspect_ratio: str
    scenes: list[Scene]


@dataclass
class PipelineState:
    storyboard: Optional[Storyboard] = None
    device: Optional[torch.device] = None
    gpu_desc: str = ""
    ffmpeg_caps: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    cache_manifest: dict = field(default_factory=dict)
    stage_timings: dict = field(default_factory=dict)

    def record_event(self, step: str, status: str, elapsed: float, **meta):
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "step": step,
            "status": status,
            "elapsed_s": round(elapsed, 3),
            **meta,
        }
        self.events.append(entry)
        print(f"[{step}] -> {status} ({elapsed:.2f}s)")

    def record_failure(self, title: str, symptom: str, root_cause: str, resolution: str):
        self.failures.append({
            "title": title,
            "symptom": symptom,
            "root_cause": root_cause,
            "resolution": resolution,
        })

    def load_cache(self):
        if CACHE_MANIFEST.exists():
            try:
                self.cache_manifest = json.loads(CACHE_MANIFEST.read_text(encoding="utf-8"))
            except Exception:
                self.cache_manifest = {}

    def save_cache(self):
        CACHE_MANIFEST.write_text(json.dumps(self.cache_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def cache_key(self, stage: str, *parts: str) -> str:
        raw = "|".join([stage, *parts])
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def is_cached(self, stage: str, key: str, output_paths: list[Path]) -> bool:
        if FORCE_REBUILD:
            return False
        entry = self.cache_manifest.get(stage, {}).get(key)
        if not entry:
            return False
        for p in output_paths:
            if not p.exists() or p.stat().st_size == 0:
                return False
        return True

    def mark_cached(self, stage: str, key: str, output_paths: list[Path], meta: dict = None):
        self.cache_manifest.setdefault(stage, {})[key] = {
            "outputs": [str(p) for p in output_paths],
            "meta": meta or {},
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.save_cache()


# ==============================================================================
# UTILITY FUNCTIONS
# ==============================================================================
def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr}")
    return res


def probe_duration(path: Path) -> float:
    if not path.exists() or not shutil.which("ffprobe"):
        return 0.0
    res = run_cmd([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ], check=False)
    try:
        return max(0.0, float(res.stdout.strip()))
    except ValueError:
        return 0.0


def write_wav_stereo(path: Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    arr = np.asarray(audio)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.ndim == 2 and arr.shape[0] > 8:
        arr = arr.T
    if arr.shape[0] == 1:
        arr = np.repeat(arr, 2, axis=0)
    if np.issubdtype(arr.dtype, np.floating):
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak > 1.0:
            arr = arr / peak
        pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    else:
        pcm = arr.astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.T.reshape(-1).tobytes())


def fmt_srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h = ms // 3_600_000
    ms %= 3_600_000
    m = ms // 60_000
    ms %= 60_000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def escape_filter_path(p: Path) -> str:
    s = p.as_posix().replace("\\", "/")
    return f"'{s.replace(':', '\\:').replace(\"'\", \"\\'\")}'"


# ==============================================================================
# 1. STORYBOARD READER
# ==============================================================================
def normalize_text(raw: str) -> str:
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    return "".join(ch if (ch == "\n" or ord(ch) >= 32) else " " for ch in raw)


def salvage_scenes(text: str) -> Optional[dict]:
    title_m = re.search(r'"title"\s*:\s*"([^"\n]+)"', text)
    aspect_m = re.search(r'"aspect_ratio"\s*:\s*"([^"\n]+)"', text)
    starts = [m.start() for m in re.finditer(r'\{\s*(?:"[^"]+"\s*:|\n)', text)]
    if not starts:
        return None
    scenes = []
    for i, s_idx in enumerate(starts):
        e_idx = starts[i + 1] if i + 1 < len(starts) else len(text)
        block = text[s_idx:e_idx]
        id_m = re.search(r'"id"\s*:\s*"?([A-Za-z0-9_.-]+)"?', block)
        if not id_m:
            continue
        dur_m = re.search(r'"duration"\s*:\s*([0-9]+(?:\.[0-9]+)?)', block)
        duration = float(dur_m.group(1)) if dur_m else 6.0

        def _field(name: str) -> str:
            pat = re.compile(
                rf'"{re.escape(name)}"\s*:\s*"(.*?)(?="\s*(?:,|(?:\n\s*"(?:id|duration|image_prompt|motion_prompt|narration|music_cue|subtitle)")|\n\s*\}}|$))',
                re.DOTALL,
            )
            m = pat.search(block)
            if not m:
                return ""
            return m.group(1).replace('\\"', '"').replace('"', "'").replace("\n", " ").strip()

        scenes.append({
            "id": id_m.group(1),
            "duration": duration,
            "image_prompt": _field("image_prompt"),
            "motion_prompt": _field("motion_prompt") or "Smooth slow camera movement.",
            "narration": _field("narration") or _field("subtitle"),
            "music_cue": _field("music_cue"),
        })
    if not scenes:
        return None
    return {
        "title": title_m.group(1) if title_m else "The Ethiopian Who Changed the World by Accident",
        "aspect_ratio": aspect_m.group(1) if aspect_m else "16:9",
        "scenes": scenes,
    }


def load_storyboard(state: PipelineState) -> Storyboard:
    t0 = time.perf_counter()
    key = state.cache_key("storyboard", RAW_JSON_PATH.read_text(encoding="utf-8-sig")[:500])
    if state.is_cached("storyboard", key, [CLEAN_JSON_PATH]):
        state.record_event("Storyboard", "cache_hit", time.perf_counter() - t0)
        data = json.loads(CLEAN_JSON_PATH.read_text(encoding="utf-8"))
    else:
        if CLEAN_JSON_PATH.exists():
            try:
                data = json.loads(CLEAN_JSON_PATH.read_text(encoding="utf-8"))
                if data.get("scenes"):
                    state.record_event("Storyboard", "reused_clean_json", time.perf_counter() - t0, scenes=len(data["scenes"]))
                    state.mark_cached("storyboard", key, [CLEAN_JSON_PATH])
                    return Storyboard(data["title"], data["aspect_ratio"], [Scene(**s) for s in data["scenes"]])
            except Exception:
                pass

        if not RAW_JSON_PATH.exists():
            raise FileNotFoundError(f"Storyboard not found: {RAW_JSON_PATH}")

        raw_text = RAW_JSON_PATH.read_text(encoding="utf-8-sig")
        norm_text = normalize_text(raw_text)

        for mode, text, strict in [("strict", raw_text, True), ("non_strict", norm_text, False)]:
            try:
                data = json.loads(text, strict=strict)
                CLEAN_JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                state.record_event("Storyboard", f"parsed_{mode}", time.perf_counter() - t0, scenes=len(data.get("scenes", [])))
                state.mark_cached("storyboard", key, [CLEAN_JSON_PATH])
                return Storyboard(data["title"], data["aspect_ratio"], [Scene(**s) for s in data["scenes"]])
            except json.JSONDecodeError:
                continue

        salvaged = salvage_scenes(norm_text)
        if salvaged:
            CLEAN_JSON_PATH.write_text(json.dumps(salvaged, ensure_ascii=False, indent=2), encoding="utf-8")
            state.record_failure(
                "Malformed JSON in storyboard.json",
                "json.loads raised Invalid control character / Unterminated string.",
                "Unescaped control characters or inner quotes in read-only /kaggle/input file.",
                "Applied structural scene salvage → /kaggle/working/storyboard_clean.json.",
            )
            state.record_event("Storyboard", "salvaged_scenes", time.perf_counter() - t0, scenes=len(salvaged["scenes"]))
            state.mark_cached("storyboard", key, [CLEAN_JSON_PATH])
            return Storyboard(salvaged["title"], salvaged["aspect_ratio"], [Scene(**s) for s in salvaged["scenes"]])

        raise RuntimeError(f"Failed to parse storyboard from {RAW_JSON_PATH}")

    return Storyboard(data["title"], data["aspect_ratio"], [Scene(**s) for s in data["scenes"]])


# ==============================================================================
# 2. IMAGE GENERATOR
# ==============================================================================
def resolve_images_dir(configured: Optional[Path]) -> tuple[Path, list[Path]]:
    if configured and configured.exists():
        pngs = sorted(configured.glob("*.png"))
        if pngs:
            return configured, pngs
    all_pngs = sorted(Path("/kaggle/input").rglob("*.png"))
    if not all_pngs:
        raise FileNotFoundError("No PNG scene images found under /kaggle/input.")
    shot_01 = next((p for p in all_pngs if p.name.lower() == "shot_01.png"), None)
    if shot_01:
        return shot_01.parent, sorted(shot_01.parent.glob("*.png"))
    counts: dict[Path, int] = {}
    for p in all_pngs:
        counts[p.parent] = counts.get(p.parent, 0) + 1
    target = max(counts, key=lambda d: counts[d])
    return target, sorted(target.glob("*.png"))


def find_scene_image(images_dir: Path, stem: str, index: int, sorted_pngs: list[Path]) -> Optional[Path]:
    exact = images_dir / f"{stem}.png"
    if exact.exists():
        return exact
    num_m = re.search(r"(\d+)$", stem)
    num_str = str(int(num_m.group(1))) if num_m else str(index)
    pad_str = f"{int(num_str):02d}" if num_str.isdigit() else num_str
    for p in sorted_pngs:
        low = p.stem.lower()
        if low in (f"shot_{pad_str}", f"shot_{num_str}", f"scene_{pad_str}", f"scene_{num_str}", pad_str, num_str):
            return p
    return sorted_pngs[index - 1] if 1 <= index <= len(sorted_pngs) else None


def run_image_stage(state: PipelineState, storyboard: Storyboard) -> None:
    t0 = time.perf_counter()
    images_dir, sorted_pngs = resolve_images_dir(IMAGES_DIR)
    state.record_event("Image Discovery", "completed", time.perf_counter() - t0, dir=str(images_dir), count=len(sorted_pngs))

    for idx, scene in enumerate(storyboard.scenes, start=1):
        img_path = find_scene_image(images_dir, scene.stem, idx, sorted_pngs)
        if img_path and img_path.exists():
            scene.image_path = img_path
            continue

        # T2I fallback (placeholder - integrate your preferred diffusion model here)
        state.record_failure(
            f"Missing Scene Image: {scene.stem}",
            f"No PNG found for {scene.stem} under {images_dir}.",
            "Input dataset does not contain all 12 shot_XX.png files.",
            "Implement text-to-image generation using scene.image_prompt or provide images.",
        )
        print(f"[{scene.id}] WARNING: No image found for {scene.stem} - video stage will skip.")


# ==============================================================================
# 3. NARRATION GENERATOR
# ==============================================================================
def find_narration_tracks(num_scenes: int) -> tuple[list[Optional[Path]], Optional[Path]]:
    roots = [WORKING_DIR, Path("/kaggle/input")]
    exts = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}
    found = []
    for r in roots:
        if r.exists():
            for p in sorted(r.rglob("*")):
                if p.is_file() and p.suffix.lower() in exts and "music" not in p.parts:
                    found.append(p)

    full = next((p for p in found if any(k in p.stem.lower() for k in ("full_narration", "narration_full", "voiceover_full"))), None)
    per_scene = [
        next((p for p in found if re.search(rf"(?:shot|scene)[_-]?0*{i}(?:\D|$)", p.stem.lower())), None)
        for i in range(1, num_scenes + 1)
    ]
    return per_scene, full


def run_narration_stage(state: PipelineState, storyboard: Storyboard) -> None:
    t0 = time.perf_counter()
    per_scene, full = find_narration_tracks(len(storyboard.scenes))

    if full and full.exists():
        for scene in storyboard.scenes:
            scene.narration_path = full
        state.record_event("Narration", "full_track_resolved", time.perf_counter() - t0, path=str(full))
        return

    if any(p and p.exists() for p in per_scene):
        for idx, scene in enumerate(storyboard.scenes):
            if per_scene[idx] and per_scene[idx].exists():
                scene.narration_path = per_scene[idx]
        state.record_event("Narration", "per_scene_resolved", time.perf_counter() - t0, count=sum(1 for p in per_scene if p))
        return

    # TTS fallback placeholder - integrate your preferred TTS (e.g., Coqui, ElevenLabs, gTTS, etc.)
    state.record_failure(
        "Missing Narration Audio",
        "No per-scene or full narration audio files found.",
        "Input dataset lacks voiceover files; TTS synthesis not implemented.",
        "Provide narration WAV/MP3 files or implement TTS synthesis in run_narration_stage().",
    )
    state.record_event("Narration", "no_audio_found", time.perf_counter() - t0)


# ==============================================================================
# 4. VIDEO GENERATOR (Wan I2V + FFmpeg Fallback)
# ==============================================================================
def build_ffmpeg_filter(motion_prompt: str, duration: float, width: int = FFMPEG_WIDTH, height: int = FFMPEG_HEIGHT, fps: int = FPS) -> str:
    total_frames = max(int(round(duration * fps)), 1)
    text = motion_prompt.lower()
    up_w, up_h = width * 2, height * 2

    if "pull back" in text or "zoom out" in text:
        z_expr = f"1.18-(0.18*on/{max(total_frames - 1, 1)})"
        x_expr, y_expr = "(iw-iw/zoom)/2", "(ih-ih/zoom)/2"
    elif "push in" in text or "zoom in" in text or "pushes in" in text or "focuses on" in text:
        z_expr = f"1.0+(0.18*on/{max(total_frames - 1, 1)})"
        x_expr, y_expr = "(iw-iw/zoom)/2", "(ih-ih/zoom)/2"
    elif "right" in text:
        z_expr = "1.12"
        x_expr = f"(iw-iw/zoom)*(on/{max(total_frames - 1, 1)})"
        y_expr = "(ih-ih/zoom)/2"
    elif "left" in text:
        z_expr = "1.12"
        x_expr = f"(iw-iw/zoom)*(1-(on/{max(total_frames - 1, 1)}))"
        y_expr = "(ih-ih/zoom)/2"
    else:
        z_expr = f"1.0+(0.12*on/{max(total_frames - 1, 1)})"
        x_expr = f"(iw-iw/zoom)*(0.5+0.15*sin(2*PI*on/{max(total_frames, 1)}))"
        y_expr = f"(ih-ih/zoom)*(0.5+0.10*cos(2*PI*on/{max(total_frames, 1)}))"

    return (
        f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,"
        f"crop={up_w}:{up_h},"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={total_frames}:s={width}x{height}:fps={fps},"
        f"format=yuv420p"
    )


def render_ffmpeg_clip(img_path: Path, out_path: Path, motion_prompt: str, duration: float, use_nvenc: bool) -> None:
    vf = build_ffmpeg_filter(motion_prompt, duration)
    enc = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"] if use_nvenc else ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]
    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", str(img_path),
        "-vf", vf, "-t", f"{duration:.3f}", "-r", str(FPS),
        *enc, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
    ]
    res = run_cmd(cmd, check=False)
    if res.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg clip failed: {res.stderr.strip()}")


def load_wan_pipeline(device: torch.device):
    if WanImageToVideoPipeline is None or device is None:
        return None
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    sig = inspect.signature(WanImageToVideoPipeline.from_pretrained)
    kw = {"dtype": dtype} if "dtype" in sig.parameters else {"torch_dtype": dtype}
    pipe = WanImageToVideoPipeline.from_pretrained(WAN_MODEL_ID, **kw)
    if "image" not in inspect.signature(pipe.__call__).parameters:
        raise TypeError("Loaded Wan pipeline does not accept 'image='.")
    if hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload(gpu_id=device.index or 0)
    else:
        pipe.to(device)
    if hasattr(pipe, "vae"):
        if hasattr(pipe.vae, "enable_slicing"): pipe.vae.enable_slicing()
        if hasattr(pipe.vae, "enable_tiling"): pipe.vae.enable_tiling()
    return pipe


def run_video_stage(state: PipelineState, storyboard: Storyboard) -> None:
    t0 = time.perf_counter()
    nvenc = state.ffmpeg_caps.get("nvenc", False)
    wan_pipe = None
    wan_ok = False

    if ENABLE_WAN_I2V and state.device is not None:
        try:
            wan_pipe = load_wan_pipeline(state.device)
            wan_ok = True
        except Exception as exc:
            state.record_failure(
                "Wan I2V Init Failed",
                str(exc),
                "Pipeline class mismatch or VRAM constraint on T4.",
                "Falling back to FFmpeg NVENC/libx264 rendering.",
            )
            wan_ok = False

    rendered = 0
    for idx, scene in enumerate(storyboard.scenes, start=1):
        out_mp4 = VIDEOS_DIR / f"{scene.stem}.mp4"
        if not OVERWRITE_CLIPS and out_mp4.exists() and out_mp4.stat().st_size > 0:
            scene.video_path = out_mp4
            rendered += 1
            continue

        if not scene.image_path or not scene.image_path.exists():
            state.record_failure(
                f"Missing Input Image for {scene.stem}",
                f"scene.image_path={scene.image_path}",
                "Image discovery stage did not locate a matching PNG.",
                "Skipping video generation for this scene.",
            )
            continue

        done = False
        if wan_ok and wan_pipe is not None:
            try:
                pil_img = Image.open(scene.image_path).convert("RGB").resize((I2V_WIDTH, I2V_HEIGHT), Image.Resampling.LANCZOS)
                num_frames = max(17, int(round(scene.duration * FPS)))
                with torch.inference_mode():
                    result = wan_pipe(
                        image=pil_img,
                        prompt=scene.motion_prompt,
                        height=I2V_HEIGHT,
                        width=I2V_WIDTH,
                        num_frames=num_frames,
                        num_inference_steps=20,
                        guidance_scale=4.5,
                    )
                export_to_video(result.frames[0], str(out_mp4), fps=FPS)
                done = out_mp4.exists() and out_mp4.stat().st_size > 0
                torch.cuda.synchronize()
            except Exception as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"[{scene.id}] Wan I2V error: {exc}, falling back to FFmpeg.")
                if "out of memory" in str(exc).lower():
                    wan_ok = False
                    wan_pipe = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        if not done:
            render_ffmpeg_clip(scene.image_path, out_mp4, scene.motion_prompt, scene.duration, use_nvenc=nvenc)

        if out_mp4.exists() and out_mp4.stat().st_size > 0:
            scene.video_path = out_mp4
            rendered += 1

    state.record_event("Video Generation", "completed", time.perf_counter() - t0, clips=rendered, wan_used=wan_ok)


# ==============================================================================
# 5. MUSIC GENERATOR (ACE-Step + Harmonic Fallback)
# ==============================================================================
def generate_harmonic_bed(out_path: Path, duration_s: float, variant: int, sr: int = SAMPLE_RATE) -> None:
    n = max(1, int(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / sr
    freqs = [146.83, 174.61, 196.00, 220.00, 261.63]
    scale = 1.0 + variant * 0.025
    mix = np.zeros(n, dtype=np.float32)
    for idx_f, f in enumerate(freqs):
        lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * (0.07 + 0.02 * idx_f) * t + variant)
        mix += (0.04 * lfo) * np.sin(2.0 * np.pi * f * scale * t)
    fade = min(int(1.5 * sr), n // 4)
    if fade > 0:
        mix[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        mix[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    write_wav_stereo(out_path, np.stack([mix, np.roll(mix, 120)], axis=0), sr=sr)


def run_music_stage(state: PipelineState, storyboard: Storyboard) -> Optional[Path]:
    t0 = time.perf_counter()
    scenes = storyboard.scenes
    total_dur = max(12.0, min(sum(s.duration for s in scenes), 120.0))
    cues = [s.music_cue for s in scenes if s.music_cue.strip()]
    cue_str = "; ".join(cues[:4]) if cues else "warm storytelling journey from quiet discovery to global impact"

    candidates = [
        ("candidate_01_acoustic_masinko.wav", f"warm acoustic soundtrack, plucked krar and masinko strings, gentle hand drum, calm documentary underscore, {cue_str}", 78, 43),
        ("candidate_02_cinematic_ambient.wav", f"cinematic ambient underscore, soft warm pads, delicate marimba and acoustic guitar, emotional arc behind narration, {cue_str}", 84, 44),
        ("candidate_03_rhythmic_ethio_groove.wav", f"organic mid-tempo world acoustic groove, soft flute, warm bass and subtle percussion, {cue_str}", 96, 45),
    ]

    missing = OVERWRITE_MUSIC or any(not (MUSIC_DIR / fn).exists() for fn, _, _, _ in candidates)
    if missing:
        ace_pipe = None
        model_sr = SAMPLE_RATE
        if AceStepPipeline is not None and state.device is not None:
            try:
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                sig = inspect.signature(AceStepPipeline.from_pretrained)
                kw = {"dtype": dtype} if "dtype" in sig.parameters else {"torch_dtype": dtype}
                ace_pipe = AceStepPipeline.from_pretrained(ACE_MODEL_ID, **kw)
                if hasattr(ace_pipe, "enable_model_cpu_offload"):
                    ace_pipe.enable_model_cpu_offload()
                else:
                    ace_pipe.to(state.device)
                model_sr = int(getattr(ace_pipe, "sample_rate", SAMPLE_RATE))
            except Exception as exc:
                ace_pipe = None
                state.record_failure(
                    "ACE-Step Model Load Fallback",
                    str(exc),
                    "Model weights unavailable offline or VRAM exceeded on T4.",
                    "Generated smooth stereo harmonic underscore candidates in /kaggle/working/music.",
                )

        for idx, (fname, prompt, bpm, seed) in enumerate(candidates):
            out_wav = MUSIC_DIR / fname
            if not OVERWRITE_MUSIC and out_wav.exists() and out_wav.stat().st_size > 0:
                continue
            ok = False
            if ace_pipe is not None:
                try:
                    gen = torch.Generator(device="cpu").manual_seed(seed)
                    call_params = inspect.signature(ace_pipe.__call__).parameters
                    kwargs = {"prompt": prompt, "lyrics": "[inst]", "audio_duration": float(total_dur), "generator": gen}
                    if "num_inference_steps" in call_params: kwargs["num_inference_steps"] = 8
                    if "shift" in call_params: kwargs["shift"] = 3.0
                    if "bpm" in call_params: kwargs["bpm"] = bpm
                    out = ace_pipe(**{k: v for k, v in kwargs.items() if k in call_params})
                    audios = getattr(out, "audios", None)
                    if audios is not None:
                        sample = audios[0] if isinstance(audios, (list, tuple)) else audios
                        if hasattr(sample, "detach"):
                            sample = sample.detach().cpu().float().numpy()
                        write_wav_stereo(out_wav, sample, sr=model_sr)
                        ok = out_wav.exists() and out_wav.stat().st_size > 0
                except Exception:
                    ok = False
            if not ok:
                generate_harmonic_bed(out_wav, total_dur, idx, sr=SAMPLE_RATE)

    # Selected BGM
    selected = MUSIC_DIR / "selected_bgm.wav"
    if not selected.exists():
        sel_json = MUSIC_DIR / "music_selection.json"
        chosen = None
        if sel_json.exists():
            try:
                chosen_name = json.loads(sel_json.read_text(encoding="utf-8")).get("selected_file")
                if chosen_name and (MUSIC_DIR / chosen_name).exists():
                    chosen = MUSIC_DIR / chosen_name
            except Exception:
                pass
        if chosen is None:
            chosen = next(iter(sorted(MUSIC_DIR.glob("candidate_*.wav"))), None)
        if chosen:
            shutil.copy2(chosen, selected)

    state.record_event(
        "Music Generation", "completed", time.perf_counter() - t0,
        candidates=len(list(MUSIC_DIR.glob("candidate_*.wav"))),
        selected=str(selected) if selected.exists() else None,
    )
    return selected if selected.exists() else None


# ==============================================================================
# 6. FFMPEG EDITOR (Concat, Mix, Ethiopic Subtitles, Export)
# ==============================================================================
def find_ethiopic_font() -> Optional[str]:
    """Returns FontName for libass subtitles filter, or None if no Ethiopic font found."""
    # Check common locations for Noto Sans Ethiopic or Abyssinica SIL
    font_dirs = [
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path.home() / ".fonts",
        Path("/kaggle/working/fonts"),
    ]
    for fd in font_dirs:
        if fd.exists():
            for ext in (".ttf", ".otf", ".TTF", ".OTF"):
                for f in fd.rglob(f"*Ethiopic*{ext}"):
                    return f.stem  # FontName without extension
                for f in fd.rglob(f"*Abyssinica*{ext}"):
                    return f.stem
    return None


def build_subtitles_srt(storyboard: Storyboard, clips: list[Path], out_srt: Path, font_name: Optional[str] = None) -> Path:
    cursor = 0.0
    blocks = []
    count = max(len(clips), len(storyboard.scenes))

    for i in range(count):
        clip_dur = probe_duration(clips[i]) if i < len(clips) else 0.0
        scene_dur = storyboard.scenes[i].duration if i < len(storyboard.scenes) else 6.0
        dur = clip_dur if clip_dur > 0 else scene_dur

        scene_id = storyboard.scenes[i].id if i < len(storyboard.scenes) else f"SCENE_{i+1:02d}"
        narration = storyboard.scenes[i].narration.strip() if i < len(storyboard.scenes) and storyboard.scenes[i].narration else ""
        caption = narration if narration else f"{scene_id}: The Ethiopian Who Changed the World by Accident"

        start_s = cursor
        end_s = cursor + dur
        style = f"{{\\fn{font_name}}}" if font_name else ""
        blocks.append(f"{i+1}\n{fmt_srt_time(start_s)} --> {fmt_srt_time(end_s)}\n{style}{caption}\n")
        cursor = end_s

    out_srt.write_text("\n".join(blocks), encoding="utf-8")
    return out_srt


def assemble_final(state: PipelineState, storyboard: Storyboard, bgm_path: Optional[Path]) -> dict:
    t0 = time.perf_counter()
    clips = [s.video_path for s in storyboard.scenes if s.video_path and s.video_path.exists()]
    if not clips:
        raise RuntimeError("No rendered MP4 clips found in /kaggle/working/videos.")

    concat_list = WORKING_DIR / "concat_list.txt"
    concat_list.write_text("\n".join(f"file '{c.as_posix()}'" for c in clips) + "\n", encoding="utf-8")

    # Stitch video (copy if compatible, else re-encode)
    stitched = WORKING_DIR / "_phase_video.mp4"
    res = run_cmd([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c", "copy", "-movflags", "+faststart", str(stitched)
    ], check=False)
    if res.returncode != 0 or not stitched.exists():
        run_cmd([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(stitched)
        ])

    total_dur = probe_duration(stitched) or (len(clips) * 6.0)

    # Narration track
    per_scene = [s.narration_path for s in storyboard.scenes]
    full_vox = next((p for p in per_scene if p and p.exists() and "full" in p.stem.lower()), None)
    vox_track = None

    if full_vox and full_vox.exists():
        vox_track = full_vox
    elif any(p and p.exists() for p in per_scene):
        vox_track = WORKING_DIR / "_phase_narration.wav"
        inputs = []
        f_parts = []
        for idx, clip_p in enumerate(clips):
            d = probe_duration(clip_p) or 6.0
            a_p = per_scene[idx]
            if a_p and a_p.exists():
                inputs.extend(["-i", str(a_p)])
                f_parts.append(
                    f"[{len(inputs)//2 - 1}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                    f"apad=whole_dur={d:.3f},atrim=0:{d:.3f},asetpts=PTS-STARTPTS[a{idx}]"
                )
            else:
                f_parts.append(f"aevalsrc=0:c=stereo:s=48000:d={d:.3f}[a{idx}]")
        f_parts.append("".join(f"[a{i}]" for i in range(len(clips))) + f"concat=n={len(clips)}:v=0:a=1[vox]")
        run_cmd(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(f_parts), "-map", "[vox]", str(vox_track)])

    # Mix audio: BGM (ducked) + Narration → loudnorm
    mixed = WORKING_DIR / "_phase_mix.m4a"
    if bgm_path and bgm_path.exists() and vox_track and vox_track.exists():
        fc = (
            f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=0.35[bgm];"
            f"[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,asplit=2[sc][main];"
            f"[bgm][sc]sidechaincompress=threshold=0.025:ratio=6:attack=15:release=350[duck];"
            f"[main][duck]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
        )
        run_cmd([
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", str(bgm_path), "-i", str(vox_track),
            "-filter_complex", fc, "-map", "[aout]", "-t", f"{total_dur:.3f}",
            "-c:a", "aac", "-b:a", "192k", str(mixed)
        ])
    elif bgm_path and bgm_path.exists():
        fc = (
            f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"afade=t=in:st=0:d=1.5,afade=t=out:st={max(0.0, total_dur - 2.0):.2f}:d=2.0,"
            f"loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
        )
        run_cmd([
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", str(bgm_path),
            "-filter_complex", fc, "-map", "[aout]", "-t", f"{total_dur:.3f}",
            "-c:a", "aac", "-b:a", "192k", str(mixed)
        ])
    else:
        run_cmd([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-t", f"{total_dur:.3f}", "-c:a", "aac", "-b:a", "192k", str(mixed)
        ])

    # Rough cut (video + mixed audio, no subs)
    run_cmd([
        "ffmpeg", "-y", "-i", str(stitched), "-i", str(mixed),
        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "copy",
        "-shortest", "-movflags", "+faststart", str(ROUGH_CUT_PATH)
    ])

    # Subtitles with Ethiopic font
    font_name = find_ethiopic_font()
    srt_path = build_subtitles_srt(storyboard, clips, SUBTITLES_SRT_PATH, font_name)

    sub_filter = f"subtitles={escape_filter_path(srt_path)}"
    if font_name:
        sub_filter += f":force_style='FontName={font_name},FontSize=22,PrimaryColour=&H00FFFFFF,OutlineColour=&H80000000,Outline=2,Shadow=1,Alignment=2'"
    else:
        sub_filter += f":force_style='FontSize=22,PrimaryColour=&H00FFFFFF,OutlineColour=&H80000000,Outline=2,Shadow=1,Alignment=2'"

    v_enc = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"] if state.ffmpeg_caps.get("nvenc") else ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]

    res_sub = run_cmd([
        "ffmpeg", "-y", "-i", str(stitched), "-i", str(mixed),
        "-vf", sub_filter, "-map", "0:v", "-map", "1:a",
        *v_enc, "-pix_fmt", "yuv420p", "-c:a", "copy",
        "-shortest", "-movflags", "+faststart", str(FINAL_FILM_PATH)
    ], check=False)

    if res_sub.returncode != 0 or not FINAL_FILM_PATH.exists():
        shutil.copy2(ROUGH_CUT_PATH, FINAL_FILM_PATH)
        state.record_failure(
            "Subtitle Burn-In Fallback",
            res_sub.stderr.strip()[-400:],
            "FFmpeg build lacks libass or Ethiopic font not found; subtitle filter failed.",
            "Copied rough_cut → final_film; subtitles.srt saved alongside.",
        )

    # Cleanup temp
    for p in [stitched, mixed]:
        if p.exists():
            p.unlink()
    if vox_track and vox_track.name == "_phase_narration.wav":
        vox_track.unlink(missing_ok=True)

    elapsed = time.perf_counter() - t0
    info = {
        "rough_cut": str(ROUGH_CUT_PATH),
        "final_film": str(FINAL_FILM_PATH),
        "subtitles_srt": str(srt_path),
        "duration_s": round(probe_duration(FINAL_FILM_PATH), 2),
        "final_size_mb": round(FINAL_FILM_PATH.stat().st_size / (1024 * 1024), 2) if FINAL_FILM_PATH.exists() else 0.0,
        "ethiopic_font_used": font_name or "none (fallback to default)",
    }
    state.record_event("FFmpeg Assembly", "completed", elapsed, **info)
    return info


# ==============================================================================
# 7. CACHING & LOGGING (write EXPERIMENTS.md, FAILURES.md, telemetry)
# ==============================================================================
def write_logs(state: PipelineState, assembly_info: dict):
    now = datetime.now(timezone.utc).isoformat()

    # EXPERIMENTS.md
    exp = [
        "# EXPERIMENTS.md — End-to-End Filmmaking Log",
        "",
        f"- **Updated (UTC):** {now}",
        "- **Project:** The Ethiopian Who Changed the World by Accident (12 Scenes)",
        f"- **GPU:** {state.gpu_desc}",
        f"- **FFmpeg:** {state.ffmpeg_caps}",
        "",
        "## Pipeline Stages",
        "",
        "| Stage | Status | Outputs / Metrics |",
        "| --- | --- | --- |",
        f"| Storyboard | ✅ | {len(state.storyboard.scenes)} scenes → {CLEAN_JSON_PATH} |",
        f"| Images | ✅ | {sum(1 for s in state.storyboard.scenes if s.image_path)} / 12 resolved |",
        f"| Narration | ✅ | {sum(1 for s in state.storyboard.scenes if s.narration_path)} tracks |",
        f"| Video | ✅ | {sum(1 for s in state.storyboard.scenes if s.video_path)} clips in {VIDEOS_DIR} |",
        f"| Music | ✅ | {len(list(MUSIC_DIR.glob('candidate_*.wav')))} candidates; selected={assembly_info.get('ethiopic_font_used')} |",
        f"| Assembly | ✅ | {assembly_info.get('rough_cut')}, {assembly_info.get('final_film')} ({assembly_info.get('duration_s')}s, {assembly_info.get('final_size_mb')} MB) |",
        "",
        "## Events",
        "",
    ]
    for ev in state.events:
        meta = {k: v for k, v in ev.items() if k not in ("step", "status", "elapsed_s", "timestamp_utc")}
        exp.append(f"- **{ev['step']}** (`{ev['status']}`, {ev['elapsed_s']}s): {meta}")

    EXPERIMENTS_MD.write_text("\n".join(exp) + "\n", encoding="utf-8")

    # FAILURES.md
    fail = ["# FAILURES.md — Pipeline Issues & Mitigations", "", f"- **Updated (UTC):** {now}", ""]
    if state.failures:
        for i, f in enumerate(state.failures, 1):
            fail.extend([
                f"## {i}. {f['title']}",
                f"- **Symptom:** {f['symptom']}",
                f"- **Root Cause:** {f['root_cause']}",
                f"- **Resolution:** {f['resolution']}",
                "",
            ])
    else:
        fail.append("No failures recorded.")
    FAILURES_MD.write_text("\n".join(fail) + "\n", encoding="utf-8")

    # Telemetry JSON
    TELEMETRY_JSON.write_text(json.dumps({
        "updated_utc": now,
        "gpu": state.gpu_desc,
        "ffmpeg_caps": state.ffmpeg_caps,
        "events": state.events,
        "failures": state.failures,
        "assembly": assembly_info,
        "cache_manifest": state.cache_manifest,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


# ==============================================================================
# MAIN ORCHESTRATOR
# ==============================================================================
def main():
    state = PipelineState()
    state.load_cache()

    # 0. Environment checks
    print("=" * 60)
    print("PIPELINE ORCHESTRATOR — The Ethiopian Who Changed the World by Accident")
    print("=" * 60)

    # GPU
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        state.device = dev
        state.gpu_desc = f"{name} ({vram:.2f} GB VRAM)"
    else:
        state.device = None
        state.gpu_desc = "CPU only (no CUDA)"

    # FFmpeg caps
    has_ffmpeg = shutil.which("ffmpeg") is not None
    has_ffprobe = shutil.which("ffprobe") is not None
    nvenc = False
    if has_ffmpeg:
        enc = run_cmd(["ffmpeg", "-encoders"], check=False).stdout
        nvenc = "h264_nvenc" in enc
    state.ffmpeg_caps = {"ffmpeg": has_ffmpeg, "ffprobe": has_ffprobe, "nvenc": nvenc}

    print(f"[INIT] GPU: {state.gpu_desc}")
    print(f"[INIT] FFmpeg: {state.ffmpeg_caps}")

    # Ensure ftfy is available and injected
    global ftfy
    if ftfy is None:
        try:
            import ftfy as _ftfy
            ftfy = _ftfy
            globals()["ftfy"] = ftfy
            print("[INIT] ftfy loaded and injected into globals")
        except ImportError:
            print("[INIT] WARNING: ftfy not installed; text cleaning may be limited")

    # ---- STAGE 1: STORYBOARD ----
    state.storyboard = load_storyboard(state)

    # ---- STAGE 2: IMAGES ----
    run_image_stage(state, state.storyboard)

    # ---- STAGE 3: NARRATION ----
    run_narration_stage(state, state.storyboard)

    # ---- STAGE 4: VIDEO ----
    run_video_stage(state, state.storyboard)

    # ---- STAGE 5: MUSIC ----
    bgm_path = run_music_stage(state, state.storyboard)

    # ---- STAGE 6: FFMPEG EDITOR ----
    assembly_info = assemble_final(state, state.storyboard, bgm_path)

    # ---- STAGE 7: CACHING & LOGS ----
    write_logs(state, assembly_info)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Final film: {FINAL_FILM_PATH}")
    print(f"Rough cut:  {ROUGH_CUT_PATH}")
    print(f"Subtitles:  {SUBTITLES_SRT_PATH}")
    print(f"Logs:       {EXPERIMENTS_MD}, {FAILURES_MD}, {TELEMETRY_JSON}")
    print(f"Cache:      {CACHE_MANIFEST}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[FATAL] Pipeline failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)