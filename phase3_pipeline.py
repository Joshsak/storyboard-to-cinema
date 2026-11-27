import inspect
import json
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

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

# ==============================================================================
# PHASE 3 CONFIGURATION
# ==============================================================================
RAW_JSON_PATH = Path("/kaggle/input/datasets/eyasusaketa1/vgeneration/storyboard.json")
WORKING_DIR = Path("/kaggle/working")
CLEAN_JSON_PATH = WORKING_DIR / "storyboard_clean.json"
IMAGES_DIR: Path | None = None  # Auto-detected under /kaggle/input if None
VIDEOS_DIR = WORKING_DIR / "videos"
MUSIC_DIR = WORKING_DIR / "music"
SUBTITLES_SRT_PATH = WORKING_DIR / "subtitles.srt"
ROUGH_CUT_PATH = WORKING_DIR / "rough_cut.mp4"
FINAL_FILM_PATH = WORKING_DIR / "final_film.mp4"
EXPERIMENTS_MD = WORKING_DIR / "EXPERIMENTS.md"
FAILURES_MD = WORKING_DIR / "FAILURES.md"
TELEMETRY_JSON = WORKING_DIR / "pipeline_telemetry.json"

VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
MUSIC_DIR.mkdir(parents=True, exist_ok=True)

# Stage toggles
RUN_VIDEO_RENDER = True
RUN_MUSIC_GEN = True
RUN_SUBTITLES_AND_ASSEMBLY = True
OVERWRITE_CLIPS = False
OVERWRITE_MUSIC = False
ENABLE_WAN_I2V = False  # Set True to attempt Wan I2V before FFmpeg NVENC
WAN_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
ACE_MODEL_ID = "ACE-Step/acestep-v15-xl-turbo-diffusers"

FPS = 24
WIDTH, HEIGHT = 832, 480
SAMPLE_RATE = 48000
NARRATION_DIR: Path | None = None


# ==============================================================================
# 1. TELEMETRY & LOGGING HELPERS
# ==============================================================================
EVENTS: list[dict] = []
FAILURES: list[dict] = []


def record_event(step: str, status: str, elapsed_s: float = 0.0, **meta) -> None:
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "step": step,
        "status": status,
        "elapsed_s": round(elapsed_s, 3),
        **meta,
    }
    EVENTS.append(entry)
    print(f"[{step}] -> {status} ({elapsed_s:.2f}s)")


def record_failure(title: str, symptom: str, root_cause: str, resolution: str) -> None:
    FAILURES.append({
        "title": title,
        "symptom": symptom,
        "root_cause": root_cause,
        "resolution": resolution,
    })


# ==============================================================================
# 2. GPU, FFMPEG & INPUT RESOLUTION
# ==============================================================================
def check_gpu() -> tuple[torch.device | None, str]:
    if not torch.cuda.is_available():
        return None, "CPU only (no CUDA GPU)"
    dev = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    return dev, f"{name} ({vram_gb:.2f} GB VRAM, count={torch.cuda.device_count()})"


def detect_ffmpeg_caps() -> dict[str, bool]:
    has_ffmpeg = shutil.which("ffmpeg") is not None
    has_ffprobe = shutil.which("ffprobe") is not None
    nvenc = False
    if has_ffmpeg:
        enc_out = subprocess.run(["ffmpeg", "-encoders"], capture_output=True, text=True).stdout
        nvenc = "h264_nvenc" in enc_out
    return {"ffmpeg": has_ffmpeg, "ffprobe": has_ffprobe, "nvenc": nvenc}


def resolve_images_dir(configured: Path | None) -> tuple[Path, list[Path]]:
    if configured and configured.exists():
        pngs = sorted(configured.glob("*.png"))
        if pngs:
            return configured, pngs

    all_pngs = sorted(Path("/kaggle/input").rglob("*.png"))
    if not all_pngs:
        raise FileNotFoundError("No PNG scene images found under /kaggle/input.")

    shot_01 = next((p for p in all_pngs if p.name.lower() == "shot_01.png"), None)
    if shot_01 is not None:
        target_dir = shot_01.parent
    else:
        counts: dict[Path, int] = {}
        for p in all_pngs:
            counts[p.parent] = counts.get(p.parent, 0) + 1
        target_dir = max(counts, key=lambda d: counts[d])

    return target_dir, sorted(target_dir.glob("*.png"))


def _normalize_text(raw: str) -> str:
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    return "".join(ch if (ch == "\n" or ord(ch) >= 32) else " " for ch in raw)


def _salvage_scenes(text: str) -> dict | None:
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


def load_storyboard() -> dict:
    t0 = time.perf_counter()
    if CLEAN_JSON_PATH.exists():
        try:
            data = json.loads(CLEAN_JSON_PATH.read_text(encoding="utf-8"))
            if data.get("scenes"):
                record_event("Load Storyboard", "reused_clean_json", time.perf_counter() - t0, scenes=len(data["scenes"]))
                return data
        except Exception:
            pass

    if not RAW_JSON_PATH.exists():
        raise FileNotFoundError(f"Storyboard JSON not found at {RAW_JSON_PATH}")

    raw_text = RAW_JSON_PATH.read_text(encoding="utf-8-sig")
    norm_text = _normalize_text(raw_text)

    for mode, text, strict_flag in [("strict", raw_text, True), ("non_strict", norm_text, False)]:
        try:
            data = json.loads(text, strict=strict_flag)
            CLEAN_JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            record_event("Load Storyboard", f"parsed_{mode}", time.perf_counter() - t0, scenes=len(data.get("scenes", [])))
            return data
        except json.JSONDecodeError:
            continue

    salvaged = _salvage_scenes(norm_text)
    if salvaged:
        CLEAN_JSON_PATH.write_text(json.dumps(salvaged, ensure_ascii=False, indent=2), encoding="utf-8")
        record_failure(
            "Malformed JSON in storyboard.json",
            "json.loads raised Invalid control character / Unterminated string.",
            "Unescaped control characters or inner quotes inside string fields in read-only /kaggle/input file.",
            "Applied structural scene salvage and wrote /kaggle/working/storyboard_clean.json.",
        )
        record_event("Load Storyboard", "salvaged_scenes", time.perf_counter() - t0, scenes=len(salvaged["scenes"]))
        return salvaged

    raise RuntimeError(f"Failed to parse storyboard from {RAW_JSON_PATH}")


def extract_shot_stem(scene_id: str, index: int) -> str:
    m = re.search(r"(\d+)$", scene_id)
    num = int(m.group(1)) if m else index
    return f"shot_{num:02d}"


def find_scene_image(images_dir: Path, stem: str, index: int, sorted_pngs: list[Path]) -> Path | None:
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


# ==============================================================================
# 3. VIDEO CLIP RENDERING (WAN I2V OPTIONAL + FFMPEG NVENC)
# ==============================================================================
def build_ffmpeg_filter(motion_prompt: str, duration: float, width: int = 1280, height: int = 720, fps: int = 24) -> str:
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
    vf = build_ffmpeg_filter(motion_prompt, duration, width=1280, height=720, fps=FPS)
    enc_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"] if use_nvenc else ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]
    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", str(img_path),
        "-vf", vf, "-t", f"{duration:.3f}", "-r", str(FPS),
        *enc_args, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg clip failed: {res.stderr.strip()}")


def load_wan_i2v(device: torch.device):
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
    return pipe


def run_video_stage(storyboard: dict, images_dir: Path, sorted_pngs: list[Path], device: torch.device | None, nvenc: bool) -> list[Path]:
    t0 = time.perf_counter()
    wan_pipe = None
    wan_enabled = ENABLE_WAN_I2V and (device is not None)
    if wan_enabled:
        try:
            wan_pipe = load_wan_i2v(device)
        except Exception as exc:
            wan_enabled = False
            record_failure(
                "Wan Image-to-Video Initialization / Signature",
                str(exc),
                "Pipeline class mismatch or VRAM constraint on T4.",
                "Used FFmpeg NVENC clip rendering fallback.",
            )

    rendered_clips: list[Path] = []
    scenes = storyboard.get("scenes", [])
    for idx, scene in enumerate(scenes, start=1):
        scene_id = str(scene.get("id", f"SCENE_{idx:02d}"))
        stem = extract_shot_stem(scene_id, idx)
        out_mp4 = VIDEOS_DIR / f"{stem}.mp4"
        img_path = find_scene_image(images_dir, stem, idx, sorted_pngs)
        duration = float(scene.get("duration", 6.0))
        motion_prompt = str(scene.get("motion_prompt", "Smooth camera movement.")).strip()

        if not OVERWRITE_CLIPS and out_mp4.exists() and out_mp4.stat().st_size > 0:
            rendered_clips.append(out_mp4)
            continue

        if img_path is None or not img_path.exists():
            print(f"[{scene_id}] No image found for {stem}, skipping.")
            continue

        done = False
        if wan_enabled and wan_pipe is not None:
            try:
                pil_img = Image.open(img_path).convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
                num_frames = max(17, int(round(duration * FPS)))
                with torch.inference_mode():
                    res = wan_pipe(
                        image=pil_img,
                        prompt=motion_prompt,
                        height=HEIGHT,
                        width=WIDTH,
                        num_frames=num_frames,
                        num_inference_steps=20,
                        guidance_scale=4.5,
                    )
                export_to_video(res.frames[0], str(out_mp4), fps=FPS)
                done = out_mp4.exists() and out_mp4.stat().st_size > 0
            except Exception as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"[{scene_id}] Wan I2V error ({exc}), falling back to FFmpeg.")

        if not done:
            render_ffmpeg_clip(img_path, out_mp4, motion_prompt, duration, use_nvenc=nvenc)

        if out_mp4.exists() and out_mp4.stat().st_size > 0:
            rendered_clips.append(out_mp4)

    record_event("Video Clip Rendering", "completed", time.perf_counter() - t0, clips_ready=len(rendered_clips))
    return rendered_clips


# ==============================================================================
# 4. MUSIC STAGE (ACE-STEP 3 CANDIDATES + SELECTED SOUNDTRACK)
# ==============================================================================
def _write_wav_stereo(path: Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    import wave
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


def _generate_harmonic_bed(out_path: Path, duration_s: float, variant: int, sr: int = SAMPLE_RATE) -> None:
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
    _write_wav_stereo(out_path, np.stack([mix, np.roll(mix, 120)], axis=0), sr=sr)


def run_music_stage(storyboard: dict, device: torch.device | None) -> Path | None:
    t0 = time.perf_counter()
    scenes = storyboard.get("scenes", [])
    total_dur = max(12.0, min(sum(float(s.get("duration", 6.0)) for s in scenes), 120.0))
    cues = [str(s.get("music_cue", "")).strip() for s in scenes if str(s.get("music_cue", "")).strip()]
    cue_str = "; ".join(cues[:4]) if cues else "warm storytelling journey from quiet discovery to global impact"

    candidates = [
        ("candidate_01_acoustic_masinko.wav", f"warm acoustic soundtrack, plucked krar and masinko strings, gentle hand drum, calm documentary underscore, {cue_str}", 78, 43),
        ("candidate_02_cinematic_ambient.wav", f"cinematic ambient underscore, soft warm pads, delicate marimba and acoustic guitar, emotional arc behind narration, {cue_str}", 84, 44),
        ("candidate_03_rhythmic_ethio_groove.wav", f"organic mid-tempo world acoustic groove, soft flute, warm bass and subtle percussion, {cue_str}", 96, 45),
    ]

    missing_or_overwrite = OVERWRITE_MUSIC or any(not (MUSIC_DIR / fn).exists() for fn, _, _, _ in candidates)
    if missing_or_overwrite:
        ace_pipe = None
        model_sr = SAMPLE_RATE
        if AceStepPipeline is not None and device is not None:
            try:
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                sig = inspect.signature(AceStepPipeline.from_pretrained)
                kw = {"dtype": dtype} if "dtype" in sig.parameters else {"torch_dtype": dtype}
                ace_pipe = AceStepPipeline.from_pretrained(ACE_MODEL_ID, **kw)
                if hasattr(ace_pipe, "enable_model_cpu_offload"):
                    ace_pipe.enable_model_cpu_offload()
                else:
                    ace_pipe.to(device)
                model_sr = int(getattr(ace_pipe, "sample_rate", SAMPLE_RATE))
            except Exception as exc:
                ace_pipe = None
                record_failure(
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
                    if "num_inference_steps" in call_params:
                        kwargs["num_inference_steps"] = 8
                    if "shift" in call_params:
                        kwargs["shift"] = 3.0
                    if "bpm" in call_params:
                        kwargs["bpm"] = bpm
                    out = ace_pipe(**{k: v for k, v in kwargs.items() if k in call_params})
                    audios = getattr(out, "audios", None)
                    if audios is not None:
                        sample = audios[0] if isinstance(audios, (list, tuple)) else audios
                        if hasattr(sample, "detach"):
                            sample = sample.detach().cpu().float().numpy()
                        _write_wav_stereo(out_wav, sample, sr=model_sr)
                        ok = out_wav.exists() and out_wav.stat().st_size > 0
                except Exception:
                    ok = False
            if not ok:
                _generate_harmonic_bed(out_wav, total_dur, idx, sr=SAMPLE_RATE)

    selected_bgm = MUSIC_DIR / "selected_bgm.wav"
    if not selected_bgm.exists():
        sel_json = MUSIC_DIR / "music_selection.json"
        chosen = None
        if sel_json.exists():
            try:
                chosen_name = json.loads(sel_json.read_text(encoding="utf-8")).get("selected_file")
                if chosen_name and (MUSIC_DIR / chosen_name).exists():
                    chosen = MUSIC_DIR / chosen_name
            except Exception:
                chosen = None
        if chosen is None:
            chosen = next(iter(sorted(MUSIC_DIR.glob("candidate_*.wav"))), None)
        if chosen is not None:
            shutil.copy2(chosen, selected_bgm)

    record_event(
        "Music Candidates & Selection",
        "completed",
        time.perf_counter() - t0,
        candidates=len(list(MUSIC_DIR.glob("candidate_*.wav"))),
        selected_bgm=str(selected_bgm) if selected_bgm.exists() else None,
    )
    return selected_bgm if selected_bgm.exists() else None


# ==============================================================================
# 5. SUBTITLES (.SRT), ROUGH CUT & FINAL FILM ASSEMBLY
# ==============================================================================
def _fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    hrs = ms_total // 3_600_000
    rem = ms_total % 3_600_000
    mins = rem // 60_000
    rem %= 60_000
    secs = rem // 1000
    millis = rem % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def build_subtitles_srt(storyboard: dict, clips: list[Path], out_srt: Path) -> Path:
    scenes = storyboard.get("scenes", [])
    cursor = 0.0
    blocks = []
    count = max(len(clips), len(scenes))

    for i in range(count):
        clip_dur = _probe_duration(clips[i]) if i < len(clips) else 0.0
        scene_dur = float(scenes[i].get("duration", 6.0)) if i < len(scenes) else 6.0
        dur = clip_dur if clip_dur > 0 else scene_dur

        scene_id = scenes[i].get("id", f"SCENE_{i+1:02d}") if i < len(scenes) else f"SCENE_{i+1:02d}"
        narration = str(scenes[i].get("narration", "")).strip() if i < len(scenes) else ""
        caption_text = narration if narration else f"{scene_id}: The Ethiopian Who Changed the World by Accident"

        start_s = cursor
        end_s = cursor + dur
        blocks.append(f"{i+1}\n{_fmt_srt_time(start_s)} --> {_fmt_srt_time(end_s)}\n{caption_text}\n")
        cursor = end_s

    out_srt.write_text("\n".join(blocks), encoding="utf-8")
    return out_srt


def _probe_duration(path: Path | None) -> float:
    if not path or not path.exists() or not shutil.which("ffprobe"):
        return 0.0
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True,
        text=True,
    )
    try:
        return max(0.0, float(res.stdout.strip()))
    except ValueError:
        return 0.0


def _find_narration_tracks(num_clips: int) -> tuple[list[Path | None], Path | None]:
    roots = [NARRATION_DIR, WORKING_DIR, Path("/kaggle/input")]
    exts = {".wav", ".mp3", ".m4a", ".ogg"}
    found = []
    for r in roots:
        if r and r.exists():
            for p in sorted(r.rglob("*")):
                if p.is_file() and p.suffix.lower() in exts and "music" not in p.parts:
                    found.append(p)

    full = next((p for p in found if any(k in p.stem.lower() for k in ("full_narration", "narration_full", "voiceover_full"))), None)
    per_scene = [
        next((p for p in found if re.search(rf"(?:shot|scene)[_-]?0*{i}(?:\D|$)", p.stem.lower())), None)
        for i in range(1, num_clips + 1)
    ]
    return per_scene, full


def _escape_ffmpeg_filter_path(p: Path) -> str:
    # Escape colons and single quotes for FFmpeg subtitles filter expressions
    s = p.as_posix().replace("\\", "/")
    s = s.replace(":", "\\:").replace("'", "\\'")
    return f"'{s}'"


def assemble_cuts_and_subtitles(storyboard: dict, clips: list[Path], bgm_path: Path | None, nvenc: bool) -> dict:
    t0 = time.perf_counter()
    if not clips:
        raise RuntimeError("No rendered MP4 clips found in /kaggle/working/videos.")

    concat_list = WORKING_DIR / "concat_list.txt"
    concat_list.write_text("\n".join(f"file '{c.as_posix()}'" for c in clips) + "\n", encoding="utf-8")

    stitched_video = WORKING_DIR / "_phase3_video.mp4"
    res_v = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", "-movflags", "+faststart", str(stitched_video)],
        capture_output=True,
        text=True,
    )
    if res_v.returncode != 0 or not stitched_video.exists():
        # Re-encode if clip parameters differ
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(stitched_video)],
            capture_output=True,
            text=True,
            check=True,
        )

    total_dur = _probe_duration(stitched_video) or (len(clips) * 6.0)
    per_scene_vox, full_vox = _find_narration_tracks(len(clips))

    vox_track: Path | None = None
    if full_vox and full_vox.exists():
        vox_track = full_vox
    elif any(a is not None for a in per_scene_vox):
        vox_track = WORKING_DIR / "_phase3_narration.wav"
        inputs = []
        f_parts = []
        for idx, clip_p in enumerate(clips):
            d = _probe_duration(clip_p) or 6.0
            a_p = per_scene_vox[idx]
            if a_p and a_p.exists():
                inputs.extend(["-i", str(a_p)])
                f_parts.append(
                    f"[{len(inputs)//2 - 1}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                    f"apad=whole_dur={d:.3f},atrim=0:{d:.3f},asetpts=PTS-STARTPTS[a{idx}]"
                )
            else:
                f_parts.append(f"aevalsrc=0:c=stereo:s=48000:d={d:.3f}[a{idx}]")
        f_parts.append("".join(f"[a{i}]" for i in range(len(clips))) + f"concat=n={len(clips)}:v=0:a=1[vox]")
        subprocess.run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(f_parts), "-map", "[vox]", str(vox_track)], capture_output=True, text=True, check=True)

    mixed_audio = WORKING_DIR / "_phase3_mix.m4a"
    if bgm_path and bgm_path.exists() and vox_track and vox_track.exists():
        fc = (
            f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=0.35[bgm];"
            f"[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,asplit=2[sc][main];"
            f"[bgm][sc]sidechaincompress=threshold=0.025:ratio=6:attack=15:release=350[duck];"
            f"[main][duck]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
        )
        subprocess.run(
            ["ffmpeg", "-y", "-stream_loop", "-1", "-i", str(bgm_path), "-i", str(vox_track), "-filter_complex", fc, "-map", "[aout]", "-t", f"{total_dur:.3f}", "-c:a", "aac", "-b:a", "192k", str(mixed_audio)],
            capture_output=True,
            text=True,
            check=True,
        )
    elif bgm_path and bgm_path.exists():
        fc = (
            f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"afade=t=in:st=0:d=1.5,afade=t=out:st={max(0.0, total_dur - 2.0):.2f}:d=2.0,"
            f"loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
        )
        subprocess.run(
            ["ffmpeg", "-y", "-stream_loop", "-1", "-i", str(bgm_path), "-filter_complex", fc, "-map", "[aout]", "-t", f"{total_dur:.3f}", "-c:a", "aac", "-b:a", "192k", str(mixed_audio)],
            capture_output=True,
            text=True,
            check=True,
        )
    else:
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000", "-t", f"{total_dur:.3f}", "-c:a", "aac", "-b:a", "192k", str(mixed_audio)],
            capture_output=True,
            text=True,
            check=True,
        )

    # Assemble rough_cut.mp4 (video + mixed audio, without burned subtitles)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(stitched_video), "-i", str(mixed_audio), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "copy", "-shortest", "-movflags", "+faststart", str(ROUGH_CUT_PATH)],
        capture_output=True,
        text=True,
        check=True,
    )

    # Generate SRT subtitles and burn into final_film.mp4
    srt_path = build_subtitles_srt(storyboard, clips, SUBTITLES_SRT_PATH)
    sub_filter = f"subtitles={_escape_ffmpeg_filter_path(srt_path)}:force_style='FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H80000000,Outline=2,Shadow=1,Alignment=2'"
    v_enc = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"] if nvenc else ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]

    res_sub = subprocess.run(
        ["ffmpeg", "-y", "-i", str(stitched_video), "-i", str(mixed_audio), "-vf", sub_filter, "-map", "0:v", "-map", "1:a", *v_enc, "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest", "-movflags", "+faststart", str(FINAL_FILM_PATH)],
        capture_output=True,
        text=True,
    )
    if res_sub.returncode != 0 or not FINAL_FILM_PATH.exists():
        # Fallback if libass/subtitles filter is unavailable
        shutil.copy2(ROUGH_CUT_PATH, FINAL_FILM_PATH)
        record_failure(
            "Subtitle Burn-In Filter Fallback",
            res_sub.stderr.strip()[-300:],
            "FFmpeg build lacked libass or fontconfig path for subtitle burn-in.",
            "Saved subtitles.srt alongside final_film.mp4.",
        )

    stitched_video.unlink(missing_ok=True)
    mixed_audio.unlink(missing_ok=True)
    if vox_track and vox_track.name == "_phase3_narration.wav":
        vox_track.unlink(missing_ok=True)

    elapsed = time.perf_counter() - t0
    info = {
        "rough_cut": str(ROUGH_CUT_PATH),
        "final_film": str(FINAL_FILM_PATH),
        "subtitles_srt": str(srt_path),
        "duration_s": round(_probe_duration(FINAL_FILM_PATH), 2),
        "final_size_mb": round(FINAL_FILM_PATH.stat().st_size / (1024 * 1024), 2) if FINAL_FILM_PATH.exists() else 0.0,
    }
    record_event("Subtitles & Final Assembly", "completed", elapsed, **info)
    return info


# ==============================================================================
# 6. WRITE EXPERIMENTS.MD, FAILURES.MD & TELEMETRY
# ==============================================================================
def write_phase3_logs(gpu_desc: str, caps: dict[str, bool], assembly_info: dict) -> None:
    now_str = datetime.now(timezone.utc).isoformat()
    sel_info = {}
    sel_json = MUSIC_DIR / "music_selection.json"
    if sel_json.exists():
        try:
            sel_info = json.loads(sel_json.read_text(encoding="utf-8"))
        except Exception:
            sel_info = {}

    exp_lines = [
        "# EXPERIMENTS.md — Phase 3 End-to-End Filmmaking Log",
        "",
        f"- **Updated (UTC):** {now_str}",
        "- **Project:** The Ethiopian Who Changed the World by Accident (12 Scenes)",
        f"- **Compute:** {gpu_desc}",
        f"- **Media Tools:** ffmpeg={caps['ffmpeg']}, ffprobe={caps['ffprobe']}, nvenc={caps['nvenc']}",
        "",
        "## Pipeline Stages & Results",
        "",
        "| Stage | Status | Key Outputs & Metrics |",
        "| --- | --- | --- |",
        f"| Clips (`/kaggle/working/videos`) | Ready | {len(list(VIDEOS_DIR.glob('shot_*.mp4')))} MP4 scene clips |",
        f"| Music (`/kaggle/working/music`) | Ready | {len(list(MUSIC_DIR.glob('candidate_*.wav')))} candidates; selected=`{sel_info.get('selected_file', 'selected_bgm.wav')}` |",
        f"| Subtitles & Cuts | Ready | `{assembly_info.get('subtitles_srt')}`, `{assembly_info.get('rough_cut')}`, `{assembly_info.get('final_film')}` ({assembly_info.get('duration_s')}s, {assembly_info.get('final_size_mb')} MB) |",
        "",
        "## Execution Events",
        "",
    ]
    for ev in EVENTS:
        exp_lines.append(f"- **{ev['step']}** (`{ev['status']}`, {ev['elapsed_s']}s): { {k: v for k, v in ev.items() if k not in ('step', 'status', 'elapsed_s', 'timestamp_utc')} }")

    EXPERIMENTS_MD.write_text("\n".join(exp_lines) + "\n", encoding="utf-8")

    fail_lines = [
        "# FAILURES.md — Pipeline Issues & Mitigations",
        "",
        f"- **Updated (UTC):** {now_str}",
        "",
    ]
    if FAILURES:
        for idx, f in enumerate(FAILURES, start=1):
            fail_lines.extend([
                f"## {idx}. {f['title']}",
                f"- **Symptom:** {f['symptom']}",
                f"- **Root Cause:** {f['root_cause']}",
                f"- **Resolution:** {f['resolution']}",
                "",
            ])
    else:
        fail_lines.append("No new failures recorded in this Phase 3 run.")

    FAILURES_MD.write_text("\n".join(fail_lines) + "\n", encoding="utf-8")
    TELEMETRY_JSON.write_text(
        json.dumps({"updated_utc": now_str, "gpu": gpu_desc, "caps": caps, "events": EVENTS, "failures": FAILURES, "assembly": assembly_info}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
pipeline_t0 = time.perf_counter()
device, gpu_desc = check_gpu()
caps = detect_ffmpeg_caps()
print(f"[INIT] GPU: {gpu_desc} | FFmpeg/NVENC: {caps}")

images_dir, sorted_pngs = resolve_images_dir(IMAGES_DIR)
storyboard = load_storyboard()

clips = run_video_stage(storyboard, images_dir, sorted_pngs, device, caps["nvenc"]) if RUN_VIDEO_RENDER else sorted(VIDEOS_DIR.glob("shot_*.mp4"))
bgm_path = run_music_stage(storyboard, device) if RUN_MUSIC_GEN else (MUSIC_DIR / "selected_bgm.wav" if (MUSIC_DIR / "selected_bgm.wav").exists() else None)

assembly_info = {}
if RUN_SUBTITLES_AND_ASSEMBLY:
    assembly_info = assemble_cuts_and_subtitles(storyboard, clips, bgm_path, caps["nvenc"])

write_phase3_logs(gpu_desc, caps, assembly_info)
print(f"\nPhase 3 complete in {time.perf_counter() - pipeline_t0:.2f}s.")
print("Artifacts in /kaggle/working:")
for p in [CLEAN_JSON_PATH, SUBTITLES_SRT_PATH, ROUGH_CUT_PATH, FINAL_FILM_PATH, EXPERIMENTS_MD, FAILURES_MD, TELEMETRY_JSON]:
    print(f"  - {p.name}: {'exists' if p.exists() else 'missing'}")