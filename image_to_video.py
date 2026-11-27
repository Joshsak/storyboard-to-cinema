import inspect
import json
import re
import shutil
import subprocess
from pathlib import Path

import torch
from diffusers import DiffusionPipeline, WanImageToVideoPipeline
from diffusers.utils import export_to_video
from PIL import Image

# ==============================================================================
# 1. PATHS & GPU CONFIGURATION
# ==============================================================================
JSON_PATH = Path("/kaggle/input/datasets/eyasusaketa1/vgeneration/storyboard.json")
CLEAN_JSON_PATH = Path("/kaggle/working/storyboard_clean.json")
IMAGES_DIR: Path | None = None
OUT_DIR = Path("/kaggle/working/videos")
OUT_DIR.mkdir(parents=True, exist_ok=True)

WAN_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"  # Or "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
FPS = 24
WIDTH, HEIGHT = 832, 480  # 16:9 multiple of 16 friendly to T4 VRAM
STRICT_GPU = False  # True = raise on Wan error; False = fall back to FFmpeg per scene
OVERWRITE_EXISTING = False  # Set True to overwrite clips already in /kaggle/working/videos
USE_WAN_FOR_NEW_CLIPS = True  # Set False to render directly with FFmpeg NVENC


def resolve_images_dir(configured_dir: Path | None) -> Path:
    if configured_dir is not None and configured_dir.exists() and list(configured_dir.glob("*.png")):
        return configured_dir

    input_root = Path("/kaggle/input")
    all_pngs = sorted(input_root.rglob("*.png"))
    if not all_pngs:
        found_files = [str(p) for p in sorted(input_root.rglob("*")) if p.is_file()][:30]
        raise FileNotFoundError(
            f"No .png files found under {input_root}. Sample files present: {found_files}"
        )

    shot_01 = next((p for p in all_pngs if p.name.lower() == "shot_01.png"), None)
    if shot_01 is not None:
        return shot_01.parent

    folder_counts: dict[Path, int] = {}
    for p in all_pngs:
        folder_counts[p.parent] = folder_counts.get(p.parent, 0) + 1
    return max(folder_counts, key=lambda d: folder_counts[d])


def find_scene_image(images_dir: Path, stem: str, index: int, all_sorted_pngs: list[Path]) -> Path | None:
    exact = images_dir / f"{stem}.png"
    if exact.exists():
        return exact

    num_match = re.search(r"(\d+)$", stem)
    num_str = str(int(num_match.group(1))) if num_match else str(index)
    padded_str = f"{int(num_str):02d}" if num_str.isdigit() else num_str

    for p in all_sorted_pngs:
        low = p.stem.lower()
        if low in (f"shot_{padded_str}", f"shot_{num_str}", f"scene_{padded_str}", f"scene_{num_str}", padded_str, num_str):
            return p

    if 1 <= index <= len(all_sorted_pngs):
        return all_sorted_pngs[index - 1]
    return None


def _normalize_text(raw_text: str) -> str:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    out = []
    for ch in text:
        code = ord(ch)
        if ch == "\n":
            out.append("\n")
        elif ch == "\t":
            out.append(" ")
        elif code < 32:
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def _salvage_scenes_from_text(text: str) -> dict | None:
    title_match = re.search(r'"title"\s*:\s*"([^"\n]+)"', text)
    aspect_match = re.search(r'"aspect_ratio"\s*:\s*"([^"\n]+)"', text)

    scene_starts = [m.start() for m in re.finditer(r'\{\s*(?:"[^"]+"\s*:|\n)', text)]
    if not scene_starts:
        return None

    scenes = []
    for idx, start in enumerate(scene_starts):
        end = scene_starts[idx + 1] if idx + 1 < len(scene_starts) else len(text)
        block = text[start:end]

        id_m = re.search(r'"id"\s*:\s*"?([A-Za-z0-9_.-]+)"?', block)
        if not id_m:
            continue

        dur_m = re.search(r'"duration"\s*:\s*([0-9]+(?:\.[0-9]+)?)', block)
        duration = float(dur_m.group(1)) if dur_m else 6.0

        def _extract_field(field_name: str) -> str:
            pat = re.compile(
                rf'"{re.escape(field_name)}"\s*:\s*"(.*?)(?="\s*(?:,|(?:\n\s*"(?:id|duration|image_prompt|motion_prompt|narration|music_cue)")|\n\s*\}}|$))',
                re.DOTALL,
            )
            m = pat.search(block)
            if not m:
                return ""
            val = m.group(1)
            return val.replace('\\"', '"').replace('"', "'").replace("\n", " ").strip()

        scenes.append({
            "id": id_m.group(1),
            "duration": duration,
            "image_prompt": _extract_field("image_prompt"),
            "motion_prompt": _extract_field("motion_prompt") or "Smooth slow camera movement.",
            "narration": _extract_field("narration"),
            "music_cue": _extract_field("music_cue"),
        })

    if not scenes:
        return None

    return {
        "title": title_match.group(1) if title_match else "Storyboard",
        "aspect_ratio": aspect_match.group(1) if aspect_match else "16:9",
        "scenes": scenes,
    }


def load_storyboard_json(path: Path) -> dict:
    raw_text = path.read_text(encoding="utf-8-sig")
    normalized = _normalize_text(raw_text)

    for label, candidate, strict_flag in [
        ("strict-original", raw_text, True),
        ("lenient-original", normalized, False),
    ]:
        try:
            data = json.loads(candidate, strict=strict_flag)
            CLEAN_JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[JSON] Parsed via '{label}'; clean copy written to {CLEAN_JSON_PATH}")
            return data
        except json.JSONDecodeError:
            continue

    salvaged = _salvage_scenes_from_text(normalized)
    if salvaged:
        CLEAN_JSON_PATH.write_text(json.dumps(salvaged, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[JSON] Salvaged {len(salvaged['scenes'])} scenes; clean copy written to {CLEAN_JSON_PATH}")
        return salvaged

    raise RuntimeError(f"Could not parse {path}")


def check_gpu_environment() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is NOT available. In Kaggle, open Settings/Session options -> "
            "Accelerator -> select GPU (e.g., GPU T4 x2) and wait for the session to restart."
        )
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[GPU] Using {gpu_name} ({total_vram_gb:.2f} GB VRAM), device count={torch.cuda.device_count()}")
    return device


def has_nvenc() -> bool:
    if not shutil.which("ffmpeg"):
        return False
    res = subprocess.run(["ffmpeg", "-encoders"], capture_output=True, text=True)
    return "h264_nvenc" in res.stdout


def extract_shot_stem(scene_id: str, index: int) -> str:
    match = re.search(r"(\d+)$", scene_id)
    num = int(match.group(1)) if match else index
    return f"shot_{num:02d}"


def build_ffmpeg_filter(
    motion_prompt: str,
    duration: float,
    width: int = 1280,
    height: int = 720,
    fps: int = 24,
) -> str:
    total_frames = max(int(round(duration * fps)), 1)
    text = motion_prompt.lower()
    up_w, up_h = width * 2, height * 2

    if "pull back" in text or "zoom out" in text:
        z_expr = f"1.18-(0.18*on/{max(total_frames - 1, 1)})"
        x_expr = "(iw-iw/zoom)/2"
        y_expr = "(ih-ih/zoom)/2"
    elif "push in" in text or "zoom in" in text or "pushes in" in text or "focuses on" in text:
        z_expr = f"1.0+(0.18*on/{max(total_frames - 1, 1)})"
        x_expr = "(iw-iw/zoom)/2"
        y_expr = "(ih-ih/zoom)/2"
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


def render_ffmpeg_clip(
    img_path: Path,
    out_path: Path,
    motion_prompt: str,
    duration: float,
    use_nvenc: bool = False,
) -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found on PATH.")
    vf = build_ffmpeg_filter(motion_prompt, duration, width=1280, height=720, fps=FPS)

    if use_nvenc:
        encoder_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"]
    else:
        encoder_args = ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]

    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", str(img_path),
        "-vf", vf, "-t", f"{duration:.3f}", "-r", str(FPS),
        *encoder_args,
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg error: {res.stderr.strip()}")


def _supports_image_kwarg(pipe) -> bool:
    if pipe is None:
        return False
    return "image" in inspect.signature(pipe.__call__).parameters


def load_wan_i2v_pipeline(model_id: str, device: torch.device):
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    sig = inspect.signature(WanImageToVideoPipeline.from_pretrained)
    dtype_kwarg = {"dtype": dtype} if "dtype" in sig.parameters else {"torch_dtype": dtype}

    try:
        pipe = WanImageToVideoPipeline.from_pretrained(model_id, **dtype_kwarg)
    except Exception:
        pipe = DiffusionPipeline.from_pretrained(model_id, **dtype_kwarg)

    if not _supports_image_kwarg(pipe):
        raise TypeError(f"Loaded pipeline {type(pipe).__name__} does not accept 'image='.")

    if hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload(gpu_id=device.index or 0)
    else:
        pipe.to(device)

    if hasattr(pipe, "vae"):
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()

    return pipe


# ==============================================================================
# 2. VERIFY GPU, RESOLVE PATHS, AND RENDER CLIPS
# ==============================================================================
device = check_gpu_environment()
nvenc_available = has_nvenc()
print(f"[FFmpeg] NVENC GPU encoder available: {nvenc_available}")

if not JSON_PATH.exists():
    raise FileNotFoundError(f"JSON file not found: {JSON_PATH}")

resolved_images_dir = resolve_images_dir(IMAGES_DIR)
all_sorted_pngs = sorted(resolved_images_dir.glob("*.png"))
print(f"[IMAGES] Using {resolved_images_dir} ({len(all_sorted_pngs)} PNG files found)")

storyboard = load_storyboard_json(JSON_PATH)

wan_pipe = None
wan_disabled = not USE_WAN_FOR_NEW_CLIPS

if USE_WAN_FOR_NEW_CLIPS:
    existing_pipe = globals().get("wan_pipe")
    if _supports_image_kwarg(existing_pipe):
        print(f"[GPU] Reusing compatible {type(existing_pipe).__name__} in memory.")
        wan_pipe = existing_pipe
    else:
        if existing_pipe is not None:
            del existing_pipe
            globals()["wan_pipe"] = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        try:
            wan_pipe = load_wan_i2v_pipeline(WAN_MODEL_ID, device)
            globals()["wan_pipe"] = wan_pipe
        except Exception as exc:
            print(f"[WARN] Could not initialize Wan I2V pipeline ({exc}).")
            if STRICT_GPU:
                raise
            wan_disabled = True

scenes = storyboard.get("scenes", [])
for idx, scene in enumerate(scenes, start=1):
    scene_id = str(scene.get("id", f"SCENE_{idx:02d}"))
    stem = extract_shot_stem(scene_id, idx)
    img_path = find_scene_image(resolved_images_dir, stem, idx, all_sorted_pngs)
    out_path = OUT_DIR / f"{stem}.mp4"
    duration = float(scene.get("duration", 6))
    motion_prompt = str(scene.get("motion_prompt", "Smooth camera movement.")).strip()

    if not OVERWRITE_EXISTING and out_path.exists() and out_path.stat().st_size > 0:
        print(f"[{scene_id}] Already exists -> {out_path}")
        continue

    if img_path is None or not img_path.exists():
        print(f"[{scene_id}] Missing image for {stem}, skipping.")
        continue

    rendered = False
    if not wan_disabled and wan_pipe is not None:
        try:
            print(f"[{scene_id}] Rendering {img_path.name} with {type(wan_pipe).__name__} on {device} -> {out_path}")
            pil_img = Image.open(img_path).convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
            num_frames = max(17, int(round(duration * FPS)))

            with torch.inference_mode():
                result = wan_pipe(
                    image=pil_img,
                    prompt=motion_prompt,
                    height=HEIGHT,
                    width=WIDTH,
                    num_frames=num_frames,
                    num_inference_steps=20,
                    guidance_scale=4.5,
                )

            frames = result.frames[0]
            export_to_video(frames, str(out_path), fps=FPS)
            rendered = out_path.exists() and out_path.stat().st_size > 0
            torch.cuda.synchronize()
        except Exception as exc:
            torch.cuda.empty_cache()
            if STRICT_GPU:
                raise RuntimeError(f"[{scene_id}] Wan failed on GPU: {exc}") from exc
            print(f"[{scene_id}] Wan failed ({exc}); falling back to FFmpeg.")
            if "out of memory" in str(exc).lower():
                wan_disabled = True

    if not rendered:
        print(f"[{scene_id}] Rendering {img_path.name} with FFmpeg ({duration}s, nvenc={nvenc_available}) -> {out_path}")
        render_ffmpeg_clip(img_path, out_path, motion_prompt, duration, use_nvenc=nvenc_available)

print(f"Finished rendering clips in {OUT_DIR}")