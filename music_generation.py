import inspect
import json
import math
import re
import wave
from pathlib import Path
import numpy as np
import torch
from diffusers import DiffusionPipeline

try:
    from diffusers import AceStepPipeline
except ImportError:
    AceStepPipeline = None

# ==============================================================================
# STEP 15: AUTOMATIC 3-CANDIDATE BACKGROUND MUSIC GENERATION (ACE-STEP)
# ==============================================================================
CLEAN_JSON_PATH = Path("/kaggle/working/storyboard_clean.json")
VIDEOS_DIR = Path("/kaggle/working/videos")
MUSIC_DIR = Path("/kaggle/working/music")
MUSIC_DIR.mkdir(parents=True, exist_ok=True)

ACE_MODEL_ID = "ACE-Step/acestep-v15-xl-turbo-diffusers"  #
SAMPLE_RATE = 48000  #
SEED_BASE = 42


def get_target_duration_seconds() -> float:
    """Computes total duration from storyboard_clean.json or rendered MP4 clips."""
    if CLEAN_JSON_PATH.exists():
        data = json.loads(CLEAN_JSON_PATH.read_text(encoding="utf-8"))
        scenes = data.get("scenes", [])
        if scenes:
            total = sum(float(s.get("duration", 6.0)) for s in scenes)
            return max(10.0, min(total, 120.0))

    mp4s = sorted(VIDEOS_DIR.glob("shot_*.mp4"))
    if mp4s:
        return float(len(mp4s) * 6.0)
    return 72.0


def extract_music_cues_from_storyboard() -> list[str]:
    if not CLEAN_JSON_PATH.exists():
        return []
    data = json.loads(CLEAN_JSON_PATH.read_text(encoding="utf-8"))
    cues = []
    for s in data.get("scenes", []):
        cue = str(s.get("music_cue", "")).strip()
        if cue:
            cues.append(cue)
    return cues


def save_wav_stereo(path: Path, audio: np.ndarray, sample_rate: int = 48000) -> None:
    """Saves float32/int16 audio array (channels, samples) or (samples,) as 16-bit WAV."""
    arr = np.asarray(audio)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.shape[0] > 8 and arr.ndim == 2:
        # Handle (samples, channels)
        arr = arr.T
    if arr.shape[0] == 1:
        arr = np.repeat(arr, 2, axis=0)

    if np.issubdtype(arr.dtype, np.floating):
        peak = np.max(np.abs(arr))
        if peak > 1.0:
            arr = arr / peak
        pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    else:
        pcm = arr.astype(np.int16)

    # Interleave stereo samples: (samples * 2,)
    interleaved = pcm.T.reshape(-1).tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(interleaved)


def generate_fallback_bed(out_path: Path, duration_s: float, variant_idx: int, sample_rate: int = 48000) -> None:
    """Generates a gentle, non-intrusive instrumental harmonic pad bed if ACE-Step cannot run."""
    n_samples = int(duration_s * sample_rate)
    t = np.arange(n_samples, dtype=np.float32) / sample_rate

    # Pentatonic frequencies (warm, non-clashing with voice narration)
    base_freqs = [146.83, 174.61, 196.00, 220.00, 261.63]  # D3, F3, G3, A3, C4
    shift = 1.0 + (variant_idx * 0.03)
    signal = np.zeros(n_samples, dtype=np.float32)

    for idx_f, f in enumerate(base_freqs):
        freq = f * shift
        lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * (0.08 + 0.03 * idx_f) * t + variant_idx)
        tone = np.sin(2.0 * np.pi * freq * t) + 0.25 * np.sin(2.0 * np.pi * (2.0 * freq) * t)
        signal += (0.045 * lfo) * tone

    # Soft pulse for candidates 2 and 3
    if variant_idx >= 1:
        pulse_rate = 1.5 if variant_idx == 1 else 2.2
        env = np.maximum(0.0, np.sin(np.pi * pulse_rate * t)) ** 4
        signal += 0.03 * env * np.sin(2.0 * np.pi * (293.66 * shift) * t)

    # Smooth 2s fade-in and fade-out
    fade_len = min(int(2.0 * sample_rate), n_samples // 4)
    if fade_len > 0:
        signal[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        signal[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    left = signal * (0.95 if variant_idx != 2 else 1.0)
    right = np.roll(signal, 180) * (1.0 if variant_idx != 2 else 0.95)
    save_wav_stereo(out_path, np.stack([left, right], axis=0), sample_rate=sample_rate)


def load_ace_step_pipe():
    if not torch.cuda.is_available():
        return None, SAMPLE_RATE

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pipe = None

    for cls in [c for c in (AceStepPipeline, DiffusionPipeline) if c is not None]:
        try:
            sig = inspect.signature(cls.from_pretrained)
            kw = {"dtype": dtype} if "dtype" in sig.parameters else {"torch_dtype": dtype}
            pipe = cls.from_pretrained(ACE_MODEL_ID, **kw)
            if hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            sr = getattr(pipe, "sample_rate", SAMPLE_RATE)
            return pipe, int(sr)
        except Exception as exc:
            print(f"[WARN] Could not load {cls.__name__} ({exc}); trying next option.")

    return None, SAMPLE_RATE


duration_s = get_target_duration_seconds()
story_cues = extract_music_cues_from_storyboard()
cue_summary = "; ".join(story_cues[:4]) if story_cues else "warm storytelling journey from quiet discovery to uplifting resolution"

candidates = [
    {
        "filename": "candidate_01_acoustic_masinko.wav",
        "prompt": f"warm acoustic soundtrack, plucked strings inspired by Ethiopian krar and masinko, gentle hand drum pulse, calm documentary storytelling underscore, {cue_summary}",
        "bpm": 78,
        "seed": SEED_BASE + 1,
    },
    {
        "filename": "candidate_02_cinematic_ambient.wav",
        "prompt": f"cinematic ambient underscore, soft warm pads, delicate marimba and acoustic guitar harmonics, emotional discovery arc, unobtrusive behind voice narration, {cue_summary}",
        "bpm": 84,
        "seed": SEED_BASE + 2,
    },
    {
        "filename": "candidate_03_rhythmic_ethio_groove.wav",
        "prompt": f"organic mid-tempo world acoustic groove, soft flute melody, warm bass and subtle percussion, uplifting journey from highland forest to global stage, {cue_summary}",
        "bpm": 96,
        "seed": SEED_BASE + 3,
    },
]

print(f"[MUSIC] Target duration: {duration_s:.1f}s | Output dir: {MUSIC_DIR}")
ace_pipe, model_sr = load_ace_step_pipe()

for idx, cand in enumerate(candidates):
    out_wav = MUSIC_DIR / cand["filename"]
    generated = False

    if ace_pipe is not None:
        try:
            print(f"[ACE-Step] Generating {cand['filename']} ({duration_s:.1f}s)...")
            gen = torch.Generator(device="cpu").manual_seed(cand["seed"])
            call_sig = inspect.signature(ace_pipe.__call__).parameters
            kwargs = {
                "prompt": cand["prompt"],
                "lyrics": "[inst]",
                "audio_duration": float(duration_s),
                "generator": gen,
            }
            if "num_inference_steps" in call_sig:
                kwargs["num_inference_steps"] = 8  #
            if "shift" in call_sig:
                kwargs["shift"] = 3.0  #
            if "bpm" in call_sig:
                kwargs["bpm"] = cand["bpm"]

            filtered_kwargs = {k: v for k, v in kwargs.items() if k in call_sig}
            with torch.inference_mode():
                out = ace_pipe(**filtered_kwargs)

            audios = getattr(out, "audios", None)
            if audios is None and isinstance(out, (tuple, list)) and len(out) > 0:
                audios = out[0]

            if audios is not None:
                sample = audios[0] if isinstance(audios, (list, tuple)) else audios
                if hasattr(sample, "detach"):
                    sample = sample.detach().cpu().float().numpy()
                save_wav_stereo(out_wav, sample, sample_rate=model_sr)
                generated = out_wav.exists() and out_wav.stat().st_size > 0
        except Exception as exc:
            print(f"[WARN] ACE-Step failed on {cand['filename']} ({exc}); using harmonic bed fallback.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not generated:
        print(f"[FALLBACK] Writing {cand['filename']} ({duration_s:.1f}s)...")
        generate_fallback_bed(out_wav, duration_s=duration_s, variant_idx=idx, sample_rate=SAMPLE_RATE)

print("Step 15 complete. Generated candidates:")
for p in sorted(MUSIC_DIR.glob("candidate_*.wav")):
    print(" -", p)