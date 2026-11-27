"""
Filmmaker Pipeline — Stage 5: Music Generator

Generates 3 background music candidates using:
- Primary: ACE-Step (diffusers, GPU)
- Fallback: Harmonic pentatonic bed (CPU, no model required)

Respects music_selection.json for user-selected track.
"""

from __future__ import annotations

import inspect
import json
import shutil
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from filmmaker.core.config import get_config
from filmmaker.core.models import Storyboard
from filmmaker.core.state import PipelineState
from filmmaker.utils.audio import write_wav_stereo, probe_duration


try:
    from diffusers import AceStepPipeline
except ImportError:
    AceStepPipeline = None


# -----------------------------------------------------------------------------
# Harmonic Fallback Generator
# -----------------------------------------------------------------------------
def generate_harmonic_bed(out_path: Path, duration_s: float, variant: int, 
                          sr: int = 48000) -> None:
    """
    Generate a gentle stereo harmonic bed using pentatonic frequencies.
    
    Variant 0: Acoustic masinko style (lower freq emphasis)
    Variant 1: Cinematic ambient (pad-like)
    Variant 2: Rhythmic groove (with subtle pulse)
    """
    n = max(1, int(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / sr
    
    # Pentatonic D3-F3-G3-A3-C4 (warm, non-clashing with narration)
    base_freqs = [146.83, 174.61, 196.00, 220.00, 261.63]
    scale = 1.0 + variant * 0.025  # Slight pitch variation per candidate
    
    mix = np.zeros(n, dtype=np.float32)
    for idx_f, f in enumerate(base_freqs):
        freq = f * scale
        # Slow LFO for organic movement
        lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * (0.07 + 0.02 * idx_f) * t + variant)
        tone = np.sin(2.0 * np.pi * freq * t) + 0.25 * np.sin(2.0 * np.pi * 2 * freq * t)
        mix += (0.04 * lfo) * tone
    
    # Add subtle pulse for variants 1 & 2
    if variant >= 1:
        pulse_rate = 1.5 if variant == 1 else 2.2
        env = np.maximum(0.0, np.sin(np.pi * pulse_rate * t)) ** 4
        mix += 0.03 * env * np.sin(2.0 * np.pi * (293.66 * scale) * t)
    
    # Smooth fade in/out
    fade_len = min(int(1.5 * sr), n // 4)
    if fade_len > 0:
        mix[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        mix[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    
    # Stereo with slight decorrelation
    left = mix * (0.95 if variant != 2 else 1.0)
    right = np.roll(mix, 120) * (1.0 if variant != 2 else 0.95)
    
    write_wav_stereo(out_path, np.stack([left, right], axis=0), sr=sr)


# -----------------------------------------------------------------------------
# ACE-Step Pipeline
# -----------------------------------------------------------------------------
def load_ace_step_pipeline(device: torch.device) -> tuple[Optional[object], int]:
    """Load ACE-Step pipeline with memory optimizations."""
    if AceStepPipeline is None or device is None:
        return None, 48000
    
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    sig = inspect.signature(AceStepPipeline.from_pretrained)
    kw = {"dtype": dtype} if "dtype" in sig.parameters else {"torch_dtype": dtype}
    
    try:
        pipe = AceStepPipeline.from_pretrained(
            "ACE-Step/acestep-v15-xl-turbo-diffusers", **kw
        )
        
        if hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)
        
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        
        sample_rate = int(getattr(pipe, "sample_rate", 48000))
        return pipe, sample_rate
        
    except Exception as e:
        return None, 48000


def run_music_stage(state: PipelineState, config) -> Optional[Path]:
    """
    Generate 3 music candidates and select soundtrack.
    
    Returns path to selected_bgm.wav
    """
    config_obj = get_config()
    music_dir = config_obj.get_working_dir() / "music"
    music_dir.mkdir(exist_ok=True)
    
    scenes = state.storyboard.scenes
    total_dur = max(12.0, min(sum(s.duration for s in scenes), 120.0))
    
    # Extract music cues from storyboard
    cues = [s.music_cue for s in scenes if s.music_cue.strip()]
    cue_str = "; ".join(cues[:4]) if cues else (
        "warm storytelling journey from quiet discovery to global impact"
    )
    
    # Candidate definitions
    candidates = [
        {
            "filename": "candidate_01_acoustic_masinko.wav",
            "prompt": f"warm acoustic soundtrack, plucked krar and masinko strings, "
                     f"gentle hand drum, calm documentary underscore, {cue_str}",
            "bpm": 78,
            "seed": 43,
        },
        {
            "filename": "candidate_02_cinematic_ambient.wav",
            "prompt": f"cinematic ambient underscore, soft warm pads, delicate marimba "
                     f"and acoustic guitar, emotional arc behind narration, {cue_str}",
            "bpm": 84,
            "seed": 44,
        },
        {
            "filename": "candidate_03_rhythmic_ethio_groove.wav",
            "prompt": f"organic mid-tempo world acoustic groove, soft flute, "
                     f"warm bass and subtle percussion, {cue_str}",
            "bpm": 96,
            "seed": 45,
        },
    ]
    
    # Check if regeneration needed
    missing = config_obj.pipeline.overwrite_music or any(
        not (music_dir / c["filename"]).exists() for c in candidates
    )
    
    t0 = time.perf_counter()
    generated_count = 0
    
    if missing:
        # Try ACE-Step
        ace_pipe = None
        model_sr = config_obj.audio.sample_rate
        
        if config_obj.models.ace_model_id and state.device is not None:
            ace_pipe, model_sr = load_ace_step_pipeline(state.device)
            if ace_pipe is None:
                state.record_failure(
                    "ACE-Step Model Load Fallback",
                    "Model weights unavailable offline or VRAM exceeded on T4",
                    "ACE-Step pipeline not available in current environment",
                    "Generated smooth stereo harmonic underscore candidates",
                )
        
        for idx, cand in enumerate(candidates):
            out_wav = music_dir / cand["filename"]
            
            if not config_obj.pipeline.overwrite_music and out_wav.exists() and out_wav.stat().st_size > 0:
                continue
            
            ok = False
            if ace_pipe is not None:
                try:
                    gen = torch.Generator(device="cpu").manual_seed(cand["seed"])
                    call_params = inspect.signature(ace_pipe.__call__).parameters
                    kwargs = {
                        "prompt": cand["prompt"],
                        "lyrics": "[inst]",
                        "audio_duration": float(total_dur),
                        "generator": gen,
                    }
                    if "num_inference_steps" in call_params:
                        kwargs["num_inference_steps"] = config_obj.models.ace_num_inference_steps
                    if "shift" in call_params:
                        kwargs["shift"] = config_obj.models.ace_shift
                    if "bpm" in call_params:
                        kwargs["bpm"] = cand["bpm"]
                    
                    filtered = {k: v for k, v in kwargs.items() if k in call_params}
                    
                    with torch.inference_mode():
                        result = ace_pipe(**filtered)
                    
                    audios = getattr(result, "audios", None)
                    if audios is None and isinstance(result, (list, tuple)) and result:
                        audios = result[0]
                    
                    if audios is not None:
                        sample = audios[0] if isinstance(audios, (list, tuple)) else audios
                        if hasattr(sample, "detach"):
                            sample = sample.detach().cpu().float().numpy()
                        write_wav_stereo(out_wav, sample, sr=model_sr)
                        ok = out_wav.exists() and out_wav.stat().st_size > 0
                        
                except Exception as e:
                    print(f"[Music] ACE-Step failed for {cand['filename']}: {e}")
                    ok = False
                finally:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            
            if not ok:
                generate_harmonic_bed(out_wav, total_dur, idx, sr=config_obj.audio.sample_rate)
            
            if out_wav.exists() and out_wav.stat().st_size > 0:
                generated_count += 1
    
    # Select soundtrack
    selected_bgm = music_dir / "selected_bgm.wav"
    if not selected_bgm.exists():
        sel_json = music_dir / "music_selection.json"
        chosen = None
        
        if sel_json.exists():
            try:
                chosen_name = json.loads(sel_json.read_text(encoding="utf-8")).get("selected_file")
                if chosen_name and (music_dir / chosen_name).exists():
                    chosen = music_dir / chosen_name
            except Exception:
                pass
        
        if chosen is None:
            chosen = next(iter(sorted(music_dir.glob("candidate_*.wav"))), None)
        
        if chosen:
            shutil.copy2(chosen, selected_bgm)
    
    state.record_event("Music Generation", "completed", time.perf_counter() - t0,
                      candidates=len(list(music_dir.glob("candidate_*.wav"))),
                      selected=str(selected_bgm) if selected_bgm.exists() else None,
                      total_duration=total_dur)
    
    return selected_bgm if selected_bgm.exists() else None