"""
Filmmaker Pipeline — Stage 3: Narration Generator

Resolves existing narration audio files (per-scene or full track),
or provides TTS synthesis placeholder.
"""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path
from typing import Optional

from filmmaker.core.config import get_config
from filmmaker.core.models import Scene, Storyboard
from filmmaker.core.state import PipelineState
from filmmaker.utils.audio import probe_duration, write_wav_stereo
from filmmaker.utils.ffmpeg import run_ffmpeg


def find_narration_tracks(num_scenes: int) -> tuple[list[Optional[Path]], Optional[Path]]:
    """Search for existing narration audio files."""
    roots = [
        Path("/kaggle/working"),
        Path("/kaggle/input"),
        Path.cwd(),
    ]
    exts = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac"}
    
    found = []
    for r in roots:
        if r.exists():
            for p in sorted(r.rglob("*")):
                if p.is_file() and p.suffix.lower() in exts and "music" not in p.parts:
                    found.append(p)
    
    # Full narration track
    full = next((p for p in found if any(k in p.stem.lower() 
                for k in ("full_narration", "narration_full", "voiceover_full", "full_vo"))), None)
    
    # Per-scene tracks
    per_scene = []
    for i in range(1, num_scenes + 1):
        match = next((p for p in found if re.search(
            rf"(?:shot|scene|vo)[_-]?0*{i}(?:\D|$)", p.stem.lower())), None)
        per_scene.append(match)
    
    return per_scene, full


def align_audio_to_duration(input_path: Path, output_path: Path, target_duration: float, 
                            sample_rate: int = 48000) -> Path:
    """Pad or trim audio to exact target duration using FFmpeg."""
    actual_dur = probe_duration(input_path)
    
    if abs(actual_dur - target_duration) <= 0.15:
        # Close enough, just copy
        import shutil
        shutil.copy2(input_path, output_path)
        return output_path
    
    # Pad with silence or trim
    run_ffmpeg([
        "ffmpeg", "-y", "-i", str(input_path),
        "-af", f"apad=whole_dur={target_duration},atrim=0:{target_duration},asetpts=PTS-STARTPTS,"
               f"aresample={sample_rate}:resampler=soxr",
        "-ac", "2", "-c:a", "pcm_s16le", str(output_path)
    ])
    return output_path


def run_narration_stage(state: PipelineState, config) -> list[Path]:
    """
    Resolve narration audio for all scenes.
    
    Priority:
    1. Full narration track (split by scene durations)
    2. Per-scene audio files
    3. TTS synthesis (placeholder)
    """
    config_obj = get_config()
    narration_dir = config_obj.get_narration_dir()
    sample_rate = config_obj.audio.sample_rate
    
    scenes = state.storyboard.scenes
    num_scenes = len(scenes)
    
    t0 = time.perf_counter()
    per_scene, full = find_narration_tracks(num_scenes)
    
    if full and full.exists():
        # Split full track by scene durations
        state.record_event("Narration", "full_track_found", time.perf_counter() - t0, path=str(full))
        
        # Use FFmpeg to segment
        segments_dir = config_obj.get_working_dir() / "audio_segments"
        segments_dir.mkdir(exist_ok=True)
        
        cursor = 0.0
        for idx, scene in enumerate(scenes):
            dur = scene.duration
            seg_path = segments_dir / f"{scene.stem}.wav"
            
            run_ffmpeg([
                "ffmpeg", "-y", "-ss", f"{cursor:.3f}", "-t", f"{dur:.3f}",
                "-i", str(full),
                "-af", f"aresample={sample_rate}:resampler=soxr",
                "-ac", "2", "-c:a", "pcm_s16le", str(seg_path)
            ])
            
            if seg_path.exists() and seg_path.stat().st_size > 0:
                scene.narration_path = seg_path
            cursor += dur
        
        state.record_event("Narration", "full_track_segmented", 0.0, 
                          segments=sum(1 for s in scenes if s.narration_path))
        return [s.narration_path for s in scenes if s.narration_path]
    
    # Per-scene tracks
    resolved = 0
    for idx, scene in enumerate(scenes):
        audio_path = per_scene[idx]
        if audio_path and audio_path.exists():
            # Align to scene duration
            aligned_path = config_obj.get_working_dir() / "audio" / f"{scene.stem}.wav"
            aligned_path.parent.mkdir(exist_ok=True)
            align_audio_to_duration(audio_path, aligned_path, scene.duration, sample_rate)
            scene.narration_path = aligned_path
            resolved += 1
    
    if resolved > 0:
        state.record_event("Narration", "per_scene_resolved", time.perf_counter() - t0, count=resolved)
        return [s.narration_path for s in scenes if s.narration_path]
    
    # No audio found - TTS placeholder
    state.record_failure(
        "Missing Narration Audio",
        "No per-scene or full narration audio files found",
        "Input dataset lacks voiceover files; TTS synthesis not implemented",
        "Provide narration WAV/MP3 files or implement TTS in run_narration_stage()",
    )
    state.record_event("Narration", "no_audio_found", time.perf_counter() - t0)
    return []


# Placeholder for TTS integration
def synthesize_tts(text: str, output_path: Path, voice: str = "en-US", 
                   sample_rate: int = 48000) -> Path:
    """
    Placeholder for text-to-speech synthesis.
    
    Integrate with:
    - Coqui TTS (local, open-source)
    - ElevenLabs API (cloud, high quality)
    - gTTS (Google Translate TTS, free)
    - Azure Cognitive Services / AWS Polly / Google Cloud TTS
    """
    raise NotImplementedError(
        "TTS synthesis not implemented. "
        "Choose a TTS engine and implement here."
    )