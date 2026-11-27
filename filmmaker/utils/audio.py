"""
Filmmaker Pipeline — Utils: Audio I/O Helpers
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Optional

import numpy as np


def probe_duration(path: Optional[Path]) -> float:
    """Get audio/video duration in seconds using ffprobe."""
    if not path or not path.exists():
        return 0.0
    
    try:
        import subprocess
        res = subprocess.run([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path)
        ], capture_output=True, text=True, check=False)
        return max(0.0, float(res.stdout.strip()))
    except Exception:
        return 0.0


def write_wav_stereo(path: Path, audio: np.ndarray, sr: int = 48000) -> None:
    """
    Save float32/int16 audio array as 16-bit stereo WAV.
    
    Accepts shapes: (samples,), (channels, samples), (samples, channels)
    """
    arr = np.asarray(audio)
    
    # Handle different input shapes
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.ndim == 2 and arr.shape[0] > 8 and arr.shape[1] <= 8:
        # Likely (samples, channels) -> transpose
        arr = arr.T
    elif arr.ndim == 2 and arr.shape[0] == 1:
        arr = np.repeat(arr, 2, axis=0)
    elif arr.ndim == 2 and arr.shape[0] > 2:
        # Take first two channels
        arr = arr[:2]
    
    # Convert to int16
    if np.issubdtype(arr.dtype, np.floating):
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak > 1.0:
            arr = arr / peak
        pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    else:
        pcm = arr.astype(np.int16)
    
    # Interleave: (channels, samples) -> (samples * channels,)
    interleaved = pcm.T.reshape(-1).tobytes()
    
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved)


def read_wav_stereo(path: Path) -> tuple[np.ndarray, int]:
    """Read WAV file as float32 stereo array (channels, samples)."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        
        raw = wf.readframes(n_frames)
        
        if sample_width == 2:
            dtype = np.int16
            max_val = 32768.0
        elif sample_width == 4:
            dtype = np.int32
            max_val = 2147483648.0
        else:
            raise ValueError(f"Unsupported sample width: {sample_width}")
        
        data = np.frombuffer(raw, dtype=dtype).astype(np.float32) / max_val
        
        if n_channels == 1:
            data = np.stack([data, data], axis=0)
        elif n_channels == 2:
            data = data.reshape(-1, 2).T
        else:
            # Take first two channels
            data = data.reshape(-1, n_channels).T[:2]
        
        return data, framerate