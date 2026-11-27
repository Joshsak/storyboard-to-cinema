"""
Filmmaker Pipeline — Utils: GPU Detection & Memory Management
"""

from __future__ import annotations

import os
import torch


def detect_gpu() -> tuple[Optional[torch.device], str]:
    """Detect CUDA GPU and return device + description."""
    if not torch.cuda.is_available():
        return None, "CPU only (no CUDA GPU)"
    
    dev = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    count = torch.cuda.device_count()
    return dev, f"{name} ({vram_gb:.2f} GB VRAM, {count} device(s))"


def detect_ffmpeg_caps() -> dict[str, bool]:
    """Detect FFmpeg and NVENC availability."""
    import shutil
    import subprocess
    
    has_ffmpeg = shutil.which("ffmpeg") is not None
    has_ffprobe = shutil.which("ffprobe") is not None
    nvenc = False
    
    if has_ffmpeg:
        res = subprocess.run(["ffmpeg", "-encoders"], capture_output=True, text=True)
        nvenc = "h264_nvenc" in res.stdout
    
    return {"ffmpeg": has_ffmpeg, "ffprobe": has_ffprobe, "nvenc": nvenc}


def setup_gpu_environment(gpu_config) -> None:
    """Configure GPU environment variables."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", gpu_config.pytorch_cuda_alloc_conf)
    
    # Additional optimizations for T4
    if torch.cuda.is_available():
        # Allow TF32 for faster matmul on Ampere+
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Disable CuDNN benchmark for variable input sizes
        torch.backends.cudnn.benchmark = False


def clear_gpu_memory() -> None:
    """Clear GPU cache and synchronize."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        # Force garbage collection
        import gc
        gc.collect()


def get_gpu_memory_info() -> dict:
    """Get current GPU memory usage."""
    if not torch.cuda.is_available():
        return {"available": False}
    
    allocated = torch.cuda.memory_allocated() / (1024 ** 3)
    reserved = torch.cuda.memory_reserved() / (1024 ** 3)
    total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    free = total - reserved
    
    return {
        "available": True,
        "total_gb": round(total, 2),
        "allocated_gb": round(allocated, 2),
        "reserved_gb": round(reserved, 2),
        "free_gb": round(free, 2),
    }


def print_gpu_memory(label: str = "") -> None:
    """Print current GPU memory usage."""
    info = get_gpu_memory_info()
    if info["available"]:
        print(f"[GPU Mem {label}] Alloc: {info['allocated_gb']:.2f}GB, "
              f"Reserved: {info['reserved_gb']:.2f}GB, Free: {info['free_gb']:.2f}GB")
    else:
        print(f"[GPU Mem {label}] No CUDA device")