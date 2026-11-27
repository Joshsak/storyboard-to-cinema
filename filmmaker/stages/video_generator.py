"""
Filmmaker Pipeline — Stage 4: Video Generator

Generates scene video clips using:
- Primary: Wan Image-to-Video (GPU, memory-safe on T4)
- Fallback: FFmpeg zoompan camera motion (GPU NVENC or CPU libx264)

Single-direction zoompan (no back-and-forth oscillation).
Includes AI clip extension with optional frame interpolation.
"""

from __future__ import annotations

import inspect
import shutil
import time
from pathlib import Path
from typing import Optional

import torch
from diffusers import DiffusionPipeline
from diffusers.utils import export_to_video
from PIL import Image

from filmmaker.core.config import get_config
from filmmaker.core.models import Scene, Storyboard
from filmmaker.core.state import PipelineState
from filmmaker.utils.ffmpeg import run_ffmpeg, has_nvenc
from filmmaker.utils.gpu import clear_gpu_memory, probe_duration


try:
    from diffusers import WanImageToVideoPipeline
except ImportError:
    WanImageToVideoPipeline = None


# -----------------------------------------------------------------------------
# Motion Prompt Enhancement
# -----------------------------------------------------------------------------
def improve_motion_prompt(scene: Scene) -> str:
    """
    Enhance motion prompt for better Wan I2V results.
    
    Adds instructions for natural subject animation, composition preservation,
    and avoiding artifacts.
    """
    action = str(scene.motion_prompt).strip()
    if not action:
        action = "Natural movement in the scene."

    return (
        f"{action}. "
        "Animate the actual subjects and objects in the image with natural continuous physical motion. "
        "Realistic body movement, natural gestures, and subtle environmental motion such as wind, "
        "cloth, foliage, or steam. Preserve the exact character faces, clothing, goat markings, and "
        "scene composition from the reference frame. Photorealistic live-action film motion, no text, "
        "avoid morphing, flickering, or back-and-forth zoom oscillation."
    )


# -----------------------------------------------------------------------------
# FFmpeg Zoompan Filter Builder (Steady One-Way, No Oscillation)
# -----------------------------------------------------------------------------
def build_zoompan_filter(motion_prompt: str, duration: float, 
                         width: int = 1280, height: int = 720, fps: int = 24) -> str:
    """
    Build a single-direction zoompan filter from motion prompt.
    
    Avoids oscillation by using monotonic zoom/pan expressions.
    Simplified from the original to match the proven working version.
    """
    total_frames = max(int(round(duration * fps)), 1)
    text = motion_prompt.lower()
    up_w, up_h = width * 2, height * 2  # 2x canvas for zoom/pan headroom

    if "right" in text:
        z_expr = "1.06"
        x_expr = f"(iw-iw/zoom)*(on/{max(total_frames - 1, 1)})"
        y_expr = "(ih-ih/zoom)/2"
    elif "left" in text:
        z_expr = "1.06"
        x_expr = f"(iw-iw/zoom)*(1-(on/{max(total_frames - 1, 1)}))"
        y_expr = "(ih-ih/zoom)/2"
    elif "pull back" in text or "zoom out" in text:
        # Zoom out: start zoomed in, end at 1.0
        z_expr = f"1.18-(0.18*on/{max(total_frames - 1, 1)})"
        x_expr = "(iw-iw/zoom)/2"
        y_expr = "(ih-ih/zoom)/2"
    elif "push in" in text or "zoom in" in text or "pushes in" in text or "focuses on" in text:
        # Zoom in: start at 1.0, end zoomed in
        z_expr = f"1.0+(0.18*on/{max(total_frames - 1, 1)})"
        x_expr = "(iw-iw/zoom)/2"
        y_expr = "(ih-ih/zoom)/2"
    else:
        # Gentle drift (slow zoom only, no pan oscillation)
        z_expr = f"1.0+(0.04*on/{max(total_frames - 1, 1)})"
        x_expr = "(iw-iw/zoom)/2"
        y_expr = "(ih-ih/zoom)/2"

    return (
        f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,"
        f"crop={up_w}:{up_h},"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={total_frames}:s={width}x{height}:fps={fps},"
        "format=yuv420p"
    )


def render_ffmpeg_clip(img_path: Path, out_path: Path, motion_prompt: str, 
                       duration: float, use_nvenc: bool, 
                       width: int = 1280, height: int = 720, fps: int = 24) -> None:
    """Render a single scene clip using FFmpeg zoompan."""
    vf = build_zoompan_filter(motion_prompt, duration, width, height, fps)
    
    if use_nvenc:
        enc_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"]
    else:
        enc_args = ["-c:v", "libx264", "-preset", "fast", "-crf", "20"]
    
    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", str(img_path),
        "-vf", vf, "-t", f"{duration:.3f}", "-r", str(fps),
        *enc_args, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
    ]
    run_ffmpeg(cmd)


# -----------------------------------------------------------------------------
# AI Clip Extension (match generated clip to scene duration)
# -----------------------------------------------------------------------------
def extend_ai_clip(source_clip: Path, output_clip: Path, target_duration: float,
                   width: int, height: int, fps: int,
                   use_interpolation: bool = True) -> None:
    """
    Extend or trim AI-generated clip to match exact target duration.
    
    Uses frame interpolation (minterpolate) for smooth slow-motion when extending,
    or simple speed adjustment when trimming.
    """
    actual_duration = probe_duration(source_clip)
    if actual_duration <= 0:
        raise RuntimeError("Invalid AI clip duration.")

    if target_duration <= actual_duration:
        # Trim: simple speed up
        speed_factor = actual_duration / target_duration
        vf = (
            f"setpts={speed_factor:.6f}*PTS,"
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},format=yuv420p"
        )
    else:
        # Extend: slow down with optional interpolation
        speed_factor = actual_duration / target_duration
        if use_interpolation:
            vf = (
                f"setpts={1/speed_factor:.6f}*PTS,"
                f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=obmc:vsbmc=1,"
                f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},format=yuv420p"
            )
        else:
            vf = (
                f"setpts={1/speed_factor:.6f}*PTS,"
                f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},format=yuv420p"
            )

    cmd = [
        "ffmpeg", "-y",
        "-i", str(source_clip),
        "-vf", vf,
        "-t", f"{target_duration:.3f}",
        "-r", str(fps),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_clip),
    ]
    run_ffmpeg(cmd)


# -----------------------------------------------------------------------------
# Wan I2V Pipeline
# -----------------------------------------------------------------------------
def load_wan_pipeline(device: torch.device, model_id: str = "Wan-AI/Wan2.2-TI2V-5B-Diffusers") -> Optional[object]:
    """Load Wan Image-to-Video pipeline with memory optimizations for T4."""
    if WanImageToVideoPipeline is None or device is None:
        return None
    
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    sig = inspect.signature(WanImageToVideoPipeline.from_pretrained)
    kw = {"dtype": dtype} if "dtype" in sig.parameters else {"torch_dtype": dtype}
    
    pipe = WanImageToVideoPipeline.from_pretrained(
        model_id, 
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    
    # Verify pipeline accepts 'image' parameter
    if "image" not in inspect.signature(pipe.__call__).parameters:
        raise TypeError("Loaded Wan pipeline does not accept 'image=' parameter")
    
    # Memory optimizations - prefer sequential CPU offload for T4
    if hasattr(pipe, "enable_sequential_cpu_offload"):
        pipe.enable_sequential_cpu_offload(gpu_id=device.index or 0)
    elif hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload(gpu_id=device.index or 0)
    else:
        pipe.to(device)
    
    # VAE optimizations
    if hasattr(pipe, "vae"):
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
    
    return pipe


# -----------------------------------------------------------------------------
# Main Video Stage
# -----------------------------------------------------------------------------
def run_video_stage(state: PipelineState, config) -> list[Path]:
    """
    Generate video clips for all scenes.
    
    Uses Wan I2V if enabled and GPU available, otherwise FFmpeg fallback.
    Extends AI clips to match scene durations exactly.
    """
    config_obj = get_config()
    use_nvenc = state.ffmpeg_caps.get("nvenc", False)
    working_dir = config_obj.get_working_dir()
    videos_dir = working_dir / "videos"
    videos_dir.mkdir(exist_ok=True)
    
    scenes = state.storyboard.scenes
    wan_enabled = config_obj.pipeline.enable_wan_i2v and state.device is not None
    wan_pipe = None
    wan_ok = False
    wan_done_count = 0
    
    # Configurable limits
    target_scenes = getattr(config_obj.pipeline, 'target_scenes', None)
    max_wan_scenes = getattr(config_obj.pipeline, 'max_wan_scenes_per_run', None)
    use_interpolation = getattr(config_obj.video, 'use_interpolation', True)
    overwrite = config_obj.pipeline.overwrite_clips
    use_static_fallback = getattr(config_obj.pipeline, 'use_static_fallback', True)
    
    # Initialize Wan if enabled
    if wan_enabled:
        try:
            wan_pipe = load_wan_pipeline(
                state.device, 
                config_obj.models.wan_model_id
            )
            wan_ok = True
            state.record_event("Video Generator", "wan_loaded", 0.0, device=str(state.device))
        except Exception as e:
            state.record_failure(
                "Wan I2V Initialization Failed",
                str(e),
                "Pipeline class mismatch or VRAM constraint on T4",
                "Falling back to FFmpeg NVENC/libx264 rendering",
            )
            wan_ok = False
    
    rendered = 0
    outputs = []
    
    for idx, scene in enumerate(scenes, start=1):
        out_mp4 = videos_dir / f"{scene.stem}.mp4"
        temp_ai_mp4 = videos_dir / f"{scene.stem}_ai_temp.mp4"
        
        # Skip if cached
        if not overwrite and out_mp4.exists() and out_mp4.stat().st_size > 0:
            scene.video_path = out_mp4
            outputs.append(out_mp4)
            rendered += 1
            continue
        
        if not scene.image_path or not scene.image_path.exists():
            state.record_failure(
                f"Missing Input Image for {scene.stem}",
                f"scene.image_path={scene.image_path}",
                "Image discovery stage did not locate matching PNG",
                "Skipping video generation for this scene",
            )
            continue
        
        duration = max(0.1, float(scene.duration))
        motion = improve_motion_prompt(scene)
        done = False
        
        # Check if this scene should use Wan
        allow_wan = (
            wan_ok and wan_pipe is not None
            and (target_scenes is None or scene.id in target_scenes)
            and (max_wan_scenes is None or wan_done_count < max_wan_scenes)
        )
        
        # Try Wan I2V first
        if allow_wan:
            try:
                state.record_event("Video Generator", f"wan_start_{scene.stem}", 0.0)
                
                pil_img = Image.open(scene.image_path).convert("RGB").resize(
                    (config_obj.video.i2v_width, config_obj.video.i2v_height), 
                    Image.Resampling.LANCZOS
                )
                num_frames = max(config_obj.video.min_frames, 
                                int(round(duration * config_obj.video.fps)))
                
                with torch.inference_mode():
                    result = wan_pipe(
                        image=pil_img,
                        prompt=motion,
                        height=config_obj.video.i2v_height,
                        width=config_obj.video.i2v_width,
                        num_frames=num_frames,
                        num_inference_steps=config_obj.models.wan_num_inference_steps,
                        guidance_scale=config_obj.models.wan_guidance_scale,
                    )
                
                export_to_video(result.frames[0], str(temp_ai_mp4), fps=config_obj.video.fps)
                del result, pil_img
                clear_gpu_memory()
                
                if temp_ai_mp4.exists() and temp_ai_mp4.stat().st_size > 0:
                    # Extend/trim to exact scene duration
                    extend_ai_clip(
                        temp_ai_mp4, out_mp4, duration,
                        config_obj.video.ffmpeg_width,
                        config_obj.video.ffmpeg_height,
                        config_obj.video.fps,
                        use_interpolation=use_interpolation
                    )
                    done = out_mp4.exists() and out_mp4.stat().st_size > 0
                    temp_ai_mp4.unlink(missing_ok=True)
                    wan_done_count += 1
                    state.record_event("Video Generator", f"wan_done_{scene.stem}", 0.0)
                
            except Exception as e:
                clear_gpu_memory()
                temp_ai_mp4.unlink(missing_ok=True)
                out_mp4.unlink(missing_ok=True)
                state.record_failure(
                    f"Wan I2V Failed: {scene.stem}",
                    str(e),
                    "Generation error or OOM",
                    "Falling back to FFmpeg",
                )
                if "out of memory" in str(e).lower():
                    wan_ok = False
                    wan_pipe = None
                    clear_gpu_memory()
        
        # FFmpeg fallback
        if not done:
            if use_static_fallback:
                try:
                    render_ffmpeg_clip(
                        scene.image_path, out_mp4, motion, duration, 
                        use_nvenc,
                        width=config_obj.video.ffmpeg_width,
                        height=config_obj.video.ffmpeg_height,
                        fps=config_obj.video.fps,
                    )
                    done = out_mp4.exists() and out_mp4.stat().st_size > 0
                except Exception as e:
                    state.record_failure(
                        f"FFmpeg Fallback Failed: {scene.stem}",
                        str(e),
                        "FFmpeg zoompan rendering error",
                        "Scene will be missing from final output",
                    )
        
        if done:
            scene.video_path = out_mp4
            outputs.append(out_mp4)
            rendered += 1
        else:
            state.record_failure(
                f"Complete Failure: {scene.stem}",
                "Both Wan I2V and FFmpeg fallback failed",
                "All generation methods exhausted",
                "Manual intervention required",
            )
        
        # Clear memory between scenes
        if torch.cuda.is_available() and config_obj.gpu.empty_cache_between_scenes:
            clear_gpu_memory()
    
    state.record_event("Video Generation", "completed", 0.0,
                      clips=rendered, wan_used=wan_ok, wan_scenes=wan_done_count, total=len(scenes))
    return outputs