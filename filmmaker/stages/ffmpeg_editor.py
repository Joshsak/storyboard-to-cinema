"""
Filmmaker Pipeline — Stage 6: FFmpeg Editor (Assembly)

Concatenates clips, mixes narration + sidechain-ducked BGM with loudnorm,
generates timed subtitles.srt, burns Amharic subtitles with Ethiopic font,
exports rough_cut.mp4 and final_film.mp4.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Optional

from filmmaker.core.config import get_config
from filmmaker.core.models import Scene, Storyboard
from filmmaker.core.state import PipelineState
from filmmaker.utils.audio import probe_duration
from filmmaker.utils.ffmpeg import run_ffmpeg, has_nvenc
from filmmaker.utils.subtitle import build_subtitles_srt, find_ethiopic_font, build_subtitle_filter


def run_assembly_stage(state: PipelineState, config) -> dict:
    """
    Assemble final film from scene clips, narration, and background music.
    
    Returns assembly info dictionary.
    """
    config_obj = get_config()
    working_dir = config_obj.get_working_dir()
    
    # Collect rendered clips
    clips = [s.video_path for s in state.storyboard.scenes if s.video_path and s.video_path.exists()]
    if not clips:
        raise RuntimeError("No rendered MP4 clips found in videos/")
    
    bgm_path = state.stage_results.get("music", {}).outputs[0] if "music" in state.stage_results else None
    if isinstance(bgm_path, Path) and not bgm_path.exists():
        bgm_path = None
    
    t0 = time.perf_counter()
    use_nvenc = state.ffmpeg_caps.get("nvenc", False)
    
    # 1. Concatenate video clips (re-encode to ensure consistent parameters)
    concat_list = working_dir / "concat_list.txt"
    concat_list.write_text("\n".join(f"file '{c.as_posix()}'" for c in clips) + "\n", encoding="utf-8")
    
    stitched = working_dir / "_phase_video.mp4"
    run_ffmpeg([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-r", str(config_obj.video.fps), "-movflags", "+faststart", str(stitched)
    ])
    
    total_dur = probe_duration(stitched) or (len(clips) * 6.0)
    
    # 2. Build narration track
    vox_track = _build_narration_track(state.storyboard.scenes, clips, working_dir, total_dur, config_obj.audio)
    
    # 3. Mix audio: BGM (ducked) + Narration -> loudnorm
    mixed_audio = working_dir / "_phase_mix.m4a"
    _mix_audio(bgm_path, vox_track, mixed_audio, total_dur, config_obj.audio)
    
    # 4. Rough cut (video + mixed audio, no subtitles)
    rough_cut = working_dir / config_obj.output.rough_cut
    run_ffmpeg([
        "ffmpeg", "-y", "-i", str(stitched), "-i", str(mixed_audio),
        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "copy",
        "-shortest", "-movflags", "+faststart", str(rough_cut)
    ])
    
    # 5. Generate subtitles with Ethiopic font
    font_name, font_dir = find_ethiopic_font(config_obj.subtitles.ethiopic_fonts, config_obj.paths.fonts_dir)
    srt_path = working_dir / config_obj.output.subtitles_srt
    build_subtitles_srt(state.storyboard, clips, srt_path, font_name)
    
    # 6. Burn subtitles into final film
    final_film = working_dir / config_obj.output.final_film
    sub_filter = build_subtitle_filter(srt_path, font_name, font_dir, config_obj.subtitles)
    v_enc = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"] if use_nvenc else ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]
    
    res_sub = run_ffmpeg([
        "ffmpeg", "-y", "-i", str(stitched), "-i", str(mixed_audio),
        "-vf", sub_filter, "-map", "0:v", "-map", "1:a",
        *v_enc, "-pix_fmt", "yuv420p", "-c:a", "copy",
        "-shortest", "-movflags", "+faststart", str(final_film)
    ], check=False)
    
    if res_sub.returncode != 0 or not final_film.exists():
        # Fallback: copy rough cut if subtitle filter fails
        shutil.copy2(rough_cut, final_film)
        state.record_failure(
            "Subtitle Burn-In Fallback",
            res_sub.stderr.strip()[-400:] if res_sub.stderr else "Unknown error",
            "FFmpeg build lacks libass or Ethiopic font not found",
            "Copied rough_cut -> final_film; subtitles.srt saved alongside",
        )
        font_name = None  # Mark as not used
    
    # Cleanup temp files
    for p in [stitched, mixed_audio, concat_list]:
        p.unlink(missing_ok=True)
    if vox_track and vox_track.name == "_phase_narration.wav":
        vox_track.unlink(missing_ok=True)
    
    elapsed = time.perf_counter() - t0
    info = {
        "rough_cut": str(rough_cut),
        "final_film": str(final_film),
        "subtitles_srt": str(srt_path),
        "duration_seconds": round(probe_duration(final_film), 2),
        "file_size_mb": round(final_film.stat().st_size / (1024 * 1024), 2) if final_film.exists() else 0.0,
        "ethiopic_font_used": font_name or "default (fallback)",
    }
    
    state.record_event("FFmpeg Assembly", "completed", elapsed, **info)
    return info


def _build_narration_track(scenes: list[Scene], clips: list[Path], 
                           working_dir: Path, total_dur: float, audio_config) -> Optional[Path]:
    """Build combined narration track from per-scene or full audio."""
    per_scene = [s.narration_path for s in scenes]
    full_vox = next((p for p in per_scene if p and p.exists() and "full" in p.stem.lower()), None)
    
    if full_vox and full_vox.exists():
        return full_vox
    
    if any(p and p.exists() for p in per_scene):
        vox_track = working_dir / "_phase_narration.wav"
        inputs = []
        filter_parts = []
        
        for idx, clip_p in enumerate(clips):
            d = probe_duration(clip_p) or 6.0
            a_p = per_scene[idx]
            if a_p and a_p.exists():
                inputs.extend(["-i", str(a_p)])
                filter_parts.append(
                    f"[{len(inputs)//2 - 1}:a]aformat=sample_fmts=fltp:sample_rates=48000:"
                    f"channel_layouts=stereo,apad=whole_dur={d:.3f},atrim=0:{d:.3f},"
                    f"asetpts=PTS-STARTPTS[a{idx}]"
                )
            else:
                filter_parts.append(f"aevalsrc=0:c=stereo:s=48000:d={d:.3f}[a{idx}]")
        
        filter_parts.append("".join(f"[a{i}]" for i in range(len(clips))) + 
                          f"concat=n={len(clips)}:v=0:a=1[vox]")
        
        run_ffmpeg(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(filter_parts), 
                   "-map", "[vox]", str(vox_track)])
        return vox_track
    
    return None


def _mix_audio(bgm_path: Optional[Path], vox_track: Optional[Path], 
               output: Path, total_dur: float, audio_config) -> None:
    """Mix BGM and narration with sidechain ducking and loudnorm."""
    
    if bgm_path and bgm_path.exists() and vox_track and vox_track.exists():
        # Both BGM and narration: sidechain ducking
        fc = (
            f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"volume={audio_config.bgm_base_volume}[bgm];"
            f"[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"asplit=2[sc][main];"
            f"[bgm][sc]sidechaincompress=threshold={audio_config.sidechain_threshold}:"
            f"ratio={audio_config.sidechain_ratio}:attack={audio_config.sidechain_attack}:"
            f"release={audio_config.sidechain_release}[duck];"
            f"[main][duck]amix=inputs=2:duration=first:normalize=0,"
            f"loudnorm=I={audio_config.loudnorm_i}:TP={audio_config.loudnorm_tp}:"
            f"LRA={audio_config.loudnorm_lra}[aout]"
        )
        run_ffmpeg([
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", str(bgm_path), "-i", str(vox_track),
            "-filter_complex", fc, "-map", "[aout]", "-t", f"{total_dur:.3f}",
            "-c:a", "aac", "-b:a", "192k", str(output)
        ])
        
    elif bgm_path and bgm_path.exists():
        # BGM only: fade + loudnorm
        fc = (
            f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"afade=t=in:st=0:d=1.5,afade=t=out:st={max(0.0, total_dur - 2.0):.2f}:d=2.0,"
            f"loudnorm=I={audio_config.loudnorm_i}:TP={audio_config.loudnorm_tp}:"
            f"LRA={audio_config.loudnorm_lra}[aout]"
        )
        run_ffmpeg([
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", str(bgm_path),
            "-filter_complex", fc, "-map", "[aout]", "-t", f"{total_dur:.3f}",
            "-c:a", "aac", "-b:a", "192k", str(output)
        ])
        
    else:
        # Silence
        run_ffmpeg([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-t", f"{total_dur:.3f}", "-c:a", "aac", "-b:a", "192k", str(output)
        ])