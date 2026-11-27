# Automated Filmmaking Pipeline: "The Ethiopian Who Changed the World by Accident"

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)
[![Diffusers](https://img.shields.io/badge/Diffusers-0.25+-orange.svg)](https://huggingface.co/docs/diffusers)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-6.0+-green.svg)](https://ffmpeg.org)

An end-to-end automated filmmaking pipeline that generates a 12-scene documentary-style video about the Ethiopian legend of coffee's discovery, from storyboard to final rendered film with Amharic subtitles, background music, and narration.

## 🎬 Project Overview

This pipeline automates the complete filmmaking process:

```
Storyboard JSON → Scene Images → Narration Audio → Video Clips → Background Music → Final Film
     (12 scenes)     (12 PNGs)       (TTS/Existing)    (Wan I2V/FFmpeg)   (ACE-Step)      (MP4 + SRT)
```

**Target Output:** A 74-second 16:9 video with:
- 12 animated scenes via Wan Image-to-Video or FFmpeg camera motion
- Synthesized or provided narration per scene
- 3 candidate background music tracks (ACE-Step + harmonic fallback)
- Amharic (Ethiopic) subtitles burned in with proper font rendering
- Loudness-normalized audio mix with sidechain ducking

## 🏗️ Architecture

```
filmmaker/
├── core/                 # Core pipeline orchestration
│   ├── __init__.py
│   ├── config.py         # Centralized configuration
│   ├── orchestrator.py   # Main pipeline coordinator
│   ├── state.py          # Pipeline state & caching
│   └── models.py         # Data classes (Scene, Storyboard, etc.)
├── stages/               # Pipeline stages (7 components)
│   ├── __init__.py
│   ├── storyboard_reader.py
│   ├── image_generator.py
│   ├── narration_generator.py
│   ├── video_generator.py
│   ├── music_generator.py
│   └── ffmpeg_editor.py
├── utils/                # Shared utilities
│   ├── __init__.py
│   ├── ffmpeg.py         # FFmpeg wrappers
│   ├── audio.py          # Audio I/O helpers
│   ├── subtitle.py       # SRT generation
│   ├── gpu.py            # GPU detection & memory config
│   ├── cache.py          # SHA-256 content caching
│   └── logging.py        # Structured logging & reports
├── assets/               # Static assets (fonts, defaults)
└── cli.py                # Command-line interface
```

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+**
- **NVIDIA GPU** (tested on Tesla T4 16GB / RTX 3090+)
- **FFmpeg** with `h264_nvenc` (for GPU encoding) or `libx264` fallback
- **Conda** or `pip` for dependency management

### Installation

```bash
# Clone or navigate to project
cd /Users/mac/Desktop/Video_generation

# Create environment (recommended)
conda create -n filmmaker python=3.10 -y
conda activate filmmaker

# Install PyTorch with CUDA support
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y

# Install Python dependencies
pip install -r requirements.txt

# Verify FFmpeg
ffmpeg -version
ffmpeg -encoders | grep nvenc
```

### Configuration

Edit `config.yaml` or set environment variables:

```yaml
# config.yaml
pipeline:
  enable_wan_i2v: true
  overwrite_clips: false
  overwrite_images: false
  overwrite_narration: false
  overwrite_music: false
  force_rebuild: false

models:
  wan_model_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
  ace_model_id: "ACE-Step/acestep-v15-xl-turbo-diffusers"

video:
  fps: 24
  i2v_resolution: [832, 480]
  ffmpeg_resolution: [1280, 720]

audio:
  sample_rate: 48000

paths:
  raw_json: "/kaggle/input/datasets/eyasusaketa1/vgeneration/storyboard.json"
  working_dir: "/kaggle/working"
  images_dir: null  # auto-detect
```

### Run the Pipeline

```bash
# Full pipeline (all 7 stages)
python -m filmmaker.cli run

# Or run specific stages
python -m filmmaker.cli run --stage storyboard
python -m filmmaker.cli run --stage images
python -m filmmaker.cli run --stage narration
python -m filmmaker.cli run --stage video
python -m filmmaker.cli run --stage music
python -m filmmaker.cli run --stage assembly

# Force rebuild (ignore cache)
python -m filmmaker.cli run --force-rebuild

# Dry run (show what would execute)
python -m filmmaker.cli run --dry-run
```

### Expected Outputs

```
/kaggle/working/
├── storyboard_clean.json      # Repaired JSON
├── videos/
│   ├── shot_01.mp4 ... shot_12.mp4
├── music/
│   ├── candidate_01_acoustic_masinko.wav
│   ├── candidate_02_cinematic_ambient.wav
│   ├── candidate_03_rhythmic_ethio_groove.wav
│   └── selected_bgm.wav
├── subtitles.srt              # Amharic + English captions
├── rough_cut.mp4              # Video + audio (no subs)
├── final_film.mp4             # Complete film with burned subtitles
├── EXPERIMENTS.md             # Stage timings & metrics
├── FAILURES.md                # Issues & mitigations
├── orchestrator_run.json      # Full telemetry
└── .cache/cache_manifest.json # SHA-256 cache index
```

## 🎯 Pipeline Stages Detail

### 1. Storyboard Reader (`stages/storyboard_reader.py`)
- Loads `storyboard.json` from read-only Kaggle input
- Repairs malformed JSON: unescaped inner quotes, control characters, missing commas
- Structural salvage fallback extracts scenes even from severely broken JSON
- Writes clean UTF-8 copy to `/kaggle/working/storyboard_clean.json`
- **Cache key:** SHA-256 of raw JSON content

### 2. Image Generator (`stages/image_generator.py`)
- Auto-detects `shot_01.png`–`shot_12.png` under `/kaggle/input`
- Falls back to folder with most PNGs if `shot_01.png` not found
- T2I generation placeholder for missing scenes (integrate Stable Diffusion / FLUX)
- **Cache key:** Image file SHA-256 + scene index

### 3. Narration Generator (`stages/narration_generator.py`)
- Resolves existing per-scene audio (`shot_01.wav`, `scene_01.mp3`, etc.)
- Resolves full narration track (`full_narration.wav`, `voiceover_full.mp3`)
- TTS synthesis placeholder (integrate Coqui TTS, ElevenLabs, gTTS, etc.)
- Aligns audio duration to scene timing via FFmpeg `apad`/`atrim`
- **Cache key:** Audio file SHA-256 + scene duration

### 4. Video Generator (`stages/video_generator.py`)
**Primary: Wan Image-to-Video (GPU)**
- Loads `Wan-AI/Wan2.2-TI2V-5B-Diffusers` with `bfloat16`/`float16`
- Memory-safe on Tesla T4 (14.56 GB):
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  - `enable_model_cpu_offload()` for sequential layer offloading
  - VAE slicing + tiling enabled
  - `torch.cuda.empty_cache()` between scenes
- 20 inference steps, guidance_scale=4.5, 24 FPS

**Fallback: FFmpeg Camera Motion (GPU/CPU)**
- Single-direction `zoompan` (no back-and-forth oscillation)
- Motion heuristics from `motion_prompt`: push in, pull back, pan left/right, gentle drift
- `h264_nvenc` (NVENC) or `libx264` encoding
- 1280×720 @ 24 FPS, CRF 20 / CQ 20

### 5. Music Generator (`stages/music_generator.py`)
- **ACE-Step** (`ACE-Step/acestep-v15-xl-turbo-diffusers`) for 3 candidates:
  1. Acoustic Masinko (Ethiopian krar/masinko, hand drum, 78 BPM)
  2. Cinematic Ambient (warm pads, marimba, guitar, 84 BPM)
  3. Rhythmic Ethio Groove (flute, bass, percussion, 96 BPM)
- **Harmonic Fallback** (no GPU/model): Pentatonic stereo bed with LFO modulation
- Respects `music_selection.json` → `selected_bgm.wav`
- Duration matches total storyboard duration (clamped 12–120s)

### 6. FFmpeg Editor (`stages/ffmpeg_editor.py`)
- Concatenates scene clips via `concat` demuxer (stream copy → re-encode fallback)
- Mixes narration + sidechain-ducked BGM:
  - BGM volume 0.35, sidechain threshold 0.025, ratio 6:1
  - EBU R128 loudnorm: I=-16 LUFS, TP=-1.5 dBTP, LRA=11 LU
- Generates `subtitles.srt` from scene narrations + durations
- **Ethiopic Font Detection**: Scans `/usr/share/fonts`, `~/.fonts`, `/kaggle/working/fonts` for:
  - Noto Sans Ethiopic
  - Abyssinica SIL
- Burns subtitles via `libass` with `FontName=` and `force_style=`
- Exports `rough_cut.mp4` (no subs) and `final_film.mp4` (burned subs)

### 7. Caching System (`utils/cache.py`)
- `.cache/cache_manifest.json` with per-stage entries:
  ```json
  {
    "video_generator": {
      "a1b2c3d4": {
        "outputs": ["/kaggle/working/videos/shot_01.mp4", ...],
        "meta": {"wan_used": true, "device": "cuda:0"},
        "timestamp_utc": "2026-11-27T00:00:00Z"
      }
    }
  }
  ```
- Cache key = SHA-256(stage_name | input_content_hash | config_hash)
- Auto-reuse on unchanged inputs/config; `FORCE_REBUILD=true` bypasses
- Records timings to `EXPERIMENTS.md`, failures to `FAILURES.md`, full telemetry to `orchestrator_run.json`

## 📊 Monitoring & Logs

### EXPERIMENTS.md
Markdown report with stage timings, GPU/FFmpeg caps, clip counts, music candidates, final film specs.

### FAILURES.md
Structured failure records:
- Title, Symptom, Root Cause, Resolution
- Example: "Wan I2V Init Failed" → "VRAM OOM on T4" → "FFmpeg fallback"

### orchestrator_run.json
Machine-readable telemetry for CI/CD integration.

## 🔧 Extending the Pipeline

### Add a New TTS Engine
```python
# stages/narration_generator.py
def synthesize_tts(text: str, out_path: Path, voice: str = "en-US") -> Path:
    # Your Coqui / ElevenLabs / gTTS integration
    pass
```

### Add a New Video Model
```python
# stages/video_generator.py
class VideoBackend(Protocol):
    def generate(self, image: Path, prompt: str, duration: float, out: Path) -> None: ...

def register_backend(name: str, backend: VideoBackend) -> None:
    VIDEO_BACKENDS[name] = backend
```

### Custom Subtitle Styling
```python
# utils/subtitle.py
STYLE_PRESETS = {
    "ethiopic": "FontName=Noto Sans Ethiopic,FontSize=22,PrimaryColour=&H00FFFFFF,...",
    "cinematic": "FontName=Inter,FontSize=24,PrimaryColour=&H00FFFF00,Outline=3,...",
}
```

## 🧪 Testing

```bash
# Validate storyboard schema
python -m filmmaker.utils.validate_storyboard /kaggle/working/storyboard_clean.json

# Test FFmpeg filter generation
python -c "from filmmaker.utils.ffmpeg import build_zoompan_filter; print(build_zoompan_filter('push in', 6.0))"

# Dry run cache check
python -m filmmaker.cli run --dry-run
```

## 📁 Project Structure for Portfolio

```
Video_generation/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── config.yaml              # Centralized config
├── .gitignore
├── filmmaker/               # Main package
│   ├── __init__.py
│   ├── cli.py               # Entry point
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── orchestrator.py
│   │   ├── state.py
│   │   └── models.py
│   ├── stages/
│   │   ├── __init__.py
│   │   ├── storyboard_reader.py
│   │   ├── image_generator.py
│   │   ├── narration_generator.py
│   │   ├── video_generator.py
│   │   ├── music_generator.py
│   │   └── ffmpeg_editor.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── ffmpeg.py
│   │   ├── audio.py
│   │   ├── subtitle.py
│   │   ├── gpu.py
│   │   ├── cache.py
│   │   ├── logging.py
│   │   └── validate_storyboard.py
│   └── assets/
│       └── fonts/           # Place Ethiopic fonts here
├── DESIGN.md                # Original design doc
├── storyboard.json          # Source storyboard
└── scripts/                 # Legacy standalone scripts (archived)
    ├── create_radio_cut.py
    ├── generate_image.py
    ├── generate_narration.py
    ├── image_to_video.py
    ├── music_generation.py
    ├── phase3_pipeline.py
    ├── pipeline_orchestrator.py
    └── validate_storyboard.py
```

## 🎓 Learning Outcomes Demonstrated

- **Systems Engineering**: 7-stage pipeline with clean interfaces, error boundaries, fallback chains
- **GPU Memory Management**: T4 optimization (expandable segments, CPU offload, VAE tiling, inter-step cleanup)
- **Robust Data Parsing**: JSON salvage from malformed input with structural heuristics
- **Media Processing**: FFmpeg filter graphs, sidechain compression, loudnorm, libass subtitles
- **Generative AI Integration**: Diffusers pipelines (Wan I2V, ACE-Step) with graceful degradation
- **Caching & Reproducibility**: Content-addressable caching with SHA-256 keys
- **Observability**: Structured logging, Markdown reports, JSON telemetry
- **Cross-platform Font Handling**: Ethiopic script rendering via fontconfig/libass
- **Portfolio-Ready Documentation**: Clear architecture, configuration, extension points

## 📄 License

MIT License — Free for portfolio, learning, and commercial use.

## 🙏 Acknowledgments

- **Wan-AI** for Wan 2.2 Image-to-Video
- **ACE-Step** team for music generation
- **Hugging Face Diffusers** for pipeline abstractions
- **FFmpeg** for media processing backbone
- **Ethiopian coffee culture** for the inspiring story# storyboard-to-cinema
