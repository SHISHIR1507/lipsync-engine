# 🎬 Lipsync 

> **Language-agnostic lip sync pipeline for dubbed videos**
> Automatically aligns dubbed audio to the original video timeline and re-animates facial lip movements.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Problem Statement

When dubbing a video from Hindi → Tamil, the dubbed audio is often **longer** than the original. This creates critical misalignment:

```
Original (Hindi):  |==== 10.0s video ====|
Dubbed (Tamil):    |======= 12.5s audio =======|
                                          ^^^^^^ 2.5s overflow — no video!
```

**Current industry approach:** Manual VFX artists adjust frame-by-frame — slow, expensive, inconsistent.

**Our approach:** Automated two-pillar pipeline — detects speech, resolves timing, re-animates face.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    LIPSYNC V2 PIPELINE                        │
│                                                               │
│  INPUT: Original Video + Dubbed Audio                         │
│         ┌─────────────┐   ┌──────────────┐                   │
│         │ Hindi Video  │   │ Tamil Audio   │                   │
│         └──────┬───────┘   └──────┬────────┘                   │
│                │                  │                            │
│  ══════════════╪══════════════════╪════════════════════════    │
│  ║  PILLAR 1: Dialog Time-Tagging + Audio Alignment    ║      │
│  ║                                                      ║      │
│  ║  ┌──────────────┐    ┌─────────────────────┐        ║      │
│  ║  │ Whisper ASR   │───▶│ Segment Aligner     │        ║      │
│  ║  │ (any language)│    │ (1:1 / proportional) │        ║      │
│  ║  └──────────────┘    └──────────┬──────────┘        ║      │
│  ║                                  │                   ║      │
│  ║               ┌──────────────────▼──────────┐       ║      │
│  ║               │ Alignment Engine             │       ║      │
│  ║               │ ├─ SPEED_ADJUST (≤15%)       │       ║      │
│  ║               │ ├─ GAP_ABSORB (silence fill) │       ║      │
│  ║               │ └─ VIDEO_STRETCH (last resort)│       ║      │
│  ║               └──────────────────┬──────────┘       ║      │
│  ║                                  │                   ║      │
│  ║               ┌──────────────────▼──────────┐       ║      │
│  ║               │ Audio Composer               │       ║      │
│  ║               │ (librosa time_stretch)        │       ║      │
│  ║               └──────────────────┬──────────┘       ║      │
│  ══════════════════════════════════╪═══════════════════════    │
│                                     │                          │
│                           Aligned Audio                        │
│                           (fits video timeline)                │
│                                     │                          │
│  ══════════════════════════════════╪═══════════════════════    │
│  ║  PILLAR 2: Lip Sync Rendering (pluggable)           ║      │
│  ║  ┌──────────────┬──────────────┬──────────────┐     ║      │
│  ║  │ LatentSync   │ Sync Labs    │ None         │     ║      │
│  ║  │ (GPU/Colab)  │ (API)        │ (audio only) │     ║      │
│  ║  └──────────────┴──────────────┴──────────────┘     ║      │
│  ══════════════════════════════════╪═══════════════════════    │
│                                     │                          │
│  OUTPUT: Lip-synced video with aligned audio                   │
└──────────────────────────────────────────────────────────────┘
```

---

## Technical Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Speech Detection | OpenAI Whisper (ASR) | Language-agnostic sentence segmentation with timestamps |
| Segment Alignment | Custom algorithm | 1:1 pairing + proportional alignment for count mismatches |
| Duration Strategy | Rule-based engine | Cascade of SPEED_ADJUST → GAP_ABSORB → VIDEO_STRETCH |
| Audio Processing | librosa `time_stretch` | Phase vocoder for duration adjustment without pitch change |
| Lip Sync (GPU) | LatentSync (ByteDance) | Audio-conditioned latent diffusion for face re-animation |
| Lip Sync (API) | Sync Labs | Production-quality API-based lip sync |
| Video I/O | ffmpeg / ffprobe | Audio extraction, video composition, format conversion |
| CLI | Click | Command-line interface with 4 subcommands |

---

## Installation

```bash
# Clone
git clone <your-repo-url> lipsync-v2
cd lipsync-v2

# Install (editable mode)
pip install -e .

# Verify
lipsync --version   # → lipsync, version 2.0.0
lipsync --help      # → shows all commands
```

### System Requirements
- Python 3.10+
- ffmpeg (`brew install ffmpeg` on macOS)
- **No GPU required** for Pillar 1 (audio alignment)
- GPU (NVIDIA T4+) or API key needed for Pillar 2 (lip sync)

---

## Usage

### Pillar 1: Audio Alignment (runs on CPU)

```bash
# Align dubbed audio to original video timeline
lipsync align \
  -v original_hindi.mp4 \
  -d dubbed_tamil.wav \
  -o aligned_tamil.wav \
  --whisper-model base

# Output:
#   aligned_tamil.wav      — time-adjusted audio
#   aligned_tamil_map.json — full dialog map with timing data
```

### Full Pipeline

```bash
# Align + compose (no lip sync)
lipsync run \
  -v original.mp4 \
  -d dubbed.wav \
  -o output.mp4

# Align + lip sync via API
lipsync run \
  -v original.mp4 \
  -d dubbed.wav \
  -o output.mp4 \
  --backend api \
  --api-key YOUR_SYNCLABS_KEY
```

### Video Info

```bash
lipsync info -v video.mp4
# → Resolution: 1920x1080
# → FPS: 25.0
# → Duration: 5.03s
```

---

## Alignment Engine — Deep Dive

The alignment engine uses a **cascade strategy** to resolve timing mismatches:

### Strategy 1: SPEED_ADJUST
Speed up the dubbed audio by ≤15%. Psychoacoustic research shows that speedups under 15% are **imperceptible** to most listeners.

```python
# Example: Tamil sentence is 0.5s longer than Hindi
# Original: 3.0s | Dubbed: 3.5s | Delta: +0.5s
# Speed factor: 3.5 / 3.0 = 1.167x (within 1.15x limit)
# → Apply 1.167x speedup using librosa phase vocoder
```

### Strategy 2: GAP_ABSORB
When speedup alone isn't enough, absorb remaining overflow into **silence gaps** between sentences.

```python
# Example: 0.8s gap between sentences 2 and 3
# Remaining delta after speedup: 0.3s
# → Shift sentence 3 forward by 0.3s, absorbing into the 0.8s gap
```

### Strategy 3: VIDEO_STRETCH (last resort)
Slow down non-speaking video portions. Used only when delta > 40%.

### Cascade Flow
```
For each dubbed sentence:
  ├─ delta ≤ 50ms?           → NONE (no adjustment needed)
  ├─ speedup ≤ 1.15x?        → SPEED_ADJUST
  ├─ gap available ≥ 100ms?  → GAP_ABSORB + SPEED_ADJUST
  └─ else                    → VIDEO_STRETCH + SPEED_ADJUST
```

---

## Dialog Map Output

The alignment engine produces a structured JSON dialog map:

```json
{
  "original_duration": 5.03,
  "fps": 25.0,
  "total_delta": 0.36,
  "num_entries": 1,
  "num_needing_alignment": 1,
  "entries": [
    {
      "entry_id": 0,
      "original_start": 0.0,
      "original_end": 2.98,
      "original_text": "Forward shields have collapsed",
      "original_duration": 2.98,
      "dubbed_duration": 3.34,
      "delta": 0.36,
      "strategy": "SPEED_ADJUST",
      "speed_factor": 1.12,
      "aligned_start": 0.0,
      "aligned_end": 2.98
    }
  ]
}
```

---

## Project Structure

```
lipsync-v2/
├── pyproject.toml                    # Package config
├── README.md
├── .gitignore
├── src/
│   └── lipsync/
│       ├── __init__.py               # v2.0.0
│       ├── models.py                 # Data models (DialogMap, SpeechSegment, etc.)
│       ├── video_utils.py            # ffmpeg wrappers (extract, compose, probe)
│       ├── cli.py                    # Click CLI (align, sync, run, info)
│       ├── pillar1/                  # ════ Audio Alignment ════
│       │   ├── speech_detector.py    # Whisper ASR → sentence timestamps
│       │   ├── segment_aligner.py    # 1:1 + proportional segment pairing
│       │   ├── alignment_engine.py   # Strategy cascade (speed/gap/stretch)
│       │   └── audio_composer.py     # librosa time_stretch → aligned audio
│       └── pillar2/                  # ════ Lip Sync Rendering ════
│           └── engine.py             # Pluggable: LatentSync / API / none
├── notebooks/
│   └── full_pipeline.ipynb           # Self-contained Colab (Pillar 1 + 2)
└── tests/
```

---

## Colab Notebook

For the **full pipeline with GPU-powered lip sync**, use the Colab notebook:

```
notebooks/full_pipeline.ipynb
```

Self-contained — no local setup needed. Upload to Colab, set T4 GPU, run all cells.

---

## Deployment Options

| Target | Pillar 1 | Pillar 2 | Notes |
|--------|---------|---------|-------|
| **Local (Mac/Linux)** | ✅ `lipsync align` | ❌ No GPU | Audio alignment only |
| **Google Colab** | ✅ In notebook | ✅ LatentSync on T4 | Free, session-limited |
| **RunPod / AWS** | ✅ Dockerized | ✅ LatentSync on A100 | Production, ~$0.003/video |
| **API-based** | ✅ Local | ✅ Sync Labs API | Best quality, ~$0.10/video |

---

## License

MIT — see [LICENSE](LICENSE) for details.

LatentSync model weights are under [Apache 2.0](https://github.com/bytedance/LatentSync/blob/main/LICENSE) (ByteDance).
