"""Video and audio utility functions."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def get_video_info(video_path: str | Path) -> dict:
    """Get video metadata (duration, fps, resolution).

    Returns:
        Dict with keys: duration, fps, width, height, frame_count.
    """
    cmd = [
        "ffprobe", "-v", "quiet",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
        "-show_entries", "format=duration",
        "-print_format", "json",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")

    import json
    data = json.loads(result.stdout)

    # Get duration from format
    duration = float(data.get("format", {}).get("duration", 0))

    # Get video stream info
    info = {"duration": duration, "fps": 25.0, "width": 0, "height": 0, "frame_count": 0}

    for stream in data.get("streams", []):
        if stream.get("width"):
            info["width"] = int(stream["width"])
            info["height"] = int(stream["height"])
            # Parse fps from r_frame_rate (e.g., "25/1")
            fps_str = stream.get("r_frame_rate", "25/1")
            if "/" in fps_str:
                num, den = fps_str.split("/")
                info["fps"] = float(num) / float(den) if float(den) > 0 else 25.0
            else:
                info["fps"] = float(fps_str)
            info["frame_count"] = int(info["duration"] * info["fps"])
            break

    return info


def extract_audio(
    video_path: str | Path,
    output_path: Optional[str | Path] = None,
    sample_rate: int = 16000,
) -> Path:
    """Extract audio track from a video file.

    Args:
        video_path: Path to the input video.
        output_path: Where to save the audio. Defaults to <video>.wav.
        sample_rate: Audio sample rate (16kHz for Whisper).

    Returns:
        Path to the extracted audio file.
    """
    video_path = Path(video_path)
    if output_path is None:
        output_path = video_path.with_suffix(".wav")
    else:
        output_path = Path(output_path)

    if output_path.exists():
        logger.info(f"Audio already extracted: {output_path}")
        return output_path

    logger.info(f"Extracting audio: {video_path.name} -> {output_path.name}")

    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
        "-ac", "1",
        "-y",
        str(output_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr}")

    logger.info(f"Audio extracted: {output_path}")
    return output_path


def get_audio_duration(audio_path: str | Path) -> float:
    """Get audio duration in seconds."""
    import soundfile as sf
    return sf.info(str(audio_path)).duration


def compose_video(
    video_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Combine a video with an audio track.

    Args:
        video_path: Source video (original or lip-synced).
        audio_path: Audio track (aligned audio from Pillar 1).
        output_path: Where to save the output.

    Returns:
        Path to the composed video.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Composing: {Path(video_path).name} + {Path(audio_path).name}")

    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-y",
        str(output_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr}")

    logger.info(f"Output: {output_path}")
    return output_path
