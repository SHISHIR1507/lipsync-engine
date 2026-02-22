"""Audio composer — generates time-aligned dubbed audio.

Takes the original dubbed audio and applies per-segment speed
adjustments to produce audio that fits the original video timeline.
"""

from __future__ import annotations

import logging
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from lipsync.models import DialogMap, AlignmentStrategy

logger = logging.getLogger(__name__)


def generate_aligned_audio(
    dubbed_audio_path: str | Path,
    dialog_map: DialogMap,
    output_path: str | Path,
    sample_rate: int = 16000,
) -> Path:
    """Generate time-aligned audio from the dialog map.

    For each dialog entry, extracts the dubbed segment,
    applies speed adjustment, and places it at the correct
    position in the output timeline.

    Args:
        dubbed_audio_path: Path to the original dubbed audio.
        dialog_map: Aligned dialog map with strategies.
        output_path: Where to save the aligned audio.
        sample_rate: Audio sample rate.

    Returns:
        Path to the aligned audio file.
    """
    dubbed_audio_path = Path(dubbed_audio_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load dubbed audio
    dubbed_audio, sr = librosa.load(str(dubbed_audio_path), sr=sample_rate, mono=True)
    total_samples = len(dubbed_audio)

    # Create output buffer matching original video duration
    output_samples = int(dialog_map.original_duration * sample_rate)
    output_audio = np.zeros(output_samples, dtype=np.float32)

    logger.info(
        f"Generating aligned audio: "
        f"{dialog_map.original_duration:.2f}s output, "
        f"{len(dialog_map.entries)} entries"
    )

    for entry in dialog_map.entries:
        if entry.dubbed_segment is None:
            continue

        # Extract dubbed segment
        seg_start = int(entry.dubbed_segment.start_time * sample_rate)
        seg_end = int(entry.dubbed_segment.end_time * sample_rate)
        seg_end = min(seg_end, total_samples)

        if seg_start >= seg_end:
            continue

        segment_audio = dubbed_audio[seg_start:seg_end].copy()

        # Apply speed adjustment if needed
        if entry.speed_factor != 1.0 and entry.speed_factor > 0:
            segment_audio = librosa.effects.time_stretch(
                segment_audio, rate=entry.speed_factor
            )

        # Place at aligned position
        out_start = int(entry.aligned_start_time * sample_rate)
        out_end = out_start + len(segment_audio)

        # Clip to output bounds
        if out_end > output_samples:
            segment_audio = segment_audio[:output_samples - out_start]
            out_end = output_samples

        if 0 <= out_start < output_samples:
            write_len = min(len(segment_audio), output_samples - out_start)
            output_audio[out_start:out_start + write_len] = segment_audio[:write_len]

    # Save
    sf.write(str(output_path), output_audio, sample_rate)

    # Log stats
    max_amp = np.max(np.abs(output_audio))
    non_zero = np.count_nonzero(output_audio)
    logger.info(
        f"Aligned audio saved: {output_path} "
        f"({dialog_map.original_duration:.1f}s, "
        f"max_amp={max_amp:.4f}, "
        f"non_zero={non_zero}/{output_samples})"
    )

    return output_path
