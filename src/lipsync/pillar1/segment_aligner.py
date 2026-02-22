"""Segment alignment — maps original sentences to dubbed sentences.

Handles the critical step of pairing sentences across languages,
even when segment counts don't match (e.g., one Hindi sentence
becomes two Tamil sentences).
"""

from __future__ import annotations

import logging
from typing import Optional

from lipsync.models import (
    SpeechSegment,
    DialogEntry,
    DialogMap,
    AlignmentStrategy,
)

logger = logging.getLogger(__name__)


def build_dialog_map(
    original_segments: list[SpeechSegment],
    dubbed_segments: list[SpeechSegment],
    video_duration: float,
    fps: float = 25.0,
) -> DialogMap:
    """Build a dialog map by aligning original and dubbed segments.

    This creates the sentence-level mapping that drives alignment.

    Args:
        original_segments: Speech segments from original audio.
        dubbed_segments: Speech segments from dubbed audio.
        video_duration: Total video duration in seconds.
        fps: Video frame rate.

    Returns:
        DialogMap with paired entries and calculated deltas.
    """
    logger.info(
        f"Building dialog map: "
        f"{len(original_segments)} orig, {len(dubbed_segments)} dubbed"
    )

    # Align segments
    pairs = _align_segments(original_segments, dubbed_segments)

    # Build entries
    entries = []
    for i, (orig, dub) in enumerate(pairs):
        delta = dub.duration - orig.duration if dub else 0.0

        entry = DialogEntry(
            entry_id=i,
            original_segment=orig,
            original_duration=orig.duration,
            dubbed_segment=dub,
            dubbed_duration=dub.duration if dub else 0.0,
            delta=delta,
            aligned_start_time=orig.start_time,
            aligned_end_time=orig.end_time,
        )
        entries.append(entry)

        status = "⚠️ LONGER" if delta > 0.1 else "✅ OK" if delta > -0.1 else "📏 shorter"
        logger.info(
            f"  Entry {i}: orig={orig.duration:.2f}s, "
            f"dub={dub.duration:.2f}s, "
            f"delta={delta:+.2f}s {status}"
        )

    dialog_map = DialogMap(
        entries=entries,
        original_duration=video_duration,
        fps=fps,
    )

    logger.info(
        f"Dialog map: {len(entries)} entries, "
        f"total delta={dialog_map.total_delta:+.2f}s, "
        f"{len(dialog_map.entries_needing_alignment)} need alignment"
    )

    return dialog_map


def _align_segments(
    original: list[SpeechSegment],
    dubbed: list[SpeechSegment],
) -> list[tuple[SpeechSegment, SpeechSegment]]:
    """Pair original segments with dubbed segments.

    If counts match → simple 1:1 pairing.
    If counts differ → proportional alignment.
    """
    if not original or not dubbed:
        return []

    if len(original) == len(dubbed):
        logger.info(f"Segment counts match ({len(original)}), using 1:1 alignment")
        return list(zip(original, dubbed))

    logger.info(
        f"Segment count mismatch "
        f"(orig={len(original)}, dub={len(dubbed)}), "
        f"using proportional alignment"
    )
    return _proportional_align(original, dubbed)


def _proportional_align(
    original: list[SpeechSegment],
    dubbed: list[SpeechSegment],
) -> list[tuple[SpeechSegment, SpeechSegment]]:
    """Proportionally align segments when counts don't match.

    Maps each original segment to the dubbed segment at the
    corresponding proportional position in the timeline.
    """
    orig_total = sum(s.duration for s in original)
    dub_total = sum(s.duration for s in dubbed)

    pairs = []
    for orig in original:
        # Find proportional position in dubbed timeline
        if orig_total > 0:
            proportion = (orig.start_time + orig.duration / 2) / orig_total
        else:
            proportion = 0.5

        # Find the dubbed segment at this proportion
        target_time = proportion * dub_total
        cumulative = 0.0
        best_dub = dubbed[0]

        for dub in dubbed:
            cumulative += dub.duration
            if cumulative >= target_time:
                best_dub = dub
                break

        pairs.append((orig, best_dub))

    return pairs
