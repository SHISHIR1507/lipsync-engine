"""Duration alignment engine — resolves timing mismatches.

When dubbed audio is LONGER than the original, this module decides
HOW to handle it per sentence:

Strategies (in priority order):
1. SPEED_ADJUST — Speed up dubbed audio ≤15% (barely noticeable)
2. GAP_ABSORB — Absorb overflow into adjacent silence gaps
3. VIDEO_STRETCH — Slow down non-speaking video (last resort)
"""

from __future__ import annotations

import logging

from lipsync.models import (
    DialogEntry,
    DialogMap,
    AlignmentStrategy,
)

logger = logging.getLogger(__name__)

# Configuration
MAX_SPEED_FACTOR = 1.15    # Max speedup before audio sounds unnatural
MIN_SPEED_FACTOR = 0.90    # Max slowdown
DELTA_TOLERANCE = 0.05     # 50ms tolerance
MIN_GAP_USABLE = 0.1       # Min gap worth absorbing into


def align(dialog_map: DialogMap) -> DialogMap:
    """Apply alignment strategies to a dialog map.

    Main entry point. For each entry with a timing mismatch,
    selects the optimal strategy and cascades timing adjustments.

    Args:
        dialog_map: DialogMap with deltas calculated.

    Returns:
        Updated DialogMap with strategies and adjusted timings.
    """
    entries_to_align = dialog_map.entries_needing_alignment

    if not entries_to_align:
        logger.info("No alignment needed — all entries fit within tolerance")
        return dialog_map

    logger.info(f"Aligning {len(entries_to_align)} entries "
                f"(total delta: {dialog_map.total_delta:+.2f}s)")

    # Step 1: Choose strategy for each entry
    for entry in entries_to_align:
        strategy, speed_factor, remaining = _choose_strategy(entry, dialog_map)
        entry.strategy = strategy
        entry.speed_factor = speed_factor

        logger.info(
            f"  Entry {entry.entry_id}: delta={entry.delta:+.2f}s → "
            f"{strategy.name} (speed={speed_factor:.2f}x)"
        )

    # Step 2: Cascade timing adjustments
    _cascade_timings(dialog_map)

    return dialog_map


def _choose_strategy(
    entry: DialogEntry,
    dialog_map: DialogMap,
) -> tuple[AlignmentStrategy, float, float]:
    """Choose the optimal strategy for a single entry.

    Returns:
        Tuple of (strategy, speed_factor, remaining_delta).
    """
    delta = entry.delta

    if delta <= DELTA_TOLERANCE:
        return AlignmentStrategy.NONE, 1.0, 0.0

    # Guard against zero-duration original
    if entry.original_duration <= 0:
        return AlignmentStrategy.VIDEO_STRETCH, MAX_SPEED_FACTOR, delta

    # Strategy 1: Speed up dubbed audio
    speed_needed = entry.dubbed_duration / entry.original_duration

    if speed_needed <= MAX_SPEED_FACTOR:
        # Can fully resolve by speeding up
        return AlignmentStrategy.SPEED_ADJUST, speed_needed, 0.0

    # Strategy 2: Speed up to max + absorb remaining into gaps
    remaining_after_speed = entry.dubbed_duration / MAX_SPEED_FACTOR - entry.original_duration
    gap_after = dialog_map.get_gap_after(entry.entry_id)
    gap_before = dialog_map.get_gap_before(entry.entry_id)
    total_gap = gap_after + gap_before

    if total_gap >= remaining_after_speed and total_gap >= MIN_GAP_USABLE:
        return AlignmentStrategy.GAP_ABSORB, MAX_SPEED_FACTOR, 0.0

    # Strategy 3: Speed up to max (partial fix, best we can do)
    if speed_needed <= MAX_SPEED_FACTOR * 1.3:
        return AlignmentStrategy.SPEED_ADJUST, min(speed_needed, MAX_SPEED_FACTOR), remaining_after_speed

    # Strategy 4: Video stretch (last resort)
    return AlignmentStrategy.VIDEO_STRETCH, MAX_SPEED_FACTOR, remaining_after_speed


def _cascade_timings(dialog_map: DialogMap):
    """Cascade timing adjustments through all entries.

    When one entry's strategy shifts timing, all subsequent
    entries need their aligned_start/end updated.
    """
    cumulative_shift = 0.0

    for entry in dialog_map.entries:
        entry.aligned_start_time = entry.original_segment.start_time + cumulative_shift
        entry.aligned_end_time = entry.original_segment.end_time + cumulative_shift

        if entry.strategy == AlignmentStrategy.GAP_ABSORB:
            # Absorbing into gap shifts subsequent entries
            remaining = (entry.dubbed_duration / entry.speed_factor) - entry.original_duration
            cumulative_shift += max(0, remaining)

        elif entry.strategy == AlignmentStrategy.VIDEO_STRETCH:
            remaining = (entry.dubbed_duration / entry.speed_factor) - entry.original_duration
            cumulative_shift += max(0, remaining)
