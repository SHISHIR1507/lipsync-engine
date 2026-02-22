"""Core data models for the lip sync pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


class AlignmentStrategy(Enum):
    """Strategy to handle duration mismatch between original and dubbed audio."""

    SPEED_ADJUST = auto()      # Speed up/slow down dubbed audio (≤15% change)
    GAP_ABSORB = auto()        # Absorb overflow into surrounding silence gaps
    VIDEO_STRETCH = auto()     # Slow down non-speaking video portions (last resort)
    NONE = auto()              # No adjustment needed


@dataclass
class WordTimestamp:
    """Word-level timing information."""

    word: str
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


@dataclass
class SpeechSegment:
    """A segment of continuous speech (a sentence/phrase)."""

    segment_id: int
    start_time: float
    end_time: float
    text: str
    language: str = ""
    confidence: float = 0.0
    words: list[WordTimestamp] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


@dataclass
class SceneBoundary:
    """A detected scene boundary in the video."""

    scene_id: int
    start_time: float
    end_time: float
    start_frame: int = 0
    end_frame: int = 0

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


@dataclass
class FaceRegion:
    """A detected face in a video frame."""

    x: int
    y: int
    width: int
    height: int
    confidence: float = 0.0
    speaker_id: Optional[int] = None


@dataclass
class DialogEntry:
    """A single entry mapping original speech to its dubbed counterpart.

    This is the core data structure for the alignment pipeline.
    """

    entry_id: int

    # Original segment
    original_segment: SpeechSegment
    original_duration: float

    # Dubbed segment
    dubbed_segment: Optional[SpeechSegment] = None
    dubbed_duration: float = 0.0

    # Duration delta (positive = dubbed is longer = PROBLEM)
    delta: float = 0.0

    # Context
    scene_id: Optional[int] = None
    speaker_id: Optional[int] = None
    is_on_screen: bool = True
    face_region: Optional[FaceRegion] = None

    # Alignment decision
    strategy: AlignmentStrategy = AlignmentStrategy.NONE
    aligned_start_time: float = 0.0
    aligned_end_time: float = 0.0
    speed_factor: float = 1.0

    @property
    def needs_alignment(self) -> bool:
        return self.delta > 0.05  # 50ms tolerance

    @property
    def aligned_duration(self) -> float:
        return self.aligned_end_time - self.aligned_start_time


@dataclass
class DialogMap:
    """The complete time-tagged dialog map for a video.

    Central data structure that orchestrates the entire pipeline.
    """

    entries: list[DialogEntry] = field(default_factory=list)
    scenes: list[SceneBoundary] = field(default_factory=list)
    original_duration: float = 0.0
    fps: float = 25.0

    @property
    def total_delta(self) -> float:
        return sum(e.delta for e in self.entries)

    @property
    def entries_needing_alignment(self) -> list[DialogEntry]:
        return [e for e in self.entries if e.needs_alignment]

    def get_gap_before(self, entry_id: int) -> float:
        idx = next(
            (i for i, e in enumerate(self.entries) if e.entry_id == entry_id), None
        )
        if idx is None or idx == 0:
            return 0.0
        prev = self.entries[idx - 1]
        current = self.entries[idx]
        return max(0.0, current.original_segment.start_time - prev.original_segment.end_time)

    def get_gap_after(self, entry_id: int) -> float:
        idx = next(
            (i for i, e in enumerate(self.entries) if e.entry_id == entry_id), None
        )
        if idx is None or idx >= len(self.entries) - 1:
            return 0.0
        current = self.entries[idx]
        nxt = self.entries[idx + 1]
        return max(0.0, nxt.original_segment.start_time - current.original_segment.end_time)

    def to_dict(self) -> dict:
        """Serialize to dict for JSON export."""
        return {
            "original_duration": self.original_duration,
            "fps": self.fps,
            "total_delta": self.total_delta,
            "num_entries": len(self.entries),
            "num_needing_alignment": len(self.entries_needing_alignment),
            "entries": [
                {
                    "entry_id": e.entry_id,
                    "original_start": e.original_segment.start_time,
                    "original_end": e.original_segment.end_time,
                    "original_text": e.original_segment.text,
                    "original_duration": e.original_duration,
                    "dubbed_duration": e.dubbed_duration,
                    "delta": e.delta,
                    "strategy": e.strategy.name,
                    "aligned_start": e.aligned_start_time,
                    "aligned_end": e.aligned_end_time,
                    "speed_factor": e.speed_factor,
                }
                for e in self.entries
            ],
        }
