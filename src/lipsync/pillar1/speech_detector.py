"""Speech detection using OpenAI Whisper.

Detects sentence-level speech segments with timestamps in any language.
Works for both original and dubbed audio.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import whisper

from lipsync.models import SpeechSegment, WordTimestamp

logger = logging.getLogger(__name__)

_model_cache: dict[str, whisper.Whisper] = {}


def _get_model(model_size: str = "base") -> whisper.Whisper:
    """Load Whisper model (cached)."""
    if model_size not in _model_cache:
        logger.info(f"Loading Whisper model: {model_size}")
        _model_cache[model_size] = whisper.load_model(model_size)
    return _model_cache[model_size]


def detect_speech(
    audio_path: str | Path,
    model_size: str = "base",
    language: Optional[str] = None,
    word_timestamps: bool = True,
) -> list[SpeechSegment]:
    """Detect speech segments with sentence-level timestamps.

    Uses OpenAI Whisper — works for any language (auto-detects if
    language is not specified).

    Args:
        audio_path: Path to audio or video file.
        model_size: Whisper model size (tiny/base/small/medium/large).
        language: ISO language code or None for auto-detect.
        word_timestamps: Also extract word-level timestamps.

    Returns:
        List of SpeechSegment objects with timing data.
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model = _get_model(model_size)

    logger.info(
        f"Detecting speech: {audio_path.name} "
        f"(model={model_size}, lang={language or 'auto'})"
    )

    result = model.transcribe(
        str(audio_path),
        language=language,
        word_timestamps=word_timestamps,
        verbose=False,
    )

    detected_lang = result.get("language", "unknown")
    logger.info(f"Detected language: {detected_lang}")

    segments = []
    for i, seg in enumerate(result["segments"]):
        words = []
        if word_timestamps and "words" in seg:
            words = [
                WordTimestamp(
                    word=w["word"].strip(),
                    start_time=w["start"],
                    end_time=w["end"],
                )
                for w in seg["words"]
            ]

        segments.append(SpeechSegment(
            segment_id=i,
            start_time=seg["start"],
            end_time=seg["end"],
            text=seg["text"].strip(),
            language=detected_lang,
            confidence=seg.get("avg_logprob", 0.0),
            words=words,
        ))

    logger.info(f"Found {len(segments)} speech segments")
    for s in segments:
        logger.debug(f"  [{s.start_time:.1f}-{s.end_time:.1f}s] {s.text[:50]}")

    return segments
