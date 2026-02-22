"""Pillar 1 — Dialog time-tagging and audio alignment.

Handles the timing mismatch problem in dubbed videos:
- Detect speech segments in both original and dubbed audio
- Calculate per-sentence timing deltas
- Apply alignment strategies (speed adjust, gap absorb)
- Generate time-aligned audio that fits the original video
"""
