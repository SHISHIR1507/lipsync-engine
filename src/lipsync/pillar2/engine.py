"""Lip sync rendering engine — pluggable backend.

Supports multiple backends:
- latentsync: Local GPU inference (for Colab/GPU servers)
- api: External API (Sync Labs, HeyGen) for production quality

The engine interface is simple: video + audio → lip-synced video.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def render(
    video_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path,
    backend: str = "latentsync",
    **kwargs,
) -> Path:
    """Render lip-synced video.

    Args:
        video_path: Video with the face to re-animate.
        audio_path: Audio to sync lips to (aligned audio from Pillar 1).
        output_path: Where to save the output.
        backend: Which rendering backend to use.
            - "latentsync" — LatentSync (needs GPU)
            - "api" — External API
            - "none" — Skip lip sync, just compose video + audio

    Returns:
        Path to the lip-synced video.
    """
    output_path = Path(output_path)

    if backend == "none":
        logger.info("Skipping lip sync (backend=none), composing video + audio")
        from lipsync.video_utils import compose_video
        return compose_video(video_path, audio_path, output_path)

    elif backend == "latentsync":
        return _render_latentsync(video_path, audio_path, output_path, **kwargs)

    elif backend == "api":
        api_key = kwargs.get("api_key")
        if not api_key:
            raise ValueError("API key required for api backend. Pass api_key=...")
        return _render_api(video_path, audio_path, output_path, api_key, **kwargs)

    else:
        raise ValueError(f"Unknown backend: {backend}. Use: latentsync, api, none")


def _render_latentsync(
    video_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path,
    inference_steps: int = 20,
    guidance_scale: float = 1.0,
    seed: int = 42,
    **kwargs,
) -> Path:
    """Render using LatentSync (requires GPU + LatentSync installed).

    This wraps the LatentSync inference pipeline. On Colab, the
    notebook handles the LatentSync setup. For local use, LatentSync
    must be installed separately.
    """
    logger.info(f"LatentSync lip sync: {Path(video_path).name}")
    logger.info(f"  Steps: {inference_steps}, Guidance: {guidance_scale}")

    try:
        # Try importing LatentSync
        from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
    except ImportError:
        raise RuntimeError(
            "LatentSync not installed. Options:\n"
            "  1. Use the Colab notebook (has LatentSync built-in)\n"
            "  2. pip install latentsync (if available)\n"
            "  3. Use backend='api' for API-based lip sync\n"
            "  4. Use backend='none' to skip lip sync"
        )

    # LatentSync inference would go here
    # In practice, the Colab notebook embeds this directly
    raise NotImplementedError(
        "Local LatentSync inference requires GPU setup. "
        "Use the Colab notebook for GPU-powered lip sync."
    )


def _render_api(
    video_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path,
    api_key: str,
    provider: str = "synclabs",
    **kwargs,
) -> Path:
    """Render using an external lip sync API.

    Supported providers:
    - synclabs: Sync Labs API (https://synclabs.so)
    """
    logger.info(f"API lip sync ({provider}): {Path(video_path).name}")

    if provider == "synclabs":
        return _synclabs_render(video_path, audio_path, output_path, api_key)
    else:
        raise ValueError(f"Unknown API provider: {provider}")


def _synclabs_render(
    video_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path,
    api_key: str,
) -> Path:
    """Sync Labs API integration.

    See: https://docs.synclabs.so
    """
    import requests

    logger.info("Submitting to Sync Labs API...")

    # Submit job
    response = requests.post(
        "https://api.synclabs.so/lipsync",
        headers={"x-api-key": api_key},
        files={
            "video": open(str(video_path), "rb"),
            "audio": open(str(audio_path), "rb"),
        },
    )
    response.raise_for_status()
    job = response.json()

    logger.info(f"Job submitted: {job.get('id', 'unknown')}")

    # Poll for completion
    import time
    job_id = job["id"]
    while True:
        status = requests.get(
            f"https://api.synclabs.so/lipsync/{job_id}",
            headers={"x-api-key": api_key},
        ).json()

        if status["status"] == "completed":
            # Download result
            video_url = status["output_url"]
            video_data = requests.get(video_url).content
            Path(output_path).write_bytes(video_data)
            logger.info(f"Lip-synced video saved: {output_path}")
            return Path(output_path)

        elif status["status"] == "failed":
            raise RuntimeError(f"Sync Labs job failed: {status.get('error')}")

        logger.info(f"Job status: {status['status']}...")
        time.sleep(5)
