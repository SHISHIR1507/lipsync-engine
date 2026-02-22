"""CLI for the lip sync pipeline.

Commands:
    lipsync align  — Run Pillar 1 (audio alignment only)
    lipsync sync   — Run Pillar 2 (lip sync only)
    lipsync run    — Full pipeline (align + sync)
    lipsync info   — Show video/audio info
"""

from __future__ import annotations

import json
import logging

import click

from lipsync import __version__

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("lipsync")


@click.group()
@click.version_option(version=__version__)
@click.option("--debug", is_flag=True, help="Enable debug logging")
def main(debug: bool):
    """Lip sync pipeline for dubbed videos."""
    if debug:
        logging.getLogger().setLevel(logging.DEBUG)


@main.command()
@click.option("-v", "--video", required=True, help="Original video file")
@click.option("-d", "--dubbed-audio", required=True, help="Dubbed audio file")
@click.option("-o", "--output", default="aligned_audio.wav", help="Output aligned audio")
@click.option("--whisper-model", default="base", help="Whisper model size")
@click.option("--original-lang", default=None, help="Original language code")
@click.option("--dubbed-lang", default=None, help="Dubbed language code")
def align(video, dubbed_audio, output, whisper_model, original_lang, dubbed_lang):
    """Run Pillar 1: Align dubbed audio to original video timeline.

    Detects speech in both languages, calculates timing mismatches,
    and generates time-adjusted audio that fits the video.
    """
    from lipsync.video_utils import extract_audio, get_video_info, get_audio_duration
    from lipsync.pillar1.speech_detector import detect_speech
    from lipsync.pillar1.segment_aligner import build_dialog_map
    from lipsync.pillar1.alignment_engine import align as do_align
    from lipsync.pillar1.audio_composer import generate_aligned_audio

    click.echo("=" * 60)
    click.echo("PILLAR 1: Audio Alignment")
    click.echo(f"  Video:  {video}")
    click.echo(f"  Dubbed: {dubbed_audio}")
    click.echo(f"  Output: {output}")
    click.echo("=" * 60)

    # Get video info
    info = get_video_info(video)
    click.echo(f"\nVideo: {info['width']}x{info['height']} @ {info['fps']}fps, {info['duration']:.1f}s")

    # Extract original audio
    orig_audio = extract_audio(video)

    # Detect speech segments
    click.echo("\n🔍 Detecting speech in original audio...")
    orig_segments = detect_speech(orig_audio, whisper_model, original_lang)

    click.echo("\n🔍 Detecting speech in dubbed audio...")
    dub_segments = detect_speech(dubbed_audio, whisper_model, dubbed_lang)

    # Build dialog map
    click.echo("\n📊 Building dialog map...")
    dialog_map = build_dialog_map(orig_segments, dub_segments, info["duration"], info["fps"])

    # Apply alignment
    click.echo("\n⏱️ Aligning segments...")
    dialog_map = do_align(dialog_map)

    # Generate aligned audio
    click.echo(f"\n🎵 Generating aligned audio: {output}")
    generate_aligned_audio(dubbed_audio, dialog_map, output)

    # Save dialog map
    map_path = output.replace(".wav", "_map.json")
    with open(map_path, "w") as f:
        json.dump(dialog_map.to_dict(), f, indent=2)
    click.echo(f"📊 Dialog map saved: {map_path}")

    click.echo(f"\n✅ Aligned audio ready: {output}")


@main.command()
@click.option("-v", "--video", required=True, help="Video file with face")
@click.option("-a", "--audio", required=True, help="Audio to sync lips to")
@click.option("-o", "--output", default="synced_output.mp4", help="Output video")
@click.option("--backend", default="none", help="Lip sync backend: latentsync, api, none")
@click.option("--api-key", default=None, help="API key for api backend")
def sync(video, audio, output, backend, api_key):
    """Run Pillar 2: Lip sync a video to match audio.

    Re-animates the face in the video to match the provided audio.
    Requires GPU (use Colab) or API key.
    """
    from lipsync.pillar2.engine import render

    click.echo("=" * 60)
    click.echo("PILLAR 2: Lip Sync")
    click.echo(f"  Video:   {video}")
    click.echo(f"  Audio:   {audio}")
    click.echo(f"  Backend: {backend}")
    click.echo(f"  Output:  {output}")
    click.echo("=" * 60)

    render(video, audio, output, backend=backend, api_key=api_key)
    click.echo(f"\n✅ Lip-synced video: {output}")


@main.command()
@click.option("-v", "--video", required=True, help="Original video file")
@click.option("-d", "--dubbed-audio", required=True, help="Dubbed audio file")
@click.option("-o", "--output", default="output.mp4", help="Final output video")
@click.option("--whisper-model", default="base", help="Whisper model size")
@click.option("--backend", default="none", help="Lip sync backend")
@click.option("--api-key", default=None, help="API key for api backend")
def run(video, dubbed_audio, output, whisper_model, backend, api_key):
    """Full pipeline: align audio + lip sync + compose video.

    Example:
        lipsync run -v hindi.mp4 -d tamil_dub.wav -o output.mp4
    """
    import tempfile
    from pathlib import Path
    from lipsync.video_utils import extract_audio, get_video_info, compose_video
    from lipsync.pillar1.speech_detector import detect_speech
    from lipsync.pillar1.segment_aligner import build_dialog_map
    from lipsync.pillar1.alignment_engine import align as do_align
    from lipsync.pillar1.audio_composer import generate_aligned_audio
    from lipsync.pillar2.engine import render

    click.echo("=" * 60)
    click.echo("🎬 FULL LIP SYNC PIPELINE")
    click.echo(f"  Video:   {video}")
    click.echo(f"  Dubbed:  {dubbed_audio}")
    click.echo(f"  Backend: {backend}")
    click.echo(f"  Output:  {output}")
    click.echo("=" * 60)

    work_dir = Path(tempfile.mkdtemp(prefix="lipsync_"))

    # --- Pillar 1: Align ---
    click.echo("\n📊 Stage 1: Audio Alignment")
    info = get_video_info(video)
    orig_audio = extract_audio(video, work_dir / "original.wav")
    orig_segments = detect_speech(orig_audio, whisper_model)
    dub_segments = detect_speech(dubbed_audio, whisper_model)
    dialog_map = build_dialog_map(orig_segments, dub_segments, info["duration"], info["fps"])
    dialog_map = do_align(dialog_map)

    aligned_audio = work_dir / "aligned_audio.wav"
    generate_aligned_audio(dubbed_audio, dialog_map, aligned_audio)

    # --- Pillar 2: Lip Sync ---
    if backend != "none":
        click.echo("\n🎭 Stage 2: Lip Sync")
        synced_video = work_dir / "synced.mp4"
        render(video, str(aligned_audio), str(synced_video), backend=backend, api_key=api_key)
        compose_video(str(synced_video), str(aligned_audio), output)
    else:
        click.echo("\n🎥 Stage 2: Composing video + aligned audio")
        compose_video(video, str(aligned_audio), output)

    click.echo(f"\n✅ Output: {output}")


@main.command()
@click.option("-v", "--video", required=True, help="Video file to analyze")
def info(video):
    """Show video information."""
    from lipsync.video_utils import get_video_info

    data = get_video_info(video)
    click.echo(f"Video: {video}")
    click.echo(f"  Resolution: {data['width']}x{data['height']}")
    click.echo(f"  FPS:        {data['fps']}")
    click.echo(f"  Duration:   {data['duration']:.2f}s")
    click.echo(f"  Frames:     {data['frame_count']}")


if __name__ == "__main__":
    main()
