"""
Script 1: Convert .webm video files to .mp3 audio files.

Usage:
    python 1_webm_to_mp3.py --input path/to/webm_folder --output path/to/mp3_folder

Requirements:
    pip install ffmpeg-python
    (Also requires ffmpeg binary installed on your system: sudo apt install ffmpeg)
"""

import argparse
import logging
import subprocess
from pathlib import Path

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def convert_webm_to_mp3(input_path: Path, output_path: Path) -> bool:
    """
    Convert a single .webm file to .mp3 using ffmpeg.
    Audio is resampled to 16 000 Hz mono — the standard for Whisper models.

    Returns True on success, False on failure.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",                        # overwrite output without asking
        "-i", str(input_path),       # input file
        "-vn",                       # drop video stream
        "-acodec", "libmp3lame",     # MP3 encoder
        "-ar", "16000",              # resample to 16 kHz (Whisper requirement)
        "-ac", "1",                  # mono channel
        "-q:a", "2",                 # VBR quality (0=best, 9=worst); 2 is high quality
        str(output_path),
    ]

    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        logger.info(f"Converted : {input_path.name}  →  {output_path.name}")
        return True

    except subprocess.CalledProcessError as e:
        logger.error(f"Failed    : {input_path.name}")
        logger.error(f"ffmpeg stderr: {e.stderr.decode(errors='replace')}")
        return False


def main():

    input_dir  = Path("/home/adarsh/PROJECTS/LipReading/Raw Dataset/videos")
    output_dir = Path("/home/adarsh/PROJECTS/LipReading/Raw Dataset/mp3_audio")

    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect all .webm files (case-insensitive)
    webm_files = sorted(input_dir.rglob("*.webm"))

    if not webm_files:
        logger.warning(f"No .webm files found in: {input_dir}")
        return

    logger.info(f"Found {len(webm_files)} .webm file(s). Starting conversion...")

    success_count = 0
    fail_count    = 0

    for webm_path in webm_files:
        # Preserve sub-directory structure relative to input_dir
        relative    = webm_path.relative_to(input_dir)
        mp3_path    = output_dir / relative.with_suffix(".mp3")

        ok = convert_webm_to_mp3(webm_path, mp3_path)
        if ok:
            success_count += 1
        else:
            fail_count += 1

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("─" * 50)
    logger.info(f"Total files   : {len(webm_files)}")
    logger.info(f"Converted     : {success_count}")
    logger.info(f"Failed        : {fail_count}")
    logger.info(f"Output folder : {output_dir.resolve()}")


if __name__ == "__main__":
    main()