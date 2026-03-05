"""
Module: frame_extractor.py
Step 2 — Extract video frames for each word segment.

Uses ffmpeg subprocess for decoding (handles AV1/WebM that OpenCV can't decode).
Falls back to sequential reading for efficiency when processing many clips.
"""

import cv2
import subprocess
import logging
import numpy as np
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


class VideoFrameExtractor:
    """
    Extracts frames from a video file for given time intervals.

    Uses ffmpeg for frame extraction to handle AV1-encoded WebM files
    that OpenCV's VideoCapture cannot decode.
    """

    def __init__(self, video_path: Path):
        """
        Args:
            video_path: Path to the video file.

        Raises:
            IOError: If the video cannot be probed.
        """
        self.video_path = video_path

        # Probe the video to get FPS, width, height, total frames
        self.fps, self.width, self.height, self.total_frames = self._probe_video()

        if self.fps <= 0:
            raise ValueError(f"Invalid FPS ({self.fps}) for video: {video_path}")

        logger.info(f"Opened video: {video_path.name}, FPS={self.fps:.2f}, "
                     f"{self.width}x{self.height}, Total frames={self.total_frames}")

    def _probe_video(self):
        """Probe video metadata using ffprobe."""
        cmd = [
            'ffprobe', '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=r_frame_rate,width,height,nb_frames',
            '-of', 'csv=p=0',
            str(self.video_path),
        ]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30
            )
            parts = result.stdout.strip().split(',')
            # Parse FPS (comes as fraction like "30/1")
            fps_parts = parts[2].split('/')
            fps = float(fps_parts[0]) / float(fps_parts[1]) if len(fps_parts) == 2 else float(fps_parts[0])
            width = int(parts[0])
            height = int(parts[1])
            # nb_frames can be 'N/A' for some containers
            try:
                total_frames = int(parts[3]) if len(parts) > 3 and parts[3] != 'N/A' else 0
            except (ValueError, IndexError):
                total_frames = 0
            return fps, width, height, total_frames
        except Exception as e:
            raise IOError(f"ffprobe failed for {self.video_path}: {e}")

    def ms_to_frame(self, ms: int) -> int:
        """Convert milliseconds to a frame index."""
        return int((ms / 1000.0) * self.fps)

    def extract_frames(self, start_ms: int, end_ms: int) -> Optional[List[np.ndarray]]:
        """
        Extract all frames between start_ms and end_ms using ffmpeg.

        Args:
            start_ms: Start time in milliseconds.
            end_ms: End time in milliseconds.

        Returns:
            List of BGR frames (numpy arrays), or None if no frames could be read.
        """
        duration_ms = end_ms - start_ms
        if duration_ms <= 0:
            return None

        start_sec = start_ms / 1000.0
        duration_sec = duration_ms / 1000.0

        # Use ffmpeg to extract raw frames as BGR24 pixel data
        cmd = [
            'ffmpeg',
            '-v', 'error',
            '-ss', f'{start_sec:.3f}',        # Seek before input (fast)
            '-i', str(self.video_path),
            '-t', f'{duration_sec:.3f}',       # Duration to extract
            '-vf', 'format=bgr24',             # Output BGR24 for OpenCV
            '-f', 'rawvideo',                  # Raw pixel output
            '-pix_fmt', 'bgr24',
            'pipe:1',                          # Write to stdout
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=60,
            )

            if result.returncode != 0:
                logger.debug(f"ffmpeg error: {result.stderr.decode('utf-8', errors='replace')[:200]}")
                return None

            raw_bytes = result.stdout
            if not raw_bytes:
                return None

            # Calculate frame size
            frame_size = self.width * self.height * 3  # BGR24
            num_frames = len(raw_bytes) // frame_size

            if num_frames == 0:
                return None

            frames = []
            for i in range(num_frames):
                frame_data = raw_bytes[i * frame_size : (i + 1) * frame_size]
                frame = np.frombuffer(frame_data, dtype=np.uint8).reshape(
                    (self.height, self.width, 3)
                )
                frames.append(frame.copy())  # Copy to own the memory

            return frames

        except subprocess.TimeoutExpired:
            logger.warning(f"ffmpeg timeout extracting frames at {start_ms}-{end_ms}ms")
            return None
        except Exception as e:
            logger.warning(f"Frame extraction failed at {start_ms}-{end_ms}ms: {e}")
            return None

    def close(self):
        """No-op (ffmpeg subprocesses are one-shot)."""
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
