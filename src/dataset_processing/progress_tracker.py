"""
Module: progress_tracker.py
Tracks which video files have been fully processed.

Uses a JSON log file to persist progress so the pipeline can resume
from where it left off if interrupted.
"""

import json
import logging
from pathlib import Path
from typing import Set, Dict, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

DEFAULT_LOG_FILENAME = "preprocessing_progress.json"


class ProgressTracker:
    """
    Tracks preprocessing progress using a JSON log file.

    The log file stores:
    - completed_videos: list of video filenames fully processed.
    - video_stats: per-video processing statistics.
    - last_updated: timestamp of last update.
    """

    def __init__(self, log_path: Path):
        """
        Args:
            log_path: Path to the progress JSON log file.
        """
        self.log_path = log_path
        self.data = self._load()

    def _load(self) -> dict:
        """Load existing progress data or create a new structure."""
        if self.log_path.exists():
            try:
                with open(self.log_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                logger.info(f"Loaded progress log: {len(data.get('completed_videos', []))} "
                            f"videos already completed.")
                return data
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning(f"Corrupted progress log, starting fresh: {e}")

        return {
            "completed_videos": [],
            "video_stats": {},
            "last_updated": None,
            "total_words_saved": 0,
        }

    def _save(self):
        """Persist progress data to disk."""
        self.data["last_updated"] = datetime.now().isoformat()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        with open(self.log_path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)

    def is_completed(self, video_filename: str) -> bool:
        """Check if a video has already been fully processed."""
        return video_filename in self.data["completed_videos"]

    def get_completed_videos(self) -> Set[str]:
        """Return set of completed video filenames."""
        return set(self.data["completed_videos"])

    def mark_completed(
        self,
        video_filename: str,
        stats: Optional[Dict] = None,
    ):
        """
        Mark a video as fully processed and save progress.

        Args:
            video_filename: Name of the video file.
            stats: Optional dict of processing statistics for this video.
        """
        if video_filename not in self.data["completed_videos"]:
            self.data["completed_videos"].append(video_filename)

        if stats:
            self.data["video_stats"][video_filename] = stats
            self.data["total_words_saved"] += stats.get("words_saved", 0)

        self._save()
        logger.info(f"Marked as completed: {video_filename} "
                    f"(total completed: {len(self.data['completed_videos'])})")

    def get_summary(self) -> dict:
        """Return overall progress summary."""
        return {
            "videos_completed": len(self.data["completed_videos"]),
            "total_words_saved": self.data.get("total_words_saved", 0),
            "last_updated": self.data.get("last_updated"),
        }
