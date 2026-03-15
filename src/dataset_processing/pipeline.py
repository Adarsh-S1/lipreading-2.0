"""
Module: pipeline.py
Main orchestrator — ties all preprocessing modules together.

Processes all video+transcript pairs in the raw dataset, with
resume support via the progress tracker.
"""

import logging
import time
from pathlib import Path
from typing import Optional

from transcript_parser import parse_transcript
from frame_extractor import VideoFrameExtractor
from face_lip_detector import FaceLipDetector
from tensor_saver import save_clip_tensors
from progress_tracker import ProgressTracker, DEFAULT_LOG_FILENAME

logger = logging.getLogger(__name__)


class PreprocessingPipeline:
    """
    End-to-end preprocessing pipeline for the Malayalam lip-reading dataset.

    Processes each video+transcript pair through:
    1. Transcript parsing (Malayalam word filtering)
    2. Frame extraction per word
    3. Face/lip detection + landmark extraction
    4. Frame validation
    5. Pixel normalization
    6. Tensor saving
    """

    def __init__(
        self,
        videos_dir: Path,
        transcripts_dir: Path,
        output_dir: Path,
        log_dir: Optional[Path] = None,
        top_words_file: Optional[Path] = None,
    ):
        """
        Args:
            videos_dir: Directory containing raw .webm video files.
            transcripts_dir: Directory containing .json transcript files.
            output_dir: Root output directory for preprocessed .pt files.
            log_dir: Directory for progress log. Defaults to output_dir.
            top_words_file: Path to a file containing allowed words, one per line. If None, all words are allowed.
        """
        self.videos_dir = Path(videos_dir)
        self.transcripts_dir = Path(transcripts_dir)
        self.output_dir = Path(output_dir)
        
        # Load top words if provided
        self.allowed_words = None
        if top_words_file:
            path = Path(top_words_file)
            if path.exists():
                with open(path, 'r', encoding='utf-8') as f:
                    self.allowed_words = {line.strip() for line in f if line.strip()}
                logger.info(f"Loaded {len(self.allowed_words)} allowed words from {path.name}.")
            else:
                logger.warning(f"Top words file not found at {path}, processing all words.")

        log_dir = Path(log_dir) if log_dir else self.output_dir
        self.progress = ProgressTracker(log_dir / DEFAULT_LOG_FILENAME)

        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def find_pairs(self):
        """
        Find matching video+transcript pairs.

        Video files: <name>.webm
        Transcript files: <name>.json

        Returns:
            List of (video_path, transcript_path) tuples.
        """
        # Build transcript lookup: stem (without .json) -> path
        transcript_map = {}
        for t_path in sorted(self.transcripts_dir.glob("*.json")):
            # Remove the .json suffix to get the base name
            stem = t_path.name
            if stem.endswith('.json'):
                stem = stem[:-len('.json')]
            transcript_map[stem] = t_path

        pairs = []
        for v_path in sorted(self.videos_dir.glob("*.webm")):
            stem = v_path.stem  # removes .webm
            if stem in transcript_map:
                pairs.append((v_path, transcript_map[stem]))
            else:
                logger.warning(f"No transcript found for video: {v_path.name}")

        logger.info(f"Found {len(pairs)} video+transcript pairs.")
        return pairs

    def process_single_video(
        self,
        video_path: Path,
        transcript_path: Path,
        detector: FaceLipDetector,
    ) -> dict:
        """
        Process a single video+transcript pair through the full pipeline.

        Args:
            video_path: Path to the video file.
            transcript_path: Path to the JSON transcript.
            detector: Shared FaceLipDetector instance.

        Returns:
            Stats dict with processing counts.
        """
        video_name = video_path.name
        logger.info(f"{'='*60}")
        logger.info(f"Processing: {video_name}")
        logger.info(f"{'='*60}")

        stats = {
            "video": video_name,
            "total_words_parsed": 0,
            "skipped_non_malayalam": 0,
            "skipped_not_in_top_50": 0,
            "skipped_no_face": 0,
            "skipped_frame_lt_char": 0,
            "skipped_no_frames": 0,
            "words_saved": 0,
            "unique_words": set(),
        }

        # Step 1: Parse transcript
        try:
            word_timings, parse_stats = parse_transcript(transcript_path, self.allowed_words)
        except Exception as e:
            logger.error(f"Failed to parse transcript {transcript_path.name}: {e}")
            stats["error"] = str(e)
            return stats

        stats["total_words_parsed"] = parse_stats["total_words"]
        stats["skipped_non_malayalam"] = parse_stats["skipped_non_malayalam"]
        stats["skipped_not_in_top_50"] = parse_stats.get("skipped_not_in_top_50", 0)

        if not word_timings:
            logger.warning(f"No valid words found in transcript: {transcript_path.name}")
            return stats

        # Step 2: Open video and extract frames
        try:
            extractor = VideoFrameExtractor(video_path)
        except (IOError, ValueError) as e:
            logger.error(f"Failed to open video {video_name}: {e}")
            stats["error"] = str(e)
            return stats

        try:
            for word_idx, (word_str, start_ms, end_ms) in enumerate(word_timings):
                # Extract frames for this word
                frames = extractor.extract_frames(start_ms, end_ms)
                if frames is None or len(frames) == 0:
                    stats["skipped_no_frames"] += 1
                    logger.debug(f"No frames for word '{word_str}' "
                                 f"({start_ms}-{end_ms}ms)")
                    continue

                # Steps 3-5: Face/lip detection, validation, normalization
                result = detector.process_word_clip(frames, word_str)

                if result is None:
                    # Determine skip reason
                    frame_count = len(frames)
                    char_count = len(word_str)

                    if frame_count <= char_count:
                        stats["skipped_frame_lt_char"] += 1
                        logger.debug(f"Skipped '{word_str}': frames({frame_count}) "
                                     f"<= chars({char_count})")
                    else:
                        stats["skipped_no_face"] += 1
                        logger.debug(f"Skipped '{word_str}': no face detected")
                    continue

                lip_crops, landmarks = result

                # Step 6: Save tensors
                try:
                    save_clip_tensors(
                        self.output_dir, word_str, lip_crops, landmarks
                    )
                    stats["words_saved"] += 1
                    stats["unique_words"].add(word_str)
                except Exception as e:
                    logger.error(f"Failed to save tensors for '{word_str}': {e}")
                    continue

                # Progress log every 50 words
                if (word_idx + 1) % 50 == 0:
                    logger.info(f"  [{video_name}] Processed {word_idx + 1}/"
                                f"{len(word_timings)} words, "
                                f"saved {stats['words_saved']} so far...")

        finally:
            extractor.close()

        # Convert set to count for JSON serialization
        stats["unique_words_count"] = len(stats["unique_words"])
        stats["unique_words"] = list(stats["unique_words"])

        return stats

    def run(self):
        """
        Run the full preprocessing pipeline on all video+transcript pairs.

        Skips videos that have already been processed (resume support).
        """
        start_time = time.time()

        pairs = self.find_pairs()
        if not pairs:
            logger.error("No video+transcript pairs found. Exiting.")
            return

        completed = self.progress.get_completed_videos()
        remaining = [(v, t) for v, t in pairs if v.name not in completed]

        logger.info(f"Total pairs: {len(pairs)}, "
                    f"Already completed: {len(completed)}, "
                    f"Remaining: {len(remaining)}")

        if not remaining:
            logger.info("All videos have been processed. Nothing to do.")
            self._print_final_summary({})
            return

        # Aggregate stats across all videos
        aggregate = {
            "total_words_parsed": 0,
            "skipped_non_malayalam": 0,
            "skipped_not_in_top_50": 0,
            "skipped_no_face": 0,
            "skipped_frame_lt_char": 0,
            "skipped_no_frames": 0,
            "words_saved": 0,
            "unique_words": set(),
            "videos_processed": 0,
            "videos_failed": 0,
        }

        # Initialize FaceMesh once for the entire run
        with FaceLipDetector() as detector:
            for pair_idx, (video_path, transcript_path) in enumerate(remaining):
                logger.info(f"\n[{pair_idx + 1}/{len(remaining)}] "
                            f"Starting: {video_path.name}")

                try:
                    stats = self.process_single_video(
                        video_path, transcript_path, detector
                    )

                    # Accumulate stats
                    aggregate["total_words_parsed"] += stats.get("total_words_parsed", 0)
                    aggregate["skipped_non_malayalam"] += stats.get("skipped_non_malayalam", 0)
                    aggregate["skipped_not_in_top_50"] += stats.get("skipped_not_in_top_50", 0)
                    aggregate["skipped_no_face"] += stats.get("skipped_no_face", 0)
                    aggregate["skipped_frame_lt_char"] += stats.get("skipped_frame_lt_char", 0)
                    aggregate["skipped_no_frames"] += stats.get("skipped_no_frames", 0)
                    aggregate["words_saved"] += stats.get("words_saved", 0)
                    aggregate["unique_words"].update(stats.get("unique_words", []))
                    aggregate["videos_processed"] += 1

                    # Mark as completed in progress log
                    # Convert unique_words list for saving
                    save_stats = {k: v for k, v in stats.items() if k != "unique_words"}
                    self.progress.mark_completed(video_path.name, save_stats)

                    logger.info(f"Completed: {video_path.name} — "
                                f"Saved {stats.get('words_saved', 0)} words")

                except Exception as e:
                    logger.error(f"FATAL error processing {video_path.name}: {e}",
                                 exc_info=True)
                    aggregate["videos_failed"] += 1
                    continue

        elapsed = time.time() - start_time
        aggregate["elapsed_seconds"] = elapsed
        self._print_final_summary(aggregate)

    def _print_final_summary(self, aggregate: dict):
        """Print a formatted summary of the entire run."""
        progress_summary = self.progress.get_summary()

        # Count unique word folders in output
        unique_folders = sum(1 for p in self.output_dir.iterdir()
                            if p.is_dir()) if self.output_dir.exists() else 0

        summary = f"""
{'='*60}
PREPROCESSING SUMMARY
{'='*60}
Videos completed (this run)    : {aggregate.get('videos_processed', 0)}
Videos failed (this run)       : {aggregate.get('videos_failed', 0)}
Videos completed (total)       : {progress_summary['videos_completed']}
{'─'*60}
Total words parsed (this run)  : {aggregate.get('total_words_parsed', 0)}
Words skipped (non-Malayalam)  : {aggregate.get('skipped_non_malayalam', 0)}
Words skipped (not in top 50)  : {aggregate.get('skipped_not_in_top_50', 0)}
Words skipped (no face)        : {aggregate.get('skipped_no_face', 0)}
Words skipped (frame < char)   : {aggregate.get('skipped_frame_lt_char', 0)}
Words skipped (no frames)      : {aggregate.get('skipped_no_frames', 0)}
Words successfully saved       : {aggregate.get('words_saved', 0)}
{'─'*60}
Unique word folders (total)    : {unique_folders}
Total words saved (all runs)   : {progress_summary['total_words_saved']}
{'─'*60}
Elapsed time                   : {aggregate.get('elapsed_seconds', 0):.1f}s
{'='*60}
"""
        print(summary)
        logger.info(summary)
