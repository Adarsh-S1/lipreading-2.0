"""
Module: pipeline.py
Main orchestrator — ties all preprocessing modules together.

Processes all video+transcript pairs in the raw dataset, with
resume support via the progress tracker.

Supports hybrid WhisperX + YouTube transcript merging,
top-50 word filtering, and asymmetric timing padding.
"""

import logging
import time
from pathlib import Path
from typing import Optional, List, Tuple
from collections import Counter

from transcript_parser import (
    parse_transcript,
    parse_whisperx_transcript,
    hybrid_merge,
)
from frame_extractor import VideoFrameExtractor
from face_lip_detector import FaceLipDetector
from tensor_saver import save_clip_tensors
from progress_tracker import ProgressTracker, DEFAULT_LOG_FILENAME

logger = logging.getLogger(__name__)

# Asymmetric timing padding (Change 5)
PADDING_START_MS = 100   # subtracted from word start time
PADDING_END_MS = 50      # added to word end time


class PreprocessingPipeline:
    """
    End-to-end preprocessing pipeline for the Malayalam lip-reading dataset.

    Processes each video+transcript pair through:
    1. Transcript parsing (YouTube JSON3 + optional WhisperX)
    2. Hybrid merge with WhisperX priority
    3. Top-50 word frequency filter
    4. Asymmetric timing padding
    5. Frame extraction per word
    6. Face/lip detection + landmark extraction
    7. Frame validation + pixel normalization
    8. Tensor saving
    """

    def __init__(
        self,
        videos_dir: Path,
        transcripts_dir: Path,
        output_dir: Path,
        whisperx_dir: Optional[Path] = None,
        log_dir: Optional[Path] = None,
    ):
        """
        Args:
            videos_dir: Directory containing raw .webm video files.
            transcripts_dir: Directory containing .json3 transcript files.
            output_dir: Root output directory for preprocessed .pt files.
            whisperx_dir: Optional directory containing WhisperX .json files.
            log_dir: Directory for progress log. Defaults to output_dir.
        """
        self.videos_dir = Path(videos_dir)
        self.transcripts_dir = Path(transcripts_dir)
        self.output_dir = Path(output_dir)
        self.whisperx_dir = Path(whisperx_dir) if whisperx_dir else None

        log_dir = Path(log_dir) if log_dir else self.output_dir
        self.progress = ProgressTracker(log_dir / DEFAULT_LOG_FILENAME)

        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def find_pairs(self):
        """
        Find matching video + transcript + optional whisperx triplets.

        Returns:
            List of (video_path, transcript_path, whisperx_path_or_None) tuples.
        """
        # Build YouTube transcript lookup: stem -> path
        transcript_map = {}
        for t_path in sorted(self.transcripts_dir.glob("*.json3")):
            stem = t_path.name
            if stem.endswith('.ml.json3'):
                stem = stem[:-len('.ml.json3')]
            elif stem.endswith('.json3'):
                stem = stem[:-len('.json3')]
            transcript_map[stem] = t_path

        # Build WhisperX transcript lookup: stem -> path
        whisperx_map = {}
        if self.whisperx_dir and self.whisperx_dir.is_dir():
            for w_path in sorted(self.whisperx_dir.glob("*.json")):
                stem = w_path.stem  # removes .json
                whisperx_map[stem] = w_path

        pairs = []
        for v_path in sorted(self.videos_dir.glob("*.webm")):
            stem = v_path.stem  # removes .webm
            if stem in transcript_map:
                wx_path = whisperx_map.get(stem)
                pairs.append((v_path, transcript_map[stem], wx_path))
            else:
                logger.warning(f"No transcript found for video: {v_path.name}")

        wx_count = sum(1 for _, _, wx in pairs if wx is not None)
        logger.info(f"Found {len(pairs)} video+transcript pairs "
                    f"({wx_count} with WhisperX).")
        return pairs

    def process_single_video(
        self,
        video_path: Path,
        transcript_path: Path,
        whisperx_path: Optional[Path],
        detector: FaceLipDetector,
    ) -> dict:
        """
        Process a single video+transcript pair through the full pipeline.

        Args:
            video_path: Path to the video file.
            transcript_path: Path to the YouTube JSON3 transcript.
            whisperx_path: Optional path to WhisperX JSON transcript.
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
            # YouTube stats
            "total_words_parsed": 0,
            "skipped_non_malayalam": 0,
            # WhisperX stats
            "whisperx_total": 0,
            "whisperx_passed": 0,
            "whisperx_discarded_low_score": 0,
            "whisperx_discarded_long_duration": 0,
            "whisperx_discarded_garbled_or_short": 0,
            "whisperx_discarded_non_malayalam": 0,
            # Merge stats
            "youtube_fallback_count": 0,
            "words_after_merge": 0,
            "words_filtered_out_top50": 0,
            "words_after_top50": 0,
            # Processing stats
            "skipped_no_face": 0,
            "skipped_frame_lt_char": 0,
            "skipped_no_frames": 0,
            "words_saved": 0,
            "unique_words": set(),
        }

        # ── Step 1a: Parse YouTube JSON3 transcript ──
        try:
            youtube_words, yt_parse_stats = parse_transcript(transcript_path)
        except Exception as e:
            logger.error(f"Failed to parse YouTube transcript "
                         f"{transcript_path.name}: {e}")
            stats["error"] = str(e)
            return stats

        stats["total_words_parsed"] = yt_parse_stats["total_words"]
        stats["skipped_non_malayalam"] = yt_parse_stats["skipped_non_malayalam"]

        # ── Step 1b: Parse WhisperX transcript (if available) ──
        whisperx_words = []
        if whisperx_path and whisperx_path.exists():
            try:
                whisperx_words, wx_stats = parse_whisperx_transcript(whisperx_path)
                stats["whisperx_total"] = wx_stats["total_words"]
                stats["whisperx_passed"] = wx_stats["passed"]
                stats["whisperx_discarded_low_score"] = wx_stats["discarded_low_score"]
                stats["whisperx_discarded_long_duration"] = wx_stats["discarded_long_duration"]
                stats["whisperx_discarded_garbled_or_short"] = wx_stats["discarded_garbled_or_short"]
                stats["whisperx_discarded_non_malayalam"] = wx_stats["discarded_non_malayalam"]
            except Exception as e:
                logger.error(f"Failed to parse WhisperX transcript "
                             f"{whisperx_path.name}: {e}")
                # Fall through — use YouTube only

        # ── Step 2: Hybrid merge (Change 3) ──
        if whisperx_words:
            merged_words, fallback_count = hybrid_merge(
                whisperx_words, youtube_words
            )
            stats["youtube_fallback_count"] = fallback_count
        else:
            # No WhisperX — use YouTube alone
            merged_words = youtube_words
            stats["youtube_fallback_count"] = 0

        stats["words_after_merge"] = len(merged_words)

        if not merged_words:
            logger.warning(f"No valid words after merge for: {video_name}")
            return stats

        # ── Step 3: Top-50 word filter (Change 4) ──
        word_counts = Counter(w for w, _, _ in merged_words)
        top_50_words = {word for word, _ in word_counts.most_common(50)}

        # Log top-50 words
        logger.info("Top 50 words selected for processing:")
        for rank, (word, count) in enumerate(word_counts.most_common(50), 1):
            logger.info(f"  {rank:2d}. {word:30s} — {count} occurrences")

        filtered_words = [
            (w, s, e) for w, s, e in merged_words if w in top_50_words
        ]

        stats["words_filtered_out_top50"] = len(merged_words) - len(filtered_words)
        stats["words_after_top50"] = len(filtered_words)

        if not filtered_words:
            logger.warning(f"No words remained after top-50 filter: {video_name}")
            return stats

        # ── Step 4: Open video and get metadata for padding ──
        try:
            extractor = VideoFrameExtractor(video_path)
        except (IOError, ValueError) as e:
            logger.error(f"Failed to open video {video_name}: {e}")
            stats["error"] = str(e)
            return stats

        # Compute video duration for clamping padded end times
        video_duration_ms = (extractor.total_frames / extractor.fps) * 1000.0 \
            if extractor.fps > 0 and extractor.total_frames > 0 else float('inf')

        try:
            for word_idx, (word_str, start_ms, end_ms) in enumerate(filtered_words):
                # ── Step 5: Asymmetric padding (Change 5) ──
                padded_start = max(0, start_ms - PADDING_START_MS)
                padded_end = min(video_duration_ms, end_ms + PADDING_END_MS)

                # Extract frames for this word
                frames = extractor.extract_frames(
                    int(padded_start), int(padded_end)
                )
                if frames is None or len(frames) == 0:
                    stats["skipped_no_frames"] += 1
                    logger.debug(f"No frames for word '{word_str}' "
                                 f"({padded_start}-{padded_end}ms)")
                    continue

                # Steps 6-7: Face/lip detection, validation, normalization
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

                # Step 8: Save tensors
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
                                f"{len(filtered_words)} words, "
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
        remaining = [(v, t, w) for v, t, w in pairs if v.name not in completed]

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
            "whisperx_passed": 0,
            "whisperx_discarded": 0,
            "whisperx_discarded_low_score": 0,
            "whisperx_discarded_long_duration": 0,
            "whisperx_discarded_garbled_or_short": 0,
            "youtube_fallback_count": 0,
            "words_after_merge": 0,
            "words_filtered_out_top50": 0,
            "words_after_top50": 0,
            "skipped_no_face": 0,
            "skipped_frame_lt_char": 0,
            "skipped_no_frames": 0,
            "words_saved": 0,
            "unique_words": set(),
            "videos_processed": 0,
            "videos_failed": 0,
        }

        # Initialize FaceLandmarker once for the entire run
        with FaceLipDetector() as detector:
            for pair_idx, (video_path, transcript_path, whisperx_path) in enumerate(remaining):
                logger.info(f"\n[{pair_idx + 1}/{len(remaining)}] "
                            f"Starting: {video_path.name}")

                try:
                    stats = self.process_single_video(
                        video_path, transcript_path, whisperx_path, detector
                    )

                    # Accumulate stats
                    aggregate["total_words_parsed"] += stats.get("total_words_parsed", 0)
                    aggregate["skipped_non_malayalam"] += stats.get("skipped_non_malayalam", 0)
                    aggregate["whisperx_passed"] += stats.get("whisperx_passed", 0)
                    aggregate["whisperx_discarded"] += (
                        stats.get("whisperx_discarded_low_score", 0) +
                        stats.get("whisperx_discarded_long_duration", 0) +
                        stats.get("whisperx_discarded_garbled_or_short", 0) +
                        stats.get("whisperx_discarded_non_malayalam", 0)
                    )
                    aggregate["whisperx_discarded_low_score"] += stats.get("whisperx_discarded_low_score", 0)
                    aggregate["whisperx_discarded_long_duration"] += stats.get("whisperx_discarded_long_duration", 0)
                    aggregate["whisperx_discarded_garbled_or_short"] += stats.get("whisperx_discarded_garbled_or_short", 0)
                    aggregate["youtube_fallback_count"] += stats.get("youtube_fallback_count", 0)
                    aggregate["words_after_merge"] += stats.get("words_after_merge", 0)
                    aggregate["words_filtered_out_top50"] += stats.get("words_filtered_out_top50", 0)
                    aggregate["words_after_top50"] += stats.get("words_after_top50", 0)
                    aggregate["skipped_no_face"] += stats.get("skipped_no_face", 0)
                    aggregate["skipped_frame_lt_char"] += stats.get("skipped_frame_lt_char", 0)
                    aggregate["skipped_no_frames"] += stats.get("skipped_no_frames", 0)
                    aggregate["words_saved"] += stats.get("words_saved", 0)
                    aggregate["unique_words"].update(stats.get("unique_words", []))
                    aggregate["videos_processed"] += 1

                    # Mark as completed in progress log
                    save_stats = {k: v for k, v in stats.items()
                                  if k != "unique_words"}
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
        """Print the updated summary (Change 7)."""
        progress_summary = self.progress.get_summary()

        # Count unique word folders in output
        unique_folders = sum(1 for p in self.output_dir.iterdir()
                            if p.is_dir()) if self.output_dir.exists() else 0

        summary = f"""
{'='*60}
PREPROCESSING SUMMARY
{'='*60}
Total words parsed from transcript : {aggregate.get('total_words_parsed', 0)}
Words skipped (non-Malayalam)      : {aggregate.get('skipped_non_malayalam', 0)}
── WhisperX words (passed filter)  : {aggregate.get('whisperx_passed', 0)}
── WhisperX words (discarded)      : {aggregate.get('whisperx_discarded', 0)}
   ├─ score < 0.70                 : {aggregate.get('whisperx_discarded_low_score', 0)}
   ├─ duration > 5000ms            : {aggregate.get('whisperx_discarded_long_duration', 0)}
   ├─ garbled / single-char        : {aggregate.get('whisperx_discarded_garbled_or_short', 0)}
── YouTube fallback words used     : {aggregate.get('youtube_fallback_count', 0)}
Words after hybrid merge           : {aggregate.get('words_after_merge', 0)}
Words filtered out (not in top 50) : {aggregate.get('words_filtered_out_top50', 0)}
Words processed (top 50 only)      : {aggregate.get('words_after_top50', 0)}
Words skipped (no face detected)   : {aggregate.get('skipped_no_face', 0)}
Words skipped (frame < char count) : {aggregate.get('skipped_frame_lt_char', 0)}
Words successfully saved           : {aggregate.get('words_saved', 0)}
Unique word folders created/used   : {unique_folders}
{'─'*60}
Videos completed (this run)        : {aggregate.get('videos_processed', 0)}
Videos failed (this run)           : {aggregate.get('videos_failed', 0)}
Videos completed (total)           : {progress_summary['videos_completed']}
Elapsed time                       : {aggregate.get('elapsed_seconds', 0):.1f}s
{'='*60}
"""
        print(summary)
        logger.info(summary)
