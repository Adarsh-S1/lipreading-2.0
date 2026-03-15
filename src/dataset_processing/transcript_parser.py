"""
Module: transcript_parser.py
Step 1 — Parse YouTube JSON3 and WhisperX subtitle transcripts.

Provides two parsers:
- parse_transcript(): YouTube-style JSON3
- parse_whisperx_transcript(): WhisperX alignment JSON

Both return a list of (word_str, start_ms, end_ms) tuples
filtered for Malayalam-only words.
"""

import json
import re
import logging
from pathlib import Path
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)

# Malayalam Unicode range: U+0D00 – U+0D7F
_MALAYALAM_PATTERN = re.compile(r'^[\u0D00-\u0D7F]+$')

# WhisperX filtering thresholds
WHISPERX_MIN_SCORE = 0.70           # alignment confidence threshold
WHISPERX_MAX_DURATION_MS = 5000     # words longer than this are alignment failures


def is_malayalam_only(text: str) -> bool:
    """Check if every character in text falls within the Malayalam Unicode range."""
    return bool(_MALAYALAM_PATTERN.match(text))


# ===========================================================================
# YouTube JSON3 Parser
# ===========================================================================

def parse_transcript(json3_path: Path) -> Tuple[List[Tuple[str, int, int]], dict]:
    """
    Parse a YouTube JSON3 transcript file and return word timing tuples.

    Args:
        json3_path: Path to the .json3 transcript file.

    Returns:
        A tuple of:
        - List of (word_str, start_ms, end_ms) tuples for valid Malayalam words.
        - Stats dict with counts: total_words, skipped_non_malayalam.
    """
    with open(json3_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    events = data.get('events', [])

    # --- Flatten all segs into a chronological list with absolute start times ---
    raw_segments = []

    for event_idx, event in enumerate(events):
        segs = event.get('segs')
        if not segs:
            continue

        t_start_ms = event.get('tStartMs', 0)

        for seg in segs:
            utf8_text = seg.get('utf8', '')
            t_offset_ms = seg.get('tOffsetMs', 0)

            # Compute absolute start time
            word_start_ms = t_start_ms + t_offset_ms

            raw_segments.append({
                'text': utf8_text,
                'start_ms': word_start_ms,
                'event_idx': event_idx,
            })

    # --- Strip whitespace and filter ---
    stats = {
        'total_words': 0,
        'skipped_non_malayalam': 0,
    }

    filtered_entries = []  # (original_index, word_str, start_ms, event_idx)

    for i, seg in enumerate(raw_segments):
        stripped = seg['text'].strip()

        # Skip empty or newline-only segments
        if not stripped or stripped == '\n':
            continue

        stats['total_words'] += 1

        # Filter: only Malayalam characters
        if not is_malayalam_only(stripped):
            stats['skipped_non_malayalam'] += 1
            logger.info(f"Skipped non-Malayalam word: '{stripped}'")
            continue

        filtered_entries.append((i, stripped, seg['start_ms'], seg['event_idx']))

    # --- Compute end times ---
    all_valid_starts = []
    for i, seg in enumerate(raw_segments):
        stripped = seg['text'].strip()
        if stripped and stripped != '\n':
            all_valid_starts.append((i, seg['start_ms'], seg['event_idx']))

    next_start_map = {}
    for pos in range(len(all_valid_starts) - 1):
        idx = all_valid_starts[pos][0]
        next_start_ms = all_valid_starts[pos + 1][1]
        next_start_map[idx] = next_start_ms

    if all_valid_starts:
        last_idx = all_valid_starts[-1][0]
        last_event_idx = all_valid_starts[-1][2]
        last_event = events[last_event_idx]
        last_end = last_event.get('tStartMs', 0) + last_event.get('dDurationMs', 0)
        next_start_map[last_idx] = last_end

    # --- Build final result ---
    result = []
    for orig_idx, word_str, start_ms, event_idx in filtered_entries:
        end_ms = next_start_map.get(orig_idx)

        if end_ms is None:
            event = events[event_idx]
            end_ms = event.get('tStartMs', 0) + event.get('dDurationMs', 0)

        if end_ms <= start_ms:
            logger.warning(f"Skipping word '{word_str}' — invalid timing: "
                           f"start={start_ms}, end={end_ms}")
            continue

        result.append((word_str, start_ms, end_ms))

    return result, stats


# ===========================================================================
# WhisperX JSON Parser
# ===========================================================================

def parse_whisperx_transcript(whisperx_path: Path) -> Tuple[List[Tuple[str, int, int]], dict]:
    """
    Parse a WhisperX alignment JSON and return word timing tuples.

    WhisperX structure:
        { "segments": [{ "words": [{ "word": "...", "start": 0.714,
          "end": 1.116, "score": 0.799 }] }] }

    Times are in seconds (float) → converted to milliseconds.

    Filtering (Change 2):
        - score < 0.70
        - duration > 5000ms
        - Contains Unicode replacement character \\ufffd
        - len(word.strip()) <= 1
        - Non-Malayalam characters

    Args:
        whisperx_path: Path to the WhisperX .json file.

    Returns:
        A tuple of:
        - List of (word_str, start_ms, end_ms) for words passing all filters.
        - Stats dict with detailed discard counts.
    """
    with open(whisperx_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    segments = data.get('segments', [])

    stats = {
        'total_words': 0,
        'passed': 0,
        'discarded_low_score': 0,
        'discarded_long_duration': 0,
        'discarded_garbled_or_short': 0,  # replacement char OR single-char
        'discarded_non_malayalam': 0,
    }

    result = []

    for segment in segments:
        words = segment.get('words', [])
        for w in words:
            word_text = w.get('word', '')
            start_sec = w.get('start')
            end_sec = w.get('end')
            score = w.get('score', 0.0)

            # Skip words without timing
            if start_sec is None or end_sec is None:
                continue

            stats['total_words'] += 1

            # Convert to milliseconds
            start_ms = int(start_sec * 1000)
            end_ms = int(end_sec * 1000)
            duration_ms = end_ms - start_ms

            stripped = word_text.strip()

            # Filter 1: Score threshold
            if score < WHISPERX_MIN_SCORE:
                stats['discarded_low_score'] += 1
                logger.debug(f"WhisperX discard (low score {score:.3f}): '{stripped}'")
                continue

            # Filter 2: Max duration
            if duration_ms > WHISPERX_MAX_DURATION_MS:
                stats['discarded_long_duration'] += 1
                logger.debug(f"WhisperX discard (duration {duration_ms}ms): '{stripped}'")
                continue

            # Filter 3: Replacement character
            if '\ufffd' in stripped:
                stats['discarded_garbled_or_short'] += 1
                logger.debug(f"WhisperX discard (replacement char): '{stripped}'")
                continue

            # Filter 4: Single-character or empty
            if len(stripped) <= 1:
                stats['discarded_garbled_or_short'] += 1
                logger.debug(f"WhisperX discard (single-char): '{stripped}'")
                continue

            # Filter 5: Malayalam-only
            if not is_malayalam_only(stripped):
                stats['discarded_non_malayalam'] += 1
                logger.debug(f"WhisperX discard (non-Malayalam): '{stripped}'")
                continue

            # Sanity check: end after start
            if end_ms <= start_ms:
                logger.warning(f"WhisperX skip '{stripped}' — invalid timing: "
                               f"start={start_ms}, end={end_ms}")
                continue

            stats['passed'] += 1
            result.append((stripped, start_ms, end_ms))

    logger.info(f"WhisperX: {stats['total_words']} total, {stats['passed']} passed, "
                f"{stats['discarded_low_score']} low-score, "
                f"{stats['discarded_long_duration']} long-duration, "
                f"{stats['discarded_garbled_or_short']} garbled/short, "
                f"{stats['discarded_non_malayalam']} non-Malayalam")

    return result, stats


# ===========================================================================
# Hybrid Merge (Change 3)
# ===========================================================================

def hybrid_merge(
    whisperx_words: List[Tuple[str, int, int]],
    youtube_words: List[Tuple[str, int, int]],
    tolerance_ms: int = 500,
) -> Tuple[List[Tuple[str, int, int]], int]:
    """
    Merge WhisperX and YouTube word lists with WhisperX taking precedence.

    For each YouTube word, check if any WhisperX word covers the same time
    window (±tolerance_ms on start_ms AND same text). If no match, use the
    YouTube word as fallback.

    Args:
        whisperx_words: Primary word list from WhisperX.
        youtube_words: Secondary word list from YouTube JSON3.
        tolerance_ms: Time tolerance for matching (default: 500ms).

    Returns:
        Tuple of (merged_list sorted by start_ms, fallback_count).
    """
    merged = list(whisperx_words)  # Start with all WhisperX words
    fallback_count = 0

    # Build a set of (text, start_ms) from WhisperX for fast lookup
    whisperx_starts = [(w, s) for w, s, _ in whisperx_words]

    for yt_word, yt_start, yt_end in youtube_words:
        # Check if any WhisperX word covers this YouTube word
        matched = False
        for wx_word, wx_start in whisperx_starts:
            if (wx_word == yt_word and
                    abs(yt_start - wx_start) <= tolerance_ms):
                matched = True
                break

        if not matched:
            # No WhisperX match → use YouTube word as fallback
            merged.append((yt_word, yt_start, yt_end))
            fallback_count += 1
            logger.info(f"YouTube fallback: '{yt_word}' @ {yt_start}ms")

    # Sort by start time
    merged.sort(key=lambda x: x[1])

    return merged, fallback_count
