"""
Module: transcript_parser.py
Step 1 — Parse JSON3 YouTube-style subtitle transcripts.

Flattens all segments from all events into a chronological list of
(word_str, start_ms, end_ms) tuples, filtering for Malayalam-only words.
"""

import json
import re
import logging
from pathlib import Path
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)

# Malayalam Unicode range: U+0D00 – U+0D7F
_MALAYALAM_PATTERN = re.compile(r'^[\u0D00-\u0D7F]+$')


def is_malayalam_only(text: str) -> bool:
    """Check if every character in text falls within the Malayalam Unicode range."""
    return bool(_MALAYALAM_PATTERN.match(text))


def parse_transcript(json3_path: Path) -> Tuple[List[Tuple[str, int, int]], dict]:
    """
    Parse a JSON3 transcript file and return word timing tuples.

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
    # Each entry: (word_str_stripped, absolute_start_ms, event_index)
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

    # First pass: strip and filter, keeping track of indices for end-time computation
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
    # Build a list of ALL non-empty segment start times (including non-Malayalam)
    # for end-time computation. Word N ends when word N+1 begins.
    all_valid_starts = []
    for i, seg in enumerate(raw_segments):
        stripped = seg['text'].strip()
        if stripped and stripped != '\n':
            all_valid_starts.append((i, seg['start_ms'], seg['event_idx']))

    # Build a mapping from original index -> next segment's start time
    next_start_map = {}
    for pos in range(len(all_valid_starts) - 1):
        idx = all_valid_starts[pos][0]
        next_start_ms = all_valid_starts[pos + 1][1]
        next_start_map[idx] = next_start_ms

    # For the last segment, end time = tStartMs + dDurationMs of its event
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
            # Fallback: use event's tStartMs + dDurationMs
            event = events[event_idx]
            end_ms = event.get('tStartMs', 0) + event.get('dDurationMs', 0)

        # Sanity check: end must be after start
        if end_ms <= start_ms:
            logger.warning(f"Skipping word '{word_str}' — invalid timing: start={start_ms}, end={end_ms}")
            continue

        result.append((word_str, start_ms, end_ms))

    return result, stats
