# Python code to analyze JSON3 subtitle file and produce word-level timings, frame counts, and checks.
# It will read a JSON3 file (default path is the file you uploaded), compute per-word start/end times,
# durations (ms and s), frame counts assuming 30 fps, and flag words where frames > character_count.
# Output CSV is saved to word_timing_analysis.csv
#
# FIXES APPLIED:
# 1. Removed dead variable `per_token_ms = 0` in zero-duration segment block.
# 2. Moved 50ms padding to BEFORE overlap resolution so padding doesn't re-introduce overlaps.
# 3. max_audio_ms is now recomputed AFTER padding so the last word can also be padded.
# 4. Renamed inner loop variable `j` to `wi` to avoid shadowing the outer `j`.
# 5. Removed unused `import math`.
# 6. Added per-word warning flag `grapheme_fallback` in CSV when grapheme module is unavailable.
# 7. Standardised frames fallback to explicit `if` check everywhere for consistency.
# 8. Added log warning when events list is empty.

import json
import csv
import os
from typing import List, Dict

INPUT_JSON_PATH = "Raw Dataset/transcripts/1_-_Dileep_Baiju_Paulose.ml.json3"
OUTPUT_CSV_PATH = "src/dataset_evaluation/word_timing_analysis.csv"
FPS = 30  # frames per second assumption
PADDING_MS = 50  # padding added to start and end of each word

# Try to use the `regex` module for accurate grapheme cluster counts (handles complex scripts like Malayalam)
try:
    import regex as re
    def grapheme_count(s: str) -> int:
        # \X matches an extended grapheme cluster
        return len(re.findall(r"\X", s))
    grapheme_supported = True
except Exception:
    # FIX #5: warn clearly once at startup that fallback is active
    print(
        "WARNING: `regex` module not available. Falling back to len() for character counts. "
        "This may produce incorrect counts for complex scripts like Malayalam. "
        "Install with: pip install regex"
    )
    def grapheme_count(s: str) -> int:
        return len(s)
    grapheme_supported = False


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def split_words_preserve(text: str) -> List[str]:
    """
    Split text into words using whitespace. Remove empty tokens.
    For Malayalam it's acceptable as a simple approximation.
    """
    tokens = [t for t in text.replace("\u200d", "").strip().split() if t.strip()]
    return tokens


def frames_from_duration(duration_ms: int, fps: int) -> int:
    """
    FIX #7: Single consistent helper for computing frame count from duration.
    Always returns at least 1 frame for any non-zero duration.
    """
    if duration_ms <= 0:
        return 0
    frames = int(round((duration_ms / 1000.0) * fps))
    return frames if frames > 0 else 1


def compute_word_entries(events: List[Dict], fps: int = FPS) -> List[Dict]:
    # FIX #8: warn if events list is empty
    if not events:
        print("WARNING: events list is empty — no words to process.")
        return []

    words_out = []

    for ei, ev in enumerate(events):
        ev_start = int(ev.get("tStartMs", 0))
        ev_dur = int(ev.get("dDurationMs", 0))
        ev_end = ev_start + ev_dur

        segs = ev.get("segs", [])
        seg_list = []
        for seg in segs:
            raw_text = seg.get("utf8", "")
            if raw_text is None:
                continue
            raw_text = raw_text.replace("\n", " ").strip()
            if raw_text == "":
                continue
            offset = int(seg.get("tOffsetMs", 0)) if seg.get("tOffsetMs") is not None else 0
            abs_start = ev_start + offset
            words = split_words_preserve(raw_text)
            if not words:
                continue
            seg_list.append({
                "abs_start": abs_start,
                "words": words,
                "raw_text": raw_text,
            })

        if not seg_list:
            continue

        seg_list.sort(key=lambda x: x["abs_start"])

        for i, seg in enumerate(seg_list):
            seg_start = seg["abs_start"]
            seg_end = seg_list[i + 1]["abs_start"] if i + 1 < len(seg_list) else ev_end
            seg_duration = max(0, seg_end - seg_start)

            n_words = len(seg["words"])

            if n_words == 1:
                token = seg["words"][0]
                duration_ms = max(0, seg_end - seg_start)
                char_count = grapheme_count(token.strip())
                words_out.append({
                    "event_index": ei,
                    "word": token,
                    "start_ms": int(seg_start),
                    "end_ms": int(seg_end),
                    "duration_ms": int(duration_ms),
                    "duration_s": duration_ms / 1000.0,
                    "frames": frames_from_duration(duration_ms, fps),
                    "char_count": char_count,
                    "grapheme_fallback": not grapheme_supported,
                    "seg_raw_text": seg["raw_text"],
                })
            else:
                if seg_duration <= 0:
                    # FIX #4: removed dead variable `per_token_ms = 0`
                    # Zero-duration: all words share the same zero-length interval
                    starts = [seg_start] * n_words
                    ends = [seg_start] * n_words
                else:
                    per_token_ms_float = seg_duration / n_words
                    starts = [seg_start + int(round(wi * per_token_ms_float)) for wi in range(n_words)]
                    ends = [seg_start + int(round((wi + 1) * per_token_ms_float)) for wi in range(n_words)]
                    ends[-1] = seg_end  # clamp last token end to exact seg_end

                # FIX #1 (renamed inner loop variable from `j` to `wi` to avoid shadowing outer `j`)
                for wi, token in enumerate(seg["words"]):
                    word_start = starts[wi]
                    word_end = ends[wi]
                    duration_ms = max(0, word_end - word_start)
                    char_count = grapheme_count(token.strip())
                    words_out.append({
                        "event_index": ei,
                        "word": token,
                        "start_ms": int(word_start),
                        "end_ms": int(word_end),
                        "duration_ms": int(duration_ms),
                        "duration_s": duration_ms / 1000.0,
                        "frames": frames_from_duration(duration_ms, fps),
                        "char_count": char_count,
                        "grapheme_fallback": not grapheme_supported,
                        "seg_raw_text": seg["raw_text"],
                    })

    # -------------------------------------------------------------------------
    # FIX #2 & #3: Apply padding BEFORE overlap resolution.
    # This way resolution operates on padded values and the final output is clean.
    # max_audio_ms is computed here (before padding) and extended by PADDING_MS
    # so the last word's end can also be padded without being unfairly clamped.
    # -------------------------------------------------------------------------
    max_audio_ms = (
        max(int(ev.get("tStartMs", 0)) + int(ev.get("dDurationMs", 0)) for ev in events)
        + PADDING_MS   # FIX #3: extend ceiling so last word end can be padded
    )

    for word in words_out:
        word["start_ms"] = max(0, word["start_ms"] - PADDING_MS)
        word["end_ms"] = min(max_audio_ms, word["end_ms"] + PADDING_MS)
        word["duration_ms"] = max(0, word["end_ms"] - word["start_ms"])
        word["duration_s"] = word["duration_ms"] / 1000.0
        word["frames"] = frames_from_duration(word["duration_ms"], fps)

    # -------------------------------------------------------------------------
    # Overlap resolution via midpoint — now runs AFTER padding (correct order).
    # -------------------------------------------------------------------------
    adjusted = []
    idx = 0
    while idx < len(words_out):
        ev_idx = words_out[idx]["event_index"]
        j = idx
        group = []
        while j < len(words_out) and words_out[j]["event_index"] == ev_idx:
            group.append(words_out[j])
            j += 1

        for k in range(len(group) - 1):
            a = group[k]
            b = group[k + 1]
            if a["end_ms"] > b["start_ms"]:
                mid = (a["end_ms"] + b["start_ms"]) // 2
                a["end_ms"] = mid
                b["start_ms"] = mid
                a["duration_ms"] = max(0, a["end_ms"] - a["start_ms"])
                b["duration_ms"] = max(0, b["end_ms"] - b["start_ms"])
                a["duration_s"] = a["duration_ms"] / 1000.0
                b["duration_s"] = b["duration_ms"] / 1000.0
                # FIX #7: use consistent helper
                a["frames"] = frames_from_duration(a["duration_ms"], fps)
                b["frames"] = frames_from_duration(b["duration_ms"], fps)

        adjusted.extend(group)
        idx = j

    return adjusted


def save_to_csv(entries: List[Dict], out_path: str):
    fieldnames = [
        "event_index", "word", "start_ms", "end_ms", "duration_ms", "duration_s",
        "frames", "char_count", "frames_gt_chars", "frames_minus_chars",
        "grapheme_fallback",   # FIX #6: expose fallback flag in CSV
        "seg_raw_text",
    ]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for e in entries:
            e_out = {
                "event_index": e["event_index"],
                "word": e["word"],
                "start_ms": e["start_ms"],
                "end_ms": e["end_ms"],
                "duration_ms": e["duration_ms"],
                "duration_s": f"{e['duration_s']:.3f}",
                "frames": e["frames"],
                "char_count": e["char_count"],
                "frames_gt_chars": int(e["frames"] > e["char_count"]),
                "frames_minus_chars": e["frames"] - e["char_count"],
                "grapheme_fallback": int(e.get("grapheme_fallback", False)),
                "seg_raw_text": e.get("seg_raw_text", ""),
            }
            writer.writerow(e_out)


def analyze_file(input_path: str, output_csv: str, fps: int = FPS):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    data = load_json(input_path)
    events = data.get("events", [])
    print(f"Loaded JSON file: {input_path} → events: {len(events)}")

    entries = compute_word_entries(events, fps=fps)
    print(f"Computed word-level entries: {len(entries)} words/tokens")

    if not entries:
        print("No entries to save.")
        return {
            "events": len(events),
            "words": 0,
            "flagged_count": 0,
            "output_csv": output_csv,
            "grapheme_supported": grapheme_supported,
        }

    flagged = [e for e in entries if e["frames"] > e["char_count"]]
    print(f"Words where frames > character_count: {len(flagged)} ({100 * len(flagged) / len(entries):.2f}%)")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    save_to_csv(entries, output_csv)
    print(f"Saved CSV to: {output_csv}")

    print("\nSample rows (first 10):")
    for r in entries[:10]:
        print(
            f"{r['word']!r:30s} | start {r['start_ms']:6d} ms | "
            f"dur {r['duration_ms']:5d} ms | frames {r['frames']:4d} | "
            f"chars {r['char_count']:3d} | f>c {r['frames'] > r['char_count']} | "
            f"diff {r['frames'] - r['char_count']:+d} | "
            f"fallback {r['grapheme_fallback']}"
        )

    return {
        "events": len(events),
        "words": len(entries),
        "flagged_count": len(flagged),
        "output_csv": output_csv,
        "grapheme_supported": grapheme_supported,
    }


# Run the analysis on default file
result = analyze_file(INPUT_JSON_PATH, OUTPUT_CSV_PATH, fps=FPS)
result