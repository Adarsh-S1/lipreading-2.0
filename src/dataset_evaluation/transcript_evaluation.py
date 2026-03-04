# Python code to analyze JSON3 subtitle file and produce word-level timings, frame counts, and checks.
# It will read a JSON3 file (default path is the file you uploaded), compute per-word start/end times,
# durations (ms and s), frame counts assuming 30 fps, and flag words where frames > character_count.
# Output CSV is saved to /mnt/data/word_timing_analysis.csv
#
# The code supports:
# - tOffsetMs inside segs
# - segs that contain multiple whitespace-separated words (splits seg duration evenly across them)
# - tries to count grapheme clusters using the `regex` module (fallback to len() if not available)
# - prints summary statistics and sample rows
#
# If you want to run this on another file, change `INPUT_JSON_PATH` below.
import json
import csv
import math
import os
from typing import List, Dict

INPUT_JSON_PATH = "Raw Dataset/transcripts/Sreejith_Panickar_SIR_Malayala_Manorama.ml.json3"
OUTPUT_CSV_PATH = "word_timing_analysis.csv"
FPS = 30  # frames per second assumption

# Try to use the `regex` module for accurate grapheme cluster counts (handles complex scripts like Malayalam)
try:
    import regex as re
    def grapheme_count(s: str) -> int:
        # \X matches an extended grapheme cluster
        return len(re.findall(r"\X", s))
    grapheme_supported = True
except Exception:
    # fallback
    def grapheme_count(s: str) -> int:
        return len(s)
    grapheme_supported = False

def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def split_words_preserve(text: str) -> List[str]:
    """
    Split text into words using whitespace. Remove empty tokens.
    For Malayalam it's acceptable as a simple approximation. Caller may replace with a language-aware tokenizer.
    """
    # normalize common linebreaks and strip
    tokens = [t for t in text.replace("\u200d", "").strip().split() if t.strip()]
    return tokens

def compute_word_entries(events: List[Dict], fps: int = FPS) -> List[Dict]:
    words_out = []
    for ei, ev in enumerate(events):
        ev_start = int(ev.get("tStartMs", 0))
        ev_dur = int(ev.get("dDurationMs", 0))
        ev_end = ev_start + ev_dur

        # Build seg structures with absolute start and contained words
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
            # split into words (may produce multiple tokens)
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

        # Sort segs by abs_start
        seg_list.sort(key=lambda x: x["abs_start"])

        # Compute default end times for segs (next seg abs_start or ev_end)
        for i, seg in enumerate(seg_list):
            seg_start = seg["abs_start"]
            if i + 1 < len(seg_list):
                seg_end = seg_list[i + 1]["abs_start"]
            else:
                seg_end = ev_end
            seg_duration = max(0, seg_end - seg_start)

            # If seg contains multiple words, split seg_duration equally among them
            n_words = len(seg["words"])
            if n_words == 1:
                word_start = seg_start
                word_end = seg_end
                token = seg["words"][0]
                duration_ms = max(0, word_end - word_start)
                duration_s = duration_ms / 1000.0
                frames = int(round(duration_s * fps))
                if frames == 0 and duration_ms > 0:
                    frames = 1  # at least 1 frame if non-zero duration
                char_count = grapheme_count(token.strip())
                words_out.append({
                    "event_index": ei,
                    "word": token,
                    "start_ms": int(word_start),
                    "end_ms": int(word_end),
                    "duration_ms": int(duration_ms),
                    "duration_s": duration_s,
                    "frames": frames,
                    "char_count": char_count,
                    "seg_raw_text": seg["raw_text"],
                })
            else:
                # split duration equally across tokens
                # compute per-token duration in ms (integer), distribute remainder to last token
                if seg_duration <= 0:
                    # zero or negative duration (rare) - assign zero-length contiguous intervals
                    per_token_ms = 0
                    starts = [seg_start for _ in range(n_words)]
                    ends = [seg_start for _ in range(n_words)]
                else:
                    per_token_ms_float = seg_duration / n_words
                    # build start and end for each token using float arithmetic then round at the end
                    starts = [seg_start + int(round(i * per_token_ms_float)) for i in range(n_words)]
                    ends = [seg_start + int(round((i + 1) * per_token_ms_float)) for i in range(n_words)]
                    # ensure monotonicity and clamp last end to seg_end
                    ends[-1] = seg_end

                for j, token in enumerate(seg["words"]):
                    word_start = starts[j]
                    word_end = ends[j]
                    duration_ms = max(0, word_end - word_start)
                    duration_s = duration_ms / 1000.0
                    frames = int(round(duration_s * fps))
                    if frames == 0 and duration_ms > 0:
                        frames = 1
                    char_count = grapheme_count(token.strip())
                    words_out.append({
                        "event_index": ei,
                        "word": token,
                        "start_ms": int(word_start),
                        "end_ms": int(word_end),
                        "duration_ms": int(duration_ms),
                        "duration_s": duration_s,
                        "frames": frames,
                        "char_count": char_count,
                        "seg_raw_text": seg["raw_text"],
                    })

    # Optionally, resolve tiny overlaps by midpoint inside each event for neatness
    # We'll adjust only within the same event_index
    adjusted = []
    idx = 0
    while idx < len(words_out):
        # collect contiguous segment of same event_index
        ev_idx = words_out[idx]["event_index"]
        j = idx
        group = []
        while j < len(words_out) and words_out[j]["event_index"] == ev_idx:
            group.append(words_out[j])
            j += 1
        # resolve overlaps by midpoint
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
                a["frames"] = int(round(a["duration_s"] * fps)) or (1 if a["duration_ms"]>0 else 0)
                b["frames"] = int(round(b["duration_s"] * fps)) or (1 if b["duration_ms"]>0 else 0)
        adjusted.extend(group)
        idx = j

    return adjusted

def save_to_csv(entries: List[Dict], out_path: str):
    fieldnames = [
        "event_index", "word", "start_ms", "end_ms", "duration_ms", "duration_s",
        "frames", "char_count", "frames_gt_chars", "seg_raw_text"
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
    # Count flags where frames > char_count
    flagged = [e for e in entries if e["frames"] > e["char_count"]]
    print(f"Words where frames > character_count: {len(flagged)} ({100*len(flagged)/len(entries):.2f}%)")
    # Save CSV
    save_to_csv(entries, output_csv)
    print(f"Saved CSV to: {output_csv}")
    # Print few sample rows
    print("\nSample rows (first 10):")
    for r in entries[:10]:
        print(f"{r['word']!r} | start {r['start_ms']} ms | dur {r['duration_ms']} ms | frames {r['frames']} | chars {r['char_count']} | frames>chars {r['frames']>r['char_count']}")
    return {
        "events": len(events),
        "words": len(entries),
        "flagged_count": len(flagged),
        "output_csv": output_csv,
        "grapheme_supported": grapheme_supported
    }

# Run the analysis on default file
result = analyze_file(INPUT_JSON_PATH, OUTPUT_CSV_PATH, fps=FPS)
result
