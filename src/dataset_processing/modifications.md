# Preprocessing Script Modification Prompt — Hybrid Transcript + Asymmetric Padding + Top 50 Words Filter

---

Modify the existing Malayalam lip-reading preprocessing script with the following changes. Do not alter anything else — face detection, landmark extraction, normalization, frame validation, saving, and logging all stay exactly as they are.

---

## CHANGE 1 — Add a New WhisperX Transcript Input

The script currently accepts one transcript source (`--transcript`, a YouTube JSON3 file). Add a second optional argument:

```
--whisperx  path/to/whisperx_transcript.json
```

The WhisperX JSON has this structure:
```json
{
  "file": "video.mp3",
  "language": "ml",
  "segments": [
    {
      "start": 0.031,
      "end": 7.729,
      "text": "...",
      "words": [
        { "word": "നമസ്കാരം", "start": 0.714, "end": 1.116, "score": 0.799 },
        ...
      ]
    }
  ]
}
```

Times in WhisperX are in **seconds (float)**. Convert to milliseconds by multiplying by 1000.

---

## CHANGE 2 — WhisperX Word Filtering

When loading the WhisperX JSON, apply these filters and discard any word that fails any one of them:

```python
WHISPERX_MIN_SCORE       = 0.70   # alignment confidence threshold
WHISPERX_MAX_DURATION_MS = 5000   # words longer than this are alignment failures
```

A word is **discarded** from WhisperX if ANY of the following are true:
- `score < WHISPERX_MIN_SCORE`
- `(end - start) * 1000 > WHISPERX_MAX_DURATION_MS`
- The word contains a Unicode replacement character `\ufffd`
- `len(word.strip()) <= 1` (single-character particles, likely misaligned)
- The word contains any character outside the Malayalam Unicode range `\u0D00–\u0D7F`

After filtering, produce the same tuple format as the YouTube parser:
```python
[(word_str, start_ms, end_ms), ...]   # times in milliseconds
```

---

## CHANGE 3 — Hybrid Word List with Fallback Logic

After parsing both sources, merge them into a single final word list using this logic:

```
1. Start with all WhisperX words that passed filtering → primary list.
2. For each word in the YouTube JSON3 list:
     - Check if any WhisperX word covers the same time window.
       "Covers" means: the YouTube word's start_ms falls within ±500ms
       of any WhisperX word's start_ms AND the two words share the same
       Malayalam text string.
     - If NO match is found → add the YouTube word to the list (fallback).
     - If a match IS found → skip it (WhisperX version already present).
3. Sort the final merged list by start_ms.
```

This means WhisperX words always take precedence, and YouTube words only fill gaps where WhisperX had alignment failures or chunk-boundary truncation.

---

## CHANGE 4 — Top 50 Most Occurring Words Filter

After the hybrid merge is complete and before any frame extraction begins, apply the following steps.

### Step 4a — Count word frequencies across the full merged list

```python
from collections import Counter

word_counts = Counter(word_str for word_str, _, _ in merged_word_list)
top_50_words = {word for word, _ in word_counts.most_common(50)}
```

Log the top 50 selected words and their counts at `INFO` level:

```
Top 50 words selected for processing:
  1. നമസ്കാരം      — 14 occurrences
  2. വാർത്ത        — 12 occurrences
  ...
```

### Step 4b — Filter the merged word list

```python
filtered_word_list = [
    (word_str, start_ms, end_ms)
    for word_str, start_ms, end_ms in merged_word_list
    if word_str in top_50_words
]
```

Use `filtered_word_list` as the input to all subsequent steps (asymmetric padding, frame extraction, face detection, saving, etc.).

---

## CHANGE 5 — Asymmetric Timing Padding

Define these constants at the top of the script:

```python
PADDING_START_MS = 100   # subtracted from word start time
PADDING_END_MS   =  50   # added to word end time
```

Apply the padding to each word in `filtered_word_list` **after** the top-50 filter and **before** converting to frame indices. Read total frame count from video metadata for clamping:

```python
total_frames      = cap.get(cv2.CAP_PROP_FRAME_COUNT)
video_duration_ms = (total_frames / fps) * 1000.0

start_ms = max(0.0,               start_ms - PADDING_START_MS)
end_ms   = min(video_duration_ms, end_ms   + PADDING_END_MS)
```

Apply this to every word regardless of source (both WhisperX and YouTube fallback words).

---

## CHANGE 6 — Updated Command-Line Interface

The script must now accept:

```
python preprocess.py \
  --video       path/to/video.mp4 \
  --transcript  path/to/youtube.json3 \
  --whisperx    path/to/whisperx.json \
  --output      path/to/output_root/
```

`--whisperx` is **optional**. If not provided, the script falls back to using the YouTube JSON3 alone (with top-50 filter and asymmetric padding still applied).

`--transcript` remains required.

---

## CHANGE 7 — Updated Logging & Summary

Replace the existing end-of-run summary with the following:

```
Total words parsed from transcript : <N>
Words skipped (non-Malayalam)      : <N>
── WhisperX words (passed filter)  : <N>
── WhisperX words (discarded)      : <N>
   ├─ score < 0.70                 : <N>
   ├─ duration > 5000ms            : <N>
   ├─ garbled / single-char        : <N>
── YouTube fallback words used     : <N>
Words after hybrid merge           : <N>
Words filtered out (not in top 50) : <N>
Words processed (top 50 only)      : <N>
Words skipped (no face detected)   : <N>
Words skipped (frame < char count) : <N>
Words successfully saved           : <N>
Unique word folders created/used   : <N>
```

Also log at `INFO` level whenever a YouTube fallback word is used, including its text and timestamp, so the user can audit the fallback rate.