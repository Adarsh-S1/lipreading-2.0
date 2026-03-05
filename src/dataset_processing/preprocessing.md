# Malayalam Lip-Reading Dataset Preprocessing — LLM Prompt

---

## SYSTEM PROMPT

You are an expert computer vision and signal processing engineer. Your task is to write a complete, production-ready Python preprocessing pipeline for a Malayalam lip-reading dataset. The pipeline takes raw video files and their corresponding JSON3 subtitle transcripts as input, and produces structured `.pt` (PyTorch tensor) files organized by word.

---

## USER PROMPT

Write a complete Python script that implements the following preprocessing pipeline for a Malayalam lip-reading dataset.

---

### INPUTS

1. **Video file** — any standard format (`.mp4`, `.avi`, etc.), any resolution.
2. **JSON3 transcript file** — YouTube-style subtitle JSON with the following structure:

```json
{
  "events": [
    {
      "tStartMs": 160,
      "dDurationMs": 4880,
      "wWinId": 1,
      "segs": [
        { "utf8": "എല്ലാവർക്കും", "acAsrConf": 0 },
        { "utf8": " നമസ്കാരം", "tOffsetMs": 559, "acAsrConf": 0 },
        { "utf8": " മലയാള",   "tOffsetMs": 1679, "acAsrConf": 0 }
      ]
    },
    ...
  ]
}
```

**Timing rules:**
- Each `event` has a base timestamp `tStartMs` (milliseconds from video start).
- Each `seg` (word) inside an event has an optional `tOffsetMs` — the word's start time is `tStartMs + tOffsetMs` (if `tOffsetMs` is absent, it defaults to `0`).
- The **end time of word N** = the **start time of word N+1** (the very next seg across all events, in chronological order).
- For the **last word** of the entire transcript, its end time = `tStartMs + dDurationMs` of the event it belongs to.
- Words that consist only of whitespace or newline characters (`\n`, ` `) must be **skipped entirely**.

---

### STEP 1 — Parse the Transcript

1. Load the JSON3 file.
2. Flatten all `segs` from all `events` into a single chronological list.
3. For each seg, compute its **absolute start time in milliseconds**:
   ```
   word_start_ms = event["tStartMs"] + seg.get("tOffsetMs", 0)
   ```
4. Strip leading/trailing whitespace from each word's `utf8` field.
5. Skip any seg where the stripped text is empty, is `"\n"`, or contains **any non-Malayalam Unicode character**.

   **Malayalam Unicode range:** `\u0D00–\u0D7F`

   A word passes the filter only if **every character** in the stripped text falls within this range.

6. Compute end times: word N ends when word N+1 begins. The last word ends at `event["tStartMs"] + event["dDurationMs"]` of its containing event.

7. Produce a list of tuples:
   ```python
   [(word_str, start_ms, end_ms), ...]
   ```

---

### STEP 2 — Extract Video Frames per Word

1. Open the video with OpenCV (`cv2.VideoCapture`).
2. **Dynamically read FPS** from the video metadata:
   ```python
   fps = cap.get(cv2.CAP_PROP_FPS)
   ```
3. For each `(word_str, start_ms, end_ms)`:
   - Convert timing to frame indices:
     ```python
     start_frame = int((start_ms / 1000.0) * fps)
     end_frame   = int((end_ms   / 1000.0) * fps)
     ```
   - Seek to `start_frame` and extract all frames up to (but not including) `end_frame`.
   - Store as a list of BGR frames (numpy arrays).

---

### STEP 3 — Face & Lip Detection with MediaPipe

Use **MediaPipe FaceMesh** (`mp.solutions.face_mesh`) with `static_image_mode=False` and `max_num_faces=1`.

For **every frame** in the word clip:

1. Convert BGR → RGB and run FaceMesh.
2. **If no face is detected in ANY frame of the clip → discard the entire word clip.** Do not save any `.pt` files for it.
3. Extract the **lip region crop (160×80 pixels)**:
   - Use the following MediaPipe FaceMesh landmark indices for the outer lip boundary to compute a tight bounding box around the lips:
     ```
     Outer lips: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
                  185, 40, 39, 37, 0, 267, 269, 270, 409]
     ```
   - Convert normalized landmark coordinates to pixel coordinates using frame width/height.
   - Compute `x_min, y_min, x_max, y_max` of these landmarks.
   - Add a **20% padding** on each side of the bounding box (clamped to frame boundaries).
   - Crop the padded region and resize to **160 wide × 80 tall** using `cv2.resize`.

4. Extract **normalized lip + jawline landmarks**:
   - Lip landmarks (outer + inner boundary), indices:
     ```
     Lips: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
            185, 40, 39, 37, 0, 267, 269, 270, 409,
            78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
            191, 80, 81, 82, 13, 312, 311, 310, 415]
     ```
   - Jawline landmarks, indices:
     ```
     Jaw: [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361,
           288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
           149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
     ```
   - For each landmark index, extract `(x, y)` normalized coordinates (already in `[0, 1]` range from MediaPipe).
   - Concatenate lip + jaw landmarks into a single array of shape `(num_landmarks, 2)`.

---

### STEP 4 — Frame Validation

After processing all frames for a word clip, apply this validation check:

```
frame_count > character_count
```

where:
- `frame_count` = number of frames successfully processed (face detected) in the clip.
- `character_count` = number of **Unicode characters** in `word_str` (use `len(word_str)` — Python's `len()` counts Unicode code points correctly for Malayalam).

If this condition is **not met**, discard the clip entirely. Do not save any `.pt` files for it.

---

### STEP 5 — Pixel Value Normalization

For each lip crop frame (160×80, BGR):
1. Convert to **grayscale**: `cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)` → shape `(80, 160)`.
2. Normalize pixel values to `[0.0, 1.0]`:
   ```python
   frame_normalized = frame_gray.astype(np.float32) / 255.0
   ```

---

### STEP 6 — Save `.pt` Files

**Directory structure:**
```
output_root/
  └── <word_str>/
        ├── clip_001_lips.pt
        ├── clip_001_landmarks.pt
        ├── clip_002_lips.pt
        ├── clip_002_landmarks.pt
        └── ...
```

Rules:
- The folder name is the **Malayalam word string itself** (e.g., `നമസ്കാരം/`).
- If a word appears multiple times in the video, all its clips accumulate in the same folder.
- The clip index (`001`, `002`, …) is determined by **counting existing files in that folder at save time** — so repeated runs on different videos will continue the sequence correctly.
- **Lip crop tensor** — saved as `clip_NNN_lips.pt`:
  ```python
  # Shape: (T, 1, 80, 160)  where T = number of frames
  lips_tensor = torch.tensor(np.stack(lip_crops))        # (T, 80, 160)
  lips_tensor = lips_tensor.unsqueeze(1)                  # (T, 1, 80, 160)
  torch.save(lips_tensor, path)
  ```
- **Landmark tensor** — saved as `clip_NNN_landmarks.pt`:
  ```python
  # Shape: (T, num_landmarks, 2)
  landmarks_tensor = torch.tensor(np.stack(landmark_arrays), dtype=torch.float32)
  torch.save(landmarks_tensor, path)
  ```

---

### STEP 7 — Logging & Summary

At the end of the script, print a summary:
```
Total words parsed from transcript : <N>
Words skipped (non-Malayalam)      : <N>
Words skipped (no face detected)   : <N>
Words skipped (frame < char count) : <N>
Words successfully saved           : <N>
Unique word folders created/used   : <N>
```

Also log each skipped word and the reason using Python's `logging` module at `INFO` level.

---

### ADDITIONAL REQUIREMENTS

- Use only these libraries: `opencv-python`, `mediapipe`, `torch`, `numpy`, `json`, `pathlib`, `logging`.
- Use `pathlib.Path` for all file and directory operations.
- The script must be safe to run **multiple times** on different videos into the same `output_root` — existing folders must not be overwritten, only appended to.
- Include clear inline comments explaining each major step.
- Handle edge cases gracefully (missing `tOffsetMs`, empty `segs`, events without `wWinId`, etc.).

---

### EXPECTED OUTPUT

Given a 15-minute Malayalam news video and its transcript, the script should produce a folder tree like:

```
output_root/
  നമസ്കാരം/
    clip_001_lips.pt          # shape (T, 1, 80, 160), float32, values in [0,1]
    clip_001_landmarks.pt     # shape (T, 76, 2), float32, values in [0,1]
    clip_002_lips.pt
    clip_002_landmarks.pt
  മലയാളം/
    clip_001_lips.pt
    clip_001_landmarks.pt
  ...
```

where `T` varies per clip (different words have different durations).