# Malayalam Lip-Reading Dataset Summary

This document outlines the purpose, structure, and content of the Malayalam Lip-Reading dataset. It is primarily used to train computer vision models capable of predicting spoken Malayalam words using only video sequences of a speaker's lip movements and facial landmarks (Visual Speech Recognition).

## 🎯 Purpose
The purpose of this dataset and its resulting preprocessed tensors is to build robust machine learning models for visual speech recognition (lip-reading) in the Malayalam language. Training such models requires precise alignment of video frames (showing the speaker's mouth) to the exact words being spoken.

## 📂 Source Data (Raw Dataset)
The foundational data resides in the `Raw Dataset` directory:
- `videos/`: Contains high-quality `.webm` video files featuring Malayalam speakers.
- `whisper_transcript/`: Contains highly accurate, timestamped transcriptions of the videos in `.json` format, generated using Whisper. These JSON files include precise float-based `start` and `end` times for every single word spoken in the corresponding video.

## ⚙️ How the Dataset is Generated
The preprocessing pipeline (`run_preprocessing.py`) performs the following steps to construct the dataset:
1. **Word Parsing**: Reads the Whisper `.json` transcripts and filters out any non-Malayalam words. It can also be configured to only extract a specific subset of words (e.g., the top 50 most frequently occurring words via `top_50_words.txt`).
2. **Frame Extraction**: Uses `ffmpeg` to extract the precise sequence of frames for the exact duration of each valid word.
3. **Face & Lip Detection**: Utilizes MediaPipe `FaceLandmarker` to locate the speaker's face in the video frames.
4. **Extraction & Normalization**:
   - **Lip Crops**: Crops a `160x80` bounding box strictly around the speaker's outer lips, converts the frames to grayscale, and normalizes the pixel values.
   - **Landmarks**: Extracts the precise `(x, y)` coordinate paths for outer lips, inner lips, and the jawline.
5. **Validation**: Discards clips where the number of extracted video frames is less than the number of characters in the word, or where no face was successfully detected.

## 🗂️ Preprocessed Dataset Structure
The generated data is stored as PyTorch tensor (`.pt`) files separated into distinct folders corresponding to individual Malayalam words. 

```text
Preprocessed Dataset/
├── എല്ലാവർക്കും/
│   ├── clip_001_lips.pt
│   ├── clip_001_landmarks.pt
│   ├── clip_002_lips.pt
│   └── clip_002_landmarks.pt
├── നമസ്കാരം/
│   ├── clip_001_lips.pt
│   └── clip_001_landmarks.pt
└── ...
```

### What It Contains
For every valid spoken instance (clip) of a word, two specific `.pt` tensors are saved:

* **Lips Tensor (`clip_NNN_lips.pt`)**: 
  - Represents the visual crop of the mouth region across the duration of the word.
  - **Shape**: `(T, Channels, Height, Width)` → `(T, 1, 80, 160)` where `T` is the number of frames.
  - **Type**: `float32` [0.0, 1.0] grayscale image data.

* **Landmarks Tensor (`clip_NNN_landmarks.pt`)**:
  - Represents the temporal movement of the speaker's facial structure (lips and jawline).
  - **Shape**: `(T, Num_Landmarks, 2)` where `T` is the number of frames, and `2` corresponds to the normalized `(x, y)` coordinates of each facial landmark.
  - **Type**: `float32` coordinate arrays.
