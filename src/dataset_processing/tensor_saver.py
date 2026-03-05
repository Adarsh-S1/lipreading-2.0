"""
Module: tensor_saver.py
Step 6 — Save lip crop and landmark tensors as .pt files.

Manages the output directory structure and auto-incrementing clip indices.
"""

import torch
import numpy as np
import logging
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)


def get_next_clip_index(word_dir: Path) -> int:
    """
    Determine the next clip index by counting existing .pt file pairs.

    Looks for files named clip_NNN_lips.pt to determine the current count.

    Args:
        word_dir: Path to the word's output directory.

    Returns:
        Next clip index (1-based).
    """
    if not word_dir.exists():
        return 1

    existing = sorted(word_dir.glob("clip_*_lips.pt"))
    return len(existing) + 1


def save_clip_tensors(
    output_root: Path,
    word_str: str,
    lip_crops: List[np.ndarray],
    landmarks: List[np.ndarray],
) -> Path:
    """
    Save lip crop and landmark data as .pt tensor files.

    Args:
        output_root: Root output directory.
        word_str: The Malayalam word (used as folder name).
        lip_crops: List of normalized grayscale frames, each shape (80, 160).
        landmarks: List of landmark arrays, each shape (num_landmarks, 2).

    Returns:
        Path to the saved lip tensor file.

    File naming:
        clip_001_lips.pt      — Shape: (T, 1, 80, 160), float32
        clip_001_landmarks.pt — Shape: (T, num_landmarks, 2), float32
    """
    # Create word directory
    word_dir = output_root / word_str
    word_dir.mkdir(parents=True, exist_ok=True)

    # Determine next clip index
    clip_idx = get_next_clip_index(word_dir)
    clip_label = f"clip_{clip_idx:03d}"

    # --- Build and save lip tensor ---
    # Stack: (T, 80, 160) → unsqueeze to (T, 1, 80, 160)
    lips_tensor = torch.tensor(np.stack(lip_crops))        # (T, 80, 160)
    lips_tensor = lips_tensor.unsqueeze(1)                  # (T, 1, 80, 160)

    lips_path = word_dir / f"{clip_label}_lips.pt"
    torch.save(lips_tensor, lips_path)

    # --- Build and save landmark tensor ---
    # Stack: (T, num_landmarks, 2)
    landmarks_tensor = torch.tensor(
        np.stack(landmarks), dtype=torch.float32
    )

    landmarks_path = word_dir / f"{clip_label}_landmarks.pt"
    torch.save(landmarks_tensor, landmarks_path)

    logger.info(f"Saved {clip_label} for '{word_str}' — "
                f"lips: {list(lips_tensor.shape)}, "
                f"landmarks: {list(landmarks_tensor.shape)}")

    return lips_path
