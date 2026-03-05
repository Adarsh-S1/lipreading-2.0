"""
Module: face_lip_detector.py
Steps 3, 4, 5 — Face/lip detection, frame validation, pixel normalization.

Uses MediaPipe FaceLandmarker (Tasks API) to detect faces, extract lip crops
and landmarks, validates frame counts, and normalizes pixel values.
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    RunningMode,
)
import logging
from pathlib import Path
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)

# MediaPipe FaceMesh landmark indices

# Outer lip boundary — used for bounding box crop
OUTER_LIP_INDICES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    185, 40, 39, 37, 0, 267, 269, 270, 409
]

# Full lip landmarks (outer + inner)
LIP_INDICES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    185, 40, 39, 37, 0, 267, 269, 270, 409,
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
    191, 80, 81, 82, 13, 312, 311, 310, 415
]

# Jawline landmarks
JAW_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361,
    288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
    149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
]

# Combined lip + jaw indices for landmark extraction
ALL_LANDMARK_INDICES = LIP_INDICES + JAW_INDICES

# Target lip crop dimensions
LIP_CROP_WIDTH = 160
LIP_CROP_HEIGHT = 80

# Padding ratio for lip bounding box
LIP_PADDING_RATIO = 0.20

# Default path to the face_landmarker model file
DEFAULT_MODEL_PATH = Path(__file__).parent / "face_landmarker.task"


class FaceLipDetector:
    """
    Detects faces and extracts lip regions and landmarks from video frames
    using MediaPipe FaceLandmarker (Tasks API).
    """

    def __init__(self, model_path: Optional[Path] = None):
        """
        Initialize MediaPipe FaceLandmarker.

        Args:
            model_path: Path to the face_landmarker.task model file.
                        Defaults to face_landmarker.task in the same directory.
        """
        model_path = model_path or DEFAULT_MODEL_PATH

        if not model_path.exists():
            raise FileNotFoundError(
                f"FaceLandmarker model not found at: {model_path}\n"
                f"Download it with:\n"
                f"  wget -O {model_path} "
                f"https://storage.googleapis.com/mediapipe-models/"
                f"face_landmarker/face_landmarker/float16/latest/"
                f"face_landmarker.task"
            )

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )

        self.landmarker = FaceLandmarker.create_from_options(options)
        logger.info(f"FaceLandmarker initialized with model: {model_path.name}")

    def process_word_clip(
        self,
        frames: List[np.ndarray],
        word_str: str,
    ) -> Optional[Tuple[List[np.ndarray], List[np.ndarray]]]:
        """
        Process all frames for a word clip.

        Steps:
        1. Run FaceLandmarker on each frame.
        2. If any frame has no face detected → discard entire clip.
        3. Extract lip crop (160x80) and landmarks for each frame.
        4. Validate: frame_count > character_count.
        5. Normalize lip crops to grayscale [0, 1].

        Args:
            frames: List of BGR frames (numpy arrays).
            word_str: The Malayalam word string (for validation).

        Returns:
            Tuple of (lip_crops, landmarks) or None if clip is invalid.
            - lip_crops: List of normalized grayscale frames, shape (80, 160), float32.
            - landmarks: List of arrays, each shape (num_landmarks, 2), float32.
        """
        lip_crops = []
        landmarks_list = []

        for frame in frames:
            h, w = frame.shape[:2]

            # Convert BGR → RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Create MediaPipe Image from numpy array
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )

            # Run face landmarker
            result = self.landmarker.detect(mp_image)

            # If no face detected in ANY frame → discard entire clip
            if not result.face_landmarks:
                return None  # Signal: no face detected

            face_landmarks = result.face_landmarks[0]

            # --- Extract lip crop ---
            lip_crop = self._extract_lip_crop(frame, face_landmarks, w, h)
            if lip_crop is None:
                return None

            # --- Extract normalized landmarks ---
            lm_array = self._extract_landmarks(face_landmarks)

            # --- Normalize lip crop (Step 5) ---
            # Convert to grayscale
            gray = cv2.cvtColor(lip_crop, cv2.COLOR_BGR2GRAY)
            # Normalize to [0.0, 1.0]
            normalized = gray.astype(np.float32) / 255.0

            lip_crops.append(normalized)
            landmarks_list.append(lm_array)

        # --- Frame validation (Step 4) ---
        frame_count = len(lip_crops)
        char_count = len(word_str)

        if frame_count <= char_count:
            return None  # Signal: frame < char count

        return lip_crops, landmarks_list

    def _extract_lip_crop(
        self,
        frame: np.ndarray,
        face_landmarks,
        frame_w: int,
        frame_h: int,
    ) -> Optional[np.ndarray]:
        """
        Extract a 160x80 lip region crop from a frame using outer lip landmarks.

        Args:
            frame: BGR frame.
            face_landmarks: List of NormalizedLandmark from FaceLandmarker.
            frame_w: Frame width in pixels.
            frame_h: Frame height in pixels.

        Returns:
            Cropped and resized BGR lip region (160x80), or None on failure.
        """
        # Get pixel coordinates for outer lip landmarks
        xs = []
        ys = []
        for idx in OUTER_LIP_INDICES:
            lm = face_landmarks[idx]
            xs.append(lm.x * frame_w)
            ys.append(lm.y * frame_h)

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        # Add 20% padding on each side
        box_w = x_max - x_min
        box_h = y_max - y_min
        pad_x = box_w * LIP_PADDING_RATIO
        pad_y = box_h * LIP_PADDING_RATIO

        x_min = max(0, int(x_min - pad_x))
        y_min = max(0, int(y_min - pad_y))
        x_max = min(frame_w, int(x_max + pad_x))
        y_max = min(frame_h, int(y_max + pad_y))

        # Crop and resize
        crop = frame[y_min:y_max, x_min:x_max]
        if crop.size == 0:
            return None

        resized = cv2.resize(crop, (LIP_CROP_WIDTH, LIP_CROP_HEIGHT))
        return resized

    def _extract_landmarks(self, face_landmarks) -> np.ndarray:
        """
        Extract normalized (x, y) coordinates for lip + jawline landmarks.

        Args:
            face_landmarks: List of NormalizedLandmark from FaceLandmarker.

        Returns:
            numpy array of shape (num_landmarks, 2), float32.
        """
        coords = []
        for idx in ALL_LANDMARK_INDICES:
            lm = face_landmarks[idx]
            coords.append([lm.x, lm.y])

        return np.array(coords, dtype=np.float32)

    def close(self):
        """Release MediaPipe resources."""
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
