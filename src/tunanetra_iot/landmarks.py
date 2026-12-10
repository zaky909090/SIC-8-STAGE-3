"""Hand landmarks -> 63 fitur ternormalisasi (MediaPipe Tasks HandLandmarker)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import mediapipe as mp

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path("models/hand_landmarker.task")
N_FEATURES = 63  # 21 titik x, y, z


def ensure_model(path: Path = MODEL_PATH, url: str = MODEL_URL) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():  # unduh sekali (~8MB), selanjutnya offline
        urllib.request.urlretrieve(url, path)
    return path


def create_landmarker(path: Path = MODEL_PATH):
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    base = mp_python.BaseOptions(model_asset_path=str(ensure_model(path)))
    opts = mp_vision.HandLandmarkerOptions(
        base_options=base,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp_vision.HandLandmarker.create_from_options(opts)


def landmarks_to_features(hand_landmarks) -> list[float]:
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float64)
    pts -= pts[0]  # relatif ke pergelangan -> invarian posisi
    scale = np.max(np.linalg.norm(pts, axis=1)) or 1.0  # invarian jarak
    return (pts / scale).reshape(-1).tolist()


def extract_features(rgb, landmarker) -> list[float] | None:
    """rgb: frame BGR dari cv2 yang sudah di-cvt ke RGB. Return None jika tak ada tangan."""
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = landmarker.detect(mp_image)
    if not res.hand_landmarks:
        return None
    return landmarks_to_features(res.hand_landmarks[0])
