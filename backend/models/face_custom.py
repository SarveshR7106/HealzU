"""
Drop-in Face & Emotion Predictor Module for HealzU (`FaceModelAdapter` compatible).

Uses `models/face_landmarker.task` + `models.face_analytics.FaceEmotionAnalyzer`
from `healzu_proj` when MediaPipe is installed, exposing `predict_face(bgr_frame)`
for standalone or adapter-driven inference.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

from .face_analytics.analyzer import FaceEmotionAnalyzer

logger = logging.getLogger("healzu.face_custom")

_FACE_TASK_PATH = Path(__file__).resolve().parent / "face_landmarker.task"
_ANALYZER = FaceEmotionAnalyzer()
_LANDMARKER = None
_LANDMARKER_INIT_FAILED = False

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except Exception:  # pragma: no cover
    mp = None  # type: ignore
    mp_python = None  # type: ignore
    mp_vision = None  # type: ignore


def _get_landmarker():
    global _LANDMARKER, _LANDMARKER_INIT_FAILED
    if _LANDMARKER is not None:
        return _LANDMARKER
    if _LANDMARKER_INIT_FAILED or mp is None or mp_vision is None:
        return None
    if not _FACE_TASK_PATH.is_file():
        _LANDMARKER_INIT_FAILED = True
        return None
    try:
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(_FACE_TASK_PATH)),
            running_mode=mp_vision.RunningMode.IMAGE,
            output_face_blendshapes=True,
            num_faces=1,
        )
        _LANDMARKER = mp_vision.FaceLandmarker.create_from_options(opts)
        return _LANDMARKER
    except Exception as exc:
        logger.warning("Could not initialize FaceLandmarker in face_custom: %s", exc)
        _LANDMARKER_INIT_FAILED = True
        return None


def predict_face(bgr_frame: np.ndarray) -> Optional[Dict[str, Any]]:
    """Predict face distress, expression, emotion, fatigue, gaze, and head pose from BGR frame."""
    landmarker = _get_landmarker()
    if landmarker is None or mp is None:
        return None

    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_img)
    if not result.face_landmarks:
        return None

    blend_map = None
    if getattr(result, "face_blendshapes", None):
        blend_map = {b.category_name: float(b.score) for b in result.face_blendshapes[0]}

    return _ANALYZER.analyze(result.face_landmarks[0], bgr_frame.shape, blendshapes=blend_map)
