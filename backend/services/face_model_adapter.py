"""
Pluggable Face Pre-Trained Model Adapter for HealzU.

Allows a teammate's externally trained face distress/expression model to plug into
`VisionEngine` without modifying core pipeline code. Supports:
1. Local Python drop-in module (`FACE_MODEL_MODULE`, default `models.face_custom`)
   exposing `predict_face(bgr_frame) -> dict` with keys:
       - `face_distress_score` (float 0.0 - 1.0)
       - `dominant_expression` (str: neutral | grimace_pain | vocalizing | restless)
2. Remote/local HTTP inference endpoint (`FACE_MODEL_ENDPOINT_URL`) accepting a
   JPEG upload (`file`) and returning JSON with the same keys.
3. Returns None when unconfigured so `VisionEngine` falls back cleanly to
   MediaPipe FaceLandmarker (52 blendshapes) or OpenCV heuristics.
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, Optional, Tuple

import cv2
import numpy as np
import requests

import config

logger = logging.getLogger("healzu.face_adapter")


class FaceModelAdapter:
    """Adapter for custom pre-trained facial distress/expression models."""

    def __init__(self) -> None:
        self.module_name = config.FACE_MODEL_MODULE.strip()
        self.endpoint_url = config.FACE_MODEL_ENDPOINT_URL.strip()
        self._predict_fn = None
        self._mode = "disabled"

        if self.module_name:
            self._try_load_module(self.module_name)
        else:
            # Auto-discover optional backend/models/face_custom.py if dropped in by teammate
            self._try_load_module("models.face_custom", silent_if_missing=True)

        if self._predict_fn is None and self.endpoint_url:
            self._mode = "http_endpoint"
            logger.info("FaceModelAdapter configured for HTTP endpoint: %s", self.endpoint_url)

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def is_active(self) -> bool:
        return self._mode != "disabled"

    def _try_load_module(self, mod_name: str, silent_if_missing: bool = False) -> None:
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, "predict_face", None)
            if callable(fn):
                self._predict_fn = fn
                self._mode = f"python_module:{mod_name}"
                logger.info("FaceModelAdapter loaded custom module: %s", mod_name)
            elif not silent_if_missing:
                logger.warning("Module %s has no callable predict_face(bgr_frame).", mod_name)
        except ModuleNotFoundError:
            if not silent_if_missing:
                logger.warning("Configured FACE_MODEL_MODULE '%s' not found.", mod_name)
        except Exception as exc:
            logger.warning("Failed loading custom face module '%s': %s", mod_name, exc)

    def predict(self, bgr_frame: np.ndarray) -> Optional[Tuple[float, str]]:
        """Return (face_distress_score, dominant_expression) or None if unconfigured/failed."""
        if self._predict_fn is not None:
            try:
                result = self._predict_fn(bgr_frame)
                return self._parse_result(result)
            except Exception as exc:
                logger.debug("Custom face module inference error: %s", exc)
                return None

        if self._mode == "http_endpoint" and self.endpoint_url:
            try:
                ok, encoded = cv2.imencode(".jpg", bgr_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if not ok:
                    return None
                resp = requests.post(
                    self.endpoint_url,
                    files={"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
                    timeout=1.0,
                )
                resp.raise_for_status()
                return self._parse_result(resp.json())
            except Exception as exc:
                logger.debug("Face HTTP endpoint inference error: %s", exc)
                return None

        return None

    @staticmethod
    def _parse_result(result: Any) -> Optional[Tuple[float, str]]:
        if not isinstance(result, dict):
            return None
        score = result.get("face_distress_score")
        if score is None:
            return None
        score_f = max(0.0, min(1.0, float(score)))
        expr = str(result.get("dominant_expression") or "neutral")
        return score_f, expr
