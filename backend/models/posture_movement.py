"""
Integrated Posture & Movement Classifier (from HealzU_movement).

Provides:
- `calculate_angle(a, b, c)`: Joint angle computation in degrees.
- `classify_posture(landmarks, visibility_threshold=0.6)`: Classifies posture into
  LYING DOWN | SITTING | STANDING | UNKNOWN, with an upper-body bedside fallback
  when lower limbs are occluded under a blanket.
- `MovementTracker`: Tracks landmark displacement velocity over a rolling window
  to classify movement intensity (STILL | NORMAL | SUDDEN | NO PERSON) and
  normalized `pose_agitation_score` (0.0 - 1.0).
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

POSE_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
]

JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
MAJOR_BODY_JOINTS = [11, 12, 23, 24, 25, 26, 27, 28]
UPPER_BODY_JOINTS = [0, 11, 12, 13, 14, 15, 16]


def calculate_angle(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> Optional[float]:
    """Calculate angle ABC in degrees."""
    arr_a = np.asarray(a, dtype=np.float32)
    arr_b = np.asarray(b, dtype=np.float32)
    arr_c = np.asarray(c, dtype=np.float32)

    ba = arr_a - arr_b
    bc = arr_c - arr_b
    denominator = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denominator < 1e-6:
        return None

    cosine = float(np.dot(ba, bc) / denominator)
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def classify_posture(
    landmarks: Sequence[Any],
    visibility_threshold: float = 0.6,
) -> Tuple[str, Dict[str, Any]]:
    """
    Classify patient posture from MediaPipe PoseLandmarker landmarks[0].

    Returns `(posture_label, metrics)` where `posture_label` is one of:
    `LYING DOWN`, `SITTING`, `STANDING`, `UNKNOWN`.
    """
    indices = {
        "left_shoulder": 11,
        "right_shoulder": 12,
        "left_hip": 23,
        "right_hip": 24,
        "left_knee": 25,
        "right_knee": 26,
        "left_ankle": 27,
        "right_ankle": 28,
    }

    points: Dict[str, np.ndarray] = {}
    visibilities: Dict[str, float] = {}

    for name, index in indices.items():
        if index >= len(landmarks):
            return "UNKNOWN", {}
        lm = landmarks[index]
        vis = float(getattr(lm, "visibility", 1.0))
        visibilities[name] = vis
        points[name] = np.array([float(lm.x), float(lm.y)], dtype=np.float32)

    upper_visible = all(
        visibilities[k] >= visibility_threshold
        for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
    )
    if not upper_visible:
        return "UNKNOWN", {}

    shoulder = (points["left_shoulder"] + points["right_shoulder"]) / 2.0
    hip = (points["left_hip"] + points["right_hip"]) / 2.0

    dx = float(shoulder[0] - hip[0])
    dy = float(shoulder[1] - hip[1])
    torso_angle = float(np.degrees(np.arctan2(abs(dx), abs(dy))))

    lower_visible = all(
        visibilities[k] >= visibility_threshold
        for k in ("left_knee", "right_knee", "left_ankle", "right_ankle")
    )

    if lower_visible:
        left_knee_angle = calculate_angle(
            points["left_hip"], points["left_knee"], points["left_ankle"]
        )
        right_knee_angle = calculate_angle(
            points["right_hip"], points["right_knee"], points["right_ankle"]
        )
        knee_angles = [a for a in (left_knee_angle, right_knee_angle) if a is not None]
        if not knee_angles:
            return "UNKNOWN", {"torso_angle": round(torso_angle, 2)}

        avg_knee_angle = float(np.mean(knee_angles))
        metrics = {
            "torso_angle": round(torso_angle, 2),
            "knee_angle": round(avg_knee_angle, 2),
            "visibility_mode": "full_body",
        }
        if torso_angle > 55:
            return "LYING DOWN", metrics
        if avg_knee_angle < 140:
            return "SITTING", metrics
        if avg_knee_angle > 150 and torso_angle < 35:
            return "STANDING", metrics
        return "UNKNOWN", metrics

    # Bedside fallback when lower body is covered by blanket
    metrics_partial = {
        "torso_angle": round(torso_angle, 2),
        "knee_angle": None,
        "visibility_mode": "upper_body",
    }
    if torso_angle > 55:
        return "LYING DOWN", metrics_partial
    if torso_angle < 35:
        return "SITTING", metrics_partial
    return "UNKNOWN", metrics_partial


class MovementTracker:
    """Tracks landmark displacement velocity and converts it to agitation + intensity."""

    def __init__(self, window_size: int = 10) -> None:
        self._prev_major: Optional[np.ndarray] = None
        self._prev_upper: Optional[np.ndarray] = None
        self._prev_ts: float = 0.0
        self._history: deque[float] = deque(maxlen=window_size)

    def reset(self) -> None:
        self._prev_major = None
        self._prev_upper = None
        self._prev_ts = 0.0
        self._history.clear()

    def update(self, landmarks: Sequence[Any], now: Optional[float] = None) -> Dict[str, Any]:
        ts = now if now is not None else time.time()
        posture_label, posture_metrics = classify_posture(landmarks)

        # Compute upper-body velocity for pose_agitation_score (0..1)
        upper_pts = np.array(
            [
                [float(landmarks[i].x), float(landmarks[i].y)]
                for i in UPPER_BODY_JOINTS
                if i < len(landmarks)
            ],
            dtype=np.float32,
        )
        agitation_score = 0.0
        if self._prev_upper is not None and self._prev_upper.shape == upper_pts.shape and len(upper_pts) > 0:
            dt = max(0.03, ts - self._prev_ts)
            velocity = float(np.mean(np.linalg.norm(upper_pts - self._prev_upper, axis=1))) / dt
            agitation_score = min(1.0, max(0.0, (velocity - 0.03) / 0.60))
        self._prev_upper = upper_pts
        self._prev_ts = ts

        # Compute frame-to-frame major body displacement from HealzU_movement
        major_pts = np.array(
            [
                [float(landmarks[i].x), float(landmarks[i].y)]
                for i in MAJOR_BODY_JOINTS
                if i < len(landmarks)
            ],
            dtype=np.float32,
        )
        intensity = 0.0
        movement_status = "TRACKING"
        if self._prev_major is not None and self._prev_major.shape == major_pts.shape and len(major_pts) > 0:
            displacement = np.linalg.norm(major_pts - self._prev_major, axis=1)
            intensity = float(np.mean(displacement))
            self._history.append(intensity)

            if len(self._history) >= 3:
                avg = float(np.mean(self._history))
                if avg < 0.003:
                    movement_status = "STILL"
                elif avg < 0.018:
                    movement_status = "NORMAL"
                else:
                    movement_status = "SUDDEN"
                    agitation_score = max(agitation_score, min(1.0, avg * 18.0))
        self._prev_major = major_pts

        return {
            "pose_agitation_score": round(float(agitation_score), 3),
            "posture_label": posture_label,
            "movement_status": movement_status,
            "movement_score": round(intensity, 5),
            "torso_angle": posture_metrics.get("torso_angle"),
            "knee_angle": posture_metrics.get("knee_angle"),
        }
