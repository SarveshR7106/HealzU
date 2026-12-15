"""
Integrated Face, Emotion, Blink/Fatigue, Gaze & Head-Pose Analyzer (from healzu_proj).

Combines MediaPipe FaceLandmarker 478 landmarks (geometric action units, blink/PERCLOS
fatigue, iris gaze, 3D head pose) and optional 52 facial blendshapes into unified
distress & emotion telemetry for HealzU.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .blink import BlinkTracker
from .facial_regions import convert_landmarks, validate_landmarks
from .features import extract_features
from .gaze import GazeTracker, extract_gaze_features
from .pose import HeadMotionTracker, PoseSmoother, estimate_head_pose


class FaceEmotionAnalyzer:
    """Stateful per-stream facial geometry, fatigue, gaze, head-pose, and emotion analyzer."""

    def __init__(self) -> None:
        self.blink_tracker = BlinkTracker()
        self.gaze_tracker = GazeTracker()
        self.pose_smoother = PoseSmoother(window=5)
        self.head_motion_tracker = HeadMotionTracker()

    def analyze(
        self,
        face_landmarks: Sequence[Any],
        frame_shape: Tuple[int, int, int],
        blendshapes: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Extract geometric, fatigue, gaze, head-pose, emotion, and distress metrics."""
        h, w = frame_shape[:2]
        points = convert_landmarks(face_landmarks, w, h)

        geom_metrics: Dict[str, Any] = {}
        if validate_landmarks(points):
            features = extract_features(points)
            blink_metrics = self.blink_tracker.update(features["EAR"])
            gaze_data = extract_gaze_features(points)
            self.gaze_tracker.update(gaze_data["HorizontalGaze"], gaze_data["VerticalGaze"])
            pose_data = estimate_head_pose(points, frame_shape, smoother=self.pose_smoother)
            head_motion = float(
                self.head_motion_tracker.update(
                    pose_data["Pitch"], pose_data["Yaw"], pose_data["Roll"]
                )
            )
            geom_metrics = {
                "ear": round(float(features["EAR"]), 3),
                "mar": round(float(features["MAR"]), 3),
                "smile_ratio": round(float(features["Smile"]), 3),
                "glabella_ratio": round(float(features["Glabella"]), 3),
                "mouth_corner_drop": round(float(features["MouthCornerDrop"]), 3),
                "fatigue_score": round(float(blink_metrics["FatigueScore"]), 1),
                "perclos": round(float(blink_metrics["PERCLOS"]), 2),
                "microsleep_count": int(blink_metrics["MicrosleepCount"]),
                "eye_closed": bool(blink_metrics["EyeClosed"]),
                "gaze_direction": str(gaze_data["GazeDirection"]),
                "attention_score": round(float(gaze_data["AttentionScore"]), 1),
                "head_direction": str(pose_data["HeadDirection"]),
                "head_motion": round(head_motion, 2),
                "head_pitch": round(float(pose_data["Pitch"]), 2),
                "head_yaw": round(float(pose_data["Yaw"]), 2),
                "head_roll": round(float(pose_data["Roll"]), 2),
            }

        blend_score, blend_expr = self._score_blendshapes(blendshapes) if blendshapes else (0.0, "neutral")
        geom_score, geom_emotion, geom_expr = self._score_geometry(geom_metrics)

        if blendshapes:
            face_distress = min(1.0, max(blend_score, 0.75 * geom_score))
            dominant_expression = blend_expr if blend_score >= 0.25 else geom_expr
        else:
            face_distress = geom_score
            dominant_expression = geom_expr

        emotion_label = self._derive_emotion_label(
            face_distress=face_distress,
            dominant_expression=dominant_expression,
            geom=geom_metrics,
        )

        return {
            "face_distress_score": round(float(face_distress), 3),
            "dominant_expression": dominant_expression,
            "emotion_label": emotion_label,
            **geom_metrics,
        }

    @staticmethod
    def _score_blendshapes(b: Dict[str, float]) -> Tuple[float, str]:
        """Translate MediaPipe's 52 facial blendshapes into a pain/grimace distress score."""
        brow_furrow = 0.5 * (b.get("browDownLeft", 0.0) + b.get("browDownRight", 0.0))
        nose_sneer = 0.5 * (b.get("noseSneerLeft", 0.0) + b.get("noseSneerRight", 0.0))
        eye_squint = 0.5 * (b.get("eyeSquintLeft", 0.0) + b.get("eyeSquintRight", 0.0))
        mouth_frown = 0.5 * (b.get("mouthFrownLeft", 0.0) + b.get("mouthFrownRight", 0.0))
        mouth_stretch = 0.5 * (b.get("mouthStretchLeft", 0.0) + b.get("mouthStretchRight", 0.0))
        jaw_open = b.get("jawOpen", 0.0)

        grimace_score = min(
            1.0,
            0.30 * brow_furrow
            + 0.25 * eye_squint
            + 0.20 * nose_sneer
            + 0.15 * mouth_frown
            + 0.10 * mouth_stretch,
        )
        vocalization_score = min(1.0, 0.65 * jaw_open + 0.35 * mouth_stretch)
        distress_score = max(grimace_score, 0.75 * vocalization_score)

        if grimace_score >= 0.40:
            expression = "grimace_pain"
        elif vocalization_score >= 0.42:
            expression = "vocalizing"
        elif distress_score >= 0.25:
            expression = "restless"
        else:
            expression = "neutral"

        return float(distress_score), expression

    @staticmethod
    def _score_geometry(geom: Dict[str, Any]) -> Tuple[float, str, str]:
        """Derive distress score, emotion, and expression from 478-landmark geometry."""
        if not geom:
            return 0.0, "neutral", "neutral"

        ear = float(geom.get("ear", 0.28))
        mar = float(geom.get("mar", 0.15))
        smile = float(geom.get("smile_ratio", 0.35))
        glabella = float(geom.get("glabella_ratio", 0.18))
        mouth_drop = float(geom.get("mouth_corner_drop", 0.0))
        fatigue = float(geom.get("fatigue_score", 0.0))
        head_motion = float(geom.get("head_motion", 0.0))
        microsleeps = int(geom.get("microsleep_count", 0))

        # Tight glabella (furrowed brow), squinted eyes, downward mouth corners, wide mouth open
        brow_tension = float(np.clip((0.18 - glabella) / 0.07, 0.0, 1.0))
        eye_squeeze = float(np.clip((0.23 - ear) / 0.09, 0.0, 1.0))
        frown_signal = float(np.clip((-mouth_drop) / 0.04, 0.0, 1.0))
        mouth_cry_open = float(np.clip((mar - 0.35) / 0.35, 0.0, 1.0))
        head_restless = float(np.clip((head_motion - 6.0) / 18.0, 0.0, 1.0))

        distress = min(
            1.0,
            0.30 * brow_tension
            + 0.22 * eye_squeeze
            + 0.20 * frown_signal
            + 0.18 * mouth_cry_open
            + 0.10 * head_restless,
        )

        if mouth_cry_open >= 0.55 and distress >= 0.40:
            return float(distress), "pain_distress", "vocalizing"
        if distress >= 0.45:
            return float(distress), "pain_distress", "grimace_pain"
        if fatigue >= 45.0 or microsleeps > 0:
            return max(float(distress), 0.28), "drowsy_fatigue", "fatigue_drowsy"
        if head_restless >= 0.50 or distress >= 0.25:
            return float(distress), "anxious_tense", "restless"
        if smile >= 0.42 and frown_signal < 0.2:
            return 0.05, "happy", "calm"
        if frown_signal >= 0.45:
            return max(float(distress), 0.30), "sad_frown", "restless"
        return float(distress), "neutral", "neutral"

    @staticmethod
    def _derive_emotion_label(
        face_distress: float,
        dominant_expression: str,
        geom: Dict[str, Any],
    ) -> str:
        if dominant_expression == "grimace_pain" or face_distress >= 0.58:
            return "pain_distress"
        if dominant_expression == "vocalizing":
            return "distress_vocalizing"
        if dominant_expression == "fatigue_drowsy" or float(geom.get("fatigue_score", 0.0)) >= 45.0:
            return "drowsy_fatigue"
        if dominant_expression == "restless" or face_distress >= 0.30:
            return "anxious_tense"
        if dominant_expression == "calm" or float(geom.get("smile_ratio", 0.0)) >= 0.42:
            return "happy"
        return "neutral"
