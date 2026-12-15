"""
Bedside Mounted ESP32-CAM Vision Engine.

Pulls MJPEG stream asynchronously from ESP32_CAM_STREAM_URL (separate local IP)
via OpenCV in a resilient daemon thread with 3-second auto-reconnect.
Runs MediaPipe PoseLandmarker (upper-body thrashing/agitation velocity) and
MediaPipe FaceLandmarker (52 blendshapes -> pain/grimace/distress classification),
with automatic OpenCV motion/ROI fallback if .task model assets are not yet present.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from core.fusion_engine import FusionEngine
from core.state_manager import StateManager
from models.face_analytics import FaceEmotionAnalyzer
from models.posture_movement import JOINTS, POSE_CONNECTIONS, MovementTracker
from services.face_model_adapter import FaceModelAdapter

logger = logging.getLogger("healzu.vision")

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except Exception:  # pragma: no cover
    mp = None  # type: ignore
    mp_python = None  # type: ignore
    mp_vision = None  # type: ignore


class VisionEngine:
    """Daemon worker pulling ESP32-CAM MJPEG frames and running MediaPipe Pose + Face."""

    def __init__(
        self,
        state_manager: StateManager,
        fusion_engine: FusionEngine,
        emit_camera_status_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        patient_id: str = config.DEFAULT_PATIENT_ID,
    ) -> None:
        self.state = state_manager
        self.fusion = fusion_engine
        self.emit_camera_status_cb = emit_camera_status_cb
        self.patient_id = patient_id
        self.stream_url = config.ESP32_CAM_STREAM_URL
        self.face_adapter = FaceModelAdapter()

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._pose_landmarker = None
        self._face_landmarker = None
        self._backend_mode = "opencv_fallback"

        self._prev_pose_points: Optional[np.ndarray] = None
        self._prev_pose_ts: float = 0.0
        self._prev_gray_frame: Optional[np.ndarray] = None
        self._last_fusion_push_ts: float = 0.0
        self._frame_lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._movement_tracker = MovementTracker(window_size=10)
        self._face_analyzer = FaceEmotionAnalyzer()
        self._latest_pose_landmarks = None
        self._haar_face = None
        try:
            haar_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            if os.path.isfile(haar_path):
                self._haar_face = cv2.CascadeClassifier(haar_path)
        except Exception:
            self._haar_face = None

        self._init_mediapipe_tasks()

    def _init_mediapipe_tasks(self) -> None:
        """Initialize MediaPipe Tasks PoseLandmarker & FaceLandmarker (52 blendshapes) if .task files exist."""
        if mp is None or mp_vision is None:
            logger.warning("MediaPipe Tasks unavailable; using OpenCV motion-energy fallback.")
            self._backend_mode = "opencv_fallback"
            self.state.set_camera_meta(backend=self._backend_mode)
            return

        pose_loaded = False
        face_loaded = False

        if os.path.isfile(config.MEDIAPIPE_POSE_MODEL):
            try:
                pose_opts = mp_vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=config.MEDIAPIPE_POSE_MODEL),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_poses=1,
                )
                self._pose_landmarker = mp_vision.PoseLandmarker.create_from_options(pose_opts)
                pose_loaded = True
            except Exception as exc:
                logger.warning("Failed to load PoseLandmarker (%s): %s", config.MEDIAPIPE_POSE_MODEL, exc)

        if os.path.isfile(config.MEDIAPIPE_FACE_MODEL):
            try:
                face_opts = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=config.MEDIAPIPE_FACE_MODEL),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    output_face_blendshapes=True,
                    num_faces=1,
                )
                self._face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_opts)
                face_loaded = True
            except Exception as exc:
                logger.warning("Failed to load FaceLandmarker (%s): %s", config.MEDIAPIPE_FACE_MODEL, exc)

        if pose_loaded and face_loaded:
            self._backend_mode = "mediapipe_tasks_full"
        elif pose_loaded or face_loaded:
            self._backend_mode = "mediapipe_tasks_partial"
        else:
            self._backend_mode = "opencv_fallback"
            logger.info(
                "MediaPipe .task bundles not found under %s; running OpenCV fallback until models are added.",
                config.MODELS_DIR,
            )

        self.state.set_camera_meta(backend=self._backend_mode)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="HealzU-VisionEngine", daemon=True)
        self._thread.start()
        logger.info("VisionEngine started (ESP32_CAM_STREAM_URL=%s, mode=%s)", self.stream_url, self._backend_mode)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        for landmarker in (self._pose_landmarker, self._face_landmarker):
            if landmarker is not None:
                try:
                    landmarker.close()
                except Exception:
                    pass
        logger.info("VisionEngine stopped.")

    def _run_loop(self) -> None:
        last_status_emit = 0.0
        capture_source: Any = int(self.stream_url) if str(self.stream_url).isdigit() else self.stream_url
        while not self._stop_event.is_set():
            cap = cv2.VideoCapture(capture_source)
            if not cap.isOpened():
                meta = self.state.set_camera_meta(
                    connected=False,
                    fps=0.0,
                    last_error=f"Cannot open ESP32-CAM stream at {self.stream_url}",
                )
                if self.emit_camera_status_cb and (time.time() - last_status_emit) >= 2.0:
                    self.emit_camera_status_cb(meta)
                    last_status_emit = time.time()
                cap.release()
                self._stop_event.wait(config.CAMERA_RECONNECT_DELAY_SECONDS)
                continue

            logger.info("Connected to ESP32-CAM stream: %s", self.stream_url)
            frame_counter = 0
            fps_window_start = time.time()

            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    meta = self.state.set_camera_meta(
                        connected=False,
                        fps=0.0,
                        last_error="ESP32-CAM frame read failed; reconnecting in 3s",
                    )
                    if self.emit_camera_status_cb:
                        self.emit_camera_status_cb(meta)
                    break

                frame_counter += 1
                now = time.time()
                elapsed = now - fps_window_start
                fps = frame_counter / elapsed if elapsed >= 1.0 else 0.0
                if elapsed >= 2.0:
                    frame_counter = 0
                    fps_window_start = now

                vision_metrics = self.process_frame(frame)
                self.state.update_vision(self.patient_id, vision_metrics)
                self._cache_preview_jpeg(frame, vision_metrics)

                meta = self.state.set_camera_meta(
                    connected=True,
                    fps=round(fps, 1) if fps > 0 else meta_fps_safe(self.state.get_camera_meta()),
                    last_frame_epoch=now,
                    last_error=None,
                    backend=self._backend_mode,
                    dominant_expression=vision_metrics["dominant_expression"],
                )

                if self.emit_camera_status_cb and (now - last_status_emit) >= 1.0:
                    self.emit_camera_status_cb(meta)
                    last_status_emit = now

                # If wearable ESP32 is offline, drive fusion & CSV logging from camera cadence (~2 Hz)
                quality = self.state.get_signal_quality(self.patient_id)
                if not quality["wearable_online"] and (now - self._last_fusion_push_ts) >= 0.5:
                    self._last_fusion_push_ts = now
                    self.fusion.evaluate_and_fuse(self.patient_id)

                # Throttle slightly to ~10 FPS to protect CPU on edge host
                time.sleep(0.08)

            cap.release()
            if not self._stop_event.is_set():
                self._stop_event.wait(config.CAMERA_RECONNECT_DELAY_SECONDS)

    def process_frame(self, bgr_frame: np.ndarray) -> Dict[str, Any]:
        """
        Extract integrated posture/movement (`HealzU_movement`) and face/emotion/fatigue/gaze/head-pose
        (`healzu_proj` + 52 blendshapes) metrics from one camera frame.
        """
        pose_metrics = self._compute_pose_metrics(bgr_frame)
        face_metrics = self._compute_face_metrics(bgr_frame)

        pose_agitation = float(pose_metrics.get("pose_agitation_score", 0.0))
        expression = str(face_metrics.get("dominant_expression") or "neutral")
        if pose_agitation >= config.POSE_AGITATION_MILD and expression == "neutral":
            expression = "restless"

        return {
            **pose_metrics,
            **face_metrics,
            "dominant_expression": expression,
        }

    def get_latest_jpeg(self) -> Optional[bytes]:
        """Return latest annotated JPEG frame bytes for live dashboard preview."""
        with self._frame_lock:
            return self._latest_jpeg

    def _cache_preview_jpeg(self, bgr_frame: np.ndarray, metrics: Dict[str, Any]) -> None:
        try:
            preview = bgr_frame.copy()
            h, w = preview.shape[:2]
            if w > 640:
                scale = 640.0 / w
                preview = cv2.resize(preview, (640, int(h * scale)))
                h, w = preview.shape[:2]

            # Draw pose skeleton overlay when MediaPipe PoseLandmarker detected a person
            if self._latest_pose_landmarks is not None:
                lms = self._latest_pose_landmarks
                for a, b in POSE_CONNECTIONS:
                    if a < len(lms) and b < len(lms):
                        va = getattr(lms[a], "visibility", 1.0)
                        vb = getattr(lms[b], "visibility", 1.0)
                        if va > 0.5 and vb > 0.5:
                            p1 = (int(lms[a].x * w), int(lms[a].y * h))
                            p2 = (int(lms[b].x * w), int(lms[b].y * h))
                            cv2.line(preview, p1, p2, (52, 211, 153), 2)
                for idx in JOINTS:
                    if idx < len(lms) and getattr(lms[idx], "visibility", 1.0) > 0.5:
                        cv2.circle(preview, (int(lms[idx].x * w), int(lms[idx].y * h)), 4, (34, 211, 238), -1)

            if self._haar_face is not None:
                gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
                faces = self._haar_face.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(48, 48))
                for (fx, fy, fw, fh) in faces[:2]:
                    cv2.rectangle(preview, (fx, fy), (fx + fw, fy + fh), (34, 211, 238), 2)
                    cv2.putText(
                        preview,
                        f"FACE ({metrics.get('emotion_label', 'neutral')})",
                        (fx, max(18, fy - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (34, 211, 238),
                        1,
                        cv2.LINE_AA,
                    )

            line1 = (
                f"Posture: {metrics.get('posture_label', 'UNKNOWN')} ({metrics.get('movement_status', 'NORMAL')}) | "
                f"Pose: {metrics.get('pose_agitation_score', 0.0):.2f}"
            )
            line2 = (
                f"Emotion: {metrics.get('emotion_label', 'neutral')} | "
                f"Expr: {metrics.get('dominant_expression')} | "
                f"Face: {metrics.get('face_distress_score', 0.0):.2f}"
            )
            cv2.rectangle(preview, (8, 8), (min(preview.shape[1] - 8, 620), 62), (15, 23, 42), -1)
            cv2.putText(preview, line1, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (52, 211, 153), 1, cv2.LINE_AA)
            cv2.putText(preview, line2, (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (34, 211, 238), 1, cv2.LINE_AA)
            ok, encoded = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok:
                with self._frame_lock:
                    self._latest_jpeg = encoded.tobytes()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Pose & Posture (HealzU_movement + MediaPipe PoseLandmarker -> OpenCV fallback)
    # ------------------------------------------------------------------
    def _compute_pose_metrics(self, bgr_frame: np.ndarray) -> Dict[str, Any]:
        now = time.time()
        self._latest_pose_landmarks = None
        if self._pose_landmarker is not None and mp is not None:
            try:
                rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = self._pose_landmarker.detect(mp_img)
                if result.pose_landmarks:
                    landmarks = result.pose_landmarks[0]
                    self._latest_pose_landmarks = landmarks
                    return self._movement_tracker.update(landmarks, now=now)
            except Exception as exc:
                logger.debug("PoseLandmarker frame error: %s", exc)

        # OpenCV optical/frame-diff motion energy fallback
        gray = cv2.cvtColor(cv2.resize(bgr_frame, (160, 120)), cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        score = 0.0
        movement_status = "STILL"
        if self._prev_gray_frame is not None:
            diff = cv2.absdiff(self._prev_gray_frame, gray)
            motion_ratio = float(np.mean(diff > 18))
            score = min(1.0, max(0.0, motion_ratio * 4.5))
            if score >= 0.45:
                movement_status = "SUDDEN"
            elif score >= 0.12:
                movement_status = "NORMAL"
        self._prev_gray_frame = gray
        return {
            "pose_agitation_score": round(score, 3),
            "posture_label": "UNKNOWN",
            "movement_status": movement_status,
            "movement_score": round(score, 5),
            "torso_angle": None,
            "knee_angle": None,
        }

    # ------------------------------------------------------------------
    # Face, Emotion, Fatigue, Gaze & Head Pose (healzu_proj + 52 blendshapes)
    # ------------------------------------------------------------------
    def _compute_face_metrics(self, bgr_frame: np.ndarray) -> Dict[str, Any]:
        # 1. Explicit custom override if configured via env
        if (config.FACE_MODEL_MODULE.strip() or config.FACE_MODEL_ENDPOINT_URL.strip()) and self.face_adapter.is_active:
            custom_pred = self.face_adapter.predict(bgr_frame)
            if custom_pred is not None:
                score_f, expr = custom_pred
                return {
                    "face_distress_score": round(score_f, 3),
                    "dominant_expression": expr,
                    "emotion_label": "pain_distress" if score_f >= 0.55 else expr,
                }

        # 2. Integrated MediaPipe FaceLandmarker + healzu_proj geometric/fatigue/gaze/head-pose analyzer
        if self._face_landmarker is not None and mp is not None:
            try:
                rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = self._face_landmarker.detect(mp_img)
                if result.face_landmarks:
                    blend_map = None
                    if getattr(result, "face_blendshapes", None):
                        blend_map = {b.category_name: float(b.score) for b in result.face_blendshapes[0]}
                    return self._face_analyzer.analyze(
                        result.face_landmarks[0],
                        bgr_frame.shape,
                        blendshapes=blend_map,
                    )
            except Exception as exc:
                logger.debug("FaceLandmarker frame error: %s", exc)

        # Fallback if face model is absent or face occluded
        return {
            "face_distress_score": 0.0,
            "dominant_expression": "neutral",
            "emotion_label": "neutral",
        }

    @staticmethod
    def _score_blendshapes(b: Dict[str, float]) -> Tuple[float, str]:
        """
        Translate MediaPipe's 52 facial blendshapes into a pain/grimace distress score
        and discrete expression label: neutral | grimace_pain | vocalizing | restless.
        """
        brow_furrow = 0.5 * (b.get("browDownLeft", 0.0) + b.get("browDownRight", 0.0))
        nose_sneer = 0.5 * (b.get("noseSneerLeft", 0.0) + b.get("noseSneerRight", 0.0))
        eye_squint = 0.5 * (b.get("eyeSquintLeft", 0.0) + b.get("eyeSquintRight", 0.0))
        mouth_frown = 0.5 * (b.get("mouthFrownLeft", 0.0) + b.get("mouthFrownRight", 0.0))
        mouth_stretch = 0.5 * (b.get("mouthStretchLeft", 0.0) + b.get("mouthStretchRight", 0.0))
        jaw_open = b.get("jawOpen", 0.0)

        # Prkachin-Solomon pain action unit proxy over blendshapes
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


def meta_fps_safe(meta: Dict[str, Any]) -> float:
    return float(meta.get("fps") or 0.0)
