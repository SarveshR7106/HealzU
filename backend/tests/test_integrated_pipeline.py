"""
Integration tests covering all 4 merged ML subsystems in HealzU:
1. Posture & Movement (`models.posture_movement`)
2. Face, Emotion, Blink/Fatigue, Gaze & Head Pose (`models.face_analytics`)
3. Audio Distress & Whimpering Classifier (`models.audio_distress`)
4. Health Monitor Sensor Anomaly ML (`services.sensor_anomaly_service`)
5. Unified Flask REST API endpoints (`/api/health`, `/api/sensor`, `/api/telemetry/audio`,
   `/api/audio/simulate_sample`, `/api/telemetry/vision`, `/api/simulate/step`)
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _make_pose_landmarks(lying: bool = False) -> list:
    lms = [SimpleNamespace(x=0.5, y=0.5, visibility=0.95) for _ in range(33)]
    if lying:
        # Horizontal torso (shoulders at x=0.2, hips at x=0.6)
        lms[11] = SimpleNamespace(x=0.20, y=0.50, visibility=0.95)
        lms[12] = SimpleNamespace(x=0.20, y=0.52, visibility=0.95)
        lms[23] = SimpleNamespace(x=0.60, y=0.50, visibility=0.95)
        lms[24] = SimpleNamespace(x=0.60, y=0.52, visibility=0.95)
        lms[25] = SimpleNamespace(x=0.75, y=0.50, visibility=0.95)
        lms[26] = SimpleNamespace(x=0.75, y=0.52, visibility=0.95)
        lms[27] = SimpleNamespace(x=0.90, y=0.50, visibility=0.95)
        lms[28] = SimpleNamespace(x=0.90, y=0.52, visibility=0.95)
    else:
        # Sitting: upright torso + bent knees
        lms[11] = SimpleNamespace(x=0.45, y=0.20, visibility=0.95)
        lms[12] = SimpleNamespace(x=0.55, y=0.20, visibility=0.95)
        lms[23] = SimpleNamespace(x=0.45, y=0.55, visibility=0.95)
        lms[24] = SimpleNamespace(x=0.55, y=0.55, visibility=0.95)
        lms[25] = SimpleNamespace(x=0.65, y=0.60, visibility=0.95)
        lms[26] = SimpleNamespace(x=0.70, y=0.60, visibility=0.95)
        lms[27] = SimpleNamespace(x=0.65, y=0.90, visibility=0.95)
        lms[28] = SimpleNamespace(x=0.70, y=0.90, visibility=0.95)
    return lms


class TestIntegratedHealzU(unittest.TestCase):
    def test_posture_and_movement_classifier(self) -> None:
        from models.posture_movement import MovementTracker, classify_posture

        posture_lying, metrics_lying = classify_posture(_make_pose_landmarks(lying=True))
        self.assertEqual(posture_lying, "LYING DOWN")
        self.assertGreater(metrics_lying["torso_angle"], 55.0)

        posture_sitting, metrics_sitting = classify_posture(_make_pose_landmarks(lying=False))
        self.assertEqual(posture_sitting, "SITTING")
        self.assertLess(metrics_sitting["knee_angle"], 140.0)

        tracker = MovementTracker()
        out = tracker.update(_make_pose_landmarks(lying=True))
        self.assertEqual(out["posture_label"], "LYING DOWN")
        self.assertIn("pose_agitation_score", out)

    def test_face_emotion_blendshapes_and_geometry(self) -> None:
        from models.face_analytics import FaceEmotionAnalyzer

        analyzer = FaceEmotionAnalyzer()
        # Minimal 478 synthetic landmarks centered in frame
        lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
        lms[1] = SimpleNamespace(x=0.50, y=0.52, z=0.0)
        lms[10] = SimpleNamespace(x=0.50, y=0.25, z=0.0)
        lms[152] = SimpleNamespace(x=0.50, y=0.80, z=0.0)
        lms[33] = SimpleNamespace(x=0.40, y=0.42, z=0.0)
        lms[133] = SimpleNamespace(x=0.45, y=0.42, z=0.0)
        lms[263] = SimpleNamespace(x=0.60, y=0.42, z=0.0)
        lms[362] = SimpleNamespace(x=0.55, y=0.42, z=0.0)
        lms[61] = SimpleNamespace(x=0.44, y=0.65, z=0.0)
        lms[291] = SimpleNamespace(x=0.56, y=0.65, z=0.0)
        lms[234] = SimpleNamespace(x=0.32, y=0.50, z=0.0)
        lms[454] = SimpleNamespace(x=0.68, y=0.50, z=0.0)

        blendshapes = {
            "browDownLeft": 0.75,
            "browDownRight": 0.72,
            "eyeSquintLeft": 0.65,
            "eyeSquintRight": 0.65,
            "noseSneerLeft": 0.55,
            "noseSneerRight": 0.55,
            "mouthFrownLeft": 0.60,
            "mouthFrownRight": 0.60,
        }
        res = analyzer.analyze(lms, (480, 640, 3), blendshapes=blendshapes)
        self.assertGreater(res["face_distress_score"], 0.45)
        self.assertEqual(res["dominant_expression"], "grimace_pain")
        self.assertEqual(res["emotion_label"], "pain_distress")

    def test_audio_distress_classifier(self) -> None:
        from models.audio_distress import AudioDistressService

        svc = AudioDistressService()
        sr = 16000
        t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
        whimper_sig = 0.24 * (0.6 + 0.4 * np.sin(2.0 * np.pi * 3.5 * t)) * np.sin(2.0 * np.pi * 780.0 * t)
        obs = svc.analyze_samples("test_p", whimper_sig, sample_rate=sr)
        self.assertIsNotNone(obs)
        self.assertEqual(obs["event_class"], "distress_vocalization")
        self.assertIn(obs["tag"], ("whimper", "cry", "moan", "distress_call"))

    def test_sensor_anomaly_service(self) -> None:
        from services.sensor_anomaly_service import SensorAnomalyService

        svc = SensorAnomalyService()
        self.assertGreaterEqual(len(svc.loaded_models), 3)

        anomaly = svc.analyze_packet(
            "test_p",
            {
                "bpm": 122.0,
                "spo2": 89.5,
                "bpm_valid": 1,
                "spo2_valid": 1,
                "ax": 5.2,
                "ay": 2.0,
                "az": 12.1,
                "gx": 180.0,
                "gy": 40.0,
                "gz": 25.0,
                "mic_rms": 220.0,
            },
        )
        self.assertTrue(anomaly["sensor_anomaly_detected"])
        self.assertEqual(anomaly["physiological_state"], "low_spo2_indication")
        self.assertGreater(anomaly["sensor_anomaly_score"], 0.4)

    def test_flask_api_integrated_endpoints(self) -> None:
        import os
        os.environ["ESP32_CAM_STREAM_URL"] = "http://127.0.0.1:19999/unavailable"
        import config
        from app import create_app

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            orig_tel = config.TELEMETRY_LOG_DIR
            orig_rep = config.REPORTS_LOG_DIR
            config.TELEMETRY_LOG_DIR = tmp_path
            config.REPORTS_LOG_DIR = tmp_path / "reports"
            config.REPORTS_LOG_DIR.mkdir(parents=True, exist_ok=True)
            orig_cam = config.ESP32_CAM_STREAM_URL
            config.ESP32_CAM_STREAM_URL = "http://127.0.0.1:19999/unavailable"

            app, _ = create_app()
            ext = app.extensions["healzu"]
            ext["vision_engine"].stop()
            ext["summary_scheduler"].stop()
            client = app.test_client()

            try:
                h_resp = client.get("/api/health")
                self.assertEqual(h_resp.status_code, 200)
                h_data = h_resp.get_json()
                self.assertTrue(h_data["models_status"]["pose_task_present"])
                self.assertTrue(h_data["models_status"]["face_task_present"])
                self.assertTrue(h_data["models_status"]["yamnet_present"])
                self.assertGreaterEqual(len(h_data["models_status"]["sensor_anomaly_models"]), 3)

                s_resp = client.post(
                    "/api/sensor",
                    json={"patient_id": "patient_001", "bpm": 118, "spo2": 90.5, "accel_jerk": 2.8, "audio_rms": 0.35},
                )
                self.assertEqual(s_resp.status_code, 200)
                s_data = s_resp.get_json()
                self.assertTrue(s_data["sensor_anomaly"]["sensor_anomaly_detected"])

                a_resp = client.post("/api/audio/simulate_sample", json={"patient_id": "patient_001", "kind": "whimper"})
                self.assertEqual(a_resp.status_code, 200)
                a_data = a_resp.get_json()
                self.assertIn(a_data["fused"]["audio_event_class"], ("distress_vocalization", "normal_speech", "uncertain"))

                sim_resp = client.post("/api/simulate/step", json={"patient_id": "patient_001", "scenario": "whimper_distress"})
                self.assertEqual(sim_resp.status_code, 200)
                sim_data = sim_resp.get_json()
                self.assertEqual(sim_data["fused"]["posture_label"], "LYING DOWN")
                self.assertIn(sim_data["fused"]["distress_state"], ("MILD_DISCOMFORT", "DISTRESS_HIGH"))
            finally:
                ext["csv_logger"].stop()
                config.TELEMETRY_LOG_DIR = orig_tel
                config.REPORTS_LOG_DIR = orig_rep
                config.ESP32_CAM_STREAM_URL = orig_cam


if __name__ == "__main__":
    unittest.main()
