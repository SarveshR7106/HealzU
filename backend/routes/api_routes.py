"""
REST API routes for HealzU backend (Pure CSV/JSON storage, zero DB latency).

Endpoints:
    GET  /api/health
    GET  /api/video_feed
    GET  /api/telemetry/live
    POST /api/telemetry/wearable
    POST /api/telemetry/vision
    POST /api/simulate/step
    GET  /api/history
    POST /api/sync/now
    GET  /api/reports
    POST /api/reports/generate
    POST /api/chat
    POST /api/alerts/<alert_id>/feedback
    GET  /api/patient/<patient_id>/baseline
    PUT  /api/patient/<patient_id>/baseline
"""

from __future__ import annotations

import io
import logging
import os
import random
import time
import wave
from datetime import datetime, timezone

import numpy as np
from flask import Blueprint, Response, jsonify, request

import config
from core.csv_logger import CSVLogger
from core.fusion_engine import FusionEngine
from core.local_store import LocalStore
from core.state_manager import StateManager
from routes.socket_events import SocketGateway
from services.adaption_service import AdaptionService
from services.elevenlabs_service import ElevenLabsService
from services.gemini_service import GeminiService
from services.sensor_anomaly_service import SensorAnomalyService
from workers.audio_processor import AudioProcessor
from workers.sensor_ingestor import SensorIngestor
from workers.summary_scheduler import SummaryScheduler
from workers.vision_engine import VisionEngine

logger = logging.getLogger("healzu.api")


def create_api_blueprint(
    state_manager: StateManager,
    csv_logger: CSVLogger,
    local_store: LocalStore,
    sensor_ingestor: SensorIngestor,
    fusion_engine: FusionEngine,
    vision_engine: VisionEngine,
    audio_processor: AudioProcessor,
    sensor_anomaly_service: SensorAnomalyService,
    summary_scheduler: SummaryScheduler,
    adaption_service: AdaptionService,
    gemini_service: GeminiService,
    elevenlabs_service: ElevenLabsService,
    socket_gateway: SocketGateway,
) -> Blueprint:
    api = Blueprint("api", __name__, url_prefix="/api")

    @api.route("/health", methods=["GET"])
    def health_check():
        pid = request.args.get("patient_id") or config.DEFAULT_PATIENT_ID
        quality = state_manager.get_signal_quality(pid)
        cam_meta = state_manager.get_camera_meta()
        return jsonify(
            {
                "status": "ok",
                "service": "healzu-integrated-backend",
                "storage_mode": "csv_local",
                "csv_storage_ready": True,
                "patient_id": pid,
                "flask_server_url": config.FLASK_SERVER_URL,
                "esp32_cam_stream_url": config.ESP32_CAM_STREAM_URL,
                "sync_interval_minutes": config.SUMMARY_SYNC_INTERVAL_MINUTES,
                "report_interval_hours": config.REPORT_INTERVAL_HOURS,
                "adaption_mode": adaption_service.backend_mode,
                "elevenlabs_enabled": elevenlabs_service.is_enabled,
                "models_status": {
                    "vision_backend": cam_meta.get("backend", "initializing"),
                    "pose_task_present": os.path.isfile(config.MEDIAPIPE_POSE_MODEL),
                    "face_task_present": os.path.isfile(config.MEDIAPIPE_FACE_MODEL),
                    "audio_backend": audio_processor.backend_mode,
                    "yamnet_present": (config.MODELS_DIR / "yamnet.tflite").is_file(),
                    "sensor_anomaly_models": sensor_anomaly_service.loaded_models,
                },
                "signal_quality": quality,
                "camera": cam_meta,
            }
        )

    @api.route("/video_feed", methods=["GET"])
    def video_feed():
        """Stream MJPEG frames from VisionEngine (webcam 0 or ESP32-CAM) to the dashboard."""
        def _generate():
            while True:
                jpeg = vision_engine.get_latest_jpeg()
                if jpeg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
                time.sleep(0.1)

        return Response(_generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @api.route("/telemetry/live", methods=["GET"])
    def get_live_telemetry():
        pid = request.args.get("patient_id") or config.DEFAULT_PATIENT_ID
        limit = int(request.args.get("limit", "60"))
        return jsonify(
            {
                "patient_id": pid,
                "window": state_manager.get_window_snapshots(pid, limit=limit),
                "quality": state_manager.get_signal_quality(pid),
                "camera": state_manager.get_camera_meta(),
                "baseline": state_manager.get_baseline(pid),
                "recent_alerts": state_manager.get_recent_alerts(pid, limit=15),
            }
        )

    @api.route("/telemetry/wearable", methods=["POST"])
    def ingest_wearable():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON body"}), 400
        fused = sensor_ingestor.ingest_wearable_payload(payload)
        return jsonify({"status": "ingested", "fused": fused}), 200

    @api.route("/sensor", methods=["POST"])
    def ingest_health_monitor_sensor():
        """
        Health Monitor compatible endpoint (`POST /api/sensor`).
        Accepts 19-feature ESP32 sensor packets, runs Health Monitor ML anomaly
        detection + HealzU multimodal fusion, and returns both formats.
        """
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"status": "error", "message": "Expected a JSON object"}), 400
        pid = str(payload.get("patient_id") or config.DEFAULT_PATIENT_ID)
        fused = sensor_ingestor.ingest_wearable_payload(payload)
        anomaly = state_manager.get_latest_modalities(pid).get("sensor_anomaly", {})
        return jsonify(
            {
                "status": "success",
                "message": "Sensor data logged and classified",
                "timestamp": fused.get("timestamp"),
                "predictions": anomaly.get("predictions", {}),
                "sensor_anomaly": anomaly,
                "fused": fused,
            }
        ), 200

    @api.route("/telemetry/audio", methods=["POST"])
    def ingest_audio():
        """
        Ingest raw audio (JSON `audio_samples` / `audio_pcm_b64` OR multipart `.wav` file)
        and run the integrated YAMNet/DSP audio distress classifier.
        """
        pid = config.DEFAULT_PATIENT_ID
        if "file" in request.files:
            file_storage = request.files["file"]
            pid = str(request.form.get("patient_id") or pid)
            raw_bytes = file_storage.read()
            try:
                with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                    sr = wf.getframerate()
                    n_channels = wf.getnchannels()
                    sampwidth = wf.getsampwidth()
                    frames = wf.readframes(wf.getnframes())
                if sampwidth == 2:
                    arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                elif sampwidth == 1:
                    arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
                else:
                    return jsonify({"error": f"Unsupported WAV sample width: {sampwidth}"}), 400
                if n_channels > 1:
                    arr = arr.reshape(-1, n_channels).mean(axis=1)
            except Exception as exc:
                return jsonify({"error": f"Invalid WAV file: {exc}"}), 400
            audio_meta = audio_processor.process_audio(
                patient_id=pid,
                audio_rms=None,
                audio_samples=arr.tolist(),
                sample_rate=sr,
            )
        else:
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                return jsonify({"error": "Invalid JSON body or missing WAV file"}), 400
            pid = str(payload.get("patient_id") or pid)
            audio_meta = audio_processor.process_audio(
                patient_id=pid,
                audio_rms=payload.get("audio_rms"),
                audio_samples=payload.get("audio_samples"),
                audio_pcm_b64=payload.get("audio_pcm_b64"),
                sample_rate=int(payload.get("sample_rate") or payload.get("audio_sample_rate") or 16000),
            )

        fused = fusion_engine.evaluate_and_fuse(pid)
        return jsonify({"status": "ingested", "audio": audio_meta, "fused": fused}), 200

    @api.route("/audio/simulate_sample", methods=["POST"])
    def simulate_audio_sample():
        """Generate a synthetic 1-second test waveform and run AudioDistressService on it."""
        body = request.get_json(silent=True) or {}
        pid = str(body.get("patient_id") or config.DEFAULT_PATIENT_ID)
        kind = str(body.get("kind") or "whimper").lower()
        sr = 16000
        t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)

        if kind == "whimper":
            # Modulated 780 Hz + harmonic whimpering envelope
            env = 0.24 * (0.6 + 0.4 * np.sin(2.0 * np.pi * 3.5 * t))
            samples = env * (0.7 * np.sin(2.0 * np.pi * 780.0 * t) + 0.3 * np.sin(2.0 * np.pi * 1560.0 * t))
        elif kind == "cry":
            env = 0.45 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 5.0 * t))
            samples = env * (0.65 * np.sin(2.0 * np.pi * 1250.0 * t) + 0.35 * np.sin(2.0 * np.pi * 2500.0 * t))
        elif kind == "labored_breathing":
            rng = np.random.default_rng(42)
            noise = rng.normal(0.0, 0.14, size=sr).astype(np.float32)
            breath_env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 1.2 * t)
            samples = noise * breath_env
        elif kind == "speech":
            samples = 0.09 * (np.sin(2.0 * np.pi * 210.0 * t) + 0.5 * np.sin(2.0 * np.pi * 420.0 * t))
        else:
            samples = np.zeros(sr, dtype=np.float32)

        audio_meta = audio_processor.process_audio(
            patient_id=pid,
            audio_rms=None,
            audio_samples=samples.tolist(),
            sample_rate=sr,
        )
        fused = fusion_engine.evaluate_and_fuse(pid)
        return jsonify({"status": "simulated_audio", "kind": kind, "audio": audio_meta, "fused": fused}), 200

    @api.route("/telemetry/vision", methods=["POST"])
    def ingest_vision():
        """
        Direct HTTP push endpoint for external face/posture models
        or software camera simulator.
        """
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON body"}), 400

        pid = str(payload.get("patient_id") or config.DEFAULT_PATIENT_ID)
        pose_score = payload.get("pose_agitation_score")
        face_score = payload.get("face_distress_score")
        expression = str(payload.get("dominant_expression") or "neutral")

        vision_sample = {
            "pose_agitation_score": max(0.0, min(1.0, float(pose_score))) if pose_score is not None else 0.0,
            "face_distress_score": max(0.0, min(1.0, float(face_score))) if face_score is not None else 0.0,
            "dominant_expression": expression,
            "posture_label": str(payload.get("posture_label") or "UNKNOWN"),
            "movement_status": str(payload.get("movement_status") or "NORMAL"),
            "torso_angle": payload.get("torso_angle"),
            "knee_angle": payload.get("knee_angle"),
            "emotion_label": str(payload.get("emotion_label") or expression),
            "fatigue_score": payload.get("fatigue_score"),
            "perclos": payload.get("perclos"),
            "ear": payload.get("ear"),
            "microsleep_count": payload.get("microsleep_count", 0),
            "gaze_direction": str(payload.get("gaze_direction") or "CENTER"),
            "attention_score": payload.get("attention_score"),
            "head_direction": str(payload.get("head_direction") or "CENTER"),
            "head_motion": payload.get("head_motion"),
        }
        state_manager.update_vision(pid, vision_sample)
        meta = state_manager.set_camera_meta(
            connected=True,
            last_frame_epoch=time.time(),
            last_error=None,
            backend=str(payload.get("model_source") or "external_vision_model"),
            dominant_expression=expression,
        )
        socket_gateway.emit_camera_status(meta)

        if payload.get("trigger_fusion", True):
            fused = fusion_engine.evaluate_and_fuse(pid)
            return jsonify({"status": "ingested", "vision": vision_sample, "fused": fused}), 200
        return jsonify({"status": "ingested", "vision": vision_sample}), 200

    @api.route("/simulate/step", methods=["POST"])
    def simulate_step():
        """
        Software-only simulation tick exercising ALL 4 integrated ML pipelines without hardware.
        """
        body = request.get_json(silent=True) or {}
        pid = str(body.get("patient_id") or config.DEFAULT_PATIENT_ID)
        scenario = str(body.get("scenario") or "normal").lower()

        profiles = {
            "normal": {
                "wearable": {
                    "bpm": 74 + random.uniform(-2, 3),
                    "spo2": 98.0,
                    "accel_jerk": 0.14 + random.uniform(0, 0.08),
                    "audio_rms": 0.035,
                    "ax": 0.1,
                    "ay": 0.0,
                    "az": 9.81,
                    "gx": 1.0,
                    "gy": 0.5,
                    "gz": 0.2,
                },
                "vision": {
                    "pose_agitation_score": 0.12,
                    "posture_label": "LYING DOWN",
                    "movement_status": "STILL",
                    "torso_angle": 74.2,
                    "knee_angle": 168.0,
                    "face_distress_score": 0.09,
                    "dominant_expression": "neutral",
                    "emotion_label": "neutral",
                    "fatigue_score": 12.0,
                    "perclos": 4.2,
                    "ear": 0.295,
                    "microsleep_count": 0,
                    "gaze_direction": "CENTER",
                    "attention_score": 92.0,
                    "head_direction": "CENTER",
                    "head_motion": 1.2,
                },
                "audio_kind": None,
            },
            "mild_discomfort": {
                "wearable": {
                    "bpm": 93 + random.uniform(-2, 3),
                    "spo2": 95.0,
                    "accel_jerk": 1.45 + random.uniform(0, 0.2),
                    "audio_rms": 0.21,
                    "ax": 1.4,
                    "ay": 0.5,
                    "az": 9.7,
                    "gx": 38.0,
                    "gy": 12.0,
                    "gz": 8.0,
                },
                "vision": {
                    "pose_agitation_score": 0.52,
                    "posture_label": "SITTING",
                    "movement_status": "NORMAL",
                    "torso_angle": 24.5,
                    "knee_angle": 108.0,
                    "face_distress_score": 0.48,
                    "dominant_expression": "restless",
                    "emotion_label": "anxious_tense",
                    "fatigue_score": 38.0,
                    "perclos": 14.5,
                    "ear": 0.245,
                    "microsleep_count": 0,
                    "gaze_direction": "LEFT",
                    "attention_score": 61.0,
                    "head_direction": "LEFT",
                    "head_motion": 9.4,
                },
                "audio_kind": "whimper",
            },
            "distress_high": {
                "wearable": {
                    "bpm": 114 + random.uniform(-2, 4),
                    "spo2": 91.5,
                    "accel_jerk": 2.95 + random.uniform(0, 0.3),
                    "audio_rms": 0.42,
                    "ax": 4.8,
                    "ay": 1.9,
                    "az": 11.4,
                    "gx": 165.0,
                    "gy": 42.0,
                    "gz": 30.0,
                },
                "vision": {
                    "pose_agitation_score": 0.84,
                    "posture_label": "LYING DOWN",
                    "movement_status": "SUDDEN",
                    "torso_angle": 66.0,
                    "knee_angle": 122.0,
                    "face_distress_score": 0.78,
                    "dominant_expression": "grimace_pain",
                    "emotion_label": "pain_distress",
                    "fatigue_score": 68.0,
                    "perclos": 28.0,
                    "ear": 0.185,
                    "microsleep_count": 1,
                    "gaze_direction": "UP",
                    "attention_score": 34.0,
                    "head_direction": "UP",
                    "head_motion": 19.6,
                },
                "audio_kind": "cry",
            },
            "whimper_distress": {
                "wearable": {
                    "bpm": 104 + random.uniform(-2, 3),
                    "spo2": 93.2,
                    "accel_jerk": 1.85,
                    "audio_rms": 0.27,
                },
                "vision": {
                    "pose_agitation_score": 0.58,
                    "posture_label": "LYING DOWN",
                    "movement_status": "NORMAL",
                    "torso_angle": 70.0,
                    "knee_angle": 136.0,
                    "face_distress_score": 0.64,
                    "dominant_expression": "vocalizing",
                    "emotion_label": "distress_vocalizing",
                    "fatigue_score": 52.0,
                    "perclos": 19.0,
                    "ear": 0.215,
                    "microsleep_count": 0,
                    "gaze_direction": "CENTER",
                    "attention_score": 55.0,
                    "head_direction": "DOWN",
                    "head_motion": 7.8,
                },
                "audio_kind": "whimper",
            },
            "sensor_anomaly": {
                "wearable": {
                    "bpm": 124.0,
                    "spo2": 89.2,
                    "accel_jerk": 3.4,
                    "audio_rms": 0.36,
                    "ax": 5.2,
                    "ay": 2.4,
                    "az": 12.1,
                    "gx": 180.0,
                    "gy": 60.0,
                    "gz": 40.0,
                    "mic_rms": 220.0,
                },
                "vision": {
                    "pose_agitation_score": 0.68,
                    "posture_label": "SITTING",
                    "movement_status": "SUDDEN",
                    "torso_angle": 29.0,
                    "knee_angle": 98.0,
                    "face_distress_score": 0.62,
                    "dominant_expression": "grimace_pain",
                    "emotion_label": "pain_distress",
                    "fatigue_score": 58.0,
                    "perclos": 22.0,
                    "ear": 0.205,
                    "microsleep_count": 0,
                    "gaze_direction": "DOWN",
                    "attention_score": 45.0,
                    "head_direction": "DOWN",
                    "head_motion": 14.2,
                },
                "audio_kind": "labored_breathing",
            },
            "missing_camera": {
                "wearable": {"bpm": 98 + random.uniform(-2, 3), "spo2": 94.0, "accel_jerk": 1.9, "audio_rms": 0.26},
                "vision": None,
                "audio_kind": "whimper",
            },
            "missing_wearable": {
                "wearable": None,
                "vision": {
                    "pose_agitation_score": 0.76,
                    "posture_label": "SITTING",
                    "movement_status": "SUDDEN",
                    "torso_angle": 28.0,
                    "knee_angle": 102.0,
                    "face_distress_score": 0.72,
                    "dominant_expression": "grimace_pain",
                    "emotion_label": "pain_distress",
                    "fatigue_score": 60.0,
                    "perclos": 24.0,
                    "ear": 0.195,
                    "microsleep_count": 1,
                    "gaze_direction": "RIGHT",
                    "attention_score": 40.0,
                    "head_direction": "RIGHT",
                    "head_motion": 16.5,
                },
                "audio_kind": None,
            },
        }
        chosen = profiles.get(scenario, profiles["normal"])

        if chosen["vision"] is not None:
            state_manager.update_vision(pid, chosen["vision"])
            meta = state_manager.set_camera_meta(
                connected=True,
                fps=12.0,
                last_frame_epoch=time.time(),
                last_error=None,
                backend="software_simulator",
                dominant_expression=chosen["vision"]["dominant_expression"],
            )
            socket_gateway.emit_camera_status(meta)
        else:
            meta = state_manager.set_camera_meta(
                connected=False,
                fps=0.0,
                last_frame_epoch=0.0,
                last_error="Simulated ESP32-CAM offline",
            )
            socket_gateway.emit_camera_status(meta)

        if chosen.get("audio_kind"):
            sr = 16000
            t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
            ak = chosen["audio_kind"]
            if ak == "whimper":
                samples = 0.24 * (0.6 + 0.4 * np.sin(2.0 * np.pi * 3.5 * t)) * np.sin(2.0 * np.pi * 780.0 * t)
            elif ak == "cry":
                samples = 0.45 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 5.0 * t)) * np.sin(2.0 * np.pi * 1250.0 * t)
            else:
                rng = np.random.default_rng(7)
                samples = rng.normal(0.0, 0.14, size=sr).astype(np.float32)
            audio_processor.process_audio(pid, audio_rms=None, audio_samples=samples.tolist(), sample_rate=sr)

        if chosen["wearable"] is not None:
            fused = sensor_ingestor.ingest_wearable_payload({"patient_id": pid, **chosen["wearable"]})
        else:
            fused = fusion_engine.evaluate_and_fuse(pid)

        return jsonify({"status": "simulated", "scenario": scenario, "fused": fused}), 200

    @api.route("/history", methods=["GET"])
    def get_history():
        pid = request.args.get("patient_id") or config.DEFAULT_PATIENT_ID
        hours = int(request.args.get("hours", "24"))
        statuses = local_store.get_5min_statuses(pid, hours=hours, limit=288)
        actions = local_store.get_alert_actions(pid, hours=hours, limit=50)
        if not actions:
            actions = state_manager.get_recent_alerts(pid, limit=25)
        return jsonify(
            {
                "patient_id": pid,
                "storage_mode": "csv_local",
                "statuses": statuses,
                "actions": actions,
            }
        )

    @api.route("/sync/now", methods=["POST"])
    def trigger_manual_sync():
        body = request.get_json(silent=True) or {}
        pid = str(body.get("patient_id") or config.DEFAULT_PATIENT_ID)
        csv_logger.flush_now()
        summary = summary_scheduler.sync_patient_window(pid, minutes=config.SUMMARY_SYNC_INTERVAL_MINUTES)
        return jsonify({"status": "synced", "summary": summary})

    @api.route("/reports", methods=["GET"])
    def list_reports():
        pid = request.args.get("patient_id") or config.DEFAULT_PATIENT_ID
        reports = local_store.get_reports(pid, limit=20)
        return jsonify(
            {
                "patient_id": pid,
                "storage_mode": "csv_local",
                "reports": reports,
            }
        )

    @api.route("/reports/generate", methods=["POST"])
    def generate_report_now():
        body = request.get_json(silent=True) or {}
        pid = str(body.get("patient_id") or config.DEFAULT_PATIENT_ID)
        hours = int(body.get("hours") or config.REPORT_INTERVAL_HOURS)
        report = summary_scheduler.generate_periodic_report_for_patient(pid, hours=hours)
        if report is None:
            return jsonify({"error": "Report generation failed"}), 500
        return jsonify({"status": "generated", "report": report})

    @api.route("/chat", methods=["POST"])
    def caregiver_chat():
        body = request.get_json(silent=True) or {}
        pid = str(body.get("patient_id") or config.DEFAULT_PATIENT_ID)
        question = str(body.get("question") or "").strip()
        if not question:
            return jsonify({"error": "question is required"}), 400

        history_rows = list(reversed(local_store.get_5min_statuses(pid, hours=24, limit=120)))
        recent_actions = local_store.get_alert_actions(pid, hours=24, limit=25)
        reports = local_store.get_reports(pid, limit=5)

        answer = gemini_service.answer_caregiver_question(
            patient_id=pid,
            question=question,
            history_rows=history_rows,
            reports=reports,
            recent_actions=recent_actions,
        )
        return jsonify(
            {
                "patient_id": pid,
                "question": question,
                "answer": answer,
                "grounded_windows": len(history_rows),
            }
        )

    @api.route("/alerts/<alert_id>/feedback", methods=["POST"])
    def submit_alert_feedback(alert_id: str):
        body = request.get_json(silent=True) or {}
        feedback = str(body.get("feedback") or "").lower().strip()
        note = body.get("note")
        if feedback not in ("confirmed", "dismissed"):
            return jsonify({"error": "feedback must be 'confirmed' or 'dismissed'"}), 400

        updated_ram = state_manager.update_alert_feedback(alert_id, feedback, note)
        patient_id = (updated_ram or {}).get("patient_id") or str(body.get("patient_id") or config.DEFAULT_PATIENT_ID)
        alert_ts = (updated_ram or {}).get("timestamp")

        updated_alert_csv = local_store.update_alert_action_feedback(alert_id, patient_id, feedback, note)
        if updated_alert_csv and updated_alert_csv.get("triggered_at"):
            alert_ts = updated_alert_csv["triggered_at"]

        csv_updated = False
        if alert_ts:
            csv_updated = csv_logger.update_caregiver_feedback(patient_id, alert_ts, feedback)

        payload = {
            "alert_id": alert_id,
            "patient_id": patient_id,
            "feedback": feedback,
            "caregiver_note": note,
            "csv_updated": csv_updated,
            "alert_log_updated": updated_alert_csv is not None,
            "responded_at": datetime.now(timezone.utc).isoformat(),
        }
        socket_gateway.emit_alert_feedback_updated(payload)
        return jsonify(payload)

    @api.route("/patient/<patient_id>/baseline", methods=["GET", "PUT"])
    def patient_baseline(patient_id: str):
        if request.method == "GET":
            return jsonify({"patient_id": patient_id, "baseline": state_manager.get_baseline(patient_id)})

        body = request.get_json(silent=True) or {}
        updated = state_manager.set_baseline(patient_id, body)
        local_store.save_baseline(patient_id, updated)
        return jsonify({"patient_id": patient_id, "baseline": updated})

    return api
