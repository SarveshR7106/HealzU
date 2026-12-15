"""
Sub-100ms RAM threshold comparator, baseline evaluator, and multimodal alert gatekeeper.

Combines Wearable ESP32 (BPM, SpO2, Accel Jerk, Audio RMS + vocalization tag) and
Mounted ESP32-CAM (Pose Agitation, Face Distress, Dominant Expression) into a unified
distress classification and triggers explainable Gemini + ElevenLabs alerts only when
sustained multimodal criteria pass cooldown and persistence gates.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import config
from core.csv_logger import CSVLogger
from core.local_store import LocalStore
from core.state_manager import StateManager

logger = logging.getLogger("healzu.fusion")


class FusionEngine:
    """Real-time multimodal fusion engine and alert gatekeeper."""

    def __init__(
        self,
        state_manager: StateManager,
        csv_logger: CSVLogger,
        local_store: LocalStore,
        adaption_service: Any,
        gemini_service: Any,
        elevenlabs_service: Any,
        emit_telemetry_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        emit_alert_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.state = state_manager
        self.csv_logger = csv_logger
        self.local_store = local_store
        self.adaption = adaption_service
        self.gemini = gemini_service
        self.elevenlabs = elevenlabs_service
        self.emit_telemetry_cb = emit_telemetry_cb
        self.emit_alert_cb = emit_alert_cb
        self._lock = threading.Lock()

    def evaluate_and_fuse(self, patient_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Fuse latest available wearable + vision + audio readings in <100ms,
        append to RAM sliding window and real-time .csv, and gatekeep alerts.
        """
        pid = patient_id or config.DEFAULT_PATIENT_ID
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()

        modalities = self.state.get_latest_modalities(pid)
        wearable = modalities["wearable"]
        vision = modalities["vision"]
        audio_tag = modalities["audio_tag"]
        sensor_anomaly = modalities.get("sensor_anomaly", {})
        quality = modalities["quality"]
        baseline = self.state.get_baseline(pid)

        bpm = self._safe_float(wearable.get("bpm"))
        spo2 = self._safe_float(wearable.get("spo2"))
        accel_jerk = self._safe_float(wearable.get("accel_jerk"))
        audio_rms = self._safe_float(wearable.get("audio_rms"))
        if audio_rms is None and audio_tag.get("rms") is not None:
            audio_rms = self._safe_float(audio_tag.get("rms"))

        pose_agitation = self._safe_float(vision.get("pose_agitation_score"))
        posture_label = str(vision.get("posture_label") or "UNKNOWN")
        movement_status = str(vision.get("movement_status") or ("NO PERSON" if not quality["camera_online"] else "NORMAL"))
        torso_angle = self._safe_float(vision.get("torso_angle"))
        knee_angle = self._safe_float(vision.get("knee_angle"))

        face_distress = self._safe_float(vision.get("face_distress_score"))
        dominant_expression = str(vision.get("dominant_expression") or "unknown")
        emotion_label = str(vision.get("emotion_label") or ("camera_offline" if not quality["camera_online"] else "neutral"))
        fatigue_score = self._safe_float(vision.get("fatigue_score"))
        perclos = self._safe_float(vision.get("perclos"))
        ear = self._safe_float(vision.get("ear"))
        microsleep_count = vision.get("microsleep_count")
        gaze_direction = str(vision.get("gaze_direction") or "CENTER")
        attention_score = self._safe_float(vision.get("attention_score"))
        head_direction = str(vision.get("head_direction") or "CENTER")
        head_motion = self._safe_float(vision.get("head_motion"))

        if not quality["camera_online"]:
            dominant_expression = "camera_offline"
            posture_label = "UNKNOWN"

        vocalization_label = audio_tag.get("tag")
        audio_event_class = audio_tag.get("event_class")
        audio_event_label = audio_tag.get("model_event_label")
        audio_confidence = self._safe_float(audio_tag.get("confidence"))
        audio_rms_db = self._safe_float(audio_tag.get("rms_db"))
        audio_db_delta = self._safe_float(audio_tag.get("db_delta"))
        audio_source = audio_tag.get("source")

        if vocalization_label in ("whimper", "moan", "cry", "distress_call") and dominant_expression in ("neutral", "unknown"):
            dominant_expression = "vocalizing"

        physiological_state = sensor_anomaly.get("physiological_state")
        movement_state = sensor_anomaly.get("movement_state")
        audio_state = sensor_anomaly.get("audio_state")
        sensor_anomaly_score = self._safe_float(sensor_anomaly.get("sensor_anomaly_score"))
        sensor_anomaly_detected = bool(sensor_anomaly.get("sensor_anomaly_detected", False))
        anomaly_flags = sensor_anomaly.get("anomaly_flags") or []

        # Construct standardized observation for Adaption LoRA / fallback classifier
        observation = {
            "patient_id": pid,
            "bpm": bpm,
            "bpm_delta": round(bpm - baseline["baseline_bpm"], 2) if bpm is not None else None,
            "spo2": spo2,
            "spo2_delta": round(spo2 - baseline["baseline_spo2"], 2) if spo2 is not None else None,
            "accel_jerk": accel_jerk,
            "jerk_ratio": round(accel_jerk / max(baseline["baseline_jerk"], 0.05), 2)
            if accel_jerk is not None
            else None,
            "audio_rms": audio_rms,
            "vocalization_tag": vocalization_label,
            "audio_event_class": audio_event_class,
            "audio_event_label": audio_event_label,
            "pose_agitation_score": pose_agitation,
            "posture_label": posture_label,
            "movement_status": movement_status,
            "face_distress_score": face_distress,
            "dominant_expression": dominant_expression,
            "emotion_label": emotion_label,
            "fatigue_score": fatigue_score,
            "microsleep_count": microsleep_count,
            "physiological_state": physiological_state,
            "sensor_anomaly_score": sensor_anomaly_score,
            "sensor_anomaly_detected": sensor_anomaly_detected,
            "wearable_online": quality["wearable_online"],
            "camera_online": quality["camera_online"],
        }

        classification = self.adaption.classify_observation(observation)
        distress_state = classification["distress_class"]
        confidence = float(classification["confidence"])
        signals_changed: List[str] = classification["contributing_signals"]

        # Alert gatekeeper: check persistence across recent RAM window + cooldown
        alert_triggered = False
        if distress_state in ("MILD_DISCOMFORT", "DISTRESS_HIGH"):
            if self._passes_gatekeeper(pid, distress_state):
                alert_triggered = True

        fused_row = {
            "timestamp": now_iso,
            "patient_id": pid,
            "bpm": round(bpm, 2) if bpm is not None else "",
            "spo2": round(spo2, 2) if spo2 is not None else "",
            "accel_jerk": round(accel_jerk, 3) if accel_jerk is not None else "",
            "audio_rms": round(audio_rms, 4) if audio_rms is not None else "",
            "pose_agitation_score": round(pose_agitation, 3) if pose_agitation is not None else "",
            "face_distress_score": round(face_distress, 3) if face_distress is not None else "",
            "dominant_expression": dominant_expression,
            "posture_label": posture_label,
            "movement_status": movement_status,
            "emotion_label": emotion_label,
            "audio_event_class": audio_event_class or "",
            "audio_event_label": audio_event_label or "",
            "physiological_state": physiological_state or "",
            "sensor_anomaly_score": round(sensor_anomaly_score, 3) if sensor_anomaly_score is not None else "",
            "anomaly_flags": "|".join(anomaly_flags) if anomaly_flags else "",
            "signal_quality_flags": quality["signal_quality_flags"],
            "distress_state": distress_state,
            "alert_triggered": alert_triggered,
            "caregiver_feedback": "pending" if alert_triggered else "none",
        }

        extra_telemetry = {
            "confidence": confidence,
            "signals_changed": signals_changed,
            "vocalization_tag": vocalization_label,
            "audio_event_class": audio_event_class,
            "audio_event_label": audio_event_label,
            "audio_confidence": audio_confidence,
            "audio_rms_db": audio_rms_db,
            "audio_db_delta": audio_db_delta,
            "audio_source": audio_source,
            "torso_angle": torso_angle,
            "knee_angle": knee_angle,
            "fatigue_score": fatigue_score,
            "perclos": perclos,
            "ear": ear,
            "microsleep_count": microsleep_count,
            "gaze_direction": gaze_direction,
            "attention_score": attention_score,
            "head_direction": head_direction,
            "head_motion": head_motion,
            "movement_state": movement_state,
            "audio_state": audio_state,
            "sensor_anomaly_detected": sensor_anomaly_detected,
            "anomaly_flags_list": anomaly_flags,
            "wearable_online": quality["wearable_online"],
            "camera_online": quality["camera_online"],
            "baseline": baseline,
        }

        # Hot-path writes: RAM deque + non-blocking CSV buffer (zero PostgreSQL writes here)
        self.state.append_fused_snapshot(
            pid,
            {
                **fused_row,
                **extra_telemetry,
            },
        )
        self.csv_logger.log_row(fused_row)

        if self.emit_telemetry_cb:
            self.emit_telemetry_cb(
                {
                    **fused_row,
                    **extra_telemetry,
                    "quality": quality,
                }
            )

        if alert_triggered:
            self._dispatch_alert_async(
                patient_id=pid,
                timestamp_iso=now_iso,
                distress_state=distress_state,
                confidence=confidence,
                signals_changed=signals_changed,
                observation=observation,
                baseline=baseline,
                quality=quality,
            )

        return {
            **fused_row,
            "confidence": confidence,
            "signals_changed": signals_changed,
            "quality": quality,
        }

    def _passes_gatekeeper(self, patient_id: str, distress_state: str) -> bool:
        """Require persistence over recent samples and enforce cooldown."""
        if not self.state.can_trigger_alert(patient_id):
            return False

        recent = self.state.get_window_snapshots(patient_id, limit=config.ALERT_PERSISTENCE_SAMPLES)
        # Include the current sample being evaluated as +1 sustained point
        elevated_prior = sum(
            1 for item in recent if item.get("distress_state") in ("MILD_DISCOMFORT", "DISTRESS_HIGH")
        )
        needed_prior = max(0, config.ALERT_PERSISTENCE_SAMPLES - 1)
        if distress_state == "DISTRESS_HIGH":
            # High distress requires shorter persistence (at least 1 prior elevated sample or 2 total)
            return elevated_prior >= min(1, needed_prior)
        return elevated_prior >= needed_prior

    def _dispatch_alert_async(
        self,
        patient_id: str,
        timestamp_iso: str,
        distress_state: str,
        confidence: float,
        signals_changed: List[str],
        observation: Dict[str, Any],
        baseline: Dict[str, float],
        quality: Dict[str, Any],
    ) -> None:
        """
        Generate Gemini explainable message, ElevenLabs TTS audio, persist caregiver alert
        to local CSV (`alerts/<patient_id>_alerts.csv`), and emit over SocketIO.
        """
        alert_id = f"alt_{uuid.uuid4().hex[:12]}"
        # Reserve cooldown immediately in RAM
        placeholder_alert = {
            "alert_id": alert_id,
            "patient_id": patient_id,
            "timestamp": timestamp_iso,
            "distress_state": distress_state,
            "confidence": confidence,
            "signals_changed": signals_changed,
            "feedback": "pending",
        }
        self.state.record_alert_triggered(placeholder_alert)

        def _worker() -> None:
            try:
                explanation = self.gemini.generate_alert_explanation(
                    {
                        "patient_id": patient_id,
                        "timestamp": timestamp_iso,
                        "distress_state": distress_state,
                        "confidence": confidence,
                        "signals_changed": signals_changed,
                        "observation": observation,
                        "baseline": baseline,
                        "signal_quality_flags": quality["signal_quality_flags"],
                    }
                )
                audio_b64 = self.elevenlabs.synthesize_alert_audio(explanation)

                alert_payload = {
                    "alert_id": alert_id,
                    "patient_id": patient_id,
                    "timestamp": timestamp_iso,
                    "distress_state": distress_state,
                    "confidence": round(confidence, 3),
                    "signals_changed": signals_changed,
                    "explanation": explanation,
                    "audio_base64": audio_b64,
                    "audio_mime_type": "audio/mpeg" if audio_b64 else None,
                    "signal_quality_flags": quality["signal_quality_flags"],
                    "feedback": "pending",
                }
                self.state.record_alert_triggered(alert_payload)

                try:
                    self.local_store.append_alert_action(
                        {
                            "alert_id": alert_id,
                            "patient_id": patient_id,
                            "triggered_at": timestamp_iso,
                            "distress_state": distress_state,
                            "summary_explanation": explanation,
                            "signals_changed": json.dumps(signals_changed),
                            "confidence": round(confidence, 3),
                            "feedback": "pending",
                            "caregiver_note": "",
                            "responded_at": "",
                        }
                    )
                except Exception as store_exc:
                    logger.warning("Could not persist alert action to CSV: %s", store_exc)

                if self.emit_alert_cb:
                    self.emit_alert_cb(alert_payload)

                logger.info(
                    "Dispatched alert %s [%s] for %s (signals=%s)",
                    alert_id,
                    distress_state,
                    patient_id,
                    signals_changed,
                )
            except Exception as exc:
                logger.exception("Error in async alert dispatch for %s: %s", alert_id, exc)

        threading.Thread(target=_worker, name=f"HealzU-Alert-{alert_id}", daemon=True).start()

    @staticmethod
    def _safe_float(val: Any) -> Optional[float]:
        if val is None or val == "":
            return None
        try:
            f = float(val)
            if f != f:  # NaN check
                return None
            return f
        except (TypeError, ValueError):
            return None
