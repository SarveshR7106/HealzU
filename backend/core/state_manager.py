"""
Thread-safe in-memory RAM sliding window (collections.deque) and patient baseline cache.
Provides sub-100ms state lookup for multimodal fusion, missing-node detection,
and live SocketIO dashboard updates without touching PostgreSQL.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional

import config

logger = logging.getLogger("healzu.state")


class StateManager:
    """Maintains per-patient RAM sliding windows, node heartbeats, baselines, and alerts."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._windows: Dict[str, Deque[Dict[str, Any]]] = {}
        self._latest_wearable: Dict[str, Dict[str, Any]] = {}
        self._latest_vision: Dict[str, Dict[str, Any]] = {}
        self._latest_audio_tag: Dict[str, Dict[str, Any]] = {}
        self._latest_sensor_anomaly: Dict[str, Dict[str, Any]] = {}
        self._baselines: Dict[str, Dict[str, float]] = {}
        self._last_alert_ts: Dict[str, float] = {}
        self._active_alerts: Dict[str, Dict[str, Any]] = {}
        self._camera_meta: Dict[str, Any] = {
            "connected": False,
            "stream_url": config.ESP32_CAM_STREAM_URL,
            "fps": 0.0,
            "last_frame_epoch": 0.0,
            "last_error": None,
            "backend": "initializing",
        }

    # ------------------------------------------------------------------
    # Baseline management
    # ------------------------------------------------------------------
    def set_baseline(self, patient_id: str, baseline: Dict[str, float]) -> Dict[str, float]:
        with self._lock:
            merged = dict(config.DEFAULT_BASELINE)
            for key in ("baseline_bpm", "baseline_spo2", "baseline_jerk", "baseline_audio_rms"):
                if key in baseline and baseline[key] is not None:
                    merged[key] = float(baseline[key])
            self._baselines[patient_id] = merged
            return dict(merged)

    def get_baseline(self, patient_id: str) -> Dict[str, float]:
        with self._lock:
            if patient_id not in self._baselines:
                self._baselines[patient_id] = dict(config.DEFAULT_BASELINE)
            return dict(self._baselines[patient_id])

    # ------------------------------------------------------------------
    # Node telemetry updates
    # ------------------------------------------------------------------
    def update_wearable(self, patient_id: str, sample: Dict[str, Any]) -> None:
        with self._lock:
            payload = dict(sample)
            payload["received_epoch"] = time.time()
            self._latest_wearable[patient_id] = payload

    def update_vision(self, patient_id: str, sample: Dict[str, Any]) -> None:
        with self._lock:
            payload = dict(sample)
            payload["received_epoch"] = time.time()
            self._latest_vision[patient_id] = payload

    def update_audio_tag(self, patient_id: str, tag_info: Dict[str, Any]) -> None:
        with self._lock:
            payload = dict(tag_info)
            payload["received_epoch"] = time.time()
            self._latest_audio_tag[patient_id] = payload

    def update_sensor_anomaly(self, patient_id: str, anomaly_info: Dict[str, Any]) -> None:
        with self._lock:
            payload = dict(anomaly_info)
            payload["received_epoch"] = time.time()
            self._latest_sensor_anomaly[patient_id] = payload

    def set_camera_meta(self, **kwargs: Any) -> Dict[str, Any]:
        with self._lock:
            self._camera_meta.update(kwargs)
            return dict(self._camera_meta)

    def get_camera_meta(self) -> Dict[str, Any]:
        with self._lock:
            meta = dict(self._camera_meta)
            age = time.time() - meta.get("last_frame_epoch", 0.0)
            if meta.get("last_frame_epoch", 0.0) == 0.0 or age > config.CAMERA_STALE_TIMEOUT_SECONDS:
                meta["connected"] = False
            meta["seconds_since_frame"] = round(age, 2) if meta.get("last_frame_epoch", 0.0) > 0 else None
            return meta

    # ------------------------------------------------------------------
    # Signal quality & sliding window
    # ------------------------------------------------------------------
    def get_signal_quality(self, patient_id: str) -> Dict[str, Any]:
        """Determine online/stale state of Wearable ESP32 and Mounted ESP32-CAM."""
        now = time.time()
        with self._lock:
            w = self._latest_wearable.get(patient_id)
            v = self._latest_vision.get(patient_id)

            w_age = (now - w["received_epoch"]) if w else None
            v_age = (now - v["received_epoch"]) if v else None

            wearable_online = w_age is not None and w_age <= config.SENSOR_STALE_TIMEOUT_SECONDS
            camera_online = (
                v_age is not None
                and v_age <= config.CAMERA_STALE_TIMEOUT_SECONDS
                and bool(self._camera_meta.get("connected", False))
            )

            flags: List[str] = []
            if not wearable_online:
                flags.append("WEARABLE_OFFLINE")
            else:
                if w.get("bpm") is None or w.get("spo2") is None:
                    flags.append("MAX30102_SIGNAL_WEAK")
                if w.get("accel_jerk") is None:
                    flags.append("MPU6050_MISSING")
                if w.get("audio_rms") is None:
                    flags.append("MAX9814_MISSING")

            if not camera_online:
                flags.append("CAM_OFFLINE")

            flag_str = "|".join(flags) if flags else "OK"
            return {
                "wearable_online": wearable_online,
                "camera_online": camera_online,
                "wearable_age_sec": round(w_age, 2) if w_age is not None else None,
                "camera_age_sec": round(v_age, 2) if v_age is not None else None,
                "signal_quality_flags": flag_str,
                "missing_nodes": [
                    node
                    for node, online in (("wearable_esp32", wearable_online), ("esp32_cam", camera_online))
                    if not online
                ],
            }

    def get_latest_modalities(self, patient_id: str) -> Dict[str, Any]:
        """Return latest valid wearable, vision, and audio tag values for fusion."""
        now = time.time()
        with self._lock:
            quality = self.get_signal_quality(patient_id)
            w = self._latest_wearable.get(patient_id) if quality["wearable_online"] else {}
            v = self._latest_vision.get(patient_id) if quality["camera_online"] else {}
            a = self._latest_audio_tag.get(patient_id) or {}
            if a and (now - a.get("received_epoch", 0.0)) > 15.0:
                a = {}
            sa = self._latest_sensor_anomaly.get(patient_id) if quality["wearable_online"] else {}

            return {
                "wearable": dict(w) if w else {},
                "vision": dict(v) if v else {},
                "audio_tag": dict(a) if a else {},
                "sensor_anomaly": dict(sa) if sa else {},
                "quality": quality,
            }

    def append_fused_snapshot(self, patient_id: str, snapshot: Dict[str, Any]) -> None:
        """Append a fused telemetry frame to the 30-second RAM sliding window."""
        now = time.time()
        with self._lock:
            dq = self._windows.setdefault(patient_id, deque(maxlen=config.RAM_MAX_SAMPLES))
            entry = dict(snapshot)
            entry["_epoch"] = now
            dq.append(entry)

            # Prune samples older than RAM_WINDOW_SECONDS
            cutoff = now - config.RAM_WINDOW_SECONDS
            while dq and dq[0].get("_epoch", now) < cutoff:
                dq.popleft()

    def get_window_snapshots(self, patient_id: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        now = time.time()
        cutoff = now - config.RAM_WINDOW_SECONDS
        with self._lock:
            dq = self._windows.get(patient_id)
            if not dq:
                return []
            items = [
                {k: v for k, v in item.items() if k != "_epoch"}
                for item in dq
                if item.get("_epoch", 0.0) >= cutoff
            ]
            if limit is not None and limit > 0:
                return items[-limit:]
            return items

    def get_active_patient_ids(self) -> List[str]:
        with self._lock:
            ids = set(self._windows.keys()) | set(self._latest_wearable.keys()) | set(self._latest_vision.keys())
            if not ids:
                ids.add(config.DEFAULT_PATIENT_ID)
            return sorted(ids)

    # ------------------------------------------------------------------
    # Alert tracking & cooldowns
    # ------------------------------------------------------------------
    def can_trigger_alert(self, patient_id: str) -> bool:
        with self._lock:
            last = self._last_alert_ts.get(patient_id, 0.0)
            return (time.time() - last) >= config.ALERT_COOLDOWN_SECONDS

    def record_alert_triggered(self, alert_payload: Dict[str, Any]) -> None:
        with self._lock:
            patient_id = alert_payload["patient_id"]
            self._last_alert_ts[patient_id] = time.time()
            self._active_alerts[alert_payload["alert_id"]] = dict(alert_payload)
            # Keep bounded recent alert cache in RAM
            if len(self._active_alerts) > 100:
                oldest_key = next(iter(self._active_alerts))
                self._active_alerts.pop(oldest_key, None)

    def update_alert_feedback(self, alert_id: str, feedback: str, note: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            alert = self._active_alerts.get(alert_id)
            if alert is None:
                return None
            alert["feedback"] = feedback
            alert["caregiver_note"] = note
            alert["responded_at"] = datetime.now(timezone.utc).isoformat()
            return dict(alert)

    def get_recent_alerts(self, patient_id: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            alerts = list(self._active_alerts.values())
            if patient_id:
                alerts = [a for a in alerts if a.get("patient_id") == patient_id]
            return alerts[-limit:][::-1]
