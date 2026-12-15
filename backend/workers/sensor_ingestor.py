"""
Wearable ESP32 telemetry ingestor (MAX30102, MPU6050, MAX9814 — NO TMP117).

Handles JSON payloads arriving via REST (`POST /api/telemetry/wearable`) or
Flask-SocketIO (`wearable_telemetry`), computes 3-axis acceleration jerk if raw
ax/ay/az vectors are supplied, runs audio envelope processing, updates RAM state,
and triggers sub-100ms multimodal fusion + CSV logging.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Dict, Optional, Tuple

import config
from core.fusion_engine import FusionEngine
from core.state_manager import StateManager
from services.sensor_anomaly_service import SensorAnomalyService
from workers.audio_processor import AudioProcessor

logger = logging.getLogger("healzu.sensor")


class SensorIngestor:
    """Validates and ingests Wearable ESP32 telemetry into HealzU's hot path."""

    def __init__(
        self,
        state_manager: StateManager,
        audio_processor: AudioProcessor,
        fusion_engine: FusionEngine,
        sensor_anomaly_service: Optional[SensorAnomalyService] = None,
    ) -> None:
        self.state = state_manager
        self.audio = audio_processor
        self.fusion = fusion_engine
        self.sensor_anomaly = sensor_anomaly_service or SensorAnomalyService()
        self._lock = threading.Lock()
        self._prev_accel: Dict[str, Tuple[float, float, float, float]] = {}

    def ingest_wearable_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize and ingest a wearable / Health Monitor JSON packet:
        Supports both HealzU ESP32 fields (`bpm`, `spo2`, `accel_jerk`, `audio_rms`, `audio_samples`)
        and Health Monitor 19-feature sensor packets (`mic_rms`, `accel_magnitude`, `gx/gy/gz`, etc.).
        """
        patient_id = str(payload.get("patient_id") or config.DEFAULT_PATIENT_ID)

        bpm = self._sanitize_range(payload.get("bpm"), low=30.0, high=220.0)
        spo2 = self._sanitize_range(payload.get("spo2"), low=60.0, high=100.0)

        accel_jerk = self._sanitize_range(payload.get("accel_jerk"), low=0.0, high=100.0)
        if accel_jerk is None:
            ax = self._to_float(payload.get("ax"))
            ay = self._to_float(payload.get("ay"))
            az = self._to_float(payload.get("az"))
            if ax is not None and ay is not None and az is not None:
                accel_jerk = self._compute_jerk(patient_id, ax, ay, az)
            else:
                accel_mag = self._to_float(payload.get("accel_magnitude"))
                if accel_mag is not None:
                    accel_jerk = abs(accel_mag - 9.80665)

        raw_audio_rms = self._sanitize_range(payload.get("audio_rms"), low=0.0, high=10.0)
        if raw_audio_rms is None:
            mic_rms = self._to_float(payload.get("mic_rms"))
            if mic_rms is not None:
                raw_audio_rms = min(1.0, max(0.0, mic_rms / 400.0))

        audio_meta = self.audio.process_audio(
            patient_id=patient_id,
            audio_rms=raw_audio_rms,
            audio_samples=payload.get("audio_samples"),
            audio_pcm_b64=payload.get("audio_pcm_b64"),
            sample_rate=int(payload.get("audio_sample_rate") or 8000),
        )
        audio_rms = audio_meta.get("audio_rms")

        wearable_sample = {
            "patient_id": patient_id,
            "bpm": bpm,
            "spo2": spo2,
            "accel_jerk": round(accel_jerk, 3) if accel_jerk is not None else None,
            "audio_rms": round(audio_rms, 4) if audio_rms is not None else None,
            "battery_pct": self._sanitize_range(payload.get("battery_pct"), low=0.0, high=100.0),
        }

        anomaly_result = self.sensor_anomaly.analyze_packet(
            patient_id,
            {
                **payload,
                "bpm": bpm,
                "spo2": spo2,
                "accel_jerk": accel_jerk,
                "audio_rms": audio_rms,
            },
        )
        self.state.update_wearable(patient_id, wearable_sample)
        self.state.update_sensor_anomaly(patient_id, anomaly_result)
        return self.fusion.evaluate_and_fuse(patient_id)

    def _compute_jerk(self, patient_id: str, ax: float, ay: float, az: float) -> float:
        """Compute Euclidean derivative (jerk) in m/s^3 (or g/s scaled) from consecutive MPU6050 vectors."""
        now = time.time()
        with self._lock:
            prev = self._prev_accel.get(patient_id)
            self._prev_accel[patient_id] = (ax, ay, az, now)

        if prev is None:
            return 0.0

        px, py, pz, pt = prev
        dt = max(0.02, min(2.0, now - pt))
        da = math.sqrt((ax - px) ** 2 + (ay - py) ** 2 + (az - pz) ** 2)
        return da / dt

    @staticmethod
    def _to_float(val: Any) -> Optional[float]:
        if val is None or val == "":
            return None
        try:
            f = float(val)
            return None if math.isnan(f) or math.isinf(f) else f
        except (TypeError, ValueError):
            return None

    def _sanitize_range(self, val: Any, low: float, high: float) -> Optional[float]:
        f = self._to_float(val)
        if f is None:
            return None
        if f < low or f > high:
            return None
        return f
