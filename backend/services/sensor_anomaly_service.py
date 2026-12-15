"""
Integrated Sensor Anomaly Detection Service (from Health Monitor).

Loads the pre-trained Health Monitor ML models under `backend/models/health_monitor/`:
- `physiological_state_model.joblib` (Random Forest: baseline_pattern | elevated_hr_pattern | low_spo2_indication | unreliable_reading)
- `movement_state_model.joblib` (Random Forest: stationary | light_movement | ...)
- `audio_state_model.joblib` (Decision Tree: quiet | loud | sudden)
- Optional `shared_multitask_lstm.keras` (CNN-BiLSTM Temporal Attention over 30x19 windows when TensorFlow is available)

Also applies Health Monitor's rule-based screening indicators (`classifier.py`) and
computes a unified `sensor_anomaly_score` (0.0 - 1.0) and `anomaly_flags`.
"""

from __future__ import annotations

import logging
import math
import threading
import warnings
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

import config

logger = logging.getLogger("healzu.sensor_anomaly")

HEALTH_MONITOR_FEATURES = [
    "bpm",
    "spo2",
    "bpm_valid",
    "spo2_valid",
    "ir",
    "red",
    "ax",
    "ay",
    "az",
    "gx",
    "gy",
    "gz",
    "roll",
    "pitch",
    "accel_magnitude",
    "mic_average",
    "mic_rms",
    "mic_peak_to_peak",
    "mic_saturated",
]

TARGETS = [
    "physiological_state",
    "movement_state",
    "audio_state",
]


class SensorAnomalyService:
    """Runs Health Monitor ML classifiers + temporal LSTM + rule-based anomaly checks."""

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self.model_dir = Path(model_dir or (config.MODELS_DIR / "health_monitor"))
        self._lock = threading.Lock()
        self._ml_models: Dict[str, Dict[str, Any]] = {}
        self._lstm_model = None
        self._lstm_prep: Optional[Dict[str, Any]] = None
        self._lstm_encoders: Optional[Dict[str, Any]] = None
        self._seq_buffers: Dict[str, Deque[np.ndarray]] = {}

        self._load_sklearn_models()
        self._try_load_lstm()

    @property
    def loaded_models(self) -> List[str]:
        names = list(self._ml_models.keys())
        if self._lstm_model is not None:
            names.append("shared_multitask_lstm")
        return names

    def _load_sklearn_models(self) -> None:
        for target in TARGETS:
            path = self.model_dir / f"{target}_model.joblib"
            if not path.exists():
                logger.info("Health Monitor model missing: %s", path)
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    saved = joblib.load(path)
                self._ml_models[target] = {
                    "model": saved["model"],
                    "encoder": saved["encoder"],
                    "features": saved["features"],
                    "model_name": saved.get("model_name", "ML model"),
                }
                logger.info(
                    "Loaded Health Monitor %s model (%s)",
                    target,
                    self._ml_models[target]["model_name"],
                )
            except Exception as exc:
                logger.warning("Could not load Health Monitor %s model: %s", target, exc)

    def _try_load_lstm(self) -> None:
        keras_path = self.model_dir / "shared_multitask_lstm.keras"
        prep_path = self.model_dir / "preprocessing.joblib"
        enc_path = self.model_dir / "label_encoders.joblib"
        if not (keras_path.exists() and prep_path.exists() and enc_path.exists()):
            return
        try:
            import tensorflow as tf  # type: ignore

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._lstm_prep = joblib.load(prep_path)
                self._lstm_encoders = joblib.load(enc_path)
            self._lstm_model = tf.keras.models.load_model(keras_path, compile=False)
            logger.info("Loaded Health Monitor shared_multitask_lstm.keras")
        except Exception as exc:
            logger.debug("Health Monitor LSTM unavailable (optional): %s", exc)
            self._lstm_model = None

    @staticmethod
    def _to_float(val: Any) -> float:
        if val is None or val == "":
            return float("nan")
        if isinstance(val, bool):
            return 1.0 if val else 0.0
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "yes", "y"):
                return 1.0
            if low in ("false", "no", "n"):
                return 0.0
        try:
            f = float(val)
            return float("nan") if math.isinf(f) else f
        except (TypeError, ValueError):
            return float("nan")

    def build_feature_row(self, payload: Dict[str, Any]) -> Dict[str, float]:
        """
        Adapt either a full 19-feature Health Monitor packet or a compact
        HealzU wearable packet (`bpm`, `spo2`, `accel_jerk`, `audio_rms`, ...)
        into the 19-feature schema expected by the trained models.
        """
        bpm = self._to_float(payload.get("bpm"))
        spo2 = self._to_float(payload.get("spo2"))

        bpm_valid_raw = payload.get("bpm_valid")
        spo2_valid_raw = payload.get("spo2_valid")
        bpm_valid = (
            self._to_float(bpm_valid_raw)
            if bpm_valid_raw is not None
            else (0.0 if math.isnan(bpm) else 1.0)
        )
        spo2_valid = (
            self._to_float(spo2_valid_raw)
            if spo2_valid_raw is not None
            else (0.0 if math.isnan(spo2) else 1.0)
        )

        ax = self._to_float(payload.get("ax"))
        ay = self._to_float(payload.get("ay"))
        az = self._to_float(payload.get("az"))
        accel_jerk = self._to_float(payload.get("accel_jerk"))

        if math.isnan(ax) and not math.isnan(accel_jerk):
            # Derive synthetic dynamic acceleration offset when only accel_jerk is provided
            ax = round(min(6.0, accel_jerk * 0.45), 3)
            ay = 0.0
            az = 9.81
        elif math.isnan(ax):
            ax, ay, az = 0.0, 0.0, 9.81

        accel_mag = self._to_float(payload.get("accel_magnitude"))
        if math.isnan(accel_mag):
            accel_mag = math.sqrt(ax * ax + ay * ay + az * az)

        gx = self._to_float(payload.get("gx"))
        gy = self._to_float(payload.get("gy"))
        gz = self._to_float(payload.get("gz"))
        if math.isnan(gx):
            gx = (accel_jerk * 25.0) if not math.isnan(accel_jerk) else 0.0
            gy = 0.0
            gz = 0.0

        roll = self._to_float(payload.get("roll"))
        pitch = self._to_float(payload.get("pitch"))
        if math.isnan(roll):
            roll = 0.0
        if math.isnan(pitch):
            pitch = 0.0

        mic_rms = self._to_float(payload.get("mic_rms"))
        if math.isnan(mic_rms):
            audio_rms = self._to_float(payload.get("audio_rms"))
            # Health Monitor mic_rms typically spans ~0..500 raw ADC units; scale normalized [0..1]
            mic_rms = (audio_rms * 400.0) if not math.isnan(audio_rms) else 5.0

        mic_avg = self._to_float(payload.get("mic_average"))
        if math.isnan(mic_avg):
            mic_avg = mic_rms * 0.85

        mic_p2p = self._to_float(payload.get("mic_peak_to_peak"))
        if math.isnan(mic_p2p):
            mic_p2p = mic_rms * 2.8

        mic_sat_raw = payload.get("mic_saturated")
        mic_saturated = (
            self._to_float(mic_sat_raw)
            if mic_sat_raw is not None
            else (1.0 if mic_rms >= 380.0 else 0.0)
        )

        ir = self._to_float(payload.get("ir"))
        red = self._to_float(payload.get("red"))
        if math.isnan(ir):
            ir = 55000.0 if bpm_valid == 1.0 else 0.0
        if math.isnan(red):
            red = 52000.0 if spo2_valid == 1.0 else 0.0

        return {
            "bpm": bpm,
            "spo2": spo2,
            "bpm_valid": bpm_valid,
            "spo2_valid": spo2_valid,
            "ir": ir,
            "red": red,
            "ax": ax,
            "ay": ay,
            "az": az,
            "gx": gx,
            "gy": gy,
            "gz": gz,
            "roll": roll,
            "pitch": pitch,
            "accel_magnitude": accel_mag,
            "mic_average": mic_avg,
            "mic_rms": mic_rms,
            "mic_peak_to_peak": mic_p2p,
            "mic_saturated": mic_saturated,
        }

    def analyze_packet(self, patient_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run Health Monitor ML models, optional LSTM, and rule-based anomaly detection."""
        row = self.build_feature_row(payload)
        ml_outputs: Dict[str, Dict[str, Any]] = {}

        for target, saved in self._ml_models.items():
            try:
                features = saved["features"]
                X = pd.DataFrame([{f: row.get(f, float("nan")) for f in features}])
                X = X.replace([np.inf, -np.inf], np.nan)
                pred_idx = int(saved["model"].predict(X)[0])
                label = str(saved["encoder"].inverse_transform([pred_idx])[0])
                conf: Optional[float] = None
                if hasattr(saved["model"], "predict_proba"):
                    probs = saved["model"].predict_proba(X)
                    conf = round(float(np.max(probs[0])), 3)
                ml_outputs[target] = {
                    "prediction": label,
                    "confidence": conf,
                    "model": saved["model_name"],
                }
            except Exception as exc:
                logger.debug("Health Monitor %s prediction error: %s", target, exc)

        lstm_pred = self._update_and_infer_lstm(patient_id, row)

        # Rule-based anomaly screening (from Health Monitor/classifier.py)
        anomaly_flags: List[str] = []
        bpm = row["bpm"]
        spo2 = row["spo2"]
        bpm_ok = row["bpm_valid"] >= 0.5 and not math.isnan(bpm)
        spo2_ok = row["spo2_valid"] >= 0.5 and not math.isnan(spo2)

        if not (bpm_ok and spo2_ok):
            anomaly_flags.append("unreliable_reading")
        else:
            if spo2 < 94.0:
                anomaly_flags.append("low_spo2_indication")
            if bpm > 100.0 or bpm < 45.0:
                anomaly_flags.append("elevated_hr_pattern")

        dyn_accel = abs(row["accel_magnitude"] - 9.80665)
        gyro_mag = math.sqrt(row["gx"] ** 2 + row["gy"] ** 2 + row["gz"] ** 2)
        if dyn_accel >= 4.0 and gyro_mag >= 150.0:
            anomaly_flags.append("high_impact_motion_candidate")
        elif dyn_accel >= 2.0:
            anomaly_flags.append("high_movement")

        if row["mic_saturated"] >= 0.5:
            anomaly_flags.append("audio_signal_saturated")
        elif row["mic_rms"] >= 140.0:
            anomaly_flags.append("sudden_audio_candidate")

        phys_state = ml_outputs.get("physiological_state", {}).get("prediction")
        if not phys_state:
            if "low_spo2_indication" in anomaly_flags:
                phys_state = "low_spo2_indication"
            elif "elevated_hr_pattern" in anomaly_flags:
                phys_state = "elevated_hr_pattern"
            elif "unreliable_reading" in anomaly_flags:
                phys_state = "unreliable_reading"
            else:
                phys_state = "baseline_pattern"

        move_state = ml_outputs.get("movement_state", {}).get("prediction")
        if not move_state:
            move_state = "high_movement" if dyn_accel >= 2.0 else ("light_movement" if dyn_accel >= 0.6 else "stationary")

        aud_state = ml_outputs.get("audio_state", {}).get("prediction")
        if not aud_state:
            aud_state = "sudden" if row["mic_rms"] >= 140.0 else ("loud" if row["mic_rms"] >= 60.0 else "quiet")

        # Incorporate ML physiological anomalies into flags
        if phys_state in ("low_spo2_indication", "elevated_hr_pattern") and phys_state not in anomaly_flags:
            anomaly_flags.append(phys_state)
        if aud_state == "sudden" and "sudden_audio_ml" not in anomaly_flags:
            anomaly_flags.append("sudden_audio_ml")

        # Compute unified sensor anomaly score [0..1]
        score = 0.0
        if phys_state == "low_spo2_indication":
            score += 0.50
        elif phys_state == "elevated_hr_pattern":
            score += 0.35
        if "high_impact_motion_candidate" in anomaly_flags:
            score += 0.35
        elif move_state not in ("stationary", None):
            score += 0.15
        if aud_state == "sudden":
            score += 0.25
        elif aud_state == "loud":
            score += 0.12
        score = min(1.0, round(score, 3))

        critical_flags = [
            f for f in anomaly_flags
            if f in (
                "low_spo2_indication",
                "elevated_hr_pattern",
                "high_impact_motion_candidate",
                "sudden_audio_candidate",
                "sudden_audio_ml",
            )
        ]

        return {
            "physiological_state": phys_state,
            "physiological_confidence": ml_outputs.get("physiological_state", {}).get("confidence"),
            "movement_state": move_state,
            "movement_confidence": ml_outputs.get("movement_state", {}).get("confidence"),
            "audio_state": aud_state,
            "audio_confidence": ml_outputs.get("audio_state", {}).get("confidence"),
            "lstm_physiological_state": lstm_pred,
            "sensor_anomaly_score": score,
            "sensor_anomaly_detected": len(critical_flags) > 0 or score >= 0.35,
            "anomaly_flags": anomaly_flags if anomaly_flags else ["normal"],
            "models_loaded": self.loaded_models,
            "predictions": ml_outputs,
        }

    def _update_and_infer_lstm(self, patient_id: str, row: Dict[str, float]) -> Optional[str]:
        if self._lstm_model is None or self._lstm_prep is None or self._lstm_encoders is None:
            return None
        try:
            feats = self._lstm_prep["features"]
            timesteps = int(self._lstm_prep.get("timesteps", 30))
            vec = np.array([row.get(f, np.nan) for f in feats], dtype=np.float32)

            with self._lock:
                dq = self._seq_buffers.setdefault(patient_id, deque(maxlen=timesteps))
                dq.append(vec)
                if len(dq) < timesteps:
                    return None
                seq = np.stack(list(dq), axis=0)

            medians = np.asarray(self._lstm_prep["medians"], dtype=np.float32)
            nan_mask = np.isnan(seq)
            if nan_mask.any():
                seq = np.where(nan_mask, medians, seq)
            scaler = self._lstm_prep["scaler"]
            seq_scaled = scaler.transform(seq).reshape(1, timesteps, len(feats))

            preds = self._lstm_model.predict(seq_scaled, verbose=0)
            if isinstance(preds, (list, tuple)) and len(preds) > 0:
                idx = int(np.argmax(preds[0][0]))
                enc = self._lstm_encoders["encoders"]["physiological_state"]
                return str(enc.inverse_transform([idx])[0])
        except Exception as exc:
            logger.debug("Health Monitor LSTM window inference error: %s", exc)
        return None
