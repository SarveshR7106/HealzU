"""
Audio envelope processor (NumPy/SciPy) and ElevenLabs Scribe vocalization tagger.
Processes MAX9814 audio RMS and optional short PCM sample bursts from Wearable ESP32.
"""

from __future__ import annotations

import base64
import io
import logging
import threading
import time
import wave
from typing import Any, Dict, List, Optional

import numpy as np
from scipy import signal

import config
from core.state_manager import StateManager
from models.audio_distress import AudioDistressService
from services.elevenlabs_service import ElevenLabsService

logger = logging.getLogger("healzu.audio")


class AudioProcessor:
    """Computes spectral/envelope features, YAMNet/DSP distress classes, and Scribe tagging."""

    def __init__(
        self,
        state_manager: StateManager,
        elevenlabs_service: ElevenLabsService,
        audio_ml: Optional[AudioDistressService] = None,
    ) -> None:
        self.state = state_manager
        self.elevenlabs = elevenlabs_service
        self.audio_ml = audio_ml or AudioDistressService()
        self._last_scribe_ts: Dict[str, float] = {}
        self._lock = threading.Lock()

    @property
    def backend_mode(self) -> str:
        return self.audio_ml.backend_mode

    def process_audio(
        self,
        patient_id: str,
        audio_rms: Optional[float],
        audio_samples: Optional[List[float]] = None,
        audio_pcm_b64: Optional[str] = None,
        sample_rate: int = 8000,
    ) -> Dict[str, Any]:
        """
        Compute normalized RMS and crest factor from MAX9814 samples if provided,
        run integrated YAMNet/DSP audio distress classification (whimper, cry, moan,
        labored breathing, speech, silence), and optionally dispatch ElevenLabs Scribe.
        """
        computed_rms = audio_rms
        crest_factor = 1.0
        pcm_int16: Optional[np.ndarray] = None
        float_samples: Optional[np.ndarray] = None

        if audio_samples and len(audio_samples) >= 32:
            arr = np.asarray(audio_samples, dtype=np.float32)
            arr = arr - np.mean(arr)
            nyq = 0.5 * sample_rate
            low = min(0.95, 80.0 / nyq)
            high = min(0.98, 3400.0 / nyq)
            if high > low > 0 and len(arr) > 15:
                b, a = signal.butter(2, [low, high], btype="band")
                arr = signal.filtfilt(b, a, arr)
            computed_rms = float(np.sqrt(np.mean(np.square(arr))))
            peak = float(np.max(np.abs(arr)))
            crest_factor = peak / max(computed_rms, 1e-5)
            scale = 32767.0 if peak <= 1.5 else 1.0
            pcm_int16 = np.clip(arr * scale, -32768, 32767).astype(np.int16)
            float_samples = np.clip(arr / (32768.0 if peak > 1.5 else 1.0), -1.0, 1.0).astype(np.float32)

        elif audio_pcm_b64:
            try:
                raw = base64.b64decode(audio_pcm_b64)
                arr_i16 = np.frombuffer(raw, dtype=np.int16)
                if len(arr_i16) >= 32:
                    norm = (arr_i16.astype(np.float32) - np.mean(arr_i16)) / 32768.0
                    computed_rms = float(np.sqrt(np.mean(np.square(norm))))
                    peak = float(np.max(np.abs(norm)))
                    crest_factor = peak / max(computed_rms, 1e-5)
                    pcm_int16 = arr_i16
                    float_samples = norm.astype(np.float32)
            except Exception as exc:
                logger.debug("Invalid audio_pcm_b64 payload: %s", exc)

        local_tag = None
        ml_obs: Optional[Dict[str, Any]] = None

        if float_samples is not None:
            ml_obs = self.audio_ml.analyze_samples(patient_id, float_samples, sample_rate=sample_rate)
            if ml_obs is not None:
                local_tag = ml_obs.get("tag")
                self.state.update_audio_tag(patient_id, ml_obs)

        if ml_obs is None and computed_rms is not None and computed_rms >= config.AUDIO_RMS_MILD_THRESHOLD:
            local_tag = "whimper" if computed_rms < config.AUDIO_RMS_HIGH_THRESHOLD and crest_factor < 3.5 else (
                "moan" if crest_factor < 3.5 else "distress_call"
            )
            ev_class = "distress_vocalization"
            ev_label = "Whimper" if local_tag == "whimper" else ("Wail, moan" if local_tag == "moan" else "Crying, sobbing")
            self.state.update_audio_tag(
                patient_id,
                {
                    "tag": local_tag,
                    "event_class": ev_class,
                    "model_event_label": ev_label,
                    "confidence": 0.72,
                    "rms": computed_rms,
                    "crest_factor": round(crest_factor, 2),
                    "source": "scipy_envelope",
                },
            )

        if computed_rms is not None and computed_rms >= config.AUDIO_RMS_MILD_THRESHOLD:
            if pcm_int16 is not None and self.elevenlabs.is_enabled and self._can_run_scribe(patient_id):
                wav_bytes = self._encode_wav(pcm_int16, sample_rate)
                threading.Thread(
                    target=self._run_scribe_async,
                    args=(patient_id, wav_bytes),
                    name=f"HealzU-Scribe-{patient_id}",
                    daemon=True,
                ).start()

        return {
            "audio_rms": computed_rms,
            "crest_factor": round(crest_factor, 2),
            "local_tag": local_tag,
            "audio_ml": ml_obs,
        }

    def _can_run_scribe(self, patient_id: str) -> bool:
        now = time.time()
        with self._lock:
            last = self._last_scribe_ts.get(patient_id, 0.0)
            if now - last < 10.0:
                return False
            self._last_scribe_ts[patient_id] = now
            return True

    def _run_scribe_async(self, patient_id: str, wav_bytes: bytes) -> None:
        result = self.elevenlabs.transcribe_vocalization(wav_bytes)
        if result.get("tag"):
            self.state.update_audio_tag(patient_id, result)
            logger.debug("Scribe tagged %s vocalization: %s", patient_id, result)

    @staticmethod
    def _encode_wav(pcm_int16: np.ndarray, sample_rate: int) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_int16.tobytes())
        return buf.getvalue()
