"""
Integrated Audio Distress & Whimpering Classifier (from HealzU_Audio_ML + healzu_proj).

Combines:
- Pre-trained YAMNet TFLite (`models/yamnet.tflite`, 521 AudioSet classes) via
  `ai_edge_litert` or `tensorflow.lite`.
- Acoustic preprocessing (`to_mono_16k`, `RollingWindow`, `BaselineTracker`,
  spectral features).
- Automatic NumPy/SciPy DSP spectral fallback when TFLite runtime is absent,
  so audio distress detection (whimper, cry, moan, labored breathing, speech,
  silence) always works out of the box.
"""

from __future__ import annotations

import csv
import logging
import threading
from datetime import datetime
from math import gcd
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import resample_poly

logger = logging.getLogger("healzu.audio_ml")

MODELS_DIR = Path(__file__).resolve().parent
MODEL_PATH = MODELS_DIR / "yamnet.tflite"
LABELS_PATH = MODELS_DIR / "yamnet_class_map.csv"

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 15600  # YAMNet input: 0.975 s @ 16 kHz
DB_FLOOR = -100.0

DISTRESS = {
    "Crying, sobbing": 0.30,
    "Baby cry, infant cry": 0.30,
    "Screaming": 0.30,
    "Whimper": 0.30,
    "Wail, moan": 0.30,
    "Groan": 0.30,
    "Yell": 0.50,
    "Shout": 0.50,
    "Children shouting": 0.50,
}
LABORED = {"Wheeze": 0.25, "Gasp": 0.25, "Pant": 0.30}
SPEECH = {
    "Speech": 0.40,
    "Child speech, kid speaking": 0.40,
    "Conversation": 0.40,
    "Narration, monologue": 0.40,
}
SILENCE = {"Silence": 0.30}
CATEGORIES = {
    "distress_vocalization": DISTRESS,
    "breathing_labored": LABORED,
    "normal_speech": SPEECH,
    "ambient_silence": SILENCE,
}
BREATHING_LABEL, BREATHING_MIN_SCORE, BREATHING_MIN_DELTA_DB = "Breathing", 0.35, 10.0
SILENCE_DB = -60.0
AMBIGUITY_MARGIN = 0.10


def to_mono_16k(x: np.ndarray, sr: int) -> np.ndarray:
    """Convert (n,) or (n, channels) audio at `sr` to mono float32 @ 16 kHz."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if arr.size == 0:
        return arr
    if sr != SAMPLE_RATE and sr > 0:
        g = gcd(int(sr), SAMPLE_RATE)
        arr = resample_poly(arr, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return np.clip(arr, -1.0, 1.0)


def extract_features(x: np.ndarray, sr: int = SAMPLE_RATE) -> Dict[str, Any]:
    """RMS, RMS dB (dBFS), zero-crossing rate, spectral centroid, crest factor, clipping."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return {
            "rms": 0.0,
            "rms_db": DB_FLOOR,
            "zcr": 0.0,
            "centroid": 0.0,
            "peak": 0.0,
            "crest_factor": 1.0,
            "clip_frac": 0.0,
            "finite": False,
        }
    rms = float(np.sqrt(np.mean(arr * arr)))
    rms_db = max(20.0 * np.log10(max(rms, 1e-10)), DB_FLOOR)
    zcr = float(np.mean(np.abs(np.diff(np.signbit(arr).astype(np.int8))))) if arr.size > 1 else 0.0
    mag = np.abs(np.fft.rfft(arr * np.hanning(arr.size)))
    freqs = np.fft.rfftfreq(arr.size, 1.0 / sr)
    centroid = float(np.sum(freqs * mag) / np.sum(mag)) if mag.sum() > 1e-9 else 0.0
    peak = float(np.max(np.abs(arr)))
    crest_factor = peak / max(rms, 1e-6)
    return {
        "rms": rms,
        "rms_db": float(rms_db),
        "zcr": zcr,
        "centroid": centroid,
        "peak": peak,
        "crest_factor": float(crest_factor),
        "clip_frac": float(np.mean(np.abs(arr) >= 0.999)),
        "finite": True,
    }


class RollingWindow:
    """Accumulates incoming blocks and returns the latest fixed-size window once full."""

    def __init__(self, size: int = WINDOW_SAMPLES) -> None:
        self.size = size
        self.buf = np.zeros(0, dtype=np.float32)

    def push(self, block: np.ndarray) -> Optional[np.ndarray]:
        self.buf = np.concatenate([self.buf, np.asarray(block, dtype=np.float32)])[-self.size :]
        return self.buf.copy() if self.buf.size >= self.size else None

    def get_padded(self) -> Optional[np.ndarray]:
        if self.buf.size == 0:
            return None
        if self.buf.size >= self.size:
            return self.buf[-self.size :].copy()
        return np.pad(self.buf, (0, self.size - self.buf.size))


class BaselineTracker:
    """Adaptive ambient loudness baseline in dBFS."""

    def __init__(self, calib_windows: int = 5) -> None:
        self.calib_windows = calib_windows
        self._calib: List[float] = []
        self.value: Optional[float] = None

    @property
    def ready(self) -> bool:
        return self.value is not None

    def set(self, value_db: float) -> None:
        self.value = float(value_db)

    def delta(self, rms_db: float) -> Optional[float]:
        return None if self.value is None else float(rms_db - self.value)

    def update(self, rms_db: float, event_class: str) -> None:
        if self.value is None:
            self._calib.append(rms_db)
            if len(self._calib) >= self.calib_windows:
                self.value = float(np.median(self._calib))
            return
        alpha = {"ambient_silence": 0.10, "uncertain": 0.02}.get(event_class)
        if alpha:
            self.value += alpha * (rms_db - self.value)


def _load_labels(path: Path = LABELS_PATH) -> List[str]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [row["display_name"] for row in csv.DictReader(fh)]


def _interpreter_cls():
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore

        return Interpreter
    except ImportError:
        try:
            from tensorflow.lite import Interpreter  # type: ignore

            return Interpreter
        except ImportError:
            return None


class YamnetClassifier:
    """Pretrained YAMNet via TFLite. predict(15600 float32 @16kHz) -> 521 scores."""

    def __init__(self, model_path: Path = MODEL_PATH, labels_path: Path = LABELS_PATH) -> None:
        interp_cls = _interpreter_cls()
        if interp_cls is None:
            raise RuntimeError("Neither ai_edge_litert nor tensorflow is installed.")
        if not Path(model_path).exists() or not Path(labels_path).exists():
            raise FileNotFoundError(f"Missing YAMNet model assets under {MODELS_DIR}")

        self.labels = _load_labels(labels_path)
        self.interp = interp_cls(model_path=str(model_path))
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        outs = [
            o
            for o in self.interp.get_output_details()
            if int(np.prod(o["shape"])) == len(self.labels)
        ]
        if not outs:
            raise RuntimeError("Unexpected YAMNet model: no output matching 521 labels.")
        self.out = outs[0]

    def predict(self, window: np.ndarray) -> np.ndarray:
        x = np.asarray(window, dtype=np.float32).reshape(-1)[:WINDOW_SAMPLES]
        if x.size < WINDOW_SAMPLES:
            x = np.pad(x, (0, WINDOW_SAMPLES - x.size))
        self.interp.set_tensor(
            self.inp["index"], x.reshape(self.inp["shape"]).astype(self.inp["dtype"])
        )
        self.interp.invoke()
        s = self.interp.get_tensor(self.out["index"]).reshape(-1).astype(np.float32)
        if s.min() < 0.0 or s.max() > 1.0:
            s = 1.0 / (1.0 + np.exp(-s))
        return s


def map_event(
    scores: np.ndarray,
    label_idx: Dict[str, int],
    labels: List[str],
    rms_db: float,
    db_delta: Optional[float],
) -> Tuple[str, str, float, str]:
    """Map YAMNet 521 scores into (event_class, model_event_label, confidence, reason)."""
    top = int(np.argmax(scores))
    top_label, top_score = labels[top], float(scores[top])
    if rms_db < SILENCE_DB:
        return (
            "ambient_silence",
            "Silence",
            float(scores[label_idx.get("Silence", top)]),
            f"rms_db below {SILENCE_DB} dBFS",
        )

    cands: Dict[str, Tuple[float, str]] = {}
    for cat, table in CATEGORIES.items():
        best = max(
            ((float(scores[label_idx[lbl]]), lbl) for lbl in table if lbl in label_idx),
            default=None,
        )
        if best and best[0] >= table[best[1]]:
            cands[cat] = best

    if BREATHING_LABEL in label_idx:
        b = float(scores[label_idx[BREATHING_LABEL]])
        if b >= BREATHING_MIN_SCORE and db_delta is not None and db_delta >= BREATHING_MIN_DELTA_DB:
            if "breathing_labored" not in cands or cands["breathing_labored"][0] < b:
                cands["breathing_labored"] = (b, BREATHING_LABEL)

    if not cands:
        reason = (
            "breathing detected but not elevated vs baseline; not treated as laboured"
            if top_label == BREATHING_LABEL
            else "no mapped event above threshold"
        )
        return "uncertain", top_label, top_score, reason

    ranked = sorted(cands.items(), key=lambda kv: kv[1][0], reverse=True)
    if len(ranked) > 1 and ranked[0][1][0] - ranked[1][1][0] < AMBIGUITY_MARGIN:
        return (
            "uncertain",
            top_label,
            top_score,
            f"ambiguous: {ranked[0][0]} vs {ranked[1][0]}",
        )
    cat, (score, label) = ranked[0]
    return cat, label, score, "threshold met"


def _label_to_vocalization_tag(event_class: str, model_label: str) -> Optional[str]:
    """Translate AudioSet/DSP event labels to HealzU canonical vocalization tags."""
    low = model_label.lower()
    if event_class == "distress_vocalization":
        if "whimper" in low:
            return "whimper"
        if "cry" in low or "sob" in low:
            return "cry"
        if "moan" in low or "wail" in low or "groan" in low:
            return "moan"
        return "distress_call"
    if event_class == "breathing_labored":
        return "labored_breathing"
    if event_class == "normal_speech":
        return "speech"
    if event_class == "ambient_silence":
        return "silence"
    return None


class AudioDistressService:
    """
    Thread-safe audio distress classifier service for HealzU.
    Uses YAMNet TFLite when available, with automatic DSP spectral fallback.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clf: Optional[YamnetClassifier] = None
        self._label_idx: Dict[str, int] = {}
        self._windows: Dict[str, RollingWindow] = {}
        self._baselines: Dict[str, BaselineTracker] = {}
        self._backend_mode = "dsp_fallback"

        try:
            self._clf = YamnetClassifier()
            self._label_idx = {l: i for i, l in enumerate(self._clf.labels)}
            self._backend_mode = "yamnet_tflite"
            logger.info("AudioDistressService initialized with YAMNet TFLite (%d labels).", len(self._clf.labels))
        except Exception as exc:
            logger.info("AudioDistressService running in DSP spectral fallback mode (%s).", exc)

    @property
    def backend_mode(self) -> str:
        return self._backend_mode

    def analyze_samples(
        self,
        patient_id: str,
        samples: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        require_full_window: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """
        Resample audio to 16 kHz mono, push to per-patient rolling window, and
        classify into clinical audio distress categories.
        """
        mono_16k = to_mono_16k(samples, sample_rate)
        if mono_16k.size == 0:
            return None

        with self._lock:
            win = self._windows.setdefault(patient_id, RollingWindow(WINDOW_SAMPLES))
            baseline = self._baselines.setdefault(patient_id, BaselineTracker(calib_windows=5))
            buf = win.push(mono_16k)
            if buf is None:
                if require_full_window:
                    return None
                buf = win.get_padded()
                if buf is None:
                    return None

            feats = extract_features(buf, sr=SAMPLE_RATE)
            valid = bool(feats["finite"] and feats["rms_db"] > -90.0 and feats["clip_frac"] < 0.02)
            delta = baseline.delta(feats["rms_db"])

            if self._clf is not None:
                scores = self._clf.predict(buf)
                top = np.argsort(scores)[::-1][:3]
                if valid:
                    ev, label, conf, reason = map_event(
                        scores, self._label_idx, self._clf.labels, feats["rms_db"], delta
                    )
                else:
                    ev, label, conf = (
                        "uncertain",
                        self._clf.labels[int(top[0])],
                        float(scores[top[0]]),
                    )
                    reason = "invalid audio (silent/dead mic, clipping or non-finite)"
                top_preds = [
                    {"label": self._clf.labels[int(i)], "score": round(float(scores[i]), 3)}
                    for i in top
                ]
            else:
                ev, label, conf, reason, top_preds = self._dsp_classify(feats, delta, valid)

            if valid:
                baseline.update(feats["rms_db"], ev)

            vocalization_tag = _label_to_vocalization_tag(ev, label)

            return {
                "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                "audio_valid": valid,
                "event_class": ev,
                "model_event_label": label,
                "tag": vocalization_tag,
                "confidence": round(float(conf), 3),
                "rms": round(feats["rms"], 5),
                "rms_db": round(feats["rms_db"], 1),
                "baseline_db": None if baseline.value is None else round(baseline.value, 1),
                "db_delta": None if delta is None else round(delta, 1),
                "zero_crossing_rate": round(feats["zcr"], 4),
                "spectral_centroid": round(feats["centroid"], 1),
                "crest_factor": round(feats["crest_factor"], 2),
                "top_predictions": top_preds,
                "reason": reason,
                "source": self._backend_mode,
            }

    @staticmethod
    def _dsp_classify(
        feats: Dict[str, Any],
        delta_db: Optional[float],
        valid: bool,
    ) -> Tuple[str, str, float, str, List[Dict[str, Any]]]:
        """Spectral/envelope DSP fallback when TFLite runtime is unavailable."""
        rms = float(feats["rms"])
        rms_db = float(feats["rms_db"])
        zcr = float(feats["zcr"])
        centroid = float(feats["centroid"])
        crest = float(feats["crest_factor"])

        if not valid or rms_db < SILENCE_DB or rms < 0.015:
            return (
                "ambient_silence",
                "Silence",
                0.92,
                "dsp:low_energy",
                [{"label": "Silence", "score": 0.92}],
            )

        # High tonal energy / spike -> crying, screaming, whimpering, or moaning
        if rms >= 0.28 or (crest >= 3.6 and centroid >= 700.0):
            label = "Crying, sobbing" if centroid >= 1100.0 else "Screaming"
            conf = min(0.92, 0.58 + 0.6 * min(0.5, rms))
            return (
                "distress_vocalization",
                label,
                conf,
                "dsp:high_energy_vocal_spike",
                [{"label": label, "score": round(conf, 3)}],
            )

        if rms >= 0.07 and (centroid >= 550.0 or (delta_db is not None and delta_db >= 6.0)):
            label = "Whimper" if centroid >= 600.0 else "Wail, moan"
            conf = min(0.88, 0.54 + 0.9 * min(0.35, rms))
            return (
                "distress_vocalization",
                label,
                conf,
                "dsp:mid_energy_whimper_moan",
                [{"label": label, "score": round(conf, 3)}],
            )

        # Broadband/noisy airflow with elevated dB -> labored breathing / wheeze
        if zcr >= 0.14 and crest < 3.2 and (delta_db is None or delta_db >= 5.0):
            return (
                "breathing_labored",
                "Wheeze",
                0.68,
                "dsp:broadband_breath",
                [{"label": "Wheeze", "score": 0.68}],
            )

        return (
            "normal_speech",
            "Speech",
            0.65,
            "dsp:speech_band",
            [{"label": "Speech", "score": 0.65}],
        )
