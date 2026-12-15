"""
Centralized configuration for HealzU backend services, hardware IPs,
dual-tier storage intervals, and physiological distress thresholds.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent

# Load .env from repo root first, then backend/ if present
if load_dotenv is not None:
    load_dotenv(REPO_ROOT / ".env")
    load_dotenv(BASE_DIR / ".env")

# ==============================================================================
# HARDWARE & SERVER ENDPOINTS (STRICTLY SEPARATE IPs)
# ==============================================================================
# Flask + Flask-SocketIO server URL (Wearable ESP32 posts JSON telemetry here)
FLASK_SERVER_URL = os.getenv("FLASK_SERVER_URL", "http://192.168.1.100:5000")

# Bedside Mounted ESP32-CAM MJPEG stream URL (pulled asynchronously by OpenCV)
ESP32_CAM_STREAM_URL = os.getenv("ESP32_CAM_STREAM_URL", "http://192.168.1.105:81/stream")

FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"
SECRET_KEY = os.getenv("SECRET_KEY", "healzu-v5-bedside-secret-key")
CORS_ALLOWED_ORIGINS = os.getenv("CORS_ALLOWED_ORIGINS", "*")

# ==============================================================================
# STORAGE & SCHEDULER INTERVALS (PURE CSV / JSON / MARKDOWN — ZERO DB LATENCY)
# ==============================================================================
# Cold Path: 5-minute classified CSV summary sync & periodic Gemini evaluation
SUMMARY_SYNC_INTERVAL_MINUTES = int(
    os.getenv("SUMMARY_SYNC_INTERVAL_MINUTES", os.getenv("PG_SYNC_INTERVAL_MINUTES", "5"))
)
REPORT_INTERVAL_HOURS = int(os.getenv("REPORT_INTERVAL_HOURS", "4"))

# Hot Path: In-memory RAM sliding window & real-time CSV flush cadence
RAM_WINDOW_SECONDS = int(os.getenv("RAM_WINDOW_SECONDS", "30"))
RAM_MAX_SAMPLES = int(os.getenv("RAM_MAX_SAMPLES", "600"))
CSV_FLUSH_INTERVAL_SECONDS = float(os.getenv("CSV_FLUSH_INTERVAL_SECONDS", "1.0"))

TELEMETRY_LOG_DIR = BASE_DIR / "logs" / "telemetry"
REPORTS_LOG_DIR = BASE_DIR / "logs" / "telemetry" / "reports"
MODELS_DIR = BASE_DIR / "models"

TELEMETRY_LOG_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_LOG_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# PATIENT & SIGNAL QUALITY DEFAULTS
# ==============================================================================
DEFAULT_PATIENT_ID = os.getenv("DEFAULT_PATIENT_ID", "patient_001")
DEFAULT_PATIENT_NAME = os.getenv("DEFAULT_PATIENT_NAME", "Bedside Patient 01")

SENSOR_STALE_TIMEOUT_SECONDS = float(os.getenv("SENSOR_STALE_TIMEOUT_SECONDS", "5.0"))
CAMERA_STALE_TIMEOUT_SECONDS = float(os.getenv("CAMERA_STALE_TIMEOUT_SECONDS", "5.0"))
CAMERA_RECONNECT_DELAY_SECONDS = float(os.getenv("CAMERA_RECONNECT_DELAY_SECONDS", "3.0"))

# ==============================================================================
# PHYSIOLOGICAL & MULTIMODAL THRESHOLDS (NO TMP117)
# ==============================================================================
DEFAULT_BASELINE = {
    "baseline_bpm": 74.0,
    "baseline_spo2": 97.5,
    "baseline_jerk": 0.15,
    "baseline_audio_rms": 0.04,
}

# Relative / absolute gatekeeping thresholds for sub-100ms fusion
BPM_ELEVATION_MILD_DELTA = 15.0
BPM_ELEVATION_HIGH_DELTA = 28.0
SPO2_MILD_LOW = 93.0
SPO2_CRITICAL_LOW = 90.0
JERK_MILD_THRESHOLD = 1.2
JERK_HIGH_THRESHOLD = 2.5
AUDIO_RMS_MILD_THRESHOLD = 0.18
AUDIO_RMS_HIGH_THRESHOLD = 0.35
POSE_AGITATION_MILD = 0.45
POSE_AGITATION_HIGH = 0.72
FACE_DISTRESS_MILD = 0.42
FACE_DISTRESS_HIGH = 0.68

# Alert gatekeeping: require persistence and enforce cooldown to avoid alarm fatigue
ALERT_PERSISTENCE_SAMPLES = int(os.getenv("ALERT_PERSISTENCE_SAMPLES", "3"))
ALERT_COOLDOWN_SECONDS = float(os.getenv("ALERT_COOLDOWN_SECONDS", "30.0"))

# ==============================================================================
# AI, VISION & VOICE INTEGRATIONS
# ==============================================================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")

ADAPTION_MODEL_PATH = os.getenv("ADAPTION_MODEL_PATH", "")
ADAPTION_BASE_MODEL = os.getenv("ADAPTION_BASE_MODEL", "")
ADAPTION_ENDPOINT_URL = os.getenv("ADAPTION_ENDPOINT_URL", "")

MEDIAPIPE_POSE_MODEL = (
    os.getenv("MEDIAPIPE_POSE_MODEL", "").strip()
    or str(MODELS_DIR / "pose_landmarker_lite.task")
)
MEDIAPIPE_FACE_MODEL = (
    os.getenv("MEDIAPIPE_FACE_MODEL", "").strip()
    or str(MODELS_DIR / "face_landmarker.task")
)

# Optional custom pre-trained face model hooks (teammate integration)
FACE_MODEL_MODULE = os.getenv("FACE_MODEL_MODULE", "")
FACE_MODEL_ENDPOINT_URL = os.getenv("FACE_MODEL_ENDPOINT_URL", "")
