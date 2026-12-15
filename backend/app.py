"""
HealzU Main Flask + Flask-SocketIO Entry Point & Thread Orchestrator.

Integrated Multimodal Patient Monitoring & Explainable Distress Detection:
    - Posture & Movement (`HealzU_movement`: MediaPipe PoseLandmarker + posture_classifier)
    - Face, Emotion, Fatigue, Gaze & Head Pose (`healzu_proj`: FaceLandmarker + 44 geometric features + 52 blendshapes)
    - Audio Distress & Whimpering Classifier (`HealzU_Audio_ML`: YAMNet TFLite + DSP fallback)
    - Sensor Anomaly ML (`Health Monitor`: Random Forest / Decision Tree + optional CNN-BiLSTM)
    - Zero-database local CSV/JSON/Markdown storage + Gemini explainability + ElevenLabs TTS
"""

from __future__ import annotations

import atexit
import logging
import sys
from pathlib import Path
from typing import Any, Optional, Tuple

from flask import Flask, send_from_directory
from flask_cors import CORS

try:
    from flask_socketio import SocketIO
except ImportError:  # pragma: no cover
    SocketIO = None  # type: ignore

import config
from core.csv_logger import CSVLogger
from core.fusion_engine import FusionEngine
from core.local_store import LocalStore
from core.state_manager import StateManager
from routes.api_routes import create_api_blueprint
from routes.socket_events import SocketGateway
from services.adaption_service import AdaptionService
from services.elevenlabs_service import ElevenLabsService
from services.gemini_service import GeminiService
from services.sensor_anomaly_service import SensorAnomalyService
from workers.audio_processor import AudioProcessor
from workers.sensor_ingestor import SensorIngestor
from workers.summary_scheduler import SummaryScheduler
from workers.vision_engine import VisionEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("healzu.app")


def create_app() -> Tuple[Flask, Optional[Any]]:
    frontend_dist = Path(config.REPO_ROOT) / "frontend" / "dist"
    app = Flask(__name__, static_folder=str(frontend_dist) if frontend_dist.exists() else None, static_url_path="")
    app.config["SECRET_KEY"] = config.SECRET_KEY
    CORS(app, resources={r"/api/*": {"origins": config.CORS_ALLOWED_ORIGINS}})

    socketio: Optional[Any] = None
    if SocketIO is not None:
        socketio = SocketIO(
            app,
            cors_allowed_origins=config.CORS_ALLOWED_ORIGINS,
            async_mode="threading",
            logger=False,
            engineio_logger=False,
        )

    # 1. Initialize Local CSV/JSON Store & load patient baselines
    local_store = LocalStore()
    local_store.init_default_profile(config.DEFAULT_PATIENT_ID, config.DEFAULT_PATIENT_NAME)

    state_manager = StateManager()
    for pid, profile in local_store.get_all_baselines().items():
        state_manager.set_baseline(pid, profile)

    # 2. Initialize Hot-Path CSV Logger & AI/ML Services
    csv_logger = CSVLogger()
    adaption_service = AdaptionService()
    gemini_service = GeminiService()
    elevenlabs_service = ElevenLabsService()
    sensor_anomaly_service = SensorAnomalyService()
    socket_gateway = SocketGateway(socketio, state_manager)

    # 3. Initialize Fusion Engine, Audio Processor, Sensor Ingestor & Vision Engine
    fusion_engine = FusionEngine(
        state_manager=state_manager,
        csv_logger=csv_logger,
        local_store=local_store,
        adaption_service=adaption_service,
        gemini_service=gemini_service,
        elevenlabs_service=elevenlabs_service,
        emit_telemetry_cb=socket_gateway.emit_live_telemetry,
        emit_alert_cb=socket_gateway.emit_distress_alert,
    )
    audio_processor = AudioProcessor(state_manager, elevenlabs_service)
    sensor_ingestor = SensorIngestor(
        state_manager,
        audio_processor,
        fusion_engine,
        sensor_anomaly_service=sensor_anomaly_service,
    )
    socket_gateway.set_wearable_handler(sensor_ingestor.ingest_wearable_payload)
    socket_gateway.register_events()

    vision_engine = VisionEngine(
        state_manager=state_manager,
        fusion_engine=fusion_engine,
        emit_camera_status_cb=socket_gateway.emit_camera_status,
        patient_id=config.DEFAULT_PATIENT_ID,
    )
    summary_scheduler = SummaryScheduler(
        state_manager=state_manager,
        csv_logger=csv_logger,
        local_store=local_store,
        gemini_service=gemini_service,
        emit_sync_event_cb=socket_gateway.emit_pg_sync_update,
    )

    # 4. Register REST API Blueprint
    api_bp = create_api_blueprint(
        state_manager=state_manager,
        csv_logger=csv_logger,
        local_store=local_store,
        sensor_ingestor=sensor_ingestor,
        fusion_engine=fusion_engine,
        vision_engine=vision_engine,
        audio_processor=audio_processor,
        sensor_anomaly_service=sensor_anomaly_service,
        summary_scheduler=summary_scheduler,
        adaption_service=adaption_service,
        gemini_service=gemini_service,
        elevenlabs_service=elevenlabs_service,
        socket_gateway=socket_gateway,
    )
    app.register_blueprint(api_bp)

    # Serve built React dashboard on / when frontend/dist is present
    if frontend_dist.exists():
        @app.route("/", defaults={"path": ""})
        @app.route("/<path:path>")
        def serve_frontend(path: str):
            target = frontend_dist / path
            if path and target.exists() and target.is_file():
                return send_from_directory(str(frontend_dist), path)
            return send_from_directory(str(frontend_dist), "index.html")

    # 5. Start background threads & schedulers
    csv_logger.start()
    vision_engine.start()
    summary_scheduler.start()

    def _shutdown() -> None:
        logger.info("Shutting down HealzU background workers...")
        summary_scheduler.stop()
        vision_engine.stop()
        csv_logger.stop()

    atexit.register(_shutdown)

    app.extensions["healzu"] = {
        "state_manager": state_manager,
        "csv_logger": csv_logger,
        "local_store": local_store,
        "fusion_engine": fusion_engine,
        "sensor_ingestor": sensor_ingestor,
        "audio_processor": audio_processor,
        "sensor_anomaly_service": sensor_anomaly_service,
        "vision_engine": vision_engine,
        "summary_scheduler": summary_scheduler,
    }
    return app, socketio


app, socketio = create_app()


if __name__ == "__main__":
    logger.info(
        "Starting HealzU Integrated Server on %s:%s (ESP32_CAM_STREAM_URL=%s | SocketIO=%s)",
        config.FLASK_HOST,
        config.FLASK_PORT,
        config.ESP32_CAM_STREAM_URL,
        "enabled" if socketio is not None else "rest_only",
    )
    if socketio is not None:
        socketio.run(
            app,
            host=config.FLASK_HOST,
            port=config.FLASK_PORT,
            debug=config.FLASK_DEBUG,
            allow_unsafe_werkzeug=True,
        )
    else:
        app.run(
            host=config.FLASK_HOST,
            port=config.FLASK_PORT,
            debug=config.FLASK_DEBUG,
            threaded=True,
        )
