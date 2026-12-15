"""
Flask-SocketIO event handlers and broadcasters for HealzU Caregiver Dashboard.

Outbound events:
    - live_telemetry
    - distress_alert
    - camera_status
    - pg_sync_update
    - alert_feedback_updated

Inbound events:
    - connect / disconnect
    - subscribe_patient
    - wearable_telemetry (optional WebSocket/SocketIO path from ESP32 or bridge)
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional

from flask import request

try:
    from flask_socketio import SocketIO, emit, join_room
except ImportError:  # pragma: no cover
    SocketIO = Any  # type: ignore
    emit = None  # type: ignore
    join_room = None  # type: ignore

import config
from core.state_manager import StateManager

logger = logging.getLogger("healzu.socket")


class SocketGateway:
    """Encapsulates Flask-SocketIO emitters and inbound listeners."""

    def __init__(self, socketio: SocketIO, state_manager: StateManager) -> None:
        self.socketio = socketio
        self.state = state_manager
        self._wearable_handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None

    def set_wearable_handler(self, handler: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
        self._wearable_handler = handler

    def register_events(self) -> None:
        if self.socketio is None or emit is None:
            logger.info("Flask-SocketIO unavailable; running REST-only mode.")
            return

        @self.socketio.on("connect")
        def handle_connect() -> None:
            logger.info("Dashboard/client connected (sid=%s)", request.sid)
            pid = config.DEFAULT_PATIENT_ID
            join_room(pid)
            emit("camera_status", self.state.get_camera_meta())
            emit(
                "initial_state",
                {
                    "patient_id": pid,
                    "window": self.state.get_window_snapshots(pid, limit=60),
                    "quality": self.state.get_signal_quality(pid),
                    "baseline": self.state.get_baseline(pid),
                    "recent_alerts": self.state.get_recent_alerts(pid, limit=10),
                },
            )

        @self.socketio.on("disconnect")
        def handle_disconnect() -> None:
            logger.debug("Client disconnected (sid=%s)", request.sid)

        @self.socketio.on("subscribe_patient")
        def handle_subscribe(data: Dict[str, Any]) -> None:
            pid = str((data or {}).get("patient_id") or config.DEFAULT_PATIENT_ID)
            join_room(pid)
            emit(
                "initial_state",
                {
                    "patient_id": pid,
                    "window": self.state.get_window_snapshots(pid, limit=60),
                    "quality": self.state.get_signal_quality(pid),
                    "baseline": self.state.get_baseline(pid),
                    "recent_alerts": self.state.get_recent_alerts(pid, limit=10),
                },
            )

        @self.socketio.on("wearable_telemetry")
        def handle_wearable_telemetry(data: Dict[str, Any]) -> None:
            if self._wearable_handler and isinstance(data, dict):
                self._wearable_handler(data)

    # ------------------------------------------------------------------
    # Thread-safe outbound emitters
    # ------------------------------------------------------------------
    def emit_live_telemetry(self, payload: Dict[str, Any]) -> None:
        if self.socketio is not None:
            self.socketio.emit("live_telemetry", payload)

    def emit_distress_alert(self, alert_payload: Dict[str, Any]) -> None:
        if self.socketio is not None:
            self.socketio.emit("distress_alert", alert_payload)

    def emit_camera_status(self, meta: Dict[str, Any]) -> None:
        if self.socketio is not None:
            self.socketio.emit("camera_status", meta)

    def emit_pg_sync_update(self, summary: Dict[str, Any]) -> None:
        if self.socketio is not None:
            self.socketio.emit("pg_sync_update", summary)

    def emit_alert_feedback_updated(self, update: Dict[str, Any]) -> None:
        if self.socketio is not None:
            self.socketio.emit("alert_feedback_updated", update)
