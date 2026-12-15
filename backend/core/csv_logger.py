"""
Real-time non-blocking .csv telemetry logger (Hot Path).

Appends synchronized wearable + vision + fusion rows to:
    backend/logs/telemetry/<patient_id>_<YYYY-MM-DD>.csv

Buffers writes in a thread-safe queue and flushes to disk every 1.0 second
so high-frequency telemetry never blocks ingestion and external readers can
inspect the .csv in real time.
"""

from __future__ import annotations

import csv
import logging
import os
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import config

logger = logging.getLogger("healzu.csv")

CSV_COLUMNS: List[str] = [
    "timestamp",
    "patient_id",
    "bpm",
    "spo2",
    "accel_jerk",
    "audio_rms",
    "pose_agitation_score",
    "face_distress_score",
    "dominant_expression",
    "posture_label",
    "movement_status",
    "emotion_label",
    "audio_event_class",
    "audio_event_label",
    "physiological_state",
    "sensor_anomaly_score",
    "anomaly_flags",
    "signal_quality_flags",
    "distress_state",
    "alert_triggered",
    "caregiver_feedback",
]


class CSVLogger:
    """Thread-safe buffered CSV appender with 1-second periodic disk flushes."""

    def __init__(
        self,
        log_dir: Optional[Path] = None,
        flush_interval: float = config.CSV_FLUSH_INTERVAL_SECONDS,
    ) -> None:
        self.log_dir = Path(log_dir or config.TELEMETRY_LOG_DIR)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.flush_interval = max(0.2, float(flush_interval))

        self._queue: queue.Queue[Dict[str, Any]] = queue.Queue(maxsize=10000)
        self._file_lock = threading.Lock()
        self._handles: Dict[Path, Any] = {}
        self._writers: Dict[Path, csv.DictWriter] = {}
        self._stop_event = threading.Event()
        self._flusher_thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the background 1.0-second CSV flusher daemon."""
        if self._flusher_thread and self._flusher_thread.is_alive():
            return
        self._stop_event.clear()
        self._flusher_thread = threading.Thread(
            target=self._run_flush_loop,
            name="HealzU-CSVFlusher",
            daemon=True,
        )
        self._flusher_thread.start()
        logger.info("CSVLogger started (dir=%s, flush_interval=%.1fs)", self.log_dir, self.flush_interval)

    def stop(self) -> None:
        """Drain remaining queued rows, flush, and close open file handles."""
        self._stop_event.set()
        if self._flusher_thread and self._flusher_thread.is_alive():
            self._flusher_thread.join(timeout=3.0)
        self._drain_and_flush()
        with self._file_lock:
            for fh in self._handles.values():
                try:
                    fh.flush()
                    fh.close()
                except OSError:
                    pass
            self._handles.clear()
            self._writers.clear()
        logger.info("CSVLogger stopped cleanly.")

    def get_csv_path(self, patient_id: str, dt: Optional[datetime] = None) -> Path:
        """Return date-stamped CSV path for a given patient and UTC date."""
        ref_dt = dt or datetime.now(timezone.utc)
        safe_pid = "".join(ch for ch in patient_id if ch.isalnum() or ch in ("-", "_")) or "patient_001"
        filename = f"{safe_pid}_{ref_dt.strftime('%Y-%m-%d')}.csv"
        return self.log_dir / filename

    def log_row(self, row: Dict[str, Any]) -> None:
        """Enqueue a synchronized telemetry row without blocking the caller."""
        formatted = {col: row.get(col, "") for col in CSV_COLUMNS}
        if not formatted["timestamp"]:
            formatted["timestamp"] = datetime.now(timezone.utc).isoformat()
        if not formatted["patient_id"]:
            formatted["patient_id"] = config.DEFAULT_PATIENT_ID
        if formatted["alert_triggered"] == "":
            formatted["alert_triggered"] = False
        if not formatted["caregiver_feedback"]:
            formatted["caregiver_feedback"] = "none"

        try:
            self._queue.put_nowait(formatted)
        except queue.Full:
            # Drop oldest queued item if completely saturated to keep real-time path non-blocking
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(formatted)
            except queue.Empty:
                pass
            logger.warning("CSVLogger queue saturated; dropped oldest buffered row.")

    def flush_now(self) -> None:
        """Force immediate drain and flush (useful prior to 5-minute sync reads)."""
        self._drain_and_flush()

    def update_caregiver_feedback(
        self,
        patient_id: str,
        timestamp_iso: str,
        feedback: str,
    ) -> bool:
        """
        Update the `caregiver_feedback` column on the alert row matching `timestamp_iso`
        in the date-stamped CSV file. Returns True if a matching row was updated.
        """
        self._drain_and_flush()
        target_dt = self._parse_utc(timestamp_iso) or datetime.now(timezone.utc)
        target_path = self.get_csv_path(patient_id, target_dt)
        if not target_path.exists():
            return False

        updated = False
        with self._file_lock:
            # Close cached handle for this file before rewriting
            if target_path in self._handles:
                try:
                    self._handles[target_path].flush()
                    self._handles[target_path].close()
                except OSError:
                    pass
                self._handles.pop(target_path, None)
                self._writers.pop(target_path, None)

            rows: List[Dict[str, str]] = []
            with target_path.open("r", newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    row_ts = row.get("timestamp", "")
                    row_dt = self._parse_utc(row_ts)
                    is_match = row_ts == timestamp_iso or (
                        row_dt is not None and abs((row_dt - target_dt).total_seconds()) < 0.005
                    )
                    if is_match:
                        row["caregiver_feedback"] = feedback
                        updated = True
                    rows.append(row)

            if updated:
                tmp_path = target_path.with_suffix(".csv.tmp")
                with tmp_path.open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
                    writer.writeheader()
                    for row in rows:
                        writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, target_path)

        return updated

    @staticmethod
    def _parse_utc(ts_str: str) -> Optional[datetime]:
        if not ts_str:
            return None
        try:
            dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            return None

    # ------------------------------------------------------------------
    # Internal buffered writer
    # ------------------------------------------------------------------
    def _run_flush_loop(self) -> None:
        while not self._stop_event.is_set():
            time.sleep(self.flush_interval)
            self._drain_and_flush()

    def _get_writer(self, path: Path) -> csv.DictWriter:
        writer = self._writers.get(path)
        if writer is not None:
            return writer

        needs_header = (not path.exists()) or path.stat().st_size == 0
        fh = path.open("a", newline="", encoding="utf-8")
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if needs_header:
            writer.writeheader()
        self._handles[path] = fh
        self._writers[path] = writer
        return writer

    def _drain_and_flush(self) -> None:
        batch: List[Dict[str, Any]] = []
        while True:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                break

        if not batch:
            with self._file_lock:
                for fh in self._handles.values():
                    try:
                        fh.flush()
                    except OSError:
                        pass
            return

        with self._file_lock:
            touched_handles = set()
            for row in batch:
                try:
                    dt = datetime.fromisoformat(str(row["timestamp"]).replace("Z", "+00:00"))
                except ValueError:
                    dt = datetime.now(timezone.utc)
                path = self.get_csv_path(str(row["patient_id"]), dt)
                writer = self._get_writer(path)
                writer.writerow(row)
                touched_handles.add(path)

            for path in touched_handles:
                fh = self._handles.get(path)
                if fh is not None:
                    try:
                        fh.flush()
                        os.fsync(fh.fileno())
                    except OSError as exc:
                        logger.debug("Flush/fsync warning for %s: %s", path, exc)
