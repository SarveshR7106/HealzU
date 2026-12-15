"""
Local CSV & JSON Cold-Path Storage for HealzU (Zero-Database / Zero-Latency).

Stores all long-lived HealzU records directly on disk under `backend/logs/telemetry/`:
    - classified_5min/<patient_id>_5min.csv   (5-minute aggregated status logs)
    - alerts/<patient_id>_alerts.csv          (triggered alerts + Confirm/Dismiss feedback)
    - baselines/<patient_id>.json             (patient profile & physiological baselines)
    - reports/<patient_id>_reports.json       (periodic Gemini report index + .md files)
"""

from __future__ import annotations

import csv
import json
import logging
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import config

logger = logging.getLogger("healzu.local_store")

CLASSIFIED_5MIN_COLUMNS = [
    "id",
    "patient_id",
    "window_start",
    "window_end",
    "sample_count",
    "mean_bpm",
    "max_bpm",
    "min_spo2",
    "mean_jerk",
    "max_audio_rms",
    "agitation_duration_sec",
    "mean_pose_agitation",
    "mean_face_distress",
    "dominant_expression",
    "classified_status",
    "confidence",
    "baseline_deviation_summary",
    "alert_count",
    "signal_availability",
    "created_at",
]

ALERTS_COLUMNS = [
    "alert_id",
    "patient_id",
    "triggered_at",
    "distress_state",
    "summary_explanation",
    "signals_changed",
    "confidence",
    "feedback",
    "caregiver_note",
    "responded_at",
]


class LocalStore:
    """Thread-safe local CSV/JSON storage manager replacing SQL databases."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self.base_dir = Path(base_dir or config.TELEMETRY_LOG_DIR)
        self.classified_dir = self.base_dir / "classified_5min"
        self.alerts_dir = self.base_dir / "alerts"
        self.baselines_dir = self.base_dir / "baselines"
        self.reports_dir = self.base_dir / "reports"
        self.ensure_dirs()

    def ensure_dirs(self) -> None:
        for d in (self.base_dir, self.classified_dir, self.alerts_dir, self.baselines_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_id(patient_id: str) -> str:
        return "".join(ch for ch in patient_id if ch.isalnum() or ch in ("-", "_")) or "patient_001"

    def init_default_profile(
        self,
        patient_id: str = config.DEFAULT_PATIENT_ID,
        display_name: str = config.DEFAULT_PATIENT_NAME,
    ) -> Dict[str, Any]:
        with self._lock:
            path = self.baselines_dir / f"{self._safe_id(patient_id)}.json"
            if path.exists():
                return json.loads(path.read_text(encoding="utf-8"))
            profile = {
                "patient_id": patient_id,
                "display_name": display_name,
                "room_label": "Bedside Unit 01",
                **config.DEFAULT_BASELINE,
                "notes": "Local CSV/JSON baseline profile (no TMP117).",
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
            return profile

    # ------------------------------------------------------------------
    # Baselines / Profiles (JSON)
    # ------------------------------------------------------------------
    def get_all_baselines(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            self.ensure_dirs()
            out: Dict[str, Dict[str, Any]] = {}
            for p in self.baselines_dir.glob("*.json"):
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    pid = data.get("patient_id") or p.stem
                    out[pid] = data
                except Exception as exc:
                    logger.warning("Failed reading baseline %s: %s", p, exc)
            return out

    def get_profile(self, patient_id: str) -> Dict[str, Any]:
        with self._lock:
            path = self.baselines_dir / f"{self._safe_id(patient_id)}.json"
            if path.exists():
                try:
                    return json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    pass
            return self.init_default_profile(patient_id, patient_id)

    def save_baseline(self, patient_id: str, baseline: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.ensure_dirs()
            profile = self.get_profile(patient_id)
            for key in ("baseline_bpm", "baseline_spo2", "baseline_jerk", "baseline_audio_rms"):
                if key in baseline and baseline[key] is not None:
                    profile[key] = float(baseline[key])
            profile["updated_at"] = datetime.now(timezone.utc).isoformat()
            path = self.baselines_dir / f"{self._safe_id(patient_id)}.json"
            path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
            return profile

    # ------------------------------------------------------------------
    # 5-Minute Classified Status History (CSV)
    # ------------------------------------------------------------------
    def _classified_csv_path(self, patient_id: str) -> Path:
        return self.classified_dir / f"{self._safe_id(patient_id)}_5min.csv"

    def append_5min_status(self, summary: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.ensure_dirs()
            pid = str(summary.get("patient_id") or config.DEFAULT_PATIENT_ID)
            path = self._classified_csv_path(pid)
            existing = self.get_5min_statuses(pid, hours=24 * 365, limit=100000)
            next_id = (max((int(r.get("id") or 0) for r in existing), default=0) + 1) if existing else 1

            record = {
                **summary,
                "id": next_id,
                "patient_id": pid,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            needs_header = (not path.exists()) or path.stat().st_size == 0
            with path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=CLASSIFIED_5MIN_COLUMNS)
                if needs_header:
                    writer.writeheader()
                writer.writerow({col: "" if record.get(col) is None else record.get(col) for col in CLASSIFIED_5MIN_COLUMNS})
                fh.flush()
                os.fsync(fh.fileno())
            return record

    def get_5min_statuses(self, patient_id: str, hours: int = 24, limit: int = 288) -> List[Dict[str, Any]]:
        with self._lock:
            path = self._classified_csv_path(patient_id)
            if not path.exists() or path.stat().st_size == 0:
                return []
            cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
            rows: List[Dict[str, Any]] = []
            with path.open("r", newline="", encoding="utf-8") as fh:
                for raw in csv.DictReader(fh):
                    end_dt = self._parse_dt(raw.get("window_end"))
                    if end_dt is not None and end_dt < cutoff:
                        continue
                    rows.append(self._coerce_5min_row(raw))
            rows.reverse()  # newest first
            return rows[:limit]

    # ------------------------------------------------------------------
    # Alerts & Caregiver Confirm/Dismiss Actions (CSV)
    # ------------------------------------------------------------------
    def _alerts_csv_path(self, patient_id: str) -> Path:
        return self.alerts_dir / f"{self._safe_id(patient_id)}_alerts.csv"

    def append_alert_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.ensure_dirs()
            pid = str(action.get("patient_id") or config.DEFAULT_PATIENT_ID)
            path = self._alerts_csv_path(pid)
            needs_header = (not path.exists()) or path.stat().st_size == 0
            row = {col: "" if action.get(col) is None else action.get(col) for col in ALERTS_COLUMNS}
            with path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=ALERTS_COLUMNS)
                if needs_header:
                    writer.writeheader()
                writer.writerow(row)
                fh.flush()
                os.fsync(fh.fileno())
            return action

    def update_alert_action_feedback(
        self,
        alert_id: str,
        patient_id: str,
        feedback: str,
        note: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            path = self._alerts_csv_path(patient_id)
            if not path.exists() or path.stat().st_size == 0:
                return None

            updated_row: Optional[Dict[str, Any]] = None
            all_rows: List[Dict[str, Any]] = []
            responded_at = datetime.now(timezone.utc).isoformat()

            with path.open("r", newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row.get("alert_id") == alert_id:
                        row["feedback"] = feedback
                        if note is not None:
                            row["caregiver_note"] = note
                        row["responded_at"] = responded_at
                        updated_row = dict(row)
                    all_rows.append(row)

            if updated_row is not None:
                tmp = path.with_suffix(".csv.tmp")
                with tmp.open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=ALERTS_COLUMNS)
                    writer.writeheader()
                    for r in all_rows:
                        writer.writerow({col: r.get(col, "") for col in ALERTS_COLUMNS})
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, path)

            return updated_row

    def get_alert_actions(self, patient_id: str, hours: int = 24, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            path = self._alerts_csv_path(patient_id)
            if not path.exists() or path.stat().st_size == 0:
                return []
            cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
            rows: List[Dict[str, Any]] = []
            with path.open("r", newline="", encoding="utf-8") as fh:
                for raw in csv.DictReader(fh):
                    ts = self._parse_dt(raw.get("triggered_at"))
                    if ts is not None and ts < cutoff:
                        continue
                    item = dict(raw)
                    try:
                        item["confidence"] = float(raw["confidence"]) if raw.get("confidence") else 0.0
                    except ValueError:
                        item["confidence"] = 0.0
                    rows.append(item)
            rows.reverse()
            return rows[:limit]

    # ------------------------------------------------------------------
    # Periodic Gemini Reports (JSON index + .md files)
    # ------------------------------------------------------------------
    def _reports_index_path(self, patient_id: str) -> Path:
        return self.reports_dir / f"{self._safe_id(patient_id)}_reports.json"

    def append_report(self, report: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.ensure_dirs()
            pid = str(report.get("patient_id") or config.DEFAULT_PATIENT_ID)
            index_path = self._reports_index_path(pid)
            items = self.get_reports(pid, limit=500)
            next_id = (max((int(r.get("id") or 0) for r in items), default=0) + 1) if items else 1

            now_dt = datetime.now(timezone.utc)
            md_filename = f"{self._safe_id(pid)}_{now_dt.strftime('%Y-%m-%d_%H%M%S')}.md"
            md_path = self.reports_dir / md_filename
            md_path.write_text(str(report.get("report_markdown") or ""), encoding="utf-8")

            record = {
                "id": next_id,
                "patient_id": pid,
                "period_start": report.get("period_start"),
                "period_end": report.get("period_end"),
                "status_counts": report.get("status_counts"),
                "trend_direction": report.get("trend_direction", "stable"),
                "report_markdown": report.get("report_markdown", ""),
                "markdown_file": str(md_path),
                "created_at": now_dt.isoformat(),
            }
            # Store newest first
            updated_list = [record] + items
            index_path.write_text(json.dumps(updated_list[:200], indent=2), encoding="utf-8")
            return record

    def get_reports(self, patient_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            index_path = self._reports_index_path(patient_id)
            if not index_path.exists():
                return []
            try:
                data = json.loads(index_path.read_text(encoding="utf-8"))
                return list(data)[:limit] if isinstance(data, list) else []
            except Exception as exc:
                logger.warning("Failed reading reports index %s: %s", index_path, exc)
                return []

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_dt(val: Optional[str]) -> Optional[datetime]:
        if not val:
            return None
        try:
            dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None

    @staticmethod
    def _coerce_5min_row(raw: Dict[str, str]) -> Dict[str, Any]:
        float_fields = (
            "mean_bpm",
            "max_bpm",
            "min_spo2",
            "mean_jerk",
            "max_audio_rms",
            "agitation_duration_sec",
            "mean_pose_agitation",
            "mean_face_distress",
            "confidence",
        )
        int_fields = ("id", "sample_count", "alert_count")
        out: Dict[str, Any] = dict(raw)
        for f in float_fields:
            v = raw.get(f, "")
            out[f] = float(v) if v not in ("", None) else None
        for f in int_fields:
            v = raw.get(f, "")
            out[f] = int(float(v)) if v not in ("", None) else 0
        return out
