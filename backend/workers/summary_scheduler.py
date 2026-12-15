"""
5-Minute CSV Classified Summary Scheduler & Periodic Gemini Evaluation Reporter.

Pure local CSV/JSON/Markdown workflow (zero database latency):
- Every 5 minutes (`SUMMARY_SYNC_INTERVAL_MINUTES`), reads the latest 5-minute slice
  from `backend/logs/telemetry/<patient_id>_<YYYY-MM-DD>.csv` via pandas, aggregates
  summary vitals & classified distress status, and appends ONE row to:
      `backend/logs/telemetry/classified_5min/<patient_id>_5min.csv`
- Every `REPORT_INTERVAL_HOURS`, reads the 5-minute classified CSV + alerts CSV and
  invokes `gemini_service.generate_periodic_report()` to save a longitudinal `.md`
  report under `backend/logs/telemetry/reports/`.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

try:
    from apscheduler.schedulers.background import BackgroundScheduler
except ImportError:  # pragma: no cover
    BackgroundScheduler = None  # type: ignore

import config
from core.csv_logger import CSVLogger
from core.local_store import LocalStore
from core.state_manager import StateManager
from services.gemini_service import GeminiService

logger = logging.getLogger("healzu.scheduler")


class SummaryScheduler:
    """APScheduler coordinator for 5-minute CSV summaries & periodic Gemini reports."""

    def __init__(
        self,
        state_manager: StateManager,
        csv_logger: CSVLogger,
        local_store: LocalStore,
        gemini_service: GeminiService,
        emit_sync_event_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.state = state_manager
        self.csv_logger = csv_logger
        self.local_store = local_store
        self.gemini = gemini_service
        self.emit_sync_event_cb = emit_sync_event_cb
        self._scheduler = BackgroundScheduler(timezone="UTC") if BackgroundScheduler is not None else None

    def start(self) -> None:
        if self._scheduler is None:
            logger.warning("APScheduler not installed; automatic 5-min background schedule disabled.")
            return
        if self._scheduler.running:
            return
        self._scheduler.add_job(
            self.sync_all_patients_5min,
            trigger="interval",
            minutes=config.SUMMARY_SYNC_INTERVAL_MINUTES,
            id="healzu_5min_csv_summary",
            replace_existing=True,
            max_instances=1,
        )
        self._scheduler.add_job(
            self.generate_all_periodic_reports,
            trigger="interval",
            hours=config.REPORT_INTERVAL_HOURS,
            id="healzu_periodic_report",
            replace_existing=True,
            max_instances=1,
        )
        self._scheduler.start()
        logger.info(
            "SummaryScheduler started (5-min CSV summary every %d min, Gemini report every %d hr).",
            config.SUMMARY_SYNC_INTERVAL_MINUTES,
            config.REPORT_INTERVAL_HOURS,
        )

    def stop(self) -> None:
        if self._scheduler is not None and self._scheduler.running:
            self._scheduler.shutdown(wait=False)
            logger.info("SummaryScheduler stopped.")

    def sync_all_patients_5min(self) -> List[Dict[str, Any]]:
        """Aggregate the past 5 minutes of raw .csv telemetry into classified_5min CSV."""
        self.csv_logger.flush_now()
        results: List[Dict[str, Any]] = []
        for pid in self.state.get_active_patient_ids():
            summary = self.sync_patient_window(pid, minutes=config.SUMMARY_SYNC_INTERVAL_MINUTES)
            if summary is not None:
                results.append(summary)
        return results

    def sync_patient_window(
        self,
        patient_id: str,
        minutes: int = config.SUMMARY_SYNC_INTERVAL_MINUTES,
    ) -> Optional[Dict[str, Any]]:
        """Read latest N-minute raw CSV slice for `patient_id` and append one 5-min summary row."""
        window_end = datetime.now(timezone.utc)
        window_start = window_end - timedelta(minutes=minutes)

        csv_path = self.csv_logger.get_csv_path(patient_id, window_end)
        df_slice = self._read_csv_window(csv_path, window_start, window_end)

        if window_start.date() != window_end.date():
            prev_csv = self.csv_logger.get_csv_path(patient_id, window_start)
            df_prev = self._read_csv_window(prev_csv, window_start, window_end)
            if not df_prev.empty:
                df_slice = pd.concat([df_prev, df_slice], ignore_index=True)

        summary = self._aggregate_dataframe(patient_id, df_slice, window_start, window_end)
        persisted = self.local_store.append_5min_status(summary)

        if self.emit_sync_event_cb:
            self.emit_sync_event_cb(persisted)
        logger.info(
            "Archived 5-min CSV summary for %s -> %s (%d samples)",
            patient_id,
            persisted["classified_status"],
            persisted["sample_count"],
        )
        return persisted

    def generate_all_periodic_reports(self) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for pid in self.state.get_active_patient_ids():
            rep = self.generate_periodic_report_for_patient(pid, hours=config.REPORT_INTERVAL_HOURS)
            if rep:
                results.append(rep)
        return results

    def generate_periodic_report_for_patient(
        self,
        patient_id: str,
        hours: int = config.REPORT_INTERVAL_HOURS,
    ) -> Optional[Dict[str, Any]]:
        """Aggregate 5-min CSV history over `hours` and generate a Gemini Markdown report."""
        period_end = datetime.now(timezone.utc)
        period_start = period_end - timedelta(hours=hours)

        profile_dict = self.local_store.get_profile(patient_id)
        status_dicts = list(reversed(self.local_store.get_5min_statuses(patient_id, hours=hours, limit=288)))
        action_dicts = list(reversed(self.local_store.get_alert_actions(patient_id, hours=hours, limit=100)))

        generated = self.gemini.generate_periodic_report(profile_dict, status_dicts, action_dicts)
        counts: Dict[str, int] = {}
        for row in status_dicts:
            st = row["classified_status"]
            counts[st] = counts.get(st, 0) + 1

        report_dict = self.local_store.append_report(
            {
                "patient_id": patient_id,
                "period_start": period_start.isoformat(),
                "period_end": period_end.isoformat(),
                "status_counts": json.dumps(counts),
                "trend_direction": generated["trend_direction"],
                "report_markdown": generated["report_markdown"],
            }
        )
        logger.info("Generated periodic Gemini report #%s for %s", report_dict["id"], patient_id)
        return report_dict

    # ------------------------------------------------------------------
    # CSV slice reading & pandas aggregation
    # ------------------------------------------------------------------
    @staticmethod
    def _read_csv_window(csv_path: Path, window_start: datetime, window_end: datetime) -> pd.DataFrame:
        if not csv_path.exists() or csv_path.stat().st_size == 0:
            return pd.DataFrame()
        try:
            df = pd.read_csv(csv_path)
            if df.empty or "timestamp" not in df.columns:
                return pd.DataFrame()
            df["_ts"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
            df = df.dropna(subset=["_ts"])
            mask = (df["_ts"] >= window_start) & (df["_ts"] <= window_end)
            return df.loc[mask].copy()
        except Exception as exc:
            logger.warning("Error reading CSV slice %s: %s", csv_path, exc)
            return pd.DataFrame()

    def _aggregate_dataframe(
        self,
        patient_id: str,
        df: pd.DataFrame,
        window_start: datetime,
        window_end: datetime,
    ) -> Dict[str, Any]:
        baseline = self.state.get_baseline(patient_id)
        if df.empty:
            return {
                "patient_id": patient_id,
                "window_start": window_start.isoformat(),
                "window_end": window_end.isoformat(),
                "sample_count": 0,
                "mean_bpm": None,
                "max_bpm": None,
                "min_spo2": None,
                "mean_jerk": None,
                "max_audio_rms": None,
                "agitation_duration_sec": 0.0,
                "mean_pose_agitation": None,
                "mean_face_distress": None,
                "dominant_expression": "unknown",
                "classified_status": "MISSING_DATA",
                "confidence": 1.0,
                "baseline_deviation_summary": "No telemetry samples recorded in this 5-minute window.",
                "alert_count": 0,
                "signal_availability": "none",
            }

        for col in ("bpm", "spo2", "accel_jerk", "audio_rms", "pose_agitation_score", "face_distress_score"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        mean_bpm = self._nan_to_none(df["bpm"].mean())
        max_bpm = self._nan_to_none(df["bpm"].max())
        min_spo2 = self._nan_to_none(df["spo2"].min())
        mean_jerk = self._nan_to_none(df["accel_jerk"].mean())
        max_audio_rms = self._nan_to_none(df["audio_rms"].max())
        mean_pose = self._nan_to_none(df["pose_agitation_score"].mean())
        mean_face = self._nan_to_none(df["face_distress_score"].mean())

        agitated_mask = (df["pose_agitation_score"].fillna(0) >= config.POSE_AGITATION_MILD) | (
            df["accel_jerk"].fillna(0) >= config.JERK_MILD_THRESHOLD
        )
        total_span_sec = max(1.0, (df["_ts"].max() - df["_ts"].min()).total_seconds())
        sec_per_sample = total_span_sec / max(1, len(df))
        agitation_duration_sec = round(float(agitated_mask.sum()) * sec_per_sample, 1)

        expr_series = df["dominant_expression"].dropna().astype(str)
        expr_filtered = expr_series[~expr_series.isin(["unknown", "camera_offline", ""])]
        dominant_expression = str(expr_filtered.mode().iloc[0]) if not expr_filtered.empty else "neutral"

        state_series = df["distress_state"].dropna().astype(str)
        if (state_series == "DISTRESS_HIGH").mean() >= 0.15 or (state_series == "DISTRESS_HIGH").sum() >= 3:
            classified_status = "DISTRESS_HIGH"
            confidence = 0.88
        elif (state_series.isin(["MILD_DISCOMFORT", "DISTRESS_HIGH"])).mean() >= 0.20:
            classified_status = "MILD_DISCOMFORT"
            confidence = 0.80
        elif (state_series == "MISSING_DATA").mean() >= 0.70:
            classified_status = "MISSING_DATA"
            confidence = 0.90
        else:
            classified_status = "NORMAL"
            confidence = 0.86

        alert_bool = df["alert_triggered"].astype(str).str.lower().isin(["true", "1", "yes"])
        alert_count = int(alert_bool.sum())

        has_wearable = df["bpm"].notna().any() or df["accel_jerk"].notna().any()
        has_camera = df["pose_agitation_score"].notna().any() or df["face_distress_score"].notna().any()
        if has_wearable and has_camera:
            availability = "wearable+camera"
        elif has_wearable:
            availability = "wearable_only"
        elif has_camera:
            availability = "camera_only"
        else:
            availability = "none"

        deviations: List[str] = []
        if mean_bpm is not None:
            delta_bpm = mean_bpm - baseline["baseline_bpm"]
            deviations.append(f"BPM {delta_bpm:+.1f} vs baseline ({mean_bpm:.1f})")
        if min_spo2 is not None:
            deviations.append(f"Min SpO2 {min_spo2:.1f}%")
        if mean_pose is not None:
            deviations.append(f"Mean pose agitation {mean_pose:.2f}")
        if mean_face is not None:
            deviations.append(f"Mean face distress {mean_face:.2f}")

        return {
            "patient_id": patient_id,
            "window_start": window_start.isoformat(),
            "window_end": window_end.isoformat(),
            "sample_count": int(len(df)),
            "mean_bpm": round(mean_bpm, 2) if mean_bpm is not None else None,
            "max_bpm": round(max_bpm, 2) if max_bpm is not None else None,
            "min_spo2": round(min_spo2, 2) if min_spo2 is not None else None,
            "mean_jerk": round(mean_jerk, 3) if mean_jerk is not None else None,
            "max_audio_rms": round(max_audio_rms, 4) if max_audio_rms is not None else None,
            "agitation_duration_sec": agitation_duration_sec,
            "mean_pose_agitation": round(mean_pose, 3) if mean_pose is not None else None,
            "mean_face_distress": round(mean_face, 3) if mean_face is not None else None,
            "dominant_expression": dominant_expression,
            "classified_status": classified_status,
            "confidence": confidence,
            "baseline_deviation_summary": "; ".join(deviations) if deviations else "No numeric vitals available.",
            "alert_count": alert_count,
            "signal_availability": availability,
        }

    @staticmethod
    def _nan_to_none(val: Any) -> Optional[float]:
        if val is None or pd.isna(val):
            return None
        return float(val)
