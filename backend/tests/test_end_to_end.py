"""
End-to-end integration tests for HealzU software stack (pure CSV/JSON storage, no DB, no hardware).
Works with both `pytest` and `python -m unittest` inside `backend/.venv`.
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


class TestHealzUEndToEnd(unittest.TestCase):
    def test_full_csv_software_pipeline(self) -> None:
        import config
        from core.csv_logger import CSVLogger
        from core.fusion_engine import FusionEngine
        from core.local_store import LocalStore
        from core.state_manager import StateManager
        from services.adaption_service import AdaptionService
        from services.elevenlabs_service import ElevenLabsService
        from services.gemini_service import GeminiService
        from workers.summary_scheduler import SummaryScheduler

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            orig_tel = config.TELEMETRY_LOG_DIR
            orig_rep = config.REPORTS_LOG_DIR
            config.TELEMETRY_LOG_DIR = tmp_path
            config.REPORTS_LOG_DIR = tmp_path / "reports"
            config.REPORTS_LOG_DIR.mkdir(parents=True, exist_ok=True)

            store = LocalStore(base_dir=tmp_path)
            store.init_default_profile("patient_001", "Bedside Patient 01")

            sm = StateManager()
            cl = CSVLogger(log_dir=tmp_path, flush_interval=0.2)
            cl.start()
            ad = AdaptionService()
            gm = GeminiService()
            el = ElevenLabsService()
            # Keep unit test deterministic and offline even when .env has live API keys
            gm._client = None
            el._client = None
            fe = FusionEngine(sm, cl, store, ad, gm, el)

            try:
                # 1. Simulate vision + high-distress wearable telemetry
                sm.update_vision(
                    "patient_001",
                    {
                        "pose_agitation_score": 0.85,
                        "face_distress_score": 0.77,
                        "dominant_expression": "grimace_pain",
                    },
                )
                sm.set_camera_meta(connected=True, last_frame_epoch=time.time())
                sm.update_wearable(
                    "patient_001",
                    {"bpm": 115.0, "spo2": 91.0, "accel_jerk": 3.1, "audio_rms": 0.42},
                )

                r1 = fe.evaluate_and_fuse("patient_001")
                r2 = fe.evaluate_and_fuse("patient_001")
                self.assertEqual(r1["distress_state"], "DISTRESS_HIGH")
                self.assertTrue(r2["alert_triggered"])

                # Wait briefly for async alert worker + CSV flush
                actions = []
                for _ in range(30):
                    actions = store.get_alert_actions("patient_001", hours=24)
                    if actions:
                        break
                    time.sleep(0.1)
                cl.flush_now()

                csv_path = cl.get_csv_path("patient_001")
                self.assertTrue(csv_path.exists())
                lines = csv_path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), 3)

                # 2. Verify alerts CSV persisted & Confirm updates both alerts CSV and raw CSV
                self.assertEqual(len(actions), 1)
                alert_id = actions[0]["alert_id"]
                alert_ts = actions[0]["triggered_at"]

                updated_alert = store.update_alert_action_feedback(alert_id, "patient_001", "confirmed")
                self.assertIsNotNone(updated_alert)
                self.assertEqual(updated_alert["feedback"], "confirmed")

                updated_raw_csv = cl.update_caregiver_feedback("patient_001", alert_ts, "confirmed")
                self.assertTrue(updated_raw_csv)
                self.assertIn("confirmed", csv_path.read_text(encoding="utf-8"))

                # 3. Verify 5-minute pandas aggregation writes 1 classified_5min CSV row
                scheduler = SummaryScheduler(sm, cl, store, gm)
                summary = scheduler.sync_patient_window("patient_001", minutes=5)
                self.assertIsNotNone(summary)
                self.assertEqual(summary["sample_count"], 2)
                self.assertEqual(summary["classified_status"], "DISTRESS_HIGH")
                self.assertEqual(len(store.get_5min_statuses("patient_001", hours=24)), 1)

                # 4. Verify Periodic Markdown Report + Gemini Q&A
                report = scheduler.generate_periodic_report_for_patient("patient_001", hours=4)
                self.assertIsNotNone(report)
                self.assertTrue(Path(report["markdown_file"]).exists())
                self.assertEqual(len(store.get_reports("patient_001")), 1)

                qa = gm.answer_caregiver_question(
                    "patient_001",
                    "How many discomfort intervals happened?",
                    [summary],
                    [report],
                    actions,
                )
                self.assertIn("patient_001", qa)
            finally:
                cl.stop()
                config.TELEMETRY_LOG_DIR = orig_tel
                config.REPORTS_LOG_DIR = orig_rep


if __name__ == "__main__":
    unittest.main()
