"""
Adaption SFT/LoRA Dataset Exporter & Caregiver Feedback Loop (Pure CSV Storage).

Exports real-time .csv telemetry logs and caregiver confirm/dismiss labels from
`alerts/<patient_id>_alerts.csv` into Adaption-compatible JSONL training and
held-out test splits:
    - Guardrail: synthetic/simulated rows never enter test.jsonl.

Usage:
    python tools/export_adaption_dataset.py --patient patient_001
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import config  # noqa: E402
from core.local_store import LocalStore  # noqa: E402


def row_to_adaption_example(row: dict, label_override: str | None = None, is_synthetic: bool = False) -> dict:
    label = label_override or str(row.get("distress_state") or "NORMAL")
    observation = (
        f"patient_id={row.get('patient_id')} | "
        f"bpm={row.get('bpm')} | spo2={row.get('spo2')} | "
        f"accel_jerk={row.get('accel_jerk')} | audio_rms={row.get('audio_rms')} | "
        f"pose_agitation_score={row.get('pose_agitation_score')} | "
        f"face_distress_score={row.get('face_distress_score')} | "
        f"dominant_expression={row.get('dominant_expression')} | "
        f"signal_quality_flags={row.get('signal_quality_flags')}"
    )
    target_json = json.dumps(
        {
            "distress_class": label,
            "dominant_expression": row.get("dominant_expression") or "neutral",
            "caregiver_feedback": row.get("caregiver_feedback") or "none",
        }
    )
    return {
        "instruction": (
            "Classify patient bedside distress state from multimodal telemetry into JSON with keys "
            "distress_class (NORMAL|MILD_DISCOMFORT|DISTRESS_HIGH|MISSING_DATA), "
            "dominant_expression, caregiver_feedback."
        ),
        "input": observation,
        "output": target_json,
        "metadata": {
            "patient_id": row.get("patient_id"),
            "timestamp": row.get("timestamp"),
            "is_synthetic": is_synthetic,
        },
    }


def export_dataset(patient_id: str, out_dir: Path, is_synthetic: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(config.TELEMETRY_LOG_DIR.glob(f"{patient_id}_*.csv"))
    if not csv_files:
        return {"train_count": 0, "test_count": 0, "message": "No telemetry CSV files found."}

    frames = [pd.read_csv(p) for p in csv_files if p.stat().st_size > 0]
    if not frames:
        return {"train_count": 0, "test_count": 0, "message": "Telemetry CSV files are empty."}

    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["timestamp", "patient_id"])

    # Load caregiver confirm/dismiss overrides from local alerts CSV
    store = LocalStore()
    feedback_by_ts: dict[str, tuple[str, str]] = {}
    for act in store.get_alert_actions(patient_id, hours=24 * 365, limit=5000):
        fb = str(act.get("feedback") or "")
        ts = str(act.get("triggered_at") or "")
        if ts and fb in ("confirmed", "dismissed"):
            feedback_by_ts[ts] = (fb, str(act.get("distress_state") or "NORMAL"))

    examples = []
    for _, ser in df.iterrows():
        row = ser.where(pd.notna(ser), None).to_dict()
        ts = str(row.get("timestamp") or "")
        fb_info = feedback_by_ts.get(ts)
        override = None
        if fb_info:
            fb, orig_state = fb_info
            row["caregiver_feedback"] = fb
            override = "NORMAL" if fb == "dismissed" else orig_state
        elif str(row.get("caregiver_feedback")) == "dismissed":
            override = "NORMAL"
        examples.append(row_to_adaption_example(row, label_override=override, is_synthetic=is_synthetic))

    if is_synthetic:
        train_rows = examples
        test_rows = []
    else:
        split_idx = max(1, int(len(examples) * 0.8))
        train_rows = examples[:split_idx]
        test_rows = examples[split_idx:]

    train_path = out_dir / f"{patient_id}_train.jsonl"
    test_path = out_dir / f"{patient_id}_test.jsonl"
    train_path.write_text("\n".join(json.dumps(r) for r in train_rows) + ("\n" if train_rows else ""), encoding="utf-8")
    test_path.write_text("\n".join(json.dumps(r) for r in test_rows) + ("\n" if test_rows else ""), encoding="utf-8")

    return {
        "train_count": len(train_rows),
        "test_count": len(test_rows),
        "train_path": str(train_path),
        "test_path": str(test_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export HealzU CSV + Caregiver Feedback to Adaption JSONL")
    parser.add_argument("--patient", default=config.DEFAULT_PATIENT_ID)
    parser.add_argument("--out-dir", default=str(config.TELEMETRY_LOG_DIR / "adaption_exports"))
    parser.add_argument("--synthetic", action="store_true", help="Mark rows synthetic (excluded from test split)")
    args = parser.parse_args()

    result = export_dataset(args.patient, Path(args.out_dir), is_synthetic=args.synthetic)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
