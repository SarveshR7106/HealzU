"""
Software-only Hardware Telemetry Simulator for HealzU (No ESP32 Hardware Needed).

Streams realistic Wearable ESP32 (MAX30102, MPU6050, MAX9814 — no TMP117) and
Vision (pose_agitation_score, face_distress_score, dominant_expression) telemetry
into the running Flask server so you can test and demo the full software pipeline
end-to-end before hardware arrives.

Usage:
    python tools/simulate_hardware.py --scenario cycle --duration 60
    python tools/simulate_hardware.py --scenario distress_high --duration 15
"""

from __future__ import annotations

import argparse
import math
import random
import time
from typing import Dict, Optional

import requests


def generate_tick(scenario: str, t: float) -> Dict[str, Optional[dict]]:
    """Produce one synchronized wearable + vision payload for the given scenario."""
    if scenario == "cycle":
        phase = int(t // 15) % 4
        scenario = ("normal", "mild_discomfort", "distress_high", "normal")[phase]

    if scenario == "normal":
        return {
            "wearable": {
                "bpm": round(74.0 + 2.5 * math.sin(t * 0.4) + random.uniform(-1, 1), 1),
                "spo2": round(98.0 + random.uniform(-0.5, 0.5), 1),
                "accel_jerk": round(0.14 + random.uniform(0.0, 0.08), 3),
                "audio_rms": round(0.03 + random.uniform(0.0, 0.02), 4),
            },
            "vision": {
                "pose_agitation_score": round(0.10 + random.uniform(0.0, 0.06), 3),
                "face_distress_score": round(0.08 + random.uniform(0.0, 0.06), 3),
                "dominant_expression": "neutral",
            },
        }

    if scenario == "mild_discomfort":
        return {
            "wearable": {
                "bpm": round(92.0 + random.uniform(-2, 3), 1),
                "spo2": round(94.8 + random.uniform(-0.6, 0.4), 1),
                "accel_jerk": round(1.5 + random.uniform(-0.2, 0.3), 3),
                "audio_rms": round(0.22 + random.uniform(0.0, 0.04), 4),
            },
            "vision": {
                "pose_agitation_score": round(0.52 + random.uniform(-0.05, 0.08), 3),
                "face_distress_score": round(0.47 + random.uniform(-0.04, 0.06), 3),
                "dominant_expression": "restless",
            },
        }

    if scenario == "distress_high":
        return {
            "wearable": {
                "bpm": round(112.0 + random.uniform(-2, 5), 1),
                "spo2": round(91.2 + random.uniform(-0.8, 0.5), 1),
                "accel_jerk": round(2.9 + random.uniform(-0.2, 0.5), 3),
                "audio_rms": round(0.41 + random.uniform(0.0, 0.07), 4),
            },
            "vision": {
                "pose_agitation_score": round(0.82 + random.uniform(-0.05, 0.1), 3),
                "face_distress_score": round(0.76 + random.uniform(-0.05, 0.1), 3),
                "dominant_expression": "grimace_pain",
            },
        }

    if scenario == "missing_camera":
        return {
            "wearable": {
                "bpm": round(96.0 + random.uniform(-2, 3), 1),
                "spo2": round(94.0 + random.uniform(-0.5, 0.5), 1),
                "accel_jerk": round(1.8 + random.uniform(0.0, 0.3), 3),
                "audio_rms": round(0.25 + random.uniform(0.0, 0.04), 4),
            },
            "vision": None,
        }

    # missing_wearable
    return {
        "wearable": None,
        "vision": {
            "pose_agitation_score": round(0.75 + random.uniform(-0.05, 0.1), 3),
            "face_distress_score": round(0.70 + random.uniform(-0.05, 0.1), 3),
            "dominant_expression": "grimace_pain",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HealzU Hardware Telemetry Simulator")
    parser.add_argument("--url", default="http://localhost:5000", help="Flask server base URL")
    parser.add_argument("--patient", default="patient_001", help="Target patient_id")
    parser.add_argument(
        "--scenario",
        default="cycle",
        choices=["normal", "mild_discomfort", "distress_high", "cycle", "missing_camera", "missing_wearable"],
    )
    parser.add_argument("--duration", type=int, default=45, help="Simulation duration in seconds")
    parser.add_argument("--hz", type=float, default=2.0, help="Telemetry packets per second")
    args = parser.parse_args()

    interval = 1.0 / max(0.2, args.hz)
    start = time.time()
    step = 0

    print(f"Streaming '{args.scenario}' telemetry for {args.patient} -> {args.url} ({args.duration}s @ {args.hz} Hz)")
    while (time.time() - start) < args.duration:
        elapsed = time.time() - start
        tick = generate_tick(args.scenario, elapsed)
        try:
            if tick["vision"] is not None:
                requests.post(
                    f"{args.url}/api/telemetry/vision",
                    json={"patient_id": args.patient, **tick["vision"], "trigger_fusion": tick["wearable"] is None},
                    timeout=2.0,
                )
            if tick["wearable"] is not None:
                resp = requests.post(
                    f"{args.url}/api/telemetry/wearable",
                    json={"patient_id": args.patient, **tick["wearable"]},
                    timeout=2.0,
                )
                state = resp.json().get("fused", {}).get("distress_state")
            else:
                state = "vision_only"
            step += 1
            if step % 4 == 0:
                print(f"[{elapsed:5.1f}s] step={step} state={state}")
        except requests.RequestException as exc:
            print(f"[{elapsed:5.1f}s] Connection warning: {exc}")
        time.sleep(interval)

    print("Simulation finished.")


if __name__ == "__main__":
    main()
