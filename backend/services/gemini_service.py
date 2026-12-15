"""
Gemini API Service using the current `google-genai` Interactions SDK (`gemini-4-hydrogen`).

Provides:
1. Plain-language, uncertainty-aware alert explanations (never diagnosing).
2. Caregiver Q&A grounded in 5-minute classified CSV history and reports.
3. Periodic longitudinal patient health evaluation reports.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

import config

logger = logging.getLogger("healzu.gemini")

try:
    from google import genai
except ImportError:  # pragma: no cover
    genai = None  # type: ignore


class GeminiService:
    """Wrapper over google-genai Interactions API with safe deterministic fallbacks."""

    def __init__(self) -> None:
        self.api_key = config.GEMINI_API_KEY.strip()
        self.model = config.GEMINI_MODEL
        self._client = None

        if genai is not None and self.api_key and not self.api_key.startswith("your_"):
            try:
                self._client = genai.Client(api_key=self.api_key)
                logger.info("GeminiService initialized with model=%s", self.model)
            except Exception as exc:
                logger.warning("Failed to initialize Gemini client: %s", exc)
        else:
            logger.info("GeminiService running in local fallback mode (no valid GEMINI_API_KEY set).")

    def _call_gemini(self, system_instruction: str, prompt: str, max_output_tokens: int = 400) -> str | None:
        if self._client is None:
            return None

        candidates = [self.model]
        if "gemini-3.5-flash-lite" not in candidates:
            candidates.append("gemini-3.5-flash-lite")

        for model_name in candidates:
            gen_cfg: Dict[str, Any] = {"max_output_tokens": max(max_output_tokens, 300)}
            if model_name.startswith("gemini-4"):
                gen_cfg["thinking_level"] = "minimal"
            try:
                interaction = self._client.interactions.create(
                    model=model_name,
                    system_instruction=system_instruction,
                    input=prompt,
                    generation_config=gen_cfg,
                    timeout=15.0,
                )
                text = (getattr(interaction, "output_text", None) or "").strip()
                if not text and getattr(interaction, "steps", None):
                    chunks: List[str] = []
                    for step in interaction.steps:
                        if getattr(step, "type", None) == "model_output":
                            for part in getattr(step, "content", None) or []:
                                if getattr(part, "type", None) == "text" and getattr(part, "text", None):
                                    chunks.append(part.text)
                    text = "".join(chunks).strip()
                if text:
                    return text
                logger.warning("Gemini model %s returned empty/incomplete output; trying fallback.", model_name)
            except Exception as exc:
                logger.warning("Gemini API call failed on %s (%s); trying fallback.", model_name, exc)
        return None

    # ------------------------------------------------------------------
    # 1. Explainable Alert Generation
    # ------------------------------------------------------------------
    def generate_alert_explanation(self, context: Dict[str, Any]) -> str:
        """
        Generate a concise, plain-language caregiver alert explanation.
        Must state which signals changed relative to baseline, communicate
        uncertainty honestly, and NEVER issue a medical diagnosis.
        """
        system_instruction = (
            "You are HealzU's bedside caregiver assistant. Explain multimodal sensor and camera "
            "alerts in 2-3 calm, clear sentences suitable to be spoken aloud. Explicitly mention "
            "which signals changed compared to the patient's baseline and note uncertainty or any "
            "offline sensor nodes. NEVER diagnose a medical condition or prescribe treatment."
        )
        prompt = f"Alert context JSON:\n{json.dumps(context, default=str)}"

        ai_text = self._call_gemini(system_instruction, prompt, max_output_tokens=220)
        if ai_text:
            return ai_text

        # Deterministic, uncertainty-aware fallback
        state = context.get("distress_state", "MILD_DISCOMFORT")
        signals = context.get("signals_changed") or []
        confidence = float(context.get("confidence", 0.0))
        flags = context.get("signal_quality_flags", "OK")

        signal_phrase = ", ".join(signals[:3]) if signals else "multimodal agitation indicators"
        caveat = ""
        if flags != "OK":
            caveat = f" Note: signal status reports {flags.replace('|', ', ')}, which increases uncertainty."

        severity_label = "possible significant discomfort" if state == "DISTRESS_HIGH" else "possible mild discomfort"
        return (
            f"HealzU detected {severity_label} (confidence {int(confidence * 100)}%). "
            f"Observed changes relative to baseline: {signal_phrase}. "
            f"Please check on the patient in person to confirm.{caveat}"
        )

    # ------------------------------------------------------------------
    # 2. Caregiver History Q&A
    # ------------------------------------------------------------------
    def answer_caregiver_question(
        self,
        patient_id: str,
        question: str,
        history_rows: List[Dict[str, Any]],
        reports: List[Dict[str, Any]],
        recent_actions: List[Dict[str, Any]],
    ) -> str:
        """Answer caregiver questions grounded strictly in 5-minute classified CSV records."""
        system_instruction = (
            "You are HealzU's caregiver history assistant. Answer questions ONLY using the provided "
            "5-minute aggregated status CSV logs, caregiver feedback actions, and periodic reports. "
            "Do not invent metrics or make medical diagnoses. If data is missing or a node was offline, say so clearly."
        )
        payload = {
            "patient_id": patient_id,
            "question": question,
            "classified_5min_history": history_rows[-48:],
            "recent_caregiver_actions": recent_actions[-20:],
            "latest_reports": reports[-3:],
        }
        prompt = f"Caregiver question and grounded CSV history records:\n{json.dumps(payload, default=str)}"

        ai_text = self._call_gemini(system_instruction, prompt, max_output_tokens=500)
        if ai_text:
            return ai_text

        # Grounded local summary fallback
        if not history_rows:
            return (
                f"No 5-minute classified CSV records are stored yet for {patient_id}. "
                "Once the 5-minute summary scheduler runs (or you click Sync 5-Min Now), I can summarize trends here."
            )

        counts: Dict[str, int] = {}
        bpms = [r["mean_bpm"] for r in history_rows if r.get("mean_bpm") is not None]
        spo2s = [r["min_spo2"] for r in history_rows if r.get("min_spo2") is not None]
        for r in history_rows:
            st = r.get("classified_status", "UNKNOWN")
            counts[st] = counts.get(st, 0) + 1

        avg_bpm = f"{sum(bpms) / len(bpms):.1f} BPM" if bpms else "N/A"
        min_spo2 = f"{min(spo2s):.1f}%" if spo2s else "N/A"
        latest = history_rows[-1]
        return (
            f"Across {len(history_rows)} five-minute intervals for {patient_id}, status counts are {counts}. "
            f"Average BPM was {avg_bpm} and lowest recorded SpO2 was {min_spo2}. "
            f"Most recent window ({latest.get('window_end', 'recent')}) was classified as "
            f"{latest.get('classified_status')} with dominant expression '{latest.get('dominant_expression')}'."
        )

    # ------------------------------------------------------------------
    # 3. Periodic Longitudinal Health Evaluation Report
    # ------------------------------------------------------------------
    def generate_periodic_report(
        self,
        patient_profile: Dict[str, Any],
        status_rows: List[Dict[str, Any]],
        feedback_rows: List[Dict[str, Any]],
    ) -> Dict[str, str]:
        """Produce a structured periodic evaluation report and trend direction."""
        counts: Dict[str, int] = {}
        for row in status_rows:
            st = row.get("classified_status", "UNKNOWN")
            counts[st] = counts.get(st, 0) + 1

        trend = self._infer_trend_direction(status_rows)

        system_instruction = (
            "You are HealzU's clinical observation summarizer. Write a concise Markdown periodic report "
            "summarizing patient comfort/distress trends across the 5-minute classified windows, "
            "caregiver confirm/dismiss rates, baseline shifts, and signal reliability. "
            "Avoid medical diagnoses; frame observations objectively for caregivers."
        )
        prompt = json.dumps(
            {
                "patient_profile": patient_profile,
                "window_count": len(status_rows),
                "status_distribution": counts,
                "inferred_trend": trend,
                "status_windows": status_rows[-48:],
                "caregiver_feedback": feedback_rows[-25:],
            },
            default=str,
        )

        ai_report = self._call_gemini(system_instruction, prompt, max_output_tokens=750)
        if ai_report:
            return {"report_markdown": ai_report, "trend_direction": trend}

        # Deterministic Markdown fallback
        bpms = [r["mean_bpm"] for r in status_rows if r.get("mean_bpm") is not None]
        spo2s = [r["min_spo2"] for r in status_rows if r.get("min_spo2") is not None]
        confirmed = sum(1 for a in feedback_rows if a.get("feedback") == "confirmed")
        dismissed = sum(1 for a in feedback_rows if a.get("feedback") == "dismissed")

        avg_bpm = f"{sum(bpms) / len(bpms):.1f} BPM" if bpms else "N/A"
        min_spo2 = f"{min(spo2s):.1f}%" if spo2s else "N/A"

        md = (
            f"### Periodic Comfort & Telemetry Summary ({patient_profile.get('patient_id', 'patient')})\n\n"
            f"- **Observed Windows (5-min intervals):** {len(status_rows)}\n"
            f"- **Overall Trend:** `{trend}`\n"
            f"- **Status Distribution:** {json.dumps(counts)}\n"
            f"- **Vitals Summary:** Mean Heart Rate `{avg_bpm}` | Minimum SpO2 `{min_spo2}`\n"
            f"- **Caregiver Feedback:** {confirmed} confirmed, {dismissed} dismissed alerts\n\n"
            f"> *Note: Generated via local deterministic fallback (Gemini API unavailable or rate-limited).*"
        )
        return {"report_markdown": md, "trend_direction": trend}

    @staticmethod
    def _infer_trend_direction(status_rows: List[Dict[str, Any]]) -> str:
        if len(status_rows) < 4:
            return "stable"
        weights = {"NORMAL": 0.0, "MILD_DISCOMFORT": 1.0, "DISTRESS_HIGH": 2.0, "MISSING_DATA": 0.5}
        mid = len(status_rows) // 2
        first_avg = sum(weights.get(r.get("classified_status", "NORMAL"), 0.0) for r in status_rows[:mid]) / mid
        second_avg = sum(weights.get(r.get("classified_status", "NORMAL"), 0.0) for r in status_rows[mid:]) / (
            len(status_rows) - mid
        )
        diff = second_avg - first_avg
        if diff >= 0.35:
            return "escalating"
        if diff <= -0.35:
            return "improving"
        return "stable"
