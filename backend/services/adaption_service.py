"""
Adaption Model Client for standardized multimodal distress classification.

Supports three execution backends in priority order:
1. Local HuggingFace PEFT/LoRA checkpoint (`ADAPTION_MODEL_PATH`).
2. Local/remote inference HTTP endpoint (`ADAPTION_ENDPOINT_URL`).
3. Deterministic clinical-feature scoring fallback (always active if LoRA weights
   are not yet mounted so the real-time pipeline runs out of the box).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

import requests

import config

logger = logging.getLogger("healzu.adaption")

VALID_CLASSES = ("NORMAL", "MILD_DISCOMFORT", "DISTRESS_HIGH", "MISSING_DATA")


class AdaptionService:
    """Standardizes multimodal observations into distress classifications."""

    def __init__(self) -> None:
        self.model_path = config.ADAPTION_MODEL_PATH.strip()
        self.base_model = config.ADAPTION_BASE_MODEL.strip()
        self.endpoint_url = config.ADAPTION_ENDPOINT_URL.strip()

        self._tokenizer = None
        self._peft_model = None
        self._backend_mode = "deterministic_fallback"

        if self.model_path:
            self._try_load_local_lora()
        elif self.endpoint_url:
            self._backend_mode = "http_endpoint"
            logger.info("AdaptionService configured for inference endpoint: %s", self.endpoint_url)
        else:
            logger.info("AdaptionService running in calibrated deterministic fallback mode.")

    @property
    def backend_mode(self) -> str:
        return self._backend_mode

    def _try_load_local_lora(self) -> None:
        """Attempt to load offline-trained LoRA adapter with transformers + peft."""
        try:
            import torch  # type: ignore
            from peft import PeftModel  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

            base_name = self.base_model or self.model_path
            self._tokenizer = AutoTokenizer.from_pretrained(base_name)
            base = AutoModelForCausalLM.from_pretrained(
                base_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            if self.base_model and self.model_path != self.base_model:
                self._peft_model = PeftModel.from_pretrained(base, self.model_path)
            else:
                self._peft_model = base
            self._peft_model.eval()
            self._backend_mode = "local_peft_lora"
            logger.info("Loaded Adaption LoRA model from %s", self.model_path)
        except Exception as exc:
            logger.warning(
                "Could not load Adaption LoRA checkpoint (%s); falling back to rule-based scorer.",
                exc,
            )
            self._backend_mode = "deterministic_fallback"

    def standardize_observation(self, obs: Dict[str, Any]) -> str:
        """Serialize structured sensor + vision + audio + anomaly dictionary into standardized Adaption input text."""
        parts = [
            f"patient_id={obs.get('patient_id', 'unknown')}",
            f"wearable_online={obs.get('wearable_online', False)}",
            f"camera_online={obs.get('camera_online', False)}",
            f"bpm={obs.get('bpm')}",
            f"bpm_delta={obs.get('bpm_delta')}",
            f"spo2={obs.get('spo2')}",
            f"accel_jerk={obs.get('accel_jerk')}",
            f"audio_rms={obs.get('audio_rms')}",
            f"vocalization_tag={obs.get('vocalization_tag')}",
            f"audio_event_class={obs.get('audio_event_class')}",
            f"audio_event_label={obs.get('audio_event_label')}",
            f"pose_agitation_score={obs.get('pose_agitation_score')}",
            f"posture_label={obs.get('posture_label')}",
            f"movement_status={obs.get('movement_status')}",
            f"face_distress_score={obs.get('face_distress_score')}",
            f"dominant_expression={obs.get('dominant_expression')}",
            f"emotion_label={obs.get('emotion_label')}",
            f"fatigue_score={obs.get('fatigue_score')}",
            f"physiological_state={obs.get('physiological_state')}",
            f"sensor_anomaly_score={obs.get('sensor_anomaly_score')}",
        ]
        return " | ".join(parts)

    def classify_observation(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """Classify a multimodal observation into NORMAL / MILD_DISCOMFORT / DISTRESS_HIGH / MISSING_DATA."""
        wearable_online = bool(observation.get("wearable_online"))
        camera_online = bool(observation.get("camera_online"))

        if not wearable_online and not camera_online:
            return {
                "distress_class": "MISSING_DATA",
                "confidence": 1.0,
                "contributing_signals": ["all_nodes_offline"],
                "source": self._backend_mode,
            }

        prompt_text = self.standardize_observation(observation)

        if self._backend_mode == "local_peft_lora" and self._peft_model is not None:
            lora_result = self._infer_local_lora(prompt_text)
            if lora_result is not None:
                return lora_result

        if self._backend_mode == "http_endpoint" and self.endpoint_url:
            remote_result = self._infer_http_endpoint(observation, prompt_text)
            if remote_result is not None:
                return remote_result

        return self._deterministic_classify(observation)

    def _infer_local_lora(self, prompt_text: str) -> Optional[Dict[str, Any]]:
        try:
            import torch  # type: ignore

            instruction = (
                "Classify patient bedside distress state from multimodal telemetry into JSON with keys "
                "distress_class (NORMAL|MILD_DISCOMFORT|DISTRESS_HIGH|MISSING_DATA), confidence (0-1), "
                "contributing_signals (list).\nObservation: "
                f"{prompt_text}\nResponse:"
            )
            inputs = self._tokenizer(instruction, return_tensors="pt")
            if hasattr(self._peft_model, "device"):
                inputs = {k: v.to(self._peft_model.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self._peft_model.generate(**inputs, max_new_tokens=96, do_sample=False)
            decoded = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
            match = re.search(r"\{.*\}", decoded.split("Response:")[-1], re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                cls = str(parsed.get("distress_class", "NORMAL")).upper()
                if cls in VALID_CLASSES:
                    return {
                        "distress_class": cls,
                        "confidence": float(parsed.get("confidence", 0.78)),
                        "contributing_signals": list(parsed.get("contributing_signals", [])),
                        "source": "local_peft_lora",
                    }
        except Exception as exc:
            logger.debug("Local LoRA inference failed, falling back: %s", exc)
        return None

    def _infer_http_endpoint(self, observation: Dict[str, Any], prompt_text: str) -> Optional[Dict[str, Any]]:
        try:
            resp = requests.post(
                self.endpoint_url,
                json={"observation": observation, "standardized_text": prompt_text},
                timeout=1.5,
            )
            resp.raise_for_status()
            data = resp.json()
            cls = str(data.get("distress_class", "")).upper()
            if cls in VALID_CLASSES:
                return {
                    "distress_class": cls,
                    "confidence": float(data.get("confidence", 0.8)),
                    "contributing_signals": list(data.get("contributing_signals", [])),
                    "source": "http_endpoint",
                }
        except Exception as exc:
            logger.debug("Adaption HTTP endpoint error, falling back: %s", exc)
        return None

    def _deterministic_classify(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calibrated multimodal scoring fallback.
        Weights deviations across wearable physiology, motion jerk, audio vocalizations,
        MediaPipe pose agitation, and 52-blendshape facial distress.
        """
        score = 0.0
        signals: List[str] = []
        active_modalities = 0

        bpm_delta = obs.get("bpm_delta")
        spo2 = obs.get("spo2")
        jerk = obs.get("accel_jerk")
        audio_rms = obs.get("audio_rms")
        vocalization_tag = obs.get("vocalization_tag")
        audio_event_class = obs.get("audio_event_class")
        audio_event_label = obs.get("audio_event_label")
        pose_agitation = obs.get("pose_agitation_score")
        posture_label = obs.get("posture_label")
        movement_status = obs.get("movement_status")
        face_distress = obs.get("face_distress_score")
        dominant_expression = obs.get("dominant_expression")
        emotion_label = obs.get("emotion_label")
        fatigue_score = obs.get("fatigue_score")
        microsleep_count = obs.get("microsleep_count")
        sensor_anomaly_score = obs.get("sensor_anomaly_score")
        physiological_state = obs.get("physiological_state")

        if bpm_delta is not None:
            active_modalities += 1
            if bpm_delta >= config.BPM_ELEVATION_HIGH_DELTA:
                score += 0.35
                signals.append(f"heart_rate_elevated (+{bpm_delta:.1f} BPM vs baseline)")
            elif bpm_delta >= config.BPM_ELEVATION_MILD_DELTA:
                score += 0.20
                signals.append(f"heart_rate_mild_rise (+{bpm_delta:.1f} BPM vs baseline)")

        if spo2 is not None:
            active_modalities += 1
            if spo2 <= config.SPO2_CRITICAL_LOW:
                score += 0.45
                signals.append(f"spo2_drop ({spo2:.1f}%)")
            elif spo2 <= config.SPO2_MILD_LOW:
                score += 0.22
                signals.append(f"spo2_borderline ({spo2:.1f}%)")

        if jerk is not None:
            active_modalities += 1
            if jerk >= config.JERK_HIGH_THRESHOLD:
                score += 0.30
                signals.append(f"high_accel_jerk ({jerk:.2f} m/s^3)")
            elif jerk >= config.JERK_MILD_THRESHOLD:
                score += 0.16
                signals.append(f"elevated_accel_jerk ({jerk:.2f} m/s^3)")

        if audio_rms is not None:
            active_modalities += 1
            if audio_rms >= config.AUDIO_RMS_HIGH_THRESHOLD:
                score += 0.25
                signals.append(f"loud_vocalization_rms ({audio_rms:.2f})")
            elif audio_rms >= config.AUDIO_RMS_MILD_THRESHOLD:
                score += 0.14
                signals.append(f"elevated_audio_rms ({audio_rms:.2f})")

        if vocalization_tag in ("whimper", "cry", "moan", "distress_call") or audio_event_class == "distress_vocalization":
            score += 0.28
            label_note = audio_event_label or vocalization_tag
            signals.append(f"audio_distress:{label_note}")
        elif vocalization_tag == "labored_breathing" or audio_event_class == "breathing_labored":
            score += 0.22
            signals.append(f"audio_breathing:{audio_event_label or 'labored_breathing'}")

        if pose_agitation is not None:
            active_modalities += 1
            if pose_agitation >= config.POSE_AGITATION_HIGH:
                score += 0.32
                signals.append(f"high_pose_agitation ({pose_agitation:.2f}, {posture_label or 'unknown'})")
            elif pose_agitation >= config.POSE_AGITATION_MILD:
                score += 0.16
                signals.append(f"moderate_pose_agitation ({pose_agitation:.2f}, {posture_label or 'unknown'})")
        if movement_status == "SUDDEN" and (pose_agitation is None or pose_agitation < config.POSE_AGITATION_MILD):
            score += 0.14
            signals.append("sudden_body_movement")

        if face_distress is not None:
            active_modalities += 1
            if face_distress >= config.FACE_DISTRESS_HIGH:
                score += 0.35
                signals.append(f"facial_distress_grimace ({face_distress:.2f}, {emotion_label or dominant_expression})")
            elif face_distress >= config.FACE_DISTRESS_MILD:
                score += 0.18
                signals.append(f"mild_facial_tension ({face_distress:.2f}, {emotion_label or dominant_expression})")

        if microsleep_count and int(microsleep_count) > 0:
            score += 0.14
            signals.append(f"eye_microsleep_detected ({microsleep_count})")
        elif fatigue_score is not None and float(fatigue_score) >= 60.0:
            score += 0.10
            signals.append(f"high_eye_fatigue ({float(fatigue_score):.0f}%)")

        if sensor_anomaly_score is not None and float(sensor_anomaly_score) >= 0.35:
            score += min(0.25, 0.30 * float(sensor_anomaly_score))
            signals.append(f"sensor_ml_anomaly ({physiological_state or 'anomaly'}, score={float(sensor_anomaly_score):.2f})")

        if active_modalities == 0:
            return {
                "distress_class": "MISSING_DATA",
                "confidence": 0.95,
                "contributing_signals": ["no_valid_sensor_channels"],
                "source": "deterministic_fallback",
            }

        # Confidence scales with number of active signals and score extremity
        modality_coverage = min(1.0, active_modalities / 4.0)
        if score >= 0.65:
            cls = "DISTRESS_HIGH"
            conf = min(0.97, 0.62 + 0.25 * min(1.0, score) + 0.10 * modality_coverage)
        elif score >= 0.30:
            cls = "MILD_DISCOMFORT"
            conf = min(0.90, 0.55 + 0.20 * score + 0.12 * modality_coverage)
        else:
            cls = "NORMAL"
            conf = min(0.95, 0.72 + 0.18 * modality_coverage - 0.15 * score)

        return {
            "distress_class": cls,
            "confidence": round(max(0.35, conf), 3),
            "contributing_signals": signals if signals else ["within_baseline"],
            "source": "deterministic_fallback",
        }
