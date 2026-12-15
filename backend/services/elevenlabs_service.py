"""
ElevenLabs Service for spoken caregiver alerts (TTS) and vocalization tagging (Scribe).
"""

from __future__ import annotations

import base64
import io
import logging
from typing import Any, Dict, Optional

import config

logger = logging.getLogger("healzu.elevenlabs")

try:
    from elevenlabs.client import ElevenLabs
except ImportError:  # pragma: no cover
    ElevenLabs = None  # type: ignore


class ElevenLabsService:
    """Handles ElevenLabs TTS alert synthesis and Scribe vocalization transcription."""

    def __init__(self) -> None:
        self.api_key = config.ELEVENLABS_API_KEY.strip()
        self.voice_id = config.ELEVENLABS_VOICE_ID
        self._client = None

        if ElevenLabs is not None and self.api_key and not self.api_key.startswith("your_"):
            try:
                self._client = ElevenLabs(api_key=self.api_key)
                logger.info("ElevenLabsService initialized (voice_id=%s)", self.voice_id)
            except Exception as exc:
                logger.warning("Failed to initialize ElevenLabs client: %s", exc)
        else:
            logger.info("ElevenLabsService running without API key (TTS/Scribe audio disabled).")

    @property
    def is_enabled(self) -> bool:
        return self._client is not None

    def synthesize_alert_audio(self, text: str) -> Optional[str]:
        """
        Convert an approved caregiver alert explanation into base64-encoded MP3 bytes
        for immediate playback on the React dashboard.
        """
        if self._client is None or not text.strip():
            return None

        try:
            audio_stream = self._client.text_to_speech.convert(
                text=text,
                voice_id=self.voice_id,
                model_id="eleven_flash_v2_5",
                output_format="mp3_44100_128",
            )
            if isinstance(audio_stream, (bytes, bytearray)):
                audio_bytes = bytes(audio_stream)
            else:
                audio_bytes = b"".join(chunk for chunk in audio_stream if chunk)
            if not audio_bytes:
                return None
            return base64.b64encode(audio_bytes).decode("ascii")
        except Exception as exc:
            logger.warning("ElevenLabs TTS synthesis failed: %s", exc)
            return None

    def transcribe_vocalization(self, wav_bytes: bytes) -> Dict[str, Any]:
        """
        Use ElevenLabs Scribe (`scribe_v1`) to transcribe/tag patient vocalizations
        (e.g., moans, groans, pain cues, speech).
        """
        if self._client is None or not wav_bytes:
            return {"text": "", "tag": None, "source": "unavailable"}

        try:
            audio_file = io.BytesIO(wav_bytes)
            audio_file.name = "vocalization.wav"
            result = self._client.speech_to_text.convert(
                file=audio_file,
                model_id="scribe_v1",
                tag_audio_events=True,
            )
            transcript = getattr(result, "text", "") or ""
            lower = transcript.lower()

            tag = "speech"
            if any(k in lower for k in ("moan", "groan", "sigh", "grunt")):
                tag = "moan"
            elif any(k in lower for k in ("cry", "sob", "whimper")):
                tag = "cry"
            elif any(k in lower for k in ("help", "pain", "hurt", "ow", "stop")):
                tag = "distress_call"
            elif "cough" in lower:
                tag = "cough"
            elif not transcript.strip():
                tag = "ambient_noise"

            return {
                "text": transcript.strip(),
                "tag": tag,
                "source": "elevenlabs_scribe",
            }
        except Exception as exc:
            logger.warning("ElevenLabs Scribe transcription failed: %s", exc)
            return {"text": "", "tag": None, "source": "error"}
