# ai-engine/app/services/speech_service.py

from __future__ import annotations

from typing import Any, Dict, Optional

from app.clients.speech_client import SpeechClient
from app.core.config import settings


class SpeechService:
    """Speech service for AI Engine speech-to-text and text-to-speech."""

    def __init__(self) -> None:
        self.client = SpeechClient(
            provider=settings.SPEECH_PROVIDER,
            api_key=settings.effective_speech_api_key,
            timeout_seconds=settings.SPEECH_TIMEOUT_SECONDS,
        )

    def transcribe(self, *, audio_bytes: bytes, language: Optional[str] = None) -> Dict[str, Any]:
        return self.client.transcribe_audio(
            audio_bytes=audio_bytes,
            language=language or "auto",
        )

    def synthesize(
        self,
        *,
        text: str,
        voice: Optional[str] = None,
        language: Optional[str] = None,
        output_format: str = "mp3",
    ) -> Dict[str, Any]:
        return self.client.synthesize_speech(
            text=text,
            voice=voice or "female",
            language=language or "en-IN",
            output_format=output_format,
        )

    def detect_language(self, *, audio_bytes: bytes) -> Dict[str, Any]:
        return self.client.detect_speech_language(audio_bytes=audio_bytes)
