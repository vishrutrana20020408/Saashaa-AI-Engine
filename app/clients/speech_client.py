# ai-engine/app/clients/speech_client.py

from __future__ import annotations

from io import BytesIO
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests
from app.core.config import settings

try:
    from google.ai import generativelanguage_v1beta as gal
except Exception:  # pragma: no cover
    gal = None  # type: ignore


class SpeechClient:
    """
    Speech client implementation for the AI Engine.

    Provides speech-to-text, text-to-speech, and language detection
    using an OpenAI-compatible provider.
    """

    def __init__(
        self,
        *,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_seconds: int = 60,
    ) -> None:
        self.provider = (
            provider
            or settings.SPEECH_PROVIDER
            or settings.LLM_PROVIDER
            or "openai"
        ).strip().lower()
        self.api_key = (api_key or settings.effective_speech_api_key or "").strip()
        self.timeout_seconds = int(timeout_seconds)
        self.base_url = self._build_base_url()
        self.model = (
            settings.SPEECH_MODEL
            or settings.LLM_MODEL
            or ("gpt-4o-mini-tts" if self.provider == "openai" else "gemini-2.5-flash-preview-tts")
        )
        if self.provider == "gemini" and self.model:
            if not self.model.startswith("models/"):
                self.model = f"models/{self.model}"

            gemini_tts_model_mapping = {
                "models/gemini-1.5": "models/gemini-2.5-flash-preview-tts",
                "models/gemini-1.5-flash": "models/gemini-2.5-flash-preview-tts",
                "models/gemini-1.5-pro": "models/gemini-2.5-flash-preview-tts",
                "models/gemini-2.0-flash": "models/gemini-2.5-flash-preview-tts",
                "models/gemini-2.0-flash-001": "models/gemini-2.5-flash-preview-tts",
                "models/gemini-2.5-flash": "models/gemini-2.5-flash-preview-tts",
                "models/gemini-2.5-pro": "models/gemini-2.5-pro-preview-tts",
                "models/gemini-flash-latest": "models/gemini-2.5-flash-preview-tts",
                "models/gemini-pro-latest": "models/gemini-2.5-pro-preview-tts",
            }
            self.model = gemini_tts_model_mapping.get(self.model, self.model)
        self.client = self._build_client()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def is_available(self) -> bool:
        """
        Whether an actual speech backend is configured.
        """
        return self.client is not None

    def is_authenticated(self) -> bool:
        """
        Whether a speech API key is configured.
        """
        return bool(self.api_key)

    def client_info(self) -> Dict[str, Any]:
        """
        Lightweight diagnostics for health/readiness endpoints.
        """
        return {
            "provider": self.provider or "unconfigured",
            "authenticated": self.is_authenticated(),
            "configured": self.is_available(),
            "timeout_seconds": self.timeout_seconds,
        }

    def transcribe_audio(
        self,
        *,
        file_path: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._ensure_available()

        if self.provider not in {"openai", "openrouter"}:
            raise RuntimeError(f"Unsupported speech provider: {self.provider}")

        if audio_bytes is None and file_path is None:
            raise ValueError("Audio bytes or file_path is required for transcription.")

        if audio_bytes is None:
            with open(file_path, "rb") as stream:
                audio_bytes = stream.read()

        data: Dict[str, Any] = {
            "model": "whisper-1",
        }
        if language and language.strip().lower() != "auto":
            data["language"] = language.strip()

        files = {
            "file": ("audio.webm", BytesIO(audio_bytes), "application/octet-stream")
        }

        response = self.client.post(
            f"{self.base_url}/audio/transcriptions",
            data=data,
            files=files,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()

        return {
            "success": True,
            "text": payload.get("text", "") or payload.get("transcript", ""),
            "language": payload.get("language", language or "unknown") or "unknown",
            "provider": self.provider,
            "raw": payload,
        }

    def transcribe_audio_stream(
        self,
        *,
        audio_chunks: List[bytes],
        language: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Streaming / chunk-based transcription placeholder.
        """
        self._ensure_available()
        raise NotImplementedError(
            "Streaming speech transcription is not configured yet."
        )

    def synthesize_speech(
        self,
        *,
        text: str,
        voice: Optional[str] = None,
        language: Optional[str] = None,
        output_format: str = "mp3",
    ) -> Dict[str, Any]:
        if not text or not text.strip():
            raise ValueError("Text is required for speech synthesis.")
        
        # If client is not available, use mock audio as fallback
        if self.client is None:
            return self._generate_mock_audio(text=text, voice=voice, language=language, output_format=output_format)

        if self.provider == "gemini":
            if gal is None:
                raise RuntimeError("Gemini speech support is unavailable because the Google Generative Language client is not installed.")

            voice_name = (voice or "female").strip().lower()
            if voice_name in {"female", "alloy", "verse"}:
                voice_name = "achernar"
            elif voice_name in {"male", "man", "male_1"}:
                voice_name = "kore"
            else:
                voice_name = voice_name or "achernar"

            request = gal.GenerateContentRequest(
                model=self.model,
                contents=[
                    gal.Content(
                        parts=[gal.Part(text=text.strip())],
                    )
                ],
                generation_config=gal.GenerationConfig(
                    response_modalities=[gal.GenerationConfig.Modality.AUDIO],
                    temperature=0.3,
                    speech_config=gal.SpeechConfig(
                        voice_config=gal.VoiceConfig(
                            prebuilt_voice_config=gal.PrebuiltVoiceConfig(
                                voice_name=voice_name,
                            )
                        )
                    ),
                ),
            )
            response = self.client.generate_content(request=request)

            if not response.candidates:
                raise RuntimeError("Gemini TTS request returned no audio candidates.")

            candidate = response.candidates[0]
            if not candidate.content or not candidate.content.parts:
                raise RuntimeError("Gemini TTS response does not contain audio content.")

            part = candidate.content.parts[0]
            if not getattr(part, "inline_data", None) or not getattr(part.inline_data, "data", None):
                raise RuntimeError("Gemini TTS response did not include audio bytes.")

            audio_bytes = part.inline_data.data
            return {
                "success": True,
                "audio_bytes": audio_bytes,
                "content_type": "audio/mpeg" if output_format.lower() == "mp3" else "audio/wav",
                "voice": voice or "female",
                "language": language or "en-IN",
            }

        if self.provider not in {"openai", "openrouter"}:
            raise RuntimeError(f"Unsupported speech provider: {self.provider}")

        payload: Dict[str, Any] = {
            "model": self.model,
            "voice": voice or "female",
            "input": text.strip(),
            "format": output_format,
        }
        if language:
            payload["language"] = language.strip()

        response = self.client.post(
            f"{self.base_url}/audio/speech",
            json=payload,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()

        return {
            "success": True,
            "audio_bytes": response.content,
            "content_type": response.headers.get("Content-Type", "audio/mpeg"),
            "voice": voice or "female",
            "language": language or "en-IN",
        }

    def detect_speech_language(
        self,
        *,
        file_path: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        transcription = self.transcribe_audio(
            file_path=file_path,
            audio_bytes=audio_bytes,
            language="auto",
        )
        return {
            "success": True,
            "language": transcription.get("language", "unknown"),
            "transcript": transcription.get("text", ""),
            "provider": self.provider,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _build_client(self) -> Optional[Any]:
        if not self.provider or not self.api_key:
            return None

        if self.provider == "gemini":
            if gal is None:
                return None

            client_options = {"api_key": self.api_key}
            if self.base_url:
                endpoint = self.base_url
                parsed = urlparse(endpoint)
                if parsed.scheme:
                    endpoint = parsed.netloc
                client_options["api_endpoint"] = endpoint

            return gal.GenerativeServiceClient(client_options=client_options)

        session = requests.Session()
        session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "ai-engine-speech-client/1.0",
        })
        return session

    def _build_base_url(self) -> str:
        if self.provider == "openai":
            return settings.OPENAI_BASE_URL or "https://api.openai.com/v1"
        if self.provider == "openrouter":
            return settings.OPENROUTER_BASE_URL or "https://api.openrouter.com/v1"
        if self.provider == "gemini":
            return settings.GEMINI_BASE_URL or "https://generativelanguage.googleapis.com"
        return settings.OPENAI_BASE_URL or "https://api.openai.com/v1"

    def _ensure_available(self) -> None:
        if self.client is None:
            raise RuntimeError(
                "Speech client is not configured. "
                "Set a supported speech provider and API key before using speech features."
            )

    def _generate_mock_audio(
        self, 
        text: str, 
        voice: Optional[str] = None, 
        language: Optional[str] = None,
        output_format: str = "mp3"
    ) -> Dict[str, Any]:
        """
        Generate valid dummy audio data for development when speech service is not configured.
        Returns proper WAV audio that browsers can play.
        """
        import struct
        
        # Generate 1 second of silence in WAV format (browser-compatible)
        # WAV format: 16-bit PCM, 16kHz sample rate, mono
        sample_rate = 16000
        duration_seconds = 1
        num_samples = sample_rate * duration_seconds
        num_channels = 1
        bits_per_sample = 16
        byte_rate = sample_rate * num_channels * bits_per_sample // 8
        block_align = num_channels * bits_per_sample // 8
        
        # PCM data: all zeros (silence)
        pcm_data = bytes(num_samples * block_align)
        subchunk2_size = len(pcm_data)
        
        # Build WAV file
        file_size = 36 + subchunk2_size
        
        wav_data = b'RIFF'
        wav_data += struct.pack('<I', file_size)
        wav_data += b'WAVE'
        
        # fmt subchunk
        wav_data += b'fmt '
        wav_data += struct.pack('<I', 16)  # Subchunk1Size
        wav_data += struct.pack('<H', 1)   # AudioFormat (1 = PCM)
        wav_data += struct.pack('<H', num_channels)
        wav_data += struct.pack('<I', sample_rate)
        wav_data += struct.pack('<I', byte_rate)
        wav_data += struct.pack('<H', block_align)
        wav_data += struct.pack('<H', bits_per_sample)
        
        # data subchunk
        wav_data += b'data'
        wav_data += struct.pack('<I', subchunk2_size)
        wav_data += pcm_data
        
        # Return as WAV (more reliable than MP3 for development)
        return {
            "success": True,
            "audio_bytes": wav_data,
            "content_type": "audio/wav",
            "voice": voice or "female",
            "language": language or "en-IN",
            "mock": True,
            "note": "Using mock audio - configure SPEECH_PROVIDER and SPEECH_API_KEY for real speech synthesis"
        }