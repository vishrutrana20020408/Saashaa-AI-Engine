# ai-engine/app/api/speech.py

from __future__ import annotations

from typing import Dict, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from app.services.speech_service import SpeechService

router = APIRouter()
service = SpeechService()


@router.post(
    "/transcribe",
    summary="Transcribe speech audio to text",
    description="Transcribes uploaded audio using the AI Engine speech service.",
)
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str = Form("auto"),
) -> Dict[str, object]:
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    try:
        result = service.transcribe(audio_bytes=audio_bytes, language=language)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "success": True,
        "transcript": result.get("text", ""),
        "language": result.get("language", "unknown"),
        "provider": result.get("provider", "unknown"),
        "raw": result.get("raw", {}),
    }


@router.post(
    "/synthesize",
    summary="Synthesize text to speech",
    description="Generates female-voice speech audio from text using the AI Engine speech service.",
)
async def synthesize_speech(
    text: str = Form(...),
    voice: Optional[str] = Form("female"),
    language: Optional[str] = Form("en-IN"),
    output_format: str = Form("mp3"),
) -> Response:
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text input is required for speech synthesis.")

    try:
        result = service.synthesize(
            text=text,
            voice=voice,
            language=language,
            output_format=output_format,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return Response(
        content=result["audio_bytes"],
        media_type=result.get("content_type", "audio/mpeg"),
        headers={"Content-Disposition": "attachment; filename=audio.mp3"},
    )
