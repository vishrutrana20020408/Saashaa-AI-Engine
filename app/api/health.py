# ai-engine/app/api/health.py

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import APIRouter

from app.core.config import settings

router = APIRouter()


def _safe_client_status(name: str, enabled: bool, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Small helper to build a consistent dependency status block.
    """
    payload: Dict[str, Any] = {
        "name": name,
        "enabled": enabled,
        "status": "configured" if enabled else "disabled",
    }

    if extra:
        payload.update(extra)

    return payload


@router.get(
    "",
    summary="AI Engine health check",
    description="Primary health endpoint for backend/service monitoring.",
)
async def health_check() -> Dict[str, Any]:
    """
    Primary health endpoint.

    This is the endpoint your Spring Boot backend can call to verify:
    - AI engine is up
    - environment is loaded
    - core configuration is available
    """
    now = datetime.now(timezone.utc)

    return {
        "success": True,
        "message": "AI Engine is healthy.",
        "data": {
            "service": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "environment": settings.APP_ENV,
            "status": "UP",
            "timestamp": now.isoformat(),
        },
    }


@router.get(
    "/ping",
    summary="Lightweight ping endpoint",
    description="Very lightweight liveness endpoint for quick diagnostics.",
)
async def ping() -> Dict[str, Any]:
    """
    Lightweight liveness check.
    """
    return {
        "success": True,
        "message": "pong",
        "data": {
            "service": settings.APP_NAME,
        },
    }


@router.get(
    "/live",
    summary="Kubernetes-style liveness check",
    description="Indicates whether the process is alive.",
)
async def liveness_check() -> Dict[str, Any]:
    """
    Liveness endpoint.

    Use when you only need to know whether the app process is running.
    """
    return {
        "success": True,
        "message": "AI Engine process is alive.",
        "data": {
            "status": "ALIVE",
        },
    }


@router.get(
    "/ready",
    summary="Kubernetes-style readiness check",
    description="Indicates whether the service is ready to receive requests.",
)
async def readiness_check() -> Dict[str, Any]:
    """
    Readiness endpoint.

    Right now readiness is based on configuration availability.
    Later, this can also validate:
    - LLM provider connectivity
    - GitHub token availability
    - embedding client readiness
    - speech provider readiness
    """
    llm_enabled = bool(
        getattr(settings, "OPENAI_API_KEY", None)
        or getattr(settings, "LLM_API_KEY", None)
        or getattr(settings, "GEMINI_API_KEY", None)
        or getattr(settings, "ANTHROPIC_API_KEY", None)
    )

    github_enabled = bool(
        getattr(settings, "GITHUB_TOKEN", None)
    )

    speech_enabled = bool(
        settings.effective_speech_api_key
    )

    embedding_enabled = bool(
        getattr(settings, "EMBEDDING_API_KEY", None)
    )

    dependencies = {
        "llm_client": _safe_client_status(
            "llm_client",
            llm_enabled,
            {
                "provider": getattr(settings, "LLM_PROVIDER", "unknown"),
                "model": getattr(settings, "LLM_MODEL", "unknown"),
            },
        ),
        "github_client": _safe_client_status("github_client", github_enabled),
        "speech_client": _safe_client_status("speech_client", speech_enabled),
        "embedding_client": _safe_client_status("embedding_client", embedding_enabled),
    }

    return {
        "success": True,
        "message": "AI Engine is ready.",
        "data": {
            "status": "READY",
            "service": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "environment": settings.APP_ENV,
            "dependencies": dependencies,
        },
    }


@router.get(
    "/details",
    summary="Detailed system health",
    description="Returns detailed configuration-aware health information for diagnostics.",
)
async def detailed_health_check() -> Dict[str, Any]:
    """
    Detailed health endpoint for diagnostics and backend integration debugging.
    """
    now = datetime.now(timezone.utc)

    llm_provider = getattr(settings, "LLM_PROVIDER", "unknown")
    llm_model = getattr(settings, "LLM_MODEL", "unknown")

    llm_enabled = bool(
        getattr(settings, "OPENAI_API_KEY", None)
        or getattr(settings, "LLM_API_KEY", None)
        or getattr(settings, "GEMINI_API_KEY", None)
        or getattr(settings, "ANTHROPIC_API_KEY", None)
    )

    github_enabled = bool(getattr(settings, "GITHUB_TOKEN", None))
    speech_enabled = bool(getattr(settings, "SPEECH_API_KEY", None))
    embedding_enabled = bool(getattr(settings, "EMBEDDING_API_KEY", None))

    return {
        "success": True,
        "message": "Detailed AI Engine health retrieved successfully.",
        "data": {
            "service": {
                "name": settings.APP_NAME,
                "version": settings.APP_VERSION,
                "environment": settings.APP_ENV,
                "debug": getattr(settings, "DEBUG", False),
                "host": getattr(settings, "HOST", "0.0.0.0"),
                "port": getattr(settings, "PORT", 8000),
                "reload": getattr(settings, "RELOAD", False),
            },
            "status": {
                "overall": "UP",
                "timestamp": now.isoformat(),
            },
            "routes": {
                "health": "/api/health",
                "ats": "/api/ats",
                "resume": "/api/resume",
                "interview": "/api/interview",
                "github": "/api/github",
                "docs": "/docs",
                "redoc": "/redoc",
            },
            "clients": {
                "llm": {
                    "enabled": llm_enabled,
                    "provider": llm_provider,
                    "model": llm_model,
                },
                "github": {
                    "enabled": github_enabled,
                },
                "speech": {
                    "enabled": speech_enabled,
                },
                "embedding": {
                    "enabled": embedding_enabled,
                },
            },
            "features": {
                "ats_scoring": True,
                "resume_analysis": True,
                "resume_tailoring": True,
                "interview_questions": True,
                "interview_feedback": True,
                "interview_scoring": True,
                "speech_turn_processing": True,
                "github_analysis": True,
                "multilingual_support": True,
            },
        },
    }