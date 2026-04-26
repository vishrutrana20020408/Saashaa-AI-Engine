# ai-engine/app/api/ats.py

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, status

from app.models.ats_models import (
    ATSHealthResponse,
    ATSScoreRequest,
    ATSScoreResponse,
)
from app.services.ats_service import ATSService

router = APIRouter()

# Service instance
ats_service = ATSService()


@router.get(
    "/ping",
    response_model=ATSHealthResponse,
    summary="ATS module health check",
    description="Simple endpoint to verify that the ATS module is reachable.",
)
async def ping_ats_module() -> ATSHealthResponse:
    """
    ATS module ping endpoint.

    Useful for:
    - quick backend → AI-engine reachability checks
    - module-level diagnostics
    - smoke testing during development
    """
    return ATSHealthResponse(
        success=True,
        message="ATS module is up.",
        module="ats",
    )


@router.post(
    "/score",
    response_model=ATSScoreResponse,
    summary="Calculate ATS score",
    description=(
        "Evaluates resume text against an optional job description and returns "
        "ATS score, matched keywords, missing keywords, and suggestions."
    ),
)
async def score_resume(request: ATSScoreRequest) -> ATSScoreResponse:
    """
    Main ATS scoring endpoint.

    Expected request shape:
    - resume_text: required
    - job_description: optional but recommended
    - job_title: optional
    - company_name: optional
    - target_keywords: optional

    Returns:
    - normalized ATS score
    - keyword match information
    - section-level scoring
    - actionable improvement suggestions
    """
    try:
        response = ats_service.score_resume(request)
        return response

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid ATS scoring input.",
                "error": str(exc),
            },
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "success": False,
                "message": "Failed to calculate ATS score.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/score/preview",
    response_model=Dict[str, Any],
    summary="Preview ATS scoring details",
    description=(
        "Returns a lightweight ATS preview payload. "
        "Useful for quick diagnostics or frontend pre-checks."
    ),
)
async def score_resume_preview(request: ATSScoreRequest) -> Dict[str, Any]:
    """
    Lightweight ATS preview endpoint.

    This is helpful when you want:
    - a simplified response
    - quick frontend checks
    - debugging before full ATS scoring integration
    """
    try:
        response = ats_service.score_resume(request)

        return {
            "success": True,
            "message": "ATS preview generated successfully.",
            "data": {
                "score": response.ats_score,
                "score_band": response.score_band,
                "matched_keywords": response.matched_keywords,
                "missing_keywords": response.missing_keywords,
                "keyword_match_percentage": response.keyword_match_percentage,
                "top_suggestions": response.suggestions[:5],
            },
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid ATS preview request.",
                "error": str(exc),
            },
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "success": False,
                "message": "Failed to generate ATS preview.",
                "error": str(exc),
            },
        ) from exc