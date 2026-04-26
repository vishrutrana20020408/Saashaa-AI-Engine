# ai-engine/app/api/resume.py

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, status

from app.models.resume_models import (
    ResumeAnalyzeRequest,
    ResumeAnalyzeResponse,
    ResumeTailorRequest,
    ResumeTailorResponse,
    ResumeToolsExtractRequest,
    ResumeToolsExtractResponse,
    ToolKnowledgeAnswerRequest,
)
from app.services.resume_analysis_service import ResumeAnalysisService
from app.services.resume_tailoring_service import ResumeTailoringService

router = APIRouter()

resume_analysis_service = ResumeAnalysisService()
resume_tailoring_service = ResumeTailoringService()


@router.get(
    "/ping",
    summary="Resume module health check",
    description="Simple endpoint to verify that the resume module is reachable.",
)
async def ping_resume_module() -> Dict[str, Any]:
    """
    Resume module ping endpoint.

    Useful for:
    - backend → AI-engine reachability checks
    - module-level smoke testing
    - development diagnostics
    """
    return {
        "success": True,
        "message": "Resume module is up.",
        "data": {
            "module": "resume",
        },
    }


@router.post(
    "/analyze",
    response_model=ResumeAnalyzeResponse,
    summary="Analyze resume content",
    description=(
        "Analyzes resume text and returns structured insights such as sections, "
        "skills, experience highlights, projects, strengths, weaknesses, and "
        "improvement suggestions."
    ),
)
async def analyze_resume(request: ResumeAnalyzeRequest) -> ResumeAnalyzeResponse:
    """
    Resume analysis endpoint.

    Expected request shape:
    - resume_text: required
    - job_description: optional
    - target_role: optional
    - target_company: optional

    Returns:
    - structured analysis
    - extracted skills
    - section observations
    - strengths / weaknesses
    - actionable improvement suggestions
    """
    try:
        return resume_analysis_service.analyze_resume(request)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid resume analysis input.",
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
                "message": "Failed to analyze resume.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/extract-tools",
    response_model=ResumeToolsExtractResponse,
    summary="Extract tools and technologies from a job description",
    description=(
        "Parses the job description and extracts tools, technologies, "
        "frameworks, platforms, and skill signals that may require user "
        "confirmation during the resume tailoring flow."
    ),
)
async def extract_tools(request: ResumeToolsExtractRequest) -> ResumeToolsExtractResponse:
    """
    Tool extraction endpoint.

    This aligns with your broader resume tailoring workflow where the system:
    - reads the job description
    - detects tools / platforms / frameworks
    - asks the user which tools they actually know
    - uses the confirmed answers during tailoring
    """
    try:
        return resume_tailoring_service.extract_tools_from_job_description(request)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid tool extraction input.",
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
                "message": "Failed to extract tools from job description.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/tailor",
    response_model=ResumeTailorResponse,
    summary="Tailor resume to a job description",
    description=(
        "Tailors resume content against a job description and returns an "
        "improved version with keyword alignment, ATS-oriented refinements, "
        "tool-aware adjustments, and suggestions."
    ),
)
async def tailor_resume(request: ResumeTailorRequest) -> ResumeTailorResponse:
    """
    Resume tailoring endpoint.

    Expected request shape:
    - resume_text: required
    - job_description: required
    - job_title: optional
    - company_name: optional
    - target_keywords: optional
    - known_tools / confirmed tools: optional depending on model design

    Returns:
    - tailored resume text
    - summary of changes
    - keyword alignment info
    - ATS-oriented notes
    """
    try:
        return resume_tailoring_service.tailor_resume(request)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid resume tailoring input.",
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
                "message": "Failed to tailor resume.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/tool-answers",
    response_model=ResumeTailorResponse,
    summary="Tailor resume using user-provided tool knowledge answers",
    description=(
        "Accepts user-confirmed answers for detected tools/technologies and "
        "uses them to perform more accurate and safer resume tailoring."
    ),
)
async def tailor_resume_with_tool_answers(
    request: ToolKnowledgeAnswerRequest,
) -> ResumeTailorResponse:
    """
    Tailoring endpoint with explicit user-confirmed tool knowledge.

    This is especially important for your project because the system should not:
    - falsely claim tools the user does not know
    - insert unsupported technologies into the resume

    Instead, this endpoint uses user-confirmed tool answers to safely tailor.
    """
    try:
        return resume_tailoring_service.tailor_resume_with_tool_answers(request)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid tool answers input.",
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
                "message": "Failed to tailor resume using tool answers.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/tailor/preview",
    summary="Preview resume tailoring output",
    description=(
        "Returns a lightweight preview of resume tailoring results, useful "
        "for quick UI previews and diagnostics before persisting anything "
        "in the backend."
    ),
)
async def tailor_resume_preview(request: ResumeTailorRequest) -> Dict[str, Any]:
    """
    Lightweight tailoring preview endpoint.

    Useful for:
    - previewing top changes before saving
    - showing a summary in frontend
    - debugging backend ↔ AI-engine integration
    """
    try:
        response = resume_tailoring_service.tailor_resume(request)

        return {
            "success": True,
            "message": "Resume tailoring preview generated successfully.",
            "data": {
                "tailored_resume_text": response.tailored_resume_text,
                "summary": response.summary,
                "ats_score_before": getattr(response, "ats_score_before", None),
                "ats_score_after": getattr(response, "ats_score_after", None),
                "matched_keywords": getattr(response, "matched_keywords", []),
                "missing_keywords": getattr(response, "missing_keywords", []),
                "applied_changes": getattr(response, "applied_changes", []),
                "suggestions": getattr(response, "suggestions", [])[:5],
            },
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid resume tailoring preview input.",
                "error": str(exc),
            },
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "success": False,
                "message": "Failed to generate resume tailoring preview.",
                "error": str(exc),
            },
        ) from exc