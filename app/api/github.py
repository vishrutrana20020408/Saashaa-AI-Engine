# ai-engine/app/api/github.py

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, status

from app.models.github_models import (
    GitHubAnalysisRequest,
    GitHubAnalysisResponse,
    GitHubHealthResponse,
    GitHubRepoReadmeRequest,
    GitHubRepoReadmeResponse,
    GitHubSkillExtractionRequest,
    GitHubSkillExtractionResponse,
)
from app.services.github_analysis_service import GitHubAnalysisService

router = APIRouter()

github_analysis_service = GitHubAnalysisService()


@router.get(
    "/ping",
    response_model=GitHubHealthResponse,
    summary="GitHub module health check",
    description="Simple endpoint to verify that the GitHub analysis module is reachable.",
)
async def ping_github_module() -> GitHubHealthResponse:
    """
    GitHub module ping endpoint.

    Useful for:
    - backend → AI-engine reachability checks
    - module-level smoke testing
    - GitHub integration diagnostics
    """
    return GitHubHealthResponse(
        success=True,
        message="GitHub module is up.",
        module="github",
    )


@router.post(
    "/analyze",
    response_model=GitHubAnalysisResponse,
    summary="Analyze GitHub repository content",
    description=(
        "Analyzes a GitHub repository using README, metadata, optional file content, "
        "and project signals to infer project quality, tech stack, strengths, risks, "
        "resume relevance, and improvement suggestions."
    ),
)
async def analyze_github_repository(
    request: GitHubAnalysisRequest,
) -> GitHubAnalysisResponse:
    """
    Main GitHub analysis endpoint.

    Expected request shape may include:
    - repository_url or owner/repo
    - readme_text
    - description
    - languages
    - topics
    - stars / forks / activity signals
    - optional extracted file summaries

    Returns:
    - project summary
    - detected tech stack
    - strengths
    - weaknesses / risks
    - resume-oriented insights
    - actionable suggestions
    """
    try:
        return github_analysis_service.analyze_repository(request)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid GitHub analysis request.",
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
                "message": "Failed to analyze GitHub repository.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/extract-skills",
    response_model=GitHubSkillExtractionResponse,
    summary="Extract skills from GitHub repository/project content",
    description=(
        "Extracts technical skills, tools, frameworks, languages, platforms, and "
        "engineering signals from GitHub repository inputs such as README, "
        "description, and project metadata."
    ),
)
async def extract_github_skills(
    request: GitHubSkillExtractionRequest,
) -> GitHubSkillExtractionResponse:
    """
    Skill extraction endpoint.

    Useful for:
    - resume enrichment workflows
    - project-based skill discovery
    - backend flows that want structured technical tags
    """
    try:
        return github_analysis_service.extract_skills(request)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid GitHub skill extraction request.",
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
                "message": "Failed to extract GitHub skills.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/readme/analyze",
    response_model=GitHubRepoReadmeResponse,
    summary="Analyze repository README content",
    description=(
        "Analyzes raw README content and returns a structured summary, "
        "documentation quality observations, detected stack, and improvement suggestions."
    ),
)
async def analyze_github_readme(
    request: GitHubRepoReadmeRequest,
) -> GitHubRepoReadmeResponse:
    """
    README-focused GitHub analysis endpoint.

    Useful when backend already has README text and wants:
    - quick project understanding
    - documentation quality review
    - stack inference
    - presentation feedback
    """
    try:
        return github_analysis_service.analyze_readme(request)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid GitHub README analysis request.",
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
                "message": "Failed to analyze GitHub README.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/analyze/preview",
    summary="Preview GitHub repository analysis output",
    description=(
        "Returns a lightweight preview of repository analysis results. "
        "Useful for frontend summaries and backend diagnostics."
    ),
)
async def preview_github_repository_analysis(
    request: GitHubAnalysisRequest,
) -> Dict[str, Any]:
    """
    Lightweight GitHub analysis preview endpoint.
    """
    try:
        response = github_analysis_service.analyze_repository(request)

        return {
            "success": True,
            "message": "GitHub analysis preview generated successfully.",
            "data": {
                "project_name": getattr(response, "project_name", None),
                "repository_url": getattr(response, "repository_url", None),
                "summary": getattr(response, "summary", None),
                "tech_stack": getattr(response, "tech_stack", []),
                "strengths": getattr(response, "strengths", []),
                "weaknesses": getattr(response, "weaknesses", []),
                "resume_bullets": getattr(response, "resume_bullets", [])[:5],
                "suggestions": getattr(response, "suggestions", [])[:5],
            },
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid GitHub analysis preview request.",
                "error": str(exc),
            },
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "success": False,
                "message": "Failed to generate GitHub analysis preview.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/extract-skills/preview",
    summary="Preview GitHub skill extraction output",
    description=(
        "Returns a lightweight preview of extracted GitHub skills and related signals. "
        "Useful for UI rendering and diagnostics."
    ),
)
async def preview_github_skill_extraction(
    request: GitHubSkillExtractionRequest,
) -> Dict[str, Any]:
    """
    Lightweight GitHub skill extraction preview endpoint.
    """
    try:
        response = github_analysis_service.extract_skills(request)

        return {
            "success": True,
            "message": "GitHub skill extraction preview generated successfully.",
            "data": {
                "languages": getattr(response, "languages", []),
                "frameworks": getattr(response, "frameworks", []),
                "tools": getattr(response, "tools", []),
                "platforms": getattr(response, "platforms", []),
                "databases": getattr(response, "databases", []),
                "cloud": getattr(response, "cloud", []),
                "concepts": getattr(response, "concepts", [])[:10],
            },
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid GitHub skill extraction preview request.",
                "error": str(exc),
            },
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "success": False,
                "message": "Failed to generate GitHub skill extraction preview.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/readme/analyze/preview",
    summary="Preview GitHub README analysis output",
    description=(
        "Returns a lightweight preview of README analysis results. "
        "Useful for frontend cards and backend diagnostics."
    ),
)
async def preview_github_readme_analysis(
    request: GitHubRepoReadmeRequest,
) -> Dict[str, Any]:
    """
    Lightweight GitHub README analysis preview endpoint.
    """
    try:
        response = github_analysis_service.analyze_readme(request)

        return {
            "success": True,
            "message": "GitHub README analysis preview generated successfully.",
            "data": {
                "project_summary": getattr(response, "project_summary", None),
                "documentation_quality": getattr(response, "documentation_quality", None),
                "detected_stack": getattr(response, "detected_stack", []),
                "missing_sections": getattr(response, "missing_sections", []),
                "strengths": getattr(response, "strengths", []),
                "suggestions": getattr(response, "suggestions", [])[:5],
            },
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid GitHub README preview request.",
                "error": str(exc),
            },
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "success": False,
                "message": "Failed to generate GitHub README preview.",
                "error": str(exc),
            },
        ) from exc