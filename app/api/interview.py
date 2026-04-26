# ai-engine/app/api/interview.py

from __future__ import annotations

from base64 import b64decode
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, status

from app.models.interview_models import (
  FaceCheckRequest,
  FaceCheckResponse,
  InterviewFeedbackRequest,
  InterviewFeedbackResponse,
  InterviewHealthResponse,
  InterviewQuestionRequest,
  InterviewQuestionResponse,
  InterviewScoreRequest,
  InterviewScoreResponse,
  SpeechTurnRequest,
  SpeechTurnResponse,
)
from app.services.interview_feedback_service import InterviewFeedbackService
from app.services.interview_question_service import InterviewQuestionService
from app.services.interview_scoring_service import InterviewScoringService
from app.services.proctoring_service import ProctoringService
from app.services.speech_turn_service import SpeechTurnService

router = APIRouter()

interview_question_service = InterviewQuestionService()
interview_feedback_service = InterviewFeedbackService()
interview_scoring_service = InterviewScoringService()
speech_turn_service = SpeechTurnService()
proctoring_service = ProctoringService()


@router.get(
    "/ping",
    response_model=InterviewHealthResponse,
    summary="Interview module health check",
    description="Simple endpoint to verify that the interview module is reachable.",
)
async def ping_interview_module() -> InterviewHealthResponse:
    """
    Interview module ping endpoint.

    Useful for:
    - backend → AI-engine reachability checks
    - interview subsystem smoke tests
    - module-level diagnostics
    """
    return InterviewHealthResponse(
        success=True,
        message="Interview module is up.",
        module="interview",
    )


@router.post(
    "/negotiate-salary",
    summary="Negotiate salary with candidate",
)
async def negotiate_salary(request: Dict[str, Any]) -> Dict[str, Any]:
    """
    Salary negotiation endpoint.
    """
    try:
        from app.core.prompts import SALARY_NEGOTIATION_PROMPT
        from app.clients.llm_client import LLMClient
        llm = LLMClient()
        
        system_prompt = SALARY_NEGOTIATION_PROMPT.system
        user_prompt = SALARY_NEGOTIATION_PROMPT.user.format(
            salary_range=request.get("salary_range", "Not specified"),
            candidate_expectation=request.get("candidate_expectation", "Not specified"),
            history=request.get("history", "")
        )
        
        return llm.generate_json(system_prompt=system_prompt, user_prompt=user_prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post(
    "/mcq",
    summary="Generate MCQ questions",
)
async def generate_mcq(request: Dict[str, Any]) -> Dict[str, Any]:
    """
    MCQ generation endpoint.
    """
    try:
        from app.core.prompts import MCQ_GENERATION_PROMPT
        from app.clients.llm_client import LLMClient
        llm = LLMClient()
        
        system_prompt = MCQ_GENERATION_PROMPT.system
        user_prompt = MCQ_GENERATION_PROMPT.user.format(
            count=request.get("count", 5),
            target_role=request.get("target_role", "Software Engineer"),
            job_description=request.get("job_description", ""),
            difficulty=request.get("difficulty", "medium")
        )
        
        return llm.generate_json(system_prompt=system_prompt, user_prompt=user_prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/question",
    response_model=InterviewQuestionResponse,
    summary="Generate interview question",
    description=(
        "Generates an interview question based on role, difficulty, interview type, "
        "resume context, job description, and optional conversation history."
    ),
)
async def generate_interview_question(
    request: InterviewQuestionRequest,
) -> InterviewQuestionResponse:
    """
    Interview question generation endpoint.

    Expected request shape may include:
    - role / target_role
    - difficulty
    - interview_type
    - resume_text
    - job_description
    - previous_questions / history
    - language / domain

    Returns:
    - generated question
    - question type / category
    - expected answer direction
    - optional follow-up suggestions
    """
    try:
        return interview_question_service.generate_question(request)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid interview question request.",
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
                "message": "Failed to generate interview question.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/feedback",
    response_model=InterviewFeedbackResponse,
    summary="Generate interview answer feedback",
    description=(
        "Evaluates a candidate answer and returns structured feedback, "
        "strengths, weaknesses, missed points, and improvement suggestions."
    ),
)
async def generate_interview_feedback(
    request: InterviewFeedbackRequest,
) -> InterviewFeedbackResponse:
    """
    Interview feedback endpoint.

    Expected request shape may include:
    - question
    - answer
    - role / target_role
    - job_description
    - evaluation criteria
    - ideal points / reference answer
    - language

    Returns:
    - qualitative feedback
    - strengths
    - weaknesses
    - missed concepts
    - improvement suggestions
    """
    try:
        return interview_feedback_service.generate_feedback(request)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid interview feedback request.",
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
                "message": "Failed to generate interview feedback.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/score",
    response_model=InterviewScoreResponse,
    summary="Score interview answer",
    description=(
        "Scores a candidate answer using structured interview criteria such as "
        "relevance, correctness, clarity, completeness, communication, and confidence."
    ),
)
async def score_interview_answer(
    request: InterviewScoreRequest,
) -> InterviewScoreResponse:
    """
    Interview scoring endpoint.

    Expected request shape may include:
    - question
    - answer
    - role / target_role
    - scoring rubric
    - ideal answer / key points
    - language

    Returns:
    - overall score
    - dimension-level scores
    - score explanation
    - improvement recommendations
    """
    try:
        return interview_scoring_service.score_answer(request)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid interview scoring request.",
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
                "message": "Failed to score interview answer.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/speech-turn",
    response_model=SpeechTurnResponse,
    summary="Process interview speech turn",
    description=(
        "Processes a speech turn during an interview session. "
        "Useful for live interview flow, follow-up generation, and turn-level analysis."
    ),
)
async def process_speech_turn(request: SpeechTurnRequest) -> SpeechTurnResponse:
    """
    Speech-turn processing endpoint.

    Expected request shape may include:
    - transcript
    - current_question
    - previous_turns
    - role / target_role
    - language
    - timing metadata

    Returns:
    - cleaned transcript
    - detected intent / answer completeness
    - suggested follow-up
    - turn-level observations
    """
    try:
        return speech_turn_service.process_speech_turn(request)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid speech turn request.",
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
                "message": "Failed to process speech turn.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/face-check",
    response_model=FaceCheckResponse,
    summary="Inspect candidate face during interview",
    description=(
        "Accepts a camera frame and returns face visibility, face count, and proctoring guidance."
    ),
)
async def face_check(request: FaceCheckRequest) -> FaceCheckResponse:
    """
    Face check endpoint for proctoring and candidate presence validation.
    """
    try:
        image_payload = request.image_data.strip()
        if image_payload.startswith("data:"):
            image_payload = image_payload.split(",", 1)[1]

        frame_bytes = b64decode(image_payload)
        visibility = proctoring_service.check_face_visibility(frame_bytes)
        movement = proctoring_service.detect_head_movement(frame_bytes)

        return FaceCheckResponse(
            visible=bool(visibility.get("visible", False)),
            face_count=int(visibility.get("face_count", 0)),
            message=str(visibility.get("message", "Face visibility could not be verified.")),
            looking_at_screen=bool(movement.get("looking_at_screen", True)),
            warning=movement.get("warning"),
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid face check request.",
                "error": str(exc),
            },
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "success": False,
                "message": "Failed to analyze the face frame.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/question/preview",
    summary="Preview generated interview question output",
    description=(
        "Returns a lightweight preview of the generated interview question payload. "
        "Useful for UI previews and backend diagnostics."
    ),
)
async def preview_interview_question(
    request: InterviewQuestionRequest,
) -> Dict[str, Any]:
    """
    Lightweight interview question preview endpoint.
    """
    try:
        response = interview_question_service.generate_question(request)

        return {
            "success": True,
            "message": "Interview question preview generated successfully.",
            "data": {
                "question": getattr(response, "question", None),
                "question_type": getattr(response, "question_type", None),
                "difficulty": getattr(response, "difficulty", None),
                "category": getattr(response, "category", None),
                "expected_focus": getattr(response, "expected_focus", None),
                "follow_up_suggestions": getattr(response, "follow_up_suggestions", []),
            },
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid interview question preview request.",
                "error": str(exc),
            },
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "success": False,
                "message": "Failed to generate interview question preview.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/feedback/preview",
    summary="Preview interview feedback output",
    description=(
        "Returns a lightweight preview of interview feedback. "
        "Useful for quick UI rendering and integration diagnostics."
    ),
)
async def preview_interview_feedback(
    request: InterviewFeedbackRequest,
) -> Dict[str, Any]:
    """
    Lightweight interview feedback preview endpoint.
    """
    try:
        response = interview_feedback_service.generate_feedback(request)

        return {
            "success": True,
            "message": "Interview feedback preview generated successfully.",
            "data": {
                "overall_feedback": getattr(response, "overall_feedback", None),
                "strengths": getattr(response, "strengths", []),
                "weaknesses": getattr(response, "weaknesses", []),
                "missed_points": getattr(response, "missed_points", []),
                "suggestions": getattr(response, "suggestions", [])[:5],
            },
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid interview feedback preview request.",
                "error": str(exc),
            },
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "success": False,
                "message": "Failed to generate interview feedback preview.",
                "error": str(exc),
            },
        ) from exc


@router.post(
    "/score/preview",
    summary="Preview interview score output",
    description=(
        "Returns a lightweight preview of interview scoring details. "
        "Useful for frontend summaries and diagnostics."
    ),
)
async def preview_interview_score(
    request: InterviewScoreRequest,
) -> Dict[str, Any]:
    """
    Lightweight interview scoring preview endpoint.
    """
    try:
        response = interview_scoring_service.score_answer(request)

        return {
            "success": True,
            "message": "Interview score preview generated successfully.",
            "data": {
                "overall_score": getattr(response, "overall_score", None),
                "score_band": getattr(response, "score_band", None),
                "dimension_scores": getattr(response, "dimension_scores", {}),
                "summary": getattr(response, "summary", None),
                "improvement_recommendations": getattr(
                    response, "improvement_recommendations", []
                )[:5],
            },
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "message": "Invalid interview score preview request.",
                "error": str(exc),
            },
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "success": False,
                "message": "Failed to generate interview score preview.",
                "error": str(exc),
            },
        ) from exc
