# ai-engine/app/models/interview_models.py

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------
def _normalize_string(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _normalize_required_string(value: Any, field_name: str) -> str:
    cleaned = _normalize_string(value)
    if not cleaned:
        raise ValueError(f"{field_name} is required and cannot be empty.")
    return cleaned


def _normalize_string_list(value: Any) -> List[str]:
    if value is None:
        return []

    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []

    if isinstance(value, (list, tuple, set)):
        result: List[str] = []
        seen = set()

        for item in value:
            item_str = str(item).strip()
            if not item_str:
                continue
            lowered = item_str.lower()
            if lowered in seen:
                continue
            seen.add(lowered)
            result.append(item_str)

        return result

    raise ValueError("Expected a list of strings or a string value.")


def _normalize_dict(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    raise ValueError("Expected a dictionary value.")


# ---------------------------------------------------------------------
# Base response models
# ---------------------------------------------------------------------
class InterviewBaseResponse(BaseModel):
    """
    Common base response for interview-related endpoints.
    """

    success: bool = True
    message: str = "Interview operation completed successfully."


class InterviewHealthResponse(InterviewBaseResponse):
    """
    Health response for interview module ping endpoints.
    """

    module: str = "interview"

    @field_validator("module", mode="before")
    @classmethod
    def normalize_module(cls, value: Any) -> str:
        return _normalize_string(value) or "interview"


# ---------------------------------------------------------------------
# Reusable supporting models
# ---------------------------------------------------------------------
class InterviewHistoryItem(BaseModel):
    """
    Represents a prior interview question or conversational turn.
    """

    question: Optional[str] = Field(default="", description="Previous question text.")
    answer: Optional[str] = Field(default="", description="Previous answer text.")
    content: Optional[str] = Field(default="", description="Generic content fallback.")
    role: Optional[str] = Field(default="", description="Speaker role if available.")

    @field_validator("question", "answer", "content", "role", mode="before")
    @classmethod
    def normalize_optional_strings(cls, value: Any) -> str:
        return _normalize_string(value)


class InterviewDimensionScores(BaseModel):
    """
    Normalized scoring dimensions for interview answer scoring.
    """

    relevance: int = Field(default=0, ge=0, le=100)
    correctness: int = Field(default=0, ge=0, le=100)
    clarity: int = Field(default=0, ge=0, le=100)
    completeness: int = Field(default=0, ge=0, le=100)
    communication: int = Field(default=0, ge=0, le=100)
    confidence: int = Field(default=0, ge=0, le=100)


# ---------------------------------------------------------------------
# Interview question generation models
# ---------------------------------------------------------------------
class InterviewQuestionRequest(BaseModel):
    """
    Request model for generating an interview question.
    """

    target_role: Optional[str] = Field(
        default="",
        description="Target role for the interview.",
    )
    role: Optional[str] = Field(
        default="",
        description="Alternative field name for target role.",
    )
    interview_type: Optional[str] = Field(
        default="technical",
        description="Interview type such as technical, hr, behavioral, or system_design.",
    )
    difficulty: Optional[str] = Field(
        default="medium",
        description="Question difficulty such as easy, medium, or hard.",
    )
    resume_text: Optional[str] = Field(
        default="",
        description="Optional resume text for contextual question generation.",
    )
    job_description: Optional[str] = Field(
        default="",
        description="Optional job description for contextual question generation.",
    )
    previous_questions: List[str] = Field(
        default_factory=list,
        description="Previously asked questions to avoid repetition.",
    )
    history: List[Union[str, InterviewHistoryItem, Dict[str, Any]]] = Field(
        default_factory=list,
        description="Optional prior conversation/question history.",
    )
    language: Optional[str] = Field(
        default="en",
        description="Preferred output language.",
    )

    @field_validator(
        "target_role",
        "role",
        "interview_type",
        "difficulty",
        "resume_text",
        "job_description",
        "language",
        mode="before",
    )
    @classmethod
    def normalize_optional_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("previous_questions", mode="before")
    @classmethod
    def normalize_previous_questions(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)

    @field_validator("history", mode="before")
    @classmethod
    def normalize_history(cls, value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return list(value)
        if isinstance(value, str):
            cleaned = value.strip()
            return [cleaned] if cleaned else []
        raise ValueError("history must be a list or a string.")


class InterviewQuestionResponse(InterviewBaseResponse):
    """
    Response model for generated interview question output.
    """

    question: str = Field(..., description="Generated interview question.")
    question_type: str = Field(..., description="Type of question generated.")
    category: str = Field(..., description="Category of the generated question.")
    difficulty: str = Field(..., description="Difficulty level of the generated question.")
    expected_focus: List[str] = Field(
        default_factory=list,
        description="What the interviewer expects the candidate to cover.",
    )
    follow_up_suggestions: List[str] = Field(
        default_factory=list,
        description="Possible follow-up questions or probes.",
    )

    @field_validator("question", "question_type", "category", "difficulty", mode="before")
    @classmethod
    def normalize_required_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("expected_focus", "follow_up_suggestions", mode="before")
    @classmethod
    def normalize_lists(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)


# ---------------------------------------------------------------------
# Interview feedback models
# ---------------------------------------------------------------------
class InterviewFeedbackRequest(BaseModel):
    """
    Request model for generating interview answer feedback.
    """

    question: str = Field(..., min_length=1, description="Interview question.")
    answer: str = Field(..., min_length=1, description="Candidate answer.")
    target_role: Optional[str] = Field(default="", description="Target role.")
    role: Optional[str] = Field(default="", description="Alternative field name for target role.")
    job_description: Optional[str] = Field(default="", description="Optional job description.")
    ideal_points: List[str] = Field(
        default_factory=list,
        description="Expected or ideal points for evaluation.",
    )
    reference_answer: Optional[str] = Field(
        default="",
        description="Optional reference answer for evaluation.",
    )
    expected_points: List[str] = Field(
        default_factory=list,
        description="Alternative field for expected points.",
    )
    language: Optional[str] = Field(default="en", description="Preferred output language.")
    interview_type: Optional[str] = Field(default="", description="Optional interview type.")

    @field_validator("question", mode="before")
    @classmethod
    def validate_question(cls, value: Any) -> str:
        return _normalize_required_string(value, "question")

    @field_validator("answer", mode="before")
    @classmethod
    def validate_answer(cls, value: Any) -> str:
        return _normalize_required_string(value, "answer")

    @field_validator(
        "target_role",
        "role",
        "job_description",
        "reference_answer",
        "language",
        "interview_type",
        mode="before",
    )
    @classmethod
    def normalize_optional_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("ideal_points", "expected_points", mode="before")
    @classmethod
    def normalize_lists(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)


class InterviewFeedbackResponse(InterviewBaseResponse):
    """
    Response model for interview answer feedback.
    """

    overall_feedback: str = Field(..., description="Overall qualitative feedback.")
    strengths: List[str] = Field(
        default_factory=list,
        description="Strengths identified in the answer.",
    )
    weaknesses: List[str] = Field(
        default_factory=list,
        description="Weaknesses identified in the answer.",
    )
    missed_points: List[str] = Field(
        default_factory=list,
        description="Important points that were missed.",
    )
    communication_feedback: str = Field(
        default="",
        description="Communication and delivery feedback.",
    )
    technical_feedback: str = Field(
        default="",
        description="Technical/content feedback.",
    )
    suggestions: List[str] = Field(
        default_factory=list,
        description="Suggestions for improvement.",
    )

    @field_validator("overall_feedback", "communication_feedback", "technical_feedback", mode="before")
    @classmethod
    def normalize_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("strengths", "weaknesses", "missed_points", "suggestions", mode="before")
    @classmethod
    def normalize_lists(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)


# ---------------------------------------------------------------------
# Interview scoring models
# ---------------------------------------------------------------------
class InterviewScoreRequest(BaseModel):
    """
    Request model for scoring an interview answer.
    """

    question: str = Field(..., min_length=1, description="Interview question.")
    answer: str = Field(..., min_length=1, description="Candidate answer.")
    target_role: Optional[str] = Field(default="", description="Target role.")
    role: Optional[str] = Field(default="", description="Alternative field name for target role.")
    rubric: Dict[str, Any] = Field(
        default_factory=dict,
        description="Optional scoring rubric or per-dimension weights.",
    )
    ideal_points: List[str] = Field(
        default_factory=list,
        description="Expected or ideal points for scoring.",
    )
    reference_answer: Optional[str] = Field(
        default="",
        description="Optional reference answer.",
    )
    expected_points: List[str] = Field(
        default_factory=list,
        description="Alternative field for expected points.",
    )
    language: Optional[str] = Field(default="en", description="Preferred output language.")
    interview_type: Optional[str] = Field(default="", description="Optional interview type.")

    @field_validator("question", mode="before")
    @classmethod
    def validate_question(cls, value: Any) -> str:
        return _normalize_required_string(value, "question")

    @field_validator("answer", mode="before")
    @classmethod
    def validate_answer(cls, value: Any) -> str:
        return _normalize_required_string(value, "answer")

    @field_validator("target_role", "role", "reference_answer", "language", "interview_type", mode="before")
    @classmethod
    def normalize_optional_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("rubric", mode="before")
    @classmethod
    def normalize_rubric(cls, value: Any) -> Dict[str, Any]:
        return _normalize_dict(value)

    @field_validator("ideal_points", "expected_points", mode="before")
    @classmethod
    def normalize_lists(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)


class InterviewScoreResponse(InterviewBaseResponse):
    """
    Response model for interview answer scoring.
    """

    overall_score: int = Field(..., ge=0, le=100, description="Overall interview answer score.")
    score_band: str = Field(..., description="Human-readable score band.")
    dimension_scores: InterviewDimensionScores | Dict[str, int] = Field(
        default_factory=InterviewDimensionScores,
        description="Dimension-wise score breakdown.",
    )
    summary: str = Field(..., description="Short scoring summary.")
    improvement_recommendations: List[str] = Field(
        default_factory=list,
        description="Recommendations for improving future answers.",
    )

    @field_validator("score_band", "summary", mode="before")
    @classmethod
    def normalize_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("improvement_recommendations", mode="before")
    @classmethod
    def normalize_recommendations(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)

    @field_validator("dimension_scores", mode="before")
    @classmethod
    def normalize_dimension_scores(cls, value: Any) -> Dict[str, int] | InterviewDimensionScores:
        if value is None:
            return InterviewDimensionScores()
        if isinstance(value, InterviewDimensionScores):
            return value
        if isinstance(value, dict):
            normalized: Dict[str, int] = {}
            for key, item in value.items():
                key_clean = _normalize_string(key)
                if not key_clean:
                    continue
                try:
                    numeric = int(round(float(item)))
                except Exception:
                    numeric = 0
                normalized[key_clean] = max(0, min(100, numeric))
            return normalized
        raise ValueError("dimension_scores must be a dictionary or InterviewDimensionScores instance.")


class FaceCheckRequest(BaseModel):
    """
    Request model for face visibility checks during the interview.
    """

    image_data: str = Field(..., description="Base64 encoded image frame from the candidate camera.")
    session_id: Optional[str] = Field(default="", description="Optional interview session identifier.")

    @field_validator("image_data", mode="before")
    @classmethod
    def validate_image_data(cls, value: Any) -> str:
        return _normalize_required_string(value, "image_data")

    @field_validator("session_id", mode="before")
    @classmethod
    def normalize_session_id(cls, value: Any) -> str:
        return _normalize_string(value)


class FaceCheckResponse(InterviewBaseResponse):
    """
    Response model for face visibility and proctoring checks.
    """

    visible: bool = Field(..., description="Whether a face is visible in the current frame.")
    face_count: int = Field(..., description="Number of faces detected in the current frame.")
    message: str = Field(..., description="Readable proctoring message about the frame.")
    looking_at_screen: bool = Field(
        default=True,
        description="Whether the candidate appears to be looking at the screen.",
    )
    warning: Optional[str] = Field(default=None, description="Optional proctoring warning message.")

    @field_validator("message", mode="before")
    @classmethod
    def normalize_message(cls, value: Any) -> str:
        return _normalize_string(value)


# ---------------------------------------------------------------------
# Speech turn models
# ---------------------------------------------------------------------
class SpeechTurnRequest(BaseModel):
    """
    Request model for processing a speech turn during a live interview.
    """

    transcript: str = Field(..., min_length=1, description="Raw transcript text from the speech turn.")
    current_question: str = Field(..., min_length=1, description="Current interviewer question.")
    previous_turns: List[Union[str, InterviewHistoryItem, Dict[str, Any]]] = Field(
        default_factory=list,
        description="Optional previous turn history for context.",
    )
    history: List[Union[str, InterviewHistoryItem, Dict[str, Any]]] = Field(
        default_factory=list,
        description="Alternative field for previous turn history.",
    )
    target_role: Optional[str] = Field(default="", description="Target role.")
    role: Optional[str] = Field(default="", description="Alternative field name for target role.")
    language: Optional[str] = Field(default="en", description="Preferred output language.")
    interview_type: Optional[str] = Field(default="", description="Optional interview type.")
    timing_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Optional timing or speech metadata.",
    )

    @field_validator("transcript", mode="before")
    @classmethod
    def validate_transcript(cls, value: Any) -> str:
        return _normalize_required_string(value, "transcript")

    @field_validator("current_question", mode="before")
    @classmethod
    def validate_current_question(cls, value: Any) -> str:
        return _normalize_required_string(value, "current_question")

    @field_validator("target_role", "role", "language", "interview_type", mode="before")
    @classmethod
    def normalize_optional_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("previous_turns", "history", mode="before")
    @classmethod
    def normalize_turn_history(cls, value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return list(value)
        if isinstance(value, str):
            cleaned = value.strip()
            return [cleaned] if cleaned else []
        raise ValueError("previous_turns/history must be a list or string.")

    @field_validator("timing_metadata", mode="before")
    @classmethod
    def normalize_timing_metadata(cls, value: Any) -> Dict[str, Any]:
        return _normalize_dict(value)


class SpeechTurnResponse(InterviewBaseResponse):
    """
    Response model for processed speech turn output.
    """

    cleaned_transcript: str = Field(..., description="Cleaned transcript text.")
    detected_intent: str = Field(..., description="Detected answer/turn intent.")
    completeness: str = Field(..., description="Estimated completeness of the answer.")
    observations: List[str] = Field(
        default_factory=list,
        description="Turn-level observations.",
    )
    suggested_follow_up: str = Field(
        default="",
        description="Suggested interviewer follow-up.",
    )
    should_move_to_next_question: bool = Field(
        default=False,
        description="Whether the interviewer can move to the next question.",
    )

    @field_validator("cleaned_transcript", "detected_intent", "completeness", "suggested_follow_up", mode="before")
    @classmethod
    def normalize_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("observations", mode="before")
    @classmethod
    def normalize_observations(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)


# ---------------------------------------------------------------------
# Optional lightweight preview wrapper
# ---------------------------------------------------------------------
class InterviewPreviewResponse(InterviewBaseResponse):
    """
    Optional generic preview wrapper for future interview preview endpoints.
    """

    data: Dict[str, object] = Field(default_factory=dict)