# ai-engine/app/models/resume_models.py

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------
def _normalize_string(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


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


# ---------------------------------------------------------------------
# Base response models
# ---------------------------------------------------------------------
class ResumeBaseResponse(BaseModel):
    """
    Common base response for resume-related endpoints.
    """

    success: bool = True
    message: str = "Resume operation completed successfully."


# ---------------------------------------------------------------------
# Section / observation models
# ---------------------------------------------------------------------
class ResumeSectionObservation(BaseModel):
    """
    Observation for a specific resume section.
    """

    section: str = Field(..., description="Resume section name.")
    present: bool = Field(..., description="Whether the section is present.")
    content_preview: str = Field(
        default="",
        description="Short preview of the section content.",
    )
    note: str = Field(..., description="Observation about the section.")

    @field_validator("section", "content_preview", "note", mode="before")
    @classmethod
    def normalize_strings(cls, value: Any) -> str:
        return _normalize_string(value)


# ---------------------------------------------------------------------
# Resume analysis models
# ---------------------------------------------------------------------
class ResumeAnalyzeRequest(BaseModel):
    """
    Request model for resume analysis.
    """

    resume_text: str = Field(
        ...,
        min_length=1,
        description="Raw or normalized resume text.",
    )
    job_description: Optional[str] = Field(
        default="",
        description="Optional job description for contextual analysis.",
    )
    target_role: Optional[str] = Field(
        default="",
        description="Optional target role.",
    )
    target_company: Optional[str] = Field(
        default="",
        description="Optional target company.",
    )

    @field_validator("resume_text", mode="before")
    @classmethod
    def validate_resume_text(cls, value: Any) -> str:
        cleaned = _normalize_string(value)
        if not cleaned:
            raise ValueError("resume_text is required and cannot be empty.")
        return cleaned

    @field_validator("job_description", "target_role", "target_company", mode="before")
    @classmethod
    def normalize_optional_strings(cls, value: Any) -> str:
        return _normalize_string(value)


class ResumeAnalyzeResponse(ResumeBaseResponse):
    """
    Response model for resume analysis.
    """

    parsed_sections: Dict[str, str] = Field(
        default_factory=dict,
        description="Parsed resume sections.",
    )
    detected_skills: List[str] = Field(
        default_factory=list,
        description="Detected skills/technologies from the resume.",
    )
    detected_roles: List[str] = Field(
        default_factory=list,
        description="Detected or inferred role alignments.",
    )
    strengths: List[str] = Field(
        default_factory=list,
        description="Positive observations about the resume.",
    )
    weaknesses: List[str] = Field(
        default_factory=list,
        description="Weaknesses or gaps found in the resume.",
    )
    improvement_suggestions: List[str] = Field(
        default_factory=list,
        description="Actionable suggestions for improving the resume.",
    )
    section_observations: List[ResumeSectionObservation] = Field(
        default_factory=list,
        description="Section-wise observations.",
    )
    missing_elements: List[str] = Field(
        default_factory=list,
        description="Important missing resume elements.",
    )
    summary: str = Field(
        ...,
        description="Short overall analysis summary.",
    )

    @field_validator("detected_skills", "detected_roles", "strengths", "weaknesses", "improvement_suggestions", "missing_elements", mode="before")
    @classmethod
    def normalize_string_lists(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)

    @field_validator("summary", mode="before")
    @classmethod
    def normalize_summary(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("parsed_sections", mode="before")
    @classmethod
    def normalize_parsed_sections(cls, value: Any) -> Dict[str, str]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("parsed_sections must be a dictionary.")
        return {
            _normalize_string(key): _normalize_string(val)
            for key, val in value.items()
            if _normalize_string(key)
        }


# ---------------------------------------------------------------------
# Tool extraction models
# ---------------------------------------------------------------------
class ResumeToolsExtractRequest(BaseModel):
    """
    Request model for extracting tools/technologies from a job description.
    """

    job_description: str = Field(
        ...,
        min_length=1,
        description="Job description text to analyze.",
    )

    @field_validator("job_description", mode="before")
    @classmethod
    def validate_job_description(cls, value: Any) -> str:
        cleaned = _normalize_string(value)
        if not cleaned:
            raise ValueError("job_description is required and cannot be empty.")
        return cleaned


class ResumeToolsExtractResponse(ResumeBaseResponse):
    """
    Response model for tool extraction from a job description.
    """

    tools: List[str] = Field(default_factory=list)
    frameworks: List[str] = Field(default_factory=list)
    languages: List[str] = Field(default_factory=list)
    platforms: List[str] = Field(default_factory=list)
    databases: List[str] = Field(default_factory=list)
    cloud: List[str] = Field(default_factory=list)
    concepts: List[str] = Field(default_factory=list)
    required_items: List[str] = Field(default_factory=list)
    optional_items: List[str] = Field(default_factory=list)
    normalized_keywords: List[str] = Field(default_factory=list)
    summary: str = Field(..., description="Short summary of extracted tools and technologies.")

    @field_validator(
        "tools",
        "frameworks",
        "languages",
        "platforms",
        "databases",
        "cloud",
        "concepts",
        "required_items",
        "optional_items",
        "normalized_keywords",
        mode="before",
    )
    @classmethod
    def normalize_tool_lists(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)

    @field_validator("summary", mode="before")
    @classmethod
    def normalize_summary(cls, value: Any) -> str:
        return _normalize_string(value)


# ---------------------------------------------------------------------
# Tailoring request models
# ---------------------------------------------------------------------
class ResumeTailorRequest(BaseModel):
    """
    Request model for resume tailoring.
    """

    resume_text: str = Field(
        ...,
        min_length=1,
        description="Current resume text.",
    )
    job_description: str = Field(
        ...,
        min_length=1,
        description="Target job description.",
    )
    job_title: Optional[str] = Field(
        default="",
        description="Optional target job title.",
    )
    company_name: Optional[str] = Field(
        default="",
        description="Optional target company name.",
    )
    target_keywords: List[str] = Field(
        default_factory=list,
        description="Optional externally supplied target keywords.",
    )
    known_tools: List[str] = Field(
        default_factory=list,
        description="Optional tools the user is known/confirmed to know.",
    )
    constraints: Optional[str] = Field(
        default="",
        description="Optional user constraints or extra tailoring instructions.",
    )

    @field_validator("resume_text", mode="before")
    @classmethod
    def validate_resume_text(cls, value: Any) -> str:
        cleaned = _normalize_string(value)
        if not cleaned:
            raise ValueError("resume_text is required and cannot be empty.")
        return cleaned

    @field_validator("job_description", mode="before")
    @classmethod
    def validate_job_description(cls, value: Any) -> str:
        cleaned = _normalize_string(value)
        if not cleaned:
            raise ValueError("job_description is required and cannot be empty.")
        return cleaned

    @field_validator("job_title", "company_name", "constraints", mode="before")
    @classmethod
    def normalize_optional_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("target_keywords", "known_tools", mode="before")
    @classmethod
    def normalize_string_lists(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)


class ToolKnowledgeAnswerItem(BaseModel):
    """
    Optional structured form for a single tool knowledge answer.
    """

    tool: str = Field(..., description="Tool name.")
    answer: str = Field(..., description="User answer such as yes/no/partial/unknown.")

    @field_validator("tool", "answer", mode="before")
    @classmethod
    def normalize_strings(cls, value: Any) -> str:
        cleaned = _normalize_string(value)
        if not cleaned:
            raise ValueError("Tool answer fields cannot be empty.")
        return cleaned


class ToolKnowledgeAnswerRequest(BaseModel):
    """
    Request model for tailoring with explicit tool knowledge answers.

    Supports:
    - detected_tools list
    - tool_answers dict or list-like structure
    """

    resume_text: str = Field(
        ...,
        min_length=1,
        description="Current resume text.",
    )
    job_description: str = Field(
        ...,
        min_length=1,
        description="Target job description.",
    )
    job_title: Optional[str] = Field(default="")
    company_name: Optional[str] = Field(default="")
    detected_tools: List[str] = Field(
        default_factory=list,
        description="Detected tools from the job description.",
    )
    tool_answers: Dict[str, Any] | List[ToolKnowledgeAnswerItem] | List[Dict[str, Any]] = Field(
        default_factory=dict,
        description="User-confirmed tool knowledge answers.",
    )
    target_keywords: List[str] = Field(
        default_factory=list,
        description="Optional externally supplied target keywords.",
    )

    @field_validator("resume_text", mode="before")
    @classmethod
    def validate_resume_text(cls, value: Any) -> str:
        cleaned = _normalize_string(value)
        if not cleaned:
            raise ValueError("resume_text is required and cannot be empty.")
        return cleaned

    @field_validator("job_description", mode="before")
    @classmethod
    def validate_job_description(cls, value: Any) -> str:
        cleaned = _normalize_string(value)
        if not cleaned:
            raise ValueError("job_description is required and cannot be empty.")
        return cleaned

    @field_validator("job_title", "company_name", mode="before")
    @classmethod
    def normalize_optional_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("detected_tools", "target_keywords", mode="before")
    @classmethod
    def normalize_lists(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)


# ---------------------------------------------------------------------
# Tailoring response models
# ---------------------------------------------------------------------
class ResumeTailorResponse(ResumeBaseResponse):
    """
    Response model for resume tailoring.
    """

    tailored_resume_text: str = Field(
        ...,
        description="Tailored resume text output.",
    )
    summary: str = Field(
        ...,
        description="Short summary of the tailoring process and outcome.",
    )
    applied_changes: List[str] = Field(
        default_factory=list,
        description="List of applied tailoring changes.",
    )
    matched_keywords: List[str] = Field(
        default_factory=list,
        description="Keywords now matched in the tailored resume.",
    )
    missing_keywords: List[str] = Field(
        default_factory=list,
        description="Keywords still missing after tailoring.",
    )
    ats_score_before: Optional[int] = Field(
        default=None,
        ge=0,
        le=100,
        description="Estimated ATS score before tailoring.",
    )
    ats_score_after: Optional[int] = Field(
        default=None,
        ge=0,
        le=100,
        description="Estimated ATS score after tailoring.",
    )
    suggestions: List[str] = Field(
        default_factory=list,
        description="Additional next-step suggestions.",
    )

    @field_validator("tailored_resume_text", "summary", mode="before")
    @classmethod
    def normalize_required_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("applied_changes", "matched_keywords", "missing_keywords", "suggestions", mode="before")
    @classmethod
    def normalize_lists(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)


# ---------------------------------------------------------------------
# Optional lightweight preview wrapper
# ---------------------------------------------------------------------
class ResumePreviewResponse(ResumeBaseResponse):
    """
    Optional lightweight generic preview response model
    for future resume preview endpoints.
    """

    data: Dict[str, object] = Field(default_factory=dict)