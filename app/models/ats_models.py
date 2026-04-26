# ai-engine/app/models/ats_models.py

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class ATSBaseResponse(BaseModel):
    """
    Common base response for ATS-related endpoints.
    """

    success: bool = True
    message: str = "ATS operation completed successfully."


class ATSHealthResponse(ATSBaseResponse):
    """
    Health response for ATS module ping endpoints.
    """

    module: str = "ats"


class ATSSectionScore(BaseModel):
    """
    Section-wise ATS score details.
    """

    section: str = Field(..., description="Resume section name.")
    score: int = Field(..., ge=0, le=100, description="Score for this section.")
    notes: str = Field(..., description="Short explanation for the section score.")


class ATSKeywordExtractionResult(BaseModel):
    """
    Internal / reusable structured keyword extraction result.

    This is returned by the ATS service helper layer and may also be used
    by other services such as resume tailoring.
    """

    languages: List[str] = Field(default_factory=list)
    frameworks: List[str] = Field(default_factory=list)
    tools: List[str] = Field(default_factory=list)
    platforms: List[str] = Field(default_factory=list)
    databases: List[str] = Field(default_factory=list)
    cloud: List[str] = Field(default_factory=list)
    concepts: List[str] = Field(default_factory=list)
    normalized_keywords: List[str] = Field(default_factory=list)
    summary: str = Field(default="Keyword extraction completed.")

    @field_validator(
        "languages",
        "frameworks",
        "tools",
        "platforms",
        "databases",
        "cloud",
        "concepts",
        "normalized_keywords",
        mode="before",
    )
    @classmethod
    def normalize_string_lists(cls, value):
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, (list, tuple, set)):
            cleaned: List[str] = []
            seen = set()
            for item in value:
                item_str = str(item).strip()
                if not item_str:
                    continue
                lowered = item_str.lower()
                if lowered in seen:
                    continue
                seen.add(lowered)
                cleaned.append(item_str)
            return cleaned
        raise ValueError("Expected a list of strings or a string value.")


class ATSScoreRequest(BaseModel):
    """
    Request model for ATS score evaluation.
    """

    resume_text: str = Field(
        ...,
        min_length=1,
        description="Raw or normalized resume text.",
    )
    job_description: Optional[str] = Field(
        default="",
        description="Optional target job description for role-specific ATS scoring.",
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
        description="Optional target keywords supplied externally.",
    )
    github_url: Optional[str] = Field(
        default="",
        description="Optional GitHub URL for project analysis.",
    )

    @field_validator("resume_text", mode="before")
    @classmethod
    def validate_resume_text(cls, value):
        if value is None:
            raise ValueError("resume_text is required.")
        cleaned = str(value).strip()
        if not cleaned:
            raise ValueError("resume_text cannot be empty.")
        return cleaned

    @field_validator("job_description", "job_title", "company_name", mode="before")
    @classmethod
    def normalize_optional_strings(cls, value):
        if value is None:
            return ""
        return str(value).strip()

    @field_validator("target_keywords", mode="before")
    @classmethod
    def normalize_target_keywords(cls, value):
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
        raise ValueError("target_keywords must be a list of strings or a string.")


class ATSScoreResponse(ATSBaseResponse):
    """
    Response model for ATS score evaluation.
    """

    ats_score: int = Field(..., ge=0, le=100, description="Overall ATS score.")
    score_band: str = Field(..., description="Human-readable ATS score band.")
    matched_keywords: List[str] = Field(
        default_factory=list,
        description="Keywords detected in the resume and matched against job context.",
    )
    missing_keywords: List[str] = Field(
        default_factory=list,
        description="Relevant keywords missing from the resume.",
    )
    keyword_match_percentage: float = Field(
        ...,
        ge=0,
        le=100,
        description="Percentage of matched target keywords.",
    )
    section_scores: List[ATSSectionScore] = Field(
        default_factory=list,
        description="Section-level ATS score breakdown.",
    )
    strengths: List[str] = Field(
        default_factory=list,
        description="Positive observations about the resume from an ATS perspective.",
    )
    weaknesses: List[str] = Field(
        default_factory=list,
        description="Weaknesses or gaps found in the resume.",
    )
    suggestions: List[str] = Field(
        default_factory=list,
        description="Actionable, truthful improvement suggestions.",
    )
    summary: str = Field(
        ...,
        description="Short ATS evaluation summary.",
    )
    improved_resume_text: Optional[str] = Field(
        default=None,
        description="Optionally improved resume text (target 9-10 score).",
    )

    @field_validator(
        "matched_keywords",
        "missing_keywords",
        "strengths",
        "weaknesses",
        "suggestions",
        mode="before",
    )
    @classmethod
    def normalize_output_string_lists(cls, value):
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

    @field_validator("score_band", "summary", mode="before")
    @classmethod
    def normalize_required_strings(cls, value):
        if value is None:
            return ""
        return str(value).strip()


class ATSPreviewResponse(ATSBaseResponse):
    """
    Optional lightweight ATS preview model.
    Useful if you later decide to formalize /score/preview responses.
    """

    data: Dict[str, object] = Field(default_factory=dict)