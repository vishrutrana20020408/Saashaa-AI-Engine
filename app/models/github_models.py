# ai-engine/app/models/github_models.py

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
class GitHubBaseResponse(BaseModel):
    """
    Common base response for GitHub-related endpoints.
    """

    success: bool = True
    message: str = "GitHub operation completed successfully."


class GitHubHealthResponse(GitHubBaseResponse):
    """
    Health response for GitHub module ping endpoints.
    """

    module: str = "github"

    @field_validator("module", mode="before")
    @classmethod
    def normalize_module(cls, value: Any) -> str:
        return _normalize_string(value) or "github"


# ---------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------
class GitHubAnalysisRequest(BaseModel):
    """
    Request model for repository-wide GitHub analysis.
    """

    repository_url: Optional[str] = Field(
        default="",
        description="Repository URL.",
    )
    repo_url: Optional[str] = Field(
        default="",
        description="Alternative field name for repository URL.",
    )
    url: Optional[str] = Field(
        default="",
        description="Alternative field name for repository URL.",
    )
    repository_name: Optional[str] = Field(
        default="",
        description="Repository name.",
    )
    repo_name: Optional[str] = Field(
        default="",
        description="Alternative field name for repository name.",
    )
    name: Optional[str] = Field(
        default="",
        description="Alternative field name for repository name.",
    )
    description: Optional[str] = Field(
        default="",
        description="Repository description.",
    )
    readme_text: Optional[str] = Field(
        default="",
        description="README content.",
    )
    readme: Optional[str] = Field(
        default="",
        description="Alternative field name for README content.",
    )
    languages: List[str] = Field(
        default_factory=list,
        description="Repository language list.",
    )
    topics: List[str] = Field(
        default_factory=list,
        description="Repository topics/tags.",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional repository metadata such as stars, forks, timestamps, or file signals.",
    )

    @field_validator(
        "repository_url",
        "repo_url",
        "url",
        "repository_name",
        "repo_name",
        "name",
        "description",
        "readme_text",
        "readme",
        mode="before",
    )
    @classmethod
    def normalize_optional_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("languages", "topics", mode="before")
    @classmethod
    def normalize_lists(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)

    @field_validator("metadata", mode="before")
    @classmethod
    def normalize_metadata(cls, value: Any) -> Dict[str, Any]:
        return _normalize_dict(value)


class GitHubSkillExtractionRequest(BaseModel):
    """
    Request model for GitHub skill extraction.
    """

    repository_name: Optional[str] = Field(default="")
    repo_name: Optional[str] = Field(default="")
    name: Optional[str] = Field(default="")
    description: Optional[str] = Field(default="")
    readme_text: Optional[str] = Field(default="")
    readme: Optional[str] = Field(default="")
    languages: List[str] = Field(default_factory=list)
    topics: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator(
        "repository_name",
        "repo_name",
        "name",
        "description",
        "readme_text",
        "readme",
        mode="before",
    )
    @classmethod
    def normalize_optional_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("languages", "topics", mode="before")
    @classmethod
    def normalize_lists(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)

    @field_validator("metadata", mode="before")
    @classmethod
    def normalize_metadata(cls, value: Any) -> Dict[str, Any]:
        return _normalize_dict(value)


class GitHubRepoReadmeRequest(BaseModel):
    """
    Request model for README-focused GitHub analysis.
    """

    repository_name: Optional[str] = Field(default="")
    repo_name: Optional[str] = Field(default="")
    name: Optional[str] = Field(default="")
    readme_text: str = Field(
        ...,
        min_length=1,
        description="README content to analyze.",
    )
    readme: Optional[str] = Field(
        default="",
        description="Alternative field name for README content.",
    )

    @field_validator("repository_name", "repo_name", "name", "readme", mode="before")
    @classmethod
    def normalize_optional_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("readme_text", mode="before")
    @classmethod
    def validate_readme_text(cls, value: Any) -> str:
        return _normalize_required_string(value, "readme_text")


# ---------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------
class GitHubAnalysisResponse(GitHubBaseResponse):
    """
    Response model for repository-wide GitHub analysis.
    """

    project_name: str = Field(
        default="",
        description="Detected project/repository name.",
    )
    repository_url: str = Field(
        default="",
        description="Repository URL.",
    )
    summary: str = Field(
        ...,
        description="High-level project summary.",
    )
    tech_stack: List[str] = Field(
        default_factory=list,
        description="Detected tech stack.",
    )
    strengths: List[str] = Field(
        default_factory=list,
        description="Repository strengths.",
    )
    weaknesses: List[str] = Field(
        default_factory=list,
        description="Repository weaknesses.",
    )
    risks: List[str] = Field(
        default_factory=list,
        description="Potential risks or missing signals.",
    )
    engineering_signals: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Detected engineering signal categories and their evidence.",
    )
    resume_bullets: List[str] = Field(
        default_factory=list,
        description="Truthful resume-ready bullets generated from repository evidence.",
    )
    suggestions: List[str] = Field(
        default_factory=list,
        description="Suggestions to improve repository quality or presentation.",
    )

    @field_validator("project_name", "repository_url", "summary", mode="before")
    @classmethod
    def normalize_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator(
        "tech_stack",
        "strengths",
        "weaknesses",
        "risks",
        "resume_bullets",
        "suggestions",
        mode="before",
    )
    @classmethod
    def normalize_lists(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)

    @field_validator("engineering_signals", mode="before")
    @classmethod
    def normalize_engineering_signals(cls, value: Any) -> Dict[str, List[str]]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("engineering_signals must be a dictionary.")

        normalized: Dict[str, List[str]] = {}
        for key, item in value.items():
            key_clean = _normalize_string(key)
            if not key_clean:
                continue
            normalized[key_clean] = _normalize_string_list(item)

        return normalized


class GitHubSkillExtractionResponse(GitHubBaseResponse):
    """
    Response model for GitHub skill extraction.
    """

    languages: List[str] = Field(default_factory=list)
    frameworks: List[str] = Field(default_factory=list)
    tools: List[str] = Field(default_factory=list)
    platforms: List[str] = Field(default_factory=list)
    databases: List[str] = Field(default_factory=list)
    cloud: List[str] = Field(default_factory=list)
    concepts: List[str] = Field(default_factory=list)
    confidence_notes: List[str] = Field(
        default_factory=list,
        description="Notes about extraction confidence and evidence quality.",
    )

    @field_validator(
        "languages",
        "frameworks",
        "tools",
        "platforms",
        "databases",
        "cloud",
        "concepts",
        "confidence_notes",
        mode="before",
    )
    @classmethod
    def normalize_lists(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)


class GitHubRepoReadmeResponse(GitHubBaseResponse):
    """
    Response model for README analysis.
    """

    project_summary: str = Field(
        ...,
        description="Summary of the project based on README content.",
    )
    documentation_quality: str = Field(
        ...,
        description="High-level README/documentation quality assessment.",
    )
    detected_stack: List[str] = Field(
        default_factory=list,
        description="Detected stack from README evidence.",
    )
    missing_sections: List[str] = Field(
        default_factory=list,
        description="Common README sections that appear to be missing.",
    )
    strengths: List[str] = Field(
        default_factory=list,
        description="README/documentation strengths.",
    )
    suggestions: List[str] = Field(
        default_factory=list,
        description="README improvement suggestions.",
    )

    @field_validator("project_summary", "documentation_quality", mode="before")
    @classmethod
    def normalize_strings(cls, value: Any) -> str:
        return _normalize_string(value)

    @field_validator("detected_stack", "missing_sections", "strengths", "suggestions", mode="before")
    @classmethod
    def normalize_lists(cls, value: Any) -> List[str]:
        return _normalize_string_list(value)


# ---------------------------------------------------------------------
# Optional generic preview wrapper
# ---------------------------------------------------------------------
class GitHubPreviewResponse(GitHubBaseResponse):
    """
    Optional lightweight generic preview wrapper for future preview endpoints.
    """

    data: Dict[str, object] = Field(default_factory=dict)