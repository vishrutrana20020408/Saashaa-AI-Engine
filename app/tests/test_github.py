# ai-engine/app/tests/test_github.py

from __future__ import annotations

import pytest

from app.services.github_analysis_service import GitHubAnalysisService


@pytest.fixture
def github_analysis_service() -> GitHubAnalysisService:
    return GitHubAnalysisService()


@pytest.fixture
def sample_repository_url() -> str:
    return "https://github.com/example/resume-management-system"


@pytest.fixture
def sample_repository_name() -> str:
    return "resume-management-system"


@pytest.fixture
def sample_description() -> str:
    return (
        "A full-stack Resume Management System with backend integration, "
        "ATS scoring, resume tailoring, interview workflows, and GitHub analysis support."
    )


@pytest.fixture
def sample_readme_text() -> str:
    return """
# Resume Management System

A full-stack platform for resume upload, resume versioning, ATS scoring, tailoring,
interview preparation, and project analysis.

## Features
- Resume upload and parsing
- Resume version tracking
- ATS score evaluation
- Resume tailoring against job descriptions
- Interview question generation and scoring
- GitHub project analysis

## Tech Stack
- Java
- Spring Boot
- MySQL
- React
- Next.js
- TypeScript
- AWS S3

## Architecture
The backend follows a layered Spring Boot architecture with controllers, services,
repositories, DTOs, and exception handling. The frontend uses Next.js App Router.
An external AI Engine handles ATS, resume, interview, and GitHub analysis flows.

## Installation
1. Clone the repository
2. Configure environment variables
3. Run the backend and frontend services

## Usage
Upload a resume, analyze ATS alignment, tailor the resume for a job description,
and use the interview module for practice.

## Deployment
Docker support and cloud deployment setup can be added for production workflows.

## Testing
Unit and integration testing can be added to improve quality.

## License
MIT
    """.strip()


@pytest.fixture
def sample_languages() -> list[str]:
    return ["Java", "TypeScript", "Python"]


@pytest.fixture
def sample_topics() -> list[str]:
    return [
        "resume-management",
        "ats",
        "spring-boot",
        "nextjs",
        "interview-system",
    ]


@pytest.fixture
def sample_metadata() -> dict:
    return {
        "stars": 12,
        "forks": 3,
        "updated_at": "2026-03-20T10:00:00Z",
        "pushed_at": "2026-03-22T14:00:00Z",
        "default_branch": "main",
        "files": [
            "Dockerfile",
            "pom.xml",
            "package.json",
            "requirements.txt",
            ".env.example",
        ],
    }


# ---------------------------------------------------------------------
# Repository analysis tests
# ---------------------------------------------------------------------
def test_analyze_repository_returns_valid_response(
    github_analysis_service: GitHubAnalysisService,
    sample_repository_url: str,
    sample_repository_name: str,
    sample_description: str,
    sample_readme_text: str,
    sample_languages: list[str],
    sample_topics: list[str],
    sample_metadata: dict,
) -> None:
    request = {
        "repository_url": sample_repository_url,
        "repository_name": sample_repository_name,
        "description": sample_description,
        "readme_text": sample_readme_text,
        "languages": sample_languages,
        "topics": sample_topics,
        "metadata": sample_metadata,
    }

    response = github_analysis_service.analyze_repository(request)

    assert response["success"] is True
    assert isinstance(response["project_name"], str)
    assert isinstance(response["repository_url"], str)
    assert isinstance(response["summary"], str)
    assert isinstance(response["tech_stack"], list)
    assert isinstance(response["strengths"], list)
    assert isinstance(response["weaknesses"], list)
    assert isinstance(response["risks"], list)
    assert isinstance(response["engineering_signals"], dict)
    assert isinstance(response["resume_bullets"], list)
    assert isinstance(response["suggestions"], list)


def test_analyze_repository_detects_expected_stack(
    github_analysis_service: GitHubAnalysisService,
    sample_repository_name: str,
    sample_description: str,
    sample_readme_text: str,
    sample_languages: list[str],
    sample_topics: list[str],
    sample_metadata: dict,
) -> None:
    analysis = github_analysis_service._heuristic_repository_analysis(  # noqa: SLF001
        repository_url="https://github.com/example/resume-management-system",
        repository_name=sample_repository_name,
        description=sample_description,
        readme_text=sample_readme_text,
        languages=sample_languages,
        topics=sample_topics,
        metadata=sample_metadata,
    )

    tech_stack = {item.lower() for item in analysis["tech_stack"]}
    assert "java" in tech_stack
    assert "spring boot" in tech_stack
    assert "typescript" in tech_stack
    assert "aws" in tech_stack or "aws s3" in tech_stack or "s3" in tech_stack


def test_analyze_repository_detects_engineering_signals(
    github_analysis_service: GitHubAnalysisService,
    sample_readme_text: str,
    sample_metadata: dict,
) -> None:
    tech_stack = ["java", "spring boot", "typescript", "docker", "github actions"]

    signals = github_analysis_service._detect_engineering_signals(  # noqa: SLF001
        readme_text=sample_readme_text,
        metadata=sample_metadata,
        tech_stack=tech_stack,
    )

    assert isinstance(signals, dict)
    assert "architecture" in signals or "documentation" in signals or "deployment" in signals


def test_analyze_repository_builds_strengths(
    github_analysis_service: GitHubAnalysisService,
    sample_repository_name: str,
    sample_description: str,
    sample_readme_text: str,
    sample_metadata: dict,
) -> None:
    strengths = github_analysis_service._build_repository_strengths(  # noqa: SLF001
        repository_name=sample_repository_name,
        description=sample_description,
        readme_text=sample_readme_text,
        tech_stack=["java", "spring boot", "typescript", "aws"],
        engineering_signals={
            "architecture": ["architecture", "layered"],
            "documentation": ["installation", "usage"],
        },
        metadata=sample_metadata,
    )

    assert isinstance(strengths, list)
    assert len(strengths) >= 1


def test_analyze_repository_builds_weaknesses(
    github_analysis_service: GitHubAnalysisService,
    sample_readme_text: str,
) -> None:
    weaknesses = github_analysis_service._build_repository_weaknesses(  # noqa: SLF001
        readme_text=sample_readme_text,
        engineering_signals={"documentation": ["installation", "usage"]},
        metadata={},
    )

    assert isinstance(weaknesses, list)


def test_analyze_repository_builds_risks(
    github_analysis_service: GitHubAnalysisService,
    sample_readme_text: str,
) -> None:
    risks = github_analysis_service._build_repository_risks(  # noqa: SLF001
        readme_text=sample_readme_text,
        metadata={},
        engineering_signals={"architecture": ["architecture"]},
    )

    assert isinstance(risks, list)


def test_analyze_repository_builds_resume_bullets(
    github_analysis_service: GitHubAnalysisService,
    sample_repository_name: str,
    sample_description: str,
    sample_readme_text: str,
) -> None:
    bullets = github_analysis_service._build_resume_bullets(  # noqa: SLF001
        repository_name=sample_repository_name,
        description=sample_description,
        readme_text=sample_readme_text,
        tech_stack=["java", "spring boot", "aws", "typescript"],
        engineering_signals={
            "architecture": ["architecture"],
            "deployment": ["docker"],
            "testing": ["pytest"],
        },
    )

    assert isinstance(bullets, list)
    assert len(bullets) >= 1


def test_analyze_repository_builds_summary(
    github_analysis_service: GitHubAnalysisService,
    sample_repository_name: str,
    sample_description: str,
) -> None:
    summary = github_analysis_service._build_repository_summary(  # noqa: SLF001
        repository_name=sample_repository_name,
        description=sample_description,
        tech_stack=["java", "spring boot", "aws"],
        engineering_signals={"architecture": ["architecture"], "documentation": ["usage"]},
    )

    assert isinstance(summary, str)
    assert sample_repository_name in summary
    assert "java" in summary.lower() or "spring boot" in summary.lower()


# ---------------------------------------------------------------------
# Skill extraction tests
# ---------------------------------------------------------------------
def test_extract_skills_returns_valid_response(
    github_analysis_service: GitHubAnalysisService,
    sample_repository_name: str,
    sample_description: str,
    sample_readme_text: str,
    sample_languages: list[str],
    sample_topics: list[str],
    sample_metadata: dict,
) -> None:
    request = {
        "repository_name": sample_repository_name,
        "description": sample_description,
        "readme_text": sample_readme_text,
        "languages": sample_languages,
        "topics": sample_topics,
        "metadata": sample_metadata,
    }

    response = github_analysis_service.extract_skills(request)

    assert response["success"] is True
    assert isinstance(response["languages"], list)
    assert isinstance(response["frameworks"], list)
    assert isinstance(response["tools"], list)
    assert isinstance(response["platforms"], list)
    assert isinstance(response["databases"], list)
    assert isinstance(response["cloud"], list)
    assert isinstance(response["concepts"], list)
    assert isinstance(response["confidence_notes"], list)


def test_extract_skills_detects_expected_terms(
    github_analysis_service: GitHubAnalysisService,
    sample_repository_name: str,
    sample_description: str,
    sample_readme_text: str,
    sample_languages: list[str],
    sample_topics: list[str],
    sample_metadata: dict,
) -> None:
    extracted = github_analysis_service._heuristic_skill_extraction(  # noqa: SLF001
        repository_name=sample_repository_name,
        description=sample_description,
        readme_text=sample_readme_text,
        languages=sample_languages,
        topics=sample_topics,
        metadata=sample_metadata,
    )

    assert "java" in {item.lower() for item in extracted["languages"]}
    assert "spring boot" in {item.lower() for item in extracted["frameworks"]}
    assert "mysql" in {item.lower() for item in extracted["databases"]}
    assert "aws" in {item.lower() for item in extracted["cloud"]} or "aws s3" in {
        item.lower() for item in extracted["cloud"]
    }


def test_build_skill_confidence_notes_returns_list(
    github_analysis_service: GitHubAnalysisService,
    sample_readme_text: str,
    sample_metadata: dict,
) -> None:
    notes = github_analysis_service._build_skill_confidence_notes(  # noqa: SLF001
        readme_text=sample_readme_text,
        metadata=sample_metadata,
        languages=["java", "typescript"],
        frameworks=["spring boot", "next.js"],
        databases=["mysql"],
        cloud=["aws"],
        tools=["git", "github"],
        platforms=["rest api"],
        concepts=["architecture", "testing"],
    )

    assert isinstance(notes, list)
    assert len(notes) >= 1


# ---------------------------------------------------------------------
# README analysis tests
# ---------------------------------------------------------------------
def test_analyze_readme_returns_valid_response(
    github_analysis_service: GitHubAnalysisService,
    sample_repository_name: str,
    sample_readme_text: str,
) -> None:
    request = {
        "repository_name": sample_repository_name,
        "readme_text": sample_readme_text,
    }

    response = github_analysis_service.analyze_readme(request)

    assert response["success"] is True
    assert isinstance(response["project_summary"], str)
    assert isinstance(response["documentation_quality"], str)
    assert isinstance(response["detected_stack"], list)
    assert isinstance(response["missing_sections"], list)
    assert isinstance(response["strengths"], list)
    assert isinstance(response["suggestions"], list)


def test_analyze_readme_detects_headings(
    github_analysis_service: GitHubAnalysisService,
    sample_readme_text: str,
) -> None:
    headings = github_analysis_service._extract_readme_headings(sample_readme_text)  # noqa: SLF001

    assert isinstance(headings, list)
    lowered = {item.lower() for item in headings}
    assert "features" in lowered
    assert "tech stack" in lowered
    assert "installation" in lowered


def test_analyze_readme_detects_missing_sections(
    github_analysis_service: GitHubAnalysisService,
) -> None:
    small_readme = """
# Demo Project

A small test project.

## Features
- Demo feature

## Installation
Run npm install
    """.strip()

    headings = github_analysis_service._extract_readme_headings(small_readme)  # noqa: SLF001
    missing = github_analysis_service._detect_missing_readme_sections(  # noqa: SLF001
        headings=headings,
        readme_text=small_readme,
    )

    assert isinstance(missing, list)
    assert "usage" in missing or "architecture" in missing or "tech stack" in missing


def test_analyze_readme_scores_documentation_quality(
    github_analysis_service: GitHubAnalysisService,
    sample_readme_text: str,
) -> None:
    headings = github_analysis_service._extract_readme_headings(sample_readme_text)  # noqa: SLF001
    missing = github_analysis_service._detect_missing_readme_sections(  # noqa: SLF001
        headings=headings,
        readme_text=sample_readme_text,
    )

    quality = github_analysis_service._score_documentation_quality(  # noqa: SLF001
        readme_text=sample_readme_text,
        headings=headings,
        missing_sections=missing,
    )

    assert quality in {"weak", "fair", "good", "strong"}


def test_analyze_readme_builds_strengths(
    github_analysis_service: GitHubAnalysisService,
    sample_readme_text: str,
) -> None:
    headings = github_analysis_service._extract_readme_headings(sample_readme_text)  # noqa: SLF001
    missing = github_analysis_service._detect_missing_readme_sections(  # noqa: SLF001
        headings=headings,
        readme_text=sample_readme_text,
    )

    strengths = github_analysis_service._build_readme_strengths(  # noqa: SLF001
        readme_text=sample_readme_text,
        headings=headings,
        missing_sections=missing,
    )

    assert isinstance(strengths, list)
    assert len(strengths) >= 1


def test_analyze_readme_builds_suggestions(
    github_analysis_service: GitHubAnalysisService,
) -> None:
    readme_text = """
# Demo Project

A small project.

## Features
- One feature
    """.strip()

    suggestions = github_analysis_service._build_readme_suggestions(  # noqa: SLF001
        readme_text=readme_text,
        missing_sections=["installation", "usage", "architecture"],
    )

    assert isinstance(suggestions, list)
    assert len(suggestions) >= 1


# ---------------------------------------------------------------------
# Utility/helper tests
# ---------------------------------------------------------------------
def test_detect_tech_stack_from_combined_inputs(
    github_analysis_service: GitHubAnalysisService,
    sample_repository_name: str,
    sample_description: str,
    sample_readme_text: str,
    sample_languages: list[str],
    sample_topics: list[str],
    sample_metadata: dict,
) -> None:
    stack = github_analysis_service._detect_tech_stack(  # noqa: SLF001
        repository_name=sample_repository_name,
        description=sample_description,
        readme_text=sample_readme_text,
        languages=sample_languages,
        topics=sample_topics,
        metadata=sample_metadata,
    )

    assert isinstance(stack, list)
    assert len(stack) >= 3


def test_extract_platform_terms_detects_platform_signals(
    github_analysis_service: GitHubAnalysisService,
) -> None:
    platforms = github_analysis_service._extract_platform_terms(  # noqa: SLF001
        "This is a full stack web application with REST API and microservices."
    )

    lowered = {item.lower() for item in platforms}
    assert "rest api" in lowered or "full stack" in lowered or "microservices" in lowered


def test_extract_concept_terms_detects_concepts(
    github_analysis_service: GitHubAnalysisService,
) -> None:
    concepts = github_analysis_service._extract_concept_terms(  # noqa: SLF001
        "The system uses authentication, authorization, testing, scalability, and observability."
    )

    lowered = {item.lower() for item in concepts}
    assert "authentication" in lowered
    assert "authorization" in lowered
    assert "testing" in lowered or "observability" in lowered


def test_extract_first_meaningful_paragraph_returns_text(
    github_analysis_service: GitHubAnalysisService,
    sample_readme_text: str,
) -> None:
    paragraph = github_analysis_service._extract_first_meaningful_paragraph(  # noqa: SLF001
        sample_readme_text
    )

    assert isinstance(paragraph, str)
    assert paragraph.strip() != ""


def test_infer_project_name_from_url_returns_repo_name(
    github_analysis_service: GitHubAnalysisService,
) -> None:
    name = github_analysis_service._infer_project_name_from_url(  # noqa: SLF001
        "https://github.com/example/my-awesome-project"
    )

    assert name == "my-awesome-project"


def test_prettify_skill_handles_common_terms(
    github_analysis_service: GitHubAnalysisService,
) -> None:
    assert github_analysis_service._prettify_skill("aws") == "AWS"  # noqa: SLF001
    assert github_analysis_service._prettify_skill("spring boot") == "Spring Boot"  # noqa: SLF001
    assert github_analysis_service._prettify_skill("next.js") == "Next.js"  # noqa: SLF001


def test_try_llm_repository_analysis_returns_none_when_no_client(
    github_analysis_service: GitHubAnalysisService,
    sample_repository_url: str,
    sample_repository_name: str,
    sample_description: str,
    sample_readme_text: str,
    sample_languages: list[str],
    sample_topics: list[str],
    sample_metadata: dict,
) -> None:
    github_analysis_service.llm_client = None

    result = github_analysis_service._try_llm_repository_analysis(  # noqa: SLF001
        repository_url=sample_repository_url,
        repository_name=sample_repository_name,
        description=sample_description,
        readme_text=sample_readme_text,
        languages=sample_languages,
        topics=sample_topics,
        metadata=sample_metadata,
    )

    assert result is None


def test_try_llm_skill_extraction_returns_none_when_no_client(
    github_analysis_service: GitHubAnalysisService,
    sample_repository_name: str,
    sample_description: str,
    sample_readme_text: str,
    sample_languages: list[str],
    sample_topics: list[str],
    sample_metadata: dict,
) -> None:
    github_analysis_service.llm_client = None

    result = github_analysis_service._try_llm_skill_extraction(  # noqa: SLF001
        repository_name=sample_repository_name,
        description=sample_description,
        readme_text=sample_readme_text,
        languages=sample_languages,
        topics=sample_topics,
        metadata=sample_metadata,
    )

    assert result is None


def test_try_llm_readme_analysis_returns_none_when_no_client(
    github_analysis_service: GitHubAnalysisService,
    sample_repository_name: str,
    sample_readme_text: str,
) -> None:
    github_analysis_service.llm_client = None

    result = github_analysis_service._try_llm_readme_analysis(  # noqa: SLF001
        repository_name=sample_repository_name,
        readme_text=sample_readme_text,
    )

    assert result is None