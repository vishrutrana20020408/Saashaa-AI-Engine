# ai-engine/app/tests/test_resume.py

from __future__ import annotations

import pytest

from app.models.resume_models import (
    ResumeAnalyzeRequest,
    ResumeTailorRequest,
    ResumeToolsExtractRequest,
    ToolKnowledgeAnswerRequest,
)
from app.services.resume_analysis_service import ResumeAnalysisService
from app.services.resume_tailoring_service import ResumeTailoringService


@pytest.fixture
def resume_analysis_service() -> ResumeAnalysisService:
    return ResumeAnalysisService()


@pytest.fixture
def resume_tailoring_service() -> ResumeTailoringService:
    return ResumeTailoringService()


@pytest.fixture
def sample_resume_text() -> str:
    return """
    Vishrut Rana
    vishrut@example.com | +91 9876543210
    https://github.com/vishrutrana | https://linkedin.com/in/vishrutrana

    SUMMARY
    Results-oriented software developer with experience building backend APIs,
    web applications, and resume management workflows using Java, Spring Boot,
    MySQL, React, Next.js, TypeScript, AWS S3, and JWT-based authentication.

    SKILLS
    Java, Spring Boot, MySQL, React, Next.js, TypeScript, AWS, Git, GitHub, REST API, JWT

    EXPERIENCE
    - Developed REST APIs for resume upload, versioning, and ATS scoring workflows.
    - Implemented backend integration using Spring Boot and MySQL.
    - Improved authentication flow with JWT-based role handling for user and admin modules.
    - Built backend service communication for resume tailoring and job-aligned workflows.

    PROJECTS
    - Built a Resume Management System with version tracking and resume tailoring support.
    - Created backend-integrated frontend workflows using Next.js and TypeScript.
    - Integrated AWS S3 for file storage and retrieval.

    EDUCATION
    Bachelor of Technology in Computer Science
    """.strip()


@pytest.fixture
def sample_job_description() -> str:
    return """
    We are hiring a Backend Software Engineer.

    Required:
    - Strong experience with Java and Spring Boot
    - Experience building REST APIs and microservices
    - Good understanding of MySQL or PostgreSQL
    - Familiarity with AWS cloud services
    - Strong debugging and problem-solving skills
    - Experience with authentication and authorization systems

    Nice to have:
    - Exposure to Docker and CI/CD
    - Experience with scalable backend architecture
    """.strip()


@pytest.fixture
def sample_tool_answers_payload() -> dict:
    return {
        "docker": "no",
        "aws": "yes",
        "spring boot": "yes",
        "ci/cd": "partial",
        "postgresql": "unknown",
    }


# ---------------------------------------------------------------------
# Resume analysis tests
# ---------------------------------------------------------------------
def test_analyze_resume_returns_valid_response(
    resume_analysis_service: ResumeAnalysisService,
    sample_resume_text: str,
    sample_job_description: str,
) -> None:
    request = ResumeAnalyzeRequest(
        resume_text=sample_resume_text,
        job_description=sample_job_description,
        target_role="Backend Software Engineer",
        target_company="Example Corp",
    )

    response = resume_analysis_service.analyze_resume(request)

    assert response.success is True
    assert isinstance(response.parsed_sections, dict)
    assert isinstance(response.detected_skills, list)
    assert isinstance(response.detected_roles, list)
    assert isinstance(response.strengths, list)
    assert isinstance(response.weaknesses, list)
    assert isinstance(response.improvement_suggestions, list)
    assert isinstance(response.section_observations, list)
    assert isinstance(response.missing_elements, list)
    assert isinstance(response.summary, str)
    assert response.summary.strip() != ""


def test_analyze_resume_detects_expected_sections(
    resume_analysis_service: ResumeAnalysisService,
    sample_resume_text: str,
) -> None:
    sections = resume_analysis_service._extract_sections(sample_resume_text)  # noqa: SLF001

    keys = {key.lower() for key in sections.keys()}
    assert "summary" in keys
    assert "skills" in keys
    assert "experience" in keys
    assert "projects" in keys
    assert "education" in keys


def test_analyze_resume_detects_expected_skills(
    resume_analysis_service: ResumeAnalysisService,
    sample_resume_text: str,
) -> None:
    sections = resume_analysis_service._extract_sections(sample_resume_text)  # noqa: SLF001
    skills = resume_analysis_service._extract_detected_skills(  # noqa: SLF001
        resume_text=sample_resume_text,
        parsed_sections=sections,
    )

    lowered = {item.lower() for item in skills}
    assert "java" in lowered
    assert "spring boot" in lowered
    assert "mysql" in lowered
    assert "aws" in lowered
    assert "react" in lowered or "next.js" in lowered


def test_analyze_resume_detects_expected_roles(
    resume_analysis_service: ResumeAnalysisService,
    sample_resume_text: str,
    sample_job_description: str,
) -> None:
    roles = resume_analysis_service._extract_detected_roles(  # noqa: SLF001
        resume_text=sample_resume_text,
        target_role="Backend Software Engineer",
        job_description=sample_job_description,
    )

    assert isinstance(roles, list)
    assert len(roles) >= 1
    combined = " ".join(roles).lower()
    assert "backend" in combined or "software" in combined or "engineer" in combined


def test_analyze_resume_extracts_contact_info(
    resume_analysis_service: ResumeAnalysisService,
    sample_resume_text: str,
) -> None:
    contact_info = resume_analysis_service._extract_contact_info(sample_resume_text)  # noqa: SLF001

    assert contact_info.get("email") == "vishrut@example.com"
    assert "github" in contact_info
    assert "linkedin" in contact_info


def test_analyze_resume_builds_strengths(
    resume_analysis_service: ResumeAnalysisService,
    sample_resume_text: str,
    sample_job_description: str,
) -> None:
    sections = resume_analysis_service._extract_sections(sample_resume_text)  # noqa: SLF001
    contact_info = resume_analysis_service._extract_contact_info(sample_resume_text)  # noqa: SLF001
    skills = resume_analysis_service._extract_detected_skills(  # noqa: SLF001
        resume_text=sample_resume_text,
        parsed_sections=sections,
    )
    roles = resume_analysis_service._extract_detected_roles(  # noqa: SLF001
        resume_text=sample_resume_text,
        target_role="Backend Software Engineer",
        job_description=sample_job_description,
    )

    strengths = resume_analysis_service._build_strengths(  # noqa: SLF001
        resume_text=sample_resume_text,
        parsed_sections=sections,
        detected_skills=skills,
        detected_roles=roles,
        contact_info=contact_info,
        job_description=sample_job_description,
        target_role="Backend Software Engineer",
    )

    assert isinstance(strengths, list)
    assert len(strengths) >= 1


def test_analyze_resume_builds_weaknesses(
    resume_analysis_service: ResumeAnalysisService,
    sample_resume_text: str,
    sample_job_description: str,
) -> None:
    sections = resume_analysis_service._extract_sections(sample_resume_text)  # noqa: SLF001
    contact_info = resume_analysis_service._extract_contact_info(sample_resume_text)  # noqa: SLF001
    skills = resume_analysis_service._extract_detected_skills(  # noqa: SLF001
        resume_text=sample_resume_text,
        parsed_sections=sections,
    )

    weaknesses = resume_analysis_service._build_weaknesses(  # noqa: SLF001
        resume_text=sample_resume_text,
        parsed_sections=sections,
        detected_skills=skills,
        contact_info=contact_info,
        job_description=sample_job_description,
        target_role="Backend Software Engineer",
    )

    assert isinstance(weaknesses, list)


def test_analyze_resume_builds_section_observations(
    resume_analysis_service: ResumeAnalysisService,
    sample_resume_text: str,
    sample_job_description: str,
) -> None:
    sections = resume_analysis_service._extract_sections(sample_resume_text)  # noqa: SLF001
    skills = resume_analysis_service._extract_detected_skills(  # noqa: SLF001
        resume_text=sample_resume_text,
        parsed_sections=sections,
    )

    observations = resume_analysis_service._build_section_observations(  # noqa: SLF001
        resume_text=sample_resume_text,
        parsed_sections=sections,
        detected_skills=skills,
        job_description=sample_job_description,
        target_role="Backend Software Engineer",
    )

    assert isinstance(observations, list)
    assert len(observations) >= 4
    assert all(hasattr(item, "section") for item in observations)


def test_analyze_resume_detects_missing_elements(
    resume_analysis_service: ResumeAnalysisService,
) -> None:
    minimal_resume = """
    John Doe
    john@example.com

    EXPERIENCE
    - Worked on backend services.
    """.strip()

    sections = resume_analysis_service._extract_sections(minimal_resume)  # noqa: SLF001
    contact_info = resume_analysis_service._extract_contact_info(minimal_resume)  # noqa: SLF001

    missing = resume_analysis_service._detect_missing_elements(  # noqa: SLF001
        parsed_sections=sections,
        contact_info=contact_info,
        resume_text=minimal_resume,
        target_role="Software Engineer",
    )

    assert isinstance(missing, list)
    assert "skills section" in [item.lower() for item in missing] or "professional summary" in [
        item.lower() for item in missing
    ]


def test_analyze_resume_rejects_empty_resume_text(
    resume_analysis_service: ResumeAnalysisService,
) -> None:
    with pytest.raises(ValueError):
        request = ResumeAnalyzeRequest(
            resume_text="   ",
            job_description="Backend role",
        )
        resume_analysis_service.analyze_resume(request)


def test_try_llm_enhancement_returns_none_when_no_client(
    resume_analysis_service: ResumeAnalysisService,
    sample_resume_text: str,
    sample_job_description: str,
) -> None:
    resume_analysis_service.llm_client = None

    result = resume_analysis_service._try_llm_enhancement(  # noqa: SLF001
        resume_text=sample_resume_text,
        job_description=sample_job_description,
        target_role="Backend Engineer",
        target_company="Example Corp",
    )

    assert result is None


# ---------------------------------------------------------------------
# Resume tailoring tests
# ---------------------------------------------------------------------
def test_extract_tools_from_job_description_returns_valid_response(
    resume_tailoring_service: ResumeTailoringService,
    sample_job_description: str,
) -> None:
    request = ResumeToolsExtractRequest(job_description=sample_job_description)
    response = resume_tailoring_service.extract_tools_from_job_description(request)

    assert response.success is True
    assert isinstance(response.languages, list)
    assert isinstance(response.frameworks, list)
    assert isinstance(response.tools, list)
    assert isinstance(response.platforms, list)
    assert isinstance(response.databases, list)
    assert isinstance(response.cloud, list)
    assert isinstance(response.concepts, list)
    assert isinstance(response.normalized_keywords, list)
    assert isinstance(response.summary, str)


def test_extract_tools_detects_expected_items(
    resume_tailoring_service: ResumeTailoringService,
    sample_job_description: str,
) -> None:
    extracted = resume_tailoring_service._extract_structured_job_tools(sample_job_description)  # noqa: SLF001

    normalized = {item.lower() for item in extracted["normalized_keywords"]}
    assert "java" in normalized
    assert "spring boot" in normalized
    assert "aws" in normalized
    assert "mysql" in normalized or "postgresql" in normalized or "postgres" in normalized


def test_tailor_resume_returns_valid_response(
    resume_tailoring_service: ResumeTailoringService,
    sample_resume_text: str,
    sample_job_description: str,
) -> None:
    request = ResumeTailorRequest(
        resume_text=sample_resume_text,
        job_description=sample_job_description,
        job_title="Backend Software Engineer",
        company_name="Example Corp",
        target_keywords=["Java", "Spring Boot", "AWS", "Docker"],
        known_tools=["Java", "Spring Boot", "AWS", "JWT"],
        constraints="Do not invent experience.",
    )

    response = resume_tailoring_service.tailor_resume(request)

    assert response.success is True
    assert isinstance(response.tailored_resume_text, str)
    assert response.tailored_resume_text.strip() != ""
    assert isinstance(response.summary, str)
    assert isinstance(response.applied_changes, list)
    assert isinstance(response.matched_keywords, list)
    assert isinstance(response.missing_keywords, list)
    assert isinstance(response.suggestions, list)
    assert response.ats_score_before is None or 0 <= response.ats_score_before <= 100
    assert response.ats_score_after is None or 0 <= response.ats_score_after <= 100


def test_tailor_resume_does_not_force_unknown_tool_into_allowed_set(
    resume_tailoring_service: ResumeTailoringService,
    sample_resume_text: str,
) -> None:
    allowed = resume_tailoring_service._build_allowed_tool_set(  # noqa: SLF001
        resume_text=sample_resume_text,
        known_tools=["docker"],
        confirmed_tools=[],
    )

    assert "docker" in allowed
    assert "java" in allowed
    assert "spring boot" in allowed


def test_tailor_resume_with_tool_answers_returns_valid_response(
    resume_tailoring_service: ResumeTailoringService,
    sample_resume_text: str,
    sample_job_description: str,
    sample_tool_answers_payload: dict,
) -> None:
    request = ToolKnowledgeAnswerRequest(
        resume_text=sample_resume_text,
        job_description=sample_job_description,
        job_title="Backend Software Engineer",
        company_name="Example Corp",
        detected_tools=["Docker", "AWS", "Spring Boot", "CI/CD", "PostgreSQL"],
        tool_answers=sample_tool_answers_payload,
        target_keywords=["Java", "Spring Boot", "AWS", "Docker"],
    )

    response = resume_tailoring_service.tailor_resume_with_tool_answers(request)

    assert response.success is True
    assert isinstance(response.tailored_resume_text, str)
    assert isinstance(response.applied_changes, list)
    assert isinstance(response.suggestions, list)
    assert "docker" not in response.tailored_resume_text.lower() or "excluded" in " ".join(
        response.applied_changes
    ).lower() or "unsupported" in " ".join(response.suggestions).lower()


def test_resolve_tool_answers_classifies_answers_correctly(
    resume_tailoring_service: ResumeTailoringService,
    sample_tool_answers_payload: dict,
) -> None:
    resolution = resume_tailoring_service._resolve_tool_answers(  # noqa: SLF001
        detected_tools=["Docker", "AWS", "Spring Boot", "CI/CD", "PostgreSQL"],
        tool_answers=sample_tool_answers_payload,
    )

    assert "aws" in resolution.confirmed_tools
    assert "spring boot" in resolution.confirmed_tools
    assert "docker" in resolution.rejected_tools
    assert "ci/cd" in resolution.partial_tools
    assert "postgresql" in resolution.unknown_tools


def test_normalize_tool_answer_value_handles_common_values(
    resume_tailoring_service: ResumeTailoringService,
) -> None:
    assert resume_tailoring_service._normalize_tool_answer_value("yes") == "yes"  # noqa: SLF001
    assert resume_tailoring_service._normalize_tool_answer_value("no") == "no"  # noqa: SLF001
    assert resume_tailoring_service._normalize_tool_answer_value("partial") == "partial"  # noqa: SLF001
    assert resume_tailoring_service._normalize_tool_answer_value(True) == "yes"  # noqa: SLF001
    assert resume_tailoring_service._normalize_tool_answer_value(False) == "no"  # noqa: SLF001


def test_tailor_summary_generates_targeted_summary(
    resume_tailoring_service: ResumeTailoringService,
    sample_resume_text: str,
) -> None:
    summary, changed = resume_tailoring_service._tailor_summary(  # noqa: SLF001
        current_summary="Experienced developer building backend APIs.",
        job_title="Backend Software Engineer",
        company_name="Example Corp",
        jd_keywords=["java", "spring boot", "aws"],
        allowed_tool_set={"java", "spring boot", "aws"},
        resume_text=sample_resume_text,
    )

    assert changed is True
    assert isinstance(summary, str)
    assert "backend software engineer" in summary.lower() or "java" in summary.lower()


def test_tailor_skills_section_prioritizes_supported_skills(
    resume_tailoring_service: ResumeTailoringService,
    sample_resume_text: str,
) -> None:
    rebuilt, changed, additions = resume_tailoring_service._tailor_skills_section(  # noqa: SLF001
        current_skills="Java, Spring Boot, MySQL",
        jd_keywords=["java", "spring boot", "aws", "docker"],
        allowed_tool_set={"java", "spring boot", "aws"},
        resume_text=sample_resume_text,
    )

    assert isinstance(rebuilt, str)
    assert changed in {True, False}
    assert "aws" in rebuilt.lower()
    assert "docker" not in rebuilt.lower()
    assert isinstance(additions, list)


def test_tailor_bullet_section_strengthens_lines(
    resume_tailoring_service: ResumeTailoringService,
) -> None:
    current_text = """
    - worked on backend APIs
    - used spring boot for services
    - helped with database integration
    """.strip()

    updated_text, changes = resume_tailoring_service._tailor_bullet_section(  # noqa: SLF001
        section_name="experience",
        current_text=current_text,
        jd_keywords=["spring boot", "java", "mysql"],
        allowed_tool_set={"spring boot", "java", "mysql"},
    )

    assert isinstance(updated_text, str)
    assert isinstance(changes, list)
    assert "worked on" not in updated_text.lower() or "implemented" in updated_text.lower()


def test_improve_bullet_line_is_safe_and_role_relevant(
    resume_tailoring_service: ResumeTailoringService,
) -> None:
    improved = resume_tailoring_service._improve_bullet_line(  # noqa: SLF001
        bullet_text="worked on backend services",
        priority_keywords=["spring boot", "java"],
        allowed_tool_set={"spring boot", "java"},
    )

    assert isinstance(improved, str)
    assert improved.strip() != ""
    assert "spring boot" in improved.lower() or "implemented" in improved.lower() or "developed" in improved.lower()


def test_rebuild_resume_text_outputs_ordered_sections(
    resume_tailoring_service: ResumeTailoringService,
) -> None:
    original_sections = {
        "summary": "Old summary",
        "skills": "Old skills",
        "experience": "Old experience",
    }
    updated_sections = {
        "contact": "John Doe\njohn@example.com",
        "summary": "New summary",
        "skills": "New skills",
        "experience": "New experience",
        "education": "B.Tech",
    }

    rebuilt = resume_tailoring_service._rebuild_resume_text(  # noqa: SLF001
        original_resume="original",
        original_sections=original_sections,
        updated_sections=updated_sections,
    )

    assert rebuilt.startswith("John Doe")
    assert "SUMMARY" in rebuilt
    assert "SKILLS" in rebuilt
    assert "EXPERIENCE" in rebuilt
    assert "EDUCATION" in rebuilt


def test_compute_keyword_match_separates_matched_and_missing(
    resume_tailoring_service: ResumeTailoringService,
    sample_resume_text: str,
) -> None:
    matched, missing = resume_tailoring_service._compute_keyword_match(  # noqa: SLF001
        resume_text=sample_resume_text,
        jd_keywords=["java", "spring boot", "aws", "docker"],
    )

    assert "java" in matched
    assert "spring boot" in matched
    assert "aws" in matched
    assert "docker" in missing


def test_build_tailoring_summary_mentions_scores(
    resume_tailoring_service: ResumeTailoringService,
) -> None:
    summary = resume_tailoring_service._build_tailoring_summary(  # noqa: SLF001
        job_title="Backend Engineer",
        company_name="Example Corp",
        before_score=62,
        after_score=78,
        matched_keywords=["java", "spring boot", "aws"],
        missing_keywords=["docker"],
    )

    assert "62" in summary
    assert "78" in summary
    assert "backend engineer" in summary.lower()


def test_build_tailoring_suggestions_returns_actionable_items(
    resume_tailoring_service: ResumeTailoringService,
) -> None:
    suggestions = resume_tailoring_service._build_tailoring_suggestions(  # noqa: SLF001
        matched_keywords=["java", "spring boot"],
        missing_keywords=["docker", "ci/cd"],
        job_title="Backend Engineer",
        constraints="Do not invent tools.",
        allowed_tool_set={"java", "spring boot", "aws"},
    )

    assert isinstance(suggestions, list)
    assert len(suggestions) >= 1


def test_sanitize_tailored_text_removes_unsupported_known_tools(
    resume_tailoring_service: ResumeTailoringService,
) -> None:
    text = """
    Built backend services using Java, Spring Boot, Docker, Kubernetes, and Terraform.
    """.strip()

    sanitized = resume_tailoring_service._sanitize_tailored_text(  # noqa: SLF001
        text=text,
        allowed_tool_set={"java", "spring boot"},
    )

    assert "java" in sanitized.lower()
    assert "spring boot" in sanitized.lower()
    assert "docker" not in sanitized.lower() or sanitized.lower().count("docker") == 0


def test_try_llm_tailoring_returns_none_when_no_client(
    resume_tailoring_service: ResumeTailoringService,
    sample_resume_text: str,
    sample_job_description: str,
) -> None:
    resume_tailoring_service.llm_client = None

    result = resume_tailoring_service._try_llm_tailoring(  # noqa: SLF001
        resume_text=sample_resume_text,
        job_description=sample_job_description,
        job_title="Backend Engineer",
        company_name="Example Corp",
        target_keywords=["java", "spring boot"],
        known_tools=["java", "spring boot"],
        constraints="Do not invent experience.",
    )

    assert result is None


def test_try_llm_tool_extraction_returns_none_when_no_client(
    resume_tailoring_service: ResumeTailoringService,
    sample_job_description: str,
) -> None:
    resume_tailoring_service.llm_client = None

    result = resume_tailoring_service._try_llm_tool_extraction(  # noqa: SLF001
        job_description=sample_job_description,
    )

    assert result is None


def test_prepare_resume_text_rejects_blank_value(
    resume_tailoring_service: ResumeTailoringService,
) -> None:
    with pytest.raises(ValueError):
        resume_tailoring_service._prepare_resume_text("   ")  # noqa: SLF001


def test_prepare_job_description_rejects_blank_value(
    resume_tailoring_service: ResumeTailoringService,
) -> None:
    with pytest.raises(ValueError):
        resume_tailoring_service._prepare_job_description("   ")  # noqa: SLF001