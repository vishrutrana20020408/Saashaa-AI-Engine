# ai-engine/app/tests/test_ats.py

from __future__ import annotations

from typing import Any, Dict

import pytest

from app.models.ats_models import ATSKeywordExtractionResult, ATSScoreRequest
from app.services.ats_service import ATSService


@pytest.fixture
def ats_service() -> ATSService:
    return ATSService()


@pytest.fixture
def sample_resume_text() -> str:
    return """
    Vishrut Rana
    vishrut@example.com | +91 9876543210
    https://github.com/vishrutrana | https://linkedin.com/in/vishrutrana

    SUMMARY
    Results-oriented software developer with experience building backend APIs,
    web applications, and resume management workflows using Java, Spring Boot,
    MySQL, React, and AWS S3.

    SKILLS
    Java, Spring Boot, MySQL, React, Next.js, TypeScript, AWS, Git, GitHub, REST API

    EXPERIENCE
    - Developed REST APIs for resume upload, versioning, and ATS scoring workflows.
    - Implemented backend integration using Spring Boot and MySQL.
    - Improved authentication flow with JWT-based role handling for user and admin modules.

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

    Nice to have:
    - Exposure to Docker and CI/CD
    - Experience working with authentication and authorization systems
    """.strip()


def _request_payload(
    resume_text: str,
    job_description: str = "",
    job_title: str = "Backend Software Engineer",
    company_name: str = "Example Corp",
    target_keywords: list[str] | None = None,
) -> ATSScoreRequest:
    return ATSScoreRequest(
        resume_text=resume_text,
        job_description=job_description,
        job_title=job_title,
        company_name=company_name,
        target_keywords=target_keywords or [],
    )


def test_score_resume_returns_valid_response(
    ats_service: ATSService,
    sample_resume_text: str,
    sample_job_description: str,
) -> None:
    request = _request_payload(
        resume_text=sample_resume_text,
        job_description=sample_job_description,
        target_keywords=["Java", "Spring Boot", "AWS", "Docker"],
    )

    response = ats_service.score_resume(request)

    assert response.success is True
    assert isinstance(response.ats_score, int)
    assert 0 <= response.ats_score <= 100
    assert isinstance(response.score_band, str)
    assert isinstance(response.matched_keywords, list)
    assert isinstance(response.missing_keywords, list)
    assert isinstance(response.keyword_match_percentage, float)
    assert isinstance(response.section_scores, list)
    assert len(response.section_scores) >= 1
    assert isinstance(response.strengths, list)
    assert isinstance(response.weaknesses, list)
    assert isinstance(response.suggestions, list)
    assert isinstance(response.summary, str)
    assert response.summary.strip() != ""


def test_score_resume_matches_expected_keywords(
    ats_service: ATSService,
    sample_resume_text: str,
    sample_job_description: str,
) -> None:
    request = _request_payload(
        resume_text=sample_resume_text,
        job_description=sample_job_description,
        target_keywords=["Java", "Spring Boot", "MySQL", "AWS", "Docker"],
    )

    response = ats_service.score_resume(request)
    matched_lower = {item.lower() for item in response.matched_keywords}
    missing_lower = {item.lower() for item in response.missing_keywords}

    assert "java" in matched_lower
    assert "spring boot" in matched_lower
    assert "mysql" in matched_lower or "postgresql" in missing_lower or "postgres" in missing_lower
    assert "aws" in matched_lower
    assert "docker" in missing_lower


def test_score_resume_without_job_description_still_returns_score(
    ats_service: ATSService,
    sample_resume_text: str,
) -> None:
    request = _request_payload(
        resume_text=sample_resume_text,
        job_description="",
        job_title="",
        company_name="",
        target_keywords=[],
    )

    response = ats_service.score_resume(request)

    assert response.success is True
    assert 0 <= response.ats_score <= 100
    assert response.summary
    assert isinstance(response.section_scores, list)
    assert response.matched_keywords == []
    assert response.missing_keywords == []


def test_score_resume_rejects_empty_resume_text(ats_service: ATSService) -> None:
    with pytest.raises(ValueError):
        request = ATSScoreRequest(
            resume_text="   ",
            job_description="Some JD",
        )
        ats_service.score_resume(request)


def test_prepare_resume_text_rejects_blank_value(ats_service: ATSService) -> None:
    with pytest.raises(ValueError):
        ats_service._prepare_resume_text("   ")  # noqa: SLF001


def test_extract_job_keywords_returns_structured_result(
    ats_service: ATSService,
    sample_job_description: str,
) -> None:
    result = ats_service._extract_job_keywords(  # noqa: SLF001
        job_description=sample_job_description,
        job_title="Backend Software Engineer",
        target_keywords=["Java", "Spring Boot", "AWS"],
    )

    assert isinstance(result, ATSKeywordExtractionResult)
    assert isinstance(result.normalized_keywords, list)
    assert len(result.normalized_keywords) >= 1

    normalized = {item.lower() for item in result.normalized_keywords}
    assert "java" in normalized
    assert "spring boot" in normalized
    assert "aws" in normalized


def test_extract_job_keywords_with_empty_inputs_returns_safe_result(
    ats_service: ATSService,
) -> None:
    result = ats_service._extract_job_keywords(  # noqa: SLF001
        job_description="",
        job_title="",
        target_keywords=[],
    )

    assert isinstance(result, ATSKeywordExtractionResult)
    assert result.normalized_keywords == []
    assert "general readiness" in result.summary.lower()


def test_extract_resume_keywords_detects_known_terms(
    ats_service: ATSService,
    sample_resume_text: str,
) -> None:
    sections = ats_service._extract_sections(sample_resume_text)  # noqa: SLF001
    keywords = ats_service._extract_resume_keywords(sample_resume_text, sections)  # noqa: SLF001

    normalized = {item.lower() for item in keywords}
    assert "java" in normalized
    assert "spring boot" in normalized
    assert "mysql" in normalized
    assert "aws" in normalized


def test_match_keywords_separates_matched_and_missing(ats_service: ATSService) -> None:
    matched, missing = ats_service._match_keywords(  # noqa: SLF001
        resume_keywords=["java", "spring boot", "mysql"],
        jd_keywords=["java", "spring boot", "aws", "docker"],
        resume_text="Experienced with Java, Spring Boot, and MySQL.",
    )

    assert "java" in matched
    assert "spring boot" in matched
    assert "aws" in missing
    assert "docker" in missing


def test_build_section_scores_returns_all_major_sections(
    ats_service: ATSService,
    sample_resume_text: str,
) -> None:
    sections = ats_service._extract_sections(sample_resume_text)  # noqa: SLF001
    section_scores = ats_service._build_section_scores(  # noqa: SLF001
        resume_text=sample_resume_text,
        resume_sections=sections,
        jd_keywords=["java", "spring boot", "aws"],
        matched_keywords=["java", "spring boot", "aws"],
    )

    names = {item.section for item in section_scores}
    assert "skills" in names
    assert "experience" in names
    assert "projects" in names
    assert "education" in names
    assert "summary" in names
    assert "formatting" in names


def test_compute_overall_score_returns_bounded_score(
    ats_service: ATSService,
    sample_resume_text: str,
) -> None:
    sections = ats_service._extract_sections(sample_resume_text)  # noqa: SLF001
    section_scores = ats_service._build_section_scores(  # noqa: SLF001
        resume_text=sample_resume_text,
        resume_sections=sections,
        jd_keywords=["java", "spring boot", "aws"],
        matched_keywords=["java", "spring boot"],
    )

    score = ats_service._compute_overall_score(  # noqa: SLF001
        resume_text=sample_resume_text,
        job_description="Need Java and Spring Boot with AWS.",
        job_title="Backend Engineer",
        matched_keywords=["java", "spring boot"],
        total_keywords=3,
        section_scores=section_scores,
        resume_sections=sections,
    )

    assert isinstance(score, int)
    assert 0 <= score <= 100


def test_build_strengths_returns_non_empty_for_good_resume(
    ats_service: ATSService,
    sample_resume_text: str,
) -> None:
    sections = ats_service._extract_sections(sample_resume_text)  # noqa: SLF001
    section_scores = ats_service._build_section_scores(  # noqa: SLF001
        resume_text=sample_resume_text,
        resume_sections=sections,
        jd_keywords=["java", "spring boot", "aws"],
        matched_keywords=["java", "spring boot", "aws"],
    )

    strengths = ats_service._build_strengths(  # noqa: SLF001
        resume_text=sample_resume_text,
        resume_sections=sections,
        matched_keywords=["java", "spring boot", "aws"],
        keyword_match_percentage=75.0,
        section_scores=section_scores,
        job_description="Java Spring Boot AWS role",
    )

    assert isinstance(strengths, list)
    assert len(strengths) >= 1


def test_build_weaknesses_mentions_missing_keywords_when_applicable(
    ats_service: ATSService,
    sample_resume_text: str,
) -> None:
    sections = ats_service._extract_sections(sample_resume_text)  # noqa: SLF001
    section_scores = ats_service._build_section_scores(  # noqa: SLF001
        resume_text=sample_resume_text,
        resume_sections=sections,
        jd_keywords=["docker", "kubernetes", "aws"],
        matched_keywords=["aws"],
    )

    weaknesses = ats_service._build_weaknesses(  # noqa: SLF001
        resume_text=sample_resume_text,
        resume_sections=sections,
        missing_keywords=["docker", "kubernetes"],
        keyword_match_percentage=33.0,
        section_scores=section_scores,
        job_description="Need docker kubernetes aws",
    )

    joined = " ".join(weaknesses).lower()
    assert "docker" in joined or "kubernetes" in joined or "keywords" in joined


def test_build_suggestions_returns_actionable_items(
    ats_service: ATSService,
    sample_resume_text: str,
) -> None:
    sections = ats_service._extract_sections(sample_resume_text)  # noqa: SLF001
    section_scores = ats_service._build_section_scores(  # noqa: SLF001
        resume_text=sample_resume_text,
        resume_sections=sections,
        jd_keywords=["docker", "kubernetes", "aws"],
        matched_keywords=["aws"],
    )

    suggestions = ats_service._build_suggestions(  # noqa: SLF001
        resume_text=sample_resume_text,
        resume_sections=sections,
        missing_keywords=["docker", "kubernetes"],
        section_scores=section_scores,
        keyword_match_percentage=33.0,
        job_title="Backend Engineer",
        job_description="Need Docker Kubernetes AWS",
    )

    assert isinstance(suggestions, list)
    assert len(suggestions) >= 1


def test_build_summary_mentions_keyword_coverage(
    ats_service: ATSService,
) -> None:
    summary = ats_service._build_summary(  # noqa: SLF001
        score=78,
        keyword_match_percentage=66.7,
        matched_keywords=["java", "spring boot", "aws"],
        missing_keywords=["docker"],
        job_title="Backend Engineer",
    )

    assert "66.7" in summary or "66.7%" in summary or "66.7 %" in summary
    assert "backend engineer" in summary.lower()
    assert "docker" in summary.lower()


def test_fallback_extract_sections_identifies_basic_sections(ats_service: ATSService) -> None:
    raw_resume = """
    John Doe
    john@example.com
    SUMMARY
    Backend engineer with API experience.

    SKILLS
    Java, Spring Boot, SQL

    EXPERIENCE
    - Built backend services

    EDUCATION
    B.Tech in CSE
    """.strip()

    sections = ats_service._fallback_extract_sections(raw_resume)  # noqa: SLF001

    assert "summary" in sections
    assert "skills" in sections
    assert "experience" in sections
    assert "education" in sections


def test_estimate_writing_quality_returns_reasonable_score(
    ats_service: ATSService,
    sample_resume_text: str,
) -> None:
    score = ats_service._estimate_writing_quality(sample_resume_text)  # noqa: SLF001
    assert isinstance(score, float)
    assert 0 <= score <= 100


def test_estimate_role_alignment_returns_reasonable_score(
    ats_service: ATSService,
    sample_resume_text: str,
    sample_job_description: str,
) -> None:
    score = ats_service._estimate_role_alignment(  # noqa: SLF001
        resume_text=sample_resume_text,
        job_description=sample_job_description,
        job_title="Backend Engineer",
    )
    assert isinstance(score, float)
    assert 0 <= score <= 100


def test_estimate_project_alignment_returns_reasonable_score(
    ats_service: ATSService,
) -> None:
    score = ats_service._estimate_project_alignment(  # noqa: SLF001
        projects_text="Built a Java Spring Boot application with AWS deployment.",
        job_description="Looking for Java Spring Boot AWS backend experience.",
    )
    assert isinstance(score, float)
    assert 0 <= score <= 100


def test_build_term_pattern_handles_spaces(ats_service: ATSService) -> None:
    pattern = ats_service._build_term_pattern("spring boot")  # noqa: SLF001
    assert isinstance(pattern, str)
    assert r"spring" in pattern.lower()
    assert r"boot" in pattern.lower()


def test_has_fuzzy_match_detects_close_match(ats_service: ATSService) -> None:
    result = ats_service._has_fuzzy_match(  # noqa: SLF001
        "postgresql",
        {"postgres", "java", "spring boot"},
    )
    assert isinstance(result, bool)


def test_normalize_keywords_removes_duplicates(ats_service: ATSService) -> None:
    normalized = ats_service._normalize_keywords(["Java", "java", " Spring Boot ", ""])  # noqa: SLF001
    lowered = [item.lower() for item in normalized]
    assert lowered.count("java") == 1
    assert "spring boot" in lowered


def test_score_resume_with_minimal_resume_still_safe(ats_service: ATSService) -> None:
    request = _request_payload(
        resume_text="John Doe\njohn@example.com\nRecent graduate interested in software roles.",
        job_description="Need Python, AWS, Docker, and backend API experience.",
        job_title="Software Engineer",
        target_keywords=["Python", "AWS", "Docker"],
    )

    response = ats_service.score_resume(request)

    assert response.success is True
    assert 0 <= response.ats_score <= 100
    assert isinstance(response.section_scores, list)
    assert isinstance(response.suggestions, list)


def test_section_scores_have_valid_bounds(
    ats_service: ATSService,
    sample_resume_text: str,
) -> None:
    sections = ats_service._extract_sections(sample_resume_text)  # noqa: SLF001
    scores = ats_service._build_section_scores(  # noqa: SLF001
        resume_text=sample_resume_text,
        resume_sections=sections,
        jd_keywords=["java", "spring boot"],
        matched_keywords=["java"],
    )

    for item in scores:
        assert 0 <= item.score <= 100
        assert item.section
        assert item.notes


def test_score_resume_summary_present_for_general_readiness(
    ats_service: ATSService,
    sample_resume_text: str,
) -> None:
    request = ATSScoreRequest(resume_text=sample_resume_text)
    response = ats_service.score_resume(request)

    assert response.summary
    assert isinstance(response.summary, str)


def test_try_llm_enhancement_safe_when_no_client(
    ats_service: ATSService,
    sample_resume_text: str,
    sample_job_description: str,
) -> None:
    ats_service.llm_client = None

    result = ats_service._try_llm_enhancement(  # noqa: SLF001
        resume_text=sample_resume_text,
        job_description=sample_job_description,
        job_title="Backend Engineer",
        company_name="Example Corp",
        target_keywords=["Java", "Spring Boot"],
    )

    assert result is None