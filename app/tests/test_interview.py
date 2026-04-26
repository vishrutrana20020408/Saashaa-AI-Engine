# ai-engine/app/tests/test_interview.py

from __future__ import annotations

import pytest

from app.services.interview_feedback_service import InterviewFeedbackService
from app.services.interview_question_service import InterviewQuestionService
from app.services.interview_scoring_service import InterviewScoringService
from app.services.speech_turn_service import SpeechTurnService


@pytest.fixture
def interview_question_service() -> InterviewQuestionService:
    return InterviewQuestionService()


@pytest.fixture
def interview_feedback_service() -> InterviewFeedbackService:
    return InterviewFeedbackService()


@pytest.fixture
def interview_scoring_service() -> InterviewScoringService:
    return InterviewScoringService()


@pytest.fixture
def speech_turn_service() -> SpeechTurnService:
    return SpeechTurnService()


@pytest.fixture
def sample_resume_text() -> str:
    return """
    Vishrut Rana
    Software Developer

    SUMMARY
    Results-oriented developer with experience building backend APIs, resume workflows,
    and frontend-backend integrated systems using Java, Spring Boot, MySQL, React,
    Next.js, TypeScript, AWS, and JWT authentication.

    SKILLS
    Java, Spring Boot, MySQL, React, Next.js, TypeScript, AWS, Git, GitHub, REST API, JWT

    EXPERIENCE
    - Developed REST APIs for resume upload, ATS scoring, and versioning workflows.
    - Built backend integrations using Spring Boot and MySQL.
    - Improved authentication flow using JWT-based role handling.

    PROJECTS
    - Built a Resume Management System with version tracking and resume tailoring support.
    - Created backend-integrated frontend workflows using Next.js and TypeScript.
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
def sample_good_answer() -> str:
    return """
    In one of my recent backend projects, I designed and implemented REST APIs using Java and Spring Boot.
    I used MySQL for persistence and structured the services so that authentication and authorization could
    be handled cleanly with JWT. I focused on clear controller-service separation, tested the endpoints locally,
    and debugged integration issues by checking logs and request payloads. The result was a smoother backend flow
    for resume upload and ATS scoring, and it improved the overall reliability of the application.
    """.strip()


@pytest.fixture
def sample_behavioral_answer() -> str:
    return """
    In a team project, we had a deadline issue because the backend and frontend integration was failing late in the sprint.
    I took ownership of debugging the API contract mismatch, coordinated with my teammate, and clearly split responsibilities.
    We fixed the issue before the deadline, delivered the feature, and I learned the importance of validating integration earlier.
    """.strip()


@pytest.fixture
def sample_ideal_points() -> list[str]:
    return [
        "Java",
        "Spring Boot",
        "REST APIs",
        "MySQL",
        "authentication",
        "debugging",
    ]


# ---------------------------------------------------------------------
# InterviewQuestionService tests
# ---------------------------------------------------------------------
def test_generate_question_returns_valid_response(
    interview_question_service: InterviewQuestionService,
    sample_resume_text: str,
    sample_job_description: str,
) -> None:
    request = {
        "target_role": "Backend Software Engineer",
        "interview_type": "technical",
        "difficulty": "medium",
        "resume_text": sample_resume_text,
        "job_description": sample_job_description,
        "previous_questions": [],
        "language": "en",
    }

    response = interview_question_service.generate_question(request)

    assert response["success"] is True
    assert isinstance(response["question"], str)
    assert response["question"].strip() != ""
    assert isinstance(response["question_type"], str)
    assert isinstance(response["category"], str)
    assert response["difficulty"] == "medium"
    assert isinstance(response["expected_focus"], list)
    assert isinstance(response["follow_up_suggestions"], list)


def test_generate_question_avoids_previous_questions(
    interview_question_service: InterviewQuestionService,
    sample_resume_text: str,
    sample_job_description: str,
) -> None:
    previous = [
        "Can you explain REST API and describe how you would apply it in a real-world software project?"
    ]

    request = {
        "target_role": "Backend Software Engineer",
        "interview_type": "technical",
        "difficulty": "medium",
        "resume_text": sample_resume_text,
        "job_description": sample_job_description,
        "previous_questions": previous,
        "language": "en",
    }

    response = interview_question_service.generate_question(request)

    assert response["question"].strip()
    assert response["question"] not in previous


def test_generate_behavioral_question_returns_behavioral_category(
    interview_question_service: InterviewQuestionService,
) -> None:
    request = {
        "target_role": "Software Engineer",
        "interview_type": "behavioral",
        "difficulty": "medium",
        "resume_text": "",
        "job_description": "",
        "previous_questions": [],
        "language": "en",
    }

    response = interview_question_service.generate_question(request)

    assert response["category"] == "behavioral"
    assert response["question_type"] == "behavioral"


def test_generate_system_design_question_returns_system_design_category(
    interview_question_service: InterviewQuestionService,
) -> None:
    request = {
        "target_role": "Backend Software Engineer",
        "interview_type": "system_design",
        "difficulty": "hard",
        "resume_text": "",
        "job_description": "",
        "previous_questions": [],
        "language": "en",
    }

    response = interview_question_service.generate_question(request)

    assert response["category"] == "system_design"
    assert response["question_type"] == "system_design"


def test_extract_resume_keywords_detects_expected_terms(
    interview_question_service: InterviewQuestionService,
    sample_resume_text: str,
) -> None:
    keywords = interview_question_service._extract_resume_keywords(sample_resume_text)  # noqa: SLF001
    lowered = {item.lower() for item in keywords}

    assert "java" in lowered
    assert "spring boot" in lowered
    assert "mysql" in lowered
    assert "aws" in lowered


def test_extract_job_keywords_detects_expected_terms(
    interview_question_service: InterviewQuestionService,
    sample_job_description: str,
) -> None:
    keywords = interview_question_service._extract_job_keywords(sample_job_description)  # noqa: SLF001
    lowered = {item.lower() for item in keywords}

    assert "java" in lowered
    assert "spring boot" in lowered
    assert "aws" in lowered


def test_build_follow_up_suggestions_returns_items(
    interview_question_service: InterviewQuestionService,
) -> None:
    follow_ups = interview_question_service._build_follow_up_suggestions(  # noqa: SLF001
        category="project",
        difficulty="medium",
        target_role="Backend Engineer",
        context_keywords=["spring boot", "java", "aws"],
    )

    assert isinstance(follow_ups, list)
    assert len(follow_ups) >= 1


def test_try_llm_generation_returns_none_when_no_client(
    interview_question_service: InterviewQuestionService,
    sample_resume_text: str,
    sample_job_description: str,
) -> None:
    interview_question_service.llm_client = None
    context = interview_question_service._build_context(  # noqa: SLF001
        target_role="Backend Engineer",
        interview_type="technical",
        difficulty="medium",
        resume_text=sample_resume_text,
        job_description=sample_job_description,
        previous_questions=[],
        language="en",
    )

    result = interview_question_service._try_llm_generation(context=context)  # noqa: SLF001
    assert result is None


# ---------------------------------------------------------------------
# InterviewFeedbackService tests
# ---------------------------------------------------------------------
def test_generate_feedback_returns_valid_response(
    interview_feedback_service: InterviewFeedbackService,
    sample_job_description: str,
    sample_good_answer: str,
    sample_ideal_points: list[str],
) -> None:
    request = {
        "question": "Explain how you would build backend APIs for a role like this.",
        "answer": sample_good_answer,
        "target_role": "Backend Software Engineer",
        "job_description": sample_job_description,
        "ideal_points": sample_ideal_points,
        "language": "en",
    }

    response = interview_feedback_service.generate_feedback(request)

    assert response["success"] is True
    assert isinstance(response["overall_feedback"], str)
    assert isinstance(response["strengths"], list)
    assert isinstance(response["weaknesses"], list)
    assert isinstance(response["missed_points"], list)
    assert isinstance(response["communication_feedback"], str)
    assert isinstance(response["technical_feedback"], str)
    assert isinstance(response["suggestions"], list)


def test_generate_feedback_rejects_empty_question(
    interview_feedback_service: InterviewFeedbackService,
) -> None:
    with pytest.raises(ValueError):
        interview_feedback_service.generate_feedback(
            {
                "question": "   ",
                "answer": "Some answer",
            }
        )


def test_generate_feedback_rejects_empty_answer(
    interview_feedback_service: InterviewFeedbackService,
) -> None:
    with pytest.raises(ValueError):
        interview_feedback_service.generate_feedback(
            {
                "question": "Explain Java",
                "answer": "   ",
            }
        )


def test_match_ideal_points_detects_matches(
    interview_feedback_service: InterviewFeedbackService,
    sample_good_answer: str,
    sample_ideal_points: list[str],
) -> None:
    matched = interview_feedback_service._match_ideal_points(  # noqa: SLF001
        answer=sample_good_answer,
        ideal_points=sample_ideal_points,
    )

    lowered = {item.lower() for item in matched}
    assert "java" in lowered
    assert "spring boot" in lowered
    assert "mysql" in lowered or "authentication" in lowered


def test_build_strengths_returns_non_empty_for_good_answer(
    interview_feedback_service: InterviewFeedbackService,
    sample_job_description: str,
    sample_good_answer: str,
    sample_ideal_points: list[str],
) -> None:
    context = interview_feedback_service._build_context(  # noqa: SLF001
        question="Explain your backend API experience.",
        answer=sample_good_answer,
        target_role="Backend Engineer",
        job_description=sample_job_description,
        ideal_points=sample_ideal_points,
        language="en",
        interview_type="technical",
    )

    strengths = interview_feedback_service._build_strengths(context)  # noqa: SLF001
    assert isinstance(strengths, list)
    assert len(strengths) >= 1


def test_build_weaknesses_returns_list(
    interview_feedback_service: InterviewFeedbackService,
    sample_job_description: str,
    sample_good_answer: str,
    sample_ideal_points: list[str],
) -> None:
    context = interview_feedback_service._build_context(  # noqa: SLF001
        question="Explain your backend API experience.",
        answer=sample_good_answer,
        target_role="Backend Engineer",
        job_description=sample_job_description,
        ideal_points=sample_ideal_points,
        language="en",
        interview_type="technical",
    )

    weaknesses = interview_feedback_service._build_weaknesses(context)  # noqa: SLF001
    assert isinstance(weaknesses, list)


def test_build_missed_points_returns_remaining_ideal_points(
    interview_feedback_service: InterviewFeedbackService,
) -> None:
    context = interview_feedback_service._build_context(  # noqa: SLF001
        question="Explain backend APIs.",
        answer="I used Java and Spring Boot.",
        target_role="Backend Engineer",
        job_description="Java Spring Boot MySQL AWS",
        ideal_points=["Java", "Spring Boot", "MySQL", "AWS"],
        language="en",
        interview_type="technical",
    )

    missed = interview_feedback_service._build_missed_points(context)  # noqa: SLF001
    lowered = {item.lower() for item in missed}
    assert "mysql" in lowered or "aws" in lowered


def test_try_llm_feedback_returns_none_when_no_client(
    interview_feedback_service: InterviewFeedbackService,
    sample_job_description: str,
    sample_good_answer: str,
    sample_ideal_points: list[str],
) -> None:
    interview_feedback_service.llm_client = None
    context = interview_feedback_service._build_context(  # noqa: SLF001
        question="Explain your backend API experience.",
        answer=sample_good_answer,
        target_role="Backend Engineer",
        job_description=sample_job_description,
        ideal_points=sample_ideal_points,
        language="en",
        interview_type="technical",
    )

    result = interview_feedback_service._try_llm_feedback(context=context)  # noqa: SLF001
    assert result is None


# ---------------------------------------------------------------------
# InterviewScoringService tests
# ---------------------------------------------------------------------
def test_score_answer_returns_valid_response(
    interview_scoring_service: InterviewScoringService,
    sample_good_answer: str,
    sample_ideal_points: list[str],
) -> None:
    request = {
        "question": "How would you design backend APIs for a scalable application?",
        "answer": sample_good_answer,
        "target_role": "Backend Software Engineer",
        "rubric": {
            "relevance": 0.2,
            "correctness": 0.3,
            "clarity": 0.15,
            "completeness": 0.2,
            "communication": 0.1,
            "confidence": 0.05,
        },
        "ideal_points": sample_ideal_points,
        "language": "en",
    }

    response = interview_scoring_service.score_answer(request)

    assert response["success"] is True
    assert isinstance(response["overall_score"], int)
    assert 0 <= response["overall_score"] <= 100
    assert isinstance(response["score_band"], str)
    assert isinstance(response["dimension_scores"], dict)
    assert isinstance(response["summary"], str)
    assert isinstance(response["improvement_recommendations"], list)


def test_score_answer_rejects_empty_question(
    interview_scoring_service: InterviewScoringService,
) -> None:
    with pytest.raises(ValueError):
        interview_scoring_service.score_answer(
            {
                "question": "   ",
                "answer": "A valid answer",
            }
        )


def test_score_answer_rejects_empty_answer(
    interview_scoring_service: InterviewScoringService,
) -> None:
    with pytest.raises(ValueError):
        interview_scoring_service.score_answer(
            {
                "question": "A valid question",
                "answer": "   ",
            }
        )


def test_score_dimensions_returns_all_expected_dimensions(
    interview_scoring_service: InterviewScoringService,
    sample_good_answer: str,
    sample_ideal_points: list[str],
) -> None:
    context = interview_scoring_service._build_context(  # noqa: SLF001
        question="Explain your backend API design approach.",
        answer=sample_good_answer,
        target_role="Backend Engineer",
        rubric={},
        ideal_points=sample_ideal_points,
        interview_type="technical",
        language="en",
    )

    scores = interview_scoring_service._score_dimensions(context)  # noqa: SLF001

    assert set(scores.keys()) == {
        "relevance",
        "correctness",
        "clarity",
        "completeness",
        "communication",
        "confidence",
    }
    assert all(0 <= value <= 100 for value in scores.values())


def test_compute_overall_score_returns_bounded_value(
    interview_scoring_service: InterviewScoringService,
) -> None:
    overall = interview_scoring_service._compute_overall_score(  # noqa: SLF001
        dimension_scores={
            "relevance": 80,
            "correctness": 75,
            "clarity": 70,
            "completeness": 78,
            "communication": 72,
            "confidence": 68,
        },
        rubric={
            "relevance": 0.2,
            "correctness": 0.3,
            "clarity": 0.15,
            "completeness": 0.2,
            "communication": 0.1,
            "confidence": 0.05,
        },
    )

    assert isinstance(overall, int)
    assert 0 <= overall <= 100


def test_build_recommendations_returns_actionable_items(
    interview_scoring_service: InterviewScoringService,
    sample_good_answer: str,
) -> None:
    context = interview_scoring_service._build_context(  # noqa: SLF001
        question="Explain your backend API design approach.",
        answer=sample_good_answer,
        target_role="Backend Engineer",
        rubric={},
        ideal_points=["Java", "Spring Boot", "MySQL", "trade-offs"],
        interview_type="technical",
        language="en",
    )

    recommendations = interview_scoring_service._build_recommendations(  # noqa: SLF001
        {
            "relevance": 70,
            "correctness": 65,
            "clarity": 60,
            "completeness": 55,
            "communication": 75,
            "confidence": 68,
        },
        context,
    )

    assert isinstance(recommendations, list)
    assert len(recommendations) >= 1


def test_try_llm_scoring_returns_none_when_no_client(
    interview_scoring_service: InterviewScoringService,
    sample_good_answer: str,
    sample_ideal_points: list[str],
) -> None:
    interview_scoring_service.llm_client = None
    context = interview_scoring_service._build_context(  # noqa: SLF001
        question="Explain your backend API design approach.",
        answer=sample_good_answer,
        target_role="Backend Engineer",
        rubric={},
        ideal_points=sample_ideal_points,
        interview_type="technical",
        language="en",
    )

    result = interview_scoring_service._try_llm_scoring(context=context)  # noqa: SLF001
    assert result is None


# ---------------------------------------------------------------------
# SpeechTurnService tests
# ---------------------------------------------------------------------
def test_process_turn_returns_valid_response(
    speech_turn_service: SpeechTurnService,
) -> None:
    request = {
        "transcript": "Um I designed the backend using Java and Spring Boot, and I used MySQL for persistence.",
        "current_question": "Can you explain how you designed the backend architecture?",
        "previous_turns": [],
        "target_role": "Backend Engineer",
        "language": "en",
    }

    response = speech_turn_service.process_turn(request)

    assert response["success"] is True
    assert isinstance(response["cleaned_transcript"], str)
    assert isinstance(response["detected_intent"], str)
    assert response["completeness"] in {"low", "partial", "high"}
    assert isinstance(response["observations"], list)
    assert isinstance(response["suggested_follow_up"], str)
    assert isinstance(response["should_move_to_next_question"], bool)


def test_process_turn_rejects_empty_transcript(
    speech_turn_service: SpeechTurnService,
) -> None:
    with pytest.raises(ValueError):
        speech_turn_service.process_turn(
            {
                "transcript": "   ",
                "current_question": "Explain your design.",
            }
        )


def test_process_turn_rejects_empty_question(
    speech_turn_service: SpeechTurnService,
) -> None:
    with pytest.raises(ValueError):
        speech_turn_service.process_turn(
            {
                "transcript": "I used Java and Spring Boot.",
                "current_question": "   ",
            }
        )


def test_clean_transcript_removes_fillers(
    speech_turn_service: SpeechTurnService,
) -> None:
    cleaned = speech_turn_service._clean_transcript(  # noqa: SLF001
        "Um uh I designed the backend, like, using Java and Spring Boot."
    )

    lowered = cleaned.lower()
    assert "um" not in lowered
    assert "uh" not in lowered
    assert "java" in lowered
    assert "spring boot" in lowered


def test_detect_intent_identifies_technical_explanation(
    speech_turn_service: SpeechTurnService,
) -> None:
    context = speech_turn_service._build_context(  # noqa: SLF001
        transcript="I used Java, Spring Boot, and MySQL to build REST APIs.",
        current_question="Explain your backend experience.",
        previous_turns=[],
        target_role="Backend Engineer",
        language="en",
        interview_type="technical",
    )

    intent = speech_turn_service._detect_intent(context)  # noqa: SLF001
    assert intent in {
        "technical_explanation",
        "project_based_answer",
        "general_response",
    }


def test_estimate_completeness_returns_valid_value(
    speech_turn_service: SpeechTurnService,
) -> None:
    context = speech_turn_service._build_context(  # noqa: SLF001
        transcript=(
            "I designed the backend using Java and Spring Boot. "
            "I used MySQL for persistence and JWT for authentication. "
            "I also debugged integration issues using logs and testing."
        ),
        current_question="Explain how you designed the backend architecture.",
        previous_turns=[],
        target_role="Backend Engineer",
        language="en",
        interview_type="technical",
    )

    completeness = speech_turn_service._estimate_completeness(context)  # noqa: SLF001
    assert completeness in {"low", "partial", "high"}


def test_build_observations_returns_non_empty_list(
    speech_turn_service: SpeechTurnService,
) -> None:
    context = speech_turn_service._build_context(  # noqa: SLF001
        transcript="I used Java and Spring Boot, and the answer was structured in steps because I wanted clear API separation.",
        current_question="Explain your backend approach.",
        previous_turns=[],
        target_role="Backend Engineer",
        language="en",
        interview_type="technical",
    )

    observations = speech_turn_service._build_observations(context)  # noqa: SLF001
    assert isinstance(observations, list)
    assert len(observations) >= 1


def test_build_follow_up_returns_string(
    speech_turn_service: SpeechTurnService,
) -> None:
    context = speech_turn_service._build_context(  # noqa: SLF001
        transcript="I used Java and Spring Boot for the backend.",
        current_question="Explain your backend approach.",
        previous_turns=[],
        target_role="Backend Engineer",
        language="en",
        interview_type="technical",
    )

    follow_up = speech_turn_service._build_follow_up(context, "partial")  # noqa: SLF001
    assert isinstance(follow_up, str)
    assert follow_up.strip() != ""


def test_try_llm_turn_processing_returns_none_when_no_client(
    speech_turn_service: SpeechTurnService,
) -> None:
    speech_turn_service.llm_client = None
    context = speech_turn_service._build_context(  # noqa: SLF001
        transcript="I used Java and Spring Boot for the backend.",
        current_question="Explain your backend approach.",
        previous_turns=[],
        target_role="Backend Engineer",
        language="en",
        interview_type="technical",
    )

    result = speech_turn_service._try_llm_turn_processing(context=context)  # noqa: SLF001
    assert result is None


# ---------------------------------------------------------------------
# Cross-service behavioral/system-design sanity checks
# ---------------------------------------------------------------------
def test_behavioral_answer_scores_reasonably(
    interview_scoring_service: InterviewScoringService,
    sample_behavioral_answer: str,
) -> None:
    response = interview_scoring_service.score_answer(
        {
            "question": "Tell me about a time you handled a team deadline issue.",
            "answer": sample_behavioral_answer,
            "target_role": "Software Engineer",
            "ideal_points": ["team", "ownership", "result", "learned"],
            "language": "en",
            "interview_type": "behavioral",
        }
    )

    assert response["success"] is True
    assert response["overall_score"] >= 0
    assert response["score_band"]


def test_behavioral_feedback_mentions_behavioral_structure(
    interview_feedback_service: InterviewFeedbackService,
    sample_behavioral_answer: str,
) -> None:
    response = interview_feedback_service.generate_feedback(
        {
            "question": "Tell me about a time you handled a team deadline issue.",
            "answer": sample_behavioral_answer,
            "target_role": "Software Engineer",
            "ideal_points": ["situation", "action", "result", "learning"],
            "language": "en",
            "interview_type": "behavioral",
        }
    )

    assert response["success"] is True
    assert isinstance(response["overall_feedback"], str)
    assert isinstance(response["suggestions"], list)