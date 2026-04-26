# ai-engine/app/core/constants.py

from __future__ import annotations

from typing import Dict, Final, List, Set, Tuple


# ---------------------------------------------------------------------
# App / Service Metadata
# ---------------------------------------------------------------------
APP_NAME: Final[str] = "AI Engine"
APP_DESCRIPTION: Final[str] = (
    "AI Engine for the Interview System / Resume Management System"
)
APP_DEFAULT_VERSION: Final[str] = "1.0.0"

DEFAULT_ENCODING: Final[str] = "utf-8"
DEFAULT_LANGUAGE: Final[str] = "en"
FALLBACK_TEXT_VALUE: Final[str] = "N/A"


# ---------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------
ENV_DEVELOPMENT: Final[str] = "development"
ENV_TEST: Final[str] = "test"
ENV_STAGING: Final[str] = "staging"
ENV_PRODUCTION: Final[str] = "production"

SUPPORTED_ENVIRONMENTS: Final[Tuple[str, ...]] = (
    ENV_DEVELOPMENT,
    ENV_TEST,
    ENV_STAGING,
    ENV_PRODUCTION,
)


# ---------------------------------------------------------------------
# API / Routing
# ---------------------------------------------------------------------
API_PREFIX: Final[str] = "/api"

ATS_ROUTE_PREFIX: Final[str] = "/ats"
RESUME_ROUTE_PREFIX: Final[str] = "/resume"
INTERVIEW_ROUTE_PREFIX: Final[str] = "/interview"
GITHUB_ROUTE_PREFIX: Final[str] = "/github"
HEALTH_ROUTE_PREFIX: Final[str] = "/health"

DOCS_ROUTE: Final[str] = "/docs"
REDOC_ROUTE: Final[str] = "/redoc"
OPENAPI_ROUTE: Final[str] = "/openapi.json"
ROOT_ROUTE: Final[str] = "/"
PING_ROUTE: Final[str] = "/ping"


# ---------------------------------------------------------------------
# Generic Response / Status Constants
# ---------------------------------------------------------------------
STATUS_UP: Final[str] = "UP"
STATUS_DOWN: Final[str] = "DOWN"
STATUS_READY: Final[str] = "READY"
STATUS_NOT_READY: Final[str] = "NOT_READY"
STATUS_ALIVE: Final[str] = "ALIVE"
STATUS_UNHEALTHY: Final[str] = "UNHEALTHY"
STATUS_SUCCESS: Final[str] = "SUCCESS"
STATUS_ERROR: Final[str] = "ERROR"

MESSAGE_AI_ENGINE_HEALTHY: Final[str] = "AI Engine is healthy."
MESSAGE_AI_ENGINE_READY: Final[str] = "AI Engine is ready."
MESSAGE_AI_ENGINE_RUNNING: Final[str] = "AI Engine is running."
MESSAGE_INTERNAL_ERROR: Final[str] = "Internal AI engine error."
MESSAGE_INVALID_REQUEST: Final[str] = "Invalid request data."


# ---------------------------------------------------------------------
# HTTP / Timeouts / Limits
# ---------------------------------------------------------------------
DEFAULT_HTTP_TIMEOUT_SECONDS: Final[int] = 30
DEFAULT_LLM_TIMEOUT_SECONDS: Final[int] = 120
DEFAULT_GITHUB_TIMEOUT_SECONDS: Final[int] = 30
DEFAULT_SPEECH_TIMEOUT_SECONDS: Final[int] = 60
DEFAULT_EMBEDDING_TIMEOUT_SECONDS: Final[int] = 60

MAX_RESUME_TEXT_CHARS: Final[int] = 50_000
MAX_JOB_DESCRIPTION_CHARS: Final[int] = 50_000
MAX_README_CHARS: Final[int] = 40_000
MAX_INTERVIEW_HISTORY_ITEMS: Final[int] = 20
MAX_SUGGESTIONS: Final[int] = 10
MAX_KEYWORDS: Final[int] = 40
MAX_FOLLOW_UPS: Final[int] = 5


# ---------------------------------------------------------------------
# LLM / AI Providers
# ---------------------------------------------------------------------
LLM_PROVIDER_OPENAI: Final[str] = "openai"
LLM_PROVIDER_GEMINI: Final[str] = "gemini"
LLM_PROVIDER_ANTHROPIC: Final[str] = "anthropic"
LLM_PROVIDER_OPENROUTER: Final[str] = "openrouter"
LLM_PROVIDER_MOCK: Final[str] = "mock"

SUPPORTED_LLM_PROVIDERS: Final[Tuple[str, ...]] = (
    LLM_PROVIDER_OPENAI,
    LLM_PROVIDER_GEMINI,
    LLM_PROVIDER_ANTHROPIC,
    LLM_PROVIDER_OPENROUTER,
    LLM_PROVIDER_MOCK,
)

DEFAULT_LLM_PROVIDER: Final[str] = LLM_PROVIDER_OPENAI
DEFAULT_LLM_MODEL: Final[str] = "gpt-4.1-mini"
DEFAULT_LLM_TEMPERATURE: Final[float] = 0.2
DEFAULT_LLM_MAX_TOKENS: Final[int] = 2000


# ---------------------------------------------------------------------
# ATS Constants
# ---------------------------------------------------------------------
ATS_SCORE_MIN: Final[int] = 0
ATS_SCORE_MAX: Final[int] = 100

ATS_SCORE_BAND_WEAK: Final[str] = "WEAK"
ATS_SCORE_BAND_FAIR: Final[str] = "FAIR"
ATS_SCORE_BAND_GOOD: Final[str] = "GOOD"
ATS_SCORE_BAND_STRONG: Final[str] = "STRONG"
ATS_SCORE_BAND_EXCELLENT: Final[str] = "EXCELLENT"

ATS_SCORE_BANDS: Final[Dict[str, Tuple[int, int]]] = {
    ATS_SCORE_BAND_WEAK: (0, 39),
    ATS_SCORE_BAND_FAIR: (40, 59),
    ATS_SCORE_BAND_GOOD: (60, 74),
    ATS_SCORE_BAND_STRONG: (75, 89),
    ATS_SCORE_BAND_EXCELLENT: (90, 100),
}

ATS_SECTION_SKILLS: Final[str] = "skills"
ATS_SECTION_EXPERIENCE: Final[str] = "experience"
ATS_SECTION_PROJECTS: Final[str] = "projects"
ATS_SECTION_EDUCATION: Final[str] = "education"
ATS_SECTION_SUMMARY: Final[str] = "summary"
ATS_SECTION_FORMATTING: Final[str] = "formatting"

ATS_DEFAULT_SECTION_WEIGHTS: Final[Dict[str, float]] = {
    ATS_SECTION_SKILLS: 0.25,
    ATS_SECTION_EXPERIENCE: 0.30,
    ATS_SECTION_PROJECTS: 0.20,
    ATS_SECTION_EDUCATION: 0.10,
    ATS_SECTION_SUMMARY: 0.10,
    ATS_SECTION_FORMATTING: 0.05,
}


# ---------------------------------------------------------------------
# Resume Constants
# ---------------------------------------------------------------------
RESUME_SECTION_CONTACT: Final[str] = "contact"
RESUME_SECTION_SUMMARY: Final[str] = "summary"
RESUME_SECTION_SKILLS: Final[str] = "skills"
RESUME_SECTION_EXPERIENCE: Final[str] = "experience"
RESUME_SECTION_PROJECTS: Final[str] = "projects"
RESUME_SECTION_EDUCATION: Final[str] = "education"
RESUME_SECTION_CERTIFICATIONS: Final[str] = "certifications"
RESUME_SECTION_ACHIEVEMENTS: Final[str] = "achievements"
RESUME_SECTION_OTHER: Final[str] = "other"

STANDARD_RESUME_SECTIONS: Final[Tuple[str, ...]] = (
    RESUME_SECTION_CONTACT,
    RESUME_SECTION_SUMMARY,
    RESUME_SECTION_SKILLS,
    RESUME_SECTION_EXPERIENCE,
    RESUME_SECTION_PROJECTS,
    RESUME_SECTION_EDUCATION,
    RESUME_SECTION_CERTIFICATIONS,
    RESUME_SECTION_ACHIEVEMENTS,
    RESUME_SECTION_OTHER,
)

RESUME_VERSION_BASE: Final[str] = "BASE"
RESUME_VERSION_TAILORED: Final[str] = "TAILORED"
RESUME_VERSION_DUPLICATE: Final[str] = "DUPLICATE"
RESUME_VERSION_JOB_TARGETED: Final[str] = "JOB_TARGETED"
RESUME_VERSION_CUSTOM: Final[str] = "CUSTOM"

SUPPORTED_RESUME_VERSION_TYPES: Final[Tuple[str, ...]] = (
    RESUME_VERSION_BASE,
    RESUME_VERSION_TAILORED,
    RESUME_VERSION_DUPLICATE,
    RESUME_VERSION_JOB_TARGETED,
    RESUME_VERSION_CUSTOM,
)

RESUME_BULLET_STARTERS: Final[Tuple[str, ...]] = (
    "Built",
    "Developed",
    "Designed",
    "Implemented",
    "Led",
    "Optimized",
    "Improved",
    "Created",
    "Engineered",
    "Automated",
    "Analyzed",
    "Delivered",
)

COMMON_RESUME_WEAK_WORDS: Final[Tuple[str, ...]] = (
    "worked on",
    "responsible for",
    "helped",
    "involved in",
    "participated in",
    "used",
    "did",
    "handled",
    "assisted",
)

RESUME_CONTACT_LABELS: Final[Tuple[str, ...]] = (
    "email",
    "phone",
    "linkedin",
    "github",
    "portfolio",
    "website",
)


# ---------------------------------------------------------------------
# Tool Extraction / Resume Tailoring
# ---------------------------------------------------------------------
TOOL_CATEGORY_LANGUAGES: Final[str] = "languages"
TOOL_CATEGORY_FRAMEWORKS: Final[str] = "frameworks"
TOOL_CATEGORY_LIBRARIES: Final[str] = "libraries"
TOOL_CATEGORY_DATABASES: Final[str] = "databases"
TOOL_CATEGORY_CLOUD: Final[str] = "cloud"
TOOL_CATEGORY_DEVOPS: Final[str] = "devops"
TOOL_CATEGORY_PLATFORMS: Final[str] = "platforms"
TOOL_CATEGORY_TOOLS: Final[str] = "tools"
TOOL_CATEGORY_CONCEPTS: Final[str] = "concepts"

STANDARD_TOOL_CATEGORIES: Final[Tuple[str, ...]] = (
    TOOL_CATEGORY_LANGUAGES,
    TOOL_CATEGORY_FRAMEWORKS,
    TOOL_CATEGORY_LIBRARIES,
    TOOL_CATEGORY_DATABASES,
    TOOL_CATEGORY_CLOUD,
    TOOL_CATEGORY_DEVOPS,
    TOOL_CATEGORY_PLATFORMS,
    TOOL_CATEGORY_TOOLS,
    TOOL_CATEGORY_CONCEPTS,
)

TOOL_CONFIRM_YES: Final[str] = "yes"
TOOL_CONFIRM_NO: Final[str] = "no"
TOOL_CONFIRM_PARTIAL: Final[str] = "partial"
TOOL_CONFIRM_UNKNOWN: Final[str] = "unknown"

SUPPORTED_TOOL_CONFIRM_VALUES: Final[Tuple[str, ...]] = (
    TOOL_CONFIRM_YES,
    TOOL_CONFIRM_NO,
    TOOL_CONFIRM_PARTIAL,
    TOOL_CONFIRM_UNKNOWN,
)


# ---------------------------------------------------------------------
# Interview Constants
# ---------------------------------------------------------------------
INTERVIEW_TYPE_TECHNICAL: Final[str] = "technical"
INTERVIEW_TYPE_HR: Final[str] = "hr"
INTERVIEW_TYPE_BEHAVIORAL: Final[str] = "behavioral"
INTERVIEW_TYPE_SYSTEM_DESIGN: Final[str] = "system_design"
INTERVIEW_TYPE_MIXED: Final[str] = "mixed"

SUPPORTED_INTERVIEW_TYPES: Final[Tuple[str, ...]] = (
    INTERVIEW_TYPE_TECHNICAL,
    INTERVIEW_TYPE_HR,
    INTERVIEW_TYPE_BEHAVIORAL,
    INTERVIEW_TYPE_SYSTEM_DESIGN,
    INTERVIEW_TYPE_MIXED,
)

INTERVIEW_DIFFICULTY_EASY: Final[str] = "easy"
INTERVIEW_DIFFICULTY_MEDIUM: Final[str] = "medium"
INTERVIEW_DIFFICULTY_HARD: Final[str] = "hard"

SUPPORTED_INTERVIEW_DIFFICULTIES: Final[Tuple[str, ...]] = (
    INTERVIEW_DIFFICULTY_EASY,
    INTERVIEW_DIFFICULTY_MEDIUM,
    INTERVIEW_DIFFICULTY_HARD,
)

INTERVIEW_QUESTION_CATEGORY_CONCEPTUAL: Final[str] = "conceptual"
INTERVIEW_QUESTION_CATEGORY_PROJECT: Final[str] = "project"
INTERVIEW_QUESTION_CATEGORY_BEHAVIORAL: Final[str] = "behavioral"
INTERVIEW_QUESTION_CATEGORY_DEBUGGING: Final[str] = "debugging"
INTERVIEW_QUESTION_CATEGORY_SCENARIO: Final[str] = "scenario"
INTERVIEW_QUESTION_CATEGORY_SYSTEM_DESIGN: Final[str] = "system_design"

SUPPORTED_INTERVIEW_QUESTION_CATEGORIES: Final[Tuple[str, ...]] = (
    INTERVIEW_QUESTION_CATEGORY_CONCEPTUAL,
    INTERVIEW_QUESTION_CATEGORY_PROJECT,
    INTERVIEW_QUESTION_CATEGORY_BEHAVIORAL,
    INTERVIEW_QUESTION_CATEGORY_DEBUGGING,
    INTERVIEW_QUESTION_CATEGORY_SCENARIO,
    INTERVIEW_QUESTION_CATEGORY_SYSTEM_DESIGN,
)

INTERVIEW_COMPLETENESS_LOW: Final[str] = "low"
INTERVIEW_COMPLETENESS_PARTIAL: Final[str] = "partial"
INTERVIEW_COMPLETENESS_HIGH: Final[str] = "high"

INTERVIEW_SCORE_BAND_POOR: Final[str] = "POOR"
INTERVIEW_SCORE_BAND_AVERAGE: Final[str] = "AVERAGE"
INTERVIEW_SCORE_BAND_GOOD: Final[str] = "GOOD"
INTERVIEW_SCORE_BAND_STRONG: Final[str] = "STRONG"
INTERVIEW_SCORE_BAND_EXCELLENT: Final[str] = "EXCELLENT"

INTERVIEW_SCORE_BANDS: Final[Dict[str, Tuple[int, int]]] = {
    INTERVIEW_SCORE_BAND_POOR: (0, 39),
    INTERVIEW_SCORE_BAND_AVERAGE: (40, 59),
    INTERVIEW_SCORE_BAND_GOOD: (60, 74),
    INTERVIEW_SCORE_BAND_STRONG: (75, 89),
    INTERVIEW_SCORE_BAND_EXCELLENT: (90, 100),
}

INTERVIEW_SCORING_DIMENSIONS: Final[Tuple[str, ...]] = (
    "relevance",
    "correctness",
    "clarity",
    "completeness",
    "communication",
    "confidence",
)

INTERVIEW_DEFAULT_DIMENSION_WEIGHTS: Final[Dict[str, float]] = {
    "relevance": 0.20,
    "correctness": 0.30,
    "clarity": 0.15,
    "completeness": 0.20,
    "communication": 0.10,
    "confidence": 0.05,
}


# ---------------------------------------------------------------------
# GitHub Analysis Constants
# ---------------------------------------------------------------------
GITHUB_VISIBILITY_PUBLIC: Final[str] = "public"
GITHUB_VISIBILITY_PRIVATE: Final[str] = "private"
GITHUB_VISIBILITY_UNKNOWN: Final[str] = "unknown"

GITHUB_DOC_QUALITY_WEAK: Final[str] = "weak"
GITHUB_DOC_QUALITY_FAIR: Final[str] = "fair"
GITHUB_DOC_QUALITY_GOOD: Final[str] = "good"
GITHUB_DOC_QUALITY_STRONG: Final[str] = "strong"

GITHUB_ENGINEERING_SIGNAL_ARCHITECTURE: Final[str] = "architecture"
GITHUB_ENGINEERING_SIGNAL_TESTING: Final[str] = "testing"
GITHUB_ENGINEERING_SIGNAL_DOCUMENTATION: Final[str] = "documentation"
GITHUB_ENGINEERING_SIGNAL_DEPLOYMENT: Final[str] = "deployment"
GITHUB_ENGINEERING_SIGNAL_SECURITY: Final[str] = "security"
GITHUB_ENGINEERING_SIGNAL_MAINTAINABILITY: Final[str] = "maintainability"

STANDARD_GITHUB_ENGINEERING_SIGNALS: Final[Tuple[str, ...]] = (
    GITHUB_ENGINEERING_SIGNAL_ARCHITECTURE,
    GITHUB_ENGINEERING_SIGNAL_TESTING,
    GITHUB_ENGINEERING_SIGNAL_DOCUMENTATION,
    GITHUB_ENGINEERING_SIGNAL_DEPLOYMENT,
    GITHUB_ENGINEERING_SIGNAL_SECURITY,
    GITHUB_ENGINEERING_SIGNAL_MAINTAINABILITY,
)

README_EXPECTED_SECTIONS: Final[Tuple[str, ...]] = (
    "overview",
    "features",
    "tech stack",
    "installation",
    "usage",
    "architecture",
    "screenshots",
    "deployment",
    "contributing",
    "license",
)


# ---------------------------------------------------------------------
# Multilingual / Language Constants
# ---------------------------------------------------------------------
LANGUAGE_ENGLISH: Final[str] = "en"
LANGUAGE_HINDI: Final[str] = "hi"
LANGUAGE_SPANISH: Final[str] = "es"
LANGUAGE_FRENCH: Final[str] = "fr"
LANGUAGE_GERMAN: Final[str] = "de"
LANGUAGE_JAPANESE: Final[str] = "ja"
LANGUAGE_CHINESE: Final[str] = "zh"
LANGUAGE_PORTUGUESE: Final[str] = "pt"

SUPPORTED_LANGUAGE_CODES: Final[Tuple[str, ...]] = (
    LANGUAGE_ENGLISH,
    LANGUAGE_HINDI,
    LANGUAGE_SPANISH,
    LANGUAGE_FRENCH,
    LANGUAGE_GERMAN,
    LANGUAGE_JAPANESE,
    LANGUAGE_CHINESE,
    LANGUAGE_PORTUGUESE,
)


# ---------------------------------------------------------------------
# Text Cleanup / Parsing Helpers
# ---------------------------------------------------------------------
COMMON_SECTION_ALIASES: Final[Dict[str, str]] = {
    "professional summary": RESUME_SECTION_SUMMARY,
    "summary": RESUME_SECTION_SUMMARY,
    "profile": RESUME_SECTION_SUMMARY,
    "technical skills": RESUME_SECTION_SKILLS,
    "skills": RESUME_SECTION_SKILLS,
    "work experience": RESUME_SECTION_EXPERIENCE,
    "experience": RESUME_SECTION_EXPERIENCE,
    "professional experience": RESUME_SECTION_EXPERIENCE,
    "projects": RESUME_SECTION_PROJECTS,
    "academic projects": RESUME_SECTION_PROJECTS,
    "education": RESUME_SECTION_EDUCATION,
    "certifications": RESUME_SECTION_CERTIFICATIONS,
    "achievements": RESUME_SECTION_ACHIEVEMENTS,
    "awards": RESUME_SECTION_ACHIEVEMENTS,
}

STOPWORDS_MINI: Final[Set[str]] = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "to",
    "of",
    "for",
    "in",
    "on",
    "with",
    "by",
    "at",
    "from",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "this",
    "that",
    "these",
    "those",
}

COMMON_FILLER_WORDS: Final[Tuple[str, ...]] = (
    "um",
    "uh",
    "like",
    "you know",
    "basically",
    "actually",
    "kind of",
    "sort of",
    "i mean",
)


# ---------------------------------------------------------------------
# Regex / Pattern Helpers
# ---------------------------------------------------------------------
EMAIL_REGEX: Final[str] = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
PHONE_REGEX: Final[str] = r"(?:(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,5}\)?[\s-]?)?\d{3,5}[\s-]?\d{4,})"
URL_REGEX: Final[str] = r"(https?://[^\s]+)"
LINKEDIN_REGEX: Final[str] = r"(https?://)?(www\.)?linkedin\.com/[^\s]+"
GITHUB_REGEX: Final[str] = r"(https?://)?(www\.)?github\.com/[^\s]+"

BULLET_PREFIXES: Final[Tuple[str, ...]] = (
    "-",
    "*",
    "•",
    "‣",
    "▪",
    "◦",
)


# ---------------------------------------------------------------------
# Known Technology Dictionaries
# These are not exhaustive. They are intended as normalization helpers.
# ---------------------------------------------------------------------
KNOWN_LANGUAGES: Final[Tuple[str, ...]] = (
    "python",
    "java",
    "javascript",
    "typescript",
    "c",
    "c++",
    "c#",
    "go",
    "rust",
    "kotlin",
    "swift",
    "php",
    "ruby",
    "scala",
    "r",
    "sql",
    "html",
    "css",
    "bash",
)

KNOWN_FRAMEWORKS: Final[Tuple[str, ...]] = (
    "spring",
    "spring boot",
    "react",
    "next.js",
    "nextjs",
    "angular",
    "vue",
    "django",
    "flask",
    "fastapi",
    "express",
    "node.js",
    "nodejs",
    "nestjs",
    "tensorflow",
    "pytorch",
)

KNOWN_DATABASES: Final[Tuple[str, ...]] = (
    "mysql",
    "postgresql",
    "postgres",
    "mongodb",
    "redis",
    "sqlite",
    "oracle",
    "mariadb",
    "dynamodb",
    "elasticsearch",
)

KNOWN_CLOUD_TOOLS: Final[Tuple[str, ...]] = (
    "aws",
    "azure",
    "gcp",
    "docker",
    "kubernetes",
    "terraform",
    "jenkins",
    "github actions",
    "gitlab ci",
)

KNOWN_DEV_TOOLS: Final[Tuple[str, ...]] = (
    "git",
    "github",
    "jira",
    "postman",
    "linux",
    "maven",
    "gradle",
    "npm",
    "yarn",
    "pnpm",
    "webpack",
    "vite",
)


# ---------------------------------------------------------------------
# Resume / JD Skill Normalization Maps
# ---------------------------------------------------------------------
SKILL_NORMALIZATION_MAP: Final[Dict[str, str]] = {
    "js": "javascript",
    "ts": "typescript",
    "nodejs": "node.js",
    "nextjs": "next.js",
    "postgres": "postgresql",
    "k8s": "kubernetes",
    "py": "python",
    "tf": "tensorflow",
    "gcp": "google cloud platform",
    "aws ec2": "aws",
    "aws s3": "aws",
    "springboot": "spring boot",
    "rest api": "rest",
    "restful api": "rest",
}


# ---------------------------------------------------------------------
# Default Scoring / Heuristic Weights
# ---------------------------------------------------------------------
DEFAULT_KEYWORD_MATCH_WEIGHT: Final[float] = 0.35
DEFAULT_ROLE_ALIGNMENT_WEIGHT: Final[float] = 0.25
DEFAULT_PROJECT_ALIGNMENT_WEIGHT: Final[float] = 0.20
DEFAULT_WRITING_QUALITY_WEIGHT: Final[float] = 0.10
DEFAULT_FORMATTING_WEIGHT: Final[float] = 0.10

HEURISTIC_SCORE_WEIGHTS: Final[Dict[str, float]] = {
    "keyword_match": DEFAULT_KEYWORD_MATCH_WEIGHT,
    "role_alignment": DEFAULT_ROLE_ALIGNMENT_WEIGHT,
    "project_alignment": DEFAULT_PROJECT_ALIGNMENT_WEIGHT,
    "writing_quality": DEFAULT_WRITING_QUALITY_WEIGHT,
    "formatting": DEFAULT_FORMATTING_WEIGHT,
}


# ---------------------------------------------------------------------
# Mock / Test Defaults
# ---------------------------------------------------------------------
MOCK_HEALTH_MESSAGE: Final[str] = "AI Engine is healthy."
MOCK_ATS_SUMMARY: Final[str] = "The resume shows moderate ATS readiness."
MOCK_INTERVIEW_SUMMARY: Final[str] = "The answer is relevant but can be improved."
MOCK_GITHUB_SUMMARY: Final[str] = "The repository demonstrates useful technical depth."


# ---------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------
def clamp_score(value: float | int, minimum: int = 0, maximum: int = 100) -> int:
    """
    Clamp a numeric score into a valid integer range.
    """
    numeric = int(round(float(value)))
    return max(minimum, min(maximum, numeric))


def resolve_ats_score_band(score: float | int) -> str:
    """
    Convert an ATS score into its score band.
    """
    value = clamp_score(score, ATS_SCORE_MIN, ATS_SCORE_MAX)

    for band, (low, high) in ATS_SCORE_BANDS.items():
        if low <= value <= high:
            return band
    return ATS_SCORE_BAND_WEAK


def resolve_interview_score_band(score: float | int) -> str:
    """
    Convert an interview score into its score band.
    """
    value = clamp_score(score, 0, 100)

    for band, (low, high) in INTERVIEW_SCORE_BANDS.items():
        if low <= value <= high:
            return band
    return INTERVIEW_SCORE_BAND_POOR


def normalize_skill_name(skill: str) -> str:
    """
    Normalize a skill/technology name into a lower-cased canonical form
    when a known alias exists.
    """
    cleaned = (skill or "").strip().lower()
    if not cleaned:
        return ""
    return SKILL_NORMALIZATION_MAP.get(cleaned, cleaned)


def is_supported_language_code(language_code: str | None) -> bool:
    """
    Check whether a language code is supported by the AI engine.
    """
    if not language_code:
        return False
    return language_code.strip().lower() in SUPPORTED_LANGUAGE_CODES


def deduplicate_preserve_order(values: List[str]) -> List[str]:
    """
    Deduplicate a list of strings while preserving order and removing blanks.
    """
    seen: Set[str] = set()
    result: List[str] = []

    for value in values:
        cleaned = value.strip()
        lowered = cleaned.lower()
        if not cleaned or lowered in seen:
            continue
        seen.add(lowered)
        result.append(cleaned)

    return result