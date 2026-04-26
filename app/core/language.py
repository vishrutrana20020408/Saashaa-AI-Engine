# ai-engine/app/core/language.py

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Final, List, Optional, Tuple

from app.core.constants import (
    DEFAULT_LANGUAGE,
    LANGUAGE_CHINESE,
    LANGUAGE_ENGLISH,
    LANGUAGE_FRENCH,
    LANGUAGE_GERMAN,
    LANGUAGE_HINDI,
    LANGUAGE_JAPANESE,
    LANGUAGE_PORTUGUESE,
    LANGUAGE_SPANISH,
    SUPPORTED_LANGUAGE_CODES,
)


# ---------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class LanguageInfo:
    """
    Metadata about a supported language.
    """

    code: str
    name: str
    native_name: str
    rtl: bool = False


@dataclass(frozen=True)
class LanguageDetectionResult:
    """
    Result of a lightweight language detection pass.
    """

    language_code: str
    confidence: float
    reason: str


# ---------------------------------------------------------------------
# Supported Language Registry
# ---------------------------------------------------------------------
LANGUAGE_REGISTRY: Final[Dict[str, LanguageInfo]] = {
    LANGUAGE_ENGLISH: LanguageInfo(
        code=LANGUAGE_ENGLISH,
        name="English",
        native_name="English",
    ),
    LANGUAGE_HINDI: LanguageInfo(
        code=LANGUAGE_HINDI,
        name="Hindi",
        native_name="हिन्दी",
    ),
    LANGUAGE_SPANISH: LanguageInfo(
        code=LANGUAGE_SPANISH,
        name="Spanish",
        native_name="Español",
    ),
    LANGUAGE_FRENCH: LanguageInfo(
        code=LANGUAGE_FRENCH,
        name="French",
        native_name="Français",
    ),
    LANGUAGE_GERMAN: LanguageInfo(
        code=LANGUAGE_GERMAN,
        name="German",
        native_name="Deutsch",
    ),
    LANGUAGE_JAPANESE: LanguageInfo(
        code=LANGUAGE_JAPANESE,
        name="Japanese",
        native_name="日本語",
    ),
    LANGUAGE_CHINESE: LanguageInfo(
        code=LANGUAGE_CHINESE,
        name="Chinese",
        native_name="中文",
    ),
    LANGUAGE_PORTUGUESE: LanguageInfo(
        code=LANGUAGE_PORTUGUESE,
        name="Portuguese",
        native_name="Português",
    ),
}


# ---------------------------------------------------------------------
# Common Script / Character Patterns
# ---------------------------------------------------------------------
DEVANAGARI_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\u0900-\u097F]")
HIRAGANA_KATAKANA_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\u3040-\u30FF]")
CJK_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\u4E00-\u9FFF]")
LATIN_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-zÀ-ÿ]")

TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-zÀ-ÿ']+")


# ---------------------------------------------------------------------
# Lightweight Stopword Dictionaries
# These are intentionally small and heuristic-friendly.
# ---------------------------------------------------------------------
STOPWORDS: Final[Dict[str, Tuple[str, ...]]] = {
    LANGUAGE_ENGLISH: (
        "the", "and", "for", "with", "you", "your", "this", "that", "have",
        "from", "will", "can", "are", "is", "to", "of", "in", "on", "as",
    ),
    LANGUAGE_HINDI: (
        "और", "के", "का", "की", "है", "में", "से", "को", "पर", "यह",
        "एक", "लिए", "था", "थे", "हैं", "जो", "तक", "अपने",
    ),
    LANGUAGE_SPANISH: (
        "el", "la", "los", "las", "de", "del", "para", "con", "por", "una",
        "un", "que", "es", "en", "como", "sus", "las", "más",
    ),
    LANGUAGE_FRENCH: (
        "le", "la", "les", "de", "des", "du", "pour", "avec", "une", "un",
        "est", "dans", "sur", "que", "comme", "plus", "par", "et",
    ),
    LANGUAGE_GERMAN: (
        "der", "die", "das", "und", "mit", "für", "ein", "eine", "ist",
        "im", "in", "zu", "von", "auf", "den", "des", "als", "auch",
    ),
    LANGUAGE_PORTUGUESE: (
        "de", "da", "do", "das", "dos", "para", "com", "uma", "um", "que",
        "em", "por", "como", "mais", "se", "os", "as", "é",
    ),
}


# ---------------------------------------------------------------------
# Language Name Aliases
# ---------------------------------------------------------------------
LANGUAGE_NAME_TO_CODE: Final[Dict[str, str]] = {
    "english": LANGUAGE_ENGLISH,
    "en": LANGUAGE_ENGLISH,
    "hindi": LANGUAGE_HINDI,
    "hi": LANGUAGE_HINDI,
    "spanish": LANGUAGE_SPANISH,
    "es": LANGUAGE_SPANISH,
    "french": LANGUAGE_FRENCH,
    "fr": LANGUAGE_FRENCH,
    "german": LANGUAGE_GERMAN,
    "de": LANGUAGE_GERMAN,
    "japanese": LANGUAGE_JAPANESE,
    "ja": LANGUAGE_JAPANESE,
    "chinese": LANGUAGE_CHINESE,
    "zh": LANGUAGE_CHINESE,
    "mandarin": LANGUAGE_CHINESE,
    "portuguese": LANGUAGE_PORTUGUESE,
    "pt": LANGUAGE_PORTUGUESE,
}


# ---------------------------------------------------------------------
# Public Helpers
# ---------------------------------------------------------------------
def normalize_language_code(language_code: Optional[str]) -> str:
    """
    Normalize any language label/code into a supported language code.
    Falls back to DEFAULT_LANGUAGE.
    """
    if not language_code:
        return DEFAULT_LANGUAGE

    cleaned = language_code.strip().lower()
    return LANGUAGE_NAME_TO_CODE.get(cleaned, cleaned if cleaned in SUPPORTED_LANGUAGE_CODES else DEFAULT_LANGUAGE)


def is_supported_language(language_code: Optional[str]) -> bool:
    """
    Returns True if the given language code/name resolves to a supported language.
    """
    if not language_code:
        return False
    normalized = normalize_language_code(language_code)
    return normalized in SUPPORTED_LANGUAGE_CODES


def get_language_info(language_code: Optional[str]) -> LanguageInfo:
    """
    Retrieve metadata for a language. Falls back to default language metadata.
    """
    normalized = normalize_language_code(language_code)
    return LANGUAGE_REGISTRY.get(normalized, LANGUAGE_REGISTRY[DEFAULT_LANGUAGE])


def get_language_name(language_code: Optional[str]) -> str:
    """
    Get the English display name for a language.
    """
    return get_language_info(language_code).name


def get_native_language_name(language_code: Optional[str]) -> str:
    """
    Get the native display name for a language.
    """
    return get_language_info(language_code).native_name


def list_supported_languages() -> List[LanguageInfo]:
    """
    Return all supported languages as LanguageInfo objects.
    """
    return [LANGUAGE_REGISTRY[code] for code in SUPPORTED_LANGUAGE_CODES if code in LANGUAGE_REGISTRY]


# ---------------------------------------------------------------------
# Detection Helpers
# ---------------------------------------------------------------------
def detect_language(text: Optional[str]) -> LanguageDetectionResult:
    """
    Lightweight heuristic language detector.

    Design goals:
    - deterministic
    - dependency-free
    - good enough for routing / fallback behavior
    - not intended to replace full NLP language detection libraries
    """
    if not text or not text.strip():
        return LanguageDetectionResult(
            language_code=DEFAULT_LANGUAGE,
            confidence=0.10,
            reason="Empty or missing text; defaulted to English.",
        )

    sample = text.strip()

    # Strong script-based detections first
    if DEVANAGARI_PATTERN.search(sample):
        return LanguageDetectionResult(
            language_code=LANGUAGE_HINDI,
            confidence=0.97,
            reason="Detected Devanagari script characters.",
        )

    if HIRAGANA_KATAKANA_PATTERN.search(sample):
        return LanguageDetectionResult(
            language_code=LANGUAGE_JAPANESE,
            confidence=0.98,
            reason="Detected Hiragana/Katakana characters.",
        )

    if CJK_PATTERN.search(sample):
        return LanguageDetectionResult(
            language_code=LANGUAGE_CHINESE,
            confidence=0.90,
            reason="Detected CJK ideographs.",
        )

    # Fall back to stopword-based heuristic on Latin-script text
    tokens = [token.lower() for token in TOKEN_PATTERN.findall(sample)]
    if not tokens:
        return LanguageDetectionResult(
            language_code=DEFAULT_LANGUAGE,
            confidence=0.30,
            reason="No clear lexical evidence found; defaulted to English.",
        )

    scores: Dict[str, int] = {
        LANGUAGE_ENGLISH: 0,
        LANGUAGE_SPANISH: 0,
        LANGUAGE_FRENCH: 0,
        LANGUAGE_GERMAN: 0,
        LANGUAGE_PORTUGUESE: 0,
    }

    for language_code, stopwords in STOPWORDS.items():
        if language_code not in scores:
            continue
        stopword_set = set(stopwords)
        scores[language_code] = sum(1 for token in tokens if token in stopword_set)

    best_language = max(scores, key=scores.get)
    best_score = scores[best_language]
    total_evidence = sum(scores.values())

    if best_score == 0:
        return LanguageDetectionResult(
            language_code=DEFAULT_LANGUAGE,
            confidence=0.45,
            reason="Latin-script text detected but no strong stopword evidence; defaulted to English.",
        )

    confidence = min(0.99, 0.50 + (best_score / max(1, len(tokens))) + (best_score / max(1, total_evidence)) * 0.2)

    return LanguageDetectionResult(
        language_code=best_language,
        confidence=round(confidence, 2),
        reason=f"Detected based on stopword frequency for {get_language_name(best_language)}.",
    )


def detect_language_code(text: Optional[str]) -> str:
    """
    Convenience wrapper that returns only the language code.
    """
    return detect_language(text).language_code


# ---------------------------------------------------------------------
# Text Utilities
# ---------------------------------------------------------------------
def script_family(text: Optional[str]) -> str:
    """
    Return a rough script family classification for the text.
    """
    if not text or not text.strip():
        return "unknown"

    if DEVANAGARI_PATTERN.search(text):
        return "devanagari"
    if HIRAGANA_KATAKANA_PATTERN.search(text):
        return "japanese"
    if CJK_PATTERN.search(text):
        return "cjk"
    if LATIN_PATTERN.search(text):
        return "latin"
    return "unknown"


def looks_multilingual(text: Optional[str]) -> bool:
    """
    Heuristic check for mixed-script or mixed-language text.
    """
    if not text or not text.strip():
        return False

    families = set()

    if DEVANAGARI_PATTERN.search(text):
        families.add("devanagari")
    if HIRAGANA_KATAKANA_PATTERN.search(text):
        families.add("japanese")
    if CJK_PATTERN.search(text):
        families.add("cjk")
    if LATIN_PATTERN.search(text):
        families.add("latin")

    return len(families) > 1


def normalize_for_language_routing(text: Optional[str]) -> str:
    """
    Minimal normalization used before sending text into downstream services.

    This intentionally stays conservative:
    - trims whitespace
    - collapses excessive spaces
    - preserves original wording and line breaks where practical
    """
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def preferred_output_language(
    requested_language: Optional[str],
    text: Optional[str] = None,
) -> str:
    """
    Choose output language using:
    1. explicit requested language if supported
    2. detected language from text
    3. default language
    """
    if requested_language and is_supported_language(requested_language):
        return normalize_language_code(requested_language)

    if text and text.strip():
        detected = detect_language(text)
        if detected.language_code in SUPPORTED_LANGUAGE_CODES:
            return detected.language_code

    return DEFAULT_LANGUAGE


# ---------------------------------------------------------------------
# Prompt / UX Helpers
# ---------------------------------------------------------------------
def language_instruction_suffix(language_code: Optional[str]) -> str:
    """
    Return a short instruction suffix that can be appended to prompts.
    """
    normalized = normalize_language_code(language_code)
    info = get_language_info(normalized)
    return f"Respond in {info.name}."


def bilingual_instruction(
    source_language: Optional[str],
    target_language: Optional[str],
) -> str:
    """
    Create a consistent bilingual translation instruction snippet.
    """
    source = get_language_name(source_language)
    target = get_language_name(target_language)
    return f"Translate from {source} to {target} while preserving technical terminology and professional meaning."