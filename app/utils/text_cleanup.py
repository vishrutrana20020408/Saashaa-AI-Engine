# ai-engine/app/utils/text_cleanup.py

from __future__ import annotations

import re
from typing import Iterable, List, Optional

from app.core.constants import (
    BULLET_PREFIXES,
    COMMON_FILLER_WORDS,
    EMAIL_REGEX,
    GITHUB_REGEX,
    LINKEDIN_REGEX,
    PHONE_REGEX,
    URL_REGEX,
)

EMAIL_PATTERN = re.compile(EMAIL_REGEX, re.IGNORECASE)
PHONE_PATTERN = re.compile(PHONE_REGEX, re.IGNORECASE)
URL_PATTERN = re.compile(URL_REGEX, re.IGNORECASE)
LINKEDIN_PATTERN = re.compile(LINKEDIN_REGEX, re.IGNORECASE)
GITHUB_PATTERN = re.compile(GITHUB_REGEX, re.IGNORECASE)

MULTISPACE_PATTERN = re.compile(r"[ \t]+")
MULTINEWLINE_PATTERN = re.compile(r"\n{3,}")
SPACE_BEFORE_PUNCT_PATTERN = re.compile(r"\s+([,.;:!?])")
MISSING_SPACE_AFTER_PUNCT_PATTERN = re.compile(r"([,.;:!?])([A-Za-z])")
REPEATED_PUNCT_PATTERN = re.compile(r"([!?.,])\1{1,}")
REPEATED_WORD_PATTERN = re.compile(r"\b(\w+)(?:\s+\1\b){1,}", re.IGNORECASE)
FILLER_PATTERN = re.compile(
    r"\b(um|uh|like|you know|basically|actually|i mean|sort of|kind of)\b",
    re.IGNORECASE,
)
BULLET_LINE_PATTERN = re.compile(r"^\s*([-*•‣▪◦])\s*")
HEADING_COLON_SPACING_PATTERN = re.compile(r"\s*:\s*")
NON_BREAKING_SPACE_PATTERN = re.compile(r"[\u00A0\u2007\u202F]")
ZERO_WIDTH_PATTERN = re.compile(r"[\u200B-\u200D\uFEFF]")
DASH_NORMALIZATION_PATTERN = re.compile(r"[‐-‒–—]+")


def normalize_whitespace(text: Optional[str]) -> str:
    """
    Conservative text normalization used across the AI engine.

    Behavior:
    - normalizes line endings
    - removes zero-width / non-breaking space characters
    - collapses repeated spaces/tabs
    - keeps paragraph breaks
    - trims leading/trailing whitespace
    """
    if text is None:
        return ""

    normalized = str(text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = NON_BREAKING_SPACE_PATTERN.sub(" ", normalized)
    normalized = ZERO_WIDTH_PATTERN.sub("", normalized)
    normalized = MULTISPACE_PATTERN.sub(" ", normalized)
    normalized = MULTINEWLINE_PATTERN.sub("\n\n", normalized)

    lines = [line.strip() for line in normalized.splitlines()]
    return "\n".join(lines).strip()


def normalize_sentence_spacing(text: Optional[str]) -> str:
    """
    Normalize punctuation spacing inside prose.
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""

    cleaned = SPACE_BEFORE_PUNCT_PATTERN.sub(r"\1", cleaned)
    cleaned = MISSING_SPACE_AFTER_PUNCT_PATTERN.sub(r"\1 \2", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def collapse_repeated_punctuation(text: Optional[str]) -> str:
    """
    Collapse repeated punctuation like '!!!' -> '!' and '...' remains '...'.
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""

    # preserve ellipsis separately
    cleaned = re.sub(r"(?<!\.)\.{4,}", "...", cleaned)
    cleaned = REPEATED_PUNCT_PATTERN.sub(r"\1", cleaned)
    return cleaned.strip()


def remove_filler_words(
    text: Optional[str],
    *,
    preserve_case: bool = True,
) -> str:
    """
    Remove common spoken filler words from transcript-like text.
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""

    result = FILLER_PATTERN.sub("", cleaned)
    result = MULTISPACE_PATTERN.sub(" ", result)
    result = re.sub(r"\s+([,.;:!?])", r"\1", result)

    if preserve_case:
        return result.strip()

    return result.lower().strip()


def deduplicate_repeated_words(text: Optional[str]) -> str:
    """
    Reduce repeated adjacent words:
    'the the project' -> 'the project'
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""

    result = REPEATED_WORD_PATTERN.sub(r"\1", cleaned)
    result = MULTISPACE_PATTERN.sub(" ", result)
    return result.strip()


def cleanup_transcript(text: Optional[str]) -> str:
    """
    End-to-end cleanup intended for speech transcript text.
    """
    cleaned = normalize_whitespace(text)
    cleaned = remove_filler_words(cleaned)
    cleaned = deduplicate_repeated_words(cleaned)
    cleaned = collapse_repeated_punctuation(cleaned)
    cleaned = normalize_sentence_spacing(cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def cleanup_resume_text(text: Optional[str]) -> str:
    """
    Resume-focused cleanup:
    - preserves line structure
    - normalizes bullets
    - normalizes heading colon spacing
    - removes noisy invisible characters
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""

    lines = cleaned.splitlines()
    normalized_lines: List[str] = []

    for line in lines:
        normalized_line = line.strip()
        if not normalized_line:
            normalized_lines.append("")
            continue

        normalized_line = DASH_NORMALIZATION_PATTERN.sub("-", normalized_line)
        normalized_line = _normalize_bullet_line(normalized_line)
        normalized_line = HEADING_COLON_SPACING_PATTERN.sub(": ", normalized_line)
        normalized_line = re.sub(r"\s{2,}", " ", normalized_line).strip()

        normalized_lines.append(normalized_line)

    result = "\n".join(normalized_lines)
    result = MULTINEWLINE_PATTERN.sub("\n\n", result)
    return result.strip()


def cleanup_job_description(text: Optional[str]) -> str:
    """
    Job-description-focused cleanup:
    - preserves section and bullet structure
    - normalizes punctuation spacing
    - normalizes bullet markers
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""

    lines = cleaned.splitlines()
    normalized_lines: List[str] = []

    for line in lines:
        current = line.strip()
        if not current:
            normalized_lines.append("")
            continue

        current = DASH_NORMALIZATION_PATTERN.sub("-", current)
        current = _normalize_bullet_line(current)
        current = normalize_sentence_spacing(current)
        normalized_lines.append(current)

    result = "\n".join(normalized_lines)
    result = MULTINEWLINE_PATTERN.sub("\n\n", result)
    return result.strip()


def cleanup_readme_text(text: Optional[str]) -> str:
    """
    README-focused cleanup:
    - preserves markdown structure as much as possible
    - normalizes whitespace and invisible characters
    - normalizes repeated blank lines
    """
    if text is None:
        return ""

    cleaned = str(text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = NON_BREAKING_SPACE_PATTERN.sub(" ", cleaned)
    cleaned = ZERO_WIDTH_PATTERN.sub("", cleaned)

    lines = [line.rstrip() for line in cleaned.splitlines()]
    result = "\n".join(lines)
    result = MULTINEWLINE_PATTERN.sub("\n\n", result)
    return result.strip()


def extract_plain_text_lines(text: Optional[str]) -> List[str]:
    """
    Return non-empty cleaned lines.
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []
    return [line.strip() for line in cleaned.splitlines() if line.strip()]


def preserve_important_links(text: Optional[str]) -> List[str]:
    """
    Extract important links from text.
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []

    links: List[str] = []

    for pattern in (LINKEDIN_PATTERN, GITHUB_PATTERN, URL_PATTERN):
        for match in pattern.findall(cleaned):
            if isinstance(match, tuple):
                value = "".join(match).strip()
            else:
                value = str(match).strip()
            if value:
                links.append(value)

    return _deduplicate_preserve_order(links)


def preserve_contact_tokens(text: Optional[str]) -> dict[str, str]:
    """
    Extract basic contact tokens from cleaned text.
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return {}

    result: dict[str, str] = {}

    email_match = EMAIL_PATTERN.search(cleaned)
    phone_match = PHONE_PATTERN.search(cleaned)
    linkedin_match = LINKEDIN_PATTERN.search(cleaned)
    github_match = GITHUB_PATTERN.search(cleaned)
    url_match = URL_PATTERN.search(cleaned)

    if email_match:
        result["email"] = email_match.group(0).strip()
    if phone_match:
        result["phone"] = phone_match.group(0).strip()
    if linkedin_match:
        result["linkedin"] = linkedin_match.group(0).strip()
    if github_match:
        result["github"] = github_match.group(0).strip()
    if url_match:
        result["url"] = url_match.group(0).strip()

    return result


def strip_markdown_code_fences(text: Optional[str]) -> str:
    """
    Remove surrounding markdown code fences if present.
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""

    cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def compact_text_for_matching(text: Optional[str]) -> str:
    """
    Produce a simplified lowercase text form useful for keyword matching.
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""

    cleaned = cleaned.lower()
    cleaned = DASH_NORMALIZATION_PATTERN.sub(" ", cleaned)
    cleaned = re.sub(r"[^a-z0-9+#.\-/\s]", " ", cleaned)
    cleaned = MULTISPACE_PATTERN.sub(" ", cleaned)
    return cleaned.strip()


def remove_lines_containing(
    text: Optional[str],
    phrases: Iterable[str],
) -> str:
    """
    Remove lines containing any of the provided phrases.
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""

    phrase_list = [phrase.strip().lower() for phrase in phrases if str(phrase).strip()]
    if not phrase_list:
        return cleaned

    retained: List[str] = []
    for line in cleaned.splitlines():
        lower_line = line.lower()
        if any(phrase in lower_line for phrase in phrase_list):
            continue
        retained.append(line)

    return "\n".join(retained).strip()


def truncate_text(
    text: Optional[str],
    *,
    max_chars: int,
    suffix: str = "...",
) -> str:
    """
    Truncate text safely to max_chars.
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""

    if max_chars <= 0:
        return ""

    if len(cleaned) <= max_chars:
        return cleaned

    cut = max_chars - len(suffix)
    if cut <= 0:
        return suffix[:max_chars]

    return cleaned[:cut].rstrip() + suffix


def _normalize_bullet_line(line: str) -> str:
    """
    Normalize bullet prefix spacing for resume/JD text.
    """
    match = BULLET_LINE_PATTERN.match(line)
    if not match:
        return line.strip()

    bullet, rest = match.groups()
    normalized_bullet = bullet if bullet in BULLET_PREFIXES else "-"
    return f"{normalized_bullet} {rest.strip()}"


def _deduplicate_preserve_order(values: Iterable[str]) -> List[str]:
    seen = set()
    result: List[str] = []

    for value in values:
        cleaned = str(value).strip()
        lowered = cleaned.lower()
        if not cleaned or lowered in seen:
            continue
        seen.add(lowered)
        result.append(cleaned)

    return result