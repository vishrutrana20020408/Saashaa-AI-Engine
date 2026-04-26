# ai-engine/app/utils/parser.py

from __future__ import annotations

import re
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

from app.core.constants import (
    BULLET_PREFIXES,
    COMMON_SECTION_ALIASES,
    EMAIL_REGEX,
    GITHUB_REGEX,
    LINKEDIN_REGEX,
    PHONE_REGEX,
    RESUME_SECTION_ACHIEVEMENTS,
    RESUME_SECTION_CERTIFICATIONS,
    RESUME_SECTION_CONTACT,
    RESUME_SECTION_EDUCATION,
    RESUME_SECTION_EXPERIENCE,
    RESUME_SECTION_OTHER,
    RESUME_SECTION_PROJECTS,
    RESUME_SECTION_SKILLS,
    RESUME_SECTION_SUMMARY,
    URL_REGEX,
)

# ---------------------------------------------------------------------
# Compiled patterns
# ---------------------------------------------------------------------
EMAIL_PATTERN = re.compile(EMAIL_REGEX, re.IGNORECASE)
PHONE_PATTERN = re.compile(PHONE_REGEX, re.IGNORECASE)
URL_PATTERN = re.compile(URL_REGEX, re.IGNORECASE)
LINKEDIN_PATTERN = re.compile(LINKEDIN_REGEX, re.IGNORECASE)
GITHUB_PATTERN = re.compile(GITHUB_REGEX, re.IGNORECASE)

HEADING_TRAILING_PATTERN = re.compile(r"[:\-\|]+$")
WORD_SPLIT_PATTERN = re.compile(r"\s+")
BULLET_LINE_PATTERN = re.compile(r"^\s*([-*•‣▪◦])\s+(.*)$")

DEGREE_PATTERN = re.compile(
    r"\b("
    r"bachelor|master|phd|doctorate|b\.?tech|m\.?tech|b\.?e|m\.?e|"
    r"bsc|msc|bs|ms|mba|university|college|school"
    r")\b",
    re.IGNORECASE,
)

EXPERIENCE_PATTERN = re.compile(
    r"\b("
    r"experience|employment|worked|intern|internship|engineer|developer|analyst|"
    r"consultant|associate|manager|lead|software|company|organization"
    r")\b",
    re.IGNORECASE,
)

PROJECT_PATTERN = re.compile(
    r"\b("
    r"project|projects|developed|built|implemented|designed|prototype|application|system"
    r")\b",
    re.IGNORECASE,
)

SKILL_PATTERN = re.compile(
    r"\b("
    r"skills|technology|technologies|tools|frameworks|languages|stack|libraries"
    r")\b",
    re.IGNORECASE,
)

CERT_PATTERN = re.compile(
    r"\b(certification|certifications|certified|license|licenses)\b",
    re.IGNORECASE,
)

ACHIEVEMENT_PATTERN = re.compile(
    r"\b(achievement|achievements|award|awards|honor|honors|accomplishment|accomplishments)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------
def extract_resume_sections(text: str) -> Dict[str, str]:
    """
    Extract structured resume sections from raw resume text.

    Strategy:
    1. Normalize text and split into lines
    2. Detect contact/header block
    3. Detect explicit section headings
    4. Fallback to content-based grouping if headings are weak/missing

    Returns:
        Dictionary of section_name -> section_text
    """
    normalized = normalize_resume_text(text)
    if not normalized:
        return {}

    lines = [line.rstrip() for line in normalized.splitlines()]
    lines = _collapse_empty_lines(lines)

    sections = _extract_sections_by_headings(lines)

    if not sections or len(sections) <= 1:
        sections = _extract_sections_by_content(lines)

    sections = _inject_contact_section_if_possible(lines, sections)
    sections = _cleanup_sections(sections)

    return sections


def extract_contact_info(text: str) -> Dict[str, str]:
    """
    Extract basic contact information from resume text.
    """
    normalized = normalize_resume_text(text)
    if not normalized:
        return {}

    contact: Dict[str, str] = {}

    email_match = EMAIL_PATTERN.search(normalized)
    phone_match = PHONE_PATTERN.search(normalized)
    linkedin_match = LINKEDIN_PATTERN.search(normalized)
    github_match = GITHUB_PATTERN.search(normalized)

    urls = URL_PATTERN.findall(normalized)
    portfolio_url = ""

    for url in urls:
        lower = url.lower()
        if "linkedin.com" in lower or "github.com" in lower:
            continue
        portfolio_url = url
        break

    if email_match:
        contact["email"] = email_match.group(0).strip()
    if phone_match:
        contact["phone"] = phone_match.group(0).strip()
    if linkedin_match:
        contact["linkedin"] = linkedin_match.group(0).strip()
    if github_match:
        contact["github"] = github_match.group(0).strip()
    if portfolio_url:
        contact["portfolio"] = portfolio_url.strip()

    probable_name = extract_probable_name(normalized)
    if probable_name:
        contact["name"] = probable_name

    return contact


def extract_probable_name(text: str) -> str:
    """
    Heuristic extraction of probable resume owner name from the first few lines.
    """
    normalized = normalize_resume_text(text)
    if not normalized:
        return ""

    lines = [line.strip() for line in normalized.splitlines()[:5] if line.strip()]
    if not lines:
        return ""

    for line in lines:
        if EMAIL_PATTERN.search(line) or PHONE_PATTERN.search(line) or URL_PATTERN.search(line):
            continue

        words = line.split()
        if 2 <= len(words) <= 5 and _looks_like_name_line(line):
            return line.strip()

    return ""


def normalize_resume_text(text: Optional[str]) -> str:
    """
    Normalize raw resume text conservatively for parsing.
    """
    if text is None:
        return ""

    normalized = str(text).replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)

    lines = [line.strip() for line in normalized.splitlines()]
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------
# Heading-based extraction
# ---------------------------------------------------------------------
def _extract_sections_by_headings(lines: List[str]) -> Dict[str, str]:
    sections: "OrderedDict[str, List[str]]" = OrderedDict()
    current_section: Optional[str] = None
    preamble: List[str] = []

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue

        heading = detect_section_heading(stripped)
        if heading:
            current_section = heading
            sections.setdefault(current_section, [])
            continue

        if current_section is None:
            preamble.append(stripped)
        else:
            sections.setdefault(current_section, []).append(stripped)

    if preamble:
        inferred = _infer_preamble_section(preamble)
        if inferred:
            sections = OrderedDict([(inferred, preamble), *sections.items()])

    return {key: "\n".join(value).strip() for key, value in sections.items() if value}


def detect_section_heading(line: str) -> Optional[str]:
    """
    Detect whether a line is a section heading and return normalized section name.
    """
    cleaned = HEADING_TRAILING_PATTERN.sub("", line.strip()).lower()
    cleaned = re.sub(r"\s+", " ", cleaned)

    if not cleaned:
        return None

    if cleaned in COMMON_SECTION_ALIASES:
        return COMMON_SECTION_ALIASES[cleaned]

    if len(cleaned) > 40:
        return None

    word_count = len(cleaned.split())
    if word_count > 5:
        return None

    # uppercase heading heuristic
    alpha_chars = sum(1 for ch in line if ch.isalpha())
    uppercase_chars = sum(1 for ch in line if ch.isupper())
    uppercase_ratio = uppercase_chars / max(1, alpha_chars)

    if uppercase_ratio >= 0.8 and 1 <= word_count <= 4:
        return _normalize_section_name(cleaned)

    # title-like heading heuristic
    if word_count <= 4 and _is_section_like_phrase(cleaned):
        return _normalize_section_name(cleaned)

    return None


def _is_section_like_phrase(cleaned: str) -> bool:
    return (
        cleaned in COMMON_SECTION_ALIASES
        or bool(SKILL_PATTERN.search(cleaned))
        or bool(EXPERIENCE_PATTERN.search(cleaned))
        or bool(PROJECT_PATTERN.search(cleaned))
        or bool(DEGREE_PATTERN.search(cleaned))
        or bool(CERT_PATTERN.search(cleaned))
        or bool(ACHIEVEMENT_PATTERN.search(cleaned))
        or cleaned in {
            "summary",
            "profile",
            "objective",
            "contact",
            "education",
            "experience",
            "projects",
            "skills",
            "certifications",
            "achievements",
        }
    )


# ---------------------------------------------------------------------
# Content-based fallback extraction
# ---------------------------------------------------------------------
def _extract_sections_by_content(lines: List[str]) -> Dict[str, str]:
    """
    Fallback section extraction when explicit headings are weak or absent.
    """
    sections: "OrderedDict[str, List[str]]" = OrderedDict()
    header_block, remaining = _split_header_block(lines)

    if header_block:
        sections[RESUME_SECTION_CONTACT] = header_block

    current_section = _infer_preamble_section(remaining[:8]) or RESUME_SECTION_SUMMARY
    sections.setdefault(current_section, [])

    for line in remaining:
        stripped = line.strip()
        if not stripped:
            continue

        inferred = _infer_line_section(stripped)
        if inferred and inferred != current_section:
            current_section = inferred
            sections.setdefault(current_section, [])

        sections.setdefault(current_section, []).append(stripped)

    return {key: "\n".join(value).strip() for key, value in sections.items() if value}


def _split_header_block(lines: List[str]) -> Tuple[List[str], List[str]]:
    """
    Split likely contact/header lines from the rest of the resume.
    """
    header: List[str] = []
    remainder_start = 0

    for idx, line in enumerate(lines[:8]):
        stripped = line.strip()
        if not stripped:
            continue

        if idx == 0 and _looks_like_name_line(stripped):
            header.append(stripped)
            remainder_start = idx + 1
            continue

        if (
            EMAIL_PATTERN.search(stripped)
            or PHONE_PATTERN.search(stripped)
            or URL_PATTERN.search(stripped)
            or "linkedin" in stripped.lower()
            or "github" in stripped.lower()
        ):
            header.append(stripped)
            remainder_start = idx + 1
            continue

        # stop header scan once content looks like summary/experience bullet
        if len(stripped.split()) > 8 or BULLET_LINE_PATTERN.match(stripped):
            break

    remaining = lines[remainder_start:] if remainder_start > 0 else lines
    return header, remaining


def _infer_preamble_section(lines: List[str]) -> Optional[str]:
    if not lines:
        return None

    block = "\n".join(lines).strip()
    if not block:
        return None

    lowered = block.lower()

    if any(
        signal in lowered
        for signal in ("objective", "summary", "profile", "seeking", "motivated", "results-oriented")
    ):
        return RESUME_SECTION_SUMMARY

    if len(block.split()) <= 80:
        return RESUME_SECTION_SUMMARY

    return None


def _infer_line_section(line: str) -> Optional[str]:
    lowered = line.lower()

    if DEGREE_PATTERN.search(lowered):
        return RESUME_SECTION_EDUCATION
    if CERT_PATTERN.search(lowered):
        return RESUME_SECTION_CERTIFICATIONS
    if ACHIEVEMENT_PATTERN.search(lowered):
        return RESUME_SECTION_ACHIEVEMENTS
    if SKILL_PATTERN.search(lowered):
        return RESUME_SECTION_SKILLS
    if PROJECT_PATTERN.search(lowered):
        return RESUME_SECTION_PROJECTS
    if EXPERIENCE_PATTERN.search(lowered):
        return RESUME_SECTION_EXPERIENCE

    return None


# ---------------------------------------------------------------------
# Section cleanup
# ---------------------------------------------------------------------
def _inject_contact_section_if_possible(
    lines: List[str],
    sections: Dict[str, str],
) -> Dict[str, str]:
    if RESUME_SECTION_CONTACT in sections and sections[RESUME_SECTION_CONTACT].strip():
        return sections

    contact_info = extract_contact_info("\n".join(lines))
    if not contact_info:
        return sections

    contact_lines: List[str] = []
    if contact_info.get("name"):
        contact_lines.append(contact_info["name"])
    if contact_info.get("email"):
        contact_lines.append(f"Email: {contact_info['email']}")
    if contact_info.get("phone"):
        contact_lines.append(f"Phone: {contact_info['phone']}")
    if contact_info.get("linkedin"):
        contact_lines.append(f"LinkedIn: {contact_info['linkedin']}")
    if contact_info.get("github"):
        contact_lines.append(f"GitHub: {contact_info['github']}")
    if contact_info.get("portfolio"):
        contact_lines.append(f"Portfolio: {contact_info['portfolio']}")

    if not contact_lines:
        return sections

    ordered = OrderedDict()
    ordered[RESUME_SECTION_CONTACT] = "\n".join(contact_lines).strip()
    for key, value in sections.items():
        if key == RESUME_SECTION_CONTACT:
            continue
        ordered[key] = value

    return dict(ordered)


def _cleanup_sections(sections: Dict[str, str]) -> Dict[str, str]:
    cleaned: "OrderedDict[str, str]" = OrderedDict()

    for key, value in sections.items():
        normalized_key = _normalize_section_name(key)
        normalized_value = normalize_resume_text(value)

        if not normalized_value:
            continue

        if normalized_key in cleaned:
            cleaned[normalized_key] = (
                cleaned[normalized_key].rstrip() + "\n" + normalized_value.lstrip()
            ).strip()
        else:
            cleaned[normalized_key] = normalized_value

    # push obviously uncategorized sections into "other"
    final_sections: "OrderedDict[str, str]" = OrderedDict()
    for key, value in cleaned.items():
        if key in {
            RESUME_SECTION_CONTACT,
            RESUME_SECTION_SUMMARY,
            RESUME_SECTION_SKILLS,
            RESUME_SECTION_EXPERIENCE,
            RESUME_SECTION_PROJECTS,
            RESUME_SECTION_EDUCATION,
            RESUME_SECTION_CERTIFICATIONS,
            RESUME_SECTION_ACHIEVEMENTS,
            RESUME_SECTION_OTHER,
        }:
            final_sections[key] = value
        else:
            if RESUME_SECTION_OTHER in final_sections:
                final_sections[RESUME_SECTION_OTHER] += "\n" + value
            else:
                final_sections[RESUME_SECTION_OTHER] = value

    return dict(final_sections)


def _normalize_section_name(name: str) -> str:
    cleaned = name.strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)

    if cleaned in COMMON_SECTION_ALIASES:
        return COMMON_SECTION_ALIASES[cleaned]

    if DEGREE_PATTERN.search(cleaned):
        return RESUME_SECTION_EDUCATION
    if CERT_PATTERN.search(cleaned):
        return RESUME_SECTION_CERTIFICATIONS
    if ACHIEVEMENT_PATTERN.search(cleaned):
        return RESUME_SECTION_ACHIEVEMENTS
    if SKILL_PATTERN.search(cleaned):
        return RESUME_SECTION_SKILLS
    if PROJECT_PATTERN.search(cleaned):
        return RESUME_SECTION_PROJECTS
    if EXPERIENCE_PATTERN.search(cleaned):
        return RESUME_SECTION_EXPERIENCE

    if cleaned in {"profile", "objective"}:
        return RESUME_SECTION_SUMMARY
    if cleaned in {"contact", "header"}:
        return RESUME_SECTION_CONTACT

    return cleaned or RESUME_SECTION_OTHER


# ---------------------------------------------------------------------
# Small heuristics
# ---------------------------------------------------------------------
def _looks_like_name_line(line: str) -> bool:
    if not line or len(line) > 80:
        return False

    if EMAIL_PATTERN.search(line) or PHONE_PATTERN.search(line) or URL_PATTERN.search(line):
        return False

    words = [word for word in WORD_SPLIT_PATTERN.split(line.strip()) if word]
    if not (2 <= len(words) <= 5):
        return False

    alpha_words = 0
    for word in words:
        stripped = re.sub(r"[^A-Za-z.\-']", "", word)
        if not stripped:
            return False
        if stripped[:1].isupper() or stripped.isupper():
            alpha_words += 1

    return alpha_words == len(words)


def _collapse_empty_lines(lines: List[str]) -> List[str]:
    """
    Keep single empty lines only where needed.
    """
    collapsed: List[str] = []
    previous_blank = False

    for line in lines:
        is_blank = not line.strip()
        if is_blank and previous_blank:
            continue
        collapsed.append(line)
        previous_blank = is_blank

    return collapsed