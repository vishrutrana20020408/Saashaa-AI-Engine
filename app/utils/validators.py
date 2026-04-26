# ai-engine/app/utils/validators.py

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence
from urllib.parse import urlparse

from app.core.constants import (
    DEFAULT_LANGUAGE,
    MAX_JOB_DESCRIPTION_CHARS,
    MAX_README_CHARS,
    MAX_RESUME_TEXT_CHARS,
    SUPPORTED_LANGUAGE_CODES,
)

EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
GITHUB_URL_PATTERN = re.compile(
    r"^(https?://)?(www\.)?github\.com/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+/?$",
    re.IGNORECASE,
)
OWNER_REPO_PATTERN = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
URL_SCHEME_PATTERN = re.compile(r"^https?://", re.IGNORECASE)


# ---------------------------------------------------------------------
# Generic validation helpers
# ---------------------------------------------------------------------
def validate_non_empty_text(
    value: Any,
    *,
    field_name: str = "text",
    min_length: int = 1,
    max_length: Optional[int] = None,
) -> str:
    """
    Validate a required text field.

    Returns cleaned string.

    Raises:
        ValueError if the text is missing or invalid.
    """
    cleaned = _coerce_to_string(value).strip()

    if not cleaned:
        raise ValueError(f"{field_name} is required and cannot be empty.")

    if len(cleaned) < min_length:
        raise ValueError(
            f"{field_name} must be at least {min_length} characters long."
        )

    if max_length is not None and len(cleaned) > max_length:
        raise ValueError(
            f"{field_name} exceeds maximum length of {max_length} characters."
        )

    return cleaned


def validate_optional_text(
    value: Any,
    *,
    field_name: str = "text",
    max_length: Optional[int] = None,
) -> str:
    """
    Validate an optional text field.

    Returns cleaned string, or empty string when value is missing.
    """
    if value is None:
        return ""

    cleaned = _coerce_to_string(value).strip()

    if not cleaned:
        return ""

    if max_length is not None and len(cleaned) > max_length:
        raise ValueError(
            f"{field_name} exceeds maximum length of {max_length} characters."
        )

    return cleaned


def validate_string_list(
    value: Any,
    *,
    field_name: str = "items",
    allow_empty: bool = True,
    unique: bool = True,
    min_items: Optional[int] = None,
    max_items: Optional[int] = None,
) -> list[str]:
    """
    Validate a list of strings or a single string.

    Accepts:
    - list / tuple / set of items
    - a single string
    - None (returns [] if allow_empty=True)

    Returns cleaned list.
    """
    if value is None:
        if allow_empty:
            return []
        raise ValueError(f"{field_name} is required.")

    if isinstance(value, str):
        cleaned_single = value.strip()
        items = [cleaned_single] if cleaned_single else []
    elif isinstance(value, (list, tuple, set)):
        items = []
        for item in value:
            item_str = _coerce_to_string(item).strip()
            if item_str:
                items.append(item_str)
    else:
        raise ValueError(f"{field_name} must be a string or a list of strings.")

    if unique:
        items = _deduplicate_preserve_order(items)

    if not allow_empty and not items:
        raise ValueError(f"{field_name} must contain at least one item.")

    if min_items is not None and len(items) < min_items:
        raise ValueError(f"{field_name} must contain at least {min_items} items.")

    if max_items is not None and len(items) > max_items:
        raise ValueError(f"{field_name} must contain at most {max_items} items.")

    return items


def validate_dict(
    value: Any,
    *,
    field_name: str = "data",
    allow_empty: bool = True,
) -> dict[str, Any]:
    """
    Validate a dictionary field.
    """
    if value is None:
        if allow_empty:
            return {}
        raise ValueError(f"{field_name} is required.")

    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a dictionary.")

    result = dict(value)

    if not allow_empty and not result:
        raise ValueError(f"{field_name} cannot be empty.")

    return result


def validate_bool(value: Any, *, field_name: str = "value") -> bool:
    """
    Validate/coerce a boolean-like value.
    """
    if isinstance(value, bool):
        return value

    if value is None:
        raise ValueError(f"{field_name} is required.")

    cleaned = str(value).strip().lower()

    if cleaned in {"true", "1", "yes", "y"}:
        return True
    if cleaned in {"false", "0", "no", "n"}:
        return False

    raise ValueError(f"{field_name} must be a boolean value.")


def validate_int_range(
    value: Any,
    *,
    field_name: str = "value",
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    """
    Validate an integer within an optional range.
    """
    try:
        numeric = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be an integer.") from None

    if minimum is not None and numeric < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}.")
    if maximum is not None and numeric > maximum:
        raise ValueError(f"{field_name} must be at most {maximum}.")

    return numeric


def validate_float_range(
    value: Any,
    *,
    field_name: str = "value",
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    """
    Validate a float within an optional range.
    """
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be a number.") from None

    if minimum is not None and numeric < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}.")
    if maximum is not None and numeric > maximum:
        raise ValueError(f"{field_name} must be at most {maximum}.")

    return numeric


# ---------------------------------------------------------------------
# Domain-specific text validators
# ---------------------------------------------------------------------
def validate_resume_text(value: Any, *, field_name: str = "resume_text") -> str:
    """
    Validate resume text using project defaults.
    """
    return validate_non_empty_text(
        value,
        field_name=field_name,
        max_length=MAX_RESUME_TEXT_CHARS,
    )


def validate_job_description(
    value: Any,
    *,
    field_name: str = "job_description",
) -> str:
    """
    Validate job description text using project defaults.
    """
    return validate_non_empty_text(
        value,
        field_name=field_name,
        max_length=MAX_JOB_DESCRIPTION_CHARS,
    )


def validate_readme_text(value: Any, *, field_name: str = "readme_text") -> str:
    """
    Validate README text using project defaults.
    """
    return validate_non_empty_text(
        value,
        field_name=field_name,
        max_length=MAX_README_CHARS,
    )


# ---------------------------------------------------------------------
# Email / URL / GitHub validators
# ---------------------------------------------------------------------
def validate_email(value: Any, *, field_name: str = "email") -> str:
    """
    Validate an email address.
    """
    cleaned = validate_non_empty_text(value, field_name=field_name)

    if not EMAIL_PATTERN.match(cleaned):
        raise ValueError(f"{field_name} is not a valid email address.")

    return cleaned


def validate_url(
    value: Any,
    *,
    field_name: str = "url",
    require_http_scheme: bool = True,
) -> str:
    """
    Validate a URL.
    """
    cleaned = validate_non_empty_text(value, field_name=field_name)

    if require_http_scheme and not URL_SCHEME_PATTERN.match(cleaned):
        raise ValueError(f"{field_name} must start with http:// or https://.")

    parsed = urlparse(cleaned)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"{field_name} is not a valid URL.")

    return cleaned


def validate_github_repository_url(
    value: Any,
    *,
    field_name: str = "repository_url",
) -> str:
    """
    Validate a GitHub repository URL or owner/repo shorthand.
    """
    cleaned = validate_non_empty_text(value, field_name=field_name)

    if GITHUB_URL_PATTERN.match(cleaned):
        return cleaned

    if OWNER_REPO_PATTERN.match(cleaned):
        return cleaned

    raise ValueError(
        f"{field_name} must be a valid GitHub repository URL or owner/repo string."
    )


def validate_owner_repo(
    owner: Any,
    repo: Any,
    *,
    owner_field_name: str = "owner",
    repo_field_name: str = "repo",
) -> tuple[str, str]:
    """
    Validate GitHub owner/repo components.
    """
    owner_clean = validate_non_empty_text(owner, field_name=owner_field_name)
    repo_clean = validate_non_empty_text(repo, field_name=repo_field_name)

    if "/" in owner_clean or "/" in repo_clean:
        raise ValueError("owner and repo must not contain '/' characters.")

    return owner_clean, repo_clean


# ---------------------------------------------------------------------
# Language validators
# ---------------------------------------------------------------------
def validate_language_code(
    value: Any,
    *,
    field_name: str = "language",
    default: str = DEFAULT_LANGUAGE,
) -> str:
    """
    Validate a supported language code.
    """
    cleaned = _coerce_to_string(value).strip().lower()

    if not cleaned:
        return default

    if cleaned not in SUPPORTED_LANGUAGE_CODES:
        supported = ", ".join(sorted(SUPPORTED_LANGUAGE_CODES))
        raise ValueError(
            f"{field_name} must be one of: {supported}."
        )

    return cleaned


# ---------------------------------------------------------------------
# Filesystem validators
# ---------------------------------------------------------------------
def validate_existing_file(
    value: Any,
    *,
    field_name: str = "file_path",
    allow_empty: bool = False,
) -> str:
    """
    Validate that a path exists and is a file.
    """
    if value is None:
        if allow_empty:
            return ""
        raise ValueError(f"{field_name} is required.")

    cleaned = _coerce_to_string(value).strip()

    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError(f"{field_name} is required.")

    path = Path(cleaned)
    if not path.exists():
        raise ValueError(f"{field_name} does not exist: {cleaned}")
    if not path.is_file():
        raise ValueError(f"{field_name} is not a file: {cleaned}")

    return str(path)


def validate_existing_directory(
    value: Any,
    *,
    field_name: str = "directory_path",
    allow_empty: bool = False,
) -> str:
    """
    Validate that a path exists and is a directory.
    """
    if value is None:
        if allow_empty:
            return ""
        raise ValueError(f"{field_name} is required.")

    cleaned = _coerce_to_string(value).strip()

    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError(f"{field_name} is required.")

    path = Path(cleaned)
    if not path.exists():
        raise ValueError(f"{field_name} does not exist: {cleaned}")
    if not path.is_dir():
        raise ValueError(f"{field_name} is not a directory: {cleaned}")

    return str(path)


# ---------------------------------------------------------------------
# Batch / schema-lite helpers
# ---------------------------------------------------------------------
def validate_required_fields(
    payload: Mapping[str, Any],
    required_fields: Sequence[str],
    *,
    field_name: str = "payload",
) -> dict[str, Any]:
    """
    Validate presence of required fields in a mapping.
    """
    if not isinstance(payload, Mapping):
        raise ValueError(f"{field_name} must be a dictionary-like object.")

    missing = [name for name in required_fields if name not in payload]
    if missing:
        raise ValueError(
            f"{field_name} is missing required fields: {', '.join(missing)}."
        )

    return dict(payload)


def validate_one_of(
    payload: Mapping[str, Any],
    field_options: Sequence[str],
    *,
    field_name: str = "payload",
) -> str:
    """
    Validate that at least one field from a set is present and non-empty.
    Returns the first matching field name.
    """
    if not isinstance(payload, Mapping):
        raise ValueError(f"{field_name} must be a dictionary-like object.")

    for option in field_options:
        value = payload.get(option)
        if value is None:
            continue
        if isinstance(value, str) and value.strip():
            return option
        if not isinstance(value, str) and value:
            return option

    raise ValueError(
        f"{field_name} must include at least one of: {', '.join(field_options)}."
    )


# ---------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------
def _coerce_to_string(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _deduplicate_preserve_order(values: Iterable[str]) -> list[str]:
    seen = set()
    result: list[str] = []

    for value in values:
        cleaned = value.strip()
        lowered = cleaned.lower()
        if not cleaned or lowered in seen:
            continue
        seen.add(lowered)
        result.append(cleaned)

    return result