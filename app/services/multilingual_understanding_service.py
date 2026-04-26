# ai-engine/app/services/multilingual_understanding_service.py

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional

from app.core.config import settings
from app.core.constants import (
    DEFAULT_LANGUAGE,
    KNOWN_CLOUD_TOOLS,
    KNOWN_DATABASES,
    KNOWN_DEV_TOOLS,
    KNOWN_FRAMEWORKS,
    KNOWN_LANGUAGES,
    STOPWORDS_MINI,
    deduplicate_preserve_order,
    normalize_skill_name,
)
from app.core.language import (
    detect_language,
    detect_language_code,
    get_language_name,
    is_supported_language,
    language_instruction_suffix,
    normalize_for_language_routing,
    normalize_language_code,
    preferred_output_language,
)
from app.core.prompts import format_prompt

try:
    from app.clients.llm_client import LLMClient
except Exception:  # pragma: no cover
    LLMClient = None  # type: ignore


class MultilingualUnderstandingService:
    """
    Multilingual understanding service.

    Responsibilities:
    - detect language
    - normalize multilingual input for downstream resume/interview/job workflows
    - generate English-friendly summaries for internal processing
    - extract intent and important entities from multilingual text
    - optionally translate text for downstream resume/job/interview contexts
    - optionally enhance results with an LLM while keeping deterministic fallback logic
    """

    WORD_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-/]*")
    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    URL_PATTERN = re.compile(r"https?://[^\s]+", re.IGNORECASE)

    RESUME_SIGNALS = (
        "resume",
        "cv",
        "education",
        "skills",
        "experience",
        "project",
        "projects",
        "certification",
        "summary",
        "internship",
        "linkedin",
        "github",
    )

    JOB_DESCRIPTION_SIGNALS = (
        "job",
        "role",
        "requirements",
        "responsibilities",
        "must have",
        "nice to have",
        "preferred",
        "position",
        "hiring",
        "candidate",
    )

    INTERVIEW_SIGNALS = (
        "interview",
        "question",
        "answer",
        "feedback",
        "score",
        "technical",
        "behavioral",
        "hr",
        "mock interview",
        "tell me about a time",
    )

    GITHUB_SIGNALS = (
        "github",
        "repository",
        "repo",
        "readme",
        "project",
        "commit",
        "star",
        "fork",
        "issue",
        "pull request",
    )

    ATS_SIGNALS = (
        "ats",
        "keyword",
        "score",
        "job description",
        "alignment",
        "match",
        "missing keyword",
    )

    GENERIC_ACTION_SIGNALS = (
        "analyze",
        "tailor",
        "translate",
        "summarize",
        "score",
        "extract",
        "improve",
        "rewrite",
        "optimize",
    )

    def __init__(self) -> None:
        self.llm_client = self._build_llm_client()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def understand_text(
        self,
        text: str,
        *,
        task: Optional[str] = None,
        preferred_language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Main multilingual understanding entrypoint.

        Returns:
        - detected_language
        - normalized_text
        - english_summary
        - extracted_intent
        - important_entities
        """
        normalized_input = self._required_text(text, field_name="text")
        task_value = self._safe_str(task) or "general_understanding"
        requested_language = self._safe_str(preferred_language)

        normalized_text = normalize_for_language_routing(normalized_input)
        detected = detect_language(normalized_text)
        output_language = preferred_output_language(
            requested_language,
            normalized_text,
        )

        context = self._build_context(
            text=normalized_text,
            task=task_value,
            detected_language=detected.language_code,
            output_language=output_language,
        )

        llm_result = self._try_llm_understanding(
            text=normalized_text,
            task=task_value,
            output_language=output_language,
        )
        if llm_result:
            detected_language = normalize_language_code(
                llm_result.get("detected_language") or detected.language_code
            )
            english_summary = self._safe_str(
                llm_result.get("english_summary")
            ) or self._build_english_summary(context)
            extracted_intent = self._safe_str(
                llm_result.get("extracted_intent")
            ) or self._extract_intent(context)
            entities = self._normalize_string_list(
                llm_result.get("important_entities")
            ) or self._extract_entities(context)
            normalized_from_llm = self._safe_str(
                llm_result.get("normalized_text")
            ) or normalized_text

            return {
                "success": True,
                "message": "Multilingual understanding generated successfully.",
                "detected_language": detected_language,
                "normalized_text": normalized_from_llm,
                "english_summary": english_summary,
                "extracted_intent": extracted_intent,
                "important_entities": entities,
            }

        english_summary = self._build_english_summary(context)
        extracted_intent = self._extract_intent(context)
        important_entities = self._extract_entities(context)

        return {
            "success": True,
            "message": "Multilingual understanding generated successfully.",
            "detected_language": detected.language_code,
            "normalized_text": normalized_text,
            "english_summary": english_summary,
            "extracted_intent": extracted_intent,
            "important_entities": important_entities,
        }

    def translate_text(
        self,
        text: str,
        *,
        source_language: Optional[str] = None,
        target_language: Optional[str] = None,
        context: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Context-aware translation helper for resume / job / interview text.

        Returns:
        - translated_text
        - preserved_terms
        - notes
        """
        raw_text = self._required_text(text, field_name="text")
        normalized_text = normalize_for_language_routing(raw_text)
        detected_source = normalize_language_code(
            source_language or detect_language_code(normalized_text)
        )
        target = normalize_language_code(target_language or DEFAULT_LANGUAGE)
        context_value = self._safe_str(context) or "general"

        preserved_terms = self._extract_domain_terms(normalized_text)
        notes: List[str] = []

        llm_result = self._try_llm_translation(
            text=normalized_text,
            source_language=detected_source,
            target_language=target,
            context=context_value,
        )
        if llm_result:
            translated_text = self._safe_str(llm_result.get("translated_text"))
            if translated_text:
                llm_preserved = self._normalize_string_list(
                    llm_result.get("preserved_terms")
                )
                llm_notes = self._normalize_string_list(llm_result.get("notes"))
                return {
                    "success": True,
                    "message": "Translation generated successfully.",
                    "source_language": detected_source,
                    "target_language": target,
                    "translated_text": translated_text,
                    "preserved_terms": deduplicate_preserve_order(
                        preserved_terms + llm_preserved
                    ),
                    "notes": llm_notes
                    or [
                        f"Translation was generated for {context_value} context.",
                        "Technical terms were preserved where appropriate.",
                    ],
                }

        # Deterministic fallback:
        # If same language or unsupported target, return normalized text as-is.
        if detected_source == target or not is_supported_language(target):
            notes.append("No translation was applied because the source and target languages are the same or unsupported.")
            notes.append("Normalized text was returned as-is.")
            return {
                "success": True,
                "message": "Translation fallback returned normalized text.",
                "source_language": detected_source,
                "target_language": target,
                "translated_text": normalized_text,
                "preserved_terms": preserved_terms,
                "notes": notes,
            }

        # Safe fallback when no translation model is available.
        notes.append("LLM translation was unavailable, so the original normalized text was returned.")
        notes.append("Detected technical terms were preserved for downstream processing.")
        return {
            "success": True,
            "message": "Translation fallback returned normalized text.",
            "source_language": detected_source,
            "target_language": target,
            "translated_text": normalized_text,
            "preserved_terms": preserved_terms,
            "notes": notes,
        }

    # ------------------------------------------------------------------
    # Context building
    # ------------------------------------------------------------------
    def _build_context(
        self,
        *,
        text: str,
        task: str,
        detected_language: str,
        output_language: str,
    ) -> Dict[str, Any]:
        normalized = normalize_for_language_routing(text)
        keywords = self._extract_keywords(normalized)
        domain_terms = self._extract_domain_terms(normalized)

        return {
            "text": normalized,
            "task": task,
            "detected_language": detected_language,
            "detected_language_name": get_language_name(detected_language),
            "output_language": output_language,
            "output_language_name": get_language_name(output_language),
            "keywords": keywords,
            "domain_terms": domain_terms,
            "word_count": len(self.WORD_TOKEN_PATTERN.findall(normalized)),
            "has_email": bool(self.EMAIL_PATTERN.search(normalized)),
            "has_url": bool(self.URL_PATTERN.search(normalized)),
        }

    # ------------------------------------------------------------------
    # Heuristic understanding
    # ------------------------------------------------------------------
    def _extract_intent(self, context: Dict[str, Any]) -> str:
        text = context["text"].lower()
        task = context["task"].lower()

        if self._contains_any(task, ("translate", "translation")):
            return "translation_request"
        if self._contains_any(task, ("summarize", "summary")):
            return "summarization_request"
        if self._contains_any(task, ("analyze", "analysis")) and self._contains_any(
            text, self.RESUME_SIGNALS
        ):
            return "resume_analysis_request"
        if self._contains_any(text, self.ATS_SIGNALS):
            return "ats_related_request"
        if self._contains_any(text, self.INTERVIEW_SIGNALS):
            return "interview_related_request"
        if self._contains_any(text, self.JOB_DESCRIPTION_SIGNALS):
            return "job_description_related_request"
        if self._contains_any(text, self.GITHUB_SIGNALS):
            return "github_related_request"
        if self._contains_any(text, self.RESUME_SIGNALS):
            return "resume_related_request"
        if self._contains_any(text, self.GENERIC_ACTION_SIGNALS):
            return "general_processing_request"
        return "general_understanding"

    def _build_english_summary(self, context: Dict[str, Any]) -> str:
        text = context["text"]
        intent = self._extract_intent(context)
        keywords = context["keywords"]
        domain_terms = context["domain_terms"]
        language_name = context["detected_language_name"]

        if not text.strip():
            return "No content was provided."

        if intent == "resume_related_request":
            return (
                f"The input appears to be resume-related content written in {language_name}. "
                f"It includes signals such as {', '.join(self._prettify_term(x) for x in domain_terms[:5]) or 'professional sections and technical content'}."
            )

        if intent == "resume_analysis_request":
            return (
                f"The input appears to request resume analysis in {language_name}. "
                f"Important terms include {', '.join(self._prettify_term(x) for x in keywords[:5]) or 'resume, skills, and experience'}."
            )

        if intent == "ats_related_request":
            return (
                f"The input appears related to ATS scoring or keyword alignment in {language_name}. "
                f"Relevant entities include {', '.join(self._prettify_term(x) for x in domain_terms[:5]) or 'keywords, score, and job alignment'}."
            )

        if intent == "interview_related_request":
            return (
                f"The input appears related to interview preparation or evaluation in {language_name}. "
                f"It contains signals such as {', '.join(self._prettify_term(x) for x in domain_terms[:5]) or 'questions, answers, and feedback'}."
            )

        if intent == "job_description_related_request":
            return (
                f"The input appears to be a job-description-related request in {language_name}. "
                f"Detected terms include {', '.join(self._prettify_term(x) for x in domain_terms[:5]) or 'role requirements and responsibilities'}."
            )

        if intent == "github_related_request":
            return (
                f"The input appears related to GitHub or repository analysis in {language_name}. "
                f"Detected terms include {', '.join(self._prettify_term(x) for x in domain_terms[:5]) or 'repository, README, and technologies'}."
            )

        if intent == "translation_request":
            return (
                f"The input appears to request translation or cross-language understanding in {language_name}. "
                f"The text includes entities such as {', '.join(self._prettify_term(x) for x in keywords[:5]) or 'general multilingual content'}."
            )

        summary_preview = " ".join(text.split()[:40]).strip()
        if len(text.split()) > 40:
            summary_preview += " ..."
        return (
            f"The input is written in {language_name} and appears to be general content for understanding or processing. "
            f"Preview: {summary_preview}"
        )

    def _extract_entities(self, context: Dict[str, Any]) -> List[str]:
        entities: List[str] = []

        if context["has_email"]:
            entities.append("email")

        if context["has_url"]:
            entities.append("url")

        entities.extend(context["domain_terms"][:12])
        entities.extend(context["keywords"][:12])

        return deduplicate_preserve_order(entities)[:15]

    # ------------------------------------------------------------------
    # Keyword / domain extraction
    # ------------------------------------------------------------------
    def _extract_keywords(self, text: str) -> List[str]:
        if not text:
            return []

        lowered = text.lower()

        collected = (
            self._extract_known_terms(lowered, KNOWN_LANGUAGES)
            + self._extract_known_terms(lowered, KNOWN_FRAMEWORKS)
            + self._extract_known_terms(lowered, KNOWN_DATABASES)
            + self._extract_known_terms(lowered, KNOWN_CLOUD_TOOLS)
            + self._extract_known_terms(lowered, KNOWN_DEV_TOOLS)
            + self._extract_known_terms(lowered, self.RESUME_SIGNALS)
            + self._extract_known_terms(lowered, self.JOB_DESCRIPTION_SIGNALS)
            + self._extract_known_terms(lowered, self.INTERVIEW_SIGNALS)
            + self._extract_known_terms(lowered, self.GITHUB_SIGNALS)
            + self._extract_known_terms(lowered, self.ATS_SIGNALS)
        )

        tokens = [
            token
            for token in self.WORD_TOKEN_PATTERN.findall(lowered)
            if len(token) > 2
            and token not in STOPWORDS_MINI
            and not token.isdigit()
        ]
        ranked = [token for token, _ in Counter(tokens).most_common(30)]
        collected.extend(ranked)

        return deduplicate_preserve_order(
            [normalize_skill_name(item) for item in collected if item]
        )[:25]

    def _extract_domain_terms(self, text: str) -> List[str]:
        lowered = text.lower()

        domain_terms = (
            self._extract_known_terms(lowered, KNOWN_LANGUAGES)
            + self._extract_known_terms(lowered, KNOWN_FRAMEWORKS)
            + self._extract_known_terms(lowered, KNOWN_DATABASES)
            + self._extract_known_terms(lowered, KNOWN_CLOUD_TOOLS)
            + self._extract_known_terms(lowered, KNOWN_DEV_TOOLS)
            + self._extract_known_terms(lowered, self.RESUME_SIGNALS)
            + self._extract_known_terms(lowered, self.JOB_DESCRIPTION_SIGNALS)
            + self._extract_known_terms(lowered, self.INTERVIEW_SIGNALS)
            + self._extract_known_terms(lowered, self.GITHUB_SIGNALS)
            + self._extract_known_terms(lowered, self.ATS_SIGNALS)
        )

        return deduplicate_preserve_order(domain_terms)

    def _extract_known_terms(
        self,
        text: str,
        terms: Iterable[str],
    ) -> List[str]:
        matches: List[str] = []
        padded = f" {text.lower()} "
        for term in terms:
            if re.search(self._build_term_pattern(term), padded, re.IGNORECASE):
                matches.append(normalize_skill_name(term))
        return deduplicate_preserve_order(matches)

    # ------------------------------------------------------------------
    # LLM integration
    # ------------------------------------------------------------------
    def _build_llm_client(self) -> Optional[Any]:
        if not settings.is_llm_configured:
            return None
        if LLMClient is None:
            return None
        try:
            return LLMClient()
        except Exception:
            return None

    def _try_llm_understanding(
        self,
        *,
        text: str,
        task: str,
        output_language: str,
    ) -> Optional[Dict[str, Any]]:
        if not self.llm_client:
            return None

        try:
            prompt = format_prompt(
                "multilingual_understanding",
                text=text,
                task=task,
            )

            system_prompt = (
                prompt["system"].rstrip()
                + "\n"
                + language_instruction_suffix(output_language)
            )

            raw = self.llm_client.generate_json(  # type: ignore[attr-defined]
                system_prompt=system_prompt,
                user_prompt=prompt["user"],
                temperature=0.1,
                max_tokens=1200,
            )
            return raw if isinstance(raw, dict) else None
        except Exception:
            return None

    def _try_llm_translation(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
        context: str,
    ) -> Optional[Dict[str, Any]]:
        if not self.llm_client:
            return None

        try:
            prompt = format_prompt(
                "translation_resume_context",
                text=text,
                source_language=source_language,
                target_language=target_language,
                context=context,
            )

            system_prompt = (
                prompt["system"].rstrip()
                + "\n"
                + language_instruction_suffix(target_language)
            )

            raw = self.llm_client.generate_json(  # type: ignore[attr-defined]
                system_prompt=system_prompt,
                user_prompt=prompt["user"],
                temperature=0.0,
                max_tokens=1400,
            )
            return raw if isinstance(raw, dict) else None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------
    def _required_text(self, value: Any, *, field_name: str) -> str:
        cleaned = self._safe_str(value)
        if not cleaned:
            raise ValueError(f"{field_name} is required.")
        return cleaned

    @staticmethod
    def _safe_str(value: Optional[Any]) -> str:
        return "" if value is None else str(value).strip()

    @staticmethod
    def _contains_any(text: str, values: Iterable[str]) -> bool:
        lowered = text.lower()
        return any(value.lower() in lowered for value in values)

    @staticmethod
    def _normalize_string_list(value: Any) -> List[str]:
        if not value:
            return []

        if isinstance(value, list):
            items = [str(item).strip() for item in value if str(item).strip()]
            return deduplicate_preserve_order(items)

        if isinstance(value, str):
            cleaned = value.strip()
            return [cleaned] if cleaned else []

        return []

    @staticmethod
    def _build_term_pattern(term: str) -> str:
        escaped = re.escape(term.strip())
        escaped = escaped.replace(r"\ ", r"[\s\-/]+")
        return rf"(?<!\w){escaped}(?!\w)"

    @staticmethod
    def _prettify_term(term: str) -> str:
        normalized = normalize_skill_name(term)
        special_map = {
            "aws": "AWS",
            "gcp": "GCP",
            "ci/cd": "CI/CD",
            "github": "GitHub",
            "next.js": "Next.js",
            "node.js": "Node.js",
            "postgresql": "PostgreSQL",
            "mysql": "MySQL",
            "typescript": "TypeScript",
            "javascript": "JavaScript",
            "python": "Python",
            "java": "Java",
            "jwt": "JWT",
            "jpa": "JPA",
            "ats": "ATS",
            "cv": "CV",
            "readme": "README",
            "hr": "HR",
        }
        return special_map.get(normalized, normalized.title())