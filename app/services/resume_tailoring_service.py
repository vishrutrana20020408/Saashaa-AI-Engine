# ai-engine/app/services/resume_tailoring_service.py

from __future__ import annotations

import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from app.core.config import settings
from app.core.constants import (
    ATS_SECTION_EXPERIENCE,
    ATS_SECTION_PROJECTS,
    ATS_SECTION_SKILLS,
    ATS_SECTION_SUMMARY,
    COMMON_SECTION_ALIASES,
    KNOWN_CLOUD_TOOLS,
    KNOWN_DATABASES,
    KNOWN_DEV_TOOLS,
    KNOWN_FRAMEWORKS,
    KNOWN_LANGUAGES,
    MAX_JOB_DESCRIPTION_CHARS,
    MAX_RESUME_TEXT_CHARS,
    STANDARD_TOOL_CATEGORIES,
    TOOL_CATEGORY_CLOUD,
    TOOL_CATEGORY_CONCEPTS,
    TOOL_CATEGORY_DATABASES,
    TOOL_CATEGORY_DEVOPS,
    TOOL_CATEGORY_FRAMEWORKS,
    TOOL_CATEGORY_LANGUAGES,
    TOOL_CATEGORY_LIBRARIES,
    TOOL_CATEGORY_PLATFORMS,
    TOOL_CATEGORY_TOOLS,
    TOOL_CONFIRM_NO,
    TOOL_CONFIRM_PARTIAL,
    TOOL_CONFIRM_UNKNOWN,
    TOOL_CONFIRM_YES,
    deduplicate_preserve_order,
    normalize_skill_name,
)
from app.core.prompts import format_prompt
from app.models.resume_models import (
    ResumeTailorRequest,
    ResumeTailorResponse,
    ResumeToolsExtractRequest,
    ResumeToolsExtractResponse,
    ToolKnowledgeAnswerRequest,
)
from app.services.ats_service import ATSService
from app.utils.parser import extract_resume_sections
from app.utils.text_cleanup import normalize_whitespace
from app.utils.validators import validate_non_empty_text

try:
    from app.clients.llm_client import LLMClient
except Exception:  # pragma: no cover
    LLMClient = None  # type: ignore


@dataclass
class ToolAnswerResolution:
    confirmed_tools: List[str]
    rejected_tools: List[str]
    partial_tools: List[str]
    unknown_tools: List[str]
    raw_map: Dict[str, str]


class ResumeTailoringService:
    """
    Resume tailoring service.

    Responsibilities:
    - extract tools and technologies from job descriptions
    - tailor resumes against role/job context
    - preserve truthfulness: never invent tools, experience, metrics, or projects
    - optionally use user-confirmed tool knowledge answers
    - return structured tailoring output aligned with the backend architecture
    """

    WORD_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-/]*")
    BULLET_LINE_PATTERN = re.compile(r"^\s*([-*•‣▪◦])\s+(.*)$")
    ACTION_VERB_PATTERN = re.compile(
        r"\b(built|developed|designed|implemented|led|optimized|improved|created|engineered|automated|analyzed|delivered|architected|deployed|integrated|reduced|increased|launched|managed|collaborated|owned)\b",
        re.IGNORECASE,
    )
    METRIC_PATTERN = re.compile(r"\b\d+(\.\d+)?%|\b\d+[kKmM]?\+?\b")
    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

    ROLE_TERMS: Tuple[str, ...] = (
        "software engineer",
        "software developer",
        "backend developer",
        "frontend developer",
        "full stack developer",
        "full stack engineer",
        "data analyst",
        "data scientist",
        "machine learning engineer",
        "ai engineer",
        "devops engineer",
        "cloud engineer",
        "cybersecurity analyst",
        "security engineer",
        "qa engineer",
        "test engineer",
        "product manager",
        "business analyst",
    )

    CONCEPT_TERMS: Tuple[str, ...] = (
        "rest api",
        "microservices",
        "distributed systems",
        "system design",
        "unit testing",
        "integration testing",
        "ci/cd",
        "agile",
        "scrum",
        "problem solving",
        "debugging",
        "api development",
        "backend development",
        "frontend development",
        "full stack",
        "authentication",
        "authorization",
        "security",
        "database design",
        "cloud infrastructure",
        "data structures",
        "algorithms",
        "object oriented programming",
        "machine learning",
        "deep learning",
    )

    PLATFORM_TERMS: Tuple[str, ...] = (
        "linux",
        "aws",
        "azure",
        "gcp",
        "docker",
        "kubernetes",
        "terraform",
        "s3",
        "ec2",
        "github actions",
        "gitlab ci",
    )

    def __init__(self) -> None:
        self.llm_client = self._build_llm_client()
        self.ats_service = ATSService()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def extract_tools_from_job_description(
        self,
        request: ResumeToolsExtractRequest,
    ) -> ResumeToolsExtractResponse:
        """
        Extract tools, frameworks, platforms, and concepts from a job description.
        """
        job_description = self._prepare_job_description(request.job_description)
        extracted = self._extract_structured_job_tools(job_description)

        llm_result = self._try_llm_tool_extraction(job_description=job_description)
        if llm_result:
            extracted = self._merge_extracted_tool_payloads(extracted, llm_result)

        return ResumeToolsExtractResponse(
            success=True,
            message="Tools extracted successfully.",
            tools=extracted.get(TOOL_CATEGORY_TOOLS, []),
            frameworks=extracted.get(TOOL_CATEGORY_FRAMEWORKS, []),
            languages=extracted.get(TOOL_CATEGORY_LANGUAGES, []),
            platforms=extracted.get(TOOL_CATEGORY_PLATFORMS, []),
            databases=extracted.get(TOOL_CATEGORY_DATABASES, []),
            cloud=extracted.get(TOOL_CATEGORY_CLOUD, []),
            concepts=extracted.get(TOOL_CATEGORY_CONCEPTS, []),
            required_items=extracted.get("required_items", []),
            optional_items=extracted.get("optional_items", []),
            normalized_keywords=extracted.get("normalized_keywords", []),
            summary=extracted.get("summary", "Job tools extracted successfully."),
        )

    def tailor_resume(self, request: ResumeTailorRequest) -> ResumeTailorResponse:
        """
        Tailor a resume to a job description using only evidence from:
        - existing resume
        - explicit job description
        - optional target keywords
        - optional known_tools provided in request
        """
        payload = self._extract_request_payload(request)

        resume_text = self._prepare_resume_text(payload["resume_text"])
        job_description = self._prepare_job_description(payload["job_description"])
        job_title = self._safe_str(payload.get("job_title"))
        company_name = self._safe_str(payload.get("company_name"))
        target_keywords = self._normalize_keywords(payload.get("target_keywords"))
        known_tools = self._normalize_keywords(payload.get("known_tools"))
        constraints = self._safe_str(payload.get("constraints"))

        extracted_job_tools = self._extract_structured_job_tools(job_description)
        allowed_tool_set = self._build_allowed_tool_set(
            resume_text=resume_text,
            known_tools=known_tools,
            confirmed_tools=[],
        )

        tailoring_result = self._heuristic_tailor(
            resume_text=resume_text,
            job_description=job_description,
            job_title=job_title,
            company_name=company_name,
            target_keywords=target_keywords,
            allowed_tool_set=allowed_tool_set,
            extracted_job_tools=extracted_job_tools,
            constraints=constraints,
        )

        llm_result = self._try_llm_tailoring(
            resume_text=resume_text,
            job_description=job_description,
            job_title=job_title,
            company_name=company_name,
            target_keywords=target_keywords,
            known_tools=sorted(allowed_tool_set),
            constraints=constraints,
        )
        if llm_result:
            tailoring_result = self._merge_tailoring_result_with_llm(
                base_result=tailoring_result,
                llm_result=llm_result,
                allowed_tool_set=allowed_tool_set,
            )

        return ResumeTailorResponse(
            success=True,
            message="Resume tailored successfully.",
            tailored_resume_text=tailoring_result["tailored_resume_text"],
            summary=tailoring_result["summary"],
            applied_changes=tailoring_result["applied_changes"],
            matched_keywords=tailoring_result["matched_keywords"],
            missing_keywords=tailoring_result["still_missing_keywords"],
            ats_score_before=tailoring_result["ats_score_before"],
            ats_score_after=tailoring_result["ats_score_after"],
            suggestions=tailoring_result["suggestions"],
        )

    def tailor_resume_with_tool_answers(
        self,
        request: ToolKnowledgeAnswerRequest,
    ) -> ResumeTailorResponse:
        """
        Tailor resume using explicit user-confirmed tool answers.
        """
        payload = self._extract_request_payload(request)

        resume_text = self._prepare_resume_text(payload["resume_text"])
        job_description = self._prepare_job_description(payload["job_description"])
        job_title = self._safe_str(payload.get("job_title"))
        company_name = self._safe_str(payload.get("company_name"))
        detected_tools = self._normalize_keywords(payload.get("detected_tools"))
        tool_answers = payload.get("tool_answers") or payload.get("answers") or {}
        target_keywords = self._normalize_keywords(payload.get("target_keywords"))

        tool_resolution = self._resolve_tool_answers(
            detected_tools=detected_tools,
            tool_answers=tool_answers,
        )

        allowed_tool_set = self._build_allowed_tool_set(
            resume_text=resume_text,
            known_tools=[],
            confirmed_tools=tool_resolution.confirmed_tools + tool_resolution.partial_tools,
        )

        extracted_job_tools = self._extract_structured_job_tools(job_description)
        tailoring_result = self._heuristic_tailor(
            resume_text=resume_text,
            job_description=job_description,
            job_title=job_title,
            company_name=company_name,
            target_keywords=target_keywords,
            allowed_tool_set=allowed_tool_set,
            extracted_job_tools=extracted_job_tools,
            constraints="Use only explicitly confirmed or already-evidenced tools.",
        )

        llm_result = self._try_llm_tailoring_with_tool_answers(
            resume_text=resume_text,
            job_description=job_description,
            job_title=job_title,
            company_name=company_name,
            detected_tools=detected_tools,
            tool_answers=tool_answers,
        )
        if llm_result:
            tailoring_result = self._merge_tailoring_result_with_llm(
                base_result=tailoring_result,
                llm_result=llm_result,
                allowed_tool_set=allowed_tool_set,
            )

        excluded_tools = deduplicate_preserve_order(
            tool_resolution.rejected_tools + tool_resolution.unknown_tools
        )

        # enrich suggestions with explicit tool-safety notes
        suggestions = deduplicate_preserve_order(
            tailoring_result["suggestions"]
            + (
                [
                    f"Do not add unsupported tools such as {', '.join(excluded_tools[:5])} unless the resume is updated with truthful evidence."
                ]
                if excluded_tools
                else []
            )
        )[: settings.ATS_MAX_SUGGESTIONS]

        applied_changes = deduplicate_preserve_order(
            tailoring_result["applied_changes"]
            + (
                [f"Used user-confirmed tools: {', '.join(tool_resolution.confirmed_tools[:6])}."]
                if tool_resolution.confirmed_tools
                else []
            )
            + (
                [f"Excluded unconfirmed or rejected tools: {', '.join(excluded_tools[:6])}."]
                if excluded_tools
                else []
            )
        )

        return ResumeTailorResponse(
            success=True,
            message="Resume tailored successfully using tool answers.",
            tailored_resume_text=tailoring_result["tailored_resume_text"],
            summary=tailoring_result["summary"],
            applied_changes=applied_changes,
            matched_keywords=tailoring_result["matched_keywords"],
            missing_keywords=tailoring_result["still_missing_keywords"],
            ats_score_before=tailoring_result["ats_score_before"],
            ats_score_after=tailoring_result["ats_score_after"],
            suggestions=suggestions,
        )

    # ------------------------------------------------------------------
    # Request helpers
    # ------------------------------------------------------------------
    def _extract_request_payload(self, request: Any) -> Dict[str, Any]:
        """
        Tolerant payload extractor supporting:
        - Pydantic model objects
        - dataclass-like objects
        - plain dictionaries
        """
        if request is None:
            raise ValueError("Request payload is required.")

        if isinstance(request, dict):
            return deepcopy(request)

        if hasattr(request, "model_dump"):
            return deepcopy(request.model_dump())

        if hasattr(request, "dict"):
            return deepcopy(request.dict())  # type: ignore[call-arg]

        if hasattr(request, "__dict__"):
            return deepcopy(vars(request))

        raise ValueError("Unsupported request payload type.")

    def _prepare_resume_text(self, value: Optional[str]) -> str:
        validate_non_empty_text(value, field_name="resume_text")
        text = normalize_whitespace(str(value))
        if len(text) > MAX_RESUME_TEXT_CHARS:
            raise ValueError(
                f"resume_text exceeds maximum length of {MAX_RESUME_TEXT_CHARS} characters."
            )
        return text

    def _prepare_job_description(self, value: Optional[str]) -> str:
        validate_non_empty_text(value, field_name="job_description")
        text = normalize_whitespace(str(value))
        if len(text) > MAX_JOB_DESCRIPTION_CHARS:
            raise ValueError(
                f"job_description exceeds maximum length of {MAX_JOB_DESCRIPTION_CHARS} characters."
            )
        return text

    @staticmethod
    def _safe_str(value: Optional[Any]) -> str:
        return "" if value is None else str(value).strip()

    def _normalize_keywords(self, values: Optional[Iterable[Any]]) -> List[str]:
        if not values:
            return []
        normalized: List[str] = []
        for item in values:
            cleaned = normalize_skill_name(str(item))
            if cleaned:
                normalized.append(cleaned)
        return deduplicate_preserve_order(normalized)

    # ------------------------------------------------------------------
    # Tool extraction
    # ------------------------------------------------------------------
    def _extract_structured_job_tools(self, job_description: str) -> Dict[str, Any]:
        text = job_description.lower()

        languages = self._extract_known_terms(text, KNOWN_LANGUAGES)
        frameworks = self._extract_known_terms(text, KNOWN_FRAMEWORKS)
        databases = self._extract_known_terms(text, KNOWN_DATABASES)
        cloud = self._extract_known_terms(text, KNOWN_CLOUD_TOOLS)
        tools = self._extract_known_terms(text, KNOWN_DEV_TOOLS)
        platforms = self._extract_known_terms(text, self.PLATFORM_TERMS)
        concepts = self._extract_known_terms(text, self.CONCEPT_TERMS)
        libraries = self._extract_libraries(text)
        devops = self._extract_devops_terms(text)

        required_items = self._extract_required_items(job_description)
        optional_items = self._extract_optional_items(job_description)

        normalized_keywords = deduplicate_preserve_order(
            languages
            + frameworks
            + databases
            + cloud
            + tools
            + platforms
            + concepts
            + libraries
            + devops
        )[: settings.ATS_MAX_KEYWORDS]

        summary = (
            f"Extracted {len(normalized_keywords)} job-relevant technologies and concepts."
            if normalized_keywords
            else "No strong tool signals were extracted from the job description."
        )

        return {
            TOOL_CATEGORY_LANGUAGES: languages,
            TOOL_CATEGORY_FRAMEWORKS: frameworks,
            TOOL_CATEGORY_DATABASES: databases,
            TOOL_CATEGORY_CLOUD: cloud,
            TOOL_CATEGORY_TOOLS: tools,
            TOOL_CATEGORY_PLATFORMS: platforms,
            TOOL_CATEGORY_CONCEPTS: concepts,
            TOOL_CATEGORY_LIBRARIES: libraries,
            TOOL_CATEGORY_DEVOPS: devops,
            "required_items": required_items,
            "optional_items": optional_items,
            "normalized_keywords": normalized_keywords,
            "summary": summary,
        }

    def _extract_known_terms(self, text: str, known_terms: Iterable[str]) -> List[str]:
        matches: List[str] = []
        padded_text = f" {text.lower()} "
        for term in known_terms:
            if re.search(self._build_term_pattern(term), padded_text, re.IGNORECASE):
                matches.append(normalize_skill_name(term))
        return deduplicate_preserve_order(matches)

    def _extract_libraries(self, text: str) -> List[str]:
        library_terms = [
            "pandas",
            "numpy",
            "matplotlib",
            "scikit-learn",
            "seaborn",
            "hibernate",
            "jpa",
            "redux",
            "tailwind",
            "bootstrap",
            "monaco",
            "framer motion",
            "jwt",
        ]
        return self._extract_known_terms(text, library_terms)

    def _extract_devops_terms(self, text: str) -> List[str]:
        devops_terms = [
            "docker",
            "kubernetes",
            "terraform",
            "jenkins",
            "github actions",
            "gitlab ci",
            "ci/cd",
            "monitoring",
            "observability",
            "deployment",
            "containerization",
        ]
        return self._extract_known_terms(text, devops_terms)

    def _extract_required_items(self, job_description: str) -> List[str]:
        lines = [line.strip() for line in job_description.splitlines() if line.strip()]
        required_keywords = ("required", "must have", "mandatory", "need to have", "essential")
        items: List[str] = []

        for line in lines:
            lowered = line.lower()
            if any(keyword in lowered for keyword in required_keywords):
                items.extend(self._extract_compact_terms_from_line(line))

        return deduplicate_preserve_order(items)[:20]

    def _extract_optional_items(self, job_description: str) -> List[str]:
        lines = [line.strip() for line in job_description.splitlines() if line.strip()]
        optional_keywords = ("preferred", "nice to have", "good to have", "plus", "bonus")
        items: List[str] = []

        for line in lines:
            lowered = line.lower()
            if any(keyword in lowered for keyword in optional_keywords):
                items.extend(self._extract_compact_terms_from_line(line))

        return deduplicate_preserve_order(items)[:20]

    def _extract_compact_terms_from_line(self, line: str) -> List[str]:
        tokens = [
            token
            for token in self.WORD_TOKEN_PATTERN.findall(line.lower())
            if len(token) > 2
        ]
        ranked = [token for token, _ in Counter(tokens).most_common(10)]
        return deduplicate_preserve_order([normalize_skill_name(token) for token in ranked])

    # ------------------------------------------------------------------
    # Tool answers resolution
    # ------------------------------------------------------------------
    def _resolve_tool_answers(
        self,
        *,
        detected_tools: List[str],
        tool_answers: Any,
    ) -> ToolAnswerResolution:
        normalized_detected = self._normalize_keywords(detected_tools)

        answer_map: Dict[str, str] = {}

        if isinstance(tool_answers, dict):
            for key, value in tool_answers.items():
                normalized_key = normalize_skill_name(str(key))
                normalized_value = self._normalize_tool_answer_value(value)
                if normalized_key:
                    answer_map[normalized_key] = normalized_value
        elif isinstance(tool_answers, list):
            for item in tool_answers:
                if isinstance(item, dict):
                    tool_name = normalize_skill_name(
                        str(item.get("tool") or item.get("name") or "")
                    )
                    answer_value = self._normalize_tool_answer_value(
                        item.get("answer") or item.get("status") or item.get("value")
                    )
                    if tool_name:
                        answer_map[tool_name] = answer_value

        confirmed_tools: List[str] = []
        rejected_tools: List[str] = []
        partial_tools: List[str] = []
        unknown_tools: List[str] = []

        for tool in normalized_detected:
            value = answer_map.get(tool, TOOL_CONFIRM_UNKNOWN)
            if value == TOOL_CONFIRM_YES:
                confirmed_tools.append(tool)
            elif value == TOOL_CONFIRM_NO:
                rejected_tools.append(tool)
            elif value == TOOL_CONFIRM_PARTIAL:
                partial_tools.append(tool)
            else:
                unknown_tools.append(tool)

        return ToolAnswerResolution(
            confirmed_tools=deduplicate_preserve_order(confirmed_tools),
            rejected_tools=deduplicate_preserve_order(rejected_tools),
            partial_tools=deduplicate_preserve_order(partial_tools),
            unknown_tools=deduplicate_preserve_order(unknown_tools),
            raw_map=answer_map,
        )

    def _normalize_tool_answer_value(self, value: Any) -> str:
        if value is None:
            return TOOL_CONFIRM_UNKNOWN

        if isinstance(value, bool):
            return TOOL_CONFIRM_YES if value else TOOL_CONFIRM_NO

        cleaned = str(value).strip().lower()

        if cleaned in {"yes", "y", "true", "known", "know", "have used", "used"}:
            return TOOL_CONFIRM_YES
        if cleaned in {"no", "n", "false", "dont know", "don't know", "never used"}:
            return TOOL_CONFIRM_NO
        if cleaned in {"partial", "somewhat", "basic", "familiar"}:
            return TOOL_CONFIRM_PARTIAL
        return TOOL_CONFIRM_UNKNOWN

    # ------------------------------------------------------------------
    # Tailoring engine
    # ------------------------------------------------------------------
    def _heuristic_tailor(
        self,
        *,
        resume_text: str,
        job_description: str,
        job_title: str,
        company_name: str,
        target_keywords: List[str],
        allowed_tool_set: Set[str],
        extracted_job_tools: Dict[str, Any],
        constraints: str,
    ) -> Dict[str, Any]:
        before_score = self._compute_ats_score(
            resume_text=resume_text,
            job_description=job_description,
            job_title=job_title,
            target_keywords=target_keywords,
        )

        sections = self._extract_sections(resume_text)
        original_sections = deepcopy(sections)

        jd_keywords = deduplicate_preserve_order(
            extracted_job_tools.get("normalized_keywords", []) + target_keywords
        )

        matched_keywords_before, missing_keywords_before = self._compute_keyword_match(
            resume_text=resume_text,
            jd_keywords=jd_keywords,
        )

        applied_changes: List[str] = []

        # Tailor summary
        updated_summary, summary_changed = self._tailor_summary(
            current_summary=sections.get(ATS_SECTION_SUMMARY, ""),
            job_title=job_title,
            company_name=company_name,
            jd_keywords=jd_keywords,
            allowed_tool_set=allowed_tool_set,
            resume_text=resume_text,
        )
        if summary_changed:
            sections[ATS_SECTION_SUMMARY] = updated_summary
            applied_changes.append(
                "Refined the professional summary to better align with the target role."
            )

        # Tailor skills
        updated_skills, skills_changed, added_skills = self._tailor_skills_section(
            current_skills=sections.get(ATS_SECTION_SKILLS, ""),
            jd_keywords=jd_keywords,
            allowed_tool_set=allowed_tool_set,
            resume_text=resume_text,
        )
        if skills_changed:
            sections[ATS_SECTION_SKILLS] = updated_skills
            applied_changes.append(
                "Reorganized the skills section to emphasize role-relevant and already-supported technologies."
            )
        if added_skills:
            applied_changes.append(
                f"Surfaced relevant supported skills: {', '.join(added_skills[:6])}."
            )

        # Tailor experience bullets
        updated_experience, experience_changes = self._tailor_bullet_section(
            section_name=ATS_SECTION_EXPERIENCE,
            current_text=sections.get(ATS_SECTION_EXPERIENCE, ""),
            jd_keywords=jd_keywords,
            allowed_tool_set=allowed_tool_set,
        )
        if experience_changes:
            sections[ATS_SECTION_EXPERIENCE] = updated_experience
            applied_changes.extend(experience_changes)

        # Tailor projects bullets
        updated_projects, project_changes = self._tailor_bullet_section(
            section_name=ATS_SECTION_PROJECTS,
            current_text=sections.get(ATS_SECTION_PROJECTS, ""),
            jd_keywords=jd_keywords,
            allowed_tool_set=allowed_tool_set,
        )
        if project_changes:
            sections[ATS_SECTION_PROJECTS] = updated_projects
            applied_changes.extend(project_changes)

        tailored_resume_text = self._rebuild_resume_text(
            original_resume=resume_text,
            original_sections=original_sections,
            updated_sections=sections,
        )

        matched_keywords_after, missing_keywords_after = self._compute_keyword_match(
            resume_text=tailored_resume_text,
            jd_keywords=jd_keywords,
        )

        after_score = self._compute_ats_score(
            resume_text=tailored_resume_text,
            job_description=job_description,
            job_title=job_title,
            target_keywords=target_keywords,
        )

        suggestions = self._build_tailoring_suggestions(
            matched_keywords=matched_keywords_after,
            missing_keywords=missing_keywords_after,
            job_title=job_title,
            constraints=constraints,
            allowed_tool_set=allowed_tool_set,
        )

        summary = self._build_tailoring_summary(
            job_title=job_title,
            company_name=company_name,
            before_score=before_score,
            after_score=after_score,
            matched_keywords=matched_keywords_after,
            missing_keywords=missing_keywords_after,
        )

        return {
            "tailored_resume_text": tailored_resume_text,
            "summary": summary,
            "applied_changes": deduplicate_preserve_order(applied_changes),
            "matched_keywords": matched_keywords_after,
            "still_missing_keywords": missing_keywords_after,
            "ats_score_before": before_score,
            "ats_score_after": after_score,
            "suggestions": suggestions,
        }

    def _build_allowed_tool_set(
        self,
        *,
        resume_text: str,
        known_tools: List[str],
        confirmed_tools: List[str],
    ) -> Set[str]:
        resume_evidenced = set(self._extract_resume_evidenced_tools(resume_text))
        known = set(self._normalize_keywords(known_tools))
        confirmed = set(self._normalize_keywords(confirmed_tools))
        return resume_evidenced | known | confirmed

    def _extract_resume_evidenced_tools(self, resume_text: str) -> List[str]:
        text = resume_text.lower()
        collected = (
            self._extract_known_terms(text, KNOWN_LANGUAGES)
            + self._extract_known_terms(text, KNOWN_FRAMEWORKS)
            + self._extract_known_terms(text, KNOWN_DATABASES)
            + self._extract_known_terms(text, KNOWN_CLOUD_TOOLS)
            + self._extract_known_terms(text, KNOWN_DEV_TOOLS)
            + self._extract_known_terms(text, self.CONCEPT_TERMS)
            + self._extract_known_terms(text, self.PLATFORM_TERMS)
        )
        return deduplicate_preserve_order(collected)

    def _extract_sections(self, resume_text: str) -> Dict[str, str]:
        try:
            extracted = extract_resume_sections(resume_text)
            if isinstance(extracted, dict) and extracted:
                cleaned = {
                    self._normalize_section_name(str(key)): normalize_whitespace(str(value))
                    for key, value in extracted.items()
                    if str(value).strip()
                }
                if cleaned:
                    return cleaned
        except Exception:
            pass

        return self._fallback_extract_sections(resume_text)

    def _fallback_extract_sections(self, resume_text: str) -> Dict[str, str]:
        lines = [line.rstrip() for line in resume_text.splitlines()]
        sections: Dict[str, List[str]] = {}
        current_section = ATS_SECTION_SUMMARY

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue

            heading = self._looks_like_section_heading(line)
            if heading:
                current_section = heading
                sections.setdefault(current_section, [])
                continue

            sections.setdefault(current_section, []).append(line)

        return {
            section: normalize_whitespace("\n".join(content))
            for section, content in sections.items()
            if content
        }

    def _looks_like_section_heading(self, line: str) -> Optional[str]:
        cleaned = re.sub(r"[:\-\|]+$", "", line.strip()).lower()
        if not cleaned or len(cleaned) > 40:
            return None
        if cleaned in COMMON_SECTION_ALIASES:
            return COMMON_SECTION_ALIASES[cleaned]

        alpha_chars = sum(1 for ch in line if ch.isalpha())
        uppercase_chars = sum(1 for ch in line if ch.isupper())
        uppercase_ratio = uppercase_chars / max(1, alpha_chars)

        if uppercase_ratio > 0.75 and 1 <= len(cleaned.split()) <= 4:
            return self._normalize_section_name(cleaned)
        return None

    @staticmethod
    def _normalize_section_name(name: str) -> str:
        cleaned = name.strip().lower()
        return COMMON_SECTION_ALIASES.get(cleaned, cleaned)

    def _tailor_summary(
        self,
        *,
        current_summary: str,
        job_title: str,
        company_name: str,
        jd_keywords: List[str],
        allowed_tool_set: Set[str],
        resume_text: str,
    ) -> Tuple[str, bool]:
        supported_keywords = [
            keyword for keyword in jd_keywords if normalize_skill_name(keyword) in allowed_tool_set
        ]
        supported_keywords = deduplicate_preserve_order(supported_keywords)[:5]

        role_fragment = job_title.strip() if job_title else "software-focused"
        company_fragment = f" targeting {company_name}" if company_name else ""

        generated_summary = (
            f"Results-oriented candidate with hands-on experience in {', '.join(supported_keywords[:3])}."
            if supported_keywords
            else f"Results-oriented candidate with practical experience in software development and project execution."
        )

        if current_summary:
            summary = current_summary
            if supported_keywords:
                additions = [
                    keyword
                    for keyword in supported_keywords
                    if not re.search(self._build_term_pattern(keyword), summary.lower(), re.IGNORECASE)
                ]
                if additions:
                    summary = summary.rstrip(". ") + f". Strong exposure to {', '.join(additions[:3])}."
            if job_title and job_title.lower() not in summary.lower():
                summary = summary.rstrip(". ") + f". Targeting {role_fragment} opportunities{company_fragment}."
            return normalize_whitespace(summary), True

        return (
            f"{generated_summary} Positioned for {role_fragment} roles{company_fragment}, with emphasis on truthful, ATS-friendly presentation."
        ), True

    def _tailor_skills_section(
        self,
        *,
        current_skills: str,
        jd_keywords: List[str],
        allowed_tool_set: Set[str],
        resume_text: str,
    ) -> Tuple[str, bool, List[str]]:
        evidenced_tools = self._extract_resume_evidenced_tools(resume_text)
        current_tokens = self._extract_compact_terms_from_line(current_skills) if current_skills else []
        current_set = {normalize_skill_name(item) for item in current_tokens}
        supported_priority = [
            keyword
            for keyword in jd_keywords
            if normalize_skill_name(keyword) in allowed_tool_set
        ]

        additions = [
            keyword
            for keyword in supported_priority
            if normalize_skill_name(keyword) not in current_set
        ]

        final_skills = deduplicate_preserve_order(
            list(current_set) + evidenced_tools + additions
        )

        if not final_skills:
            return current_skills, False, []

        categorized = self._categorize_tools(final_skills)
        rebuilt = self._format_skills_section(categorized)

        changed = normalize_whitespace(rebuilt) != normalize_whitespace(current_skills or "")
        return rebuilt, changed, additions[:10]

    def _categorize_tools(self, tools: List[str]) -> Dict[str, List[str]]:
        normalized_tools = self._normalize_keywords(tools)

        categories: Dict[str, List[str]] = {category: [] for category in STANDARD_TOOL_CATEGORIES}
        for tool in normalized_tools:
            if tool in {normalize_skill_name(item) for item in KNOWN_LANGUAGES}:
                categories[TOOL_CATEGORY_LANGUAGES].append(tool)
            elif tool in {normalize_skill_name(item) for item in KNOWN_FRAMEWORKS}:
                categories[TOOL_CATEGORY_FRAMEWORKS].append(tool)
            elif tool in {normalize_skill_name(item) for item in KNOWN_DATABASES}:
                categories[TOOL_CATEGORY_DATABASES].append(tool)
            elif tool in {normalize_skill_name(item) for item in KNOWN_CLOUD_TOOLS}:
                categories[TOOL_CATEGORY_CLOUD].append(tool)
            elif tool in {normalize_skill_name(item) for item in KNOWN_DEV_TOOLS}:
                categories[TOOL_CATEGORY_TOOLS].append(tool)
            elif tool in {normalize_skill_name(item) for item in self.CONCEPT_TERMS}:
                categories[TOOL_CATEGORY_CONCEPTS].append(tool)
            elif tool in {normalize_skill_name(item) for item in self.PLATFORM_TERMS}:
                categories[TOOL_CATEGORY_PLATFORMS].append(tool)
            elif tool in {"pandas", "numpy", "matplotlib", "scikit-learn", "hibernate", "jpa", "redux", "tailwind"}:
                categories[TOOL_CATEGORY_LIBRARIES].append(tool)
            elif tool in {"docker", "kubernetes", "terraform", "jenkins", "github actions", "ci/cd"}:
                categories[TOOL_CATEGORY_DEVOPS].append(tool)
            else:
                categories[TOOL_CATEGORY_TOOLS].append(tool)

        return {
            key: deduplicate_preserve_order(value)
            for key, value in categories.items()
            if value
        }

    def _format_skills_section(self, categories: Dict[str, List[str]]) -> str:
        label_map = {
            TOOL_CATEGORY_LANGUAGES: "Languages",
            TOOL_CATEGORY_FRAMEWORKS: "Frameworks",
            TOOL_CATEGORY_LIBRARIES: "Libraries",
            TOOL_CATEGORY_DATABASES: "Databases",
            TOOL_CATEGORY_CLOUD: "Cloud",
            TOOL_CATEGORY_DEVOPS: "DevOps",
            TOOL_CATEGORY_PLATFORMS: "Platforms",
            TOOL_CATEGORY_TOOLS: "Tools",
            TOOL_CATEGORY_CONCEPTS: "Concepts",
        }

        ordered_categories = [
            TOOL_CATEGORY_LANGUAGES,
            TOOL_CATEGORY_FRAMEWORKS,
            TOOL_CATEGORY_LIBRARIES,
            TOOL_CATEGORY_DATABASES,
            TOOL_CATEGORY_CLOUD,
            TOOL_CATEGORY_DEVOPS,
            TOOL_CATEGORY_PLATFORMS,
            TOOL_CATEGORY_TOOLS,
            TOOL_CATEGORY_CONCEPTS,
        ]

        lines: List[str] = []
        for category in ordered_categories:
            values = categories.get(category, [])
            if values:
                pretty_values = ", ".join(self._prettify_skill(value) for value in values)
                lines.append(f"{label_map[category]}: {pretty_values}")

        return "\n".join(lines).strip()

    def _tailor_bullet_section(
        self,
        *,
        section_name: str,
        current_text: str,
        jd_keywords: List[str],
        allowed_tool_set: Set[str],
    ) -> Tuple[str, List[str]]:
        if not current_text:
            return current_text, []

        lines = current_text.splitlines()
        updated_lines: List[str] = []
        changes: List[str] = []

        priority_keywords = [
            keyword
            for keyword in jd_keywords
            if normalize_skill_name(keyword) in allowed_tool_set
        ][:12]

        improved_count = 0

        for line in lines:
            stripped = line.strip()
            if not stripped:
                updated_lines.append(line)
                continue

            match = self.BULLET_LINE_PATTERN.match(stripped)
            if not match:
                updated_lines.append(line)
                continue

            bullet_prefix, bullet_text = match.groups()
            improved_bullet = self._improve_bullet_line(
                bullet_text=bullet_text,
                priority_keywords=priority_keywords,
                allowed_tool_set=allowed_tool_set,
            )

            if improved_bullet != bullet_text:
                improved_count += 1
            updated_lines.append(f"{bullet_prefix} {improved_bullet}")

        if improved_count > 0:
            readable_name = "experience" if section_name == ATS_SECTION_EXPERIENCE else "projects"
            changes.append(
                f"Strengthened {readable_name} bullets with clearer action-oriented and role-relevant phrasing."
            )

        return "\n".join(updated_lines), changes

    def _improve_bullet_line(
        self,
        *,
        bullet_text: str,
        priority_keywords: List[str],
        allowed_tool_set: Set[str],
    ) -> str:
        text = normalize_whitespace(bullet_text)

        # strengthen weak starting verbs if possible
        weak_prefix_replacements = {
            "worked on": "Developed",
            "responsible for": "Managed",
            "helped": "Contributed to",
            "used": "Applied",
            "did": "Executed",
            "involved in": "Contributed to",
            "assisted": "Supported",
            "handled": "Managed",
        }

        lowered = text.lower()
        for weak_prefix, replacement in weak_prefix_replacements.items():
            if lowered.startswith(weak_prefix):
                text = replacement + text[len(weak_prefix):]
                break

        if not self.ACTION_VERB_PATTERN.search(text):
            text = self._capitalize_sentence(f"Implemented {text[0].lower() + text[1:]}" if text else text)

        # only highlight already-supported relevant keywords that are absent
        missing_supported_keywords = [
            keyword
            for keyword in priority_keywords
            if not re.search(self._build_term_pattern(keyword), text.lower(), re.IGNORECASE)
        ]

        if missing_supported_keywords:
            best_keyword = normalize_skill_name(missing_supported_keywords[0])
            if best_keyword in allowed_tool_set:
                if " using " not in text.lower() and " with " not in text.lower():
                    text = text.rstrip(". ") + f" using {self._prettify_skill(best_keyword)}."

        # keep concise
        text = re.sub(r"\s+\.", ".", text).strip()
        return text

    def _rebuild_resume_text(
        self,
        *,
        original_resume: str,
        original_sections: Dict[str, str],
        updated_sections: Dict[str, str],
    ) -> str:
        """
        Reconstructs a readable tailored resume from detected sections.
        If section reconstruction is weak, falls back to the updated sections only.
        """
        if not updated_sections:
            return original_resume

        ordered_preference = [
            "contact",
            ATS_SECTION_SUMMARY,
            ATS_SECTION_SKILLS,
            ATS_SECTION_EXPERIENCE,
            ATS_SECTION_PROJECTS,
            "education",
            "certifications",
            "achievements",
        ]

        all_sections = deepcopy(updated_sections)
        remaining = [
            section for section in all_sections.keys() if section not in ordered_preference
        ]

        ordered_sections = ordered_preference + remaining

        heading_map = {
            "contact": "CONTACT",
            ATS_SECTION_SUMMARY: "SUMMARY",
            ATS_SECTION_SKILLS: "SKILLS",
            ATS_SECTION_EXPERIENCE: "EXPERIENCE",
            ATS_SECTION_PROJECTS: "PROJECTS",
            "education": "EDUCATION",
            "certifications": "CERTIFICATIONS",
            "achievements": "ACHIEVEMENTS",
        }

        blocks: List[str] = []
        for section in ordered_sections:
            content = normalize_whitespace(all_sections.get(section, ""))
            if not content:
                continue

            if section == "contact":
                blocks.append(content)
                continue

            heading = heading_map.get(section, section.upper())
            blocks.append(f"{heading}\n{content}")

        rebuilt = "\n\n".join(blocks).strip()
        return rebuilt or original_resume

    # ------------------------------------------------------------------
    # ATS + keyword helpers
    # ------------------------------------------------------------------
    def _compute_ats_score(
        self,
        *,
        resume_text: str,
        job_description: str,
        job_title: str,
        target_keywords: List[str],
    ) -> int:
        request_payload = {
            "resume_text": resume_text,
            "job_description": job_description,
            "job_title": job_title,
            "target_keywords": target_keywords,
        }
        try:
            response = self.ats_service.score_resume(ATSServiceRequestAdapter(request_payload))
            return int(getattr(response, "ats_score", 0))
        except Exception:
            return 0

    def _compute_keyword_match(
        self,
        *,
        resume_text: str,
        jd_keywords: List[str],
    ) -> Tuple[List[str], List[str]]:
        resume_lower = resume_text.lower()
        matched: List[str] = []
        missing: List[str] = []

        for keyword in deduplicate_preserve_order(jd_keywords):
            if re.search(self._build_term_pattern(keyword), resume_lower, re.IGNORECASE):
                matched.append(normalize_skill_name(keyword))
            else:
                missing.append(normalize_skill_name(keyword))

        return deduplicate_preserve_order(matched), deduplicate_preserve_order(missing)

    def _build_tailoring_summary(
        self,
        *,
        job_title: str,
        company_name: str,
        before_score: int,
        after_score: int,
        matched_keywords: List[str],
        missing_keywords: List[str],
    ) -> str:
        role_fragment = f" for the {job_title} role" if job_title else ""
        company_fragment = f" at {company_name}" if company_name else ""

        if matched_keywords:
            matches_preview = ", ".join(self._prettify_skill(item) for item in matched_keywords[:4])
            return (
                f"The resume was tailored{role_fragment}{company_fragment} by strengthening supported keyword alignment and presentation. "
                f"Estimated ATS score changed from {before_score} to {after_score}. "
                f"Clear matches now include {matches_preview}."
            )

        if missing_keywords:
            missing_preview = ", ".join(self._prettify_skill(item) for item in missing_keywords[:4])
            return (
                f"The resume was tailored{role_fragment}{company_fragment} with a focus on structure and truthful relevance. "
                f"Estimated ATS score changed from {before_score} to {after_score}, though gaps remain around {missing_preview}."
            )

        return (
            f"The resume was tailored{role_fragment}{company_fragment} with improvements to structure, emphasis, and ATS readability. "
            f"Estimated ATS score changed from {before_score} to {after_score}."
        )

    def _build_tailoring_suggestions(
        self,
        *,
        matched_keywords: List[str],
        missing_keywords: List[str],
        job_title: str,
        constraints: str,
        allowed_tool_set: Set[str],
    ) -> List[str]:
        suggestions: List[str] = []

        if missing_keywords:
            suggestions.append(
                f"Where truthful, strengthen evidence around remaining keywords such as {', '.join(self._prettify_skill(item) for item in missing_keywords[:5])}."
            )

        if job_title:
            suggestions.append(
                f"Keep the strongest {job_title}-relevant achievements and technologies near the top of the resume."
            )

        if constraints:
            suggestions.append(
                "Preserve any user constraints or tone requirements during future tailoring passes."
            )

        if allowed_tool_set:
            suggestions.append(
                "Continue highlighting only tools that are already evidenced in the resume or explicitly confirmed by the user."
            )

        suggestions.append(
            "Add quantified outcomes where truthful to further improve recruiter and ATS readability."
        )

        return deduplicate_preserve_order(suggestions)[: settings.ATS_MAX_SUGGESTIONS]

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

    def _try_llm_tool_extraction(self, *, job_description: str) -> Optional[Dict[str, Any]]:
        if not self.llm_client:
            return None
        try:
            prompt = format_prompt(
                "resume_tool_extraction",
                job_description=job_description,
            )
            raw = self.llm_client.generate_json(  # type: ignore[attr-defined]
                system_prompt=prompt["system"],
                user_prompt=prompt["user"],
                temperature=0.0,
                max_tokens=1200,
            )
            return raw if isinstance(raw, dict) else None
        except Exception:
            return None

    def _try_llm_tailoring(
        self,
        *,
        resume_text: str,
        job_description: str,
        job_title: str,
        company_name: str,
        target_keywords: List[str],
        known_tools: List[str],
        constraints: str,
    ) -> Optional[Dict[str, Any]]:
        if not self.llm_client:
            return None
        try:
            prompt = format_prompt(
                "resume_tailoring",
                resume_text=resume_text,
                job_description=job_description,
                job_title=job_title or "N/A",
                company_name=company_name or "N/A",
                target_keywords=", ".join(target_keywords) if target_keywords else "N/A",
                known_tools=", ".join(known_tools) if known_tools else "N/A",
                constraints=constraints or "N/A",
            )
            raw = self.llm_client.generate_json(  # type: ignore[attr-defined]
                system_prompt=prompt["system"],
                user_prompt=prompt["user"],
                temperature=0.1,
                max_tokens=2200,
            )
            return raw if isinstance(raw, dict) else None
        except Exception:
            return None

    def _try_llm_tailoring_with_tool_answers(
        self,
        *,
        resume_text: str,
        job_description: str,
        job_title: str,
        company_name: str,
        detected_tools: List[str],
        tool_answers: Any,
    ) -> Optional[Dict[str, Any]]:
        if not self.llm_client:
            return None
        try:
            prompt = format_prompt(
                "resume_tailoring_with_tool_answers",
                resume_text=resume_text,
                job_description=job_description,
                job_title=job_title or "N/A",
                company_name=company_name or "N/A",
                detected_tools=", ".join(detected_tools) if detected_tools else "N/A",
                tool_answers=str(tool_answers),
            )
            raw = self.llm_client.generate_json(  # type: ignore[attr-defined]
                system_prompt=prompt["system"],
                user_prompt=prompt["user"],
                temperature=0.1,
                max_tokens=2200,
            )
            return raw if isinstance(raw, dict) else None
        except Exception:
            return None

    def _merge_extracted_tool_payloads(
        self,
        base_payload: Dict[str, Any],
        llm_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        merged = deepcopy(base_payload)

        for category in list(STANDARD_TOOL_CATEGORIES) + [
            "required_items",
            "optional_items",
            "normalized_keywords",
        ]:
            base_values = list(map(str, merged.get(category, [])))
            llm_values = list(map(str, llm_payload.get(category, [])))
            merged[category] = deduplicate_preserve_order(
                [normalize_skill_name(item) for item in base_values + llm_values]
            )

        llm_summary = self._safe_str(llm_payload.get("summary"))
        if llm_summary:
            merged["summary"] = llm_summary

        return merged

    def _merge_tailoring_result_with_llm(
        self,
        *,
        base_result: Dict[str, Any],
        llm_result: Dict[str, Any],
        allowed_tool_set: Set[str],
    ) -> Dict[str, Any]:
        merged = deepcopy(base_result)

        llm_text = self._safe_str(llm_result.get("tailored_resume_text"))
        if llm_text:
            sanitized_llm_text = self._sanitize_tailored_text(
                text=llm_text,
                allowed_tool_set=allowed_tool_set,
            )
            if sanitized_llm_text:
                merged["tailored_resume_text"] = sanitized_llm_text

        llm_summary = self._safe_str(llm_result.get("summary"))
        if llm_summary:
            merged["summary"] = llm_summary

        merged["applied_changes"] = deduplicate_preserve_order(
            list(map(str, merged.get("applied_changes", [])))
            + list(map(str, llm_result.get("applied_changes", [])))
        )

        llm_matched = self._normalize_keywords(llm_result.get("matched_keywords"))
        llm_missing = self._normalize_keywords(
            llm_result.get("still_missing_keywords") or llm_result.get("missing_keywords")
        )
        merged["matched_keywords"] = deduplicate_preserve_order(
            list(map(str, merged.get("matched_keywords", []))) + llm_matched
        )
        merged["still_missing_keywords"] = deduplicate_preserve_order(
            list(map(str, merged.get("still_missing_keywords", []))) + llm_missing
        )

        merged["suggestions"] = deduplicate_preserve_order(
            list(map(str, merged.get("suggestions", [])))
            + list(map(str, llm_result.get("suggestions", [])))
        )[: settings.ATS_MAX_SUGGESTIONS]

        ats_before = llm_result.get("ats_score_before")
        ats_after = llm_result.get("ats_score_after")
        if isinstance(ats_before, (int, float)):
            merged["ats_score_before"] = int(ats_before)
        if isinstance(ats_after, (int, float)):
            merged["ats_score_after"] = int(ats_after)

        return merged

    def _sanitize_tailored_text(
        self,
        *,
        text: str,
        allowed_tool_set: Set[str],
    ) -> str:
        """
        Prevents obvious hallucinated tool insertions by checking known technologies.
        Unsupported known technologies are removed from the LLM-tailored text only
        when they do not appear in the allowed tool set.
        """
        sanitized = text

        known_universe = deduplicate_preserve_order(
            list(KNOWN_LANGUAGES)
            + list(KNOWN_FRAMEWORKS)
            + list(KNOWN_DATABASES)
            + list(KNOWN_CLOUD_TOOLS)
            + list(KNOWN_DEV_TOOLS)
            + list(self.CONCEPT_TERMS)
            + list(self.PLATFORM_TERMS)
        )
        normalized_allowed = {normalize_skill_name(item) for item in allowed_tool_set}

        for item in known_universe:
            normalized = normalize_skill_name(item)
            if normalized in normalized_allowed:
                continue

            pattern = self._build_term_pattern(item)
            sanitized = re.sub(
                pattern,
                "",
                sanitized,
                flags=re.IGNORECASE,
            )

        sanitized = re.sub(r"\s{2,}", " ", sanitized)
        sanitized = re.sub(r"\n{3,}", "\n\n", sanitized)
        sanitized = re.sub(r"\s+\.", ".", sanitized)
        sanitized = re.sub(r"\(\s*\)", "", sanitized)
        return sanitized.strip()

    # ------------------------------------------------------------------
    # Low-level helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _build_term_pattern(term: str) -> str:
        escaped = re.escape(term.strip())
        escaped = escaped.replace(r"\ ", r"[\s\-/]+")
        return rf"(?<!\w){escaped}(?!\w)"

    @staticmethod
    def _capitalize_sentence(text: str) -> str:
        if not text:
            return text
        return text[0].upper() + text[1:]

    @staticmethod
    def _prettify_skill(skill: str) -> str:
        special_map = {
            "aws": "AWS",
            "gcp": "GCP",
            "ci/cd": "CI/CD",
            "github actions": "GitHub Actions",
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
            "rest api": "REST API",
            "api development": "API Development",
            "full stack": "Full Stack",
            "machine learning": "Machine Learning",
            "deep learning": "Deep Learning",
        }
        normalized = normalize_skill_name(skill)
        return special_map.get(normalized, normalized.title())



class ATSServiceRequestAdapter:
    """
    Lightweight adapter so the tailoring service can call ATSService
    without depending on the exact Pydantic model constructor.
    """

    def __init__(self, payload: Dict[str, Any]) -> None:
        self.resume_text = payload.get("resume_text", "")
        self.job_description = payload.get("job_description", "")
        self.job_title = payload.get("job_title", "")
        self.company_name = payload.get("company_name", "")
        self.target_keywords = payload.get("target_keywords", [])