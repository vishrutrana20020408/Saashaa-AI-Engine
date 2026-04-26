# ai-engine/app/services/ats_service.py

from __future__ import annotations

import math
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from app.core.config import settings
from app.core.constants import (
    ATS_DEFAULT_SECTION_WEIGHTS,
    ATS_SCORE_MAX,
    ATS_SCORE_MIN,
    ATS_SECTION_EDUCATION,
    ATS_SECTION_EXPERIENCE,
    ATS_SECTION_FORMATTING,
    ATS_SECTION_PROJECTS,
    ATS_SECTION_SKILLS,
    ATS_SECTION_SUMMARY,
    COMMON_SECTION_ALIASES,
    COMMON_RESUME_WEAK_WORDS,
    DEFAULT_KEYWORD_MATCH_WEIGHT,
    DEFAULT_ROLE_ALIGNMENT_WEIGHT,
    DEFAULT_WRITING_QUALITY_WEIGHT,
    DEFAULT_PROJECT_ALIGNMENT_WEIGHT,
    DEFAULT_FORMATTING_WEIGHT,
    KNOWN_CLOUD_TOOLS,
    KNOWN_DATABASES,
    KNOWN_DEV_TOOLS,
    KNOWN_FRAMEWORKS,
    KNOWN_LANGUAGES,
    MAX_JOB_DESCRIPTION_CHARS,
    MAX_RESUME_TEXT_CHARS,
    STOPWORDS_MINI,
    clamp_score,
    deduplicate_preserve_order,
    normalize_skill_name,
    resolve_ats_score_band,
)
from app.core.prompts import format_prompt, RESUME_IMPROVEMENT_PROMPT, GITHUB_ANALYSIS_PROMPT
from app.models.ats_models import (
    ATSKeywordExtractionResult,
    ATSScoreRequest,
    ATSScoreResponse,
    ATSSectionScore,
)
from app.utils.parser import extract_resume_sections
from app.utils.scoring import safe_percentage
from app.utils.text_cleanup import normalize_whitespace
from app.utils.validators import validate_non_empty_text

try:
    from app.clients.llm_client import LLMClient
except Exception:  # pragma: no cover - keeps early project boot flexible
    LLMClient = None  # type: ignore


class ATSService:
    """
    ATS scoring service for:
    - resume vs job-description comparison
    - keyword alignment scoring
    - section-level ATS readiness scoring
    - suggestions for truthful improvement

    Design principles:
    - deterministic heuristic baseline first
    - optional LLM enhancement later
    - never fabricate experience or tools
    - remain stable even if LLM client is unavailable
    """

    WORD_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-/]*")
    BULLET_PATTERN = re.compile(r"^\s*[-*•‣▪◦]\s+", re.MULTILINE)
    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    PHONE_PATTERN = re.compile(
        r"(?:(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,5}\)?[\s-]?)?\d{3,5}[\s-]?\d{4,})"
    )
    URL_PATTERN = re.compile(r"(https?://[^\s]+)")
    YEAR_PATTERN = re.compile(r"\b(19|20)\d{2}\b")
    METRIC_PATTERN = re.compile(r"\b\d+(\.\d+)?%|\b\d+[kKmM]?\+?\b")
    ACTION_VERB_PATTERN = re.compile(
        r"\b(built|developed|designed|implemented|led|optimized|improved|created|engineered|automated|analyzed|delivered|architected|deployed|integrated|reduced|increased|launched)\b",
        re.IGNORECASE,
    )

    def __init__(self) -> None:
        self.llm_client = self._build_llm_client()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def score_resume(self, request: ATSScoreRequest) -> ATSScoreResponse:
        """
        Main ATS scoring entrypoint.
        """
        resume_text = self._prepare_resume_text(request.resume_text)
        job_description = self._prepare_job_description(
            getattr(request, "job_description", None)
        )
        job_title = self._safe_str(getattr(request, "job_title", None))
        company_name = self._safe_str(getattr(request, "company_name", None))
        target_keywords = self._normalize_keywords(
            getattr(request, "target_keywords", None)
        )

        resume_sections = self._extract_sections(resume_text)
        resume_keywords = self._extract_resume_keywords(resume_text, resume_sections)
        jd_keyword_result = self._extract_job_keywords(
            job_description=job_description,
            job_title=job_title,
            target_keywords=target_keywords,
        )

        matched_keywords, missing_keywords = self._match_keywords(
            resume_keywords=resume_keywords,
            jd_keywords=jd_keyword_result.normalized_keywords,
            resume_text=resume_text,
        )

        keyword_match_percentage = safe_percentage(
            len(matched_keywords),
            len(jd_keyword_result.normalized_keywords),
        )

        section_scores = self._build_section_scores(
            resume_text=resume_text,
            resume_sections=resume_sections,
            jd_keywords=jd_keyword_result.normalized_keywords,
            matched_keywords=matched_keywords,
        )

        heuristic_score = self._compute_overall_score(
            resume_text=resume_text,
            job_description=job_description,
            job_title=job_title,
            matched_keywords=matched_keywords,
            total_keywords=len(jd_keyword_result.normalized_keywords),
            section_scores=section_scores,
            resume_sections=resume_sections,
        )

        strengths = self._build_strengths(
            resume_text=resume_text,
            resume_sections=resume_sections,
            matched_keywords=matched_keywords,
            keyword_match_percentage=keyword_match_percentage,
            section_scores=section_scores,
            job_description=job_description,
        )

        weaknesses = self._build_weaknesses(
            resume_text=resume_text,
            resume_sections=resume_sections,
            missing_keywords=missing_keywords,
            keyword_match_percentage=keyword_match_percentage,
            section_scores=section_scores,
            job_description=job_description,
        )

        suggestions = self._build_suggestions(
            resume_text=resume_text,
            resume_sections=resume_sections,
            missing_keywords=missing_keywords,
            section_scores=section_scores,
            keyword_match_percentage=keyword_match_percentage,
            job_title=job_title,
            job_description=job_description,
        )

        summary = self._build_summary(
            score=heuristic_score,
            keyword_match_percentage=keyword_match_percentage,
            matched_keywords=matched_keywords,
            missing_keywords=missing_keywords,
            job_title=job_title,
        )

        improved_resume_text = None
        # Auto-improve if score is less than 6 (out of 10)
        # heuristic_score is likely 0-100, so 60.
        if heuristic_score < 60 and self.llm_client and self.llm_client.is_available():
            improved_resume_text = self._auto_improve_resume(
                resume_text=resume_text,
                job_description=job_description,
                job_title=job_title,
                missing_keywords=missing_keywords,
                github_url=getattr(request, "github_url", None)
            )

        # Optional LLM enhancement. If anything fails, keep deterministic result.
        llm_result = self._try_llm_enhancement(
            resume_text=resume_text,
            job_description=job_description,
            job_title=job_title,
            company_name=company_name,
            target_keywords=target_keywords,
        )
        if llm_result:
            heuristic_score = clamp_score(
                llm_result.get("ats_score", heuristic_score),
                ATS_SCORE_MIN,
                ATS_SCORE_MAX,
            )
            summary = llm_result.get("summary") or summary
            strengths = deduplicate_preserve_order(
                list(map(str, llm_result.get("strengths", []))) + strengths
            )[: settings.ATS_MAX_SUGGESTIONS]
            weaknesses = deduplicate_preserve_order(
                list(map(str, llm_result.get("weaknesses", []))) + weaknesses
            )[: settings.ATS_MAX_SUGGESTIONS]
            suggestions = deduplicate_preserve_order(
                suggestions + list(map(str, llm_result.get("suggestions", [])))
            )[: settings.ATS_MAX_SUGGESTIONS]

        return ATSScoreResponse(
            success=True,
            message="ATS score calculated successfully.",
            ats_score=heuristic_score,
            score_band=resolve_ats_score_band(heuristic_score),
            matched_keywords=matched_keywords,
            missing_keywords=missing_keywords,
            keyword_match_percentage=round(keyword_match_percentage, 2),
            section_scores=section_scores,
            strengths=strengths,
            weaknesses=weaknesses,
            suggestions=suggestions[: settings.ATS_MAX_SUGGESTIONS],
            summary=summary,
            improved_resume_text=improved_resume_text,
        )

    # ------------------------------------------------------------------
    # Input preparation
    # ------------------------------------------------------------------
    def _prepare_resume_text(self, value: str) -> str:
        validate_non_empty_text(value, field_name="resume_text")
        text = normalize_whitespace(value)
        if len(text) > MAX_RESUME_TEXT_CHARS:
            raise ValueError(
                f"resume_text exceeds maximum length of {MAX_RESUME_TEXT_CHARS} characters."
            )
        return text

    def _prepare_job_description(self, value: Optional[str]) -> str:
        if not value:
            return ""
        text = normalize_whitespace(value)
        if len(text) > MAX_JOB_DESCRIPTION_CHARS:
            raise ValueError(
                f"job_description exceeds maximum length of {MAX_JOB_DESCRIPTION_CHARS} characters."
            )
        return text

    @staticmethod
    def _safe_str(value: Optional[Any]) -> str:
        if value is None:
            return ""
        return str(value).strip()

    # ------------------------------------------------------------------
    # Section extraction
    # ------------------------------------------------------------------
    def _extract_sections(self, resume_text: str) -> Dict[str, str]:
        """
        Uses parser utility if available; otherwise falls back to local heuristics.
        """
        try:
            sections = extract_resume_sections(resume_text)
            if isinstance(sections, dict) and sections:
                return {
                    self._normalize_section_name(k): normalize_whitespace(v)
                    for k, v in sections.items()
                    if str(v).strip()
                }
        except Exception:
            pass

        return self._fallback_extract_sections(resume_text)

    def _fallback_extract_sections(self, resume_text: str) -> Dict[str, str]:
        lines = [line.strip() for line in resume_text.splitlines()]
        sections: Dict[str, List[str]] = {}
        current_section = ATS_SECTION_SUMMARY

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue

            normalized_heading = self._looks_like_section_heading(line)
            if normalized_heading:
                current_section = normalized_heading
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

        if len(cleaned) > 40:
            return None

        if cleaned in COMMON_SECTION_ALIASES:
            return COMMON_SECTION_ALIASES[cleaned]

        uppercase_ratio = (
            sum(1 for ch in line if ch.isupper()) / max(1, sum(1 for ch in line if ch.isalpha()))
        )
        if uppercase_ratio > 0.75 and 1 <= len(cleaned.split()) <= 4:
            return self._normalize_section_name(cleaned)

        return None

    @staticmethod
    def _normalize_section_name(name: str) -> str:
        cleaned = name.strip().lower()
        return COMMON_SECTION_ALIASES.get(cleaned, cleaned)

    # ------------------------------------------------------------------
    # Keyword extraction and matching
    # ------------------------------------------------------------------
    def _extract_job_keywords(
        self,
        *,
        job_description: str,
        job_title: str,
        target_keywords: List[str],
    ) -> ATSKeywordExtractionResult:
        """
        Heuristic keyword extraction first. Can be enhanced later with LLM.
        """
        if not job_description and not target_keywords and not job_title:
            return ATSKeywordExtractionResult(
                languages=[],
                frameworks=[],
                tools=[],
                platforms=[],
                databases=[],
                cloud=[],
                concepts=[],
                normalized_keywords=[],
                summary="No job description provided; ATS scoring used general readiness heuristics.",
            )

        text = f"{job_title}\n{job_description}".strip().lower()

        languages = self._extract_known_terms(text, KNOWN_LANGUAGES)
        frameworks = self._extract_known_terms(text, KNOWN_FRAMEWORKS)
        databases = self._extract_known_terms(text, KNOWN_DATABASES)
        cloud = self._extract_known_terms(text, KNOWN_CLOUD_TOOLS)
        tools = self._extract_known_terms(text, KNOWN_DEV_TOOLS)
        platforms = self._extract_platform_terms(text)
        concepts = self._extract_concepts(text)
        provided_keywords = [normalize_skill_name(keyword) for keyword in target_keywords]

        normalized_keywords = deduplicate_preserve_order(
            languages
            + frameworks
            + databases
            + cloud
            + tools
            + platforms
            + concepts
            + provided_keywords
        )[: settings.ATS_MAX_KEYWORDS]

        return ATSKeywordExtractionResult(
            languages=languages,
            frameworks=frameworks,
            tools=tools,
            platforms=platforms,
            databases=databases,
            cloud=cloud,
            concepts=concepts,
            normalized_keywords=normalized_keywords,
            summary=(
                f"Extracted {len(normalized_keywords)} ATS-relevant keywords from the job context."
                if normalized_keywords
                else "Few explicit ATS keywords were found; scoring relied more on general resume quality."
            ),
        )

    def _extract_resume_keywords(
        self,
        resume_text: str,
        resume_sections: Dict[str, str],
    ) -> List[str]:
        text = resume_text.lower()

        collected = (
            self._extract_known_terms(text, KNOWN_LANGUAGES)
            + self._extract_known_terms(text, KNOWN_FRAMEWORKS)
            + self._extract_known_terms(text, KNOWN_DATABASES)
            + self._extract_known_terms(text, KNOWN_CLOUD_TOOLS)
            + self._extract_known_terms(text, KNOWN_DEV_TOOLS)
        )

        skills_text = resume_sections.get(ATS_SECTION_SKILLS, "")
        projects_text = resume_sections.get(ATS_SECTION_PROJECTS, "")
        experience_text = resume_sections.get(ATS_SECTION_EXPERIENCE, "")

        extra_candidates = self._extract_candidate_keywords(
            f"{skills_text}\n{projects_text}\n{experience_text}"
        )

        collected.extend(extra_candidates)
        return deduplicate_preserve_order([normalize_skill_name(item) for item in collected])

    def _extract_known_terms(self, text: str, known_terms: Iterable[str]) -> List[str]:
        matches: List[str] = []
        padded_text = f" {text.lower()} "

        for term in known_terms:
            normalized = normalize_skill_name(term)
            pattern = self._build_term_pattern(term)
            if re.search(pattern, padded_text, re.IGNORECASE):
                matches.append(normalized)

        return deduplicate_preserve_order(matches)

    def _extract_platform_terms(self, text: str) -> List[str]:
        platform_terms = [
            "rest api",
            "microservices",
            "distributed systems",
            "linux",
            "ci/cd",
            "machine learning",
            "deep learning",
            "data structures",
            "algorithms",
            "system design",
            "cloud infrastructure",
            "s3",
            "ec2",
        ]
        return self._extract_known_terms(text, platform_terms)

    def _extract_concepts(self, text: str) -> List[str]:
        concept_terms = [
            "agile",
            "scrum",
            "testing",
            "unit testing",
            "integration testing",
            "problem solving",
            "debugging",
            "api development",
            "backend development",
            "frontend development",
            "full stack",
            "object oriented programming",
            "database design",
            "security",
            "authentication",
            "authorization",
            "version control",
        ]
        return self._extract_known_terms(text, concept_terms)

    def _extract_candidate_keywords(self, text: str) -> List[str]:
        tokens = self.WORD_TOKEN_PATTERN.findall(text.lower())
        candidates = [
            token
            for token in tokens
            if len(token) > 2
            and token not in STOPWORDS_MINI
            and not token.isdigit()
        ]

        counter = Counter(candidates)
        ranked = [word for word, freq in counter.most_common(60) if freq >= 2]
        return deduplicate_preserve_order(ranked[:20])

    def _match_keywords(
        self,
        *,
        resume_keywords: List[str],
        jd_keywords: List[str],
        resume_text: str,
    ) -> Tuple[List[str], List[str]]:
        if not jd_keywords:
            return [], []

        resume_keyword_set = {normalize_skill_name(item) for item in resume_keywords}
        resume_text_lower = resume_text.lower()

        matched: List[str] = []
        missing: List[str] = []

        for keyword in jd_keywords:
            normalized = normalize_skill_name(keyword)

            if normalized in resume_keyword_set:
                matched.append(normalized)
                continue

            if re.search(self._build_term_pattern(keyword), resume_text_lower, re.IGNORECASE):
                matched.append(normalized)
                continue

            if self._has_fuzzy_match(normalized, resume_keyword_set):
                matched.append(normalized)
                continue

            missing.append(normalized)

        return deduplicate_preserve_order(matched), deduplicate_preserve_order(missing)

    @staticmethod
    def _build_term_pattern(term: str) -> str:
        escaped = re.escape(term.strip())
        escaped = escaped.replace(r"\ ", r"[\s\-/]+")
        return rf"(?<!\w){escaped}(?!\w)"

    @staticmethod
    def _has_fuzzy_match(keyword: str, resume_keywords: Set[str]) -> bool:
        for candidate in resume_keywords:
            if candidate == keyword:
                return True
            similarity = SequenceMatcher(None, keyword, candidate).ratio()
            if similarity >= 0.90:
                return True
        return False

    def _normalize_keywords(self, value: Optional[Iterable[Any]]) -> List[str]:
        if not value:
            return []
        normalized = [normalize_skill_name(str(item)) for item in value if str(item).strip()]
        return deduplicate_preserve_order(normalized)

    # ------------------------------------------------------------------
    # Section scoring
    # ------------------------------------------------------------------
    def _build_section_scores(
        self,
        *,
        resume_text: str,
        resume_sections: Dict[str, str],
        jd_keywords: List[str],
        matched_keywords: List[str],
    ) -> List[ATSSectionScore]:
        skill_score = self._score_skills_section(
            resume_sections.get(ATS_SECTION_SKILLS, ""),
            jd_keywords,
            matched_keywords,
        )
        experience_score = self._score_experience_section(
            resume_sections.get(ATS_SECTION_EXPERIENCE, "")
        )
        projects_score = self._score_projects_section(
            resume_sections.get(ATS_SECTION_PROJECTS, ""),
            jd_keywords,
        )
        education_score = self._score_education_section(
            resume_sections.get(ATS_SECTION_EDUCATION, "")
        )
        summary_score = self._score_summary_section(
            resume_sections.get(ATS_SECTION_SUMMARY, ""),
            jd_keywords,
        )
        formatting_score = self._score_formatting(
            resume_text=resume_text,
            resume_sections=resume_sections,
        )

        return [
            ATSSectionScore(
                section=ATS_SECTION_SKILLS,
                score=skill_score[0],
                notes=skill_score[1],
            ),
            ATSSectionScore(
                section=ATS_SECTION_EXPERIENCE,
                score=experience_score[0],
                notes=experience_score[1],
            ),
            ATSSectionScore(
                section=ATS_SECTION_PROJECTS,
                score=projects_score[0],
                notes=projects_score[1],
            ),
            ATSSectionScore(
                section=ATS_SECTION_EDUCATION,
                score=education_score[0],
                notes=education_score[1],
            ),
            ATSSectionScore(
                section=ATS_SECTION_SUMMARY,
                score=summary_score[0],
                notes=summary_score[1],
            ),
            ATSSectionScore(
                section=ATS_SECTION_FORMATTING,
                score=formatting_score[0],
                notes=formatting_score[1],
            ),
        ]

    def _score_skills_section(
        self,
        skills_text: str,
        jd_keywords: List[str],
        matched_keywords: List[str],
    ) -> Tuple[int, str]:
        if not skills_text:
            return 30, "Skills section is missing or too limited."

        keyword_score = safe_percentage(len(matched_keywords), max(1, len(jd_keywords)))
        richness_bonus = min(20, len(self.WORD_TOKEN_PATTERN.findall(skills_text)) // 3)
        score = clamp_score(40 + keyword_score * 0.4 + richness_bonus)

        notes = (
            "Skills section covers a useful portion of target keywords."
            if keyword_score >= 60
            else "Skills section could better reflect the target role keywords."
        )
        return score, notes

    def _score_experience_section(self, experience_text: str) -> Tuple[int, str]:
        if not experience_text:
            return 25, "Experience section is missing."

        bullet_count = len(self.BULLET_PATTERN.findall(experience_text))
        action_verbs = len(self.ACTION_VERB_PATTERN.findall(experience_text))
        metrics = len(self.METRIC_PATTERN.findall(experience_text))
        years = len(set(self.YEAR_PATTERN.findall(experience_text)))

        score = 40
        score += min(20, bullet_count * 3)
        score += min(15, action_verbs * 2)
        score += min(15, metrics * 3)
        score += 5 if years > 0 else 0

        notes = "Experience section shows action-oriented writing."
        if metrics == 0:
            notes = "Experience section would be stronger with measurable outcomes where available."
        return clamp_score(score), notes

    def _score_projects_section(
        self,
        projects_text: str,
        jd_keywords: List[str],
    ) -> Tuple[int, str]:
        if not projects_text:
            return 35, "Projects section is missing or not clearly identifiable."

        hits = 0
        lowered = projects_text.lower()
        for keyword in jd_keywords:
            if re.search(self._build_term_pattern(keyword), lowered, re.IGNORECASE):
                hits += 1

        bullets = len(self.BULLET_PATTERN.findall(projects_text))
        metrics = len(self.METRIC_PATTERN.findall(projects_text))
        relevance = safe_percentage(hits, max(1, len(jd_keywords)))

        score = 35 + relevance * 0.35 + min(15, bullets * 2) + min(10, metrics * 2)
        notes = (
            "Projects appear relevant to the target role."
            if relevance >= 40
            else "Projects can be positioned more directly toward the target role."
        )
        return clamp_score(score), notes

    def _score_education_section(self, education_text: str) -> Tuple[int, str]:
        if not education_text:
            return 40, "Education section is missing."

        has_degree_like_terms = bool(
            re.search(
                r"\b(bachelor|master|b\.tech|m\.tech|bsc|msc|university|college|degree)\b",
                education_text,
                re.IGNORECASE,
            )
        )
        has_year = bool(self.YEAR_PATTERN.search(education_text))
        score = 50 + (20 if has_degree_like_terms else 0) + (10 if has_year else 0)
        notes = "Education section is present."
        if not has_degree_like_terms:
            notes = "Education section exists but may need clearer degree/institution details."
        return clamp_score(score), notes

    def _score_summary_section(
        self,
        summary_text: str,
        jd_keywords: List[str],
    ) -> Tuple[int, str]:
        if not summary_text:
            return 45, "Professional summary is missing."

        length = len(summary_text.split())
        keyword_hits = sum(
            1
            for keyword in jd_keywords[:12]
            if re.search(self._build_term_pattern(keyword), summary_text.lower(), re.IGNORECASE)
        )

        score = 40
        if 25 <= length <= 90:
            score += 20
        elif 10 <= length < 25 or 90 < length <= 140:
            score += 10

        score += min(20, keyword_hits * 4)

        notes = (
            "Summary is reasonably aligned with the target role."
            if keyword_hits >= 3
            else "Summary can better reflect the target role and core skills."
        )
        return clamp_score(score), notes

    def _score_formatting(
        self,
        *,
        resume_text: str,
        resume_sections: Dict[str, str],
    ) -> Tuple[int, str]:
        lines = [line for line in resume_text.splitlines() if line.strip()]
        avg_line_length = (
            sum(len(line.strip()) for line in lines) / max(1, len(lines))
            if lines
            else 0
        )

        has_contact = bool(self.EMAIL_PATTERN.search(resume_text) or self.PHONE_PATTERN.search(resume_text))
        has_links = bool(self.URL_PATTERN.search(resume_text))
        section_count = len(resume_sections)
        bullet_count = len(self.BULLET_PATTERN.findall(resume_text))

        score = 45
        score += 15 if has_contact else 0
        score += 5 if has_links else 0
        score += min(15, section_count * 3)
        score += min(10, bullet_count // 2)
        score += 5 if avg_line_length < 140 else -5

        notes = "Resume formatting appears machine-readable."
        if not has_contact:
            notes = "Header/contact information could be clearer for ATS parsing."
        elif section_count < 4:
            notes = "Resume could use clearer section structure for ATS readability."
        return clamp_score(score), notes

    # ------------------------------------------------------------------
    # Overall scoring
    # ------------------------------------------------------------------
    def _compute_overall_score(
        self,
        *,
        resume_text: str,
        job_description: str,
        job_title: str,
        matched_keywords: List[str],
        total_keywords: int,
        section_scores: List[ATSSectionScore],
        resume_sections: Dict[str, str],
    ) -> int:
        keyword_match_pct = safe_percentage(len(matched_keywords), max(1, total_keywords))

        role_alignment = self._estimate_role_alignment(
            resume_text=resume_text,
            job_description=job_description,
            job_title=job_title,
        )
        writing_quality = self._estimate_writing_quality(resume_text)
        project_alignment = self._estimate_project_alignment(
            resume_sections.get(ATS_SECTION_PROJECTS, ""),
            job_description,
        )
        formatting = self._lookup_section_score(section_scores, ATS_SECTION_FORMATTING)
        section_weighted = self._weighted_section_average(section_scores)

        if not job_description:
            overall = (
                section_weighted * 0.60
                + writing_quality * 0.20
                + formatting * 0.20
            )
            return clamp_score(overall)

        overall = (
            keyword_match_pct * DEFAULT_KEYWORD_MATCH_WEIGHT
            + role_alignment * DEFAULT_ROLE_ALIGNMENT_WEIGHT
            + project_alignment * DEFAULT_PROJECT_ALIGNMENT_WEIGHT
            + writing_quality * DEFAULT_WRITING_QUALITY_WEIGHT
            + formatting * DEFAULT_FORMATTING_WEIGHT
        )

        blended = overall * 0.70 + section_weighted * 0.30
        return clamp_score(blended)

    def _weighted_section_average(self, section_scores: List[ATSSectionScore]) -> float:
        by_name = {item.section: float(item.score) for item in section_scores}
        total = 0.0
        weight_sum = 0.0

        for section, weight in ATS_DEFAULT_SECTION_WEIGHTS.items():
            total += by_name.get(section, 0.0) * weight
            weight_sum += weight

        return total / max(1e-9, weight_sum)

    @staticmethod
    def _lookup_section_score(
        section_scores: List[ATSSectionScore],
        section_name: str,
    ) -> float:
        for item in section_scores:
            if item.section == section_name:
                return float(item.score)
        return 0.0

    def _estimate_role_alignment(
        self,
        *,
        resume_text: str,
        job_description: str,
        job_title: str,
    ) -> float:
        if not job_description and not job_title:
            return 65.0

        combined_target = normalize_whitespace(f"{job_title} {job_description}".lower())
        resume_lower = resume_text.lower()

        target_tokens = [
            token
            for token in self.WORD_TOKEN_PATTERN.findall(combined_target)
            if len(token) > 2 and token not in STOPWORDS_MINI
        ]
        if not target_tokens:
            return 65.0

        frequent_target_terms = [word for word, _ in Counter(target_tokens).most_common(20)]
        matches = sum(
            1
            for term in frequent_target_terms
            if re.search(self._build_term_pattern(term), resume_lower, re.IGNORECASE)
        )

        return clamp_score(safe_percentage(matches, max(1, len(frequent_target_terms))))

    def _estimate_project_alignment(
        self,
        projects_text: str,
        job_description: str,
    ) -> float:
        if not projects_text:
            return 45.0
        if not job_description:
            return 65.0

        jd_terms = [
            token
            for token in self.WORD_TOKEN_PATTERN.findall(job_description.lower())
            if len(token) > 2 and token not in STOPWORDS_MINI
        ]
        if not jd_terms:
            return 65.0

        top_terms = [term for term, _ in Counter(jd_terms).most_common(15)]
        hits = sum(
            1
            for term in top_terms
            if re.search(self._build_term_pattern(term), projects_text.lower(), re.IGNORECASE)
        )
        return clamp_score(safe_percentage(hits, max(1, len(top_terms))))

    def _estimate_writing_quality(self, resume_text: str) -> float:
        lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
        if not lines:
            return 30.0

        bullet_count = len(self.BULLET_PATTERN.findall(resume_text))
        action_verbs = len(self.ACTION_VERB_PATTERN.findall(resume_text))
        weak_phrases = sum(
            len(re.findall(rf"\b{re.escape(phrase)}\b", resume_text, re.IGNORECASE))
            for phrase in COMMON_RESUME_WEAK_WORDS
        )
        metrics = len(self.METRIC_PATTERN.findall(resume_text))

        score = 50.0
        score += min(20, bullet_count * 1.2)
        score += min(15, action_verbs * 1.2)
        score += min(10, metrics * 1.5)
        score -= min(15, weak_phrases * 3)

        return float(clamp_score(score))

    # ------------------------------------------------------------------
    # Narrative outputs
    # ------------------------------------------------------------------
    def _build_strengths(
        self,
        *,
        resume_text: str,
        resume_sections: Dict[str, str],
        matched_keywords: List[str],
        keyword_match_percentage: float,
        section_scores: List[ATSSectionScore],
        job_description: str,
    ) -> List[str]:
        strengths: List[str] = []

        if keyword_match_percentage >= 65:
            strengths.append("The resume aligns well with a large share of the target keywords.")

        if resume_sections.get(ATS_SECTION_EXPERIENCE):
            strengths.append("The resume includes a clearly identifiable experience section.")

        if resume_sections.get(ATS_SECTION_PROJECTS):
            strengths.append("The projects section helps demonstrate applied skills and practical work.")

        if self._lookup_section_score(section_scores, ATS_SECTION_FORMATTING) >= 70:
            strengths.append("The resume structure appears reasonably ATS-readable and well organized.")

        if len(self.ACTION_VERB_PATTERN.findall(resume_text)) >= 4:
            strengths.append("The resume uses action-oriented language in multiple places.")

        if len(self.METRIC_PATTERN.findall(resume_text)) >= 2:
            strengths.append("The resume includes measurable impact signals, which improves ATS and recruiter readability.")

        if job_description and matched_keywords:
            strengths.append(
                f"The resume already reflects relevant technologies such as {', '.join(matched_keywords[:6])}."
            )

        if resume_sections.get(ATS_SECTION_SKILLS):
            strengths.append("A dedicated skills section is present, which improves keyword discoverability.")

        return deduplicate_preserve_order(strengths)[: settings.ATS_MAX_SUGGESTIONS]

    def _build_weaknesses(
        self,
        *,
        resume_text: str,
        resume_sections: Dict[str, str],
        missing_keywords: List[str],
        keyword_match_percentage: float,
        section_scores: List[ATSSectionScore],
        job_description: str,
    ) -> List[str]:
        weaknesses: List[str] = []

        if job_description and keyword_match_percentage < 45:
            weaknesses.append("The resume misses a notable portion of role-specific keywords from the job description.")

        if missing_keywords:
            weaknesses.append(
                f"Important target keywords are not clearly represented, including {', '.join(missing_keywords[:6])}."
            )

        if not resume_sections.get(ATS_SECTION_SUMMARY):
            weaknesses.append("There is no clear professional summary to position the candidate for the target role.")

        if not resume_sections.get(ATS_SECTION_PROJECTS):
            weaknesses.append("A projects section is missing or too weak to support technical positioning.")

        if not resume_sections.get(ATS_SECTION_SKILLS):
            weaknesses.append("A dedicated skills section is missing, which can reduce ATS keyword visibility.")

        if self._lookup_section_score(section_scores, ATS_SECTION_EXPERIENCE) < 60:
            weaknesses.append("The experience section could be stronger in impact, clarity, or quantified outcomes.")

        weak_phrase_count = sum(
            len(re.findall(rf"\b{re.escape(phrase)}\b", resume_text, re.IGNORECASE))
            for phrase in COMMON_RESUME_WEAK_WORDS
        )
        if weak_phrase_count >= 2:
            weaknesses.append("Some bullets use weaker phrasing that reduces impact.")

        if not self.EMAIL_PATTERN.search(resume_text):
            weaknesses.append("Contact/header information may not be sufficiently clear for ATS parsing.")

        return deduplicate_preserve_order(weaknesses)[: settings.ATS_MAX_SUGGESTIONS]

    def _build_suggestions(
        self,
        *,
        resume_text: str,
        resume_sections: Dict[str, str],
        missing_keywords: List[str],
        section_scores: List[ATSSectionScore],
        keyword_match_percentage: float,
        job_title: str,
        job_description: str,
    ) -> List[str]:
        suggestions: List[str] = []

        if job_description and missing_keywords:
            suggestions.append(
                f"Revise the skills, experience, or project bullets to truthfully reflect relevant keywords such as {', '.join(missing_keywords[:5])} where supported by actual experience."
            )

        if not resume_sections.get(ATS_SECTION_SUMMARY):
            role_label = f" for the {job_title}" if job_title else ""
            suggestions.append(
                f"Add a concise professional summary{role_label} that highlights core technologies, strengths, and role alignment."
            )

        if not resume_sections.get(ATS_SECTION_SKILLS):
            suggestions.append("Add a dedicated skills section grouped by languages, frameworks, tools, databases, and cloud technologies where applicable.")

        if self._lookup_section_score(section_scores, ATS_SECTION_EXPERIENCE) < 60:
            suggestions.append("Rewrite experience bullets with stronger action verbs and clearer outcomes.")

        if len(self.METRIC_PATTERN.findall(resume_text)) == 0:
            suggestions.append("Include quantified impact in bullets where real metrics are available, such as performance improvements, scale, or delivery outcomes.")

        if not resume_sections.get(ATS_SECTION_PROJECTS):
            suggestions.append("Add a projects section to showcase applied technical work relevant to the target role.")
        elif self._lookup_section_score(section_scores, ATS_SECTION_PROJECTS) < 60:
            suggestions.append("Reposition project descriptions to emphasize technologies, responsibilities, and outcomes more clearly.")

        if self._lookup_section_score(section_scores, ATS_SECTION_FORMATTING) < 65:
            suggestions.append("Improve ATS readability using clear section headings, consistent bullet formatting, and a clean contact header.")

        if keyword_match_percentage < 50 and job_title:
            suggestions.append(
                f"Tailor the resume more directly for the {job_title} role by prioritizing the most relevant skills and experience near the top."
            )

        return deduplicate_preserve_order(suggestions)[: settings.ATS_MAX_SUGGESTIONS]

    def _build_summary(
        self,
        *,
        score: int,
        keyword_match_percentage: float,
        matched_keywords: List[str],
        missing_keywords: List[str],
        job_title: str,
    ) -> str:
        band = resolve_ats_score_band(score)
        role_fragment = f" for the {job_title} role" if job_title else ""

        if not matched_keywords and not missing_keywords:
            return (
                f"The resume shows {band.lower()} ATS readiness{role_fragment}. "
                f"The score is based mainly on general structure, writing quality, and section completeness."
            )

        matched_preview = ", ".join(matched_keywords[:4]) if matched_keywords else "few target keywords"
        missing_preview = ", ".join(missing_keywords[:4]) if missing_keywords else "no major missing keywords"

        return (
            f"The resume shows {band.lower()} ATS alignment{role_fragment} with approximately "
            f"{round(keyword_match_percentage, 1)}% keyword coverage. "
            f"Strongest matches include {matched_preview}, while remaining gaps include {missing_preview}."
        )

    # ------------------------------------------------------------------
    # Optional LLM enhancement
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

    def _try_llm_enhancement(
        self,
        *,
        resume_text: str,
        job_description: str,
        job_title: str,
        company_name: str,
        target_keywords: List[str],
    ) -> Optional[Dict[str, Any]]:
        """
        Optional structured enhancement.
        Safe fallback: return None on any error.
        """
        if not self.llm_client:
            return None

        try:
            prompt = format_prompt(
                "ats_scoring",
                resume_text=resume_text,
                job_description=job_description or "N/A",
                job_title=job_title or "N/A",
                company_name=company_name or "N/A",
                target_keywords=", ".join(target_keywords) if target_keywords else "N/A",
            )

            raw = self.llm_client.generate_json(  # type: ignore[attr-defined]
                system_prompt=prompt["system"],
                user_prompt=prompt["user"],
                temperature=0.1,
                max_tokens=1400,
            )
            if not isinstance(raw, dict):
                return None
            return raw
        except Exception:
            return None

    def _auto_improve_resume(
        self,
        *,
        resume_text: str,
        job_description: str,
        job_title: str,
        missing_keywords: List[str],
        github_url: Optional[str] = None,
    ) -> Optional[str]:
        """
        Automatically improve resume text using LLM to reach target ATS score 9-10.
        """
        if not self.llm_client:
            return None

        github_analysis = ""
        if github_url:
            github_analysis = self._analyze_github_profile(github_url)

        try:
            # Use RESUME_IMPROVEMENT_PROMPT directly as it's not yet in the template registry
            system_prompt = RESUME_IMPROVEMENT_PROMPT.system
            user_prompt = RESUME_IMPROVEMENT_PROMPT.user.format(
                resume_text=resume_text,
                job_description=job_description or "N/A",
                target_role=job_title or "N/A",
                missing_keywords=", ".join(missing_keywords) if missing_keywords else "None",
                github_analysis=github_analysis or "No GitHub profile provided."
            )

            raw = self.llm_client.generate_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.3,
                max_tokens=3000,
            )
            
            if isinstance(raw, dict) and "improved_resume_text" in raw:
                return str(raw["improved_resume_text"])
            return None
        except Exception as e:
            print(f"Error in _auto_improve_resume: {e}")
            return None

    def _analyze_github_profile(self, github_url: str) -> str:
        """
        Analyze GitHub profile for engineering signals and project details.
        In a real app, this would fetch data from GitHub API.
        For now, we'll use a placeholder analysis or prompt the LLM to 'imagine' 
        what it might find if we don't have a real scraper yet.
        """
        if not self.llm_client:
            return ""
            
        # Placeholder for real GitHub data fetching.
        # If we had a GitHubClient, we'd use it here.
        # For now, we'll just return a note that we should incorporate GitHub details.
        return f"GitHub Profile at {github_url}. Analyze for technical depth and project outcomes."