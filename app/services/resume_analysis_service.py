# ai-engine/app/services/resume_analysis_service.py

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from app.core.config import settings
from app.core.constants import (
    ATS_SECTION_EDUCATION,
    ATS_SECTION_EXPERIENCE,
    ATS_SECTION_PROJECTS,
    ATS_SECTION_SKILLS,
    ATS_SECTION_SUMMARY,
    COMMON_SECTION_ALIASES,
    COMMON_RESUME_WEAK_WORDS,
    KNOWN_CLOUD_TOOLS,
    KNOWN_DATABASES,
    KNOWN_DEV_TOOLS,
    KNOWN_FRAMEWORKS,
    KNOWN_LANGUAGES,
    MAX_JOB_DESCRIPTION_CHARS,
    MAX_RESUME_TEXT_CHARS,
    RESUME_SECTION_ACHIEVEMENTS,
    RESUME_SECTION_CERTIFICATIONS,
    RESUME_SECTION_CONTACT,
    RESUME_SECTION_OTHER,
    STANDARD_RESUME_SECTIONS,
    STOPWORDS_MINI,
    deduplicate_preserve_order,
    normalize_skill_name,
)
from app.core.prompts import format_prompt
from app.models.resume_models import (
    ResumeAnalyzeRequest,
    ResumeAnalyzeResponse,
    ResumeSectionObservation,
)
from app.utils.parser import extract_resume_sections
from app.utils.text_cleanup import normalize_whitespace
from app.utils.validators import validate_non_empty_text

try:
    from app.clients.llm_client import LLMClient
except Exception:  # pragma: no cover
    LLMClient = None  # type: ignore


class ResumeAnalysisService:
    """
    Resume analysis service.

    Responsibilities:
    - analyze raw resume text
    - extract structured sections
    - detect skills / roles / contact signals
    - identify strengths, weaknesses, and missing elements
    - provide practical improvement suggestions
    - optionally enhance output with an LLM, while keeping deterministic
      heuristic behavior as the stable baseline
    """

    WORD_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-/]*")
    BULLET_PATTERN = re.compile(r"^\s*[-*•‣▪◦]\s+", re.MULTILINE)
    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    PHONE_PATTERN = re.compile(
        r"(?:(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,5}\)?[\s-]?)?\d{3,5}[\s-]?\d{4,})"
    )
    URL_PATTERN = re.compile(r"(https?://[^\s]+)")
    LINKEDIN_PATTERN = re.compile(r"(https?://)?(www\.)?linkedin\.com/[^\s]+", re.IGNORECASE)
    GITHUB_PATTERN = re.compile(r"(https?://)?(www\.)?github\.com/[^\s]+", re.IGNORECASE)
    YEAR_PATTERN = re.compile(r"\b(19|20)\d{2}\b")
    METRIC_PATTERN = re.compile(r"\b\d+(\.\d+)?%|\b\d+[kKmM]?\+?\b")
    ACTION_VERB_PATTERN = re.compile(
        r"\b(built|developed|designed|implemented|led|optimized|improved|created|engineered|automated|analyzed|delivered|architected|deployed|integrated|reduced|increased|launched|managed|collaborated|owned)\b",
        re.IGNORECASE,
    )
    DEGREE_PATTERN = re.compile(
        r"\b(bachelor|master|b\.tech|m\.tech|b\.e|m\.e|bsc|msc|phd|doctorate|degree|university|college)\b",
        re.IGNORECASE,
    )
    CERTIFICATION_PATTERN = re.compile(
        r"\b(certification|certified|aws certified|google certified|microsoft certified|oracle certified)\b",
        re.IGNORECASE,
    )

    ROLE_KEYWORDS: Tuple[str, ...] = (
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
        "product manager",
        "project manager",
        "business analyst",
        "qa engineer",
        "test engineer",
        "mobile developer",
        "android developer",
        "ios developer",
        "research intern",
        "software intern",
        "developer intern",
    )

    def __init__(self) -> None:
        self.llm_client = self._build_llm_client()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def analyze_resume(self, request: ResumeAnalyzeRequest) -> ResumeAnalyzeResponse:
        """
        Main resume analysis entrypoint.
        """
        resume_text = self._prepare_resume_text(request.resume_text)
        job_description = self._prepare_optional_text(
            getattr(request, "job_description", None),
            field_name="job_description",
            max_chars=MAX_JOB_DESCRIPTION_CHARS,
        )
        target_role = self._safe_str(getattr(request, "target_role", None))
        target_company = self._safe_str(getattr(request, "target_company", None))

        parsed_sections = self._extract_sections(resume_text)
        contact_info = self._extract_contact_info(resume_text)
        normalized_sections = self._inject_contact_section(
            parsed_sections=parsed_sections,
            contact_info=contact_info,
            resume_text=resume_text,
        )

        detected_skills = self._extract_detected_skills(
            resume_text=resume_text,
            parsed_sections=normalized_sections,
        )
        detected_roles = self._extract_detected_roles(
            resume_text=resume_text,
            target_role=target_role,
            job_description=job_description,
        )

        strengths = self._build_strengths(
            resume_text=resume_text,
            parsed_sections=normalized_sections,
            detected_skills=detected_skills,
            detected_roles=detected_roles,
            contact_info=contact_info,
            job_description=job_description,
            target_role=target_role,
        )

        weaknesses = self._build_weaknesses(
            resume_text=resume_text,
            parsed_sections=normalized_sections,
            detected_skills=detected_skills,
            contact_info=contact_info,
            job_description=job_description,
            target_role=target_role,
        )

        improvement_suggestions = self._build_improvement_suggestions(
            resume_text=resume_text,
            parsed_sections=normalized_sections,
            detected_skills=detected_skills,
            job_description=job_description,
            target_role=target_role,
        )

        section_observations = self._build_section_observations(
            resume_text=resume_text,
            parsed_sections=normalized_sections,
            detected_skills=detected_skills,
            job_description=job_description,
            target_role=target_role,
        )

        missing_elements = self._detect_missing_elements(
            parsed_sections=normalized_sections,
            contact_info=contact_info,
            resume_text=resume_text,
            target_role=target_role,
        )

        summary = self._build_summary(
            parsed_sections=normalized_sections,
            detected_skills=detected_skills,
            detected_roles=detected_roles,
            strengths=strengths,
            weaknesses=weaknesses,
            target_role=target_role,
            target_company=target_company,
        )

        llm_result = self._try_llm_enhancement(
            resume_text=resume_text,
            job_description=job_description,
            target_role=target_role,
            target_company=target_company,
        )
        if llm_result:
            strengths = deduplicate_preserve_order(
                list(map(str, llm_result.get("strengths", []))) + strengths
            )[: settings.ATS_MAX_SUGGESTIONS]

            weaknesses = deduplicate_preserve_order(
                list(map(str, llm_result.get("weaknesses", []))) + weaknesses
            )[: settings.ATS_MAX_SUGGESTIONS]

            improvement_suggestions = deduplicate_preserve_order(
                improvement_suggestions
                + list(map(str, llm_result.get("improvement_suggestions", [])))
            )[: settings.ATS_MAX_SUGGESTIONS]

            llm_missing = list(map(str, llm_result.get("missing_elements", [])))
            missing_elements = deduplicate_preserve_order(missing_elements + llm_missing)

            llm_roles = list(map(str, llm_result.get("detected_roles", [])))
            detected_roles = deduplicate_preserve_order(detected_roles + llm_roles)

            llm_skills = list(map(str, llm_result.get("detected_skills", [])))
            detected_skills = deduplicate_preserve_order(
                [normalize_skill_name(skill) for skill in detected_skills + llm_skills]
            )

            summary = str(llm_result.get("summary") or summary)

        return ResumeAnalyzeResponse(
            success=True,
            message="Resume analyzed successfully.",
            parsed_sections=normalized_sections,
            detected_skills=detected_skills,
            detected_roles=detected_roles,
            strengths=strengths,
            weaknesses=weaknesses,
            improvement_suggestions=improvement_suggestions,
            section_observations=section_observations,
            missing_elements=missing_elements,
            summary=summary,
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

    def _prepare_optional_text(
        self,
        value: Optional[str],
        *,
        field_name: str,
        max_chars: int,
    ) -> str:
        if not value:
            return ""
        text = normalize_whitespace(value)
        if len(text) > max_chars:
            raise ValueError(
                f"{field_name} exceeds maximum length of {max_chars} characters."
            )
        return text

    @staticmethod
    def _safe_str(value: Optional[Any]) -> str:
        if value is None:
            return ""
        return str(value).strip()

    # ------------------------------------------------------------------
    # Parsing / Section extraction
    # ------------------------------------------------------------------
    def _extract_sections(self, resume_text: str) -> Dict[str, str]:
        try:
            sections = extract_resume_sections(resume_text)
            if isinstance(sections, dict) and sections:
                cleaned = {
                    self._normalize_section_name(str(key)): normalize_whitespace(str(value))
                    for key, value in sections.items()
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

            detected_heading = self._looks_like_section_heading(line)
            if detected_heading:
                current_section = detected_heading
                sections.setdefault(current_section, [])
                continue

            sections.setdefault(current_section, []).append(line)

        normalized_sections = {
            self._normalize_section_name(section): normalize_whitespace("\n".join(content))
            for section, content in sections.items()
            if content
        }

        return normalized_sections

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
        if cleaned in COMMON_SECTION_ALIASES:
            return COMMON_SECTION_ALIASES[cleaned]

        if cleaned == "contact":
            return RESUME_SECTION_CONTACT
        if cleaned in {"achievement", "achievements", "awards"}:
            return RESUME_SECTION_ACHIEVEMENTS
        if cleaned in {"certification", "certifications"}:
            return RESUME_SECTION_CERTIFICATIONS
        return cleaned

    def _inject_contact_section(
        self,
        *,
        parsed_sections: Dict[str, str],
        contact_info: Dict[str, str],
        resume_text: str,
    ) -> Dict[str, str]:
        updated = dict(parsed_sections)

        if RESUME_SECTION_CONTACT not in updated:
            contact_lines: List[str] = []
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

            first_lines = [line.strip() for line in resume_text.splitlines()[:5] if line.strip()]
            if first_lines and len(contact_lines) < 2:
                probable_name = first_lines[0]
                if probable_name and len(probable_name.split()) <= 5:
                    contact_lines.insert(0, probable_name)

            if contact_lines:
                updated[RESUME_SECTION_CONTACT] = "\n".join(contact_lines)

        return updated

    # ------------------------------------------------------------------
    # Contact extraction
    # ------------------------------------------------------------------
    def _extract_contact_info(self, resume_text: str) -> Dict[str, str]:
        contact_info: Dict[str, str] = {}

        email_match = self.EMAIL_PATTERN.search(resume_text)
        phone_match = self.PHONE_PATTERN.search(resume_text)
        linkedin_match = self.LINKEDIN_PATTERN.search(resume_text)
        github_match = self.GITHUB_PATTERN.search(resume_text)

        all_urls = self.URL_PATTERN.findall(resume_text)
        portfolio_url = ""

        for url in all_urls:
            lower_url = url.lower()
            if "linkedin.com" in lower_url or "github.com" in lower_url:
                continue
            portfolio_url = url
            break

        if email_match:
            contact_info["email"] = email_match.group(0).strip()
        if phone_match:
            contact_info["phone"] = phone_match.group(0).strip()
        if linkedin_match:
            contact_info["linkedin"] = linkedin_match.group(0).strip()
        if github_match:
            contact_info["github"] = github_match.group(0).strip()
        if portfolio_url:
            contact_info["portfolio"] = portfolio_url.strip()

        return contact_info

    # ------------------------------------------------------------------
    # Skill / role extraction
    # ------------------------------------------------------------------
    def _extract_detected_skills(
        self,
        *,
        resume_text: str,
        parsed_sections: Dict[str, str],
    ) -> List[str]:
        text = resume_text.lower()

        collected = (
            self._extract_known_terms(text, KNOWN_LANGUAGES)
            + self._extract_known_terms(text, KNOWN_FRAMEWORKS)
            + self._extract_known_terms(text, KNOWN_DATABASES)
            + self._extract_known_terms(text, KNOWN_CLOUD_TOOLS)
            + self._extract_known_terms(text, KNOWN_DEV_TOOLS)
        )

        skills_text = parsed_sections.get(ATS_SECTION_SKILLS, "")
        projects_text = parsed_sections.get(ATS_SECTION_PROJECTS, "")
        experience_text = parsed_sections.get(ATS_SECTION_EXPERIENCE, "")
        certifications_text = parsed_sections.get(RESUME_SECTION_CERTIFICATIONS, "")

        candidate_skills = self._extract_candidate_keywords(
            f"{skills_text}\n{projects_text}\n{experience_text}\n{certifications_text}"
        )

        collected.extend(candidate_skills)

        return deduplicate_preserve_order(
            [normalize_skill_name(skill) for skill in collected if skill.strip()]
        )

    def _extract_detected_roles(
        self,
        *,
        resume_text: str,
        target_role: str,
        job_description: str,
    ) -> List[str]:
        source_text = f"{resume_text}\n{target_role}\n{job_description}".lower()
        roles = self._extract_known_terms(source_text, self.ROLE_KEYWORDS)

        if target_role:
            roles = deduplicate_preserve_order([target_role.strip().lower()] + roles)

        return [role.title() for role in roles[:12]]

    def _extract_known_terms(self, text: str, known_terms: Iterable[str]) -> List[str]:
        matches: List[str] = []
        padded_text = f" {text.lower()} "

        for term in known_terms:
            pattern = self._build_term_pattern(term)
            if re.search(pattern, padded_text, re.IGNORECASE):
                matches.append(normalize_skill_name(term))

        return deduplicate_preserve_order(matches)

    def _extract_candidate_keywords(self, text: str) -> List[str]:
        tokens = self.WORD_TOKEN_PATTERN.findall(text.lower())
        filtered = [
            token
            for token in tokens
            if len(token) > 2 and token not in STOPWORDS_MINI and not token.isdigit()
        ]
        counter = Counter(filtered)
        ranked = [token for token, freq in counter.most_common(80) if freq >= 2]
        return ranked[:25]

    @staticmethod
    def _build_term_pattern(term: str) -> str:
        escaped = re.escape(term.strip())
        escaped = escaped.replace(r"\ ", r"[\s\-/]+")
        return rf"(?<!\w){escaped}(?!\w)"

    # ------------------------------------------------------------------
    # Heuristic analysis
    # ------------------------------------------------------------------
    def _build_strengths(
        self,
        *,
        resume_text: str,
        parsed_sections: Dict[str, str],
        detected_skills: List[str],
        detected_roles: List[str],
        contact_info: Dict[str, str],
        job_description: str,
        target_role: str,
    ) -> List[str]:
        strengths: List[str] = []

        if contact_info.get("email") and contact_info.get("phone"):
            strengths.append("The resume includes essential contact information.")

        if contact_info.get("linkedin") or contact_info.get("github") or contact_info.get("portfolio"):
            strengths.append("The resume includes professional/profile links that improve credibility and discoverability.")

        if parsed_sections.get(ATS_SECTION_EXPERIENCE):
            strengths.append("The resume has a clearly identifiable experience section.")

        if parsed_sections.get(ATS_SECTION_PROJECTS):
            strengths.append("The projects section helps demonstrate practical application of skills.")

        if parsed_sections.get(ATS_SECTION_SKILLS):
            strengths.append("A dedicated skills section improves readability and keyword visibility.")

        if parsed_sections.get(ATS_SECTION_EDUCATION):
            strengths.append("Education details are present, which helps complete the profile.")

        if len(detected_skills) >= 8:
            strengths.append("The resume reflects a reasonably broad technical skill set.")

        if len(self.ACTION_VERB_PATTERN.findall(resume_text)) >= 4:
            strengths.append("The resume uses action-oriented language in multiple bullets.")

        if len(self.METRIC_PATTERN.findall(resume_text)) >= 2:
            strengths.append("The resume includes measurable outcomes or numerical signals in places.")

        if detected_roles:
            strengths.append(
                f"The resume shows alignment with roles such as {', '.join(detected_roles[:3])}."
            )

        if target_role and self._role_alignment_signal(resume_text, target_role):
            strengths.append(f"The resume appears directionally aligned with the target role of {target_role}.")

        if job_description:
            matched_to_jd = self._match_resume_to_job_context(
                resume_text=resume_text,
                job_description=job_description,
                detected_skills=detected_skills,
            )
            if matched_to_jd:
                strengths.append(
                    f"The resume already reflects job-relevant technologies such as {', '.join(matched_to_jd[:5])}."
                )

        return deduplicate_preserve_order(strengths)[: settings.ATS_MAX_SUGGESTIONS]

    def _build_weaknesses(
        self,
        *,
        resume_text: str,
        parsed_sections: Dict[str, str],
        detected_skills: List[str],
        contact_info: Dict[str, str],
        job_description: str,
        target_role: str,
    ) -> List[str]:
        weaknesses: List[str] = []

        if not contact_info.get("email"):
            weaknesses.append("The resume does not clearly expose an email address.")
        if not contact_info.get("phone"):
            weaknesses.append("The resume does not clearly expose a phone number.")

        if not parsed_sections.get(ATS_SECTION_SUMMARY):
            weaknesses.append("A professional summary is missing or not clearly identifiable.")

        if not parsed_sections.get(ATS_SECTION_SKILLS):
            weaknesses.append("A dedicated skills section is missing, reducing quick scannability.")

        if not parsed_sections.get(ATS_SECTION_PROJECTS):
            weaknesses.append("A projects section is missing or too weak to support technical positioning.")

        if not parsed_sections.get(ATS_SECTION_EXPERIENCE):
            weaknesses.append("An experience section is missing or not clearly identifiable.")

        if len(detected_skills) < 5:
            weaknesses.append("The resume does not clearly surface enough technical skills or tools.")

        weak_phrase_count = sum(
            len(re.findall(rf"\b{re.escape(phrase)}\b", resume_text, re.IGNORECASE))
            for phrase in COMMON_RESUME_WEAK_WORDS
        )
        if weak_phrase_count >= 2:
            weaknesses.append("Some bullets use weaker phrasing that reduces professional impact.")

        if len(self.METRIC_PATTERN.findall(resume_text)) == 0:
            weaknesses.append("There is little visible quantified impact in the current resume wording.")

        if job_description:
            missing_against_jd = self._detect_missing_against_job_context(
                resume_text=resume_text,
                job_description=job_description,
                detected_skills=detected_skills,
            )
            if missing_against_jd:
                weaknesses.append(
                    f"Some important job-relevant keywords are not clearly represented, including {', '.join(missing_against_jd[:5])}."
                )

        if target_role and not self._role_alignment_signal(resume_text, target_role):
            weaknesses.append(
                f"The resume could be positioned more directly toward the target role of {target_role}."
            )

        return deduplicate_preserve_order(weaknesses)[: settings.ATS_MAX_SUGGESTIONS]

    def _build_improvement_suggestions(
        self,
        *,
        resume_text: str,
        parsed_sections: Dict[str, str],
        detected_skills: List[str],
        job_description: str,
        target_role: str,
    ) -> List[str]:
        suggestions: List[str] = []

        if not parsed_sections.get(ATS_SECTION_SUMMARY):
            role_fragment = f" for the {target_role}" if target_role else ""
            suggestions.append(
                f"Add a concise professional summary{role_fragment} highlighting core strengths, technologies, and career direction."
            )

        if not parsed_sections.get(ATS_SECTION_SKILLS):
            suggestions.append(
                "Add a dedicated skills section grouped into categories such as languages, frameworks, databases, tools, and cloud."
            )

        if len(self.ACTION_VERB_PATTERN.findall(resume_text)) < 4:
            suggestions.append(
                "Rewrite bullets with stronger action verbs to improve clarity and professional impact."
            )

        if len(self.METRIC_PATTERN.findall(resume_text)) == 0:
            suggestions.append(
                "Where truthful, add metrics such as percentage improvements, scale, counts, or delivery outcomes."
            )

        if parsed_sections.get(ATS_SECTION_PROJECTS):
            suggestions.append(
                "Strengthen project bullets by emphasizing technologies used, your role, and the outcome or impact."
            )
        else:
            suggestions.append(
                "Add a projects section to demonstrate practical application of your technical skills."
            )

        if job_description:
            missing_keywords = self._detect_missing_against_job_context(
                resume_text=resume_text,
                job_description=job_description,
                detected_skills=detected_skills,
            )
            if missing_keywords:
                suggestions.append(
                    f"Tailor the resume more directly to the target job by truthfully incorporating relevant keywords such as {', '.join(missing_keywords[:5])} where supported by your real work."
                )

        if target_role:
            suggestions.append(
                f"Prioritize experiences and projects that most strongly support the {target_role} role near the top of the resume."
            )

        if not parsed_sections.get(ATS_SECTION_EDUCATION):
            suggestions.append(
                "Add or clarify education details so the resume presents a complete profile."
            )

        return deduplicate_preserve_order(suggestions)[: settings.ATS_MAX_SUGGESTIONS]

    def _build_section_observations(
        self,
        *,
        resume_text: str,
        parsed_sections: Dict[str, str],
        detected_skills: List[str],
        job_description: str,
        target_role: str,
    ) -> List[ResumeSectionObservation]:
        observations: List[ResumeSectionObservation] = []

        observations.append(
            self._make_section_observation(
                section=RESUME_SECTION_CONTACT,
                content=parsed_sections.get(RESUME_SECTION_CONTACT, ""),
                note=self._contact_section_note(parsed_sections.get(RESUME_SECTION_CONTACT, ""), resume_text),
            )
        )

        observations.append(
            self._make_section_observation(
                section=ATS_SECTION_SUMMARY,
                content=parsed_sections.get(ATS_SECTION_SUMMARY, ""),
                note=self._summary_section_note(parsed_sections.get(ATS_SECTION_SUMMARY, ""), target_role),
            )
        )

        observations.append(
            self._make_section_observation(
                section=ATS_SECTION_SKILLS,
                content=parsed_sections.get(ATS_SECTION_SKILLS, ""),
                note=self._skills_section_note(parsed_sections.get(ATS_SECTION_SKILLS, ""), detected_skills),
            )
        )

        observations.append(
            self._make_section_observation(
                section=ATS_SECTION_EXPERIENCE,
                content=parsed_sections.get(ATS_SECTION_EXPERIENCE, ""),
                note=self._experience_section_note(parsed_sections.get(ATS_SECTION_EXPERIENCE, "")),
            )
        )

        observations.append(
            self._make_section_observation(
                section=ATS_SECTION_PROJECTS,
                content=parsed_sections.get(ATS_SECTION_PROJECTS, ""),
                note=self._projects_section_note(
                    parsed_sections.get(ATS_SECTION_PROJECTS, ""),
                    job_description,
                ),
            )
        )

        observations.append(
            self._make_section_observation(
                section=ATS_SECTION_EDUCATION,
                content=parsed_sections.get(ATS_SECTION_EDUCATION, ""),
                note=self._education_section_note(parsed_sections.get(ATS_SECTION_EDUCATION, "")),
            )
        )

        if parsed_sections.get(RESUME_SECTION_CERTIFICATIONS):
            observations.append(
                self._make_section_observation(
                    section=RESUME_SECTION_CERTIFICATIONS,
                    content=parsed_sections.get(RESUME_SECTION_CERTIFICATIONS, ""),
                    note=self._certifications_section_note(parsed_sections.get(RESUME_SECTION_CERTIFICATIONS, "")),
                )
            )

        if parsed_sections.get(RESUME_SECTION_ACHIEVEMENTS):
            observations.append(
                self._make_section_observation(
                    section=RESUME_SECTION_ACHIEVEMENTS,
                    content=parsed_sections.get(RESUME_SECTION_ACHIEVEMENTS, ""),
                    note="Achievements section is present and may help strengthen differentiation if it includes relevant accomplishments.",
                )
            )

        if parsed_sections.get(RESUME_SECTION_OTHER):
            observations.append(
                self._make_section_observation(
                    section=RESUME_SECTION_OTHER,
                    content=parsed_sections.get(RESUME_SECTION_OTHER, ""),
                    note="There is additional uncategorized content that may benefit from clearer grouping into standard resume sections.",
                )
            )

        return observations

    def _detect_missing_elements(
        self,
        *,
        parsed_sections: Dict[str, str],
        contact_info: Dict[str, str],
        resume_text: str,
        target_role: str,
    ) -> List[str]:
        missing: List[str] = []

        if not contact_info.get("email"):
            missing.append("email")
        if not contact_info.get("phone"):
            missing.append("phone")
        if not parsed_sections.get(ATS_SECTION_SUMMARY):
            missing.append("professional summary")
        if not parsed_sections.get(ATS_SECTION_SKILLS):
            missing.append("skills section")
        if not parsed_sections.get(ATS_SECTION_EXPERIENCE):
            missing.append("experience section")
        if not parsed_sections.get(ATS_SECTION_PROJECTS):
            missing.append("projects section")
        if not parsed_sections.get(ATS_SECTION_EDUCATION):
            missing.append("education section")

        if not contact_info.get("linkedin"):
            missing.append("LinkedIn profile")
        if not contact_info.get("github") and self._looks_technical_resume(resume_text, target_role):
            missing.append("GitHub profile")

        return deduplicate_preserve_order(missing)

    def _build_summary(
        self,
        *,
        parsed_sections: Dict[str, str],
        detected_skills: List[str],
        detected_roles: List[str],
        strengths: List[str],
        weaknesses: List[str],
        target_role: str,
        target_company: str,
    ) -> str:
        total_sections = len([value for value in parsed_sections.values() if value.strip()])
        skills_preview = ", ".join(detected_skills[:5]) if detected_skills else "limited clearly surfaced technical skills"
        roles_preview = ", ".join(detected_roles[:3]) if detected_roles else "no strongly inferred target roles"
        role_fragment = f" for the {target_role} role" if target_role else ""
        company_fragment = f" at {target_company}" if target_company else ""

        if total_sections >= 5 and len(strengths) >= len(weaknesses):
            return (
                f"The resume is reasonably well structured{role_fragment}{company_fragment}, with {total_sections} identifiable sections. "
                f"It shows evidence of skills such as {skills_preview} and aligns with roles like {roles_preview}. "
                f"The strongest opportunities now are mainly around sharpening positioning, impact wording, and relevance."
            )

        return (
            f"The resume has a workable foundation{role_fragment}{company_fragment}, with {total_sections} identifiable sections, "
            f"but it would benefit from stronger structure, clearer impact, and better surfacing of relevant skills. "
            f"Currently visible strengths include {skills_preview}, while positioning toward {roles_preview} can be improved further."
        )

    # ------------------------------------------------------------------
    # Section observation helpers
    # ------------------------------------------------------------------
    def _make_section_observation(
        self,
        *,
        section: str,
        content: str,
        note: str,
    ) -> ResumeSectionObservation:
        return ResumeSectionObservation(
            section=section,
            present=bool(content and content.strip()),
            content_preview=(content[:250] if content else ""),
            note=note,
        )

    def _contact_section_note(self, content: str, resume_text: str) -> str:
        if not content:
            return "Contact information is incomplete or not clearly grouped in a dedicated header section."

        has_email = bool(self.EMAIL_PATTERN.search(content) or self.EMAIL_PATTERN.search(resume_text))
        has_phone = bool(self.PHONE_PATTERN.search(content) or self.PHONE_PATTERN.search(resume_text))

        if has_email and has_phone:
            return "Contact section is present and includes essential contact details."
        return "Contact section exists but may need clearer presentation of core contact details."

    def _summary_section_note(self, content: str, target_role: str) -> str:
        if not content:
            return "Professional summary is missing."
        word_count = len(content.split())
        if 25 <= word_count <= 90:
            if target_role:
                return f"Summary is present and can be strengthened further to target the {target_role} role more explicitly."
            return "Summary is present and reasonably sized."
        return "Summary exists but may be too short or too long for strongest impact."

    def _skills_section_note(self, content: str, detected_skills: List[str]) -> str:
        if not content:
            return "Skills section is missing."
        if len(detected_skills) >= 8:
            return "Skills section appears reasonably rich and diverse."
        if len(detected_skills) >= 4:
            return "Skills section exists but can be expanded or grouped more clearly."
        return "Skills section exists but currently exposes limited technical breadth."

    def _experience_section_note(self, content: str) -> str:
        if not content:
            return "Experience section is missing."
        bullet_count = len(self.BULLET_PATTERN.findall(content))
        action_count = len(self.ACTION_VERB_PATTERN.findall(content))
        metric_count = len(self.METRIC_PATTERN.findall(content))

        if bullet_count >= 3 and action_count >= 3 and metric_count >= 1:
            return "Experience section is present and shows reasonably strong bullet quality."
        if metric_count == 0:
            return "Experience section is present but would be stronger with quantified outcomes where truthful."
        return "Experience section exists but can be made more results-oriented and concise."

    def _projects_section_note(self, content: str, job_description: str) -> str:
        if not content:
            return "Projects section is missing."
        if job_description:
            hits = self._match_resume_to_job_context(
                resume_text=content,
                job_description=job_description,
                detected_skills=[],
            )
            if hits:
                return f"Projects section includes job-relevant signals such as {', '.join(hits[:4])}."
        return "Projects section is present and can be improved by emphasizing technologies, ownership, and impact."

    def _education_section_note(self, content: str) -> str:
        if not content:
            return "Education section is missing."
        if self.DEGREE_PATTERN.search(content):
            return "Education section is present and includes recognizable academic details."
        return "Education section exists but may need clearer degree, institution, or date details."

    def _certifications_section_note(self, content: str) -> str:
        if not content:
            return "Certifications section is missing."
        if self.CERTIFICATION_PATTERN.search(content):
            return "Certifications section is present and can help strengthen keyword relevance if kept current."
        return "Certifications section exists but may need clearer formatting or naming."

    # ------------------------------------------------------------------
    # Job-context helpers
    # ------------------------------------------------------------------
    def _match_resume_to_job_context(
        self,
        *,
        resume_text: str,
        job_description: str,
        detected_skills: List[str],
    ) -> List[str]:
        jd_terms = self._top_job_context_terms(job_description)
        resume_lower = resume_text.lower()
        skill_set = {normalize_skill_name(skill) for skill in detected_skills}

        matched: List[str] = []
        for term in jd_terms:
            normalized = normalize_skill_name(term)
            if normalized in skill_set:
                matched.append(normalized)
                continue
            if re.search(self._build_term_pattern(term), resume_lower, re.IGNORECASE):
                matched.append(normalized)

        return deduplicate_preserve_order(matched)

    def _detect_missing_against_job_context(
        self,
        *,
        resume_text: str,
        job_description: str,
        detected_skills: List[str],
    ) -> List[str]:
        matched = set(
            self._match_resume_to_job_context(
                resume_text=resume_text,
                job_description=job_description,
                detected_skills=detected_skills,
            )
        )
        top_terms = [normalize_skill_name(term) for term in self._top_job_context_terms(job_description)]
        missing = [term for term in top_terms if term not in matched]
        return deduplicate_preserve_order(missing)[:10]

    def _top_job_context_terms(self, job_description: str) -> List[str]:
        text = job_description.lower()

        explicit = (
            self._extract_known_terms(text, KNOWN_LANGUAGES)
            + self._extract_known_terms(text, KNOWN_FRAMEWORKS)
            + self._extract_known_terms(text, KNOWN_DATABASES)
            + self._extract_known_terms(text, KNOWN_CLOUD_TOOLS)
            + self._extract_known_terms(text, KNOWN_DEV_TOOLS)
            + self._extract_known_terms(text, self.ROLE_KEYWORDS)
        )

        tokens = [
            token
            for token in self.WORD_TOKEN_PATTERN.findall(text)
            if len(token) > 2 and token not in STOPWORDS_MINI
        ]
        ranked = [token for token, freq in Counter(tokens).most_common(25) if freq >= 2]

        return deduplicate_preserve_order(explicit + ranked)[:20]

    # ------------------------------------------------------------------
    # Misc heuristics
    # ------------------------------------------------------------------
    def _role_alignment_signal(self, resume_text: str, target_role: str) -> bool:
        if not target_role:
            return False
        return bool(
            re.search(self._build_term_pattern(target_role), resume_text.lower(), re.IGNORECASE)
        )

    def _looks_technical_resume(self, resume_text: str, target_role: str) -> bool:
        technical_signals = set(
            self._extract_known_terms(
                f"{resume_text.lower()} {target_role.lower()}",
                KNOWN_LANGUAGES + KNOWN_FRAMEWORKS + KNOWN_DATABASES + KNOWN_CLOUD_TOOLS,
            )
        )
        return len(technical_signals) >= 4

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
        target_role: str,
        target_company: str,
    ) -> Optional[Dict[str, Any]]:
        if not self.llm_client:
            return None

        try:
            prompt = format_prompt(
                "resume_analysis",
                resume_text=resume_text,
                job_description=job_description or "N/A",
                target_role=target_role or "N/A",
                target_company=target_company or "N/A",
            )

            raw = self.llm_client.generate_json(  # type: ignore[attr-defined]
                system_prompt=prompt["system"],
                user_prompt=prompt["user"],
                temperature=0.1,
                max_tokens=1800,
            )
            if not isinstance(raw, dict):
                return None
            return raw
        except Exception:
            return None