# ai-engine/app/services/interview_question_service.py

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from app.core.config import settings
from app.core.constants import (
    INTERVIEW_DIFFICULTY_EASY,
    INTERVIEW_DIFFICULTY_HARD,
    INTERVIEW_DIFFICULTY_MEDIUM,
    INTERVIEW_QUESTION_CATEGORY_BEHAVIORAL,
    INTERVIEW_QUESTION_CATEGORY_CONCEPTUAL,
    INTERVIEW_QUESTION_CATEGORY_DEBUGGING,
    INTERVIEW_QUESTION_CATEGORY_PROJECT,
    INTERVIEW_QUESTION_CATEGORY_SCENARIO,
    INTERVIEW_QUESTION_CATEGORY_SYSTEM_DESIGN,
    INTERVIEW_TYPE_BEHAVIORAL,
    INTERVIEW_TYPE_HR,
    INTERVIEW_TYPE_MIXED,
    INTERVIEW_TYPE_SYSTEM_DESIGN,
    INTERVIEW_TYPE_TECHNICAL,
    KNOWN_CLOUD_TOOLS,
    KNOWN_DATABASES,
    KNOWN_DEV_TOOLS,
    KNOWN_FRAMEWORKS,
    KNOWN_LANGUAGES,
    MAX_INTERVIEW_HISTORY_ITEMS,
    STOPWORDS_MINI,
    deduplicate_preserve_order,
    normalize_skill_name,
)
from app.core.language import (
    detect_language_code,
    language_instruction_suffix,
    normalize_language_code,
)
from app.core.prompts import format_prompt

try:
    from app.clients.llm_client import LLMClient
except Exception:  # pragma: no cover
    LLMClient = None  # type: ignore


class InterviewQuestionService:
    """
    Interview question generation service.

    Responsibilities:
    - generate role-aware interview questions
    - adapt by interview type and difficulty
    - use resume + job description context when available
    - avoid repeating previous questions
    - provide expected focus and follow-up suggestions
    - optionally use an LLM while keeping deterministic fallback logic
    """

    WORD_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-/]*")
    BULLET_PATTERN = re.compile(r"^\s*[-*•‣▪◦]\s+", re.MULTILINE)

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
        "security engineer",
        "cybersecurity analyst",
        "product manager",
        "business analyst",
        "qa engineer",
        "test engineer",
        "android developer",
        "ios developer",
    )

    BEHAVIORAL_THEMES: Tuple[str, ...] = (
        "ownership",
        "teamwork",
        "conflict",
        "leadership",
        "deadline pressure",
        "communication",
        "stakeholder management",
        "failure",
        "learning",
        "decision making",
    )

    SYSTEM_DESIGN_THEMES: Tuple[str, ...] = (
        "scalability",
        "availability",
        "caching",
        "database design",
        "api design",
        "fault tolerance",
        "rate limiting",
        "microservices",
        "queueing",
        "observability",
    )

    TECHNICAL_THEMES: Tuple[str, ...] = (
        "data structures",
        "algorithms",
        "api design",
        "database design",
        "testing",
        "debugging",
        "performance optimization",
        "object oriented programming",
        "system design",
        "security",
    )

    def __init__(self) -> None:
        self.llm_client = self._build_llm_client()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def generate_question(self, request: Any) -> Any:
        """
        Main question-generation entrypoint.

        Supports tolerant request shapes from Pydantic models or dict-like objects.
        """
        payload = self._extract_request_payload(request)

        target_role = self._safe_str(
            payload.get("target_role") or payload.get("role")
        )
        interview_type = self._normalize_interview_type(
            payload.get("interview_type")
        )
        difficulty = self._normalize_difficulty(payload.get("difficulty"))
        resume_text = self._prepare_optional_text(payload.get("resume_text"))
        job_description = self._prepare_optional_text(payload.get("job_description"))
        previous_questions = self._normalize_history(
            payload.get("previous_questions") or payload.get("history")
        )
        requested_language = self._safe_str(payload.get("language"))
        language = normalize_language_code(
            requested_language or detect_language_code(
                f"{resume_text}\n{job_description}".strip()
            )
        )

        context = self._build_context(
            target_role=target_role,
            interview_type=interview_type,
            difficulty=difficulty,
            resume_text=resume_text,
            job_description=job_description,
            previous_questions=previous_questions,
            language=language,
        )

        llm_result = self._try_llm_generation(context=context)
        if llm_result:
            question = self._safe_str(llm_result.get("question"))
            if question and not self._is_repeated_question(question, previous_questions):
                question_type = self._safe_str(
                    llm_result.get("question_type")
                ) or self._resolve_question_type(context["category"])
                category = self._safe_str(
                    llm_result.get("category")
                ) or context["category"]
                expected_focus = self._normalize_string_list(
                    llm_result.get("expected_focus")
                ) or self._build_expected_focus(context)
                follow_ups = self._normalize_string_list(
                    llm_result.get("follow_up_suggestions")
                ) or self._build_follow_up_suggestions(
                    category=category,
                    difficulty=difficulty,
                    target_role=target_role,
                    context_keywords=context["priority_keywords"],
                )

                return self._build_response(
                    question=question,
                    question_type=question_type,
                    category=category,
                    difficulty=difficulty,
                    expected_focus=expected_focus,
                    follow_up_suggestions=follow_ups,
                )

        question = self._build_question(context)
        category = context["category"]
        question_type = self._resolve_question_type(category)
        expected_focus = self._build_expected_focus(context)
        follow_ups = self._build_follow_up_suggestions(
            category=category,
            difficulty=difficulty,
            target_role=target_role,
            context_keywords=context["priority_keywords"],
        )

        return self._build_response(
            question=question,
            question_type=question_type,
            category=category,
            difficulty=difficulty,
            expected_focus=expected_focus,
            follow_up_suggestions=follow_ups,
        )

    # ------------------------------------------------------------------
    # Request / payload helpers
    # ------------------------------------------------------------------
    def _extract_request_payload(self, request: Any) -> Dict[str, Any]:
        if request is None:
            raise ValueError("Interview question request is required.")

        if isinstance(request, dict):
            return dict(request)

        if hasattr(request, "model_dump"):
            return request.model_dump()

        if hasattr(request, "dict"):
            return request.dict()  # type: ignore[call-arg]

        if hasattr(request, "__dict__"):
            return vars(request)

        raise ValueError("Unsupported request payload type.")

    @staticmethod
    def _safe_str(value: Optional[Any]) -> str:
        return "" if value is None else str(value).strip()

    def _prepare_optional_text(self, value: Optional[Any]) -> str:
        if value is None:
            return ""
        return self._safe_str(value)

    def _normalize_history(self, value: Any) -> List[str]:
        if not value:
            return []

        items: List[str] = []

        if isinstance(value, list):
            for entry in value:
                if isinstance(entry, str):
                    cleaned = entry.strip()
                    if cleaned:
                        items.append(cleaned)
                elif isinstance(entry, dict):
                    maybe_question = (
                        entry.get("question")
                        or entry.get("text")
                        or entry.get("content")
                    )
                    cleaned = self._safe_str(maybe_question)
                    if cleaned:
                        items.append(cleaned)
        elif isinstance(value, str):
            cleaned = value.strip()
            if cleaned:
                items.append(cleaned)

        return deduplicate_preserve_order(items)[:MAX_INTERVIEW_HISTORY_ITEMS]

    def _normalize_interview_type(self, value: Any) -> str:
        cleaned = self._safe_str(value).lower()
        if cleaned in {
            INTERVIEW_TYPE_TECHNICAL,
            INTERVIEW_TYPE_HR,
            INTERVIEW_TYPE_BEHAVIORAL,
            INTERVIEW_TYPE_SYSTEM_DESIGN,
            INTERVIEW_TYPE_MIXED,
        }:
            return cleaned
        return INTERVIEW_TYPE_TECHNICAL

    def _normalize_difficulty(self, value: Any) -> str:
        cleaned = self._safe_str(value).lower()
        if cleaned in {
            INTERVIEW_DIFFICULTY_EASY,
            INTERVIEW_DIFFICULTY_MEDIUM,
            INTERVIEW_DIFFICULTY_HARD,
        }:
            return cleaned
        return INTERVIEW_DIFFICULTY_MEDIUM

    # ------------------------------------------------------------------
    # Context building
    # ------------------------------------------------------------------
    def _build_context(
        self,
        *,
        target_role: str,
        interview_type: str,
        difficulty: str,
        resume_text: str,
        job_description: str,
        previous_questions: List[str],
        language: str,
    ) -> Dict[str, Any]:
        resume_keywords = self._extract_resume_keywords(resume_text)
        jd_keywords = self._extract_job_keywords(job_description)
        priority_keywords = self._resolve_priority_keywords(
            target_role=target_role,
            interview_type=interview_type,
            resume_keywords=resume_keywords,
            jd_keywords=jd_keywords,
        )
        category = self._resolve_category(
            interview_type=interview_type,
            difficulty=difficulty,
            priority_keywords=priority_keywords,
            resume_text=resume_text,
            job_description=job_description,
        )
        project_signals = self._extract_project_signals(resume_text)

        return {
            "target_role": target_role,
            "interview_type": interview_type,
            "difficulty": difficulty,
            "resume_text": resume_text,
            "job_description": job_description,
            "previous_questions": previous_questions,
            "language": language,
            "resume_keywords": resume_keywords,
            "jd_keywords": jd_keywords,
            "priority_keywords": priority_keywords,
            "category": category,
            "project_signals": project_signals,
        }

    def _extract_resume_keywords(self, text: str) -> List[str]:
        lowered = text.lower()
        collected = (
            self._extract_known_terms(lowered, KNOWN_LANGUAGES)
            + self._extract_known_terms(lowered, KNOWN_FRAMEWORKS)
            + self._extract_known_terms(lowered, KNOWN_DATABASES)
            + self._extract_known_terms(lowered, KNOWN_CLOUD_TOOLS)
            + self._extract_known_terms(lowered, KNOWN_DEV_TOOLS)
            + self._extract_known_terms(lowered, self.ROLE_KEYWORDS)
        )

        candidate_tokens = self._extract_candidate_tokens(lowered)
        collected.extend(candidate_tokens[:20])

        return deduplicate_preserve_order(collected)

    def _extract_job_keywords(self, text: str) -> List[str]:
        lowered = text.lower()
        collected = (
            self._extract_known_terms(lowered, KNOWN_LANGUAGES)
            + self._extract_known_terms(lowered, KNOWN_FRAMEWORKS)
            + self._extract_known_terms(lowered, KNOWN_DATABASES)
            + self._extract_known_terms(lowered, KNOWN_CLOUD_TOOLS)
            + self._extract_known_terms(lowered, KNOWN_DEV_TOOLS)
            + self._extract_known_terms(lowered, self.ROLE_KEYWORDS)
            + self._extract_known_terms(lowered, self.TECHNICAL_THEMES)
            + self._extract_known_terms(lowered, self.SYSTEM_DESIGN_THEMES)
        )

        candidate_tokens = self._extract_candidate_tokens(lowered)
        collected.extend(candidate_tokens[:25])

        return deduplicate_preserve_order(collected)

    def _extract_project_signals(self, text: str) -> List[str]:
        if not text:
            return []

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        project_lines = [
            line for line in lines
            if self.BULLET_PATTERN.match(line) or len(line.split()) >= 6
        ]

        signals: List[str] = []
        for line in project_lines[:20]:
            lowered = line.lower()
            for keyword in (
                self._extract_known_terms(lowered, KNOWN_LANGUAGES)
                + self._extract_known_terms(lowered, KNOWN_FRAMEWORKS)
                + self._extract_known_terms(lowered, KNOWN_DATABASES)
                + self._extract_known_terms(lowered, KNOWN_CLOUD_TOOLS)
            ):
                signals.append(keyword)

        return deduplicate_preserve_order(signals)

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

    def _extract_candidate_tokens(self, text: str) -> List[str]:
        tokens = [
            token
            for token in self.WORD_TOKEN_PATTERN.findall(text.lower())
            if len(token) > 2
            and token not in STOPWORDS_MINI
            and not token.isdigit()
        ]
        ranked = [token for token, _ in Counter(tokens).most_common(40)]
        return ranked

    def _resolve_priority_keywords(
        self,
        *,
        target_role: str,
        interview_type: str,
        resume_keywords: List[str],
        jd_keywords: List[str],
    ) -> List[str]:
        prioritized: List[str] = []

        if target_role:
            prioritized.append(target_role.lower())

        if interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
            prioritized.extend(self.SYSTEM_DESIGN_THEMES)
        elif interview_type == INTERVIEW_TYPE_BEHAVIORAL:
            prioritized.extend(self.BEHAVIORAL_THEMES)
        else:
            prioritized.extend(jd_keywords[:12])
            prioritized.extend(resume_keywords[:10])

        return deduplicate_preserve_order(
            [normalize_skill_name(item) for item in prioritized if item]
        )[:20]

    def _resolve_category(
        self,
        *,
        interview_type: str,
        difficulty: str,
        priority_keywords: List[str],
        resume_text: str,
        job_description: str,
    ) -> str:
        if interview_type == INTERVIEW_TYPE_BEHAVIORAL:
            return INTERVIEW_QUESTION_CATEGORY_BEHAVIORAL
        if interview_type == INTERVIEW_TYPE_HR:
            return INTERVIEW_QUESTION_CATEGORY_BEHAVIORAL
        if interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
            return INTERVIEW_QUESTION_CATEGORY_SYSTEM_DESIGN

        lowered_context = f"{resume_text}\n{job_description}".lower()

        if any(
            term in lowered_context
            for term in ("project", "built", "developed", "implemented", "designed")
        ):
            if difficulty == INTERVIEW_DIFFICULTY_EASY:
                return INTERVIEW_QUESTION_CATEGORY_PROJECT
            if difficulty == INTERVIEW_DIFFICULTY_HARD:
                return INTERVIEW_QUESTION_CATEGORY_SCENARIO

        if any(
            keyword in priority_keywords
            for keyword in (
                "debugging",
                "testing",
                "api development",
                "performance optimization",
            )
        ):
            return INTERVIEW_QUESTION_CATEGORY_DEBUGGING

        if difficulty == INTERVIEW_DIFFICULTY_HARD:
            return INTERVIEW_QUESTION_CATEGORY_SCENARIO

        return INTERVIEW_QUESTION_CATEGORY_CONCEPTUAL

    # ------------------------------------------------------------------
    # Question generation
    # ------------------------------------------------------------------
    def _build_question(self, context: Dict[str, Any]) -> str:
        category = context["category"]
        target_role = context["target_role"]
        difficulty = context["difficulty"]
        keywords = context["priority_keywords"]
        previous_questions = context["previous_questions"]
        project_signals = context["project_signals"]

        question_builders = {
            INTERVIEW_QUESTION_CATEGORY_CONCEPTUAL: self._build_conceptual_question,
            INTERVIEW_QUESTION_CATEGORY_PROJECT: self._build_project_question,
            INTERVIEW_QUESTION_CATEGORY_BEHAVIORAL: self._build_behavioral_question,
            INTERVIEW_QUESTION_CATEGORY_DEBUGGING: self._build_debugging_question,
            INTERVIEW_QUESTION_CATEGORY_SCENARIO: self._build_scenario_question,
            INTERVIEW_QUESTION_CATEGORY_SYSTEM_DESIGN: self._build_system_design_question,
        }

        builder = question_builders.get(
            category,
            self._build_conceptual_question,
        )

        for _ in range(6):
            candidate = builder(
                target_role=target_role,
                difficulty=difficulty,
                keywords=keywords,
                project_signals=project_signals,
            )
            if not self._is_repeated_question(candidate, previous_questions):
                return self._append_language_style(candidate, context["language"])

            keywords = keywords[1:] + keywords[:1] if keywords else keywords

        fallback = (
            f"Can you walk me through a recent project or experience that best prepared you for the {target_role or 'role'}?"
        )
        return self._append_language_style(fallback, context["language"])

    def _build_conceptual_question(
        self,
        *,
        target_role: str,
        difficulty: str,
        keywords: List[str],
        project_signals: List[str],
    ) -> str:
        focus = self._prettify_skill(
            self._pick_best_keyword(keywords, default="system design")
        )

        if difficulty == INTERVIEW_DIFFICULTY_EASY:
            return (
                f"What is {focus}, and why is it important in a {target_role or 'software'} role?"
            )
        if difficulty == INTERVIEW_DIFFICULTY_HARD:
            return (
                f"How would you explain the trade-offs involved in using {focus} in a production-grade {target_role or 'software'} system?"
            )
        return (
            f"Can you explain {focus} and describe how you would apply it in a real-world {target_role or 'software'} project?"
        )

    def _build_project_question(
        self,
        *,
        target_role: str,
        difficulty: str,
        keywords: List[str],
        project_signals: List[str],
    ) -> str:
        focus = self._prettify_skill(
            self._pick_best_keyword(project_signals or keywords, default="your core tech stack")
        )

        if difficulty == INTERVIEW_DIFFICULTY_EASY:
            return (
                f"Can you describe a project where you used {focus} and explain your specific contribution?"
            )
        if difficulty == INTERVIEW_DIFFICULTY_HARD:
            return (
                f"Tell me about a technically challenging project involving {focus}. What trade-offs did you make, and how did you validate the outcome?"
            )
        return (
            f"Walk me through a project where you used {focus}. What problem were you solving, what decisions did you make, and what was the result?"
        )

    def _build_behavioral_question(
        self,
        *,
        target_role: str,
        difficulty: str,
        keywords: List[str],
        project_signals: List[str],
    ) -> str:
        theme = self._pick_behavioral_theme(keywords)

        if difficulty == INTERVIEW_DIFFICULTY_EASY:
            return (
                f"Can you tell me about a time when you demonstrated {theme} during a project or team assignment?"
            )
        if difficulty == INTERVIEW_DIFFICULTY_HARD:
            return (
                f"Describe a situation where you had to balance {theme} with technical constraints in a {target_role or 'project'} context. What did you do, and what would you improve now?"
            )
        return (
            f"Tell me about a time when {theme} was critical to the success of your work. What was your role, and what was the outcome?"
        )

    def _build_debugging_question(
        self,
        *,
        target_role: str,
        difficulty: str,
        keywords: List[str],
        project_signals: List[str],
    ) -> str:
        focus = self._prettify_skill(
            self._pick_best_keyword(keywords, default="a backend service")
        )

        if difficulty == INTERVIEW_DIFFICULTY_EASY:
            return (
                f"If a feature built with {focus} stopped working unexpectedly, how would you begin debugging it?"
            )
        if difficulty == INTERVIEW_DIFFICULTY_HARD:
            return (
                f"Suppose a production issue appears in a system involving {focus} under high load. How would you isolate the root cause and decide on a safe fix?"
            )
        return (
            f"Imagine you are debugging an issue related to {focus}. What steps would you take to identify the cause and verify the fix?"
        )

    def _build_scenario_question(
        self,
        *,
        target_role: str,
        difficulty: str,
        keywords: List[str],
        project_signals: List[str],
    ) -> str:
        focus = self._prettify_skill(
            self._pick_best_keyword(keywords, default="a distributed system")
        )

        if difficulty == INTERVIEW_DIFFICULTY_HARD:
            return (
                f"You are asked to improve reliability and performance in a system using {focus}. How would you approach the problem, what trade-offs would you consider, and how would you measure success?"
            )
        return (
            f"Suppose you join a team working on {focus} for a {target_role or 'technical'} product. What would your first steps be to understand the system and make meaningful improvements?"
        )

    def _build_system_design_question(
        self,
        *,
        target_role: str,
        difficulty: str,
        keywords: List[str],
        project_signals: List[str],
    ) -> str:
        focus = self._prettify_skill(
            self._pick_best_keyword(keywords, default="a scalable service")
        )

        if difficulty == INTERVIEW_DIFFICULTY_EASY:
            return (
                f"How would you design a simple system around {focus}, and what core components would you include first?"
            )
        if difficulty == INTERVIEW_DIFFICULTY_HARD:
            return (
                f"Design a scalable and fault-tolerant system involving {focus}. How would you handle capacity planning, failure scenarios, data consistency, and observability?"
            )
        return (
            f"Design a production-ready system related to {focus}. What components would you choose, how would they interact, and what trade-offs would guide your design?"
        )

    # ------------------------------------------------------------------
    # Response enrichment
    # ------------------------------------------------------------------
    def _build_expected_focus(self, context: Dict[str, Any]) -> List[str]:
        category = context["category"]
        difficulty = context["difficulty"]
        role = context["target_role"]
        keywords = context["priority_keywords"]

        focus: List[str] = []

        if role:
            focus.append(f"Role relevance for {role}")

        if category == INTERVIEW_QUESTION_CATEGORY_BEHAVIORAL:
            focus.extend(
                [
                    "Situation and context",
                    "Your specific responsibility",
                    "Decision making",
                    "Outcome and learning",
                ]
            )
        elif category == INTERVIEW_QUESTION_CATEGORY_PROJECT:
            focus.extend(
                [
                    "Problem being solved",
                    "Your contribution",
                    "Technical decisions",
                    "Result and impact",
                ]
            )
        elif category == INTERVIEW_QUESTION_CATEGORY_DEBUGGING:
            focus.extend(
                [
                    "Root-cause investigation",
                    "Debugging methodology",
                    "Validation of the fix",
                ]
            )
        elif category == INTERVIEW_QUESTION_CATEGORY_SYSTEM_DESIGN:
            focus.extend(
                [
                    "Architecture components",
                    "Trade-offs",
                    "Scalability and reliability",
                    "Data flow",
                ]
            )
        else:
            focus.extend(
                [
                    "Core concept clarity",
                    "Practical application",
                    "Trade-offs",
                ]
            )

        if difficulty == INTERVIEW_DIFFICULTY_HARD:
            focus.append("Depth of reasoning")

        if keywords:
            focus.append(
                f"Relevant technologies such as {', '.join(self._prettify_skill(item) for item in keywords[:3])}"
            )

        return deduplicate_preserve_order(focus)[:6]

    def _build_follow_up_suggestions(
        self,
        *,
        category: str,
        difficulty: str,
        target_role: str,
        context_keywords: List[str],
    ) -> List[str]:
        focus = self._prettify_skill(
            self._pick_best_keyword(context_keywords, default="the core technology")
        )

        follow_ups: List[str] = []

        if category == INTERVIEW_QUESTION_CATEGORY_BEHAVIORAL:
            follow_ups.extend(
                [
                    "What alternatives did you consider?",
                    "How did you measure success?",
                    "What would you do differently now?",
                ]
            )
        elif category == INTERVIEW_QUESTION_CATEGORY_PROJECT:
            follow_ups.extend(
                [
                    "Why did you choose that approach?",
                    f"What challenges came up while working with {focus}?",
                    "How did you validate the result?",
                ]
            )
        elif category == INTERVIEW_QUESTION_CATEGORY_DEBUGGING:
            follow_ups.extend(
                [
                    "What signals would help you narrow down the issue?",
                    "How would you prevent the issue from recurring?",
                    "How would you communicate the incident to the team?",
                ]
            )
        elif category == INTERVIEW_QUESTION_CATEGORY_SYSTEM_DESIGN:
            follow_ups.extend(
                [
                    "How would the design change at 10x scale?",
                    "What failure points concern you most?",
                    "How would you monitor and test the design?",
                ]
            )
        else:
            follow_ups.extend(
                [
                    "Can you give a practical example?",
                    "What trade-offs are most important here?",
                    f"How does this relate to a {target_role or 'real-world'} role?",
                ]
            )

        if difficulty == INTERVIEW_DIFFICULTY_HARD:
            follow_ups.append("What edge cases or failure scenarios would you consider?")

        return deduplicate_preserve_order(follow_ups)[:5]

    def _resolve_question_type(self, category: str) -> str:
        mapping = {
            INTERVIEW_QUESTION_CATEGORY_CONCEPTUAL: "conceptual",
            INTERVIEW_QUESTION_CATEGORY_PROJECT: "project_based",
            INTERVIEW_QUESTION_CATEGORY_BEHAVIORAL: "behavioral",
            INTERVIEW_QUESTION_CATEGORY_DEBUGGING: "debugging",
            INTERVIEW_QUESTION_CATEGORY_SCENARIO: "scenario_based",
            INTERVIEW_QUESTION_CATEGORY_SYSTEM_DESIGN: "system_design",
        }
        return mapping.get(category, "conceptual")

    def _build_response(
        self,
        *,
        question: str,
        question_type: str,
        category: str,
        difficulty: str,
        expected_focus: List[str],
        follow_up_suggestions: List[str],
    ) -> Any:
        """
        Returns a dict-shaped response that is compatible with typical Pydantic
        response_model parsing in FastAPI.
        """
        return {
            "success": True,
            "message": "Interview question generated successfully.",
            "question": question,
            "question_type": question_type,
            "category": category,
            "difficulty": difficulty,
            "expected_focus": expected_focus,
            "follow_up_suggestions": follow_up_suggestions,
        }

    # ------------------------------------------------------------------
    # Repeat protection
    # ------------------------------------------------------------------
    def _is_repeated_question(
        self,
        question: str,
        previous_questions: Sequence[str],
    ) -> bool:
        normalized_candidate = self._normalize_for_compare(question)
        if not normalized_candidate:
            return False

        for previous in previous_questions:
            normalized_previous = self._normalize_for_compare(previous)
            if not normalized_previous:
                continue
            if normalized_candidate == normalized_previous:
                return True
            if normalized_candidate in normalized_previous or normalized_previous in normalized_candidate:
                return True
        return False

    @staticmethod
    def _normalize_for_compare(text: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()

    # ------------------------------------------------------------------
    # Prompt / LLM integration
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

    def _try_llm_generation(self, *, context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.llm_client:
            return None

        try:
            prompt = format_prompt(
                "interview_question",
                target_role=context["target_role"] or "N/A",
                interview_type=context["interview_type"],
                difficulty=context["difficulty"],
                resume_text=context["resume_text"] or "N/A",
                job_description=context["job_description"] or "N/A",
                previous_questions="\n".join(context["previous_questions"]) or "N/A",
                language=context["language"],
            )

            system_prompt = (
                prompt["system"].rstrip()
                + "\n"
                + language_instruction_suffix(context["language"])
            )

            raw = self.llm_client.generate_json(  # type: ignore[attr-defined]
                system_prompt=system_prompt,
                user_prompt=prompt["user"],
                temperature=0.3,
                max_tokens=1200,
            )
            return raw if isinstance(raw, dict) else None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Misc helpers
    # ------------------------------------------------------------------
    def _pick_best_keyword(
        self,
        keywords: List[str],
        *,
        default: str,
    ) -> str:
        for keyword in keywords:
            cleaned = normalize_skill_name(keyword)
            if cleaned and cleaned not in STOPWORDS_MINI:
                return cleaned
        return normalize_skill_name(default)

    def _pick_behavioral_theme(self, keywords: List[str]) -> str:
        for keyword in keywords:
            lowered = keyword.lower()
            if lowered in self.BEHAVIORAL_THEMES:
                return lowered
        return "ownership"

    @staticmethod
    def _build_term_pattern(term: str) -> str:
        escaped = re.escape(term.strip())
        escaped = escaped.replace(r"\ ", r"[\s\-/]+")
        return rf"(?<!\w){escaped}(?!\w)"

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
    def _prettify_skill(skill: str) -> str:
        normalized = normalize_skill_name(skill)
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
            "rest api": "REST API",
            "api design": "API Design",
            "database design": "Database Design",
            "system design": "System Design",
            "machine learning": "Machine Learning",
            "deep learning": "Deep Learning",
            "object oriented programming": "Object-Oriented Programming",
        }
        return special_map.get(normalized, normalized.title())

    def _append_language_style(self, question: str, language: str) -> str:
        """
        For now, deterministic fallback stays in English.
        This method exists so multilingual generation can be expanded later.
        """
        _ = language
        return question