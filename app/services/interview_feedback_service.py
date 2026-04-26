# ai-engine/app/services/interview_feedback_service.py

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

from app.core.config import settings
from app.core.constants import (
    INTERVIEW_TYPE_BEHAVIORAL,
    INTERVIEW_TYPE_HR,
    INTERVIEW_TYPE_SYSTEM_DESIGN,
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
    detect_language_code,
    language_instruction_suffix,
    normalize_language_code,
)
from app.core.prompts import format_prompt

try:
    from app.clients.llm_client import LLMClient
except Exception:  # pragma: no cover
    LLMClient = None  # type: ignore


class InterviewFeedbackService:
    """
    Interview feedback generation service.

    Responsibilities:
    - evaluate a candidate answer against the question and optional ideal points
    - generate structured feedback
    - identify strengths, weaknesses, missed points, and suggestions
    - optionally use LLM enhancement while keeping a deterministic fallback
    """

    WORD_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-/]*")
    SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
    FILLER_PATTERN = re.compile(
        r"\b(um|uh|like|you know|basically|actually|i mean|sort of|kind of)\b",
        re.IGNORECASE,
    )
    ACTION_PATTERN = re.compile(
        r"\b(designed|built|developed|implemented|optimized|analyzed|deployed|led|created|improved|managed|solved|debugged|scaled)\b",
        re.IGNORECASE,
    )
    STRUCTURE_PATTERN = re.compile(
        r"\b(first|second|third|because|therefore|however|for example|for instance|in summary|overall)\b",
        re.IGNORECASE,
    )

    BEHAVIORAL_SIGNALS: Tuple[str, ...] = (
        "team",
        "stakeholder",
        "conflict",
        "deadline",
        "ownership",
        "responsibility",
        "challenge",
        "learned",
        "result",
        "outcome",
        "collaboration",
        "decision",
    )

    SYSTEM_DESIGN_SIGNALS: Tuple[str, ...] = (
        "scalability",
        "availability",
        "latency",
        "throughput",
        "database",
        "cache",
        "queue",
        "load balancer",
        "fault tolerance",
        "partitioning",
        "replication",
        "monitoring",
        "observability",
        "consistency",
    )

    TECHNICAL_SIGNALS: Tuple[str, ...] = (
        "algorithm",
        "time complexity",
        "space complexity",
        "debugging",
        "testing",
        "api",
        "database",
        "security",
        "authentication",
        "authorization",
        "performance",
        "optimization",
        "architecture",
    )

    def __init__(self) -> None:
        self.llm_client = self._build_llm_client()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def generate_feedback(self, request: Any) -> Any:
        """
        Main feedback generation entrypoint.

        Supports tolerant request payloads from Pydantic models or dict-like objects.
        """
        payload = self._extract_request_payload(request)

        question = self._required_text(
            payload.get("question"),
            field_name="question",
        )
        answer = self._required_text(
            payload.get("answer"),
            field_name="answer",
        )
        target_role = self._safe_str(
            payload.get("target_role") or payload.get("role")
        )
        job_description = self._safe_str(payload.get("job_description"))
        ideal_points = self._normalize_ideal_points(
            payload.get("ideal_points")
            or payload.get("reference_answer")
            or payload.get("expected_points")
        )
        requested_language = self._safe_str(payload.get("language"))
        interview_type = self._infer_interview_type(
            payload=payload,
            question=question,
            job_description=job_description,
        )

        language = normalize_language_code(
            requested_language
            or detect_language_code(f"{question}\n{answer}\n{job_description}")
        )

        context = self._build_context(
            question=question,
            answer=answer,
            target_role=target_role,
            job_description=job_description,
            ideal_points=ideal_points,
            language=language,
            interview_type=interview_type,
        )

        llm_result = self._try_llm_feedback(context=context)
        if llm_result:
            overall_feedback = self._safe_str(llm_result.get("overall_feedback"))
            strengths = self._normalize_string_list(llm_result.get("strengths"))
            weaknesses = self._normalize_string_list(llm_result.get("weaknesses"))
            missed_points = self._normalize_string_list(llm_result.get("missed_points"))
            communication_feedback = self._safe_str(
                llm_result.get("communication_feedback")
            )
            technical_feedback = self._safe_str(llm_result.get("technical_feedback"))
            suggestions = self._normalize_string_list(llm_result.get("suggestions"))

            if overall_feedback:
                return self._build_response(
                    overall_feedback=overall_feedback,
                    strengths=strengths or self._build_strengths(context),
                    weaknesses=weaknesses or self._build_weaknesses(context),
                    missed_points=missed_points or self._build_missed_points(context),
                    communication_feedback=communication_feedback
                    or self._build_communication_feedback(context),
                    technical_feedback=technical_feedback
                    or self._build_technical_feedback(context),
                    suggestions=suggestions or self._build_suggestions(context),
                )

        overall_feedback = self._build_overall_feedback(context)
        strengths = self._build_strengths(context)
        weaknesses = self._build_weaknesses(context)
        missed_points = self._build_missed_points(context)
        communication_feedback = self._build_communication_feedback(context)
        technical_feedback = self._build_technical_feedback(context)
        suggestions = self._build_suggestions(context)

        return self._build_response(
            overall_feedback=overall_feedback,
            strengths=strengths,
            weaknesses=weaknesses,
            missed_points=missed_points,
            communication_feedback=communication_feedback,
            technical_feedback=technical_feedback,
            suggestions=suggestions,
        )

    # ------------------------------------------------------------------
    # Request helpers
    # ------------------------------------------------------------------
    def _extract_request_payload(self, request: Any) -> Dict[str, Any]:
        if request is None:
            raise ValueError("Interview feedback request is required.")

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

    def _required_text(self, value: Any, *, field_name: str) -> str:
        cleaned = self._safe_str(value)
        if not cleaned:
            raise ValueError(f"{field_name} is required.")
        return cleaned

    def _normalize_ideal_points(self, value: Any) -> List[str]:
        if not value:
            return []

        if isinstance(value, list):
            items = [self._safe_str(item) for item in value if self._safe_str(item)]
            return deduplicate_preserve_order(items)

        if isinstance(value, dict):
            items = [
                self._safe_str(item)
                for item in value.values()
                if self._safe_str(item)
            ]
            return deduplicate_preserve_order(items)

        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            lines = [
                line.strip("-•* \t")
                for line in raw.splitlines()
                if line.strip("-•* \t")
            ]
            if len(lines) > 1:
                return deduplicate_preserve_order(lines)

            split_items = [
                part.strip()
                for part in re.split(r"[;,]\s*|\.\s+", raw)
                if part.strip()
            ]
            return deduplicate_preserve_order(split_items)

        return []

    # ------------------------------------------------------------------
    # Context building
    # ------------------------------------------------------------------
    def _build_context(
        self,
        *,
        question: str,
        answer: str,
        target_role: str,
        job_description: str,
        ideal_points: List[str],
        language: str,
        interview_type: str,
    ) -> Dict[str, Any]:
        answer_keywords = self._extract_keywords(answer)
        question_keywords = self._extract_keywords(question)
        jd_keywords = self._extract_keywords(job_description)
        role_keywords = self._extract_keywords(target_role)

        answer_sentences = self._split_sentences(answer)
        answer_word_count = len(self.WORD_TOKEN_PATTERN.findall(answer))
        filler_count = len(self.FILLER_PATTERN.findall(answer))
        structure_signals = len(self.STRUCTURE_PATTERN.findall(answer))
        action_signals = len(self.ACTION_PATTERN.findall(answer))

        ideal_matches = self._match_ideal_points(answer=answer, ideal_points=ideal_points)
        missed_points = [
            point for point in ideal_points if point not in ideal_matches
        ]

        return {
            "question": question,
            "answer": answer,
            "target_role": target_role,
            "job_description": job_description,
            "ideal_points": ideal_points,
            "language": language,
            "interview_type": interview_type,
            "question_keywords": question_keywords,
            "answer_keywords": answer_keywords,
            "jd_keywords": jd_keywords,
            "role_keywords": role_keywords,
            "answer_sentences": answer_sentences,
            "answer_word_count": answer_word_count,
            "filler_count": filler_count,
            "structure_signals": structure_signals,
            "action_signals": action_signals,
            "ideal_matches": ideal_matches,
            "heuristic_missed_points": missed_points,
            "alignment_score": self._estimate_alignment_score(
                question=question,
                answer=answer,
                question_keywords=question_keywords,
                jd_keywords=jd_keywords,
                role_keywords=role_keywords,
                ideal_points=ideal_points,
            ),
        }

    def _infer_interview_type(
        self,
        *,
        payload: Dict[str, Any],
        question: str,
        job_description: str,
    ) -> str:
        explicit = self._safe_str(payload.get("interview_type")).lower()
        if explicit:
            return explicit

        lowered = f"{question}\n{job_description}".lower()
        if any(signal in lowered for signal in self.SYSTEM_DESIGN_SIGNALS):
            return INTERVIEW_TYPE_SYSTEM_DESIGN
        if any(
            signal in lowered
            for signal in ("tell me about a time", "situation", "conflict", "team")
        ):
            return INTERVIEW_TYPE_BEHAVIORAL
        if any(signal in lowered for signal in ("why do you want", "motivation", "strengths", "weaknesses")):
            return INTERVIEW_TYPE_HR
        return "technical"

    # ------------------------------------------------------------------
    # Heuristic analysis
    # ------------------------------------------------------------------
    def _build_overall_feedback(self, context: Dict[str, Any]) -> str:
        alignment_score = context["alignment_score"]
        interview_type = context["interview_type"]
        role = context["target_role"]

        if alignment_score >= 80:
            tone = "strong"
        elif alignment_score >= 60:
            tone = "solid"
        elif alignment_score >= 40:
            tone = "partially effective"
        else:
            tone = "weak"

        role_fragment = f" for a {role}" if role else ""
        type_fragment = (
            "behavioral"
            if interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}
            else "technical"
            if interview_type != INTERVIEW_TYPE_SYSTEM_DESIGN
            else "system design"
        )

        if alignment_score >= 80:
            return (
                f"This is a {tone} {type_fragment} answer{role_fragment}. "
                f"It addresses the question directly, includes relevant detail, and demonstrates reasonably clear thinking."
            )

        if alignment_score >= 60:
            return (
                f"This is a {tone} {type_fragment} answer{role_fragment}. "
                f"It covers the core idea, but it would be stronger with more depth, sharper structure, or clearer evidence."
            )

        return (
            f"This is a {tone} {type_fragment} answer{role_fragment}. "
            f"It needs clearer structure, stronger relevance to the question, and more complete supporting detail."
        )

    def _build_strengths(self, context: Dict[str, Any]) -> List[str]:
        strengths: List[str] = []
        answer = context["answer"]
        alignment_score = context["alignment_score"]
        ideal_matches = context["ideal_matches"]
        answer_word_count = context["answer_word_count"]
        structure_signals = context["structure_signals"]
        action_signals = context["action_signals"]
        interview_type = context["interview_type"]

        if alignment_score >= 65:
            strengths.append("The answer is reasonably relevant to the question.")

        if ideal_matches:
            strengths.append(
                f"The answer covers important expected points such as {', '.join(ideal_matches[:3])}."
            )

        if 50 <= answer_word_count <= 220:
            strengths.append("The answer has a workable level of detail without being extremely short.")

        if structure_signals >= 2:
            strengths.append("The answer shows signs of logical structure and explanation flow.")

        if action_signals >= 1 and interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
            strengths.append("The answer includes action-oriented phrasing that helps show ownership.")

        if interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN and self._contains_any(
            answer, self.SYSTEM_DESIGN_SIGNALS
        ):
            strengths.append("The answer touches on useful system design concerns or trade-offs.")

        if interview_type not in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR} and self._contains_technical_signals(answer):
            strengths.append("The answer includes technical terminology relevant to the discussion.")

        return deduplicate_preserve_order(strengths)[: settings.ATS_MAX_SUGGESTIONS]

    def _build_weaknesses(self, context: Dict[str, Any]) -> List[str]:
        weaknesses: List[str] = []
        answer = context["answer"]
        alignment_score = context["alignment_score"]
        filler_count = context["filler_count"]
        answer_word_count = context["answer_word_count"]
        ideal_points = context["ideal_points"]
        heuristic_missed_points = context["heuristic_missed_points"]
        interview_type = context["interview_type"]

        if alignment_score < 60:
            weaknesses.append("The answer does not stay tightly focused on the question.")

        if answer_word_count < 35:
            weaknesses.append("The answer is too brief to demonstrate depth or confidence.")
        elif answer_word_count > 300:
            weaknesses.append("The answer may be longer than necessary and could be made more concise.")

        if filler_count >= 3:
            weaknesses.append("Frequent filler language reduces clarity and confidence.")

        if ideal_points and heuristic_missed_points:
            weaknesses.append(
                f"Some expected points are missing, including {', '.join(heuristic_missed_points[:3])}."
            )

        if interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
            if not self._contains_any(answer, ("result", "outcome", "learned")):
                weaknesses.append("The answer would be stronger with a clearer result or takeaway.")
        else:
            if not self._contains_technical_signals(answer):
                weaknesses.append("The answer lacks enough concrete technical explanation.")

        if not self._has_clear_structure(answer):
            weaknesses.append("The answer could be organized more clearly into a logical flow.")

        return deduplicate_preserve_order(weaknesses)[: settings.ATS_MAX_SUGGESTIONS]

    def _build_missed_points(self, context: Dict[str, Any]) -> List[str]:
        ideal_points = context["ideal_points"]
        missed = context["heuristic_missed_points"]

        if ideal_points:
            return deduplicate_preserve_order(missed)[:6]

        fallback: List[str] = []
        interview_type = context["interview_type"]
        answer = context["answer"]

        if interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
            if not self._contains_any(answer, ("situation", "context")):
                fallback.append("Clear context or situation framing")
            if not self._contains_any(answer, ("result", "outcome", "impact")):
                fallback.append("Outcome or result")
            if not self._contains_any(answer, ("learned", "improve", "next time")):
                fallback.append("Learning or reflection")
        elif interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
            if not self._contains_any(answer, ("trade-off", "tradeoff")):
                fallback.append("Trade-off discussion")
            if not self._contains_any(answer, ("scale", "scalability", "availability")):
                fallback.append("Scalability or reliability considerations")
            if not self._contains_any(answer, ("monitoring", "observability")):
                fallback.append("Observability or operational thinking")
        else:
            if not self._contains_any(answer, ("example", "for example")):
                fallback.append("Concrete example")
            if not self._contains_any(answer, ("because", "therefore", "so that")):
                fallback.append("Clear reasoning behind the approach")
            if not self._contains_technical_signals(answer):
                fallback.append("More technical depth")

        return deduplicate_preserve_order(fallback)[:6]

    def _build_communication_feedback(self, context: Dict[str, Any]) -> str:
        answer_word_count = context["answer_word_count"]
        filler_count = context["filler_count"]
        structure_signals = context["structure_signals"]
        sentence_count = len(context["answer_sentences"])

        comments: List[str] = []

        if answer_word_count < 35:
            comments.append("The answer is concise, but too short to fully communicate thought process.")
        elif answer_word_count > 300:
            comments.append("The answer contains useful detail, but could be made more concise and easier to follow.")
        else:
            comments.append("The answer length is generally reasonable for spoken interview communication.")

        if structure_signals >= 2:
            comments.append("There are useful signals of structure and sequencing.")
        else:
            comments.append("A clearer structure would make the answer easier to follow.")

        if filler_count >= 3:
            comments.append("Reducing filler language would improve confidence and polish.")

        if sentence_count <= 1:
            comments.append("Breaking the explanation into smaller steps would improve clarity.")

        return " ".join(comments).strip()

    def _build_technical_feedback(self, context: Dict[str, Any]) -> str:
        interview_type = context["interview_type"]
        answer = context["answer"]
        ideal_matches = context["ideal_matches"]
        heuristic_missed_points = context["heuristic_missed_points"]

        if interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
            parts = [
                "From a content perspective, the answer would be stronger with clearer ownership, decision-making, and measurable outcome."
            ]
            if ideal_matches:
                parts.append(
                    f"It does cover relevant points such as {', '.join(ideal_matches[:2])}."
                )
            if heuristic_missed_points:
                parts.append(
                    f"It still misses detail around {', '.join(heuristic_missed_points[:2])}."
                )
            return " ".join(parts).strip()

        parts = []
        if self._contains_technical_signals(answer):
            parts.append("The answer includes relevant technical terminology.")
        else:
            parts.append("The answer needs more concrete technical depth and explanation.")

        if interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
            if self._contains_any(answer, ("trade-off", "tradeoff")):
                parts.append("There is some awareness of design trade-offs.")
            else:
                parts.append("It would be stronger with explicit trade-off analysis.")

        if ideal_matches:
            parts.append(
                f"Covered points include {', '.join(ideal_matches[:2])}."
            )

        if heuristic_missed_points:
            parts.append(
                f"Missing technical detail includes {', '.join(heuristic_missed_points[:2])}."
            )

        return " ".join(parts).strip()

    def _build_suggestions(self, context: Dict[str, Any]) -> List[str]:
        suggestions: List[str] = []
        interview_type = context["interview_type"]
        answer = context["answer"]
        heuristic_missed_points = context["heuristic_missed_points"]

        if interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
            suggestions.append(
                "Use a clear Situation → Action → Result structure to make the answer easier to follow."
            )
            if not self._contains_any(answer, ("result", "outcome", "impact")):
                suggestions.append(
                    "Finish with a concrete result, impact, or lesson learned."
                )
        elif interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
            suggestions.append(
                "Explicitly discuss architecture trade-offs, scale assumptions, and failure handling."
            )
            if not self._contains_any(answer, ("monitoring", "observability")):
                suggestions.append(
                    "Add how you would monitor, test, or validate the design in production."
                )
        else:
            suggestions.append(
                "Support the answer with a concrete technical example, decision, or debugging step."
            )
            if not self._contains_technical_signals(answer):
                suggestions.append(
                    "Use more precise technical language to demonstrate depth and confidence."
                )

        if heuristic_missed_points:
            suggestions.append(
                f"Address missing areas such as {', '.join(heuristic_missed_points[:3])}."
            )

        if context["filler_count"] >= 3:
            suggestions.append(
                "Reduce filler words and pause briefly instead when thinking."
            )

        if not self._has_clear_structure(answer):
            suggestions.append(
                "Organize the answer into 2–4 clear steps so the reasoning is easier to follow."
            )

        return deduplicate_preserve_order(suggestions)[: settings.ATS_MAX_SUGGESTIONS]

    # ------------------------------------------------------------------
    # Alignment / matching helpers
    # ------------------------------------------------------------------
    def _estimate_alignment_score(
        self,
        *,
        question: str,
        answer: str,
        question_keywords: List[str],
        jd_keywords: List[str],
        role_keywords: List[str],
        ideal_points: List[str],
    ) -> int:
        answer_lower = answer.lower()
        score = 35

        matched_question_keywords = sum(
            1
            for keyword in question_keywords[:12]
            if re.search(self._build_term_pattern(keyword), answer_lower, re.IGNORECASE)
        )
        score += min(25, matched_question_keywords * 4)

        matched_jd_keywords = sum(
            1
            for keyword in jd_keywords[:10]
            if re.search(self._build_term_pattern(keyword), answer_lower, re.IGNORECASE)
        )
        score += min(15, matched_jd_keywords * 2)

        matched_role_keywords = sum(
            1
            for keyword in role_keywords[:6]
            if re.search(self._build_term_pattern(keyword), answer_lower, re.IGNORECASE)
        )
        score += min(10, matched_role_keywords * 2)

        ideal_matches = self._match_ideal_points(answer=answer, ideal_points=ideal_points)
        score += min(20, len(ideal_matches) * 5)

        if self._has_clear_structure(answer):
            score += 5

        return max(0, min(100, score))

    def _match_ideal_points(
        self,
        *,
        answer: str,
        ideal_points: List[str],
    ) -> List[str]:
        if not ideal_points:
            return []

        answer_lower = answer.lower()
        matched: List[str] = []

        for point in ideal_points:
            point_clean = point.strip()
            if not point_clean:
                continue

            if re.search(self._build_term_pattern(point_clean), answer_lower, re.IGNORECASE):
                matched.append(point_clean)
                continue

            point_keywords = self._extract_keywords(point_clean)
            overlap = sum(
                1
                for keyword in point_keywords
                if re.search(self._build_term_pattern(keyword), answer_lower, re.IGNORECASE)
            )
            if point_keywords and overlap >= max(1, len(point_keywords) // 2):
                matched.append(point_clean)

        return deduplicate_preserve_order(matched)

    # ------------------------------------------------------------------
    # Keyword helpers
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
            + self._extract_known_terms(lowered, self.TECHNICAL_SIGNALS)
            + self._extract_known_terms(lowered, self.SYSTEM_DESIGN_SIGNALS)
            + self._extract_known_terms(lowered, self.BEHAVIORAL_SIGNALS)
        )

        tokens = [
            token
            for token in self.WORD_TOKEN_PATTERN.findall(lowered)
            if len(token) > 2
            and token not in STOPWORDS_MINI
            and not token.isdigit()
        ]
        ranked = [token for token, _ in Counter(tokens).most_common(25)]
        collected.extend(ranked)

        return deduplicate_preserve_order([normalize_skill_name(item) for item in collected])[:25]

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
    # Text analysis helpers
    # ------------------------------------------------------------------
    def _split_sentences(self, text: str) -> List[str]:
        if not text:
            return []
        parts = self.SENTENCE_SPLIT_PATTERN.split(text.strip())
        return [part.strip() for part in parts if part.strip()]

    def _has_clear_structure(self, text: str) -> bool:
        sentences = self._split_sentences(text)
        if len(sentences) >= 2:
            return True
        if self.STRUCTURE_PATTERN.search(text):
            return True
        return False

    def _contains_technical_signals(self, text: str) -> bool:
        lowered = text.lower()
        return any(
            signal in lowered
            for signal in (
                *self.TECHNICAL_SIGNALS,
                *KNOWN_LANGUAGES,
                *KNOWN_FRAMEWORKS,
                *KNOWN_DATABASES,
                *KNOWN_CLOUD_TOOLS,
            )
        )

    @staticmethod
    def _contains_any(text: str, values: Iterable[str]) -> bool:
        lowered = text.lower()
        return any(value.lower() in lowered for value in values)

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

    def _try_llm_feedback(self, *, context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.llm_client:
            return None

        try:
            prompt = format_prompt(
                "interview_feedback",
                question=context["question"],
                answer=context["answer"],
                target_role=context["target_role"] or "N/A",
                job_description=context["job_description"] or "N/A",
                ideal_points="\n".join(context["ideal_points"]) if context["ideal_points"] else "N/A",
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
                temperature=0.2,
                max_tokens=1400,
            )
            return raw if isinstance(raw, dict) else None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Response helpers
    # ------------------------------------------------------------------
    def _build_response(
        self,
        *,
        overall_feedback: str,
        strengths: List[str],
        weaknesses: List[str],
        missed_points: List[str],
        communication_feedback: str,
        technical_feedback: str,
        suggestions: List[str],
    ) -> Any:
        return {
            "success": True,
            "message": "Interview feedback generated successfully.",
            "overall_feedback": overall_feedback,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "missed_points": missed_points,
            "communication_feedback": communication_feedback,
            "technical_feedback": technical_feedback,
            "suggestions": suggestions,
        }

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