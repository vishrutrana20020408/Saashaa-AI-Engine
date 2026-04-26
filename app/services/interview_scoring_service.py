# ai-engine/app/services/interview_scoring_service.py

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

from app.core.config import settings
from app.core.constants import (
    INTERVIEW_DEFAULT_DIMENSION_WEIGHTS,
    INTERVIEW_SCORE_BAND_AVERAGE,
    INTERVIEW_SCORE_BAND_EXCELLENT,
    INTERVIEW_SCORE_BAND_GOOD,
    INTERVIEW_SCORE_BAND_POOR,
    INTERVIEW_SCORE_BAND_STRONG,
    INTERVIEW_SCORING_DIMENSIONS,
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
    resolve_interview_score_band,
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


class InterviewScoringService:
    """
    Interview answer scoring service.

    Responsibilities:
    - score candidate answers across multiple dimensions
    - support rubric / ideal-point aware evaluation
    - produce an overall score, score band, dimension scores, and summary
    - optionally enhance with an LLM while keeping deterministic fallback logic
    """

    WORD_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-/]*")
    SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
    FILLER_PATTERN = re.compile(
        r"\b(um|uh|like|you know|basically|actually|i mean|sort of|kind of)\b",
        re.IGNORECASE,
    )
    ACTION_PATTERN = re.compile(
        r"\b(designed|built|developed|implemented|optimized|analyzed|deployed|led|created|improved|managed|solved|debugged|scaled|owned|delivered)\b",
        re.IGNORECASE,
    )
    STRUCTURE_PATTERN = re.compile(
        r"\b(first|second|third|because|therefore|however|for example|for instance|in summary|overall|specifically)\b",
        re.IGNORECASE,
    )
    CONFIDENCE_PATTERN = re.compile(
        r"\b(i would|i will|i chose|i decided|i prioritized|my approach|i believe|i recommend)\b",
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
        "impact",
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
        "trade-off",
        "tradeoff",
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
        "edge case",
        "root cause",
    )

    def __init__(self) -> None:
        self.llm_client = self._build_llm_client()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def score_answer(self, request: Any) -> Any:
        """
        Main interview scoring entrypoint.
        """
        payload = self._extract_request_payload(request)

        question = self._required_text(payload.get("question"), field_name="question")
        answer = self._required_text(payload.get("answer"), field_name="answer")
        target_role = self._safe_str(payload.get("target_role") or payload.get("role"))
        rubric = self._normalize_rubric(payload.get("rubric"))
        ideal_points = self._normalize_ideal_points(
            payload.get("ideal_points")
            or payload.get("reference_answer")
            or payload.get("expected_points")
        )
        requested_language = self._safe_str(payload.get("language"))
        interview_type = self._infer_interview_type(
            payload=payload,
            question=question,
            rubric=rubric,
        )

        language = normalize_language_code(
            requested_language or detect_language_code(f"{question}\n{answer}")
        )

        context = self._build_context(
            question=question,
            answer=answer,
            target_role=target_role,
            rubric=rubric,
            ideal_points=ideal_points,
            interview_type=interview_type,
            language=language,
        )

        llm_result = self._try_llm_scoring(context=context)
        if llm_result:
            overall_score = llm_result.get("overall_score")
            dimension_scores = llm_result.get("dimension_scores")
            summary = self._safe_str(llm_result.get("summary"))
            recommendations = self._normalize_string_list(
                llm_result.get("improvement_recommendations")
            )

            if isinstance(overall_score, (int, float)) and isinstance(dimension_scores, dict):
                normalized_dimension_scores = self._normalize_dimension_scores(
                    dimension_scores
                )
                final_score = int(max(0, min(100, round(float(overall_score)))))
                return self._build_response(
                    overall_score=final_score,
                    score_band=resolve_interview_score_band(final_score),
                    dimension_scores=normalized_dimension_scores,
                    summary=summary or self._build_summary(final_score, normalized_dimension_scores, context),
                    improvement_recommendations=recommendations
                    or self._build_recommendations(normalized_dimension_scores, context),
                )

        dimension_scores = self._score_dimensions(context)
        overall_score = self._compute_overall_score(
            dimension_scores=dimension_scores,
            rubric=rubric,
        )
        summary = self._build_summary(overall_score, dimension_scores, context)
        improvement_recommendations = self._build_recommendations(
            dimension_scores,
            context,
        )

        return self._build_response(
            overall_score=overall_score,
            score_band=resolve_interview_score_band(overall_score),
            dimension_scores=dimension_scores,
            summary=summary,
            improvement_recommendations=improvement_recommendations,
        )

    # ------------------------------------------------------------------
    # Request helpers
    # ------------------------------------------------------------------
    def _extract_request_payload(self, request: Any) -> Dict[str, Any]:
        if request is None:
            raise ValueError("Interview scoring request is required.")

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

    def _normalize_rubric(self, value: Any) -> Dict[str, float]:
        """
        Supports:
        - dict weights
        - list of rubric items
        - free text (ignored, fallback to defaults)
        """
        if isinstance(value, dict):
            normalized: Dict[str, float] = {}
            for key, item in value.items():
                cleaned_key = self._safe_str(key).lower()
                if cleaned_key not in INTERVIEW_SCORING_DIMENSIONS:
                    continue
                try:
                    numeric = float(item)
                except Exception:
                    continue
                if numeric >= 0:
                    normalized[cleaned_key] = numeric
            return normalized

        if isinstance(value, list):
            normalized = {}
            for item in value:
                if isinstance(item, dict):
                    key = self._safe_str(item.get("dimension") or item.get("name")).lower()
                    if key not in INTERVIEW_SCORING_DIMENSIONS:
                        continue
                    try:
                        numeric = float(item.get("weight", 0))
                    except Exception:
                        continue
                    if numeric >= 0:
                        normalized[key] = numeric
            return normalized

        return {}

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
        rubric: Dict[str, float],
        ideal_points: List[str],
        interview_type: str,
        language: str,
    ) -> Dict[str, Any]:
        question_keywords = self._extract_keywords(question)
        answer_keywords = self._extract_keywords(answer)
        role_keywords = self._extract_keywords(target_role)

        answer_sentences = self._split_sentences(answer)
        answer_word_count = len(self.WORD_TOKEN_PATTERN.findall(answer))
        filler_count = len(self.FILLER_PATTERN.findall(answer))
        structure_signals = len(self.STRUCTURE_PATTERN.findall(answer))
        action_signals = len(self.ACTION_PATTERN.findall(answer))
        confidence_signals = len(self.CONFIDENCE_PATTERN.findall(answer))

        ideal_matches = self._match_ideal_points(answer=answer, ideal_points=ideal_points)
        ideal_coverage_ratio = (
            len(ideal_matches) / len(ideal_points) if ideal_points else 0.0
        )

        return {
            "question": question,
            "answer": answer,
            "target_role": target_role,
            "rubric": rubric,
            "ideal_points": ideal_points,
            "interview_type": interview_type,
            "language": language,
            "question_keywords": question_keywords,
            "answer_keywords": answer_keywords,
            "role_keywords": role_keywords,
            "answer_sentences": answer_sentences,
            "answer_word_count": answer_word_count,
            "filler_count": filler_count,
            "structure_signals": structure_signals,
            "action_signals": action_signals,
            "confidence_signals": confidence_signals,
            "ideal_matches": ideal_matches,
            "ideal_coverage_ratio": ideal_coverage_ratio,
        }

    def _infer_interview_type(
        self,
        *,
        payload: Dict[str, Any],
        question: str,
        rubric: Dict[str, float],
    ) -> str:
        explicit = self._safe_str(payload.get("interview_type")).lower()
        if explicit:
            return explicit

        lowered = question.lower()
        if any(signal in lowered for signal in self.SYSTEM_DESIGN_SIGNALS):
            return INTERVIEW_TYPE_SYSTEM_DESIGN
        if any(signal in lowered for signal in ("tell me about a time", "situation", "conflict", "team")):
            return INTERVIEW_TYPE_BEHAVIORAL
        if any(signal in lowered for signal in ("why do you want", "strengths", "weaknesses", "motivation")):
            return INTERVIEW_TYPE_HR

        if rubric and "communication" in rubric and "confidence" in rubric:
            return INTERVIEW_TYPE_BEHAVIORAL

        return "technical"

    # ------------------------------------------------------------------
    # Dimension scoring
    # ------------------------------------------------------------------
    STAR_SIGNALS: Tuple[str, ...] = (
        "situation",
        "task",
        "action",
        "result",
        "outcome",
        "learned",
        "impact",
        "metric",
        "goal",
        "challenge",
    )

    def _score_dimensions(self, context: Dict[str, Any]) -> Dict[str, int]:
        """
        Compute heuristic scores for each dimension.
        """
        return {
            "relevance": self._score_relevance(context),
            "correctness": self._score_correctness(context),
            "clarity": self._score_clarity(context),
            "completeness": self._score_completeness(context),
            "communication": self._score_communication(context),
            "confidence": self._score_confidence(context),
        }

    def _score_relevance(self, context: Dict[str, Any]) -> int:
        question_keywords = context["question_keywords"]
        answer = context["answer"].lower()
        role_keywords = context["role_keywords"]

        score = 35

        matched_question_terms = sum(
            1
            for keyword in question_keywords[:12]
            if re.search(self._build_term_pattern(keyword), answer, re.IGNORECASE)
        )
        score += min(40, matched_question_terms * 5)

        matched_role_terms = sum(
            1
            for keyword in role_keywords[:6]
            if re.search(self._build_term_pattern(keyword), answer, re.IGNORECASE)
        )
        score += min(15, matched_role_terms * 3)

        if self._has_clear_structure(context["answer"]):
            score += 5

        return self._clamp_score(score)

    def _score_correctness(self, context: Dict[str, Any]) -> int:
        interview_type = context["interview_type"]
        answer = context["answer"]
        ideal_coverage_ratio = context["ideal_coverage_ratio"]
        ideal_matches = context["ideal_matches"]

        score = 40

        if context["ideal_points"]:
            score += int(ideal_coverage_ratio * 40)

        if interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
            if self._contains_any(answer, self.BEHAVIORAL_SIGNALS):
                score += 10
            if self._contains_any(answer, ("result", "outcome", "learned", "impact")):
                score += 10
        elif interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
            if self._contains_any(answer, self.SYSTEM_DESIGN_SIGNALS):
                score += 15
            if self._contains_any(answer, ("trade-off", "tradeoff")):
                score += 10
        else:
            if self._contains_technical_signals(answer):
                score += 15
            if ideal_matches:
                score += min(10, len(ideal_matches) * 2)

        return self._clamp_score(score)

    def _score_clarity(self, context: Dict[str, Any]) -> int:
        answer_word_count = context["answer_word_count"]
        filler_count = context["filler_count"]
        structure_signals = context["structure_signals"]
        sentence_count = len(context["answer_sentences"])

        score = 50

        if 40 <= answer_word_count <= 220:
            score += 15
        elif 20 <= answer_word_count < 40 or 220 < answer_word_count <= 320:
            score += 5
        else:
            score -= 10

        if structure_signals >= 2:
            score += 15
        elif structure_signals == 1:
            score += 8

        if sentence_count >= 2:
            score += 5

        if filler_count >= 3:
            score -= min(15, filler_count * 3)

        return self._clamp_score(score)

    def _score_completeness(self, context: Dict[str, Any]) -> int:
        ideal_points = context["ideal_points"]
        ideal_coverage_ratio = context["ideal_coverage_ratio"]
        answer_word_count = context["answer_word_count"]
        interview_type = context["interview_type"]
        answer = context["answer"]

        score = 35

        if ideal_points:
            score += int(ideal_coverage_ratio * 45)
        else:
            if answer_word_count >= 60:
                score += 20
            elif answer_word_count >= 35:
                score += 10

            if interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
                if self._contains_any(answer, ("situation", "context", "challenge")):
                    score += 8
                if self._contains_any(answer, ("action", "did", "decided", "approach")):
                    score += 6
                if self._contains_any(answer, ("result", "outcome", "impact", "learned")):
                    score += 6
            elif interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
                if self._contains_any(answer, ("scalability", "availability", "database", "cache", "queue")):
                    score += 10
                if self._contains_any(answer, ("trade-off", "tradeoff", "failure", "monitoring")):
                    score += 10
            else:
                if self._contains_technical_signals(answer):
                    score += 12
                if self._contains_any(answer, ("example", "because", "therefore", "root cause")):
                    score += 8

        return self._clamp_score(score)

    def _score_communication(self, context: Dict[str, Any]) -> int:
        filler_count = context["filler_count"]
        structure_signals = context["structure_signals"]
        answer_word_count = context["answer_word_count"]

        score = 55

        if structure_signals >= 2:
            score += 15
        elif structure_signals == 1:
            score += 8

        if 40 <= answer_word_count <= 220:
            score += 10
        elif answer_word_count < 20:
            score -= 10
        elif answer_word_count > 320:
            score -= 8

        if filler_count >= 3:
            score -= min(20, filler_count * 4)

        return self._clamp_score(score)

    def _score_confidence(self, context: Dict[str, Any]) -> int:
        confidence_signals = context["confidence_signals"]
        filler_count = context["filler_count"]
        answer_word_count = context["answer_word_count"]

        score = 50

        if confidence_signals >= 2:
            score += 20
        elif confidence_signals == 1:
            score += 10

        if answer_word_count >= 35:
            score += 5

        if filler_count >= 3:
            score -= min(20, filler_count * 4)

        return self._clamp_score(score)

    # ------------------------------------------------------------------
    # Overall score
    # ------------------------------------------------------------------
    def _compute_overall_score(
        self,
        *,
        dimension_scores: Dict[str, int],
        rubric: Dict[str, float],
    ) -> int:
        weights = self._resolve_weights(rubric)

        total = 0.0
        weight_sum = 0.0

        for dimension in INTERVIEW_SCORING_DIMENSIONS:
            score = float(dimension_scores.get(dimension, 0))
            weight = float(weights.get(dimension, 0.0))
            total += score * weight
            weight_sum += weight

        if weight_sum <= 0:
            return 0

        return self._clamp_score(round(total / weight_sum))

    def _resolve_weights(self, rubric: Dict[str, float]) -> Dict[str, float]:
        if not rubric:
            return dict(INTERVIEW_DEFAULT_DIMENSION_WEIGHTS)

        resolved = {}
        for dimension in INTERVIEW_SCORING_DIMENSIONS:
            resolved[dimension] = float(
                rubric.get(dimension, INTERVIEW_DEFAULT_DIMENSION_WEIGHTS.get(dimension, 0.0))
            )
        return resolved

    # ------------------------------------------------------------------
    # Summary + recommendations
    # ------------------------------------------------------------------
    def _build_summary(
        self,
        overall_score: int,
        dimension_scores: Dict[str, int],
        context: Dict[str, Any],
    ) -> str:
        score_band = resolve_interview_score_band(overall_score)
        interview_type = context["interview_type"]
        target_role = context["target_role"]

        strongest = max(dimension_scores, key=dimension_scores.get)
        weakest = min(dimension_scores, key=dimension_scores.get)

        tone_map = {
            INTERVIEW_SCORE_BAND_POOR: "weak",
            INTERVIEW_SCORE_BAND_AVERAGE: "mixed",
            INTERVIEW_SCORE_BAND_GOOD: "solid",
            INTERVIEW_SCORE_BAND_STRONG: "strong",
            INTERVIEW_SCORE_BAND_EXCELLENT: "excellent",
        }

        style = tone_map.get(score_band, "mixed")
        role_fragment = f" for a {target_role}" if target_role else ""

        if interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
            context_label = "system design"
        elif interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
            context_label = "behavioral"
        else:
            context_label = "technical"

        return (
            f"This is a {style} {context_label} answer{role_fragment}, with an overall score of {overall_score}/100. "
            f"The strongest area is {strongest}, while the biggest improvement area is {weakest}."
        )

    def _build_recommendations(
        self,
        dimension_scores: Dict[str, int],
        context: Dict[str, Any],
    ) -> List[str]:
        recommendations: List[str] = []
        answer = context["answer"]
        interview_type = context["interview_type"]
        ideal_points = context["ideal_points"]
        ideal_matches = context["ideal_matches"]

        weakest_dimensions = sorted(
            dimension_scores.items(),
            key=lambda item: item[1]
        )[:3]

        for dimension, score in weakest_dimensions:
            if dimension == "relevance" and score < 70:
                recommendations.append(
                    "Stay more tightly focused on the exact question before expanding into related details."
                )
            elif dimension == "correctness" and score < 70:
                recommendations.append(
                    "Improve technical accuracy by using clearer reasoning, examples, or trade-off explanations."
                )
            elif dimension == "clarity" and score < 70:
                recommendations.append(
                    "Use a more structured explanation with clear steps, examples, and transitions."
                )
            elif dimension == "completeness" and score < 70:
                recommendations.append(
                    "Cover the full answer lifecycle rather than only one part of the problem."
                )
            elif dimension == "communication" and score < 70:
                recommendations.append(
                    "Make the response more concise and polished, while keeping the key points easy to follow."
                )
            elif dimension == "confidence" and score < 70:
                recommendations.append(
                    "Use more direct, decisive language and reduce hesitation or filler words."
                )

        if ideal_points:
            missed = [point for point in ideal_points if point not in ideal_matches]
            if missed:
                recommendations.append(
                    f"Address missing expected points such as {', '.join(missed[:3])}."
                )

        if interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
            if not self._contains_any(answer, ("result", "outcome", "impact")):
                recommendations.append(
                    "End with a clear result or impact so the answer feels more complete."
                )
        elif interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
            if not self._contains_any(answer, ("trade-off", "tradeoff")):
                recommendations.append(
                    "Explicitly discuss trade-offs when proposing a design."
                )
            if not self._contains_any(answer, ("monitoring", "observability")):
                recommendations.append(
                    "Mention how you would observe, validate, or operate the system in production."
                )
        else:
            if not self._contains_technical_signals(answer):
                recommendations.append(
                    "Use more specific technical terminology to demonstrate depth."
                )
            if not self._contains_any(answer, ("example", "for example")):
                recommendations.append(
                    "Add a concrete example, debugging step, or implementation detail."
                )

        if context["filler_count"] >= 3:
            recommendations.append(
                "Reduce filler words and pause briefly instead when organizing your thoughts."
            )

        return deduplicate_preserve_order(recommendations)[: settings.ATS_MAX_SUGGESTIONS]

    # ------------------------------------------------------------------
    # Matching / keyword helpers
    # ------------------------------------------------------------------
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
    # Text helpers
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

    @staticmethod
    def _clamp_score(value: int | float) -> int:
        numeric = int(round(float(value)))
        return max(0, min(100, numeric))

    def _normalize_dimension_scores(self, value: Dict[str, Any]) -> Dict[str, int]:
        normalized: Dict[str, int] = {}
        for dimension in INTERVIEW_SCORING_DIMENSIONS:
            raw = value.get(dimension, 0)
            try:
                normalized[dimension] = self._clamp_score(float(raw))
            except Exception:
                normalized[dimension] = 0
        return normalized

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

    def _try_llm_scoring(self, *, context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.llm_client:
            return None

        try:
            prompt = format_prompt(
                "interview_scoring",
                question=context["question"],
                answer=context["answer"],
                target_role=context["target_role"] or "N/A",
                rubric=str(context["rubric"]) if context["rubric"] else "N/A",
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
                temperature=0.1,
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
        overall_score: int,
        score_band: str,
        dimension_scores: Dict[str, int],
        summary: str,
        improvement_recommendations: List[str],
    ) -> Any:
        return {
            "success": True,
            "message": "Interview answer scored successfully.",
            "overall_score": overall_score,
            "score_band": score_band,
            "dimension_scores": dimension_scores,
            "summary": summary,
            "improvement_recommendations": improvement_recommendations,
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