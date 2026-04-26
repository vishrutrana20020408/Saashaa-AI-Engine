# ai-engine/app/services/speech_turn_service.py

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional

from app.core.config import settings
from app.core.constants import (
    COMMON_FILLER_WORDS,
    INTERVIEW_COMPLETENESS_HIGH,
    INTERVIEW_COMPLETENESS_LOW,
    INTERVIEW_COMPLETENESS_PARTIAL,
    INTERVIEW_TYPE_BEHAVIORAL,
    INTERVIEW_TYPE_HR,
    INTERVIEW_TYPE_SYSTEM_DESIGN,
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
from app.utils.text_cleanup import normalize_whitespace

try:
    from app.clients.llm_client import LLMClient
except Exception:  # pragma: no cover
    LLMClient = None  # type: ignore


class SpeechTurnService:
    """
    Speech-turn processing service for interview sessions.

    Responsibilities:
    - clean noisy transcript text
    - infer answer intent
    - estimate answer completeness
    - generate turn-level observations
    - suggest a follow-up for the interviewer
    - decide whether to move to the next question
    - optionally enhance with an LLM while keeping deterministic fallback logic
    """

    WORD_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-/]*")
    SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
    FILLER_PATTERN = re.compile(
        r"\b(um|uh|like|you know|basically|actually|i mean|sort of|kind of)\b",
        re.IGNORECASE,
    )
    REPETITION_PATTERN = re.compile(r"\b(\w+)(?:\s+\1\b){1,}", re.IGNORECASE)
    TRAILING_NOISE_PATTERN = re.compile(r"\b(thats it|that is all|yeah so|okay so)\b", re.IGNORECASE)
    STRUCTURE_PATTERN = re.compile(
        r"\b(first|second|third|because|therefore|however|for example|for instance|overall|in summary)\b",
        re.IGNORECASE,
    )
    ACTION_PATTERN = re.compile(
        r"\b(designed|built|developed|implemented|optimized|analyzed|deployed|led|created|improved|managed|solved|debugged|scaled|owned|delivered)\b",
        re.IGNORECASE,
    )
    UNCERTAINTY_PATTERN = re.compile(
        r"\b(maybe|probably|i think|not sure|kind of|sort of|possibly|approximately)\b",
        re.IGNORECASE,
    )
    CONFIDENCE_PATTERN = re.compile(
        r"\b(i would|i will|i chose|i decided|my approach|i recommend|i prioritized)\b",
        re.IGNORECASE,
    )

    BEHAVIORAL_SIGNALS = (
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

    SYSTEM_DESIGN_SIGNALS = (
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

    TECHNICAL_SIGNALS = (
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
        "root cause",
        "edge case",
    )

    def __init__(self) -> None:
        self.llm_client = self._build_llm_client()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def process_speech_turn(self, request: SpeechTurnRequest) -> SpeechTurnResponse:
        """
        Process a speech turn with Indian language support and female agent personality.
        """
        # 1. Understanding (Multilingual)
        # 2. Response (English, Female Agent)
        
        from app.core.prompts import INDIAN_LANGUAGE_INTERVIEW_PROMPT
        from app.clients.llm_client import LLMClient
        llm = LLMClient()

        system_prompt = INDIAN_LANGUAGE_INTERVIEW_PROMPT.system
        user_prompt = INDIAN_LANGUAGE_INTERVIEW_PROMPT.user.format(
            candidate_input=request.audio_transcript or request.text_input or "",
            context=f"Role: {request.role}, Session: {request.session_id}"
        )

        result = llm.generate_json(system_prompt=system_prompt, user_prompt=user_prompt)
        
        return SpeechTurnResponse(
            text_response=result.get("response_to_candidate", "I understand. Let's move to the next part."),
            audio_url=None, # In a real app, generate TTS with a female voice here
            detected_language=result.get("detected_language", "en"),
            translation=result.get("english_translation", "")
        )

    # ------------------------------------------------------------------
    # Request helpers
    # ------------------------------------------------------------------
    def _extract_request_payload(self, request: Any) -> Dict[str, Any]:
        if request is None:
            raise ValueError("Speech turn request is required.")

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

    def _normalize_previous_turns(self, value: Any) -> List[str]:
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
                    maybe_text = (
                        entry.get("transcript")
                        or entry.get("text")
                        or entry.get("content")
                        or entry.get("answer")
                    )
                    cleaned = self._safe_str(maybe_text)
                    if cleaned:
                        items.append(cleaned)
        elif isinstance(value, str):
            cleaned = value.strip()
            if cleaned:
                items.append(cleaned)

        return deduplicate_preserve_order(items)[:MAX_INTERVIEW_HISTORY_ITEMS]

    def _normalize_completeness(self, value: Any) -> str:
        cleaned = self._safe_str(value).lower()
        if cleaned in {
            INTERVIEW_COMPLETENESS_LOW,
            INTERVIEW_COMPLETENESS_PARTIAL,
            INTERVIEW_COMPLETENESS_HIGH,
        }:
            return cleaned
        return INTERVIEW_COMPLETENESS_PARTIAL

    # ------------------------------------------------------------------
    # Context building
    # ------------------------------------------------------------------
    def _build_context(
        self,
        *,
        transcript: str,
        current_question: str,
        previous_turns: List[str],
        target_role: str,
        language: str,
        interview_type: str,
    ) -> Dict[str, Any]:
        cleaned_transcript = self._clean_transcript(transcript)
        question_keywords = self._extract_keywords(current_question)
        transcript_keywords = self._extract_keywords(cleaned_transcript)
        role_keywords = self._extract_keywords(target_role)
        previous_keywords = self._extract_keywords("\n".join(previous_turns))

        word_count = len(self.WORD_TOKEN_PATTERN.findall(cleaned_transcript))
        sentence_count = len(self._split_sentences(cleaned_transcript))
        filler_count = len(self.FILLER_PATTERN.findall(transcript))
        structure_signals = len(self.STRUCTURE_PATTERN.findall(cleaned_transcript))
        action_signals = len(self.ACTION_PATTERN.findall(cleaned_transcript))
        uncertainty_signals = len(self.UNCERTAINTY_PATTERN.findall(cleaned_transcript))
        confidence_signals = len(self.CONFIDENCE_PATTERN.findall(cleaned_transcript))

        return {
            "transcript": transcript,
            "cleaned_transcript": cleaned_transcript,
            "current_question": current_question,
            "previous_turns": previous_turns,
            "target_role": target_role,
            "language": language,
            "interview_type": interview_type,
            "question_keywords": question_keywords,
            "transcript_keywords": transcript_keywords,
            "role_keywords": role_keywords,
            "previous_keywords": previous_keywords,
            "word_count": word_count,
            "sentence_count": sentence_count,
            "filler_count": filler_count,
            "structure_signals": structure_signals,
            "action_signals": action_signals,
            "uncertainty_signals": uncertainty_signals,
            "confidence_signals": confidence_signals,
        }

    def _infer_interview_type(
        self,
        *,
        payload: Dict[str, Any],
        current_question: str,
    ) -> str:
        explicit = self._safe_str(payload.get("interview_type")).lower()
        if explicit:
            return explicit

        lowered = current_question.lower()
        if any(signal in lowered for signal in self.SYSTEM_DESIGN_SIGNALS):
            return INTERVIEW_TYPE_SYSTEM_DESIGN
        if any(signal in lowered for signal in ("tell me about a time", "situation", "conflict", "team")):
            return INTERVIEW_TYPE_BEHAVIORAL
        if any(signal in lowered for signal in ("why do you want", "strengths", "weaknesses", "motivation")):
            return INTERVIEW_TYPE_HR
        return "technical"

    # ------------------------------------------------------------------
    # Cleaning / normalization
    # ------------------------------------------------------------------
    def _clean_transcript(self, transcript: str) -> str:
        text = transcript.strip()

        # normalize whitespace first
        text = normalize_whitespace(text)

        # remove common fillers conservatively
        for filler in COMMON_FILLER_WORDS:
            text = re.sub(rf"\b{re.escape(filler)}\b", "", text, flags=re.IGNORECASE)

        # collapse repeated words
        text = self.REPETITION_PATTERN.sub(r"\1", text)

        # remove trailing conversational noise
        text = self.TRAILING_NOISE_PATTERN.sub("", text)

        # cleanup punctuation spacing
        text = re.sub(r"\s+([,.;:!?])", r"\1", text)
        text = re.sub(r"([,.;:!?])([A-Za-z])", r"\1 \2", text)
        text = re.sub(r"\s{2,}", " ", text)
        text = re.sub(r"\.\.+", ".", text)
        text = re.sub(r"\?{2,}", "?", text)
        text = re.sub(r"!{2,}", "!", text)

        cleaned = text.strip(" -,\t\n")
        return cleaned or normalize_whitespace(transcript)

    # ------------------------------------------------------------------
    # Intent / completeness
    # ------------------------------------------------------------------
    def _detect_intent(self, context: Dict[str, Any]) -> str:
        interview_type = context["interview_type"]
        cleaned = context["cleaned_transcript"].lower()
        question = context["current_question"].lower()

        if interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
            if self._contains_any(cleaned, ("team", "challenge", "deadline", "result", "learned")):
                return "behavioral_answer"
            if self._contains_any(cleaned, ("yes", "no", "because")):
                return "direct_response"
            return "behavioral_explanation"

        if interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
            if self._contains_any(cleaned, ("design", "architecture", "scale", "database", "cache", "queue")):
                return "system_design_answer"
            return "high_level_design_response"

        if self._contains_any(question, ("debug", "issue", "bug", "failure")):
            if self._contains_any(cleaned, ("root cause", "logs", "test", "reproduce", "debug")):
                return "debugging_answer"
            return "diagnostic_response"

        if self._contains_technical_signals(cleaned):
            return "technical_explanation"

        if self._contains_any(cleaned, ("project", "built", "implemented", "developed")):
            return "project_based_answer"

        return "general_response"

    def _estimate_completeness(self, context: Dict[str, Any]) -> str:
        question_keywords = context["question_keywords"]
        transcript = context["cleaned_transcript"].lower()
        word_count = context["word_count"]
        structure_signals = context["structure_signals"]
        interview_type = context["interview_type"]

        matched_question_terms = sum(
            1
            for keyword in question_keywords[:12]
            if re.search(self._build_term_pattern(keyword), transcript, re.IGNORECASE)
        )
        relevance_ratio = (
            matched_question_terms / max(1, min(len(question_keywords), 12))
        )

        score = 0.0
        if word_count >= 70:
            score += 0.40
        elif word_count >= 35:
            score += 0.25
        elif word_count >= 15:
            score += 0.10

        if relevance_ratio >= 0.5:
            score += 0.35
        elif relevance_ratio >= 0.25:
            score += 0.20
        elif relevance_ratio > 0:
            score += 0.10

        if structure_signals >= 2:
            score += 0.15
        elif structure_signals == 1:
            score += 0.08

        if interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
            if self._contains_any(transcript, ("situation", "challenge", "result", "learned", "impact")):
                score += 0.15
        elif interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
            if self._contains_any(transcript, ("scale", "database", "cache", "availability", "trade-off", "monitoring")):
                score += 0.15
        else:
            if self._contains_technical_signals(transcript):
                score += 0.15

        if score >= 0.75:
            return INTERVIEW_COMPLETENESS_HIGH
        if score >= 0.40:
            return INTERVIEW_COMPLETENESS_PARTIAL
        return INTERVIEW_COMPLETENESS_LOW

    # ------------------------------------------------------------------
    # Observations / follow-up
    # ------------------------------------------------------------------
    def _build_observations(self, context: Dict[str, Any]) -> List[str]:
        observations: List[str] = []
        cleaned = context["cleaned_transcript"]
        filler_count = context["filler_count"]
        structure_signals = context["structure_signals"]
        uncertainty_signals = context["uncertainty_signals"]
        confidence_signals = context["confidence_signals"]
        interview_type = context["interview_type"]
        word_count = context["word_count"]

        if word_count < 20:
            observations.append("The answer is very brief and may not fully demonstrate the candidate's reasoning.")
        elif word_count > 220:
            observations.append("The answer is detailed but may benefit from tighter structure or concision.")
        else:
            observations.append("The answer length is workable for a live interview turn.")

        if filler_count >= 3:
            observations.append("There are noticeable filler words, which may reduce fluency or confidence.")
        if structure_signals >= 2:
            observations.append("The answer shows signs of organized reasoning.")
        elif structure_signals == 0:
            observations.append("The answer could be structured more clearly into steps or examples.")

        if uncertainty_signals >= 2:
            observations.append("The response contains uncertainty markers that may weaken confidence.")
        elif confidence_signals >= 2:
            observations.append("The candidate uses fairly direct and confident phrasing.")

        if interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
            if self._contains_any(cleaned, ("result", "outcome", "impact", "learned")):
                observations.append("The answer includes outcome or reflection signals that strengthen behavioral storytelling.")
            else:
                observations.append("A clearer outcome or lesson learned would strengthen the behavioral response.")
        elif interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
            if self._contains_any(cleaned, ("trade-off", "tradeoff", "scale", "availability", "cache")):
                observations.append("The answer touches on system design trade-offs or scaling concerns.")
            else:
                observations.append("The answer would be stronger with more explicit system-design trade-offs.")
        else:
            if self._contains_technical_signals(cleaned):
                observations.append("The answer includes relevant technical terminology.")
            else:
                observations.append("The answer may need more concrete technical detail.")

        return deduplicate_preserve_order(observations)[: settings.ATS_MAX_SUGGESTIONS]

    def _build_follow_up(self, context: Dict[str, Any], completeness: str) -> str:
        interview_type = context["interview_type"]
        cleaned = context["cleaned_transcript"]
        target_role = context["target_role"]
        question_keywords = context["question_keywords"]

        focus = self._pick_best_keyword(question_keywords, default="the core decision")
        focus = self._prettify_skill(focus)

        if completeness == INTERVIEW_COMPLETENESS_LOW:
            if interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
                return "Can you walk me through the situation, the action you took, and the final result?"
            if interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
                return f"Can you expand on the architecture and explain how you would handle scale, failures, and trade-offs around {focus}?"
            return f"Can you explain your approach in more detail and give a concrete example related to {focus}?"

        if completeness == INTERVIEW_COMPLETENESS_PARTIAL:
            if interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
                if not self._contains_any(cleaned, ("result", "outcome", "impact")):
                    return "What was the final result, and what did you learn from that situation?"
                return "What was your specific contribution, and what would you do differently now?"
            if interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
                if not self._contains_any(cleaned, ("trade-off", "tradeoff")):
                    return f"What trade-offs would you consider in that design, especially around {focus}?"
                return "How would your design change at a larger scale or under failure conditions?"
            if not self._contains_any(cleaned, ("example", "for example")):
                return f"Can you give a concrete example of how you applied {focus}?"
            return "What edge cases or failure scenarios would you consider next?"

        if interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
            return "What was the biggest challenge in that situation, and how did it change your approach?"
        if interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
            return "How would you validate the design in production and monitor whether it is working well?"
        return "What trade-offs did you consider, and how did you verify that your solution was correct?"

    def _should_move_to_next_question(
        self,
        *,
        context: Dict[str, Any],
        completeness: str,
        suggested_follow_up: str,
    ) -> bool:
        if completeness == INTERVIEW_COMPLETENESS_LOW:
            return False

        cleaned = context["cleaned_transcript"]
        interview_type = context["interview_type"]

        if completeness == INTERVIEW_COMPLETENESS_HIGH:
            if interview_type in {INTERVIEW_TYPE_BEHAVIORAL, INTERVIEW_TYPE_HR}:
                return self._contains_any(cleaned, ("result", "outcome", "impact", "learned"))
            if interview_type == INTERVIEW_TYPE_SYSTEM_DESIGN:
                return self._contains_any(cleaned, ("trade-off", "tradeoff", "scale", "availability", "database"))
            return self._contains_technical_signals(cleaned)

        # partial
        if "more detail" in suggested_follow_up.lower():
            return False
        return False

    def _should_move_next_from_completeness(
        self,
        *,
        completeness: str,
        suggested_follow_up: str,
    ) -> bool:
        if completeness == INTERVIEW_COMPLETENESS_HIGH and suggested_follow_up:
            return False
        return completeness == INTERVIEW_COMPLETENESS_HIGH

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

        return deduplicate_preserve_order(
            [normalize_skill_name(item) for item in collected]
        )[:25]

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

    def _pick_best_keyword(self, keywords: List[str], *, default: str) -> str:
        for keyword in keywords:
            cleaned = normalize_skill_name(keyword)
            if cleaned and cleaned not in STOPWORDS_MINI:
                return cleaned
        return normalize_skill_name(default)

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
            "api": "API",
            "api design": "API Design",
            "database design": "Database Design",
            "system design": "System Design",
            "machine learning": "Machine Learning",
            "deep learning": "Deep Learning",
        }
        return special_map.get(normalized, normalized.title())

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

    def _try_llm_turn_processing(self, *, context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.llm_client:
            return None

        try:
            prompt = format_prompt(
                "speech_turn_processing",
                current_question=context["current_question"],
                transcript=context["transcript"],
                previous_turns="\n".join(context["previous_turns"]) if context["previous_turns"] else "N/A",
                target_role=context["target_role"] or "N/A",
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
                max_tokens=1200,
            )
            return raw if isinstance(raw, dict) else None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Response helper
    # ------------------------------------------------------------------
    def _build_response(
        self,
        *,
        cleaned_transcript: str,
        detected_intent: str,
        completeness: str,
        observations: List[str],
        suggested_follow_up: str,
        should_move_to_next_question: bool,
    ) -> Any:
        return {
            "success": True,
            "message": "Speech turn processed successfully.",
            "cleaned_transcript": cleaned_transcript,
            "detected_intent": detected_intent,
            "completeness": completeness,
            "observations": observations,
            "suggested_follow_up": suggested_follow_up,
            "should_move_to_next_question": should_move_to_next_question,
        }