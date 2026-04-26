# ai-engine/app/clients/llm_client.py

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from app.core.config import settings

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore

try:
    import google.generativeai as genai
except Exception:  # pragma: no cover
    genai = None  # type: ignore


class LLMClient:
    """
    Central LLM client for the AI Engine.

    Responsibilities:
    - provide a single abstraction for model calls
    - support provider-based configuration through settings
    - return plain text or structured JSON
    - fail safely so service-layer heuristics can continue working
    - keep the current project architecture clean and provider-agnostic
    """

    def __init__(self) -> None:
        self.provider = (settings.LLM_PROVIDER or "openai").strip().lower()
        self.model = settings.LLM_MODEL
        self.temperature = settings.LLM_TEMPERATURE
        self.max_tokens = settings.LLM_MAX_TOKENS
        self.timeout = settings.LLM_TIMEOUT_SECONDS
        self.api_key = settings.effective_llm_api_key
        self.base_url = settings.effective_llm_base_url
        self.client = self._build_client()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def is_available(self) -> bool:
        """
        Whether the LLM client is configured and ready to attempt requests.
        """
        return self.client is not None

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate plain text from the configured model.
        """
        self._ensure_available()

        response = self._chat_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=None,
        )

        text = self._extract_text_from_response(response)
        if not text:
            raise RuntimeError("LLM returned an empty response.")
        return text.strip()

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Generate structured JSON from the configured model.
        """
        self._ensure_available()

        # Try with json_object format first if supported by provider
        response_format = {"type": "json_object"}
        
        try:
            response = self._chat_completion(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature if temperature is not None else 0.1,
                max_tokens=max_tokens,
                response_format=response_format,
            )
        except Exception:
            # Fallback for providers that don't support json_object
            response = self._chat_completion(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature if temperature is not None else 0.1,
                max_tokens=max_tokens,
                response_format=None,
            )

        text = self._extract_text_from_response(response)
        if not text:
            raise RuntimeError("LLM returned an empty JSON response.")

        parsed = self._parse_json_safely(text)
        if not isinstance(parsed, dict):
            raise RuntimeError("LLM did not return a JSON object.")
        return parsed

    # ------------------------------------------------------------------
    # Client construction
    # ------------------------------------------------------------------
    def _build_client(self) -> Optional[Any]:
        if not self.api_key:
            return None

        if self.provider == "gemini":
            if genai is None:
                return None
            try:
                genai.configure(api_key=self.api_key)
                return genai.GenerativeModel(self.model)
            except Exception:
                return None
        elif self.provider in {"openai", "openrouter", "anthropic"}:
            if OpenAI is None:
                return None

            client_kwargs: Dict[str, Any] = {
                "api_key": self.api_key,
                "timeout": self.timeout,
            }
            if self.base_url:
                client_kwargs["base_url"] = self.base_url

            try:
                return OpenAI(**client_kwargs)
            except Exception:
                return None
        return None

    # ------------------------------------------------------------------
    # Core request execution
    # ------------------------------------------------------------------
    def _chat_completion(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float],
        max_tokens: Optional[int],
        response_format: Optional[Dict[str, str]],
    ) -> Any:
        if self.client is None:
            raise RuntimeError("LLM client is not configured.")

        final_temperature = self.temperature if temperature is None else temperature
        final_max_tokens = self.max_tokens if max_tokens is None else max_tokens

        if self.provider == "gemini":
            # Gemini uses a different API
            generation_config = genai.types.GenerationConfig(
                temperature=final_temperature,
                max_output_tokens=final_max_tokens,
            )
            
            # Combine system and user prompts for Gemini
            combined_prompt = f"{system_prompt.strip()}\n\n{user_prompt.strip()}"
            
            response = self.client.generate_content(
                combined_prompt,
                generation_config=generation_config,
            )
            return response
        else:
            # OpenAI-style API
            messages = [
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": user_prompt.strip()},
            ]

            create_kwargs: Dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": final_temperature,
                "max_tokens": final_max_tokens,
            }

            if response_format:
                create_kwargs["response_format"] = response_format

            return self.client.chat.completions.create(**create_kwargs)

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------
    def _extract_text_from_response(self, response: Any) -> str:
        if response is None:
            return ""

        try:
            if self.provider == "gemini":
                # Gemini response structure
                if hasattr(response, "text"):
                    return response.text
                return ""
            else:
                # OpenAI-style response
                if hasattr(response, "choices") and response.choices:
                    message = response.choices[0].message
                    if hasattr(message, "content") and message.content:
                        return message.content
                
                if isinstance(response, dict):
                    choices = response.get("choices", [])
                    if choices:
                        return choices[0].get("message", {}).get("content", "")
        except Exception:
            pass
        return ""

    def _parse_json_safely(self, text: str) -> Any:
        raw = text.strip()

        # 1) Direct parse
        try:
            return json.loads(raw)
        except Exception:
            pass

        # 2) Fenced code block parse
        code_block_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw, re.IGNORECASE)
        if code_block_match:
            try:
                return json.loads(code_block_match.group(1).strip())
            except Exception:
                pass

        # 3) Extract first balanced JSON object/array
        extracted = self._extract_first_json_payload(raw)
        if extracted:
            try:
                return json.loads(extracted)
            except Exception:
                pass

        # 4) Cleanup attempt
        cleaned = self._cleanup_json_like_text(raw)
        try:
            return json.loads(cleaned)
        except Exception as exc:
            raise RuntimeError(f"Failed to parse JSON response: {exc}") from exc

    @staticmethod
    def _extract_first_json_payload(text: str) -> Optional[str]:
        starts = []
        first_obj = text.find("{")
        first_arr = text.find("[")

        if first_obj != -1: starts.append((first_obj, "{", "}"))
        if first_arr != -1: starts.append((first_arr, "[", "]"))

        if not starts: return None

        starts.sort(key=lambda x: x[0])
        start_index, open_char, close_char = starts[0]

        depth = 0
        in_string = False
        escape = False

        for idx in range(start_index, len(text)):
            ch = text[idx]
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == open_char:
                depth += 1
            elif ch == close_char:
                depth -= 1
                if depth == 0:
                    return text[start_index : idx + 1]
        return None

    @staticmethod
    def _cleanup_json_like_text(text: str) -> str:
        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
        return cleaned.strip()

    def _ensure_available(self) -> None:
        if not self.is_available():
            raise RuntimeError(
                f"LLM client for provider '{self.provider}' is not configured. "
                "Check your environment variables (API keys, base URLs)."
            )

    def provider_info(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "configured": self.is_available(),
            "base_url": self.base_url or "",
            "timeout_seconds": self.timeout,
        }
