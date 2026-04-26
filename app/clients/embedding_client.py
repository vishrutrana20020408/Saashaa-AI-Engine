# ai-engine/app/clients/embedding_client.py

from __future__ import annotations

from math import sqrt
from typing import Any, Dict, List, Optional, Sequence

from app.core.config import settings

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


class EmbeddingClient:
    """
    Central embedding client for the AI Engine.

    Responsibilities:
    - provide a single abstraction for embedding generation
    - support provider-based configuration through settings
    - expose simple helpers for similarity calculations
    - fail safely so service-layer heuristics can continue working

    Current implementation:
    - primary support: OpenAI-compatible embeddings endpoints
    - compatible with custom base URLs (OpenRouter / proxy / gateway / local)
    - safe fallback behavior when provider/client is unavailable
    """

    def __init__(self) -> None:
        self.provider = (settings.EMBEDDING_PROVIDER or settings.LLM_PROVIDER or "").strip().lower()
        self.model = (settings.EMBEDDING_MODEL or "").strip() or "text-embedding-3-small"
        self.timeout = settings.EMBEDDING_TIMEOUT_SECONDS
        self.api_key = self._resolve_api_key()
        self.base_url = settings.effective_llm_base_url
        self.client = self._build_client()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def is_available(self) -> bool:
        """
        Whether the embedding client is configured and ready to attempt requests.
        """
        return self.client is not None

    def provider_info(self) -> Dict[str, Any]:
        """
        Lightweight provider metadata for diagnostics.
        """
        return {
            "provider": self.provider or "unconfigured",
            "model": self.model,
            "configured": self.is_available(),
            "base_url": self.base_url or "",
            "timeout_seconds": self.timeout,
        }

    def embed_text(self, text: str) -> List[float]:
        """
        Generate an embedding for a single text input.

        Raises:
            RuntimeError: if the client is unavailable or the provider call fails
            ValueError: if text is empty
        """
        cleaned = self._normalize_text(text)
        results = self.embed_texts([cleaned])
        if not results or not results[0]:
            raise RuntimeError("Embedding provider returned an empty embedding.")
        return results[0]

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple text inputs.

        Raises:
            RuntimeError: if the client is unavailable or the provider call fails
            ValueError: if no valid texts are provided
        """
        normalized = [self._normalize_text(text) for text in texts if self._normalize_text(text)]
        if not normalized:
            raise ValueError("At least one non-empty text is required for embeddings.")

        self._ensure_available()

        response = self._embedding_request(normalized)
        vectors = self._extract_vectors_from_response(response)

        if len(vectors) != len(normalized):
            raise RuntimeError(
                f"Embedding provider returned {len(vectors)} vectors for {len(normalized)} inputs."
            )

        return vectors

    def cosine_similarity(self, vector_a: Sequence[float], vector_b: Sequence[float]) -> float:
        """
        Compute cosine similarity between two vectors.
        """
        self._validate_vector_pair(vector_a, vector_b)

        dot_product = sum(float(a) * float(b) for a, b in zip(vector_a, vector_b))
        norm_a = sqrt(sum(float(a) * float(a) for a in vector_a))
        norm_b = sqrt(sum(float(b) * float(b) for b in vector_b))

        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0

        return dot_product / (norm_a * norm_b)

    def similarity(self, text_a: str, text_b: str) -> float:
        """
        Convenience helper: embed two texts and compute cosine similarity.
        """
        vec_a, vec_b = self.embed_texts([text_a, text_b])
        return self.cosine_similarity(vec_a, vec_b)

    def rank_by_similarity(
        self,
        *,
        query_text: str,
        candidate_texts: Sequence[str],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Rank candidate texts by similarity to a query.

        Returns:
        [
            {
                "index": 0,
                "text": "...",
                "score": 0.91
            },
            ...
        ]
        """
        query = self._normalize_text(query_text)
        candidates = [self._normalize_text(item) for item in candidate_texts if self._normalize_text(item)]

        if not query:
            raise ValueError("query_text is required.")
        if not candidates:
            return []

        embeddings = self.embed_texts([query] + candidates)
        query_vector = embeddings[0]
        candidate_vectors = embeddings[1:]

        ranked: List[Dict[str, Any]] = []
        for index, (text, vector) in enumerate(zip(candidates, candidate_vectors)):
            ranked.append(
                {
                    "index": index,
                    "text": text,
                    "score": self.cosine_similarity(query_vector, vector),
                }
            )

        ranked.sort(key=lambda item: item["score"], reverse=True)

        if top_k is not None and top_k > 0:
            ranked = ranked[:top_k]

        return ranked

    # ------------------------------------------------------------------
    # Client construction
    # ------------------------------------------------------------------
    def _build_client(self) -> Optional[Any]:
        """
        Build provider client.

        Current implementation uses the OpenAI Python SDK for any
        OpenAI-compatible embeddings endpoint.
        """
        if not self.api_key:
            return None

        if self.provider in {"openai", "openrouter", "gemini", "anthropic"}:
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

        if self.provider == "mock":
            return None

        return None

    def _resolve_api_key(self) -> Optional[str]:
        """
        Resolve the most appropriate API key for embeddings.

        Order:
        1. EMBEDDING_API_KEY
        2. provider-specific LLM key fallback
        """
        if settings.EMBEDDING_API_KEY:
            return settings.EMBEDDING_API_KEY

        provider = (settings.EMBEDDING_PROVIDER or settings.LLM_PROVIDER or "").strip().lower()

        provider_key_map = {
            "openai": settings.OPENAI_API_KEY or settings.LLM_API_KEY,
            "gemini": settings.GEMINI_API_KEY or settings.LLM_API_KEY,
            "anthropic": settings.ANTHROPIC_API_KEY or settings.LLM_API_KEY,
            "openrouter": settings.OPENROUTER_API_KEY or settings.LLM_API_KEY,
        }

        return provider_key_map.get(
            provider,
            settings.LLM_API_KEY
            or settings.OPENAI_API_KEY
            or settings.GEMINI_API_KEY
            or settings.ANTHROPIC_API_KEY
            or settings.OPENROUTER_API_KEY,
        )

    # ------------------------------------------------------------------
    # Core request execution
    # ------------------------------------------------------------------
    def _embedding_request(self, texts: Sequence[str]) -> Any:
        """
        Execute an embedding request against the configured provider.
        """
        if self.client is None:
            raise RuntimeError("Embedding client is not configured.")

        create_kwargs: Dict[str, Any] = {
            "model": self.model,
            "input": list(texts),
        }

        try:
            return self.client.embeddings.create(**create_kwargs)
        except Exception as exc:
            raise RuntimeError(f"Embedding request failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------
    def _extract_vectors_from_response(self, response: Any) -> List[List[float]]:
        """
        Extract embedding vectors from vendor response shape.
        """
        if response is None:
            raise RuntimeError("Embedding provider returned no response.")

        # OpenAI SDK typed response path
        try:
            data = getattr(response, "data", None)
            if data is not None:
                vectors: List[List[float]] = []
                for item in data:
                    embedding = getattr(item, "embedding", None)
                    if embedding is None:
                        continue
                    vectors.append([float(value) for value in embedding])
                if vectors:
                    return vectors
        except Exception:
            pass

        # dict-like fallback
        if isinstance(response, dict):
            data = response.get("data") or []
            vectors: List[List[float]] = []
            for item in data:
                if not isinstance(item, dict):
                    continue
                embedding = item.get("embedding")
                if embedding is None:
                    continue
                vectors.append([float(value) for value in embedding])
            if vectors:
                return vectors

        raise RuntimeError("Could not extract embeddings from provider response.")

    # ------------------------------------------------------------------
    # Validation / normalization helpers
    # ------------------------------------------------------------------
    def _ensure_available(self) -> None:
        if self.client is None:
            raise RuntimeError(
                "Embedding client is not configured. Please set a supported embedding provider and API key."
            )

    @staticmethod
    def _normalize_text(text: Optional[str]) -> str:
        if text is None:
            return ""
        cleaned = str(text).strip()
        return cleaned

    @staticmethod
    def _validate_vector_pair(vector_a: Sequence[float], vector_b: Sequence[float]) -> None:
        if not vector_a or not vector_b:
            raise ValueError("Both vectors must be non-empty.")
        if len(vector_a) != len(vector_b):
            raise ValueError("Vectors must have the same dimensionality.")