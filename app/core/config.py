# ai-engine/app/core/config.py

from __future__ import annotations

from functools import lru_cache
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Central application settings for the AI Engine.

    Reads values from:
    - environment variables
    - .env file

    Design goals:
    - keep all runtime configuration centralized
    - support local development and deployment
    - provide safe defaults for early development
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # App / Runtime
    # ------------------------------------------------------------------
    APP_NAME: str = "AI Engine"
    APP_VERSION: str = "1.0.0"
    APP_ENV: str = "development"

    DEBUG: bool = True
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    RELOAD: bool = True

    # ------------------------------------------------------------------
    # API Prefixes / Routing
    # ------------------------------------------------------------------
    API_V1_PREFIX: str = "/api"
    ATS_PREFIX: str = "/ats"
    RESUME_PREFIX: str = "/resume"
    INTERVIEW_PREFIX: str = "/interview"
    GITHUB_PREFIX: str = "/github"
    HEALTH_PREFIX: str = "/health"

    # ------------------------------------------------------------------
    # CORS
    # ------------------------------------------------------------------
    ALLOWED_ORIGINS: List[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",  # Next.js frontend
            "http://127.0.0.1:3000",
            "http://localhost:8080",  # Spring Boot backend if needed in testing
            "http://127.0.0.1:8080",
        ]
    )

    # ------------------------------------------------------------------
    # LLM / AI Provider
    # ------------------------------------------------------------------
    LLM_PROVIDER: str = "openai"
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_TEMPERATURE: float = 0.3
    LLM_MAX_TOKENS: int = 4000
    LLM_TIMEOUT_SECONDS: int = 180

    LLM_API_KEY: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None
    GEMINI_API_KEY: Optional[str] = None
    ANTHROPIC_API_KEY: Optional[str] = None
    OPENROUTER_API_KEY: Optional[str] = None

    OPENAI_BASE_URL: Optional[str] = None
    GEMINI_BASE_URL: Optional[str] = None
    ANTHROPIC_BASE_URL: Optional[str] = None
    OPENROUTER_BASE_URL: Optional[str] = None

    # ------------------------------------------------------------------
    # GitHub Client
    # ------------------------------------------------------------------
    GITHUB_TOKEN: Optional[str] = None
    GITHUB_API_BASE_URL: str = "https://api.github.com"
    GITHUB_TIMEOUT_SECONDS: int = 30

    # ------------------------------------------------------------------
    # Speech / Embeddings (add-later ready)
    # ------------------------------------------------------------------
    SPEECH_API_KEY: Optional[str] = None
    SPEECH_PROVIDER: Optional[str] = None
    SPEECH_MODEL: Optional[str] = None
    SPEECH_TIMEOUT_SECONDS: int = 60

    EMBEDDING_API_KEY: Optional[str] = None
    EMBEDDING_PROVIDER: Optional[str] = None
    EMBEDDING_MODEL: Optional[str] = None
    EMBEDDING_TIMEOUT_SECONDS: int = 60

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    LOG_LEVEL: str = "INFO"
    LOG_JSON: bool = False

    # ------------------------------------------------------------------
    # ATS / Resume / Interview tuning
    # ------------------------------------------------------------------
    ATS_MAX_KEYWORDS: int = 40
    ATS_MAX_SUGGESTIONS: int = 10
    RESUME_MAX_INPUT_CHARS: int = 50000
    JOB_DESCRIPTION_MAX_INPUT_CHARS: int = 50000
    INTERVIEW_MAX_HISTORY_ITEMS: int = 20
    GITHUB_README_MAX_CHARS: int = 40000

    # ------------------------------------------------------------------
    # Language / Multilingual Defaults
    # ------------------------------------------------------------------
    DEFAULT_LANGUAGE: str = "en"
    ENABLE_MULTILINGUAL: bool = True

    # ------------------------------------------------------------------
    # Security / Internal service usage
    # Optional internal key if later backend -> AI engine protection is added
    # ------------------------------------------------------------------
    INTERNAL_API_KEY: Optional[str] = None

    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def parse_allowed_origins(cls, value):
        """
        Supports both:
        - JSON-like list passed by environment
        - comma-separated string
        - normal Python list
        """
        if value is None or value == "":
            return [
                "http://localhost:3000",
                "http://127.0.0.1:3000",
                "http://localhost:8080",
                "http://127.0.0.1:8080",
            ]

        if isinstance(value, list):
            return value

        if isinstance(value, str):
            stripped = value.strip()

            if stripped.startswith("[") and stripped.endswith("]"):
                stripped = stripped[1:-1]

            origins = [
                item.strip().strip('"').strip("'")
                for item in stripped.split(",")
                if item.strip()
            ]
            return origins

        raise ValueError("ALLOWED_ORIGINS must be a list or comma-separated string.")

    @field_validator("LLM_TEMPERATURE")
    @classmethod
    def validate_temperature(cls, value: float) -> float:
        if value < 0 or value > 2:
            raise ValueError("LLM_TEMPERATURE must be between 0 and 2.")
        return value

    @field_validator("PORT")
    @classmethod
    def validate_port(cls, value: int) -> int:
        if value <= 0 or value > 65535:
            raise ValueError("PORT must be between 1 and 65535.")
        return value

    @field_validator(
        "ATS_MAX_KEYWORDS",
        "ATS_MAX_SUGGESTIONS",
        "RESUME_MAX_INPUT_CHARS",
        "JOB_DESCRIPTION_MAX_INPUT_CHARS",
        "INTERVIEW_MAX_HISTORY_ITEMS",
        "GITHUB_README_MAX_CHARS",
    )
    @classmethod
    def validate_positive_ints(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("Configuration value must be greater than 0.")
        return value

    @property
    def effective_llm_api_key(self) -> Optional[str]:
        """
        Returns the most appropriate API key based on configured provider.
        Falls back to any available LLM key for development flexibility.
        """
        provider = (self.LLM_PROVIDER or "").strip().lower()

        provider_key_map = {
            "openai": self.OPENAI_API_KEY or self.LLM_API_KEY,
            "gemini": self.GEMINI_API_KEY or self.LLM_API_KEY,
            "anthropic": self.ANTHROPIC_API_KEY or self.LLM_API_KEY,
            "openrouter": self.OPENROUTER_API_KEY or self.LLM_API_KEY,
        }

        return provider_key_map.get(
            provider,
            self.LLM_API_KEY
            or self.OPENAI_API_KEY
            or self.GEMINI_API_KEY
            or self.ANTHROPIC_API_KEY
            or self.OPENROUTER_API_KEY,
        )

    @property
    def effective_speech_api_key(self) -> Optional[str]:
        """
        Returns the best API key for speech operations.
        Falls back to the LLM key if no dedicated speech key is configured.
        """
        return self.SPEECH_API_KEY or self.effective_llm_api_key

    @property
    def effective_llm_base_url(self) -> Optional[str]:
        """
        Returns provider-specific base URL if configured.
        """
        provider = (self.LLM_PROVIDER or "").strip().lower()

        provider_url_map = {
            "openai": self.OPENAI_BASE_URL,
            "gemini": self.GEMINI_BASE_URL,
            "anthropic": self.ANTHROPIC_BASE_URL,
            "openrouter": self.OPENROUTER_BASE_URL,
        }

        return provider_url_map.get(provider)

    @property
    def is_llm_configured(self) -> bool:
        return bool(self.effective_llm_api_key)

    @property
    def is_speech_configured(self) -> bool:
        return bool(self.effective_speech_api_key)

    @property
    def is_github_configured(self) -> bool:
        return bool(self.GITHUB_TOKEN)


    @property
    def is_embedding_configured(self) -> bool:
        return bool(self.EMBEDDING_API_KEY)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Cached settings factory.

    Prevents re-reading .env repeatedly across imports.
    """
    return Settings()


settings = get_settings()