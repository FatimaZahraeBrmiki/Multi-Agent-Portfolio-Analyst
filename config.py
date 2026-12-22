"""Configuration centralisée de l'application.

Toutes les valeurs sont chargées depuis les variables d'environnement puis,
en repli, depuis le fichier `.env` situé à la racine du projet.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / ".env"


class ConfigurationError(RuntimeError):
    """Configuration absente ou invalide pour un composant externe."""


class Settings(BaseSettings):
    """Paramètres validés de l'application."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LLM Google Gemini ---
    gemini_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.1-flash-lite"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_output_tokens: int = Field(default=8192, ge=256, le=65536)
    llm_timeout_seconds: float = Field(default=90.0, gt=0.0, le=600.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    # --- Recherche web Tavily ---
    tavily_api_key: SecretStr | None = None
    tavily_max_results: int = Field(default=4, ge=1, le=10)
    tavily_search_depth: Literal["basic", "advanced"] = "basic"
    search_max_queries: int = Field(default=8, ge=1, le=20)

    # --- Analyse, orchestration et rapport ---
    report_language: Literal["fr", "en"] = "fr"
    report_output_dir: Path = Path("reports")
    max_supervisor_steps: int = Field(default=12, ge=5, le=30)

    @field_validator(
        "gemini_api_key",
        "google_api_key",
        "tavily_api_key",
        mode="before",
    )
    @classmethod
    def _blank_secret_to_none(cls, value: object) -> object:
        """Transforme une chaîne vide ou blanche en None."""
        if isinstance(value, str):
            value = value.strip()
            return value or None
        return value

    @field_validator("gemini_model", mode="before")
    @classmethod
    def _clean_model_name(cls, value: object) -> object:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("GEMINI_MODEL ne peut pas être vide.")
        return value.strip()

    @field_validator("report_output_dir", mode="before")
    @classmethod
    def _clean_report_dir(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return Path("reports")
        return value

    @property
    def gemini_api_key_value(self) -> str | None:
        """Clé Gemini effective (GEMINI_API_KEY prioritaire sur GOOGLE_API_KEY)."""
        secret = self.gemini_api_key or self.google_api_key
        return secret.get_secret_value() if secret is not None else None

    @property
    def tavily_api_key_value(self) -> str | None:
        secret = self.tavily_api_key
        return secret.get_secret_value() if secret is not None else None

    @property
    def has_gemini_api_key(self) -> bool:
        return bool(self.gemini_api_key_value)

    @property
    def has_tavily_api_key(self) -> bool:
        return bool(self.tavily_api_key_value)

    @property
    def report_output_path(self) -> Path:
        """Chemin absolu du dossier de rapports."""
        if self.report_output_dir.is_absolute():
            return self.report_output_dir
        return PROJECT_ROOT / self.report_output_dir


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Retourne la configuration mise en cache pour l'exécution courante."""
    return Settings()


def clear_settings_cache() -> None:
    """Vide le cache de configuration (utile pour les tests ou rechargements)."""
    get_settings.cache_clear()
