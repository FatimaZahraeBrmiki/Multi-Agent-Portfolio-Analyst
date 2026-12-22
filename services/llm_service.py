"""Fabrique du modèle de langage Gemini via LangChain."""

from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI

from config import ConfigurationError, Settings, get_settings


def build_chat_model(settings: Settings | None = None) -> ChatGoogleGenerativeAI:
    """Construit le client Gemini configuré pour l'application.

    La clé API est obligatoire : l'application n'utilise pas de fournisseur
    local. Le client n'effectue aucun appel réseau à sa construction.
    """
    settings = settings or get_settings()
    api_key = settings.gemini_api_key_value
    if not api_key:
        raise ConfigurationError(
            "Clé Gemini absente : renseignez GEMINI_API_KEY dans le fichier .env "
            "(clé gratuite disponible sur https://aistudio.google.com/apikey)."
        )

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=api_key,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_output_tokens,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
