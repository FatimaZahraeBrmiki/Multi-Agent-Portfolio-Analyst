"""Outil de recherche web Tavily pour LangChain."""

from __future__ import annotations

from langchain_tavily import TavilySearch

from config import ConfigurationError, Settings, get_settings


def build_tavily_tool(settings: Settings | None = None) -> TavilySearch:
    """Construit l'outil Tavily LangChain utilisé par le Search Agent.

    La clé API est lue depuis la configuration ; le tool n'effectue aucun appel
    réseau à sa construction.
    """
    settings = settings or get_settings()
    api_key = settings.tavily_api_key_value
    if not api_key:
        raise ConfigurationError(
            "Clé Tavily absente : renseignez TAVILY_API_KEY dans le fichier .env "
            "(clé gratuite disponible sur https://app.tavily.com/home)."
        )

    return TavilySearch(
        max_results=settings.tavily_max_results,
        tavily_api_key=api_key,
        search_depth=settings.tavily_search_depth,
        include_answer=False,
        include_raw_content=False,
    )
