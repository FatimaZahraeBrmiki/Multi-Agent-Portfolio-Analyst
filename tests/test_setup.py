"""Tests de la configuration et des fabriques d'intégration (Phase 2)."""

from __future__ import annotations

import importlib

import pytest
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

from config import PROJECT_ROOT, ConfigurationError, Settings
from services.llm_service import build_chat_model
from tools.tavily_tool import build_tavily_tool


def _offline_settings(**overrides: object) -> Settings:
    """Settings sans lecture du .env ni des variables d'environnement."""
    base: dict[str, object] = {
        "gemini_api_key": None,
        "google_api_key": None,
        "tavily_api_key": None,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


def test_core_dependencies_importable() -> None:
    for module in (
        "langchain_core",
        "langchain_google_genai",
        "langchain_tavily",
        "langgraph",
        "pydantic",
        "pydantic_settings",
        "pandas",
        "plotly",
        "streamlit",
        "reportlab",
    ):
        assert importlib.import_module(module) is not None


def test_blank_secrets_are_treated_as_missing() -> None:
    settings = _offline_settings(
        gemini_api_key="   ",
        google_api_key="",
        tavily_api_key=" ",
    )
    assert settings.gemini_api_key_value is None
    assert settings.tavily_api_key_value is None
    assert settings.has_gemini_api_key is False
    assert settings.has_tavily_api_key is False


def test_google_api_key_alias_used_as_fallback() -> None:
    settings = _offline_settings(google_api_key="fake-google-key")
    assert settings.gemini_api_key_value == "fake-google-key"
    assert "fake-google-key" not in repr(settings)


def test_gemini_key_takes_priority_over_google_alias() -> None:
    settings = _offline_settings(
        gemini_api_key="fake-gemini-key",
        google_api_key="fake-google-key",
    )
    assert settings.gemini_api_key_value == "fake-gemini-key"


def test_build_chat_model_requires_gemini_key() -> None:
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        build_chat_model(_offline_settings())


def test_build_chat_model_uses_settings() -> None:
    settings = _offline_settings(
        gemini_api_key="fake-gemini-key",
        gemini_model="gemini-3.1-flash-lite",
        llm_temperature=0.2,
        llm_max_output_tokens=2048,
        llm_timeout_seconds=45,
        llm_max_retries=1,
    )
    llm = build_chat_model(settings)
    assert isinstance(llm, ChatGoogleGenerativeAI)
    assert llm.model == "gemini-3.1-flash-lite"
    assert llm.temperature == 0.2
    assert llm.max_output_tokens == 2048


def test_build_tavily_tool_requires_key() -> None:
    with pytest.raises(ConfigurationError, match="TAVILY_API_KEY"):
        build_tavily_tool(_offline_settings())


def test_build_tavily_tool_uses_settings() -> None:
    settings = _offline_settings(
        tavily_api_key="tvly-fake-key",
        tavily_max_results=3,
        tavily_search_depth="advanced",
    )
    tool = build_tavily_tool(settings)
    assert isinstance(tool, TavilySearch)
    assert tool.max_results == 3
    assert tool.search_depth == "advanced"
    assert tool.include_answer is False
    assert tool.include_raw_content is False
    assert tool.api_wrapper.tavily_api_key.get_secret_value() == "tvly-fake-key"


def test_report_output_path_is_resolved_from_project_root() -> None:
    settings = _offline_settings(report_output_dir="reports")
    assert settings.report_output_path == PROJECT_ROOT / "reports"


def test_env_example_lists_required_variables() -> None:
    content = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    for variable in (
        "GEMINI_API_KEY=",
        "GEMINI_MODEL=",
        "TAVILY_API_KEY=",
        "TAVILY_MAX_RESULTS=",
        "REPORT_LANGUAGE=",
        "REPORT_OUTPUT_DIR=",
    ):
        assert variable in content
    assert "OLLAMA" not in content.upper()
    assert "OPENAI" not in content.upper()
