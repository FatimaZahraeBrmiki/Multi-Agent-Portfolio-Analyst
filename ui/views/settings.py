"""Page « Settings » : configuration IA, modèle, rapport et workflow."""

from __future__ import annotations

import streamlit as st

from config import Settings, clear_settings_cache

from ..components import (
    callout,
    card_heading,
    confirm_dialog,
    info_list,
    integration_head,
    note,
    page_header,
    section_header,
)
from ..state import (
    CONFIRM_RESET_PREFS_KEY,
    DEFAULT_PREFS_KEY,
    default_prefs,
    display_path,
    get_prefs,
)

_WIDGET_KEYS = (
    "setting_language",
    "setting_search",
    "setting_max_steps",
    "setting_user_request",
)
_RESET_PENDING_KEY = "pa_reset_prefs_pending"
_RESET_NOTICE_KEY = "pa_settings_notice"


# ---------------------------------------------------------------------------
# Callbacks : synchronisent les widgets (éphémères) vers les préférences
# persistantes, puis les réamorcent au remontage de la page.
# ---------------------------------------------------------------------------


def _sync_language() -> None:
    st.session_state["pa_prefs"]["language"] = st.session_state["setting_language"]


def _sync_search() -> None:
    st.session_state["pa_prefs"]["search_enabled"] = bool(
        st.session_state["setting_search"]
    )


def _sync_max_steps() -> None:
    st.session_state["pa_prefs"]["max_steps"] = int(
        st.session_state["setting_max_steps"]
    )


def _sync_user_request() -> None:
    st.session_state["pa_prefs"]["user_request"] = st.session_state[
        "setting_user_request"
    ]


def _reload_configuration() -> None:
    clear_settings_cache()


def _ask_reset_preferences() -> None:
    st.session_state[CONFIRM_RESET_PREFS_KEY] = True


def _reset_preferences() -> None:
    """Callback de confirmation : signale la remise à zéro au prochain rendu."""
    st.session_state[_RESET_PENDING_KEY] = True


def _seed_widget_state(prefs: dict[str, object]) -> None:
    """Réamorce les widgets de la page depuis les préférences persistantes."""
    st.session_state.setdefault("setting_language", prefs.get("language", "fr"))
    st.session_state.setdefault("setting_search", bool(prefs.get("search_enabled", True)))
    steps = prefs.get("max_steps", 12)
    try:
        steps_int = max(5, min(30, int(steps)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        steps_int = 12
    st.session_state.setdefault("setting_max_steps", steps_int)
    st.session_state.setdefault("setting_user_request", prefs.get("user_request", ""))
    if st.session_state.get("setting_language") not in ("fr", "en"):
        st.session_state["setting_language"] = prefs.get("language", "fr")
    if not isinstance(st.session_state.get("setting_user_request"), str):
        st.session_state["setting_user_request"] = prefs.get("user_request", "")


def apply_pending_reset(settings: Settings) -> None:
    """Applique la remise à zéro confirmée avant de réamorcer les widgets."""
    if not st.session_state.pop(_RESET_PENDING_KEY, False):
        return
    for key in _WIDGET_KEYS:
        st.session_state.pop(key, None)
    st.session_state[DEFAULT_PREFS_KEY] = default_prefs(settings)
    st.session_state[_RESET_NOTICE_KEY] = (
        "Preferences were reset to the local configuration defaults."
    )


def render_settings(settings: Settings) -> None:
    apply_pending_reset(settings)
    prefs = get_prefs()
    _seed_widget_state(prefs)

    page_header(
        "Settings",
        "Settings",
        "Review AI connections, inspect the active model, choose report "
        "preferences and tune how the multi-agent workflow runs before each "
        "analysis.",
        meta=[
            ("Model", settings.gemini_model),
            ("Reports", display_path(settings.report_output_path)),
        ],
    )

    notice = st.session_state.pop(_RESET_NOTICE_KEY, None)
    if isinstance(notice, str) and notice:
        callout("success", "Preferences reset", notice)

    # ------------------------------------------------------------------
    # AI Configuration : Gemini API + Tavily API
    # ------------------------------------------------------------------
    section_header(
        "AI Configuration",
        "Connection status reflects whether the corresponding API key is present in "
        "the local configuration. Secret values are never displayed.",
        aside="Local .env",
    )
    col_gemini, col_tavily = st.columns(2, gap="medium")
    with col_gemini:
        with st.container(key="integration_gemini", border=True):
            integration_head(
                "Gemini API",
                "Google Gemini LLM for Supervisor arbitration, search synthesis and "
                "report drafting.",
                icon_name="activity",
                status_label=(
                    "Connected" if settings.has_gemini_api_key else "Disconnected"
                ),
                tone="ok" if settings.has_gemini_api_key else "warn",
            )
            info_list(
                [
                    ("Environment variable", "GEMINI_API_KEY"),
                    (
                        "API key",
                        "Detected" if settings.has_gemini_api_key else "Not detected",
                    ),
                    ("Model", settings.gemini_model),
                    (
                        "Analysis",
                        "Available" if settings.has_gemini_api_key else "Disabled",
                    ),
                ],
                mono_keys=("Environment variable", "Model"),
            )
            if not settings.has_gemini_api_key:
                note(
                    "Set GEMINI_API_KEY in the local .env file (free key available at "
                    "https://aistudio.google.com/apikey), then reload the configuration."
                )
    with col_tavily:
        with st.container(key="integration_tavily", border=True):
            integration_head(
                "Tavily API",
                "Tavily web search for the Search Agent: dated sources and cited "
                "market claims.",
                icon_name="search",
                status_label=(
                    "Connected" if settings.has_tavily_api_key else "Disconnected"
                ),
                tone="ok" if settings.has_tavily_api_key else "warn",
            )
            info_list(
                [
                    ("Environment variable", "TAVILY_API_KEY"),
                    (
                        "API key",
                        "Detected" if settings.has_tavily_api_key else "Not detected",
                    ),
                    (
                        "Web research",
                        "Enabled" if st.session_state.get("setting_search") else "Disabled",
                    ),
                    (
                        "Behaviour",
                        "Search active"
                        if settings.has_tavily_api_key
                        else "Degrades gracefully",
                    ),
                ],
                mono_keys=("Environment variable",),
            )
            if not settings.has_tavily_api_key:
                note(
                    "Without a key, enabled web research fails gracefully: the Search "
                    "Agent records the failure and the report is marked partial."
                )
    note(
        "API keys are read from the local .env file through the configuration service. "
        "Their values are never shown in the interface, reports or logs."
    )

    # ------------------------------------------------------------------
    # Model Configuration
    # ------------------------------------------------------------------
    section_header(
        "Model Configuration",
        "Read-only model parameters loaded from the local configuration on reload.",
    )
    with st.container(key="settings_model", border=True):
        card_heading(
            "Active model & limits",
            "Active LLM and request limits applied to every workflow invocation.",
        )
        info_list(
            [
                ("Model", settings.gemini_model),
                ("Provider", "Google Gemini"),
                ("Environment variable", "GEMINI_MODEL"),
                ("Temperature", f"{settings.llm_temperature:g}"),
                ("Max output tokens", f"{settings.llm_max_output_tokens:,}"),
                ("Timeout", f"{settings.llm_timeout_seconds:g} s"),
                ("Max retries", str(settings.llm_max_retries)),
            ],
            mono_keys=("Model", "Environment variable"),
        )
        note(
            "Model settings are not editable from the interface. Update the local .env "
            "file, then use Reload configuration at the bottom of this page."
        )

    # ------------------------------------------------------------------
    # Report Preferences
    # ------------------------------------------------------------------
    section_header(
        "Report Preferences",
        "Persisted for this session and applied to the next analysis run.",
    )
    with st.container(key="settings_preferences", border=True):
        card_heading(
            "Language & research",
            "Language and web research choices passed to the workflow on the "
            "Analysis page.",
        )
        col_language, col_search = st.columns([1, 1.3], gap="large")
        with col_language:
            st.selectbox(
                "Report language",
                ["fr", "en"],
                key="setting_language",
                format_func=lambda code: (
                    "Français (FR)" if code == "fr" else "English (EN)"
                ),
                on_change=_sync_language,
                help=(
                    "Language used by the Document Writer Agent for the full report "
                    "content and source labels."
                ),
            )
        with col_search:
            st.toggle(
                "Enable web research (Tavily)",
                key="setting_search",
                on_change=_sync_search,
                help=(
                    "Disable for portfolio-only runs: no web requests are sent and no "
                    "external sources are cited."
                ),
            )
            if not st.session_state.get("setting_search"):
                note(
                    "Portfolio-only mode: the Search Agent is skipped and the report "
                    "cites no external sources."
                )
            elif not settings.has_tavily_api_key:
                note(
                    "Tavily API key is missing: enabled web research fails gracefully "
                    "and the report is marked partial."
                )
            else:
                note(
                    "The Search Agent plans dated queries, collects sources and drafts "
                    "cited market claims."
                )
        info_list(
            [
                ("Reports directory", display_path(settings.report_output_path)),
                (
                    "Default report language",
                    settings.report_language.upper(),
                ),
            ],
            mono_keys=("Reports directory",),
        )

    # ------------------------------------------------------------------
    # Workflow Settings
    # ------------------------------------------------------------------
    section_header(
        "Workflow Settings",
        "Optional controls for the Supervisor step budget, the user request and the "
        "local configuration reload.",
    )
    with st.container(key="settings_advanced", border=True):
        card_heading(
            "Step budget & request",
            "Defaults come from the local configuration; changes persist for this "
            "session.",
        )
        st.slider(
            "Maximum Supervisor steps",
            min_value=5,
            max_value=30,
            step=1,
            key="setting_max_steps",
            on_change=_sync_max_steps,
            help="Safety budget for the graph loop (between 5 and 30 steps).",
        )
        st.text_area(
            "User request",
            key="setting_user_request",
            max_chars=1000,
            height=96,
            on_change=_sync_user_request,
            help=(
                "Passed to the Team Supervisor and considered in its routing "
                "decisions. Agents still rely only on portfolio data and retrieved "
                "sources."
            ),
        )
        info_list(
            [
                ("Default max Supervisor steps", str(settings.max_supervisor_steps)),
                (
                    "Gemini API key",
                    "Detected" if settings.has_gemini_api_key else "Not detected",
                ),
                (
                    "Tavily API key",
                    "Detected" if settings.has_tavily_api_key else "Not detected",
                ),
            ]
        )
        with st.container(horizontal=True, gap="small"):
            st.button(
                "Reload configuration",
                key="settings_reload_config",
                on_click=_reload_configuration,
                width="content",
            )
            st.button(
                "Reset preferences",
                key="settings_reset_preferences",
                on_click=_ask_reset_preferences,
                width="content",
            )
        note(
            "Reloading reads the local .env file again and refreshes integration "
            "status, model and paths. Session preferences are kept."
        )
        confirm_dialog(
            open_key=CONFIRM_RESET_PREFS_KEY,
            title="Reset preferences?",
            message=(
                "Report language, web research, maximum Supervisor steps and the "
                "user request will be restored to the local configuration defaults."
            ),
            confirm_label="Reset preferences",
            confirm_key="confirm_reset_preferences",
            cancel_key="cancel_reset_preferences",
            on_confirm=_reset_preferences,
            icon_name="rotate-ccw",
            tone="warning",
        )
