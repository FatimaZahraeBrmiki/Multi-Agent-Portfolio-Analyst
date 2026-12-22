"""Portfolio Analyst — interface Streamlit du système multi-agents LangGraph.

Lancement : ``streamlit run app.py``

Ce module reste le point d'entrée : configuration, barre latérale, navigation,
exécution en streaming du graphe et routage vers les vues ``ui/views/*``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from pathlib import Path
from time import perf_counter
from typing import Any, cast
from uuid import uuid4

import streamlit as st

from config import PROJECT_ROOT, ConfigurationError, Settings, get_settings
from graph import workflow as workflow_module
from graph.state import PortfolioGraphState
from services.upload_service import UploadError, saved_uploaded_portfolio
from ui import theme
from ui.components import loading_state_html
from ui.derive import clean_summary_paths
from ui.icons import lucide_icon as _lucide_icon
from ui.state import (
    FOCUS_REPORT_KEY,
    NAV_PAGES,
    PENDING_PAGE_KEY,
    SAMPLE_PORTFOLIO_LABEL,
    SAMPLE_PORTFOLIO_PATH,
    ActivePortfolio,
    active_portfolio,
    append_run_history,
    get_prefs,
    init_session_state,
)
from ui.views.analysis import AttemptError, render_analysis
from ui.views.overview import render_overview
from ui.views.portfolio import render_portfolio
from ui.views.reports import render_reports
from ui.views.settings import apply_pending_reset, render_settings

FAVICON_PATH = PROJECT_ROOT / "assets" / "favicon.png"

_LIVE_NODE_LABELS: dict[str, str] = {
    "supervisor": "Team Supervisor",
    "read_portfolio": "Read Portfolio Agent",
    "search_agent": "Search Agent",
    "compute_analysis": "Analysis Service",
    "write_report": "Document Writer Agent",
    "finalize": "Finalize",
}

# Champs cumulés par réducteur `operator.add` dans l'état LangGraph.
_CUMULATIVE_STATE_KEYS = frozenset({"trace", "errors", "supervisor_history"})


# ---------------------------------------------------------------------------
# Exécution en direct (streaming LangGraph)
# ---------------------------------------------------------------------------


def _merge_stream_update(
    accumulated: dict[str, Any], update: dict[str, Any]
) -> dict[str, Any]:
    """Fusionne un chunk ``stream_mode='updates'`` dans un état accumulé.

    Reproduit les réducteurs ``operator.add`` de l'état LangGraph pour
    ``trace``, ``errors`` et ``supervisor_history`` ; les autres champs sont
    simplement écrasés par la dernière valeur retournée par le nœud.
    """
    merged = dict(accumulated)
    if not isinstance(update, dict):
        return merged
    for node_update in update.values():
        if not isinstance(node_update, dict):
            continue
        for key, value in node_update.items():
            if key in _CUMULATIVE_STATE_KEYS:
                existing = merged.get(key)
                base = list(existing) if isinstance(existing, list) else []
                merged[key] = base + (list(value) if isinstance(value, list) else [])
            else:
                merged[key] = value
    return merged


def _format_live_trace(state: dict[str, Any]) -> str:
    """Journal d'exécution en direct (markdown), sans emoji."""
    trace = state.get("trace") or []
    if not trace:
        return "_Starting the multi-agent graph…_"
    lines = ["**Live execution journal**"]
    for event in trace:
        node_label = _LIVE_NODE_LABELS.get(event.node, event.node)
        event_summary = clean_summary_paths(event.summary)
        summary = (
            event_summary if len(event_summary) <= 280 else event_summary[:277] + "…"
        )
        lines.append(f"- **Step {event.step} — {node_label}**: {summary}")
    lines.append("")
    lines.append(
        "The full journal and Supervisor decisions remain available in the "
        "“Supervision & trace” tab once the run finishes."
    )
    return "\n\n".join(lines)


def _run_workflow_live(
    workflow: Any,
    portfolio_path: str | Path,
    *,
    controls: dict[str, Any],
    portfolio_label: str,
    execution_id: str,
) -> PortfolioGraphState:
    """Exécute le workflow en streaming et affiche la trace au fil de l'eau."""
    accumulated: dict[str, Any] = {
        "execution_id": execution_id,
        "portfolio_label": portfolio_label,
        "search_enabled": bool(controls["search_enabled"]),
        "language": controls["language"],
        "max_steps": int(controls["max_steps"]),
        "search": None,
    }
    with st.status(
        "Running the multi-agent graph (Supervisor → agents → report)…",
        expanded=True,
    ) as run_status:
        live_area = st.empty()
        live_area.html(loading_state_html("Starting the multi-agent graph…"))
        try:
            for update in workflow.stream(
                portfolio_path,
                search_enabled=controls["search_enabled"],
                language=controls["language"],
                user_request=controls["user_request"],
                max_steps=controls["max_steps"],
                portfolio_label=portfolio_label,
                execution_id=execution_id,
            ):
                accumulated = _merge_stream_update(accumulated, update)
                node = next(iter(update), "") if isinstance(update, dict) else ""
                live_area.markdown(_format_live_trace(accumulated))
                run_status.update(
                    label=(
                        "Running — "
                        f"{_LIVE_NODE_LABELS.get(node, node or 'graph')}"
                    )
                )
        except Exception:
            run_status.update(
                label="Run interrupted by an error",
                state="error",
                expanded=True,
            )
            raise
        trace = accumulated.get("trace") or []
        live_area.markdown(_format_live_trace(accumulated))
        run_status.update(
            label=(
                f"Run finished — {len(trace)} event(s), "
                f"{accumulated.get('step_count', 0)} step(s)"
            ),
            state="complete",
            expanded=False,
        )
    return cast(PortfolioGraphState, accumulated)


# ---------------------------------------------------------------------------
# Exécution déclenchée par la page Analysis
# ---------------------------------------------------------------------------


def _record_run_attempt(
    *,
    run_id: str | None = None,
    started: float,
    source: str,
    language: str,
    search_enabled: bool,
    max_steps: int,
    status: str,
    step_count: int = 0,
    final_summary: str = "",
    report_id: str | None = None,
    report_validated: bool = False,
    error: str = "",
) -> None:
    """Ajoute une tentative d'exécution réelle à l'historique de session."""
    append_run_history(
        {
            "run_id": run_id or uuid4().hex[:8],
            "recorded_at": datetime.now(timezone.utc),
            "source": source,
            "language": language,
            "search_enabled": bool(search_enabled),
            "max_steps": int(max_steps),
            "status": status,
            "step_count": int(step_count),
            "duration_seconds": round(max(0.0, perf_counter() - started), 2),
            "final_summary": clean_summary_paths(
                final_summary or "No final summary was produced."
            ),
            "report_id": report_id,
            "report_validated": bool(report_validated),
            "error": error,
        }
    )


def run_analysis_workflow(
    settings: Settings,
    active: ActivePortfolio,
    prefs: dict[str, Any],
) -> AttemptError | None:
    """Construit le graphe réel, l'exécute en streaming et mémorise le résultat.

    Retourne un ``AttemptError`` lisible en cas d'échec de configuration,
    d'import ou d'exécution ; aucun résultat n'est alors publié. Chaque
    tentative réelle est consignée dans l'historique de session.
    """
    st.session_state.pop("workflow_result", None)
    st.session_state.pop("workflow_result_meta", None)

    search_enabled = bool(prefs.get("search_enabled", True))
    language = str(prefs.get("language", settings.report_language))
    max_steps = int(prefs.get("max_steps", settings.max_supervisor_steps))
    user_request = str(prefs.get("user_request", ""))
    source_label = active.display_name or "No portfolio selected"
    execution_id = uuid4().hex[:8]
    started = perf_counter()

    def _record_failure(title: str, message: str) -> AttemptError:
        _record_run_attempt(
            run_id=execution_id,
            started=started,
            source=source_label,
            language=language,
            search_enabled=search_enabled,
            max_steps=max_steps,
            status="failed",
            final_summary=f"{title}: {message}",
            error=message,
        )
        return AttemptError(title, message)

    try:
        workflow = workflow_module.create_default_workflow(
            settings,
            search_enabled=search_enabled,
            language=language,
            max_steps=max_steps,
        )
        controls = {
            "search_enabled": search_enabled,
            "language": language,
            "max_steps": max_steps,
            "user_request": user_request,
        }
        if active.mode == "sample":
            state = _run_workflow_live(
                workflow,
                SAMPLE_PORTFOLIO_PATH,
                controls=controls,
                portfolio_label=SAMPLE_PORTFOLIO_LABEL,
                execution_id=execution_id,
            )
            source_label = SAMPLE_PORTFOLIO_LABEL
        else:
            if active.upload_bytes is None:
                return _record_failure(
                    "Portfolio import failed",
                    "No uploaded file content is available for this run.",
                )
            with saved_uploaded_portfolio(
                active.upload_bytes, active.upload_name
            ) as saved:
                state = _run_workflow_live(
                    workflow,
                    saved.path,
                    controls=controls,
                    portfolio_label=saved.display_name,
                    execution_id=execution_id,
                )
                source_label = saved.display_name
        st.session_state["workflow_result"] = state
        st.session_state["workflow_result_meta"] = {
            "execution_id": execution_id,
            "source": source_label,
            "language": language,
            "search_enabled": search_enabled,
            "max_steps": max_steps,
            "user_request": user_request,
        }
        report = state.get("report")
        report_id = getattr(report, "report_id", None) if report is not None else None
        report_validated = (
            bool(getattr(report, "validation_passed", False))
            if report is not None
            else False
        )
        if report_id:
            st.session_state[FOCUS_REPORT_KEY] = str(report_id)
        _record_run_attempt(
            run_id=execution_id,
            started=started,
            source=source_label,
            language=language,
            search_enabled=search_enabled,
            max_steps=max_steps,
            status=str(state.get("status", "pending")),
            step_count=int(state.get("step_count", 0) or 0),
            final_summary=str(
                state.get("final_summary") or "No final summary was produced."
            ),
            report_id=str(report_id) if report_id else None,
            report_validated=report_validated,
        )
    except ConfigurationError as exc:
        return _record_failure("Configuration error", str(exc))
    except UploadError as exc:
        return _record_failure(
            "Portfolio import failed", f"({exc.code}) {exc.message}"
        )
    except Exception as exc:  # noqa: BLE001 - message d'erreur lisible pour l'UI
        return _record_failure(
            "Unexpected execution error", f"{type(exc).__name__}: {exc}"
        )
    return None


# ---------------------------------------------------------------------------
# Barre latérale
# ---------------------------------------------------------------------------


def _sidebar_go_settings() -> None:
    """Callback du bouton « Settings » de la barre latérale."""
    st.session_state[PENDING_PAGE_KEY] = "Settings"


def _render_sidebar(settings: Settings) -> None:
    gemini_ok = settings.has_gemini_api_key
    tavily_ok = settings.has_tavily_api_key
    prefs = get_prefs()
    language = str(prefs.get("language", settings.report_language)).upper()
    search_on = bool(prefs.get("search_enabled", True))
    steps = prefs.get("max_steps", settings.max_supervisor_steps)

    with st.sidebar:
        st.html(
            '<div class="pa-brand">'
            f'<div class="pa-brand-mark">{_lucide_icon("chart-no-axes-combined", size=19)}</div>'
            '<div><div class="pa-brand-name">Portfolio Analyst</div>'
            '<div class="pa-brand-sub">AI-Powered Portfolio Intelligence</div></div>'
            "</div>"
        )
        st.radio(
            "Navigation",
            list(NAV_PAGES),
            key="nav_page",
            label_visibility="collapsed",
        )
        with st.container(key="sidebar_bottom"):
            st.html(
                '<div class="pa-sidebar-sep"></div>'
                '<div class="pa-sidebar-label">Connections</div>'
                '<div class="pa-status-list">'
                '<div class="pa-status-row">'
                f'<span class="pa-status-dot {"is-ok" if gemini_ok else "is-off"}"></span>'
                '<span class="pa-status-name">Gemini</span>'
                f'<span class="pa-status-value {"is-off" if not gemini_ok else ""}">'
                f'{"Connected" if gemini_ok else "Disconnected"}</span></div>'
                '<div class="pa-status-row">'
                f'<span class="pa-status-dot {"is-ok" if tavily_ok else "is-off"}"></span>'
                '<span class="pa-status-name">Tavily</span>'
                f'<span class="pa-status-value {"is-off" if not tavily_ok else ""}">'
                f'{"Connected" if tavily_ok else "Disconnected"}</span></div>'
                "</div>"
                '<div class="pa-model">'
                '<span class="pa-model-label">LLM model</span>'
                f'<span class="pa-model-value">{_escape(settings.gemini_model)}</span>'
                "</div>"
                '<div class="pa-sidebar-config">'
                f"<span>Reports <strong>{_escape(language)}</strong></span>"
                f"<span>Web search <strong>{'On' if search_on else 'Off'}</strong></span>"
                f"<span>Steps <strong>{_escape(steps)}</strong></span>"
                "</div>"
            )
            st.button(
                "Settings",
                key="sidebar_settings_btn",
                on_click=_sidebar_go_settings,
                width="stretch",
            )
            st.html(
                '<div class="pa-sidebar-footer">'
                "LangGraph multi-agent workflow · deterministic cost-basis analysis.<br>"
                "API keys are read from the local environment and never displayed."
                "</div>"
            )


def _escape(value: Any) -> str:
    return escape(str(value), quote=True)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------


def _render_footer() -> None:
    st.html(
        '<div class="pa-footer">'
        "<span>Portfolio Analyst · LangGraph multi-agent workflow</span>"
        "<span>Declared cost basis only · No market value or return is estimated</span>"
        "</div>"
    )


def main() -> None:
    st.set_page_config(
        page_title="Portfolio Analyst",
        page_icon=str(FAVICON_PATH) if FAVICON_PATH.is_file() else None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    theme.inject_global_css()
    settings = get_settings()
    init_session_state(settings)
    # Une remise à zéro confirmée dans Settings s'applique avant le rendu de la
    # barre latérale pour que ses indicateurs reflètent immédiatement les défauts.
    apply_pending_reset(settings)

    # Navigation programmatique : appliquée avant la création du widget radio.
    pending = st.session_state.pop(PENDING_PAGE_KEY, None)
    if pending in NAV_PAGES:
        st.session_state["nav_page"] = pending

    _render_sidebar(settings)

    page = st.session_state.get("nav_page")
    if page not in NAV_PAGES:
        page = "Overview"

    if page == "Overview":
        render_overview(settings)
    elif page == "Portfolio":
        render_portfolio(settings)
    elif page == "Analysis":
        render_analysis(settings, run_workflow=run_analysis_workflow)
    elif page == "Reports":
        render_reports(settings)
    elif page == "Settings":
        render_settings(settings)

    _render_footer()


if __name__ == "__main__":
    main()
