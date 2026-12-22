"""Page « Analysis » : exécution réelle du graphe, statuts des agents et résultats."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

import streamlit as st

from config import Settings
from graph.state import DEFAULT_MAX_STEPS
from models.schemas import AnalysisReport, PortfolioReport, ReportArtifact, SearchReport

from ..components import (
    Cell,
    HeaderAction,
    KpiCard,
    agent_timeline,
    bullet_list,
    callout,
    chip,
    chip_row,
    chips_html,
    confirm_dialog,
    empty_state,
    esc,
    flow_diagram,
    format_date,
    format_datetime,
    format_money,
    format_pct,
    html_table,
    issues_table,
    kpi_grid,
    note,
    page_header,
    pill,
    safe_href,
    section_header,
    stat_strip,
    subhead,
    tone_pill,
)
from ..derive import (
    clean_summary_paths,
    derive_agent_states,
    derive_flow_states,
    flow_footer_note,
    workflow_status_display,
)
from ..state import (
    CONFIRM_CLEAR_RESULT_KEY,
    MAX_RUN_HISTORY,
    PENDING_RUN_ANALYSIS_KEY,
    active_portfolio,
    get_prefs,
    navigate,
    run_history,
)


@dataclass(frozen=True)
class AttemptError:
    """Échec d'une tentative d'exécution, affiché en callout dans la page."""

    title: str
    message: str


RunWorkflow = Callable[[Settings, Any, dict[str, Any]], AttemptError | None]

_FINDING_CATEGORY: dict[str, str] = {
    "portfolio": "Portfolio",
    "allocation": "Allocation",
    "concentration": "Concentration",
    "holding_period": "Holding period",
    "data_quality": "Data quality",
    "market_context": "Market context",
    "performance": "Performance",
    "risk": "Risk",
    "market_landscape": "Market landscape",
    "asset": "Asset",
    "trend": "Trend",
}

_SEARCH_STATUS: dict[str, tuple[str, str]] = {
    "complete": ("Completed", "ok"),
    "partial": ("Partial", "warn"),
    "failed": ("Failed", "danger"),
    "empty": ("No results", "neutral"),
    "skipped": ("Not run", "neutral"),
}

_NODE_LABELS: dict[str, str] = {
    "supervisor": "Team Supervisor",
    "read_portfolio": "Read Portfolio Agent",
    "search_agent": "Search Agent",
    "compute_analysis": "Analysis Service",
    "write_report": "Document Writer Agent",
    "finalize": "Finalize",
}

_RUN_TONE: dict[str, str] = {
    "completed": "success",
    "partial": "warning",
    "failed": "danger",
    "pending": "info",
}

_RUN_TITLE: dict[str, str] = {
    "completed": "Analysis completed",
    "partial": "Analysis completed with limitations",
    "failed": "Analysis failed",
    "pending": "Analysis pending",
}

_TAB_INTRO = '<p class="pa-tab-intro">{}</p>'


def _intro(text: str) -> None:
    st.html(_TAB_INTRO.format(esc(text)))


# ---------------------------------------------------------------------------
# Onglets de résultats
# ---------------------------------------------------------------------------


def _render_findings_tab(analysis: AnalysisReport | None) -> None:
    _intro(
        "Deterministic findings consolidated by the Analysis Service from the "
        "validated portfolio and the search artefact."
    )
    if analysis is None:
        callout(
            "info",
            "No consolidated analysis",
            "The Analysis Service did not produce a consolidated analysis for this "
            "run. Check the Data quality tab for details.",
        )
        return

    if analysis.status != "complete":
        callout(
            "danger",
            "Analysis incomplete",
            "The Analysis Service reported status 'failed'. Findings and indicators "
            "may be incomplete; check the Data quality tab.",
        )

    top_sector = analysis.top_sector
    top_position = analysis.top_position
    concentration = analysis.concentration
    stat_strip(
        [
            (
                "Top sector",
                f"{top_sector.sector} · {format_pct(top_sector.weight)}"
                if top_sector is not None
                else "Not available",
            ),
            (
                "Top position",
                f"{top_position.symbol} · {format_pct(top_position.weight)}"
                if top_position is not None
                else "Not available",
            ),
            (
                "Sector HHI",
                f"{concentration.sector_hhi:.3f}"
                if concentration is not None
                else "Not available",
            ),
            (
                "Position HHI",
                f"{concentration.position_hhi:.3f}"
                if concentration is not None
                else "Not available",
            ),
            (
                "Avg. holding age",
                f"{analysis.cost_weighted_average_age_days:.1f} days",
            ),
            (
                "Market context",
                "Available" if analysis.market_context_available else "Not available",
            ),
            ("Web sources", str(analysis.source_count)),
            ("Cited claims", str(analysis.claim_count)),
        ]
    )

    subhead("Internal findings")
    if analysis.findings:
        rows: list[list[Any]] = [
            [
                Cell(f'<span class="pa-code">{esc(finding.id)}</span>'),
                _FINDING_CATEGORY.get(finding.category, finding.category),
                "Limitation" if finding.kind == "limitation" else "Fact",
                finding.statement,
            ]
            for finding in analysis.findings
        ]
        html_table(
            ["ID", "Category", "Type", "Finding"],
            rows,
            compact=True,
            empty_message="No internal finding was recorded.",
        )
    else:
        note("No internal finding was recorded by the Analysis Service for this run.")

    subhead("Unavailable metrics")
    if analysis.unavailable_metrics:
        html_table(
            ["Metric", "Reason", "Required data"],
            [
                [item.metric, item.reason, item.required_data or "—"]
                for item in analysis.unavailable_metrics
            ],
            compact=True,
        )
    else:
        note("No unavailable metric was reported.")

    if analysis.methodology_notes:
        with st.expander("Methodology notes"):
            bullet_list(analysis.methodology_notes)


def _render_web_tab(search: SearchReport | None) -> None:
    _intro(
        "Web research artefact from the Search Agent: executed queries, cited "
        "market claims and the dated source registry."
    )
    if search is None:
        callout(
            "neutral",
            "No web research for this run",
            "Web research was disabled, skipped or not reached. No external sources "
            "were collected and the report cites none.",
        )
        return

    status_label, _tone = _SEARCH_STATUS.get(
        search.status, (str(search.status).title(), "neutral")
    )
    stat_strip(
        [
            ("Status", status_label),
            ("Queries", f"{search.queries_executed} / {len(search.queries_planned)}"),
            ("Failed queries", str(len(search.queries_failed))),
            ("Sources", str(len(search.sources))),
            ("Cited claims", str(len(search.claims))),
            ("Retryable failure", "Yes" if search.retryable_failure else "No"),
        ]
    )

    if search.status == "failed":
        first_error = (
            search.queries_failed[0].error if search.queries_failed else ""
        )
        callout(
            "danger",
            "Search failed",
            first_error
            or "The Search Agent reported a failed search without further detail.",
        )
        note(
            "The workflow continued in degraded mode without external sources; the "
            "report is marked partial."
        )
    elif search.status == "partial":
        callout(
            "warning",
            "Search partially completed",
            f"{len(search.queries_failed)} query failure(s) were recorded. The report "
            "relies only on the sources actually collected.",
        )
    elif search.status == "empty":
        callout(
            "neutral",
            "No relevant sources found",
            "The planned queries returned no usable source; no external source is "
            "cited in the report.",
        )

    if search.unsearched_symbols:
        callout(
            "info",
            "Symbols not covered by the search plan",
            ", ".join(search.unsearched_symbols),
        )

    subhead("Cited market claims")
    if search.claims:
        html_table(
            ["Category", "Claim", "Sources", "Symbols"],
            [
                [
                    _FINDING_CATEGORY.get(claim.category, claim.category),
                    claim.text,
                    ", ".join(f"[{sid}]" for sid in claim.source_ids),
                    ", ".join(claim.symbols) if claim.symbols else "—",
                ]
                for claim in search.claims
            ],
            compact=True,
        )
    else:
        note("No market claim was cited by the Search Agent for this run.")

    subhead("Source registry")
    if search.sources:
        rows: list[list[Any]] = []
        for source in search.sources:
            href = safe_href(source.url)
            title_html = esc(source.title)
            if href is not None:
                title_html = (
                    f'<a class="pa-link" href="{href}" target="_blank" '
                    f'rel="noopener noreferrer">{title_html}</a>'
                )
            snippet = " ".join(str(source.snippet).split())
            if len(snippet) > 240:
                snippet = snippet[:239].rstrip() + "…"
            source_html = f'<div class="pa-source-title">{title_html}</div>'
            if snippet:
                source_html += f'<div class="pa-source-snippet">{esc(snippet)}</div>'
            rows.append(
                [
                    Cell(f'<span class="pa-code">{esc(source.id)}</span>'),
                    Cell(source_html),
                    source.domain,
                    format_date(source.published_date)
                    if source.published_date is not None
                    else "Unknown",
                    format_date(source.retrieved_at.date()),
                ]
            )
        html_table(
            ["#", "Source", "Domain", "Published", "Retrieved"],
            rows,
            compact=True,
        )
    else:
        note("No source was collected for this run.")

    if search.queries_failed:
        subhead("Failed queries")
        html_table(
            ["Query", "Category", "Error", "Retryable"],
            [
                [
                    failure.query,
                    failure.category,
                    failure.error,
                    "Yes" if failure.retryable else "No",
                ]
                for failure in search.queries_failed
            ],
            compact=True,
        )

    if search.unavailable_topics:
        subhead("Unavailable topics")
        bullet_list(search.unavailable_topics)

    if search.issues:
        subhead("Search incidents")
        issues_table(search.issues)

    if search.queries_planned:
        with st.expander(f"Search plan ({len(search.queries_planned)} queries)"):
            html_table(
                ["Query", "Category", "Topic", "Time range", "Target"],
                [
                    [
                        query.query,
                        query.category,
                        query.topic,
                        query.time_range or "—",
                        query.symbol or query.sector or "Market",
                    ]
                    for query in search.queries_planned
                ],
                compact=True,
            )
    if search.notes:
        with st.expander("Research notes"):
            bullet_list(search.notes)


def _render_trace_tab(state: dict[str, Any]) -> None:
    _intro(
        "Supervisor arbitrations and the execution journal recorded by the compiled "
        "LangGraph state."
    )
    history = list(state.get("supervisor_history") or [])
    trace = list(state.get("trace") or [])

    subhead("Supervisor decisions")
    if history:
        html_table(
            ["Step", "Action", "Decision & reason", "Instructions"],
            [
                [
                    str(entry.get("step")) if entry.get("step") is not None else "—",
                    str(entry.get("action") or "—"),
                    str(entry.get("reason") or "—"),
                    str(entry.get("instructions") or "—"),
                ]
                for entry in history
            ],
            numeric_columns=[0],
            compact=True,
        )
    else:
        note("No Supervisor decision was recorded for this run.")

    subhead("Execution journal")
    if trace:
        html_table(
            ["Step", "Node", "Action", "Summary", "Timestamp"],
            [
                [
                    str(event.step),
                    _NODE_LABELS.get(event.node, event.node),
                    event.action or "—",
                    clean_summary_paths(event.summary),
                    format_datetime(event.at),
                ]
                for event in trace
            ],
            numeric_columns=[0],
            compact=True,
        )
    else:
        note("No trace event was recorded for this run.")

    status = str(state.get("status", "pending"))
    status_label, _tone = workflow_status_display(status)
    stat_strip(
        [
            ("Steps consumed", str(state.get("step_count", 0))),
            ("Step budget", str(state.get("max_steps", DEFAULT_MAX_STEPS))),
            ("Search attempts", str(state.get("search_attempts", 0))),
            ("Writer attempts", str(state.get("writer_attempts", 0))),
            (
                "Search enabled",
                "Yes" if state.get("search_enabled", True) else "No",
            ),
            ("Final status", status_label),
        ]
    )
    note(
        "The Supervisor selects each action through the StateGraph conditional "
        "edges; every agent returns to the Supervisor. The LLM is consulted only "
        "when an arbitration is required (retry vs degraded mode, repair vs stop)."
    )


def _render_quality_tab(state: dict[str, Any]) -> None:
    _intro(
        "Errors, warnings and incidents recorded across the workflow, the portfolio "
        "validation, web research and the report writer."
    )
    state_errors = [str(error) for error in (state.get("errors") or [])]
    portfolio: PortfolioReport | None = state.get("portfolio")
    search: SearchReport | None = state.get("search")
    analysis_error = state.get("analysis_error")
    report: ReportArtifact | None = state.get("report")

    portfolio_issues = list(portfolio.issues) if portfolio is not None else []
    search_issues = list(search.issues) if search is not None else []
    report_error_rows: list[tuple[str, str]] = []
    if report is not None:
        report_error_rows.extend(
            ("Generation", str(error)) for error in report.generation_errors
        )
        report_error_rows.extend(
            ("Validation", str(error)) for error in report.validation_errors
        )
        report_error_rows.extend(
            ("Export", str(error)) for error in report.export_errors
        )

    if report is not None:
        stat_strip(
            [
                (
                    "Report validation",
                    "Passed" if report.validation_passed else "Failed",
                ),
                ("Export status", str(report.export_status).title()),
                ("Recommendations", str(len(report.recommendations))),
                ("Cited sources", str(len(report.cited_source_ids))),
            ]
        )

    found_any = bool(
        state_errors or portfolio_issues or search_issues or analysis_error or report_error_rows
    )

    if state_errors:
        subhead("Workflow incidents")
        note(
            "An incident may have been resolved by a retry or repair: the final "
            "status and summary above are authoritative."
        )
        bullet_list(state_errors)
    if portfolio_issues:
        subhead("Portfolio validation issues")
        issues_table(portfolio_issues)
    if search_issues:
        subhead("Search incidents")
        issues_table(search_issues)
    if analysis_error:
        subhead("Analysis service error")
        callout("danger", "Analysis error", str(analysis_error))
    if report_error_rows:
        subhead("Report errors")
        html_table(
            ["Stage", "Error"],
            [[stage, error] for stage, error in report_error_rows],
            compact=True,
        )
    if not found_any:
        callout(
            "success",
            "No errors or warnings",
            "No incident was recorded by the workflow, the portfolio validation, web "
            "research or the report writer for this run.",
        )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def _search_meta_text(prefs: dict[str, Any], settings: Settings) -> str:
    if not prefs.get("search_enabled", True):
        return "Disabled"
    if not settings.has_tavily_api_key:
        return "Enabled · Tavily disconnected"
    return "Enabled"


def _ask_clear_result() -> None:
    st.session_state[CONFIRM_CLEAR_RESULT_KEY] = True


def _clear_result() -> None:
    st.session_state.pop("workflow_result", None)
    st.session_state.pop("workflow_result_meta", None)


def _format_duration(value: Any) -> str:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{seconds:.1f} s"


def _render_run_history() -> None:
    """Historique réel des tentatives d'exécution de la session."""
    history = run_history()
    section_header(
        "Run History",
        "Actual executions attempted during this session, newest first. Statuses, "
        "step counts and durations come from recorded runs; nothing is simulated.",
        aside=f"{len(history)} run(s) · last {MAX_RUN_HISTORY} kept",
    )
    if not history:
        empty_state(
            "history",
            "No runs recorded yet",
            "Every execution started from this page is listed here with its real "
            "status, source, step count, duration and report reference.",
        )
        return

    rows: list[list[Any]] = []
    for entry in history:
        status = str(entry.get("status", "pending"))
        status_label, status_tone = workflow_status_display(status)
        steps = entry.get("step_count", 0)
        max_steps = entry.get("max_steps", DEFAULT_MAX_STEPS)
        report_id = entry.get("report_id")
        if report_id:
            validated = bool(entry.get("report_validated"))
            badge = (
                pill("Validated", "ok")
                if validated
                else pill("Not validated", "danger")
            )
            report_cell = Cell(
                f'<span class="pa-code">{esc(report_id)}</span> {badge}'
            )
        else:
            report_cell = Cell('<span class="muted">—</span>')
        recorded_at = entry.get("recorded_at")
        time_text = (
            format_datetime(recorded_at)
            if isinstance(recorded_at, datetime)
            else "—"
        )
        rows.append(
            [
                time_text,
                str(entry.get("source") or "—"),
                str(entry.get("language") or "—").upper(),
                "Web search"
                if entry.get("search_enabled")
                else "Portfolio only",
                Cell(tone_pill(status_label, status_tone)),
                Cell(f"{steps} / {max_steps}", css_class="num"),
                Cell(_format_duration(entry.get("duration_seconds")), css_class="num"),
                report_cell,
            ]
        )
    html_table(
        [
            "Time",
            "Source",
            "Language",
            "Mode",
            "Status",
            "Steps",
            "Duration",
            "Report",
        ],
        rows,
        compact=True,
        empty_message="No run recorded.",
    )
    note(
        "Run history is kept for this session only. Exported reports remain available "
        "in the Reports page."
    )


def _render_results(state: dict[str, Any], meta: dict[str, Any]) -> None:
    head_left, head_right = st.columns([3.5, 1.5], vertical_alignment="bottom")
    with head_left:
        section_header(
            "Results",
            "Outcome of the last execution — findings, web research, supervision "
            "trace and data quality.",
        )
    report: ReportArtifact | None = state.get("report")
    report_ready = bool(
        report is not None and getattr(report, "validation_passed", False)
    )
    with head_right:
        with st.container(horizontal=True, horizontal_alignment="right", gap="small"):
            if st.button(
                "View report",
                key="analysis_view_report",
                disabled=not report_ready,
                help=(
                    None
                    if report_ready
                    else "No validated report is available for this run."
                ),
                width="content",
            ):
                st.session_state["pa_focus_report"] = report.report_id  # type: ignore[union-attr]
                navigate("Reports")
            st.button(
                "Clear result",
                key="analysis_clear_result",
                on_click=_ask_clear_result,
                width="content",
            )
    confirm_dialog(
        open_key=CONFIRM_CLEAR_RESULT_KEY,
        title="Clear analysis result?",
        message=(
            "The last analysis result will be removed from this session. Exported "
            "reports and the run history are kept."
        ),
        confirm_label="Clear result",
        confirm_key="confirm_clear_result",
        cancel_key="cancel_clear_result",
        on_confirm=_clear_result,
        icon_name="trash-2",
        tone="danger",
    )

    status = str(state.get("status", "pending"))
    callout(
        _RUN_TONE.get(status, "info"),  # type: ignore[arg-type]
        _RUN_TITLE.get(status, f"Analysis status · {status}"),
        clean_summary_paths(
            str(state.get("final_summary") or "No final summary was produced.")
        ),
    )

    portfolio: PortfolioReport | None = state.get("portfolio")
    search: SearchReport | None = state.get("search")
    analysis: AnalysisReport | None = state.get("analysis")
    search_enabled_run = bool(
        meta.get("search_enabled", state.get("search_enabled", True))
    )
    chips = [
        chip("Source", str(meta.get("source", "—"))),
        chip(
            "Language",
            str(meta.get("language", state.get("language", "—"))).upper(),
        ),
        chip("Mode", "Web search" if search_enabled_run else "Portfolio only"),
        chip(
            "Max steps",
            str(meta.get("max_steps", state.get("max_steps", DEFAULT_MAX_STEPS))),
        ),
    ]
    if report is not None:
        chips.append(
            chip("Report", "Validated" if report.validation_passed else "Rejected")
        )
        chips.append(chip("Export", str(report.export_status).capitalize()))
    st.html(chips_html(chips))

    status_label, _status_tone = workflow_status_display(status)
    max_steps = state.get("max_steps", meta.get("max_steps", DEFAULT_MAX_STEPS))
    kpi_grid(
        [
            KpiCard(
                label="Status",
                value=status_label,
                helper="Web search enabled" if search_enabled_run else "Portfolio-only run",
                icon_name="activity",
                compact=True,
            ),
            KpiCard(
                label="Valid rows",
                value=(
                    f"{portfolio.valid_rows} / {portfolio.total_rows}"
                    if portfolio is not None
                    else "—"
                ),
                helper=(
                    "Portfolio validation"
                    if portfolio is not None
                    else "Portfolio not loaded"
                ),
                icon_name="database",
                compact=True,
            ),
            KpiCard(
                label="Acquisition cost",
                value=(
                    format_money(portfolio.total_invested)
                    if portfolio is not None
                    else "—"
                ),
                helper=(
                    "Declared cost basis"
                    if portfolio is not None
                    else "Not available"
                ),
                icon_name="wallet",
                compact=True,
            ),
            KpiCard(
                label="Findings",
                value=str(len(analysis.findings)) if analysis is not None else "—",
                helper=(
                    "Consolidated analysis"
                    if analysis is not None
                    else "Analysis not produced"
                ),
                icon_name="file-search",
                compact=True,
            ),
            KpiCard(
                label="Web sources",
                value=(
                    str(len(search.sources)) if search is not None else "—"
                ),
                helper=(
                    "Tavily research"
                    if search is not None
                    else "No web research run"
                ),
                icon_name="layers",
                compact=True,
            ),
            KpiCard(
                label="Steps",
                value=f"{state.get('step_count', 0)} / {max_steps}",
                helper="Supervisor budget used",
                icon_name="activity",
                compact=True,
            ),
        ],
        columns=6,
    )

    tab_findings, tab_web, tab_trace, tab_quality = st.tabs(
        ["Analysis findings", "Web research", "Supervision & trace", "Data quality"]
    )
    with tab_findings:
        _render_findings_tab(analysis)
    with tab_web:
        _render_web_tab(search)
    with tab_trace:
        _render_trace_tab(state)
    with tab_quality:
        _render_quality_tab(state)


def render_analysis(settings: Settings, *, run_workflow: RunWorkflow) -> None:
    prefs = get_prefs()
    active = active_portfolio()
    gemini_ok = settings.has_gemini_api_key
    input_ready = active.has_input
    can_run = gemini_ok and input_ready

    clicked = page_header(
        "Analysis",
        "Multi-agent analysis",
        "Run the LangGraph workflow — Team Supervisor, Read Portfolio Agent, Search "
        "Agent and Document Writer Agent — then review real agent statuses, findings "
        "and the full trace.",
        meta=[
            ("Source", active.display_name or "No portfolio selected"),
            ("Language", str(prefs.get("language", "fr")).upper()),
            ("Web search", _search_meta_text(prefs, settings)),
        ],
        actions=[
            HeaderAction(
                "analysis_run",
                "Run Analysis",
                primary=True,
                disabled=not can_run,
                help=(
                    None
                    if can_run
                    else "Requires a Gemini API key and a portfolio input."
                ),
            ),
            HeaderAction("analysis_settings", "Settings"),
        ],
    )
    if clicked.get("analysis_settings"):
        navigate("Settings")

    # Prérequis et avertissements, toujours fondés sur la configuration réelle.
    if not gemini_ok:
        callout(
            "danger",
            "Gemini API key missing",
            "Set GEMINI_API_KEY in the local .env file (free key: "
            "https://aistudio.google.com/apikey), then reload the configuration in "
            "Settings. Analysis is disabled until the key is available.",
        )
    if not input_ready:
        if active.load_error:
            callout("danger", "Portfolio input unavailable", active.load_error)
        else:
            callout(
                "warning",
                "No portfolio input",
                "Select the built-in sample or upload a JSON portfolio in the "
                "Portfolio page before running the analysis.",
            )
    if prefs.get("search_enabled", True) and not settings.has_tavily_api_key:
        callout(
            "warning",
            "Tavily API key missing",
            "Web research is enabled but TAVILY_API_KEY is not set. The Search Agent "
            "will fail gracefully and the report will be marked partial. Add the key "
            "to .env or disable web research in Settings.",
        )
    quick_links: list[tuple[str, str]] = []
    if not gemini_ok:
        quick_links.append(("analysis_open_settings", "Open Settings"))
    if not input_ready:
        quick_links.append(("analysis_open_portfolio", "Open Portfolio"))
    if quick_links:
        with st.container(horizontal=True, gap="small"):
            for key, label in quick_links:
                if st.button(label, key=key, width="content"):
                    navigate("Settings" if key == "analysis_open_settings" else "Portfolio")

    # Exécution réelle (streaming du graphe) déclenchée par le bouton principal
    # ou par un bouton « Run Analysis » depuis Overview / Portfolio / Reports.
    pending_run = bool(st.session_state.pop(PENDING_RUN_ANALYSIS_KEY, False))
    attempt_error: AttemptError | None = None
    if (clicked.get("analysis_run") or pending_run) and can_run:
        attempt_error = run_workflow(settings, active, dict(prefs))
    if attempt_error is not None:
        callout("danger", attempt_error.title, attempt_error.message)

    state: dict[str, Any] | None = st.session_state.get("workflow_result")
    meta: dict[str, Any] = st.session_state.get("workflow_result_meta") or {}
    search_enabled_effective = (
        bool(meta.get("search_enabled", prefs.get("search_enabled", True)))
        if state is not None
        else bool(prefs.get("search_enabled", True))
    )

    agents = derive_agent_states(
        state,
        search_enabled=search_enabled_effective,
        tavily_configured=settings.has_tavily_api_key,
        live=False,
    )
    supervisor_flow, worker_flows = derive_flow_states(
        state,
        search_enabled=search_enabled_effective,
        tavily_configured=settings.has_tavily_api_key,
        live=False,
    )

    section_header(
        "Workflow",
        (
            "Statuses reflect the actual events and artifacts of the last execution; "
            "nothing is simulated."
            if state is not None
            else "Statuses before the first run reflect pending, disabled or unconfigured "
            "capabilities; nothing is simulated."
        ),
        aside=(
            f"LangGraph · {supervisor_flow.status_label}"
            if state is not None
            else "LangGraph · not started"
        ),
    )
    flow_diagram(
        supervisor_flow,
        worker_flows,
        footer_note=flow_footer_note(state),
    )

    section_header(
        "Agents",
        "Role, real status, result and recorded metadata for each of the four agents.",
    )
    agent_timeline(agents)

    if state is None:
        section_header(
            "Results",
            "Findings, web research, trace and data quality from the last execution.",
        )
        empty_state(
            "activity",
            "No analysis results yet",
            "Run the analysis to generate consolidated findings, web research, a "
            "Supervisor trace and a downloadable report. Report language, web "
            "research and advanced options are configured in Settings.",
        )
        _render_run_history()
        return

    _render_results(state, meta)
    _render_run_history()
