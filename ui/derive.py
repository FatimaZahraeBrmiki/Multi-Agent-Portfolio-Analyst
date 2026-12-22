"""Dérivation des statuts réels des agents et du graphe pour l'interface.

Aucun statut n'est simulé : chaque état provient des artefacts et des
événements de trace réellement présents dans l'état LangGraph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .components import format_money, format_pct


@dataclass(frozen=True)
class AgentViewState:
    key: str
    name: str
    role: str
    icon: str
    tone: str  # ok | warn | danger | run | muted | idle
    status_label: str
    result: str
    detail: str = ""
    chips: tuple[tuple[str, str | None], ...] = ()


@dataclass(frozen=True)
class FlowViewState:
    key: str
    label: str
    role: str
    icon: str
    tone: str
    status_label: str


def _truncate(text: str, limit: int = 170) -> str:
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


def _first_issue_message(issues: list[Any] | None) -> str:
    if not issues:
        return ""
    return _truncate(getattr(issues[0], "message", str(issues[0])))


def workflow_status_display(status: str) -> tuple[str, str]:
    """Retourne (libellé, ton de pill) pour le statut global du workflow."""
    mapping = {
        "completed": ("Completed", "ok"),
        "partial": ("Partial", "warn"),
        "failed": ("Failed", "danger"),
        "pending": ("Pending", "neutral"),
    }
    return mapping.get(status, (status.replace("_", " ").title(), "neutral"))


def live_running_node(state: dict[str, Any] | None) -> str | None:
    """Nœud en cours d'exécution pendant le streaming (déduit de la trace réelle)."""
    if not state:
        return "supervisor"
    trace = state.get("trace") or []
    if not trace:
        return "supervisor"
    latest = trace[-1]
    node = getattr(latest, "node", None)
    action = getattr(latest, "action", None)
    if node == "finalize":
        return None
    if node == "supervisor":
        if action in {
            "read_portfolio",
            "search_agent",
            "compute_analysis",
            "write_report",
        }:
            return action
        if action == "finalize":
            return "finalize"
        return None
    if node in {
        "read_portfolio",
        "search_agent",
        "compute_analysis",
        "write_report",
    }:
        return "supervisor"
    return None


def _supervisor_state(state: dict[str, Any] | None, running: str | None, live: bool) -> AgentViewState:
    name = "Team Supervisor"
    role = "Orchestration and conditional routing across the agent graph."
    if state is None:
        return AgentViewState(
            key="supervisor",
            name=name,
            role=role,
            icon="network",
            tone="idle",
            status_label="Not started",
            result="Awaiting execution.",
        )
    history = list(state.get("supervisor_history") or [])
    steps = int(state.get("step_count", 0) or 0)
    max_steps = int(state.get("max_steps", 0) or 0)
    search_attempts = int(state.get("search_attempts", 0) or 0)
    writer_attempts = int(state.get("writer_attempts", 0) or 0)
    chips: list[tuple[str, str | None]] = []
    if steps:
        chips.append(("Steps", f"{steps}/{max_steps}" if max_steps else str(steps)))
    if search_attempts:
        chips.append(("Search attempts", str(search_attempts)))
    if writer_attempts:
        chips.append(("Writer attempts", str(writer_attempts)))
    if live and running == "supervisor":
        last_action = history[-1].get("action") if history else None
        result = "Evaluating the shared state to select the next action."
        if last_action:
            result = f"Evaluating the next step after “{last_action}”."
        return AgentViewState(
            key="supervisor",
            name=name,
            role=role,
            icon="network",
            tone="run",
            status_label="Running",
            result=result,
            chips=tuple(chips),
        )
    if history:
        last = history[-1]
        last_action = str(last.get("action", "—"))
        last_reason = _truncate(str(last.get("reason", "")), 220)
        return AgentViewState(
            key="supervisor",
            name=name,
            role=role,
            icon="network",
            tone="ok",
            status_label="Completed",
            result=f"{len(history)} routing decision(s) · final action: {last_action}.",
            detail=last_reason,
            chips=tuple(chips),
        )
    return AgentViewState(
        key="supervisor",
        name=name,
        role=role,
        icon="network",
        tone="muted",
        status_label="Not run",
        result="No Supervisor decision was recorded during this execution.",
    )


def _portfolio_state(state: dict[str, Any] | None, running: str | None, live: bool) -> AgentViewState:
    name = "Read Portfolio Agent"
    role = "Loads the JSON file, validates every row and computes deterministic cost-basis metrics."
    if state is None:
        return AgentViewState(
            key="portfolio",
            name=name,
            role=role,
            icon="database",
            tone="idle",
            status_label="Not started",
            result="Awaiting execution.",
        )
    if live and running == "read_portfolio":
        return AgentViewState(
            key="portfolio",
            name=name,
            role=role,
            icon="database",
            tone="run",
            status_label="Running",
            result="Reading the JSON file and validating each row.",
        )
    portfolio = state.get("portfolio")
    if portfolio is None:
        return AgentViewState(
            key="portfolio",
            name=name,
            role=role,
            icon="database",
            tone="muted",
            status_label="Not run",
            result="The portfolio was not loaded during this execution.",
        )
    if portfolio.status == "failed":
        message = _first_issue_message(portfolio.issues) or "The portfolio file could not be read."
        return AgentViewState(
            key="portfolio",
            name=name,
            role=role,
            icon="database",
            tone="danger",
            status_label="Failed",
            result=message,
        )
    tone = "ok" if portfolio.status == "complete" else "warn"
    status_label = "Completed" if portfolio.status == "complete" else "Partial"
    result = (
        f"{portfolio.valid_rows} of {portfolio.total_rows} row(s) valid · "
        f"{portfolio.position_count} asset(s) · {portfolio.sector_count} sector(s)."
    )
    detail = (
        f"Declared acquisition cost: {format_money(portfolio.total_invested)} "
        f"(currency not specified)."
    )
    if portfolio.invalid_rows:
        detail += f" {portfolio.invalid_rows} excluded row(s)."
    chips: list[tuple[str, str | None]] = [
        ("Warnings", str(portfolio.warning_count)),
        ("Errors", str(portfolio.error_count)),
    ]
    if portfolio.source_path:
        chips.append(("Source", str(portfolio.source_path)))
    return AgentViewState(
        key="portfolio",
        name=name,
        role=role,
        icon="database",
        tone=tone,
        status_label=status_label,
        result=result,
        detail=detail,
        chips=tuple(chips),
    )


def _search_state(
    state: dict[str, Any] | None,
    *,
    running: str | None,
    live: bool,
    search_enabled: bool,
    tavily_configured: bool,
) -> AgentViewState:
    name = "Search Agent"
    role = "Plans Tavily queries, collects dated sources and synthesises cited market claims."
    effective_enabled = (
        bool(state.get("search_enabled", search_enabled)) if state is not None else bool(search_enabled)
    )
    if not effective_enabled:
        return AgentViewState(
            key="search",
            name=name,
            role=role,
            icon="search",
            tone="muted",
            status_label="Disabled",
            result="Web search is disabled for this run. No external sources were collected.",
            chips=(("Mode", "Portfolio only"),),
        )
    if state is None:
        if not tavily_configured:
            return AgentViewState(
                key="search",
                name=name,
                role=role,
                icon="search",
                tone="warn",
                status_label="Not configured",
                result=(
                    "Tavily API key is missing. Search will fail gracefully and the "
                    "report will be marked partial."
                ),
            )
        return AgentViewState(
            key="search",
            name=name,
            role=role,
            icon="search",
            tone="idle",
            status_label="Not started",
            result="Awaiting execution. Tavily will collect dated sources for the planned queries.",
        )
    if live and running == "search_agent":
        return AgentViewState(
            key="search",
            name=name,
            role=role,
            icon="search",
            tone="run",
            status_label="Running",
            result="Planning queries, collecting dated sources and drafting cited claims.",
        )
    search = state.get("search")
    if search is None:
        return AgentViewState(
            key="search",
            name=name,
            role=role,
            icon="search",
            tone="muted",
            status_label="Not run",
            result="The Search Agent did not run during this execution.",
        )
    status_map = {
        "complete": ("Completed", "ok"),
        "partial": ("Partial", "warn"),
        "empty": ("No results", "muted"),
        "failed": ("Failed", "danger"),
        "skipped": ("Not run", "muted"),
    }
    status_label, tone = status_map.get(search.status, (search.status.title(), "neutral"))
    total_queries = len(search.queries_planned)
    chips: list[tuple[str, str | None]] = [
        ("Queries", f"{search.queries_executed}/{total_queries}" if total_queries else str(search.queries_executed)),
        ("Sources", str(len(search.sources))),
        ("Cited claims", str(len(search.claims))),
    ]
    if search.unsearched_symbols:
        chips.append(("Uncovered", ", ".join(search.unsearched_symbols)))
    if search.status == "failed":
        if search.queries_failed:
            first = search.queries_failed[0]
            result = _truncate(f"{len(search.queries_failed)} query failure(s) · {first.error}", 200)
        elif search.issues:
            result = _first_issue_message(search.issues)
        else:
            result = "Search failed without further detail."
        detail = (
            "Marked as transient by the Search Agent."
            if search.retryable_failure
            else "Marked as non-retryable; the workflow continued in degraded mode."
        )
        return AgentViewState(
            key="search",
            name=name,
            role=role,
            icon="search",
            tone="danger",
            status_label=status_label,
            result=result,
            detail=detail,
            chips=tuple(chips),
        )
    if search.status in ("complete", "partial"):
        result = (
            f"{len(search.sources)} source(s) and {len(search.claims)} cited claim(s) "
            f"collected across {search.queries_executed} executed quer"
            f"{'y' if search.queries_executed == 1 else 'ies'}."
        )
        detail = ""
        if search.unsearched_symbols:
            detail = "Not covered by the search plan: " + ", ".join(search.unsearched_symbols) + "."
        return AgentViewState(
            key="search",
            name=name,
            role=role,
            icon="search",
            tone=tone,
            status_label=status_label,
            result=result,
            detail=detail,
            chips=tuple(chips),
        )
    if search.status == "empty":
        result = "No relevant sources were returned for the planned queries."
    else:
        result = "Search was skipped for this execution."
    return AgentViewState(
        key="search",
        name=name,
        role=role,
        icon="search",
        tone=tone,
        status_label=status_label,
        result=result,
        chips=tuple(chips),
    )


def _writer_state(state: dict[str, Any] | None, running: str | None, live: bool) -> AgentViewState:
    name = "Document Writer Agent"
    role = "Drafts the structured report, validates citations and language, then exports Markdown and PDF."
    if state is None:
        return AgentViewState(
            key="writer",
            name=name,
            role=role,
            icon="file-text",
            tone="idle",
            status_label="Not started",
            result="Awaiting execution.",
        )
    if live and running == "write_report":
        return AgentViewState(
            key="writer",
            name=name,
            role=role,
            icon="file-text",
            tone="run",
            status_label="Running",
            result="Drafting the structured report, validating it and exporting Markdown/PDF.",
        )
    report = state.get("report")
    if report is None:
        return AgentViewState(
            key="writer",
            name=name,
            role=role,
            icon="file-text",
            tone="muted",
            status_label="Not run",
            result="The Document Writer Agent did not run during this execution.",
        )
    attempts = int(state.get("writer_attempts", 0) or 0)
    chips: list[tuple[str, str | None]] = [
        ("Language", str(report.language).upper()),
        ("Attempts", str(attempts) if attempts else "—"),
    ]
    if report.validation_passed:
        chips.append(("Cited sources", str(len(report.cited_source_ids))))
        export_status = report.export_status
        if export_status == "complete":
            return AgentViewState(
                key="writer",
                name=name,
                role=role,
                icon="file-text",
                tone="ok",
                status_label="Completed",
                result=(
                    f"Report validated on attempt {attempts or 1} · Markdown and PDF exported."
                ),
                chips=tuple(chips),
            )
        if export_status == "partial":
            detail = _truncate(report.export_errors[0], 180) if report.export_errors else (
                "One or more export formats are unavailable."
            )
            return AgentViewState(
                key="writer",
                name=name,
                role=role,
                icon="file-text",
                tone="warn",
                status_label="Partial",
                result=f"Report validated on attempt {attempts or 1} · export partially completed.",
                detail=detail,
                chips=tuple(chips),
            )
        if export_status == "failed":
            detail = _truncate(report.export_errors[0], 180) if report.export_errors else (
                "The export step failed."
            )
            return AgentViewState(
                key="writer",
                name=name,
                role=role,
                icon="file-text",
                tone="danger",
                status_label="Failed",
                result=f"Report validated on attempt {attempts or 1} but export failed.",
                detail=detail,
                chips=tuple(chips),
            )
        return AgentViewState(
            key="writer",
            name=name,
            role=role,
            icon="file-text",
            tone="warn",
            status_label="Partial",
            result=f"Report validated on attempt {attempts or 1} · export skipped.",
            chips=tuple(chips),
        )
    errors = list(report.generation_errors) + list(report.validation_errors)
    detail = _truncate(errors[0], 200) if errors else "No validation detail was provided."
    if len(errors) > 1:
        detail += f" (+{len(errors) - 1} more error(s))"
    chips.append(("Errors", str(len(errors))))
    return AgentViewState(
        key="writer",
        name=name,
        role=role,
        icon="file-text",
        tone="danger",
        status_label="Failed",
        result=f"Report rejected at validation on attempt {attempts or 1}.",
        detail=detail,
        chips=tuple(chips),
    )


def derive_agent_states(
    state: dict[str, Any] | None,
    *,
    search_enabled: bool = True,
    tavily_configured: bool = True,
    live: bool = False,
) -> list[AgentViewState]:
    """Construit les quatre états d'agents à partir de l'état réel du workflow."""
    running = live_running_node(state) if live else None
    return [
        _supervisor_state(state, running, live),
        _portfolio_state(state, running, live),
        _search_state(
            state,
            running=running,
            live=live,
            search_enabled=search_enabled,
            tavily_configured=tavily_configured,
        ),
        _writer_state(state, running, live),
    ]


def derive_flow_states(
    state: dict[str, Any] | None,
    *,
    search_enabled: bool = True,
    tavily_configured: bool = True,
    live: bool = False,
) -> tuple[FlowViewState, list[FlowViewState]]:
    """Retourne l'état du Supervisor et des quatre nœuds travailleurs du graphe."""
    agents = derive_agent_states(
        state,
        search_enabled=search_enabled,
        tavily_configured=tavily_configured,
        live=live,
    )
    supervisor, portfolio, search, writer = agents
    running = live_running_node(state) if live else None

    def flow(key: str, label: str, role: str, icon: str, tone: str, status: str) -> FlowViewState:
        return FlowViewState(
            key=key, label=label, role=role, icon=icon, tone=tone, status_label=status
        )

    analysis_node: FlowViewState
    analysis = state.get("analysis") if state is not None else None
    if state is None:
        analysis_node = flow(
            "compute_analysis",
            "Analysis Service",
            "Deterministic consolidation",
            "chart-column",
            "idle",
            "Not started",
        )
    elif live and running == "compute_analysis":
        analysis_node = flow(
            "compute_analysis",
            "Analysis Service",
            "Deterministic consolidation",
            "chart-column",
            "run",
            "Running",
        )
    elif analysis is not None:
        if analysis.status == "complete":
            analysis_node = flow(
                "compute_analysis",
                "Analysis Service",
                "Deterministic consolidation",
                "chart-column",
                "ok",
                "Completed",
            )
        else:
            analysis_node = flow(
                "compute_analysis",
                "Analysis Service",
                "Deterministic consolidation",
                "chart-column",
                "danger",
                "Failed",
            )
    else:
        analysis_node = flow(
            "compute_analysis",
            "Analysis Service",
            "Deterministic consolidation",
            "chart-column",
            "muted",
            "Not run",
        )

    flow_supervisor = flow(
        "supervisor",
        "Team Supervisor",
        "Orchestration · conditional edges",
        "network",
        supervisor.tone,
        supervisor.status_label,
    )
    workers = [
        flow(
            "read_portfolio",
            "Read Portfolio Agent",
            "Load & validate JSON",
            "database",
            portfolio.tone,
            portfolio.status_label,
        ),
        flow(
            "search_agent",
            "Search Agent",
            "Tavily research · citations",
            "search",
            search.tone,
            search.status_label,
        ),
        analysis_node,
        flow(
            "write_report",
            "Document Writer Agent",
            "Report · validation · export",
            "file-text",
            writer.tone,
            writer.status_label,
        ),
    ]
    return flow_supervisor, workers


def flow_footer_note(state: dict[str, Any] | None) -> str:
    """Texte factuel sur le retour au Supervisor et la finalisation."""
    if state and state.get("status") in ("completed", "partial", "failed"):
        return "Every worker returned to the Supervisor · finalize reached → END"
    return "Every worker returns to the Supervisor · finalize → END"


_REPORT_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\[^;\n]*?\\|(?<![:\w/])/[^;\s]*?/)"
    r"(?=report_[A-Za-z0-9_\-]+\.(?:md|pdf))"
)


def clean_summary_paths(text: str) -> str:
    """Retire les dossiers absolus devant les rapports exportés du résumé.

    Le résumé final du moteur cite les chemins complets des fichiers Markdown
    et PDF ; l'interface n'affiche que le nom du fichier, jamais l'arborescence
    locale (les erreurs d'export, elles, restent inchangées).
    """
    return _REPORT_PATH_RE.sub("", text)


def analysis_summary_line(analysis: Any) -> str:
    """Résumé court d'un artefact d'analyse (pour les chips)."""
    parts: list[str] = [f"{len(analysis.findings)} finding(s)"]
    if analysis.top_sector is not None:
        parts.append(f"top sector {analysis.top_sector.sector} ({format_pct(analysis.top_sector.weight)})")
    return " · ".join(parts)
