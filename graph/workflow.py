"""Workflow LangGraph : câblage du Supervisor, des agents et du graphe d'états."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from langgraph.graph import END, START, StateGraph

from agents.doc_writer_agent import DocWriterAgent
from agents.read_portfolio_agent import ReadPortfolioAgent
from agents.search_agent import SearchAgent
from agents.supervisor import TeamSupervisor
from config import ConfigurationError, Settings, get_settings
from graph.nodes import GraphDependencies, PortfolioNodes
from graph.state import (
    DEFAULT_MAX_STEPS,
    DEFAULT_USER_REQUEST,
    PortfolioGraphState,
    ReportLanguage,
    make_initial_state,
)
from models.schemas import NextAction
from services.llm_service import build_chat_model
from tools.tavily_tool import build_tavily_tool

_ROUTABLE_ACTIONS: tuple[str, ...] = tuple(action.value for action in NextAction)
_WORKER_NODES: tuple[str, ...] = (
    "read_portfolio",
    "search_agent",
    "compute_analysis",
    "write_report",
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class _UnavailableTavilyTool:
    """Outil de secours lorsque la clé Tavily est absente.

    Il ne fait aucun appel réseau : chaque invocation lève une erreur de
    configuration, que le Search Agent convertit en échec non renouvelable.
    Le Supervisor poursuit alors en mode dégradé, sans contexte de marché.
    """

    def __init__(self, message: str) -> None:
        self.message = message

    def invoke(self, payload: dict[str, Any]) -> Any:  # noqa: ARG002
        raise ConfigurationError(self.message)


def route_from_supervisor(state: PortfolioGraphState) -> str:
    """Lit l'action décidée par le Supervisor et la retourne comme arête.

    Le Supervisor est le seul à choisir l'action suivante ; cette fonction ne
    fait qu'aiguiller le graphe vers le nœud correspondant, avec repli sur
    ``finalize`` si l'état est incohérent.
    """
    action = state.get("current_action")
    if action in _ROUTABLE_ACTIONS:
        return action
    return NextAction.FINALIZE.value


def build_portfolio_graph(nodes: PortfolioNodes) -> Any:
    """Construit et compile le ``StateGraph`` du workflow multi-agents.

    Topologie :

    ``START -> supervisor -> {read_portfolio | search_agent | compute_analysis
    | write_report | finalize}`` ; chaque worker retourne à ``supervisor`` ;
    ``finalize -> END``.
    """
    builder = StateGraph(PortfolioGraphState)
    builder.add_node("supervisor", nodes.supervisor)
    builder.add_node("read_portfolio", nodes.read_portfolio)
    builder.add_node("search_agent", nodes.search_agent)
    builder.add_node("compute_analysis", nodes.compute_analysis)
    builder.add_node("write_report", nodes.write_report)
    builder.add_node("finalize", nodes.finalize)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {action: action for action in _ROUTABLE_ACTIONS},
    )
    for worker in _WORKER_NODES:
        builder.add_edge(worker, "supervisor")
    builder.add_edge("finalize", END)
    return builder.compile()


class PortfolioWorkflow:
    """Façade d'exécution du graphe compilé (invocation et streaming)."""

    def __init__(
        self,
        nodes: PortfolioNodes,
        *,
        default_search_enabled: bool = True,
        default_language: ReportLanguage = "fr",
        default_max_steps: int = DEFAULT_MAX_STEPS,
    ) -> None:
        if default_language not in ("fr", "en"):
            raise ValueError("default_language doit être 'fr' ou 'en'.")
        if default_max_steps < 1:
            raise ValueError("default_max_steps doit être supérieur ou égal à 1.")
        self.nodes = nodes
        self.default_search_enabled = bool(default_search_enabled)
        self.default_language: ReportLanguage = default_language
        self.default_max_steps = int(default_max_steps)
        self.graph = build_portfolio_graph(nodes)

    @classmethod
    def from_agents(
        cls,
        *,
        doc_writer_agent: DocWriterAgent,
        supervisor: TeamSupervisor,
        search_agent: SearchAgent | None = None,
        read_portfolio_agent: ReadPortfolioAgent | None = None,
        clock: Callable[[], datetime] | None = None,
        default_search_enabled: bool = True,
        default_language: ReportLanguage = "fr",
        default_max_steps: int = DEFAULT_MAX_STEPS,
    ) -> PortfolioWorkflow:
        """Assemble un workflow à partir d'agents déjà construits (tests, DI)."""
        resolved_clock = clock or _utc_now
        dependency = GraphDependencies(
            read_portfolio_agent=read_portfolio_agent
            or ReadPortfolioAgent(clock=resolved_clock),
            supervisor=supervisor,
            doc_writer_agent=doc_writer_agent,
            search_agent=search_agent,
            clock=resolved_clock,
        )
        return cls(
            PortfolioNodes(dependency),
            default_search_enabled=default_search_enabled,
            default_language=default_language,
            default_max_steps=default_max_steps,
        )

    # ------------------------------------------------------------------
    # Préparation et exécution
    # ------------------------------------------------------------------

    def _prepare(
        self,
        portfolio_path: str | Path,
        *,
        search_enabled: bool | None,
        language: ReportLanguage | None,
        user_request: str,
        max_steps: int | None,
        output_dir: str | Path | None,
        portfolio_label: str | None = None,
        execution_id: str | None = None,
    ) -> tuple[PortfolioGraphState, dict[str, Any]]:
        effective_search = (
            self.default_search_enabled
            if search_enabled is None
            else bool(search_enabled)
        )
        if effective_search and self.nodes.deps.search_agent is None:
            raise ValueError(
                "Recherche web demandée mais aucun Search Agent n'est configuré "
                "dans ce workflow (mode sans recherche uniquement)."
            )
        effective_language: ReportLanguage = (
            self.default_language if language is None else language
        )
        effective_max_steps = (
            self.default_max_steps if max_steps is None else int(max_steps)
        )
        initial_state = make_initial_state(
            portfolio_path,
            search_enabled=effective_search,
            language=effective_language,
            user_request=user_request,
            max_steps=effective_max_steps,
            output_dir=output_dir,
            portfolio_label=portfolio_label,
            execution_id=execution_id,
        )
        config: dict[str, Any] = {
            "recursion_limit": max(25, 2 * effective_max_steps + 5)
        }
        return initial_state, config

    def run(
        self,
        portfolio_path: str | Path,
        *,
        search_enabled: bool | None = None,
        language: ReportLanguage | None = None,
        user_request: str = DEFAULT_USER_REQUEST,
        max_steps: int | None = None,
        output_dir: str | Path | None = None,
        portfolio_label: str | None = None,
        execution_id: str | None = None,
    ) -> PortfolioGraphState:
        """Exécute le workflow jusqu'à la finalisation et retourne l'état final."""
        initial_state, config = self._prepare(
            portfolio_path,
            search_enabled=search_enabled,
            language=language,
            user_request=user_request,
            max_steps=max_steps,
            output_dir=output_dir,
            portfolio_label=portfolio_label,
            execution_id=execution_id,
        )
        result = self.graph.invoke(initial_state, config=config)
        return cast(PortfolioGraphState, result)

    def stream(
        self,
        portfolio_path: str | Path,
        *,
        search_enabled: bool | None = None,
        language: ReportLanguage | None = None,
        user_request: str = DEFAULT_USER_REQUEST,
        max_steps: int | None = None,
        output_dir: str | Path | None = None,
        portfolio_label: str | None = None,
        execution_id: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Itère sur les mises à jour du graphe (une entrée par nœud exécuté)."""
        initial_state, config = self._prepare(
            portfolio_path,
            search_enabled=search_enabled,
            language=language,
            user_request=user_request,
            max_steps=max_steps,
            output_dir=output_dir,
            portfolio_label=portfolio_label,
            execution_id=execution_id,
        )
        yield from self.graph.stream(
            initial_state, config=config, stream_mode="updates"
        )


def create_default_workflow(
    settings: Settings | None = None,
    *,
    search_enabled: bool = True,
    llm: Any | None = None,
    tavily_tool: Any | None = None,
    clock: Callable[[], datetime] | None = None,
    language: ReportLanguage | None = None,
    output_dir: str | Path | None = None,
    max_steps: int | None = None,
    max_search_retries: int = 1,
    max_writer_retries: int = 1,
    always_ask_llm: bool = False,
) -> PortfolioWorkflow:
    """Construit le workflow de production (Gemini + Tavily, sans Ollama).

    - Gemini est obligatoire (Supervisor, synthèse, rédaction).
    - En mode ``search_enabled=True``, l'absence de clé Tavily n'empêche pas la
      construction : le Search Agent échoue proprement (statut ``failed`` non
      renouvelable) et le Supervisor poursuit en mode dégradé, ce que le rapport
      signale explicitement.
    - En mode ``search_enabled=False``, Tavily n'est pas requis et le Search
      Agent n'est pas exécuté.
    """
    settings = settings or get_settings()
    resolved_clock = clock or _utc_now
    model = llm if llm is not None else build_chat_model(settings)

    resolved_language: ReportLanguage = (
        language if language is not None else settings.report_language
    )
    if resolved_language not in ("fr", "en"):
        raise ValueError("language doit être 'fr' ou 'en'.")

    resolved_max_steps = (
        settings.max_supervisor_steps if max_steps is None else int(max_steps)
    )
    if resolved_max_steps < 1:
        raise ValueError("max_steps doit être supérieur ou égal à 1.")

    target_output_dir = (
        Path(output_dir) if output_dir is not None else settings.report_output_path
    )

    search_agent: SearchAgent | None = None
    if search_enabled:
        tool = tavily_tool
        if tool is None:
            try:
                tool = build_tavily_tool(settings)
            except ConfigurationError as exc:
                tool = _UnavailableTavilyTool(str(exc))
        search_agent = SearchAgent(
            tavily_tool=tool,
            llm=model,
            max_queries=settings.search_max_queries,
            clock=resolved_clock,
        )

    supervisor = TeamSupervisor(
        llm=model,
        max_search_retries=max_search_retries,
        max_writer_retries=max_writer_retries,
        always_ask_llm=always_ask_llm,
    )
    doc_writer_agent = DocWriterAgent(
        llm=model,
        output_dir=target_output_dir,
        language=resolved_language,
        clock=resolved_clock,
    )
    read_portfolio_agent = ReadPortfolioAgent(clock=resolved_clock)

    return PortfolioWorkflow.from_agents(
        read_portfolio_agent=read_portfolio_agent,
        search_agent=search_agent,
        doc_writer_agent=doc_writer_agent,
        supervisor=supervisor,
        clock=resolved_clock,
        default_search_enabled=bool(search_enabled),
        default_language=resolved_language,
        default_max_steps=resolved_max_steps,
    )
