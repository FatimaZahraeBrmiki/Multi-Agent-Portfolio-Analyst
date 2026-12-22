"""Tests du workflow LangGraph (Phase 4) : topologie, routage et scénarios complets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import agents.doc_writer_agent as doc_writer_module
from agents.doc_writer_agent import DocWriterAgent
from agents.supervisor import TeamSupervisor
from config import ConfigurationError, Settings
from graph import (
    DEFAULT_MAX_STEPS,
    DEFAULT_USER_REQUEST,
    PortfolioWorkflow,
    create_default_workflow,
    make_initial_state,
    route_from_supervisor,
)
from models.schemas import (
    NextAction,
    ReportDraft,
    SearchSynthesis,
    SupervisorDecision,
)
from services.report_service import ExportResult
from tests.helpers import (
    FIXED_NOW,
    FakeLLM,
    FakeTavilyTool,
    make_english_report_draft,
    make_report_draft,
    make_search_synthesis,
    messages_text,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SMALL_ROWS: list[dict[str, Any]] = [
    {
        "symbol": "AAPL",
        "sector": "Technology",
        "quantity": 10,
        "purchase_price": 150.0,
        "total_invested": 1500.0,
        "purchase_date": "2024-01-15",
    },
    {
        "symbol": "JPM",
        "sector": "Financials",
        "quantity": 20,
        "purchase_price": 100.0,
        "total_invested": 2000.0,
        "purchase_date": "2023-06-01",
    },
]

# Plan de recherche du petit portefeuille (max_queries par défaut = 8) :
# marché, JPM, AAPL, secteur Financials, secteur Technology -> 5 requêtes.
SMALL_PLAN_SIZE = 5

EXPECTED_FULL_NODES = [
    "supervisor",
    "read_portfolio",
    "supervisor",
    "search_agent",
    "supervisor",
    "compute_analysis",
    "supervisor",
    "write_report",
    "supervisor",
    "finalize",
]
EXPECTED_NO_SEARCH_NODES = [
    "supervisor",
    "read_portfolio",
    "supervisor",
    "compute_analysis",
    "supervisor",
    "write_report",
    "supervisor",
    "finalize",
]


def write_portfolio(
    tmp_path: Path,
    rows: list[Any] | None = None,
    *,
    name: str = "portfolio.json",
) -> Path:
    path = tmp_path / name
    path.write_text(
        json.dumps(SMALL_ROWS if rows is None else rows), encoding="utf-8"
    )
    return path


def offline_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "gemini_api_key": None,
        "google_api_key": None,
        "tavily_api_key": None,
        "report_output_dir": tmp_path / "reports",
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


def unique_results_handler(payload: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "results": [
            {
                "title": f"Article {index} — {payload['query'][:40]}",
                "url": f"https://news{index}.example.com/article",
                "content": f"Extrait de marché numéro {index}, daté et sourcé.",
                "published_date": "2026-12-10",
                "score": 0.8,
            }
        ]
    }


def failing_tool(payload: dict[str, Any], index: int) -> dict[str, Any]:  # noqa: ARG001
    raise TimeoutError("request timed out")


def empty_results_tool(payload: dict[str, Any], index: int) -> dict[str, Any]:  # noqa: ARG001
    return {"results": []}


def decision(
    action: NextAction,
    reason: str = "Décision de test.",
    instructions: str = "",
) -> SupervisorDecision:
    return SupervisorDecision(
        next_action=action, reason=reason, instructions=instructions
    )


def draft_without_external() -> ReportDraft:
    return make_report_draft(cited="", evidence_refs=["F1"])


def build_workflow(
    tmp_path: Path,
    *,
    llm: Any,
    tavily_tool: Any | None = None,
    settings: Settings | None = None,
    **overrides: Any,
) -> PortfolioWorkflow:
    params: dict[str, Any] = {
        "search_enabled": True,
        "llm": llm,
        "clock": lambda: FIXED_NOW,
        "output_dir": tmp_path / "reports",
    }
    if tavily_tool is not None:
        params["tavily_tool"] = tavily_tool
    params.update(overrides)
    return create_default_workflow(
        settings or offline_settings(tmp_path), **params
    )


def standard_search_llm(
    *,
    supervisor_decisions: list[Any] | None = None,
    drafts: list[Any] | None = None,
) -> FakeLLM:
    """LLM factice pour un scénario avec recherche (synthèse S1/S5 + rapport)."""
    by_schema: dict[type, list[Any]] = {
        SearchSynthesis: [make_search_synthesis(source_ids=["S1", "S5"])],
        ReportDraft: drafts
        if drafts is not None
        else [make_report_draft(cited="[S1]", evidence_refs=["F1", "S1"])],
    }
    if supervisor_decisions is not None:
        by_schema[SupervisorDecision] = list(supervisor_decisions)
    return FakeLLM(by_schema=by_schema)


# ---------------------------------------------------------------------------
# État initial et routage
# ---------------------------------------------------------------------------


def test_make_initial_state_defaults_and_validation() -> None:
    state = make_initial_state(Path("data/sample_portfolio.json"))

    assert state["user_request"] == DEFAULT_USER_REQUEST
    assert state["portfolio_path"] == str(Path("data/sample_portfolio.json"))
    assert state["portfolio_label"] is None
    assert state["search_enabled"] is True
    assert state["language"] == "fr"
    assert state["max_steps"] == DEFAULT_MAX_STEPS
    assert state["output_dir"] is None
    assert state["portfolio"] is None
    assert state["search"] is None
    assert state["analysis"] is None
    assert state["report"] is None
    assert state["current_action"] is None
    assert state["supervisor_decision"] is None
    assert state["instructions"] == ""
    assert state["supervisor_history"] == []
    assert state["search_attempts"] == 0
    assert state["writer_attempts"] == 0
    assert state["search_retryable"] is False
    assert state["search_error"] is None
    assert state["analysis_error"] is None
    assert state["report_validation_feedback"] == []
    assert state["step_count"] == 0
    assert state["trace"] == []
    assert state["errors"] == []
    assert state["status"] == "pending"
    assert state["final_summary"] == ""

    custom = make_initial_state(
        "p.json",
        search_enabled=False,
        language="en",
        user_request="  Analyse ciblée sur les risques.  ",
        max_steps=5,
        output_dir=Path("sorties"),
        portfolio_label="  mon_portefeuille.json  ",
    )
    assert custom["search_enabled"] is False
    assert custom["language"] == "en"
    assert custom["user_request"] == "Analyse ciblée sur les risques."
    assert custom["max_steps"] == 5
    assert custom["output_dir"] == str(Path("sorties"))
    assert custom["portfolio_label"] == "mon_portefeuille.json"

    blank_request = make_initial_state(
        "p.json", user_request="   ", portfolio_label="   "
    )
    assert blank_request["user_request"] == DEFAULT_USER_REQUEST
    assert blank_request["portfolio_label"] is None

    with pytest.raises(ValueError):
        make_initial_state("p.json", language="de")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        make_initial_state("p.json", max_steps=0)


@pytest.mark.parametrize("action", list(NextAction))
def test_route_from_supervisor_maps_known_actions(action: NextAction) -> None:
    assert route_from_supervisor({"current_action": action.value}) == action.value


@pytest.mark.parametrize("value", [None, "", "inconnue", "SEARCH_AGENT"])
def test_route_from_supervisor_falls_back_to_finalize(value: Any) -> None:
    assert route_from_supervisor({"current_action": value}) == "finalize"


# ---------------------------------------------------------------------------
# Topologie du graphe compilé
# ---------------------------------------------------------------------------


def test_graph_topology_uses_real_state_graph_and_supervisor_conditional_edges(
    tmp_path: Path,
) -> None:
    workflow = build_workflow(
        tmp_path,
        llm=FakeLLM(),
        search_enabled=True,
    )
    drawing = workflow.graph.get_graph()

    assert set(drawing.nodes.keys()) == {
        "__start__",
        "supervisor",
        "read_portfolio",
        "search_agent",
        "compute_analysis",
        "write_report",
        "finalize",
        "__end__",
    }
    edges = {
        (edge.source, edge.target, edge.conditional) for edge in drawing.edges
    }
    assert edges == {
        ("__start__", "supervisor", False),
        ("supervisor", "read_portfolio", True),
        ("supervisor", "search_agent", True),
        ("supervisor", "compute_analysis", True),
        ("supervisor", "write_report", True),
        ("supervisor", "finalize", True),
        ("read_portfolio", "supervisor", False),
        ("search_agent", "supervisor", False),
        ("compute_analysis", "supervisor", False),
        ("write_report", "supervisor", False),
        ("finalize", "__end__", False),
    }
    # Aucun agent n'appelle directement un autre agent : chaque worker revient
    # uniquement au Supervisor.


# ---------------------------------------------------------------------------
# Scénarios complets
# ---------------------------------------------------------------------------


def test_full_workflow_completes_and_exports_report(tmp_path: Path) -> None:
    path = write_portfolio(tmp_path)
    llm = standard_search_llm()
    tool = FakeTavilyTool(unique_results_handler)
    workflow = build_workflow(tmp_path, llm=llm, tavily_tool=tool)

    state = workflow.run(
        path,
        user_request="Analyse complète du portefeuille.",
        portfolio_label="mon_portefeuille.json",
    )

    assert state["status"] == "completed"
    assert state["errors"] == []
    assert state["step_count"] == 5
    assert state["final_summary"].startswith("Rapport validé (FR, 1 tentative(s) de rédaction).")
    assert "recherche web : complete" in state["final_summary"]
    assert "Export complete" in state["final_summary"]
    assert "aucun fichier exporté" not in state["final_summary"]

    history = state["supervisor_history"]
    assert [entry["action"] for entry in history] == [
        "read_portfolio",
        "search_agent",
        "compute_analysis",
        "write_report",
        "finalize",
    ]
    assert [entry["step"] for entry in history] == [1, 2, 3, 4, 5]
    assert all(entry["instructions"] == "" for entry in history)
    assert all(entry["reason"] for entry in history)

    trace = state["trace"]
    assert [event.node for event in trace] == EXPECTED_FULL_NODES
    assert [event.step for event in trace] == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert trace[0].action == "read_portfolio"
    assert trace[-1].action == "finalize"
    assert all(event.at == FIXED_NOW for event in trace)

    portfolio = state["portfolio"]
    search = state["search"]
    analysis = state["analysis"]
    report = state["report"]
    assert portfolio.status == "complete"
    assert portfolio.valid_rows == 2
    assert portfolio.total_invested == pytest.approx(3500.0)
    # Libellé d'affichage : le chemin réel n'apparaît ni dans l'artefact ni dans le rapport.
    assert portfolio.source_path == "mon_portefeuille.json"
    assert search.status == "complete"
    assert len(search.sources) == SMALL_PLAN_SIZE
    assert len(search.queries_planned) == SMALL_PLAN_SIZE
    assert search.queries_executed == SMALL_PLAN_SIZE
    assert search.unsearched_symbols == []
    assert analysis.status == "complete"
    assert analysis.market_context_available is True
    assert report is not None
    assert report.validation_passed is True
    assert report.export_status == "complete"
    assert report.export_errors == []
    assert report.language == "fr"
    assert report.generated_at == FIXED_NOW
    assert Path(report.markdown_path or "").is_file()
    assert Path(report.pdf_path or "").is_file()
    assert Path(report.markdown_path or "").parent == tmp_path / "reports"
    assert Path(report.pdf_path or "").parent == tmp_path / "reports"
    assert Path(report.pdf_path or "").read_bytes().startswith(b"%PDF-")
    assert report.cited_source_ids == ["S1"]
    assert "## 1. Introduction on Market Landscape" in report.markdown
    assert "\n## 7. References\n" in report.markdown
    assert "[S1] Article 1" in report.markdown
    assert "[S2] Article 2" not in report.markdown
    assert "Fichier de portefeuille: mon_portefeuille.json" in report.markdown
    assert str(tmp_path) not in report.markdown
    writer_prompt = messages_text(llm.calls_for(ReportDraft)[0])
    assert "- Fichier source : mon_portefeuille.json" in writer_prompt
    assert str(tmp_path) not in writer_prompt

    # Uniquement les appels LLM nécessaires : pas d'arbitrage superviseur ici.
    assert llm.calls_for(SupervisorDecision) == []
    assert len(llm.calls_for(SearchSynthesis)) == 1
    assert len(llm.calls_for(ReportDraft)) == 1
    assert len(tool.calls) == SMALL_PLAN_SIZE
    assert {call["topic"] for call in tool.calls} == {"general", "news"}


def test_portfolio_only_mode_skips_search_and_completes(tmp_path: Path) -> None:
    path = write_portfolio(tmp_path)
    llm = FakeLLM(by_schema={ReportDraft: [draft_without_external()]})
    workflow = build_workflow(tmp_path, llm=llm, search_enabled=False)

    state = workflow.run(path)

    assert state["status"] == "completed"
    assert state["errors"] == []
    assert state["step_count"] == 4
    assert state["search_enabled"] is False
    assert state["search"] is None
    assert state["search_attempts"] == 0
    assert state["analysis"].market_context_available is False
    assert state["analysis"].search_status == "skipped"
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "compute_analysis",
        "write_report",
        "finalize",
    ]
    assert [event.node for event in state["trace"]] == EXPECTED_NO_SEARCH_NODES
    assert "search_agent" not in [event.node for event in state["trace"]]
    assert workflow.nodes.deps.search_agent is None

    report = state["report"]
    assert report.validation_passed is True
    assert report.export_status == "complete"
    assert report.cited_source_ids == []
    assert "Aucune source externe utilisée pour ce rapport." in report.markdown
    assert "mode sans recherche web" in state["final_summary"]
    assert Path(report.markdown_path or "").is_file()
    prompt_text = messages_text(llm.calls_for(ReportDraft)[0])
    assert "Aucune recherche web n'a été effectuée" in prompt_text

    assert llm.calls_for(SearchSynthesis) == []
    assert llm.calls_for(SupervisorDecision) == []


def test_language_from_settings_and_run_override(tmp_path: Path) -> None:
    path = write_portfolio(tmp_path)
    settings = offline_settings(tmp_path, report_language="en")
    llm_en = FakeLLM(
        by_schema={
            ReportDraft: [make_english_report_draft(cited="", evidence_refs=["F1"])]
        }
    )
    workflow = build_workflow(
        tmp_path, llm=llm_en, settings=settings, search_enabled=False
    )
    assert workflow.default_language == "en"

    state_en = workflow.run(path)

    report_en = state_en["report"]
    assert report_en.language == "en"
    assert "**Generated on:** 2026-12-17 12:00 UTC | **Language:** EN |" in report_en.markdown
    assert "### External sources" in report_en.markdown
    assert "### Sources externes" not in report_en.markdown
    assert "Rapport validé (EN," in state_en["final_summary"]

    # Surcharge ponctuelle de la langue sans modifier le défaut du workflow.
    llm_fr = FakeLLM(responses=[draft_without_external()])
    workflow.nodes.deps.doc_writer_agent.llm = llm_fr
    state_fr = workflow.run(path, language="fr")

    report_fr = state_fr["report"]
    assert workflow.default_language == "en"
    assert state_fr["language"] == "fr"
    assert report_fr.language == "fr"
    assert "### Sources externes" in report_fr.markdown
    assert "Rapport validé (FR," in state_fr["final_summary"]


@pytest.mark.parametrize("variant", ["missing", "malformed", "empty", "invalid_rows"])
def test_unusable_portfolio_stops_without_search_writer_or_files(
    tmp_path: Path, variant: str
) -> None:
    if variant == "missing":
        path = tmp_path / "absent.json"
    elif variant == "malformed":
        path = tmp_path / "malformed.json"
        path.write_text("{ pas du json", encoding="utf-8")
    elif variant == "empty":
        path = write_portfolio(tmp_path, [], name="empty.json")
    else:
        path = write_portfolio(
            tmp_path, [{"symbol": "AAPL", "sector": "Technology"}], name="invalid.json"
        )
    llm = FakeLLM()
    workflow = build_workflow(tmp_path, llm=llm, tavily_tool=FakeTavilyTool(failing_tool))
    output_dir = tmp_path / "reports"

    state = workflow.run(path)

    assert state["status"] == "failed"
    assert state["step_count"] == 2
    assert state["portfolio"].status == "failed"
    assert state["search"] is None
    assert state["analysis"] is None
    assert state["report"] is None
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "finalize",
    ]
    assert [event.node for event in state["trace"]] == [
        "supervisor",
        "read_portfolio",
        "supervisor",
        "finalize",
    ]
    assert "Portefeuille illisible" in state["supervisor_history"][1]["reason"]
    assert state["final_summary"].startswith("Échec : le portefeuille n'a pas pu être analysé")
    assert "Aucun rapport n'a été produit." in state["final_summary"]
    assert state["errors"] and all("Lecture du portefeuille en échec" in e for e in state["errors"])
    assert llm.calls == []
    assert not output_dir.exists()


def test_partial_portfolio_completes_with_partial_workflow_status(
    tmp_path: Path,
) -> None:
    rows = [SMALL_ROWS[0], {"symbol": "BAD", "sector": "Technology"}]
    path = write_portfolio(tmp_path, rows)
    llm = FakeLLM(by_schema={ReportDraft: [draft_without_external()]})
    workflow = build_workflow(tmp_path, llm=llm, search_enabled=False)

    state = workflow.run(path)

    portfolio = state["portfolio"]
    assert portfolio.status == "partial"
    assert portfolio.valid_rows == 1
    assert portfolio.invalid_rows == 1
    assert portfolio.error_count >= 1
    assert any(issue.severity == "error" for issue in portfolio.issues)
    assert state["status"] == "partial"
    assert state["analysis"].status == "complete"
    assert state["report"].validation_passed is True
    assert state["report"].export_status == "complete"
    assert "Portefeuille partiellement valide" in state["final_summary"]
    assert "1 ligne(s) valide(s)" in state["final_summary"]
    prompt_text = messages_text(llm.calls_for(ReportDraft)[0])
    assert "Lignes : total=2, valides=1, invalides=1" in prompt_text
    assert "Anomalies et avertissements du portefeuille" in prompt_text


# ---------------------------------------------------------------------------
# Recherche : mode dégradé, relance, plafonds
# ---------------------------------------------------------------------------


def test_missing_tavily_key_degrades_gracefully_without_network(
    tmp_path: Path,
) -> None:
    path = write_portfolio(tmp_path)
    llm = FakeLLM(by_schema={ReportDraft: [draft_without_external()]})
    # Aucune clé Tavily ni outil fourni : create_default_workflow bascule sur
    # un outil indisponible qui échoue proprement sans appel réseau.
    workflow = build_workflow(tmp_path, llm=llm, search_enabled=True)

    state = workflow.run(path)

    search = state["search"]
    assert search.status == "failed"
    assert search.retryable_failure is False
    assert len(search.queries_failed) == SMALL_PLAN_SIZE
    assert all(not failure.retryable for failure in search.queries_failed)
    assert any("Clé Tavily absente" in failure.error for failure in search.queries_failed)
    assert state["search_attempts"] == 1
    assert state["search_retryable"] is False
    assert state["search_error"] is not None
    assert "Clé Tavily absente" in state["search_error"]
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "search_agent",
        "compute_analysis",
        "write_report",
        "finalize",
    ]
    assert state["status"] == "partial"
    assert state["analysis"].market_context_available is False
    report = state["report"]
    assert report.validation_passed is True
    assert report.export_status == "complete"
    assert report.cited_source_ids == []
    assert "Aucune source externe utilisée pour ce rapport." in report.markdown
    assert "recherche web : failed" in state["final_summary"]
    assert "Contexte de marché incomplet" in state["final_summary"]
    assert any("Recherche en échec (tentative 1" in e for e in state["errors"])
    assert llm.calls_for(SupervisorDecision) == []
    assert llm.calls_for(SearchSynthesis) == []
    assert len(llm.calls_for(ReportDraft)) == 1


def test_transient_search_failure_is_retried_when_supervisor_chooses_retry(
    tmp_path: Path,
) -> None:
    path = write_portfolio(tmp_path)

    def fail_first_run_then_succeed(
        payload: dict[str, Any], index: int
    ) -> dict[str, Any]:
        if index <= SMALL_PLAN_SIZE:
            raise TimeoutError("request timed out")
        return unique_results_handler(payload, index)

    tool = FakeTavilyTool(fail_first_run_then_succeed)
    llm = standard_search_llm(
        supervisor_decisions=[
            decision(
                NextAction.SEARCH_AGENT,
                reason="L'échec est transitoire et une relance reste possible.",
                instructions="Relance avec des requêtes simplifiées.",
            )
        ]
    )
    workflow = build_workflow(tmp_path, llm=llm, tavily_tool=tool)

    state = workflow.run(path, user_request="Analyse centrée sur les risques de taux.")

    assert state["status"] == "completed"
    assert state["step_count"] == 6
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "search_agent",
        "search_agent",
        "compute_analysis",
        "write_report",
        "finalize",
    ]
    assert [event.node for event in state["trace"]] == [
        "supervisor",
        "read_portfolio",
        "supervisor",
        "search_agent",
        "supervisor",
        "search_agent",
        "supervisor",
        "compute_analysis",
        "supervisor",
        "write_report",
        "supervisor",
        "finalize",
    ]
    assert [event.step for event in state["trace"]] == [
        1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6
    ]
    assert state["search_attempts"] == 2
    assert state["search"].status == "complete"
    assert len(state["search"].sources) == SMALL_PLAN_SIZE
    assert state["search_retryable"] is False
    assert state["search_error"] is None
    assert len(tool.calls) == 2 * SMALL_PLAN_SIZE
    assert state["analysis"].market_context_available is True
    assert state["report"].validation_passed is True
    assert state["report"].export_status == "complete"
    assert "recherche web : complete" in state["final_summary"]
    # Le premier échec reste journalisé comme incident, sans invalider le statut.
    assert any("Recherche en échec (tentative 1" in e for e in state["errors"])

    supervisor_calls = llm.calls_for(SupervisorDecision)
    assert len(supervisor_calls) == 1
    supervisor_prompt = messages_text(supervisor_calls[0])
    assert "Analyse centrée sur les risques de taux." in supervisor_prompt
    assert "TimeoutError: request timed out" in supervisor_prompt
    assert "échec transitoire=oui" in supervisor_prompt
    assert "search_agent" in supervisor_prompt and "compute_analysis" in supervisor_prompt

    synthesis_prompt = messages_text(llm.calls_for(SearchSynthesis)[0])
    assert "Relance avec des requêtes simplifiées." in synthesis_prompt
    assert "Consigne du Supervisor pour cette synthèse" in synthesis_prompt
    assert len(llm.calls_for(ReportDraft)) == 1


def test_transient_search_failure_degrades_when_supervisor_chooses_compute(
    tmp_path: Path,
) -> None:
    path = write_portfolio(tmp_path)
    tool = FakeTavilyTool(failing_tool)
    llm = FakeLLM(
        by_schema={
            SupervisorDecision: [
                decision(
                    NextAction.COMPUTE_ANALYSIS,
                    reason="Quota probablement épuisé : poursuite sans nouvelles requêtes.",
                    instructions="Poursuis en mode dégradé.",
                )
            ],
            ReportDraft: [draft_without_external()],
        }
    )
    workflow = build_workflow(tmp_path, llm=llm, tavily_tool=tool)

    state = workflow.run(path)

    assert state["status"] == "partial"
    assert state["step_count"] == 5
    assert state["search"].status == "failed"
    assert state["search_retryable"] is True
    assert state["search_attempts"] == 1
    assert len(tool.calls) == SMALL_PLAN_SIZE
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "search_agent",
        "compute_analysis",
        "write_report",
        "finalize",
    ]
    assert "mode dégradé" in state["supervisor_history"][2]["instructions"]
    assert state["analysis"].market_context_available is False
    assert state["report"].validation_passed is True
    assert state["report"].export_status == "complete"
    assert "recherche web : failed" in state["final_summary"]
    assert "Contexte de marché incomplet" in state["final_summary"]

    supervisor_calls = llm.calls_for(SupervisorDecision)
    assert len(supervisor_calls) == 1
    prompt_text = messages_text(supervisor_calls[0])
    assert "- Recherche web : statut 'failed', 1 tentative(s), échec transitoire=oui." in prompt_text
    assert "TimeoutError: request timed out" in prompt_text
    assert "Actions autorisées" not in prompt_text
    assert "- search_agent :" in prompt_text and "- compute_analysis :" in prompt_text
    assert llm.calls_for(SearchSynthesis) == []
    assert len(llm.calls_for(ReportDraft)) == 1


def test_search_retry_budget_exhausted_forces_degrade_without_second_llm_decision(
    tmp_path: Path,
) -> None:
    path = write_portfolio(tmp_path)
    tool = FakeTavilyTool(failing_tool)
    llm = FakeLLM(
        by_schema={
            SupervisorDecision: [
                decision(
                    NextAction.SEARCH_AGENT,
                    reason="Nouvelle tentative après échec transitoire.",
                    instructions="Relance ciblée.",
                )
            ],
            ReportDraft: [draft_without_external()],
        }
    )
    workflow = build_workflow(
        tmp_path, llm=llm, tavily_tool=tool, max_search_retries=1
    )

    state = workflow.run(path)

    assert state["status"] == "partial"
    assert state["step_count"] == 6
    assert state["search_attempts"] == 2
    assert state["search"].status == "failed"
    assert state["search_retryable"] is True
    assert len(tool.calls) == 2 * SMALL_PLAN_SIZE
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "search_agent",
        "search_agent",
        "compute_analysis",
        "write_report",
        "finalize",
    ]
    # Budget de relance épuisé : le Supervisor n'est pas reconsulté.
    assert len(llm.calls_for(SupervisorDecision)) == 1
    assert "épuisé" in state["supervisor_history"][3]["reason"] or (
        "sans relance possible" in state["supervisor_history"][3]["reason"]
    )
    assert state["report"].validation_passed is True
    assert state["report"].export_status == "complete"


def test_zero_search_retry_budget_degrades_without_any_llm_arbitration(
    tmp_path: Path,
) -> None:
    path = write_portfolio(tmp_path)
    tool = FakeTavilyTool(failing_tool)
    llm = FakeLLM(by_schema={ReportDraft: [draft_without_external()]})
    workflow = build_workflow(
        tmp_path, llm=llm, tavily_tool=tool, max_search_retries=0
    )

    state = workflow.run(path)

    assert state["status"] == "partial"
    assert state["search_attempts"] == 1
    assert len(tool.calls) == SMALL_PLAN_SIZE
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "search_agent",
        "compute_analysis",
        "write_report",
        "finalize",
    ]
    assert llm.calls_for(SupervisorDecision) == []
    assert llm.calls_for(SearchSynthesis) == []
    assert state["report"].validation_passed is True


def test_supervisor_llm_failure_on_retry_branch_falls_back_to_degrade(
    tmp_path: Path,
) -> None:
    path = write_portfolio(tmp_path)
    tool = FakeTavilyTool(failing_tool)
    llm = FakeLLM(
        by_schema={
            SupervisorDecision: [
                RuntimeError("panne superviseur 1"),
                RuntimeError("panne superviseur 2"),
            ],
            ReportDraft: [draft_without_external()],
        }
    )
    workflow = build_workflow(tmp_path, llm=llm, tavily_tool=tool)

    state = workflow.run(path)

    assert state["status"] == "partial"
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "search_agent",
        "compute_analysis",
        "write_report",
        "finalize",
    ]
    compute_entry = state["supervisor_history"][2]
    assert "Repli déterministe du Supervisor" in compute_entry["reason"]
    assert "mode dégradé" in compute_entry["instructions"]
    assert len(llm.calls_for(SupervisorDecision)) == 2
    assert len(tool.calls) == SMALL_PLAN_SIZE
    assert state["report"].validation_passed is True


def test_empty_search_results_degrade_to_partial_without_synthesis_llm(
    tmp_path: Path,
) -> None:
    path = write_portfolio(tmp_path)
    tool = FakeTavilyTool(empty_results_tool)
    llm = FakeLLM(by_schema={ReportDraft: [draft_without_external()]})
    workflow = build_workflow(tmp_path, llm=llm, tavily_tool=tool)

    state = workflow.run(path)

    assert state["search"].status == "empty"
    assert state["search"].sources == []
    assert state["search"].claims == []
    assert state["search"].queries_executed == SMALL_PLAN_SIZE
    assert state["search_retryable"] is False
    assert state["status"] == "partial"
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "search_agent",
        "compute_analysis",
        "write_report",
        "finalize",
    ]
    assert state["report"].validation_passed is True
    assert state["report"].cited_source_ids == []
    assert "recherche web : empty" in state["final_summary"]
    assert llm.calls_for(SupervisorDecision) == []
    assert llm.calls_for(SearchSynthesis) == []
    assert len(tool.calls) == SMALL_PLAN_SIZE


# ---------------------------------------------------------------------------
# Réparation du rapport et échecs de rédaction
# ---------------------------------------------------------------------------


def test_report_repair_succeeds_after_validation_failure(tmp_path: Path) -> None:
    path = write_portfolio(tmp_path)
    invalid_draft = make_report_draft(cited="[S9]", evidence_refs=["F1"])
    valid_draft = draft_without_external()
    llm = FakeLLM(
        by_schema={
            SupervisorDecision: [
                decision(
                    NextAction.WRITE_REPORT,
                    reason="Une réparation ciblée est possible.",
                    instructions="Corrige la citation inconnue [S9] et conserve la preuve [F1].",
                )
            ],
            ReportDraft: [invalid_draft, valid_draft],
        }
    )
    workflow = build_workflow(tmp_path, llm=llm, search_enabled=False)

    state = workflow.run(path)

    assert state["status"] == "completed"
    assert state["step_count"] == 5
    assert state["writer_attempts"] == 2
    assert state["report"].validation_passed is True
    assert state["report"].export_status == "complete"
    assert state["report_validation_feedback"] == []
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "compute_analysis",
        "write_report",
        "write_report",
        "finalize",
    ]
    assert [event.node for event in state["trace"]] == [
        "supervisor",
        "read_portfolio",
        "supervisor",
        "compute_analysis",
        "supervisor",
        "write_report",
        "supervisor",
        "write_report",
        "supervisor",
        "finalize",
    ]
    assert any("Rapport non validé (tentative 1)" in e for e in state["errors"])
    assert "Rapport validé (FR, 2 tentative(s) de rédaction)." in state["final_summary"]

    # Les fichiers ne sont exportés qu'après la seconde tentative valide.
    output_dir = tmp_path / "reports"
    exported = sorted(p.name for p in output_dir.iterdir())
    assert len(exported) == 2
    assert exported == sorted(
        [Path(state["report"].markdown_path or "").name, Path(state["report"].pdf_path or "").name]
    )

    supervisor_calls = llm.calls_for(SupervisorDecision)
    assert len(supervisor_calls) == 1
    supervisor_prompt = messages_text(supervisor_calls[0])
    assert "Rapport : invalide, 1 tentative(s) de rédaction." in supervisor_prompt
    assert "Erreurs de rapport à corriger" in supervisor_prompt
    assert "Citation externe inconnue « [S9] »" in supervisor_prompt
    assert "- write_report :" in supervisor_prompt and "- finalize :" in supervisor_prompt

    draft_calls = llm.calls_for(ReportDraft)
    assert len(draft_calls) == 2
    first_prompt = messages_text(draft_calls[0])
    second_prompt = messages_text(draft_calls[1])
    assert "CORRECTIONS DEMANDÉES APRÈS UNE TENTATIVE INVALIDE" not in first_prompt
    assert "CONSIGNE DU SUPERVISOR POUR CETTE RÉDACTION" not in first_prompt
    assert "CORRECTIONS DEMANDÉES APRÈS UNE TENTATIVE INVALIDE" in second_prompt
    assert "- Citation externe inconnue « [S9] »" in second_prompt
    assert "CONSIGNE DU SUPERVISOR POUR CETTE RÉDACTION" in second_prompt
    assert "Corrige la citation inconnue [S9] et conserve la preuve [F1]." in second_prompt


def test_report_repair_succeeds_after_wrong_language_draft(tmp_path: Path) -> None:
    path = write_portfolio(tmp_path)
    english_draft = make_english_report_draft(cited="", evidence_refs=["F1"])
    valid_draft = draft_without_external()
    llm = FakeLLM(
        by_schema={
            SupervisorDecision: [
                decision(
                    NextAction.WRITE_REPORT,
                    reason="Le brouillon est en anglais : demander une rédaction en français.",
                    instructions="Rédige le rapport en français.",
                )
            ],
            ReportDraft: [english_draft, valid_draft],
        }
    )
    workflow = build_workflow(tmp_path, llm=llm, search_enabled=False)

    state = workflow.run(path)

    assert state["status"] == "completed"
    assert state["writer_attempts"] == 2
    assert state["report"].validation_passed is True
    assert state["report"].language == "fr"
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "compute_analysis",
        "write_report",
        "write_report",
        "finalize",
    ]
    draft_calls = llm.calls_for(ReportDraft)
    assert len(draft_calls) == 2
    second_prompt = messages_text(draft_calls[1])
    assert "CORRECTIONS DEMANDÉES APRÈS UNE TENTATIVE INVALIDE" in second_prompt
    assert "Langue du rapport incorrecte" in second_prompt
    assert "Rédige le rapport en français." in second_prompt


def test_report_repair_exhausted_fails_without_report_files(tmp_path: Path) -> None:
    path = write_portfolio(tmp_path)
    llm = FakeLLM(
        by_schema={
            SupervisorDecision: [
                decision(
                    NextAction.WRITE_REPORT,
                    reason="Tentative de réparation.",
                    instructions="Corrige les citations.",
                )
            ],
            ReportDraft: [
                make_report_draft(cited="[S9]", evidence_refs=["F1"]),
                make_report_draft(cited="[F999]", evidence_refs=["F1"]),
            ],
        }
    )
    workflow = build_workflow(tmp_path, llm=llm, search_enabled=False)

    state = workflow.run(path)

    assert state["status"] == "failed"
    assert state["step_count"] == 5
    assert state["writer_attempts"] == 2
    report = state["report"]
    assert report.validation_passed is False
    assert report.export_status == "skipped"
    assert report.markdown_path is None and report.pdf_path is None
    assert any("Citation interne inconnue « [F999] »" in e for e in report.validation_errors)
    assert state["report_validation_feedback"] == report.validation_errors
    assert not (tmp_path / "reports").exists()
    assert "n'a pas passé l'étape de validation après 2 tentative(s)" in state["final_summary"]
    assert any("Rapport non validé (tentative 1)" in e for e in state["errors"])
    assert any("Rapport non validé (tentative 2)" in e for e in state["errors"])
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "compute_analysis",
        "write_report",
        "write_report",
        "finalize",
    ]
    # Budget de réparation épuisé : le Supervisor n'est pas reconsulté.
    assert len(llm.calls_for(SupervisorDecision)) == 1
    assert len(llm.calls_for(ReportDraft)) == 2
    second_prompt = messages_text(llm.calls_for(ReportDraft)[1])
    assert "- Citation externe inconnue « [S9] »" in second_prompt


def test_writer_llm_exception_can_be_stopped_by_supervisor_finalize(
    tmp_path: Path,
) -> None:
    path = write_portfolio(tmp_path)
    llm = FakeLLM(
        by_schema={
            SupervisorDecision: [
                decision(
                    NextAction.FINALIZE,
                    reason="Le quota LLM semble épuisé : arrêt sans rapport non fiable.",
                )
            ],
            ReportDraft: [RuntimeError("quota exceeded")],
        }
    )
    workflow = build_workflow(tmp_path, llm=llm, search_enabled=False)

    state = workflow.run(path)

    assert state["status"] == "failed"
    assert state["writer_attempts"] == 1
    report = state["report"]
    assert report.validation_passed is False
    assert report.export_status == "skipped"
    assert report.generation_errors
    assert "Rédaction LLM impossible : RuntimeError: quota exceeded" in report.generation_errors[0]
    assert state["final_summary"].startswith(
        "Échec : le rapport n'a pas passé l'étape de génération après 1 tentative(s)."
    )
    assert "Rédaction LLM impossible" in state["final_summary"]
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "compute_analysis",
        "write_report",
        "finalize",
    ]
    assert not (tmp_path / "reports").exists()
    supervisor_calls = llm.calls_for(SupervisorDecision)
    assert len(supervisor_calls) == 1
    supervisor_prompt = messages_text(supervisor_calls[0])
    assert "Erreurs de rapport à corriger" in supervisor_prompt
    assert "Rédaction LLM impossible : RuntimeError: quota exceeded" in supervisor_prompt
    assert len(llm.calls_for(ReportDraft)) == 1


def test_partial_pdf_export_marks_workflow_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_portfolio(tmp_path)
    llm = FakeLLM(by_schema={ReportDraft: [draft_without_external()]})
    md_path = tmp_path / "rapport.md"
    md_path.write_text("markdown de secours", encoding="utf-8")

    def fake_save(markdown_text: str, report_id: str, output_dir: Any, **kwargs: Any) -> ExportResult:
        assert markdown_text.startswith("# Portfolio Analysis Report")
        assert report_id.startswith("report_")
        return ExportResult(
            markdown_path=md_path,
            pdf_path=None,
            export_status="partial",
            errors=["Génération PDF impossible : RuntimeError: panne simulée"],
        )

    monkeypatch.setattr(doc_writer_module, "save_report_files", fake_save)
    workflow = build_workflow(tmp_path, llm=llm, search_enabled=False)

    state = workflow.run(path)

    assert state["status"] == "partial"
    assert state["errors"] == []
    report = state["report"]
    assert report.validation_passed is True
    assert report.export_status == "partial"
    assert report.markdown_path == str(md_path)
    assert report.pdf_path is None
    assert report.export_errors == [
        "Génération PDF impossible : RuntimeError: panne simulée"
    ]
    assert "Export partial" in state["final_summary"]
    assert "Erreurs d'export" in state["final_summary"]
    assert "panne simulée" in state["final_summary"]
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "compute_analysis",
        "write_report",
        "finalize",
    ]


# ---------------------------------------------------------------------------
# Budget d'étapes et always_ask_llm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("max_steps", "expected_actions", "expected_summary_fragment", "expected_step"),
    [
        (
            1,
            ["read_portfolio", "finalize"],
            "avant la consolidation : budget maximal de 1 étape(s) atteint",
            1,
        ),
        (
            2,
            ["read_portfolio", "compute_analysis", "finalize"],
            "avant la production d'un rapport validé",
            2,
        ),
    ],
)
def test_max_steps_budget_stops_cleanly(
    tmp_path: Path,
    max_steps: int,
    expected_actions: list[str],
    expected_summary_fragment: str,
    expected_step: int,
) -> None:
    path = write_portfolio(tmp_path)
    llm = FakeLLM()
    workflow = build_workflow(
        tmp_path,
        llm=llm,
        search_enabled=False,
        max_steps=max_steps,
    )

    state = workflow.run(path)

    assert state["status"] == "failed"
    assert state["step_count"] == expected_step
    assert state["report"] is None
    assert [entry["action"] for entry in state["supervisor_history"]] == expected_actions
    assert state["supervisor_history"][-1]["step"] == expected_step
    assert "Budget maximal d'étapes atteint" in state["supervisor_history"][-1]["reason"]
    assert expected_summary_fragment in state["final_summary"]
    assert f"budget maximal de {max_steps} étape(s) atteint" in state["final_summary"]
    assert "Aucun rapport n'a été produit." in state["final_summary"]
    assert state["errors"] == [state["final_summary"]]
    assert llm.calls == []
    assert not (tmp_path / "reports").exists()


def test_always_ask_llm_drives_every_step_in_graph(tmp_path: Path) -> None:
    path = write_portfolio(tmp_path)
    llm = FakeLLM(
        by_schema={
            SupervisorDecision: [
                decision(NextAction.READ_PORTFOLIO, reason="Étape 1 validée par le LLM."),
                decision(NextAction.COMPUTE_ANALYSIS, reason="Étape 2 validée par le LLM."),
                decision(NextAction.WRITE_REPORT, reason="Étape 3 validée par le LLM."),
                decision(NextAction.FINALIZE, reason="Étape 4 validée par le LLM."),
            ],
            ReportDraft: [draft_without_external()],
        }
    )
    workflow = build_workflow(
        tmp_path,
        llm=llm,
        search_enabled=False,
        always_ask_llm=True,
    )

    state = workflow.run(path)

    assert state["status"] == "completed"
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "compute_analysis",
        "write_report",
        "finalize",
    ]
    assert all(
        entry["reason"].startswith("Étape ") for entry in state["supervisor_history"]
    )
    supervisor_calls = llm.calls_for(SupervisorDecision)
    assert len(supervisor_calls) == 4
    for messages in supervisor_calls:
        prompt_text = messages_text(messages)
        assert "Actions légales pour ce tour" in prompt_text
        legal_section = prompt_text.split("Actions légales pour ce tour", 1)[1]
        assert legal_section.count("\n- ") == 1  # une seule action légale à chaque tour
    assert len(llm.calls_for(ReportDraft)) == 1


# ---------------------------------------------------------------------------
# Streaming, préparation et construction par défaut
# ---------------------------------------------------------------------------


def test_stream_emits_one_update_per_node(tmp_path: Path) -> None:
    path = write_portfolio(tmp_path)
    wf_run = build_workflow(
        tmp_path,
        llm=FakeLLM(by_schema={ReportDraft: [draft_without_external()]}),
        search_enabled=False,
        output_dir=tmp_path / "reports_run",
    )
    state = wf_run.run(path)

    wf_stream = build_workflow(
        tmp_path,
        llm=FakeLLM(by_schema={ReportDraft: [draft_without_external()]}),
        search_enabled=False,
        output_dir=tmp_path / "reports_stream",
    )
    updates = list(wf_stream.stream(path, language="fr"))

    keys = [next(iter(update.keys())) for update in updates]
    assert keys == EXPECTED_NO_SEARCH_NODES
    assert all(len(update) == 1 for update in updates)
    assert updates[1]["read_portfolio"]["portfolio"].status == "complete"
    assert updates[3]["compute_analysis"]["analysis"].status == "complete"
    assert updates[5]["write_report"]["report"].validation_passed is True
    assert updates[7]["finalize"]["status"] == "completed"
    assert updates[7]["finalize"]["final_summary"].startswith(
        "Rapport validé (FR, 1 tentative(s) de rédaction)."
    )
    assert "reports_stream" in updates[7]["finalize"]["final_summary"]
    assert state["final_summary"].startswith(
        "Rapport validé (FR, 1 tentative(s) de rédaction)."
    )
    assert "reports_run" in state["final_summary"]
    assert len(list((tmp_path / "reports_stream").iterdir())) == 2


def test_portfolio_workflow_rejects_missing_search_agent_and_invalid_defaults(
    tmp_path: Path,
) -> None:
    path = write_portfolio(tmp_path)
    llm = FakeLLM(by_schema={ReportDraft: [draft_without_external()]})
    writer = DocWriterAgent(llm=llm, output_dir=tmp_path / "out")
    supervisor = TeamSupervisor(llm=llm)
    workflow = PortfolioWorkflow.from_agents(
        doc_writer_agent=writer,
        supervisor=supervisor,
        search_agent=None,
        clock=lambda: FIXED_NOW,
        default_search_enabled=True,
    )

    with pytest.raises(ValueError, match="Recherche web demandée"):
        workflow.run(path)

    # Le mode sans recherche reste utilisable et force les décisions.
    state = workflow.run(path, search_enabled=False)
    assert state["status"] == "completed"
    assert state["search"] is None
    assert state["report"].validation_passed is True

    with pytest.raises(ValueError):
        PortfolioWorkflow.from_agents(
            doc_writer_agent=writer,
            supervisor=supervisor,
            default_language="de",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        PortfolioWorkflow.from_agents(
            doc_writer_agent=writer,
            supervisor=supervisor,
            default_max_steps=0,
        )
    with pytest.raises(ValueError):
        workflow.run(path, language="es")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        workflow.run(path, max_steps=0)


def test_create_default_workflow_requires_gemini_and_propagates_options(
    tmp_path: Path,
) -> None:
    settings = offline_settings(tmp_path)
    with pytest.raises(ConfigurationError, match="Clé Gemini absente"):
        create_default_workflow(settings, search_enabled=False)

    configured = offline_settings(
        tmp_path,
        report_language="en",
        max_supervisor_steps=6,
        search_max_queries=3,
    )
    llm = FakeLLM()
    workflow = create_default_workflow(
        configured, search_enabled=True, llm=llm
    )

    assert workflow.default_search_enabled is True
    assert workflow.default_language == "en"
    assert workflow.default_max_steps == 6
    deps = workflow.nodes.deps
    assert deps.search_agent is not None
    assert deps.search_agent.max_queries == 3
    assert deps.search_agent.llm is llm
    assert deps.doc_writer_agent.language == "en"
    assert deps.doc_writer_agent.output_dir == configured.report_output_path
    assert deps.doc_writer_agent.output_dir == tmp_path / "reports"
    assert deps.supervisor.max_search_retries == 1
    assert deps.supervisor.max_writer_retries == 1
    assert deps.supervisor.always_ask_llm is False
    assert deps.read_portfolio_agent is not None

    overridden = create_default_workflow(
        configured,
        search_enabled=False,
        llm=llm,
        output_dir=tmp_path / "custom",
        language="fr",
        max_steps=7,
        max_search_retries=2,
        max_writer_retries=0,
        always_ask_llm=True,
        clock=lambda: FIXED_NOW,
    )
    assert overridden.default_search_enabled is False
    assert overridden.default_language == "fr"
    assert overridden.default_max_steps == 7
    deps2 = overridden.nodes.deps
    assert deps2.search_agent is None
    assert deps2.doc_writer_agent.language == "fr"
    assert deps2.doc_writer_agent.output_dir == tmp_path / "custom"
    assert deps2.supervisor.max_search_retries == 2
    assert deps2.supervisor.max_writer_retries == 0
    assert deps2.supervisor.always_ask_llm is True

    with pytest.raises(ValueError):
        create_default_workflow(configured, llm=llm, language="de")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        create_default_workflow(configured, llm=llm, max_steps=0)
