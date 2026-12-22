"""Tests de l'interface Streamlit (AppTest), sans appel réseau."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

import config
import graph.workflow as graph_workflow_module
import services.upload_service as upload_service_module
from app import _format_live_trace, _merge_stream_update
from config import ConfigurationError, Settings
from graph.state import DEFAULT_USER_REQUEST, TraceEvent
from models.schemas import (
    ReportArtifact,
    ReportDraft,
    SearchSynthesis,
    SupervisorDecision,
)
from tests.helpers import (
    FIXED_NOW,
    FakeLLM,
    FakeTavilyTool,
    make_english_report_draft,
    make_report_draft,
    make_search_synthesis,
)
from ui.state import NAV_PAGES, SAMPLE_PORTFOLIO_LABEL

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _settings(
    tmp_path: Path,
    *,
    gemini: bool = True,
    tavily: bool = True,
    model: str = "gemini-3.1-flash-lite",
) -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="fake-gemini-key" if gemini else None,
        google_api_key=None,
        tavily_api_key="fake-tavily-key" if tavily else None,
        gemini_model=model,
        report_output_dir=tmp_path / "reports",
    )


def _use_settings(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> dict[str, Any]:
    """Remplace ``config.get_settings`` tout en gardant ``cache_clear`` fonctionnel."""
    holder: dict[str, Any] = {"settings": settings, "cleared": 0}

    def fake_get_settings() -> Settings:
        return holder["settings"]

    def fake_cache_clear() -> None:
        holder["cleared"] += 1

    fake_get_settings.cache_clear = fake_cache_clear  # type: ignore[attr-defined]
    monkeypatch.setattr(config, "get_settings", fake_get_settings)
    return holder


def _unique_handler(payload: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "results": [
            {
                "title": f"Article {index} — {payload['query'][:30]}",
                "url": f"https://news{index}.example.com/article",
                "content": f"Extrait de marché numéro {index}.",
                "published_date": "2026-12-10",
                "score": 0.8,
            }
        ]
    }


def _draft_without_external() -> ReportDraft:
    return make_report_draft(cited="", evidence_refs=["F1"])


def _html(at: AppTest) -> str:
    return "\n".join(str(item.value) for item in at.html)


def _integration_status(at: AppTest, card_name: str) -> str:
    """Statut affiché dans l'en-tête de la carte d'intégration nommée."""
    for item in at.html:
        value = str(item.value)
        if "pa-integration-head" in value and f">{card_name}<" in value:
            for label in ("Connected", "Disconnected"):
                if f">{label}<" in value:
                    return label
    raise AssertionError(f"Integration card not found: {card_name}")


def _markdown(at: AppTest) -> str:
    return "\n".join(str(item.value) for item in at.markdown)


def _captions(at: AppTest) -> str:
    return "\n".join(str(item.value) for item in at.caption)


def _statuses(at: AppTest) -> str:
    return "\n".join(str(item.label) for item in at.status)


def _button_labels(at: AppTest) -> list[str]:
    return [str(item.label) for item in at.button] + [
        str(item.label) for item in at.get("download_button")
    ]


def _all_rendered_text(at: AppTest) -> str:
    """Concatène tout texte visible utile (HTML, Markdown, widgets, métriques)."""
    parts: list[str] = [_html(at), _markdown(at), _captions(at)]
    for kind in (
        "title",
        "header",
        "subheader",
        "info",
        "warning",
        "error",
        "success",
        "text",
        "caption",
        "metric",
        "status",
        "toast",
        "expander",
    ):
        try:
            items = at.get(kind)
        except Exception:  # noqa: BLE001 - type d'élément absent selon la page
            continue
        for item in items:
            for attr in ("value", "label"):
                value = getattr(item, attr, None)
                if value is not None:
                    parts.append(str(value))
    parts.extend(_button_labels(at))
    parts.extend(str(option) for option in at.radio(key="nav_page").options)
    for kind in ("selectbox", "toggle", "slider", "text_area", "radio", "file_uploader", "tabs"):
        try:
            items = at.get(kind)
        except Exception:  # noqa: BLE001
            continue
        for item in items:
            for attr in ("label", "value", "options"):
                value = getattr(item, attr, None)
                if value is not None and not isinstance(value, list):
                    parts.append(str(value))
                elif isinstance(value, list):
                    parts.extend(str(entry) for entry in value)
    return "\n".join(parts)


def _workflow_factory(
    real_create: Any,
    tmp_path: Path,
    *,
    llm: Any,
    tool: Any = None,
    omit_tavily: bool = False,
    captured: dict[str, Any] | None = None,
) -> Any:
    def fake_create(settings_arg: Settings, **kwargs: Any) -> Any:
        if captured is not None:
            captured["options"] = dict(kwargs)
        kwargs.pop("llm", None)
        if omit_tavily:
            kwargs.pop("tavily_tool", None)
            return real_create(
                settings_arg,
                llm=llm,
                clock=lambda: FIXED_NOW,
                output_dir=tmp_path / "reports",
                **kwargs,
            )
        return real_create(
            settings_arg,
            llm=llm,
            tavily_tool=tool,
            clock=lambda: FIXED_NOW,
            output_dir=tmp_path / "reports",
            **kwargs,
        )

    return fake_create


def _goto(at: AppTest, page: str) -> None:
    at.radio(key="nav_page").set_value(page).run()
    assert not at.exception, [str(e.value) for e in at.exception]


# ---------------------------------------------------------------------------
# Coquille, Overview et états inactifs
# ---------------------------------------------------------------------------


def test_shell_overview_and_idle_states_without_gemini_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, gemini=False, tavily=False)
    _use_settings(monkeypatch, settings)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    nav = at.radio(key="nav_page")
    assert list(nav.options) == list(NAV_PAGES)
    assert nav.value == "Overview"
    assert not at.title  # aucun titre Streamlit par défaut : en-têtes HTML sur mesure
    assert not at.metric  # pas de st.metric par défaut

    shell = _html(at)
    assert "Portfolio Analyst" in shell
    assert "AI-Powered Portfolio Intelligence" in shell
    assert "Connections" in shell
    assert shell.count("Disconnected") == 2
    assert settings.gemini_model in shell
    assert "pa-brand-mark" in shell
    assert "sidebar_settings_btn" in at.session_state  # bouton natif clé
    assert "Portfolio Overview" in shell and "Overview" in shell
    assert "Run Analysis" in _button_labels(at)
    assert "Portfolio Concentration" in shell
    assert "Recent Analysis" in shell
    assert "No recent analysis" in shell

    # KPI et graphiques issus uniquement de l'aperçu déterministe de l'exemple.
    assert "Total Invested" in shell
    assert "32 240.41" in shell
    assert "Number of Assets" in shell
    assert "Number of Sectors" in shell
    assert "Largest sector · Technology" in shell
    assert "57.2 %" in shell
    assert "Allocation by Sector" in shell
    assert "Asset Distribution" in shell
    assert "Portfolio Composition" in shell
    assert "Top positions" in shell
    assert "Concentration indicators" in shell
    assert "Sector HHI" in shell and "0.360" in shell
    assert "Cost-basis figures" not in shell
    assert "Current value" not in shell and "Total Return" not in shell
    assert "pa-legend-grid" in shell and "AAPL" in shell and "48.5 %" in shell
    assert "Source" in shell and SAMPLE_PORTFOLIO_LABEL in shell

    # La barre latérale mène à Settings via le bouton dédié (navigation réelle).
    at.button(key="sidebar_settings_btn").click().run()
    assert not at.exception
    assert at.radio(key="nav_page").value == "Settings"
    at.button(key="settings_reload_config").click().run()
    assert not at.exception
    assert at.radio(key="nav_page").value == "Settings"

    # Page Analysis à l'état inactif : aucun statut simulé, prérequis explicites.
    _goto(at, "Analysis")
    run_button = at.button(key="analysis_run")
    assert run_button.disabled is True
    analysis_html = _html(at)
    assert "Gemini API key missing" in analysis_html
    assert "Tavily API key missing" in analysis_html
    assert "Not started" in analysis_html
    # Avec recherche activée mais Tavily absent : « Not configured ».
    assert "Not configured" in analysis_html
    assert "Team Supervisor" in analysis_html
    assert "Read Portfolio Agent" in analysis_html
    assert "Search Agent" in analysis_html
    assert "Document Writer Agent" in analysis_html
    assert "Analysis Service" in analysis_html
    assert "conditional routing" in analysis_html
    assert "No analysis results yet" in analysis_html
    assert not at.status
    assert "analysis_open_portfolio" not in [b.key for b in at.button]
    assert at.button(key="analysis_open_settings") is not None

    # Raccourci vers Settings depuis les préconditions.
    at.button(key="analysis_open_settings").click().run()
    assert not at.exception
    assert at.radio(key="nav_page").value == "Settings"


def test_empty_upload_mode_never_invents_metrics_or_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _use_settings(monkeypatch, settings)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    _goto(at, "Portfolio")

    # Aucun fichier importé : la page Portfolio n'affiche ni aperçu ni métrique.
    at.radio(key="source_selector").set_value("upload").run()
    assert not at.exception
    portfolio_html = _html(at)
    assert "Validation preview" not in portfolio_html
    assert "Total invested" not in portfolio_html
    assert at.file_uploader(key="portfolio_uploader") is not None

    _goto(at, "Overview")
    overview_html = _html(at)
    assert "No portfolio loaded" in overview_html
    assert "Total Invested" not in overview_html
    assert "32 240.41" not in overview_html
    assert not at.get("plotly_chart")

    _goto(at, "Analysis")
    analysis_html = _html(at)
    assert "No portfolio input" in analysis_html
    assert at.button(key="analysis_run").disabled is True
    open_portfolio = at.button(key="analysis_open_portfolio")
    assert open_portfolio is not None
    open_portfolio.click().run()
    assert not at.exception
    assert at.radio(key="nav_page").value == "Portfolio"
    # Le mode « upload » vide est conservé après navigation.
    assert at.radio(key="source_selector").value == "upload"

    _goto(at, "Reports")
    assert "No reports yet" in _html(at)


# ---------------------------------------------------------------------------
# Page Portfolio : exemple, import, assainissement, suppression
# ---------------------------------------------------------------------------


def test_portfolio_page_sample_preview_upload_validation_and_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _use_settings(monkeypatch, settings)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    _goto(at, "Portfolio")

    portfolio_html = _html(at)
    assert "Built-in sample" in portfolio_html
    assert SAMPLE_PORTFOLIO_LABEL in portfolio_html
    assert "Included" in portfolio_html
    assert "Validation preview" in portfolio_html
    assert "Valid rows" in portfolio_html and "8 / 8" in portfolio_html
    assert "Total invested" in portfolio_html and "32 240.41" in portfolio_html
    assert "Sector breakdown" in portfolio_html
    assert "Position weights" in portfolio_html
    for header in (
        "Symbol",
        "Sector",
        "Quantity",
        "Purchase Price",
        "Total Invested",
        "Purchase Date",
        "Status",
    ):
        assert f">{header}</th>" in portfolio_html
    assert ">Valid</span>" in portfolio_html
    assert "Import Portfolio" in _button_labels(at)
    assert "Upload JSON" in _button_labels(at)
    assert "Add Asset" in _button_labels(at)
    add_asset = next(b for b in at.button if b.key == "portfolio_add_asset")
    assert add_asset.disabled is True
    assert "Manual asset entry is not available" in portfolio_html
    assert "No validation issues" in portfolio_html
    assert "Calculation assumptions" in _all_rendered_text(at)
    assert any(d.label == "Download sample JSON" for d in at.get("download_button"))

    # Passage en mode import : l'uploader remplace l'aperçu.
    at.radio(key="source_selector").set_value("upload").run()
    assert not at.exception
    assert "Validation preview" not in _html(at)
    uploader = at.file_uploader(key="portfolio_uploader")
    assert uploader is not None

    # JSON invalide : erreur explicite, aucun aperçu ni métrique inventée.
    uploader.upload("bad file.json", b"{not valid json", "application/json")
    at.run()
    assert not at.exception
    invalid_html = _html(at)
    assert "bad_file.json" in invalid_html
    assert "Invalid JSON file" in invalid_html
    assert "Invalid JSON (line 1" in invalid_html
    assert "JSON not parsed" in invalid_html
    assert "Validation preview" not in invalid_html
    assert "download_sample_portfolio" not in [b.key for b in at.button]

    # Suppression du fichier : dialogue de confirmation, puis état vidé.
    at.button(key="remove_upload_portfolio").click().run()
    assert not at.exception
    assert "remove_upload_portfolio" in [b.key for b in at.button]
    assert "confirm_remove_upload" in [b.key for b in at.button]
    assert at.session_state["pa_portfolio"]["upload_bytes"] is not None
    # Annulation : le fichier reste chargé.
    at.button(key="cancel_remove_upload").click().run()
    assert not at.exception
    assert at.session_state["pa_portfolio"]["upload_bytes"] is not None
    assert "confirm_remove_upload" not in [b.key for b in at.button]
    assert "Validation preview" not in _html(at)
    # Confirmation : l'uploader réapparaît, l'état est vidé.
    at.button(key="remove_upload_portfolio").click().run()
    at.button(key="confirm_remove_upload").click().run()
    assert not at.exception
    assert at.session_state["pa_portfolio"]["upload_bytes"] is None
    assert at.file_uploader(key="portfolio_uploader") is not None
    assert "Validation preview" not in _html(at)

    # Import d'un fichier valide au nom hostile : nom assaini et aperçu réel.
    rows = [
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
    payload = json.dumps(rows).encode("utf-8")
    at.file_uploader(key="portfolio_uploader").upload(
        "..\\..\\Mon Portefeuille (v2).json", payload, "application/json"
    )
    at.run()
    assert not at.exception
    valid_html = _html(at)
    assert "Mon_Portefeuille_v2.json" in valid_html
    assert "..\\..\\Mon Portefeuille" not in valid_html
    assert "Uploaded file" in valid_html and "2 entries" in valid_html
    assert "Validated" in valid_html
    assert "Validation preview" in valid_html
    assert "2 / 2" in valid_html
    assert "3 500.00" in valid_html
    assert any("Raw import preview" in str(e.label) for e in at.expander)
    assert len(at.dataframe) == 1  # aperçu tabulaire des lignes brutes importées

    # L'état importé persiste à travers les pages et réalimente le widget radio.
    _goto(at, "Overview")
    overview_html = _html(at)
    assert "Mon_Portefeuille_v2.json" in overview_html
    assert "3 500.00" in overview_html
    assert "2" in overview_html
    assert "Technology" in overview_html

    _goto(at, "Portfolio")
    assert at.radio(key="source_selector").value == "upload"
    assert "Mon_Portefeuille_v2.json" in _html(at)

    # Retour à l'exemple intégré.
    at.radio(key="source_selector").set_value("sample").run()
    assert not at.exception
    assert "Validation preview" in _html(at)
    assert "32 240.41" in _html(at)
    assert "8 / 8" in _html(at)


# ---------------------------------------------------------------------------
# Exécution réelle (workflow simulé hors réseau) et résultats
# ---------------------------------------------------------------------------


def test_full_workflow_run_results_report_library_and_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _use_settings(monkeypatch, settings)
    real_create = graph_workflow_module.create_default_workflow
    captured: dict[str, Any] = {}
    tool = FakeTavilyTool(_unique_handler)
    llm = FakeLLM(
        by_schema={
            SearchSynthesis: [make_search_synthesis(source_ids=["S1", "S8"])],
            ReportDraft: [
                make_report_draft(cited="[S1]", evidence_refs=["F1", "S1"])
            ],
        }
    )
    monkeypatch.setattr(
        graph_workflow_module,
        "create_default_workflow",
        _workflow_factory(real_create, tmp_path, llm=llm, tool=tool, captured=captured),
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    _goto(at, "Analysis")
    run_button = at.button(key="analysis_run")
    assert run_button.disabled is False
    run_button.click().run()

    assert not at.exception, [str(e.value) for e in at.exception]
    assert captured["options"]["search_enabled"] is True
    assert captured["options"]["language"] == "fr"
    assert captured["options"]["max_steps"] == settings.max_supervisor_steps

    state = at.session_state["workflow_result"]
    assert state["status"] == "partial"  # 2 symboles non couverts par 8 requêtes
    assert state["portfolio"].source_path == "data/sample_portfolio.json"
    assert state["report"].validation_passed is True
    assert state["report"].export_status == "complete"
    assert state["search"].status == "partial"
    assert len(tool.calls) == 8
    meta = at.session_state["workflow_result_meta"]
    assert meta["source"] == SAMPLE_PORTFOLIO_LABEL
    assert meta["language"] == "fr"
    assert meta["search_enabled"] is True
    assert meta["max_steps"] == settings.max_supervisor_steps

    # Statut de streaming finalisé.
    assert len(at.status) == 1
    assert at.status[0].state == "complete"
    assert at.status[0].label.startswith("Run finished — ")
    assert "5 step(s)" in at.status[0].label
    live_md = _markdown(at)
    assert "Live execution journal" in live_md
    assert "Step 1 — Team Supervisor" in live_md
    assert "Run finished" not in live_md

    # Diagramme, timeline et résultats.
    response_html = _html(at)
    assert "conditional routing" in response_html
    assert "finalize → END" in response_html
    assert "Every worker returned to the Supervisor" in response_html
    assert "Team Supervisor" in response_html
    assert "Read Portfolio Agent" in response_html
    assert "Search Agent" in response_html
    assert "Document Writer Agent" in response_html
    assert "Partial" in response_html  # statut réel de la recherche/rapport
    assert "Analysis completed with limitations" in response_html
    assert "Rapport validé (FR, 1 tentative(s) de rédaction)." in response_html
    assert "pa-chip" in response_html
    for expected_chip in (
        "Source",
        "Language",
        "Mode",
        "Web search",
        "Max steps",
        "Report",
        "Validated",
        "Export",
        "Complete",
    ):
        assert expected_chip in response_html

    # Six cartes KPI compactes avec des données réelles uniquement.
    assert response_html.count('class="pa-kpi"') == 6
    for label in (
        "Status",
        "Valid rows",
        "Acquisition cost",
        "Findings",
        "Web sources",
        "Steps",
    ):
        assert f'class="pa-kpi-label">{label}</span>' in response_html
    assert "8 / 8" in response_html
    assert "32 240.41" in response_html
    assert f"{state['step_count']} / {state['max_steps']}" in response_html

    # Onglets de résultats (tous rendus dans l'arbre AppTest).
    assert [tab.label for tab in at.tabs] == [
        "Analysis findings",
        "Web research",
        "Supervision & trace",
        "Data quality",
    ]
    assert "Internal findings" in response_html
    assert "Unavailable metrics" in response_html
    assert "Cited market claims" in response_html
    assert "Source registry" in response_html
    assert "Supervisor decisions" in response_html
    assert "Execution journal" in response_html
    assert "Report validation" in response_html

    # Overview : section Recent Analysis alimentée par le résultat réel de session.
    _goto(at, "Overview")
    overview_html = _html(at)
    assert "Recent Analysis" in overview_html
    assert "Last execution outcome" in overview_html
    assert "No recent analysis" not in overview_html
    assert "View results" in _button_labels(at)
    assert "View report" in _button_labels(at)
    assert "data/sample_portfolio.json" in overview_html
    at.button(key="overview_view_results").click().run()
    assert not at.exception
    assert at.radio(key="nav_page").value == "Analysis"

    # Accès au rapport depuis les résultats : navigation + aperçu + téléchargements.
    view_button = at.button(key="analysis_view_report")
    assert view_button.disabled is False
    view_button.click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.radio(key="nav_page").value == "Reports"
    report_id = state["report"].report_id
    assert at.radio(key="report_list").value == report_id

    reports_html = _html(at)
    assert "Report preview" in reports_html
    assert "Report library" in reports_html
    assert "Validation" in reports_html and "Passed" in reports_html
    assert "Export" in reports_html and "Complete" in reports_html
    preview_md = _markdown(at)
    assert "## 1. Introduction on Market Landscape" in preview_md
    assert "## 7. References" in preview_md
    assert "### Sources externes" in preview_md
    download_labels = [d.label for d in at.get("download_button")]
    assert "Download Markdown" in download_labels
    assert "Download PDF" in download_labels
    assert download_labels.index("Download PDF") < download_labels.index(
        "Download Markdown"
    )
    session_options = list(at.radio(key="report_list").options)
    assert any("· Validated\n" in option for option in session_options if option)
    assert all(len(option.split("\n")) == 3 for option in session_options)
    for download in at.get("download_button"):
        assert not getattr(download, "disabled", False)

    exported = sorted((tmp_path / "reports").glob("*"))
    assert len(exported) == 2
    assert {path.suffix for path in exported} == {".md", ".pdf"}

    # Retour à Analysis : effacement du résultat de session (rapport sur disque conservé).
    _goto(at, "Analysis")
    assert "Analysis completed with limitations" in _html(at)
    assert "Run History" in _html(at)
    # Le dialogue s'ouvre sans effacer ; l'annulation conserve le résultat.
    at.button(key="analysis_clear_result").click().run()
    assert not at.exception
    assert "confirm_clear_result" in [b.key for b in at.button]
    assert "workflow_result" in at.session_state
    at.button(key="cancel_clear_result").click().run()
    assert not at.exception
    assert "workflow_result" in at.session_state
    assert "confirm_clear_result" not in [b.key for b in at.button]
    # Confirmation : le résultat de session est effacé, l'historique est conservé.
    at.button(key="analysis_clear_result").click().run()
    at.button(key="confirm_clear_result").click().run()
    assert not at.exception
    assert "workflow_result" not in at.session_state
    assert "workflow_result_meta" not in at.session_state
    after_clear = _html(at)
    assert "No analysis results yet" in after_clear
    assert "Analysis completed with limitations" not in after_clear
    assert "analysis_view_report" not in [b.key for b in at.button]
    assert "Run History" in after_clear
    history = at.session_state["pa_run_history"]
    assert len(history) == 1
    assert history[0]["status"] == state["status"]
    assert history[0]["report_id"] == report_id
    assert history[0]["report_validated"] is True
    assert history[0]["step_count"] == state["step_count"]
    assert report_id in after_clear

    # Le rapport exporté reste dans la bibliothèque locale (sans statuts de session).
    _goto(at, "Reports")
    assert at.radio(key="report_list").value == report_id
    assert "Report preview" in _html(at)
    assert "## 7. References" in _markdown(at)

    # Aucun arbitrage superviseur nécessaire ; un seul appel synthèse + rapport.
    assert llm.calls_for(SupervisorDecision) == []
    assert len(llm.calls_for(SearchSynthesis)) == 1
    assert len(llm.calls_for(ReportDraft)) == 1


def test_portfolio_only_mode_in_english_via_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _use_settings(monkeypatch, settings)
    real_create = graph_workflow_module.create_default_workflow
    captured: dict[str, Any] = {}
    tool = FakeTavilyTool(_unique_handler)
    llm = FakeLLM(
        by_schema={
            ReportDraft: [make_english_report_draft(cited="", evidence_refs=["F1"])]
        }
    )
    monkeypatch.setattr(
        graph_workflow_module,
        "create_default_workflow",
        _workflow_factory(real_create, tmp_path, llm=llm, tool=tool, captured=captured),
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    _goto(at, "Settings")
    assert at.selectbox(key="setting_language").value == "fr"
    assert at.toggle(key="setting_search").value is True

    at.selectbox(key="setting_language").set_value("en").run()
    assert not at.exception
    at.toggle(key="setting_search").set_value(False).run()
    assert not at.exception
    prefs = at.session_state["pa_prefs"]
    assert prefs["language"] == "en"
    assert prefs["search_enabled"] is False
    settings_html = _html(at)
    assert "Portfolio-only mode" in settings_html
    assert "Disabled" in settings_html  # recherche web désactivée dans les intégrations

    _goto(at, "Analysis")
    analysis_html = _html(at)
    assert "EN" in analysis_html
    assert "Disabled" in analysis_html  # méta « Web search » + pastille Search Agent
    at.button(key="analysis_run").click().run()
    assert not at.exception, [str(e.value) for e in at.exception]

    assert captured["options"]["search_enabled"] is False
    assert captured["options"]["language"] == "en"
    state = at.session_state["workflow_result"]
    assert state["status"] in ("completed", "partial")
    assert state["search"] is None
    assert state["report"].language == "en"
    assert state["report"].cited_source_ids == []
    assert tool.calls == []
    assert llm.calls_for(SearchSynthesis) == []

    results_html = _html(at)
    assert "Analysis completed" in results_html
    assert "Rapport validé (EN, 1 tentative(s) de rédaction)." in results_html
    assert "No web research for this run" in results_html
    assert "Portfolio only" in results_html

    # Le rapport anglais est consultable et téléchargeable depuis Reports.
    at.button(key="analysis_view_report").click().run()
    assert not at.exception
    preview_md = _markdown(at)
    assert "## 1. Introduction on Market Landscape" in preview_md
    assert "### External sources" in preview_md
    assert "No external sources were used in this report." in preview_md
    assert "### Internal sources" in preview_md
    download_labels = [d.label for d in at.get("download_button")]
    assert "Download Markdown" in download_labels
    assert "Download PDF" in download_labels

    # Les préférences persistent lorsqu'on quitte puis retrouve la page Settings.
    _goto(at, "Settings")
    assert at.selectbox(key="setting_language").value == "en"
    assert at.toggle(key="setting_search").value is False


# ---------------------------------------------------------------------------
# Streaming : helpers de fusion / formatage
# ---------------------------------------------------------------------------


def test_merge_stream_update_accumulates_reducers_and_overwrites_scalars() -> None:
    merged = _merge_stream_update(
        {},
        {
            "supervisor": {
                "trace": ["a"],
                "errors": ["e1"],
                "supervisor_history": [{"step": 1}],
                "step_count": 1,
                "status": "pending",
            }
        },
    )
    merged = _merge_stream_update(
        merged,
        {
            "read_portfolio": {
                "trace": ["b"],
                "errors": [],
                "step_count": 1,
                "portfolio": "P",
            }
        },
    )
    merged = _merge_stream_update(
        merged,
        {
            "finalize": {
                "trace": ["c"],
                "errors": ["e2"],
                "supervisor_history": [{"step": 2}],
                "status": "completed",
                "final_summary": "ok",
            }
        },
    )

    assert merged["trace"] == ["a", "b", "c"]
    assert merged["errors"] == ["e1", "e2"]
    assert merged["supervisor_history"] == [{"step": 1}, {"step": 2}]
    assert merged["step_count"] == 1
    assert merged["status"] == "completed"
    assert merged["final_summary"] == "ok"
    assert merged["portfolio"] == "P"

    # Les mises à jour non conformes sont ignorées sans lever.
    assert _merge_stream_update(merged, {"finalize": None}) == merged
    assert _merge_stream_update(merged, {}) == merged


def test_format_live_trace_handles_empty_and_truncates_long_summary() -> None:
    assert "Starting" in _format_live_trace({})

    event = TraceEvent(
        step=1,
        node="supervisor",
        action="read_portfolio",
        summary="x" * 400,
        at=FIXED_NOW,
    )
    rendered = _format_live_trace({"trace": [event]})
    assert "Step 1 — Team Supervisor" in rendered
    assert "x" * 277 + "…" in rendered
    assert "x" * 278 not in rendered
    assert "Supervision & trace" in rendered
    assert "📊" not in rendered and "🧭" not in rendered


# ---------------------------------------------------------------------------
# Streaming : exécution réelle dans l'application
# ---------------------------------------------------------------------------


def test_app_streaming_shows_live_status_and_completed_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _use_settings(monkeypatch, settings)
    real_create = graph_workflow_module.create_default_workflow
    captured: dict[str, Any] = {}
    llm = FakeLLM(by_schema={ReportDraft: [_draft_without_external()]})
    monkeypatch.setattr(
        graph_workflow_module,
        "create_default_workflow",
        _workflow_factory(real_create, tmp_path, llm=llm, captured=captured),
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    _goto(at, "Settings")
    at.toggle(key="setting_search").set_value(False).run()
    _goto(at, "Analysis")
    at.button(key="analysis_run").click().run()

    assert not at.exception
    assert captured["options"]["search_enabled"] is False
    assert captured["options"]["language"] == "fr"
    assert captured["options"]["max_steps"] == settings.max_supervisor_steps

    # 4 étapes, 8 événements (supervisor + worker pour chacune des 4 étapes).
    assert len(at.status) == 1
    assert at.status[0].state == "complete"
    assert at.status[0].label == "Run finished — 8 event(s), 4 step(s)"
    live_text = _markdown(at)
    assert "Live execution journal" in live_text
    assert "Step 4 — Finalize" in live_text
    assert "Live execution journal" in _html(at) or "Run finished" in _statuses(at)

    state = at.session_state["workflow_result"]
    # L'état reconstruit par streaming contient bien tous les champs du graphe.
    assert state["status"] in ("completed", "partial")
    assert state["search_enabled"] is False
    assert state["language"] == "fr"
    assert state["max_steps"] == settings.max_supervisor_steps
    assert state["search"] is None
    assert len(state["trace"]) == 8
    assert [entry["action"] for entry in state["supervisor_history"]] == [
        "read_portfolio",
        "compute_analysis",
        "write_report",
        "finalize",
    ]
    assert state["report"].validation_passed is True
    assert state["report"].export_status == "complete"


def test_app_without_tavily_key_degrades_to_partial_report_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, tavily=False)
    _use_settings(monkeypatch, settings)
    real_create = graph_workflow_module.create_default_workflow
    captured: dict[str, Any] = {}
    llm = FakeLLM(by_schema={ReportDraft: [_draft_without_external()]})
    monkeypatch.setattr(
        graph_workflow_module,
        "create_default_workflow",
        _workflow_factory(
            real_create,
            tmp_path,
            llm=llm,
            omit_tavily=True,
            captured=captured,
        ),
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    _goto(at, "Analysis")
    run_button = at.button(key="analysis_run")
    assert run_button.disabled is False  # Gemini présent, Tavily absent toléré
    assert "Tavily API key missing" in _html(at)

    run_button.click().run()
    assert not at.exception

    state = at.session_state["workflow_result"]
    assert state["status"] == "partial"
    assert state["portfolio"].status == "complete"
    search = state["search"]
    assert search.status == "failed"
    assert search.retryable_failure is False
    assert search.sources == []
    assert search.queries_executed == 0
    assert all("Clé Tavily absente" in f.error for f in search.queries_failed)
    assert all(f.retryable is False for f in search.queries_failed)
    report = state["report"]
    assert report.validation_passed is True
    assert report.export_status == "complete"
    assert report.cited_source_ids == []
    assert "Recherche en échec (tentative 1" in "\n".join(state["errors"])

    html = _html(at)
    assert "Analysis completed with limitations" in html
    assert "recherche web : failed" in html
    assert "Contexte de marché incomplet" in html
    assert "Web research" in html and "Failed" in html
    assert "Search failed" in html
    # Un seul arbitrage superviseur nécessaire : dégradation déterministe.
    assert llm.calls_for(SupervisorDecision) == []
    assert len(llm.calls_for(ReportDraft)) == 1


def test_app_uploaded_portfolio_is_sanitized_and_temp_file_cleaned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _use_settings(monkeypatch, settings)
    real_create = graph_workflow_module.create_default_workflow
    llm = FakeLLM(by_schema={ReportDraft: [_draft_without_external()]})
    monkeypatch.setattr(
        graph_workflow_module,
        "create_default_workflow",
        _workflow_factory(real_create, tmp_path, llm=llm),
    )

    created_dirs: list[Path] = []
    real_mkdtemp = upload_service_module.tempfile.mkdtemp

    def tracking_mkdtemp(*args: Any, **kwargs: Any) -> str:
        created = Path(real_mkdtemp(*args, **kwargs))
        created_dirs.append(created)
        return str(created)

    monkeypatch.setattr(upload_service_module.tempfile, "mkdtemp", tracking_mkdtemp)

    rows = [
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
    payload = json.dumps(rows).encode("utf-8")

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    _goto(at, "Settings")
    at.toggle(key="setting_search").set_value(False).run()  # mode portefeuille seul
    _goto(at, "Portfolio")
    at.radio(key="source_selector").set_value("upload").run()
    at.file_uploader(key="portfolio_uploader").upload(
        "..\\..\\Mon Portefeuille (v2).json", payload, "application/json"
    )
    at.run()
    assert not at.exception
    assert "Mon_Portefeuille_v2.json" in _html(at)
    assert "2 entries" in _html(at)

    _goto(at, "Analysis")
    at.button(key="analysis_run").click().run()
    assert not at.exception

    assert created_dirs, "un dossier temporaire dédié doit être créé"
    assert all(not directory.exists() for directory in created_dirs)
    state = at.session_state["workflow_result"]
    assert state["status"] in ("completed", "partial")
    # Le libellé affiché est assaini et aucun chemin temporaire ne fuit.
    assert state["portfolio"].source_path == "Mon_Portefeuille_v2.json"
    assert (
        at.session_state["workflow_result_meta"]["source"]
        == "Mon_Portefeuille_v2.json"
    )
    report = state["report"]
    assert report.validation_passed is True
    assert "Mon_Portefeuille_v2.json" in report.markdown
    assert "..\\..\\Mon Portefeuille" not in report.markdown
    assert str(created_dirs[0]) not in report.markdown
    assert str(tmp_path) not in report.markdown
    exported = sorted((tmp_path / "reports").glob("*"))
    assert {path.suffix for path in exported} == {".md", ".pdf"}
    displayed = _html(at)
    assert "Mon_Portefeuille_v2.json" in displayed
    assert str(created_dirs[0]) not in displayed


def test_app_shows_streaming_error_status_when_workflow_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _use_settings(monkeypatch, settings)

    class _FailingWorkflow:
        def stream(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ARG002
            yield {
                "supervisor": {
                    "step_count": 1,
                    "supervisor_history": [
                        {
                            "step": 1,
                            "action": "read_portfolio",
                            "reason": "test",
                            "instructions": "",
                        }
                    ],
                    "trace": [
                        TraceEvent(
                            step=1,
                            node="supervisor",
                            action="read_portfolio",
                            summary="Décision : read_portfolio — test",
                            at=FIXED_NOW,
                        )
                    ],
                }
            }
            raise RuntimeError("panne simulée")

    monkeypatch.setattr(
        graph_workflow_module,
        "create_default_workflow",
        lambda *args, **kwargs: _FailingWorkflow(),
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    _goto(at, "Analysis")
    at.button(key="analysis_run").click().run()

    assert not at.exception
    html = _html(at)
    assert "Unexpected execution error" in html
    assert "RuntimeError: panne simulée" in html
    assert len(at.status) == 1
    assert at.status[0].state == "error"
    assert at.status[0].label == "Run interrupted by an error"
    assert "workflow_result" not in at.session_state
    assert "No analysis results yet" in html
    assert "analysis_view_report" not in [b.key for b in at.button]
    # La trace réellement reçue avant l'erreur reste visible dans le journal live.
    assert "Step 1 — Team Supervisor" in _markdown(at)


def test_app_shows_configuration_error_when_workflow_creation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _use_settings(monkeypatch, settings)

    def failing_create(*args: Any, **kwargs: Any) -> Any:  # noqa: ARG001
        raise ConfigurationError("Clé Gemini invalide.")

    monkeypatch.setattr(
        graph_workflow_module, "create_default_workflow", failing_create
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    _goto(at, "Analysis")
    at.button(key="analysis_run").click().run()

    assert not at.exception
    html = _html(at)
    assert "Configuration error" in html
    assert "Clé Gemini invalide." in html
    assert "workflow_result" not in at.session_state
    assert len(at.status) == 0
    assert "No analysis results yet" in html
    # La tentative réelle en échec est consignée dans l'historique de session.
    history = at.session_state["pa_run_history"]
    assert len(history) == 1
    assert history[0]["status"] == "failed"
    assert history[0]["report_id"] is None
    assert "Configuration error" in history[0]["final_summary"]
    assert "Clé Gemini invalide." in history[0]["final_summary"]
    assert "Run History" in html
    assert "No runs recorded yet" not in html


# ---------------------------------------------------------------------------
# Page Settings : intégrations, préférences persistantes, rechargement
# ---------------------------------------------------------------------------


def test_settings_page_statuses_persistence_and_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, gemini=True, tavily=False)
    holder = _use_settings(monkeypatch, settings)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    _goto(at, "Settings")

    html = _html(at)
    for heading in (
        "AI Configuration",
        "Gemini API",
        "Tavily API",
        "Model Configuration",
        "Report Preferences",
        "Workflow Settings",
    ):
        assert heading in html
    assert _integration_status(at, "Gemini API") == "Connected"
    assert _integration_status(at, "Tavily API") == "Disconnected"
    assert "GEMINI_API_KEY" in html and "TAVILY_API_KEY" in html
    assert settings.gemini_model in html
    assert "Reports directory" in html
    assert "Temperature" in html and "Max output tokens" in html
    assert "Maximum Supervisor steps" in at.slider(key="setting_max_steps").label

    # Aucune valeur secrète n'apparaît nulle part dans le rendu.
    rendered = _all_rendered_text(at)
    assert "fake-gemini-key" not in rendered
    assert "fake-tavily-key" not in rendered
    assert "fake-gemini-key" not in html and "fake-tavily-key" not in html

    # Valeurs par défaut des widgets.
    assert at.selectbox(key="setting_language").value == "fr"
    assert at.toggle(key="setting_search").value is True
    assert at.slider(key="setting_max_steps").value == settings.max_supervisor_steps
    assert at.text_area(key="setting_user_request").value == DEFAULT_USER_REQUEST
    assert at.session_state["pa_prefs"] == {
        "language": "fr",
        "search_enabled": True,
        "max_steps": settings.max_supervisor_steps,
        "user_request": DEFAULT_USER_REQUEST,
    }

    # Modification des préférences puis navigation : elles persistent.
    at.selectbox(key="setting_language").set_value("en").run()
    at.toggle(key="setting_search").set_value(False).run()
    at.slider(key="setting_max_steps").set_value(17).run()
    at.text_area(key="setting_user_request").set_value("Focus on concentration").run()
    assert not at.exception
    prefs = at.session_state["pa_prefs"]
    assert prefs == {
        "language": "en",
        "search_enabled": False,
        "max_steps": 17,
        "user_request": "Focus on concentration",
    }
    updated_html = _html(at)
    assert "Disabled" in updated_html  # recherche web désactivée
    assert "Portfolio-only mode" in updated_html

    _goto(at, "Overview")
    _goto(at, "Settings")
    assert at.selectbox(key="setting_language").value == "en"
    assert at.toggle(key="setting_search").value is False
    assert at.slider(key="setting_max_steps").value == 17
    assert at.text_area(key="setting_user_request").value == "Focus on concentration"

    # Rechargement de la configuration : nouvelles valeurs d'environnement,
    # préférences de session conservées.
    reloaded_settings = _settings(
        tmp_path, gemini=False, tavily=True, model="gemini-reloaded-model"
    )
    holder["settings"] = reloaded_settings
    at.button(key="settings_reload_config").click().run()
    assert not at.exception
    assert holder["cleared"] == 1
    reloaded_html = _html(at)
    assert "gemini-reloaded-model" in reloaded_html
    assert _integration_status(at, "Gemini API") == "Disconnected"
    assert _integration_status(at, "Tavily API") == "Connected"
    assert at.session_state["pa_prefs"]["language"] == "en"
    assert at.selectbox(key="setting_language").value == "en"
    assert at.toggle(key="setting_search").value is False
    assert at.slider(key="setting_max_steps").value == 17

    # Remise à zéro des préférences : dialogue de confirmation puis défauts locaux.
    at.button(key="settings_reset_preferences").click().run()
    assert not at.exception
    assert "confirm_reset_preferences" in [b.key for b in at.button]
    assert at.session_state["pa_prefs"]["language"] == "en"
    at.button(key="cancel_reset_preferences").click().run()
    assert not at.exception
    assert "confirm_reset_preferences" not in [b.key for b in at.button]
    assert at.session_state["pa_prefs"]["language"] == "en"
    at.button(key="settings_reset_preferences").click().run()
    at.button(key="confirm_reset_preferences").click().run()
    assert not at.exception
    assert at.session_state["pa_prefs"] == {
        "language": reloaded_settings.report_language,
        "search_enabled": True,
        "max_steps": reloaded_settings.max_supervisor_steps,
        "user_request": DEFAULT_USER_REQUEST,
    }
    assert at.selectbox(key="setting_language").value == "fr"
    assert at.toggle(key="setting_search").value is True
    assert at.slider(key="setting_max_steps").value == reloaded_settings.max_supervisor_steps
    assert at.text_area(key="setting_user_request").value == DEFAULT_USER_REQUEST
    reset_html = _html(at)
    assert "Preferences reset" in reset_html
    assert "Preferences were reset to the local configuration defaults." in reset_html
    # Le message de confirmation n'est affiché qu'une fois.
    at.run()
    assert not at.exception
    assert "Preferences were reset to the local configuration defaults." not in _html(at)


def test_run_analysis_from_overview_with_uploaded_portfolio_focuses_new_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _use_settings(monkeypatch, settings)

    # Un rapport précédent existe déjà sur disque (issu du sample).
    old_id = "report_20261218_100000_00001111"
    reports_dir = settings.report_output_path
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{old_id}.md").write_text(
        "# Portfolio Analysis Report\n\n"
        "**Generated on:** 2026-12-18 10:00 UTC\n"
        "**Language:** FR\n\n"
        "### Internal sources\n\n"
        "- Portfolio file: data/sample_portfolio.json\n",
        encoding="utf-8",
    )

    real_create = graph_workflow_module.create_default_workflow
    captured: dict[str, Any] = {}
    tool = FakeTavilyTool(_unique_handler)
    llm = FakeLLM(by_schema={ReportDraft: [_draft_without_external()]})
    base_factory = _workflow_factory(
        real_create, tmp_path, llm=llm, tool=tool, captured=captured
    )

    seen_labels: list[str | None] = []
    seen_execution_ids: list[str | None] = []

    def build_workflow(
        cfg: Settings,
        *,
        search_enabled: bool = True,
        language: str = "fr",
        max_steps: int = 12,
    ) -> PortfolioWorkflow:
        wf = base_factory(
            cfg,
            search_enabled=search_enabled,
            language=language,
            max_steps=max_steps,
        )
        original_stream = wf.stream

        def wrapped_stream(portfolio_path: Any, **kwargs: Any) -> Any:
            seen_labels.append(kwargs.get("portfolio_label"))
            seen_execution_ids.append(kwargs.get("execution_id"))
            return original_stream(portfolio_path, **kwargs)

        wf.stream = wrapped_stream  # type: ignore[method-assign]
        return wf

    monkeypatch.setattr(
        graph_workflow_module, "create_default_workflow", build_workflow
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()

    # L'utilisateur consulte d'abord Reports (sélectionnant l'ancien rapport).
    _goto(at, "Reports")
    assert at.radio(key="report_list").value == old_id
    at.session_state["pa_selected_report"] = old_id

    # Il importe un nouveau portefeuille JSON, vérifie Overview, puis clique
    # directement sur « Run Analysis » depuis Overview.
    custom_payload = json.dumps(
        [
            {
                "symbol": "NVDA",
                "sector": "Semiconductors",
                "quantity": 10,
                "purchase_price": 120.0,
                "total_invested": 1200.0,
                "purchase_date": "2024-02-15",
            },
            {
                "symbol": "JPM",
                "sector": "Financials",
                "quantity": 8,
                "purchase_price": 150.0,
                "total_invested": 1200.0,
                "purchase_date": "2024-03-01",
            },
        ]
    ).encode("utf-8")
    at.session_state["pa_portfolio"] = {
        "mode": "upload",
        "upload_bytes": custom_payload,
        "upload_name": "custom_tech.json",
    }
    _goto(at, "Overview")
    assert "custom_tech.json" in _html(at)
    assert "NVDA" in _html(at)

    at.button(key="overview_run_analysis").click().run()
    assert not at.exception
    assert at.radio(key="nav_page").value == "Analysis"

    # Le workflow a bien été exécuté avec le portefeuille importé et un execution_id.
    assert seen_labels == ["custom_tech.json"]
    assert len(seen_execution_ids) == 1 and seen_execution_ids[0]
    exec_id = seen_execution_ids[0]

    state = at.session_state["workflow_result"]
    meta = at.session_state["workflow_result_meta"]
    assert state["status"] in ("completed", "partial")
    assert state["portfolio"].source_path == "custom_tech.json"
    assert meta["execution_id"] == exec_id
    assert meta["source"] == "custom_tech.json"

    report = state["report"]
    assert report.portfolio_name == "custom_tech.json"
    assert report.execution_id == exec_id
    assert report.report_id != old_id

    history = at.session_state["pa_run_history"]
    assert len(history) == 1
    assert history[0]["run_id"] == exec_id
    assert history[0]["source"] == "custom_tech.json"
    assert history[0]["report_id"] == report.report_id

    # Sur Reports, le nouveau rapport est automatiquement sélectionné et l'ancien
    # reste disponible dans la bibliothèque.
    _goto(at, "Reports")
    assert at.radio(key="report_list").value == report.report_id
    assert len(at.radio(key="report_list").options) == 2
    assert any(
        "data/sample_portfolio.json" in opt
        for opt in at.radio(key="report_list").options
    )
    assert "custom_tech.json" in _html(at)
