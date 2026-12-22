"""Tests du lanceur en ligne de commande (Phase 7), sans appel réseau."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from config import ConfigurationError, Settings
from graph.state import DEFAULT_USER_REQUEST, TraceEvent
from scripts import run_workflow as cli
from tests.helpers import FIXED_NOW


def _settings(tmp_path: Path, *, gemini: bool = True) -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="fake-gemini-key" if gemini else None,
        google_api_key=None,
        tavily_api_key="fake-tavily-key" if gemini else None,
        report_output_dir=tmp_path / "reports",
    )


class _FakeWorkflow:
    def __init__(self, updates: list[dict[str, Any]]) -> None:
        self.updates = updates
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def stream(self, portfolio_path: Any, **kwargs: Any) -> Any:
        self.calls.append((str(portfolio_path), kwargs))
        yield from self.updates


def _final_update(
    *,
    status: str = "completed",
    report: Any = None,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "finalize": {
            "status": status,
            "final_summary": (
                "Rapport validé (FR, 1 tentative(s) de rédaction)."
                if status in ("completed", "partial")
                else "Échec : le rapport n'a pas passé l'étape de validation."
            ),
            "trace": [
                TraceEvent(
                    step=5,
                    node="finalize",
                    summary="Finalisation du workflow.",
                    at=FIXED_NOW,
                )
            ],
            "errors": errors or [],
            "portfolio": SimpleNamespace(
                valid_rows=8, total_rows=8, total_invested=32240.41
            ),
            "report": report,
        }
    }


def test_parser_defaults_and_options() -> None:
    parser = cli.build_parser()
    defaults = parser.parse_args([])
    assert defaults.portfolio == "data/sample_portfolio.json"
    assert defaults.language is None
    assert defaults.no_search is False
    assert defaults.max_steps is None
    assert defaults.output_dir is None
    assert defaults.request is None

    custom = parser.parse_args(
        [
            "--portfolio",
            "mon.json",
            "--language",
            "en",
            "--no-search",
            "--max-steps",
            "7",
            "--output-dir",
            "sorties",
            "--request",
            "Priorité aux risques",
        ]
    )
    assert custom.portfolio == "mon.json"
    assert custom.language == "en"
    assert custom.no_search is True
    assert custom.max_steps == 7
    assert custom.output_dir == "sorties"
    assert custom.request == "Priorité aux risques"


def test_main_requires_gemini_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: _settings(tmp_path, gemini=False))

    code = cli.main([])

    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert "clé Gemini absente" in captured.err
    assert "GEMINI_API_KEY" in captured.err


def test_main_streams_trace_and_prints_report_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: _settings(tmp_path))
    portfolio_path = tmp_path / "portefeuille.json"
    portfolio_path.write_text("[]", encoding="utf-8")
    report = SimpleNamespace(
        report_id="report_test",
        validation_passed=True,
        export_status="complete",
        markdown_path="reports/report_test.md",
        pdf_path="reports/report_test.pdf",
        cited_source_ids=["S1", "S2"],
    )
    workflow = _FakeWorkflow(
        [
            {
                "supervisor": {
                    "trace": [
                        TraceEvent(
                            step=1,
                            node="supervisor",
                            action="read_portfolio",
                            summary="Décision : read_portfolio — première étape.",
                            at=FIXED_NOW,
                        )
                    ],
                    "errors": [],
                }
            },
            {"read_portfolio": {"trace": [], "errors": ["incident mineur"]}},
            _final_update(report=report),
        ]
    )
    captured_factory: dict[str, Any] = {}

    def fake_create(settings_arg: Settings, **kwargs: Any) -> _FakeWorkflow:
        captured_factory["settings"] = settings_arg
        captured_factory["kwargs"] = kwargs
        return workflow

    monkeypatch.setattr(cli, "create_default_workflow", fake_create)

    code = cli.main(["--portfolio", str(portfolio_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert f"Portefeuille : {portfolio_path}" in out
    assert "Mode : avec recherche Tavily | Langue : fr" in out
    assert "--- Trace du graphe ---" in out
    assert "[étape 1] supervisor : Décision : read_portfolio — première étape." in out
    assert "[étape 5] finalize : Finalisation du workflow." in out
    assert "--- Résultat ---" in out
    assert "Statut : completed" in out
    assert "Rapport validé (FR, 1 tentative(s) de rédaction)." in out
    assert "Portefeuille : 8/8 ligne(s) valide(s), coût d'acquisition 32240.41" in out
    assert "Rapport : report_test | validation : OK | export : complete" in out
    assert "Markdown : reports/report_test.md" in out
    assert "PDF : reports/report_test.pdf" in out
    assert "Sources externes citées : S1, S2" in out
    assert "Incidents journalisés (1) :" in out
    assert "- incident mineur" in out

    # Valeurs par défaut transmises au workflow et au graphe.
    assert captured_factory["kwargs"] == {
        "search_enabled": True,
        "language": None,
        "max_steps": None,
        "output_dir": None,
    }
    assert len(workflow.calls) == 1
    called_path, call_kwargs = workflow.calls[0]
    assert called_path == str(portfolio_path)
    assert call_kwargs["search_enabled"] is True
    assert call_kwargs["language"] is None
    assert call_kwargs["max_steps"] is None
    assert call_kwargs["output_dir"] is None
    assert call_kwargs["user_request"] == DEFAULT_USER_REQUEST
    assert call_kwargs["portfolio_label"] == str(portfolio_path)


def test_main_forwards_cli_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: _settings(tmp_path))
    portfolio_path = tmp_path / "p.json"
    portfolio_path.write_text("[]", encoding="utf-8")
    workflow = _FakeWorkflow([_final_update(status="partial", report=None)])
    captured_factory: dict[str, Any] = {}

    def fake_create(settings_arg: Settings, **kwargs: Any) -> _FakeWorkflow:
        captured_factory["kwargs"] = kwargs
        return workflow

    monkeypatch.setattr(cli, "create_default_workflow", fake_create)

    code = cli.main(
        [
            "--portfolio",
            str(portfolio_path),
            "--no-search",
            "--language",
            "en",
            "--max-steps",
            "7",
            "--output-dir",
            str(tmp_path / "out"),
            "--request",
            "Priorité aux risques",
        ]
    )

    out = capsys.readouterr().out
    assert code == 0  # un rapport partiel reste exploitable
    assert "Mode : portefeuille seul (sans recherche) | Langue : en" in out
    assert "Statut : partial" in out
    assert captured_factory["kwargs"] == {
        "search_enabled": False,
        "language": "en",
        "max_steps": 7,
        "output_dir": str(tmp_path / "out"),
    }
    _, call_kwargs = workflow.calls[0]
    assert call_kwargs["search_enabled"] is False
    assert call_kwargs["language"] == "en"
    assert call_kwargs["max_steps"] == 7
    assert call_kwargs["output_dir"] == str(tmp_path / "out")
    assert call_kwargs["user_request"] == "Priorité aux risques"


def test_main_returns_1_for_failed_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: _settings(tmp_path))
    workflow = _FakeWorkflow(
        [_final_update(status="failed", report=None, errors=["échec de lecture"])]
    )
    monkeypatch.setattr(
        cli, "create_default_workflow", lambda *a, **k: workflow
    )

    code = cli.main(["--no-search"])

    captured = capsys.readouterr()
    assert code == 1
    assert "Statut : failed" in captured.out
    assert "Échec : le rapport n'a pas passé l'étape de validation." in captured.out
    assert "- échec de lecture" in captured.out
    assert captured.err == ""


@pytest.mark.parametrize(
    ("raised", "expected_code", "expected_stderr"),
    [
        (ConfigurationError("clé invalide"), 2, "Erreur de configuration : clé invalide"),
        (RuntimeError("panne simulée"), 1, "Erreur inattendue : RuntimeError: panne simulée"),
    ],
)
def test_main_handles_factory_or_stream_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    raised: Exception,
    expected_code: int,
    expected_stderr: str,
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: _settings(tmp_path))

    if isinstance(raised, ConfigurationError):
        def fake_create(*args: Any, **kwargs: Any) -> Any:
            raise raised
    else:
        class _ExplodingWorkflow:
            def stream(self, *args: Any, **kwargs: Any) -> Any:
                raise raised

        def fake_create(*args: Any, **kwargs: Any) -> Any:
            return _ExplodingWorkflow()

    monkeypatch.setattr(cli, "create_default_workflow", fake_create)

    code = cli.main(["--no-search"])

    captured = capsys.readouterr()
    assert code == expected_code
    assert expected_stderr in captured.err
