"""Tests du service d'analyse consolidée (déterministe)."""

from __future__ import annotations

import pytest

from models.schemas import SearchReport
from services.analysis_service import (
    HHI_HIGH_THRESHOLD,
    HHI_LOW_THRESHOLD,
    build_analysis_report,
    hhi_level,
)
from tests.helpers import FIXED_NOW, make_portfolio, make_search_report


def _row(symbol: str, sector: str, amount: float) -> dict[str, object]:
    return {
        "symbol": symbol,
        "sector": sector,
        "quantity": 1,
        "purchase_price": amount,
        "total_invested": amount,
        "purchase_date": "2024-01-15",
    }


# ---------------------------------------------------------------------------
# Seuils de concentration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("hhi", "expected"),
    [
        (0.0, "faible"),
        (0.10, "faible"),
        (HHI_LOW_THRESHOLD - 0.001, "faible"),
        (HHI_LOW_THRESHOLD, "modérée"),
        (0.20, "modérée"),
        (HHI_HIGH_THRESHOLD, "modérée"),
        (HHI_HIGH_THRESHOLD + 0.001, "élevée"),
        (1.0, "élevée"),
    ],
)
def test_hhi_level_thresholds(hhi: float, expected: str) -> None:
    assert hhi_level(hhi) == expected


def test_low_concentration_portfolio() -> None:
    rows = [_row(f"SYM{i}", f"Sector{i}", 100.0) for i in range(10)]
    portfolio = make_portfolio(rows)
    analysis = build_analysis_report(portfolio, None)

    assert analysis.concentration is not None
    assert analysis.concentration.sector_hhi == pytest.approx(0.1)
    assert analysis.concentration.position_hhi == pytest.approx(0.1)
    assert analysis.concentration.sector_level == "faible"
    assert analysis.concentration.position_level == "faible"


def test_moderate_concentration_portfolio() -> None:
    rows = [_row(f"SYM{i}", f"Sector{i}", 250.0) for i in range(4)]
    portfolio = make_portfolio(rows)
    analysis = build_analysis_report(portfolio, None)

    assert analysis.concentration is not None
    assert analysis.concentration.sector_hhi == pytest.approx(0.25)
    assert analysis.concentration.sector_level == "modérée"
    assert analysis.concentration.position_level == "modérée"


def test_sample_portfolio_is_highly_concentrated() -> None:
    portfolio = make_portfolio()
    analysis = build_analysis_report(portfolio, None)

    assert analysis.concentration is not None
    assert analysis.concentration.sector_level == "élevée"
    assert analysis.concentration.position_level == "élevée"
    assert analysis.top_sector is not None
    assert analysis.top_sector.sector == "Technology"
    assert analysis.top_position is not None
    assert analysis.top_position.symbol == "AAPL"
    assert analysis.total_invested == pytest.approx(32240.41)
    assert analysis.position_count == 8
    assert analysis.sector_count == 7
    assert analysis.as_of == FIXED_NOW


# ---------------------------------------------------------------------------
# Constats, limites et contexte de marché
# ---------------------------------------------------------------------------


def test_findings_have_sequential_ids_and_cover_required_dimensions() -> None:
    portfolio = make_portfolio()
    search = make_search_report()
    analysis = build_analysis_report(portfolio, search)

    assert analysis.status == "complete"
    assert analysis.findings
    ids = [finding.id for finding in analysis.findings]
    assert ids == [f"F{i}" for i in range(1, len(ids) + 1)]

    categories = {finding.category for finding in analysis.findings}
    assert {
        "portfolio",
        "allocation",
        "concentration",
        "holding_period",
        "data_quality",
        "performance",
        "market_context",
        "risk",
    }.issubset(categories)

    by_category: dict[str, list[str]] = {}
    for finding in analysis.findings:
        by_category.setdefault(finding.category, []).append(finding.statement)

    # Aucune performance ni valeur actuelle inventée : seule la limitation est présente.
    assert len(by_category["performance"]) == 1
    assert "ne peuvent pas" in by_category["performance"][0]
    assert "aucun cours n'est extrait" in by_category["performance"][0].lower()

    risk_text = " ".join(by_category["risk"])
    assert "VaR" in risk_text
    assert "Sharpe" in risk_text
    assert "devise" in risk_text.lower()

    limitation_kinds = {
        finding.category
        for finding in analysis.findings
        if finding.kind == "limitation"
    }
    assert {"performance", "risk"}.issubset(limitation_kinds)


def test_findings_mark_data_quality_issues_on_partial_portfolio() -> None:
    rows = [
        _row("AAPL", "Technology", 1000.0),
        _row("AAPL", "Technology", 1000.0),  # doublon potentiel
        _row("KO", "Consumer Staples", 550.0),  # écart coût
        {"symbol": "BAD"},  # ligne invalide
    ]
    portfolio = make_portfolio(rows)
    analysis = build_analysis_report(portfolio, None)

    quality = [
        finding
        for finding in analysis.findings
        if finding.category == "data_quality"
    ]
    quality_text = " ".join(finding.statement for finding in quality)
    assert "1 ligne(s) sur 4" in quality_text
    assert "avertissement(s)" in quality_text
    assert all(finding.kind == "limitation" for finding in quality)


def test_clean_portfolio_reports_no_validation_anomaly() -> None:
    analysis = build_analysis_report(make_portfolio(), None)
    quality = [
        finding for finding in analysis.findings if finding.category == "data_quality"
    ]
    assert len(quality) == 1
    assert "Aucune anomalie" in quality[0].statement


def test_unavailable_metrics_are_explicit() -> None:
    analysis = build_analysis_report(make_portfolio(), None)
    metrics = " | ".join(item.metric for item in analysis.unavailable_metrics)

    assert "Valeur actuelle" in metrics
    assert "rendement" in metrics
    assert "Volatilité" in metrics
    assert "bêta" in metrics
    assert "VaR" in metrics
    assert "Sharpe" in metrics
    assert "devise" in metrics
    assert "géographique" in metrics
    for item in analysis.unavailable_metrics:
        assert item.reason
        assert item.required_data
    assert analysis.methodology_notes
    assert any("HHI" in note for note in analysis.methodology_notes)


def test_market_context_absent_when_search_or_skipped() -> None:
    portfolio = make_portfolio()

    for search in (
        None,
        SearchReport(status="skipped", as_of=FIXED_NOW),
    ):
        analysis = build_analysis_report(portfolio, search)
        assert analysis.market_context_available is False
        assert analysis.search_status == "skipped"
        assert analysis.source_count == 0
        assert analysis.claim_count == 0
        market_findings = [
            finding
            for finding in analysis.findings
            if finding.category == "market_context"
        ]
        assert len(market_findings) == 1
        assert market_findings[0].kind == "limitation"
        assert "non effectuée" in market_findings[0].statement


@pytest.mark.parametrize("status", ["failed", "empty"])
def test_market_context_absent_when_search_failed_or_empty(status: str) -> None:
    portfolio = make_portfolio()
    search = make_search_report(status=status)

    analysis = build_analysis_report(portfolio, search)
    assert analysis.market_context_available is False
    assert analysis.search_status == status
    market_findings = [
        finding
        for finding in analysis.findings
        if finding.category == "market_context"
    ]
    assert len(market_findings) == 1
    assert market_findings[0].kind == "limitation"
    assert status in market_findings[0].statement
    assert "sans extrapoler" in market_findings[0].statement


def test_market_context_available_with_cited_sources() -> None:
    portfolio = make_portfolio()
    search = make_search_report(status="partial", unsearched_symbols=["CAT", "NEE"])

    analysis = build_analysis_report(portfolio, search)
    assert analysis.market_context_available is True
    assert analysis.search_status == "partial"
    assert analysis.source_count == 2
    assert analysis.claim_count == 3
    market_findings = [
        finding
        for finding in analysis.findings
        if finding.category == "market_context"
    ]
    assert len(market_findings) == 1
    assert market_findings[0].kind == "fact"
    assert "2 source(s)" in market_findings[0].statement
    assert "3 affirmation(s)" in market_findings[0].statement
    assert "1 portant sur des risques" in market_findings[0].statement


def test_analysis_requires_usable_portfolio() -> None:
    failed_portfolio = make_portfolio([{"symbol": "BAD"}])
    assert failed_portfolio.status == "failed"
    with pytest.raises(ValueError):
        build_analysis_report(failed_portfolio, None)
