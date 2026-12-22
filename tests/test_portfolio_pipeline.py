"""Tests du portefeuille : outil de lecture, service et Read Portfolio Agent."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone

import pytest

from agents.read_portfolio_agent import ReadPortfolioAgent
from services.portfolio_service import analyze_portfolio_rows
from tests.helpers import FIXED_NOW, make_portfolio
from tools.portfolio_tools import PortfolioReadError, load_portfolio_json


def _valid_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "symbol": "MSFT",
        "sector": "Technology",
        "quantity": 10,
        "purchase_price": 100.0,
        "total_invested": 1000.0,
        "purchase_date": "2023-01-15",
    }
    row.update(overrides)
    return row


# ---------------------------------------------------------------------------
# Read Portfolio Agent / service
# ---------------------------------------------------------------------------


def test_sample_portfolio_metrics_are_complete_and_cost_based() -> None:
    report = make_portfolio()

    assert report.status == "complete"
    assert report.valid_rows == 8
    assert report.invalid_rows == 0
    assert report.position_count == 8
    assert report.sector_count == 7
    assert report.total_invested == pytest.approx(32240.41)
    assert report.error_count == 0
    assert report.warning_count == 0

    assert math.isclose(sum(s.weight for s in report.sector_allocation), 1.0, abs_tol=1e-5)
    assert math.isclose(sum(p.weight for p in report.position_weights), 1.0, abs_tol=1e-5)

    assert report.position_weights[0].symbol == "AAPL"
    assert report.position_weights[0].weight == pytest.approx(15633.41 / 32240.41, abs=1e-5)
    assert report.top_position_weight == pytest.approx(15633.41 / 32240.41, abs=1e-5)

    technology = next(s for s in report.sector_allocation if s.sector == "Technology")
    assert technology.amount == pytest.approx(18433.41)
    assert technology.lots == 2
    assert technology.weight == pytest.approx(18433.41 / 32240.41, abs=1e-5)
    assert report.sector_allocation[0].sector == "Technology"

    assert report.oldest_purchase_date is not None
    assert report.newest_purchase_date is not None
    assert report.oldest_purchase_date.isoformat() == "2021-09-14"
    assert report.newest_purchase_date.isoformat() == "2024-02-15"
    assert report.cost_weighted_average_age_days > 0
    assert report.assumptions


def test_hhi_and_top3_are_deterministic() -> None:
    rows = [
        _valid_row(symbol="AAA", sector="S1", total_invested=500.0, quantity=5, purchase_price=100.0),
        _valid_row(symbol="BBB", sector="S2", total_invested=300.0, quantity=3, purchase_price=100.0),
        _valid_row(symbol="CCC", sector="S3", total_invested=100.0, quantity=1, purchase_price=100.0),
        _valid_row(symbol="DDD", sector="S4", total_invested=100.0, quantity=1, purchase_price=100.0),
    ]
    report = analyze_portfolio_rows(rows, as_of=FIXED_NOW)

    weights = [0.5, 0.3, 0.1, 0.1]
    assert report.sector_hhi == pytest.approx(sum(w * w for w in weights), abs=1e-6)
    assert report.position_hhi == pytest.approx(sum(w * w for w in weights), abs=1e-6)
    assert report.top3_weight == pytest.approx(0.9, abs=1e-6)
    assert report.top_position_weight == pytest.approx(0.5, abs=1e-6)


def test_symbols_are_aggregated_and_normalized() -> None:
    rows = [
        _valid_row(symbol=" aapl ", sector=" Technology ", quantity=2, purchase_price=100.0, total_invested=200.0),
        _valid_row(symbol="AAPL", sector="Technology", quantity=3, purchase_price=100.0, total_invested=300.0),
    ]
    report = analyze_portfolio_rows(rows, as_of=FIXED_NOW)

    assert report.status == "complete"
    assert report.position_count == 1
    assert report.sector_count == 1
    assert report.positions[0].symbol == "AAPL"
    assert report.positions[0].sector == "Technology"
    apple = report.position_weights[0]
    assert apple.lots == 2
    assert apple.amount == pytest.approx(500.0)
    assert apple.weight == pytest.approx(1.0)


def test_partial_portfolio_reports_errors_and_warnings() -> None:
    rows = [
        _valid_row(symbol="MSFT"),  # ligne 1 valide
        {"symbol": "BAD", "quantity": 2},  # ligne 2 : champs manquants
        _valid_row(symbol="BAD2", quantity=-1),  # ligne 3 : quantité négative
        _valid_row(symbol="FUT", purchase_date="2030-01-01"),  # ligne 4 : date future
        "not-an-object",  # ligne 5 : type invalide
        _valid_row(symbol="KO", sector="Consumer Staples", quantity=10, purchase_price=50.0, total_invested=550.0),  # ligne 6 : écart de coût
        _valid_row(symbol="MSFT"),  # ligne 7 : doublon potentiel
        _valid_row(symbol="AAPL", sector="Technology", quantity=1, purchase_price=100.0, total_invested=100.0),  # ligne 8
        _valid_row(symbol="AAPL", sector="Tech", quantity=1, purchase_price=100.0, total_invested=100.0),  # ligne 9 : secteur incohérent
    ]
    report = analyze_portfolio_rows(rows, as_of=FIXED_NOW)

    assert report.status == "partial"
    assert report.total_rows == 9
    assert report.valid_rows == 5
    assert report.invalid_rows == 4
    assert report.valid_rows + report.invalid_rows == report.total_rows

    codes = [issue.code for issue in report.issues]
    assert "invalid_field" in codes
    assert "invalid_row_type" in codes
    assert "future_purchase_date" in codes
    assert "no_valid_positions" not in codes
    assert "cost_inconsistency" in codes
    assert "duplicate_position" in codes
    assert "inconsistent_sector" in codes

    invalid_rows = {issue.row_number for issue in report.issues if issue.severity == "error"}
    assert invalid_rows == {2, 3, 4, 5}
    warning_rows = {issue.row_number for issue in report.issues if issue.severity == "warning" and issue.row_number}
    assert {6, 7}.issubset(warning_rows)

    assert report.error_count == 7  # 4 champs manquants sur la ligne 2 + lignes 3, 4, 5
    assert report.warning_count >= 3
    # Seules les lignes valides contribuent : 1000 + 550 + 1000 + 100 + 100
    assert report.total_invested == pytest.approx(2750.0)
    # Les symboles valides : MSFT (2 lignes), KO, AAPL (2 lignes)
    assert report.position_count == 3
    # Les lignes invalides sont absentes des positions calculées.
    assert all(p.row_number not in {2, 3, 4, 5} for p in report.positions)
    cost_issue = next(i for i in report.issues if i.code == "cost_inconsistency")
    assert cost_issue.row_number == 6
    assert "total_invested déclaré est conservé" in cost_issue.message
    assert any("AAPL" in i.message for i in report.issues if i.code == "inconsistent_sector")


def test_all_invalid_rows_fail_without_raising() -> None:
    report = analyze_portfolio_rows(
        [{"symbol": "X"}, _valid_row(quantity=0)], as_of=FIXED_NOW
    )
    assert report.status == "failed"
    assert report.is_usable is False
    assert report.valid_rows == 0
    assert report.total_rows == 2
    assert any(issue.code == "no_valid_positions" for issue in report.issues)


def test_empty_portfolio_fails() -> None:
    report = analyze_portfolio_rows([], as_of=FIXED_NOW)
    assert report.status == "failed"
    assert report.is_usable is False
    assert report.issues[0].code == "empty_portfolio"


@pytest.mark.parametrize(
    ("overrides", "expected_field"),
    [
        ({"purchase_date": "2024-02-30"}, "purchase_date"),
        ({"purchase_date": "12/03/2022"}, "purchase_date"),
        ({"purchase_date": "2022-03-12T10:00:00"}, "purchase_date"),
        ({"quantity": 0}, "quantity"),
        ({"purchase_price": -5}, "purchase_price"),
        ({"total_invested": "abc"}, "total_invested"),
        ({"quantity": True}, "quantity"),
        ({"symbol": "A B"}, "symbol"),
        ({"symbol": ""}, "symbol"),
        ({"sector": "   "}, "sector"),
    ],
)
def test_invalid_fields_are_rejected(
    overrides: dict[str, object], expected_field: str
) -> None:
    report = analyze_portfolio_rows([_valid_row(**overrides)], as_of=FIXED_NOW)
    assert report.status == "failed"
    invalid = [i for i in report.issues if i.code == "invalid_field"]
    assert invalid
    assert all(i.field == expected_field for i in invalid)


def test_non_finite_values_are_rejected() -> None:
    report = analyze_portfolio_rows(
        [_valid_row(quantity=float("nan")), _valid_row(symbol="INF", purchase_price=float("inf"))],
        as_of=FIXED_NOW,
    )
    assert report.status == "failed"
    assert all(issue.code != "cost_inconsistency" for issue in report.issues)


def test_non_list_rows_are_rejected_by_service() -> None:
    report = analyze_portfolio_rows({"symbol": "AAPL"}, as_of=FIXED_NOW)
    assert report.status == "failed"
    assert report.issues[0].code == "invalid_structure"


def test_future_purchase_date_is_rejected() -> None:
    analysis_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
    report = analyze_portfolio_rows(
        [_valid_row(purchase_date="2024-01-02")], as_of=analysis_time
    )
    assert report.status == "failed"
    assert any(issue.code == "future_purchase_date" for issue in report.issues)


def test_purchase_on_analysis_date_is_accepted() -> None:
    analysis_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
    report = analyze_portfolio_rows(
        [_valid_row(purchase_date="2024-01-01")], as_of=analysis_time
    )
    assert report.status == "complete"
    assert report.cost_weighted_average_age_days == 0.0


# ---------------------------------------------------------------------------
# Outil de lecture JSON
# ---------------------------------------------------------------------------


def test_load_portfolio_json_reads_utf8_bom(tmp_path) -> None:
    path = tmp_path / "portfolio.json"
    path.write_text(json.dumps([_valid_row()]), encoding="utf-8-sig")
    assert load_portfolio_json(path) == [_valid_row()]


def test_load_portfolio_json_errors(tmp_path) -> None:
    with pytest.raises(PortfolioReadError) as missing:
        load_portfolio_json(tmp_path / "absent.json")
    assert missing.value.code == "file_not_found"

    with pytest.raises(PortfolioReadError) as empty_path:
        load_portfolio_json("")
    assert empty_path.value.code == "invalid_path"

    with pytest.raises(PortfolioReadError) as directory:
        load_portfolio_json(tmp_path)
    assert directory.value.code == "not_a_file"

    empty_file = tmp_path / "empty.json"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(PortfolioReadError) as empty:
        load_portfolio_json(empty_file)
    assert empty.value.code == "empty_file"

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{ not json", encoding="utf-8")
    with pytest.raises(PortfolioReadError) as invalid_json:
        load_portfolio_json(bad_json)
    assert invalid_json.value.code == "invalid_json"

    wrong_root = tmp_path / "object.json"
    wrong_root.write_text('{"symbol": "AAPL"}', encoding="utf-8")
    with pytest.raises(PortfolioReadError) as structure:
        load_portfolio_json(wrong_root)
    assert structure.value.code == "invalid_structure"

    bad_encoding = tmp_path / "encoding.json"
    bad_encoding.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(PortfolioReadError) as encoding_error:
        load_portfolio_json(bad_encoding)
    assert encoding_error.value.code == "invalid_encoding"

    big = tmp_path / "big.json"
    big.write_text("[" + " " * 2048 + "]", encoding="utf-8")
    with pytest.raises(PortfolioReadError) as too_large:
        load_portfolio_json(big, max_file_size_mb=0.001)
    assert too_large.value.code == "file_too_large"


# ---------------------------------------------------------------------------
# Read Portfolio Agent
# ---------------------------------------------------------------------------


def test_read_agent_runs_on_sample_with_injected_clock() -> None:
    agent = ReadPortfolioAgent(clock=lambda: FIXED_NOW)
    report = agent.run("data/sample_portfolio.json")

    assert report.status == "complete"
    assert report.as_of == FIXED_NOW
    assert report.source_path == "data/sample_portfolio.json"
    assert report.total_invested == pytest.approx(32240.41)


def test_read_agent_source_label_overrides_displayed_source_path() -> None:
    agent = ReadPortfolioAgent(clock=lambda: FIXED_NOW)
    report = agent.run(
        "data/sample_portfolio.json", source_label="  portefeuille_importe.json  "
    )

    assert report.status == "complete"
    assert report.source_path == "portefeuille_importe.json"

    blank_label = agent.run("data/sample_portfolio.json", source_label="   ")
    assert blank_label.source_path == "data/sample_portfolio.json"


def test_read_agent_missing_file_returns_failed_report() -> None:
    report = ReadPortfolioAgent().run("data/does_not_exist.json", as_of=FIXED_NOW)

    assert report.status == "failed"
    assert report.is_usable is False
    assert report.error_count == 1
    assert report.issues[0].code == "file_not_found"
    assert report.issues[0].severity == "error"
    assert report.source_path == "data/does_not_exist.json"


def test_read_agent_invalid_json_returns_failed_report(tmp_path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("[{", encoding="utf-8")
    report = ReadPortfolioAgent().run(path, as_of=FIXED_NOW)

    assert report.status == "failed"
    assert report.issues[0].code == "invalid_json"
    assert report.issues[0].severity == "error"


def test_read_agent_writes_partial_report(tmp_path) -> None:
    path = tmp_path / "portfolio.json"
    path.write_text(json.dumps([_valid_row(), {"symbol": "BROKEN"}]), encoding="utf-8")
    report = ReadPortfolioAgent().run(path, as_of=FIXED_NOW)

    assert report.status == "partial"
    assert report.valid_rows == 1
    assert report.invalid_rows == 1
    assert any(issue.row_number == 2 for issue in report.issues)
