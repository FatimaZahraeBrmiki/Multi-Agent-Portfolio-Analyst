"""Tests du Search Agent : plan borné, collecte Tavily, synthèse citée."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from typing import Any

import pytest

from agents.search_agent import (
    SearchAgent,
    build_search_plan,
    is_retryable_search_error,
    parse_published_date,
)
from config import ConfigurationError
from models.schemas import SearchClaim, SearchSynthesis
from tests.helpers import (
    FIXED_NOW,
    FakeLLM,
    FakeTavilyTool,
    make_portfolio,
    make_search_synthesis,
    messages_text,
)


def _row(symbol: str, sector: str, amount: float) -> dict[str, object]:
    return {
        "symbol": symbol,
        "sector": sector,
        "quantity": 1,
        "purchase_price": amount,
        "total_invested": amount,
        "purchase_date": "2024-01-15",
    }


def four_position_portfolio():
    return make_portfolio(
        [
            _row("AAPL", "Technology", 600.0),
            _row("MSFT", "Technology", 400.0),
            _row("JPM", "Financials", 300.0),
            _row("XOM", "Energy", 100.0),
        ]
    )


def single_position_portfolio():
    return make_portfolio([_row("AAPL", "Technology", 1000.0)])


def unique_handler(payload: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "results": [
            {
                "title": f"Article {index}",
                "url": f"https://news{index}.example.com/article-{index}",
                "content": "Contenu détaillé " + ("détail " * 120),
                "published_date": "2026-12-10",
                "score": 0.8,
            }
        ]
    }


def invalid_synthesis() -> SearchSynthesis:
    return SearchSynthesis(
        claims=[
            SearchClaim(
                category="market_landscape",
                text="Fait valide cité par une source existante.",
                source_ids=["s1", "S99"],
            ),
            SearchClaim(
                category="risk",
                text="Fait rattaché à une source inexistante.",
                source_ids=["S77"],
            ),
        ],
        unavailable_topics=[],
    )


# ---------------------------------------------------------------------------
# Utilitaires : dates et classification des erreurs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        (date(2026, 12, 10), date(2026, 12, 10)),
        (datetime(2026, 12, 10, 8, 30, tzinfo=timezone.utc), date(2026, 12, 10)),
        ("2026-12-10", date(2026, 12, 10)),
        ("2026-12-10T08:30:00Z", date(2026, 12, 10)),
        ("Tue, 10 Dec 2026 08:00:00 GMT", date(2026, 12, 10)),
        (0, date(1970, 1, 1)),
        ("not a date", None),
        (True, None),
        (["2026-12-10"], None),
        ("2026-13-45", None),
    ],
)
def test_parse_published_date(raw: Any, expected: date | None) -> None:
    assert parse_published_date(raw) == expected


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (ConfigurationError("TAVILY_API_KEY manquante"), False),
        (TimeoutError("request timed out"), True),
        (ConnectionError("connection reset"), True),
        (Exception("HTTP 401 Unauthorized"), False),
        (Exception("HTTP 403 Forbidden"), False),
        (Exception("Invalid API key"), False),
        (Exception("HTTP 400 Bad Request"), False),
        (Exception("429 Too Many Requests"), True),
        (Exception("503 Service Unavailable"), True),
        (Exception("upstream 502 error"), True),
        (Exception("request deadline exceeded"), True),
        (Exception("unknown provider failure"), False),
        (Exception("error code 1401"), False),
    ],
)
def test_is_retryable_search_error(exc: BaseException, expected: bool) -> None:
    assert is_retryable_search_error(exc) is expected


# ---------------------------------------------------------------------------
# Plan de requêtes
# ---------------------------------------------------------------------------


def test_search_plan_respects_priority_and_budget() -> None:
    portfolio = four_position_portfolio()

    one = build_search_plan(portfolio, max_queries=1, today=date(2026, 12, 17))
    assert len(one) == 1
    assert [q.category for q in one] == ["market"]
    assert "2026" in one[0].query
    assert (one[0].topic, one[0].time_range) == ("general", "week")

    two = build_search_plan(portfolio, max_queries=2, today=date(2026, 12, 17))
    assert [q.category for q in two] == ["market", "symbol"]
    assert [q.symbol for q in two] == [None, "AAPL"]

    three = build_search_plan(portfolio, max_queries=3, today=date(2026, 12, 17))
    assert [q.category for q in three] == ["market", "symbol", "sector"]
    assert three[1].symbol == "AAPL"
    assert three[2].sector == "Technology"

    four = build_search_plan(portfolio, max_queries=4, today=date(2026, 12, 17))
    assert [q.category for q in four] == ["market", "symbol", "symbol", "sector"]
    assert [q.symbol for q in four[:3]] == [None, "AAPL", "MSFT"]
    assert four[3].sector == "Technology"

    full = build_search_plan(portfolio, max_queries=8, today=date(2026, 12, 17))
    assert len(full) == 8
    assert [q.category for q in full] == [
        "market",
        "symbol",
        "symbol",
        "symbol",
        "symbol",
        "sector",
        "sector",
        "sector",
    ]
    assert [q.symbol for q in full if q.symbol] == ["AAPL", "MSFT", "JPM", "XOM"]
    assert [q.sector for q in full if q.sector] == [
        "Technology",
        "Financials",
        "Energy",
    ]
    for query in full[1:5]:
        assert (query.topic, query.time_range) == ("news", "month")
    for query in full[5:]:
        assert (query.topic, query.time_range) == ("news", "month")
        assert "2026" in query.query

    # Un budget supérieur au nombre de requêtes utiles ne duplique rien.
    oversized = build_search_plan(portfolio, max_queries=50, today=date(2026, 12, 17))
    assert len(oversized) == 8


def test_search_plan_uses_remaining_budget_for_all_sectors() -> None:
    portfolio = make_portfolio(
        [
            _row("AAPL", "Technology", 600.0),
            _row("JPM", "Financials", 300.0),
            _row("XOM", "Energy", 50.0),
        ]
    )
    plan = build_search_plan(portfolio, max_queries=8, today=date(2026, 12, 17))
    # 1 requête marché + 3 symboles + 3 secteurs : le budget restant est utilisé.
    assert len(plan) == 7
    assert [q.category for q in plan] == [
        "market",
        "symbol",
        "symbol",
        "symbol",
        "sector",
        "sector",
        "sector",
    ]
    assert [q.symbol for q in plan if q.symbol] == ["AAPL", "JPM", "XOM"]
    assert [q.sector for q in plan if q.sector] == [
        "Technology",
        "Financials",
        "Energy",
    ]


# ---------------------------------------------------------------------------
# Scénarios d'exécution
# ---------------------------------------------------------------------------


def test_skips_without_usable_portfolio_and_makes_no_calls() -> None:
    failed_portfolio = make_portfolio([{"symbol": "BAD"}])
    tool = FakeTavilyTool(RuntimeError("ne doit pas être appelé"))
    llm = FakeLLM()

    report = SearchAgent(tavily_tool=tool, llm=llm).run(
        failed_portfolio, as_of=FIXED_NOW
    )

    assert report.status == "skipped"
    assert report.as_of == FIXED_NOW
    assert report.sources == []
    assert report.claims == []
    assert tool.calls == []
    assert llm.calls == []
    assert report.issues[0].code == "search_skipped_no_portfolio"
    assert report.unavailable_topics
    assert report.has_market_context is False


def test_complete_search_flow_with_sources_dates_and_instructions() -> None:
    portfolio = four_position_portfolio()
    tool = FakeTavilyTool(unique_handler)
    llm = FakeLLM(
        responses=[make_search_synthesis(source_ids=["S1", "S8"])],
    )
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=8)

    report = agent.run(
        portfolio,
        instructions="Cible en priorité les risques de taux.",
        as_of=FIXED_NOW,
    )

    assert report.status == "complete"
    assert report.as_of == FIXED_NOW
    assert report.queries_executed == 8
    assert report.queries_failed == []
    assert report.unsearched_symbols == []
    assert len(report.queries_planned) == 8
    assert report.has_market_context is True
    assert report.retryable_failure is False

    assert [s.id for s in report.sources] == [f"S{i}" for i in range(1, 9)]
    first = report.sources[0]
    assert first.title == "Article 1"
    assert first.url == "https://news1.example.com/article-1"
    assert first.domain == "news1.example.com"
    assert first.published_date == date(2026, 12, 10)
    assert first.retrieved_at == FIXED_NOW
    assert first.query == report.queries_planned[0].query
    assert first.score == pytest.approx(0.8)
    assert len(first.snippet) == 500
    assert first.snippet.endswith("…")

    # Paramètres Tavily : topic et time_range transmis, pas de max_results.
    assert len(tool.calls) == 8
    assert tool.calls[0] == {
        "query": report.queries_planned[0].query,
        "topic": "general",
        "time_range": "week",
    }
    assert all("max_results" not in call for call in tool.calls)
    assert "2026" in tool.calls[0]["query"]

    # Synthèse : un seul appel LLM, citations et consigne transmises.
    assert len(llm.calls) == 1
    schema, messages = llm.calls[0]
    assert schema is SearchSynthesis
    prompt_text = messages_text(messages)
    assert "Cible en priorité les risques de taux." in prompt_text
    assert "[S1]" in prompt_text and "[S8]" in prompt_text
    assert "Article 1" in prompt_text
    assert "2026-12-17" in prompt_text

    assert [claim.source_ids for claim in report.claims] == [["S1"], ["S8"]]
    assert "Données de valorisation temps réel non couvertes." in report.unavailable_topics
    assert report.issues == []


def test_budget_leaves_symbols_unsearched_and_marks_report_partial() -> None:
    portfolio = four_position_portfolio()
    tool = FakeTavilyTool(unique_handler)
    llm = FakeLLM(responses=[make_search_synthesis(source_ids=["S1", "S4"])])
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=4)

    report = agent.run(portfolio, as_of=FIXED_NOW)

    assert report.status == "partial"
    assert report.queries_executed == 4
    assert report.unsearched_symbols == ["JPM", "XOM"]
    assert [q.category for q in report.queries_planned] == [
        "market",
        "symbol",
        "symbol",
        "sector",
    ]
    assert report.has_market_context is True
    assert any("JPM" in topic for topic in report.unavailable_topics)
    assert any("XOM" in topic for topic in report.unavailable_topics)
    assert "Données de valorisation temps réel non couvertes." in report.unavailable_topics
    prompt_text = messages_text(llm.calls[0][1])
    assert "Actifs non couverts par le plan de recherche : JPM, XOM" in prompt_text


def test_incremental_budget_overrides_constructor_and_limits_to_market_only() -> None:
    portfolio = four_position_portfolio()
    tool = FakeTavilyTool(unique_handler)
    llm = FakeLLM(responses=[make_search_synthesis(source_ids=["S1"])])
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=8)

    report = agent.run(portfolio, as_of=FIXED_NOW, max_queries=1)

    assert report.status == "partial"
    assert len(tool.calls) == 1
    assert report.queries_planned[0].category == "market"
    assert report.unsearched_symbols == ["AAPL", "MSFT", "JPM", "XOM"]


def test_deduplicates_urls_ignores_invalid_items_and_parses_dates() -> None:
    portfolio = single_position_portfolio()

    def handler(payload: dict[str, Any], index: int) -> dict[str, Any]:
        return {
            "results": [
                {
                    "title": "Marché",
                    "url": "https://Example.com/Path/?x=1#frag",
                    "content": "Premier extrait.",
                    "published_date": "2026-12-10T09:00:00Z",
                    "score": 0.7,
                },
                {
                    "title": "Doublon canonique",
                    "url": "https://example.com/Path/?x=1",
                    "content": "Doublon.",
                },
                {
                    "title": "Protocole invalide",
                    "url": "ftp://example.com/file",
                },
                {
                    "title": "URL absente",
                },
                {
                    "title": "",
                    "url": "https://www.other.org/a/",
                    "content": "  hello   world \n",
                    "published_date": "Tue, 15 Dec 2026 08:00:00 GMT",
                    "score": "not-a-number",
                },
            ]
        }

    tool = FakeTavilyTool(handler)
    llm = FakeLLM(responses=[make_search_synthesis(source_ids=["S1", "S2"])])
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=4)

    report = agent.run(portfolio, as_of=FIXED_NOW)

    # 1 position + 1 secteur + marché = 3 requêtes planifiées (budget 4 non saturé).
    assert [q.category for q in report.queries_planned] == [
        "market",
        "symbol",
        "sector",
    ]
    assert len(tool.calls) == 3
    assert len(report.sources) == 2
    first, second = report.sources
    assert first.id == "S1"
    assert first.url == "https://example.com/Path/?x=1"
    assert first.domain == "example.com"
    assert first.published_date == date(2026, 12, 10)
    assert second.id == "S2"
    assert second.url == "https://www.other.org/a"
    assert second.domain == "other.org"
    assert second.title == "Source other.org"
    assert second.published_date == date(2026, 12, 15)
    assert second.snippet == "hello world"
    assert second.score is None
    assert report.notes == ["6 résultat(s) sans URL HTTP(S) valide ont été ignorés."]
    assert report.status == "complete"
    assert [c.source_ids for c in report.claims] == [["S1"], ["S2"]]


def test_max_sources_cap_and_omitted_note() -> None:
    portfolio = single_position_portfolio()

    def handler(payload: dict[str, Any], index: int) -> dict[str, Any]:
        offset = index * 10
        return {
            "results": [
                {
                    "title": f"R{index}-{i}",
                    "url": f"https://site{offset + i}.example.com/page",
                    "content": "Extrait.",
                }
                for i in range(3)
            ]
        }

    tool = FakeTavilyTool(handler)
    llm = FakeLLM(responses=[make_search_synthesis(source_ids=["S1", "S4"])])
    agent = SearchAgent(
        tavily_tool=tool, llm=llm, max_queries=2, max_sources=4
    )

    report = agent.run(portfolio, as_of=FIXED_NOW)

    assert report.status == "complete"
    assert [s.id for s in report.sources] == ["S1", "S2", "S3", "S4"]
    assert report.notes == [
        "2 résultat(s) supplémentaire(s) ignoré(s) (limite de 4 sources)."
    ]


def test_partial_failures_keep_sources_and_continue() -> None:
    portfolio = four_position_portfolio()
    calls: list[str] = []

    def handler(payload: dict[str, Any], index: int) -> dict[str, Any]:
        calls.append(payload["query"])
        if index in {2, 5}:
            raise TimeoutError("request timed out")
        return unique_handler(payload, index)

    tool = FakeTavilyTool(handler)
    llm = FakeLLM(responses=[make_search_synthesis(source_ids=["S1", "S6"])])
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=8)

    report = agent.run(portfolio, as_of=FIXED_NOW)

    assert report.status == "partial"
    assert report.queries_executed == 6
    assert len(report.queries_failed) == 2
    assert all(failure.retryable for failure in report.queries_failed)
    assert [f.category for f in report.queries_failed] == ["symbol", "symbol"]
    assert len(report.sources) == 6
    assert report.retryable_failure is False
    assert report.has_market_context is True
    assert any(issue.code == "search_query_failed" for issue in report.issues)
    failed_issue = next(i for i in report.issues if i.code == "search_query_failed")
    assert failed_issue.severity == "warning"
    assert "transitoire" in failed_issue.message
    assert len(llm.calls) == 1


@pytest.mark.parametrize(
    ("exc", "expected_retryable"),
    [
        (TimeoutError("request timed out"), True),
        (Exception("HTTP 429 Too Many Requests"), True),
        (Exception("503 Service Unavailable"), True),
        (Exception("HTTP 401 Unauthorized"), False),
        (Exception("HTTP 403 Forbidden"), False),
        (ConfigurationError("TAVILY_API_KEY manquante"), False),
    ],
)
def test_all_queries_fail_without_llm_call(
    exc: BaseException, expected_retryable: bool
) -> None:
    portfolio = four_position_portfolio()
    tool = FakeTavilyTool(exc)
    llm = FakeLLM()
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=2)

    report = agent.run(portfolio, as_of=FIXED_NOW)

    assert report.status == "failed"
    assert report.retryable_failure is expected_retryable
    assert report.queries_executed == 0
    assert len(tool.calls) == 2
    assert len(report.queries_failed) == 2
    assert all(f.retryable is expected_retryable for f in report.queries_failed)
    assert report.sources == []
    assert report.claims == []
    assert llm.calls == []
    assert report.has_market_context is False
    assert any(issue.code == "search_failed" for issue in report.issues)
    assert report.unavailable_topics == [
        "Aucune donnée de marché n'a pu être collectée."
    ]
    assert report.unsearched_symbols == ["MSFT", "JPM", "XOM"]


def test_mixed_failures_flag_retryable_if_any_transient_failure() -> None:
    portfolio = four_position_portfolio()

    def handler(payload: dict[str, Any], index: int) -> dict[str, Any]:
        if index == 1:
            raise TimeoutError("deadline exceeded")
        raise Exception("HTTP 401 Unauthorized")

    tool = FakeTavilyTool(handler)
    llm = FakeLLM()
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=2)

    report = agent.run(portfolio, as_of=FIXED_NOW)

    assert report.status == "failed"
    assert report.retryable_failure is True
    assert [f.retryable for f in report.queries_failed] == [True, False]
    assert llm.calls == []


def test_invalid_tavily_payload_is_a_non_retryable_failed_query() -> None:
    portfolio = single_position_portfolio()
    tool = FakeTavilyTool(
        [
            {"unexpected": "payload"},
            unique_handler({"query": "x"}, 2),
        ]
    )
    llm = FakeLLM(responses=[make_search_synthesis(source_ids=["S1"])])
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=2)

    report = agent.run(portfolio, as_of=FIXED_NOW)

    assert report.status == "partial"
    assert report.queries_executed == 1
    assert len(report.queries_failed) == 1
    assert report.queries_failed[0].retryable is False
    assert "results" in report.queries_failed[0].error
    assert [s.id for s in report.sources] == ["S1"]
    assert report.has_market_context is True


def test_empty_results_return_empty_without_llm_call() -> None:
    portfolio = four_position_portfolio()
    tool = FakeTavilyTool({"results": []})
    llm = FakeLLM()
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=2)

    report = agent.run(portfolio, as_of=FIXED_NOW)

    assert report.status == "empty"
    assert report.queries_executed == 2
    assert report.sources == []
    assert report.claims == []
    assert report.retryable_failure is False
    assert llm.calls == []
    assert report.has_market_context is False
    assert any(issue.code == "search_empty" for issue in report.issues)
    assert report.unavailable_topics[0] == (
        "Aucune information de marché pertinente retournée par les requêtes."
    )
    assert any("MSFT" in topic for topic in report.unavailable_topics)
    assert any("JPM" in topic for topic in report.unavailable_topics)
    assert any("XOM" in topic for topic in report.unavailable_topics)


def test_empty_results_with_null_list_counts_as_empty() -> None:
    portfolio = single_position_portfolio()
    tool = FakeTavilyTool({"results": []})
    llm = FakeLLM()
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=1)

    report = agent.run(portfolio, as_of=FIXED_NOW)
    assert report.status == "empty"
    assert report.unsearched_symbols == ["AAPL"]


def test_as_of_year_is_used_in_search_queries() -> None:
    portfolio = single_position_portfolio()
    tool = FakeTavilyTool({"results": []})
    llm = FakeLLM()
    past = datetime(2025, 1, 2, 8, 0, tzinfo=timezone.utc)
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=1)

    report = agent.run(portfolio, as_of=past)

    assert report.as_of == past
    assert "2025" in report.queries_planned[0].query
    assert tool.calls[0]["query"] == report.queries_planned[0].query


# ---------------------------------------------------------------------------
# Synthèse structurée, citations et réparation
# ---------------------------------------------------------------------------


def test_unknown_citations_trigger_one_repair_then_succeed() -> None:
    portfolio = four_position_portfolio()
    tool = FakeTavilyTool(unique_handler)
    repaired = make_search_synthesis(source_ids=["S2", "S8"])
    llm = FakeLLM(
        by_schema={SearchSynthesis: [invalid_synthesis(), repaired]}
    )
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=8)

    report = agent.run(portfolio, as_of=FIXED_NOW)

    calls = llm.calls_for(SearchSynthesis)
    assert len(calls) == 2
    repair_prompt = messages_text(calls[1])
    assert "S99" in repair_prompt
    assert "S77" in repair_prompt
    assert "Utilise uniquement les identifiants" in repair_prompt
    assert "S1, S2, S3, S4, S5, S6, S7, S8" in repair_prompt
    # L'historique de réparation contient la première réponse de l'assistant.
    assert any("Fait rattaché à une source inexistante." in str(m) for m in calls[1])

    assert report.status == "complete"
    assert report.claims == repaired.claims
    warning_issues = [
        issue for issue in report.issues if issue.code == "search_synthesis_warning"
    ]
    assert len(warning_issues) == 1
    assert "réparée" in warning_issues[0].message
    assert warning_issues[0].severity == "warning"


def test_persistent_invalid_citations_are_filtered_and_mark_partial() -> None:
    portfolio = four_position_portfolio()
    tool = FakeTavilyTool(unique_handler)
    llm = FakeLLM(
        by_schema={
            SearchSynthesis: [invalid_synthesis(), invalid_synthesis()]
        }
    )
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=8)

    report = agent.run(portfolio, as_of=FIXED_NOW)

    assert len(llm.calls_for(SearchSynthesis)) == 2
    assert report.status == "partial"
    assert len(report.claims) == 1
    assert report.claims[0].source_ids == ["S1"]
    assert report.claims[0].text == "Fait valide cité par une source existante."
    assert report.has_market_context is True
    warning_issues = [
        issue for issue in report.issues if issue.code == "search_synthesis_warning"
    ]
    assert len(warning_issues) == 1
    assert "persistantes" in warning_issues[0].message


def test_repair_exception_falls_back_to_filtered_first_synthesis() -> None:
    portfolio = four_position_portfolio()
    tool = FakeTavilyTool(unique_handler)
    llm = FakeLLM(
        by_schema={SearchSynthesis: [invalid_synthesis(), RuntimeError("LLM down")]}
    )
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=8)

    report = agent.run(portfolio, as_of=FIXED_NOW)

    assert len(llm.calls_for(SearchSynthesis)) == 2
    assert report.status == "partial"
    assert len(report.claims) == 1
    assert report.claims[0].source_ids == ["S1"]
    warning_issues = [
        issue for issue in report.issues if issue.code == "search_synthesis_warning"
    ]
    assert len(warning_issues) == 1
    assert "Réparation de la synthèse impossible" in warning_issues[0].message


def test_all_invalid_claims_are_dropped_even_after_repair() -> None:
    portfolio = single_position_portfolio()

    def handler(payload: dict[str, Any], index: int) -> dict[str, Any]:
        return unique_handler(payload, index)

    only_invalid = SearchSynthesis(
        claims=[
            SearchClaim(
                category="market_landscape",
                text="Affirmation sans source réelle.",
                source_ids=["S99"],
            )
        ],
        unavailable_topics=[],
    )
    tool = FakeTavilyTool(handler)
    llm = FakeLLM(by_schema={SearchSynthesis: [only_invalid, only_invalid]})
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=2)

    report = agent.run(portfolio, as_of=FIXED_NOW)

    assert report.status == "partial"
    assert report.claims == []
    assert report.has_market_context is False
    codes = [issue.code for issue in report.issues]
    assert "search_synthesis_warning" in codes
    assert "search_synthesis_empty" in codes
    assert any("aucune affirmation citée" in t for t in report.unavailable_topics)


def test_synthesis_exception_keeps_sources_and_marks_partial() -> None:
    portfolio = four_position_portfolio()
    tool = FakeTavilyTool(unique_handler)
    llm = FakeLLM(responses=[RuntimeError("synthesis unavailable")])
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=8)

    report = agent.run(portfolio, as_of=FIXED_NOW)

    assert report.status == "partial"
    assert len(report.sources) == 8
    assert report.claims == []
    assert report.has_market_context is False
    assert len(llm.calls_for(SearchSynthesis)) == 1
    assert any(issue.code == "search_synthesis_failed" for issue in report.issues)
    assert any("seules les sources brutes sont conservées" in n for n in report.notes)
    assert any("échec du LLM de synthèse" in t for t in report.unavailable_topics)


def test_empty_synthesis_keeps_sources_and_reports_unavailability() -> None:
    portfolio = four_position_portfolio()
    tool = FakeTavilyTool(unique_handler)
    empty = SearchSynthesis(
        claims=[], unavailable_topics=["Aucune donnée sectorielle pertinente."]
    )
    llm = FakeLLM(responses=[empty])
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=8)

    report = agent.run(portfolio, as_of=FIXED_NOW)

    assert report.status == "partial"
    assert len(report.sources) == 8
    assert report.claims == []
    assert report.has_market_context is False
    assert any(issue.code == "search_synthesis_empty" for issue in report.issues)
    assert "Aucune donnée sectorielle pertinente." in report.unavailable_topics
    assert any("aucune affirmation citée" in t for t in report.unavailable_topics)


def test_synthesis_accepts_dict_output_from_structured_llm() -> None:
    portfolio = single_position_portfolio()
    tool = FakeTavilyTool(unique_handler)
    llm = FakeLLM(
        responses=[
            json.loads(make_search_synthesis(source_ids=["S1"]).model_dump_json())
        ]
    )
    agent = SearchAgent(tavily_tool=tool, llm=llm, max_queries=2)

    report = agent.run(portfolio, as_of=FIXED_NOW)

    assert report.status == "complete"
    assert [c.source_ids for c in report.claims] == [["S1"], ["S1"]]
