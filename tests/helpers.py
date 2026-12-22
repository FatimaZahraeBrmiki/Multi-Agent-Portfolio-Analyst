"""Fakes et fabriques de données pour les tests des agents (Phase 3)."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from models.schemas import (
    AnalysisReport,
    PortfolioReport,
    Recommendation,
    ReportDraft,
    SearchClaim,
    SearchQuery,
    SearchReport,
    SearchSource,
    SearchSynthesis,
)
from services.analysis_service import build_analysis_report
from services.portfolio_service import analyze_portfolio_rows

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXED_NOW = datetime(2026, 12, 17, 12, 0, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Fakes LLM / outil
# ---------------------------------------------------------------------------


class _FakeStructuredRunnable:
    def __init__(self, llm: "FakeLLM", schema: type) -> None:
        self.llm = llm
        self.schema = schema

    def invoke(self, messages: Any) -> Any:
        self.llm.calls.append((self.schema, messages))
        queue = self.llm.by_schema.get(self.schema)
        if queue is None:
            queue = self.llm.responses
        if not queue:
            raise AssertionError(
                f"Aucune réponse factice restante pour {self.schema.__name__}."
            )
        response = queue.pop(0)
        if isinstance(response, BaseException):
            raise response
        if callable(response):
            return response(messages)
        return response


class FakeLLM:
    """LLM factice compatible avec ``with_structured_output``."""

    def __init__(
        self,
        *,
        responses: list[Any] | None = None,
        by_schema: dict[type, list[Any]] | None = None,
    ) -> None:
        self.responses: list[Any] = list(responses or [])
        self.by_schema: dict[type, list[Any]] = {
            schema: list(queue) for schema, queue in (by_schema or {}).items()
        }
        self.calls: list[tuple[type, Any]] = []

    def with_structured_output(self, schema: type, **kwargs: Any) -> _FakeStructuredRunnable:
        return _FakeStructuredRunnable(self, schema)

    def calls_for(self, schema: type) -> list[Any]:
        return [messages for used_schema, messages in self.calls if used_schema is schema]


class FakeTavilyTool:
    """Outil Tavily factice : handler appelable, liste de réponses ou exception."""

    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def invoke(self, payload: dict[str, Any]) -> Any:
        self.calls.append(dict(payload))
        handler = self.handler
        if isinstance(handler, list):
            index = min(len(self.calls) - 1, len(handler) - 1)
            handler = handler[index]
        if isinstance(handler, BaseException):
            raise handler
        if callable(handler):
            return handler(payload, len(self.calls))
        return handler


def messages_text(messages: Any) -> str:
    parts: list[str] = []
    for message in messages:
        content = getattr(message, "content", message)
        parts.append(content if isinstance(content, str) else str(content))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Fabriques d'artefacts
# ---------------------------------------------------------------------------


def load_sample_rows() -> list[dict[str, Any]]:
    path = PROJECT_ROOT / "data" / "sample_portfolio.json"
    return json.loads(path.read_text(encoding="utf-8"))


def make_portfolio(
    rows: list[Any] | None = None,
    *,
    as_of: datetime = FIXED_NOW,
    source_path: str = "data/sample_portfolio.json",
) -> PortfolioReport:
    raw = load_sample_rows() if rows is None else rows
    return analyze_portfolio_rows(raw, as_of=as_of, source_path=source_path)


def make_small_portfolio(*, as_of: datetime = FIXED_NOW) -> PortfolioReport:
    """Portefeuille à deux symboles et deux secteurs pour les scénarios complets."""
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
    return make_portfolio(rows, as_of=as_of)


def make_source(
    source_id: str = "S1",
    *,
    title: str | None = None,
    url: str | None = None,
    domain: str = "example.com",
    published_date: date | None = date(2026, 12, 10),
) -> SearchSource:
    return SearchSource(
        id=source_id,
        title=title or f"Source {source_id}",
        url=url or f"https://{domain}/article-{source_id.lower()}",
        domain=domain,
        published_date=published_date,
        retrieved_at=FIXED_NOW,
        snippet=f"Extrait de la source {source_id}.",
        query="market outlook",
        score=0.9,
    )


def make_search_report(
    *,
    status: str = "complete",
    as_of: datetime = FIXED_NOW,
    sources: list[SearchSource] | None = None,
    claims: list[SearchClaim] | None = None,
    unavailable_topics: list[str] | None = None,
    unsearched_symbols: list[str] | None = None,
    issues: list[Any] | None = None,
    queries_failed: list[Any] | None = None,
    queries_executed: int = 3,
    queries_planned: list[SearchQuery] | None = None,
    notes: list[str] | None = None,
    retryable_failure: bool = False,
) -> SearchReport:
    if sources is None and status in ("complete", "partial"):
        sources = [
            make_source("S1", title="Marché : tendances récentes", domain="markets.example"),
            make_source(
                "S2",
                title="Secteur technologique : dynamique",
                domain="tech.example",
                published_date=None,
            ),
        ]
    if claims is None and status in ("complete", "partial"):
        claims = [
            SearchClaim(
                category="market_landscape",
                text="Les marchés actions ont évolué dans un contexte de taux stables.",
                source_ids=["S1"],
            ),
            SearchClaim(
                category="asset",
                text="Le secteur technologique reste sensible aux dépenses d'investissement.",
                source_ids=["S1", "S2"],
                symbols=["AAPL"],
            ),
            SearchClaim(
                category="risk",
                text="Une hausse des taux pourrait peser sur les valorisations.",
                source_ids=["S2"],
            ),
        ]
    return SearchReport(
        status=status,  # type: ignore[arg-type]
        as_of=as_of,
        queries_planned=queries_planned or [],
        queries_executed=queries_executed,
        queries_failed=queries_failed or [],
        sources=sources or [],
        claims=claims or [],
        unavailable_topics=unavailable_topics or [],
        unsearched_symbols=unsearched_symbols or [],
        issues=issues or [],
        notes=notes or [],
        retryable_failure=retryable_failure,
    )


def make_analysis(
    portfolio: PortfolioReport | None = None,
    search: SearchReport | None = None,
) -> tuple[PortfolioReport, SearchReport, AnalysisReport]:
    portfolio = portfolio or make_portfolio()
    search = search or make_search_report()
    analysis = build_analysis_report(portfolio, search)
    return portfolio, search, analysis


def make_search_synthesis(*, source_ids: list[str] | None = None) -> SearchSynthesis:
    ids = source_ids or ["S1"]
    return SearchSynthesis(
        claims=[
            SearchClaim(
                category="market_landscape",
                text="Le contexte de marché décrit par les sources est contrasté.",
                source_ids=[ids[0]],
            ),
            SearchClaim(
                category="risk",
                text="Les risques de taux et de concentration sont mentionnés.",
                source_ids=[ids[-1]],
                symbols=["AAPL"],
            ),
        ],
        unavailable_topics=["Données de valorisation temps réel non couvertes."],
    )


def make_report_draft(
    *,
    cited: str = "[S1]",
    evidence_refs: list[str] | None = None,
) -> ReportDraft:
    refs = evidence_refs or ["F1", "S1"]
    return ReportDraft(
        market_landscape=(
            "Le contexte de marché reste contrasté selon les sources consultées "
            f"{cited}. Les informations disponibles sont datées et doivent être "
            "lues avec prudence, sans extrapolation au-delà des sources citées."
        ),
        portfolio_overview=(
            "Le portefeuille est analysé sur la base de son coût d'acquisition. "
            "La répartition sectorielle et la concentration sont décrites dans le "
            "dossier de preuves, sans assimilation à une valeur de marché actuelle."
        ),
        investment_strategy=(
            "La stratégie observable se caractérise par une exposition sectorielle "
            "concentrée et des dates d'achat échelonnées. Aucune intention de "
            "l'investisseur n'est supposée au-delà des données fournies."
        ),
        performance_analysis=(
            "La valeur actuelle et le rendement ne sont pas calculables faute de prix "
            "de marché vérifiés et datés. Le coût d'acquisition ne constitue pas une "
            "performance ; seuls les faits disponibles sont présentés."
        ),
        recommendations=[
            Recommendation(
                title="Documenter la concentration sectorielle",
                observation="Un secteur représente une part majoritaire du coût d'acquisition.",
                evidence_refs=refs,
                rationale=(
                    "Cette concentration expose le portefeuille à des évolutions "
                    "sectorielles communes, ce qui justifie un examen documenté."
                ),
                limits="Constat descriptif fondé sur le coût d'acquisition, non sur la valeur actuelle.",
            )
        ],
        conclusion=(
            "Le rapport met en évidence les limites des données disponibles et la "
            "concentration du portefeuille. Il constitue une aide à l'analyse et non "
            "un conseil financier personnalisé."
        ),
    )


def make_english_report_draft(
    *,
    cited: str = "[S1]",
    evidence_refs: list[str] | None = None,
) -> ReportDraft:
    """Brouillon structuré en anglais pour les tests du mode ``en``."""
    refs = evidence_refs or ["F1", "S1"]
    return ReportDraft(
        market_landscape=(
            "The market context remains mixed according to the consulted sources "
            f"{cited}. The available information is dated and should be read with "
            "caution, without extrapolating beyond the cited sources."
        ),
        portfolio_overview=(
            "The portfolio is analysed on the basis of its acquisition cost. The "
            "sector allocation and concentration are described in the evidence pack, "
            "without treating the cost as a current market value."
        ),
        investment_strategy=(
            "The observable strategy is characterised by concentrated sector exposure "
            "and staggered purchase dates. No investor intention is assumed beyond "
            "the supplied data."
        ),
        performance_analysis=(
            "Current value and return cannot be calculated because no verified and "
            "dated market prices are available. Acquisition cost is not performance; "
            "only the available facts are presented."
        ),
        recommendations=[
            Recommendation(
                title="Document the sector concentration",
                observation="One sector accounts for a majority share of the acquisition cost.",
                evidence_refs=refs,
                rationale=(
                    "This concentration exposes the portfolio to common sector "
                    "developments, which warrants a documented review."
                ),
                limits="Descriptive finding based on acquisition cost, not current value.",
            )
        ],
        conclusion=(
            "The report highlights the limitations of the available data and the "
            "portfolio concentration. It is an analytical aid and not personalised "
            "financial advice."
        ),
    )
