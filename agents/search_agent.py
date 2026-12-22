"""Search Agent : collecte Tavily sourcée et synthèse structurée."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from config import ConfigurationError
from models.schemas import (
    AgentIssue,
    PortfolioReport,
    SearchClaim,
    SearchQuery,
    SearchQueryFailure,
    SearchReport,
    SearchSource,
    SearchSynthesis,
)
from services.portfolio_service import ensure_utc

DEFAULT_SNIPPET_CHARS = 500
DEFAULT_MAX_SOURCES = 24


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _has_token(text: str, token: str) -> bool:
    return re.search(rf"(?<![0-9a-z]){re.escape(token)}(?![0-9a-z])", text) is not None


def is_retryable_search_error(exc: BaseException) -> bool:
    """Classe une erreur Tavily en erreur transitoire ou définitive.

    Les erreurs d'authentification, de configuration et de requête invalide ne
    sont jamais reprises. Les timeouts, dépassements de quota et erreurs 5xx le
    sont une seule fois (la décision finale appartient au Supervisor).
    """
    if isinstance(exc, ConfigurationError):
        return False

    text = f"{type(exc).__name__} {exc}".lower()
    non_retryable_tokens = (
        "401",
        "403",
        "400",
        "422",
        "invalid api key",
        "invalid_api_key",
        "unauthorized",
        "forbidden",
        "missing api key",
        "not configured",
        "bad request",
    )
    if any(_has_token(text, token) for token in non_retryable_tokens):
        return False

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    retryable_tokens = (
        "408",
        "429",
        "432",
        "433",
        "500",
        "502",
        "503",
        "504",
        "timeout",
        "timed out",
        "deadline",
        "rate limit",
        "too many requests",
        "temporar",
        "connection",
        "network",
        "reset",
        "unavailable",
        "overloaded",
    )
    return any(token in text for token in retryable_tokens)


def parse_published_date(value: Any) -> date | None:
    """Convertit une date de publication Tavily en ``date`` si possible."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc).date()
        except (OverflowError, OSError, ValueError):
            return None
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not text:
        return None

    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(text)
        if parsed is not None:
            return parsed.date()
    except (TypeError, ValueError, IndexError):
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _clean_snippet(value: Any, max_chars: int) -> str:
    if not isinstance(value, str):
        return ""
    compact = " ".join(value.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1].rstrip() + "…"


def _normalize_url(url: Any) -> tuple[str, str] | None:
    """Retourne (url canonique, domaine) ou None si l'URL est inutilisable."""
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned:
        return None
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return None
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None
    domain = parsed.netloc.lower()
    if domain.startswith("www."):
        domain = domain[4:]
    canonical = parsed._replace(
        scheme=parsed.scheme.lower(), netloc=parsed.netloc.lower()
    ).geturl()
    canonical = canonical.split("#", 1)[0].rstrip("/")
    return canonical, domain


def _extract_result_items(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, dict):
        results = raw.get("results")
    elif isinstance(raw, list):
        results = raw
    else:
        raise ValueError(
            f"Réponse Tavily invalide : type {type(raw).__name__} inattendu."
        )
    if results is None:
        raise ValueError("Réponse Tavily invalide : champ 'results' absent.")
    if not isinstance(results, list):
        raise ValueError("Réponse Tavily invalide : 'results' doit être une liste.")
    return [item for item in results if isinstance(item, dict)]


def build_search_plan(
    portfolio: PortfolioReport,
    *,
    max_queries: int = 8,
    today: date | None = None,
) -> list[SearchQuery]:
    """Construit un plan de requêtes borné et priorisé.

    Priorité : une requête de conjoncture de marché, les symboles par poids
    décroissant, puis une requête sectorielle (secteur le plus exposé). Les
    emplacements restants sont utilisés pour d'autres secteurs ou symboles.
    """
    limit = max(1, int(max_queries))
    current_year = (today or date.today()).year
    plan: list[SearchQuery] = []

    plan.append(
        SearchQuery(
            query=f"stock market outlook major indices trends {current_year}",
            category="market",
            topic="general",
            time_range="week",
        )
    )

    symbols = [item.symbol for item in portfolio.position_weights]
    sectors = [item.sector for item in portfolio.sector_allocation]

    # Réserve un emplacement sectoriel lorsque le budget le permet.
    reserve_sector_slot = 1 if sectors and limit >= 3 else 0
    symbol_slots = max(limit - len(plan) - reserve_sector_slot, 0)

    for symbol in symbols[:symbol_slots]:
        plan.append(
            SearchQuery(
                query=f"{symbol} stock company news financial results outlook",
                category="symbol",
                topic="news",
                time_range="month",
                symbol=symbol,
            )
        )

    sector_index = 0
    if reserve_sector_slot and sectors:
        sector = sectors[sector_index]
        sector_index += 1
        plan.append(
            SearchQuery(
                query=f"{sector} sector trends outlook {current_year}",
                category="sector",
                topic="news",
                time_range="month",
                sector=sector,
            )
        )

    # Complète avec les secteurs suivants si des emplacements restent libres.
    while len(plan) < limit and sector_index < len(sectors):
        sector = sectors[sector_index]
        sector_index += 1
        plan.append(
            SearchQuery(
                query=f"{sector} sector trends outlook {current_year}",
                category="sector",
                topic="news",
                time_range="month",
                sector=sector,
            )
        )

    return plan[:limit]


def _dedupe_preserving_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _normalize_claims(
    synthesis: SearchSynthesis,
    valid_source_ids: set[str],
) -> tuple[list[SearchClaim], list[str], int]:
    """Filtre les citations inconnues et normalise les identifiants.

    Retourne (affirmations valides, identifiants de source invalides, nombre
    d'affirmations supprimées faute de source valide).
    """
    valid_claims: list[SearchClaim] = []
    invalid_ids: list[str] = []
    dropped = 0

    for claim in synthesis.claims:
        kept_ids: list[str] = []
        for raw_id in claim.source_ids:
            normalized = str(raw_id).strip().strip("[]").upper()
            if normalized in valid_source_ids:
                if normalized not in kept_ids:
                    kept_ids.append(normalized)
            elif normalized:
                invalid_ids.append(normalized)
        if not kept_ids:
            dropped += 1
            continue
        symbols = _dedupe_preserving_order(
            [str(symbol).upper() for symbol in claim.symbols]
        )
        valid_claims.append(
            SearchClaim(
                category=claim.category,
                text=claim.text,
                source_ids=kept_ids,
                symbols=symbols,
            )
        )

    return valid_claims, _dedupe_preserving_order(invalid_ids), dropped


class SearchAgent:
    """Agent de recherche : plan borné, appels Tavily, synthèse citée.

    Les dépendances (outil Tavily et LLM) sont injectées, ce qui permet de
    tester l'agent sans clé API ni appel réseau.
    """

    def __init__(
        self,
        *,
        tavily_tool: Any,
        llm: Any,
        max_queries: int = 8,
        max_sources: int = DEFAULT_MAX_SOURCES,
        snippet_chars: int = DEFAULT_SNIPPET_CHARS,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if max_queries < 1:
            raise ValueError("max_queries doit être supérieur ou égal à 1.")
        if max_sources < 1:
            raise ValueError("max_sources doit être supérieur ou égal à 1.")
        self.tavily_tool = tavily_tool
        self.llm = llm
        self.max_queries = max_queries
        self.max_sources = max_sources
        self.snippet_chars = snippet_chars
        self._clock = clock or _utc_now

    # ------------------------------------------------------------------
    # Exécution
    # ------------------------------------------------------------------

    def run(
        self,
        portfolio: PortfolioReport,
        *,
        instructions: str = "",
        as_of: datetime | None = None,
        max_queries: int | None = None,
    ) -> SearchReport:
        """Exécute la recherche et retourne toujours un ``SearchReport``."""
        search_time = ensure_utc(as_of if as_of is not None else self._clock())

        if not portfolio.is_usable:
            issue = AgentIssue(
                code="search_skipped_no_portfolio",
                message="Recherche ignorée : aucune position valide dans le portefeuille.",
                severity="warning",
            )
            return SearchReport(
                status="skipped",
                as_of=search_time,
                issues=[issue],
                unavailable_topics=["Portefeuille inutilisable : aucune recherche effectuée."],
            )

        effective_max_queries = (
            self.max_queries if max_queries is None else max(1, int(max_queries))
        )
        plan = build_search_plan(
            portfolio,
            max_queries=effective_max_queries,
            today=search_time.date(),
        )
        searched_symbols = {query.symbol for query in plan if query.symbol}
        all_symbols = [item.symbol for item in portfolio.position_weights]
        unsearched_symbols = [
            symbol for symbol in all_symbols if symbol not in searched_symbols
        ]

        issues: list[AgentIssue] = []
        notes: list[str] = []
        failures: list[SearchQueryFailure] = []
        sources: list[SearchSource] = []
        seen_urls: set[str] = set()
        queries_executed = 0
        omitted_for_limit = 0
        invalid_result_items = 0

        for query in plan:
            payload: dict[str, Any] = {"query": query.query, "topic": query.topic}
            if query.time_range is not None:
                payload["time_range"] = query.time_range
            try:
                raw_response = self.tavily_tool.invoke(payload)
                result_items = _extract_result_items(raw_response)
            except Exception as exc:  # noqa: BLE001 - toute panne outil est structurée
                error_text = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:300]
                retryable = is_retryable_search_error(exc)
                failures.append(
                    SearchQueryFailure(
                        query=query.query,
                        category=query.category,
                        error=error_text,
                        retryable=retryable,
                    )
                )
                issues.append(
                    AgentIssue(
                        code="search_query_failed",
                        message=(
                            f"Requête en échec ({'transitoire' if retryable else 'définitive'}) : "
                            f"{query.query} — {error_text}"
                        ),
                        severity="warning" if len(plan) > 1 else "error",
                    )
                )
                continue

            queries_executed += 1
            for item in result_items:
                normalized = _normalize_url(item.get("url"))
                if normalized is None:
                    invalid_result_items += 1
                    continue
                canonical_url, domain = normalized
                if canonical_url in seen_urls:
                    continue
                if len(sources) >= self.max_sources:
                    omitted_for_limit += 1
                    continue

                raw_title = item.get("title")
                title = (
                    raw_title.strip()
                    if isinstance(raw_title, str) and raw_title.strip()
                    else f"Source {domain}"
                )
                score: float | None = None
                raw_score = item.get("score")
                if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
                    try:
                        score = float(raw_score)
                    except (TypeError, ValueError):
                        score = None

                seen_urls.add(canonical_url)
                sources.append(
                    SearchSource(
                        id=f"S{len(sources) + 1}",
                        title=title[:300],
                        url=canonical_url,
                        domain=domain,
                        published_date=parse_published_date(
                            item.get("published_date") or item.get("published_at")
                        ),
                        retrieved_at=search_time,
                        snippet=_clean_snippet(
                            item.get("content") or item.get("snippet"),
                            self.snippet_chars,
                        ),
                        query=query.query,
                        score=score,
                    )
                )

        if invalid_result_items:
            notes.append(
                f"{invalid_result_items} résultat(s) sans URL HTTP(S) valide ont été ignorés."
            )
        if omitted_for_limit:
            notes.append(
                f"{omitted_for_limit} résultat(s) supplémentaire(s) ignoré(s) "
                f"(limite de {self.max_sources} sources)."
            )

        # --- Aucune requête n'a abouti ---
        if queries_executed == 0:
            retryable_failure = any(failure.retryable for failure in failures)
            issues.append(
                AgentIssue(
                    code="search_failed",
                    message=(
                        "Toutes les requêtes de recherche ont échoué "
                        f"({len(failures)} requête(s))."
                    ),
                    severity="error",
                )
            )
            return SearchReport(
                status="failed",
                as_of=search_time,
                queries_planned=plan,
                queries_executed=0,
                queries_failed=failures,
                unsearched_symbols=unsearched_symbols,
                issues=issues,
                notes=notes,
                unavailable_topics=["Aucune donnée de marché n'a pu être collectée."],
                retryable_failure=retryable_failure,
            )

        # --- Requêtes exécutées mais aucun résultat exploitable ---
        if not sources:
            issues.append(
                AgentIssue(
                    code="search_empty",
                    message="Aucun résultat exploitable retourné par Tavily.",
                    severity="warning",
                )
            )
            unavailable = ["Aucune information de marché pertinente retournée par les requêtes."]
            unavailable.extend(self._symbol_unavailability(unsearched_symbols))
            return SearchReport(
                status="empty",
                as_of=search_time,
                queries_planned=plan,
                queries_executed=queries_executed,
                queries_failed=failures,
                unsearched_symbols=unsearched_symbols,
                issues=issues,
                notes=notes,
                unavailable_topics=_dedupe_preserving_order(unavailable),
                retryable_failure=False,
            )

        # --- Synthèse LLM citée ---
        synthesis, synthesis_error, synthesis_warnings, synthesis_degraded = (
            self._synthesize(
                portfolio=portfolio,
                search_time=search_time,
                sources=sources,
                unsearched_symbols=unsearched_symbols,
                instructions=instructions,
            )
        )
        claims: list[SearchClaim] = []
        unavailable_topics: list[str] = []
        synthesis_usable = False

        for warning in synthesis_warnings:
            issues.append(
                AgentIssue(code="search_synthesis_warning", message=warning, severity="warning")
            )

        if synthesis is not None:
            claims = synthesis.claims
            unavailable_topics.extend(synthesis.unavailable_topics)
            synthesis_usable = bool(claims)
            if not synthesis_usable:
                issues.append(
                    AgentIssue(
                        code="search_synthesis_empty",
                        message=(
                            "La synthèse LLM n'a produit aucune affirmation citée exploitable."
                        ),
                        severity="warning",
                    )
                )
                unavailable_topics.append(
                    "Synthèse rédigée du contexte de marché indisponible (aucune affirmation citée)."
                )
        else:
            issues.append(
                AgentIssue(
                    code="search_synthesis_failed",
                    message=f"Synthèse LLM indisponible : {synthesis_error}",
                    severity="warning",
                )
            )
            notes.append(
                "Synthèse LLM non disponible : seules les sources brutes sont conservées."
            )
            unavailable_topics.append(
                "Synthèse rédigée du contexte de marché indisponible (échec du LLM de synthèse)."
            )

        unavailable_topics.extend(self._symbol_unavailability(unsearched_symbols))
        unavailable_topics = _dedupe_preserving_order(unavailable_topics)

        is_partial = bool(
            failures
            or unsearched_symbols
            or not synthesis_usable
            or synthesis_degraded
        )
        status = "partial" if is_partial else "complete"

        return SearchReport(
            status=status,  # type: ignore[arg-type]
            as_of=search_time,
            queries_planned=plan,
            queries_executed=queries_executed,
            queries_failed=failures,
            sources=sources,
            claims=claims,
            unavailable_topics=unavailable_topics,
            unsearched_symbols=unsearched_symbols,
            issues=issues,
            notes=notes,
            retryable_failure=False,
        )

    # ------------------------------------------------------------------
    # Synthèse structurée et réparation des citations
    # ------------------------------------------------------------------

    @staticmethod
    def _symbol_unavailability(unsearched_symbols: list[str]) -> list[str]:
        return [
            "Couverture de l'actif "
            f"{symbol} non incluse dans le plan de recherche (budget de requêtes atteint)."
            for symbol in unsearched_symbols
        ]

    def _invoke_structured(self, messages: list[Any]) -> SearchSynthesis:
        structured_llm = self.llm.with_structured_output(SearchSynthesis)
        result = structured_llm.invoke(messages)
        if isinstance(result, SearchSynthesis):
            return result
        if isinstance(result, dict):
            return SearchSynthesis.model_validate(result)
        if hasattr(result, "model_dump"):
            return SearchSynthesis.model_validate(result.model_dump())
        raise ValueError(
            f"Sortie structurée inattendue : {type(result).__name__}."
        )

    def _synthesize(
        self,
        *,
        portfolio: PortfolioReport,
        search_time: datetime,
        sources: list[SearchSource],
        unsearched_symbols: list[str],
        instructions: str,
    ) -> tuple[SearchSynthesis | None, str | None, list[str], bool]:
        """Retourne (synthèse, erreur fatale, avertissements, dégradé).

        ``dégradé`` vaut True lorsque des citations invalides n'ont pas pu être
        corrigées et que des affirmations ont dû être supprimées. En cas de
        citations inconnues, une seule tentative de réparation est demandée au
        LLM. Si elle échoue encore, les citations invalides sont filtrées et les
        affirmations sans source valide sont supprimées.
        """
        messages = self._build_synthesis_messages(
            portfolio=portfolio,
            search_time=search_time,
            sources=sources,
            unsearched_symbols=unsearched_symbols,
            instructions=instructions,
        )
        valid_ids = {source.id for source in sources}

        try:
            first = self._invoke_structured(messages)
        except Exception as exc:  # noqa: BLE001
            return (
                None,
                f"{type(exc).__name__}: {exc}".replace("\n", " ")[:300],
                [],
                False,
            )

        claims, invalid_ids, dropped = _normalize_claims(first, valid_ids)
        topics = _dedupe_preserving_order(first.unavailable_topics)
        if not invalid_ids and dropped == 0:
            return SearchSynthesis(claims=claims, unavailable_topics=topics), None, [], False

        repair_details = []
        if invalid_ids:
            repair_details.append(
                "identifiants de source inexistants : " + ", ".join(invalid_ids)
            )
        if dropped:
            repair_details.append(
                f"{dropped} affirmation(s) sans source valide"
            )
        repair_message = HumanMessage(
            content=(
                "Ta réponse précédente contient des citations invalides "
                f"({'; '.join(repair_details)}). Utilise uniquement les identifiants "
                f"présents dans les sources : {', '.join(sorted(valid_ids, key=lambda s: int(s[1:])))}. "
                "Réponds à nouveau avec le schéma demandé, sans aucune source inconnue."
            )
        )

        repair_history = [
            *messages,
            AIMessage(content=first.model_dump_json()),
            repair_message,
        ]
        try:
            second = self._invoke_structured(repair_history)
            claims2, invalid_ids2, dropped2 = _normalize_claims(second, valid_ids)
            topics2 = _dedupe_preserving_order(second.unavailable_topics)
            if not invalid_ids2 and dropped2 == 0:
                return (
                    SearchSynthesis(claims=claims2, unavailable_topics=topics2),
                    None,
                    ["Synthèse réparée après détection de citations invalides."],
                    False,
                )
            warning = (
                "Citations invalides persistantes après réparation : les identifiants "
                "inconnus ont été filtrés et les affirmations sans source valide supprimées."
            )
            return (
                SearchSynthesis(claims=claims2, unavailable_topics=topics2),
                None,
                [warning],
                True,
            )
        except Exception:  # noqa: BLE001 - on conserve la première synthèse filtrée
            warning = (
                "Réparation de la synthèse impossible : les identifiants inconnus ont été "
                "filtrés et les affirmations sans source valide supprimées."
            )
            return (
                SearchSynthesis(claims=claims, unavailable_topics=topics),
                None,
                [warning],
                True,
            )

    def _build_synthesis_messages(
        self,
        *,
        portfolio: PortfolioReport,
        search_time: datetime,
        sources: list[SearchSource],
        unsearched_symbols: list[str],
        instructions: str,
    ) -> list[Any]:
        system_prompt = (
            "Tu es un analyste de marché factuel. Tu travailles exclusivement à partir "
            "des extraits de sources fournis ci-dessous.\n"
            "Règles impératives :\n"
            "1. Chaque affirmation doit citer au moins un identifiant de source existant "
            "(par exemple S1 ou S3) dans le champ source_ids.\n"
            "2. N'invente aucun chiffre, cours, objectif de cours, performance, date ou "
            "source. N'attribue pas une information à une source qui ne la contient pas.\n"
            "3. N'extrais et n'utilise aucun cours boursier pour valoriser le portefeuille ; "
            "la valorisation actuelle n'est pas l'objet de cette synthèse.\n"
            "4. Ne formule aucune instruction d'achat ou de vente et ne donne pas de conseil "
            "personnalisé.\n"
            "5. Si une information est absente ou non datée, ne la présente pas comme un fait "
            "établi ; signale les sujets non couverts dans unavailable_topics.\n"
            "6. Classe chaque affirmation dans une catégorie : market_landscape (conjoncture), "
            "asset (élément propre à un actif), trend (tendance) ou risk (risque ou catalyseur).\n"
            "7. Rédige en français, de façon concise et neutre (6 à 12 affirmations maximum)."
        )

        lines: list[str] = [
            f"Date d'analyse (UTC) : {search_time.date().isoformat()}",
            "",
            "Portefeuille (poids fondés sur le coût d'acquisition, pas sur la valeur de marché) :",
        ]
        for item in portfolio.position_weights:
            lines.append(
                f"- {item.symbol} : {item.weight * 100:.1f} % du coût d'acquisition "
                f"({', '.join(item.sectors)})"
            )
        lines.append("")
        lines.append("Secteurs :")
        for sector in portfolio.sector_allocation:
            lines.append(
                f"- {sector.sector} : {sector.weight * 100:.1f} % du coût d'acquisition"
            )
        if unsearched_symbols:
            lines.append("")
            lines.append(
                "Actifs non couverts par le plan de recherche : "
                + ", ".join(unsearched_symbols)
            )
        lines.append("")
        lines.append("Sources disponibles :")
        for source in sources:
            published = (
                source.published_date.isoformat()
                if source.published_date is not None
                else "inconnue"
            )
            lines.extend(
                [
                    f"[{source.id}] {source.title}",
                    f"Domaine : {source.domain}",
                    f"Date de publication : {published}",
                    f"Date de consultation : {source.retrieved_at.date().isoformat()}",
                    f"URL : {source.url}",
                    f"Extrait : {source.snippet or '(extrait vide)'}",
                    "",
                ]
            )
        if instructions.strip():
            lines.extend(
                [
                    "Consigne du Supervisor pour cette synthèse :",
                    instructions.strip()[:800],
                    "",
                ]
            )
        lines.append(
            "Produis maintenant la synthèse structurée demandée, en respectant strictement "
            "les identifiants de source fournis."
        )
        return [
            SystemMessage(content=system_prompt),
            HumanMessage(content="\n".join(lines)),
        ]
