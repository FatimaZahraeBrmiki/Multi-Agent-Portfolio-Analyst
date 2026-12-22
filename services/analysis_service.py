"""Consolidation déterministe du portefeuille et du contexte de marché."""

from __future__ import annotations

from datetime import datetime

from models.schemas import (
    AnalysisFinding,
    AnalysisReport,
    ConcentrationAssessment,
    PortfolioReport,
    SearchReport,
    UnavailableMetric,
)

HHI_LOW_THRESHOLD = 0.15
HHI_HIGH_THRESHOLD = 0.25

METHODOLOGY_NOTES: list[str] = [
    "Le HHI est calculé sur des poids en fractions (somme des carrés des poids, comprise entre 0 et 1) à partir du coût d'acquisition.",
    "Seuils indicatifs internes : HHI < 0,15 = concentration faible ; de 0,15 à 0,25 = modérée ; > 0,25 = élevée. Ces seuils sont descriptifs et ne constituent pas une norme réglementaire.",
    "Les poids et la répartition sectorielle portent sur le coût d'acquisition, et non sur la valeur de marché actuelle.",
    "Aucune valeur actuelle, plus-value ou rendement n'est calculé sans cours vérifié et daté ; aucun cours n'est extrait des snippets de recherche.",
]


def hhi_level(hhi: float) -> str:
    """Qualifie un HHI selon les seuils indicatifs documentés."""
    if hhi < HHI_LOW_THRESHOLD:
        return "faible"
    if hhi <= HHI_HIGH_THRESHOLD:
        return "modérée"
    return "élevée"


def _format_money(amount: float) -> str:
    return f"{amount:,.2f}".replace(",", " ")


def _format_pct(weight: float) -> str:
    return f"{weight * 100:.1f} %"


def _unavailable_metrics() -> list[UnavailableMetric]:
    return [
        UnavailableMetric(
            metric="Valeur actuelle du portefeuille",
            reason=(
                "Aucun prix de marché actuel ni date de valorisation ne figure dans "
                "le portefeuille ; aucun cours n'est extrait des résultats de recherche."
            ),
            required_data=(
                "Cours vérifié et daté pour chaque position, dans une devise de "
                "référence cohérente."
            ),
        ),
        UnavailableMetric(
            metric="Plus-value latente et rendement",
            reason=(
                "Ces indicateurs dépendent d'une valeur actuelle indisponible ; le "
                "coût d'acquisition n'est pas une valeur de marché."
            ),
            required_data="Valorisation actuelle vérifiée et datée.",
        ),
        UnavailableMetric(
            metric="Volatilité, bêta, VaR et ratio de Sharpe",
            reason=(
                "Aucun historique de prix ni indice de référence n'est fourni pour "
                "estimer le risque de marché."
            ),
            required_data="Séries de prix historiques et indice de référence.",
        ),
        UnavailableMetric(
            metric="Exposition par devise et zone géographique",
            reason=(
                "La devise de cotation et la zone géographique ne figurent pas dans "
                "le schéma d'entrée."
            ),
            required_data="Devise et pays/zone par position.",
        ),
    ]


def build_analysis_report(
    portfolio: PortfolioReport,
    search: SearchReport | None,
    *,
    as_of: datetime | None = None,
) -> AnalysisReport:
    """Produit les constats et limites exploitables par le Document Writer.

    Le service n'invente aucune métrique : il ne combine que des faits calculés
    sur le portefeuille et des affirmations déjà citées par le Search Agent.
    """
    if not portfolio.is_usable:
        raise ValueError("Impossible de construire l'analyse : portefeuille inutilisable.")

    analysis_time = as_of or portfolio.as_of
    if analysis_time.tzinfo is None:
        from services.portfolio_service import ensure_utc

        analysis_time = ensure_utc(analysis_time)

    concentration = ConcentrationAssessment(
        sector_hhi=portfolio.sector_hhi,
        position_hhi=portfolio.position_hhi,
        sector_level=hhi_level(portfolio.sector_hhi),  # type: ignore[arg-type]
        position_level=hhi_level(portfolio.position_hhi),  # type: ignore[arg-type]
    )

    top_sector = portfolio.sector_allocation[0] if portfolio.sector_allocation else None
    top_position = portfolio.position_weights[0] if portfolio.position_weights else None
    top3_sectors_weight = sum(item.weight for item in portfolio.sector_allocation[:3])

    search_status = search.status if search is not None else "skipped"
    market_context_available = bool(
        search is not None and search.has_market_context
    )
    source_count = len(search.sources) if search is not None else 0
    claim_count = len(search.claims) if search is not None else 0

    findings: list[AnalysisFinding] = []

    def add_finding(
        category: str,
        statement: str,
        *,
        kind: str = "fact",
    ) -> None:
        findings.append(
            AnalysisFinding(
                id=f"F{len(findings) + 1}",
                category=category,  # type: ignore[arg-type]
                statement=statement,
                kind=kind,  # type: ignore[arg-type]
            )
        )

    add_finding(
        "portfolio",
        (
            f"Le portefeuille analysé totalise {portfolio.valid_rows} ligne(s) valide(s), "
            f"{portfolio.position_count} symbole(s) distinct(s) et {portfolio.sector_count} "
            f"secteur(s), pour un coût d'acquisition cumulé de "
            f"{_format_money(portfolio.total_invested)} (unité monétaire non précisée)."
        ),
    )

    if top_sector is not None:
        sector_sentence = (
            f"Le secteur le plus exposé est {top_sector.sector} avec "
            f"{_format_pct(top_sector.weight)} du coût d'acquisition "
            f"({_format_money(top_sector.amount)})."
        )
        if portfolio.sector_count > 1:
            sector_sentence += (
                f" Les trois premiers secteurs cumulent {_format_pct(top3_sectors_weight)}."
            )
        add_finding("allocation", sector_sentence)

    add_finding(
        "concentration",
        (
            f"Le HHI sectoriel s'établit à {concentration.sector_hhi:.3f}, soit une "
            f"concentration {concentration.sector_level} selon les seuils indicatifs retenus."
        ),
    )

    if top_position is not None:
        add_finding(
            "concentration",
            (
                f"Le symbole {top_position.symbol} constitue la première position avec "
                f"{_format_pct(top_position.weight)} du coût d'acquisition ; les trois "
                f"premières positions pondèrent {_format_pct(portfolio.top3_weight)} "
                "de l'ensemble."
            ),
        )

    add_finding(
        "concentration",
        (
            f"Le HHI par position (symboles agrégés) s'établit à "
            f"{concentration.position_hhi:.3f}, soit une concentration "
            f"{concentration.position_level} selon les seuils indicatifs retenus."
        ),
    )

    if portfolio.oldest_purchase_date is not None and portfolio.newest_purchase_date is not None:
        add_finding(
            "holding_period",
            (
                f"L'ancienneté moyenne pondérée par le coût est de "
                f"{portfolio.cost_weighted_average_age_days:.1f} jours "
                f"(environ {portfolio.cost_weighted_average_age_days / 365.25:.1f} an(s)) ; "
                f"les dates d'achat s'échelonnent du "
                f"{portfolio.oldest_purchase_date.isoformat()} au "
                f"{portfolio.newest_purchase_date.isoformat()}."
            ),
        )

    if portfolio.invalid_rows > 0:
        add_finding(
            "data_quality",
            (
                f"{portfolio.invalid_rows} ligne(s) sur {portfolio.total_rows} ont été "
                f"exclues car invalides ; les indicateurs portent uniquement sur les "
                f"{portfolio.valid_rows} lignes valides."
            ),
            kind="limitation",
        )
    if portfolio.warning_count > 0:
        add_finding(
            "data_quality",
            (
                f"{portfolio.warning_count} avertissement(s) de qualité ont été relevés "
                "sur les lignes retenues (doublons potentiels, écarts entre coût déclaré "
                "et quantité × prix d'achat, ou secteurs incohérents)."
            ),
            kind="limitation",
        )
    if portfolio.invalid_rows == 0 and portfolio.warning_count == 0:
        add_finding(
            "data_quality",
            "Aucune anomalie de validation n'a été détectée sur les lignes du portefeuille.",
        )

    add_finding(
        "performance",
        (
            "La valeur actuelle, la plus-value latente et le rendement ne peuvent pas "
            "être calculés : le portefeuille ne fournit aucun prix de marché actuel ni "
            "date de valorisation, et aucun cours n'est extrait des résultats de recherche."
        ),
        kind="limitation",
    )

    if market_context_available and search is not None:
        risk_claims = sum(1 for claim in search.claims if claim.category == "risk")
        add_finding(
            "market_context",
            (
                f"Contexte de marché : {source_count} source(s) datée(s) et "
                f"{claim_count} affirmation(s) citée(s) retenues par le Search Agent "
                f"(statut : {search_status}), dont {risk_claims} portant sur des risques "
                "ou catalyseurs identifiés."
            ),
        )
    elif search is None or search_status == "skipped":
        add_finding(
            "market_context",
            (
                "Recherche de marché non effectuée : l'analyse se limite aux données "
                "du portefeuille et aucun élément de conjoncture externe n'est mobilisé."
            ),
            kind="limitation",
        )
    else:
        add_finding(
            "market_context",
            (
                "Aucune synthèse de marché exploitable n'est disponible "
                f"(statut de la recherche : {search_status}) ; le rapport le signale "
                "explicitement sans extrapoler de tendance."
            ),
            kind="limitation",
        )

    add_finding(
        "risk",
        (
            "Les indicateurs de risque de marché (volatilité, bêta, VaR, ratio de "
            "Sharpe) ne sont pas calculables sans historique de prix ni indice de "
            "référence ; seule la concentration au coût d'acquisition est quantifiée."
        ),
        kind="limitation",
    )
    add_finding(
        "risk",
        (
            "L'exposition par devise et par zone géographique n'est pas déterminable : "
            "ces informations ne figurent pas dans le schéma du portefeuille."
        ),
        kind="limitation",
    )

    return AnalysisReport(
        status="complete",
        as_of=analysis_time,
        total_invested=portfolio.total_invested,
        position_count=portfolio.position_count,
        sector_count=portfolio.sector_count,
        concentration=concentration,
        top_sector=top_sector,
        top_position=top_position,
        cost_weighted_average_age_days=portfolio.cost_weighted_average_age_days,
        findings=findings,
        unavailable_metrics=_unavailable_metrics(),
        market_context_available=market_context_available,
        search_status=search_status,
        source_count=source_count,
        claim_count=claim_count,
        methodology_notes=list(METHODOLOGY_NOTES),
    )
