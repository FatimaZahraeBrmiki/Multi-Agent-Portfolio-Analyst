"""Validation et analyse déterministes d'un portefeuille JSON."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timezone
from typing import Any

from pydantic import ValidationError

from models.schemas import (
    AgentIssue,
    PortfolioPosition,
    PortfolioPositionInput,
    PortfolioReport,
    PositionWeight,
    SectorAllocation,
)

DEFAULT_ASSUMPTIONS: list[str] = [
    "Les montants sont supposés exprimés dans une même devise, non précisée par le schéma ; aucune conversion n'est effectuée.",
    "Le coût d'acquisition retenu est le champ `total_invested` déclaré ; il ne représente pas une valeur de marché actuelle.",
    "Les positions sont agrégées par symbole pour les poids et la concentration ; la répartition sectorielle utilise le secteur déclaré de chaque ligne.",
]

_FIELD_LABELS = {
    "symbol": "symbole",
    "sector": "secteur",
    "quantity": "quantité",
    "purchase_price": "prix d'achat",
    "total_invested": "montant total investi",
    "purchase_date": "date d'achat",
}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def ensure_utc(value: datetime | None) -> datetime:
    if value is None:
        return _utc_now()
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _count_issues(issues: list[AgentIssue]) -> tuple[int, int]:
    errors = sum(1 for issue in issues if issue.severity == "error")
    warnings = sum(1 for issue in issues if issue.severity == "warning")
    return errors, warnings


def _failed_report(
    *,
    as_of: datetime,
    source_path: str | None,
    total_rows: int,
    issues: list[AgentIssue],
) -> PortfolioReport:
    error_count, warning_count = _count_issues(issues)
    return PortfolioReport(
        status="failed",
        as_of=as_of,
        source_path=source_path,
        total_rows=total_rows,
        valid_rows=0,
        invalid_rows=total_rows,
        issues=issues,
        assumptions=list(DEFAULT_ASSUMPTIONS),
        error_count=error_count,
        warning_count=warning_count,
    )


def _format_pydantic_error(error: dict[str, Any]) -> tuple[str | None, str]:
    """Traduit une erreur Pydantic en message court et lisible."""
    location = [str(part) for part in error.get("loc", ()) if part != "__root__"]
    field = location[0] if location else None
    error_type = str(error.get("type", ""))
    context = error.get("ctx") or {}
    raw_message = str(error.get("msg", "valeur invalide"))

    if error_type == "missing":
        message = "champ requis manquant"
    elif error_type == "greater_than":
        message = f"doit être strictement supérieur à {context.get('gt')}"
    elif error_type == "value_error":
        message = raw_message.removeprefix("Value error, ")
    elif error_type in {"float_parsing", "int_parsing", "float_type", "string_type"}:
        message = "type de valeur invalide"
    elif error_type == "string_too_short":
        message = "chaîne trop courte"
    elif error_type == "date_from_datetime_parsing":
        message = "date invalide (format attendu AAAA-MM-JJ)"
    else:
        message = raw_message
    return field, message


def _field_label(field: str | None) -> str:
    if not field:
        return "ligne"
    return _FIELD_LABELS.get(field, field)


def analyze_portfolio_rows(
    raw_rows: Any,
    *,
    as_of: datetime | None = None,
    source_path: str | None = None,
    cost_tolerance_ratio: float = 0.01,
    cost_tolerance_abs: float = 1.0,
) -> PortfolioReport:
    """Valide les lignes brutes et calcule les indicateurs disponibles.

    Règles principales :
    - chaque ligne est validée indépendamment ; une ligne invalide est exclue
      et signalée sans interrompre l'analyse des autres ;
    - une date d'achat future est refusée ;
    - le champ déclaré ``total_invested`` sert de coût d'acquisition ;
    - un écart significatif avec ``quantity * purchase_price`` est signalé ;
    - aucune valeur actuelle ni performance n'est calculée ici.
    """
    analysis_time = ensure_utc(as_of)
    analysis_date: date = analysis_time.date()
    issues: list[AgentIssue] = []

    if not isinstance(raw_rows, list):
        issues.append(
            AgentIssue(
                code="invalid_structure",
                message="La racine des données doit être une liste de positions.",
                severity="error",
            )
        )
        return _failed_report(
            as_of=analysis_time,
            source_path=source_path,
            total_rows=0,
            issues=issues,
        )

    total_rows = len(raw_rows)
    if total_rows == 0:
        issues.append(
            AgentIssue(
                code="empty_portfolio",
                message="Le portefeuille est vide : aucune position à analyser.",
                severity="error",
            )
        )
        return _failed_report(
            as_of=analysis_time,
            source_path=source_path,
            total_rows=0,
            issues=issues,
        )

    positions: list[PortfolioPosition] = []
    seen_rows: dict[tuple[Any, ...], int] = {}

    for row_number, item in enumerate(raw_rows, start=1):
        if not isinstance(item, dict):
            issues.append(
                AgentIssue(
                    code="invalid_row_type",
                    message=(
                        f"Ligne {row_number} : un objet JSON est attendu, "
                        f"reçu {type(item).__name__}."
                    ),
                    severity="error",
                    row_number=row_number,
                )
            )
            continue

        try:
            parsed = PortfolioPositionInput.model_validate(item)
        except ValidationError as exc:
            for error in exc.errors():
                field, message = _format_pydantic_error(error)
                issues.append(
                    AgentIssue(
                        code="invalid_field",
                        message=(
                            f"Ligne {row_number} : {_field_label(field)} — {message}."
                        ),
                        severity="error",
                        row_number=row_number,
                        field=field,
                    )
                )
            continue

        if parsed.purchase_date > analysis_date:
            issues.append(
                AgentIssue(
                    code="future_purchase_date",
                    message=(
                        f"Ligne {row_number} : date d'achat future "
                        f"({parsed.purchase_date.isoformat()} > {analysis_date.isoformat()})."
                    ),
                    severity="error",
                    row_number=row_number,
                    field="purchase_date",
                )
            )
            continue

        position = PortfolioPosition(**parsed.model_dump(), row_number=row_number)
        positions.append(position)

        duplicate_key = (
            position.symbol,
            position.sector,
            position.quantity,
            position.purchase_price,
            position.total_invested,
            position.purchase_date,
        )
        if duplicate_key in seen_rows:
            issues.append(
                AgentIssue(
                    code="duplicate_position",
                    message=(
                        f"Ligne {row_number} : position identique à la ligne "
                        f"{seen_rows[duplicate_key]} (doublon potentiel, conservée)."
                    ),
                    severity="warning",
                    row_number=row_number,
                )
            )
        else:
            seen_rows[duplicate_key] = row_number

    if not positions:
        issues.append(
            AgentIssue(
                code="no_valid_positions",
                message="Aucune position valide : le portefeuille ne peut pas être analysé.",
                severity="error",
            )
        )
        return _failed_report(
            as_of=analysis_time,
            source_path=source_path,
            total_rows=total_rows,
            issues=issues,
        )

    # Contrôle de cohérence entre total_invested et quantity * purchase_price.
    for position in positions:
        computed = position.quantity * position.purchase_price
        difference = position.total_invested - computed
        tolerance = max(
            cost_tolerance_abs, cost_tolerance_ratio * abs(position.total_invested)
        )
        if abs(difference) > tolerance:
            issues.append(
                AgentIssue(
                    code="cost_inconsistency",
                    message=(
                        f"Ligne {position.row_number} ({position.symbol}) : "
                        f"total_invested={position.total_invested:.2f} diffère de "
                        f"quantity × purchase_price={computed:.2f} "
                        f"(écart={difference:+.2f}, tolérance=±{tolerance:.2f}). "
                        "Le total_invested déclaré est conservé."
                    ),
                    severity="warning",
                    row_number=position.row_number,
                    field="total_invested",
                )
            )

    # Contrôle de cohérence du secteur pour un même symbole.
    lots_by_symbol: dict[str, list[PortfolioPosition]] = defaultdict(list)
    for position in positions:
        lots_by_symbol[position.symbol].append(position)

    for symbol, lots in lots_by_symbol.items():
        sectors = sorted({lot.sector for lot in lots})
        if len(sectors) > 1:
            row_list = ", ".join(str(lot.row_number) for lot in lots)
            issues.append(
                AgentIssue(
                    code="inconsistent_sector",
                    message=(
                        f"Le symbole {symbol} apparaît avec plusieurs secteurs "
                        f"({', '.join(sectors)}) aux lignes {row_list}."
                    ),
                    severity="warning",
                )
            )

    # --- Calculs déterministes sur le coût d'acquisition ---
    total_invested_raw = sum(position.total_invested for position in positions)

    sector_lots: dict[str, list[PortfolioPosition]] = defaultdict(list)
    for position in positions:
        sector_lots[position.sector].append(position)

    sector_allocation: list[SectorAllocation] = []
    for sector, lots in sector_lots.items():
        amount = sum(lot.total_invested for lot in lots)
        sector_allocation.append(
            SectorAllocation(
                sector=sector,
                amount=round(amount, 2),
                weight=round(amount / total_invested_raw, 6),
                lots=len(lots),
            )
        )
    sector_allocation.sort(key=lambda item: (-item.amount, item.sector))

    position_weights: list[PositionWeight] = []
    raw_amounts_by_symbol: dict[str, float] = {}
    for symbol, lots in lots_by_symbol.items():
        amount = sum(lot.total_invested for lot in lots)
        raw_amounts_by_symbol[symbol] = amount
        position_weights.append(
            PositionWeight(
                symbol=symbol,
                amount=round(amount, 2),
                weight=round(amount / total_invested_raw, 6),
                lots=len(lots),
                sectors=sorted({lot.sector for lot in lots}),
            )
        )
    position_weights.sort(key=lambda item: (-raw_amounts_by_symbol[item.symbol], item.symbol))

    raw_sector_amounts: dict[str, float] = {
        sector: sum(lot.total_invested for lot in lots)
        for sector, lots in sector_lots.items()
    }
    sector_hhi = sum((amount / total_invested_raw) ** 2 for amount in raw_sector_amounts.values())
    position_hhi = sum(
        (amount / total_invested_raw) ** 2 for amount in raw_amounts_by_symbol.values()
    )

    sorted_raw_weights = sorted(
        (amount / total_invested_raw for amount in raw_amounts_by_symbol.values()),
        reverse=True,
    )
    top_position_weight = sorted_raw_weights[0]
    top3_weight = sum(sorted_raw_weights[:3])

    weighted_age = sum(
        position.total_invested * (analysis_date - position.purchase_date).days
        for position in positions
    ) / total_invested_raw

    error_count, warning_count = _count_issues(issues)
    invalid_rows = total_rows - len(positions)
    status: str = "partial" if invalid_rows > 0 else "complete"

    return PortfolioReport(
        status=status,  # type: ignore[arg-type]
        as_of=analysis_time,
        source_path=source_path,
        total_rows=total_rows,
        valid_rows=len(positions),
        invalid_rows=invalid_rows,
        positions=positions,
        total_invested=round(total_invested_raw, 2),
        position_count=len(position_weights),
        sector_count=len(sector_allocation),
        sector_allocation=sector_allocation,
        position_weights=position_weights,
        top_position_weight=round(top_position_weight, 6),
        top3_weight=round(top3_weight, 6),
        sector_hhi=round(sector_hhi, 6),
        position_hhi=round(position_hhi, 6),
        cost_weighted_average_age_days=round(weighted_age, 1),
        oldest_purchase_date=min(position.purchase_date for position in positions),
        newest_purchase_date=max(position.purchase_date for position in positions),
        error_count=error_count,
        warning_count=warning_count,
        issues=issues,
        assumptions=list(DEFAULT_ASSUMPTIONS),
    )
