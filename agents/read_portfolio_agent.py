"""Read Portfolio Agent : chargement et analyse du portefeuille fourni."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from models.schemas import AgentIssue, PortfolioReport
from services.portfolio_service import (
    DEFAULT_ASSUMPTIONS,
    analyze_portfolio_rows,
    ensure_utc,
)
from tools.portfolio_tools import DEFAULT_MAX_FILE_SIZE_MB, PortfolioReadError, load_portfolio_json


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ReadPortfolioAgent:
    """Agent déterministe : aucune interprétation LLM n'est nécessaire.

    Il lit le fichier via ``portfolio_tools`` puis délègue la validation et les
    calculs à ``portfolio_service``. Toute erreur de lecture est convertie en
    ``PortfolioReport`` avec le statut ``failed`` afin que le workflow puisse
    la traiter sans exception non contrôlée.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
        max_file_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
    ) -> None:
        self._clock = clock or _utc_now
        self.max_file_size_mb = max_file_size_mb

    def run(
        self,
        portfolio_path: str | Path | None,
        *,
        as_of: datetime | None = None,
        source_label: str | None = None,
    ) -> PortfolioReport:
        analysis_time = ensure_utc(as_of if as_of is not None else self._clock())
        if source_label is not None and str(source_label).strip():
            # Libellé d'affichage (ex. nom d'un fichier importé) sans exposer
            # le chemin temporaire ou absolu réel.
            source_path = str(source_label).strip()
        else:
            source_path = str(portfolio_path) if portfolio_path is not None else None

        try:
            raw_rows = load_portfolio_json(
                portfolio_path,  # type: ignore[arg-type]
                max_file_size_mb=self.max_file_size_mb,
            )
        except PortfolioReadError as exc:
            issue = AgentIssue(code=exc.code, message=exc.message, severity="error")
            return PortfolioReport(
                status="failed",
                as_of=analysis_time,
                source_path=source_path,
                issues=[issue],
                assumptions=list(DEFAULT_ASSUMPTIONS),
                error_count=1,
                warning_count=0,
            )

        return analyze_portfolio_rows(
            raw_rows,
            as_of=analysis_time,
            source_path=source_path,
        )
