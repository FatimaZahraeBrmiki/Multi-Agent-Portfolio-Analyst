"""État partagé du workflow LangGraph et structures de trace."""

from __future__ import annotations

import operator
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict
from uuid import uuid4

from pydantic import BaseModel, Field

from models.schemas import (
    AnalysisReport,
    PortfolioReport,
    ReportArtifact,
    SearchReport,
    SupervisorDecision,
)

DEFAULT_USER_REQUEST = "Analyser le portefeuille et produire un rapport détaillé."
DEFAULT_MAX_STEPS = 12

WorkflowStatus = Literal["pending", "completed", "partial", "failed"]
ReportLanguage = Literal["fr", "en"]


class TraceEvent(BaseModel):
    """Événement horodaté du déroulement du workflow (affichable dans l'UI)."""

    step: int = Field(ge=0)
    node: str
    summary: str
    action: str | None = None
    at: datetime


class PortfolioGraphState(TypedDict, total=False):
    """État partagé entre le Supervisor et les nœuds agents.

    Les nœuds ne s'appellent jamais directement : ils lisent les artefacts
    déposés dans cet état et retournent uniquement leurs mises à jour. Les
    champs ``trace``, ``errors`` et ``supervisor_history`` sont cumulatifs
    (réducteur ``operator.add``).
    """

    # --- Paramètres de la requête ---
    execution_id: str
    user_request: str
    portfolio_path: str
    portfolio_label: str | None
    search_enabled: bool
    language: ReportLanguage
    max_steps: int
    output_dir: str | None

    # --- Artefacts produits par les agents / services ---
    portfolio: PortfolioReport | None
    search: SearchReport | None
    analysis: AnalysisReport | None
    report: ReportArtifact | None

    # --- Pilotage par le Supervisor ---
    current_action: str | None
    supervisor_decision: SupervisorDecision | None
    instructions: str
    supervisor_history: Annotated[list[dict[str, Any]], operator.add]

    # --- Compteurs et diagnostics ---
    search_attempts: int
    writer_attempts: int
    search_retryable: bool
    search_error: str | None
    analysis_error: str | None
    report_validation_feedback: list[str]
    step_count: int

    # --- Journalisation et résultat final ---
    trace: Annotated[list[TraceEvent], operator.add]
    errors: Annotated[list[str], operator.add]
    status: WorkflowStatus
    final_summary: str


def make_initial_state(
    portfolio_path: str | Path,
    *,
    search_enabled: bool = True,
    language: ReportLanguage = "fr",
    user_request: str = DEFAULT_USER_REQUEST,
    max_steps: int = DEFAULT_MAX_STEPS,
    output_dir: str | Path | None = None,
    portfolio_label: str | None = None,
    execution_id: str | None = None,
) -> PortfolioGraphState:
    """Construit l'état initial complet fourni au graphe LangGraph."""
    if language not in ("fr", "en"):
        raise ValueError("language doit être 'fr' ou 'en'.")
    if max_steps < 1:
        raise ValueError("max_steps doit être supérieur ou égal à 1.")

    cleaned_request = user_request.strip() if isinstance(user_request, str) else ""
    cleaned_label = (
        str(portfolio_label).strip()
        if portfolio_label is not None and str(portfolio_label).strip()
        else None
    )
    resolved_execution_id = (
        str(execution_id).strip()
        if execution_id is not None and str(execution_id).strip()
        else uuid4().hex[:8]
    )
    return {
        "execution_id": resolved_execution_id,
        "user_request": cleaned_request or DEFAULT_USER_REQUEST,
        "portfolio_path": str(portfolio_path),
        "portfolio_label": cleaned_label,
        "search_enabled": bool(search_enabled),
        "language": language,
        "max_steps": int(max_steps),
        "output_dir": str(output_dir) if output_dir is not None else None,
        "portfolio": None,
        "search": None,
        "analysis": None,
        "report": None,
        "current_action": None,
        "supervisor_decision": None,
        "instructions": "",
        "supervisor_history": [],
        "search_attempts": 0,
        "writer_attempts": 0,
        "search_retryable": False,
        "search_error": None,
        "analysis_error": None,
        "report_validation_feedback": [],
        "step_count": 0,
        "trace": [],
        "errors": [],
        "status": "pending",
        "final_summary": "",
    }
