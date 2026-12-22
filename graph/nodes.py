"""Nœuds du graphe LangGraph : Supervisor, agents et finalisation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from agents.doc_writer_agent import DocWriterAgent
from agents.read_portfolio_agent import ReadPortfolioAgent
from agents.search_agent import SearchAgent
from agents.supervisor import TeamSupervisor
from graph.state import (
    DEFAULT_MAX_STEPS,
    DEFAULT_USER_REQUEST,
    PortfolioGraphState,
    TraceEvent,
    WorkflowStatus,
)
from models.schemas import (
    AgentIssue,
    AnalysisReport,
    NextAction,
    ReportArtifact,
    SearchReport,
    SupervisorBrief,
)
from services.analysis_service import build_analysis_report
from services.portfolio_service import ensure_utc


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _format_money(amount: float) -> str:
    return f"{amount:,.2f}".replace(",", " ")


@dataclass
class GraphDependencies:
    """Dépendances injectées dans les nœuds du graphe."""

    read_portfolio_agent: ReadPortfolioAgent
    supervisor: TeamSupervisor
    doc_writer_agent: DocWriterAgent
    search_agent: SearchAgent | None = None
    clock: Callable[[], datetime] | None = None


class PortfolioNodes:
    """Implémentation des nœuds du workflow.

    Chaque nœud lit l'état partagé, appelle un seul agent ou service, puis
    retourne un dictionnaire partiel fusionné par LangGraph. Aucun agent
    n'appelle directement un autre agent.
    """

    def __init__(self, dependencies: GraphDependencies) -> None:
        self.deps = dependencies
        self._clock = dependencies.clock or _utc_now

    def _now(self) -> datetime:
        return ensure_utc(self._clock())

    # ------------------------------------------------------------------
    # Supervisor
    # ------------------------------------------------------------------

    @staticmethod
    def build_brief(state: PortfolioGraphState) -> SupervisorBrief:
        portfolio = state.get("portfolio")
        search = state.get("search")
        analysis = state.get("analysis")
        report = state.get("report")
        report_valid = report.validation_passed if report is not None else None

        report_errors: list[str] = []
        if report_valid is False:
            feedback = list(state.get("report_validation_feedback") or [])
            report_errors = feedback or (report.all_errors if report is not None else [])

        return SupervisorBrief(
            user_request=state.get("user_request") or DEFAULT_USER_REQUEST,
            search_enabled=bool(state.get("search_enabled", True)),
            portfolio_status=portfolio.status if portfolio is not None else None,
            search_status=search.status if search is not None else None,
            search_attempts=int(state.get("search_attempts", 0) or 0),
            search_retryable=bool(state.get("search_retryable", False)),
            search_error=state.get("search_error"),
            analysis_status=analysis.status if analysis is not None else None,
            analysis_error=state.get("analysis_error"),
            report_valid=report_valid,
            report_errors=report_errors,
            writer_attempts=int(state.get("writer_attempts", 0) or 0),
            step_count=int(state.get("step_count", 0) or 0),
            max_steps=int(state.get("max_steps", DEFAULT_MAX_STEPS) or DEFAULT_MAX_STEPS),
        )

    def supervisor(self, state: PortfolioGraphState) -> dict[str, Any]:
        now = self._now()
        brief = self.build_brief(state)
        decision = self.deps.supervisor.decide(brief)
        action = decision.next_action.value
        step_count = min(brief.step_count + 1, brief.max_steps)
        history_entry = {
            "step": step_count,
            "action": action,
            "reason": decision.reason,
            "instructions": decision.instructions,
        }
        summary = f"Décision : {action} — {decision.reason}"[:600]
        event = TraceEvent(
            step=step_count,
            node="supervisor",
            action=action,
            summary=summary,
            at=now,
        )
        return {
            "current_action": action,
            "supervisor_decision": decision,
            "instructions": decision.instructions,
            "step_count": step_count,
            "supervisor_history": [history_entry],
            "trace": [event],
        }

    # ------------------------------------------------------------------
    # Read Portfolio Agent
    # ------------------------------------------------------------------

    def read_portfolio(self, state: PortfolioGraphState) -> dict[str, Any]:
        now = self._now()
        step = int(state.get("step_count", 0) or 0)
        portfolio_path = state.get("portfolio_path")

        portfolio = self.deps.read_portfolio_agent.run(
            portfolio_path,
            as_of=now,
            source_label=state.get("portfolio_label"),
        )

        errors: list[str] = []
        if portfolio.status == "failed":
            details = "; ".join(
                issue.message for issue in portfolio.issues[:3]
            ) or "erreur de lecture inconnue"
            summary = f"Lecture du portefeuille en échec : {details}"[:600]
            errors.append(summary)
        elif portfolio.status == "partial":
            summary = (
                f"Portefeuille chargé partiellement : {portfolio.valid_rows} ligne(s) "
                f"valide(s), {portfolio.invalid_rows} exclue(s), "
                f"{portfolio.warning_count} avertissement(s)."
            )
        else:
            summary = (
                f"Portefeuille chargé : {portfolio.valid_rows} ligne(s) valide(s), "
                f"coût d'acquisition cumulé {_format_money(portfolio.total_invested)}."
            )

        event = TraceEvent(step=step, node="read_portfolio", summary=summary, at=now)
        return {"portfolio": portfolio, "errors": errors, "trace": [event]}

    # ------------------------------------------------------------------
    # Search Agent
    # ------------------------------------------------------------------

    def search_agent(self, state: PortfolioGraphState) -> dict[str, Any]:
        now = self._now()
        step = int(state.get("step_count", 0) or 0)
        attempts = int(state.get("search_attempts", 0) or 0) + 1
        portfolio = state.get("portfolio")

        if self.deps.search_agent is None or portfolio is None:
            detail = (
                "Search Agent non configuré pour ce workflow."
                if self.deps.search_agent is None
                else "portefeuille absent de l'état partagé."
            )
            report = SearchReport(
                status="failed",
                as_of=now,
                retryable_failure=False,
                issues=[
                    AgentIssue(
                        code="search_not_configured",
                        message=f"Recherche web impossible : {detail}",
                        severity="error",
                    )
                ],
                unavailable_topics=[
                    "Recherche web indisponible : aucune donnée de marché collectée."
                ],
            )
        else:
            instructions = state.get("instructions") or ""
            report = self.deps.search_agent.run(
                portfolio, instructions=instructions, as_of=now
            )

        retryable = bool(report.status == "failed" and report.retryable_failure)
        search_error: str | None = None
        errors: list[str] = []

        if report.status == "failed":
            if report.queries_failed:
                first_error = report.queries_failed[0].error
                search_error = (
                    f"{len(report.queries_failed)} requête(s) en échec ; "
                    f"première erreur : {first_error}"
                )
            elif report.issues:
                search_error = report.issues[0].message
            else:
                search_error = "Échec de la recherche sans détail."
            search_error = search_error[:500]
            summary = (
                f"Recherche en échec (tentative {attempts}, "
                f"{'transitoire' if retryable else 'définitive'}) : {search_error}"
            )[:600]
            errors.append(summary)
        else:
            summary = (
                f"Recherche {report.status} (tentative {attempts}) : "
                f"{len(report.sources)} source(s), {len(report.claims)} affirmation(s) "
                f"citée(s), {len(report.queries_failed)} requête(s) en échec."
            )
            if report.unsearched_symbols:
                summary += (
                    f" Actifs non couverts : {', '.join(report.unsearched_symbols)}."
                )

        event = TraceEvent(step=step, node="search_agent", summary=summary, at=now)
        return {
            "search": report,
            "search_attempts": attempts,
            "search_retryable": retryable,
            "search_error": search_error,
            "errors": errors,
            "trace": [event],
        }

    # ------------------------------------------------------------------
    # Service d'analyse déterministe (compute_analysis)
    # ------------------------------------------------------------------

    def compute_analysis(self, state: PortfolioGraphState) -> dict[str, Any]:
        now = self._now()
        step = int(state.get("step_count", 0) or 0)
        portfolio = state.get("portfolio")
        search = state.get("search")
        search_status = search.status if search is not None else "skipped"

        error: str | None = None
        if portfolio is None or not portfolio.is_usable:
            error = "Analyse consolidée impossible : portefeuille absent ou inutilisable."
            analysis = AnalysisReport(
                status="failed", as_of=now, search_status=search_status
            )
        else:
            try:
                analysis = build_analysis_report(portfolio, search, as_of=now)
            except Exception as exc:  # noqa: BLE001 - converti en échec structuré
                error = (
                    f"Analyse consolidée en échec : {type(exc).__name__}: {exc}"
                ).replace("\n", " ")[:400]
                analysis = AnalysisReport(
                    status="failed", as_of=now, search_status=search_status
                )

        if error is not None:
            summary = error
            errors = [error]
        else:
            summary = (
                f"Analyse consolidée : {len(analysis.findings)} constat(s), "
                "contexte de marché "
                f"{'disponible' if analysis.market_context_available else 'non disponible'} "
                f"(recherche : {analysis.search_status})."
            )
            errors = []

        event = TraceEvent(step=step, node="compute_analysis", summary=summary, at=now)
        return {
            "analysis": analysis,
            "analysis_error": error,
            "errors": errors,
            "trace": [event],
        }

    # ------------------------------------------------------------------
    # Document Writer Agent
    # ------------------------------------------------------------------

    def write_report(self, state: PortfolioGraphState) -> dict[str, Any]:
        now = self._now()
        step = int(state.get("step_count", 0) or 0)
        attempts = int(state.get("writer_attempts", 0) or 0) + 1
        portfolio = state.get("portfolio")
        search = state.get("search")
        analysis = state.get("analysis")
        language = state.get("language") or "fr"
        output_dir = state.get("output_dir")
        feedback = list(state.get("report_validation_feedback") or [])
        instructions = state.get("instructions") or ""

        if portfolio is None:
            artifact = ReportArtifact(
                report_id=f"report_indisponible_{now.strftime('%Y%m%d_%H%M%S')}",
                generated_at=now,
                language=language,  # type: ignore[arg-type]
                portfolio_name=state.get("portfolio_label"),
                execution_id=state.get("execution_id"),
                validation_passed=False,
                generation_errors=[
                    "Rapport impossible : portefeuille absent de l'état partagé."
                ],
                export_status="skipped",
            )
        else:
            artifact = self.deps.doc_writer_agent.run(
                portfolio,
                search,
                analysis,  # type: ignore[arg-type]
                language=language,  # type: ignore[arg-type]
                repair_feedback=feedback or None,
                instructions=instructions,
                output_dir=output_dir,
                as_of=now,
                execution_id=state.get("execution_id"),
            )

        errors: list[str] = []
        if artifact.validation_passed:
            new_feedback: list[str] = []
            summary = f"Rapport validé (tentative {attempts}) ; export {artifact.export_status}."
            if artifact.markdown_path:
                summary += f" Markdown : {artifact.markdown_path}."
            if artifact.pdf_path:
                summary += f" PDF : {artifact.pdf_path}."
        else:
            new_feedback = list(artifact.generation_errors) + list(artifact.validation_errors)
            if not new_feedback:
                new_feedback = ["Validation du rapport échouée sans détail."]
            detail = " | ".join(new_feedback[:3])[:500]
            summary = (
                f"Rapport non validé (tentative {attempts}) : "
                f"{len(new_feedback)} erreur(s) — {detail}"
            )[:800]
            errors.append(summary)

        event = TraceEvent(step=step, node="write_report", summary=summary, at=now)
        return {
            "report": artifact,
            "writer_attempts": attempts,
            "report_validation_feedback": new_feedback,
            "errors": errors,
            "trace": [event],
        }

    # ------------------------------------------------------------------
    # Finalisation
    # ------------------------------------------------------------------

    def finalize(self, state: PortfolioGraphState) -> dict[str, Any]:
        now = self._now()
        step = int(state.get("step_count", 0) or 0)
        portfolio = state.get("portfolio")
        search = state.get("search")
        analysis = state.get("analysis")
        report = state.get("report")
        search_enabled = bool(state.get("search_enabled", True))
        max_steps = int(state.get("max_steps", DEFAULT_MAX_STEPS) or DEFAULT_MAX_STEPS)
        writer_attempts = int(state.get("writer_attempts", 0) or 0)
        existing_errors = list(state.get("errors") or [])
        decision = state.get("supervisor_decision")
        decision_reason = decision.reason if decision is not None else ""

        errors_to_add: list[str] = []

        if portfolio is None or portfolio.status == "failed":
            status: WorkflowStatus = "failed"
            if portfolio is None:
                detail = "aucun portefeuille chargé"
            else:
                messages = [
                    issue.message
                    for issue in portfolio.issues
                    if issue.severity == "error"
                ]
                detail = messages[0] if messages else "erreur de lecture inconnue"
            summary = (
                f"Échec : le portefeuille n'a pas pu être analysé ({detail[:250]}). "
                "Aucun rapport n'a été produit."
            )
        elif analysis is None or analysis.status != "complete":
            status = "failed"
            if analysis is None:
                if step >= max_steps:
                    summary = (
                        f"Exécution interrompue avant la consolidation : budget maximal "
                        f"de {max_steps} étape(s) atteint. Aucun rapport n'a été produit."
                    )
                elif decision_reason:
                    summary = (
                        "Exécution interrompue avant la consolidation "
                        f"({decision_reason[:250]}). Aucun rapport n'a été produit."
                    )
                else:
                    summary = (
                        "Échec : l'analyse consolidée n'a pas été produite. "
                        "Aucun rapport n'a été produit."
                    )
            else:
                analysis_error = (
                    state.get("analysis_error") or "erreur d'analyse inconnue"
                )
                summary = (
                    f"Échec de l'analyse consolidée : {analysis_error[:300]}. "
                    "Aucun rapport n'a été produit."
                )
        elif report is None or not report.validation_passed:
            status = "failed"
            if report is not None:
                if report.generation_errors:
                    detail_errors = list(report.generation_errors)
                    stage_label = "génération"
                else:
                    detail_errors = list(
                        state.get("report_validation_feedback") or []
                    ) or list(report.validation_errors)
                    stage_label = "validation"
                detail = " ; ".join(detail_errors[:3])[:450] or "erreur sans détail"
                summary = (
                    f"Échec : le rapport n'a pas passé l'étape de {stage_label} après "
                    f"{writer_attempts} tentative(s). {detail}"
                )
            elif step >= max_steps:
                summary = (
                    f"Exécution interrompue : budget maximal de {max_steps} étape(s) "
                    "atteint avant la production d'un rapport validé. "
                    "Aucun rapport n'a été produit."
                )
            elif decision_reason:
                summary = (
                    "Exécution interrompue avant la production d'un rapport validé "
                    f"({decision_reason[:250]})."
                )
            else:
                summary = (
                    "Exécution interrompue avant la production d'un rapport validé."
                )
        else:
            portfolio_degraded = portfolio is not None and portfolio.status == "partial"
            search_degraded = bool(
                search_enabled and (search is None or search.status != "complete")
            )
            export_incomplete = report.export_status != "complete"
            status = (
                "completed"
                if not (portfolio_degraded or search_degraded or export_incomplete)
                else "partial"
            )

            if portfolio is not None:
                portfolio_info = (
                    f"{portfolio.valid_rows} ligne(s) valide(s), coût d'acquisition "
                    f"cumulé {_format_money(portfolio.total_invested)}"
                )
            else:
                portfolio_info = "portefeuille non détaillé"

            if search_enabled:
                search_status = search.status if search is not None else "non exécutée"
                search_info = f"recherche web : {search_status}"
            else:
                search_info = "mode sans recherche web"

            exported_files: list[str] = []
            if report.markdown_path:
                exported_files.append(f"Markdown : {report.markdown_path}")
            if report.pdf_path:
                exported_files.append(f"PDF : {report.pdf_path}")
            export_info = (
                " ; ".join(exported_files) if exported_files else "aucun fichier exporté"
            )
            summary = (
                f"Rapport validé ({report.language.upper()}, {writer_attempts} tentative(s) "
                f"de rédaction). {portfolio_info} ; {search_info} ; {step} étape(s). "
                f"Export {report.export_status} — {export_info}."
            )
            if export_incomplete and report.export_errors:
                summary += (
                    " Erreurs d'export : " + " ; ".join(report.export_errors)[:300]
                )
            if portfolio_degraded:
                summary += (
                    " Portefeuille partiellement valide : les lignes exclues sont "
                    "signalées dans le rapport."
                )
            if search_degraded:
                summary += (
                    " Contexte de marché incomplet : le rapport en signale les limites."
                )

        if status == "failed" and not existing_errors:
            errors_to_add.append(summary[:500])

        event = TraceEvent(
            step=step,
            node="finalize",
            action=NextAction.FINALIZE.value,
            summary=f"Statut final : {status}.",
            at=now,
        )
        return {
            "status": status,
            "final_summary": summary[:1600],
            "errors": errors_to_add,
            "trace": [event],
        }
