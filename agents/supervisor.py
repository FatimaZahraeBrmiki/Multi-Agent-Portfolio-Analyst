"""Team Supervisor : décisions de routage et garde-fous de progression."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from models.schemas import NextAction, SupervisorBrief, SupervisorDecision

DEFAULT_MAX_SEARCH_RETRIES = 1
DEFAULT_MAX_WRITER_RETRIES = 1

ACTION_DESCRIPTIONS: dict[NextAction, str] = {
    NextAction.READ_PORTFOLIO: (
        "Lire, valider et analyser le fichier JSON du portefeuille (Read Portfolio Agent)."
    ),
    NextAction.SEARCH_AGENT: (
        "Exécuter ou relancer le Search Agent (Tavily + synthèse citée) pour collecter "
        "le contexte de marché."
    ),
    NextAction.COMPUTE_ANALYSIS: (
        "Consolider les artefacts disponibles via le service d'analyse déterministe "
        "(compute_analysis)."
    ),
    NextAction.WRITE_REPORT: (
        "Rédiger, valider et exporter le rapport (Document Writer Agent)."
    ),
    NextAction.FINALIZE: (
        "Clôturer l'exécution et retourner le résultat final (succès, partiel ou échec)."
    ),
}

_SUPERVISOR_SYSTEM_PROMPT = (
    "Tu es le Team Supervisor d'un système multi-agents d'analyse de portefeuille. "
    "Ton rôle est de choisir la prochaine action parmi la liste fermée des actions "
    "légales fournie par le garde-fou du graphe.\n"
    "Règles :\n"
    "1. Choisis next_action strictement parmi les actions légales. N'invente aucune "
    "autre action.\n"
    "2. Justifie brièvement ton choix dans reason, en t'appuyant uniquement sur le "
    "résumé d'état fourni.\n"
    "3. Renseigne instructions si le prochain agent doit suivre une consigne "
    "particulière (par exemple simplifier les requêtes lors d'une unique relance de "
    "recherche, ou cibler les erreurs de validation lors d'une réparation de rapport).\n"
    "4. Arbitrages possibles :\n"
    "   - Recherche en échec transitoire avec une relance disponible : choisir "
    "search_agent pour réessayer, ou compute_analysis pour poursuivre en mode dégradé "
    "sans nouvelles requêtes.\n"
    "   - Rapport invalide avec une réparation disponible : choisir write_report pour "
    "corriger, ou finalize pour arrêter sans livrer de rapport non conforme.\n"
    "5. Ne promets jamais qu'une donnée manquante sera inventée ou estimée. Réponds en "
    "français."
)


class TeamSupervisor:
    """Superviseur LLM avec liste fermée d'actions et repli déterministe.

    Le LLM n'est consulté que lorsqu'il existe un véritable arbitrage entre
    plusieurs actions légales (relance vs mode dégradé, réparation vs arrêt).
    Lorsqu'une seule action est légale, le garde-fou la route directement afin
    d'éviter des appels LLM inutiles et de préserver le quota gratuit.
    ``always_ask_llm=True`` force la consultation du LLM à chaque tour.
    """

    def __init__(
        self,
        *,
        llm: Any,
        max_search_retries: int = DEFAULT_MAX_SEARCH_RETRIES,
        max_writer_retries: int = DEFAULT_MAX_WRITER_RETRIES,
        always_ask_llm: bool = False,
    ) -> None:
        if max_search_retries < 0 or max_writer_retries < 0:
            raise ValueError("Les budgets de reprise doivent être positifs ou nuls.")
        self.llm = llm
        self.max_search_retries = max_search_retries
        self.max_writer_retries = max_writer_retries
        self.always_ask_llm = always_ask_llm

    # ------------------------------------------------------------------
    # Politique de routage (garde-fous)
    # ------------------------------------------------------------------

    def legal_actions(self, brief: SupervisorBrief) -> list[NextAction]:
        """Retourne la liste fermée et ordonnée des actions légales."""
        if brief.step_count >= brief.max_steps:
            return [NextAction.FINALIZE]

        if brief.portfolio_status is None:
            return [NextAction.READ_PORTFOLIO]

        if brief.portfolio_status == "failed":
            return [NextAction.FINALIZE]

        # Portefeuille exploitable (complete ou partial).
        if brief.analysis_status is None:
            if brief.search_enabled:
                if brief.search_status is None:
                    return [NextAction.SEARCH_AGENT]
                can_retry_search = (
                    brief.search_status == "failed"
                    and brief.search_retryable
                    and brief.search_attempts < 1 + self.max_search_retries
                )
                if can_retry_search:
                    return [NextAction.SEARCH_AGENT, NextAction.COMPUTE_ANALYSIS]
                # Recherche terminée (ou épuisée / non reprise possible).
                return [NextAction.COMPUTE_ANALYSIS]
            # Recherche désactivée : l'agent Search n'est pas exécuté.
            return [NextAction.COMPUTE_ANALYSIS]

        if brief.analysis_status == "failed":
            return [NextAction.FINALIZE]

        # Analyse consolidée disponible.
        max_writer_attempts = 1 + self.max_writer_retries
        if brief.report_valid is None:
            if brief.writer_attempts >= max_writer_attempts:
                return [NextAction.FINALIZE]
            return [NextAction.WRITE_REPORT]

        if brief.report_valid is True:
            return [NextAction.FINALIZE]

        # Rapport invalide : réparation éventuelle ou arrêt.
        if brief.writer_attempts < max_writer_attempts:
            return [NextAction.WRITE_REPORT, NextAction.FINALIZE]
        return [NextAction.FINALIZE]

    # ------------------------------------------------------------------
    # Décision
    # ------------------------------------------------------------------

    def decide(self, brief: SupervisorBrief) -> SupervisorDecision:
        """Retourne la décision de routage pour le tour courant."""
        legal = self.legal_actions(brief)
        if not legal:
            raise RuntimeError("Aucune action légale : état de supervision incohérent.")

        if len(legal) == 1 and not self.always_ask_llm:
            return self._forced_decision(brief, legal[0])
        return self._llm_decision(brief, legal)

    def _forced_decision(
        self, brief: SupervisorBrief, action: NextAction
    ) -> SupervisorDecision:
        reason = self._forced_reason(brief, action)
        instructions = ""
        return SupervisorDecision(
            next_action=action, reason=reason[:600], instructions=instructions
        )

    @staticmethod
    def _forced_reason(brief: SupervisorBrief, action: NextAction) -> str:
        if brief.step_count >= brief.max_steps:
            return (
                f"Budget maximal d'étapes atteint ({brief.step_count}/{brief.max_steps}) : "
                "arrêt contrôlé de l'exécution."
            )
        if action == NextAction.READ_PORTFOLIO:
            return "Étape obligatoire : le portefeuille n'a pas encore été lu et validé."
        if brief.portfolio_status == "failed":
            return "Portefeuille illisible ou sans position valide : arrêt avec diagnostic."
        if action == NextAction.SEARCH_AGENT:
            return (
                "Recherche de marché demandée et pas encore exécutée : lancement du "
                "Search Agent."
            )
        if action == NextAction.COMPUTE_ANALYSIS:
            if not brief.search_enabled:
                return (
                    "Recherche web désactivée : consolidation directe des données du "
                    "portefeuille sans exécuter le Search Agent."
                )
            if brief.search_status == "failed":
                return (
                    "Recherche en échec sans relance possible ou disponible : consolidation "
                    "en mode dégradé sans extrapoler de données de marché."
                )
            if brief.search_status in ("partial", "empty"):
                return (
                    f"Recherche terminée avec le statut '{brief.search_status}' : "
                    "consolidation des éléments disponibles et des limites."
                )
            return (
                "Recherche de marché terminée : consolidation des artefacts avant rédaction."
            )
        if action == NextAction.WRITE_REPORT:
            if brief.report_valid is False:
                return (
                    "Rapport invalide et réparation encore autorisée : nouvelle tentative "
                    "de rédaction ciblée sur les erreurs signalées."
                )
            return (
                "Analyse consolidée disponible : rédaction, validation et export du rapport."
            )
        if action == NextAction.FINALIZE:
            if brief.analysis_status == "failed":
                return (
                    "Analyse consolidée en échec : arrêt explicite sans production d'un "
                    "rapport non fiable."
                )
            if brief.report_valid is True:
                return (
                    "Rapport validé et exporté : clôture de l'exécution et retour du "
                    "résultat final."
                )
            if brief.report_valid is False:
                return (
                    "Rapport toujours invalide après réparation : arrêt sans livrer de "
                    "rapport non conforme."
                )
            return "Clôture contrôlée de l'exécution."
        return "Action légale unique : routage direct."

    def _llm_decision(
        self, brief: SupervisorBrief, legal: list[NextAction]
    ) -> SupervisorDecision:
        """Consulte le LLM, tente une réparation, puis bascule en repli déterministe."""
        last_error: str | None = None
        for _attempt in range(2):
            try:
                decision = self._invoke_llm(
                    brief, legal, previous_error=last_error
                )
                if decision.next_action not in legal:
                    allowed = ", ".join(action.value for action in legal)
                    raise ValueError(
                        f"Action illégale choisie : '{decision.next_action.value}'. "
                        f"Actions autorisées : {allowed}."
                    )
                return SupervisorDecision(
                    next_action=decision.next_action,
                    reason=decision.reason.strip()[:600],
                    instructions=decision.instructions.strip()[:1000],
                )
            except Exception as exc:  # noqa: BLE001 - toute panne LLM est rattrapée
                last_error = (
                    f"{type(exc).__name__}: {exc}".replace("\n", " ")[:300]
                )
        return self._fallback_decision(brief, legal, last_error or "erreur inconnue")

    def _invoke_llm(
        self,
        brief: SupervisorBrief,
        legal: list[NextAction],
        *,
        previous_error: str | None,
    ) -> SupervisorDecision:
        messages = self._build_messages(
            brief, legal, previous_error=previous_error
        )
        structured_llm = self.llm.with_structured_output(SupervisorDecision)
        raw = structured_llm.invoke(messages)
        if isinstance(raw, SupervisorDecision):
            return raw
        if isinstance(raw, dict):
            return SupervisorDecision.model_validate(raw)
        if hasattr(raw, "model_dump"):
            return SupervisorDecision.model_validate(raw.model_dump())
        raise ValueError(f"Sortie structurée inattendue : {type(raw).__name__}.")

    @staticmethod
    def _build_messages(
        brief: SupervisorBrief,
        legal: list[NextAction],
        *,
        previous_error: str | None,
    ) -> list[Any]:
        summary_lines = [
            "Résumé de l'état d'exécution :",
            f"- Demande de l'utilisateur : {brief.user_request}",
            f"- Recherche web demandée : {'oui' if brief.search_enabled else 'non'}",
        ]

        if brief.portfolio_status is None:
            summary_lines.append("- Portefeuille : pas encore analysé.")
        else:
            summary_lines.append(f"- Portefeuille : statut '{brief.portfolio_status}'.")

        if brief.search_status is None:
            summary_lines.append("- Recherche web : pas encore exécutée.")
        else:
            summary_lines.append(
                f"- Recherche web : statut '{brief.search_status}', "
                f"{brief.search_attempts} tentative(s), échec transitoire="
                f"{'oui' if brief.search_retryable else 'non'}."
            )
        if brief.search_error:
            summary_lines.append(f"  Erreur de recherche : {brief.search_error[:300]}")

        if brief.analysis_status is None:
            summary_lines.append("- Analyse consolidée : pas encore calculée.")
        else:
            summary_lines.append(
                f"- Analyse consolidée : statut '{brief.analysis_status}'."
            )
        if brief.analysis_error:
            summary_lines.append(f"  Erreur d'analyse : {brief.analysis_error[:300]}")

        if brief.report_valid is None:
            summary_lines.append("- Rapport : pas encore rédigé.")
        else:
            summary_lines.append(
                f"- Rapport : {'valide' if brief.report_valid else 'invalide'}, "
                f"{brief.writer_attempts} tentative(s) de rédaction."
            )
        if brief.report_errors:
            summary_lines.append("  Erreurs de rapport à corriger :")
            summary_lines.extend(
                f"  - {error[:300]}" for error in brief.report_errors[:8]
            )

        summary_lines.extend(
            [
                f"- Étapes consommées : {brief.step_count}/{brief.max_steps}.",
                "",
                "Actions légales pour ce tour (choisis-en exactement une) :",
            ]
        )
        for action in legal:
            summary_lines.append(f"- {action.value} : {ACTION_DESCRIPTIONS[action]}")

        if previous_error:
            # Erreur intégrée au même message utilisateur pour éviter deux tours
            # "user" consécutifs (certains fournisseurs LLM les refusent).
            summary_lines.extend(
                [
                    "",
                    "Ta tentative précédente a été rejetée ou a échoué "
                    f"({previous_error}). Choisis obligatoirement une action de la "
                    "liste des actions légales et respecte le schéma demandé.",
                ]
            )

        return [
            SystemMessage(content=_SUPERVISOR_SYSTEM_PROMPT),
            HumanMessage(content="\n".join(summary_lines)),
        ]

    def _fallback_decision(
        self,
        brief: SupervisorBrief,
        legal: list[NextAction],
        error: str,
    ) -> SupervisorDecision:
        """Repli déterministe si le LLM superviseur reste indisponible ou invalide."""
        if NextAction.WRITE_REPORT in legal:
            action = NextAction.WRITE_REPORT
            instructions = (
                "Tente une réparation ciblée du rapport en corrigeant strictement les "
                "erreurs de validation listées."
            )
        elif (
            NextAction.SEARCH_AGENT in legal
            and NextAction.COMPUTE_ANALYSIS in legal
        ):
            # Arbitrage relance vs mode dégradé : on privilégie le mode dégradé.
            action = NextAction.COMPUTE_ANALYSIS
            instructions = (
                "Poursuis en mode dégradé avec les données déjà collectées, sans "
                "nouvelle requête de recherche."
            )
        else:
            action = legal[0]
            instructions = ""
        reason = (
            "Repli déterministe du Supervisor après échec de la décision LLM "
            f"({error[:220]})."
        )
        return SupervisorDecision(
            next_action=action, reason=reason[:600], instructions=instructions[:1000]
        )
