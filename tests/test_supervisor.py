"""Tests du Team Supervisor : garde-fous, routage LLM et repli déterministe."""

from __future__ import annotations

from typing import Any

import pytest

from agents.supervisor import TeamSupervisor
from models.schemas import NextAction, SupervisorBrief, SupervisorDecision
from tests.helpers import FakeLLM, messages_text


def make_brief(**overrides: Any) -> SupervisorBrief:
    base: dict[str, Any] = {
        "user_request": "Analyser le portefeuille et produire un rapport détaillé.",
        "search_enabled": True,
        "portfolio_status": None,
        "search_status": None,
        "search_attempts": 0,
        "search_retryable": False,
        "search_error": None,
        "analysis_status": None,
        "analysis_error": None,
        "report_valid": None,
        "report_errors": [],
        "writer_attempts": 0,
        "step_count": 0,
        "max_steps": 12,
    }
    base.update(overrides)
    return SupervisorBrief(**base)


def retry_branch_brief(**overrides: Any) -> SupervisorBrief:
    base: dict[str, Any] = {
        "portfolio_status": "complete",
        "search_status": "failed",
        "search_attempts": 1,
        "search_retryable": True,
        "search_error": "TimeoutError: request timed out",
    }
    base.update(overrides)
    return make_brief(**base)


def writer_repair_brief(**overrides: Any) -> SupervisorBrief:
    base: dict[str, Any] = {
        "portfolio_status": "complete",
        "search_status": "complete",
        "analysis_status": "complete",
        "report_valid": False,
        "report_errors": [
            "Citation externe inconnue « [S9] ».",
            "Référence de preuve inconnue « F404 ».",
        ],
        "writer_attempts": 1,
    }
    base.update(overrides)
    return make_brief(**base)


def decision(action: NextAction, reason: str = "Décision de test.", instructions: str = "") -> SupervisorDecision:
    return SupervisorDecision(next_action=action, reason=reason, instructions=instructions)


# ---------------------------------------------------------------------------
# Actions légales (garde-fous)
# ---------------------------------------------------------------------------


def test_budget_exhaustion_forces_finalize_before_any_other_rule() -> None:
    supervisor = TeamSupervisor(llm=FakeLLM())
    brief = make_brief(step_count=12, max_steps=12)
    assert supervisor.legal_actions(brief) == [NextAction.FINALIZE]
    # Juste avant la limite, la règle normale s'applique.
    assert supervisor.legal_actions(make_brief(step_count=11, max_steps=12)) == [
        NextAction.READ_PORTFOLIO
    ]
    # Le budget prime même sur un portefeuille non lu.
    assert supervisor.legal_actions(
        make_brief(step_count=20, max_steps=12, portfolio_status=None)
    ) == [NextAction.FINALIZE]


@pytest.mark.parametrize(
    ("brief", "expected"),
    [
        (make_brief(), [NextAction.READ_PORTFOLIO]),
        (make_brief(portfolio_status="failed"), [NextAction.FINALIZE]),
        (
            make_brief(portfolio_status="complete"),
            [NextAction.SEARCH_AGENT],
        ),
        (
            make_brief(portfolio_status="partial"),
            [NextAction.SEARCH_AGENT],
        ),
        (
            make_brief(portfolio_status="complete", search_enabled=False),
            [NextAction.COMPUTE_ANALYSIS],
        ),
        (
            make_brief(
                portfolio_status="complete",
                search_enabled=False,
                search_status="skipped",
            ),
            [NextAction.COMPUTE_ANALYSIS],
        ),
        (
            make_brief(portfolio_status="complete", search_status="complete"),
            [NextAction.COMPUTE_ANALYSIS],
        ),
        (
            make_brief(portfolio_status="partial", search_status="partial"),
            [NextAction.COMPUTE_ANALYSIS],
        ),
        (
            make_brief(portfolio_status="complete", search_status="empty"),
            [NextAction.COMPUTE_ANALYSIS],
        ),
        (
            make_brief(portfolio_status="complete", search_status="skipped"),
            [NextAction.COMPUTE_ANALYSIS],
        ),
        (
            make_brief(
                portfolio_status="complete",
                search_status="failed",
                search_attempts=0,
                search_retryable=False,
            ),
            [NextAction.COMPUTE_ANALYSIS],
        ),
        (
            make_brief(
                portfolio_status="complete",
                search_status="complete",
                analysis_status="failed",
            ),
            [NextAction.FINALIZE],
        ),
        (
            make_brief(
                portfolio_status="complete",
                search_status="complete",
                analysis_status="complete",
            ),
            [NextAction.WRITE_REPORT],
        ),
        (
            make_brief(
                portfolio_status="complete",
                search_status="complete",
                analysis_status="complete",
                report_valid=True,
            ),
            [NextAction.FINALIZE],
        ),
        (
            make_brief(
                portfolio_status="complete",
                search_status="complete",
                analysis_status="complete",
                report_valid=False,
                writer_attempts=2,
            ),
            [NextAction.FINALIZE],
        ),
        (
            make_brief(
                portfolio_status="complete",
                search_status="complete",
                analysis_status="complete",
                report_valid=None,
                writer_attempts=2,
            ),
            [NextAction.FINALIZE],
        ),
    ],
)
def test_legal_actions_forced_branches(
    brief: SupervisorBrief, expected: list[NextAction]
) -> None:
    supervisor = TeamSupervisor(llm=FakeLLM())
    assert supervisor.legal_actions(brief) == expected


@pytest.mark.parametrize(
    ("attempts", "expected"),
    [
        (0, [NextAction.SEARCH_AGENT, NextAction.COMPUTE_ANALYSIS]),
        (1, [NextAction.SEARCH_AGENT, NextAction.COMPUTE_ANALYSIS]),
        (2, [NextAction.COMPUTE_ANALYSIS]),
        (3, [NextAction.COMPUTE_ANALYSIS]),
    ],
)
def test_legal_actions_search_retry_budget(
    attempts: int, expected: list[NextAction]
) -> None:
    supervisor = TeamSupervisor(llm=FakeLLM(), max_search_retries=1)
    brief = retry_branch_brief(search_attempts=attempts)
    assert supervisor.legal_actions(brief) == expected


def test_legal_actions_search_retry_budget_without_retry() -> None:
    supervisor = TeamSupervisor(llm=FakeLLM(), max_search_retries=0)
    assert supervisor.legal_actions(retry_branch_brief(search_attempts=0)) == [
        NextAction.SEARCH_AGENT,
        NextAction.COMPUTE_ANALYSIS,
    ]
    assert supervisor.legal_actions(retry_branch_brief(search_attempts=1)) == [
        NextAction.COMPUTE_ANALYSIS
    ]


@pytest.mark.parametrize(
    ("attempts", "expected"),
    [
        (1, [NextAction.WRITE_REPORT, NextAction.FINALIZE]),
        (2, [NextAction.WRITE_REPORT, NextAction.FINALIZE]),
        (3, [NextAction.FINALIZE]),
    ],
)
def test_legal_actions_writer_repair_budget(
    attempts: int, expected: list[NextAction]
) -> None:
    supervisor = TeamSupervisor(llm=FakeLLM(), max_writer_retries=2)
    brief = writer_repair_brief(writer_attempts=attempts)
    assert supervisor.legal_actions(brief) == expected


def test_legal_actions_writer_repair_budget_without_retry() -> None:
    supervisor = TeamSupervisor(llm=FakeLLM(), max_writer_retries=0)
    assert supervisor.legal_actions(writer_repair_brief(writer_attempts=1)) == [
        NextAction.FINALIZE
    ]


def test_negative_retry_budgets_are_rejected() -> None:
    with pytest.raises(ValueError):
        TeamSupervisor(llm=FakeLLM(), max_search_retries=-1)
    with pytest.raises(ValueError):
        TeamSupervisor(llm=FakeLLM(), max_writer_retries=-1)


# ---------------------------------------------------------------------------
# Décisions forcées : aucun appel LLM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("brief", "expected_action", "reason_fragment"),
    [
        (make_brief(), NextAction.READ_PORTFOLIO, "pas encore été lu"),
        (
            make_brief(portfolio_status="complete"),
            NextAction.SEARCH_AGENT,
            "Search Agent",
        ),
        (
            make_brief(portfolio_status="complete", search_enabled=False),
            NextAction.COMPUTE_ANALYSIS,
            "désactivée",
        ),
        (
            make_brief(
                portfolio_status="complete",
                search_status="failed",
                search_retryable=False,
            ),
            NextAction.COMPUTE_ANALYSIS,
            "mode dégradé",
        ),
        (
            make_brief(
                portfolio_status="complete",
                search_status="complete",
                analysis_status="complete",
            ),
            NextAction.WRITE_REPORT,
            "rédaction",
        ),
        (
            make_brief(
                portfolio_status="complete",
                search_status="complete",
                analysis_status="complete",
                report_valid=True,
            ),
            NextAction.FINALIZE,
            "Rapport validé",
        ),
        (
            make_brief(
                portfolio_status="complete",
                search_status="complete",
                analysis_status="complete",
                report_valid=False,
                writer_attempts=2,
            ),
            NextAction.FINALIZE,
            "toujours invalide",
        ),
        (
            make_brief(portfolio_status="failed"),
            NextAction.FINALIZE,
            "Portefeuille illisible",
        ),
        (
            make_brief(step_count=12, max_steps=12),
            NextAction.FINALIZE,
            "Budget maximal",
        ),
    ],
)
def test_single_legal_action_routes_without_llm(
    brief: SupervisorBrief, expected_action: NextAction, reason_fragment: str
) -> None:
    llm = FakeLLM()
    supervisor = TeamSupervisor(llm=llm)

    result = supervisor.decide(brief)

    assert isinstance(result, SupervisorDecision)
    assert result.next_action == expected_action
    assert reason_fragment in result.reason
    assert result.instructions == ""
    assert llm.calls == []


# ---------------------------------------------------------------------------
# Arbitrages LLM : recherche (relance vs mode dégradé)
# ---------------------------------------------------------------------------


def test_retry_branch_asks_llm_and_honors_retry_with_instructions() -> None:
    llm = FakeLLM(
        responses=[
            decision(
                NextAction.SEARCH_AGENT,
                reason="L'échec est transitoire et une relance reste possible.",
                instructions="Relance uniquement la requête marché.",
            )
        ]
    )
    supervisor = TeamSupervisor(llm=llm)
    brief = retry_branch_brief(
        user_request="Analyse centrée sur les risques de taux.",
    )

    result = supervisor.decide(brief)

    assert result.next_action == NextAction.SEARCH_AGENT
    assert result.reason.startswith("L'échec est transitoire")
    assert result.instructions == "Relance uniquement la requête marché."
    assert len(llm.calls) == 1
    schema, messages = llm.calls[0]
    assert schema is SupervisorDecision
    prompt_text = messages_text(messages)
    assert "Analyse centrée sur les risques de taux." in prompt_text
    assert "search_agent" in prompt_text and "compute_analysis" in prompt_text
    assert "write_report" not in prompt_text.split("Actions légales pour ce tour")[1]
    assert "TimeoutError: request timed out" in prompt_text
    assert "échec transitoire=oui" in prompt_text
    assert "1 tentative(s)" in prompt_text


def test_retry_branch_asks_llm_and_honors_degrade_choice() -> None:
    llm = FakeLLM(
        responses=[
            decision(
                NextAction.COMPUTE_ANALYSIS,
                reason="Quota probablement épuisé : poursuite sans nouvelles requêtes.",
                instructions="Poursuis en mode dégradé.",
            )
        ]
    )
    supervisor = TeamSupervisor(llm=llm)
    brief = retry_branch_brief(search_attempts=1, step_count=1)

    result = supervisor.decide(brief)

    assert result.next_action == NextAction.COMPUTE_ANALYSIS
    assert result.instructions == "Poursuis en mode dégradé."
    assert len(llm.calls) == 1
    prompt_text = messages_text(llm.calls[0][1])
    assert "1/12" in prompt_text
    assert "Recherche web demandée : oui" in prompt_text


def test_illegal_llm_action_is_repaired_once() -> None:
    llm = FakeLLM(
        responses=[
            decision(
                NextAction.WRITE_REPORT,
                reason="Choix illégal volontaire.",
                instructions="Ne devrait pas passer.",
            ),
            decision(
                NextAction.COMPUTE_ANALYSIS,
                reason="Mode dégradé après correction.",
                instructions="Continuer avec les sources déjà collectées.",
            ),
        ]
    )
    supervisor = TeamSupervisor(llm=llm)
    brief = retry_branch_brief()

    result = supervisor.decide(brief)

    assert result.next_action == NextAction.COMPUTE_ANALYSIS
    assert result.reason == "Mode dégradé après correction."
    assert result.instructions == "Continuer avec les sources déjà collectées."
    calls = llm.calls_for(SupervisorDecision)
    assert len(calls) == 2
    first_prompt = messages_text(calls[0])
    second_prompt = messages_text(calls[1])
    assert "Ta tentative précédente a été rejetée" not in first_prompt
    assert "Ta tentative précédente a été rejetée" in second_prompt
    assert "write_report" in second_prompt
    assert "Actions autorisées : search_agent, compute_analysis" in second_prompt
    # Un seul message utilisateur par appel (pas deux tours user consécutifs).
    assert sum(1 for m in calls[1] if getattr(m, "type", "") == "human") == 1


def test_persistent_illegal_actions_fall_back_to_degrade_on_retry_branch() -> None:
    llm = FakeLLM(
        responses=[
            decision(NextAction.WRITE_REPORT, reason="Choix illégal 1."),
            decision(NextAction.READ_PORTFOLIO, reason="Choix illégal 2."),
        ]
    )
    supervisor = TeamSupervisor(llm=llm)
    brief = retry_branch_brief()

    result = supervisor.decide(brief)

    assert result.next_action == NextAction.COMPUTE_ANALYSIS
    assert "Repli déterministe du Supervisor" in result.reason
    assert "Action illégale choisie" in result.reason
    assert "mode dégradé" in result.instructions
    assert len(llm.calls_for(SupervisorDecision)) == 2


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("LLM indisponible"), TimeoutError("appel expiré")],
)
def test_llm_exceptions_fall_back_to_degrade_on_retry_branch(
    failure: BaseException,
) -> None:
    llm = FakeLLM(responses=[failure, failure])
    supervisor = TeamSupervisor(llm=llm)

    result = supervisor.decide(retry_branch_brief())

    assert result.next_action == NextAction.COMPUTE_ANALYSIS
    assert "Repli déterministe du Supervisor" in result.reason
    assert "sans nouvelle requête de recherche" in result.instructions
    assert len(llm.calls_for(SupervisorDecision)) == 2


# ---------------------------------------------------------------------------
# Arbitrages LLM : rapport (réparation vs arrêt)
# ---------------------------------------------------------------------------


def test_writer_branch_honors_repair_choice_and_forwards_errors() -> None:
    llm = FakeLLM(
        responses=[
            decision(
                NextAction.WRITE_REPORT,
                reason="Les erreurs sont corrigeables avec les sources disponibles.",
                instructions="Corrige les citations et la référence de preuve.",
            )
        ]
    )
    supervisor = TeamSupervisor(llm=llm)
    brief = writer_repair_brief()

    result = supervisor.decide(brief)

    assert result.next_action == NextAction.WRITE_REPORT
    assert result.instructions == "Corrige les citations et la référence de preuve."
    prompt_text = messages_text(llm.calls[0][1])
    assert "write_report" in prompt_text and "finalize" in prompt_text
    assert "Rapport : invalide, 1 tentative(s) de rédaction." in prompt_text
    assert "Erreurs de rapport à corriger" in prompt_text
    assert "Citation externe inconnue « [S9] »." in prompt_text
    assert "Référence de preuve inconnue « F404 »." in prompt_text
    assert "search_agent" not in prompt_text.split("Actions légales pour ce tour")[1]


def test_writer_branch_honors_legal_finalize_choice() -> None:
    llm = FakeLLM(
        responses=[
            decision(
                NextAction.FINALIZE,
                reason="Les erreurs persistent et ne peuvent pas être corrigées.",
            )
        ]
    )
    supervisor = TeamSupervisor(llm=llm)

    result = supervisor.decide(writer_repair_brief())

    assert result.next_action == NextAction.FINALIZE
    assert result.instructions == ""
    assert len(llm.calls) == 1


def test_writer_branch_persistent_illegal_action_falls_back_to_repair() -> None:
    llm = FakeLLM(
        responses=[
            decision(NextAction.SEARCH_AGENT, reason="Choix illégal 1."),
            decision(NextAction.COMPUTE_ANALYSIS, reason="Choix illégal 2."),
        ]
    )
    supervisor = TeamSupervisor(llm=llm)

    result = supervisor.decide(writer_repair_brief())

    assert result.next_action == NextAction.WRITE_REPORT
    assert "Repli déterministe du Supervisor" in result.reason
    assert "réparation ciblée" in result.instructions
    assert len(llm.calls_for(SupervisorDecision)) == 2


def test_writer_branch_llm_exception_falls_back_to_repair() -> None:
    llm = FakeLLM(
        responses=[RuntimeError("boom 1"), RuntimeError("boom 2")]
    )
    supervisor = TeamSupervisor(llm=llm)

    result = supervisor.decide(writer_repair_brief())

    assert result.next_action == NextAction.WRITE_REPORT
    assert "boom 2" in result.reason
    assert "corrigeant strictement les erreurs" in result.instructions


def test_structured_dict_response_is_accepted() -> None:
    llm = FakeLLM(
        responses=[
            {
                "next_action": "compute_analysis",
                "reason": "Réponse au format dictionnaire.",
                "instructions": None,
            }
        ]
    )
    supervisor = TeamSupervisor(llm=llm)

    result = supervisor.decide(retry_branch_brief())

    assert result.next_action == NextAction.COMPUTE_ANALYSIS
    assert result.reason == "Réponse au format dictionnaire."
    assert result.instructions == ""
    assert len(llm.calls) == 1


def test_invalid_schema_response_is_repaired_like_an_illegal_action() -> None:
    llm = FakeLLM(
        responses=[
            {"next_action": "action_inconnue", "reason": "Invalide."},
            decision(NextAction.COMPUTE_ANALYSIS, reason="Corrigé."),
        ]
    )
    supervisor = TeamSupervisor(llm=llm)

    result = supervisor.decide(retry_branch_brief())

    assert result.next_action == NextAction.COMPUTE_ANALYSIS
    calls = llm.calls_for(SupervisorDecision)
    assert len(calls) == 2
    assert "Ta tentative précédente a été rejetée" in messages_text(calls[1])


# ---------------------------------------------------------------------------
# always_ask_llm
# ---------------------------------------------------------------------------


def test_always_ask_llm_consults_model_even_for_single_legal_action() -> None:
    llm = FakeLLM(
        responses=[
            decision(
                NextAction.READ_PORTFOLIO,
                reason="Première étape obligatoire.",
                instructions="Lis le fichier fourni.",
            )
        ]
    )
    supervisor = TeamSupervisor(llm=llm, always_ask_llm=True)

    result = supervisor.decide(make_brief())

    assert result.next_action == NextAction.READ_PORTFOLIO
    assert result.instructions == "Lis le fichier fourni."
    assert len(llm.calls) == 1
    prompt_text = messages_text(llm.calls[0][1])
    assert "Actions légales pour ce tour" in prompt_text
    assert "- read_portfolio :" in prompt_text
    assert "write_report" not in prompt_text.split("Actions légales pour ce tour")[1]


def test_always_ask_llm_illegal_fallback_respects_single_legal_search_action() -> None:
    # Régression : le repli ne doit jamais renvoyer compute_analysis si l'unique
    # action légale est search_agent.
    llm = FakeLLM(
        responses=[
            decision(NextAction.COMPUTE_ANALYSIS, reason="Illégal 1."),
            decision(NextAction.FINALIZE, reason="Illégal 2."),
        ]
    )
    supervisor = TeamSupervisor(llm=llm, always_ask_llm=True)
    brief = make_brief(portfolio_status="complete")

    assert supervisor.legal_actions(brief) == [NextAction.SEARCH_AGENT]
    result = supervisor.decide(brief)

    assert result.next_action == NextAction.SEARCH_AGENT
    assert "Repli déterministe du Supervisor" in result.reason
    assert result.instructions == ""
    assert len(llm.calls_for(SupervisorDecision)) == 2


def test_always_ask_llm_fallback_uses_first_legal_action_for_forced_finalize() -> None:
    llm = FakeLLM(
        responses=[RuntimeError("panne"), RuntimeError("panne")]
    )
    supervisor = TeamSupervisor(llm=llm, always_ask_llm=True)
    brief = make_brief(portfolio_status="failed")

    result = supervisor.decide(brief)

    assert result.next_action == NextAction.FINALIZE
    assert "panne" in result.reason
    assert len(llm.calls_for(SupervisorDecision)) == 2


def test_always_ask_llm_legal_choice_on_single_action_is_honored() -> None:
    llm = FakeLLM(
        responses=[decision(NextAction.COMPUTE_ANALYSIS, reason="Mode sans recherche.")]
    )
    supervisor = TeamSupervisor(llm=llm, always_ask_llm=True)
    brief = make_brief(portfolio_status="complete", search_enabled=False)

    result = supervisor.decide(brief)

    assert result.next_action == NextAction.COMPUTE_ANALYSIS
    assert len(llm.calls) == 1
