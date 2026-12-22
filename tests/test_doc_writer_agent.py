"""Tests du Document Writer Agent : rédaction, validation, références, export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agents.doc_writer_agent as doc_writer_module
from agents.doc_writer_agent import (
    REPORT_SECTIONS,
    DocWriterAgent,
    _extract_citations,
)
from models.schemas import (
    AnalysisReport,
    Recommendation,
    ReportDraft,
    SearchClaim,
)
from services.analysis_service import build_analysis_report
from services.report_service import ExportResult
from tests.helpers import (
    FIXED_NOW,
    FakeLLM,
    make_analysis,
    make_english_report_draft,
    make_portfolio,
    make_report_draft,
    make_search_report,
    make_source,
    messages_text,
)

EXPECTED_HEADINGS = [
    "## 1. Introduction on Market Landscape",
    "## 2. Portfolio Overview",
    "## 3. Investment Strategy",
    "## 4. Performance Analysis",
    "## 5. Recommendations",
    "## 6. Conclusion",
    "## 7. References",
]


def _h2_headings(markdown: str) -> list[str]:
    return [line for line in markdown.splitlines() if line.startswith("## ")]


def _markdown_with(headings: list[str], bodies: dict[str, str] | None = None) -> str:
    bodies = bodies or {}
    parts = ["# Rapport", ""]
    for heading in headings:
        parts.extend([f"## {heading}", "", bodies.get(heading, "Contenu de section."), ""])
    return "\n".join(parts)


def _search_with_three_sources():
    sources = [
        make_source("S1", title="Première source", domain="un.example"),
        make_source("S2", title="Deuxième source", domain="deux.example"),
        make_source(
            "S3",
            title="Troisième source",
            domain="trois.example",
            published_date=None,
        ),
    ]
    claims = [
        SearchClaim(
            category="market_landscape",
            text="La deuxième source décrit un contexte de marché contrasté.",
            source_ids=["S2"],
        )
    ]
    return make_search_report(sources=sources, claims=claims)


# ---------------------------------------------------------------------------
# Extraction des citations
# ---------------------------------------------------------------------------


def test_extract_citations_supports_single_and_grouped_references() -> None:
    text = "Fait un [S1]. Fait deux [s2, S3; F4]. Doublon [S1]. Hors [S10] et [F2]."
    assert _extract_citations(text) == ["S1", "S2", "S3", "F4", "S10", "F2"]
    assert _extract_citations("Aucune citation ici.") == []
    assert _extract_citations("[S1, ]") == []


# ---------------------------------------------------------------------------
# Structure Markdown imposée
# ---------------------------------------------------------------------------


def test_validate_markdown_structure_accepts_exact_seven_sections() -> None:
    markdown = _markdown_with([f"{n}. {title}" for n, title in REPORT_SECTIONS])
    assert DocWriterAgent.validate_markdown_structure(markdown) == []


def test_validate_markdown_structure_rejects_missing_or_reordered_sections() -> None:
    full = [f"{n}. {title}" for n, title in REPORT_SECTIONS]

    missing = _markdown_with(full[:-1])
    errors = DocWriterAgent.validate_markdown_structure(missing)
    assert errors and "Structure invalide" in errors[0]

    reordered = full.copy()
    reordered[4], reordered[5] = reordered[5], reordered[4]
    errors = DocWriterAgent.validate_markdown_structure(_markdown_with(reordered))
    assert errors and "Structure invalide" in errors[0]

    duplicated = full + ["6. Conclusion"]
    errors = DocWriterAgent.validate_markdown_structure(_markdown_with(duplicated))
    assert errors and "Structure invalide" in errors[0]


def test_validate_markdown_structure_rejects_empty_section_body() -> None:
    full = [f"{n}. {title}" for n, title in REPORT_SECTIONS]
    bodies = {full[2]: ""}
    errors = DocWriterAgent.validate_markdown_structure(_markdown_with(full, bodies))
    assert len(errors) == 1
    assert "Investment Strategy" in errors[0]
    assert "corps vide" in errors[0]


# ---------------------------------------------------------------------------
# Cas nominal : export complet
# ---------------------------------------------------------------------------


def test_valid_draft_exports_markdown_and_pdf_with_exact_structure(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    draft = make_report_draft(cited="[S1]", evidence_refs=["F1", "S1"])
    llm = FakeLLM(responses=[draft])
    agent = DocWriterAgent(llm=llm, output_dir=tmp_path)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is True
    assert artifact.validation_errors == []
    assert artifact.generation_errors == []
    assert artifact.export_errors == []
    assert artifact.export_status == "complete"
    assert artifact.language == "fr"
    assert artifact.generated_at == FIXED_NOW
    assert artifact.report_id.startswith("report_20261217_120000_")
    assert artifact.all_errors == []

    assert _h2_headings(artifact.markdown) == EXPECTED_HEADINGS
    assert artifact.markdown.startswith("# Portfolio Analysis Report\n")
    markdown = artifact.markdown
    assert "**Généré le:** 2026-12-17 12:00 UTC" in markdown
    assert "**Langue:** FR" in markdown
    assert (
        "**Base d'analyse:** données d'acquisition uniquement — aucune valorisation "
        "de marché actuelle n'est calculée" in markdown
    )
    assert "Avertissement : ce rapport est une aide à l'analyse" in markdown
    assert "ne constitue pas un conseil financier personnalisé" in markdown
    assert "### Recommandation 1 — Documenter la concentration sectorielle" in markdown
    assert "**Constat:** Un secteur représente une part majoritaire du coût d'acquisition." in markdown
    assert "**Éléments de preuve:** [F1], [S1]" in markdown
    assert "**Justification:**" in markdown
    assert "**Limites:**" in markdown
    assert "### Sources externes" in markdown
    assert (
        "- [S1] Marché : tendances récentes — markets.example — Publié le 2026-12-10; "
        "Consulté le 2026-12-17 — https://markets.example/article-s1" in markdown
    )
    assert "### Sources internes" in markdown
    assert "Fichier de portefeuille: data/sample_portfolio.json" in markdown
    for finding in analysis.findings:
        assert f"- [{finding.id}] {finding.statement}" in markdown
    assert "[S2]" not in markdown
    assert json.loads(draft.model_dump_json())  # brouillon sérialisable

    assert artifact.recommendations[0].evidence_refs == ["F1", "S1"]
    assert artifact.cited_source_ids == ["S1"]

    # Fichiers exportés dans le dossier fourni au constructeur.
    md_path = Path(artifact.markdown_path or "")
    pdf_path = Path(artifact.pdf_path or "")
    assert md_path.parent == tmp_path
    assert pdf_path.parent == tmp_path
    assert md_path.name == f"{artifact.report_id}.md"
    assert pdf_path.name == f"{artifact.report_id}.pdf"
    assert md_path.read_text(encoding="utf-8") == artifact.markdown
    assert pdf_path.read_bytes().startswith(b"%PDF-")

    # Un seul appel LLM structuré, avec dossier de preuves et consignes.
    assert len(llm.calls) == 1
    schema, messages = llm.calls[0]
    assert schema is ReportDraft
    prompt_text = messages_text(messages)
    assert "DOSSIER DE PREUVES — SOURCE UNIQUE DE VÉRITÉ" in prompt_text
    assert "[S1] Marché : tendances récentes" in prompt_text
    assert "[F1]" in prompt_text and "[F2]" in prompt_text
    assert "Indicateurs indisponibles" in prompt_text
    assert "Valorisation actuelle vérifiée et datée." in prompt_text
    assert "Langue de rédaction : français" in prompt_text
    assert "CONSIGNE DU SUPERVISOR" not in prompt_text


def test_constructor_default_language_and_clock_are_used(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    llm = FakeLLM(responses=[make_report_draft()])
    agent = DocWriterAgent(llm=llm, output_dir=tmp_path, clock=lambda: FIXED_NOW)

    artifact = agent.run(portfolio, search, analysis)

    assert artifact.generated_at == FIXED_NOW
    assert artifact.report_id.startswith("report_20261217_120000_")
    assert artifact.export_status == "complete"


def test_run_output_dir_overrides_constructor_dir(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    llm = FakeLLM(responses=[make_report_draft()])
    default_dir = tmp_path / "defaut"
    override_dir = tmp_path / "override"
    agent = DocWriterAgent(llm=llm, output_dir=default_dir)

    artifact = agent.run(
        portfolio, search, analysis, output_dir=override_dir, as_of=FIXED_NOW
    )

    assert artifact.export_status == "complete"
    assert Path(artifact.markdown_path or "").parent == override_dir
    assert not default_dir.exists()


# ---------------------------------------------------------------------------
# Références : uniquement les sources citées, normalisation
# ---------------------------------------------------------------------------


def test_references_include_only_cited_sources_and_normalize_refs(tmp_path) -> None:
    portfolio = make_portfolio()
    search = _search_with_three_sources()
    analysis = build_analysis_report(portfolio, search)
    assert analysis.market_context_available is True

    draft = make_report_draft(cited="[S2]", evidence_refs=[" s2 ", "[F1]"])
    llm = FakeLLM(responses=[draft])
    agent = DocWriterAgent(llm=llm, output_dir=tmp_path)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is True
    assert artifact.export_status == "complete"
    # Références de preuve normalisées (majuscules, sans crochets), ordre conservé.
    assert artifact.recommendations[0].evidence_refs == ["S2", "F1"]
    assert artifact.cited_source_ids == ["S2"]
    markdown = artifact.markdown
    external_block = markdown.split("### Sources externes", 1)[1].split(
        "### Sources internes", 1
    )[0]
    assert "[S2] Deuxième source — deux.example" in external_block
    assert "Publié le 2026-12-10" in external_block
    assert "[S1]" not in markdown
    assert "[S3]" not in markdown
    assert "Première source" not in markdown
    assert "Troisième source" not in markdown


def test_grouped_and_lowercase_inline_citations_are_recognized(tmp_path) -> None:
    portfolio = make_portfolio()
    search = _search_with_three_sources()
    analysis = build_analysis_report(portfolio, search)
    draft = make_report_draft(cited="[s1, S3]", evidence_refs=["F2"])
    llm = FakeLLM(responses=[draft])
    agent = DocWriterAgent(llm=llm, output_dir=tmp_path)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is True
    assert artifact.cited_source_ids == ["S1", "S3"]
    external_block = artifact.markdown.split("### Sources externes", 1)[1].split(
        "### Sources internes", 1
    )[0]
    assert "[S1] Première source" in external_block
    assert "[S3] Troisième source" in external_block
    assert "date inconnue" in external_block  # S3 sans date de publication
    assert "[S2]" not in external_block


def test_no_uncited_external_source_is_listed_when_none_cited(tmp_path) -> None:
    portfolio = make_portfolio()
    search = make_search_report(
        status="failed",
        sources=[],
        claims=[],
        issues=[],
    )
    analysis = build_analysis_report(portfolio, search)
    assert analysis.market_context_available is False
    draft = make_report_draft(cited="", evidence_refs=["F1"])
    llm = FakeLLM(responses=[draft])
    agent = DocWriterAgent(llm=llm, output_dir=tmp_path)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is True
    assert artifact.cited_source_ids == []
    assert "Aucune source externe utilisée pour ce rapport." in artifact.markdown
    assert "### Sources externes" in artifact.markdown


def test_report_without_search_passes_and_states_no_external_sources(tmp_path) -> None:
    portfolio = make_portfolio()
    analysis = build_analysis_report(portfolio, None)
    draft = make_report_draft(cited="", evidence_refs=["F1"])
    llm = FakeLLM(responses=[draft])
    agent = DocWriterAgent(llm=llm, output_dir=tmp_path)

    artifact = agent.run(portfolio, None, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is True
    assert artifact.export_status == "complete"
    assert artifact.cited_source_ids == []
    assert "Aucune source externe utilisée pour ce rapport." in artifact.markdown
    prompt_text = messages_text(llm.calls[0][1])
    assert "Aucune recherche web n'a été effectuée" in prompt_text
    assert "Sources externes (citations [S#] et evidence_refs) : aucune" in prompt_text


# ---------------------------------------------------------------------------
# Validation : citations, titres interdits, prérequis
# ---------------------------------------------------------------------------


def test_unknown_citations_and_bad_evidence_refs_fail_without_export(
    tmp_path,
) -> None:
    portfolio, search, analysis = make_analysis()
    draft = make_report_draft(cited="[S1, S9]", evidence_refs=["F1", "S404"])
    draft = draft.model_copy(
        update={
            "conclusion": draft.conclusion + " Citation interne invalide [F999]."
        }
    )
    llm = FakeLLM(responses=[draft])
    out_dir = tmp_path / "sortie"
    agent = DocWriterAgent(llm=llm, output_dir=out_dir)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is False
    assert artifact.export_status == "skipped"
    assert artifact.markdown == ""
    assert artifact.markdown_path is None
    assert artifact.pdf_path is None
    assert not out_dir.exists()
    errors = "\n".join(artifact.validation_errors)
    assert "Citation externe inconnue « [S9] »" in errors
    assert "référence de preuve inconnue « S404 »" in errors
    assert "Citation interne inconnue « [F999] »" in errors
    assert artifact.cited_source_ids == ["S1"]


def test_malformed_citation_ranges_are_rejected(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    draft = make_report_draft(cited="[S1]", evidence_refs=["F1", "S1"])
    draft = draft.model_copy(
        update={"conclusion": draft.conclusion + " Synthèse globale [S1-S3]."}
    )
    llm = FakeLLM(responses=[draft])
    out_dir = tmp_path / "sortie"
    agent = DocWriterAgent(llm=llm, output_dir=out_dir)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is False
    assert artifact.export_status == "skipped"
    assert not out_dir.exists()
    errors = "\n".join(artifact.validation_errors)
    assert "Citation mal formée « [S1-S3] »" in errors
    assert "plages et texte libre interdits" in errors


def test_missing_external_citation_in_market_landscape_fails(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    assert analysis.market_context_available is True
    # La recommandation cite S1 mais pas la section marché : refus attendu.
    draft = make_report_draft(cited="", evidence_refs=["F1", "S1"])
    llm = FakeLLM(responses=[draft])
    out_dir = tmp_path / "sortie"
    agent = DocWriterAgent(llm=llm, output_dir=out_dir)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is False
    assert artifact.export_status == "skipped"
    assert not out_dir.exists()
    errors = "\n".join(artifact.validation_errors)
    assert "au moins une source externe [S#]" in errors
    assert "Introduction on Market Landscape" in errors
    assert artifact.cited_source_ids == ["S1"]


def test_missing_external_citation_is_allowed_when_no_market_context(tmp_path) -> None:
    portfolio = make_portfolio()
    search = make_search_report(status="partial", claims=[], sources=[])
    analysis = build_analysis_report(portfolio, search)
    assert analysis.market_context_available is False

    draft = make_report_draft(cited="", evidence_refs=["F1"])
    llm = FakeLLM(responses=[draft])
    agent = DocWriterAgent(llm=llm, output_dir=tmp_path)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is True
    assert artifact.export_status == "complete"


def test_markdown_headings_in_draft_fields_are_rejected(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    draft = make_report_draft()
    draft = draft.model_copy(
        update={
            "market_landscape": (
                "Introduction avec un titre interdit inséré par le modèle.\n"
                "### Section ajoutée"
            ),
        }
    )
    llm = FakeLLM(responses=[draft])
    out_dir = tmp_path / "sortie"
    agent = DocWriterAgent(llm=llm, output_dir=out_dir)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is False
    assert artifact.export_status == "skipped"
    assert not out_dir.exists()
    assert any("titres Markdown sont interdits" in e for e in artifact.validation_errors)
    errors = "\n".join(artifact.validation_errors)
    assert "Introduction on Market Landscape" in errors


def test_heading_inside_recommendation_is_rejected(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    draft = make_report_draft()
    bad_rec = draft.recommendations[0].model_copy(
        update={"rationale": "# Titre interdit dans la justification"}
    )
    draft = draft.model_copy(update={"recommendations": [bad_rec]})
    llm = FakeLLM(responses=[draft])
    out_dir = tmp_path / "sortie"
    agent = DocWriterAgent(llm=llm, output_dir=out_dir)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is False
    assert artifact.export_status == "skipped"
    assert any("Recommandation 1" in e and "interdits" in e for e in artifact.validation_errors)
    assert not out_dir.exists()


def test_too_short_section_is_rejected(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    draft = make_report_draft().model_copy(
        update={"investment_strategy": "Trop court."}
    )
    llm = FakeLLM(responses=[draft])
    out_dir = tmp_path / "sortie"
    agent = DocWriterAgent(llm=llm, output_dir=out_dir)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is False
    assert artifact.export_status == "skipped"
    assert any(
        "Investment Strategy" in e and "trop court" in e
        for e in artifact.validation_errors
    )
    assert not out_dir.exists()


@pytest.mark.parametrize(
    ("portfolio", "analysis", "expected_fragment"),
    [
        (
            "failed_portfolio",
            "valid_analysis",
            "Portefeuille inutilisable",
        ),
        (
            "valid_portfolio",
            "failed_analysis",
            "Analyse consolidée absente ou en échec",
        ),
    ],
)
def test_prerequisites_fail_without_llm_call_or_export(
    tmp_path,
    portfolio: str,
    analysis: str,
    expected_fragment: str,
) -> None:
    valid_portfolio, _, valid_analysis = make_analysis()
    target_portfolio = (
        make_portfolio([{"symbol": "BAD"}]) if portfolio == "failed_portfolio" else valid_portfolio
    )
    target_analysis = (
        AnalysisReport(status="failed", as_of=FIXED_NOW)
        if analysis == "failed_analysis"
        else valid_analysis
    )
    llm = FakeLLM()
    out_dir = tmp_path / "sortie"
    agent = DocWriterAgent(llm=llm, output_dir=out_dir)

    artifact = agent.run(
        target_portfolio, None, target_analysis, as_of=FIXED_NOW
    )

    assert artifact.validation_passed is False
    assert artifact.export_status == "skipped"
    assert artifact.markdown == ""
    assert llm.calls == []
    assert not out_dir.exists()
    assert any(expected_fragment in e for e in artifact.generation_errors)


# ---------------------------------------------------------------------------
# Pannes LLM et sortie structurée
# ---------------------------------------------------------------------------


def test_llm_exception_is_reported_gracefully(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    llm = FakeLLM(responses=[RuntimeError("quota exceeded")])
    out_dir = tmp_path / "sortie"
    agent = DocWriterAgent(llm=llm, output_dir=out_dir)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is False
    assert artifact.export_status == "skipped"
    assert artifact.markdown == ""
    assert artifact.markdown_path is None
    assert artifact.pdf_path is None
    assert not out_dir.exists()
    assert len(artifact.generation_errors) == 1
    assert "Rédaction LLM impossible" in artifact.generation_errors[0]
    assert "quota exceeded" in artifact.generation_errors[0]


def test_invalid_structured_output_is_reported_gracefully(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    llm = FakeLLM(responses=[{"market_landscape": "trop court"}])
    out_dir = tmp_path / "sortie"
    agent = DocWriterAgent(llm=llm, output_dir=out_dir)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is False
    assert artifact.export_status == "skipped"
    assert not out_dir.exists()
    assert "Rédaction LLM impossible" in artifact.generation_errors[0]


def test_accepts_dict_structured_output(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    payload = json.loads(make_report_draft().model_dump_json())
    llm = FakeLLM(responses=[payload])
    agent = DocWriterAgent(llm=llm, output_dir=tmp_path)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is True
    assert artifact.export_status == "complete"


# ---------------------------------------------------------------------------
# Mode anglais, réparation et export partiel
# ---------------------------------------------------------------------------


def test_english_mode_uses_english_labels_and_unknown_date(tmp_path) -> None:
    portfolio = make_portfolio()
    search = _search_with_three_sources()
    analysis = build_analysis_report(portfolio, search)
    draft = make_english_report_draft(cited="[S3]", evidence_refs=["F1"])
    llm = FakeLLM(responses=[draft])
    agent = DocWriterAgent(llm=llm, output_dir=tmp_path, language="fr")

    artifact = agent.run(
        portfolio, search, analysis, language="en", as_of=FIXED_NOW
    )

    assert artifact.language == "en"
    assert artifact.validation_passed is True
    markdown = artifact.markdown
    assert "**Generated on:** 2026-12-17 12:00 UTC | **Language:** EN |" in markdown
    assert "**Analysis basis:** acquisition data only" in markdown
    assert "Disclaimer: this report is an analytical aid" in markdown
    assert "### Recommendation 1 — Document the sector concentration" in markdown
    assert "**Observation:**" in markdown
    assert "**Evidence:** [F1]" in markdown
    assert "**Rationale:**" in markdown
    assert "**Limitations:**" in markdown
    assert "### External sources" in markdown
    assert "### Internal sources" in markdown
    assert "[S3] Troisième source — trois.example — Published unknown date" in markdown
    assert "Retrieved 2026-12-17" in markdown
    assert "### Sources externes" not in markdown
    prompt_text = messages_text(llm.calls[0][1])
    assert "Langue de rédaction : English" in prompt_text
    assert "doivent être rédigés en anglais" in prompt_text


def test_french_request_rejects_english_draft_before_export(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    draft = make_english_report_draft(evidence_refs=["F1", "S1"])
    llm = FakeLLM(responses=[draft])
    out_dir = tmp_path / "sortie"
    agent = DocWriterAgent(llm=llm, output_dir=out_dir)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is False
    assert artifact.export_status == "skipped"
    assert artifact.markdown == ""
    assert artifact.markdown_path is None
    assert artifact.pdf_path is None
    assert not out_dir.exists()
    errors = "\n".join(artifact.validation_errors)
    assert "Langue du rapport incorrecte" in errors
    assert "langue exigée est le français" in errors
    assert "Rédige tous les champs de texte en français" in errors


def test_english_request_rejects_french_draft_before_export(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    draft = make_report_draft(evidence_refs=["F1", "S1"])
    llm = FakeLLM(responses=[draft])
    out_dir = tmp_path / "sortie"
    agent = DocWriterAgent(llm=llm, output_dir=out_dir)

    artifact = agent.run(
        portfolio, search, analysis, language="en", as_of=FIXED_NOW
    )

    assert artifact.validation_passed is False
    assert artifact.export_status == "skipped"
    assert not out_dir.exists()
    errors = "\n".join(artifact.validation_errors)
    assert "Langue du rapport incorrecte" in errors
    assert "langue exigée est l'anglais" in errors


def test_single_english_section_in_french_draft_is_rejected(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    draft = make_report_draft()
    draft = draft.model_copy(
        update={
            "investment_strategy": (
                "The portfolio is concentrated in the technology sector and the "
                "analysis relies on acquisition cost data only, without any current "
                "market valuation or performance assessment."
            )
        }
    )
    llm = FakeLLM(responses=[draft])
    out_dir = tmp_path / "sortie"
    agent = DocWriterAgent(llm=llm, output_dir=out_dir)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is False
    assert artifact.export_status == "skipped"
    assert not out_dir.exists()
    errors = "\n".join(artifact.validation_errors)
    assert "Section « Investment Strategy »" in errors
    assert "langue exigée est le français" in errors


def test_repair_feedback_is_forwarded_to_llm(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    llm = FakeLLM(responses=[make_report_draft()])
    agent = DocWriterAgent(llm=llm, output_dir=tmp_path)

    artifact = agent.run(
        portfolio,
        search,
        analysis,
        repair_feedback=[
            "Citation inconnue [S9] dans Introduction on Market Landscape.",
            "Référence de preuve F404 inexistante.",
        ],
        as_of=FIXED_NOW,
    )

    assert artifact.validation_passed is True
    prompt_text = messages_text(llm.calls[0][1])
    assert "CORRECTIONS DEMANDÉES APRÈS UNE TENTATIVE INVALIDE" in prompt_text
    assert "- Citation inconnue [S9] dans Introduction on Market Landscape." in prompt_text
    assert "- Référence de preuve F404 inexistante." in prompt_text
    assert "Corrige impérativement ces points" in prompt_text


def test_supervisor_instructions_are_forwarded_to_llm(tmp_path) -> None:
    portfolio, search, analysis = make_analysis()
    llm = FakeLLM(responses=[make_report_draft()])
    agent = DocWriterAgent(llm=llm, output_dir=tmp_path)

    artifact = agent.run(
        portfolio,
        search,
        analysis,
        instructions="Cible les erreurs de citation et conserve les preuves F#.",
        as_of=FIXED_NOW,
    )

    assert artifact.validation_passed is True
    prompt_text = messages_text(llm.calls[0][1])
    assert "### CONSIGNE DU SUPERVISOR POUR CETTE RÉDACTION" in prompt_text
    assert "Cible les erreurs de citation et conserve les preuves F#." in prompt_text


def test_partial_pdf_export_is_preserved_in_artifact(tmp_path, monkeypatch) -> None:
    portfolio, search, analysis = make_analysis()
    llm = FakeLLM(responses=[make_report_draft()])
    md_path = tmp_path / "rapport.md"
    md_path.write_text("placeholder", encoding="utf-8")

    def fake_save(markdown_text, report_id, output_dir, **kwargs):  # noqa: ANN001, ARG001
        return ExportResult(
            markdown_path=md_path,
            pdf_path=None,
            export_status="partial",
            errors=["Génération PDF impossible : RuntimeError: panne simulée"],
        )

    monkeypatch.setattr(doc_writer_module, "save_report_files", fake_save)
    agent = DocWriterAgent(llm=llm, output_dir=tmp_path)

    artifact = agent.run(portfolio, search, analysis, as_of=FIXED_NOW)

    assert artifact.validation_passed is True
    assert artifact.export_status == "partial"
    assert artifact.markdown_path == str(md_path)
    assert artifact.pdf_path is None
    assert artifact.markdown.startswith("# Portfolio Analysis Report")
    assert artifact.export_errors == [
        "Génération PDF impossible : RuntimeError: panne simulée"
    ]
    assert artifact.all_errors == artifact.export_errors


def test_invalid_language_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError):
        DocWriterAgent(llm=FakeLLM(), output_dir=tmp_path, language="de")  # type: ignore[arg-type]

    portfolio, search, analysis = make_analysis()
    agent = DocWriterAgent(llm=FakeLLM(), output_dir=tmp_path)
    with pytest.raises(ValueError):
        agent.run(portfolio, search, analysis, language="es")  # type: ignore[arg-type]
