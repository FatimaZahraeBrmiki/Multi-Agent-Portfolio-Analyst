"""Document Writer Agent : rédaction, validation et export du rapport."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage

from config import get_settings
from models.schemas import (
    AnalysisFinding,
    AnalysisReport,
    PortfolioReport,
    Recommendation,
    ReportArtifact,
    ReportDraft,
    SearchReport,
    SearchSource,
)
from services.portfolio_service import ensure_utc
from services.report_service import save_report_files

REPORT_SECTIONS: list[tuple[int, str]] = [
    (1, "Introduction on Market Landscape"),
    (2, "Portfolio Overview"),
    (3, "Investment Strategy"),
    (4, "Performance Analysis"),
    (5, "Recommendations"),
    (6, "Conclusion"),
    (7, "References"),
]

_NARRATIVE_FIELDS: tuple[tuple[str, str], ...] = (
    ("market_landscape", "Introduction on Market Landscape"),
    ("portfolio_overview", "Portfolio Overview"),
    ("investment_strategy", "Investment Strategy"),
    ("performance_analysis", "Performance Analysis"),
    ("conclusion", "Conclusion"),
)

_LABELS: dict[str, dict[str, str]] = {
    "fr": {
        "generated_on": "Généré le",
        "language": "Langue",
        "scope": "Base d'analyse",
        "scope_note": "données d'acquisition uniquement — aucune valorisation de marché actuelle n'est calculée",
        "disclaimer": (
            "Avertissement : ce rapport est une aide à l'analyse générée à partir des "
            "données fournies. Il ne constitue pas un conseil financier personnalisé "
            "ni une instruction d'achat ou de vente."
        ),
        "recommendation": "Recommandation",
        "observation": "Constat",
        "evidence": "Éléments de preuve",
        "rationale": "Justification",
        "limits": "Limites",
        "external_sources": "Sources externes",
        "internal_sources": "Sources internes",
        "no_external": "Aucune source externe utilisée pour ce rapport.",
        "published": "Publié le",
        "unknown_date": "date inconnue",
        "retrieved": "Consulté le",
        "portfolio_file": "Fichier de portefeuille",
        "uploaded_file": "fichier importé",
        "analysis_date": "date d'analyse",
        "pdf_footer": (
            "Document généré automatiquement — aide à l'analyse, ne constitue pas un "
            "conseil financier personnalisé."
        ),
    },
    "en": {
        "generated_on": "Generated on",
        "language": "Language",
        "scope": "Analysis basis",
        "scope_note": "acquisition data only — no current market valuation is calculated",
        "disclaimer": (
            "Disclaimer: this report is an analytical aid generated from the supplied "
            "data. It is not personalised financial advice and does not instruct anyone "
            "to buy or sell any asset."
        ),
        "recommendation": "Recommendation",
        "observation": "Observation",
        "evidence": "Evidence",
        "rationale": "Rationale",
        "limits": "Limitations",
        "external_sources": "External sources",
        "internal_sources": "Internal sources",
        "no_external": "No external sources were used in this report.",
        "published": "Published",
        "unknown_date": "unknown date",
        "retrieved": "Retrieved",
        "portfolio_file": "Portfolio file",
        "uploaded_file": "uploaded file",
        "analysis_date": "analysis date",
        "pdf_footer": (
            "Automatically generated document — analytical aid only; not personalised "
            "financial advice."
        ),
    },
}

# Accepte les citations simples [S1] et les groupes [S1, S2] ou [S1; F3].
_CITATION_GROUP_PATTERN = re.compile(
    r"\[\s*([SF]\d+(?:\s*[,;]\s*[SF]\d+)*)\s*\]", re.IGNORECASE
)
_CITATION_TOKEN_PATTERN = re.compile(r"[SF]\d+", re.IGNORECASE)
_BRACKET_GROUP_PATTERN = re.compile(r"\[([^\[\]\n]{1,120})\]")

# Marqueurs de langue volontairement peu ambigus (mots-outils courants) pour
# détecter un brouillon rédigé dans la mauvaise langue sans fausser l'analyse
# sur des noms propres, des tickers ou des termes financiers anglais isolés.
_FRENCH_LANGUAGE_MARKERS = frozenset(
    {
        "le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "et",
        "est", "sont", "en", "dans", "pour", "par", "sur", "avec", "sans",
        "au", "aux", "ce", "cet", "cette", "ces", "que", "qui", "dont",
        "ne", "pas", "plus", "mais", "ou", "comme", "leur", "leurs", "son",
        "sa", "ses", "notre", "nos", "votre", "vos", "ils", "elles", "nous",
        "vous", "il", "elle", "être", "avoir", "doit", "doivent", "peut",
        "peuvent", "ainsi", "aussi", "entre", "vers", "chez", "selon",
        "lors", "déjà", "encore", "très", "tout", "tous", "toute", "toutes",
        "chaque", "autre", "autres", "même", "mêmes", "si", "non", "fait",
        "était", "étaient", "sera", "seront", "auquel", "auxquels",
        "laquelle", "lesquelles", "qu",
    }
)
_ENGLISH_LANGUAGE_MARKERS = frozenset(
    {
        "the", "of", "and", "to", "in", "is", "are", "was", "were", "be",
        "been", "being", "for", "with", "that", "this", "these", "those",
        "by", "at", "from", "it", "its", "an", "but", "not", "which", "who",
        "whom", "whose", "has", "have", "had", "can", "could", "should",
        "would", "may", "might", "must", "will", "shall", "than", "then",
        "there", "their", "they", "them", "we", "our", "you", "your", "he",
        "she", "his", "her", "also", "such", "into", "over", "under",
        "between", "during", "while", "however", "therefore", "thus", "only",
        "more", "most", "less", "least", "each", "other", "others", "same",
        "both", "all", "any", "some", "if", "when", "where", "why", "how",
    }
)
_WORD_PATTERN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿŒœ]+")


def _language_marker_counts(text: str) -> tuple[int, int]:
    """Compte les marqueurs français et anglais dans un texte."""
    tokens = [token.lower() for token in _WORD_PATTERN.findall(text)]
    french = sum(1 for token in tokens if token in _FRENCH_LANGUAGE_MARKERS)
    english = sum(1 for token in tokens if token in _ENGLISH_LANGUAGE_MARKERS)
    return french, english


def _dominant_language_mismatch(
    text: str,
    report_language: Literal["fr", "en"],
    *,
    min_markers: int,
    ratio: float,
) -> tuple[int, int] | None:
    """Retourne (marqueurs_fr, marqueurs_en) si la langue dominante est contraire."""
    french, english = _language_marker_counts(text)
    if (
        report_language == "fr"
        and english >= min_markers
        and english > ratio * max(french, 1)
    ):
        return french, english
    if (
        report_language == "en"
        and french >= min_markers
        and french > ratio * max(english, 1)
    ):
        return french, english
    return None


def _language_validation_errors(
    *,
    combined_text: str,
    section_texts: list[tuple[str, str]],
    report_language: Literal["fr", "en"],
) -> list[str]:
    """Signale un brouillon rédigé majoritairement dans la mauvaise langue."""
    errors: list[str] = []
    expected = "le français" if report_language == "fr" else "l'anglais"
    expected_plain = "français" if report_language == "fr" else "anglais"
    other_plain = "anglais" if report_language == "fr" else "français"
    global_mismatch = _dominant_language_mismatch(
        combined_text, report_language, min_markers=8, ratio=1.5
    )
    if global_mismatch is not None:
        french, english = global_mismatch
        errors.append(
            "Langue du rapport incorrecte : le brouillon semble rédigé principalement "
            f"en {other_plain} (marqueurs anglais={english}, français={french}) alors "
            f"que la langue exigée est {expected}. Rédige tous les champs de texte en "
            f"{expected_plain}."
        )
    for section_title, section_content in section_texts:
        section_mismatch = _dominant_language_mismatch(
            section_content, report_language, min_markers=6, ratio=2.0
        )
        if section_mismatch is not None:
            french, english = section_mismatch
            errors.append(
                f"Section « {section_title} » : texte probablement rédigé en "
                f"{other_plain} (marqueurs anglais={english}, français={french}) alors "
                f"que la langue exigée est {expected}."
            )
    return list(dict.fromkeys(errors))


def _extract_citations(text: str) -> list[str]:
    """Retourne les identifiants cités (normalisés en majuscules), dans l'ordre."""
    found: list[str] = []
    for group in _CITATION_GROUP_PATTERN.finditer(text):
        for token in _CITATION_TOKEN_PATTERN.findall(group.group(1)):
            normalized = token.upper()
            if normalized not in found:
                found.append(normalized)
    return found
_MARKDOWN_HEADING_LINE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_H2_LINE = re.compile(r"^##\s+(.+)$")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _format_money(amount: float) -> str:
    return f"{amount:,.2f}".replace(",", " ")


def _format_pct(weight: float) -> str:
    return f"{weight * 100:.1f} %"


def _clean_source_title(title: str) -> str:
    cleaned = " ".join(title.replace("[", "(").replace("]", ")").split())
    return cleaned.replace("*", "").replace("`", "")


def _normalize_ref(raw_ref: str) -> str:
    return str(raw_ref).strip().strip("[]").upper()


class DocWriterAgent:
    """Rédige le rapport à partir des seuls artefacts validés des autres agents."""

    def __init__(
        self,
        *,
        llm: Any,
        output_dir: str | Path | None = None,
        language: Literal["fr", "en"] = "fr",
        title: str = "Portfolio Analysis Report",
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if language not in ("fr", "en"):
            raise ValueError("language doit être 'fr' ou 'en'.")
        self.llm = llm
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.language: Literal["fr", "en"] = language
        self.title = title
        self._clock = clock or _utc_now

    # ------------------------------------------------------------------
    # Point d'entrée
    # ------------------------------------------------------------------

    def run(
        self,
        portfolio: PortfolioReport,
        search: SearchReport | None,
        analysis: AnalysisReport,
        *,
        language: Literal["fr", "en"] | None = None,
        repair_feedback: list[str] | None = None,
        instructions: str = "",
        output_dir: str | Path | None = None,
        as_of: datetime | None = None,
        execution_id: str | None = None,
    ) -> ReportArtifact:
        """Produit un rapport validé et exporté, ou un artefact en échec explicite."""
        if language is not None and language not in ("fr", "en"):
            raise ValueError("language doit être 'fr' ou 'en'.")
        report_language: Literal["fr", "en"] = language or self.language
        generated_at = ensure_utc(as_of if as_of is not None else self._clock())
        report_id = f"report_{generated_at.strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"

        def build_artifact(**updates: Any) -> ReportArtifact:
            base: dict[str, Any] = {
                "report_id": report_id,
                "title": self.title,
                "generated_at": generated_at,
                "language": report_language,
                "portfolio_name": portfolio.source_path or None,
                "execution_id": execution_id,
            }
            base.update(updates)
            return ReportArtifact(**base)

        # --- Prérequis : aucun appel LLM si les artefacts sont inutilisables ---
        prerequisite_errors: list[str] = []
        if not portfolio.is_usable:
            prerequisite_errors.append(
                "Portefeuille inutilisable : le rapport ne peut pas être rédigé."
            )
        if analysis is None or analysis.status != "complete":
            prerequisite_errors.append(
                "Analyse consolidée absente ou en échec : le rapport ne peut pas être rédigé."
            )
        if prerequisite_errors:
            return build_artifact(
                validation_passed=False,
                generation_errors=prerequisite_errors,
                export_status="skipped",
            )

        # --- Rédaction structurée par le LLM ---
        messages = self._build_messages(
            portfolio=portfolio,
            search=search,
            analysis=analysis,
            report_language=report_language,
            repair_feedback=repair_feedback,
            instructions=instructions,
        )
        try:
            structured_llm = self.llm.with_structured_output(ReportDraft)
            raw_draft = structured_llm.invoke(messages)
            if isinstance(raw_draft, ReportDraft):
                draft = raw_draft
            elif isinstance(raw_draft, dict):
                draft = ReportDraft.model_validate(raw_draft)
            elif hasattr(raw_draft, "model_dump"):
                draft = ReportDraft.model_validate(raw_draft.model_dump())
            else:
                raise ValueError(
                    f"Sortie structurée inattendue : {type(raw_draft).__name__}."
                )
        except Exception as exc:  # noqa: BLE001 - erreur LLM/schéma structurée
            detail = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:300]
            return build_artifact(
                validation_passed=False,
                generation_errors=[f"Rédaction LLM impossible : {detail}"],
                export_status="skipped",
            )

        source_ids = {source.id for source in search.sources} if search is not None else set()
        finding_ids = {finding.id for finding in analysis.findings}

        validation_errors, normalized_recs, cited_ids = self._validate_draft(
            draft,
            source_ids=source_ids,
            finding_ids=finding_ids,
            require_external_citations=bool(
                analysis.market_context_available and source_ids
            ),
            report_language=report_language,
        )
        if validation_errors:
            return build_artifact(
                validation_passed=False,
                validation_errors=validation_errors,
                recommendations=normalized_recs,
                cited_source_ids=cited_ids,
                export_status="skipped",
            )

        markdown = self._assemble_markdown(
            draft=draft,
            recommendations=normalized_recs,
            cited_source_ids=cited_ids,
            portfolio=portfolio,
            search=search,
            analysis=analysis,
            report_language=report_language,
            generated_at=generated_at,
        )
        structure_errors = self.validate_markdown_structure(markdown)
        if structure_errors:
            return build_artifact(
                validation_passed=False,
                validation_errors=structure_errors,
                recommendations=normalized_recs,
                cited_source_ids=cited_ids,
                export_status="skipped",
            )

        target_dir = (
            Path(output_dir)
            if output_dir is not None
            else (self.output_dir or get_settings().report_output_path)
        )
        labels = _LABELS[report_language]
        header_right = (
            f"{labels['generated_on']} {generated_at.strftime('%Y-%m-%d %H:%M UTC')}"
        )
        export = save_report_files(
            markdown,
            report_id,
            target_dir,
            title=self.title,
            header_right=header_right,
            footer_left=labels["pdf_footer"],
        )

        return build_artifact(
            markdown=markdown,
            markdown_path=str(export.markdown_path) if export.markdown_path else None,
            pdf_path=str(export.pdf_path) if export.pdf_path else None,
            validation_passed=True,
            validation_errors=[],
            export_status=export.export_status,
            export_errors=export.errors,
            recommendations=normalized_recs,
            cited_source_ids=cited_ids,
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_draft(
        self,
        draft: ReportDraft,
        *,
        source_ids: set[str],
        finding_ids: set[str],
        require_external_citations: bool,
        report_language: Literal["fr", "en"] = "fr",
    ) -> tuple[list[str], list[Recommendation], list[str]]:
        errors: list[str] = []
        allowed_ids = source_ids | finding_ids

        for field_name, section_title in _NARRATIVE_FIELDS:
            content = getattr(draft, field_name).strip()
            if len(content) < 40:
                errors.append(
                    f"Section « {section_title} » : contenu trop court ou vide."
                )
            if _MARKDOWN_HEADING_LINE.search(content):
                errors.append(
                    f"Section « {section_title} » : les titres Markdown sont interdits "
                    "dans le contenu (ils sont ajoutés par le code)."
                )

        section_texts = [
            (section_title, getattr(draft, field_name))
            for field_name, section_title in _NARRATIVE_FIELDS
        ]
        narrative_texts = [content for _, content in section_texts]
        normalized_recommendations: list[Recommendation] = []
        cited_sources: set[str] = set()

        # Recommandations et références de preuve.
        for rec_index, recommendation in enumerate(draft.recommendations, start=1):
            normalized_refs: list[str] = []
            rec_has_error = False
            for raw_ref in recommendation.evidence_refs:
                ref = _normalize_ref(raw_ref)
                if ref in allowed_ids:
                    if ref not in normalized_refs:
                        normalized_refs.append(ref)
                    if ref.startswith("S"):
                        cited_sources.add(ref)
                else:
                    rec_has_error = True
                    errors.append(
                        f"Recommandation {rec_index} : référence de preuve inconnue "
                        f"« {raw_ref} » (IDs autorisés : constats F# et sources S# du dossier)."
                    )
            if not normalized_refs and not rec_has_error:
                rec_has_error = True
                errors.append(
                    f"Recommandation {rec_index} : au moins une référence de preuve est requise."
                )

            rec_texts = (
                recommendation.title,
                recommendation.observation,
                recommendation.rationale,
                recommendation.limits,
            )
            for text_value in rec_texts:
                if _MARKDOWN_HEADING_LINE.search(text_value):
                    errors.append(
                        f"Recommandation {rec_index} : les titres Markdown sont interdits "
                        "dans les champs de texte."
                    )
            narrative_texts.extend(rec_texts)

            if normalized_refs:
                normalized_recommendations.append(
                    recommendation.model_copy(update={"evidence_refs": normalized_refs})
                )

        # Citations inline [S#] / [F#] dans tous les textes narratifs.
        combined_text = "\n".join(narrative_texts)
        errors.extend(
            _language_validation_errors(
                combined_text=combined_text,
                section_texts=section_texts,
                report_language=report_language,
            )
        )
        for ref in _extract_citations(combined_text):
            if ref.startswith("S"):
                if ref in source_ids:
                    cited_sources.add(ref)
                else:
                    errors.append(
                        f"Citation externe inconnue « [{ref}] » : aucune source de ce "
                        "registre n'existe dans les résultats de recherche."
                    )
            elif ref not in finding_ids:
                errors.append(
                    f"Citation interne inconnue « [{ref}] » : aucun constat interne de "
                    "ce numéro n'existe."
                )

        # Refuse les citations mal formées qui contiennent un identifiant S#/F#
        # sans respecter les formats acceptés (ex. plage [S1-S24] ou texte
        # libre) : sans ce contrôle, elles échapperaient à l'extraction et ne
        # seraient ni validées ni listées dans la section Références.
        for bracket in _BRACKET_GROUP_PATTERN.finditer(combined_text):
            raw_group = bracket.group(0)
            if _CITATION_TOKEN_PATTERN.search(
                bracket.group(1)
            ) and not _CITATION_GROUP_PATTERN.fullmatch(raw_group):
                errors.append(
                    f"Citation mal formée « {raw_group[:60]} » : utiliser des "
                    "références séparées comme [S1] ou [S1, S2] (plages et texte "
                    "libre interdits)."
                )

        if require_external_citations and not any(
            ref.startswith("S")
            for ref in _extract_citations(draft.market_landscape)
        ):
            errors.append(
                "Section « Introduction on Market Landscape » : au moins une source "
                "externe [S#] doit être citée car des sources vérifiables sont disponibles."
            )

        cited_list = sorted(cited_sources, key=lambda item: int(item[1:]))

        # Dédoublonnage des messages d'erreur tout en conservant l'ordre.
        unique_errors = list(dict.fromkeys(errors))
        return unique_errors, normalized_recommendations, cited_list

    @staticmethod
    def validate_markdown_structure(markdown: str) -> list[str]:
        """Vérifie la présence, l'ordre et l'unicité des sept sections imposées."""
        errors: list[str] = []
        expected = [f"{number}. {title}" for number, title in REPORT_SECTIONS]
        actual: list[str] = []
        positions: list[int] = []
        lines = markdown.splitlines()
        for index, line in enumerate(lines):
            match = _H2_LINE.match(line.strip())
            if match:
                actual.append(match.group(1).strip())
                positions.append(index)
            elif line.lstrip().startswith("## ") and not line.lstrip().startswith("###"):
                actual.append(line.strip()[3:].strip())
                positions.append(index)

        if actual != expected:
            errors.append(
                "Structure invalide : les sept sections imposées doivent apparaître "
                f"exactement dans l'ordre attendu. Attendu={expected!r}, obtenu={actual!r}."
            )
            return errors

        for section_index, (_, title) in enumerate(REPORT_SECTIONS):
            start = positions[section_index] + 1
            end = positions[section_index + 1] if section_index + 1 < len(positions) else len(lines)
            body = "\n".join(lines[start:end]).strip()
            if not body:
                errors.append(f"Section « {title} » : corps vide.")
        return errors

    # ------------------------------------------------------------------
    # Assemblage Markdown
    # ------------------------------------------------------------------

    def _assemble_markdown(
        self,
        *,
        draft: ReportDraft,
        recommendations: list[Recommendation],
        cited_source_ids: list[str],
        portfolio: PortfolioReport,
        search: SearchReport | None,
        analysis: AnalysisReport,
        report_language: Literal["fr", "en"],
        generated_at: datetime,
    ) -> str:
        labels = _LABELS[report_language]
        timestamp = generated_at.strftime("%Y-%m-%d %H:%M UTC")
        lines: list[str] = [
            f"# {self.title}",
            "",
            f"**{labels['generated_on']}:** {timestamp} | "
            f"**{labels['language']}:** {report_language.upper()} | "
            f"**{labels['scope']}:** {labels['scope_note']}",
            "",
            f"> {labels['disclaimer']}",
            "",
            f"## 1. {REPORT_SECTIONS[0][1]}",
            "",
            draft.market_landscape.strip(),
            "",
            f"## 2. {REPORT_SECTIONS[1][1]}",
            "",
            draft.portfolio_overview.strip(),
            "",
            f"## 3. {REPORT_SECTIONS[2][1]}",
            "",
            draft.investment_strategy.strip(),
            "",
            f"## 4. {REPORT_SECTIONS[3][1]}",
            "",
            draft.performance_analysis.strip(),
            "",
            f"## 5. {REPORT_SECTIONS[4][1]}",
            "",
        ]

        for rec_index, recommendation in enumerate(recommendations, start=1):
            refs = ", ".join(f"[{ref}]" for ref in recommendation.evidence_refs)
            lines.extend(
                [
                    f"### {labels['recommendation']} {rec_index} — {recommendation.title}",
                    "",
                    f"**{labels['observation']}:** {recommendation.observation}",
                    "",
                    f"**{labels['evidence']}:** {refs}",
                    "",
                    f"**{labels['rationale']}:** {recommendation.rationale}",
                    "",
                    f"**{labels['limits']}:** {recommendation.limits}",
                    "",
                ]
            )

        lines.extend(
            [
                f"## 6. {REPORT_SECTIONS[5][1]}",
                "",
                draft.conclusion.strip(),
                "",
                f"## 7. {REPORT_SECTIONS[6][1]}",
                "",
                f"### {labels['external_sources']}",
                "",
            ]
        )

        source_map: dict[str, SearchSource] = (
            {source.id: source for source in search.sources} if search is not None else {}
        )
        if cited_source_ids:
            for source_id in cited_source_ids:
                source = source_map.get(source_id)
                if source is None:
                    continue
                published = (
                    source.published_date.isoformat()
                    if source.published_date is not None
                    else labels["unknown_date"]
                )
                title = _clean_source_title(source.title)
                lines.append(
                    f"- [{source.id}] {title} — {source.domain} — "
                    f"{labels['published']} {published}; {labels['retrieved']} "
                    f"{source.retrieved_at.date().isoformat()} — {source.url}"
                )
        else:
            lines.append(f"- {labels['no_external']}")

        lines.extend(
            [
                "",
                f"### {labels['internal_sources']}",
                "",
                f"- {labels['portfolio_file']}: "
                f"{portfolio.source_path or labels['uploaded_file']} "
                f"({labels['analysis_date']}: {analysis.as_of.date().isoformat()}).",
            ]
        )
        for finding in analysis.findings:
            lines.append(f"- [{finding.id}] {finding.statement}")

        lines.append("")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Dossier de preuves et prompt
    # ------------------------------------------------------------------

    def _build_messages(
        self,
        *,
        portfolio: PortfolioReport,
        search: SearchReport | None,
        analysis: AnalysisReport,
        report_language: Literal["fr", "en"],
        repair_feedback: list[str] | None,
        instructions: str = "",
    ) -> list[Any]:
        language_name = "français" if report_language == "fr" else "English"
        language_plain = "français" if report_language == "fr" else "anglais"
        system_prompt = (
            f"Langue de rédaction obligatoire : {language_name}. Rédige l'intégralité "
            f"des champs de texte en {language_plain}, quelle que soit la langue des "
            "sources ou des extraits du dossier de preuves. Les titres de sections "
            "sont ajoutés par le code en anglais.\n\n"
            "Tu es le Document Writer Agent d'un système multi-agents d'analyse de "
            "portefeuille. Tu rédiges un rapport professionnel à partir du dossier de "
            "preuves fourni par l'utilisateur.\n\n"
            "Règles impératives :\n"
            "1. Le dossier de preuves est ta seule source de vérité. N'ajoute aucun chiffre, "
            "cours, rendement, date, événement ou source qui n'y figure pas et ne recalcule "
            "pas les montants.\n"
            "2. Ne confonds jamais le coût d'acquisition avec une valeur actuelle. Si la "
            "valorisation ou la performance est indiquée comme indisponible, explique-le "
            "clairement sans inventer de performance ni d'estimation chiffrée.\n"
            "3. Chaque affirmation de marché externe doit être suivie de la ou des citations "
            "exactes [S#] des sources fournies. N'utilise jamais un identifiant absent du "
            "dossier. Si aucune donnée de marché n'est disponible, indique-le explicitement "
            "dans Introduction on Market Landscape sans extrapoler.\n"
            "4. Distingue les faits calculés, les faits externes sourcés, les limites et les "
            "recommandations. Signale les données manquantes et la qualité des données.\n"
            "5. Les recommandations sont des pistes d'analyse ou d'action à examiner, jamais "
            "des instructions d'achat ou de vente ni un conseil personnalisé. Rédige 2 à 5 "
            "recommandations ; pour chacune, fournis title, observation, evidence_refs "
            "(liste d'identifiants F# et/ou S# du dossier, sans crochets), rationale et limits. "
            "Chaque recommandation doit être justifiée par au moins une preuve du dossier.\n"
            "6. Ne mets aucun titre Markdown (#, ##, ###) dans les champs de texte. Tu peux "
            "utiliser des listes, du gras et des tableaux Markdown simples. N'inclus ni la "
            "section References ni les titres de sections numérotés : le code les assemble.\n"
            "7. Contenu attendu des champs :\n"
            "- market_landscape : conjoncture et faits de marché sourcés et datés, en citant "
            "[S#] ; limites de la recherche le cas échéant.\n"
            "- portfolio_overview : composition, coût d'acquisition, répartition sectorielle, "
            "concentration, qualité des données.\n"
            "- investment_strategy : stratégie observable à partir des seuls faits "
            "(concentration, secteurs, ancienneté), sans supposer les intentions de "
            "l'investisseur.\n"
            "- performance_analysis : explique que la valeur actuelle et le rendement ne sont "
            "pas calculables lorsque c'est le cas et pourquoi ; présente uniquement les faits "
            "disponibles sans les présenter comme une performance de marché.\n"
            "- conclusion : synthèse nuancée, limites principales, rappel du caractère non "
            "prescriptif du rapport.\n"
            f"8. Langue de rédaction : {language_name}. Rédige tous les champs de texte "
            f"(market_landscape, portfolio_overview, investment_strategy, "
            "performance_analysis, conclusion et, pour chaque recommandation, title, "
            f"observation, rationale, limits) intégralement en {language_plain}, même si "
            "les sources ou le dossier de preuves sont rédigés dans une autre langue. "
            "Ne recopie pas les extraits sources tels quels : reformule-les dans la "
            "langue exigée. Les titres de sections sont ajoutés par le code en anglais. "
            "Sois clair, professionnel et concis (environ 120 à 250 mots par section "
            "narrative)."
        )

        evidence_parts = [
            "### DOSSIER DE PREUVES — SOURCE UNIQUE DE VÉRITÉ",
            "",
            self._format_portfolio_block(portfolio),
            "",
            self._format_search_block(search),
            "",
            self._format_analysis_block(analysis),
            "",
            "### IDENTIFIANTS AUTORISÉS",
            "- Constats internes (evidence_refs) : "
            + (", ".join(f.id for f in analysis.findings) or "aucun"),
            "- Sources externes (citations [S#] et evidence_refs) : "
            + (
                ", ".join(source.id for source in search.sources)
                if search is not None and search.sources
                else "aucune"
            ),
        ]

        if instructions.strip():
            evidence_parts.extend(
                [
                    "",
                    "### CONSIGNE DU SUPERVISOR POUR CETTE RÉDACTION",
                    instructions.strip()[:800],
                ]
            )

        if repair_feedback:
            evidence_parts.extend(
                [
                    "",
                    "### CORRECTIONS DEMANDÉES APRÈS UNE TENTATIVE INVALIDE",
                    *[f"- {item}" for item in repair_feedback],
                    "",
                    "Corrige impérativement ces points et respecte toutes les règles.",
                ]
            )

        user_prompt = (
            "Rédige le rapport structuré à partir du dossier de preuves ci-dessous.\n"
            f"Rappel impératif : tous les champs de texte, y compris les titres, "
            "observations, justifications et limites des recommandations, doivent être "
            f"rédigés en {language_plain}, même si les sources du dossier sont dans une "
            "autre langue.\n\n"
            + "\n".join(evidence_parts)
        )
        return [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]

    @staticmethod
    def _format_issues_block(issues: list[Any], limit: int = 30) -> list[str]:
        if not issues:
            return ["- Aucune anomalie signalée."]
        lines: list[str] = []
        for issue in issues[:limit]:
            location = f" (ligne {issue.row_number})" if issue.row_number else ""
            lines.append(f"- [{issue.severity}] {issue.code}{location} : {issue.message}")
        if len(issues) > limit:
            lines.append(f"- ... {len(issues) - limit} autre(s) anomalie(s) non détaillée(s).")
        return lines

    def _format_portfolio_block(self, portfolio: PortfolioReport) -> str:
        lines: list[str] = [
            "### DONNÉES DU PORTEFEUILLE (calculs déterministes)",
            f"- Date d'analyse (UTC) : {portfolio.as_of.strftime('%Y-%m-%d %H:%M')}",
            f"- Fichier source : {portfolio.source_path or 'fichier importé'}",
            f"- Lignes : total={portfolio.total_rows}, valides={portfolio.valid_rows}, "
            f"invalides={portfolio.invalid_rows} ; avertissements={portfolio.warning_count}",
            f"- Coût d'acquisition total : {_format_money(portfolio.total_invested)} "
            "(unité monétaire non précisée)",
            f"- Symboles distincts : {portfolio.position_count} ; secteurs : {portfolio.sector_count}",
            f"- Concentration : première position={_format_pct(portfolio.top_position_weight)}, "
            f"top 3 positions={_format_pct(portfolio.top3_weight)}, "
            f"HHI sectoriel={portfolio.sector_hhi:.3f}, HHI positions={portfolio.position_hhi:.3f}",
            f"- Ancienneté moyenne pondérée par le coût : "
            f"{portfolio.cost_weighted_average_age_days:.1f} jours ; achats du "
            f"{portfolio.oldest_purchase_date} au {portfolio.newest_purchase_date}",
            "",
            "Répartition sectorielle (coût d'acquisition) :",
        ]
        for sector in portfolio.sector_allocation:
            lines.append(
                f"- {sector.sector} : {_format_money(sector.amount)} "
                f"({_format_pct(sector.weight)}, {sector.lots} ligne(s))"
            )
        lines.append("")
        lines.append("Poids par position (symboles agrégés, coût d'acquisition) :")
        for position in portfolio.position_weights:
            lines.append(
                f"- {position.symbol} : {_format_money(position.amount)} "
                f"({_format_pct(position.weight)}, {position.lots} ligne(s), "
                f"secteur(s) : {', '.join(position.sectors)})"
            )
        lines.append("")
        lines.append("Hypothèses :")
        lines.extend(f"- {item}" for item in portfolio.assumptions)
        lines.append("")
        lines.append("Anomalies et avertissements du portefeuille :")
        lines.extend(self._format_issues_block(portfolio.issues))
        return "\n".join(lines)

    def _format_search_block(self, search: SearchReport | None) -> str:
        if search is None:
            return (
                "### RECHERCHE WEB\n"
                "- Aucune recherche web n'a été effectuée (mode sans recherche ou étape non exécutée).\n"
                "- Contexte de marché disponible : non."
            )
        lines: list[str] = [
            "### RECHERCHE WEB",
            f"- Statut : {search.status} ; requêtes exécutées : {search.queries_executed} ; "
            f"requêtes en échec : {len(search.queries_failed)}",
            f"- Contexte de marché exploitable : {'oui' if search.has_market_context else 'non'} ; "
            f"sources={len(search.sources)} ; affirmations citées={len(search.claims)}",
        ]
        if search.unsearched_symbols:
            lines.append(
                "- Actifs non couverts par la recherche : "
                + ", ".join(search.unsearched_symbols)
            )
        if search.claims:
            lines.append("")
            lines.append("Affirmations citées (faits externes, déjà rattachés à leurs sources) :")
            for claim in search.claims:
                refs = " ".join(f"[{sid}]" for sid in claim.source_ids)
                symbols = f" (actifs : {', '.join(claim.symbols)})" if claim.symbols else ""
                lines.append(f"- ({claim.category}) {claim.text} {refs}{symbols}")
        if search.unavailable_topics:
            lines.append("")
            lines.append("Sujets indisponibles ou non couverts :")
            lines.extend(f"- {topic}" for topic in search.unavailable_topics)
        if search.notes:
            lines.append("")
            lines.append("Notes de recherche :")
            lines.extend(f"- {note}" for note in search.notes)
        if search.issues:
            lines.append("")
            lines.append("Incidents de recherche :")
            lines.extend(self._format_issues_block(search.issues, limit=12))
        if search.sources:
            lines.append("")
            lines.append("Registre des sources (IDs, titres, domaines, dates, URL, extraits) :")
            for source in search.sources:
                published = (
                    source.published_date.isoformat()
                    if source.published_date is not None
                    else "inconnue"
                )
                lines.extend(
                    [
                        f"[{source.id}] {source.title}",
                        f"  Domaine : {source.domain} ; publication : {published} ; "
                        f"consultation : {source.retrieved_at.date().isoformat()}",
                        f"  URL : {source.url}",
                        f"  Extrait : {source.snippet or '(extrait vide)'}",
                    ]
                )
        return "\n".join(lines)

    @staticmethod
    def _format_analysis_block(analysis: AnalysisReport) -> str:
        lines: list[str] = [
            "### ANALYSE CONSOLIDÉE (constats et limites)",
            "Constats internes (IDs F# à utiliser dans evidence_refs ; ne pas citer de F# inexistant) :",
        ]
        for finding in analysis.findings:
            lines.append(
                f"- [{finding.id}] ({finding.category}, {finding.kind}) : {finding.statement}"
            )
        lines.append("")
        lines.append("Indicateurs indisponibles (à signaler dans Performance Analysis) :")
        for unavailable in analysis.unavailable_metrics:
            lines.append(
                f"- {unavailable.metric} : {unavailable.reason} "
                f"Données requises : {unavailable.required_data}"
            )
        lines.append("")
        lines.append("Notes méthodologiques :")
        lines.extend(f"- {note}" for note in analysis.methodology_notes)
        return "\n".join(lines)
