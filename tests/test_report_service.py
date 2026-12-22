"""Tests du service de rapport : rendu PDF ReportLab et sauvegarde des fichiers."""

from __future__ import annotations

import pytest
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
)

import services.report_service as report_service
from services.report_service import (
    ExportResult,
    _inline,
    _pdf_safe,
    markdown_to_flowables,
    render_report_pdf,
    save_report_files,
)

SAMPLE_MARKDOWN = """# Portfolio Analysis Report

**Généré le:** 2026-12-17 12:00 UTC | **Langue:** FR | **Base d'analyse:** coût d'acquisition

> Avertissement : ce rapport ne constitue pas un conseil financier personnalisé.

## 1. Introduction on Market Landscape

Le contexte de marché est contrasté [S1]. Les taux → stables ; devise € et œufs.

## 2. Portfolio Overview

| Secteur | Montant | Poids |
|---|---|---|
| Technology | 18 433,41 | 57,2 % |
| Financials | 3 387,50 | 10,5 % |

- Premier élément avec **gras** et *italique*.
- Deuxième élément avec `code` et [source](https://example.com/?a=1&b=2).

## 3. Investment Strategy

1. Première étape.
2. Deuxième étape.

### Recommandation 1 — Documenter la concentration

**Constat:** Un secteur domine le coût d'acquisition.

## 4. Performance Analysis

La valeur actuelle n'est pas calculable.

## 5. Recommendations

### Recommandation 1 — Documenter la concentration

**Éléments de preuve:** [F1], [S1]

## 6. Conclusion

Synthèse nuancée 😀 avec caractères spéciaux ≤ ≥ ≈ × … — •.

## 7. References

### Sources externes

- [S1] Source test — example.com — Publié le 2026-12-10; Consulté le 2026-12-17 — https://example.com/a

### Sources internes

- [F1] Constat interne.
"""


# ---------------------------------------------------------------------------
# Assainissement Unicode et balisage inline
# ---------------------------------------------------------------------------


def test_pdf_safe_preserves_cp1252_and_maps_unsupported_characters() -> None:
    raw = (
        "Français œufs € — … → ≤ ≥ ≈ × • 😀 漢"
        "\u00a0\u202f\u200b"
    )
    safe = _pdf_safe(raw)

    assert "Français œufs €" in safe
    assert " - " in safe  # tiret cadratin
    assert "..." in safe  # points de suspension
    assert "->" in safe
    assert "<=" in safe and ">=" in safe
    assert "~" in safe and "x" in safe and "•" not in safe
    assert "😀" not in safe and "漢" not in safe
    assert safe.count("?") == 2
    assert "\u200b" not in safe
    # Le résultat est intégralement encodable en cp1252 (polices PDF standard).
    safe.encode("cp1252")


def test_pdf_safe_replaces_typographic_punctuation() -> None:
    assert _pdf_safe("l’été “citation” – test") == "l'été \"citation\" - test"
    assert _pdf_safe("a\tb") == "a b"


def test_inline_markup_protects_code_spans_and_escapes_xml() -> None:
    rendered = _inline(
        "Texte **gras** et *italique* avec `a*b*c` et "
        "[site](https://example.com/?a=1&b=2) <script>"
    )

    assert "<b>gras</b>" in rendered
    assert "<i>italique</i>" in rendered
    assert '<font name="Courier" size="8.4">a*b*c</font>' in rendered
    assert "a<i>b</i>c" not in rendered
    assert (
        '<link href="https://example.com/?a=1&amp;b=2" color="#1f5f8b">'
        "<u>site</u></link>" in rendered
    )
    assert "&lt;script&gt;" in rendered
    assert "<script>" not in rendered


def test_inline_applies_pdf_sanitizer() -> None:
    rendered = _inline("Flèche → 😀 et €")
    # La flèche devient "->" puis ">" est échappé pour le balisage ReportLab.
    assert "Flèche -&gt; ? et €" in rendered
    assert "😀" not in rendered


def _table_cells(table: Table) -> list[list[str]]:
    return [
        [cell.text if isinstance(cell, Paragraph) else str(cell) for cell in row]
        for row in table._cellvalues
    ]


# ---------------------------------------------------------------------------
# Conversion Markdown -> flowables
# ---------------------------------------------------------------------------


def test_markdown_to_flowables_supports_report_subset() -> None:
    markdown = """# Titre principal

## 1. Section

### Sous-section

#### Détail

Paragraphe sur
deux lignes avec **gras**.

- élément un
  suite du un
- élément deux

1. premier
2. deuxième

> Citation **importante**

```python
x = 1 < 2
```

| Col A | Col B |
|---|---|
| a1 | b1 |
| a2 |

---
"""
    flowables = markdown_to_flowables(markdown, available_width=500)
    paragraphs = [f for f in flowables if isinstance(f, Paragraph)]

    by_style: dict[str, list[Paragraph]] = {}
    for paragraph in paragraphs:
        by_style.setdefault(paragraph.style.name, []).append(paragraph)

    assert by_style["H1"][0].text == "Titre principal"
    assert by_style["H2"][0].text == "1. Section"
    assert by_style["H3"][0].text == "Sous-section"
    assert by_style["H4"][0].text == "Détail"
    assert by_style["Body"][0].text == "Paragraphe sur deux lignes avec <b>gras</b>."

    bullets = by_style["Bullet"]
    assert [b.bulletText for b in bullets] == ["•", "•", "1.", "2."]
    assert bullets[0].text == "élément un suite du un"
    assert bullets[1].text == "élément deux"
    assert bullets[2].text == "premier"
    assert bullets[3].text == "deuxième"

    assert by_style["Quote"][0].text == "Citation <b>importante</b>"

    code_blocks = [f for f in flowables if isinstance(f, Preformatted)]
    assert len(code_blocks) == 1
    assert code_blocks[0].style.name == "Code"

    tables = [f for f in flowables if isinstance(f, Table)]
    assert len(tables) == 1
    cells = _table_cells(tables[0])
    assert cells == [
        ["Col A", "Col B"],
        ["a1", "b1"],
        ["a2", ""],
    ]

    assert any(isinstance(f, HRFlowable) for f in flowables)
    assert any(isinstance(f, Spacer) for f in flowables)


def test_markdown_to_flowables_handles_empty_and_plain_text() -> None:
    assert markdown_to_flowables("", available_width=500) == []
    plain = markdown_to_flowables("Un simple paragraphe.", available_width=500)
    assert len(plain) == 1
    assert isinstance(plain[0], Paragraph)
    assert plain[0].style.name == "Body"
    assert plain[0].text == "Un simple paragraphe."


def test_markdown_to_flowables_escapes_table_and_paragraph_content() -> None:
    flowables = markdown_to_flowables(
        "Texte avec <b>balise</b> & entité.\n\n| A | B |\n|---|---|\n| <x> | a & b |",
        available_width=400,
    )
    paragraphs = [f for f in flowables if isinstance(f, Paragraph)]
    assert paragraphs[0].text == "Texte avec &lt;b&gt;balise&lt;/b&gt; &amp; entité."
    table = next(f for f in flowables if isinstance(f, Table))
    cells = _table_cells(table)
    assert cells[1] == ["&lt;x&gt;", "a &amp; b"]


# ---------------------------------------------------------------------------
# Rendu PDF
# ---------------------------------------------------------------------------


def test_render_report_pdf_creates_valid_pdf(tmp_path) -> None:
    output = tmp_path / "sous_dossier" / "rapport.pdf"
    result = render_report_pdf(
        SAMPLE_MARKDOWN,
        output,
        title="Rapport d'analyse été œ €",
        header_right="Généré le 2026-12-17 12:00 UTC",
        footer_left="Document généré automatiquement — aide à l'analyse.",
    )

    assert result == output
    assert output.exists()
    data = output.read_bytes()
    assert data.startswith(b"%PDF-")
    assert b"%%EOF" in data[-128:]
    assert len(data) > 2000


def test_render_report_pdf_supports_long_header_and_special_characters(tmp_path) -> None:
    long_title = "Titre très long avec caractères spéciaux → ≤ 😀 " * 6
    markdown = SAMPLE_MARKDOWN + (
        "\n\nParagraphe additionnel avec emoji 😀, flèche →, symboles ≤ ≥ ≈ et "
        "texte suffisamment long pour provoquer des retours à la ligne automatiques "
        "dans le rendu PDF. " * 8
    )
    output = tmp_path / "long.pdf"
    render_report_pdf(
        markdown,
        output,
        title=long_title,
        header_right=long_title,
        footer_left=long_title,
    )
    assert output.read_bytes().startswith(b"%PDF-")


@pytest.mark.parametrize("markdown", ["", "   ", "\n\n\t\n"])
def test_render_report_pdf_rejects_empty_markdown(tmp_path, markdown: str) -> None:
    output = tmp_path / "empty.pdf"
    with pytest.raises(ValueError):
        render_report_pdf(markdown, output)
    assert not output.exists()


# ---------------------------------------------------------------------------
# Sauvegarde des fichiers
# ---------------------------------------------------------------------------


def test_save_report_files_complete_export(tmp_path) -> None:
    target = tmp_path / "rapports"
    result = save_report_files(
        SAMPLE_MARKDOWN,
        "report_20261217_120000_abcd1234",
        target,
        title="Portfolio Analysis Report",
        header_right="Généré le 2026-12-17",
    )

    assert isinstance(result, ExportResult)
    assert result.export_status == "complete"
    assert result.errors == []
    assert result.markdown_path == target / "report_20261217_120000_abcd1234.md"
    assert result.pdf_path == target / "report_20261217_120000_abcd1234.pdf"
    assert result.markdown_path.read_text(encoding="utf-8") == SAMPLE_MARKDOWN
    assert result.pdf_path.read_bytes().startswith(b"%PDF-")


@pytest.mark.parametrize(
    "report_id",
    [
        "",
        "../evil",
        "a/b",
        "a\\b",
        ".hidden",
        "id with space",
        "report.json",
        "a" * 82,
    ],
)
def test_save_report_files_rejects_unsafe_report_id(tmp_path, report_id: str) -> None:
    result = save_report_files(SAMPLE_MARKDOWN, report_id, tmp_path)

    assert result.export_status == "failed"
    assert result.markdown_path is None
    assert result.pdf_path is None
    assert any("Identifiant de rapport invalide" in e for e in result.errors)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("markdown", ["", "   \n"])
def test_save_report_files_rejects_empty_markdown(tmp_path, markdown: str) -> None:
    result = save_report_files(markdown, "report_valide_1", tmp_path)

    assert result.export_status == "failed"
    assert result.markdown_path is None
    assert result.pdf_path is None
    assert any("Markdown vide" in e for e in result.errors)
    assert list(tmp_path.iterdir()) == []


def test_save_report_files_reports_markdown_write_failure(tmp_path) -> None:
    blocker = tmp_path / "blocked"
    blocker.write_text("fichier existant", encoding="utf-8")

    result = save_report_files(SAMPLE_MARKDOWN, "report_x", blocker)

    assert result.export_status == "failed"
    assert result.markdown_path is None
    assert result.pdf_path is None
    assert any("Écriture du Markdown impossible" in e for e in result.errors)


def test_save_report_files_partial_export_when_pdf_fails(tmp_path, monkeypatch) -> None:
    def failing_renderer(markdown_text, output_path, **kwargs):  # noqa: ANN001, ARG001
        raise RuntimeError("panne PDF simulée")

    monkeypatch.setattr(report_service, "render_report_pdf", failing_renderer)

    result = save_report_files(SAMPLE_MARKDOWN, "report_partial", tmp_path)

    assert result.export_status == "partial"
    assert result.markdown_path is not None and result.markdown_path.exists()
    assert result.markdown_path.read_text(encoding="utf-8") == SAMPLE_MARKDOWN
    assert result.pdf_path is None
    assert not (tmp_path / "report_partial.pdf").exists()
    assert any(
        "Génération PDF impossible" in e and "panne PDF simulée" in e
        for e in result.errors
    )


def test_save_report_files_cleans_junk_pdf_when_renderer_fails(tmp_path, monkeypatch) -> None:
    def failing_renderer(markdown_text, output_path, **kwargs):  # noqa: ANN001, ARG001
        from pathlib import Path

        Path(output_path).write_bytes(b"junk")
        raise OSError("disque plein")

    monkeypatch.setattr(report_service, "render_report_pdf", failing_renderer)

    result = save_report_files(SAMPLE_MARKDOWN, "report_partial2", tmp_path)

    assert result.export_status == "partial"
    assert result.markdown_path is not None and result.markdown_path.exists()
    assert result.pdf_path is None
    assert not (tmp_path / "report_partial2.pdf").exists()


def test_save_report_files_treats_empty_generated_pdf_as_partial(tmp_path, monkeypatch) -> None:
    def empty_renderer(markdown_text, output_path, **kwargs):  # noqa: ANN001, ARG001
        from pathlib import Path

        Path(output_path).write_bytes(b"")
        return Path(output_path)

    monkeypatch.setattr(report_service, "render_report_pdf", empty_renderer)

    result = save_report_files(SAMPLE_MARKDOWN, "report_empty_pdf", tmp_path)

    assert result.export_status == "partial"
    assert result.pdf_path is None
    assert result.markdown_path is not None
    assert not (tmp_path / "report_empty_pdf.pdf").exists()
    assert any("PDF généré est vide ou absent" in e for e in result.errors)
