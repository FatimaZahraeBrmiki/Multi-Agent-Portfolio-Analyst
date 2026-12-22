"""Rendu PDF (ReportLab) et sauvegarde des rapports Markdown/PDF."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from xml.sax.saxutils import escape as xml_escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# Palette et styles
# ---------------------------------------------------------------------------

NAVY = colors.HexColor("#12263f")
ACCENT = colors.HexColor("#1f5f8b")
TEXT = colors.HexColor("#1f2933")
MUTED = colors.HexColor("#5b6770")
LIGHT = colors.HexColor("#f3f6f9")
GRID = colors.HexColor("#d5dde5")
STRIPE = colors.HexColor("#f8fafc")

_PAGE_MARGIN_X = 18 * mm
_PAGE_MARGIN_TOP = 23 * mm
_PAGE_MARGIN_BOTTOM = 21 * mm

DEFAULT_FOOTER = (
    "Document généré automatiquement — aide à l'analyse, ne constitue pas un "
    "conseil financier personnalisé."
)

_PDF_REPLACEMENTS: dict[str, str] = {
    "\u00a0": " ",
    "\u202f": " ",
    "\u2009": " ",
    "\u2007": " ",
    "\u200b": "",
    "\u2019": "'",
    "\u2018": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": " - ",
    "\u2212": "-",
    "\u2026": "...",
    "\u2022": "-",
    "\u2192": "->",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u2248": "~",
    "\u00d7": "x",
    "\t": " ",
}

_SAFE_REPORT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,80}$")
_TABLE_SEPARATOR_CELL = re.compile(r"^:?-{3,}:?$")


def _pdf_safe(text: str) -> str:
    """Remplace les caractères non rendus par les polices PDF standard."""
    for source, target in _PDF_REPLACEMENTS.items():
        text = text.replace(source, target)
    output: list[str] = []
    for char in text:
        if char in "\n":
            output.append(char)
            continue
        try:
            char.encode("cp1252")
            output.append(char)
        except UnicodeEncodeError:
            output.append("?")
    return "".join(output)


def _inline(text: str) -> str:
    """Convertit un sous-ensemble Markdown inline en balisage ReportLab."""
    safe = xml_escape(_pdf_safe(text.strip()))
    # Code inline : mis de côté avant les autres substitutions pour que les
    # caractères *, _, [ ou ] qu'il contient ne soient pas interprétés.
    code_spans: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        code_spans.append(match.group(1))
        return f"\x00{len(code_spans) - 1}\x00"

    safe = re.sub(r"`([^`]+)`", _stash_code, safe)
    # Liens Markdown.
    safe = re.sub(
        r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
        r'<link href="\2" color="#1f5f8b"><u>\1</u></link>',
        safe,
    )
    # Gras puis italique.
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    safe = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", safe)

    def _restore_code(match: re.Match[str]) -> str:
        return (
            '<font name="Courier" size="8.4">'
            f"{code_spans[int(match.group(1))]}</font>"
        )

    return re.sub(r"\x00(\d+)\x00", _restore_code, safe)


def _build_styles() -> dict[str, ParagraphStyle]:
    body = ParagraphStyle(
        "Body",
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.8,
        textColor=TEXT,
        alignment=TA_LEFT,
        spaceAfter=6,
    )
    return {
        "H1": ParagraphStyle(
            "H1",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=19,
            leading=23,
            textColor=NAVY,
            spaceBefore=2,
            spaceAfter=8,
            keepWithNext=True,
        ),
        "H2": ParagraphStyle(
            "H2",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16.5,
            textColor=NAVY,
            spaceBefore=14,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "H3": ParagraphStyle(
            "H3",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=13.5,
            textColor=ACCENT,
            spaceBefore=8,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "H4": ParagraphStyle(
            "H4",
            parent=body,
            fontName="Helvetica-BoldOblique",
            fontSize=9.5,
            leading=13,
            textColor=TEXT,
            spaceBefore=5,
            spaceAfter=2,
            keepWithNext=True,
        ),
        "Body": body,
        "Bullet": ParagraphStyle(
            "Bullet",
            parent=body,
            leftIndent=14,
            bulletIndent=2,
            bulletFontName="Helvetica",
            bulletFontSize=8.5,
            bulletColor=ACCENT,
            spaceAfter=3,
        ),
        "Quote": ParagraphStyle(
            "Quote",
            parent=body,
            fontName="Helvetica-Oblique",
            fontSize=9,
            leading=12.5,
            textColor=MUTED,
            backColor=LIGHT,
            borderColor=GRID,
            borderWidth=0.4,
            borderPadding=6,
            leftIndent=2,
            rightIndent=2,
            spaceBefore=4,
            spaceAfter=8,
        ),
        "Code": ParagraphStyle(
            "Code",
            parent=body,
            fontName="Courier",
            fontSize=8,
            leading=10.5,
            textColor=TEXT,
            backColor=LIGHT,
            borderColor=GRID,
            borderWidth=0.4,
            borderPadding=5,
            spaceBefore=3,
            spaceAfter=7,
        ),
        "Cell": ParagraphStyle(
            "Cell",
            parent=body,
            fontSize=8.2,
            leading=10.6,
            spaceAfter=0,
        ),
        "CellHeader": ParagraphStyle(
            "CellHeader",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=8.2,
            leading=10.6,
            textColor=colors.white,
            spaceAfter=0,
        ),
    }


def _split_table_row(row: str) -> list[str]:
    stripped = row.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_table_separator(line: str) -> bool:
    if "|" not in line or "-" not in line:
        return False
    cells = _split_table_row(line)
    return bool(cells) and all(_TABLE_SEPARATOR_CELL.match(cell) for cell in cells)


def _starts_block(lines: list[str], index: int) -> bool:
    stripped = lines[index].strip()
    if not stripped:
        return True
    if stripped.startswith(("```", ">")) or re.match(r"^#{1,6}\s+", stripped):
        return True
    if re.match(r"^([-*+]|\d+[.)])\s+", stripped):
        return True
    if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", stripped):
        return True
    if "|" in stripped and index + 1 < len(lines) and _is_table_separator(lines[index + 1]):
        return True
    return False


def _build_table(rows: list[list[str]], styles: dict[str, ParagraphStyle], width: float) -> Table:
    column_count = max(len(row) for row in rows)
    padded = [row + [""] * (column_count - len(row)) for row in rows]

    data: list[list[Paragraph]] = []
    for row_index, row in enumerate(padded):
        style = styles["CellHeader"] if row_index == 0 else styles["Cell"]
        data.append([Paragraph(_inline(cell), style) for cell in row])

    column_width = width / column_count
    table = Table(
        data,
        colWidths=[column_width] * column_count,
        repeatRows=1,
        hAlign="LEFT",
    )
    commands: list[tuple[object, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for row_index in range(1, len(data)):
        if row_index % 2 == 0:
            commands.append(("BACKGROUND", (0, row_index), (-1, row_index), STRIPE))
    table.setStyle(TableStyle(commands))
    return table


def markdown_to_flowables(
    markdown_text: str,
    *,
    available_width: float,
    styles: dict[str, ParagraphStyle] | None = None,
) -> list[object]:
    """Convertit le sous-ensemble Markdown du rapport en flowables ReportLab.

    Sous-ensemble pris en charge : titres # à ####, paragraphes, gras, italique,
    code inline, liens, listes à puces et numérotées, citations, tableaux,
    blocs de code et lignes horizontales.
    """
    styles = styles or _build_styles()
    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    flowables: list[object] = []
    index = 0

    while index < len(lines):
        raw_line = lines[index].rstrip()
        stripped = raw_line.strip()

        if not stripped:
            index += 1
            continue

        # Bloc de code clôturé par ```
        if stripped.startswith("```"):
            index += 1
            code_lines: list[str] = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(_pdf_safe(lines[index].rstrip()))
                index += 1
            if index < len(lines):
                index += 1
            flowables.append(Preformatted("\n".join(code_lines), styles["Code"]))
            continue

        # Ligne horizontale
        if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", stripped):
            flowables.append(Spacer(1, 2))
            flowables.append(
                HRFlowable(
                    width="100%",
                    thickness=0.6,
                    color=GRID,
                    spaceBefore=2,
                    spaceAfter=6,
                )
            )
            index += 1
            continue

        # Titres
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            level = len(heading.group(1))
            style_name = {1: "H1", 2: "H2", 3: "H3"}.get(level, "H4")
            flowables.append(Paragraph(_inline(heading.group(2)), styles[style_name]))
            index += 1
            continue

        # Tableau Markdown
        if (
            "|" in stripped
            and index + 1 < len(lines)
            and _is_table_separator(lines[index + 1])
        ):
            rows = [_split_table_row(stripped)]
            index += 2
            while index < len(lines) and lines[index].strip() and "|" in lines[index]:
                rows.append(_split_table_row(lines[index].strip()))
                index += 1
            flowables.append(_build_table(rows, styles, available_width))
            flowables.append(Spacer(1, 6))
            continue

        # Citation
        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quote_lines.append(lines[index].strip()[1:].strip())
                index += 1
            flowables.append(Paragraph(_inline(" ".join(quote_lines)), styles["Quote"]))
            flowables.append(Spacer(1, 2))
            continue

        # Liste à puces ou numérotée
        list_match = re.match(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$", raw_line)
        if list_match:
            ordered = bool(re.match(r"\d", list_match.group(2)))
            item_number = 1
            while index < len(lines):
                current = lines[index].rstrip()
                current_match = re.match(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$", current)
                if not current_match:
                    break
                if bool(re.match(r"\d", current_match.group(2))) != ordered:
                    break
                content_parts = [current_match.group(3).strip()]
                index += 1
                while (
                    index < len(lines)
                    and lines[index].strip()
                    and not re.match(r"^(\s*)([-*+]|\d+[.)])\s+", lines[index])
                    and lines[index].startswith(("  ", "\t"))
                ):
                    content_parts.append(lines[index].strip())
                    index += 1
                bullet_text = f"{item_number}." if ordered else "•"
                if ordered:
                    item_number += 1
                flowables.append(
                    Paragraph(
                        _inline(" ".join(content_parts)),
                        styles["Bullet"],
                        bulletText=bullet_text,
                    )
                )
            flowables.append(Spacer(1, 3))
            continue

        # Paragraphe : accumulation jusqu'au prochain bloc ou ligne vide.
        paragraph_parts = [stripped]
        index += 1
        while index < len(lines) and not _starts_block(lines, index):
            paragraph_parts.append(lines[index].strip())
            index += 1
        flowables.append(Paragraph(_inline(" ".join(paragraph_parts)), styles["Body"]))

    return flowables


def _truncate(text: str, font_name: str, font_size: float, max_width: float) -> str:
    if stringWidth(text, font_name, font_size) <= max_width:
        return text
    ellipsis = "..."
    while text and stringWidth(text + ellipsis, font_name, font_size) > max_width:
        text = text[:-1]
    return (text.rstrip() + ellipsis) if text else ellipsis


def render_report_pdf(
    markdown_text: str,
    output_path: str | Path,
    *,
    title: str = "Portfolio Analysis Report",
    header_right: str | None = None,
    footer_left: str | None = None,
) -> Path:
    """Génère un PDF professionnel à partir du Markdown du rapport."""
    if not isinstance(markdown_text, str) or not markdown_text.strip():
        raise ValueError("Impossible de générer le PDF : Markdown vide.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    styles = _build_styles()
    page_width, page_height = A4
    content_width = page_width - 2 * _PAGE_MARGIN_X
    story = markdown_to_flowables(
        markdown_text, available_width=content_width, styles=styles
    )
    if not story:
        raise ValueError("Impossible de générer le PDF : aucun contenu exploitable.")

    safe_header_title = _pdf_safe(title)
    safe_header_right = _pdf_safe(header_right or "")
    safe_footer = _pdf_safe(footer_left or DEFAULT_FOOTER)

    def draw_header_footer(canvas, doc) -> None:  # noqa: ANN001
        canvas.saveState()
        header_y = page_height - 12.5 * mm
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 7.5)
        left_text = _truncate(safe_header_title, "Helvetica", 7.5, content_width * 0.55)
        canvas.drawString(_PAGE_MARGIN_X, header_y, left_text)
        if safe_header_right:
            right_text = _truncate(
                safe_header_right, "Helvetica", 7.5, content_width * 0.4
            )
            canvas.drawRightString(page_width - _PAGE_MARGIN_X, header_y, right_text)
        canvas.setStrokeColor(GRID)
        canvas.setLineWidth(0.5)
        canvas.line(
            _PAGE_MARGIN_X,
            page_height - 14.5 * mm,
            page_width - _PAGE_MARGIN_X,
            page_height - 14.5 * mm,
        )

        footer_line_y = 15 * mm
        canvas.line(
            _PAGE_MARGIN_X,
            footer_line_y,
            page_width - _PAGE_MARGIN_X,
            footer_line_y,
        )
        footer_y = 10.3 * mm
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 7)
        page_label = f"Page {doc.page}"
        page_width_used = stringWidth(page_label, "Helvetica", 7)
        footer_text = _truncate(
            safe_footer,
            "Helvetica",
            7,
            content_width - page_width_used - 12,
        )
        canvas.drawString(_PAGE_MARGIN_X, footer_y, footer_text)
        canvas.drawRightString(page_width - _PAGE_MARGIN_X, footer_y, page_label)
        canvas.restoreState()

    document = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=_PAGE_MARGIN_X,
        rightMargin=_PAGE_MARGIN_X,
        topMargin=_PAGE_MARGIN_TOP,
        bottomMargin=_PAGE_MARGIN_BOTTOM,
        title=safe_header_title,
        author="Multi-Agent Portfolio Analysis",
        subject="Rapport financier généré par un système multi-agents",
        creator="LangGraph / ReportLab",
    )
    document.build(story, onFirstPage=draw_header_footer, onLaterPages=draw_header_footer)
    return path


@dataclass
class ExportResult:
    """Résultat de l'écriture des fichiers Markdown et PDF."""

    markdown_path: Path | None = None
    pdf_path: Path | None = None
    export_status: Literal["complete", "partial", "failed"] = "failed"
    errors: list[str] = field(default_factory=list)


def save_report_files(
    markdown_text: str,
    report_id: str,
    output_dir: str | Path,
    *,
    title: str = "Portfolio Analysis Report",
    header_right: str | None = None,
    footer_left: str | None = None,
) -> ExportResult:
    """Écrit le Markdown puis tente le rendu PDF, sans masquer les erreurs."""
    errors: list[str] = []
    if not isinstance(markdown_text, str) or not markdown_text.strip():
        errors.append("Markdown vide : aucun fichier n'a été écrit.")
        return ExportResult(errors=errors)
    if not _SAFE_REPORT_ID.fullmatch(report_id):
        errors.append(
            "Identifiant de rapport invalide (lettres, chiffres, '_' et '-' uniquement)."
        )
        return ExportResult(errors=errors)

    target_dir = Path(output_dir)
    markdown_path = target_dir / f"{report_id}.md"
    pdf_path = target_dir / f"{report_id}.pdf"

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(markdown_text, encoding="utf-8")
    except OSError as exc:
        errors.append(f"Écriture du Markdown impossible : {exc}")
        return ExportResult(errors=errors)

    try:
        render_report_pdf(
            markdown_text,
            pdf_path,
            title=title,
            header_right=header_right,
            footer_left=footer_left,
        )
        if not pdf_path.exists() or pdf_path.stat().st_size == 0:
            raise OSError("Le fichier PDF généré est vide ou absent.")
    except Exception as exc:  # noqa: BLE001 - l'export Markdown reste disponible
        try:
            pdf_path.unlink(missing_ok=True)
        except OSError:
            pass
        errors.append(f"Génération PDF impossible : {type(exc).__name__}: {exc}")
        return ExportResult(
            markdown_path=markdown_path,
            pdf_path=None,
            export_status="partial",
            errors=errors,
        )

    return ExportResult(
        markdown_path=markdown_path,
        pdf_path=pdf_path,
        export_status="complete",
        errors=[],
    )
