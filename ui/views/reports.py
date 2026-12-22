"""Page « Reports » : bibliothèque des rapports, aperçu et téléchargements."""

from __future__ import annotations

import re

import streamlit as st

from config import Settings

from ..components import (
    HeaderAction,
    callout,
    card_heading,
    chip,
    chips_html,
    empty_state,
    esc,
    format_datetime,
    note,
    page_header,
    tone_pill,
)
from ..reports_lib import LibraryReport, collect_reports
from ..state import (
    FOCUS_REPORT_KEY,
    SELECTED_REPORT_KEY,
    display_path,
    request_run_analysis,
)

_PREVIEW_MAX_CHARS = 120
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_META = re.compile(
    r"^\*\*(?:Généré le|Generated on|Langue|Language|Base d'analyse|Analysis basis)"
)
_MD_DECORATION = re.compile(r"(\*\*|__|`|~~)")
_MD_LIST_MARKER = re.compile(r"^(?:[-*+]\s+|\d+[.)]\s+)")


def report_status(entry: LibraryReport) -> tuple[str, str]:
    """Statut réel et lisible d'une entrée de la bibliothèque.

    Seules les informations connues sont affichées : un rapport lu uniquement
    sur disque n'a pas de statut de validation, on indique alors simplement la
    disponibilité de son fichier.
    """
    if entry.validation_passed is False:
        return "Validation failed", "danger"
    if entry.validation_passed is True:
        if entry.export_status in ("partial", "failed", "skipped"):
            return "Validated · Export incomplete", "warn"
        return "Validated", "ok"
    has_markdown = entry.markdown_path is not None or bool(entry.markdown_inline)
    if has_markdown:
        return "File available", "ok"
    if entry.pdf_path is not None:
        return "PDF only", "warn"
    return "Unavailable", "danger"


def _content_preview(entry: LibraryReport) -> str:
    """Premier extrait textuel réel du rapport (Markdown), sans rien inventer."""
    text, _ = entry.markdown_text()
    if not text:
        return "No content preview available."
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(("#", "|", "```", "---", "***")):
            continue
        if _MD_META.match(line):
            continue
        if line.startswith(">"):
            line = line.lstrip("> ").strip()
        line = _MD_LIST_MARKER.sub("", line)
        line = _MD_LINK.sub(r"\1", line)
        line = _MD_DECORATION.sub("", line)
        line = " ".join(line.split())
        if not line:
            continue
        if len(line) > _PREVIEW_MAX_CHARS:
            cut = line[:_PREVIEW_MAX_CHARS].rstrip()
            if " " in cut:
                cut = cut.rsplit(" ", 1)[0]
            line = cut.rstrip(" ,;:.") + "…"
        return line
    return "No content preview available."


def _option_label(entry: LibraryReport, preview: str | None = None) -> str:
    date_text = (
        format_datetime(entry.generated_at)
        if entry.generated_at is not None
        else "Date unknown"
    )
    language = entry.language.upper() if entry.language else "—"
    portfolio = entry.portfolio_name or "Unknown portfolio"
    status_label, _ = report_status(entry)
    excerpt = preview if preview is not None else _content_preview(entry)
    return f"{date_text} · {language} · {status_label}\n{portfolio}\n{excerpt}"


def _on_report_select() -> None:
    selected = st.session_state.get("report_list")
    if selected:
        st.session_state[SELECTED_REPORT_KEY] = selected


def _detail_head(entry: LibraryReport) -> None:
    date_text = (
        format_datetime(entry.generated_at)
        if entry.generated_at is not None
        else "Date unknown"
    )
    language = entry.language.upper() if entry.language else "—"
    portfolio = entry.portfolio_name or "Unknown portfolio"
    status_label, status_tone = report_status(entry)
    chips: list[str] = [chip("Report", entry.report_id)]
    if entry.validation_passed is not None:
        chips.append(
            chip("Validation", "Passed" if entry.validation_passed else "Failed")
        )
    if entry.export_status:
        chips.append(chip("Export", str(entry.export_status).capitalize()))
    if entry.source_count is not None:
        chips.append(chip("Sources cited", str(entry.source_count)))
    st.html(
        '<div class="pa-report-head">'
        '<div class="pa-eyebrow">Report preview</div>'
        f'<div class="pa-report-title">{esc(entry.title)}</div>'
        f'<div class="pa-report-meta">{esc(date_text)} · {esc(language)} · '
        f"{esc(portfolio)}</div>"
        f'<div class="pa-report-status">{tone_pill(status_label, status_tone)}</div>'
        f"{chips_html(chips)}"
        "</div>"
    )


def _render_report_detail(entry: LibraryReport) -> None:
    _detail_head(entry)

    markdown_text, markdown_error = entry.markdown_text()
    markdown_bytes = (
        markdown_text.encode("utf-8") if markdown_text is not None else None
    )
    pdf_bytes, pdf_error, pdf_name = entry.pdf_bytes()

    if entry.validation_passed is False:
        callout(
            "danger",
            "Report validation failed",
            "This report did not pass validation and no file was exported for it.",
        )
    if entry.export_errors:
        callout(
            "warning",
            "Export incomplete",
            "Some export outputs are missing: " + "; ".join(entry.export_errors),
        )
    if markdown_error:
        callout(
            "warning",
            "Markdown file unreadable",
            f"The exported Markdown file could not be read: {markdown_error}",
        )
    if pdf_error:
        callout(
            "warning",
            "PDF file unreadable",
            f"The exported PDF file could not be read: {pdf_error}",
        )

    with st.container(horizontal=True, gap="small"):
        if pdf_bytes is not None:
            st.download_button(
                "Download PDF",
                data=pdf_bytes,
                file_name=pdf_name,
                mime="application/pdf",
                key=f"download-pdf-{entry.report_id}",
                type="primary",
                icon=":material/picture_as_pdf:",
                width="content",
            )
        else:
            st.button(
                "PDF unavailable",
                key=f"download-pdf-disabled-{entry.report_id}",
                disabled=True,
                width="content",
            )
        if markdown_bytes is not None:
            st.download_button(
                "Download Markdown",
                data=markdown_bytes,
                file_name=entry.markdown_file_name(),
                mime="text/markdown",
                key=f"download-md-{entry.report_id}",
                width="content",
            )
        else:
            st.button(
                "Markdown unavailable",
                key=f"download-md-disabled-{entry.report_id}",
                disabled=True,
                width="content",
            )

    if entry.cited_source_ids:
        note("Sources cited: " + ", ".join(f"[{sid}]" for sid in entry.cited_source_ids))
    elif entry.source_count == 0:
        note("No external sources are cited in this report.")

    with st.container(key="report_preview", border=True):
        if markdown_text:
            st.markdown(markdown_text)
        else:
            st.html(
                '<div class="pa-table-empty">Markdown preview is not available '
                "for this report.</div>"
            )


def render_reports(settings: Settings) -> None:
    reports = collect_reports(
        settings,
        workflow_result=st.session_state.get("workflow_result"),
        workflow_meta=st.session_state.get("workflow_result_meta"),
    )
    clicked = page_header(
        "Reports",
        "Reports",
        "Browse reports generated by the Document Writer Agent, preview the "
        "validated Markdown and download Markdown or PDF files.",
        meta=[
            ("Location", display_path(settings.report_output_path)),
            ("Available", str(len(reports))),
        ],
        actions=[HeaderAction("reports_run_analysis", "Run Analysis", primary=True)],
    )
    if clicked.get("reports_run_analysis"):
        request_run_analysis()

    if not reports:
        empty_state(
            "file-text",
            "No reports yet",
            "Run an analysis from the Analysis page. Validated reports appear here "
            "with a Markdown preview and Markdown / PDF downloads.",
        )
        return

    ids = [entry.report_id for entry in reports]
    by_id = {entry.report_id: entry for entry in reports}
    previews = {entry.report_id: _content_preview(entry) for entry in reports}
    focus = st.session_state.pop(FOCUS_REPORT_KEY, None)
    current = st.session_state.get("report_list")
    if focus in by_id:
        st.session_state["report_list"] = focus
        st.session_state[SELECTED_REPORT_KEY] = focus
    elif current not in by_id:
        persisted = st.session_state.get(SELECTED_REPORT_KEY)
        st.session_state["report_list"] = persisted if persisted in by_id else ids[0]

    col_library, col_detail = st.columns([1, 2.25], gap="large")
    with col_library:
        card_heading(
            "Report library",
            f"{len(reports)} report(s) · newest first",
        )
        selected_id = st.radio(
            "Select a report",
            ids,
            key="report_list",
            format_func=lambda report_id: _option_label(
                by_id[report_id], previews.get(report_id)
            ),
            label_visibility="collapsed",
            on_change=_on_report_select,
        )
    with col_detail:
        entry = by_id.get(selected_id) or reports[0]
        _render_report_detail(entry)
