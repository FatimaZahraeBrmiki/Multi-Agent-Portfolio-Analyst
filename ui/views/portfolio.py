"""Page « Portfolio » : import, aperçu, positions, secteurs et qualité."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from config import Settings
from models.schemas import PortfolioReport
from tools.portfolio_tools import DEFAULT_MAX_FILE_SIZE_MB

from ..components import (
    Cell,
    HeaderAction,
    bullet_list,
    callout,
    card_heading,
    confirm_dialog,
    esc,
    file_row,
    format_bytes,
    format_date,
    format_money,
    format_quantity,
    html_table,
    issues_table,
    money_cell,
    note,
    page_header,
    pill,
    section_header,
    stat_strip,
    symbol_cell,
    tag,
    weight_cell,
)
from ..state import (
    CONFIRM_REMOVE_UPLOAD_KEY,
    PORTFOLIO_STATE_KEY,
    SAMPLE_PORTFOLIO_LABEL,
    active_portfolio,
    navigate,
    request_run_analysis,
)

_SCHEMA_CAPTION = (
    "Expected schema: a JSON list of objects with symbol, sector, quantity, "
    "purchase_price, total_invested (declared acquisition cost) and purchase_date "
    "(YYYY-MM-DD)."
)


def _preview_rows_dataframe(rows: Any, *, limit: int = 8) -> pd.DataFrame | None:
    """Convertit un aperçu de lignes JSON en DataFrame, sans jamais lever."""
    if not isinstance(rows, list) or not rows:
        return None
    sample = rows[:limit]
    try:
        if all(isinstance(item, dict) for item in sample):
            return pd.DataFrame(sample)
        return pd.DataFrame({"value": [str(item) for item in sample]})
    except Exception:  # noqa: BLE001 - aperçu purement indicatif
        return None


# ---------------------------------------------------------------------------
# Callbacks de widgets (les clés widget disparaissent au changement de page)
# ---------------------------------------------------------------------------


def _on_source_change() -> None:
    mode = st.session_state.get("source_selector")
    store = st.session_state.get(PORTFOLIO_STATE_KEY)
    if isinstance(store, dict) and mode in ("sample", "upload"):
        store["mode"] = mode


def _switch_to_upload() -> None:
    """Bascule vers le mode d'import JSON (boutons Import Portfolio / Upload JSON)."""
    store = st.session_state.get(PORTFOLIO_STATE_KEY)
    if isinstance(store, dict):
        store["mode"] = "upload"
    st.session_state["source_selector"] = "upload"


def _ask_remove_upload() -> None:
    st.session_state[CONFIRM_REMOVE_UPLOAD_KEY] = True


def _clear_upload() -> None:
    """Callback de confirmation : vide le fichier importé et réinitialise l'uploader."""
    store = st.session_state.get(PORTFOLIO_STATE_KEY)
    if isinstance(store, dict):
        store["upload_bytes"] = None
        store["upload_name"] = None
        store["reset_uploader"] = True


def _position_status(report: PortfolioReport, row_number: int) -> Cell:
    """Statut réel d'une position valide : validée, ou validée avec avertissement."""
    has_warning = any(
        getattr(issue, "row_number", None) == row_number
        and str(getattr(issue, "severity", "")) == "warning"
        for issue in report.issues
    )
    if has_warning:
        return Cell(pill("Valid · Warning", "warn"))
    return Cell(pill("Valid", "ok"))


# ---------------------------------------------------------------------------
# Rendu
# ---------------------------------------------------------------------------


def _render_source_card(active: Any, source: str) -> None:
    with st.container(key="portfolio_source_card", border=True):
        card_heading(
            "Portfolio source",
            "Select the built-in sample or upload a JSON list of positions.",
        )
        st.radio(
            "Portfolio source",
            ["sample", "upload"],
            key="source_selector",
            format_func=lambda value: (
                "Sample Portfolio" if value == "sample" else "Upload JSON"
            ),
            horizontal=True,
            label_visibility="collapsed",
            on_change=_on_source_change,
        )
        with st.container(horizontal=True, gap="small"):
            st.button(
                "Upload JSON",
                key="portfolio_upload_json",
                on_click=_switch_to_upload,
                width="content",
            )
            st.button(
                "Add Asset",
                key="portfolio_add_asset",
                disabled=True,
                width="content",
                help=(
                    "Manual asset entry is not supported: import a JSON portfolio "
                    "using the expected schema so validation stays deterministic."
                ),
            )
        st.html(
            '<p class="pa-inline-note">Manual asset entry is not available — '
            "import a JSON portfolio using the expected schema instead.</p>"
        )

        if source == "sample":
            if active.load_error:
                callout("danger", "Sample file unavailable", active.load_error)
                return
            rows = active.rows if isinstance(active.rows, list) else []
            size = len(active.raw_bytes or b"")
            file_row(
                SAMPLE_PORTFOLIO_LABEL,
                f"Built-in example · {len(rows)} entries · {format_bytes(size)}",
                icon_name="file-text",
                badge_html=pill("Included", "ok"),
            )
            st.download_button(
                "Download sample JSON",
                data=active.raw_bytes or b"",
                file_name="sample_portfolio.json",
                mime="application/json",
                key="download_sample_portfolio",
            )
            st.caption(
                _SCHEMA_CAPTION
                + f" Maximum file size for uploads: {DEFAULT_MAX_FILE_SIZE_MB:g} MB."
            )
            return

        if active.has_input and active.upload_bytes is not None:
            rows = active.rows
            if isinstance(rows, list):
                entries_text = f"{len(rows)} entries"
            elif active.parse_error:
                entries_text = "JSON not parsed"
            else:
                entries_text = "Root is not a list"
            if active.parse_error or active.root_non_list:
                badge = pill("Invalid file", "warn")
                icon_name = "file-text"
            elif active.report is not None and active.report.status == "complete":
                badge = pill("Validated", "ok")
                icon_name = "file-check"
            else:
                badge = pill("Partial validation", "warn")
                icon_name = "file-check"
            file_row(
                active.display_name or "portfolio.json",
                f"Uploaded file · {format_bytes(len(active.upload_bytes))} · {entries_text}",
                icon_name=icon_name,
                badge_html=badge,
            )
            st.button(
                "Remove file",
                key="remove_upload_portfolio",
                on_click=_ask_remove_upload,
                width="content",
            )
            confirm_dialog(
                open_key=CONFIRM_REMOVE_UPLOAD_KEY,
                title="Remove uploaded portfolio?",
                message=(
                    f"“{active.display_name or 'portfolio.json'}” will be removed from "
                    "this session. The original file on your computer is not affected."
                ),
                confirm_label="Remove file",
                confirm_key="confirm_remove_upload",
                cancel_key="cancel_remove_upload",
                on_confirm=_clear_upload,
                icon_name="trash-2",
                tone="danger",
            )
            if active.parse_error:
                callout(
                    "warning",
                    "Invalid JSON file",
                    f"{active.parse_error}. The Read Portfolio Agent will report this "
                    "error if you run the analysis.",
                )
            elif active.root_non_list:
                callout(
                    "warning",
                    "Invalid JSON root",
                    "The root of the file must be a list of position objects — the "
                    "Read Portfolio Agent will report this error if you run the analysis.",
                )
            elif isinstance(rows, list):
                preview_df = _preview_rows_dataframe(rows)
                if preview_df is not None:
                    with st.expander(
                        f"Raw import preview ({len(rows)} entries)", expanded=False
                    ):
                        st.dataframe(preview_df, width="stretch", hide_index=True)
                        if len(rows) > 8:
                            st.caption(f"Showing the first 8 of {len(rows)} entries.")
            return

        uploaded = st.file_uploader(
            "Upload JSON",
            type=["json"],
            key="portfolio_uploader",
            help=(
                "JSON list of objects with symbol, sector, quantity, purchase_price, "
                f"total_invested and purchase_date (maximum {DEFAULT_MAX_FILE_SIZE_MB:g} MB)."
            ),
        )
        if uploaded is not None:
            content = uploaded.getvalue()
            name = uploaded.name
            store = st.session_state[PORTFOLIO_STATE_KEY]
            if store.get("upload_bytes") != content or store.get("upload_name") != name:
                store["upload_bytes"] = content
                store["upload_name"] = name
                st.rerun()
        st.caption(
            _SCHEMA_CAPTION
            + f" Maximum file size: {DEFAULT_MAX_FILE_SIZE_MB:g} MB."
        )


def _render_failed_preview(report: PortfolioReport) -> None:
    section_header(
        "Validation preview",
        "Deterministic validation of the active file — no LLM is called on this page.",
    )
    first_issue = report.issues[0].message if report.issues else ""
    callout(
        "danger",
        "No valid position could be analysed",
        first_issue or "Validation reported no usable row in this file.",
    )
    if report.issues:
        st.html('<div class="pa-subhead">Validation issues</div>')
        issues_table(report.issues)
    if report.assumptions:
        with st.expander("Calculation assumptions"):
            bullet_list(report.assumptions)


def _render_preview(active: Any, report: PortfolioReport) -> None:
    section_header(
        "Validation preview",
        "Deterministic preview computed from declared acquisition cost. No LLM is "
        "called on this page.",
        aside=f"Source · {active.display_name or '—'}",
    )
    stat_strip(
        [
            ("Valid rows", f"{report.valid_rows} / {report.total_rows}"),
            ("Invalid rows", str(report.invalid_rows)),
            ("Assets", str(report.position_count)),
            ("Sectors", str(report.sector_count)),
            ("Total invested", format_money(report.total_invested)),
            ("Warnings", str(report.warning_count)),
            ("Errors", str(report.error_count)),
        ]
    )

    if report.invalid_rows:
        callout(
            "warning",
            "Some rows were excluded",
            f"{report.invalid_rows} invalid row(s) were excluded from the totals and "
            "allocation figures below. Review the validation issues at the bottom of "
            "this page.",
        )
    elif report.warning_count:
        callout(
            "warning",
            "Validation warnings",
            f"{report.warning_count} warning(s) were reported during validation. "
            "Figures use declared values as provided.",
        )

    col_sector, col_weights = st.columns([1.05, 0.95], gap="medium")
    with col_sector:
        with st.container(key="portfolio_sectors_card", border=True):
            card_heading(
                "Sector breakdown",
                "Share of declared acquisition cost by sector, largest first.",
            )
            html_table(
                ["Sector", "Lots", "Cost basis", "Weight"],
                [
                    [
                        item.sector,
                        str(item.lots),
                        money_cell(item.amount, strong=True),
                        weight_cell(item.weight),
                    ]
                    for item in report.sector_allocation
                ],
                numeric_columns=[1, 2, 3],
                compact=True,
                empty_message="No sector allocation available.",
            )
    with col_weights:
        with st.container(key="portfolio_weights_card", border=True):
            card_heading(
                "Position weights",
                "Distinct symbols aggregated across rows, largest first.",
            )
            html_table(
                ["Symbol", "Lots", "Cost basis", "Weight"],
                [
                    [
                        symbol_cell(item.symbol),
                        str(item.lots),
                        money_cell(item.amount, strong=True),
                        weight_cell(item.weight),
                    ]
                    for item in report.position_weights
                ],
                numeric_columns=[1, 2, 3],
                compact=True,
                empty_message="No position weight available.",
            )

    section_header(
        "Positions",
        "Every valid position in file order. Quantity, purchase price, purchase date "
        "and declared total invested are shown as provided; status reflects validation.",
    )
    html_table(
        [
            "Symbol",
            "Sector",
            "Quantity",
            "Purchase Price",
            "Total Invested",
            "Purchase Date",
            "Status",
        ],
        [
            [
                symbol_cell(item.symbol),
                Cell(tag(item.sector, "info")),
                Cell(format_quantity(item.quantity), css_class="num"),
                money_cell(item.purchase_price),
                money_cell(item.total_invested, strong=True),
                format_date(item.purchase_date),
                _position_status(report, item.row_number),
            ]
            for item in report.positions
        ],
        numeric_columns=[2, 3, 4],
        empty_message="No valid position.",
    )

    section_header(
        "Validation",
        "Deterministic validation findings raised by the Read Portfolio Agent and the "
        "assumptions behind the figures. No LLM is called on this page.",
    )
    if report.issues:
        issues_table(report.issues)
    else:
        callout(
            "success",
            "No validation issues",
            f"All {report.valid_rows} row(s) passed validation and no anomaly was "
            "reported. Totals use declared values as provided.",
        )
    if report.assumptions:
        with st.expander("Calculation assumptions", expanded=not report.issues):
            bullet_list(report.assumptions)
    note(
        "Amounts are expressed in declared acquisition cost (currency not specified). "
        "Current market value, gains and returns are not available in the schema and "
        "are never estimated."
    )


def render_portfolio(settings: Settings) -> None:
    del settings
    # Réinitialise l'uploader avant sa création si une suppression confirmée l'exige.
    raw_store = st.session_state.get(PORTFOLIO_STATE_KEY)
    if isinstance(raw_store, dict) and raw_store.pop("reset_uploader", False):
        st.session_state.pop("portfolio_uploader", None)
    active = active_portfolio()
    report = active.report

    clicked = page_header(
        "Portfolio",
        "Portfolio",
        "Choose the built-in sample or import your own JSON file. Validation, "
        "allocation and concentration metrics are computed deterministically from "
        "declared acquisition cost — no market value or return is estimated.",
        meta=[
            ("Active source", active.display_name or "No file selected"),
            ("Mode", "Built-in sample" if active.mode == "sample" else "Uploaded JSON"),
        ],
        actions=[
            HeaderAction("portfolio_import", "Import Portfolio", primary=True),
            HeaderAction(
                "portfolio_run_analysis",
                "Run Analysis",
                disabled=not active.has_input,
            ),
        ],
    )
    if clicked.get("portfolio_import"):
        _switch_to_upload()
        st.rerun()
    if clicked.get("portfolio_run_analysis") and active.has_input:
        request_run_analysis()

    # Le widget radio est réamorcé depuis le mode persistant à chaque montage.
    st.session_state.setdefault("source_selector", active.mode)
    if st.session_state.get("source_selector") not in ("sample", "upload"):
        st.session_state["source_selector"] = active.mode
    source = st.session_state["source_selector"]

    _render_source_card(active, source)

    # Après une importation, le callback/rerun a déjà rafraîchi l'état ;
    # on relit le portefeuille actif pour rester strictement cohérent.
    active = active_portfolio()
    report = active.report

    if not active.has_input or active.load_error or report is None:
        return
    if report.status == "failed":
        _render_failed_preview(report)
        return
    _render_preview(active, report)
