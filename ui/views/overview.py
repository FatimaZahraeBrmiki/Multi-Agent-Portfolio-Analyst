"""Page « Overview » : KPI, graphiques d'allocation et faits clés."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from config import Settings
from models.schemas import AnalysisReport, PortfolioReport, SearchReport

from ..components import (
    Cell,
    HeaderAction,
    KpiCard,
    callout,
    card_heading,
    chip,
    chips_html,
    empty_state,
    esc,
    format_date,
    format_datetime,
    format_money,
    format_pct,
    html_table,
    info_list,
    kpi_grid,
    money_cell,
    note,
    page_header,
    section_header,
    symbol_cell,
    tag,
    tone_pill,
    weight_cell,
)
from ..derive import clean_summary_paths, workflow_status_display
from ..state import FOCUS_REPORT_KEY, active_portfolio, navigate, request_run_analysis
from ..theme import (
    BORDER,
    FONT_STACK,
    PLOTLY_COLORWAY,
    PLOTLY_CONFIG,
    TEXT,
    TREEMAP_COLORWAY,
    style_figure,
)

PAGE_SUBTITLE = (
    "Deterministic view of the active portfolio's declared acquisition cost, "
    "allocation and concentration. Market values and returns are not available "
    "in the schema and are never estimated."
)


def _sector_figure(report: PortfolioReport) -> Any:
    data = pd.DataFrame(
        [
            {
                "sector": item.sector,
                "weight": round(item.weight * 100, 2),
                "weight_text": f"{item.weight * 100:.1f} %",
                "amount_text": format_money(item.amount),
            }
            for item in report.sector_allocation
        ]
    ).sort_values("weight", ascending=True)
    # Plotly empile les catégories de bas en haut : la plus grande part est en
    # tête de liste (donc en haut du graphique) et reçoit la couleur principale.
    colors = [
        PLOTLY_COLORWAY[(len(data) - 1 - index) % len(PLOTLY_COLORWAY)]
        for index in range(len(data))
    ]
    fig = px.bar(
        data,
        x="weight",
        y="sector",
        orientation="h",
        text="weight_text",
        custom_data=["amount_text"],
    )
    fig.update_traces(
        marker_color=colors,
        marker_line_width=0,
        marker_cornerradius=4,
        textposition="outside",
        textfont={"family": FONT_STACK, "size": 11.5, "color": TEXT},
        cliponaxis=False,
        hovertemplate=(
            "%{y}<br>Weight %{x:.1f} %<br>Cost basis %{customdata[0]}<extra></extra>"
        ),
    )
    max_weight = float(data["weight"].max()) if len(data) else 0.0
    height = max(276, 38 * len(data) + 76)
    style_figure(
        fig,
        height=height,
        showlegend=False,
        margin={"l": 6, "r": 52, "t": 10, "b": 6},
    )
    fig.update_layout(
        bargap=0.36,
        xaxis={
            "title": None,
            "range": [0, max(100.0, max_weight * 1.22)],
            "gridcolor": BORDER,
            "zeroline": False,
            "ticksuffix": " %",
            "tickfont": {"size": 11},
        },
        yaxis={
            "title": None,
            "tickfont": {"size": 11.5, "color": TEXT},
        },
    )
    return fig


def _asset_figure(report: PortfolioReport) -> Any:
    data = pd.DataFrame(
        [
            {
                "symbol": item.symbol,
                "amount": item.amount,
                "weight_text": format_pct(item.weight),
                "amount_text": format_money(item.amount),
            }
            for item in report.position_weights
        ]
    )
    fig = px.pie(
        data,
        names="symbol",
        values="amount",
        hole=0.64,
        color_discrete_sequence=list(PLOTLY_COLORWAY),
        custom_data=["weight_text", "amount_text"],
    )
    fig.update_traces(
        sort=False,
        textinfo="none",
        marker={"line": {"color": "#FFFFFF", "width": 2}},
        hovertemplate=(
            "%{label}<br>Weight %{customdata[0]}<br>"
            "Cost basis %{customdata[1]}<extra></extra>"
        ),
    )
    style_figure(fig, height=232, showlegend=False, margin={"l": 8, "r": 8, "t": 8, "b": 8})
    fig.update_layout(
        annotations=[
            {
                "text": f"<b>{report.position_count}</b> assets",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"family": FONT_STACK, "size": 15, "color": TEXT},
            }
        ]
    )
    return fig


def _treemap_figure(report: PortfolioReport) -> Any:
    data = pd.DataFrame(
        [
            {
                "sector": position.sector,
                "symbol": position.symbol,
                "amount": position.total_invested,
            }
            for position in report.positions
        ]
    )
    fig = px.treemap(
        data,
        path=["sector", "symbol"],
        values="amount",
        color="sector",
        color_discrete_sequence=list(TREEMAP_COLORWAY),
    )
    fig.update_traces(
        textinfo="label+percent root",
        textposition="middle center",
        textfont={"family": FONT_STACK, "size": 12.5, "color": "#FFFFFF"},
        marker={
            "line": {"color": "#FFFFFF", "width": 2},
            "pad": {"t": 26, "l": 4, "b": 4, "r": 4},
        },
        hovertemplate="%{label}<br>Cost basis %{value:,.2f}<extra></extra>",
    )
    style_figure(fig, height=372, margin={"l": 0, "r": 0, "t": 0, "b": 0})
    fig.update_layout(treemapcolorway=list(TREEMAP_COLORWAY))
    return fig


def _asset_legend(report: PortfolioReport) -> str:
    items: list[str] = []
    for index, item in enumerate(report.position_weights):
        color = PLOTLY_COLORWAY[index % len(PLOTLY_COLORWAY)]
        items.append(
            '<div class="pa-legend-item">'
            f'<span class="pa-legend-dot" style="background:{color}"></span>'
            f'<span class="pa-legend-name">{esc(item.symbol)}</span>'
            f'<span class="pa-legend-value">{format_pct(item.weight)}</span>'
            "</div>"
        )
    return '<div class="pa-legend-grid">' + "".join(items) + "</div>"


def _render_recent_analysis() -> None:
    """Dernière exécution réelle de la session (aucun résultat inventé)."""
    section_header(
        "Recent Analysis",
        "Latest workflow execution recorded in this session, with its real status, "
        "key figures and report reference.",
    )
    state = st.session_state.get("workflow_result")
    meta = st.session_state.get("workflow_result_meta")
    if not isinstance(state, dict):
        empty_state(
            "history",
            "No recent analysis",
            "Run an analysis from the Analysis page. Once a run completes, its real "
            "status, summary, key figures and validated report link appear here.",
        )
        return

    meta = meta if isinstance(meta, dict) else {}
    status = str(state.get("status", "pending"))
    status_label, status_tone = workflow_status_display(status)
    report = state.get("report")
    report_ready = bool(
        report is not None and getattr(report, "validation_passed", False)
    )
    portfolio: PortfolioReport | None = state.get("portfolio")
    analysis: AnalysisReport | None = state.get("analysis")
    search: SearchReport | None = state.get("search")
    trace = list(state.get("trace") or [])
    last_at = getattr(trace[-1], "at", None) if trace else None
    search_enabled = bool(
        meta.get("search_enabled", state.get("search_enabled", True))
    )
    max_steps = state.get("max_steps", meta.get("max_steps", "—"))
    summary = clean_summary_paths(
        str(state.get("final_summary") or "No final summary was produced.")
    )

    chips = [
        chip("Source", str(meta.get("source", "—"))),
        chip(
            "Language",
            str(meta.get("language", state.get("language", "—"))).upper(),
        ),
        chip("Mode", "Web search" if search_enabled else "Portfolio only"),
        chip("Steps", f"{state.get('step_count', 0)} / {max_steps}"),
    ]
    if report is not None:
        chips.append(
            chip("Report", "Validated" if report_ready else "Rejected")
        )
        chips.append(
            chip("Export", str(getattr(report, "export_status", "—")).capitalize())
        )
    if last_at is not None:
        chips.append(chip("Last event", format_datetime(last_at)))

    rows: list[tuple[str, str]] = []
    if portfolio is not None:
        rows.append(
            ("Portfolio rows", f"{portfolio.valid_rows} / {portfolio.total_rows} valid")
        )
        rows.append(("Acquisition cost", format_money(portfolio.total_invested)))
    if analysis is not None:
        rows.append(("Findings", str(len(analysis.findings))))
    if search is not None:
        rows.append(
            (
                "Web research",
                f"{len(search.sources)} source(s) · {len(search.claims)} cited claim(s)",
            )
        )
    elif not search_enabled:
        rows.append(("Web research", "Disabled for this run"))

    with st.container(key="overview_recent", border=True):
        st.html(
            '<div class="pa-recent-head">'
            "<div>"
            '<div class="pa-card-title">Last execution outcome</div>'
            f'<p class="pa-recent-summary">{esc(summary)}</p>'
            "</div>"
            f"{tone_pill(status_label, status_tone)}"
            "</div>"
            f"{chips_html(chips)}"
        )
        if rows:
            info_list(rows)
        with st.container(horizontal=True, gap="small"):
            if st.button(
                "View results",
                key="overview_view_results",
                width="content",
            ):
                navigate("Analysis")
            if st.button(
                "View report",
                key="overview_view_report",
                disabled=not report_ready,
                help=(
                    None
                    if report_ready
                    else "No validated report is available for this run."
                ),
                width="content",
            ):
                st.session_state[FOCUS_REPORT_KEY] = report.report_id  # type: ignore[union-attr]
                navigate("Reports")


def _render_unavailable(active: Any) -> None:
    """Aucun portefeuille exploitable : aucun KPI ni graphique inventé."""
    clicked = page_header(
        "Overview",
        "Portfolio Overview",
        PAGE_SUBTITLE,
        actions=[HeaderAction("overview_open_portfolio", "Open Portfolio", primary=True)],
    )
    if clicked.get("overview_open_portfolio"):
        navigate("Portfolio")
    if active.load_error:
        callout("danger", "Portfolio input unavailable", active.load_error)
        return
    if active.parse_error:
        callout(
            "warning",
            "The active file is not valid JSON",
            f"{active.parse_error}. The Read Portfolio Agent will report this error if "
            "you run the analysis. No allocation metrics can be displayed.",
        )
        return
    if active.report is not None and active.report.status == "failed":
        first_issue = active.report.issues[0].message if active.report.issues else ""
        callout(
            "danger",
            "No valid positions to analyse",
            "Validation found no usable rows in the active portfolio."
            + (f" First issue: {first_issue}" if first_issue else "")
            + " Review the validation details on the Portfolio page.",
        )
        return
    empty_state(
        "briefcase",
        "No portfolio loaded",
        "Select the built-in sample or upload a JSON portfolio on the Portfolio page "
        "to see its allocation, composition and key figures.",
    )


def render_overview(settings: Settings) -> None:
    del settings
    active = active_portfolio()
    report = active.report

    if not active.has_input or report is None or report.status == "failed":
        _render_unavailable(active)
        return

    clicked = page_header(
        "Overview",
        "Portfolio Overview",
        PAGE_SUBTITLE,
        meta=[
            ("Source", active.display_name or "—"),
            ("As of", format_date(report.as_of.date())),
            ("Rows", f"{report.valid_rows} / {report.total_rows}"),
        ],
        actions=[HeaderAction("overview_run_analysis", "Run Analysis", primary=True)],
    )
    if clicked.get("overview_run_analysis"):
        request_run_analysis()

    if report.invalid_rows:
        callout(
            "warning",
            "Some rows were excluded",
            f"{report.valid_rows} of {report.total_rows} row(s) are valid; "
            f"{report.invalid_rows} invalid row(s) are excluded from every figure. "
            "Review the validation details on the Portfolio page.",
        )
    elif report.warning_count:
        callout(
            "warning",
            "Validation warnings",
            f"{report.warning_count} warning(s) were reported while validating the "
            "portfolio. Figures use declared values; review the details on the "
            "Portfolio page.",
        )

    top_sector = report.sector_allocation[0] if report.sector_allocation else None
    top_position = report.position_weights[0] if report.position_weights else None

    kpi_grid(
        [
            KpiCard(
                label="Total Invested",
                value=format_money(report.total_invested),
                helper="Declared acquisition cost",
                foot="Currency not specified in the schema",
                icon_name="wallet",
            ),
            KpiCard(
                label="Number of Assets",
                value=str(report.position_count),
                helper="Distinct symbols, aggregated across rows",
                foot=f"From {report.valid_rows} valid row(s)",
                icon_name="briefcase",
            ),
            KpiCard(
                label="Number of Sectors",
                value=str(report.sector_count),
                helper="Distinct declared sectors",
                foot=f"Sector HHI {report.sector_hhi:.3f}",
                icon_name="layers",
            ),
            KpiCard(
                label="Portfolio Allocation",
                value=format_pct(top_sector.weight) if top_sector else "—",
                helper=(
                    f"Largest sector · {top_sector.sector}"
                    if top_sector
                    else "No sector allocation"
                ),
                foot="Share of declared acquisition cost",
                icon_name="chart-pie",
                bar=top_sector.weight if top_sector else None,
            ),
        ]
    )

    section_header(
        "Allocation & composition",
        "Visual breakdown of the active portfolio by sector and symbol, based on "
        "declared acquisition cost.",
        aside=f"Total invested {format_money(report.total_invested)}",
    )

    col_sector, col_assets = st.columns([1.08, 0.92], gap="medium")
    with col_sector:
        with st.container(key="chart_sector", border=True):
            card_heading(
                "Allocation by Sector",
                f"Share of cost basis · {report.sector_count} sector(s)",
            )
            st.plotly_chart(
                _sector_figure(report),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="plot_sector",
            )
    with col_assets:
        with st.container(key="chart_assets", border=True):
            card_heading(
                "Asset Distribution",
                f"Distinct symbols · {report.position_count} asset(s)",
            )
            st.plotly_chart(
                _asset_figure(report),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="plot_assets",
            )
            st.html(_asset_legend(report))

    with st.container(key="chart_treemap", border=True):
        card_heading(
            "Portfolio Composition",
            "Sector → symbol breakdown of declared acquisition cost.",
        )
        st.plotly_chart(
            _treemap_figure(report),
            width="stretch",
            config=PLOTLY_CONFIG,
            key="plot_treemap",
        )

    note(
        "All figures use declared acquisition cost in an unspecified currency. "
        "Current market value, gains and returns are not available in the provided "
        "schema and are not estimated."
    )

    section_header(
        "Portfolio Concentration",
        "Largest exposures and deterministic concentration indicators computed from "
        "the validated rows.",
    )
    col_positions, col_facts = st.columns([1.3, 1.0], gap="medium")
    with col_positions:
        with st.container(key="overview_top_positions", border=True):
            card_heading(
                "Top positions",
                "Largest symbols by share of declared acquisition cost.",
            )
            html_table(
                ["Symbol", "Sector(s)", "Cost basis", "Weight"],
                [
                    [
                        symbol_cell(item.symbol),
                        Cell(
                            " ".join(tag(sector, "info") for sector in item.sectors)
                            if item.sectors
                            else "—"
                        ),
                        money_cell(item.amount, strong=True),
                        weight_cell(item.weight),
                    ]
                    for item in report.position_weights[:5]
                ],
                numeric_columns=[2, 3],
                compact=True,
                empty_message="No valid position to display.",
            )
    with col_facts:
        with st.container(key="overview_facts", border=True):
            card_heading(
                "Concentration indicators",
                "Deterministic metrics computed from the validated rows.",
            )
            rows: list[tuple[str, str]] = []
            if top_sector is not None:
                rows.append(
                    ("Top sector", f"{top_sector.sector} · {format_pct(top_sector.weight)}")
                )
            if top_position is not None:
                rows.append(
                    (
                        "Top position",
                        f"{top_position.symbol} · {format_pct(top_position.weight)}",
                    )
                )
            rows.extend(
                [
                    ("Top 3 positions", format_pct(report.top3_weight)),
                    ("Sector HHI", f"{report.sector_hhi:.3f}"),
                    ("Position HHI", f"{report.position_hhi:.3f}"),
                    ("Average holding age", f"{report.cost_weighted_average_age_days:.1f} days"),
                ]
            )
            if report.oldest_purchase_date and report.newest_purchase_date:
                rows.append(
                    (
                        "Purchase dates",
                        f"{format_date(report.oldest_purchase_date)} → "
                        f"{format_date(report.newest_purchase_date)}",
                    )
                )
            info_list(rows)

    _render_recent_analysis()
