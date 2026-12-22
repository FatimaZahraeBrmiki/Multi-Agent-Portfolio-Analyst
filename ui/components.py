"""Composants d'interface réutilisables : en-têtes, KPI, tableaux, callouts.

Les composants produisent du HTML contrôlé (classes ``pa-*`` du thème) ou des
widgets Streamlit natifs (boutons, téléchargements, graphiques).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from html import escape
from typing import Any, Callable, Literal, Sequence

import streamlit as st

from .icons import lucide_icon

Tone = Literal["neutral", "info", "success", "warning", "danger"]
PillTone = Literal["ok", "warn", "danger", "info", "neutral"]

_MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)

_CALLOUT_ICONS: dict[str, str] = {
    "info": "info",
    "success": "circle-check",
    "warning": "triangle-alert",
    "danger": "circle-x",
    "neutral": "shield-check",
}


# ---------------------------------------------------------------------------
# Formatage
# ---------------------------------------------------------------------------


def esc(value: Any) -> str:
    """Échappe toute valeur dynamique avant insertion dans du HTML."""
    return escape(str(value), quote=True)


def format_money(amount: float) -> str:
    """Montant avec séparateur de milliers (espace), sans devise implicite."""
    return f"{amount:,.2f}".replace(",", " ")


def format_quantity(value: float) -> str:
    """Quantité lisible : entier si exact, sinon deux décimales."""
    if float(value).is_integer():
        return f"{int(value):,}".replace(",", " ")
    return f"{value:,.2f}".replace(",", " ")


def format_pct(weight: float, digits: int = 1) -> str:
    return f"{weight * 100:.{digits}f} %"


def format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.2f} MB"


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def format_datetime(value: datetime | None) -> str:
    """Ex. ``18 Dec 2026 · 14:02 UTC`` (mois en anglais, indépendant de la locale)."""
    if value is None:
        return "—"
    utc = _as_utc(value)
    return (
        f"{utc.day:02d} {_MONTHS[utc.month - 1]} {utc.year} · "
        f"{utc.hour:02d}:{utc.minute:02d} UTC"
    )


def format_date(value: date | datetime | None) -> str:
    if value is None:
        return "—"
    return f"{value.day:02d} {_MONTHS[value.month - 1]} {value.year}"


# ---------------------------------------------------------------------------
# Briques HTML
# ---------------------------------------------------------------------------


def icon(name: str, *, size: int = 16, class_name: str = "") -> str:
    return lucide_icon(name, size=size, class_name=class_name)


def pill(label: str, tone: PillTone = "neutral") -> str:
    return (
        f'<span class="pa-pill {tone}">'
        f'<span class="pa-pill-dot" aria-hidden="true"></span>{esc(label)}</span>'
    )


def tag(label: str, tone: Literal["neutral", "info", "ok"] = "neutral") -> str:
    """Badge arrondi compact (secteur, thématique) sans puce."""
    return f'<span class="pa-tag {tone}">{esc(label)}</span>'


def chip(label: str, value: str | None = None, *, icon_name: str | None = None) -> str:
    prefix = f"{icon(icon_name, size=12)} " if icon_name else ""
    content = f"{prefix}{esc(label)}"
    if value is not None:
        content += f" <strong>{esc(value)}</strong>"
    return f'<span class="pa-chip">{content}</span>'


def chips_html(items: Sequence[str]) -> str:
    if not items:
        return ""
    return '<div class="pa-chip-row">' + "".join(items) + "</div>"


def chip_row(items: Sequence[str]) -> None:
    """Affiche une rangée de chips HTML (déjà construites avec ``chip``)."""
    html = chips_html(items)
    if html:
        st.html(html)


def subhead(text: str) -> None:
    st.html(f'<div class="pa-subhead">{esc(text)}</div>')


def bullet_list(items: Sequence[str]) -> None:
    if not items:
        return
    rendered = "".join(f"<li>{esc(item)}</li>" for item in items)
    st.html(f'<ul class="pa-bullet-list">{rendered}</ul>')


def inline_note(html: str) -> None:
    """Note inline déjà construite avec des balises contrôlées (données échappées)."""
    st.html(f'<p class="pa-inline-note">{html}</p>')


def safe_href(url: str | None) -> str | None:
    """Retourne l'URL si son schéma est http(s), sinon ``None``."""
    if not url:
        return None
    candidate = str(url).strip()
    if candidate.lower().startswith(("http://", "https://")):
        return esc(candidate)
    return None


_TONE_TO_PILL: dict[str, str] = {
    "ok": "ok",
    "warn": "warn",
    "danger": "danger",
    "run": "info",
    "muted": "neutral",
    "idle": "neutral",
}


def tone_pill(label: str, tone: str) -> str:
    """Pill cohérente avec les tons des états dérivés (ok/warn/danger/run/...)."""
    return pill(label, _TONE_TO_PILL.get(tone, "neutral"))  # type: ignore[arg-type]


def flow_diagram_html(supervisor: Any, workers: Sequence[Any], *, footer_note: str) -> str:
    """Diagramme HTML du graphe : Supervisor, routage conditionnel, 4 travailleurs."""
    workers_html = "".join(
        '<div class="pa-flow-node pa-flow-worker is-{tone}">'
        '<div class="pa-flow-node-head">'
        '<span class="pa-flow-icon">{icon}</span>'
        '<div class="pa-flow-main"><div class="pa-flow-name">{name}</div>'
        '<div class="pa-flow-role">{role}</div></div></div>'
        '<span class="pa-flow-state"><span class="dot"></span>{status}</span>'
        "</div>".format(
            tone=esc(worker.tone),
            icon=icon(worker.icon, size=14),
            name=esc(worker.label),
            role=esc(worker.role),
            status=esc(worker.status_label),
        )
        for worker in workers
    )
    supervisor_html = (
        '<div class="pa-flow-node pa-flow-supervisor is-{tone}">'
        '<span class="pa-flow-icon">{icon}</span>'
        '<div class="pa-flow-main"><div class="pa-flow-name">{name}</div>'
        '<div class="pa-flow-role">{role}</div></div>'
        '<span class="pa-flow-state"><span class="dot"></span>{status}</span>'
        "</div>"
    ).format(
        tone=esc(supervisor.tone),
        icon=icon(supervisor.icon, size=15),
        name=esc(supervisor.label),
        role=esc(supervisor.role),
        status=esc(supervisor.status_label),
    )
    return (
        '<div class="pa-flow">'
        f'<div class="pa-flow-top">{supervisor_html}</div>'
        '<div class="pa-flow-connector"><span>conditional routing</span></div>'
        f'<div class="pa-flow-workers">{workers_html}</div>'
        '<div class="pa-flow-return">'
        f'{chip("Route", "worker → Supervisor")}'
        f'{chip("Exit", "finalize → END")}'
        f'<span class="pa-flow-note">{esc(footer_note)}</span>'
        "</div></div>"
    )


def flow_diagram(supervisor: Any, workers: Sequence[Any], *, footer_note: str) -> None:
    st.html(flow_diagram_html(supervisor, workers, footer_note=footer_note))


def agent_timeline_html(agents: Sequence[Any]) -> str:
    """Timeline HTML des quatre agents : rôle, statut, résultat et métadonnées."""
    blocks: list[str] = []
    for agent in agents:
        detail_html = (
            f'<div class="pa-agent-detail">{esc(agent.detail)}</div>' if agent.detail else ""
        )
        chips = [chip(label, value) for label, value in agent.chips]
        chips_html_part = (
            f'<div class="pa-chip-row">{chips[0]}{"".join(chips[1:])}</div>' if chips else ""
        )
        blocks.append(
            '<div class="pa-agent is-{tone}">'
            '<div class="pa-agent-marker">{icon}</div>'
            '<div class="pa-agent-body">'
            '<div class="pa-agent-head">'
            '<div><div class="pa-agent-name">{name}</div>'
            '<div class="pa-agent-role">{role}</div></div>'
            "{pill}</div>"
            '<div class="pa-agent-result">{result}</div>'
            "{detail}{chips}"
            "</div></div>".format(
                tone=esc(agent.tone),
                icon=icon(agent.icon, size=15),
                name=esc(agent.name),
                role=esc(agent.role),
                pill=tone_pill(agent.status_label, agent.tone),
                result=esc(agent.result),
                detail=detail_html,
                chips=chips_html_part,
            )
        )
    return '<div class="pa-timeline">' + "".join(blocks) + "</div>"


def agent_timeline(agents: Sequence[Any]) -> None:
    st.html(agent_timeline_html(agents))


def integration_head(
    name: str,
    role: str,
    *,
    icon_name: str,
    status_label: str,
    tone: str,
) -> None:
    """En-tête de carte d'intégration (icône, nom, rôle, pastille de statut)."""
    st.html(
        '<div class="pa-integration-head">'
        '<div class="pa-integration-copy">'
        f'<span class="pa-integration-icon">{icon(icon_name, size=17)}</span>'
        f'<div><div class="pa-integration-name">{esc(name)}</div>'
        f'<div class="pa-integration-role">{esc(role)}</div></div></div>'
        f"{tone_pill(status_label, tone)}"
        "</div>"
    )


def callout(
    tone: Tone,
    title: str,
    text: str,
    *,
    icon_name: str | None = None,
) -> None:
    """Message discret et structuré (succès, avertissement, erreur, info)."""
    resolved_icon = icon_name or _CALLOUT_ICONS.get(tone, "info")
    title_html = f'<div class="pa-callout-title">{esc(title)}</div>' if title else ""
    text_html = f'<div class="pa-callout-text">{esc(text)}</div>' if text else ""
    st.html(
        f'<div class="pa-callout {tone}" role="note">'
        f'<span class="pa-callout-icon">{icon(resolved_icon, size=17)}</span>'
        f'<div class="pa-callout-body">{title_html}{text_html}</div>'
        "</div>"
    )


def chart_note(text: str) -> None:
    st.html(f'<p class="pa-chart-note">{esc(text)}</p>')


def note(text: str) -> None:
    st.html(f'<p class="pa-note">{esc(text)}</p>')


def card_heading(title: str, subtitle: str | None = None) -> None:
    sub = f'<p class="pa-card-subtitle">{esc(subtitle)}</p>' if subtitle else ""
    st.html(
        f'<div class="pa-card-head"><p class="pa-card-title">{esc(title)}</p>{sub}</div>'
    )


def section_header(
    title: str,
    subtitle: str | None = None,
    *,
    aside: str | None = None,
) -> None:
    sub = f'<p class="pa-section-subtitle">{esc(subtitle)}</p>' if subtitle else ""
    aside_html = f'<div class="pa-section-aside">{esc(aside)}</div>' if aside else ""
    st.html(
        '<div class="pa-section-head">'
        f'<div><h2 class="pa-section-title">{esc(title)}</h2>{sub}</div>'
        f"{aside_html}</div>"
    )


def info_list(rows: Sequence[tuple[str, str]], *, mono_keys: Sequence[str] = ()) -> None:
    rendered: list[str] = []
    for key, value in rows:
        cls = "pa-info-val mono" if key in mono_keys else "pa-info-val"
        rendered.append(
            f'<div class="pa-info-row"><span class="pa-info-key">{esc(key)}</span>'
            f'<span class="{cls}">{esc(value)}</span></div>'
        )
    st.html('<div class="pa-info-list">' + "".join(rendered) + "</div>")


def stat_strip(items: Sequence[tuple[str, str]]) -> None:
    parts = [
        f'<span class="pa-stat">{esc(label)} <strong>{esc(value)}</strong></span>'
        for label, value in items
    ]
    st.html('<div class="pa-stat-strip">' + "".join(parts) + "</div>")


def empty_state(icon_name: str, title: str, description: str) -> None:
    st.html(
        '<div class="pa-empty">'
        f'<div class="pa-empty-icon">{icon(icon_name, size=20)}</div>'
        f'<p class="pa-empty-title">{esc(title)}</p>'
        f'<p class="pa-empty-text">{esc(description)}</p>'
        "</div>"
    )


def loading_state_html(text: str) -> str:
    """État de chargement discret (spinner + message), rendu en HTML contrôlé."""
    return (
        '<div class="pa-loading" role="status" aria-live="polite">'
        '<span class="pa-loading-spinner" aria-hidden="true"></span>'
        f"<span>{esc(text)}</span></div>"
    )


def loading_state(text: str) -> None:
    st.html(loading_state_html(text))


def confirm_dialog(
    *,
    open_key: str,
    title: str,
    message: str,
    confirm_label: str,
    confirm_key: str,
    cancel_key: str,
    on_confirm: Callable[[], None],
    cancel_label: str = "Cancel",
    icon_name: str = "triangle-alert",
    tone: Tone = "danger",
) -> None:
    """Dialogue de confirmation pour une action destructive.

    Affiché uniquement lorsque ``open_key`` est vrai dans ``st.session_state``.
    Les callbacks de confirmation et d'annulation s'exécutent avant le rerun
    Streamlit, ce qui permet de modifier sans risque l'état des widgets.
    """
    if not st.session_state.get(open_key):
        return

    def _cancel() -> None:
        st.session_state.pop(open_key, None)
        st.rerun()

    def _confirm() -> None:
        st.session_state.pop(open_key, None)
        on_confirm()
        st.rerun()

    @st.dialog(title, width="small")
    def _dialog() -> None:
        st.html(
            '<div class="pa-dialog-body">'
            f'<span class="pa-dialog-icon {tone}">{icon(icon_name, size=18)}</span>'
            f'<p class="pa-dialog-text">{esc(message)}</p>'
            "</div>"
        )
        with st.container(horizontal=True, horizontal_alignment="right", gap="small"):
            st.button(
                cancel_label,
                key=cancel_key,
                on_click=_cancel,
                width="content",
            )
            st.button(
                confirm_label,
                key=confirm_key,
                type="primary" if tone == "danger" else "secondary",
                on_click=_confirm,
                width="content",
            )

    _dialog()


def file_row(
    name: str,
    meta: str,
    *,
    icon_name: str = "file-text",
    badge_html: str = "",
) -> None:
    badge = f'<div>{badge_html}</div>' if badge_html else ""
    st.html(
        '<div class="pa-file-row">'
        f'<span class="pa-file-icon">{icon(icon_name, size=17)}</span>'
        f'<div class="pa-file-copy"><div class="pa-file-name">{esc(name)}</div>'
        f'<div class="pa-file-meta">{esc(meta)}</div></div>'
        f"{badge}</div>"
    )


# ---------------------------------------------------------------------------
# En-tête de page avec actions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeaderAction:
    key: str
    label: str
    primary: bool = False
    disabled: bool = False
    help: str | None = None


def page_header(
    eyebrow: str,
    title: str,
    subtitle: str,
    *,
    meta: Sequence[tuple[str, str]] = (),
    actions: Sequence[HeaderAction] = (),
) -> dict[str, bool]:
    """En-tête de page cohérent ; retourne l'état cliqué des boutons d'action."""
    meta_html = ""
    if meta:
        items = "".join(
            f'<span class="pa-meta-item"><span>{esc(label)}</span> '
            f"<strong>{esc(value)}</strong></span>"
            for label, value in meta
        )
        meta_html = f'<div class="pa-meta-row">{items}</div>'
    header_html = (
        '<div class="pa-page-head">'
        f'<div class="pa-eyebrow">{esc(eyebrow)}</div>'
        f'<h1 class="pa-page-title">{esc(title)}</h1>'
        f'<p class="pa-page-subtitle">{esc(subtitle)}</p>'
        f"{meta_html}</div>"
    )
    if not actions:
        st.html(header_html)
        return {}

    left, right = st.columns([3.3, 1.7], vertical_alignment="top")
    with left:
        st.html(header_html)
    clicked: dict[str, bool] = {}
    with right:
        with st.container(horizontal=True, horizontal_alignment="right", gap="small"):
            for action in actions:
                clicked[action.key] = bool(
                    st.button(
                        action.label,
                        key=action.key,
                        type="primary" if action.primary else "secondary",
                        disabled=action.disabled,
                        help=action.help,
                        width="content",
                    )
                )
    return clicked


# ---------------------------------------------------------------------------
# KPI
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KpiCard:
    label: str
    value: str
    helper: str = ""
    foot: str = ""
    icon_name: str | None = None
    bar: float | None = None  # fraction 0..1
    compact: bool = False


def kpi_grid(cards: Sequence[KpiCard], *, columns: int | None = None) -> None:
    classes = "pa-kpi-grid"
    if columns == 3:
        classes += " cols-3"
    elif columns == 6:
        classes += " cols-6"
    rendered: list[str] = []
    for card in cards:
        icon_html = (
            f'<span class="pa-kpi-icon">{icon(card.icon_name, size=15)}</span>'
            if card.icon_name
            else ""
        )
        helper_html = (
            f'<div class="pa-kpi-helper">{esc(card.helper)}</div>' if card.helper else ""
        )
        foot_html = f'<div class="pa-kpi-foot">{esc(card.foot)}</div>' if card.foot else ""
        bar_html = ""
        if card.bar is not None:
            width = max(0.0, min(1.0, card.bar)) * 100
            bar_html = (
                f'<div class="pa-kpi-bar"><span style="width:{width:.1f}%"></span></div>'
            )
        value_class = "pa-kpi-value is-compact" if card.compact else "pa-kpi-value"
        rendered.append(
            '<div class="pa-kpi">'
            f'<div class="pa-kpi-top"><span class="pa-kpi-label">{esc(card.label)}</span>'
            f"{icon_html}</div>"
            f'<div class="{value_class}">{esc(card.value)}</div>'
            f"{helper_html}{foot_html}{bar_html}</div>"
        )
    st.html(f'<div class="{classes}">' + "".join(rendered) + "</div>")


# ---------------------------------------------------------------------------
# Tableaux HTML professionnels
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Cell:
    """Cellule HTML déjà construite par l'appelant (données échappées)."""

    html: str
    css_class: str = ""


def html_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str | Cell]],
    *,
    numeric_columns: Sequence[int] = (),
    compact: bool = False,
    empty_message: str = "No data available.",
) -> None:
    numeric = set(numeric_columns)
    if not rows:
        st.html(
            '<div class="pa-table-wrap"><div class="pa-table-empty">'
            f"{esc(empty_message)}</div></div>"
        )
        return
    table_class = "pa-table compact" if compact else "pa-table"
    head_cells = "".join(
        f'<th class="{"num" if index in numeric else ""}">{esc(header)}</th>'
        for index, header in enumerate(headers)
    )
    body_rows: list[str] = []
    for row in rows:
        cells: list[str] = []
        for index, value in enumerate(row):
            if isinstance(value, Cell):
                classes = [value.css_class]
                if index in numeric and "num" not in classes:
                    classes.insert(0, "num")
                cls_attr = f' class="{" ".join(c for c in classes if c)}"' if any(classes) else ""
                cells.append(f"<td{cls_attr}>{value.html}</td>")
            else:
                cls_attr = ' class="num"' if index in numeric else ""
                cells.append(f"<td{cls_attr}>{esc(value)}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    st.html(
        f'<div class="pa-table-wrap"><table class="{table_class}">'
        f"<thead><tr>{head_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table></div>"
    )


def weight_cell(weight: float, *, bar: bool = True) -> Cell:
    """Poids en pourcentage avec barre discrète, aligné à droite."""
    bar_html = (
        f'<span class="pa-weight-bar"><span style="width:{max(0.0, min(1.0, weight)) * 100:.1f}%">'
        "</span></span>"
        if bar
        else ""
    )
    return Cell(
        f"{bar_html}<span>{esc(format_pct(weight))}</span>",
        css_class="num",
    )


def money_cell(amount: float, *, strong: bool = False) -> Cell:
    cls = "num strong" if strong else "num"
    return Cell(esc(format_money(amount)), css_class=cls)


def symbol_cell(symbol: str) -> Cell:
    initials = esc(symbol[:2])
    return Cell(
        f'<span class="pa-symbol"><span class="pa-symbol-mark">{initials}</span>'
        f"{esc(symbol)}</span>"
    )


_SEVERITY_PILL: dict[str, tuple[str, str]] = {
    "error": ("Error", "danger"),
    "warning": ("Warning", "warn"),
    "info": ("Info", "info"),
}


def issues_table(issues: Sequence[Any], *, compact: bool = True) -> None:
    """Tableau HTML des anomalies d'un agent (gravité, ligne, champ, code, message)."""
    rows: list[list[str | Cell]] = []
    for issue in issues:
        severity = str(getattr(issue, "severity", "warning"))
        label, tone = _SEVERITY_PILL.get(severity, (severity.title(), "neutral"))
        row_number = getattr(issue, "row_number", None)
        code = str(getattr(issue, "code", ""))
        rows.append(
            [
                Cell(pill(label, tone)),  # type: ignore[arg-type]
                str(row_number) if row_number is not None else "—",
                getattr(issue, "field", None) or "—",
                Cell(f'<span class="pa-code">{esc(code)}</span>'),
                str(getattr(issue, "message", "")),
            ]
        )
    html_table(
        ["Severity", "Row", "Field", "Code", "Message"],
        rows,
        numeric_columns=[1],
        compact=compact,
        empty_message="No issue reported.",
    )
