"""Design system : jetons de couleurs, CSS global et thème Plotly.

Tout le style de l'application est centralisé ici. Les pages et composants
n'utilisent que des classes ``pa-*`` définies dans ``GLOBAL_CSS``.
"""

from __future__ import annotations

from typing import Any

from html import escape
from urllib.parse import quote

import streamlit as st

from .icons import icon_classes_css, lucide_data_uri

# ---------------------------------------------------------------------------
# Jetons du design system
# ---------------------------------------------------------------------------

BG = "#FAF8F5"
SURFACE = "#FFFFFF"
SURFACE_WARM = "#FBF7F2"
SURFACE_MUTED = "#F3EDE5"
BORDER = "#ECE4DA"
BORDER_STRONG = "#DDD1C3"
TEXT = "#242424"
TEXT_SECONDARY = "#85817C"
TEXT_MUTED = "#8E8881"
PRIMARY = "#F26A3D"
PRIMARY_HOVER = "#DB562B"
PRIMARY_INK = "#BE431A"
ACTION = "#CC4A1F"
ACTION_HOVER = "#B8431E"
ACCENT = "#E9A23B"
ACCENT_SOFT = "#FDF1DF"
ACCENT_INK = "#8F5A08"
ORANGE = "#F26A3D"
ORANGE_SOFT = "#FFF0E8"
SUCCESS = "#239B72"
SUCCESS_SOFT = "#E6F6EF"
SUCCESS_INK = "#1B7A59"
WARNING = "#B26B05"
WARNING_SOFT = "#FDF3E2"
WARNING_INK = "#8F5A08"
DANGER = "#D95757"
DANGER_SOFT = "#FCECEC"
DANGER_INK = "#B0453F"

FONT_STACK = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
# Palette graphique chaleureuse et harmonieuse : corail, ambre, émeraude,
# corail doux, taupe, rouge doux, miel et sauge.
PLOTLY_COLORWAY: tuple[str, ...] = (
    "#F26A3D",
    "#E9A23B",
    "#239B72",
    "#E58B6B",
    "#8C7A6B",
    "#D95757",
    "#F3C46B",
    "#7FB8A0",
)
# Teintes profondes pour le treemap : texte blanc lisible sur chaque tuile.
TREEMAP_COLORWAY: tuple[str, ...] = (
    "#C24A1F",
    "#9A6410",
    "#1B7A59",
    "#A94747",
    "#7A6A5D",
    "#8A6A1F",
    "#2F6F5C",
    "#B0471E",
)
PLOTLY_CONFIG: dict[str, Any] = {
    "displayModeBar": False,
    "responsive": True,
    "scrollZoom": False,
}


def style_figure(
    fig: Any,
    *,
    height: int = 320,
    showlegend: bool | None = None,
    legend_orientation: str = "h",
    margin: dict[str, int] | None = None,
) -> Any:
    """Applique le thème graphique professionnel et discret de l'application."""
    resolved_margin = margin or {"l": 8, "r": 16, "t": 8, "b": 8}
    fig.update_layout(
        template="plotly_white",
        height=height,
        colorway=list(PLOTLY_COLORWAY),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={
            "family": FONT_STACK,
            "size": 12,
            "color": TEXT_SECONDARY,
        },
        margin=resolved_margin,
        hoverlabel={
            "bgcolor": "#FFFFFF",
            "bordercolor": BORDER_STRONG,
            "font": {"family": FONT_STACK, "size": 12, "color": TEXT},
        },
        hovermode="closest",
    )
    if showlegend is not None:
        fig.update_layout(showlegend=showlegend)
    if fig.layout.showlegend:
        fig.update_layout(
            legend={
                "orientation": legend_orientation,
                "yanchor": "top",
                "y": -0.08 if legend_orientation == "h" else 1,
                "xanchor": "left",
                "x": 0,
                "font": {"size": 11, "color": TEXT_SECONDARY},
                "itemsizing": "constant",
                "bgcolor": "rgba(0,0,0,0)",
            }
        )
    return fig


# ---------------------------------------------------------------------------
# CSS global
# ---------------------------------------------------------------------------

GLOBAL_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --pa-bg: #FAF8F5;
  --pa-surface: #FFFFFF;
  --pa-surface-warm: #FBF7F2;
  --pa-surface-muted: #F3EDE5;
  --pa-beige: #F3EDE5;
  --pa-peach: #FFF0E8;
  --pa-border: #ECE4DA;
  --pa-border-strong: #DDD1C3;
  --pa-text: #242424;
  --pa-text-secondary: #85817C;
  --pa-text-muted: #8E8881;
  --pa-primary: #F26A3D;
  --pa-primary-hover: #DB562B;
  --pa-primary-ink: #BE431A;
  --pa-action: #CC4A1F;
  --pa-action-hover: #B8431E;
  --pa-accent: #E9A23B;
  --pa-accent-soft: #FDF1DF;
  --pa-accent-ink: #8F5A08;
  --pa-orange: #F26A3D;
  --pa-orange-soft: #FFF0E8;
  --pa-success: #239B72;
  --pa-success-soft: #E6F6EF;
  --pa-success-ink: #1B7A59;
  --pa-warning: #B26B05;
  --pa-warning-soft: #FDF3E2;
  --pa-warning-ink: #8F5A08;
  --pa-danger: #D95757;
  --pa-danger-soft: #FCECEC;
  --pa-danger-ink: #B0453F;
  --pa-radius-lg: 14px;
  --pa-radius-md: 10px;
  --pa-radius-sm: 8px;
  --pa-shadow: 0 1px 2px rgba(68, 45, 25, 0.04), 0 6px 18px rgba(68, 45, 25, 0.035);
  --pa-shadow-hover: 0 2px 4px rgba(68, 45, 25, 0.05), 0 12px 26px rgba(68, 45, 25, 0.075);
}

html, body, .stApp {
  font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: var(--pa-text);
}

html, body {
  background: var(--pa-bg);
}

::selection {
  background: #F9D5C5;
  color: var(--pa-text);
}

.stApp {
  background: var(--pa-bg);
}

#MainMenu, footer, [data-testid="stDecoration"], .stDeployButton {
  display: none !important;
}

header[data-testid="stHeader"] {
  background: transparent;
}

[data-testid="stMain"] {
  background: var(--pa-bg);
}

.block-container, [data-testid="stMainBlockContainer"] {
  width: 100%;
  max-width: 1760px;
  padding: 1.55rem clamp(1.1rem, 2.5vw, 2.5rem) 3.25rem;
}

/* Typographie Streamlit générique */
.stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp [data-baseweb="select"] div, .stApp [data-baseweb="radio"] p {
  font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}

[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
  color: var(--pa-text-secondary);
  font-size: 12px;
  line-height: 1.5;
}

.pa-icon {
  display: inline-block;
  flex-shrink: 0;
  vertical-align: middle;
  background-color: currentColor;
  -webkit-mask: var(--pa-mask) center / contain no-repeat;
  mask: var(--pa-mask) center / contain no-repeat;
}

/* ------------------------------------------------------------------ */
/* Sidebar                                                             */
/* ------------------------------------------------------------------ */

section[data-testid="stSidebar"] {
  background: var(--pa-surface);
  border-right: 1px solid var(--pa-border);
}

/* Barre latérale : environ 17 % de la largeur desktop (plafonnée sur grand écran). */
section[data-testid="stSidebar"]:not([data-collapsed="true"]) {
  width: clamp(236px, 17vw, 320px) !important;
  min-width: clamp(236px, 17vw, 320px) !important;
  max-width: clamp(236px, 17vw, 320px) !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding-left: 0;
  padding-right: 0;
}

section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
  padding: 0.85rem 1rem 1.15rem;
}

section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
  padding: 0.65rem 0.8rem 0.1rem;
}

/* Colonne sidebar : marque + navigation en haut, connexions en bas. */
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div > div.stVerticalBlock {
  display: flex;
  flex-direction: column;
  min-height: calc(100vh - 108px);
}

.st-key-sidebar_bottom {
  box-sizing: border-box;
  width: 100% !important;
  padding: 14px 12px 12px !important;
  margin-top: 14px;
  gap: 0.65rem !important;
  background: var(--pa-surface-warm);
  border: 1px solid var(--pa-border);
  border-radius: var(--pa-radius-lg);
}

.st-key-sidebar_bottom .pa-sidebar-sep {
  display: none;
}

.st-key-sidebar_bottom .pa-sidebar-label {
  padding: 0 2px;
  margin-bottom: 6px;
}

.st-key-sidebar_bottom .pa-status-list {
  padding: 0;
}

.st-key-sidebar_bottom .pa-model {
  padding: 10px 2px 2px;
  border-top-color: var(--pa-border);
}

.st-key-sidebar_bottom .pa-sidebar-config {
  padding: 4px 2px 0;
}

.st-key-sidebar_bottom .pa-sidebar-footer {
  margin-top: 2px;
  padding: 12px 2px 0;
}

.pa-brand {
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 4px 4px 16px;
  border-bottom: 1px solid var(--pa-border);
}

.pa-brand-mark {
  position: relative;
  width: 36px;
  height: 36px;
  border-radius: 11px;
  background: var(--pa-primary);
  color: #FFFFFF;
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 4px 10px rgba(242, 106, 61, 0.24);
}

.pa-brand-mark::after {
  content: "";
  position: absolute;
  top: -3px;
  right: -3px;
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: var(--pa-accent);
  border: 2px solid var(--pa-surface);
  box-sizing: content-box;
}

.pa-brand-name {
  font-size: 15px;
  font-weight: 650;
  letter-spacing: -0.01em;
  color: var(--pa-text);
  line-height: 1.25;
}

.pa-brand-sub {
  font-size: 10.5px;
  color: var(--pa-text-secondary);
  letter-spacing: 0.01em;
  margin-top: 2px;
  line-height: 1.35;
}

/* Navigation radio transformée en menu latéral */
.st-key-nav_page {
  margin-top: 0.6rem;
  margin-bottom: auto !important;
  width: 100% !important;
}

.st-key-nav_page [role="radiogroup"] {
  gap: 2px;
  display: flex;
  flex-direction: column;
  width: 100%;
}

.st-key-nav_page label[data-testid="stRadioOption"] {
  display: flex;
  align-items: center;
  width: 100%;
  margin: 0;
  padding: 10px 11px 10px 12px;
  border-radius: 9px;
  cursor: pointer;
  transition: background-color 0.14s ease, color 0.14s ease;
  position: relative;
}

.st-key-nav_page label[data-testid="stRadioOption"] > div > div:first-child {
  display: none;
}

.st-key-nav_page label[data-testid="stRadioOption"]::before {
  content: "";
  width: 17px;
  height: 17px;
  margin-right: 10px;
  flex-shrink: 0;
  background-color: #85817C;
  -webkit-mask: var(--pa-nav-icon) center / contain no-repeat;
  mask: var(--pa-nav-icon) center / contain no-repeat;
  transition: background-color 0.14s ease;
}

.st-key-nav_page label[data-testid="stRadioOption"] p {
  font-size: 13.5px;
  font-weight: 500;
  color: var(--pa-text-secondary);
  margin: 0;
  line-height: 1.3;
}

.st-key-nav_page label[data-testid="stRadioOption"]:hover {
  background: #FAF4ED;
}

.st-key-nav_page label[data-testid="stRadioOption"]:hover p {
  color: var(--pa-text);
}

.st-key-nav_page label[data-testid="stRadioOption"]:hover::before {
  background-color: var(--pa-primary);
}

.st-key-nav_page label[data-testid="stRadioOption"]:has(input:checked) {
  background: var(--pa-peach);
  box-shadow: inset 3px 0 0 var(--pa-primary);
}

.st-key-nav_page label[data-testid="stRadioOption"]:has(input:checked) p {
  color: var(--pa-primary-ink);
  font-weight: 650;
}

.st-key-nav_page label[data-testid="stRadioOption"]:has(input:checked)::before {
  background-color: var(--pa-primary);
}

.pa-sidebar-sep {
  height: 1px;
  background: var(--pa-border);
  margin: 0 2px 14px;
}

.pa-sidebar-label {
  font-size: 10px;
  font-weight: 650;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--pa-text-muted);
  padding: 0 6px;
  margin-bottom: 8px;
}

.pa-status-list {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 0 2px;
}

.pa-status-row {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 4px;
  font-size: 12.5px;
}

.pa-status-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  flex-shrink: 0;
  background: var(--pa-text-muted);
}

.pa-status-dot.is-ok {
  background: var(--pa-success);
  box-shadow: 0 0 0 3px rgba(35, 155, 114, 0.16);
}

.pa-status-dot.is-off {
  background: var(--pa-warning);
  box-shadow: 0 0 0 3px rgba(178, 107, 5, 0.14);
}

.pa-status-name {
  color: var(--pa-text);
  font-weight: 500;
}

.pa-status-value {
  margin-left: auto;
  color: var(--pa-text-secondary);
  font-size: 11.5px;
}

.pa-status-value.is-off {
  color: var(--pa-warning);
}

.pa-model {
  display: flex;
  flex-direction: column;
  gap: 3px;
  padding: 9px 6px 2px;
  margin-top: 4px;
  border-top: 1px solid #F1EAE1;
}

.pa-model-label {
  font-size: 10.5px;
  color: var(--pa-text-secondary);
}

.pa-model-value {
  font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
  font-size: 11px;
  color: var(--pa-text);
  background: #FFFFFF;
  border: 1px solid var(--pa-border);
  border-radius: 6px;
  padding: 4px 7px;
  width: fit-content;
  max-width: 100%;
  overflow-wrap: anywhere;
}

.pa-sidebar-config {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 6px;
  padding: 8px 6px 0;
  margin-top: 2px;
  font-size: 10.5px;
  color: var(--pa-text-muted);
}

.pa-sidebar-config span {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 6px;
  border-radius: 5px;
  background: #FCF8F3;
  border: 1px solid #ECE4DA;
  white-space: nowrap;
}

.pa-sidebar-config strong {
  color: var(--pa-text);
  font-weight: 600;
}

.pa-sidebar-footer {
  margin-top: 14px;
  padding: 12px 6px 0;
  border-top: 1px solid var(--pa-border);
  color: var(--pa-text-muted);
  font-size: 10.5px;
  line-height: 1.5;
}

.st-key-sidebar_settings_btn {
  margin-top: 2px;
}

.st-key-sidebar_settings_btn button {
  width: 100%;
  min-height: 38px;
  padding: 6px 10px;
  background: var(--pa-surface);
  border: 1px solid var(--pa-border-strong);
  color: var(--pa-text);
  font-size: 12.5px;
  font-weight: 600;
  justify-content: center;
  border-radius: 9px;
  transition: background-color 0.14s ease, border-color 0.14s ease, color 0.14s ease, box-shadow 0.14s ease;
}

.st-key-sidebar_settings_btn button:hover {
  background: var(--pa-peach);
  border-color: #F4C4AE;
  color: var(--pa-primary-ink);
  box-shadow: 0 2px 8px rgba(242, 106, 61, 0.12);
}

/* ------------------------------------------------------------------ */
/* En-têtes de page et sections                                        */
/* ------------------------------------------------------------------ */

.pa-page-head {
  padding: 4px 0 2px;
}

.pa-eyebrow {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--pa-primary-ink);
  margin-bottom: 8px;
}

h1.pa-page-title {
  font-size: 32px;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: var(--pa-text);
  line-height: 1.15;
  margin: 0 0 8px;
  padding: 0;
}

.pa-page-subtitle {
  font-size: 15px;
  color: var(--pa-text-secondary);
  line-height: 1.55;
  margin: 0;
  max-width: 760px;
}

.pa-meta-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 16px;
  margin-top: 14px;
}

.pa-meta-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12.5px;
  color: var(--pa-text-secondary);
}

.pa-meta-item strong {
  color: var(--pa-text);
  font-weight: 600;
}

.pa-section-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 16px;
  margin: 30px 0 14px;
}

.pa-section-title {
  font-size: 20px;
  font-weight: 650;
  letter-spacing: -0.015em;
  color: var(--pa-text);
  margin: 0;
  line-height: 1.3;
}

.pa-section-subtitle {
  font-size: 13px;
  color: var(--pa-text-secondary);
  margin: 4px 0 0;
  line-height: 1.5;
}

.pa-section-aside {
  font-size: 12.5px;
  color: var(--pa-text-secondary);
  white-space: nowrap;
}

.pa-card-head {
  margin-bottom: 4px;
}

.pa-card-title {
  font-size: 15px;
  font-weight: 650;
  color: var(--pa-text);
  margin: 0;
  line-height: 1.35;
}

.pa-card-subtitle {
  font-size: 12.5px;
  color: var(--pa-text-secondary);
  margin: 3px 0 0;
}

/* ------------------------------------------------------------------ */
/* KPI                                                                 */
/* ------------------------------------------------------------------ */

.pa-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 16px;
  margin-top: 6px;
}

.pa-kpi-grid.cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.pa-kpi-grid.cols-6 { grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 14px; }

.pa-kpi-grid.cols-6 .pa-kpi { padding: 16px 16px 15px; }
.pa-kpi-grid.cols-6 .pa-kpi-label { font-size: 12px; }
.pa-kpi-grid.cols-6 .pa-kpi-icon {
  width: 28px;
  height: 28px;
  border-radius: 8px;
}
.pa-kpi-grid.cols-6 .pa-kpi-value { margin-top: 8px; font-size: 26px; }
.pa-kpi-grid.cols-6 .pa-kpi-helper { font-size: 12px; }

.pa-kpi {
  background: var(--pa-surface);
  border: 1px solid var(--pa-border);
  border-radius: var(--pa-radius-lg);
  padding: 18px 20px 18px;
  box-shadow: inset 0 2px 0 var(--pa-kpi-accent, var(--pa-primary)), var(--pa-shadow);
  min-width: 0;
  position: relative;
  transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
}

.pa-kpi:hover {
  transform: translateY(-2px);
  border-color: #E4D7C9;
  box-shadow: inset 0 2px 0 var(--pa-kpi-accent, var(--pa-primary)), var(--pa-shadow-hover);
}

/* Variations chromatiques douces : corail, ambre, émeraude, terre cuite. */
.pa-kpi:nth-child(4n+1) {
  --pa-kpi-accent: var(--pa-primary);
  --pa-kpi-tint: var(--pa-orange-soft);
  --pa-kpi-ink: var(--pa-primary-ink);
}
.pa-kpi:nth-child(4n+2) {
  --pa-kpi-accent: var(--pa-accent);
  --pa-kpi-tint: var(--pa-accent-soft);
  --pa-kpi-ink: var(--pa-accent-ink);
}
.pa-kpi:nth-child(4n+3) {
  --pa-kpi-accent: var(--pa-success);
  --pa-kpi-tint: var(--pa-success-soft);
  --pa-kpi-ink: var(--pa-success-ink);
}
.pa-kpi:nth-child(4n+4) {
  --pa-kpi-accent: #A9846B;
  --pa-kpi-tint: #F6EDE5;
  --pa-kpi-ink: #7A5B4A;
}

.pa-kpi-top {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 10px;
}

.pa-kpi-label {
  font-size: 12.5px;
  font-weight: 550;
  letter-spacing: 0.005em;
  color: var(--pa-text-secondary);
  line-height: 1.35;
}

.pa-kpi-icon {
  width: 32px;
  height: 32px;
  border-radius: 9px;
  background: var(--pa-kpi-tint, var(--pa-orange-soft));
  color: var(--pa-kpi-ink, var(--pa-primary-ink));
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  transition: transform 0.18s ease;
}

.pa-kpi:hover .pa-kpi-icon {
  transform: scale(1.06);
}

.pa-kpi-value {
  font-size: 30px;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: var(--pa-text);
  line-height: 1.15;
  margin-top: 10px;
  font-variant-numeric: tabular-nums;
  overflow-wrap: anywhere;
}

.pa-kpi-value.is-compact { font-size: 24px; }

.pa-kpi-helper {
  font-size: 13px;
  color: var(--pa-text-secondary);
  margin-top: 6px;
  line-height: 1.45;
}

.pa-kpi-foot {
  font-size: 12px;
  color: var(--pa-text-secondary);
  margin-top: 4px;
  line-height: 1.4;
}

.pa-kpi-bar {
  height: 4px;
  border-radius: 2px;
  background: #EFE8DF;
  margin-top: 12px;
  overflow: hidden;
}

.pa-kpi-bar > span {
  display: block;
  height: 100%;
  border-radius: 2px;
  background: var(--pa-primary);
}

/* ------------------------------------------------------------------ */
/* Boutons Streamlit                                                   */
/* ------------------------------------------------------------------ */

.stButton button, .stDownloadButton button {
  border-radius: 9px;
  min-height: 40px;
  padding: 0.5rem 1rem;
  font-size: 13.5px;
  font-weight: 600;
  letter-spacing: 0;
  box-shadow: none;
  transition: background-color 0.14s ease, border-color 0.14s ease, color 0.14s ease;
}

button[data-testid="stBaseButton-primary"],
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {
  background: var(--pa-action);
  border: 1px solid var(--pa-action);
  color: #FFFFFF;
  box-shadow: 0 1px 2px rgba(242, 106, 61, 0.28), 0 4px 12px rgba(242, 106, 61, 0.16);
  transition: background-color 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease, transform 0.16s ease;
}

button[data-testid="stBaseButton-primary"]:hover,
.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover {
  background: var(--pa-action-hover);
  border-color: var(--pa-action-hover);
  color: #FFFFFF;
  box-shadow: 0 2px 4px rgba(242, 106, 61, 0.26), 0 8px 18px rgba(242, 106, 61, 0.22);
  transform: translateY(-1px);
}

button[data-testid="stBaseButton-primary"]:active,
.stButton > button[kind="primary"]:active {
  transform: translateY(0);
}

button[data-testid="stBaseButton-secondary"], .stDownloadButton button,
.stButton > button[kind="secondary"] {
  background: var(--pa-surface);
  border: 1px solid var(--pa-border-strong);
  color: var(--pa-text);
}

button[data-testid="stBaseButton-secondary"]:hover, .stDownloadButton button:hover,
.stButton > button[kind="secondary"]:hover {
  background: #FFF8F3;
  border-color: #E4C3AE;
  color: var(--pa-primary-ink);
}

button[data-testid="stBaseButton-primary"]:disabled,
button[data-testid="stBaseButton-secondary"]:disabled {
  background: #F6F1EA;
  border-color: var(--pa-border);
  color: #A39C93;
  cursor: not-allowed;
  box-shadow: none;
  transform: none;
}

.stButton button:focus-visible, .stDownloadButton button:focus-visible {
  outline: 2px solid var(--pa-primary);
  outline-offset: 2px;
}

/* ------------------------------------------------------------------ */
/* Cartes conteneurs, expanders, onglets                               */
/* ------------------------------------------------------------------ */

/* Cartes conteneurs ciblées par clé (Streamlit >= 1.40 : clé sur le bloc) */
.st-key-chart_sector, .st-key-chart_assets, .st-key-chart_treemap,
.st-key-report_preview, .st-key-integration_gemini, .st-key-integration_tavily,
.st-key-portfolio_source_card, .st-key-portfolio_sectors_card,
.st-key-portfolio_weights_card, .st-key-settings_preferences,
.st-key-settings_advanced, .st-key-settings_environment, .st-key-settings_model,
.st-key-overview_facts, .st-key-overview_top_positions, .st-key-overview_recent,
.st-key-card_surface, .st-key-card_plain {
  background: var(--pa-surface) !important;
  border: 1px solid var(--pa-border) !important;
  border-radius: var(--pa-radius-lg) !important;
  box-shadow: var(--pa-shadow);
}

.st-key-chart_sector, .st-key-chart_assets, .st-key-chart_treemap {
  padding: 0.95rem 1rem 0.55rem !important;
  gap: 0.45rem !important;
  transition: box-shadow 0.18s ease, border-color 0.18s ease;
}

.st-key-chart_sector:hover, .st-key-chart_assets:hover, .st-key-chart_treemap:hover {
  border-color: #E4D7C9 !important;
  box-shadow: var(--pa-shadow-hover);
}

.st-key-overview_facts, .st-key-overview_top_positions, .st-key-overview_recent,
.st-key-card_plain {
  padding: 1.05rem 1.15rem !important;
  gap: 0.7rem !important;
}

.st-key-overview_top_positions, .st-key-portfolio_sectors_card,
.st-key-portfolio_weights_card {
  padding: 1.05rem 1.15rem 0.95rem !important;
  gap: 0.7rem !important;
}

.st-key-integration_gemini, .st-key-integration_tavily,
.st-key-portfolio_source_card, .st-key-settings_preferences,
.st-key-settings_advanced, .st-key-settings_environment, .st-key-settings_model {
  padding: 1.1rem 1.2rem 1.15rem !important;
  gap: 0.85rem !important;
}

.st-key-integration_gemini, .st-key-integration_tavily {
  height: 100% !important;
  transition: box-shadow 0.18s ease, border-color 0.18s ease;
}

.st-key-integration_gemini:hover, .st-key-integration_tavily:hover {
  border-color: #E4D7C9 !important;
  box-shadow: var(--pa-shadow-hover);
}

/* Les deux cartes d'intégration occupent la même hauteur quel que soit le
   nombre de lignes de leur description. */
[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(.st-key-integration_gemini) > [data-testid="stColumn"] {
  display: flex;
  flex-direction: column;
}
[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(.st-key-integration_gemini) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {
  flex: 1 1 auto;
}
[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(.st-key-integration_gemini) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] {
  flex: 1 1 auto;
  display: flex;
  flex-direction: column;
}

.st-key-report_preview {
  padding: 30px 36px 34px !important;
  gap: 0.85rem !important;
}

/* Compatibilité anciens conteneurs borderés (wrapper historique) */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--pa-surface);
  border: 1px solid var(--pa-border) !important;
  border-radius: var(--pa-radius-lg);
  box-shadow: var(--pa-shadow);
}

[data-testid="stExpander"] {
  border: 1px solid var(--pa-border);
  border-radius: 10px;
  background: var(--pa-surface);
}

[data-testid="stExpander"] summary {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--pa-text);
}

[data-testid="stExpander"] summary:hover {
  color: var(--pa-primary-ink);
}

.stTabs [data-baseweb="tab-list"] {
  gap: 24px;
  border-bottom: 1px solid var(--pa-border);
  padding-bottom: 0;
}

.stTabs [data-baseweb="tab"] {
  padding: 9px 0 10px;
  font-size: 13px;
  font-weight: 550;
  color: var(--pa-text-secondary);
  background: transparent;
  transition: color 0.14s ease;
}

.stTabs [data-baseweb="tab"]:hover {
  color: var(--pa-primary-ink);
}

.stTabs [aria-selected="true"] {
  color: var(--pa-primary-ink) !important;
  font-weight: 650;
}

.stTabs [data-baseweb="tab-highlight"] {
  background-color: var(--pa-primary);
  height: 3px;
  border-radius: 2px 2px 0 0;
}

.stTabs [data-baseweb="tab-border"] {
  background-color: transparent;
}

/* Formulaires */
[data-baseweb="select"] > div {
  border-radius: 8px;
  border-color: var(--pa-border-strong);
  background: var(--pa-surface);
  font-size: 13px;
  min-height: 38px;
}

[data-baseweb="input"], [data-baseweb="base-input"] {
  border-radius: 8px;
}

.stTextInput input, .stTextArea textarea {
  border-radius: 8px;
  border-color: var(--pa-border-strong);
  font-size: 13px;
  background: var(--pa-surface);
}

.stTextArea textarea {
  line-height: 1.5;
}

[data-testid="stWidgetLabel"] p {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--pa-text);
}

[data-testid="stFileUploaderDropzone"] {
  background: #FBF8F4;
  border: 1px dashed #D9CCBE;
  border-radius: 10px;
  padding: 16px 18px;
  transition: border-color 0.14s ease, background-color 0.14s ease;
}

[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--pa-primary);
  background: #FFF8F3;
}

[data-testid="stFileUploaderDropzone"] button {
  border-radius: 7px;
  border-color: var(--pa-border-strong);
  font-size: 12.5px;
}

/* Dataframes Streamlit */
[data-testid="stDataFrame"] {
  border: 1px solid var(--pa-border);
  border-radius: 10px;
  overflow: hidden;
  background: var(--pa-surface);
}

/* Alertes natives (repli) */
[data-testid="stAlert"] {
  border-radius: 10px;
  border: 1px solid var(--pa-border);
  box-shadow: none;
  font-size: 13px;
}

/* st.status */
[data-testid="stExpander"]:has([data-testid="stStatusWidget"]),
.stStatusWidget {
  border-radius: 10px;
}

/* ------------------------------------------------------------------ */
/* Callouts, pills, chips                                              */
/* ------------------------------------------------------------------ */

.pa-callout {
  display: flex;
  gap: 11px;
  align-items: flex-start;
  border: 1px solid var(--pa-border);
  border-radius: 10px;
  padding: 12px 14px;
  background: var(--pa-surface);
  margin: 10px 0;
}

.pa-callout-icon {
  margin-top: 1px;
  flex-shrink: 0;
}

.pa-callout-title {
  font-size: 13.5px;
  font-weight: 650;
  color: var(--pa-text);
  line-height: 1.4;
}

.pa-callout-text {
  font-size: 13.5px;
  color: var(--pa-text);
  line-height: 1.5;
  margin-top: 2px;
}

.pa-callout.info { background: #FFF8F1; border-color: #F6DFCE; }
.pa-callout.info .pa-callout-icon { color: var(--pa-accent-ink); }
.pa-callout.success { background: #EDF9F3; border-color: #C7E9DA; }
.pa-callout.success .pa-callout-icon { color: var(--pa-success); }
.pa-callout.warning { background: #FEF8EC; border-color: #F1DDBD; }
.pa-callout.warning .pa-callout-icon { color: var(--pa-warning); }
.pa-callout.danger { background: #FDF1F1; border-color: #F2D2D2; }
.pa-callout.danger .pa-callout-icon { color: var(--pa-danger); }
.pa-callout.neutral { background: #FBF8F4; border-color: var(--pa-border); }
.pa-callout.neutral .pa-callout-icon { color: var(--pa-text-secondary); }

.pa-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  line-height: 1.55;
  white-space: nowrap;
}

.pa-pill-dot {
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: currentColor;
}

.pa-pill.ok { color: var(--pa-success-ink); background: var(--pa-success-soft); }
.pa-pill.warn { color: var(--pa-warning-ink); background: var(--pa-warning-soft); }
.pa-pill.danger { color: var(--pa-danger-ink); background: var(--pa-danger-soft); }
.pa-pill.info { color: var(--pa-accent-ink); background: var(--pa-accent-soft); }
.pa-pill.neutral { color: #6E675F; background: #F3EDE5; }

.pa-tag {
  display: inline-flex;
  align-items: center;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 600;
  line-height: 1.5;
  white-space: nowrap;
  background: #F6F1EA;
  color: #6E675F;
  border: 1px solid var(--pa-border);
}

.pa-tag.info {
  background: var(--pa-orange-soft);
  color: var(--pa-primary-ink);
  border-color: #F8D7C6;
}

.pa-tag.ok {
  background: var(--pa-success-soft);
  color: var(--pa-success-ink);
  border-color: #C7E9DA;
}

.pa-chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 10px;
}

.pa-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  background: #FCF8F3;
  border: 1px solid #ECE4DA;
  border-radius: 6px;
  padding: 3px 8px;
  font-size: 11.5px;
  color: var(--pa-text-secondary);
  line-height: 1.5;
  white-space: nowrap;
}

.pa-chip strong {
  font-weight: 600;
  color: var(--pa-text);
}

/* ------------------------------------------------------------------ */
/* Tableaux HTML                                                       */
/* ------------------------------------------------------------------ */

.pa-table-wrap {
  background: var(--pa-surface);
  border: 1px solid var(--pa-border);
  border-radius: var(--pa-radius-lg);
  overflow-x: auto;
  box-shadow: var(--pa-shadow);
}

.pa-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13.5px;
}

.pa-table th {
  padding: 12px 16px;
  background: var(--pa-surface-warm);
  border-bottom: 1px solid var(--pa-border);
  text-align: left;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--pa-text-secondary);
  white-space: nowrap;
}

.pa-table td {
  padding: 14px 16px;
  border-bottom: 1px solid #F2ECE4;
  color: var(--pa-text);
  vertical-align: middle;
  line-height: 1.45;
  transition: background-color 0.12s ease;
}

.pa-table tr:last-child td {
  border-bottom: none;
}

.pa-table tbody tr:hover td {
  background: #FFFBF7;
}

.pa-table .num {
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.pa-table .center { text-align: center; }

.pa-table .strong { font-weight: 650; color: var(--pa-text); }

.pa-table .mono {
  font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
  font-size: 11.5px;
}

.pa-table .muted { color: var(--pa-text-secondary); font-size: 12.5px; }

.pa-table.compact th { padding: 9px 12px; font-size: 10.5px; }
.pa-table.compact td { padding: 9px 12px; font-size: 12.5px; }

.pa-symbol {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  font-size: 13.5px;
  font-weight: 700;
  letter-spacing: 0.01em;
  color: var(--pa-text);
}

.pa-symbol-mark {
  width: 30px;
  height: 30px;
  border-radius: 9px;
  background: var(--pa-peach);
  border: 1px solid #F8D7C6;
  color: var(--pa-primary-ink);
  font-size: 10.5px;
  font-weight: 700;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  letter-spacing: 0.01em;
  flex-shrink: 0;
}

.pa-weight-cell {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 8px;
}

.pa-weight-bar {
  width: 56px;
  height: 4px;
  border-radius: 2px;
  background: #EFE8DF;
  overflow: hidden;
  flex-shrink: 0;
}

.pa-weight-bar > span {
  display: block;
  height: 100%;
  border-radius: 2px;
  background: var(--pa-primary);
}

.pa-table-empty {
  padding: 28px 18px;
  text-align: center;
  color: var(--pa-text-secondary);
  font-size: 13px;
}

/* ------------------------------------------------------------------ */
/* Workflow visuel                                                     */
/* ------------------------------------------------------------------ */

.pa-flow {
  background: #FBF8F4;
  border: 1px solid #ECE4DA;
  border-radius: 10px;
  padding: 18px 16px 13px;
}

.pa-flow-top {
  display: flex;
  justify-content: center;
}

.pa-flow-node {
  border-radius: 10px;
  border: 1px solid var(--pa-border);
  background: var(--pa-surface);
  padding: 11px 12px;
  min-width: 0;
}

.pa-flow-supervisor {
  width: min(100%, 460px);
  background: var(--pa-primary-ink);
  border-color: var(--pa-primary-ink);
  color: #FFFFFF;
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 12px 14px;
  box-shadow: 0 4px 12px rgba(190, 67, 26, 0.22);
}

.pa-flow-supervisor .pa-flow-icon {
  background: rgba(255, 255, 255, 0.16);
  color: #FFFFFF;
}

.pa-flow-supervisor .pa-flow-name { color: #FFFFFF; }
.pa-flow-supervisor .pa-flow-role { color: rgba(255, 255, 255, 0.82); }
.pa-flow-supervisor .pa-flow-state { color: rgba(255, 255, 255, 0.92); margin-left: auto; margin-top: 0; white-space: nowrap; }
.pa-flow-main { min-width: 0; }
.pa-flow-supervisor .pa-flow-main { flex: 1; }
.pa-flow-supervisor .pa-flow-state .dot {
  background: #FFFFFF;
  box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.22);
}

.pa-flow-connector {
  position: relative;
  height: 30px;
  margin: 0 12.5%;
}

.pa-flow-connector::before {
  content: "";
  position: absolute;
  left: 50%;
  top: 0;
  width: 1px;
  height: 16px;
  background: #E0D5C8;
}

.pa-flow-connector::after {
  content: "";
  position: absolute;
  left: 0;
  right: 0;
  top: 16px;
  height: 1px;
  background: #E0D5C8;
}

.pa-flow-connector span {
  position: absolute;
  top: 16px;
  left: 50%;
  transform: translate(-50%, -50%);
  background: #FBF8F4;
  padding: 0 9px;
  font-size: 10px;
  font-weight: 550;
  letter-spacing: 0.03em;
  color: var(--pa-text-muted);
  white-space: nowrap;
}

.pa-flow-workers {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 11px;
}

.pa-flow-worker {
  position: relative;
  display: flex;
  flex-direction: column;
  gap: 7px;
}

.pa-flow-worker::before {
  content: "";
  position: absolute;
  left: 50%;
  top: -14px;
  width: 1px;
  height: 14px;
  background: #E0D5C8;
}

.pa-flow-node-head {
  display: flex;
  align-items: center;
  gap: 8px;
}

.pa-flow-icon {
  width: 26px;
  height: 26px;
  border-radius: 7px;
  background: #FFF0E8;
  color: var(--pa-primary-ink);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.pa-flow-name {
  font-size: 12px;
  font-weight: 650;
  color: var(--pa-text);
  line-height: 1.3;
}

.pa-flow-role {
  font-size: 10.5px;
  color: var(--pa-text-secondary);
  line-height: 1.4;
}

.pa-flow-state {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 10.5px;
  font-weight: 600;
  color: var(--pa-text-secondary);
  margin-top: auto;
}

.pa-flow-state .dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #BDB4A9;
  flex-shrink: 0;
}

.pa-flow-worker.is-ok { border-color: #C7E9DA; }
.pa-flow-worker.is-ok .pa-flow-icon { background: var(--pa-success-soft); color: var(--pa-success); }
.pa-flow-worker.is-ok .pa-flow-state { color: #1B7A59; }
.pa-flow-worker.is-ok .pa-flow-state .dot { background: var(--pa-success); }

.pa-flow-worker.is-warn { border-color: #F1DDBD; }
.pa-flow-worker.is-warn .pa-flow-icon { background: var(--pa-warning-soft); color: var(--pa-warning); }
.pa-flow-worker.is-warn .pa-flow-state { color: #8F5A08; }
.pa-flow-worker.is-warn .pa-flow-state .dot { background: #C9851A; }

.pa-flow-worker.is-danger { border-color: #F2D2D2; }
.pa-flow-worker.is-danger .pa-flow-icon { background: var(--pa-danger-soft); color: var(--pa-danger); }
.pa-flow-worker.is-danger .pa-flow-state { color: var(--pa-danger); }
.pa-flow-worker.is-danger .pa-flow-state .dot { background: var(--pa-danger); }

.pa-flow-worker.is-run { border-color: #F4C4AE; box-shadow: 0 0 0 3px rgba(242, 106, 61, 0.13); }
.pa-flow-worker.is-run .pa-flow-icon { background: var(--pa-orange-soft); color: var(--pa-primary-ink); }
.pa-flow-worker.is-run .pa-flow-state { color: var(--pa-primary-ink); }
.pa-flow-worker.is-run .pa-flow-state .dot {
  background: var(--pa-primary);
  animation: pa-pulse 1.2s ease-in-out infinite;
}

.pa-flow-worker.is-muted { background: #FBF8F4; border-style: dashed; }
.pa-flow-worker.is-muted .pa-flow-icon { background: #F6F1EA; color: var(--pa-text-muted); }
.pa-flow-worker.is-idle .pa-flow-icon { background: #F6F1EA; color: var(--pa-text-secondary); }
.pa-flow-worker.is-idle { border-color: #EFE7DD; background: #FFFBF7; }

@keyframes pa-pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.35; transform: scale(0.78); }
}

.pa-flow-return {
  margin-top: 14px;
  padding-top: 11px;
  border-top: 1px dashed #E3D9CD;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 8px;
  font-size: 11.5px;
  color: var(--pa-text-secondary);
}

/* ------------------------------------------------------------------ */
/* Timeline des agents                                                 */
/* ------------------------------------------------------------------ */

.pa-timeline {
  background: var(--pa-surface);
  border: 1px solid var(--pa-border);
  border-radius: var(--pa-radius-lg);
  padding: 4px 20px;
  box-shadow: var(--pa-shadow);
}

.pa-agent {
  display: grid;
  grid-template-columns: 34px minmax(0, 1fr);
  gap: 14px;
  padding: 18px 0;
  border-bottom: 1px solid #EFE8DF;
}

.pa-agent:last-child { border-bottom: none; }

.pa-agent-marker {
  width: 32px;
  height: 32px;
  border-radius: 9px;
  background: #FFF0E8;
  border: 1px solid #F8D7C6;
  color: var(--pa-primary-ink);
  display: flex;
  align-items: center;
  justify-content: center;
  margin-top: 1px;
}

.pa-agent.is-ok .pa-agent-marker { background: var(--pa-success-soft); border-color: #C7E9DA; color: var(--pa-success); }
.pa-agent.is-warn .pa-agent-marker { background: var(--pa-warning-soft); border-color: #F1DDBD; color: var(--pa-warning); }
.pa-agent.is-danger .pa-agent-marker { background: var(--pa-danger-soft); border-color: #F2D2D2; color: var(--pa-danger); }
.pa-agent.is-muted .pa-agent-marker { background: #FAF6F1; border-color: #ECE4DA; color: var(--pa-text-muted); }
.pa-agent.is-idle .pa-agent-marker { background: #FCF8F3; border-color: #ECE4DA; color: var(--pa-text-secondary); }
.pa-agent.is-run .pa-agent-marker { background: var(--pa-orange-soft); border-color: #F4C4AE; color: var(--pa-primary-ink); box-shadow: 0 0 0 3px rgba(242, 106, 61, 0.10); }

.pa-agent-body { min-width: 0; }

.pa-agent-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.pa-agent-name {
  font-size: 14px;
  font-weight: 650;
  color: var(--pa-text);
  line-height: 1.3;
}

.pa-agent-role {
  font-size: 12px;
  color: var(--pa-text-secondary);
  margin-top: 2px;
  line-height: 1.45;
}

.pa-agent-result {
  font-size: 13px;
  color: var(--pa-text);
  margin-top: 7px;
  line-height: 1.55;
}

.pa-agent-detail {
  font-size: 12px;
  color: var(--pa-text-secondary);
  margin-top: 5px;
  line-height: 1.5;
}

/* ------------------------------------------------------------------ */
/* Empty states, cartes d'info                                         */
/* ------------------------------------------------------------------ */

.pa-empty {
  background: var(--pa-surface);
  border: 1px solid var(--pa-border);
  border-radius: var(--pa-radius-lg);
  padding: 34px 24px;
  text-align: center;
  box-shadow: var(--pa-shadow);
  margin-top: 8px;
}

.pa-empty-icon {
  width: 42px;
  height: 42px;
  border-radius: 12px;
  background: var(--pa-peach);
  border: 1px solid #F8D7C6;
  color: var(--pa-primary-ink);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 12px;
}

.pa-empty-title {
  font-size: 14.5px;
  font-weight: 650;
  color: var(--pa-text);
  margin: 0 0 5px;
}

.pa-empty-text {
  font-size: 12.5px;
  color: var(--pa-text-secondary);
  line-height: 1.55;
  max-width: 460px;
  margin: 0 auto;
}

/* Carte d'information clé/valeur */
.pa-info-list {
  display: flex;
  flex-direction: column;
  gap: 0;
}

.pa-info-row {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 16px;
  padding: 8px 0;
  border-bottom: 1px solid #F1EAE1;
  font-size: 12.5px;
}

.pa-info-row:last-child { border-bottom: none; }

.pa-info-key { color: var(--pa-text-secondary); }

.pa-info-val {
  color: var(--pa-text);
  font-weight: 550;
  text-align: right;
  overflow-wrap: anywhere;
}

.pa-info-val.mono {
  font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
  font-size: 11.5px;
  font-weight: 500;
}

/* Filet / note sous les graphiques */
.pa-chart-note {
  font-size: 11.5px;
  color: var(--pa-text-muted);
  line-height: 1.5;
  margin: 4px 0 2px;
}

.pa-note {
  font-size: 12px;
  color: var(--pa-text-secondary);
  line-height: 1.55;
  margin: 8px 0 0;
}

/* Carte fichier */
.pa-file-row {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  padding: 12px 14px;
  background: #FBF8F4;
  border: 1px solid var(--pa-border);
  border-radius: 10px;
}

.pa-file-icon {
  width: 34px;
  height: 34px;
  border-radius: 9px;
  background: var(--pa-accent-soft);
  color: var(--pa-accent-ink);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.pa-file-copy { min-width: 0; flex: 1; }

.pa-file-name {
  font-size: 13px;
  font-weight: 600;
  color: var(--pa-text);
  overflow-wrap: anywhere;
}

.pa-file-meta {
  font-size: 11.5px;
  color: var(--pa-text-secondary);
  margin-top: 2px;
}

/* Switch de source (radio stylée en segmented control) */
.st-key-source_selector [role="radiogroup"] {
  display: inline-flex;
  flex-direction: row;
  gap: 3px;
  background: #F3EDE5;
  padding: 3px;
  border-radius: 9px;
  width: fit-content;
}

.st-key-source_selector label[data-testid="stRadioOption"] {
  display: inline-flex;
  align-items: center;
  margin: 0;
  padding: 6px 12px;
  border-radius: 7px;
  cursor: pointer;
  transition: background-color 0.14s ease, box-shadow 0.14s ease;
}

.st-key-source_selector label[data-testid="stRadioOption"] > div > div:first-child {
  display: none;
}

.st-key-source_selector label[data-testid="stRadioOption"] p {
  font-size: 12.5px;
  font-weight: 500;
  color: var(--pa-text-secondary);
  margin: 0;
}

.st-key-source_selector label[data-testid="stRadioOption"]:has(input:checked) {
  background: #FFFFFF;
  box-shadow: 0 1px 2px rgba(68, 45, 25, 0.10), inset 0 -2px 0 var(--pa-primary);
}

.st-key-source_selector label[data-testid="stRadioOption"]:has(input:checked) p {
  color: var(--pa-primary-ink);
  font-weight: 650;
}

/* Liste des rapports (radio en cartes) */
.st-key-report_list [role="radiogroup"] {
  gap: 7px;
  display: flex;
  flex-direction: column;
}

.st-key-report_list label[data-testid="stRadioOption"] {
  display: flex;
  align-items: flex-start;
  width: 100%;
  margin: 0;
  padding: 10px 11px;
  border: 1px solid var(--pa-border);
  border-radius: 9px;
  background: var(--pa-surface);
  cursor: pointer;
  transition: border-color 0.14s ease, background-color 0.14s ease, box-shadow 0.14s ease;
}

.st-key-report_list label[data-testid="stRadioOption"] > div > div:first-child {
  display: none;
}

.pa-integration-head .pa-pill { flex-shrink: 0; }
.pa-integration-copy { display: flex; align-items: flex-start; gap: 10px; min-width: 0; }
.pa-integration-icon {
  width: 32px;
  height: 32px;
  border-radius: 9px;
  background: var(--pa-peach);
  border: 1px solid #F8D7C6;
  color: var(--pa-primary-ink);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.st-key-integration_tavily .pa-integration-icon {
  background: var(--pa-accent-soft);
  border-color: #F3DDB9;
  color: var(--pa-accent-ink);
}

.pa-legend-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 5px 14px;
  margin: 6px 2px 4px;
}
.pa-legend-item {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 11.5px;
  color: var(--pa-text);
  min-width: 0;
}
.pa-legend-dot {
  width: 8px;
  height: 8px;
  border-radius: 2px;
  flex-shrink: 0;
}
.pa-legend-name {
  font-weight: 600;
  color: var(--pa-text);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.pa-legend-value {
  margin-left: auto;
  color: var(--pa-text-secondary);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.pa-flow-note {
  font-size: 11px;
  color: var(--pa-text-muted);
  margin-left: 2px;
}

.st-key-report_list label[data-testid="stRadioOption"] p {
  font-size: 12px;
  line-height: 1.5;
  color: var(--pa-text);
  margin: 0;
  white-space: pre-line;
  overflow-wrap: anywhere;
}

.st-key-report_list label[data-testid="stRadioOption"]:hover {
  border-color: #E9CDBB;
  background: #FBF8F4;
  box-shadow: 0 2px 8px rgba(68, 45, 25, 0.05);
}

.st-key-report_list label[data-testid="stRadioOption"]:has(input:checked) {
  border-color: #F2BFA8;
  background: #FFF6EF;
  box-shadow: inset 3px 0 0 var(--pa-primary), 0 2px 10px rgba(242, 106, 61, 0.08);
}

.st-key-report_list label[data-testid="stRadioOption"]:has(input:checked) p {
  color: var(--pa-primary-ink);
  font-weight: 600;
}

/* Aperçu du rapport */
.pa-report-head { padding: 2px 1px 0; }
.pa-report-title {
  font-size: 21px;
  font-weight: 680;
  letter-spacing: -0.015em;
  color: var(--pa-text);
  line-height: 1.25;
  margin: 3px 0 4px;
}
.pa-report-meta {
  font-size: 12.5px;
  color: var(--pa-text-secondary);
  line-height: 1.5;
  overflow-wrap: anywhere;
}

.pa-report-status {
  margin-top: 8px;
}

.st-key-report_preview {
  background: var(--pa-surface);
  border: 1px solid var(--pa-border);
  border-radius: var(--pa-radius-lg);
  padding: 30px 36px 34px;
  box-shadow: var(--pa-shadow);
}

.st-key-report_preview [data-testid="stMarkdownContainer"] h1 {
  font-size: 24px;
  font-weight: 680;
  letter-spacing: -0.02em;
  color: var(--pa-primary-ink);
  margin: 0 0 10px;
  padding: 0;
}

.st-key-report_preview [data-testid="stMarkdownContainer"] h2 {
  font-size: 17px;
  font-weight: 650;
  letter-spacing: -0.01em;
  color: var(--pa-primary-ink);
  margin: 28px 0 10px;
  padding-top: 18px;
  border-top: 1px solid #ECE4DA;
}

.st-key-report_preview [data-testid="stMarkdownContainer"] h3 {
  font-size: 14px;
  font-weight: 650;
  color: var(--pa-text);
  margin: 20px 0 6px;
  padding: 0;
}

.st-key-report_preview [data-testid="stMarkdownContainer"] p,
.st-key-report_preview [data-testid="stMarkdownContainer"] li {
  font-size: 13.5px;
  line-height: 1.7;
  color: var(--pa-text);
}

.st-key-report_preview [data-testid="stMarkdownContainer"] blockquote {
  border-left: 3px solid var(--pa-accent);
  background: #FFF8F1;
  margin: 12px 0 18px;
  padding: 10px 14px;
  border-radius: 0 8px 8px 0;
}

.st-key-report_preview [data-testid="stMarkdownContainer"] blockquote p {
  font-size: 12.5px;
  color: var(--pa-text-secondary);
  margin: 0;
}

.st-key-report_preview [data-testid="stMarkdownContainer"] table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}

.st-key-report_preview [data-testid="stMarkdownContainer"] th,
.st-key-report_preview [data-testid="stMarkdownContainer"] td {
  border: 1px solid var(--pa-border);
  padding: 7px 10px;
}

.st-key-report_preview [data-testid="stMarkdownContainer"] th {
  background: #FBF8F4;
  text-align: left;
}

/* Carte intégration */
.pa-integration-head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 8px 12px;
  margin-bottom: 8px;
}

.pa-integration-name {
  font-size: 14px;
  font-weight: 650;
  color: var(--pa-text);
}

.pa-integration-role {
  font-size: 12px;
  color: var(--pa-text-secondary);
  margin-top: 2px;
  line-height: 1.45;
}

/* Compteurs inline */
.pa-stat-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 22px;
  margin-top: 10px;
}

.pa-stat {
  display: flex;
  align-items: baseline;
  gap: 7px;
  font-size: 12.5px;
  color: var(--pa-text-secondary);
}

.pa-stat strong {
  font-size: 15px;
  font-weight: 650;
  color: var(--pa-text);
  font-variant-numeric: tabular-nums;
}

/* Pied de page */
.pa-footer {
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 6px 16px;
  margin-top: 42px;
  padding-top: 14px;
  border-top: 1px solid var(--pa-border);
  color: var(--pa-text-muted);
  font-size: 11px;
}

/* Titre de graphique Plotly : marge */
.st-key-chart_sector .stPlotlyChart,
.st-key-chart_assets .stPlotlyChart,
.st-key-chart_treemap .stPlotlyChart {
  margin-top: 2px;
}

/* ------------------------------------------------------------------ */
/* Compléments : liens, sous-titres, listes, extraits de sources       */
/* ------------------------------------------------------------------ */

.pa-link {
  color: var(--pa-primary-ink);
  text-decoration: none;
  font-weight: 550;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  white-space: nowrap;
}
.pa-link:hover { color: var(--pa-primary-hover); text-decoration: underline; }

.pa-subhead {
  font-size: 12px;
  font-weight: 650;
  letter-spacing: 0.01em;
  color: var(--pa-text);
  margin: 20px 0 8px;
  line-height: 1.35;
}
.stTabs [data-baseweb="tab-panel"] > div:first-child .pa-subhead { margin-top: 4px; }

.pa-bullet-list {
  margin: 6px 0 2px;
  padding-left: 18px;
  color: var(--pa-text);
  font-size: 12.5px;
  line-height: 1.65;
}
.pa-bullet-list li { margin: 3px 0; }

.pa-source-title {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--pa-text);
  line-height: 1.4;
  max-width: 350px;
  overflow-wrap: anywhere;
}
.pa-source-snippet {
  font-size: 11.5px;
  color: var(--pa-text-secondary);
  line-height: 1.5;
  margin-top: 2px;
  max-width: 350px;
  overflow-wrap: anywhere;
}
.pa-code {
  font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
  font-size: 10.5px;
  background: #F6F1EA;
  border: 1px solid #ECE4DA;
  border-radius: 5px;
  padding: 1px 5px;
  color: var(--pa-text);
  white-space: nowrap;
}
.pa-inline-note {
  font-size: 13px;
  color: var(--pa-text-secondary);
  margin: 6px 0 0;
  line-height: 1.5;
}
.pa-inline-note strong { color: var(--pa-text); font-weight: 600; }

.pa-tab-intro {
  font-size: 13px;
  color: var(--pa-text-secondary);
  line-height: 1.55;
  margin: 2px 0 4px;
}

.pa-pill-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}

.st-key-report_preview .stMarkdown a { color: var(--pa-primary-ink); }
.st-key-report_preview [data-testid="stHeaderActionElements"] { display: none; }
.st-key-report_preview .stMarkdown code {
  font-size: 12px;
  background: #F6F1EA;
  border-radius: 4px;
  padding: 1px 5px;
}
.st-key-report_preview .stMarkdown ul,
.st-key-report_preview .stMarkdown ol { padding-left: 20px; }
.st-key-report_preview .stMarkdown li { margin: 3px 0; }

.stTabs [data-baseweb="tab-panel"] { padding-top: 6px; }

.st-key-source_selector [role="radiogroup"] { display: flex; flex-direction: row; }

/* Le filet pointillé du flux reste lisible sur fond très clair */
.pa-flow-return .pa-chip { background: #FFFFFF; }

/* ------------------------------------------------------------------ */
/* États de chargement, confirmations, analyse récente                 */
/* ------------------------------------------------------------------ */

.pa-loading {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px 2px;
  font-size: 12.5px;
  color: var(--pa-text-secondary);
  line-height: 1.5;
}

.pa-loading-spinner {
  width: 16px;
  height: 16px;
  border-radius: 50%;
  border: 2px solid #F6D9CB;
  border-top-color: var(--pa-orange);
  animation: pa-spin 0.85s linear infinite;
  flex-shrink: 0;
}

@keyframes pa-spin {
  to { transform: rotate(360deg); }
}

.pa-dialog-body {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  padding: 2px 0 8px;
}

.pa-dialog-icon {
  width: 36px;
  height: 36px;
  border-radius: 10px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  background: var(--pa-accent-soft);
  color: var(--pa-accent-ink);
}

.pa-dialog-icon.danger { background: var(--pa-danger-soft); color: var(--pa-danger-ink); }
.pa-dialog-icon.warning { background: var(--pa-warning-soft); color: var(--pa-warning-ink); }
.pa-dialog-icon.info { background: var(--pa-accent-soft); color: var(--pa-accent-ink); }

.pa-dialog-text {
  font-size: 13px;
  color: var(--pa-text);
  line-height: 1.55;
  margin: 0;
  overflow-wrap: anywhere;
}

[data-testid="stDialog"] [role="dialog"] {
  border-radius: 14px;
  border: 1px solid var(--pa-border);
  box-shadow: 0 18px 48px rgba(68, 45, 25, 0.16);
}

.pa-recent-head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 8px 14px;
}

.pa-recent-summary {
  font-size: 13px;
  color: var(--pa-text);
  line-height: 1.6;
  margin: 2px 0 0;
  overflow-wrap: anywhere;
}

.pa-recent-empty {
  font-size: 12.5px;
  color: var(--pa-text-secondary);
  line-height: 1.55;
  margin: 0;
}

.pa-portfolio-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 4px;
}

/* ------------------------------------------------------------------ */
/* Responsive                                                          */
/* ------------------------------------------------------------------ */

@media (max-width: 1150px) {
  .pa-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .pa-kpi-grid.cols-6 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .pa-flow-workers { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .pa-flow-connector { display: none; }
  .pa-flow-workers { margin-top: 14px; }
  .pa-flow-worker::before { display: none; }
}

@media (max-width: 1024px) {
  /* Les colonnes Streamlit s'empilent pour rester lisibles quand la barre
     latérale est encore déployée (aperçu, graphiques, rapports, réglages). */
  [data-testid="stMain"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    flex: 1 1 100% !important;
    width: 100% !important;
    min-width: 100% !important;
    max-width: 100% !important;
  }
  .pa-kpi-grid.cols-6 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}

@media (max-width: 820px) {
  .block-container, [data-testid="stMainBlockContainer"] {
    padding: 1.1rem 1rem 2.5rem;
  }
  h1.pa-page-title { font-size: 30px; }
  .pa-section-title { font-size: 19px; }
  .pa-kpi-grid, .pa-kpi-grid.cols-3, .pa-kpi-grid.cols-6 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .pa-kpi-value { font-size: 28px; }
  .pa-kpi-grid.cols-6 .pa-kpi-value { font-size: 24px; }
  .st-key-report_preview { padding: 20px 18px 24px !important; }
  .pa-timeline { padding: 2px 14px; }
  .pa-report-head .pa-report-title { font-size: 20px; }
}

@media (max-width: 640px) {
  .pa-section-head { flex-wrap: wrap; align-items: flex-start; gap: 6px 12px; }
  .pa-section-aside { white-space: normal; }
}

@media (prefers-reduced-motion: reduce) {
  .pa-flow-worker.is-run .pa-flow-state .dot,
  .pa-loading-spinner { animation: none; }
}

@media (max-width: 520px) {
  .pa-kpi-grid, .pa-kpi-grid.cols-3, .pa-kpi-grid.cols-6 { grid-template-columns: 1fr; }
  .pa-kpi-value, .pa-kpi-grid.cols-6 .pa-kpi-value { font-size: 28px; }
  .pa-flow-workers { grid-template-columns: 1fr; }
  .pa-agent { grid-template-columns: 28px minmax(0, 1fr); gap: 10px; }
  .pa-agent-marker { width: 28px; height: 28px; }
}
"""


_NAV_ICONS: tuple[tuple[str, str], ...] = (
    ("Overview", "layout-dashboard"),
    ("Portfolio", "briefcase"),
    ("Analysis", "network"),
    ("Reports", "file-text"),
    ("Settings", "settings"),
)


def nav_icon_css() -> str:
    """Associe chaque entrée de navigation à son icône Lucide (masque CSS)."""
    rules = ['.st-key-nav_page label[data-testid="stRadioOption"] { --pa-nav-icon: none; }']
    for index, (page_label, icon_name) in enumerate(_NAV_ICONS, start=1):
        uri = lucide_data_uri(icon_name, stroke_width=2.0)
        rules.append(
            f'.st-key-nav_page [role="radiogroup"] > div:nth-child({index}) '
            f'label[data-testid="stRadioOption"] '
            f'{{ --pa-nav-icon: url("{uri}"); }}'
        )
    return "\n".join(rules)


def sidebar_icon_css() -> str:
    """Icône Lucide du bouton « Settings » dans la barre latérale."""
    uri = lucide_data_uri("settings", stroke_width=2.0)
    return (
        '.st-key-sidebar_settings_btn button::before {\n'
        '  content: "";\n'
        "  width: 15px;\n"
        "  height: 15px;\n"
        "  flex-shrink: 0;\n"
        "  background-color: currentColor;\n"
        f'  -webkit-mask: url("{uri}") center / contain no-repeat;\n'
        f'  mask: url("{uri}") center / contain no-repeat;\n'
        "}\n"
        '.st-key-sidebar_settings_btn button {\n'
        '  display: inline-flex; align-items: center; justify-content: center; gap: 8px;\n'
        '}\n'
        '.st-key-sidebar_settings_btn button > div { flex: 0 0 auto !important; width: auto !important; }'
    )


def inject_global_css() -> None:
    """Injecte la feuille de style globale (une fois par rendu Streamlit)."""
    st.markdown(
        f"<style>{GLOBAL_CSS}\n{nav_icon_css()}\n{sidebar_icon_css()}\n"
        f"{icon_classes_css()}</style>",
        unsafe_allow_html=True,
    )
