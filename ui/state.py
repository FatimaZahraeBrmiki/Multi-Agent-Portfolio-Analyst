"""État de session, préférences persistantes et portefeuille actif.

Les pages sont démontées par Streamlit lorsqu'on change de navigation : les
valeurs des widgets disparaissent alors. Les préférences, le portefeuille
sélectionné (y compris un fichier importé) et la dernière analyse sont donc
conservés dans des clés de session hors widgets, puis réinjectés à la
construction des widgets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st

from config import PROJECT_ROOT, Settings
from graph.state import DEFAULT_USER_REQUEST
from models.schemas import PortfolioReport
from services.portfolio_service import analyze_portfolio_rows
from services.upload_service import sanitize_upload_filename

NAV_PAGES: tuple[str, ...] = (
    "Overview",
    "Portfolio",
    "Analysis",
    "Reports",
    "Settings",
)

SAMPLE_PORTFOLIO_PATH = PROJECT_ROOT / "data" / "sample_portfolio.json"
SAMPLE_PORTFOLIO_LABEL = "data/sample_portfolio.json"

DEFAULT_PREFS_KEY = "pa_prefs"
PORTFOLIO_STATE_KEY = "pa_portfolio"
SELECTED_REPORT_KEY = "pa_selected_report"
FOCUS_REPORT_KEY = "pa_focus_report"
PENDING_PAGE_KEY = "pending_page"
PENDING_RUN_ANALYSIS_KEY = "pa_pending_run_analysis"
RUN_HISTORY_KEY = "pa_run_history"
MAX_RUN_HISTORY = 10
CONFIRM_REMOVE_UPLOAD_KEY = "pa_confirm_remove_upload"
CONFIRM_CLEAR_RESULT_KEY = "pa_confirm_clear_result"
CONFIRM_RESET_PREFS_KEY = "pa_confirm_reset_prefs"


# ---------------------------------------------------------------------------
# Initialisation / navigation
# ---------------------------------------------------------------------------


def default_prefs(settings: Settings) -> dict[str, Any]:
    """Préférences par défaut dérivées de la configuration locale."""
    language = (
        settings.report_language if settings.report_language in ("fr", "en") else "fr"
    )
    return {
        "language": language,
        "search_enabled": True,
        "max_steps": max(5, min(30, int(settings.max_supervisor_steps))),
        "user_request": DEFAULT_USER_REQUEST,
    }


def init_session_state(settings: Settings) -> None:
    """Initialise les clés de session non-widget (idempotent)."""
    st.session_state.setdefault("nav_page", "Overview")
    if not isinstance(st.session_state.get(DEFAULT_PREFS_KEY), dict):
        st.session_state[DEFAULT_PREFS_KEY] = default_prefs(settings)
    if not isinstance(st.session_state.get(PORTFOLIO_STATE_KEY), dict):
        st.session_state[PORTFOLIO_STATE_KEY] = {
            "mode": "sample",
            "upload_bytes": None,
            "upload_name": None,
        }
    if not isinstance(st.session_state.get(RUN_HISTORY_KEY), list):
        st.session_state[RUN_HISTORY_KEY] = []


def run_history() -> list[dict[str, Any]]:
    """Historique des exécutions de la session, du plus récent au plus ancien."""
    history = st.session_state.get(RUN_HISTORY_KEY)
    if not isinstance(history, list):
        history = []
        st.session_state[RUN_HISTORY_KEY] = history
    return history


def append_run_history(entry: dict[str, Any]) -> None:
    """Enregistre une tentative d'exécution réelle (10 entrées maximum)."""
    history = list(run_history())
    history.insert(0, entry)
    st.session_state[RUN_HISTORY_KEY] = history[:MAX_RUN_HISTORY]


def get_prefs() -> dict[str, Any]:
    prefs = st.session_state.get(DEFAULT_PREFS_KEY)
    if not isinstance(prefs, dict):
        # Repli défensif : ne devrait pas arriver après init_session_state.
        prefs = {
            "language": "fr",
            "search_enabled": True,
            "max_steps": 12,
            "user_request": DEFAULT_USER_REQUEST,
        }
        st.session_state[DEFAULT_PREFS_KEY] = prefs
    return prefs


def navigate(page: str) -> None:
    """Navigation programmatique (sidebar, boutons d'action)."""
    if page not in NAV_PAGES:
        raise ValueError(f"Page inconnue : {page!r}")
    st.session_state[PENDING_PAGE_KEY] = page
    st.rerun()


def request_run_analysis() -> None:
    """Demande l'exécution du workflow puis bascule vers la page Analysis."""
    st.session_state[PENDING_RUN_ANALYSIS_KEY] = True
    navigate("Analysis")


def display_path(path: Path) -> str:
    """Chemin lisible : relatif au projet quand c'est possible."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return str(path)


# ---------------------------------------------------------------------------
# Portefeuille actif (aperçu déterministe, sans LLM)
# ---------------------------------------------------------------------------


@dataclass
class ActivePortfolio:
    """Portefeuille sélectionné et aperçu déterministe associé."""

    mode: str  # "sample" | "upload"
    has_input: bool = False
    display_name: str | None = None
    raw_bytes: bytes | None = None
    upload_bytes: bytes | None = None
    upload_name: str | None = None
    rows: Any | None = None
    root_non_list: bool = False
    parse_error: str | None = None
    report: PortfolioReport | None = None
    load_error: str | None = None


def parse_json_bytes(content: bytes) -> tuple[Any | None, str | None]:
    """Décode un contenu JSON UTF-8 ; retourne (données, erreur lisible)."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None, "The file does not appear to be UTF-8 encoded."
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return (
            None,
            f"Invalid JSON (line {exc.lineno}, column {exc.colno}): {exc.msg}",
        )


def active_portfolio() -> ActivePortfolio:
    """Construit le portefeuille actif et son aperçu déterministe.

    Aucune donnée n'est inventée : un fichier illisible ou invalide donne un
    aperçu absent ou en échec, jamais des métriques de remplacement.
    """
    stored = st.session_state.get(PORTFOLIO_STATE_KEY)
    if not isinstance(stored, dict):
        stored = {"mode": "sample", "upload_bytes": None, "upload_name": None}
        st.session_state[PORTFOLIO_STATE_KEY] = stored
    mode = (
        stored.get("mode") if stored.get("mode") in ("sample", "upload") else "sample"
    )
    now = datetime.now(timezone.utc)

    if mode == "sample":
        active = ActivePortfolio(mode="sample")
        path = SAMPLE_PORTFOLIO_PATH
        if not path.is_file():
            active.load_error = (
                "Built-in sample file not found: data/sample_portfolio.json."
            )
            return active
        try:
            raw = path.read_bytes()
        except OSError as exc:
            active.load_error = f"Built-in sample file could not be read: {exc}"
            return active
        active.has_input = True
        active.raw_bytes = raw
        active.display_name = SAMPLE_PORTFOLIO_LABEL
        rows, parse_error = parse_json_bytes(raw)
        active.rows = rows
        active.parse_error = parse_error
        if parse_error is None:
            active.root_non_list = not isinstance(rows, list)
            active.report = analyze_portfolio_rows(
                rows, as_of=now, source_path=SAMPLE_PORTFOLIO_LABEL
            )
        return active

    active = ActivePortfolio(mode="upload")
    upload_bytes = stored.get("upload_bytes")
    upload_name = stored.get("upload_name")
    if isinstance(upload_bytes, (bytes, bytearray)) and upload_bytes:
        active.has_input = True
        active.upload_bytes = bytes(upload_bytes)
        active.upload_name = str(upload_name) if upload_name else "portfolio.json"
        active.raw_bytes = active.upload_bytes
        active.display_name = sanitize_upload_filename(active.upload_name)
        rows, parse_error = parse_json_bytes(active.upload_bytes)
        active.rows = rows
        active.parse_error = parse_error
        if parse_error is None:
            active.root_non_list = not isinstance(rows, list)
            active.report = analyze_portfolio_rows(
                rows, as_of=now, source_path=active.display_name
            )
    return active
