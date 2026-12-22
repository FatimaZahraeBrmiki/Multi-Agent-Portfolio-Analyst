"""Tests unitaires du design system et de la bibliothèque de rapports UI."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

import config
from config import Settings
from graph.state import TraceEvent
from models.schemas import ReportArtifact
from tests.helpers import FIXED_NOW, make_portfolio, make_search_report
from ui import theme
from ui.components import (
    agent_timeline_html,
    chip,
    chips_html,
    esc,
    flow_diagram_html,
    format_bytes,
    format_date,
    format_datetime,
    format_money,
    format_pct,
    format_quantity,
    pill,
    safe_href,
)
from ui.derive import (
    clean_summary_paths,
    derive_agent_states,
    derive_flow_states,
    flow_footer_note,
    live_running_node,
    workflow_status_display,
)
from ui.icons import (
    ICON_NAMES,
    icon_classes_css,
    lucide_data_uri,
    lucide_icon,
    lucide_icon_markup,
)
from ui.reports_lib import collect_reports
from ui.state import SAMPLE_PORTFOLIO_LABEL, parse_json_bytes

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


# ---------------------------------------------------------------------------
# Formatage et composants
# ---------------------------------------------------------------------------


def test_clean_summary_paths_hides_absolute_export_locations() -> None:
    summary = (
        "Rapport validé (FR). Export complete — Markdown : "
        r"C:\MQL\s3\Ai\multi-agent\reports\report_20261218_203348_ebe8a080.md"
        " ; PDF : "
        r"C:\MQL\s3\Ai\multi-agent\reports\report_20261218_203348_ebe8a080.pdf"
        ". Contexte de marché incomplet."
    )
    cleaned = clean_summary_paths(summary)
    assert "C:\\" not in cleaned
    assert "reports\\" not in cleaned
    assert cleaned.count("report_20261218_203348_ebe8a080.") == 2
    assert cleaned.startswith("Rapport validé (FR). Export complete — Markdown : report_")
    assert "Contexte de marché incomplet." in cleaned
    posix = "PDF : /srv/app/reports/report_20261218_203348_ebe8a080.pdf."
    assert clean_summary_paths(posix) == (
        "PDF : report_20261218_203348_ebe8a080.pdf."
    )
    # Un lien web ou un texte sans chemin de rapport reste intact.
    link = "Source https://example.com/report_market.pdf et statut Export complete."
    assert clean_summary_paths(link) == link


def test_formatters_are_deterministic_and_locale_independent() -> None:
    assert format_money(32240.41) == "32 240.41"
    assert format_money(0) == "0.00"
    assert format_money(1234567.891) == "1 234 567.89"
    assert format_quantity(10.0) == "10"
    assert format_quantity(1234.0) == "1 234"
    assert format_quantity(2.5) == "2.50"
    assert format_pct(0.485) == "48.5 %"
    assert format_pct(0.5724, digits=2) == "57.24 %"
    assert format_bytes(512) == "512 B"
    assert format_bytes(2048) == "2.0 KB"
    assert format_bytes(5 * 1024 * 1024) == "5.00 MB"

    aware = datetime(2026, 12, 18, 14, 2, tzinfo=timezone.utc)
    assert format_datetime(aware) == "18 Dec 2026 · 14:02 UTC"
    assert format_datetime(datetime(2026, 1, 2, 3, 4)) == "02 Jan 2026 · 03:04 UTC"
    # Un datetime avec décalage est converti en UTC.
    from datetime import timedelta

    shifted = aware.astimezone(timezone(timedelta(hours=2)))
    assert format_datetime(shifted) == "18 Dec 2026 · 14:02 UTC"
    assert format_datetime(None) == "—"
    assert format_date(date(2026, 12, 18)) == "18 Dec 2026"
    assert format_date(None) == "—"


def test_escaping_helpers_and_pills() -> None:
    assert esc('<script>"x"</script>') == "&lt;script&gt;&quot;x&quot;&lt;/script&gt;"
    assert safe_href("https://example.com/a?b=1") == "https://example.com/a?b=1"
    assert safe_href("javascript:alert(1)") is None
    assert safe_href("data:text/html,hi") is None
    assert safe_href(None) is None
    assert safe_href("https://x.test/'\"") == "https://x.test/&#x27;&quot;"
    assert 'class="pa-pill ok"' in pill("Validated", "ok")
    assert "pa-pill-dot" in pill("Validated", "ok")
    assert chips_html([]) == ""
    assert chips_html([chip("A"), chip("B")]).count("pa-chip") >= 2


def test_lucide_icons_are_embedded_inline_with_fallback() -> None:
    span = lucide_icon("wallet", size=17, label="Wallet")
    # Rendu par masque CSS (les balises <svg> sont retirées par Streamlit).
    assert span.startswith('<span class="pa-icon pa-ico-wallet"')
    assert 'style="width:17px;height:17px"' in span
    assert 'role="img" aria-label="Wallet"' in span
    assert "<svg" not in span
    # Icône inconnue : repli silencieux sur « info », jamais de crash.
    fallback = lucide_icon("does-not-exist")
    assert "pa-ico-info" in fallback and 'aria-hidden="true"' in fallback
    assert "chart-no-axes-combined" in ICON_NAMES
    markup = lucide_icon_markup("briefcase")
    assert markup.startswith("<svg ")
    assert 'stroke="currentColor"' in markup
    uri = lucide_data_uri("settings", stroke_width=2.0)
    assert uri.startswith("data:image/svg+xml,")
    classes = icon_classes_css()
    assert ".pa-ico-wallet {" in classes and "--pa-mask: url(\"data:image/svg+xml," in classes
    assert classes.count("--pa-mask") == len(ICON_NAMES)
    css = theme.nav_icon_css() + "\n" + theme.sidebar_icon_css()
    assert "stRadioOption" in css
    assert css.count("url(\"data:image/svg+xml,") >= 6


def test_flow_diagram_and_agent_timeline_escape_dynamic_values() -> None:
    supervisor, workers = derive_flow_states(
        None, search_enabled=False, tavily_configured=False
    )
    assert [worker.label for worker in workers] == [
        "Read Portfolio Agent",
        "Search Agent",
        "Analysis Service",
        "Document Writer Agent",
    ]
    assert supervisor.status_label == "Not started"
    assert workers[1].status_label == "Disabled"

    flow_html = flow_diagram_html(
        supervisor, workers, footer_note=flow_footer_note(None)
    )
    assert "pa-flow-supervisor" in flow_html
    assert flow_html.count('class="pa-flow-node pa-flow-worker ') == 4
    assert "conditional routing" in flow_html
    assert "finalize → END" in flow_html
    assert "Search Agent" in flow_html
    assert "Disabled" in flow_html

    agents = derive_agent_states(None, search_enabled=False, tavily_configured=False)
    timeline = agent_timeline_html(agents)
    assert timeline.count('class="pa-agent ') == 4
    assert "Team Supervisor" in timeline
    assert "Not started" in timeline
    assert "Disabled" in timeline

    hostile = agents[0].__class__(
        key="supervisor",
        name='<img src=x onerror="alert(1)">',
        role="Role & <b>bold</b>",
        icon="network",
        tone="ok",
        status_label="Done <script>",
        result="Result <script>alert(1)</script>",
        detail="Detail <i>x</i>",
        chips=(("<b>Key</b>", "<script>v</script>"),),
    )
    rendered = agent_timeline_html([hostile])
    assert "<script>alert(1)</script>" not in rendered
    assert "<img src=x" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "&lt;b&gt;Key&lt;/b&gt;" in rendered


def test_derive_statuses_follow_real_events_only() -> None:
    assert workflow_status_display("completed") == ("Completed", "ok")
    assert workflow_status_display("partial") == ("Partial", "warn")
    assert workflow_status_display("failed") == ("Failed", "danger")
    assert workflow_status_display("pending") == ("Pending", "neutral")
    assert workflow_status_display("weird") == ("Weird", "neutral")

    idle_disabled = derive_agent_states(None, search_enabled=False)
    by_key = {agent.key: agent for agent in idle_disabled}
    assert by_key["search"].status_label == "Disabled"
    assert by_key["search"].tone == "muted"
    assert by_key["supervisor"].status_label == "Not started"
    assert by_key["supervisor"].tone == "idle"
    assert by_key["portfolio"].status_label == "Not started"
    assert by_key["writer"].status_label == "Not started"

    idle_unconfigured = {
        agent.key: agent
        for agent in derive_agent_states(
            None, search_enabled=True, tavily_configured=False
        )
    }
    assert idle_unconfigured["search"].status_label == "Not configured"
    assert idle_unconfigured["search"].tone == "warn"

    # Un état réel (même partiel) pilote les statuts sans simulation.
    portfolio = make_portfolio()
    search = make_search_report(status="failed", sources=[], claims=[])
    state: dict[str, Any] = {
        "portfolio": portfolio,
        "search": search,
        "analysis": None,
        "report": None,
        "search_enabled": True,
        "status": "partial",
        "step_count": 3,
        "max_steps": 12,
        "supervisor_history": [],
    }
    states = {
        agent.key: agent
        for agent in derive_agent_states(state, search_enabled=True)
    }
    assert states["portfolio"].status_label == "Completed"
    assert "8 of 8 row(s) valid" in states["portfolio"].result
    assert states["search"].status_label == "Failed"
    assert states["search"].tone == "danger"
    assert states["writer"].status_label == "Not run"
    assert states["supervisor"].status_label == "Not run"
    assert states["supervisor"].tone == "muted"

    supervisor_flow, workers = derive_flow_states(state, search_enabled=True)
    workers_by_key = {worker.key: worker for worker in workers}
    assert supervisor_flow.status_label == "Not run"
    assert workers_by_key["read_portfolio"].status_label == "Completed"
    assert workers_by_key["search_agent"].status_label == "Failed"
    assert workers_by_key["compute_analysis"].status_label == "Not run"
    assert workers_by_key["compute_analysis"].tone == "muted"
    assert workers_by_key["write_report"].status_label == "Not run"


def test_live_running_node_uses_latest_trace_event() -> None:
    def event(node: str, action: str | None = None) -> TraceEvent:
        return TraceEvent(
            step=1,
            node=node,
            action=action,
            summary="x",
            at=FIXED_NOW,
        )

    assert live_running_node(None) == "supervisor"
    assert live_running_node({}) == "supervisor"
    assert live_running_node({"trace": []}) == "supervisor"
    assert live_running_node({"trace": [event("supervisor", "read_portfolio")]}) == "read_portfolio"
    assert live_running_node({"trace": [event("read_portfolio", "load")]}) == "supervisor"
    assert live_running_node({"trace": [event("finalize", "end")]}) is None
    assert live_running_node({"trace": [event("supervisor", "finalize")]}) == "finalize"
    assert live_running_node({"trace": [event("supervisor", None)]}) is None


# ---------------------------------------------------------------------------
# État : parsing JSON
# ---------------------------------------------------------------------------


def test_parse_json_bytes_returns_readable_errors() -> None:
    assert parse_json_bytes(b'[{"symbol": "AAPL"}]') == ([{"symbol": "AAPL"}], None)
    assert parse_json_bytes(b"\xef\xbb\xbf[1, 2]") == ([1, 2], None)
    data, error = parse_json_bytes(b"\xff\xfe\x00")
    assert data is None and "UTF-8" in (error or "")
    data, error = parse_json_bytes(b"{not json")
    assert data is None
    assert error is not None and error.startswith("Invalid JSON (line 1, column ")
    assert SAMPLE_PORTFOLIO_LABEL == "data/sample_portfolio.json"


# ---------------------------------------------------------------------------
# Bibliothèque de rapports : analyse des fichiers et fusion de session
# ---------------------------------------------------------------------------

_FR_REPORT = """# Analyse de portefeuille

**Généré le:** 2026-12-17 12:00 UTC | **Langue:** FR | **Base d'analyse:** données d'acquisition uniquement

> Avertissement.

## 7. Références

### Sources externes

- [S2] Deuxième source — example.org — Publié le 2026-12-10; Consulté le 2026-12-17 — https://example.org/b
- [S1] Première source — example.com — Publié le 2026-12-09; Consulté le 2026-12-17 — https://example.com/a
- [S2] Doublon de citation — example.org — Publié le 2026-12-10; Consulté le 2026-12-17 — https://example.org/b

### Sources internes

- Fichier de portefeuille: Mon_Portefeuille_v2.json (date d'analyse: 2026-12-17).
- [F1] Fait interne.
"""

_EN_REPORT = """# Portfolio Analysis Report

**Generated on:** 2026-12-16 09:30 UTC | **Language:** EN | **Analysis basis:** acquisition data only

## 7. References

### External sources

- No external sources were used in this report.

### Internal sources

- Portfolio file: uploaded.json (analysis date: 2026-12-16).
- [S9] identifiant hors section externe ignoré.
"""


def _report_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="fake-gemini-key",
        tavily_api_key="fake-tavily-key",
        report_output_dir=tmp_path / "reports",
    )


def _write(path: Path, data: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_bytes(data)


def test_collect_reports_parses_french_english_files_and_orders_by_date(
    tmp_path: Path,
) -> None:
    settings = _report_settings(tmp_path)
    reports_dir = settings.report_output_path
    _write(reports_dir / "report_20261217_120000_aaaa1111.md", _FR_REPORT)
    _write(reports_dir / "report_20261217_120000_aaaa1111.pdf", b"%PDF-1.4 fake")
    _write(reports_dir / "report_20261216_093000_bbbb2222.md", _EN_REPORT)
    # Fichier sans métadonnées : date déduite du nom, titre par défaut.
    _write(
        reports_dir / "report_20261215_080000_cccc3333.md",
        "# Titre sans horodatage\n\nContenu.",
    )
    # PDF orphelin (sans Markdown).
    _write(reports_dir / "report_20261214_070000_dddd4444.pdf", b"%PDF-1.4 orphan")
    # Fichiers non concernés ignorés.
    _write(reports_dir / "notes.md", "# Notes")
    _write(reports_dir / "report_ignore.txt", "x")

    reports = collect_reports(settings)
    assert [entry.report_id for entry in reports] == [
        "report_20261217_120000_aaaa1111",
        "report_20261216_093000_bbbb2222",
        "report_20261215_080000_cccc3333",
        "report_20261214_070000_dddd4444",
    ]

    french = reports[0]
    assert french.title == "Analyse de portefeuille"
    assert french.generated_at == datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
    assert french.language == "FR"
    assert french.portfolio_name == "Mon_Portefeuille_v2.json"
    assert french.cited_source_ids == ("S2", "S1")
    assert french.source_count == 2
    assert french.markdown_path is not None and french.markdown_path.name.endswith(".md")
    assert french.pdf_path is not None and french.pdf_path.name.endswith(".pdf")
    assert french.markdown_bytes() is not None
    pdf_bytes, pdf_error, pdf_name = french.pdf_bytes()
    assert pdf_bytes == b"%PDF-1.4 fake" and pdf_error is None
    assert pdf_name == "report_20261217_120000_aaaa1111.pdf"
    assert french.validation_passed is None and french.export_status is None
    assert french.from_session is False

    english = reports[1]
    assert english.title == "Portfolio Analysis Report"
    assert english.generated_at == datetime(2026, 12, 16, 9, 30, tzinfo=timezone.utc)
    assert english.language == "EN"
    assert english.portfolio_name == "uploaded.json"
    assert english.cited_source_ids == ()
    assert english.source_count == 0
    assert english.pdf_path is None
    pdf_bytes, pdf_error, pdf_name = english.pdf_bytes()
    assert pdf_bytes is None and pdf_error is None
    assert pdf_name == "report_20261216_093000_bbbb2222.pdf"

    # Sans horodatage lisible dans le Markdown, la date vient du nom de fichier.
    fallback = reports[2]
    assert fallback.title == "Titre sans horodatage"
    assert fallback.generated_at == datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc)
    assert fallback.language is None
    assert fallback.portfolio_name is None
    assert fallback.source_count is None  # aucune section de sources détectée

    orphan = reports[3]
    assert orphan.markdown_path is None and orphan.pdf_path is not None
    assert orphan.markdown_bytes() is None
    assert orphan.title == "Portfolio Analysis Report"
    assert orphan.generated_at == datetime(2026, 12, 14, 7, 0, tzinfo=timezone.utc)
    pdf_bytes, _, _ = orphan.pdf_bytes()
    assert pdf_bytes == b"%PDF-1.4 orphan"


def test_collect_reports_merges_session_artifact_statuses_and_inline_markdown(
    tmp_path: Path,
) -> None:
    settings = _report_settings(tmp_path)
    reports_dir = settings.report_output_path
    reports_dir.mkdir(parents=True)
    generated_at = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)

    # 1) Artefact sans aucun fichier sur disque mais avec Markdown validé en mémoire.
    inline_id = "report_20261218_100000_1111aaaa"
    inline_artifact = ReportArtifact(
        report_id=inline_id,
        title="Inline session report",
        generated_at=generated_at,
        language="en",
        markdown="# Inline session report\n\n### External sources\n\n- [S1] Source — example.com — https://example.com\n\n### Internal sources\n",
        markdown_path=None,
        pdf_path=None,
        validation_passed=True,
        export_status="partial",
        export_errors=["PDF export failed: disk full"],
        cited_source_ids=["S1"],
    )
    reports = collect_reports(
        settings,
        workflow_result={"report": inline_artifact},
        workflow_meta={"source": "uploaded_from_session.json"},
    )
    assert len(reports) == 1
    entry = reports[0]
    assert entry.report_id == inline_id
    assert entry.from_session is True
    assert entry.markdown_path is None and entry.pdf_path is None
    assert entry.markdown_inline is not None
    assert entry.markdown_bytes() == inline_artifact.markdown.encode("utf-8")
    assert entry.markdown_text() == (inline_artifact.markdown, None)
    assert entry.validation_passed is True
    assert entry.export_status == "partial"
    assert entry.export_errors == ("PDF export failed: disk full",)
    assert entry.cited_source_ids == ("S1",)
    assert entry.source_count == 1
    assert entry.portfolio_name == "uploaded_from_session.json"
    pdf_bytes, pdf_error, pdf_name = entry.pdf_bytes()
    assert pdf_bytes is None and pdf_error is None
    assert pdf_name == f"{inline_id}.pdf"

    # 2) Artefact rejeté sans fichiers : jamais exposé dans la bibliothèque.
    rejected = inline_artifact.model_copy(
        update={
            "report_id": "report_20261218_090000_2222bbbb",
            "validation_passed": False,
            "export_status": "skipped",
        }
    )
    assert collect_reports(settings, workflow_result={"report": rejected}) == []

    # 3) Fichiers exportés sur disque + artefact de session : statuts fusionnés.
    disk_id = "report_20261217_120000_aaaa1111"
    _write(reports_dir / f"{disk_id}.md", _FR_REPORT)
    _write(reports_dir / f"{disk_id}.pdf", b"%PDF-1.4 disk")
    disk_artifact = inline_artifact.model_copy(
        update={
            "report_id": disk_id,
            "title": "Titre artefact",
            "language": "fr",
            "markdown": "# Titre artefact\n\nContenu en mémoire.",
            "markdown_path": str(reports_dir / f"{disk_id}.md"),
            "pdf_path": str(reports_dir / f"{disk_id}.pdf"),
            "validation_passed": True,
            "export_status": "complete",
            "export_errors": [],
            "cited_source_ids": ["S2"],
        }
    )
    merged = collect_reports(settings, workflow_result={"report": disk_artifact})
    assert len(merged) == 1
    item = merged[0]
    assert item.from_session is True
    assert item.title == "Titre artefact"
    assert item.language == "FR"
    # Le Markdown en mémoire est prioritaire sur le fichier pour l'aperçu.
    assert item.markdown_text() == (disk_artifact.markdown, None)
    assert item.markdown_file_name() == f"{disk_id}.md"
    assert item.pdf_bytes()[0] == b"%PDF-1.4 disk"
    assert item.validation_passed is True
    assert item.export_status == "complete"
    assert item.cited_source_ids == ("S2",)
    assert item.export_errors == ()


# ---------------------------------------------------------------------------
# Page Reports : bibliothèque locale, aperçu, téléchargements disponibles
# ---------------------------------------------------------------------------


def test_reports_page_lists_files_previews_selected_and_disables_missing_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _report_settings(tmp_path)
    reports_dir = settings.report_output_path
    _write(reports_dir / "report_20261217_120000_aaaa1111.md", _FR_REPORT)
    _write(reports_dir / "report_20261217_120000_aaaa1111.pdf", b"%PDF-1.4 fake")
    _write(reports_dir / "report_20261216_093000_bbbb2222.md", _EN_REPORT)

    def fake_get_settings() -> Settings:
        return settings

    fake_get_settings.cache_clear = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setattr(config, "get_settings", fake_get_settings)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    at.radio(key="nav_page").set_value("Reports").run()
    assert not at.exception, [str(e.value) for e in at.exception]

    report_radio = at.radio(key="report_list")
    assert list(report_radio.options) == [
        "17 Dec 2026 · 12:00 UTC · FR · File available\n"
        "Mon_Portefeuille_v2.json\nAvertissement.",
        "16 Dec 2026 · 09:30 UTC · EN · File available\n"
        "uploaded.json\nNo external sources were used in this report.",
    ]
    assert report_radio.value == "report_20261217_120000_aaaa1111"

    html = "\n".join(item.value for item in at.html)
    markdown = "\n".join(item.value for item in at.markdown)
    assert "Report library" in html
    assert "2 report(s) · newest first" in html
    assert "Report preview" in html
    assert "Analyse de portefeuille" in html
    assert "17 Dec 2026 · 12:00 UTC" in html
    assert "Mon_Portefeuille_v2.json" in html
    assert "Sources cited: [S2], [S1]" in html
    assert "### Sources externes" in markdown
    assert "Validation" not in html.split("Report preview", 1)[1].split(
        "Sources cited", 1
    )[0]
    download_keys = {str(d.key): d for d in at.get("download_button")}
    assert "download-md-report_20261217_120000_aaaa1111" in download_keys
    assert "download-pdf-report_20261217_120000_aaaa1111" in download_keys
    assert not getattr(download_keys["download-pdf-report_20261217_120000_aaaa1111"], "disabled", False)
    assert "PDF unavailable" not in [b.label for b in at.button]

    # Sélection du rapport anglais sans PDF : Markdown disponible, PDF désactivé.
    at.radio(key="report_list").set_value(
        "report_20261216_093000_bbbb2222"
    ).run()
    assert not at.exception
    html = "\n".join(item.value for item in at.html)
    markdown = "\n".join(item.value for item in at.markdown)
    assert "Portfolio Analysis Report" in html
    assert "16 Dec 2026 · 09:30 UTC" in html
    assert "uploaded.json" in html
    assert "No external sources are cited in this report." in html
    assert "### External sources" in markdown
    download_labels = [d.label for d in at.get("download_button")]
    assert "Download Markdown" in download_labels
    assert "Download PDF" not in download_labels
    unavailable = [b for b in at.button if b.label == "PDF unavailable"]
    assert len(unavailable) == 1 and unavailable[0].disabled is True
    assert (
        "download-md-report_20261216_093000_bbbb2222"
        in {str(d.key) for d in at.get("download_button")}
    )


# ---------------------------------------------------------------------------
# Design system : palette exacte, états de chargement, statuts de rapports
# ---------------------------------------------------------------------------


def test_theme_palette_tokens_match_brief_palette() -> None:
    expected = {
        "BG": "#FAF8F5",
        "SURFACE": "#FFFFFF",
        "PRIMARY": "#F26A3D",
        "ACCENT": "#E9A23B",
        "ORANGE": "#F26A3D",
        "SUCCESS": "#239B72",
        "DANGER": "#D95757",
        "TEXT": "#242424",
        "TEXT_SECONDARY": "#85817C",
        "BORDER": "#ECE4DA",
    }
    for name, value in expected.items():
        assert getattr(theme, name) == value
    for css_var in (
        "--pa-bg: #FAF8F5;",
        "--pa-surface: #FFFFFF;",
        "--pa-primary: #F26A3D;",
        "--pa-accent: #E9A23B;",
        "--pa-orange: #F26A3D;",
        "--pa-success: #239B72;",
        "--pa-danger: #D95757;",
        "--pa-text: #242424;",
        "--pa-text-secondary: #85817C;",
        "--pa-border: #ECE4DA;",
    ):
        assert css_var in theme.GLOBAL_CSS
    assert "gradient" not in theme.GLOBAL_CSS.lower()
    assert "backdrop-filter" not in theme.GLOBAL_CSS
    assert ".pa-brand-sub" in theme.GLOBAL_CSS
    assert ".pa-loading-spinner" in theme.GLOBAL_CSS
    assert "@media (prefers-reduced-motion: reduce)" in theme.GLOBAL_CSS


def test_theme_matches_investstocks_layout_rules() -> None:
    css = theme.GLOBAL_CSS
    # Barre latérale blanche ≈ 17 % de la largeur desktop, pinned bottom block.
    assert 'section[data-testid="stSidebar"]:not([data-collapsed="true"])' in css
    assert "width: clamp(236px, 17vw, 320px) !important;" in css
    assert ".st-key-sidebar_bottom" in css
    # Titres 30–36 px, sections 18–22 px, KPI 28–32 px.
    assert "h1.pa-page-title {\n  font-size: 32px;" in css
    assert ".pa-section-title {\n  font-size: 20px;" in css
    assert ".pa-kpi-value {\n  font-size: 30px;" in css
    # Boutons primaires corail/action, secondaires blancs bordés.
    assert "background: var(--pa-action);\n  border: 1px solid var(--pa-action);" in css
    assert "background: var(--pa-surface);\n  border: 1px solid var(--pa-border-strong);" in css
    # Badges de secteur arrondis.
    assert ".pa-tag" in css


def test_loading_state_html_escapes_and_announces_status() -> None:
    from ui.components import loading_state_html

    markup = loading_state_html("Starting <graph> & agents…")
    assert 'role="status"' in markup
    assert 'aria-live="polite"' in markup
    assert "pa-loading-spinner" in markup
    assert "Starting &lt;graph&gt; &amp; agents…" in markup


def test_report_status_and_content_preview_are_truthful() -> None:
    from ui.reports_lib import LibraryReport
    from ui.views.reports import _content_preview, _option_label, report_status

    in_memory = LibraryReport(
        report_id="report_20261217_120000_aaaa1111",
        generated_at=datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc),
        language="FR",
        portfolio_name="Mon_Portefeuille_v2.json",
        markdown_inline=(
            "# Titre\n\n**Généré le:** 2026-12-17 12:00 UTC | **Langue:** FR\n\n"
            "## 1. Synthèse\n\n> La concentration du portefeuille reste élevée.\n"
        ),
        validation_passed=True,
        export_status="complete",
    )
    assert report_status(in_memory) == ("Validated", "ok")
    assert _content_preview(in_memory) == "La concentration du portefeuille reste élevée."
    assert _option_label(in_memory, _content_preview(in_memory)) == (
        "17 Dec 2026 · 12:00 UTC · FR · Validated\n"
        "Mon_Portefeuille_v2.json\n"
        "La concentration du portefeuille reste élevée."
    )
    rejected = LibraryReport(report_id="r1", validation_passed=False, export_status="failed")
    assert report_status(rejected) == ("Validation failed", "danger")
    partial = LibraryReport(report_id="r2", validation_passed=True, export_status="partial")
    assert report_status(partial) == ("Validated · Export incomplete", "warn")
    disk_only = LibraryReport(report_id="r3", markdown_path=Path("report_x.md"))
    assert report_status(disk_only) == ("File available", "ok")
    pdf_only = LibraryReport(report_id="r4", pdf_path=Path("report_x.pdf"))
    assert report_status(pdf_only) == ("PDF only", "warn")
    assert report_status(LibraryReport(report_id="r5")) == ("Unavailable", "danger")
    assert _content_preview(LibraryReport(report_id="r6")) == "No content preview available."
