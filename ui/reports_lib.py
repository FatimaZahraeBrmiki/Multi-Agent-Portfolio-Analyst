"""Bibliothèque locale des rapports exportés (Markdown / PDF).

Les rapports sont lus dans ``settings.report_output_path`` ; l'artefact de la
dernière exécution (session) est fusionné par identifiant de rapport pour
exposer les statuts de validation et d'export ainsi que le Markdown en mémoire.
Aucune métadonnée n'est inventée : ce qui n'est pas lisible reste inconnu.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import Settings
from models.schemas import ReportArtifact

_TS_PATTERN = re.compile(
    r"\*\*(?:Généré le|Generated on):\*\*\s*(\d{4}-\d{2}-\d{2} \d{2}:\d{2}) UTC"
)
_LANGUAGE_PATTERN = re.compile(r"\*\*(?:Langue|Language):\*\*\s*([A-Za-z]+)")
_PORTFOLIO_PATTERN = re.compile(
    r"^- (?:Fichier de portefeuille|Portfolio file):\s*(.+?)\s*$", re.MULTILINE
)
_PORTFOLIO_SUFFIX_PATTERN = re.compile(
    r"\s+\((?:Date d'analyse|Analysis date)[^)]*\)\.?\s*$", re.IGNORECASE
)
_FILENAME_TS_PATTERN = re.compile(r"^report_(\d{8})_(\d{6})_")
_EXT_HEADER_PATTERN = re.compile(
    r"^### (?:Sources externes|External sources)\s*$", re.MULTILINE
)
_INT_HEADER_PATTERN = re.compile(
    r"^### (?:Sources internes|Internal sources)\s*$", re.MULTILINE
)
_SOURCE_LINE_PATTERN = re.compile(r"^- \[(S\d+)\]", re.MULTILINE)


@dataclass(frozen=True)
class LibraryReport:
    """Entrée de la bibliothèque des rapports."""

    report_id: str
    title: str = "Portfolio Analysis Report"
    generated_at: datetime | None = None
    language: str | None = None
    portfolio_name: str | None = None
    execution_id: str | None = None
    markdown_path: Path | None = None
    pdf_path: Path | None = None
    markdown_inline: str | None = None
    validation_passed: bool | None = None
    export_status: str | None = None
    export_errors: tuple[str, ...] = ()
    cited_source_ids: tuple[str, ...] = ()
    source_count: int | None = None
    from_session: bool = False

    def markdown_text(self) -> tuple[str | None, str | None]:
        """Markdown (en mémoire prioritaire, sinon fichier) et erreur éventuelle."""
        if self.markdown_inline:
            return self.markdown_inline, None
        if self.markdown_path is not None:
            try:
                return self.markdown_path.read_text(encoding="utf-8"), None
            except OSError as exc:
                return None, str(exc)
        return None, None

    def markdown_file_name(self) -> str:
        if self.markdown_path is not None:
            return self.markdown_path.name
        return f"{self.report_id}.md"

    def markdown_bytes(self) -> bytes | None:
        text, _ = self.markdown_text()
        return text.encode("utf-8") if text is not None else None

    def pdf_bytes(self) -> tuple[bytes | None, str | None, str]:
        name = (
            self.pdf_path.name if self.pdf_path is not None else f"{self.report_id}.pdf"
        )
        if self.pdf_path is None:
            return None, None, name
        try:
            return self.pdf_path.read_bytes(), None, name
        except OSError as exc:
            return None, str(exc), name


def _ensure_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _filename_timestamp(report_id: str) -> datetime | None:
    match = _FILENAME_TS_PATTERN.match(report_id)
    if not match:
        return None
    try:
        parsed = datetime.strptime(
            match.group(1) + match.group(2), "%Y%m%d%H%M%S"
        )
    except ValueError:
        return None
    return parsed.replace(tzinfo=timezone.utc)


def _parse_title(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            if title:
                return title
    return "Portfolio Analysis Report"


def _parse_generated_at(text: str, report_id: str) -> datetime | None:
    match = _TS_PATTERN.search(text)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y-%m-%d %H:%M").replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            pass
    return _filename_timestamp(report_id)


def _parse_language(text: str) -> str | None:
    match = _LANGUAGE_PATTERN.search(text)
    if not match:
        return None
    value = match.group(1).strip().upper()
    return value or None


def _parse_portfolio(text: str) -> str | None:
    match = _PORTFOLIO_PATTERN.search(text)
    if not match:
        return None
    value = _PORTFOLIO_SUFFIX_PATTERN.sub("", match.group(1).strip()).strip()
    return value or None


def _parse_external_sources(text: str) -> tuple[tuple[str, ...], int | None]:
    header = _EXT_HEADER_PATTERN.search(text)
    if not header:
        return (), None
    start = header.end()
    internal = _INT_HEADER_PATTERN.search(text, start)
    section = text[start : internal.start() if internal else len(text)]
    ids: list[str] = []
    for source_id in _SOURCE_LINE_PATTERN.findall(section):
        if source_id not in ids:
            ids.append(source_id)
    return tuple(ids), len(ids)


def _blank_entry(report_id: str) -> dict[str, Any]:
    return {
        "report_id": report_id,
        "title": "Portfolio Analysis Report",
        "generated_at": _filename_timestamp(report_id),
        "language": None,
        "portfolio_name": None,
        "execution_id": None,
        "markdown_path": None,
        "pdf_path": None,
        "markdown_inline": None,
        "validation_passed": None,
        "export_status": None,
        "export_errors": (),
        "cited_source_ids": (),
        "source_count": None,
        "from_session": False,
    }


def _entry_from_markdown(report_id: str, md_path: Path) -> dict[str, Any]:
    data = _blank_entry(report_id)
    try:
        text = md_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    data["markdown_path"] = md_path
    if text:
        data["title"] = _parse_title(text)
        data["generated_at"] = _parse_generated_at(text, report_id)
        data["language"] = _parse_language(text)
        data["portfolio_name"] = _parse_portfolio(text)
        ids, count = _parse_external_sources(text)
        data["cited_source_ids"] = ids
        data["source_count"] = count
    return data


def collect_reports(
    settings: Settings,
    *,
    workflow_result: Any = None,
    workflow_meta: dict[str, Any] | None = None,
) -> list[LibraryReport]:
    """Liste les rapports disponibles, du plus récent au plus ancien."""
    report_dir = Path(settings.report_output_path)
    entries: dict[str, dict[str, Any]] = {}
    if report_dir.is_dir():
        for md_path in sorted(report_dir.glob("report_*.md")):
            if md_path.is_file():
                entries[md_path.stem] = _entry_from_markdown(md_path.stem, md_path)
        for pdf_path in sorted(report_dir.glob("report_*.pdf")):
            if not pdf_path.is_file():
                continue
            data = entries.setdefault(pdf_path.stem, _blank_entry(pdf_path.stem))
            data["pdf_path"] = pdf_path

    artifact: ReportArtifact | None = None
    if isinstance(workflow_result, dict):
        candidate = workflow_result.get("report")
        if isinstance(candidate, ReportArtifact):
            artifact = candidate
    if artifact is not None:
        report_id = str(artifact.report_id)
        has_files_in_library = report_id in entries
        has_markdown = bool(
            isinstance(artifact.markdown, str) and artifact.markdown.strip()
        )
        if not has_files_in_library and not (artifact.validation_passed and has_markdown):
            artifact = None

    if artifact is not None:
        report_id = str(artifact.report_id)
        base = entries.get(report_id, _blank_entry(report_id))
        data = dict(base)
        data["report_id"] = report_id
        data["title"] = artifact.title or base["title"]
        data["generated_at"] = (
            _ensure_utc(artifact.generated_at) or base["generated_at"]
        )
        if artifact.language:
            data["language"] = str(artifact.language).upper()
        md_path: Path | None = None
        if artifact.markdown_path:
            candidate_md = Path(artifact.markdown_path)
            if candidate_md.is_file():
                md_path = candidate_md
        if md_path is None:
            md_path = base["markdown_path"]
        pdf_path: Path | None = None
        if artifact.pdf_path:
            candidate_pdf = Path(artifact.pdf_path)
            if candidate_pdf.is_file():
                pdf_path = candidate_pdf
        if pdf_path is None:
            pdf_path = base["pdf_path"]
        data["markdown_path"] = md_path
        data["pdf_path"] = pdf_path
        data["markdown_inline"] = (
            artifact.markdown if has_markdown else None  # type: ignore[assignment]
        )
        data["validation_passed"] = bool(artifact.validation_passed)
        data["export_status"] = artifact.export_status
        data["export_errors"] = tuple(artifact.export_errors)
        data["cited_source_ids"] = tuple(artifact.cited_source_ids)
        data["source_count"] = len(artifact.cited_source_ids)
        if artifact.portfolio_name:
            data["portfolio_name"] = artifact.portfolio_name
        elif not data.get("portfolio_name"):
            data["portfolio_name"] = (workflow_meta or {}).get("source")
        data["execution_id"] = artifact.execution_id or (workflow_meta or {}).get(
            "execution_id"
        )
        data["from_session"] = True
        entries[report_id] = data

    reports = [LibraryReport(**data) for data in entries.values()]
    reports.sort(
        key=lambda item: (
            item.generated_at.timestamp() if item.generated_at else float("-inf"),
            item.report_id,
        ),
        reverse=True,
    )
    return reports
