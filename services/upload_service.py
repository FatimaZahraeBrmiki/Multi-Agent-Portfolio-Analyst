"""Enregistrement temporaire sécurisé des portefeuilles importés depuis l'UI."""

from __future__ import annotations

import re
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from tools.portfolio_tools import DEFAULT_MAX_FILE_SIZE_MB

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_FILENAME_LENGTH = 120


class UploadError(ValueError):
    """Erreur d'import d'un fichier, avec un code stable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class SavedUpload:
    """Fichier importé écrit dans un dossier temporaire dédié."""

    path: Path
    display_name: str
    size_bytes: int


def sanitize_upload_filename(filename: str | None) -> str:
    """Retourne un nom de fichier JSON sûr, sans chemin ni traversée possible."""
    raw = "" if filename is None else str(filename)
    base = raw.replace("\\", "/").rsplit("/", 1)[-1].strip()
    cleaned = _UNSAFE_FILENAME_CHARS.sub("_", base).strip()
    if cleaned.lower().endswith(".json"):
        stem = cleaned[:-5].strip("._") or "portfolio"
    else:
        stem = cleaned.strip("._") or "portfolio"

    max_stem = _MAX_FILENAME_LENGTH - 5  # place pour ".json"
    if len(stem) > max_stem:
        stem = stem[:max_stem].rstrip("._") or "portfolio"
    return f"{stem}.json"


@contextmanager
def saved_uploaded_portfolio(
    content: bytes | bytearray | memoryview | None,
    filename: str | None,
    *,
    max_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
) -> Iterator[SavedUpload]:
    """Écrit le contenu importé dans un dossier temporaire puis le supprime.

    Contrôles : contenu présent, non vide, taille maximale, nom assaini. Le
    dossier temporaire est toujours supprimé à la sortie du contexte, même en
    cas d'erreur. La validation JSON/métier reste assurée par le Read
    Portfolio Agent.
    """
    if max_size_mb <= 0:
        raise ValueError("max_size_mb doit être strictement positif.")
    if content is None:
        raise UploadError("empty_upload", "Aucun contenu de fichier fourni.")
    data = bytes(content)
    if not data:
        raise UploadError("empty_file", "Le fichier importé est vide.")
    max_bytes = int(max_size_mb * 1024 * 1024)
    if len(data) > max_bytes:
        raise UploadError(
            "file_too_large",
            f"Fichier trop volumineux ({len(data)} octets ; maximum {max_bytes} octets).",
        )

    display_name = sanitize_upload_filename(filename)
    temp_dir = Path(tempfile.mkdtemp(prefix="portfolio_upload_"))
    target = temp_dir / display_name
    try:
        try:
            target.write_bytes(data)
        except OSError as exc:
            raise UploadError(
                "write_failed",
                f"Impossible d'enregistrer temporairement le fichier importé : {exc}",
            ) from exc
        yield SavedUpload(
            path=target, display_name=display_name, size_bytes=len(data)
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
