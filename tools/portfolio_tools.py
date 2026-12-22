"""Outils de lecture sécurisée du fichier de portefeuille JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_MAX_FILE_SIZE_MB = 2.0


class PortfolioReadError(RuntimeError):
    """Erreur de lecture du fichier JSON, avec un code stable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def load_portfolio_json(
    path: str | Path,
    *,
    max_file_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
) -> list[Any]:
    """Lit un fichier JSON de portefeuille et retourne la liste brute.

    Contrôles effectués : chemin fourni, existence, fichier régulier, taille
    maximale, encodage UTF-8 (BOM accepté), JSON valide, liste à la racine.
    La validation métier de chaque ligne est déléguée à ``portfolio_service``.
    """
    if path is None or (isinstance(path, str) and not path.strip()):
        raise PortfolioReadError("invalid_path", "Aucun chemin de fichier fourni.")

    try:
        file_path = Path(path).expanduser()
    except (TypeError, ValueError) as exc:
        raise PortfolioReadError("invalid_path", "Chemin de fichier invalide.") from exc

    if not file_path.exists():
        raise PortfolioReadError(
            "file_not_found", f"Fichier introuvable : {file_path}"
        )
    if not file_path.is_file():
        raise PortfolioReadError(
            "not_a_file", f"Le chemin indiqué n'est pas un fichier : {file_path}"
        )

    max_bytes = int(max_file_size_mb * 1024 * 1024)
    try:
        size = file_path.stat().st_size
    except OSError as exc:
        raise PortfolioReadError(
            "file_unreadable", f"Impossible d'accéder au fichier : {file_path} ({exc})"
        ) from exc
    if size == 0:
        raise PortfolioReadError("empty_file", "Le fichier JSON est vide.")
    if size > max_bytes:
        raise PortfolioReadError(
            "file_too_large",
            f"Fichier trop volumineux ({size} octets ; maximum {max_bytes} octets).",
        )

    try:
        raw_text = file_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PortfolioReadError(
            "invalid_encoding", "Le fichier doit être encodé en UTF-8."
        ) from exc
    except OSError as exc:
        raise PortfolioReadError(
            "file_unreadable", f"Lecture impossible : {file_path} ({exc})"
        ) from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise PortfolioReadError(
            "invalid_json",
            f"JSON invalide (ligne {exc.lineno}, colonne {exc.colno}) : {exc.msg}",
        ) from exc

    if not isinstance(data, list):
        raise PortfolioReadError(
            "invalid_structure",
            "La racine du fichier JSON doit être une liste de positions.",
        )
    return data


def summarize_raw_rows(raw_rows: list[Any]) -> str:
    """Résumé court et sûr du contenu brut, utile pour les diagnostics."""
    if not raw_rows:
        return "liste vide"
    return f"{len(raw_rows)} entrée(s) brute(s)"
