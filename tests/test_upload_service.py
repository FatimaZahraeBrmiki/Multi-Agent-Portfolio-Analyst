"""Tests du service d'import sécurisé des fichiers de portefeuille (Phase 5)."""

from __future__ import annotations

from pathlib import Path

import pytest

from services.upload_service import (
    UploadError,
    sanitize_upload_filename,
    saved_uploaded_portfolio,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("portfolio.json", "portfolio.json"),
        ("mon_portefeuille.JSON", "mon_portefeuille.json"),
        ("C:\\Users\\user\\Documents\\portefeuille.json", "portefeuille.json"),
        ("../../etc/passwd", "passwd.json"),
        ("..\\..\\secret.json", "secret.json"),
        ("sous/dossier/positions.json", "positions.json"),
        ("portefeuille final (v2).json", "portefeuille_final_v2.json"),
        ("sans_extension", "sans_extension.json"),
        ("", "portfolio.json"),
        (None, "portfolio.json"),
        ("...", "portfolio.json"),
        ("   ", "portfolio.json"),
        ("éàü.json", "portfolio.json"),
        (".cache.json", "cache.json"),
    ],
)
def test_sanitize_upload_filename_returns_safe_json_name(
    raw: str | None, expected: str
) -> None:
    cleaned = sanitize_upload_filename(raw)
    assert cleaned == expected
    assert "/" not in cleaned and "\\" not in cleaned
    assert cleaned.lower().endswith(".json")


def test_sanitize_upload_filename_bounds_length() -> None:
    cleaned = sanitize_upload_filename("a" * 400 + ".json")
    assert len(cleaned) <= 120
    assert cleaned.endswith(".json")


def test_saved_uploaded_portfolio_writes_and_cleans_temp_directory() -> None:
    content = b'[{"symbol": "AAPL"}]'

    with saved_uploaded_portfolio(content, "..\\..\\mon portefeuille.json") as saved:
        assert saved.display_name == "mon_portefeuille.json"
        # (espaces remplacés par des underscores, chemin retiré)
        assert saved.size_bytes == len(content)
        assert saved.path.name == "mon_portefeuille.json"
        assert saved.path.is_file()
        assert saved.path.read_bytes() == content
        temp_dir = saved.path.parent
        # Le fichier réel est bien dans un dossier temporaire dédié.
        assert temp_dir != Path.cwd()
        assert saved.path.resolve().parent == temp_dir.resolve()

    assert not temp_dir.exists()
    assert not saved.path.exists()


def test_saved_uploaded_portfolio_cleans_up_on_error() -> None:
    captured: list[Path] = []
    with pytest.raises(RuntimeError, match="panne"):
        with saved_uploaded_portfolio(b"[]", "p.json") as saved:
            captured.append(saved.path.parent)
            raise RuntimeError("panne")
    assert not captured[0].exists()


def test_saved_uploaded_portfolio_rejects_invalid_payloads() -> None:
    with pytest.raises(UploadError) as exc_info:
        with saved_uploaded_portfolio(None, "p.json"):
            pass
    assert exc_info.value.code == "empty_upload"

    with pytest.raises(UploadError) as exc_info:
        with saved_uploaded_portfolio(b"", "p.json"):
            pass
    assert exc_info.value.code == "empty_file"

    with pytest.raises(UploadError) as exc_info:
        with saved_uploaded_portfolio(b"x" * 2048, "p.json", max_size_mb=1 / 1024):
            pass
    assert exc_info.value.code == "file_too_large"

    with pytest.raises(ValueError):
        with saved_uploaded_portfolio(b"[]", "p.json", max_size_mb=0):
            pass
