"""Vérifie la configuration et teste les intégrations distantes disponibles.

Usage :
    .venv/Scripts/python.exe scripts/check_setup.py

Une intégration sans clé est signalée comme ignorée. Une intégration
configurée mais en échec fait retourner le code de sortie 1.
"""

from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ENV_FILE, Settings, get_settings  # noqa: E402
from services.llm_service import build_chat_model  # noqa: E402
from tools.tavily_tool import build_tavily_tool  # noqa: E402


def _response_text(response: object) -> str:
    """Extrait le texte d'une réponse LangChain, quel que soit le format."""
    text = getattr(response, "text", None)
    if isinstance(text, str):
        return text.strip()
    if callable(text):
        # Compatibilité avec d'anciens objets réponse dont .text() est une méthode.
        text = text()
        if isinstance(text, str):
            return text.strip()

    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts).strip()
    return str(content).strip()


def check_gemini(settings: Settings) -> str:
    """Envoie une requête minimale à Gemini et retourne un résumé."""
    llm = build_chat_model(settings)
    response = llm.invoke("Réponds uniquement par le mot OK.")
    text = _response_text(response)
    if not text:
        raise RuntimeError("Gemini a retourné une réponse vide.")
    return text[:80]


def check_tavily(settings: Settings) -> str:
    """Exécute une recherche Tavily minimale et retourne un résumé."""
    tavily_tool = build_tavily_tool(settings)
    result = tavily_tool.invoke(
        {
            "query": "actualités marchés financiers",
            "topic": "news",
            "time_range": "week",
        }
    )
    if isinstance(result, dict):
        results = result.get("results", [])
    elif isinstance(result, list):
        results = result
    else:
        results = []
    if not results:
        raise RuntimeError("Tavily n'a retourné aucun résultat exploitable.")
    return f"{len(results)} résultat(s) reçu(s)"


def main() -> int:
    settings = get_settings()
    print("=== Vérification de la configuration ===")
    print(f".env : {'présent' if ENV_FILE.exists() else 'absent'} ({ENV_FILE})")
    print(
        "Gemini : "
        f"{'clé détectée' if settings.has_gemini_api_key else 'clé absente'} "
        f"(modèle={settings.gemini_model})"
    )
    print(
        "Tavily : "
        f"{'clé détectée' if settings.has_tavily_api_key else 'clé absente'} "
        f"(max_results={settings.tavily_max_results}, "
        f"search_depth={settings.tavily_search_depth})"
    )

    failures = 0
    tested = 0

    if settings.has_gemini_api_key:
        tested += 1
        try:
            detail = check_gemini(settings)
            print(f"[OK] Gemini : réponse reçue -> {detail!r}")
        except Exception as exc:  # noqa: BLE001 - diagnostic lisible pour l'utilisateur
            failures += 1
            detail = str(exc).replace("\n", " ")[:300]
            print(f"[ECHEC] Gemini : {type(exc).__name__} - {detail}")
    else:
        print("[IGNORÉ] Gemini : renseignez GEMINI_API_KEY dans .env.")

    if settings.has_tavily_api_key:
        tested += 1
        try:
            detail = check_tavily(settings)
            print(f"[OK] Tavily : {detail}")
        except Exception as exc:  # noqa: BLE001 - diagnostic lisible pour l'utilisateur
            failures += 1
            detail = str(exc).replace("\n", " ")[:300]
            print(f"[ECHEC] Tavily : {type(exc).__name__} - {detail}")
    else:
        print("[IGNORÉ] Tavily : renseignez TAVILY_API_KEY dans .env.")

    if failures:
        print(f"\nRésultat : {failures} intégration(s) configurée(s) en échec.")
        return 1
    if tested == 0:
        print("\nRésultat : aucune intégration distante testée (clés absentes).")
        return 0
    print(f"\nRésultat : {tested} intégration(s) configurée(s) opérationnelle(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
