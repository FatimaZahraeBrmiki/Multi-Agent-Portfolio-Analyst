"""Exécute le workflow multi-agents en ligne de commande, sans interface web.

Exemples :
    .venv/Scripts/python.exe scripts/run_workflow.py
    .venv/Scripts/python.exe scripts/run_workflow.py --no-search
    .venv/Scripts/python.exe scripts/run_workflow.py --portfolio data/sample_portfolio.json --language en

Codes de sortie : 0 si un rapport a été produit (statut ``completed`` ou
``partial``), 1 si l'exécution a échoué, 2 en cas d'erreur de configuration
ou d'arguments.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ConfigurationError, get_settings  # noqa: E402
from graph.state import DEFAULT_USER_REQUEST  # noqa: E402
from graph.workflow import create_default_workflow  # noqa: E402

_CUMULATIVE_KEYS = frozenset({"trace", "errors", "supervisor_history"})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Système multi-agents LangGraph d'analyse de portefeuille "
            "(LLM Google Gemini + recherche Tavily optionnelle)."
        )
    )
    parser.add_argument(
        "--portfolio",
        default="data/sample_portfolio.json",
        help="Fichier JSON du portefeuille (défaut : data/sample_portfolio.json).",
    )
    parser.add_argument(
        "--language",
        choices=("fr", "en"),
        default=None,
        help="Langue du rapport (défaut : REPORT_LANGUAGE, sinon fr).",
    )
    parser.add_argument(
        "--no-search",
        action="store_true",
        help="Désactive la recherche web Tavily (mode portefeuille seul).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Budget d'étapes du Supervisor (défaut : MAX_SUPERVISOR_STEPS).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Dossier de sortie des rapports MD/PDF (défaut : REPORT_OUTPUT_DIR).",
    )
    parser.add_argument(
        "--request",
        default=None,
        help="Consigne utilisateur transmise au Supervisor.",
    )
    return parser


def _run_stream(workflow: Any, args: argparse.Namespace) -> dict[str, Any]:
    """Itère sur le graphe, imprime la trace et agrège les champs finaux."""
    fields: dict[str, Any] = {}
    errors: list[str] = []
    for update in workflow.stream(
        args.portfolio,
        search_enabled=not args.no_search,
        language=args.language,
        max_steps=args.max_steps,
        output_dir=args.output_dir,
        user_request=(
            args.request if args.request is not None else DEFAULT_USER_REQUEST
        ),
        portfolio_label=args.portfolio,
    ):
        if not isinstance(update, dict):
            continue
        for node_update in update.values():
            if not isinstance(node_update, dict):
                continue
            for event in node_update.get("trace") or []:
                print(
                    f"[étape {event.step}] {event.node} : {event.summary}",
                    flush=True,
                )
            if node_update.get("errors"):
                errors.extend(str(item) for item in node_update["errors"])
            for key, value in node_update.items():
                if key in _CUMULATIVE_KEYS:
                    continue
                fields[key] = value
    if errors:
        fields["errors"] = errors
    return fields


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    portfolio_path = Path(args.portfolio)
    if not portfolio_path.is_absolute():
        candidate = Path.cwd() / portfolio_path
        if not candidate.exists():
            candidate = PROJECT_ROOT / portfolio_path
        portfolio_path = candidate

    settings = get_settings()
    if not settings.has_gemini_api_key:
        print(
            "Erreur de configuration : clé Gemini absente. Renseignez "
            "GEMINI_API_KEY dans .env (clé gratuite : "
            "https://aistudio.google.com/apikey).",
            file=sys.stderr,
        )
        return 2

    try:
        workflow = create_default_workflow(
            settings,
            search_enabled=not args.no_search,
            language=args.language,
            max_steps=args.max_steps,
            output_dir=args.output_dir,
        )
    except (ConfigurationError, ValueError) as exc:
        print(f"Erreur de configuration : {exc}", file=sys.stderr)
        return 2

    mode = "portefeuille seul (sans recherche)" if args.no_search else "avec recherche Tavily"
    print(f"Portefeuille : {portfolio_path}")
    print(f"Mode : {mode} | Langue : {args.language or settings.report_language}")
    print("--- Trace du graphe ---", flush=True)
    try:
        fields = _run_stream(workflow, args)
    except ConfigurationError as exc:
        print(f"Erreur de configuration : {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - message lisible en CLI
        print(f"Erreur inattendue : {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    status = str(fields.get("status") or "failed")
    summary = str(fields.get("final_summary") or "Aucun résumé final disponible.")
    print("--- Résultat ---")
    print(f"Statut : {status}")
    print(summary)

    portfolio = fields.get("portfolio")
    if portfolio is not None:
        print(
            f"Portefeuille : {portfolio.valid_rows}/{portfolio.total_rows} ligne(s) "
            f"valide(s), coût d'acquisition {portfolio.total_invested:.2f}"
        )

    report = fields.get("report")
    if report is not None:
        print(
            f"Rapport : {report.report_id} | validation : "
            f"{'OK' if report.validation_passed else 'ÉCHEC'} | "
            f"export : {report.export_status}"
        )
        if report.markdown_path:
            print(f"Markdown : {report.markdown_path}")
        if report.pdf_path:
            print(f"PDF : {report.pdf_path}")
        if report.cited_source_ids:
            print(
                "Sources externes citées : " + ", ".join(report.cited_source_ids)
            )

    errors = fields.get("errors") or []
    if errors:
        print(f"Incidents journalisés ({len(errors)}) :")
        for error in errors:
            print(f"- {error}")

    return 0 if status in ("completed", "partial") else 1


if __name__ == "__main__":
    raise SystemExit(main())
