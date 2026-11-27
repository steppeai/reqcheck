"""Командная строка: python agent.py <файл требований> <файл отчёта>."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from . import __version__
from .config import ConfigError, ask_for_key, resolve_settings
from .llm import LLMError
from .loader import DocumentError, load_document
from .htmlreport import to_html
from .report import render
from .service import as_json, run_check


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent.py",
        description="ИИ-агент статической проверки требований по ISO/IEC/IEEE 29148 и IEEE 830.",
    )
    parser.add_argument("requirements", help="путь к документу с требованиями (PDF, MD, TXT, DOCX)")
    parser.add_argument("report", help="путь к файлу отчёта: .md — Markdown, .html — страница с переходами")
    parser.add_argument("--provider", choices=["deepseek", "gemini", "openai", "anthropic", "ollama"],
                        help="использовать только этого провайдера (по умолчанию — все, чьи ключи есть в .env)")
    parser.add_argument("--model", metavar="СПИСОК",
                        help="сильные модели для итога отчёта: через запятую по убыванию приоритета "
                             "(по умолчанию — из .env)")
    parser.add_argument("--bulk-model", metavar="СПИСОК",
                        help="быстрые модели для анализа: нарезка, проверка требований и набора, "
                             "самопроверка (по умолчанию — как --model)")
    parser.add_argument("--batch-size", type=int,
                        help="сколько требований проверять за один запрос (по умолчанию 3; "
                             "для бесплатного Gemini — 8, чтобы уложиться в дневной лимит запросов)")
    parser.add_argument("--concurrency", type=int,
                        help="сколько запросов к моделям идёт одновременно (по умолчанию 64)")
    parser.add_argument("--ensemble", type=int,
                        help="2 — противоречия дополнительно ищет вторая, сильная модель (по умолчанию 1)")
    parser.add_argument("--html", metavar="ФАЙЛ", help="дополнительно сохранить отчёт как HTML-страницу")
    parser.add_argument("--json", metavar="ФАЙЛ", help="дополнительно сохранить результат в JSON")
    parser.add_argument("--no-review", action="store_true", help="пропустить шаг самопроверки замечаний")
    parser.add_argument("--no-cache", action="store_true", help="не использовать кэш ответов модели")
    parser.add_argument("--quiet", action="store_true", help="не печатать ход работы")
    parser.add_argument("--version", action="version", version=f"reqcheck {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)

    def log(message: str) -> None:
        if not args.quiet:
            print(message, file=sys.stderr, flush=True)

    try:
        doc = load_document(args.requirements)
        try:
            settings = resolve_settings(args.provider, args.model, args.bulk_model)
        except ConfigError:
            if not ask_for_key():
                raise
            settings = resolve_settings(args.provider, args.model, args.bulk_model)
    except (DocumentError, ConfigError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2

    if args.concurrency:
        settings.concurrency = max(1, args.concurrency)
    if args.ensemble:
        settings.ensemble = max(1, args.ensemble)

    try:
        result, passport = run_check(
            doc,
            settings,
            batch_size=args.batch_size,
            review=not args.no_review,
            cache_dir=None if args.no_cache else Path.cwd() / ".reqcheck_cache",
            command="python agent.py " + " ".join(shlex.quote(a) for a in argv),
            log=log,
        )
    except LLMError as exc:
        print(f"Ошибка модели: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Прервано. Повторный запуск продолжит с уже полученных ответов (кэш).", file=sys.stderr)
        return 130

    report_path = Path(args.report)
    markdown = render(result, passport)
    title = f"Отчёт о проверке требований — {result.doc.title}"
    as_page = report_path.suffix.lower() in {".html", ".htm"}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(to_html(markdown, title) if as_page else markdown, encoding="utf-8")
    if args.html:
        html_path = Path(args.html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(to_html(markdown, title), encoding="utf-8")
    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(as_json(result, passport), ensure_ascii=False, indent=2), encoding="utf-8")

    findings = result.findings
    critical = sum(1 for f in findings if f.severity == "critical")
    log(f"Готово: требований — {len(result.requirements)}, нарушений — {len(findings)} "
        f"(критичных — {critical}). Отчёт: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
