"""Общий сценарий прогона для командной строки и веб-интерфейса."""

from __future__ import annotations

import dataclasses
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import __version__
from .config import PROVIDER_LABELS, REPO_ROOT, Settings
from .criteria import BY_CODE, KINDS, SET_FINDING_TYPES, SEVERITY_LABEL
from .llm import LLMClient
from .loader import Document
from .pipeline import Agent, Result

STEPS = {"segment": "нарезка", "evaluate": "требования", "set": "набор",
         "second": "набор (второе мнение)", "challenge": "оппонент", "audit": "самопроверка", "verdict": "итог"}


def agent_version() -> str:
    try:
        described = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "describe", "--tags", "--always", "--dirty"],
            capture_output=True, text=True, timeout=10,
        )
        if described.returncode == 0 and described.stdout.strip():
            return f"reqcheck {__version__}, git: `{described.stdout.strip()}`"
    except (OSError, subprocess.SubprocessError):
        pass
    return f"reqcheck {__version__} (git-коммит не определён: в репозитории нет коммитов)"


def run_check(
    doc: Document,
    settings: Settings,
    *,
    batch_size: int | None = None,
    review: bool = True,
    cache_dir: Path | None = None,
    command: str = "",
    log: Callable[[str], None] | None = None,
    emit: Callable[[dict], None] | None = None,
) -> tuple[Result, dict]:
    """Прогоняет агента по документу и возвращает результат вместе с паспортом прогона."""
    log = log or (lambda message: None)
    strong = sum(1 for e in settings.endpoints if not e.lite) or 1
    ensemble = min(settings.ensemble, strong + 1)
    analysts = settings.bulk or settings.endpoints
    # бесплатный Gemini ограничен числом запросов в сутки — для него экономный режим:
    # крупные пакеты и меньше одновременных запросов (около 20 запросов на документ)
    economy = analysts[0].provider == "gemini"
    batch_size = batch_size or (8 if economy else 3)
    if economy:
        settings.concurrency = min(settings.concurrency, 5)

    log(f"Документ: {doc.path} — «{doc.title}», строк: {len(doc.lines)}")
    log(f"Модели анализа (нарезка, требования, набор, самопроверка): {settings.bulk_chain}")
    log(f"Модели итога: {settings.chain}")
    llm = LLMClient(settings, cache_dir=cache_dir, log=log, emit=emit)
    agent = Agent(
        llm,
        doc,
        batch_size=batch_size,
        review=review,
        concurrency=settings.concurrency,
        ensemble=ensemble,
        ensemble_wait=settings.ensemble_wait,
        economy=economy,
        log=log,
        emit=emit,
    )
    result = agent.run()

    stats = llm.stats
    providers = {e.model: PROVIDER_LABELS.get(e.provider, e.provider) for e in settings.endpoints + settings.bulk}
    used = []
    for name, by_step in llm.used_models():
        detail = ", ".join(f"{STEPS.get(tag, tag)} — {count}" for tag, count in sorted(
            by_step.items(), key=lambda kv: list(STEPS).index(kv[0]) if kv[0] in STEPS else 9))
        version = llm.version_of(name)
        version = f", версия по ответу API `{version}`" if version and version != name else ""
        used.append(f"`{name}` ({providers.get(name, '')}{version}; ответов: {detail})")
    calls = f"{stats.calls} запросов"
    if stats.cached:
        calls += f" + {stats.cached} ответов из кэша"
    calls += f"; токены: {stats.input_tokens} на входе, {stats.output_tokens} на выходе"
    if stats.failures or stats.hedges:
        calls += f"; переключений между моделями: {stats.failures}, дублирующих запросов: {stats.hedges}"
    passport = {
        "date": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z"),
        "model": "; ".join(used) or "—",
        "chain": f"анализ (нарезка, требования, набор, самопроверка): {settings.bulk_chain}; "
                 f"итог: {settings.chain}; temperature = {settings.temperature:g}; параллельных запросов — "
                 f"до {settings.concurrency}; требований в запросе — {batch_size}; "
                 f"моделей в поиске противоречий — {ensemble}"
                 + ("; экономный режим для моделей с суточным лимитом запросов" if economy else ""),
        "version": agent_version(),
        "calls": calls,
        "command": command,
    }
    return result, passport


def as_json(result: Result, passport: dict) -> dict:
    return {
        "passport": {**passport, "document": result.doc.title, "file": result.doc.path.name,
                     "sha256": result.doc.sha256, "seconds": round(result.seconds, 1)},
        "requirements": [dataclasses.asdict(r) for r in result.requirements],
        "set_criteria": result.set_criteria,
        "set_findings": [dataclasses.asdict(f) for f in result.set_findings],
        "placeholders": result.placeholders,
        "dropped": [dataclasses.asdict(f) for f in result.dropped],
        "verdict": result.verdict,
        "notes": result.notes,
    }


def dictionaries() -> dict:
    """Справочники для показа результата: названия критериев, типов и уровней."""
    return {
        "criteria": {code: {"name": c.name, "short": c.short, "source": c.source} for code, c in BY_CODE.items()},
        "kinds": KINDS,
        "types": SET_FINDING_TYPES,
        "severity": SEVERITY_LABEL,
    }
