"""Настройки: чтение .env и сборка пула моделей."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Две роли моделей:
#   bulk — анализ: нарезка, проверка требований, проходы по набору, самопроверка. Много параллельных
#          запросов с длинными ответами — нужна быстрая модель с сильным рассуждением;
#   deep — синтез: итог отчёта и (по желанию) второе мнение о противоречиях. Мало запросов —
#          можно позволить самую сильную, пусть и медленную, модель.
# Порядок в списке = приоритет: следующая модель подменяет предыдущую, когда та перегружена,
# упёрлась в лимит или не отвечает.
DEFAULT_MODELS = {
    # deepseek-flash при полном рассуждении отвечает в 2–3 раза быстрее deepseek-v4-pro и на проверке
    # набора находит те же дефекты, поэтому по умолчанию он первый в обеих ролях; v4-pro — подмена
    # и второе мнение (--ensemble 2). Чтобы итог писал v4-pro: LLM_MODELS=deepseek-v4-pro,deepseek-flash.
    "deepseek": {"deep": ["deepseek-flash", "deepseek-v4-pro"], "bulk": ["deepseek-flash", "deepseek-v4-pro"]},
    "openai": {"deep": ["gpt-4o-mini"], "bulk": ["gpt-4o-mini"]},
    "anthropic": {"deep": ["claude-sonnet-5-5"], "bulk": ["claude-sonnet-5-5"]},
    "gemini": {
        "deep": ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"],
        "bulk": ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"],
    },
    "ollama": {"deep": ["qwen2.5:7b"], "bulk": ["qwen2.5:7b"]},
}

PROVIDER_LABELS = {
    "deepseek": "DeepSeek API",
    "gemini": "Google Gemini API",
    "openai": "OpenAI-совместимый API",
    "anthropic": "Anthropic API",
    "ollama": "Ollama (локально)",
}


class ConfigError(Exception):
    """Нет ключа или неверные настройки."""


@dataclass(frozen=True)
class Endpoint:
    provider: str
    model: str
    api_key: str
    base_url: str

    @property
    def lite(self) -> bool:
        """Облегчённые модели — только запасной вариант, дублирующие запросы на них не уходят."""
        return "lite" in self.model.lower()


@dataclass
class Settings:
    endpoints: list[Endpoint] = field(default_factory=list)   # роль deep (синтез)
    bulk: list[Endpoint] = field(default_factory=list)        # роль bulk (анализ); пусто — как deep
    temperature: float = 0.0
    timeout: int = 300
    max_output_tokens: int = 32768
    max_retries: int = 6
    concurrency: int = 64         # сколько запросов к моделям идёт одновременно
    hedge_after: float = 150.0    # через сколько секунд тишины дублировать запрос на другую модель
    ensemble: int = 1             # сколько моделей независимо ищут противоречия (2 — со вторым мнением)
    ensemble_wait: float = 45.0   # сколько секунд ждать второе мнение после завершения остальных шагов

    @property
    def provider(self) -> str:
        return self.endpoints[0].provider

    @property
    def model(self) -> str:
        return self.endpoints[0].model

    @property
    def chain(self) -> str:
        return " → ".join(e.model for e in self.endpoints)

    @property
    def bulk_chain(self) -> str:
        return " → ".join(e.model for e in (self.bulk or self.endpoints))


def load_env(*paths: Path) -> None:
    """Подхватывает KEY=VALUE из .env, не перетирая уже заданные переменные окружения."""
    for path in paths:
        if not path.is_file():
            continue
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.removeprefix("export ").strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            elif " #" in value:
                value = value.split(" #", 1)[0].rstrip()
            if key and key not in os.environ:
                os.environ[key] = value


def _env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value or value.startswith("your_") or value.endswith("_here"):
        return ""
    return value


def _credentials(provider: str) -> tuple[str, str] | None:
    """(ключ, базовый URL) провайдера или None, если он не настроен."""
    if provider == "deepseek":
        key = _env("DEEPSEEK_API_KEY")
        base = _env("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
    elif provider == "gemini":
        key = _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY")
        base = _env("GEMINI_BASE_URL") or "https://generativelanguage.googleapis.com/v1beta"
    elif provider == "openai":
        key = _env("OPENAI_API_KEY")
        base = _env("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    elif provider == "anthropic":
        key = _env("ANTHROPIC_API_KEY")
        base = _env("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"
    elif provider == "ollama":  # OpenAI-совместимый эндпоинт без ключа
        if not (_env("OLLAMA_MODEL") or _env("OLLAMA_BASE_URL")):
            return None
        key = "ollama"
        base = (_env("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
        base = base if base.endswith("/v1") else base + "/v1"
    else:
        return None
    return (key, base.rstrip("/")) if key else None


def _split(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


KEY_NAMES = {
    "deepseek": "DEEPSEEK_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def guess_provider(key: str) -> str | None:
    """Провайдер по однозначному началу ключа; None — если по ключу его не определить."""
    if key.startswith("sk-ant-"):
        return "anthropic"
    if key.startswith(("sk-proj-", "sk-svcacct-", "sk-admin-")):
        return "openai"
    if key.startswith(("AIza", "AQ.")):
        return "gemini"
    return None          # простой «sk-…» бывает и у DeepSeek, и у OpenAI — спрашиваем


def _env_name(line: str) -> str:
    """Имя переменной в строке .env — так же, как её читает load_env."""
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return ""
    return line.split("=", 1)[0].removeprefix("export ").strip()


def save_key(name: str, key: str, env: Path | None = None) -> bool:
    """Записывает ключ в .env так, чтобы он ни на миг не был доступен другим пользователям.

    Новый файл создаётся рядом с правами 0600 (и проверяется до записи ключа), затем атомарно
    заменяет .env. Символические ссылки не поддерживаются. При любой неудаче ключ не записывается
    и функция возвращает False.
    """
    env = env or REPO_ROOT / ".env"
    if env.is_symlink():
        return False
    lines = env.read_text(encoding="utf-8").splitlines() if env.is_file() else []
    lines = [line for line in lines if _env_name(line) != name] + [f"{name}={key}"]
    temp = env.with_name(f".env.{os.getpid()}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(temp, flags, 0o600)
    except OSError:
        return False
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
            if os.fstat(fd).st_mode & 0o077:
                raise OSError("права на файл не ограничены")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            handle.write("\n".join(lines) + "\n")
        os.replace(temp, env)
        return True
    except OSError:
        if fd >= 0:
            os.close(fd)
        temp.unlink(missing_ok=True)
        return False


def ask_for_key() -> bool:
    """Спрашивает ключ в терминале и сохраняет его в .env. Возвращает True, если ключ получен."""
    import getpass
    import sys

    if not sys.stdin.isatty():
        return False
    print("\nКлюч модели не найден.")
    print("Основная модель — DeepSeek (ключ: https://platform.deepseek.com/api_keys).")
    print("Бесплатная запасная — Gemini (ключ: https://aistudio.google.com/apikey).")
    print("Подойдёт и ключ OpenAI или Anthropic. Ключ сохранится в файл .env рядом с агентом.")
    try:
        key = getpass.getpass("Вставьте ключ и нажмите Enter (ввод не отображается): ").strip()
        if not key:
            return False
        provider = guess_provider(key)
        if provider is None:
            choices = ["deepseek", "openai", "gemini", "anthropic"]
            menu = ", ".join(f"{n} — {c}" for n, c in enumerate(choices, 1))
            answer = input(f"Чей это ключ? {menu}: ").strip().lower()
            provider = choices[int(answer) - 1] if answer.isdigit() and 1 <= int(answer) <= 4 else (
                answer if answer in choices else None)
            if provider is None:
                print("Провайдер не выбран — ключ не сохранён.")
                return False
    except (EOFError, KeyboardInterrupt):
        return False
    name = KEY_NAMES[provider]
    if not save_key(name, key):
        print("Не удалось безопасно сохранить ключ в .env — ключ не записан. Впишите его в .env вручную.")
        return False
    os.environ[name] = key
    print(f"Ключ сохранён в .env ({name}).\n")
    return True


def resolve_settings(
    provider: str | None = None, models: str | None = None, bulk_models: str | None = None
) -> Settings:
    """Пул моделей.

    Без явных списков в пул попадают модели всех провайдеров, для которых в .env есть ключ:
    сначала платные и быстрые API, бесплатный Gemini — как подмена. Провайдера можно
    зафиксировать (--provider или LLM_PROVIDER), а списки задать явно: --model / LLM_MODELS
    (роль deep — итог) и --bulk-model / LLM_MODELS_BULK (роль bulk — анализ). Элементы — через запятую,
    модель другого провайдера записывается как «провайдер:модель».
    """
    load_env(Path.cwd() / ".env", REPO_ROOT / ".env")

    provider = (provider or _env("LLM_PROVIDER")).lower()
    if provider and provider not in DEFAULT_MODELS:
        raise ConfigError(f"Неизвестный провайдер «{provider}». Доступны: {', '.join(DEFAULT_MODELS)}.")
    if provider and not _credentials(provider):
        raise ConfigError(f"Для провайдера «{provider}» не задан API-ключ в .env.")
    active = [provider] if provider else [p for p in DEFAULT_MODELS if _credentials(p)]
    if not active:
        raise ConfigError(
            "Не найден ключ LLM. Скопируйте .env.example в .env и укажите DEEPSEEK_API_KEY "
            "(основная модель: https://platform.deepseek.com/api_keys) или GEMINI_API_KEY "
            "(бесплатно: https://aistudio.google.com/apikey)."
        )

    def build(spec: list[str]) -> list[Endpoint]:
        endpoints: list[Endpoint] = []
        for item in spec:
            prefix, _, rest = item.partition(":")
            if rest and prefix.lower() in DEFAULT_MODELS:   # «gemini:gemini-4-hydrogen»; у Ollama двоеточие — часть имени
                item_provider, model = prefix.lower(), rest
            else:
                item_provider, model = active[0], item
            credentials = _credentials(item_provider)
            if not credentials:
                raise ConfigError(f"Модель «{item}»: для провайдера «{item_provider}» не задан API-ключ в .env.")
            endpoint = Endpoint(item_provider, model, credentials[0], credentials[1])
            if endpoint not in endpoints:
                endpoints.append(endpoint)
        return endpoints

    def default(role: str) -> list[str]:
        chain: list[str] = []
        for name in active:
            own = _split(_env(f"{name.upper()}_MODEL")) or DEFAULT_MODELS[name][role]
            chain += [f"{name}:{model}" for model in own]
        return chain

    deep_spec = _split(models or "") or _split(_env("LLM_MODELS"))
    bulk_spec = _split(bulk_models or "") or _split(_env("LLM_MODELS_BULK")) or deep_spec

    def number(name: str, fallback: float) -> float:
        try:
            return float(_env(name) or fallback)
        except ValueError as exc:
            raise ConfigError(f"{name} должно быть числом.") from exc

    return Settings(
        endpoints=build(deep_spec or default("deep")),
        bulk=build(bulk_spec or default("bulk")),
        temperature=number("LLM_TEMPERATURE", 0.0),
        timeout=int(number("LLM_TIMEOUT", 300)),
        max_output_tokens=int(number("LLM_MAX_OUTPUT_TOKENS", 32768)),
        max_retries=int(number("LLM_MAX_RETRIES", 6)),
        concurrency=max(1, int(number("LLM_CONCURRENCY", 64))),
        hedge_after=number("LLM_HEDGE_AFTER", 150.0),
        ensemble=max(1, int(number("LLM_ENSEMBLE", 1))),
        ensemble_wait=number("LLM_ENSEMBLE_WAIT", 45.0),
    )
