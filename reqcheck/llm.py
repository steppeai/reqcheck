"""Клиент LLM с пулом моделей: Gemini, OpenAI-совместимые API (в т.ч. Ollama), Anthropic.

Модели заданы списком по убыванию приоритета. Запрос идёт в первую доступную модель;
если она отвечает 429/5xx или молчит — запрос без ожидания уходит в следующую:

- ошибка лимита или перегрузки → модель «остывает», запрос сразу повторяется на другой;
- модель снята или вне тарифа → исключается до конца прогона;
- ответа нет дольше hedge_after секунд → тот же запрос дублируется на другую модель,
  в отчёт идёт первый полученный ответ;
- невалидный JSON → повтор на другой модели.

Клиент потокобезопасен: конвейер вызывает complete_json() параллельно.
"""

from __future__ import annotations

import hashlib
import json
import queue
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import requests

from .config import Endpoint, Settings


DEEP_TAGS = {"verdict"}                 # синтез — сильные модели
OTHER_TAGS = {"second", "challenge"}    # второе мнение — модель, отличная от основной модели анализа


class LLMError(Exception):
    """Модели недоступны или вернули непригодный ответ."""


class TruncatedError(LLMError):
    """Ответ оборван по лимиту токенов — запрос стоит разбить на части."""


class _HTTPError(Exception):
    def __init__(self, status: int, body: str, retry_after: float | None = None):
        super().__init__(f"HTTP {status}: {body[:500]}")
        self.status = status
        self.body = body
        self.retry_after = retry_after


@dataclass
class Stats:
    calls: int = 0
    cached: int = 0
    failures: int = 0
    hedges: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usage: Counter = field(default_factory=Counter)   # (модель, шаг) -> число принятых ответов


class _Model:
    def __init__(self, endpoint: Endpoint):
        self.ep = endpoint
        self.name = endpoint.model
        self.cooldown_until = 0.0
        self.disabled = ""            # причина исключения до конца прогона
        self.drop: set[str] = set()   # параметры, которые модель не принимает
        self.version = ""


class LLMClient:
    def __init__(
        self,
        settings: Settings,
        cache_dir: Path | None = None,
        log: Callable[[str], None] | None = None,
        emit: Callable[[dict], None] | None = None,
    ):
        self.emit = emit or (lambda event: None)
        self._calls = 0
        self.s = settings
        self.models: list[_Model] = []
        self._order: dict[str, list[_Model]] = {}
        for role, endpoints in (("deep", settings.endpoints), ("bulk", settings.bulk or settings.endpoints)):
            self._order[role] = []
            for endpoint in endpoints:
                model = next((m for m in self.models if m.ep == endpoint), None)
                if model is None:
                    model = _Model(endpoint)
                    self.models.append(model)
                self._order[role].append(model)
        # «другая модель»: независимая перепроверка имеет смысл, только если её делает не тот, кто анализировал
        primary = self._order["bulk"][0]
        others = [m for m in self._order["deep"] + self._order["bulk"] if m is not primary]
        self._order["other"] = list(dict.fromkeys(others)) or [primary]
        # независимая перепроверка возможна, только если в пуле есть модель, отличная от основной
        self.independent_review = bool(others)
        self.cache_dir = cache_dir
        self.log = log or (lambda message: None)
        self.stats = Stats()
        self._lock = threading.Lock()
        self._local = threading.local()

    # ------------------------------------------------------------------ public
    def complete_json(
        self, system: str, user: str, tag: str = "", start: int = 0, effort: str | None = None,
        agent: str = "", info: dict | None = None,
    ) -> dict:
        """JSON-ответ модели. start сдвигает приоритет — так ансамбль получает разные модели.

        Итог (verdict) и второе мнение о противоречиях (second) идут в сильные модели роли deep,
        остальные шаги — в быстрые модели роли bulk. effort="low" снижает глубину рассуждения
        там, где она не нужна (поддерживается не всеми провайдерами).
        """
        role = "deep" if tag in DEEP_TAGS else "other" if tag in OTHER_TAGS else "bulk"
        agent = agent or tag
        key = self._cache_key(system, user, start, role, effort)
        with self._lock:
            self._calls += 1
            call_id = self._calls
        cached = self._cache_get(key)
        if cached is not None:
            with self._lock:
                self.stats.cached += 1
                self.stats.usage[(cached[0], tag)] += 1
            self.emit({"t": "call", "id": call_id, "tag": tag, "agent": agent, "model": cached[0], "state": "cached"})
            if info is not None:
                info["model"] = cached[0]
            return cached[1]

        excluded: set[str] = set()
        last_error = ""
        broken: set[str] = set()
        for _ in range(3):
            text, model = self._generate(system, user, start, excluded, tag, role, effort, call_id, agent)
            try:
                data = parse_json(text)
            except ValueError as exc:
                last_error = str(exc)
                # битый JSON обычно случаен: сначала повтор на той же модели, затем — на другой
                if model.name in broken:
                    excluded.add(model.name)
                broken.add(model.name)
                self._dump_invalid(tag, model.name, text)
                self.log(f"  {model.name}: ответ не разобран как JSON ({exc}) — повторяю запрос")
                continue
            with self._lock:
                self.stats.usage[(model.name, tag)] += 1
            self._cache_put(key, model.name, data)
            if info is not None:
                info["model"] = model.name
            return data
        raise LLMError(f"Модели трижды вернули невалидный JSON ({last_error}).")

    def used_models(self) -> list[tuple[str, dict[str, int]]]:
        """Модели, чьи ответы вошли в результат: [(модель, {шаг: число ответов})] по приоритету."""
        order = [m.name for m in self.models]
        grouped: dict[str, dict[str, int]] = {}
        for (model, tag), count in self.stats.usage.items():
            grouped.setdefault(model, {})[tag] = count
        return sorted(grouped.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else len(order))

    def version_of(self, name: str) -> str:
        return next((m.version for m in self.models if m.name == name), "")

    # ------------------------------------------------------------- scheduling
    def _generate(
        self, system: str, user: str, start: int, excluded: set[str], tag: str = "", role: str = "deep",
        effort: str | None = None, call_id: int = 0, agent: str = "",
    ) -> tuple[str, _Model]:
        results: queue.Queue = queue.Queue()
        running: dict[str, _Model] = {}
        failures = 0
        last_problem = ""
        began = time.monotonic()

        def launch(model: _Model, state: str = "start") -> None:
            running[model.name] = model
            self.emit({"t": "call", "id": call_id, "tag": tag, "agent": agent, "model": model.name, "state": state})
            threading.Thread(
                target=self._attempt, args=(model, system, user, results, effort), daemon=True
            ).start()

        launch(self._pick(role, start, excluded, wait=True))
        hedge_at = time.monotonic() + self.s.hedge_after if self.s.hedge_after > 0 else None
        while True:
            timeout = max(0.0, hedge_at - time.monotonic()) if hedge_at is not None else None
            try:
                model, outcome = results.get(timeout=timeout)
            except queue.Empty:
                hedge_at = None
                spare = self._pick(role, start, excluded | set(running), wait=False, allow_lite=False)
                if spare is not None:
                    waiting = ", ".join(running)
                    self.log(f"  {waiting} молчит {self.s.hedge_after:.0f} с — дублирую запрос на {spare.name}")
                    with self._lock:
                        self.stats.hedges += 1
                    launch(spare, "hedge")
                continue
            running.pop(model.name, None)

            if not isinstance(outcome, Exception):
                text, usage, truncated = outcome
                with self._lock:
                    self.stats.calls += 1
                    self.stats.input_tokens += usage[0]
                    self.stats.output_tokens += usage[1]
                if truncated:
                    self.emit({"t": "call", "id": call_id, "tag": tag, "agent": agent, "model": model.name, "state": "fail"})
                    raise TruncatedError("Ответ модели оборван по лимиту токенов.")
                if text.strip():
                    self.emit({"t": "call", "id": call_id, "tag": tag, "agent": agent, "model": model.name, "state": "done",
                               "seconds": round(time.monotonic() - began, 1), "tokens": usage[1]})
                    self.log(f"  ✓ {tag or 'запрос'}: {model.name}, {time.monotonic() - began:.0f} с, "
                             f"{usage[1]} токенов ответа")
                    return text, model
                outcome = LLMError("пустой ответ")

            failures += 1
            with self._lock:
                self.stats.failures += 1
            last_problem = self._on_error(model, outcome, excluded)
            if running:                       # дублирующий запрос ещё в работе — ждём его
                continue
            if failures > self.s.max_retries:
                self.emit({"t": "call", "id": call_id, "tag": tag, "agent": agent, "model": model.name, "state": "fail"})
                raise LLMError(f"Не удалось получить ответ за {failures} попыток. Последняя ошибка: {last_problem}")
            launch(self._pick(role, start, excluded, wait=True), "switch")
            hedge_at = time.monotonic() + self.s.hedge_after if self.s.hedge_after > 0 else None

    def _pick(
        self, role: str, start: int, excluded: set[str], wait: bool, allow_lite: bool = True
    ) -> _Model | None:
        """Первая по приоритету доступная модель; при wait=True дожидается конца «остывания»."""
        while True:
            with self._lock:
                alive = [m for m in self._order[role] if not m.disabled]
                strong = [m for m in alive if not m.ep.lite]
                if strong:
                    shift = start % len(strong)
                    strong = strong[shift:] + strong[:shift]
                ordered = strong + ([m for m in alive if m.ep.lite] if allow_lite else [])
                candidates = [m for m in ordered if m.name not in excluded]
                now = time.monotonic()
                ready = [m for m in candidates if m.cooldown_until <= now]
                if ready:
                    return ready[0]
                reasons = "; ".join(f"{m.name}: {m.disabled}" for m in self.models if m.disabled)
            if not wait:
                return None
            if not alive:
                raise LLMError(f"Ни одна модель недоступна. {reasons}")
            if not candidates:
                excluded.clear()              # все модели уже пробовали в этом запросе — начинаем круг заново
                continue
            pause = max(0.5, min(m.cooldown_until for m in candidates) - now)
            self.log(f"  все модели заняты — жду {pause:.0f} с")
            time.sleep(pause)

    def _on_error(self, model: _Model, exc: Exception, excluded: set[str]) -> str:
        """Решает судьбу модели после ошибки и возвращает краткое описание для журнала."""
        cooldown, disable = 0.0, ""
        if isinstance(exc, _HTTPError):
            body = _short(exc.body)
            what = f"HTTP {exc.status} — {body}"
            if exc.status == 400 and "temperature" in exc.body and "temperature" not in model.drop:
                model.drop.add("temperature")
            elif exc.status == 429 and re.search(r"limit:\s*0\b|PerDay|per day", exc.body):
                disable = "нет квоты на этом тарифе или исчерпан дневной лимит"
            elif exc.status == 429:
                cooldown = min(exc.retry_after or 30.0, 90.0)
            elif exc.status == 402:
                disable = "на балансе провайдера недостаточно средств"
            elif exc.status in (401, 403):
                disable = f"ключ не принят (HTTP {exc.status}) — проверьте API-ключ в .env"
            elif exc.status in (400, 404):
                disable = f"модель недоступна (HTTP {exc.status}): {body}"
            else:
                cooldown = min(exc.retry_after or 15.0, 90.0)
        elif isinstance(exc, requests.RequestException):
            what = f"сеть: {type(exc).__name__}"
            cooldown = 10.0
        else:
            what = str(exc)
            excluded.add(model.name)
        with self._lock:
            if disable:
                model.disabled = disable
            elif cooldown:
                model.cooldown_until = max(model.cooldown_until, time.monotonic() + cooldown)
        if disable:
            self.log(f"  {model.name}: {disable} — исключаю из прогона")
        elif cooldown:
            self.log(f"  {model.name}: {what[:120]} — переключаюсь, пауза модели {cooldown:.0f} с")
        else:
            self.log(f"  {model.name}: {what[:120]} — повторяю")
        return f"{model.name}: {what}"

    # --------------------------------------------------------------- transport
    def _attempt(
        self, model: _Model, system: str, user: str, results: queue.Queue, effort: str | None = None
    ) -> None:
        try:
            if model.ep.provider == "gemini":
                outcome = self._call_gemini(model, system, user)
            elif model.ep.provider == "anthropic":
                outcome = self._call_anthropic(model, system, user)
            else:
                outcome = self._call_openai(model, system, user, effort)
        except Exception as exc:  # любая ошибка превращается в результат попытки
            outcome = exc
        results.put((model, outcome))

    def _post(self, url: str, headers: dict, body: dict) -> dict:
        session = getattr(self._local, "session", None)
        if session is None:
            session = self._local.session = requests.Session()
        response = session.post(url, headers=headers, json=body, timeout=(15, self.s.timeout))
        if response.status_code >= 400:
            raise _HTTPError(response.status_code, response.text, _retry_after(response))
        try:
            return response.json()
        except ValueError as exc:
            raise _HTTPError(502, f"не-JSON ответ сервера: {response.text[:200]}") from exc

    def _call_gemini(self, model: _Model, system: str, user: str):
        config: dict = {"responseMimeType": "application/json", "maxOutputTokens": self.s.max_output_tokens}
        if "temperature" not in model.drop:
            config["temperature"] = self.s.temperature
        data = self._post(
            f"{model.ep.base_url}/models/{model.name}:generateContent",
            {"x-goog-api-key": model.ep.api_key, "Content-Type": "application/json"},
            {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": config,
            },
        )
        model.version = data.get("modelVersion") or model.version
        usage = data.get("usageMetadata") or {}
        tokens = (
            int(usage.get("promptTokenCount") or 0),
            int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0),
        )
        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "нет кандидатов")
            raise LLMError(f"модель не вернула ответ: {reason}")
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return text, tokens, candidate.get("finishReason") == "MAX_TOKENS"

    def _call_openai(self, model: _Model, system: str, user: str, effort: str | None = None):
        body: dict = {
            "model": model.name,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if "temperature" not in model.drop:
            body["temperature"] = self.s.temperature
        if "response_format" not in model.drop:
            body["response_format"] = {"type": "json_object"}
        if model.ep.provider == "deepseek":
            body["max_tokens"] = self.s.max_output_tokens
            if effort and "reasoning_effort" not in model.drop:
                body["reasoning_effort"] = effort
        try:
            data = self._post(
                f"{model.ep.base_url}/chat/completions",
                {"Authorization": f"Bearer {model.ep.api_key}", "Content-Type": "application/json"},
                body,
            )
        except _HTTPError as exc:
            # часть моделей не принимает temperature или response_format — убираем и повторяем
            for param in ("temperature", "response_format", "reasoning_effort"):
                if exc.status == 400 and param in exc.body and param not in model.drop:
                    model.drop.add(param)
                    return self._call_openai(model, system, user, effort)
            raise
        model.version = data.get("model") or model.version
        usage = data.get("usage") or {}
        choice = (data.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        tokens = (int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0))
        return text, tokens, choice.get("finish_reason") == "length"

    def _call_anthropic(self, model: _Model, system: str, user: str):
        data = self._post(
            f"{model.ep.base_url}/v1/messages",
            {
                "x-api-key": model.ep.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            {
                "model": model.name,
                "max_tokens": min(self.s.max_output_tokens, 16000),
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
        )
        model.version = data.get("model") or model.version
        usage = data.get("usage") or {}
        text = "".join(b.get("text", "") for b in data.get("content") or [] if b.get("type") == "text")
        tokens = (int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0))
        return text, tokens, data.get("stop_reason") == "max_tokens"

    # ------------------------------------------------------------------ cache
    def _cache_key(
        self, system: str, user: str, start: int, role: str = "deep", effort: str | None = None
    ) -> str:
        chain = ",".join(f"{m.ep.provider}:{m.name}" for m in self._order[role])
        payload = "\x1f".join([chain, str(start), effort or "", str(self.s.temperature), system, user])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> tuple[str, dict] | None:
        if not self.cache_dir:
            return None
        path = self.cache_dir / f"{key}.json"
        if not path.is_file():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            return entry["model"], entry["data"]
        except (ValueError, KeyError, OSError):
            return None

    def _dump_invalid(self, tag: str, model: str, text: str) -> None:
        """Сохраняет неразобранный ответ рядом с кэшем — для разбора причин."""
        if not self.cache_dir:
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            name = f"invalid-{tag or 'call'}-{model}-{int(time.time() * 1000)}.txt"
            (self.cache_dir / name).write_text(text, encoding="utf-8")
        except OSError:
            pass

    def _cache_put(self, key: str, model: str, data: dict) -> None:
        if not self.cache_dir:
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{key}.json").write_text(
                json.dumps({"model": model, "data": data}, ensure_ascii=False), encoding="utf-8"
            )
        except OSError:
            pass


def parse_json(text: str) -> dict:
    """JSON-объект из ответа модели: терпим к ```-ограждениям и тексту вокруг."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I).strip()
    try:
        data = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("в ответе нет JSON-объекта")
        data = json.loads(text[start:end + 1])
    if isinstance(data, list):
        data = {"items": data}
    if not isinstance(data, dict):
        raise ValueError("ожидался JSON-объект")
    return data


def _retry_after(response: requests.Response) -> float | None:
    header = response.headers.get("Retry-After", "")
    if header.replace(".", "", 1).isdigit():
        return float(header)
    match = re.search(r'"retryDelay"\s*:\s*"([\d.]+)s"', response.text)
    return float(match.group(1)) if match else None


def _short(body: str) -> str:
    try:
        error = json.loads(body).get("error")
        if isinstance(error, dict):
            body = str(error.get("message") or body)
        elif isinstance(error, str):
            body = error
    except (ValueError, AttributeError):
        pass
    return " ".join(body.split())[:300]
