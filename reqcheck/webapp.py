"""Локальный веб-интерфейс агента: загрузка документа, живой ход проверки, просмотр результата.

Сервер на стандартной библиотеке, слушает только 127.0.0.1. Прогресс передаётся
в браузер потоком событий (Server-Sent Events).
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from .config import REPO_ROOT, ConfigError, resolve_settings
from .llm import LLMError
from .loader import DocumentError, load_document
from .htmlreport import to_html
from .report import render
from .service import as_json, dictionaries, run_check

STATIC = Path(__file__).resolve().parent / "static"
RUNS_DIR = Path.cwd() / ".reqcheck_runs"
UPLOADS = RUNS_DIR / "uploads"
REPORTS = Path.cwd() / "reports"
SAMPLE = REPO_ROOT / "docs" / "requirements.md"
MAX_UPLOAD = 25 * 1024 * 1024


class Run:
    """Один прогон: события для браузера и итоговый результат."""

    def __init__(self, run_id: str):
        self.id = run_id
        self.events: list[dict] = []
        self.cond = threading.Condition()
        self.finished = False
        self.result: dict | None = None
        self.markdown = ""
        self.report_name = ""
        self._started = time.monotonic()

    def emit(self, event: dict) -> None:
        with self.cond:
            self.events.append({**event, "at": round(time.monotonic() - self._started, 2)})
            self.cond.notify_all()

    def finish(self) -> None:
        with self.cond:
            self.finished = True
            self.cond.notify_all()


RUNS: dict[str, Run] = {}
ACTIVE = threading.Lock()
OPTIONS = {"cache": False}


def start_run(path: Path, origin: str) -> Run:
    run = Run(datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4])
    RUNS[run.id] = run
    threading.Thread(target=_work, args=(run, path, origin), daemon=True).start()
    return run


def _work(run: Run, path: Path, origin: str) -> None:
    try:
        doc = load_document(path)
        settings = resolve_settings()
        run.emit({
            "t": "start",
            "title": doc.title,
            "file": origin,
            "pages": doc.pages,
            "lines": [{"n": line.no, "text": line.text, "page": line.page} for line in doc.lines],
            "analysis": [e.model for e in (settings.bulk or settings.endpoints)],
            "verdict": [e.model for e in settings.endpoints],
        })
        result, passport = run_check(
            doc,
            settings,
            cache_dir=Path.cwd() / ".reqcheck_cache" if OPTIONS["cache"] else None,
            command=f"python web.py (веб-интерфейс), документ «{origin}»",
            log=lambda message: run.emit({"t": "log", "text": message}),
            emit=run.emit,
        )
        run.markdown = render(result, passport)
        run.report_name = f"report-{run.id}.md"
        REPORTS.mkdir(parents=True, exist_ok=True)
        (REPORTS / run.report_name).write_text(run.markdown, encoding="utf-8")
        run.result = {
            **as_json(result, passport),
            **dictionaries(),
            "id": run.id,
            "title": doc.title,
            "file": origin,
            "report_file": f"reports/{run.report_name}",
            "lines": [{"n": line.no, "text": line.text, "page": line.page} for line in doc.lines],
        }
        run.emit({"t": "done"})
        _save(run)
    except (DocumentError, ConfigError, LLMError) as exc:
        run.emit({"t": "error", "text": str(exc)})
    except Exception as exc:  # сервер не должен падать из-за одного прогона
        run.emit({"t": "error", "text": f"Внутренняя ошибка: {type(exc).__name__}: {exc}"})
    finally:
        run.finish()
        ACTIVE.release()


def _save(run: Run) -> None:
    try:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        payload = {"id": run.id, "events": run.events, "result": run.result, "markdown": run.markdown}
        (RUNS_DIR / f"{run.id}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def _load(run_id: str) -> dict | None:
    if not re.fullmatch(r"[\w-]{1,64}", run_id):
        return None
    run = RUNS.get(run_id)
    if run and run.result:
        return {"id": run.id, "events": run.events, "result": run.result, "markdown": run.markdown}
    path = RUNS_DIR / f"{run_id}.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _history() -> list[dict]:
    items = []
    for path in sorted(RUNS_DIR.glob("*.json"), reverse=True)[:30]:
        try:
            result = json.loads(path.read_text(encoding="utf-8"))["result"]
        except (OSError, ValueError, KeyError):
            continue
        findings = [f for r in result["requirements"] for f in r["findings"]] + result["set_findings"]
        items.append({
            "id": path.stem,
            "title": result.get("title", ""),
            "file": result.get("file", ""),
            "date": result["passport"]["date"][:16],
            "requirements": len(result["requirements"]),
            "findings": len(findings),
            "critical": sum(1 for f in findings if f["severity"] == "critical"),
            "seconds": result["passport"].get("seconds"),
        })
    return items


class Handler(BaseHTTPRequestHandler):
    # HTTP/1.0: соединение закрывается после каждого ответа, поэтому непрочитанное тело
    # отклонённого запроса не может быть принято за следующий запрос.

    def log_message(self, *args) -> None:
        pass

    def _trusted(self) -> bool:
        """Пускает только запросы самой страницы агента.

        Сервер локальный, но открытая в браузере посторонняя страница тоже может к нему
        обратиться. Проверка Host отсекает подмену DNS, проверка Origin — запросы с чужих сайтов.
        """
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host", "") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts}):
            return True
        self._json(403, {"error": "Запрос отклонён: он пришёл не со страницы агента."})
        return False

    # ------------------------------------------------------------------ GET
    def do_GET(self) -> None:
        if not self._trusted():
            return
        url = urlparse(self.path)
        query = parse_qs(url.query)
        run_id = (query.get("id") or [""])[0]
        if url.path in ("/", "/index.html"):
            return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        if url.path == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        if url.path == "/api/runs":
            return self._json(200, {"runs": _history(), "sample": SAMPLE.is_file()})
        if url.path == "/api/events":
            run = RUNS.get(run_id)
            return self._events(run) if run else self._json(404, {"error": "Прогон не найден."})
        if url.path in ("/api/result", "/api/replay", "/api/report"):
            saved = _load(run_id)
            if not saved:
                return self._json(404, {"error": "Прогон не найден."})
            if url.path == "/api/result":
                return self._json(200, saved["result"])
            if url.path == "/api/replay":
                return self._json(200, {"events": saved["events"], "result": saved["result"]})
            if (query.get("format") or [""])[0] == "html":
                title = "Отчёт о проверке требований — " + saved["result"].get("title", "")
                return self._send(200, to_html(saved["markdown"], title).encode("utf-8"), "text/html; charset=utf-8")
            name = f"report-{run_id}.md"
            return self._send(200, saved["markdown"].encode("utf-8"), "text/markdown; charset=utf-8",
                              {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})
        self._json(404, {"error": "Не найдено."})

    # ----------------------------------------------------------------- POST
    def do_POST(self) -> None:
        if not self._trusted():
            return
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path != "/api/run":
            return self._json(404, {"error": "Не найдено."})
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0:
            return self._json(400, {"error": "Некорректный заголовок Content-Length."})
        if length > MAX_UPLOAD:
            return self._json(413, {"error": "Файл больше 25 МБ."})
        body = self.rfile.read(length) if length else b""
        if query.get("sample"):
            if not SAMPLE.is_file():
                return self._json(404, {"error": "Документ организаторов не найден в docs/requirements.md."})
            path, origin = SAMPLE, SAMPLE.name
        else:
            origin = Path((query.get("name") or ["document.md"])[0]).name or "document.md"
            if not body:
                return self._json(400, {"error": "Файл пуст."})
            safe = re.sub(r"[^\w.\-]+", "_", origin)[-80:] or "document.md"
            folder = UPLOADS / uuid.uuid4().hex[:8]
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / safe
            path.write_bytes(body)
        if not ACTIVE.acquire(blocking=False):
            return self._json(409, {"error": "Уже идёт проверка — дождитесь её окончания."})
        run = start_run(path, origin)
        self._json(200, {"id": run.id})

    # -------------------------------------------------------------- helpers
    def _send(self, status: int, body: bytes, content_type: str, headers: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _events(self, run: Run) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        sent = 0
        try:
            while True:
                with run.cond:
                    if sent >= len(run.events) and not run.finished:
                        run.cond.wait(15)
                    batch = run.events[sent:]
                    finished = run.finished
                if not batch and not finished:
                    self.wfile.write(b": ping\n\n")
                for event in batch:
                    self.wfile.write(f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
                sent += len(batch)
                if finished and sent >= len(run.events):
                    break
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True


def serve(port: int = 8765, open_browser: bool = True, cache: bool = False) -> None:
    OPTIONS["cache"] = cache
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    address = f"http://127.0.0.1:{port}"
    print(f"Веб-интерфейс агента: {address}  (остановить — Ctrl+C)", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(address)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено.")
    finally:
        server.server_close()
