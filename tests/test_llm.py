"""Тесты клиента LLM на локальном сервере-заглушке (имитация Gemini API)."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reqcheck.config import Endpoint, Settings  # noqa: E402
from reqcheck.llm import LLMClient, LLMError, TruncatedError  # noqa: E402


class Handler(BaseHTTPRequestHandler):
    script: dict = {}          # модель -> очередь ответов (status, body, задержка в секундах)
    requests: list = []
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = self.path.split("/models/")[1].split(":")[0]
        with Handler.lock:
            Handler.requests.append((model, self.headers.get("x-goog-api-key"), body))
            status, payload, delay = Handler.script[model].pop(0)
        time.sleep(delay)
        raw = json.dumps(payload).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except OSError:
            pass


def ok(text: str, finish: str = "STOP", delay: float = 0.0):
    return 200, {
        "candidates": [{"content": {"parts": [{"text": "мысли", "thought": True}, {"text": text}]},
                        "finishReason": finish}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
        "modelVersion": "stub-001",
    }, delay


def err(status: int, message: str):
    return status, {"error": {"message": message}}, 0.0


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.server.daemon_threads = True
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def client(self, models=("alpha", "beta", "gamma-lite"), cache=None, hedge_after=0.0) -> LLMClient:
        Handler.script, Handler.requests = {m: [] for m in models}, []
        settings = Settings(
            endpoints=[Endpoint("gemini", m, "k", self.base) for m in models],
            max_retries=3,
            hedge_after=hedge_after,
        )
        return LLMClient(settings, cache_dir=cache)

    def models_called(self) -> list[str]:
        return [request[0] for request in Handler.requests]

    def test_success_and_request_shape(self):
        client = self.client()
        Handler.script["alpha"] = [ok('{"a": 1}')]
        self.assertEqual(client.complete_json("sys", "user", tag="segment"), {"a": 1})
        model, key, body = Handler.requests[0]
        self.assertEqual((model, key), ("alpha", "k"))
        self.assertEqual(body["generationConfig"]["responseMimeType"], "application/json")
        self.assertEqual(body["systemInstruction"]["parts"][0]["text"], "sys")
        self.assertEqual((client.stats.input_tokens, client.stats.output_tokens), (10, 5))
        self.assertEqual(client.used_models(), [("alpha", {"segment": 1})])
        self.assertEqual(client.version_of("alpha"), "stub-001")

    def test_rate_limit_switches_model_without_waiting(self):
        client = self.client()
        Handler.script["alpha"] = [err(429, "quota exceeded, retry later")]
        Handler.script["beta"] = [ok('{"a": 2}'), ok('{"a": 22}')]
        started = time.monotonic()
        self.assertEqual(client.complete_json("s", "u"), {"a": 2})
        self.assertLess(time.monotonic() - started, 3)
        # пока alpha «остывает», следующий запрос сразу идёт в beta
        self.assertEqual(client.complete_json("s", "u2"), {"a": 22})
        self.assertEqual(self.models_called(), ["alpha", "beta", "beta"])

    def test_unavailable_model_is_excluded_for_the_run(self):
        client = self.client()
        Handler.script["alpha"] = [err(404, "model not found")]
        Handler.script["beta"] = [ok('{"a": 3}'), ok('{"a": 33}')]
        client.complete_json("s", "u")
        client.complete_json("s", "u2")
        self.assertEqual(self.models_called(), ["alpha", "beta", "beta"])
        self.assertTrue(client.models[0].disabled)

    def test_no_quota_on_plan_is_excluded(self):
        client = self.client()
        Handler.script["alpha"] = [err(429, "Quota exceeded for metric x, limit: 0, model: alpha")]
        Handler.script["beta"] = [ok('{"a": 4}')]
        self.assertEqual(client.complete_json("s", "u"), {"a": 4})
        self.assertIn("квоты", client.models[0].disabled)

    def test_silent_model_is_hedged(self):
        client = self.client(hedge_after=0.3)
        Handler.script["alpha"] = [ok('{"from": "alpha"}', delay=3.0)]
        Handler.script["beta"] = [ok('{"from": "beta"}')]
        started = time.monotonic()
        self.assertEqual(client.complete_json("s", "u"), {"from": "beta"})
        self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(client.stats.hedges, 1)

    def test_hedge_never_goes_to_lite_model(self):
        client = self.client(models=("alpha", "gamma-lite"), hedge_after=0.2)
        Handler.script["alpha"] = [ok('{"from": "alpha"}', delay=0.8)]
        self.assertEqual(client.complete_json("s", "u"), {"from": "alpha"})
        self.assertEqual(self.models_called(), ["alpha"])

    def test_lite_model_is_last_resort(self):
        client = self.client()
        Handler.script["alpha"] = [err(503, "overloaded")]
        Handler.script["beta"] = [err(503, "overloaded")]
        Handler.script["gamma-lite"] = [ok('{"a": 5}')]
        self.assertEqual(client.complete_json("s", "u"), {"a": 5})
        self.assertEqual(self.models_called(), ["alpha", "beta", "gamma-lite"])

    def test_ensemble_start_rotates_strong_models(self):
        client = self.client()
        Handler.script["alpha"] = [ok('{"m": "alpha"}')]
        Handler.script["beta"] = [ok('{"m": "beta"}')]
        self.assertEqual(client.complete_json("s", "u", start=0), {"m": "alpha"})
        self.assertEqual(client.complete_json("s", "u", start=1), {"m": "beta"})

    def test_second_opinion_goes_to_another_model(self):
        client = self.client()
        Handler.script["alpha"] = [ok('{"m": "alpha"}')]
        Handler.script["beta"] = [ok('{"m": "beta"}')]
        info = {}
        self.assertEqual(client.complete_json("s", "u", tag="evaluate"), {"m": "alpha"})
        self.assertEqual(client.complete_json("s", "u", tag="challenge", info=info), {"m": "beta"})
        self.assertEqual(info, {"model": "beta"})
        self.assertTrue(client.independent_review)
        self.assertFalse(self.client(models=("alpha",)).independent_review)

    def test_invalid_json_retries_same_model_then_another(self):
        client = self.client()
        Handler.script["alpha"] = [ok("это не json"), ok("снова не json")]
        Handler.script["beta"] = [ok('```json\n{"a": 6}\n```')]
        self.assertEqual(client.complete_json("s", "u"), {"a": 6})
        self.assertEqual(self.models_called(), ["alpha", "alpha", "beta"])

    def test_truncated_and_all_models_dead(self):
        client = self.client(models=("alpha",))
        Handler.script["alpha"] = [ok('{"a":', finish="MAX_TOKENS"), err(401, "API key not valid")]
        with self.assertRaises(TruncatedError):
            client.complete_json("s", "u")
        with self.assertRaises(LLMError) as ctx:
            client.complete_json("s", "u2")
        self.assertIn("ключ не принят", str(ctx.exception))

    def test_cache_skips_second_call(self):
        cache = Path(tempfile.mkdtemp())
        client = self.client(cache=cache)
        Handler.script["alpha"] = [ok('{"a": 7}')]
        client.complete_json("s", "u", tag="set")
        again = LLMClient(client.s, cache_dir=cache)
        self.assertEqual(again.complete_json("s", "u", tag="set"), {"a": 7})
        self.assertEqual((again.stats.calls, again.stats.cached), (0, 1))
        self.assertEqual(again.used_models(), [("alpha", {"set": 1})])
        self.assertEqual(len(Handler.requests), 1)

    def test_parallel_calls(self):
        client = self.client()
        Handler.script["alpha"] = [ok(json.dumps({"n": i}), delay=0.3) for i in range(6)]
        results, threads = [], []
        started = time.monotonic()
        for i in range(6):
            thread = threading.Thread(target=lambda i=i: results.append(client.complete_json("s", f"u{i}")))
            threads.append(thread)
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(results), 6)
        self.assertLess(time.monotonic() - started, 1.5)
        self.assertEqual(client.stats.calls, 6)


class KeyTests(unittest.TestCase):
    def test_provider_is_guessed_only_when_unambiguous(self):
        from reqcheck.config import guess_provider
        self.assertEqual(guess_provider("sk-ant-api03-abc"), "anthropic")
        self.assertEqual(guess_provider("sk-proj-abc"), "openai")
        self.assertEqual(guess_provider("AIzaSyAbc"), "gemini")
        self.assertEqual(guess_provider("AQ.example"), "gemini")
        self.assertIsNone(guess_provider("sk-0123456789abcdef"))     # DeepSeek или OpenAI — спросить
        self.assertIsNone(guess_provider("something-else"))

    def test_key_file_is_private(self):
        import os
        import stat
        from reqcheck.config import save_key
        env = Path(tempfile.mkdtemp()) / ".env"
        env.write_text("OTHER=1\nGEMINI_API_KEY=old\n", encoding="utf-8")
        env.chmod(0o644)
        self.assertTrue(save_key("GEMINI_API_KEY", "new", env))
        self.assertEqual(stat.S_IMODE(os.stat(env).st_mode), 0o600)
        self.assertEqual(env.read_text(encoding="utf-8"), "OTHER=1\nGEMINI_API_KEY=new\n")

    def test_export_form_is_replaced_and_symlinks_are_refused(self):
        from reqcheck.config import save_key
        folder = Path(tempfile.mkdtemp())
        env = folder / ".env"
        env.write_text("export GEMINI_API_KEY = old\n# comment\n", encoding="utf-8")
        self.assertTrue(save_key("GEMINI_API_KEY", "new", env))
        self.assertEqual(env.read_text(encoding="utf-8"), "# comment\nGEMINI_API_KEY=new\n")
        target = folder / "elsewhere"
        target.write_text("keep\n", encoding="utf-8")
        link = folder / "link.env"
        link.symlink_to(target)
        self.assertFalse(save_key("GEMINI_API_KEY", "new", link))
        self.assertEqual(target.read_text(encoding="utf-8"), "keep\n")
        self.assertEqual(sorted(p.name for p in folder.iterdir()), [".env", "elsewhere", "link.env"])


if __name__ == "__main__":
    unittest.main()
