"""Тесты веб-сервера: посторонние запросы отклоняются, страница агента обслуживается."""

from __future__ import annotations

import http.client
import json
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reqcheck.webapp import Handler  # noqa: E402


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.server.daemon_threads = True
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, method: str, path: str, headers: dict | None = None, body: bytes | None = None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        connection.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        merged = {"Host": f"127.0.0.1:{self.port}", **(headers or {})}
        if body is not None and "Content-Length" not in merged:
            merged["Content-Length"] = str(len(body))
        for key, value in merged.items():
            connection.putheader(key, value)
        connection.endheaders(body)
        response = connection.getresponse()
        payload = response.read()
        connection.close()
        return response.status, payload

    def test_page_and_history_are_served(self):
        status, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("Проверка требований", body.decode("utf-8"))
        status, body = self.request("GET", "/api/runs")
        self.assertEqual(status, 200)
        self.assertIn("runs", json.loads(body))

    def test_foreign_host_is_rejected(self):
        status, _ = self.request("GET", "/api/runs", {"Host": "evil.example:80"})
        self.assertEqual(status, 403)

    def test_foreign_origin_cannot_start_a_run(self):
        status, _ = self.request("POST", "/api/run?sample=1", {"Origin": "https://evil.example"}, b"")
        self.assertEqual(status, 403)

    def test_own_origin_is_accepted(self):
        status, _ = self.request("GET", "/api/runs", {"Origin": f"http://localhost:{self.port}", "Host": f"localhost:{self.port}"})
        self.assertEqual(status, 200)

    def test_bad_requests_get_clear_errors(self):
        status, _ = self.request("POST", "/api/run?name=a.md", {"Content-Length": "abc"})
        self.assertEqual(status, 400)
        status, _ = self.request("POST", "/api/run?name=a.md", {}, b"")
        self.assertEqual(status, 400)
        status, _ = self.request("GET", "/api/result?id=../../etc/passwd")
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
