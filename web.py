#!/usr/bin/env python3
"""Веб-интерфейс агента проверки требований.

    python web.py            # откроет http://127.0.0.1:8765 в браузере
"""

import argparse
import sys

if sys.version_info < (3, 10):
    sys.exit("Нужен Python 3.10 или новее.")

from reqcheck.webapp import serve

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Веб-интерфейс агента проверки требований.")
    parser.add_argument("--port", type=int, default=8765, help="порт (по умолчанию 8765)")
    parser.add_argument("--no-browser", action="store_true", help="не открывать браузер автоматически")
    parser.add_argument("--cache", action="store_true",
                        help="брать повторные ответы моделей из кэша (быстрый повтор того же документа)")
    args = parser.parse_args()
    serve(port=args.port, open_browser=not args.no_browser, cache=args.cache)
