#!/usr/bin/env python3
"""Точка входа агента проверки требований.

    python agent.py <путь к документу требований> <путь к файлу отчёта>
"""

import sys

if sys.version_info < (3, 10):
    sys.exit("Нужен Python 3.10 или новее.")

from reqcheck.cli import main

if __name__ == "__main__":
    sys.exit(main())
