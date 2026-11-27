#!/usr/bin/env bash
# Запуск агента одной командой. При первом запуске ставит зависимости и спрашивает ключ модели.
#   ./run.sh                                  — веб-интерфейс в браузере
#   ./run.sh docs/requirements.md reports/report.md   — проверка из командной строки
set -e
cd "$(dirname "$0")"
PY=python3
command -v $PY >/dev/null 2>&1 || PY=python
if [ ! -x .venv/bin/python ]; then
  echo "Первый запуск: устанавливаю зависимости (около минуты)…"
  $PY -m venv .venv
  .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt
fi
if [ $# -eq 0 ]; then
  exec .venv/bin/python web.py
else
  exec .venv/bin/python agent.py "$@"
fi
