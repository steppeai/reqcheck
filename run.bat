@echo off
REM Запуск агента одной командой. При первом запуске ставит зависимости и спрашивает ключ модели.
REM   run.bat                                  - веб-интерфейс в браузере
REM   run.bat docs\requirements.md reports\report.md   - проверка из командной строки
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Первый запуск: устанавливаю зависимости...
  py -3 -m venv .venv 2>nul || python -m venv .venv
  .venv\Scripts\python -m pip install -q --disable-pip-version-check -r requirements.txt
)
if "%~1"=="" (
  .venv\Scripts\python web.py
) else (
  .venv\Scripts\python agent.py %*
)
