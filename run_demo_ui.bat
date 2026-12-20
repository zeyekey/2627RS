@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" scripts\run_demo_ui.py
) else (
  python scripts\run_demo_ui.py
)
if errorlevel 1 pause
