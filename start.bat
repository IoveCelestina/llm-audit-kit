@echo off
setlocal
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
  echo Install uv first: https://docs.astral.sh/uv/getting-started/installation/
  pause
  exit /b 1
)
uv run --locked python -m model_benchmark.server --open %*
if errorlevel 1 (
  pause
  exit /b 1
)
