@echo off
setlocal
cd /d "%~dp0"
echo GomokuLens - loading Qwen3 from the local cache...
echo The board will open with local Qwen playing White and the QKV view selected.
echo Keep this window open. Press Ctrl+C to stop.
python -B experiments/live.py --open-browser
if errorlevel 1 (
  echo Startup failed. See experiments\LIVE.md for setup and model requirements.
  pause
)
