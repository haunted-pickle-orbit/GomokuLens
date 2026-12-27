@echo off
setlocal
cd /d "%~dp0"
echo GomokuLens - loading Qwen3 from the local cache...
echo When the board opens, enable Local Qwen to let the model play White.
echo Keep this window open. Press Ctrl+C to stop.
python -B experiments/live.py --open-browser
if errorlevel 1 (
  echo Startup failed. See experiments\LIVE.md for setup and model requirements.
  pause
)
