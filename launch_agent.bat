@echo off
cd /d "%~dp0"
echo Starting Ollama if not already running...
powershell -NoProfile -Command "if (-not (Test-NetConnection -ComputerName 127.0.0.1 -Port 11434 -WarningAction SilentlyContinue).TcpTestSucceeded) { Start-Process -WindowStyle Hidden -FilePath '%LOCALAPPDATA%\Programs\Ollama\ollama.exe' -ArgumentList 'serve' }"
timeout /t 2 /nobreak >nul
echo Starting Autonomous Web Testing Agent UI at http://127.0.0.1:8765/
start "" http://127.0.0.1:8765/
".\venv311\Scripts\python.exe" -u app.py --ui --port 8765
