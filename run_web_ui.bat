@echo off
echo ========================================================
echo   Starting QuickPick AI Standalone Web UI
echo ========================================================
echo.
echo Web UI : https://localhost:8503
echo Phone  : https://YOUR-PC-IP:8503  (same WiFi)
echo.
echo The browser will warn about the self-signed certificate.
echo Click Advanced -^> Proceed to continue.
echo.
.\venv\Scripts\python.exe web_api.py
pause
