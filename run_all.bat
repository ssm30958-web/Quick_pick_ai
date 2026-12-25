@echo off
pushd "%~dp0"
echo ========================================================
echo   Launching QuickPick AI - Phone and Desktop Servers
echo ========================================================
".\venv\Scripts\python.exe" ".\run_all_servers.py"
pause
popd
