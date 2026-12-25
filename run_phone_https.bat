@echo off
pushd "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File ".\run_phone_https.ps1"
set "exit_code=%ERRORLEVEL%"
popd
exit /b %exit_code%
