$ip = (Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.InterfaceAlias -notlike "*Loopback*" -and $_.IPAddress -notlike "169.254*" } | Select-Object -First 1).IPAddress
if (-not $ip) { $ip = "localhost" }

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  Starting QuickPick AI Phone Server (HTTPS Mode)        " -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "On your phone, connect to the SAME Wi-Fi and open:"
Write-Host "  https://${ip}:8501" -ForegroundColor Yellow
Write-Host ""
Write-Host "NOTE: In phone browser (Chrome/Safari), tap 'Advanced' -> 'Proceed (unsafe)'."
Write-Host "This grants camera permissions to stream your phone camera into QuickPick!"
Write-Host ""
Write-Host "========================================================" -ForegroundColor Cyan

Push-Location $PSScriptRoot
try {
    & "$PSScriptRoot\venv\Scripts\python.exe" "$PSScriptRoot\run_dashboard_phone.py"
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
finally {
    Pop-Location
}
