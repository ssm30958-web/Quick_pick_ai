"""Launch the phone-accessible QuickPick dashboard over HTTPS."""

import os
import socket
import subprocess
import sys
from pathlib import Path


def get_local_ip():
    """Find the active local network IP address."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Does not actually send data; used to determine outgoing interface
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def main():
    project_dir = Path(__file__).resolve().parent
    dashboard = project_dir / "dashboard_phone.py"
    certificate = project_dir / "cert.pem"
    private_key = project_dir / "key.pem"

    for required_file in (dashboard, certificate, private_key):
        if not required_file.is_file():
            raise FileNotFoundError(f"Required launch file not found: {required_file}")

    local_ip = get_local_ip()

    print("=" * 60)
    print("  QuickPick AI Phone Server (HTTPS Mode)")
    print("=" * 60)
    print()
    print("  PC Local URL : https://localhost:8501")
    print(f"  Phone URL    : https://{local_ip}:8501")
    print()
    print("  Instructions for Phone:")
    print("    1. Connect phone to the SAME Wi-Fi network.")
    print(f"    2. Open Chrome/Safari and visit: https://{local_ip}:8501")
    print("    3. Tap 'Advanced' -> 'Proceed (unsafe)'.")
    print("    4. Select 'Back Camera' and tap START.")
    print("=" * 60)
    print()

    # Use the venv python if available
    venv_python = project_dir / "venv" / "Scripts" / "python.exe"
    executable = str(venv_python) if venv_python.is_file() else sys.executable

    command = [
        executable,
        "-m",
        "streamlit",
        "run",
        str(dashboard),
        f"--server.sslCertFile={certificate}",
        f"--server.sslKeyFile={private_key}",
        "--server.address=0.0.0.0",
        "--server.port=8501",
        "--server.headless=true",
    ]

    try:
        subprocess.run(command, cwd=project_dir, check=True)
    except KeyboardInterrupt:
        raise SystemExit(0) from None


if __name__ == "__main__":
    main()
