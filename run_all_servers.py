"""
Launch both Desktop and Phone QuickPick servers simultaneously.
- Phone Server (HTTPS): port 8501 (phone camera over Wi-Fi)
- Desktop Server (HTTP): port 8502 (PC webcam and controls)
"""

import sys
import time
import socket
import subprocess
from pathlib import Path


def get_local_ip():
    """Find the active local network IP address."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def main():
    project_dir = Path(__file__).resolve().parent
    phone_script = project_dir / "dashboard_phone.py"
    desktop_script = project_dir / "dashboard.py"
    certificate = project_dir / "cert.pem"
    private_key = project_dir / "key.pem"
    venv_python = project_dir / "venv" / "Scripts" / "python.exe"
    executable = str(venv_python) if venv_python.is_file() else sys.executable

    required_files = [phone_script, desktop_script, certificate, private_key]
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required launch file(s) not found:\n  " + "\n  ".join(missing))

    for port in (8501, 8502):
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(
                    f"Port {port} is already in use. Close the other QuickPick launcher "
                    "or change the port before starting both servers."
                )
        finally:
            probe.close()

    local_ip = get_local_ip()

    print("=" * 65)
    print("       QuickPick AI - All Servers Unified Launcher")
    print("=" * 65)
    print()
    print("  [1] Phone HTTPS Server (Port 8501):")
    print(f"      -> Phone URL : https://{local_ip}:8501")
    print("         (Connect phone to same Wi-Fi, open in Chrome/Safari)")
    print()
    print("  [2] Desktop Local Server (Port 8502):")
    print("      -> PC URL    : http://localhost:8502")
    print("         (For testing directly on your laptop/PC)")
    print()
    print("  Press Ctrl+C in this terminal to stop both servers.")
    print("=" * 65)
    print()

    # 1. Start Phone server (HTTPS on 8501)
    phone_cmd = [
        executable,
        "-m",
        "streamlit",
        "run",
        str(phone_script),
        f"--server.sslCertFile={certificate}",
        f"--server.sslKeyFile={private_key}",
        "--server.address=0.0.0.0",
        "--server.port=8501",
        "--server.headless=true",
    ]
    p_phone = subprocess.Popen(phone_cmd, cwd=project_dir)

    # 2. Start Desktop server (HTTP on 8502)
    desktop_cmd = [
        executable,
        "-m",
        "streamlit",
        "run",
        str(desktop_script),
        "--server.address=0.0.0.0",
        "--server.port=8502",
        "--server.headless=true",
    ]
    p_desktop = subprocess.Popen(desktop_cmd, cwd=project_dir)

    try:
        while True:
            time.sleep(1)
            if p_phone.poll() is not None:
                print("Phone server stopped.")
                break
            if p_desktop.poll() is not None:
                print("Desktop server stopped.")
                break
    except KeyboardInterrupt:
        print("\nStopping all servers...")
    finally:
        p_phone.terminate()
        p_desktop.terminate()
        print("All servers stopped successfully.")


if __name__ == "__main__":
    main()
