import os
from pathlib import Path
import subprocess
import time

import pytest


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows file sharing and PowerShell")
SCRIPT = Path(__file__).resolve().parents[1] / "windows/prepare_maintenance.ps1"


def test_setup_requests_client_exit(tmp_path):
    from windows.miniskydive_win import _maintenance_locked

    runs = tmp_path / "runs"
    runs.mkdir()
    signal = runs / ".maintenance"
    with (runs / "client.log").open("wb") as log:
        proc = subprocess.Popen(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy",
                                 "Bypass", "-File", str(SCRIPT), "-InstallRoot", str(tmp_path)])
        try:
            deadline = time.monotonic() + 12
            while not _maintenance_locked(signal) and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(.05)
            assert _maintenance_locked(signal)
        finally:
            log.close()
            proc.wait(timeout=15)
    assert proc.returncode == 0
    assert not _maintenance_locked(signal)


@pytest.mark.parametrize("status", [200, 409])
def test_residual_backend_respects_sessions(tmp_path, status):
    """Real Windows process, random loopback port, isolated fake backend."""
    import sys

    root = tmp_path / "test install"
    pkg = root / "skydive_agent"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").touch()
    (root / "runs").mkdir()
    (pkg / "cli.py").write_text("""
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        assert self.path == '/v1/shutdown'
        assert self.rfile.read(int(self.headers['Content-Length'])) == b'{}'
        Path('requested').touch()
        self.send_response(STATUS)
        self.end_headers()

with open('runs/brain.log', 'wb'), HTTPServer(('127.0.0.1', int(sys.argv[-1])), Handler) as server:
    Path('ready').touch()
    server.handle_request()
    if STATUS == 409:
        server.handle_request()
""".replace("STATUS", str(status)), encoding="utf8")
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "skydive_agent.cli", "serve", "--config",
                             str(root / "config.toml"), "--target", "windows", "--live",
                             "--host", "127.0.0.1", "--port", str(port)], cwd=root)
    try:
        deadline = time.monotonic() + 10
        while not (root / "ready").exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(.1)
        assert (root / "ready").exists()
        result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy",
                                 "Bypass", "-File", str(SCRIPT), "-InstallRoot", str(root)], timeout=35)
        assert (root / "requested").exists()
        if status == 409:
            assert result.returncode != 0 and proc.poll() is None
        else:
            assert result.returncode == 0 and proc.wait(timeout=3) == 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)
