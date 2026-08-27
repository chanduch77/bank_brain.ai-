from __future__ import annotations

import socket
import subprocess
import sys
import time

import httpx
import pytest

from bankbrain.perception.browser_surface import BrowserSurface


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def legacycore_url():
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "bankbrain.legacycore.app:app", "--port", str(port), "--log-level", "warning"],
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            httpx.get(f"{url}/login.asp", timeout=1)
            break
        except httpx.HTTPError:
            time.sleep(0.2)
    else:
        proc.terminate()
        raise RuntimeError("LegacyCore did not start in time")
    yield url
    proc.terminate()
    proc.wait(timeout=5)


@pytest.fixture()
def surface():
    s = BrowserSurface(headless=True)
    yield s
    s.close()
