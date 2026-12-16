"""Start / stop EDMORE's SEM twin (option A) from Python, so a notebook needs no terminal.

    from sem3d.twin import ensure_twin, stop_twin
    ensure_twin()          # starts `python -m sem_twin` in the background if nothing answers on port 8300
    ...
    stop_twin()            # only stops a twin this Python process started

The twin page (live view of what the scripts do) is http://127.0.0.1:8310.
"""
from __future__ import annotations

import socket
import subprocess
import sys
import time

from .env import EDMORE_ROOT, OUTPUTS

HOST, API_PORT, PAGE_URL = "127.0.0.1", 8300, "http://127.0.0.1:8310"
_proc = None


def twin_running(host: str = HOST, port: int = API_PORT) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def ensure_twin(timeout_s: float = 180.0, verbose: bool = True) -> bool:
    """Make sure the SEM twin answers on port 8300; start it if needed. Returns True when it is up."""
    global _proc
    if twin_running():
        if verbose:
            print("SEM twin already running (EM API %s:%d, page %s)" % (HOST, API_PORT, PAGE_URL))
        return True
    cwd = EDMORE_ROOT / "vendor" / "sem-twin"
    if not cwd.is_dir():
        raise FileNotFoundError("%s missing: run  git submodule update --init" % cwd)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    log = open(OUTPUTS / "twin.log", "a", encoding="utf-8")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    _proc = subprocess.Popen([sys.executable, "-X", "utf8", "-m", "sem_twin", "--no-browser", "--no-workbench"],
                             cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if twin_running():
            if verbose:
                print("SEM twin started in %.0f s (EM API %s:%d, page %s; log outputs/twin.log)"
                      % (time.time() - t0, HOST, API_PORT, PAGE_URL))
            return True
        if _proc.poll() is not None:
            raise RuntimeError("the SEM twin exited (code %s): see outputs/twin.log" % _proc.returncode)
        time.sleep(1.0)
    raise TimeoutError("the SEM twin did not answer within %.0f s: see outputs/twin.log" % timeout_s)


def stop_twin(verbose: bool = True):
    """Stop the twin started by ensure_twin in this process (a twin started elsewhere is left alone)."""
    global _proc
    if _proc is not None and _proc.poll() is None:
        _proc.terminate()
        _proc.wait(timeout=20)
        if verbose:
            print("SEM twin stopped")
    _proc = None
