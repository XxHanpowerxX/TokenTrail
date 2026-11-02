"""Run llama-server for one prompt and save its slot."""

import os
import subprocess
import time
from contextlib import contextmanager

import requests


@contextmanager
def server(exe, model, args, port, log_path, threads=None):
    """Start llama-server, wait until it is healthy and yield its base URL; stop it on exit."""
    base = f"http://127.0.0.1:{port}"
    threads = threads or os.cpu_count() or 1
    cmd = [exe, "-m", model, "--host", "127.0.0.1", "--port", str(port), "-t", str(threads)]
    cmd += ["--no-webui", *args]
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(600):
                try:
                    if requests.get(f"{base}/health", timeout=2).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited, see {log_path}")
                time.sleep(1)
            else:
                raise TimeoutError(f"llama-server not healthy after 600 s, see {log_path}")
            yield base
        finally:
            proc.terminate()
            proc.wait(60)


def save_slot(base, filename):
    """Save slot 0 as filename in the server's --slot-save-path."""
    requests.post(
        f"{base}/slots/0?action=save", json={"filename": filename}, timeout=600
    ).raise_for_status()
