"""Acquire the cluster slot files: every token the collision test failed on, as a raw prompt.

Tokens come from data/cluster_tokens.json (the 2,172 failures of experiments/vocab_collision).
Writes cluster_{f16,q8_0}.bin in id order, and holdout_{f16,q8_0}.bin with the same tokens shuffled
among 6,000 random vocabulary tokens, so positions and batch layout differ from the files the
thresholds were picked on. Slot files are never committed; recovery/score.py records their hashes.

  python recovery/make_cluster_slots.py --poc <poc dir with models/ and third_party/> --slots <dir>
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = {"cluster_f16": ["-fa", "off"], "cluster_q8_0": ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]}


def acquire(server, model, slots, name, args, ids, port):
    base = f"http://127.0.0.1:{port}"
    cmd = [server, "-m", model, "-c", str(len(ids) + 16), "-np", "1", "--slot-save-path", slots + os.sep,
           "--seed", "42", "-t", "16", "--host", "127.0.0.1", "--port", str(port), "--no-webui"] + args
    with open(os.path.join(slots, name + ".server.log"), "wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(600):
                try:
                    if requests.get(f"{base}/health", timeout=2).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                if proc.poll() is not None:
                    raise RuntimeError("llama-server exited, see its log")
                time.sleep(1)
            r = requests.post(f"{base}/completion", json={"prompt": ids, "n_predict": 1, "temperature": 0,
                                                          "cache_prompt": True}, timeout=3600).json()
            print(name, "tokens_evaluated", r.get("tokens_evaluated"), flush=True)
            requests.post(f"{base}/slots/0?action=save", json={"filename": name + ".bin"}, timeout=600).raise_for_status()
        finally:
            proc.terminate()
            proc.wait(60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poc", required=True)
    ap.add_argument("--slots", required=True)
    ap.add_argument("--port", type=int, default=8292)
    a = ap.parse_args()
    ids = json.load(open(os.path.join(HERE, "data", "cluster_tokens.json"), encoding="utf-8"))["tokens"]
    server = os.path.join(a.poc, "third_party", "llama-bin", "llama-server.exe")
    model = os.path.join(a.poc, "models", "qwen3-4b.gguf")
    os.makedirs(a.slots, exist_ok=True)
    rng = np.random.default_rng(3215)
    mixed = np.concatenate([ids, rng.choice(151936, 6000, replace=False)])
    holdout = [int(t) for t in rng.permutation(mixed)]
    for name, args in CONFIGS.items():
        acquire(server, model, os.path.abspath(a.slots), name, args, ids, a.port)
        acquire(server, model, os.path.abspath(a.slots), name.replace("cluster", "holdout"), args, holdout, a.port)


if __name__ == "__main__":
    main()
