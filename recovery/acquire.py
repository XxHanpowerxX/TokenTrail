"""Acquire the cluster and mixed slot files (F16 and q8_0) with llama-server."""

import os

import numpy as np
import requests
from tt_common import Model

from recovery import REPO
from recovery.llama_server import save_slot, server

CLUSTER_TOKENS = os.path.join(REPO, "recovery", "data", "cluster_tokens.txt")
CACHES = {"f16": ["-fa", "off"], "q8_0": ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]}
MIXED_RANDOM, MIXED_SEED = 6000, 3215


def acquire_all(poc: str, slots: str, port: int, threads: int) -> None:
    """Write cluster_{f16,q8_0}.bin and the mixed holdout_{f16,q8_0}.bin into slots."""
    exe = os.path.join(poc, "third_party", "llama-bin", "llama-server.exe")
    model = os.path.join(poc, "models", "qwen3-4b.gguf")
    os.makedirs(slots, exist_ok=True)
    ids = read_tokens(CLUSTER_TOKENS)
    mixed = mixed_tokens(ids, Model(model).n_vocab)
    for cache, cache_args in CACHES.items():
        for name, prompt in ((f"cluster_{cache}", ids), (f"holdout_{cache}", mixed)):
            acquire(exe, model, os.path.abspath(slots), name, cache_args, prompt, port, threads)


def acquire(exe, model, slots, name, cache_args, ids, port, threads) -> None:
    """Evaluate prompt ids in llama-server and save the slot as <slots>/<name>.bin."""
    args = ["-c", str(len(ids) + 16), "-np", "1", "--seed", "42"]
    args += ["--slot-save-path", slots + os.sep, *cache_args]
    log = os.path.join(slots, name + ".server.log")
    with server(exe, model, args, port, log, threads) as base:
        r = requests.post(
            f"{base}/completion",
            json={"prompt": ids, "n_predict": 1, "temperature": 0, "cache_prompt": True},
            timeout=3600,
        ).json()
        print(name, "tokens_evaluated", r.get("tokens_evaluated"), flush=True)
        save_slot(base, name + ".bin")


def read_tokens(path: str) -> list[int]:
    """Return the whitespace-separated token ids in a text file, skipping '#' lines."""
    with open(path, encoding="utf-8") as f:
        return [int(t) for line in f if not line.startswith("#") for t in line.split()]


def mixed_tokens(ids: list[int], n_vocab: int, seed: int = MIXED_SEED) -> list[int]:
    """Return ids shuffled together with MIXED_RANDOM distinct random vocabulary tokens."""
    rng = np.random.default_rng(seed)
    mixed = np.concatenate([ids, rng.choice(n_vocab, MIXED_RANDOM, replace=False)])
    return [int(t) for t in rng.permutation(mixed)]
