"""Run the sweep's failing tokens through llama-server and invert the saved slots with PoC E2."""

import argparse
import os
import sys

import numpy as np
import requests
from e2_invert import invert_file
from tt_common import TT_NORMAL, Inverter, Model, token_bytes

from experiments.llama_server import save_slot, server
from experiments.vocab_collision.collision_test import HERE, load_sweep, update_results
from recovery import REPO

REACHED = os.path.join(HERE, "results", "tokenizer_reached.npz")
CACHES = {"f16": ["-fa", "off"], "q8_0": ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]}
CHARS_PER_REQUEST = 20000  # code points per /tokenize call
THREADS = 16  # used for the recorded slot files


def add_server_args(ap):
    """Add the options shared by the scripts that run llama-server."""
    ap.add_argument("--poc", default=os.path.join(REPO, "poc"), help="poc dir with models/, work/")
    ap.add_argument("--server", help="llama-server binary (default: poc/third_party/llama-bin)")
    ap.add_argument("--slots", required=True, help="directory for the slot files, 300+ MB each")
    ap.add_argument("--threads", type=int, default=THREADS)


def poc_paths(a):
    """Return (server binary, model, PoC table) for parsed arguments."""
    exe = a.server or os.path.join(a.poc, "third_party", "llama-bin", "llama-server.exe")
    model = os.path.join(a.poc, "models", "qwen3-4b.gguf")
    return exe, model, os.path.join(a.poc, "work", "qwen3-4b_l0_tables.npz")


def tokenize(base, text):
    """Tokenize text with the running server, without special tokens."""
    r = requests.post(
        f"{base}/tokenize",
        json={"content": text, "add_special": False, "parse_special": False},
        timeout=900,
    )
    return r.json()["tokens"]


def text_reachable(base, m, tokens):
    """Return (tokens some text produces, how many tokens are the only token of their own text)."""
    seen, alone = set(), 0
    for t in tokens:
        if m.token_type[t] != TT_NORMAL:
            continue
        s = token_bytes(m, t).decode("utf-8", "ignore")
        if s:
            ids = tokenize(base, s)
            seen.update(ids)
            if ids == [t]:
                alone += 1
    chars = [chr(c) for c in range(0x20, 0x110000) if not 0xD800 <= c < 0xE000]
    for a in range(0, len(chars), CHARS_PER_REQUEST):
        seen.update(tokenize(base, "\n".join(chars[a : a + CHARS_PER_REQUEST])))
    return seen, alone


def save_prompt_slot(a, name, cache_args, ids, before=None):
    """Evaluate ids as a raw prompt in llama-server and save slot 0 as <slots>/<name>.bin."""
    exe, model, _ = poc_paths(a)
    os.makedirs(a.slots, exist_ok=True)
    args = ["-c", str(len(ids) + 16), "-np", "1", "--seed", "42"]
    args += ["--slot-save-path", os.path.abspath(a.slots) + os.sep, *cache_args]
    with server(exe, model, args, a.port, os.path.join(a.slots, name + ".log"), a.threads) as b:
        if before:
            before(b)
        requests.post(
            f"{b}/completion",
            json={"prompt": ids, "n_predict": 1, "temperature": 0, "cache_prompt": True},
            timeout=3600,
        ).raise_for_status()
        save_slot(b, name + ".bin")
    return os.path.join(a.slots, name + ".bin")


def poc_e2(inv, path, ids):
    """Return (cells PoC E2 gets right, median K error of its picks) for a slot of prompt ids."""
    r = invert_file(inv, path)
    n = len(ids)
    if not np.array_equal(r["state"]["tokens"][r["pos"]][:n], ids):
        raise RuntimeError("stored tokens differ from the prompt")
    return int((r["ids"][:n] == ids).sum()), float(np.median(r["k_err"][:n]))


def main():
    """Run the real-engine check and the tokenizer reach test."""
    ap = argparse.ArgumentParser(description=__doc__)
    add_server_args(ap)
    ap.add_argument("--port", type=int, default=8291)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ids = np.array(load_sweep()[0])
    _, model, tables = poc_paths(a)
    m = Model(model)
    reach = {}

    def tokenizer_check(base):
        seen, alone = text_reachable(base, m, ids.tolist())
        hit = [int(t) for t in ids if t in seen]
        np.savez(REACHED, tokens=np.array(hit, np.int64))
        reach.update(tokenizer_reached_from_text=len(hit), tokenizer_reached_by_own_text=alone)

    inv = Inverter(tables, m)
    correct, k_err = {}, {}
    for cache, cache_args in CACHES.items():
        before = tokenizer_check if cache == "f16" else None
        path = save_prompt_slot(a, f"cluster_{cache}", cache_args, ids.tolist(), before)
        correct[cache], k_err[cache] = poc_e2(inv, path, ids)
    update_results(
        "real_engine",
        {
            "failing_tokens_tested": len(ids),
            "poc_e2_correct": correct,
            "k_err_median_of_chosen_token": k_err,
            **reach,
        },
    )


if __name__ == "__main__":
    main()
