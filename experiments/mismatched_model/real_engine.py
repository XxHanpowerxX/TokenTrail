"""Run the PoC conversations on each suspect file; invert its slots with the examiner tables."""

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import requests
from e2_invert import invert_file as poc_invert
from tt_common import Inverter, sha256_file

from experiments.llama_server import save_slot, server
from experiments.mismatched_model.simulate import (
    CACHES,
    EXAMINER,
    RESULTS,
    SUSPECTS,
    examiner,
    suspect,
)
from experiments.vocab_collision.collision_test import rel, update_results
from experiments.vocab_collision.real_cluster_check import CACHES as SERVER_ARGS
from experiments.vocab_collision.real_cluster_check import add_server_args, poc_paths
from recovery.engine_table import build, to_cache
from recovery.slots import invert_file
from recovery.verdicts import Status, candidates

SEED, MAX_TOKENS, CTX = 42, 300, 4096  # as poc/src/run_conversations.py --thinking off
POC_RUNS = {"f16": "fa_off_c4096", "q8_0": "fa_on_c4096_q8_0"}  # same server flags as SERVER_ARGS


def converse(base, conversations):
    """Send each scripted conversation without thinking, then save it as slot <id>.bin."""
    for conv in conversations:
        msgs = [{"role": "system", "content": conv["system"] + " /no_think"}]
        for user in conv["turns"]:
            msgs.append({"role": "user", "content": user})
            body = {"messages": msgs, "temperature": 0, "seed": SEED, "max_tokens": MAX_TOKENS}
            body["chat_template_kwargs"] = {"enable_thinking": False}
            r = requests.post(f"{base}/v1/chat/completions", json=body, timeout=1800)
            r.raise_for_status()
            reply = r.json()["choices"][0]["message"]["content"]
            msgs.append({"role": "assistant", "content": reply})
        save_slot(base, conv["id"] + ".bin")


def score(path, inv, eng_e, own_v, n_rot_v):
    """Return per-cell results for one slot, with its stored tokens (E1) as truth."""
    r = invert_file(eng_e, path)
    n_rot = next(s for s in r.state["streams"] if s["cell_count"])["n_rot_v"]
    if n_rot != n_rot_v:
        raise RuntimeError(f"{path}: V rotation {n_rot}, simulated {n_rot_v}")
    truth = r.state["tokens"][r.pos]
    p = poc_invert(inv, path)
    if not np.array_equal(p["pos"], r.pos):
        raise RuntimeError(f"{path}: PoC E2 and E2 v2 disagree on cell order")
    missing = [int(truth[i]) not in candidates(r.table, c) for i, c in r.cells.items()]
    return {
        "status": r.status.astype(str),
        "confident_wrong": (r.status == Status.CONFIDENT) & (r.ids != truth),
        "truth_not_in_candidates": np.array(missing, bool),
        "poc_e2_correct": p["ids"] == truth,
        "v_err_to_own_model": rel(r.v, to_cache(own_v[truth], r.v_type, n_rot)),
        "v_gap_to_examiner_row": rel(r.v, r.table.rows[r.table.row_of[truth]]),
    }


def summarise(cells, hashes):
    """Return the cited numbers for the slots of one suspect file and cache type."""
    cat = {k: np.concatenate([c[k] for c in cells]) for k in cells[0]}
    status = Counter(cat["status"].tolist())
    return {
        "cells": len(cat["status"]),
        "poc_e2_correct": int(cat["poc_e2_correct"].sum()),
        **{s.value: status[s.value] for s in Status if s != Status.RESOLVED_E1},
        "confident_wrong": int(cat["confident_wrong"].sum()),
        "truth_not_in_candidates": int(cat["truth_not_in_candidates"].sum()),
        "v_err_to_own_model_max": float(cat["v_err_to_own_model"].max()),
        "v_gap_to_examiner_row_p50": float(np.median(cat["v_gap_to_examiner_row"])),
        "slot_sha256": hashes,
    }


def main():
    """Acquire, score, hash and delete the slots of every suspect file and cache type."""
    ap = argparse.ArgumentParser(description=__doc__)
    add_server_args(ap)
    ap.add_argument("--port", type=int, default=8292)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    exe, _, tables = poc_paths(a)
    m_e, eng_e = examiner(a.poc)
    inv = Inverter(tables, m_e)
    with open(os.path.join(a.poc, "data", "conversations.json"), encoding="utf-8") as f:
        conversations = json.load(f)
    out = {}
    for name in SUSPECTS:
        control = name == EXAMINER  # scored on the PoC's own slots, which are evidence and kept
        m, _ = suspect(a.poc, name, m_e)
        own_v = eng_e.V if control else build(m)
        for cache, (_, n_rot_v) in CACHES.items():
            if control:
                d = os.path.join(a.poc, "runs", POC_RUNS[cache], "slots")
            else:
                d = os.path.join(os.path.abspath(a.slots), f"{name[:-5]}_{cache}")
                os.makedirs(d, exist_ok=True)
                args = ["-c", str(CTX), "-np", "1", "--jinja", "--seed", str(SEED)]
                args += ["--slot-save-path", d + os.sep, *SERVER_ARGS[cache]]
                log = os.path.join(d, "server.log")
                with server(exe, m.path, args, a.port, log, a.threads) as b:
                    converse(b, conversations)
            cells, hashes = [], {}
            for conv in conversations:
                path = os.path.join(d, conv["id"] + ".bin")
                try:
                    hashes[conv["id"]] = sha256_file(path)
                    cells.append(score(path, inv, eng_e, own_v, n_rot_v))
                finally:
                    if not control:
                        os.remove(path)
            out.setdefault(name, {})[cache] = summarise(cells, hashes)
            update_results("real_engine", out, RESULTS)


if __name__ == "__main__":
    main()
