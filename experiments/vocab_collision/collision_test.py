"""Invert every vocabulary entry against the PoC layer-0 table under simulated cache noise."""

import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from parse_state import parse
from tt_common import TT_CONTROL, TT_NORMAL, TT_UNUSED, TT_USER_DEFINED, Model, unrotate

from recovery import REPO
from recovery.engine_table import build, q8_0, to_f16

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FAILING = os.path.join(RESULTS, "failing_tokens.json")
PER_TOKEN = os.path.join(RESULTS, "per_token.npz")
TOP_K = 8  # candidates re-ranked exactly per query
TYPE_NAMES = {
    TT_NORMAL: "normal",
    TT_CONTROL: "control",
    TT_USER_DEFINED: "user_defined",
    TT_UNUSED: "unused",
}
CHATML = {"<|im_start|>", "<|im_end|>", "<|endoftext|>"}


def rel(a, b):
    """Return the row-wise relative error of a against b."""
    return np.linalg.norm(a - b, axis=1) / (np.linalg.norm(b, axis=1) + 1e-12)


def load_sweep():
    """Return (failing token ids, per-token arrays) written by collision_test, or exit."""
    for path in (FAILING, PER_TOKEN):
        if not os.path.exists(path):
            sys.exit(f"{path} not found. Run experiments.vocab_collision.collision_test first.")
    with open(FAILING, encoding="utf-8") as f:
        return json.load(f), np.load(PER_TOKEN)


def update_results(section, data, results=RESULTS):
    """Replace one section of <results>/results.json, keeping the others, and print it."""
    path = os.path.join(results, "results.json")
    res = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            res = json.load(f)
    res[section] = data
    os.makedirs(results, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(section, json.dumps(data, indent=1), flush=True)


def poc_slots(poc):
    """Return {config: [slot files]} for the PoC runs that have slot files."""
    out = {}
    for run in sorted(glob.glob(os.path.join(poc, "runs", "*", "slots"))):
        paths = sorted(glob.glob(os.path.join(run, "*.bin")))
        if paths:
            out[os.path.basename(os.path.dirname(run))] = paths
    return out


def validate(poc, engine_v, table_v):
    """Return the median plain-table and largest engine-model V error per PoC config."""
    out = {}
    for cfg, paths in poc_slots(poc).items():
        ids, v = [], []
        for p in paths:
            st = parse(p, want_layers=(0,))
            s = next(x for x in st["streams"] if x["cell_count"])
            ids.append(st["tokens"][s["pos"]])
            v.append(s["V"][0])
            n_rot_v = s["n_rot_v"]
        ids, v = np.concatenate(ids), np.concatenate(v)
        if n_rot_v:
            plain, model = (q8_0(unrotate(t[ids], n_rot_v)) for t in (table_v, engine_v))
        else:
            plain, model = table_v[ids], to_f16(engine_v[ids])
        out[cfg] = {
            "cells": len(ids),
            "n_rot_v": int(n_rot_v),
            "v_err_plain_table_p50": float(np.median(rel(plain, v))),
            "v_err_engine_model_max": float(rel(model, v).max()),
        }
    return out


def sweep(queries, table, truth, batch):
    """Return each query's distance to its true row, to the nearest other row, and that row."""
    n, workers = len(queries), os.cpu_count() or 1
    table = table.astype(np.float64)  # float32 cannot rank rows within 1e-3 of each other
    tn = (table * table).sum(1)
    d_true, d_other, other = np.empty(n), np.empty(n), np.empty(n, np.int64)
    with ThreadPoolExecutor(workers) as pool:
        for a in range(0, n, batch):
            x = queries[a : a + batch].astype(np.float64)
            t = truth[a : a + batch]
            d = tn[None, :] - 2.0 * (x @ table.T)
            d[np.arange(len(x)), t] = np.inf
            parts = np.array_split(d, workers)
            cand = np.concatenate(
                list(pool.map(lambda r: np.argpartition(r, TOP_K, axis=1)[:, :TOP_K], parts))
            )
            # exact distances, so duplicates stay at 0
            dc = np.linalg.norm(x[:, None, :] - table[cand], axis=2)
            best = dc.argmin(1)
            rows = np.arange(len(x))
            other[a : a + len(x)] = cand[rows, best]
            d_other[a : a + len(x)] = dc[rows, best]
            d_true[a : a + len(x)] = np.linalg.norm(x - table[t], axis=1)
    return d_true, d_other, other


def main():
    """Validate the engine model, sweep S0-S2, and write the cited numbers."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--poc", default=os.path.join(REPO, "poc"), help="poc dir with models/, work/, runs/"
    )
    ap.add_argument("--batch", type=int, default=2048)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    m = Model(os.path.join(a.poc, "models", "qwen3-4b.gguf"))
    ttype = np.array(m.token_type)
    table_v = np.load(os.path.join(a.poc, "work", "qwen3-4b_l0_tables.npz"))["V"].astype(np.float32)
    engine_v = build(m)
    validation = validate(a.poc, engine_v, table_v)
    n_rot_v = next(v["n_rot_v"] for v in validation.values() if v["n_rot_v"])

    truth = np.arange(m.n_vocab)
    scenarios = {
        "S0_table_itself": table_v,  # defines the cluster: each row against its neighbours
        "S1_engine_f16": to_f16(engine_v),
        "S2_engine_q8_0": unrotate(q8_0(unrotate(engine_v, n_rot_v)), n_rot_v),
    }
    per_token, failing, summary = {}, set(), {}
    for name, queries in scenarios.items():
        d_true, d_other, other = sweep(queries, table_v, truth, a.batch)
        per_token |= {f"{name}_d_true": d_true, f"{name}_d_other": d_other, f"{name}_other": other}
        fail = d_other <= d_true
        failing.update(int(t) for t in np.flatnonzero(fail))
        print(f"[{name}] {int(fail.sum())} fail, {time.time() - t0:.0f}s", flush=True)
        if name == "S0_table_itself":
            continue  # the query is the table row itself, so it has no error or margin
        with np.errstate(divide="ignore", invalid="ignore"):
            margin = d_other / d_true
        user = ttype == TT_USER_DEFINED
        summary[name] = {
            "recovered_non_pad": int((~fail & (ttype != TT_UNUSED)).sum()),
            "v_err_max": float((d_true / np.linalg.norm(queries, axis=1)).max()),
            "user_defined_failing": int((fail & user).sum()),
            "user_defined_min_margin": float(margin[user].min()),
        }

    _, inv, cnt = np.unique(
        np.asarray(m.tensors["token_embd.weight"].data),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    failing = sorted(failing)
    os.makedirs(RESULTS, exist_ok=True)
    np.savez_compressed(PER_TOKEN, **per_token)
    with open(FAILING, "w", encoding="utf-8") as f:
        json.dump(failing, f)
    s1, s2 = summary["S1_engine_f16"], summary["S2_engine_q8_0"]
    update_results("validation", validation)
    update_results(
        "sweep",
        {
            "seconds": round(time.time() - t0),
            "non_pad_entries": int((ttype != TT_UNUSED).sum()),
            **{k: {"f16": s1[k], "q8_0": s2[k]} for k in s1},
            "exact_duplicate_tokens": int((cnt[inv.ravel()] > 1).sum()),
            "exact_duplicate_groups": int((cnt > 1).sum()),
            "failing_tokens": len(failing),
            "failing_by_type": {
                nm: int((ttype[failing] == t).sum()) for t, nm in TYPE_NAMES.items()
            },
            "chatml_tokens_failing": sum(m.vocab[t] in CHATML for t in failing),
        },
    )


if __name__ == "__main__":
    main()
