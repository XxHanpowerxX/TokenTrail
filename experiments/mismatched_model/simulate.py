"""Invert every token's layer-0 V, as each suspect file makes it, against the examiner's tables."""

import argparse
import hashlib
import os
import sys
import time

import numpy as np
from tt_common import TT_UNUSED, Model, unrotate

from experiments.vocab_collision.audit_checks import CLUSTER_GAP
from experiments.vocab_collision.collision_test import rel, sweep, update_results
from recovery import REPO
from recovery.engine_table import build, load, to_cache
from recovery.verdicts import NOISE_REL, Status, candidates, verdicts

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
EXAMINER = "qwen3-4b.gguf"
SUSPECTS = (
    EXAMINER,  # control: the exact file
    "Qwen3-4B-Thinking-2507-Q8_0.gguf",
    "Qwen3-4B-Thinking-2507-Q6_K.gguf",
    "Qwen3-4B-Thinking-2507-Q4_K_M.gguf",
)
V_PATH = ("token_embd.weight", "blk.0.attn_norm.weight", "blk.0.attn_v.weight")
N_ROT_V = 64  # V rotation of a q8_0 cache in b11793; real_engine checks it against the slots
CACHES = {"f16": ("F16", 0), "q8_0": ("Q8_0", N_ROT_V)}


def examiner(poc):
    """Return (examiner model, its engine tables)."""
    m = Model(os.path.join(poc, "models", EXAMINER))
    return m, load(m, os.path.join(REPO, "work", "engine_tables.npz"))


def suspect(poc, name, m_e):
    """Return (model, hash of the tensors its layer-0 V is made from) for a suspect file."""
    m = Model(os.path.join(poc, "models", name))
    if m.vocab != m_e.vocab:
        raise SystemExit(f"{name}: vocabulary differs from the examiner's")
    h = hashlib.sha256()
    for n in V_PATH:
        h.update(np.asarray(m.tensors[n].data).tobytes())
    return m, h.hexdigest()


def pct(x, q):
    """Return percentiles q of x, keyed p<q>."""
    return {f"p{p}": float(v) for p, v in zip(q, np.percentile(x, q), strict=True)}


def cluster(poc_v, batch):
    """Return, per token, whether its nearest other PoC table row is within CLUSTER_GAP."""
    _, d_other, _ = sweep(poc_v, poc_v, np.arange(len(poc_v)), batch)
    with np.errstate(divide="ignore", invalid="ignore"):
        return d_other / np.linalg.norm(poc_v, axis=1) < CLUSTER_GAP


def score(stored, n_rot, v_type, poc_v, table, tokens, outside, batch):
    """Score stored V rows (one per token) against the PoC table and the examiner engine table.

    outside marks the tokens outside the near-duplicate cluster.
    """
    gap = rel(stored, table.rows[table.row_of[tokens]])
    d_true, d_other, _ = sweep(unrotate(stored, n_rot), poc_v, tokens, batch)
    poc_margin = d_other / d_true
    r = verdicts(table, stored, tokens, NOISE_REL[v_type])
    conf = r.status == Status.CONFIDENT
    return {
        "v_gap_to_examiner_row": pct(gap, (50, 99, 100)),
        "poc_vnn": {
            "recovered": int((d_other > d_true).sum()),
            "failed_outside_cluster": int(((d_other <= d_true) & outside).sum()),
            "margin_below_2": int((poc_margin < 2).sum()),
            "margin": pct(poc_margin, (5, 50)),
        },
        "e2v2": {
            **{s.value: int((r.status == s).sum()) for s in Status if s != Status.RESOLVED_E1},
            "open_outside_cluster": int((~conf & outside).sum()),
            "confident_wrong": int((r.ids[conf] != tokens[conf]).sum()),
            "truth_not_in_candidates": sum(
                int(tokens[i]) not in candidates(table, c) for i, c in r.cells.items()
            ),
            "margin": pct(r.margin, (5, 50)),
        },
    }


def main():
    """Score every suspect file and cache type, and write the simulation section."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--poc", default=os.path.join(REPO, "poc"), help="poc dir with models/, work/")
    ap.add_argument("--batch", type=int, default=2048)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    m_e, eng_e = examiner(a.poc)
    poc_v = np.load(os.path.join(a.poc, "work", "qwen3-4b_l0_tables.npz"))["V"].astype(np.float32)
    tokens = np.flatnonzero(np.array(m_e.token_type) != TT_UNUSED)
    outside = ~cluster(poc_v, a.batch)[tokens]
    out = {"non_pad_tokens": len(tokens), "cluster_tokens": int((~outside).sum())}
    done = {}
    for name in SUSPECTS:
        m, key = suspect(a.poc, name, m_e)
        if key in done:  # byte-identical inputs give identical rows
            out[name] = {"same_layer0_v_tensors_as": done[key]}
            continue
        done[key] = name
        v = build(m)[tokens]
        out[name] = {"attn_v_type": m.tensors["blk.0.attn_v.weight"].tensor_type.name}
        for cache, (v_type, n_rot) in CACHES.items():
            table = eng_e.for_cache(v_type, n_rot)
            out[name][cache] = score(
                to_cache(v, v_type, n_rot), n_rot, v_type, poc_v, table, tokens, outside, a.batch
            )
            print(name, cache, f"{time.time() - t0:.0f}s", out[name][cache], flush=True)
    update_results("simulation", out, RESULTS)


if __name__ == "__main__":
    main()
