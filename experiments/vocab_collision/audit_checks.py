"""Check which failing tokens text can produce, where the cluster ends, and a real sample."""

import argparse
import os
import re
import unicodedata

import numpy as np
from tt_common import TT_NORMAL, Inverter, Model, token_bytes

from experiments.vocab_collision.collision_test import HERE, load_sweep, update_results
from experiments.vocab_collision.real_cluster_check import (
    CACHES,
    REACHED,
    add_server_args,
    poc_e2,
    poc_paths,
    save_prompt_slot,
)

# A BPE token is a piece of one regex match. Matches are approximately
# [^\r\n L N]?L+ | N | ' '?[^\s L N]+ | whitespace.
PIECE = re.compile(r"[Os]?L*|s?O+s*|N|s+")
CLUSTER_GAP = 0.02  # S0 nearest-row gap, as a fraction of row norm, that defines the cluster
GAP_EDGES = [CLUSTER_GAP, 0.05, 0.1]  # where the smallest margin outside is reported
LOW_MARGIN = 5  # sample tokens below this simulated F16 margin were included on purpose
SAMPLE = os.path.join(HERE, "sample_tokens.txt")


def klass(c):
    """Classify a character as letter (L), number (N), space (s) or other (O) for PIECE."""
    if c.isspace():
        return "s"
    cat = unicodedata.category(c)[0]
    return cat if cat in ("L", "N") else "O"


def load_sample():
    """Return the token ids in sample_tokens.txt."""
    with open(SAMPLE, encoding="utf-8") as f:
        return np.array([int(t) for line in f if not line.startswith("#") for t in line.split()])


def regex_reach(m, failing, tokenizer_hit):
    """Count failing normal tokens by whether the split regex allows them as one piece."""
    out = {"not_producible_by_regex": 0, "allowed_by_regex": 0, "partial_utf8_undecided": 0}
    contradictions = 0
    for t in failing:
        if m.token_type[t] != TT_NORMAL:
            continue
        try:
            s = token_bytes(m, t).decode("utf-8")
        except UnicodeDecodeError:
            out["partial_utf8_undecided"] += 1
            continue
        allowed = PIECE.fullmatch("".join(klass(c) for c in s)) is not None
        out["allowed_by_regex" if allowed else "not_producible_by_regex"] += 1
        if allowed != (t in tokenizer_hit):
            contradictions += 1
    return out | {"regex_contradictions_with_tokenizer": contradictions}


def main():
    """Run the checks and write the audit section of results/results.json."""
    ap = argparse.ArgumentParser(description=__doc__)
    add_server_args(ap)
    ap.add_argument("--port", type=int, default=8292)
    a = ap.parse_args()
    if not os.path.exists(REACHED):
        raise SystemExit(f"{REACHED} not found. Run real_cluster_check first.")
    _, model, tables = poc_paths(a)
    m = Model(model)
    failing, z = load_sweep()
    fail = np.zeros(m.n_vocab, bool)
    fail[failing] = True
    out = regex_reach(m, failing, set(np.load(REACHED)["tokens"].tolist()))

    # the cluster, defined without the failures: tokens whose nearest other table row is close
    row_norm = np.linalg.norm(np.load(tables)["V"].astype(np.float32), axis=1)
    gap = z["S0_table_itself_d_other"] / row_norm
    with np.errstate(divide="ignore", invalid="ignore"):
        margin = {
            c: z[f"{s}_d_other"] / z[f"{s}_d_true"]
            for c, s in (("f16", "S1_engine_f16"), ("q8_0", "S2_engine_q8_0"))
        }
    outside = {e: ~(gap < e) for e in GAP_EDGES}
    out |= {
        "cluster_tokens_s0_gap_below_2pct": int((~outside[CLUSTER_GAP]).sum()),
        "failures_outside_cluster": int((fail & outside[CLUSTER_GAP]).sum()),
        "min_margin_outside_cluster": {
            c: float(v[outside[CLUSTER_GAP]].min()) for c, v in margin.items()
        },
        "min_margin_outside_by_s0_gap_f16": {
            str(e): float(margin["f16"][o].min()) for e, o in outside.items()
        },
    }

    # real engine on non-failing tokens: the committed sample
    samp = load_sample()
    inv = Inverter(tables, m)
    correct = {}
    for cache, cache_args in CACHES.items():
        path = save_prompt_slot(a, f"sample_{cache}", cache_args, samp.tolist())
        correct[cache] = poc_e2(inv, path, samp)[0]
    out |= {
        "real_sample_tokens": len(samp),
        "real_sample_low_margin_tokens": int((margin["f16"][samp] < LOW_MARGIN).sum()),
        "real_sample_poc_e2_correct": correct,
    }
    update_results("audit", out)


if __name__ == "__main__":
    main()
