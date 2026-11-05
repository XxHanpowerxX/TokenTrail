"""Invert every token's layer-0 V, as each suspect file makes it, against the examiner's tables."""

import argparse
import hashlib
import json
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
    "Qwen3-4B-Thinking-2507-Q2_K.gguf",  # the heaviest standard K-quant
)
V_PATH = ("token_embd.weight", "blk.0.attn_norm.weight", "blk.0.attn_v.weight")
N_ROT_V = 64  # V rotation of a q8_0 cache in b11793; real_engine checks it against the slots
STORED_FORMS = {"f16": ("F16", 0), "q8_0": ("Q8_0", N_ROT_V)}  # cache: (V type, rotation)


def examiner(poc):
    """Return (examiner model, its engine tables)."""
    model = Model(os.path.join(poc, "models", EXAMINER))
    return model, load(model, os.path.join(REPO, "work", "engine_tables.npz"))


def suspect(poc, name, m_e):
    """Return (model, hash of the tensors its layer-0 V is made from) for a suspect file."""
    model = Model(os.path.join(poc, "models", name))
    if model.vocab != m_e.vocab:
        raise ValueError(f"{name}: vocabulary differs from the examiner's")
    digest = hashlib.sha256()
    for tensor in V_PATH:
        digest.update(np.asarray(model.tensors[tensor].data).tobytes())
    return model, digest.hexdigest()


def add_models(parser):
    """Add -m/--models, which picks the suspect files to score."""
    parser.add_argument(
        "-m",
        "--models",
        nargs="+",
        choices=SUSPECTS,
        metavar="GGUF",
        help="suspect model files in <poc>/models/ to score (default: all); "
        "results for the other models are kept",
    )


def previous(section, models):
    """Return the section already in results.json when models are chosen, else {}."""
    path = os.path.join(RESULTS, "results.json")
    if not models or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle).get(section, {})


def pct(values, percentiles):
    """Return the given percentiles of values, keyed p<percentile>."""
    found = np.percentile(values, percentiles)
    return {f"p{level}": float(value) for level, value in zip(percentiles, found, strict=True)}


def cluster(poc_v, batch):
    """Return, per token, whether its nearest other PoC table row is within CLUSTER_GAP."""
    _, d_other, _ = sweep(poc_v, poc_v, np.arange(len(poc_v)), batch)
    with np.errstate(divide="ignore", invalid="ignore"):
        return d_other / np.linalg.norm(poc_v, axis=1) < CLUSTER_GAP


def score(*, stored, n_rot, v_type, poc_v, table, tokens, outside, batch):
    """Score stored V rows (one per token) against the PoC table and the examiner engine table.

    outside marks the tokens outside the near-duplicate cluster.
    """
    gap = rel(stored, table.rows[table.row_of[tokens]])
    d_true, d_other, _ = sweep(unrotate(stored, n_rot), poc_v, tokens, batch)
    poc_margin = d_other / d_true
    result = verdicts(table, stored, tokens, NOISE_REL[v_type])
    conf = result.status == Status.CONFIDENT
    missing = sum(
        int(tokens[cell]) not in candidates(table, cand) for cell, cand in result.cells.items()
    )
    return {
        "v_gap_to_examiner_row": pct(gap, (50, 99, 100)),
        "poc_vnn": {
            "recovered": int((d_other > d_true).sum()),
            "failed_outside_cluster": int(((d_other <= d_true) & outside).sum()),
            "margin_below_2": int((poc_margin < 2).sum()),
            "margin": pct(poc_margin, (5, 50)),
        },
        "e2v2": {
            **{
                kind.value: int((result.status == kind).sum())
                for kind in Status
                if kind != Status.RESOLVED_E1
            },
            "open_outside_cluster": int((~conf & outside).sum()),
            "confident_wrong": int((result.ids[conf] != tokens[conf]).sum()),
            "truth_not_in_candidates": missing,
            "margin": pct(result.margin, (5, 50)),
        },
    }


def main():
    """Score every suspect file and cache type, and write the simulation section."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poc", default=os.path.join(REPO, "poc"), help="poc dir: models/, work/")
    parser.add_argument("--batch", type=int, default=2048)
    add_models(parser)
    cli = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    start = time.time()
    m_e, eng_e = examiner(cli.poc)
    poc_npz = os.path.join(cli.poc, "work", "qwen3-4b_l0_tables.npz")
    poc_v = np.load(poc_npz)["V"].astype(np.float32)
    tokens = np.flatnonzero(np.array(m_e.token_type) != TT_UNUSED)
    outside = ~cluster(poc_v, cli.batch)[tokens]
    out = previous("simulation", cli.models)
    out.update(non_pad_tokens=len(tokens), cluster_tokens=int((~outside).sum()))
    done = {}
    for name in cli.models or SUSPECTS:
        model, key = suspect(cli.poc, name, m_e)
        if key in done:  # byte-identical inputs give identical rows
            out[name] = {"same_layer0_v_tensors_as": done[key]}
            continue
        done[key] = name
        suspect_v = build(model)[tokens]
        out[name] = {"attn_v_type": model.tensors["blk.0.attn_v.weight"].tensor_type.name}
        for cache, (v_type, n_rot) in STORED_FORMS.items():
            out[name][cache] = score(
                stored=to_cache(suspect_v, v_type, n_rot),
                n_rot=n_rot,
                v_type=v_type,
                poc_v=poc_v,
                table=eng_e.for_cache(v_type, n_rot),
                tokens=tokens,
                outside=outside,
                batch=cli.batch,
            )
            print(name, cache, f"{time.time() - start:.0f}s", out[name][cache], flush=True)
    update_results("simulation", out, RESULTS)


if __name__ == "__main__":
    main()
