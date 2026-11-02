"""Check the per-cell E2 verdicts on real files. Exits non-zero if a requirement fails.

Regression: the 16 PoC slot files must stay at 100% with every cell confident, and their E2
transcripts must equal E1 byte for byte. Cluster: every token the plain table got wrong, in one
F16 and one q8_0 file from make_cluster_slots.py. No wrong token may be confident, and the true
token must be among the candidates of every open cell. Holdout: the same checks on files acquired
after the thresholds were fixed, with the tokens in a new order and mixed with random vocabulary.
Stored tokens[] are used for scoring, and for the E1 resolution step, nowhere else.

  python recovery/score.py --poc <poc dir> --cluster <slots dir> --cache <tables.npz> [--vocab]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

from engine_table import REPO, load  # first: it puts poc/src on the path
from e1_transcript import render, transcript
from e2 import (CONFIDENT, DUPLICATE, MARGIN_MIN, NOISE_REL, RESOLVED_E1, candidates, invert_file, nearest,
                resolve_with_e1, status_counts, transcript_ids)
from evaluate import score_messages
from parse_state import summary
from tt_common import TT_UNUSED, Model, sha256_file

OUT = os.path.join(REPO, "recovery", "results", "scores.json")


def pct(x, q=(0, 1, 50, 99, 100)):
    return {f"p{p}": float(v) for p, v in zip(q, np.percentile(x, q))} if len(x) else None


def score_poc(m, tables, poc):
    rows = []
    for gt_path in sorted(glob.glob(os.path.join(poc, "runs", "*", "ground_truth", "*.json"))):
        run = os.path.dirname(os.path.dirname(gt_path))
        gt = json.load(open(gt_path, encoding="utf-8"))
        man = json.load(open(os.path.join(run, "manifest.json"), encoding="utf-8"))
        r = invert_file(tables, os.path.join(run, "slots", gt["slot_file"]))
        info = summary(r["state"])
        if info["sha256"] != man["artifacts"]["slots/" + gt["slot_file"]]["sha256"]:
            raise SystemExit("evidence hash changed since acquisition")
        stored = r["state"]["tokens"]
        ref = stored[r["pos"]]
        marked, ids = transcript_ids(m, r)
        turns = transcript(marked, ids)
        e2 = score_messages(turns, gt["messages"], gt["canaries"])
        rows.append({"config": os.path.basename(run), "conversation": gt["id"], "cache": r["v_type"], "cells": len(ids),
                     "status": status_counts(r), "correct": int((r["ids"] == ref).sum()),
                     "k_mismatch": int((r["reason"] == "k_mismatch").sum()),
                     "transcript_equals_e1": render(turns) == render(transcript(m, stored)),
                     "canaries": f"{e2['canaries_found']}/{e2['canaries_total']}", "roles_ok": e2["roles_ok"],
                     "min_margin": float(r["margin"].min()), "max_v_err": float(r["v_err"].max()),
                     "max_k_err": float(r["k_err"].max())})
        print(rows[-1], flush=True)
    return rows


def score_cluster(m, tables, path, ttype):
    r = invert_file(tables, path)
    truth = r["state"]["tokens"][r["pos"]]
    conf = r["status"] == CONFIDENT
    table = r["table"]
    open_i = np.flatnonzero(~conf)
    missing = [int(r["pos"][i]) for i in open_i if int(truth[i]) not in candidates(table, r["cells"][int(i)])]
    sizes = [len(candidates(table, r["cells"][int(i)])) for i in open_i if r["status"][i] != DUPLICATE]
    resolved = resolve_with_e1(r, r["state"]["tokens"])
    dup = table.counts[table.row_of[truth]] > 1
    s = r["stream"]
    v = s["V"][0][np.argsort(s["pos"], kind="stable")].astype(np.float64)
    noise = np.linalg.norm(v - table.rows[table.row_of[truth]], axis=1) / np.linalg.norm(v, axis=1)
    return {"file": os.path.basename(path), "sha256": sha256_file(path), "cache": r["v_type"], "cells": len(truth),
            "max_v_err_to_true_row": float(noise.max()), "max_k_err": float(r["k_err"].max()),
            "kv_only": {"status": status_counts(r), "confident_correct": int((r["ids"][conf] == truth[conf]).sum()),
                        "confident_wrong": int((r["ids"][conf] != truth[conf]).sum()),
                        "truth_missing_from_candidates": len(missing),
                        "k_mismatch": int((r["reason"] == "k_mismatch").sum()),
                        "ambiguous_candidates_per_cell": pct(sizes),
                        "true_duplicates": int(dup.sum()), "true_duplicates_confident": int((conf & dup).sum()),
                        "non_duplicates_confident": int((conf & ~dup).sum()), "non_duplicates": int((~dup).sum()),
                        "reachable_cells": int((ttype[truth] != TT_UNUSED).sum())},
            "with_e1": {"status": status_counts(resolved), "correct": int((resolved["ids"] == truth).sum()),
                        "resolved": int((resolved["status"] == RESOLVED_E1).sum())},
            "min_margin_confident": float(r["margin"][conf].min()) if conf.any() else None,
            "marker_sample": transcript_ids(m, r)[0].vocab[m.n_vocab:m.n_vocab + 2]}


def score_vocab(tables, v_type, n_rot, norm_cluster):
    """Which tokens can ever be confident? Each row against its neighbours, as a noise-free cell."""
    t = tables.for_cache(v_type, n_rot)
    rows, dist = nearest(t, t.rows)
    other = dist[:, 1]  # dist[:, 0] is the row itself
    norm = np.sqrt(t.row_norm2)
    flagged_rows = other < MARGIN_MIN * NOISE_REL[v_type] * norm
    flagged = flagged_rows[t.row_of]
    dup = t.counts[t.row_of] > 1
    return {"cache": v_type, "tokens": int(len(t.row_of)), "duplicate_tokens": int(dup.sum()), "duplicate_groups": len(t.groups),
            "non_duplicate_tokens_never_confident": int((flagged & ~dup).sum()),
            "of_which_outside_low_norm_cluster": int((flagged & ~dup & ~norm_cluster).sum()),
            "tokens_outside_cluster_never_confident": [int(i) for i in np.flatnonzero(flagged & ~norm_cluster)][:50],
            "low_norm_cluster_tokens": int(norm_cluster.sum()),
            "min_nearest_other_rel_outside_cluster": float((other / norm)[t.row_of][~norm_cluster].min())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poc", required=True)
    ap.add_argument("--cluster", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--vocab", action="store_true", help="also sweep the whole vocabulary, about 5 minutes per table")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    m = Model(os.path.join(a.poc, "models", "qwen3-4b.gguf"))
    tables = load(m, a.cache)
    ttype = np.array(m.token_type)
    res = {"model_sha256": tables.model_sha256, "noise_rel": NOISE_REL, "margin_min": MARGIN_MIN,
           "poc": score_poc(m, tables, a.poc),
           "cluster": [score_cluster(m, tables, os.path.join(a.cluster, f), ttype)
                       for f in ("cluster_f16.bin", "cluster_q8_0.bin", "holdout_f16.bin", "holdout_q8_0.bin")]}
    if a.vocab:
        e = m.weight("token_embd.weight")
        norm = np.linalg.norm(e, axis=1)
        low = (norm >= 0.3660) & (norm <= 0.3675)  # experiments/vocab_collision README
        res["vocab"] = [score_vocab(tables, "F16", 0, low), score_vocab(tables, "Q8_0", 64, low)]
    elif os.path.exists(OUT):
        res["vocab"] = json.load(open(OUT, encoding="utf-8")).get("vocab")
    print(json.dumps({k: v for k, v in res.items() if k != "poc"}, ensure_ascii=False, indent=1))

    cells, correct = sum(r["cells"] for r in res["poc"]), sum(r["correct"] for r in res["poc"])
    fails = []
    if len(res["poc"]) != 16 or cells != 12767 or correct != cells:
        fails.append(f"PoC: {correct}/{cells} cells in {len(res['poc'])} files")
    if not all(r["transcript_equals_e1"] and r["roles_ok"] for r in res["poc"]):
        fails.append("PoC: transcript differs from E1")
    for c in res["cluster"]:
        k = c["kv_only"]
        if k["confident_wrong"] or k["truth_missing_from_candidates"] or k["true_duplicates_confident"]:
            fails.append(f"{c['file']}: {k}")
        if c["with_e1"]["correct"] != c["cells"]:
            fails.append(f"{c['file']}: E1 left {c['with_e1']}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(f"PoC {correct}/{cells}; requirements {'FAILED: ' + '; '.join(fails) if fails else 'met'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
