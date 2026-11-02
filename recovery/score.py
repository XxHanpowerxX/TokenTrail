"""Score E2 verdicts on the PoC, cluster and holdout files; exit non-zero if a requirement fails."""

import argparse
import glob
import json
import os
import sys

import numpy as np

from engine_table import REPO, load  # first: it puts poc/src on the path

# isort: split
from e1_transcript import render, transcript
from evaluate import score_messages
from parse_state import summary
from tt_common import Model, sha256_file

from e2 import (
    CONFIDENT,
    DUPLICATE,
    MARGIN_MIN,
    NOISE_REL,
    candidates,
    invert_file,
    resolve_with_e1,
    status_counts,
    transcript_ids,
)

OUT = os.path.join(REPO, "recovery", "results", "scores.json")
SLOTS = ("cluster_f16.bin", "cluster_q8_0.bin", "holdout_f16.bin", "holdout_q8_0.bin")


def load_json(path):
    """Return the parsed contents of a UTF-8 JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dump(res, path):
    """Write res as JSON with one list item per line."""

    def item(v):
        if isinstance(v, list):
            return "[\n" + ",\n".join(json.dumps(x, ensure_ascii=False) for x in v) + "\n]"
        return json.dumps(v, ensure_ascii=False)

    with open(path, "w", encoding="utf-8") as f:
        f.write("{\n" + ",\n".join(f"{json.dumps(k)}: {item(v)}" for k, v in res.items()) + "\n}\n")


def pct(x, q=(0, 1, 50, 99, 100)):
    """Return percentiles q of x, or None if x is empty."""
    return (
        {f"p{p}": float(v) for p, v in zip(q, np.percentile(x, q), strict=True)} if len(x) else None
    )


def score_poc(m, tables, poc):
    """Score each PoC slot file against its ground truth."""
    rows = []
    for gt_path in sorted(glob.glob(os.path.join(poc, "runs", "*", "ground_truth", "*.json"))):
        run = os.path.dirname(os.path.dirname(gt_path))
        gt = load_json(gt_path)
        man = load_json(os.path.join(run, "manifest.json"))
        r = invert_file(tables, os.path.join(run, "slots", gt["slot_file"]))
        if summary(r["state"])["sha256"] != man["artifacts"]["slots/" + gt["slot_file"]]["sha256"]:
            raise SystemExit("evidence hash changed since acquisition")
        stored = r["state"]["tokens"]
        marked, ids = transcript_ids(m, r)
        turns = transcript(marked, ids)
        e2 = score_messages(turns, gt["messages"], gt["canaries"])
        rows.append(
            {
                "config": os.path.basename(run),
                "conversation": gt["id"],
                "cache": r["v_type"],
                "cells": len(ids),
                "status": status_counts(r),
                "correct": int((r["ids"] == stored[r["pos"]]).sum()),
                "transcript_equals_e1": render(turns) == render(transcript(m, stored)),
                "canaries": f"{e2['canaries_found']}/{e2['canaries_total']}",
                "roles_ok": e2["roles_ok"],
            }
        )
        print(rows[-1], flush=True)
    return rows


def score_cluster(tables, path):
    """Score one cluster or holdout file, with and without E1."""
    r = invert_file(tables, path)
    table, truth = r["table"], r["state"]["tokens"][r["pos"]]
    conf = r["status"] == CONFIDENT
    cand = {i: candidates(table, cell) for i, cell in r["cells"].items()}
    dup = table.counts[table.row_of[truth]] > 1
    v = r["v"].astype(np.float64)
    noise = np.linalg.norm(v - table.rows[table.row_of[truth]], axis=1) / np.linalg.norm(v, axis=1)
    resolved = resolve_with_e1(r, r["state"]["tokens"])
    return {
        "file": os.path.basename(path),
        "sha256": sha256_file(path),
        "cache": r["v_type"],
        "cells": len(truth),
        "max_v_err_to_true_row": float(noise.max()),
        "kv_only": {
            "status": status_counts(r),
            "confident_wrong": int((r["ids"][conf] != truth[conf]).sum()),
            "truth_missing_from_candidates": sum(int(truth[i]) not in c for i, c in cand.items()),
            "ambiguous_candidates_per_cell": pct(
                [len(c) for i, c in cand.items() if r["status"][i] != DUPLICATE]
            ),
            "true_duplicates_confident": int((conf & dup).sum()),
            "non_duplicates_confident": int((conf & ~dup).sum()),
            "non_duplicates": int((~dup).sum()),
        },
        "with_e1": {
            "status": status_counts(resolved),
            "correct": int((resolved["ids"] == truth).sum()),
        },
    }


def main():
    """Score all files, write results/scores.json and check the requirements."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--poc", required=True)
    ap.add_argument("--cluster", required=True)
    ap.add_argument("--cache", required=True)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    m = Model(os.path.join(a.poc, "models", "qwen3-4b.gguf"))
    tables = load(m, a.cache)
    res = {
        "model_sha256": tables.model_sha256,
        "noise_rel": NOISE_REL,
        "margin_min": MARGIN_MIN,
        "poc": score_poc(m, tables, a.poc),
        "cluster": [score_cluster(tables, os.path.join(a.cluster, f)) for f in SLOTS],
    }
    print(json.dumps(res["cluster"], indent=1))

    cells, correct = sum(r["cells"] for r in res["poc"]), sum(r["correct"] for r in res["poc"])
    fails = []
    if len(res["poc"]) != 16 or cells != 12767 or correct != cells:
        fails.append(f"PoC: {correct}/{cells} cells in {len(res['poc'])} files")
    if not all(r["transcript_equals_e1"] and r["roles_ok"] for r in res["poc"]):
        fails.append("PoC: transcript differs from E1")
    for c in res["cluster"]:
        k = c["kv_only"]
        if (
            k["confident_wrong"]
            or k["truth_missing_from_candidates"]
            or k["true_duplicates_confident"]
        ):
            fails.append(f"{c['file']}: {k}")
        if c["with_e1"]["correct"] != c["cells"]:
            fails.append(f"{c['file']}: E1 left {c['with_e1']}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    dump(res, OUT)
    print(
        f"PoC {correct}/{cells}; requirements {'FAILED: ' + '; '.join(fails) if fails else 'met'}"
    )
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
