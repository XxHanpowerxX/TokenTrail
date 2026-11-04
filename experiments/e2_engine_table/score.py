"""Score E2 on the PoC, cluster and mixed slot files, and check the requirements."""

import argparse
import glob
import json
import os
import sys
from collections import Counter

import numpy as np
from e1_transcript import render, transcript
from evaluate import score_messages
from parse_state import summary
from tt_common import Model, sha256_file

from recovery import REPO
from recovery.engine_table import EngineTables, load
from recovery.render import transcript_ids
from recovery.slots import invert_file
from recovery.verdicts import Status, candidates, resolve_with_e1, status_counts

OUT = os.path.join(REPO, "work", "e2_scores.json")  # git-ignored; the README has the table
POC_RESULTS = os.path.join(REPO, "poc", "results", "results.json")
SLOTS = ("cluster_f16.bin", "cluster_q8_0.bin", "holdout_f16.bin", "holdout_q8_0.bin")


def score_all(
    m: Model, tables: EngineTables, poc: str, slots: str, on_row=lambda row: None
) -> tuple[dict, list[dict]]:
    """Return (results for scores.json, per-file PoC rows); on_row sees each row as it is made."""
    rows = []
    for gt_path in sorted(glob.glob(os.path.join(poc, "runs", "*", "ground_truth", "*.json"))):
        rows.append(score_poc_file(m, tables, os.path.dirname(os.path.dirname(gt_path)), gt_path))
        on_row(rows[-1])
    res = {
        "model_sha256": tables.model_sha256,
        "poc": poc_summary(rows),
        "slots": [score_slot(tables, os.path.join(slots, f)) for f in SLOTS],
    }
    return res, rows


def check(res: dict, rows: list[dict], files: int, cells: int) -> list[str]:
    """Return the failed requirements: PoC totals, transcripts, and cluster/mixed verdicts."""
    fails = []
    for k, want in (("files", files), ("cells", cells), ("correct", cells)):
        got = sum(p[k] for p in res["poc"])
        if got != want:
            fails.append(f"PoC {k}: {got} != {want}")
    if not all(r["transcript_equals_e1"] and r["roles_ok"] for r in rows):
        fails.append("PoC: transcript differs from E1")
    for s in res["slots"]:
        if s["confident_wrong"] or s["truth_missing_from_candidates"]:
            fails.append(f"{s['file']}: wrong confident cell or true token not listed")
        if s["correct_with_e1"] != s["cells"]:
            fails.append(f"{s['file']}: E1 left {s['cells'] - s['correct_with_e1']} cells")
    return fails


def expected_poc_totals() -> tuple[int, int]:
    """Return (files, cells) of the PoC run from poc/results/results.json."""
    runs = _load_json(POC_RESULTS)["runs"]
    return len(runs), sum(x["state"]["cell_count"] for x in runs)


def write(res: dict) -> None:
    """Write res to OUT."""
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
        f.write("\n")


def score_poc_file(m: Model, tables: EngineTables, run: str, gt_path: str) -> dict:
    """Score one PoC slot file against its ground truth."""
    gt = _load_json(gt_path)
    r = invert_file(tables, os.path.join(run, "slots", gt["slot_file"]))
    man = _load_json(os.path.join(run, "manifest.json"))
    if summary(r.state)["sha256"] != man["artifacts"]["slots/" + gt["slot_file"]]["sha256"]:
        raise SystemExit("evidence hash changed since acquisition")
    stored = r.state["tokens"]
    turns = transcript(*transcript_ids(m, r))
    e = score_messages(turns, gt["messages"], gt["canaries"])
    return {
        "file": f"{os.path.basename(run)}/{gt['id']}",
        "cache": r.v_type,
        "cells": len(r.ids),
        "status": status_counts(r),
        "correct": int((r.ids == stored[r.pos]).sum()),
        "transcript_equals_e1": render(turns) == render(transcript(m, stored)),
        "roles_ok": e["roles_ok"],
        "canaries_found": e["canaries_found"],
        "canaries_total": e["canaries_total"],
    }


def poc_summary(rows: list[dict]) -> list[dict]:
    """Return one aggregate row per cache type from the per-file PoC rows."""
    out = []
    for cache in sorted({r["cache"] for r in rows}):
        rs = [r for r in rows if r["cache"] == cache]
        found, total = (sum(r[k] for r in rs) for k in ("canaries_found", "canaries_total"))
        out.append(
            {
                "cache": cache,
                "files": len(rs),
                "cells": sum(r["cells"] for r in rs),
                **sum((Counter(r["status"]) for r in rs), Counter()),
                "correct": sum(r["correct"] for r in rs),
                "transcripts_equal_e1": sum(r["transcript_equals_e1"] for r in rs),
                "roles_ok": sum(r["roles_ok"] for r in rs),
                "canaries": f"{found}/{total}",
            }
        )
    return out


def score_slot(tables: EngineTables, path: str) -> dict:
    """Score one cluster or mixed file, with and without E1."""
    r = invert_file(tables, path)
    table, truth = r.table, r.state["tokens"][r.pos]
    conf = r.status == Status.CONFIDENT
    cand = {i: candidates(table, cell) for i, cell in r.cells.items()}
    sizes = [len(c) for i, c in cand.items() if r.status[i] != Status.DUPLICATE]
    v = r.v.astype(np.float64)
    noise = np.linalg.norm(v - table.rows[table.row_of[truth]], axis=1) / np.linalg.norm(v, axis=1)
    return {
        "file": os.path.basename(path),
        "sha256": sha256_file(path),
        "cells": len(truth),
        "max_v_err_to_true_row": float(noise.max()),
        **status_counts(r),
        "confident_wrong": int((r.ids[conf] != truth[conf]).sum()),
        "truth_missing_from_candidates": sum(int(truth[i]) not in c for i, c in cand.items()),
        "candidates_p50": float(np.median(sizes)) if sizes else None,
        "correct_with_e1": int((resolve_with_e1(r, r.state["tokens"]).ids == truth).sum()),
    }


def _load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    """Score everything, write OUT and return 1 if a requirement fails."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--poc", required=True, help="poc dir with models/ and runs/")
    ap.add_argument("--slots", required=True, help="dir with the acquired slot files")
    ap.add_argument("--cache", default=os.path.join(REPO, "work", "engine_tables.npz"))
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    m = Model(os.path.join(a.poc, "models", "qwen3-4b.gguf"))
    res, rows = score_all(
        m, load(m, a.cache), a.poc, a.slots, on_row=lambda r: print(r, flush=True)
    )
    write(res)
    fails = check(res, rows, *expected_poc_totals())
    print(f"wrote {OUT}; requirements {'FAILED: ' + '; '.join(fails) if fails else 'met'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
