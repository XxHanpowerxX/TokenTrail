"""Fingerprint the PoC and suspect slots against every model file, and record the labels."""

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace

from experiments.mismatched_model.simulate import EXAMINER
from experiments.vocab_collision.collision_test import update_results
from recovery import REPO
from recovery.fingerprint import (
    TABLES_DIR,
    Match,
    NoModelMatch,
    Registry,
    fingerprint,
    model_files,
    select,
)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SUSPECT_FILES = (
    "Qwen3-4B-Thinking-2507-Q8_0.gguf",
    "Qwen3-4B-Thinking-2507-Q6_K.gguf",
    "Qwen3-4B-Thinking-2507-Q4_K_M.gguf",
    "Qwen3-4B-Thinking-2507-Q2_K.gguf",
)
CACHES = ("f16", "q8_0")


def slot_sets(poc: str, slots: str) -> list[tuple[str, str, list[str]]]:
    """Return (label, file that made the slots, slot paths) for the PoC and suspect runs."""
    out = []
    for run in sorted(glob.glob(os.path.join(poc, "runs", "*", "slots"))):
        paths = sorted(glob.glob(os.path.join(run, "*.bin")))
        if paths:
            out.append((f"PoC {os.path.basename(os.path.dirname(run))}", EXAMINER, paths))
    for name in SUSPECT_FILES:
        for cache in CACHES:
            d = os.path.join(slots, f"{os.path.splitext(name)[0]}_{cache}")
            paths = sorted(glob.glob(os.path.join(d, "*.bin")))
            if paths:
                out.append((f"{name} {cache}", name, paths))
    return out


def acquire_missing(poc: str, slots: str, threads: int, port: int) -> None:
    """Make the suspect slots with mismatched_model's acquisition, keeping them in slots/."""
    from types import SimpleNamespace

    from tt_common import Model

    from experiments.mismatched_model.real_engine import acquire

    exe = os.path.join(poc, "third_party", "llama-bin", "llama-server.exe")
    with open(os.path.join(poc, "data", "conversations.json"), encoding="utf-8") as f:
        conversations = json.load(f)
    for name in SUSPECT_FILES:
        for cache in CACHES:
            d = os.path.join(os.path.abspath(slots), f"{os.path.splitext(name)[0]}_{cache}")
            if glob.glob(os.path.join(d, "*.bin")):
                continue
            model = Model(os.path.join(poc, "models", name))
            cli = SimpleNamespace(port=port, threads=threads)
            acquire(
                exe=exe, model=model, slot_dir=d, cache=cache, conversations=conversations, cli=cli
            )


def without(fp, name):
    """Return the fingerprint as an examiner who lacks file name would get it."""
    return replace(fp, candidates=[c for c in fp.candidates if os.path.basename(c.path) != name])


def outcome(fp, allow):
    """Return the chosen file and label, or 'refused'."""
    try:
        s = select(fp, allow)
    except NoModelMatch:
        return "refused"
    tie = f" tie {','.join(sorted(os.path.basename(p) for p in s.tied))}" if s.tied else ""
    return f"{os.path.basename(s.path)} {s.match}{tie}"


def sig(x):
    """Round to 3 significant digits for the README."""
    return float(f"{x:.3g}")


def relation(maker, name):
    """Return how candidate file name relates to the file that made the slot."""
    pair = {"Qwen3-4B-Thinking-2507-Q4_K_M.gguf", "Qwen3-4B-Thinking-2507-Q6_K.gguf"}
    if name == maker:
        return "file that made the slot"
    if name.startswith("Llama"):
        return "other family (Llama 3.2 3B)"
    if "Instruct" in name:
        return "sibling fine-tune (Qwen3-4B-Instruct-2507)"
    if {maker, name} == pair:
        return "same layer-0 V, other attn_k (unsloth Q4_K_M and Q6_K)"
    return "other file of the same model"


def score_set(reg, maker, paths, use_tokens, tables_dir):
    """Fingerprint each slot; return the selection outcomes and one record per candidate."""
    picks, absent, absent_allowed = Counter(), Counter(), Counter()
    wrong_exact, cells, records = 0, 0, []
    for p in paths:
        fp = fingerprint(p, reg, tables_dir, use_tokens)
        cache = fp.shape.cache()
        for c in fp.candidates:
            name = os.path.basename(c.path)
            gaps = (c.v_gap.p50, c.k_gap.p50, max(c.v_gap.max, c.k_gap.max)) if c.v_gap else ()
            records.append((relation(maker, name), cache, str(c.match), gaps, c.reason))
            if c.match == Match.EXACT and name != maker and c.layer0_digest != _digest(fp, maker):
                wrong_exact += 1
        cells += max(c.cells for c in fp.candidates)
        picks[outcome(fp, False)] += 1
        absent[outcome(without(fp, maker), False)] += 1
        absent_allowed[outcome(without(fp, maker), True)] += 1
    out = {
        "slots": len(paths),
        "cells_compared": cells,
        "selected": dict(picks),
        "maker_absent": dict(absent),
        "maker_absent_allow_same_model": dict(absent_allowed),
        "wrong_file_exact": wrong_exact,
    }
    return out, records


def by_relation(records):
    """Summarise candidate records by relation to the slot's maker and cache type."""
    groups = defaultdict(list)
    for rel, cache, label, gaps, reason in records:
        groups[f"{rel}, {cache}"].append((label, gaps, reason))
    out = {}
    for key, rows in sorted(groups.items()):
        s = {"labels": dict(Counter(label for label, _, _ in rows))}
        gaps = [g for _, g, _ in rows if g]
        if gaps:
            v, k, top = zip(*gaps, strict=True)
            s["v_gap_p50"] = [sig(min(v)), sig(max(v))]
            s["k_gap_p50"] = [sig(min(k)), sig(max(k))]
            s["kv_gap_max"] = sig(max(top))
        reasons = sorted({r for _, _, r in rows if r})
        if reasons:
            s["reasons"] = reasons
        out[key] = s
    return out


def _digest(fp, name):
    return next((c.layer0_digest for c in fp.candidates if os.path.basename(c.path) == name), "")


def main():
    """Fingerprint every slot set, with tokens[] and with the KV cache alone."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--poc", default=os.path.join(REPO, "poc"), help="poc dir with models/, runs/")
    ap.add_argument("--slots", required=True, help="suspect slots, <file stem>_<cache>/ folders")
    ap.add_argument("--acquire", action="store_true", help="make missing suspect slots first")
    ap.add_argument("--threads", type=int, default=8, help="llama-server threads")
    ap.add_argument("--port", type=int, default=8293)
    ap.add_argument("--tables", default=TABLES_DIR, help="V table cache for the KV-only runs")
    ap.add_argument("--tokens-only", action="store_true", help="skip the KV-only runs")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.acquire:
        acquire_missing(a.poc, a.slots, a.threads, a.port)
    reg = Registry(model_files(os.path.join(a.poc, "models")))
    out = {"models": sorted(os.path.basename(p) for p in reg.paths)}
    modes = (("tokens", True),) if a.tokens_only else (("tokens", True), ("kv_only", False))
    for mode, use_tokens in modes:
        sets, records = {}, []
        for key, maker, paths in slot_sets(a.poc, a.slots):
            t = time.time()
            # KV-only builds a V table per file; one slot per set keeps the run short
            chosen = paths if use_tokens else paths[:1]
            sets[key], rec = score_set(reg, maker, chosen, use_tokens, a.tables)
            records += rec
            print(mode, key, f"{time.time() - t:.0f}s", flush=True)
        out[mode] = {"by_relation": by_relation(records), "slot_sets": sets}
    update_results("fingerprint", out, RESULTS)


if __name__ == "__main__":
    main()
