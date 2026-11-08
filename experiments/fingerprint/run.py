"""Fingerprint the PoC and suspect slots against every model file; write results/results.csv."""

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

from experiments.mismatched_model.simulate import EXAMINER
from recovery import REPO
from recovery.fingerprint import LABELS, fingerprint, model_files

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "results.csv")
SUSPECT_FILES = (
    "Qwen3-4B-Thinking-2507-Q8_0.gguf",
    "Qwen3-4B-Thinking-2507-Q6_K.gguf",
    "Qwen3-4B-Thinking-2507-Q4_K_M.gguf",
    "Qwen3-4B-Thinking-2507-Q2_K.gguf",
)
CACHES = ("f16", "q8_0")


def slot_sets(poc: str, slots: str) -> list[tuple[str, list[str]]]:
    """Return (file that made the slots, slot paths) for the PoC and suspect runs."""
    out = [(EXAMINER, sorted(glob.glob(os.path.join(poc, "runs", "*", "slots", "*.bin"))))]
    for name in SUSPECT_FILES:
        for cache in CACHES:
            d = os.path.join(slots, f"{os.path.splitext(name)[0]}_{cache}")
            out.append((name, sorted(glob.glob(os.path.join(d, "*.bin")))))
    return [(maker, paths) for maker, paths in out if paths]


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
            if not glob.glob(os.path.join(d, "*.bin")):
                model = Model(os.path.join(poc, "models", name))
                cli = SimpleNamespace(port=port, threads=threads)
                kw = dict(exe=exe, model=model, slot_dir=d, cache=cache, cli=cli)
                acquire(conversations=conversations, **kw)


def relation(maker: str, name: str) -> str:
    """Return how candidate file name relates to the file that made the slot."""
    if name == maker:
        return "file that made the slot"
    if name.startswith("Llama"):
        return "other family (Llama 3.2 3B)"
    if "Instruct" in name:
        return "sibling fine-tune (Qwen3-4B-Instruct-2507)"
    if {maker, name} == {SUSPECT_FILES[1], SUSPECT_FILES[2]}:
        return "same layer-0 V, other attn_k (unsloth Q4_K_M and Q6_K)"
    return "other file of the same model"


def rows(mode: str, groups: dict) -> list[dict]:
    """Summarise candidates by relation and cache: label counts and the range of median gaps."""
    out = []
    for (rel, cache), cands in sorted(groups.items()):
        r = {"mode": mode, "relation": rel, "cache": cache}
        r.update({label: sum(c["label"] == label for c in cands) for label in LABELS})
        gaps = [c for c in cands if "v_gap" in c]
        for g in ("v_gap", "k_gap"):
            r[f"{g}_min"] = min((c[g] for c in gaps), default="")
            r[f"{g}_max"] = max((c[g] for c in gaps), default="")
        r["max_cell_gap"] = max((c["max_gap"] for c in gaps), default="")
        r["reason"] = "; ".join(sorted({c["reason"].split("; ")[0] for c in cands if c["reason"]}))
        out.append({k: f"{v:.3g}" if isinstance(v, float) else v for k, v in r.items()})
    return out


def main():
    """Fingerprint every slot with tokens[], and the first slot of each set with KV alone."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--poc", default=os.path.join(REPO, "poc"), help="poc dir with models/, runs/")
    ap.add_argument("--slots", required=True, help="suspect slots, <file stem>_<cache>/ folders")
    ap.add_argument("--acquire", action="store_true", help="make missing suspect slots first")
    ap.add_argument("--threads", type=int, default=8, help="llama-server threads")
    ap.add_argument("--port", type=int, default=8293)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.acquire:
        acquire_missing(a.poc, a.slots, a.threads, a.port)
    models = model_files(os.path.join(a.poc, "models"))
    out = []
    for mode, use_tokens in (("tokens", True), ("kv_only", False)):
        groups = defaultdict(list)
        for maker, paths in slot_sets(a.poc, a.slots):
            # KV-only builds a V table per file; one slot per set keeps the run short
            for p in paths if use_tokens else paths[:1]:
                fp = fingerprint(p, models, use_tokens)
                cache = fp["shape"]["v_type"].lower()
                chosen = os.path.basename(fp["candidates"][0]["path"])
                print(mode, os.path.basename(p), maker, "->", chosen, flush=True)
                for c in fp["candidates"]:
                    rel = relation(maker, os.path.basename(c["path"]))
                    # KV-only has few slots per cache; its rows cover both caches
                    groups[rel, cache if use_tokens else "f16, q8_0"].append(c)
        out += rows(mode, groups)
    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
