"""Score E1 (token IDs) and E2 (layer-0 KV only) against the client-side ground truth.

  python src/evaluate.py            # every runs/<config>/
Writes results/results.json, results/results.md and results/transcripts/<config>/<conv>.{e1,e2}.txt
"""
import difflib
import glob
import json
import os
import sys

import numpy as np

from e1_transcript import render, transcript
from e2_invert import invert_file
from parse_state import summary
from tt_common import Inverter, Model, sha256_file, unrotate

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # poc/ (scripts live in poc/src/)
MODEL = os.path.join(HERE, "models", "qwen3-4b.gguf")
TABLES = os.path.join(HERE, "work", "qwen3-4b_l0_tables.npz")
OUT = os.path.join(HERE, "results")


def model_view(msgs):
    """What the model was actually fed: the Qwen3 template keeps only the text after the last
    '</think>' of an earlier assistant message. The final message is the raw generation."""
    out = []
    for i, m in enumerate(msgs):
        c = m["content"]
        if m["role"] == "assistant" and i < len(msgs) - 1 and "</think>" in c:
            c = c.split("</think>")[-1].lstrip("\n")
        out.append({"role": m["role"], "content": c})
    return out


def score_messages(turns, msgs, canaries):
    """Compare recovered turns with the ground-truth chat messages, position by position.
    'exact' is against the client transcript; 'exact_model_view' against model_view(msgs)."""
    rec = [t for t in turns if t["role"] is not None]
    roles_ok = [t["role"] for t in rec] == [m["role"] for m in msgs]
    mv = model_view(msgs)
    exact, exact_mv, sims, rows = 0, 0, [], []
    for i, m in enumerate(msgs):
        got = rec[i]["text"].strip() if i < len(rec) else ""
        want, want_mv = m["content"].strip(), mv[i]["content"].strip()
        ok, ok_mv = got == want, got == want_mv
        sim = difflib.SequenceMatcher(None, got, want, autojunk=False).ratio()
        exact += ok
        exact_mv += ok_mv
        sims.append(sim)
        rows.append({"i": i, "role": m["role"], "exact": ok, "exact_model_view": ok_mv,
                     "similarity": round(sim, 4), "prefix_of_truth": want.startswith(got)})
    full = "\n".join(t["text"] + (t.get("reasoning") or "") for t in rec)
    found = [c for c in canaries if c in full]
    # the final reply may lack its last sampled token (never decoded into the cache)
    last = rows[-1] if rows else None
    last_prefix_only = bool(last and not last["exact"] and last["prefix_of_truth"])
    return {"roles_ok": roles_ok, "n_msgs": len(msgs), "n_recovered_turns": len(rec), "exact": exact,
            "exact_model_view": exact_mv, "last_reply_prefix_only": last_prefix_only,
            "mean_similarity": float(np.mean(sims)), "messages": rows,
            "canaries_found": len(found), "canaries_total": len(canaries),
            "canaries_missing": [c for c in canaries if c not in found]}


def pct(x, q=(0, 5, 50, 95, 100)):
    return [round(float(v), 5) for v in np.percentile(x, q)]


def main(configs):
    sys.stdout.reconfigure(encoding="utf-8")
    m = Model(MODEL)
    inv = Inverter(TABLES, m)
    results = {"model": dict(m.fingerprint(), sha256=inv.meta.get("model_sha256")),
               "tables_sha256": sha256_file(TABLES), "runs": []}
    for cfg in configs:
        run = os.path.join(HERE, "runs", cfg)
        man = json.load(open(os.path.join(run, "manifest.json"), encoding="utf-8"))
        tdir = os.path.join(OUT, "transcripts", cfg)
        os.makedirs(tdir, exist_ok=True)
        for gt_path in sorted(glob.glob(os.path.join(run, "ground_truth", "*.json"))):
            gt = json.load(open(gt_path, encoding="utf-8"))
            slot = os.path.join(run, "slots", gt["slot_file"])
            sha_manifest = man["artifacts"]["slots/" + gt["slot_file"]]["sha256"]

            r = invert_file(inv, slot)
            st, s = r["state"], r["stream"]
            info = summary(st)
            assert info["sha256"] == sha_manifest, "evidence hash changed since acquisition"
            stored = st["tokens"]
            last = gt["exchanges"][-1]
            client_total = last["usage"]["total_tokens"]

            # E1: stored token IDs
            e1_turns = transcript(m, stored)
            e1 = score_messages(e1_turns, gt["messages"], gt["canaries"])

            # E2: KV only. Cell at position p is compared with stored token p and with the
            # token the client-side transcript implies (identical prefix, see off_by_one).
            in_range = r["pos"] < len(stored)
            ref = stored[r["pos"][in_range]]
            k_sorted = unrotate(s["K"][0][np.argsort(s["pos"], kind="stable")], s["n_rot_k"])
            e2_turns = transcript(m, r["ids"])
            e2 = score_messages(e2_turns, gt["messages"], gt["canaries"])
            e2.update({
                "cells": int(len(r["ids"])),
                "token_acc_vs_stored": float((r["ids"][in_range] == ref).mean()),
                "token_acc_vnn_only": float((r["ids_v"][in_range] == ref).mean()),
                "mismatches": [{"pos": int(p), "stored": m.vocab[int(a)], "recovered": m.vocab[int(b)]}
                               for p, a, b in zip(r["pos"][in_range], ref, r["ids"][in_range]) if a != b][:20],
                "reranked_by_k": r["reranked"],
                "v_rel_err_pct": pct(r["v_err"]), "k_rel_err_pct": pct(r["k_err"]),
                "k_rel_err_2nd_candidate_pct": pct(r["k_err_2nd"]),
                "nn_margin_pct": pct(r["margin"]),
                # bonus: K alone, without knowing the position (RoPE keeps per-pair norms)
                "k_only_posfree_acc": float((inv.invert_k_posfree(k_sorted)[in_range] == ref).mean()),
            })
            row = {
                "config": cfg, "conversation": gt["id"], "slot_file": os.path.relpath(slot, HERE).replace(os.sep, "/"),
                "state": info,
                "off_by_one": {"client_total_tokens": client_total, "stored_tokens": int(len(stored)),
                               "kv_cells": int(len(r["ids"])),
                               "client_minus_stored": client_total - int(len(stored)),
                               "stored_minus_cells": int(len(stored)) - int(len(r["ids"])),
                               "last_finish_reason": last["finish_reason"]},
                "e1": e1, "e2": e2,
            }
            results["runs"].append(row)
            with open(os.path.join(tdir, f"{gt['id']}.e1.txt"), "w", encoding="utf-8") as f:
                f.write(render(e1_turns))
            with open(os.path.join(tdir, f"{gt['id']}.e2.txt"), "w", encoding="utf-8") as f:
                f.write(render(e2_turns))
            print(f"{cfg:22s} {gt['id']:16s} cells={len(r['ids']):5d} E1 exact {e1['exact']}/{e1['n_msgs']} "
                  f"canary {e1['canaries_found']}/{e1['canaries_total']} | E2 tok {e2['token_acc_vs_stored']:.4f} "
                  f"exact {e2['exact']}/{e2['n_msgs']} canary {e2['canaries_found']}/{e2['canaries_total']} "
                  f"minmargin {e2['nn_margin_pct'][0]:.2f}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    write_md(results)


def _msgs(e):
    s = f"{e['exact']}/{e['n_msgs']} ({e['exact_model_view']}/{e['n_msgs']})"
    return s + ("†" if e["last_reply_prefix_only"] else "")


def write_md(res):
    L = ["### Summary per configuration", "",
         "| config | slot files | KV cells | E1 roles ok | E1 msgs exact client (model view) | E1 canaries | "
         "E2 token acc | E2 msgs exact client (model view) | E2 canaries |", "|" + "---|" * 9]
    for cfg in dict.fromkeys(r["config"] for r in res["runs"]):
        rs = [r for r in res["runs"] if r["config"] == cfg]
        cells = sum(r["e2"]["cells"] for r in rs)
        correct = sum(round(r["e2"]["token_acc_vs_stored"] * r["e2"]["cells"]) for r in rs)
        agg = lambda k, key: sum(r[k][key] for r in rs)
        L.append(f"| {cfg} | {len(rs)} | {cells} | {sum(r['e1']['roles_ok'] for r in rs)}/{len(rs)} | "
                 f"{agg('e1', 'exact')}/{agg('e1', 'n_msgs')} ({agg('e1', 'exact_model_view')}/{agg('e1', 'n_msgs')}) | "
                 f"{agg('e1', 'canaries_found')}/{agg('e1', 'canaries_total')} | "
                 f"{correct}/{cells} = {100 * correct / cells:.2f}% | "
                 f"{agg('e2', 'exact')}/{agg('e2', 'n_msgs')} ({agg('e2', 'exact_model_view')}/{agg('e2', 'n_msgs')}) | "
                 f"{agg('e2', 'canaries_found')}/{agg('e2', 'canaries_total')} |")
    L += ["", "### Per slot file", "",
          "| config | conv | v_trans | KV type | n_rot K/V | cells | client−stored | stored−cells | "
          "E1 msgs exact | E1 canaries | E2 token acc | E2 msgs exact | E2 canaries | V err p50/max | K err p50/max | "
          "K err 2nd cand p50 | NN margin min | K-only (no pos) acc |",
          "|" + "---|" * 18]
    for r in res["runs"]:
        s, e1, e2, o = r["state"], r["e1"], r["e2"], r["off_by_one"]
        L.append(f"| {r['config']} | {r['conversation']} | {s['v_trans']} | {s['k_type']}/{s['v_type']} | "
                 f"{s['n_rot_k']}/{s['n_rot_v']} | {e2['cells']} | {o['client_minus_stored']} | {o['stored_minus_cells']} | "
                 f"{_msgs(e1)} | {e1['canaries_found']}/{e1['canaries_total']} | "
                 f"{e2['token_acc_vs_stored'] * 100:.2f}% | {_msgs(e2)} | "
                 f"{e2['canaries_found']}/{e2['canaries_total']} | {e2['v_rel_err_pct'][2]:.4f}/{e2['v_rel_err_pct'][4]:.4f} | "
                 f"{e2['k_rel_err_pct'][2]:.4f}/{e2['k_rel_err_pct'][4]:.4f} | {e2['k_rel_err_2nd_candidate_pct'][2]:.3f} | "
                 f"{e2['nn_margin_pct'][0]:.2f} | {e2['k_only_posfree_acc'] * 100:.2f}% |")
    L += ["", "† final reply was cut by max_tokens; the recovered text is the client text minus its last sampled "
          "token, which llama-server never decodes into the cache (client−stored = 1)."]
    with open(os.path.join(OUT, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    cfgs = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob(os.path.join(HERE, "runs", "*"))
                                  if os.path.exists(os.path.join(p, "manifest.json")))
    main(cfgs)
