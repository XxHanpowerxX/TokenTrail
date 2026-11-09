"""Run the PoC conversations on each suspect file; invert its slots with the examiner tables."""

import argparse
import json
import os
import sys
import traceback
from collections import Counter

import numpy as np
import requests
from e2_invert import invert_file as poc_invert
from tt_common import Inverter, sha256_file

from experiments.llama_server import save_slot, server
from experiments.mismatched_model.simulate import (
    EXAMINER,
    RESULTS,
    STORED_FORMS,
    SUSPECTS,
    add_models,
    examiner,
    previous,
    suspect,
)
from experiments.vocab_collision.collision_test import rel, update_results
from experiments.vocab_collision.real_cluster_check import CACHES as SERVER_FLAGS  # -fa, -ctk, -ctv
from experiments.vocab_collision.real_cluster_check import add_server_args, poc_paths
from recovery.engine_table import build, to_cache
from recovery.slots import invert_file
from recovery.verdicts import Status, candidates

SEED, MAX_TOKENS, CTX = 42, 300, 4096  # as poc/src/run_conversations.py --thinking off
# PoC runs with the same SERVER_FLAGS; they also passed --reasoning-budget 16, which b11793 ignores
POC_RUNS = {"f16": "fa_off_c4096", "q8_0": "fa_on_c4096_q8_0"}


def converse(base, conversations):
    """Send each scripted conversation without thinking, then save it as slot <id>.bin."""
    for conv in conversations:
        messages = [{"role": "system", "content": conv["system"] + " /no_think"}]
        for user in conv["turns"]:
            messages.append({"role": "user", "content": user})
            body = {"messages": messages, "temperature": 0, "seed": SEED, "max_tokens": MAX_TOKENS}
            body["chat_template_kwargs"] = {"enable_thinking": False}
            response = requests.post(f"{base}/v1/chat/completions", json=body, timeout=1800)
            response.raise_for_status()
            reply = response.json()["choices"][0]["message"]["content"]
            messages.append({"role": "assistant", "content": reply})
        save_slot(base, conv["id"] + ".bin")


def acquire(*, exe, model, slot_dir, cache, conversations, cli):
    """Run the conversations on a fresh llama-server and save their slots in slot_dir.

    Refuses a slot_dir that already holds any of the slot files, which would be overwritten and
    then deleted.
    """
    names = [conv["id"] + ".bin" for conv in conversations]
    if os.path.isdir(slot_dir) and set(names) & set(os.listdir(slot_dir)):
        raise FileExistsError(f"{slot_dir} already holds slot files; pass a new --slots directory")
    os.makedirs(slot_dir, exist_ok=True)
    args = ["-c", str(CTX), "-np", "1", "--jinja", "--seed", str(SEED)]
    args += ["--slot-save-path", slot_dir + os.sep, *SERVER_FLAGS[cache]]
    log = os.path.join(slot_dir, "server.log")
    with server(exe, model.path, args, cli.port, log, cli.threads) as base:
        converse(base, conversations)


def score(path, inverter, eng_e, own_v, n_rot_v):
    """Return per-cell results for one slot, with its stored tokens (E1) as truth."""
    result = invert_file(eng_e, path)
    n_rot = next(stream for stream in result.state["streams"] if stream["cell_count"])["n_rot_v"]
    if n_rot != n_rot_v:
        raise RuntimeError(f"{path}: V rotation {n_rot}, simulated {n_rot_v}")
    truth = result.state["tokens"][result.pos]
    poc = poc_invert(inverter, path)
    if not np.array_equal(poc["pos"], result.pos):
        raise RuntimeError(f"{path}: PoC E2 and E2 v2 disagree on cell order")
    table = result.table
    missing = [
        int(truth[cell]) not in candidates(table, cand) for cell, cand in result.cells.items()
    ]
    return {
        "status": result.status.astype(str),
        "confident_wrong": (result.status == Status.CONFIDENT) & (result.ids != truth),
        "truth_not_in_candidates": np.array(missing, bool),
        "poc_e2_correct": poc["ids"] == truth,
        "v_err_to_own_model": rel(result.v, to_cache(own_v[truth], result.v_type, n_rot)),
        "v_gap_to_examiner_row": rel(result.v, table.rows[table.row_of[truth]]),
    }


def summarise(cells, hashes):
    """Return the cited numbers for the slots of one suspect file and cache type."""
    joined = {key: np.concatenate([slot[key] for slot in cells]) for key in cells[0]}
    status = Counter(joined["status"].tolist())
    return {
        "cells": len(joined["status"]),
        "poc_e2_correct": int(joined["poc_e2_correct"].sum()),
        **{kind.value: status[kind.value] for kind in Status if kind != Status.RESOLVED_E1},
        "confident_wrong": int(joined["confident_wrong"].sum()),
        "truth_not_in_candidates": int(joined["truth_not_in_candidates"].sum()),
        "v_err_to_own_model_max": float(joined["v_err_to_own_model"].max()),
        "v_gap_to_examiner_row_p50": float(np.median(joined["v_gap_to_examiner_row"])),
        "slot_sha256": hashes,
    }


def score_slots(*, slot_dir, conversations, delete, **score_args):
    """Hash and score each conversation's slot in slot_dir, deleting it afterwards if delete."""
    cells, hashes = [], {}
    for conv in conversations:
        path = os.path.join(slot_dir, conv["id"] + ".bin")
        try:
            hashes[conv["id"]] = sha256_file(path)
            cells.append(score(path, **score_args))
        except BaseException as error:
            # the parser's frame keeps its mmap of the slot open, and Windows cannot delete it
            traceback.clear_frames(error.__traceback__)
            raise
        finally:
            if delete and os.path.exists(path):  # a missing slot must not hide the first error
                os.remove(path)
    return summarise(cells, hashes)


def main():
    """Acquire, score, hash and delete the slots of every suspect file and cache type."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_server_args(parser)
    parser.add_argument("--port", type=int, default=8292)
    add_models(parser)
    cli = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    exe, _, tables = poc_paths(cli)
    m_e, eng_e = examiner(cli.poc)
    inverter = Inverter(tables, m_e)
    with open(os.path.join(cli.poc, "data", "conversations.json"), encoding="utf-8") as handle:
        conversations = json.load(handle)
    out = previous("real_engine", cli.models)
    for name in cli.models or SUSPECTS:
        control = name == EXAMINER  # scored on the PoC's own slots, which are evidence and kept
        model, _ = suspect(cli.poc, name, m_e)
        own_v = eng_e.V if control else build(model)
        for cache, (_, n_rot_v) in STORED_FORMS.items():
            if control:
                slot_dir = os.path.join(cli.poc, "runs", POC_RUNS[cache], "slots")
            else:
                stem = os.path.splitext(name)[0]
                slot_dir = os.path.join(os.path.abspath(cli.slots), f"{stem}_{cache}")
                acquire(
                    exe=exe,
                    model=model,
                    slot_dir=slot_dir,
                    cache=cache,
                    conversations=conversations,
                    cli=cli,
                )
            out.setdefault(name, {})[cache] = score_slots(
                slot_dir=slot_dir,
                conversations=conversations,
                delete=not control,
                inverter=inverter,
                eng_e=eng_e,
                own_v=own_v,
                n_rot_v=n_rot_v,
            )
            update_results("real_engine", out, RESULTS)


if __name__ == "__main__":
    main()
