"""E2: recover tokens from layer-0 KV tensors ALONE (stored token IDs are not used).

For every cache cell: undo the Hadamard rotation if the cache is quantised, invert layer-0 V
by nearest neighbour over the vocabulary table, then verify the guess by recomputing K at the
cell's position. Among the top-k V candidates the one with the lowest combined V+K error is kept
("K re-rank"); the plain V nearest neighbour is reported too.

  python src/e2_invert.py models/qwen3-4b.gguf work/qwen3-4b_l0_tables.npz runs/<cfg>/slots/<conv>.bin
"""
import sys

import numpy as np

from parse_state import parse
from tt_common import Inverter, Model, detok, unrotate


def invert_file(inv: Inverter, path: str, topk: int = 5) -> dict:
    st = parse(path, want_layers=(0,))
    s = next(x for x in st["streams"] if x["cell_count"])
    order = np.argsort(s["pos"], kind="stable")
    pos = s["pos"][order]
    k = unrotate(s["K"][0][order], s["n_rot_k"])
    v = unrotate(s["V"][0][order], s["n_rot_v"])
    ids_v, v_err, margin, cand = inv.invert_v(v, topk=topk)
    # K verification of every candidate, at the cell's own position
    k_cand = np.stack([inv.k_err(cand[:, j], k, pos) for j in range(cand.shape[1])], 1)
    v_cand = np.stack([np.linalg.norm(v - inv.V[cand[:, j]], axis=1) / (np.linalg.norm(v, axis=1) + 1e-12)
                       for j in range(cand.shape[1])], 1)
    best = np.argmin(v_cand + k_cand, 1)
    ids = cand[np.arange(len(cand)), best]
    return {"state": st, "stream": s, "pos": pos, "ids": ids, "ids_v": ids_v, "v_err": v_err,
            "margin": margin, "k_err": k_cand[np.arange(len(cand)), best], "k_err_vnn": k_cand[:, 0],
            "k_err_2nd": k_cand[:, 1],
            "reranked": int((best != 0).sum())}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    m = Model(sys.argv[1])
    inv = Inverter(sys.argv[2], m)
    r = invert_file(inv, sys.argv[3])
    print(f"cells={len(r['ids'])} median v_err={np.median(r['v_err']):.4f} median k_err={np.median(r['k_err']):.4f} "
          f"min margin={r['margin'].min():.3f} reranked={r['reranked']}")
    print(detok(m, r["ids"]))
