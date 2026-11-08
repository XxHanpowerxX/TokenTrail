"""Build layer0.npz: enough of two PoC slots and two GGUFs to recompute layer-0 K and V.

Keeps the first KV head (128 of 1,024 values) of 24 cells per slot, and only the weights that
head needs: attn_v and attn_k rows 0-127, the norms, and the token_embd rows of those tokens.
RMSNorm, RoPE and the Hadamard blocks (64 for V, 128 for K) all work within one head, so the
slice recomputes exactly. Keys are "<slot or model>:<name>", with GGUF tensor names and the
slot fields as parse_state names them. Run once from the repo root with the poc/.venv Python:

    python -m tests.recovery.data.build_layer0 <poc dir>
"""

import os
import sys

import numpy as np
from parse_state import parse
from tt_common import Model

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "layer0.npz")
MODELS = {"maker": "qwen3-4b.gguf", "q6_k": "Qwen3-4B-Thinking-2507-Q6_K.gguf"}
SLOTS = {"f16": "fa_off_c4096", "q8_0": "fa_on_c4096_q8_0"}  # both made by qwen3-4b.gguf
CELLS, HEAD = 24, 128


def main(poc: str) -> None:
    """Write the fixture from the PoC slots c1_insider.bin and the two model files."""
    z = {}
    for cache, run in SLOTS.items():
        st = parse(os.path.join(poc, "runs", run, "slots", "c1_insider.bin"), want_layers=(0,))
        s = next(x for x in st["streams"] if x["cell_count"])
        cells = np.linspace(0, s["cell_count"] - 1, CELLS).astype(np.int64)  # incl. the last
        z[f"{cache}:ids"] = st["tokens"][s["pos"][cells]]
        z[f"{cache}:pos"] = s["pos"][cells]
        z[f"{cache}:v"] = s["V"][0][cells, :HEAD]
        z[f"{cache}:k"] = s["K"][0][cells, :HEAD]
        for field in ("v_type", "k_type", "n_rot_v", "n_rot_k"):
            z[f"{cache}:{field}"] = np.array(s[field])
    z["embd_ids"] = np.unique(np.concatenate([z[f"{c}:ids"] for c in SLOTS]))
    rows = {"token_embd.weight": z["embd_ids"], "blk.0.attn_v.weight": slice(HEAD)}
    rows["blk.0.attn_k.weight"] = slice(HEAD)
    for key, name in MODELS.items():
        m = Model(os.path.join(poc, "models", name))
        z[f"{key}:eps"], z[f"{key}:rope_base"] = np.array(m.eps), np.array(m.rope_base)
        for t in (*rows, "blk.0.attn_norm.weight", "blk.0.attn_k_norm.weight"):
            w = m.tensors[t]
            z[f"{key}:{t}"] = np.ascontiguousarray(w.data[rows.get(t, slice(None))])  # raw bytes
            z[f"{key}:{t}:type"] = np.array(w.tensor_type.name)
    np.savez_compressed(OUT, **z)
    print(OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main(sys.argv[1])
