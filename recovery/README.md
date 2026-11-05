# recovery: E2 with a verdict per KV cell

A slot file holds two copies of the chat: the token IDs (`tokens[]`) and the KV cache. E1 and E2 are separate methods, one per copy. E1 looks up `tokens[]` in the model file's (GGUF) vocabulary. E2, this package, ignores `tokens[]` and recovers the chat from the layer-0 KV cache alone, by matching each V row against a table computed from the GGUF's weights. It is a lookup, not generation, and it also works with no `tokens[]` at all (damaged file, memory dump) or as a cross-check when `tokens[]` may be edited. Full definitions, and which files each reads: [Terms](../README.md#terms).

Recovers tokens from a llama.cpp slot file's layer-0 V and marks each cell `confident`, `ambiguous` (candidates listed) or `duplicate` (identical rows, no token). Stored `tokens[]` (E1) can resolve open cells. `poc/` is imported read-only. Validated only for Qwen3 4B Thinking 2507 Q4_K_M on llama.cpp b11793. Results and how they were measured: [`experiments/e2_engine_table/`](../experiments/e2_engine_table/README.md).

## Method

1. **Table:** `V = W_v @ Q8_K(h)` (`Q8_0(h)` for Q8_0 weights), then F16 or rotation + Q8_0, chosen from the file's cache type. Rows are compared in stored form; identical rows are merged.
2. **Margin:** runner-up distance / max(best distance, floor × ‖v‖), with floor 1e-4 (F16) and 2e-3 (q8_0). Below 2 is `ambiguous`. Without the floor, a cell that lands exactly on a row has infinite margin even when the true row is the runner-up. The floors are the largest cell-to-own-row errors measured before they were fixed, rounded up: 6.2e-5 (F16 cluster) and 1.09e-3 (q8_0 PoC, `max_v_err` in the scores.json of commit `02928ff`).
3. **K is not used for verdicts** (the model file check below does use it). Wrong tokens in the low-norm cluster pass K too, and a K veto never fired on any file (`k_mismatch` 0 in the same file).
4. **E1** (`--use-stored`, reads the slot file's `tokens[]`): a stored token among an open cell's candidates gives `resolved_e1`. A stored token that disagrees with KV changes nothing.

## Model file check (fingerprint)

Before E2, the CLI checks which model file made the slot and refuses a file that did not. Results: [`experiments/fingerprint/`](../experiments/fingerprint/README.md).

1. **Shape**, from the headers only: layer count, K and V width per layer, and the largest token ID in `tokens[]` must fit the GGUF. This rules out other families (Llama 3.2 3B: 28 layers, 128,256 tokens).
2. **Values:** layer-0 V and K are recomputed for each cell's token (from `tokens[]`, or the nearest V row with `--kv-only`) and compared with the stored rows. Gap = ‖stored − recomputed‖ / ‖stored‖ per cell.
   - K is `RoPE_neox(RMSNorm_head(W_k @ q(h)) × k_norm)`, with RoPE angles in float32 as ggml-cpu builds them.
   - K matters: the unsloth Q4_K_M and Q6_K files have identical layer-0 V but different `attn_k`, so V alone would tie them.
3. **Label**, from the median gaps:
   - `exact_file`: V and K medians at or below the verdict floors (1e-4 F16, 2e-3 q8_0).
   - `same_model`: both medians at or below 10%.
   - `no_match`: anything else, or the shape does not fit.
   - `not_checked`: the shape fits, but the values cannot be recomputed (not qwen3, or another cache type).
4. **Policy** (agreed with Yehan, 5 Nov 2026):
   - `exact_file` is used.
   - Several `exact_file` files with byte-identical layer-0 tensors are a **tie**: all are named, and any gives the same tables. Different layer-0 bytes are refused.
   - `same_model` is refused unless `--allow-same-model` is given. Then a `WARNING` line is printed before and after the transcript, and the JSON report has `match: same_model` and the gaps.
   - `no_match` and `not_checked` are never used.
5. **Tables:** the chosen file's V table is cached per file in `work/engine_tables/<sha256[:16]>.npz`. The SHA-256 check in `engine_table.load` is unchanged.

## Modules and running

`fingerprint` (model file check), `engine_table` (V table), `verdicts` (rules, E1), `slots` (slot file in), `render` (transcript markers, JSON report), and the CLI in `__main__`. Importing `recovery` puts `poc/src` on `sys.path`. Use the `poc/.venv` Python (`poc/requirements.txt`), from the repo root:

```
python -m recovery <model.gguf | models dir> <slot.bin> [--use-stored] [--json out.json]
    [--allow-same-model] [--fingerprint-only] [--kv-only] [--cache table.npz]
python -m unittest discover -s tests -t .
```

From code (for the `tokentrail` CLI): `Registry(paths)` opens each GGUF once; `fingerprint(slot, registry)` returns the ranked candidates (`.to_dict()` for JSON); `select(fp, allow_same_model)` returns the file to use or raises `NoModelMatch`.

The V table (151,936 × 1,024 float32, 0.62 GB) is built on first use in about 30 s and cached in `work/engine_tables/` (git-ignored, `--cache` to name a file). In RAM each cache type's table takes about 1.2 GB as float64. The unit tests need no model or slot file. `tests/recovery/test_poc_regression.py` and `test_fingerprint_poc.py` run E2 and the model file check on the 16 PoC slot files when `TT_POC_DIR` points at a `poc/` folder that has them.

## Limits

- Mixed-file F16 noise reached 1.26e-4, above the 1e-4 floor: headroom over the cutoff is 1.6×, not the planned 3.2×.
- On q8_0, ambiguous cluster cells have a median of 2,062 candidates, which says little more than "in the cluster".
- E1 and KV disagreeing (a sign of an edited `tokens[]`) is not flagged.
- One machine, one build, 16 threads. Floors are per model; other models need their own measurement.
