# recovery: E2 with a verdict per KV cell

A slot file holds two copies of the chat: the token IDs (`tokens[]`) and the KV cache. E1 and E2 are separate methods, one per copy. E1 looks up `tokens[]` in the model file's (GGUF) vocabulary. E2, this package, ignores `tokens[]` and recovers the chat from the layer-0 KV cache alone, by matching each V row against a table computed from the GGUF's weights. It is a lookup, not generation, and it also works with no `tokens[]` at all (damaged file, memory dump) or as a cross-check when `tokens[]` may be edited. Full definitions, and which files each reads: [Terms](../README.md#terms).

Recovers tokens from a llama.cpp slot file's layer-0 V and marks each cell `confident`, `ambiguous` (candidates listed) or `duplicate` (identical rows, no token). Stored `tokens[]` (E1) can resolve open cells. `poc/` is imported read-only. Qwen3 architecture only (other architectures are refused); validated on Qwen3-4B Thinking 2507 and Qwen3-8B, both Q4_K_M, with llama.cpp b11793 and b11889 slot files and Ollama and LM Studio process dumps ([`evidence/final_eval/`](../evidence/final_eval/README.md)). Results and how they were measured: [`experiments/e2_engine_table/`](../experiments/e2_engine_table/README.md).

## Method

1. **Table:** `V = W_v @ Q8_K(h)` (`Q8_0(h)` for Q8_0 weights), then F16 or rotation + Q8_0, chosen from the file's cache type. Rows are compared in stored form; identical rows are merged.
2. **Margin:** runner-up distance / max(best distance, floor × ‖v‖), with floor 1e-4 (F16) and 2e-3 (q8_0). Below 2 is `ambiguous`. Without the floor, a cell that lands exactly on a row has infinite margin even when the true row is the runner-up. The floors are the largest cell-to-own-row errors measured before they were fixed, rounded up: 6.2e-5 (F16 cluster) and 1.09e-3 (q8_0 PoC, `max_v_err` in the scores.json of commit `93550ed`).
3. **K is not used for verdicts** (the model file check below does use it). Wrong tokens in the cluster of near-identical embeddings ([`vocab_collision`](../experiments/vocab_collision/README.md)) pass K too, and a K veto never fired on any file (`k_mismatch` 0 in the same file).
4. **E1** (`--use-stored`, reads the slot file's `tokens[]`): a stored token among an open cell's candidates gives `resolved_e1`. A stored token that disagrees with KV changes nothing.

## Model file check (fingerprint)

Before E2, the CLI checks which model file made the slot, and refuses a file that did not. Results: [`experiments/fingerprint/`](../experiments/fingerprint/README.md).

1. **Shape**, from the headers: layer count, layer-0 K and V widths, and the largest ID in `tokens[]` must fit the GGUF. This rules out other families.
2. **Values:** layer-0 V and K are recomputed for each cell's token (from `tokens[]`, or the nearest V row with `--kv-only`). Gap = ‖stored − recomputed‖ / ‖stored‖ per cell.
   - K = `RoPE_neox(RMSNorm_head(W_k @ q(h)) × k_norm)`, RoPE angles in float32 as ggml-cpu builds them.
   - K is needed: two files can have identical layer-0 V but different `attn_k`.
3. **Label**, from the median gaps:
   - `exact_file`: V and K at or below the verdict floors (1e-4 F16, 2e-3 q8_0).
   - `same_model`: both at or below 10%.
   - `no_match`: anything else, a shape that does not fit, or a file the values cannot be recomputed for (not qwen3, another cache type).
4. **Policy:**
   - `exact_file` is used.
   - `same_model` is refused unless `--allow-same-model` is given. Then a `WARNING` is printed before and after the transcript and saved in the JSON.
   - `no_match` is never used.

## Key check

After E2, the CLI checks each recovered token against the cache, as the proposal promises ("verifying each token by recomputing its keys"). Results: [`experiments/key_check/`](../experiments/key_check/README.md).

1. For each cell, layer-0 K and V are recomputed from its token and position with the selected model file (the same maths as the model file check), and compared with the stored K and V.
2. A cell is consistent with the cache when both gaps are at or below the cutoff: 1e-3 (F16) or 2e-3 (q8_0). These are the largest gaps of a correct token on the 16 PoC slots, 4.5e-4 and 1.1e-3, rounded up.
3. It runs twice:
   - **E2 tokens:** open cells (ambiguous, duplicate) are not checked.
   - **`tokens[]` (E1):** a cell that fails means `tokens[]` disagrees with the cache. The CLI prints a `WARNING` with the positions, a sign that `tokens[]` was edited.
4. The counts and failing positions go in the JSON report under `key_check`. The check does not change any verdict.
   - It runs only with an `exact_file` model. With `--allow-same-model` it is skipped, because another file's gaps (1–7%) would fail every cell.
5. **What a pass means:** the cache is consistent with that token, not that no other token is.
   - Duplicate tokens (identical embeddings) have identical K and V, so they always pass for each other.
   - In the cluster of near-identical embeddings, swapping a token for its nearest other row passes 167 of 288 times (F16) and 59 of 284 (q8_0).
   - Every other swap measured fails, with the smallest gap 0.33, over 165 times the cutoff.

## Modules and running

`fingerprint` (model file check), `keycheck` (key check), `engine_table` (V table), `verdicts` (rules, E1), `slots` (slot file in), `render` (transcript markers, JSON report), and the CLI in `__main__`. Importing `recovery` puts `poc/src` on `sys.path`. Use the `poc/.venv` Python (`poc/requirements.txt`), from the repo root:

```
python -m recovery <model.gguf | models dir> <slot.bin> [--use-stored] [--json out.json]
    [--allow-same-model] [--kv-only] [--cache table.npz]
python -m unittest discover -s tests -t .
```

From code (for the `tokentrail` CLI): `fingerprint(slot, model_files(path))` returns a dict with the slot's shape and the candidates, best first; `select(fp, allow_same_model)` returns the candidate to use and a warning, or raises `NoModelMatch`.

The V table (151,936 × 1,024 float32, 0.62 GB) is built on first use in about 30 s and cached per model file in `work/engine_tables/<sha256[:16]>.npz` (git-ignored, `--cache` to name a file). In RAM each cache type's table takes about 1.2 GB as float64. The nearest-row search uses at most 8 threads; set `TT_THREADS` to change that. The unit tests need no model or slot file, and run on GitHub (`.github/workflows/tests.yml`). The layer-0 K and V maths is checked on a 1.2 MB slice of real PoC data in `tests/recovery/data/`. `tests/recovery/test_poc_regression.py` and `test_fingerprint_poc.py` run E2 and the model file check on the 16 PoC slot files when `TT_POC_DIR` points at a `poc/` folder that has them.

## Limits

- Mixed-file F16 noise reached 1.26e-4, above the 1e-4 floor: headroom over the cutoff is 1.6×, not the planned 3.2×.
- On q8_0, ambiguous cluster cells have a median of 2,062 candidates, which says little more than "in the cluster".
- An edit of `tokens[]` that swaps tokens inside the cluster, or between duplicates, is often not flagged (key check above).
- One machine, one build, 16 threads. Floors are per model; other models need their own measurement.
- Tables exist for F16 and q8_0 caches only; `to_cache` refuses any other cache type, and the memory scan does not look for one ([#106](https://github.com/XxHanpowerxX/TokenTrail/issues/106)).
- In a memory dump, cells carry no sequence ID, so chats served at once from a shared (unified) cache can be joined into one session ([#105](https://github.com/XxHanpowerxX/TokenTrail/issues/105)). A slot file holds one sequence.
