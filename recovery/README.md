# recovery: E2 with a verdict per KV cell

Recovers tokens from a llama.cpp slot file's layer-0 V and marks each cell `confident`, `ambiguous` (candidates listed) or `duplicate` (identical rows, no token). Stored `tokens[]` (E1) can resolve open cells. `poc/` is imported read-only. Validated only for Qwen3 4B Thinking 2507 Q4_K_M on llama.cpp b11793. Results and how they were measured: [`experiments/e2_engine_table/`](../experiments/e2_engine_table/README.md).

## Method

1. **Table:** `V = W_v @ Q8_K(h)` (`Q8_0(h)` for Q8_0 weights), then F16 or rotation + Q8_0, chosen from the file's cache type. Rows are compared in stored form; identical rows are merged.
2. **Margin:** runner-up distance / max(best distance, floor × ‖v‖), with floor 1e-4 (F16) and 2e-3 (q8_0). Below 2 is `ambiguous`. Without the floor, a cell that lands exactly on a row has infinite margin even when the true row is the runner-up. The floors are the largest cell-to-own-row errors measured before they were fixed, rounded up: 6.2e-5 (F16 cluster) and 1.09e-3 (q8_0 PoC, `max_v_err` in the scores.json of commit `02928ff`).
3. **K is not used.** Wrong tokens in the low-norm cluster pass K too, and a K veto never fired on any file (`k_mismatch` 0 in the same file).
4. **E1** (`--use-stored`): a stored token among an open cell's candidates gives `resolved_e1`. A stored token that disagrees with KV changes nothing.

## Modules and running

`engine_table` (V table), `verdicts` (rules, E1), `slots` (slot file in), `render` (transcript markers, JSON report), and the CLI in `__main__`. Importing `recovery` puts `poc/src` on `sys.path`. Use the `poc/.venv` Python (`poc/requirements.txt`), from the repo root:

```
python -m recovery <model.gguf> <slot.bin> [--use-stored] [--json out.json]
python -m unittest discover -s tests -t .
```

The V table (151,936 × 1,024 float32, 0.62 GB) is built on first use in about 30 s and cached in `work/engine_tables.npz` (git-ignored, `--cache` to move it). In RAM each cache type's table takes about 1.2 GB as float64. The unit tests need no model or slot file. `tests/recovery/test_poc_regression.py` runs E2 on the 16 PoC slot files when `TT_POC_DIR` points at a `poc/` folder that has them.

## Limits

- Mixed-file F16 noise reached 1.26e-4, above the 1e-4 floor: headroom over the cutoff is 1.6×, not the planned 3.2×.
- On q8_0, ambiguous cluster cells have a median of 2,062 candidates, which says little more than "in the cluster".
- E1 and KV disagreeing (a sign of an edited `tokens[]`) is not flagged.
- One machine, one build, 16 threads. Floors are per model; other models need their own measurement.
