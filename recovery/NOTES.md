# recovery: E2 with per-cell verdicts

Recovers tokens from a llama.cpp slot file's layer-0 V and marks each cell `confident`, `ambiguous` (candidates listed) or `duplicate` (identical rows, no token). Stored `tokens[]` (E1) can resolve open cells. `poc/` is imported read-only. Validated only for Qwen3 4B Thinking 2507 Q4_K_M on llama.cpp b11793.

## Result

| input | cells | confident | ambiguous | duplicate | confident and wrong | true token missing | correct with E1 |
|---|---|---|---|---|---|---|---|
| 12 PoC files, F16 | 9,316 | 9,316 | 0 | 0 | 0 | n/a | n/a |
| 4 PoC files, q8_0 | 3,451 | 3,451 | 0 | 0 | 0 | n/a | n/a |
| cluster, F16 | 2,172 | 234 | 5 | 1,933 | 0 | 0 | 2,172 |
| cluster, q8_0 | 2,172 | 47 | 189 | 1,936 | 0 | 0 | 2,172 |
| mixed (cluster + 6,000 random), F16 | 8,172 | 6,165 | 5 | 2,002 | 0 | 0 | 8,172 |
| mixed (cluster + 6,000 random), q8_0 | 8,172 | 5,975 | 192 | 2,005 | 0 | 0 | 8,172 |

Numbers are in `results/scores.json`. PoC transcripts equal E1 byte for byte, with all 80 canaries. On the cluster files the PoC's E2 got 9 (F16) and 7 (q8_0) cells right, flagging none (PR #3 `experiments/vocab_collision/results/results.json`, `real_engine.poc_e2_correct`). The cluster is the 2,172 tokens that `experiments/vocab_collision/collision_test.py` found failing (`data/cluster_tokens.txt`). The mixed files shuffle it with 6,000 random vocabulary tokens; their file names start with `holdout_`.

## Method

1. **Table:** `V = W_v @ Q8_K(h)`, then F16 or rotation + Q8_0, chosen from the file's cache type. Rows are compared in stored form; identical rows are merged.
2. **Margin:** runner-up distance / max(best distance, floor × ‖v‖), with floor 1e-4 (F16) and 2e-3 (q8_0). Below 2 is `ambiguous`. Without the floor, a cell that lands exactly on a row has infinite margin even when the true row is the runner-up. The floors are the largest cell-to-own-row errors measured before they were fixed, rounded up: 6.2e-5 (F16 cluster, `max_v_err_to_true_row`) and 1.09e-3 (q8_0 PoC, `max_v_err` in the `02928ff` scores.json).
3. **K is not used.** Wrong tokens in the low-norm cluster pass K too, and a K veto never fired on any file (`k_mismatch` 0 in the `02928ff` scores.json).
4. **E1** (`--use-stored`): a stored token among an open cell's candidates gives `resolved_e1`. A stored token that disagrees with KV changes nothing.

## Layout and running

A package: `engine_table` (V table), `verdicts` (rules, E1), `slots` (slot file in), `render` (transcript markers, report), `llama_server` and `acquire` (making slot files), `score`, and one CLI in `__main__`. Importing `recovery` puts `poc/src` on `sys.path`. Use the `poc/.venv` Python (`poc/requirements.txt`: numpy, requests), from the repo root:

```
python -m unittest discover -s recovery/tests
python -m recovery invert <model.gguf> <slot.bin> [--use-stored] [--json out.json]
python -m recovery acquire --poc <poc dir> --slots <dir>
python -m recovery score --poc <poc dir> --slots <dir>
```

The tests need no model, slot file or server. The V table (151,936 × 1,024 float32, 0.62 GB) is built on first use in about 30 s and cached in `work/engine_tables.npz` (git-ignored, `--cache` to move it). In RAM each cache type's table takes about 1.2 GB as float64. Acquisition takes about 10 min and scoring about 8. Slot files are not kept; their hashes are in `results/scores.json`. `score` checks the PoC totals against `poc/results/results.json`.

## Limits

- Mixed F16 noise reached 1.26e-4, above the 1e-4 floor: headroom over the cutoff is 1.6×, not the planned 3.2×.
- On q8_0, 189 of the 2,172 cluster cells are ambiguous with a median of 2,062 candidates (`candidates_p50`), which says little more than "in the cluster".
- E1 and KV disagreeing (a sign of an edited `tokens[]`) is not flagged.
- The mixed files reuse the same 2,172 hard tokens; they add noise samples, not new hard tokens.
- One machine, one build, 16 threads. Floors are per model; other models need their own measurement.
- After PR #5 (Role-D's `split_chatml` change) merged, the 16 PoC files were rescored: unchanged at 12,767/12,767 with all transcripts equal to E1. The cluster and mixed files were deleted and not rescored.

## Proposed `poc/README.md` wording (not applied)

Sources are keys in PR #3's `experiments/vocab_collision/results/results.json`.

- **Line 29**, add: "These figures are for the observed cells, not the whole vocabulary."
- **Line 30**, add: "Not a vocabulary-wide bound: in simulation 1,902 of the 151,669 non-[PAD] tokens get the wrong row on F16." (`sweep.non_pad_entries`, `sweep.simulated_v_nn_recovered`)
- **Line 32**, add: "Not proof of a token: on the cluster files, the PoC's mostly wrong picks have a median K error of 0.17% (F16) and 0.32% (q8_0)." (`real_engine.k_err_median_of_chosen_token`)
- **Line 139**, end with: "...a nearest-neighbour margin of ≥15x on the observed cells."
- **Line 164:** "Tokens with identical embeddings (1,930 in this model, 8 groups) are indistinguishable from KV and can only be resolved from stored `tokens[]`." (`sweep.exact_duplicate_tokens`, `sweep.exact_duplicate_groups`)
