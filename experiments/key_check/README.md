# Key check: results

The proposal promises "verifying each token by recomputing its keys". `recovery.keycheck` does this:

- For each cell it recomputes layer-0 K and V from the claimed token and its position, with the model file. The maths is the same as the fingerprint's.
- It compares the result with the K and V stored in the slot file.
- The CLI runs it on the E2 tokens and on `tokens[]` (E1).

This experiment sets the cutoff and measures what the check catches. Method and CLI output: [`recovery/README.md`](../../recovery/README.md#key-check). Every number below is in [`results/results.csv`](results/results.csv).

- **Slot file:** what llama-server saves. It holds two copies of the chat: the token IDs (`tokens[]`) and the KV cache.
- **Gap:** ‖stored − recomputed‖ / ‖stored‖, per cell. The larger of the K gap and the V gap is used.
- **Cutoff:** a cell passes when its gap is at or below 1e-3 (F16 cache) or 2e-3 (q8_0 cache).
- Full definitions: [Terms](../../README.md#terms).

## Result

- **No false alarms.** All 12,767 cells of the 16 PoC slots pass with their own token. The worst correct cell is 4.5e-4 (F16) and 1.1e-3 (q8_0). The cutoffs round these up, giving 2.2 and 1.8 times headroom.
- **Edits outside the cluster are always caught.**
  - Swapping each cell's token for its nearest other token by V, the hardest swap, fails on all 12,767 cells.
  - So does swapping in a random token.
  - The smallest wrong-token gap is 0.33, over 165 times the cutoff.
- **Edits inside the cluster are often missed.** This is the cluster of about 2,200 near-identical embeddings from [`vocab_collision`](../vocab_collision/README.md): mostly Thai and CJK compatibility forms. Only 236 of the tokens E2 gets wrong there can come from real text.
  - About 1,930 of them have byte-identical embeddings. They always pass for each other, so nothing in the cache can tell them apart.
  - For the other rows, swapping each for its nearest other row passes 167 of 288 times (F16) and 59 of 284 (q8_0).
- **End to end:** in a copy of `fa_on_c4096_q8_0/c1_insider.bin` with 4 `tokens[]` entries changed, the CLI flagged exactly those 4 positions (30, 31, 32, 200). The E2 transcript was unchanged.

| Cache | Token checked | Cells | Pass | Smallest gap | Median gap | Largest gap |
|---|---|---|---|---|---|---|
| F16 | correct | 9,316 | 9,316 | 0 | 5.0e-7 | 4.5e-4 |
| F16 | nearest other token | 9,316 | 0 | 0.33 | 0.65 | 1.11 |
| F16 | random token | 9,316 | 0 | 0.35 | 1.42 | 2.75 |
| F16 | cluster, nearest other row | 288 | 167 | 9.7e-7 | 8.6e-4 | 0.018 |
| q8_0 | correct | 3,451 | 3,451 | 0 | 0 | 1.1e-3 |
| q8_0 | nearest other token | 3,451 | 0 | 0.33 | 0.66 | 1.11 |
| q8_0 | random token | 3,451 | 0 | 0.73 | 1.44 | 2.75 |
| q8_0 | cluster, nearest other row | 284 | 59 | 9.7e-5 | 2.9e-3 | 0.019 |

## Method

- **Correct, nearest other token, random token:** every cell of the 16 PoC slots, made by `qwen3-4b.gguf`.
  - The nearest other token is the closest row of the V table that is not the cell's own row.
  - No cell held a duplicate token.
- **Cluster:**
  - The PoC chats hold no cluster token, so each cluster row's token is simulated at a random position, in the stored form of a PoC slot (F16, or q8_0 with its rotation).
  - It is then swapped for the token of its nearest other row.
  - The cluster is found as in `vocab_collision`: rows whose nearest other row is within 2% of the row's norm. It sits in the top 1.5% of V row norms. This found 2,212 tokens, against 2,215 there.
- The simulated cluster cells have no cache noise, so their gaps are slightly lower than a real cache would give.

## Limits

- One model file, one build (b11793, CPU), 16 slots. The cutoffs are per model, like the verdict floors: another model needs its own measurement.
- A pass means the cache is consistent with the token, not that no other token is.
- Only layer 0 is checked.

## How to run

From the repo root, with the `poc/.venv` Python, at most 8 threads. It takes about 50 s, plus about 30 s the first time to build the V table:

```powershell
$env:OMP_NUM_THREADS = 8; $env:OPENBLAS_NUM_THREADS = 8; $env:PYTHON_CPU_COUNT = 8
python -m experiments.key_check.run poc
```
