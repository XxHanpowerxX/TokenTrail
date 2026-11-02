# E2 with engine tables and per-cell verdicts

Brings the whole-vocabulary collision test into the E2 path. `poc/` is unchanged and is imported read-only. Applies to Qwen3 4B Thinking 2507, Q4_K_M, llama.cpp b11793 only.

## Result

| input | cells | confident | ambiguous | duplicate | confident and wrong | true token missing from candidates | correct with E1 |
|---|---|---|---|---|---|---|---|
| 12 PoC files, F16 | 9,316 | 9,316 | 0 | 0 | 0 | n/a | n/a |
| 4 PoC files, q8_0 | 3,451 | 3,451 | 0 | 0 | 0 | n/a | n/a |
| cluster, F16 | 2,172 | 234 | 5 | 1,933 | **0** | 0 | 2,172 |
| cluster, q8_0 | 2,172 | 47 | 189 | 1,936 | **0** | 0 | 2,172 |
| held out, F16 | 8,172 | 6,165 | 5 | 2,002 | **0** | 0 | 8,172 |
| held out, q8_0 | 8,172 | 5,975 | 192 | 2,005 | **0** | 0 | 8,172 |

* The 16 PoC files stay at 12,767/12,767, all confident. Transcripts equal E1 byte for byte, and roles and all 80 canaries are intact.
* On the same cluster, the PoC E2 gave 9/2,172 (F16) and 7/2,172 (q8_0) correct, with nothing flagged.
* No cell in any file had its K veto fire.
* Outside the cluster, no token is ever flagged. Across all 151,936 tokens, the ones that can never be confident are the 1,932 / 1,936 duplicates plus 6 (F16) / 192 (q8_0) near-duplicates, all in the low-norm cluster.

Numbers are in `results/scores.json`. `score.py` exits non-zero if any requirement fails.

## How a cell gets its verdict

1. **Table.** `V = W_v @ Q8_K(h)` and `K = RoPE(RMSNorm_head(W_k @ Q8_K(h)) * k_norm, pos)`, then F16, or rotation + Q8_0. The variant is chosen from the file's `v_type` and `n_rot_v`. Any other cache type is refused. Rows are compared in stored form, so a cell can match a row exactly.
2. **Duplicates.** Tokens with identical rows share one table row, so the runner-up is always a different row. A best row with more than one token is `duplicate` and carries no token.
3. **Margin.** `runner-up distance / max(best distance, noise floor × ‖v‖)`. Below 2 is `ambiguous`, and every token within 2 × that base is listed.
4. **K.** K can only lower a verdict. There is no K re-rank: the audit found it made 3 real tokens worse, and here the answer always comes from V.
5. **E1.** With `--use-stored`, a stored token among the candidates gives `resolved_e1`. A stored token outside them, or one disagreeing with a confident cell, gives `conflict_e1` and no token. Neither status counts as KV-only recovery.

## Threshold

The floor is 1e-4 (F16) and 2e-3 (q8_0). The cutoff is 2.

**Why a floor.** A plain ratio is infinite when a cell lands exactly on a row, as most do, and that row may be the wrong one. Token 147815 in the F16 cluster file landed on the wrong row at a plain margin of exactly 2.0, which a plain cutoff of 2 would have called confident. Its floored margin is 0.31.

**Why the numbers.** The floor is the largest distance between a real cell and its own row on the files available when it was fixed (6.2e-5, 1.09e-3), rounded up. If the true row is within the floor, the margin is at most 1, so any cutoff above 1 keeps a wrong token out. A cutoff of 2 extends that to noise of twice the floor. This comes from the noise, not from the PoC files: their minimum floored margins of 3,310 and 165 would pass nearly any cutoff.

**Held-out test.** Both thresholds were fixed before the held-out files existed. Those files have the cluster tokens shuffled among 6,000 random vocabulary tokens, so positions and batch layout differ.

* No confident cell was wrong.
* **F16 noise reached 1.26e-4, above the floor** and twice what was measured before. It is still inside the 2e-4 that the cutoff covers, but the headroom is 1.6×, not the 3.2× expected. The V thresholds were left alone so the held-out result stays valid.
* q8_0 noise reached 9.98e-4, within the floor.
* K error reached 0.096% on q8_0, so the K limit was raised from 0.1% to 0.2% after this test. That change was not itself tested on fresh data.

## Limits

* **q8_0 gives up correct answers.** 189 of the 236 non-duplicate cluster cells are correct by V but flagged, with a median of 2,062 candidates. That list says little more than "somewhere in the cluster". The floor could be tightened, but only with new data to test it on.
* **The near-duplicate claims rest on few cells.** The cluster and held-out files contain the same 2,172 tokens, and each file holds one or two rows per token. The held-out test adds noise samples, not new difficult tokens.
* One machine, one server build, 16 threads, a raw token prompt. Other batch sizes or hardware may raise the noise. Positions stayed below 8,172, while F16 K noise may grow with position.
* The candidate list assumes noise of at most 2 × the floor. A cell beyond that could list the wrong tokens, though the margin rule would still have to pass for it to be confident.
* The 2 / 6 extra engine-level duplicates beyond the 1,930 byte-identical tokens might be separable by K. They are treated as duplicates.
* Noise floors are per model. Role-D's other models need their own measurement. Role-D's `split_chatml` change touches a function used here, but this code was not run on that branch. No file overlaps, since `poc/` is unchanged.

## Proposed wording for `poc/README.md` (suggestion only, not applied)

**Line 29**, add:
> These figures are for the observed cells. Across the vocabulary, simulated V error reaches 3.1%.

**Line 30**:
> Nearest-neighbour margin (2nd-best distance / best distance): min 14.7 over the 12,767 observed cells. This is not a vocabulary-wide bound: with the same table, 726 other tokens fall below 14.7 on F16, and the minimum is below 1.

**Line 32**:
> K verification at the cell's position: median relative error 0.15% (F16) / 0.32% (q8_0), max 0.7%, versus ~10.5% for the runner-up candidate in these files. K agreed with every token here, but this is not proof of a token: in a low-norm cluster of about 2,300 tokens, wrong tokens also pass K (runner-up error as low as 0.15%).

**Line 139**, end the sentence with:
> ...a nearest-neighbour margin of ≥15x on the observed cells.

**Line 164**:
> Tokens with identical embeddings are indistinguishable from KV. None occurred in the 16 files, but this model has 1,930 such tokens in 8 groups (`recovery/NOTES.md`). They can only be resolved from stored `tokens[]`.

## Running it

From the repo root, with the `poc/.venv` Python:

```
python -m unittest discover -s recovery/tests
python recovery/e2.py <model.gguf> <slot.bin> --cache work/engine_tables.npz [--use-stored] [--json out.json]
python recovery/make_cluster_slots.py --poc <poc dir> --slots <dir>
python recovery/score.py --poc <poc dir> --cluster <dir> --cache work/engine_tables.npz --vocab
```

The tables build in about 30 s on first use (1.2 GB, git-ignored). Acquisition takes about 10 minutes and scoring about 8. Slot files are not kept. Their hashes are in `results/scores.json`. `cluster_f16.bin` and `cluster_q8_0.bin` reproduced byte for byte against the experiment's hashes; the held-out files use a fixed seed, but that reproduction was not checked.
