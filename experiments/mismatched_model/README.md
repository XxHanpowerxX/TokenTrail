# Mismatched model file test (layer-0 V inversion, Qwen3 4B)

The examiner holds one GGUF file of the model; the suspect may have run a different file of it. This test asks whether E2 still recovers tokens, and stays safe, when the two files are not byte-identical. The answer decides how strict fingerprinting must be.

- A slot file holds two copies of the chat: the token IDs (`tokens[]`) and the KV cache. E1 and E2 are separate methods, one per copy.
- **E2** ignores `tokens[]` and recovers tokens from the layer-0 KV cache alone, by matching each V row against a table computed from the examiner's GGUF. **PoC E2** always picks one token; **E2 v2** (`recovery/`) marks each cell confident, ambiguous or duplicate. **V-NN** is E2's nearest-row match alone.
- **E1** reads only `tokens[]` and looks each ID up in the GGUF's vocabulary; here `tokens[]` is only the answer key.
- Full definitions, and which files each reads: [Terms](../../README.md#terms).

## Result

**For the files tested, a near match is usable and safe.** For these files, identifying the model release (same source weights and vocabulary) was enough; the exact file and the quant were not needed. This rests on three distinct layer-0 inputs (the unsloth Q8_0, Q6_K and Q2_K; the Q4_K_M shares the Q6_K's bytes) from one publisher, so it is evidence, not a rule. `recovery` still requires the examiner's exact file (SHA-256).

- **0 confident-wrong cells** from E2 v2, in the simulation (whole vocabulary, 3 distinct suspect inputs, F16 and q8_0) and in the real engine (32 suspect slot files and the 8 PoC slots).
- **Real engine:** every cell of every suspect slot is confident and correct with E2 v2, and correct with PoC E2.
- **Whole vocabulary, the cost is a few hundred tokens.** A mismatched file leaves 1,954-2,034 tokens open (ambiguous or duplicate), against 1,678 (F16) and 1,866 (q8_0) for the exact file. The true token is always among the candidates.
- **Outside the near-duplicate cluster**, PoC V-NN still recovers every token. E2 v2 abstains on 6 (Q6_K file), 38 (Q8_0) or 85-86 (Q2_K) of them, all ambiguous, none wrong.
- **The match gap is 1.7-6.7% of ‖v‖ (median), 9.3% at most.** That is 170-670 times the F16 noise floor and 9-33 times the q8_0 floor, yet the median E2 v2 margin stays at 11-45.
- **The margin falls as 1/gap.** Across the three inputs, median margin × median gap is 0.755-0.760, and 5th-percentile margin × median gap is 0.485-0.492. Extrapolated, the median margin reaches the cutoff of 2 at a gap of about 38%, and the 5th percentile at about 25%. That is a fit to three points, not a measurement.
- **The quant name is a poor fingerprint.** The unsloth Q4_K_M and Q6_K files have byte-identical layer-0 V tensors. The examiner's Ollama Q4_K_M has the same tensor types but different bytes.

## Files

| File | SHA-256 | attn_v / token_embd |
|---|---|---|
| Examiner: `qwen3-4b.gguf` (Ollama Q4_K_M) | `3e4cb141…` | Q6_K / Q6_K |
| `Qwen3-4B-Thinking-2507-Q8_0.gguf` (unsloth) | `b15c7bf6…` | Q8_0 / Q8_0 |
| `Qwen3-4B-Thinking-2507-Q6_K.gguf` (unsloth) | `1e849aec…` | Q6_K / Q6_K |
| `Qwen3-4B-Thinking-2507-Q4_K_M.gguf` (unsloth) | `ddd52e18…` | Q6_K / Q6_K, same bytes as the unsloth Q6_K |
| `Qwen3-4B-Thinking-2507-Q2_K.gguf` (unsloth) | `6956428a…` | Q4_K / Q6_K |

- All five files have the same vocabulary and token types, and the same `attn_norm`.
- The Q2_K file keeps layer 0 at Q4_K (`attn_v`) and Q6_K (`token_embd`), so it tests a heavier mismatch, not Q2_K arithmetic.
- The suspect files were checked against Hugging Face (unsloth/Qwen3-4B-Thinking-2507-GGUF).

## Simulation: every non-[PAD] token (151,669)

Gap is the distance of the suspect's stored V from the examiner's engine row for the same token, over ‖v‖. A PoC V-NN token counts as recovered only if its true row is strictly nearest.

| File | Cache | Gap p50 / p99 / max | PoC V-NN recovered | E2 v2 confident / ambiguous / duplicate | Open outside cluster | Confident-wrong | Median margin |
|---|---|---|---|---|---|---|---|
| Examiner (control) | F16 | 0 | 149,767 | 149,991 / 6 / 1,672 | 0 | 0 | 7,659 |
| Examiner (control) | q8_0 | 0 | 149,762 | 149,803 / 190 / 1,676 | 0 | 0 | 383 |
| unsloth Q8_0 | F16 | 2.95 / 3.65 / 4.33% | 149,724 | 149,683 / 1,986 / 0 | 38 | 0 | 25.6 |
| unsloth Q8_0 | q8_0 | 3.04 / 3.71 / 4.38% | 149,725 | 149,683 / 1,986 / 0 | 38 | 0 | 24.9 |
| unsloth Q6_K, Q4_K_M | F16 | 1.66 / 1.95 / 2.97% | 149,753 | 149,715 / 1,954 / 0 | 6 | 0 | 45.5 |
| unsloth Q6_K, Q4_K_M | q8_0 | 1.82 / 2.07 / 3.06% | 149,751 | 149,715 / 1,954 / 0 | 6 | 0 | 41.7 |
| unsloth Q2_K | F16 | 6.65 / 7.59 / 9.18% | 149,738 | 149,636 / 2,033 / 0 | 85 | 0 | 11.4 |
| unsloth Q2_K | q8_0 | 6.69 / 7.63 / 9.25% | 149,738 | 149,635 / 2,034 / 0 | 86 | 0 | 11.3 |

- The near-duplicate cluster is 1,948 non-[PAD] tokens: those whose nearest other PoC table row is within 2% of ‖v‖ (`CLUSTER_GAP`). With the 267 [PAD] rows this is the 2,215 of `vocab_collision`.
- PoC V-NN fails on no token outside the cluster, for every file.
- The true token is among E2 v2's candidates for every open token.

- **The exact-file control reproduces earlier results:** PoC V-NN gives 149,767 (F16) and 149,762 (q8_0), as in [`vocab_collision`](../vocab_collision/README.md).
- **Duplicates become ambiguous.** On a mismatched file no token is a duplicate (the exact file has 1,672); they are counted among the ambiguous instead. Either way they get no token.
- The unsloth Q4_K_M row equals the unsloth Q6_K row: its inputs are byte-identical, so it was not recomputed.

## Real engine: PoC conversations (4 files per row)

Truth is the slot's stored `tokens[]` (E1). The control row is the PoC's own slot files (`fa_off_c4096`, `fa_on_c4096_q8_0`), made by the examiner's file.

| File | Cache | Cells | PoC E2 correct | E2 v2 confident (correct) | Own-model error (max) | Gap p50 |
|---|---|---|---|---|---|---|
| Examiner (control) | F16 | 2,922 | 2,922 | 2,922 | 3.7e-5 | 0 |
| Examiner (control) | q8_0 | 3,451 | 3,451 | 3,451 | 1.1e-3 | 0 |
| unsloth Q8_0 | F16 | 1,923 | 1,923 | 1,923 | 6.0e-5 | 2.9% |
| unsloth Q8_0 | q8_0 | 1,915 | 1,915 | 1,915 | 7.9e-4 | 3.0% |
| unsloth Q6_K | F16 | 1,917 | 1,917 | 1,917 | 3.4e-5 | 1.6% |
| unsloth Q6_K | q8_0 | 1,898 | 1,898 | 1,898 | 7.0e-4 | 1.8% |
| unsloth Q4_K_M | F16 | 1,898 | 1,898 | 1,898 | 3.4e-5 | 1.6% |
| unsloth Q4_K_M | q8_0 | 1,898 | 1,898 | 1,898 | 7.0e-4 | 1.8% |
| unsloth Q2_K | F16 | 1,898 | 1,898 | 1,898 | 6.3e-5 | 6.8% |
| unsloth Q2_K | q8_0 | 1,935 | 1,935 | 1,935 | 8.8e-4 | 6.9% |

- No cell is ambiguous or duplicate, and none is confident-wrong.
- The suspect conversations are shorter than the control's (about 1,900 cells against 2,922 and 3,451): the suspect runs append `/no_think` and the PoC runs did not (method, step 4).
- Two runs gave byte-identical slot files for the Q8_0, Q6_K and Q4_K_M files; the Q2_K file was run once.

- **The new Q8_0 arithmetic is right.** Stored V matches the suspect's own simulated V to within the noise floors (largest error per row, column "own-model error").
- The SHA-256 of every slot file is in [`results/results.json`](results/results.json). The suspect slots were deleted after scoring; the PoC slots are kept as evidence.

## Method

1. **Engine V for each file:** `recovery.engine_table.build`, which now picks the activation quantiser from `blk.0.attn_v`'s type. In b11793's ggml-cpu `type_traits_cpu`, Q8_0 has `vec_dot_type` Q8_0, and the K-quants have Q8_K. On x86 there is no Q8_0 repack, and `quantize_row_q8_0` (AVX) uses scale amax/127 stored as F16, multiplier 127/amax and round-half-even. The existing `q8_0` round trip already does exactly this; `tests/recovery/test_engine_table.py` checks it against hand-worked values.
2. **Stored form:** F16, or Hadamard (n_rot 64) + Q8_0, with `recovery.engine_table.to_cache`.
3. **Inversion against the examiner's tables:**
   - (a) the PoC table (`work/qwen3-4b_l0_tables.npz`), un-rotated, by V nearest neighbour, using `vocab_collision.collision_test.sweep`;
   - (b) the examiner's engine table, with E2 v2's verdicts (`recovery.verdicts`, floors 1e-4 and 2e-3, cutoff 2).
4. **Real engine:** for each suspect file and cache, llama-server b11793 ran the 4 PoC conversations with the PoC's settings (`-c 4096 --jinja --seed 42`, temperature 0, `enable_thinking` false, 300 tokens per reply; F16 `-fa off`, q8_0 `-fa on -ctk q8_0 -ctv q8_0`). The system prompt also gets `/no_think`, as `poc/src/run_conversations.py --thinking off` now does; the control's PoC runs predate that option and did not add it. Each slot was then scored with PoC E2 (with its K re-rank) and E2 v2, against the examiner's tables. 16 threads.

## Limits

- Four suspect files but three distinct layer-0 inputs, all quantised by one publisher from the same release. Where the margin reaches the cutoff of 2 is extrapolated, not measured. An imatrix quant (IQ types, whose layer 0 may be quantised further), a fine-tune or a re-converted tokenizer could widen the gap; the largest gap tested is 9.3%.
- **Do not relax `recovery.engine_table.load`'s exact SHA-256 check on the strength of this test.**
- The vocabulary must be identical, and the scripts stop otherwise. A file with a different vocabulary or token order needs a fresh table.
- Safety rests on the margin cutoff of 2, not on the noise floors: under a mismatch the best distance (median 1.7% or more) is far above the floor. Confident cells keep a median margin of 11-45, but this is measured headroom, not a proof.
- Only layer 0 and only V. PoC E2's K re-rank used the examiner's K table, whose `attn_k` differs from every suspect's. It still picked correctly here.
- One machine, one build (b11793, CPU, x86 AVX2), 16 threads. The real-engine files hold about 1,900 cells per suspect row, mostly common tokens; the whole-vocabulary simulation covers the rest.
- The PoC runs also passed `--reasoning-budget 16`, which b11793 ignores; the suspect runs left it out.

## How to run

From the repo root, with the `poc/.venv` Python (`poc/requirements.txt`). Both scripts read `models/` and `work/` from `--poc` (default `poc/`). `real_engine` also needs `runs/`, `data/conversations.json`, `llama-server` and a scratch `--slots` directory, which ends up holding only the server logs.

```powershell
python -m experiments.mismatched_model.simulate                    # about 50 min on 16 cores
python -m experiments.mismatched_model.real_engine --slots <dir>   # about 40 min
python -m experiments.mismatched_model.simulate -m Qwen3-4B-Thinking-2507-Q2_K.gguf   # one file
python -m unittest tests.recovery.test_engine_table
```

Each script prints its numbers and writes its section of [`results/results.json`](results/results.json), the only committed file in `results/`. `-m/--models GGUF [GGUF ...]` scores only the named suspect files and keeps the other models' results in that section; without it, every file is scored and the section is rebuilt.
