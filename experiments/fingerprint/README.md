# Model file fingerprinting: results

`recovery.fingerprint` names the model file that made a slot, or refuses. Method, thresholds and policy: [`recovery/README.md`](../../recovery/README.md#model-file-check-fingerprint). Every number below is in [`results/results.csv`](results/results.csv), one row per relation and cache.

## Result

- **Every slot names the file that made it as `exact_file`:** 38 of 38 slots with `tokens[]`, and 12 of 12 with the KV cache alone (512 cells each).
- **No other file was ever `exact_file`.**
- **The unsloth Q4_K_M and Q6_K files are told apart by K.** Their layer-0 V is identical (V gap ≤ 1.8e-6), but K gives a 1.0–1.2% gap.
- **Other files of the same model are `same_model`:** median gap 1.6–7.0% (V) and 0.39–4.4% (K).
- **The sibling fine-tune is `no_match`:** Qwen3-4B-Instruct-2507 has the same shape, and a median V gap of 12.7–15.3%.
- **Another family is ruled out by shape:** Llama 3.2 3B has 28 layers, against 36.
- **Without the maker's file**, the best file is `same_model`, so recovery is refused unless `--allow-same-model` is given.

## Gaps by relation (`tokens[]`; median per slot, range over slots)

| Candidate file | Cache | Label | V gap | K gap | Largest cell gap |
|---|---|---|---|---|---|
| File that made the slot | F16 | exact_file 24/24 | 0 to 1.8e-6 | 3.5e-9 to 1.3e-7 | 4.5e-4 |
| File that made the slot | q8_0 | exact_file 14/14 | 0 | 0 | 1.1e-3 |
| Same layer-0 V, other `attn_k` | F16, q8_0 | same_model 16/16 | 0 to 1.8e-6 | 1.0 to 1.2% | 3.7% |
| Other file of the same model | F16, q8_0 | same_model 136/136 | 1.6 to 7.0% | 0.39 to 4.4% | 12.5% |
| Qwen3-4B-Instruct-2507 Q4_K_M | F16, q8_0 | no_match 38/38 | 12.7 to 15.3% | 2.6 to 4.8% | 35% |
| Llama 3.2 3B Instruct Q4_K_M | F16, q8_0 | no_match 38/38 | (shape) | (shape) | |

- The smallest K gap of another file is 3.9e-3 (F16) and 5.1e-3 (q8_0): 39 and 2.5 times the `exact_file` floors.
- KV-only (`kv_only` rows) gives the same labels and similar gaps.

## Slots and candidate files

- 16 PoC slots (`poc/runs/*/slots/`, made by `qwen3-4b.gguf`): F16 in 3 configs (12), q8_0 (4).
- 22 suspect slots made by unsloth Qwen3-4B-Thinking-2507 files, F16 + q8_0: Q8_0 3 + 1, Q6_K 4 + 4, Q4_K_M 4 + 4, Q2_K 1 + 1. Made with `experiments.mismatched_model.real_engine.acquire` at 8 threads. Not committed (evidence size). Some sets have fewer than 4 slots because of the CPU limit on the shared PC.
- Downloaded candidates, both checked against the SHA-256 Hugging Face lists:
  - `Llama-3.2-3B-Instruct-Q4_K_M.gguf` (bartowski): `6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff`
  - `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (unsloth): `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`

## Limits

- **Little headroom below a sibling:** Instruct-2507 is only 1.3 times the 10% `same_model` cutoff. A closer fine-tune or a heavier quant could cross it. That is why `same_model` is opt-in.
- **Layer 0 only:** two files with identical layer-0 tensors would both be `exact_file`, and the first is picked. Their V tables are identical, so E2 gives the same result. No such pair was found here.
- **One publisher, one release:** 4 unsloth files and the Ollama file of Qwen3-4B-Thinking-2507, one sibling, one other family.
- **Qwen3 graph, F16 and q8_0 caches only.** Anything else is `no_match`, with the reason.
- **KV-only** builds and caches each candidate's V table (0.6 GB, about 30 s each).
- One machine, one build (b11793, CPU, x86 AVX2).

## How to run

From the repo root, with the `poc/.venv` Python, at most 8 threads:

```powershell
$env:OMP_NUM_THREADS = 8; $env:OPENBLAS_NUM_THREADS = 8; $env:PYTHON_CPU_COUNT = 8
python -m experiments.fingerprint.run --slots <dir> [--acquire]   # about 40 min
$env:TT_POC_DIR = "poc"; python -m unittest tests.recovery.test_fingerprint_poc
```

- `--slots` holds the suspect slots as `<file stem>_<cache>/`. `--acquire` makes the missing ones with llama-server (`--threads`, default 8), about 5 minutes per set.
- The committed CSV was converted from the last full run, before the code was simplified. The K and V maths did not change.
