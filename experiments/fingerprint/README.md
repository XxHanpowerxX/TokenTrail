# Model file fingerprinting (which file made a slot)

Given a slot file and a folder of GGUFs, `recovery.fingerprint` names the file that made the slot, or says that none did. Method and policy: [`recovery/README.md`](../../recovery/README.md#model-file-check-fingerprint). This test runs it on every slot we have, against 7 files. Every number below is in [`results/results.json`](results/results.json).

## Result

- **Every slot names the file that made it**, as `exact_file`, with `tokens[]` (38 slots) and with the KV cache alone (12 slots, 512 cells each).
- **No other file was ever labelled `exact_file`** (`wrong_file_exact` 0 in every set).
- **The unsloth Q4_K_M and Q6_K files are told apart.** Their layer-0 V is byte-identical (V gap ≤ 1.8e-6), so V alone would tie them. Their `attn_k` differs (Q4_K against Q6_K), and K gives a 1.0-1.2% gap.
- **Other files of the same model are `same_model`:** median gap 1.6-7.0% (V) and 0.39-4.4% (K).
- **The sibling fine-tune is `no_match`:** Qwen3-4B-Instruct-2507 has the same shape and vocabulary, and a median V gap of 12.7-15.3%. That is only 1.3 times the 10% cutoff (see Limits).
- **Another family is ruled out by shape alone:** Llama 3.2 3B has 28 layers against 36, and 128,256 tokens against IDs up to 151,668.
- **Without the maker's file**, every slot is refused by default. With `--allow-same-model`, the nearest other Qwen3-4B-Thinking file is used, with the warning.

## Gaps by relation (median over cells, range over slots, `tokens[]`)

| Candidate file | Cache | Label | V gap p50 | K gap p50 | Largest cell gap |
|---|---|---|---|---|---|
| File that made the slot | F16 | exact_file 24/24 | 0 to 1.8e-6 | 3.5e-9 to 1.3e-7 | 4.5e-4 |
| File that made the slot | q8_0 | exact_file 14/14 | 0 | 0 | 1.1e-3 |
| Same layer-0 V, other `attn_k` | F16, q8_0 | same_model 16/16 | 0 to 1.8e-6 | 1.0 to 1.2% | 3.7% |
| Other file of the same model | F16, q8_0 | same_model | 1.6 to 7.0% | 0.39 to 4.4% | 12.5% |
| Qwen3-4B-Instruct-2507 Q4_K_M | F16, q8_0 | no_match 38/38 | 12.7 to 15.3% | 2.6 to 4.8% | 35% |
| Llama 3.2 3B Instruct Q4_K_M | F16, q8_0 | no_match 38/38 | (shape) | (shape) | |

- The F16 rows include the PoC's transposed-V (`-fa off`) and plain (`-fa on`) layouts.
- The exact file's median is far below the floors used for `exact_file` (1e-4 F16, 2e-3 q8_0).
- The closest wrong file is the unsloth Q6_K's K on slots made by the unsloth Q8_0: 3.9e-3 (F16) and 5.1e-3 (q8_0). That is 39 times the F16 floor but only 2.5 times the q8_0 floor. Its V gap (2.8-2.9%) rules it out anyway.
- KV-only gives the same labels and gaps within a few percent of these (`kv_only.by_relation`).

## Slots and files

| Made by | Cache | Slots | Cells |
|---|---|---|---|
| `qwen3-4b.gguf` (Ollama Q4_K_M, the PoC) | F16 ×3 configs, q8_0 | 16 | 12,767 |
| unsloth Q8_0 | F16, q8_0 | 3 + 1 | 2,008 |
| unsloth Q6_K | F16, q8_0 | 4 + 4 | 3,815 |
| unsloth Q4_K_M | F16, q8_0 | 4 + 4 | 3,796 |
| unsloth Q2_K | F16, q8_0 | 1 + 1 | 1,097 |

- The PoC slots are the 16 in `poc/runs/*/slots/`.
- The 22 suspect slots were made by `experiments.mismatched_model.real_engine.acquire`, with the same settings as that test, at 8 threads. They are not committed (evidence size). Some sets have fewer than 4 conversations because of a CPU limit on the shared PC.
- Downloaded candidates, both checked against the SHA-256 Hugging Face lists:
  - `Llama-3.2-3B-Instruct-Q4_K_M.gguf` (bartowski): `6c1a2b41…c728ff`
  - `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (unsloth): `3605803b…c67e597`

## Limits

- **The 10% `same_model` cutoff has little headroom below a sibling.** Instruct-2507 sits at 12.7%. A closer fine-tune, or a heavier quant of the same model (IQ types, below Q2_K), could cross it either way. That is why a `same_model` file is used only with `--allow-same-model` and a warning.
- **The label sees layer 0 only.** Files with byte-identical layer-0 tensors are reported as a tie; no such pair was found here.
- **One publisher, one release:** 4 unsloth files and the Ollama file of Qwen3-4B-Thinking-2507, one other family, and one sibling.
- **Qwen3 only:** the values are recomputed for the `qwen3` graph. Other architectures can still be ruled out by shape, or are `not_checked`.
- **Caches F16 and q8_0 only.** Other cache types are `not_checked`.
- **KV-only** builds and caches each candidate's V table (0.6 GB, about 30 s each).
- One machine, one build (b11793, CPU, x86 AVX2).

## How to run

From the repo root, with the `poc/.venv` Python, at most 8 threads:

```powershell
$env:OMP_NUM_THREADS = 8; $env:OPENBLAS_NUM_THREADS = 8; $env:PYTHON_CPU_COUNT = 8
python -m recovery poc/models poc/runs/fa_off_c4096/slots/c1_insider.bin --fingerprint-only
python -m experiments.fingerprint.run --slots <dir> [--acquire] [--tokens-only]   # about 10 min
python -m unittest tests.recovery.test_fingerprint
$env:TT_POC_DIR = "poc"; python -m unittest tests.recovery.test_fingerprint_poc
```

- `--slots` holds the suspect slots as `<file stem>_<cache>/`. `--acquire` makes the missing ones with llama-server (`--threads`, default 8), which takes about 5 minutes per set.
- The script writes `results/results.json`: per set, which file was selected, and the gaps grouped by relation.
