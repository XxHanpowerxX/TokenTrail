# Whole-vocabulary collision test (layer-0 V inversion, Qwen3 4B)

The PoC recovered every token in 16 slot files. This test asks whether layer-0 V inversion works for all 151,936 vocabulary entries, not just the tokens those files happened to use.

- **V-NN** (simulated): for each token, compute its layer-0 V from the GGUF's weights and check that its own table row is the nearest. No slot file needed.
- **PoC E2** (real engine): llama-server makes slot files, and `poc/src/e2_invert.py` recovers them from their layer-0 KV cache alone.
- **E1** reads only a slot file's stored token IDs (`tokens[]`), never the KV cache. E1 and E2 are separate methods: a slot file holds both copies of the chat.
- Full definitions, and which files each reads: [Terms](../../README.md#terms).

## Result

**"Works for every token" is false.** About 1,900 entries fail, all in one tight cluster of near-identical embeddings (mostly Thai, plus CJK compatibility forms). [`recovery/`](../../recovery/README.md) now flags these cells instead of guessing.

| | F16 cache | q8_0 cache |
|---|---|---|
| Simulated V-NN, non-[PAD] entries recovered | 149,767 / 151,669 (98.75%; 1,902 fail) | 149,762 / 151,669 (98.74%; 1,907 fail) |
| Smallest margin outside the cluster (simulated) | 1.37 | 1.35 |
| Real engine, PoC E2 on the 2,172 failing tokens | 9 correct | 7 correct |
| Real engine, PoC E2 on 3,998 other tokens | 3,995 correct | 3,995 correct |

- **1,930 tokens have byte-identical embeddings**, in 8 groups, so no layer can separate them. Only the stored `tokens[]` list (E1) can.
- **Failures are silent.** The K error of the PoC's wrong pick looks normal (median 0.17% F16, 0.32% q8_0).
- **236 failing tokens can come from real text** (the real tokenizer emits them), mostly compatibility forms. 1,643 of the 1,898 failing normal tokens cannot be produced under an approximation of the qwen2 split regex, with 0 contradictions against the real tokenizer.
- `<|im_start|>`, `<|im_end|>`, `<|endoftext|>` and the user-defined tokens are all safe: no user-defined token fails, and their smallest margin is 13.4 (q8_0; 13.6 on F16).
- The 3,998 other tokens ([`sample_tokens.txt`](sample_tokens.txt)) are the 157 with a simulated margin below 5 plus 3,841 random ones. Which group the 3 errors fell in was not recorded.

## Method

- Simulate what llama.cpp b11793 stores for every token, `V = W_v @ Q8_K(h)` then F16 or Hadamard + q8_0, with `recovery.engine_table`. On all 12,767 cells of the PoC slot files, the plain table's median V error is 1.2-1.4%, while the engine model's largest is 0.006% (F16) and 0.11% (q8_0).
- Invert each simulated row by nearest neighbour against the PoC table (S1 F16, S2 q8_0). A token counts only if its true row is strictly closest. S0 compares the table with itself and defines the cluster: the 2,215 tokens whose nearest other row is within 2% of row norm. No failure lies outside it.
- Run the failing tokens and the sample through the real `llama-server`, and invert the saved slots with the PoC's own E2.

## Limitations

- These results hold for this GGUF only: Qwen3 4B Thinking 2507, Q4_K_M, SHA-256 `3e4cb141...`.
- 98.75% counts vocabulary entries, not occurrences in text, and is simulated V-NN, not full E2.
- The cluster edge is not sharp: the smallest margin outside it rises from 1.37 at 2% to 2.39 at 5% and 4.28 at 10%.
- Only layer 0 was tested. 23 partial UTF-8 tokens are undecided for text reach.
- Several `poc/README.md` claims hold only for its 16 files: "none occurred" (duplicates, line 178), "K confirms every token" (line 32), margin ≥ 14.7 and ≥15x (lines 30 and 153), and V error max 2.5% (line 29; the vocabulary maximum is 3.1%).

## How to run

From the repo root, with the `poc/.venv` Python (`poc/requirements.txt`). The scripts read `models/`, `work/` and `runs/` from `--poc` (default `poc/`); the last two also need `llama-server` and a scratch `--slots` directory (about 470 MB). In order:

```powershell
python -m experiments.vocab_collision.collision_test                   # 453 s on 16 cores
python -m experiments.vocab_collision.real_cluster_check --slots <dir>
python -m experiments.vocab_collision.audit_checks --slots <dir>
```

Each script prints its numbers and writes its section of [`results/results.json`](results/results.json), the only committed file in `results/`. The `sweep` and `validation` sections are from a fresh run of `collision_test`. The `real_engine` and `audit` sections are from the recorded llama-server runs and were not rerun; the audit numbers that need no server (regex, cluster, sample size) were recomputed from the fresh sweep and match.
