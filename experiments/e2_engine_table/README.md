# E2 engine table: results

How [`recovery/`](../../recovery/README.md) was measured on the PoC files and on slot files made from the hardest tokens.

- A slot file holds two copies of the chat: the token IDs (`tokens[]`) and the KV cache. E1 and E2 are separate methods, one per copy.
- **E2** ignores `tokens[]` and recovers tokens from the layer-0 KV cache alone, by matching each V row against a table computed from the GGUF's weights.
- **E1** reads only `tokens[]` and looks each ID up in the GGUF's vocabulary. "Correct with E1" counts cells that are right once E1 (`--use-stored`) settles the ones E2 left open.
- Full definitions, and which files each reads: [Terms](../../README.md#terms).

## Result

| input | cells | confident | ambiguous | duplicate | confident and wrong | true token missing | correct with E1 |
|---|---|---|---|---|---|---|---|
| 12 PoC files, F16 | 9,316 | 9,316 | 0 | 0 | 0 | n/a | n/a |
| 4 PoC files, q8_0 | 3,451 | 3,451 | 0 | 0 | 0 | n/a | n/a |
| cluster, F16 | 2,172 | 234 | 5 | 1,933 | 0 | 0 | 2,172 |
| cluster, q8_0 | 2,172 | 47 | 189 | 1,936 | 0 | 0 | 2,172 |
| mixed (cluster + 6,000 random), F16 | 8,172 | 6,165 | 5 | 2,002 | 0 | 0 | 8,172 |
| mixed (cluster + 6,000 random), q8_0 | 8,172 | 5,975 | 192 | 2,005 | 0 | 0 | 8,172 |

- PoC transcripts equal E1 byte for byte, with all 80 canaries. Rescored after PR #5 (Role-D's `split_chatml` change): unchanged.
- On the cluster files the PoC's own E2 got 9 (F16) and 7 (q8_0) cells right, flagging none ([`vocab_collision`](../vocab_collision/README.md)).
- The cluster is the 2,172 tokens that `experiments/vocab_collision/collision_test.py` found failing (`cluster_tokens.txt`). The mixed files add 6,000 random tokens, so they add noise samples, not new hard tokens.

| slot file (deleted after scoring) | SHA-256 | largest cell-to-own-row error |
|---|---|---|
| `cluster_f16.bin` | `9b6a147d6f67ea67b5543a275bb16acf0113bad50f8f5bd79a7e46b7eda21220` | 6.21e-5 |
| `cluster_q8_0.bin` | `8209e8936d04d29838acaed48df50cfd292e612ecfa77164ccb41d2f5c36b2ea` | 8.87e-4 |
| `holdout_f16.bin` (mixed) | `b8d103410de80b1dbaed4deef2464fc7679737bc7fec1488d3a5f04f6c096c85` | 1.26e-4 |
| `holdout_q8_0.bin` (mixed) | `534e62be5b6342f67d987d21fe4a19863f2cc67a6885dbcc7fb782e745d52de7` | 9.98e-4 |

## Running

From the repo root, with the `poc/.venv` Python. Acquisition takes about 10 min and scoring about 8:

```
python -m experiments.e2_engine_table.acquire --poc <poc dir> --slots <dir>
python -m experiments.e2_engine_table.score --poc <poc dir> --slots <dir>
```

`score` writes `work/e2_scores.json` (git-ignored), checks the PoC totals against `poc/results/results.json`, and exits 1 if any requirement in the table fails.

## Proposed `poc/README.md` wording (not applied)

Sources are in [`experiments/vocab_collision/README.md`](../vocab_collision/README.md).

- **Line 29**, add: "These figures are for the observed cells, not the whole vocabulary."
- **Line 30**, add: "Not a vocabulary-wide bound: in simulation 1,902 of the 151,669 non-[PAD] tokens get the wrong row on F16."
- **Line 32**, add: "Not proof of a token: on the cluster files, the PoC's mostly wrong picks have a median K error of 0.17% (F16) and 0.32% (q8_0)."
- **Line 153**, end with: "...a nearest-neighbour margin of ≥15x on the observed cells."
- **Line 178:** "Tokens with identical embeddings (1,930 in this model, 8 groups) are indistinguishable from KV and can only be resolved from stored `tokens[]`."
