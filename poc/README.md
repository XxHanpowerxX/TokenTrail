# TokenTrail proof of concept: recovering a conversation from a llama.cpp slot-save file

This PoC tests the core claim of the TokenTrail proposal (ICT3215, group PA-G_1): a conversation held
by a local LLM can be recovered from the engine's saved session state, both

* **E1**: from the token IDs stored in the file, and
* **E2**: from the **layer-0 KV tensors alone**, ignoring the stored token IDs, by inverting the
  model's layer-0 value projection over the whole vocabulary and verifying each guess against the key
  at the cell's position (after Luo et al., NDSS 2026).

Scope: session files saved through llama-server's own slot-save API only. No process-memory acquisition or carving.

## Headline results (16 slot files, 4 conversations x 4 engine configurations)

| config | V layout | KV type (Hadamard n_rot K/V) | KV cells | E1 roles | E1 msgs exact: client (model view) | E1 canaries | **E2 token accuracy** | E2 msgs exact: client (model view) | E2 canaries |
|---|---|---|---|---|---|---|---|---|---|
| `fa_off_c4096` | transposed (v_trans=1) | F16 (0/0) | 2,922 | 4/4 | 28/30 (29/30) | 20/20 | **100.00%** (2922/2922) | 28/30 (29/30) | 20/20 |
| `fa_off_c16384` | transposed (v_trans=1) | F16 (0/0) | 2,922 | 4/4 | 28/30 (29/30) | 20/20 | **100.00%** (2922/2922) | 28/30 (29/30) | 20/20 |
| `fa_on_c4096` | row-major (v_trans=0) | F16 (0/0) | 3,472 | 4/4 | 29/30 (29/30) | 20/20 | **100.00%** (3472/3472) | 29/30 (29/30) | 20/20 |
| `fa_on_c4096_q8_0` (stretch) | row-major (v_trans=0) | Q8_0 (128/64) | 3,451 | 4/4 | 28/30 (28/30) | 20/20 | **100.00%** (3451/3451) | 28/30 (28/30) | 20/20 |

* **E1** (stored token IDs, offline detokeniser): role attribution correct in 16/16 files and all 80/80
  canaries recovered. Every message matches the client transcript exactly, except:
  (a) final replies cut by `max_tokens` (one per file marked † in `results/results.md`). These are missing
  only their last sampled token, which never enters the cache.
  (b) one c1 reply in the FA-off runs, where the cache holds the template's shortened "model view" (see Limitations).
* **E2** (layer-0 K/V only; stored IDs used solely for scoring): **12,767 / 12,767 cells recovered = 100%**.
  The E2 transcripts are byte-identical to E1 in every file.
  * V nearest-neighbour relative error: median 1.1-1.4%, max 2.5%.
  * Nearest-neighbour margin (2nd-best distance / best distance): min 14.7 over all cells.
  * K verification at the cell's position: median relative error 0.15% (F16) / 0.32% (q8_0), max 0.7%,
    versus ~10.5% for the runner-up candidate. K therefore independently confirms every token.
  * K re-ranking was never needed (V-NN alone is also 100%).
  * Position-free inversion from K alone (RoPE preserves per-pair norms) also scored 100% in all 16 files.
* **Flash attention on/off** (V stored transposed vs row-major) and **context size 4k vs 16k** make no
  difference. With identical inputs the FA-off 4k and 16k files hold identical conversations (same canaries,
  same token count).
* **q8_0 KV cache (stretch)**: llama.cpp Hadamard-rotates K (n_rot 128) and V (n_rot 64) before quantising.
  After un-rotation, inversion is 100%. Without un-rotation it collapses to 0.1% (median V error 126%),
  so this step is essential.
* **Off-by-one**: stored tokens = KV cells in every file, at positions 0..n−1. The client saw exactly one
  more token (the last sampled one), which is in neither.

Full per-file table: [`results/results.md`](results/results.md). Machine-readable data: `results/results.json`.
Recovered transcripts: `results/transcripts/<config>/<conv>.e1.txt` / `.e2.txt`.

## Setup and versions

| item | value |
|---|---|
| host | Windows 11 Pro (10.0.26300), 16 logical CPUs, 31 GB RAM, CPU-only inference |
| model | Ollama `qwen3:4b` (Ollama 0.40.3 container) = **Qwen3 4B Thinking 2507**, Q4_K_M (file type 15) |
| model GGUF SHA-256 | `3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f` (same as the Ollama blob digest) |
| model shape | 36 layers, 32 Q heads, 8 KV heads x 128, n_embd 2560, vocab 151,936, rope freq_base 5,000,000, rms eps 1e-6 |
| layer-0 weight types | token_embd Q6_K, attn_k Q4_K, attn_v Q6_K, norms F32 |
| inference engine | llama.cpp **b11793** (commit `824eaecf4`), release `llama-b11793-bin-win-cpu-x64.zip`, SHA-256 `775ed03e04de82682b6d2ea9d2f48d683b5aba63e8e0e02269ed30c9e49eba39` |
| source reference | `git clone --branch b11793` of ggml-org/llama.cpp; gguf-py 0.19.0 installed from that tree into the local venv |
| Python | 3.13.16, numpy 2.5.4, requests 2.34.2 (all inside `poc/.venv`) |

Server command (per configuration; see each `runs/<config>/manifest.json` for the exact argv):

```
llama-server -m models/qwen3-4b.gguf -c <ctx> -np 1 --jinja --slot-save-path runs/<cfg>/slots/
             -fa <on|off> -ctk <f16|q8_0> -ctv <f16|q8_0> --reasoning-budget 16 --seed 42 -t 16
```

Requests: `/v1/chat/completions`, `temperature 0`, `seed 42`, `max_tokens 300`,
`"chat_template_kwargs": {"enable_thinking": false}`. After each conversation: `POST /slots/0?action=save`.

## Files

| file | purpose |
|---|---|
| `src/tt_common.py` | GGUF model access (`Model.weight` dequantises whole rows with gguf-py), offline byte-level BPE detokeniser, ChatML splitter, layer-0 maths (RMSNorm, NEOX RoPE, Hadamard un-rotation), vocabulary tables, nearest-neighbour inverter |
| `src/parse_state.py` | parser for the `ggsq` v4 per-sequence state file as written by llama-server b11793 |
| `data/conversations.json` | 4 scripted conversations with 5 canary strings each (c1 is the insider-misconduct scenario) |
| `src/run_conversations.py` | starts llama-server for one configuration, runs the scripts, logs ground truth, slot-saves, writes a SHA-256 manifest |
| `src/e1_transcript.py` | E1: stored token IDs to role-attributed transcript |
| `src/e2_invert.py` | E2: layer-0 K/V only to token IDs (V nearest neighbour, K verification and re-rank) |
| `src/evaluate.py` | scores E1 and E2 against the client transcript; writes `results/` |
| `reproduce.ps1` | full pipeline from a clean checkout |
| `runs/<config>/` | `manifest.json` (hashes of every artifact, server argv, slot-save responses), `ground_truth/*.json`, `server.log` (all committed); `slots/*.bin` are git-ignored and kept on the team drive (40-170 MB each) |
| `results/` | `results.md`, `results.json`, recovered transcripts `transcripts/<config>/<conv>.{e1,e2}.txt` |

## How to reproduce

```powershell
cd poc
powershell -ExecutionPolicy Bypass -File reproduce.ps1
```

Single file, by hand:

```powershell
.\.venv\Scripts\python src\parse_state.py runs\fa_off_c4096\slots\c1_insider.bin
.\.venv\Scripts\python src\e1_transcript.py models\qwen3-4b.gguf runs\fa_off_c4096\slots\c1_insider.bin
.\.venv\Scripts\python src\e2_invert.py models\qwen3-4b.gguf work\qwen3-4b_l0_tables.npz runs\fa_off_c4096\slots\c1_insider.bin
```

Another model / thinking mode (one command per configuration; the model path and SHA-256 and the
thinking mode go into each manifest, tables are built on first use as `work/<model stem>_l0_tables.npz`,
results land in `results/<model stem>/`):

```powershell
.\.venv\Scripts\python src\run_conversations.py --model models\qwen3-8b.gguf --thinking off --config q8b_nothink_fa_off_c4096 --fa off --ctx 4096
.\.venv\Scripts\python src\run_conversations.py --model models\qwen3-8b.gguf --thinking on  --config q8b_think_fa_off_c8192  --fa off --ctx 8192
.\.venv\Scripts\python src\evaluate.py --model models\qwen3-8b.gguf
```

`--thinking on|off` sets `enable_thinking` and appends ` /think` / ` /no_think` to the system prompt;
`--max-tokens` defaults to 300 (off) or 2048 (on). The old `--reasoning-budget 16` workaround for the
4B Thinking-2507 model is gone.

## Slot-save file format (llama.cpp b11793), as verified

```
u32 magic 0x67677371 'ggsq' | u32 version = 4 | u32 n_token | i32 tokens[n_token]
u32 n_stream
per stream: u32 cell_count                              (stops here if 0)
  cell_count x { i32 pos | u32 n_seq_id | [ext: i32 x, i32 y, i32 tok] | i32 seq_id[n_seq_id] }
  u32 v_trans | u32 n_layer | u32 n_rot_k | u32 n_rot_v
  n_layer x { i32 k_type | u64 k_row_bytes | cell_count rows }
  !v_trans: n_layer x { i32 v_type | u64 v_row_bytes | cell_count rows }
   v_trans: n_layer x { i32 v_type | u32 el_size | u32 n_embd_v_gqa | n_embd_v_gqa x cell_count elements }
[optional llama-server appendix: u32 'SCKP' 0x504b4353 | u32 version | u32 count | checkpoints...]
```

Corrections to the facts we started from, all checked in the b11793 source:

1. **`tokens[]` is not a plain token list when written by llama-server.** The server passes
   `server_tokens::serialize()` (tools/server/server-common.cpp): `i32 -1` marker, `u32 version=1`,
   `u32 n`, `i32 ids[n]`, `u32 n_media`, media start indices and media chunks, padded to 4 bytes. So
   `n_token` = n + 4 for a text-only chat. A parser that reads `tokens[]` directly sees a spurious
   `-1, 1, n` prefix and a trailing `0`. `parse_state.py` accepts both forms.
2. **Cell metadata can carry a 12-byte extension** (`llama_kv_cell_ext`: x, y, tok) when
   `has_cell_ext()`: M-RoPE models or PLE n-gram models. It is absent for Qwen3, but notably, for PLE
   models it would store a token ID per cell inside the KV section.
3. **llama-server may append a context-checkpoint block (`SCKP`) after the KV state** (SWA and
   recurrent models). There was none for Qwen3; the parser reports trailing bytes and identifies the block.
4. Hadamard rotation: `n_rot_k`/`n_rot_v` are non-zero only for a quantised cache. For Qwen3 with q8_0:
   n_rot_k = 128 and n_rot_v = 64. The matrix is the orthonormal Sylvester Walsh-Hadamard matrix
   (`ggml_gen_hadamard`), symmetric and self-inverse, applied per n_rot block of each row before
   quantisation. Undoing it = multiplying by the same matrix again.
5. Layer 0 for Qwen3 matches the description: `V = W_v · RMSNorm(e)·attn_norm`;
   `K = RoPE_NEOX(RMSNorm_head(W_k · h)·attn_k_norm, pos)`, n_rot = head_dim = 128, no RoPE scaling in this GGUF.

Review of the original drafts:

* `Model.weight(rows=slice)` was **correct**. GGUFReader exposes a 2-D quantised tensor as
  uint8 `(ne1, bytes_per_row)` (`quant_shape_to_byte_shape`), e.g. token_embd Q6_K is `(151936, 2100)`
  = 10 blocks x 210 bytes per row. So `data[rows]` selects whole rows on block boundaries, and
  `dequantize` returns `(rows, 2560)`. A guard for non-2-D tensors was added. The end-to-end check is
  that inverted V rows match the table with a median relative error of ~1.2% and a nearest-neighbour margin of ≥15x.
* `parse_state.py`: fixed items 1-3 above. It also now dequantises q8_0 (and other ggml types) via gguf-py,
  mmaps the file instead of copying it, checks the version, and reports the appendix.
* `detok`: it dropped USER_DEFINED tokens (`<think>`, `</think>`, `<tool_call>`) when `show_special=False`.
  llama.cpp's `token_to_piece` always prints those verbatim; only CONTROL/UNKNOWN tokens are special.
* Added: ChatML role splitting, `<think>` separation, Hadamard un-rotation, top-k + K re-rank, SHA-256 provenance in the tables.

## Limitations and caveats

* **Model choice.** Ollama's `qwen3:4b` tag now resolves to *Qwen3-4B-Thinking-2507*. Its chat template has
  no `enable_thinking` switch: it always opens `<think>`. We still send `enable_thinking:false` as specified,
  but it has no effect. `--reasoning-budget 0` is silently ignored by b11793 (a budget of 0 does not
  register), so we used a 16-token budget. A short reasoning trace for the final turn is therefore part of
  each recovered session. Earlier turns' reasoning is removed from the context by the template.
* **The cache records what the model saw, not what the client displayed.** In one c1 reply the model wrote a
  second `</think>` inside its visible answer. On the next turn the template kept only the text after it,
  so the session file holds a shorter version of that message than the client showed. Scores are therefore
  reported against both the client transcript and the "model view".
* **Off-by-one.** The final sampled token (usually `<|im_end|>`, or the last word when `max_tokens` cuts a
  reply) is in neither the stored token list nor the KV cache. `client_total_tokens − stored = 1`
  in every file. Stored tokens and KV cells line up exactly (`stored − cells = 0`, positions 0..n−1, contiguous).
* Only the current context of one slot survives: earlier conversations in the same slot are overwritten
  from the first differing token onwards (llama-server prefix reuse). Earlier turns survive only because
  they are re-sent as history.
* E2 needs the exact model weights (same GGUF/quantisation); the model fingerprint and SHA-256 are kept with the tables.
  Tokens with identical embeddings would be indistinguishable; none occurred.
* CPU only. With GPU offload the cache would live in VRAM, but slot-save still writes the same file format.
* The maths is Qwen3-specific (q/k-norm, NEOX RoPE). Other architectures need their own layer-0 function.
* Small sample: 4 scripted conversations x 4 configurations, deterministic decoding.
