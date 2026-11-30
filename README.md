# TokenTrail

Forensic recovery of local LLM conversations from inference-engine state: llama.cpp
session (slot-save) files, and process memory of engines such as Ollama and LM Studio.
TokenTrail rebuilds a role-attributed transcript from the stored token IDs, and, where
only the KV cache remains, recovers the tokens from the layer-0 key/value tensors.

**Scope.** Recovery from the KV cache (E2) and the model file check support the Qwen3 architecture only, and are
validated on Qwen3-4B Thinking 2507 and Qwen3-8B (Q4_K_M). For any other model, TokenTrail runs E1 alone, which
needs only the model's vocabulary; speaker turns are split for the ChatML and Llama 3 chat formats.

ICT3215 Digital Forensics project, Singapore Institute of Technology (group PA-G_1):
Daniel Lai, Joshua Gay Jun Han, Lee Tze Hern, Tan Yehan.

## Download

| File | What it is |
|---|---|
| [**tokentrail.exe**](https://github.com/XxHanpowerxX/TokenTrail/releases/latest/download/tokentrail.exe) | The tool, ready to run on Windows 10/11 (64-bit); no Python needed. Put it in a folder of its own on a writable drive (not the evidence drive) and double-click it. SHA-256: [tokentrail.exe.sha256](https://github.com/XxHanpowerxX/TokenTrail/releases/latest/download/tokentrail.exe.sha256) |
| [**Source code (zip)**](https://github.com/XxHanpowerxX/TokenTrail/releases/download/v1.1.0/tokentrail-v1.1.0.zip) | The tool's source for v1.1.0: `pip install -r requirements.txt`, then `python -m tokentrail`. SHA-256: [tokentrail-v1.1.0.zip.sha256](https://github.com/XxHanpowerxX/TokenTrail/releases/download/v1.1.0/tokentrail-v1.1.0.zip.sha256) |
| [**User manual (PDF)**](TokenTrail_User_Manual.pdf) | Installation, the menu, the workflow for each evidence type, the report, troubleshooting |

All versions: [Releases](https://github.com/XxHanpowerxX/TokenTrail/releases).

## Status

| Part | State |
|---|---|
| Proof of concept: llama.cpp slot files, Qwen3-4B, two separate recovery methods: from the stored token IDs (E1) and from the layer-0 KV cache alone (E2); see [Terms](#terms) | Done. 100% token recovery on 16 files, see [`poc/README.md`](poc/README.md) |
| TokenTrail tool (ingest, carve, recover, report) | `tokentrail.exe` with a menu (or `python -m tokentrail`), HTML report; download `tokentrail.exe` from [Releases](https://github.com/XxHanpowerxX/TokenTrail/releases/latest); see the user manual [`TokenTrail_User_Manual.pdf`](TokenTrail_User_Manual.pdf) |

## Terms

These names are used across the repo. Each says what it reads, and from which file.

- **Slot file** (`.bin`): what llama-server writes when a chat is saved (`--slot-save-path <dir>`, then `POST /slots/0?action=save`). The PoC's are in `poc/runs/<config>/slots/`. It holds **two copies of the conversation**:
  - `tokens[]`: the token IDs of the whole chat, in order (packed by llama-server; `poc/src/parse_state.py` unpacks them).
  - The **KV cache**: the model's working memory. For every token position (a **cell**) and every layer, the key (K) and value (V) vectors the model computed. Stored as F16, or as Q8_0 (`q8_0`, with a Hadamard rotation).
- **GGUF file**: the model file, e.g. `poc/models/qwen3-4b.gguf`. Holds the vocabulary (token ID to text) and the weights. Never committed.
- **E1 and E2 are two separate methods, not two steps.** Each reads a different copy of the conversation, so either can run without the other. On a complete slot file both run; the PoC ran both on all 16 files and got the same transcript, which is how E2 was shown to be accurate.
- **E1, recovery from the stored token IDs.**
  - Reads only `tokens[]` from the slot file (never the KV cache), and the vocabulary (`tokenizer.ggml.tokens`) from the GGUF.
  - Looks each ID up in the vocabulary and splits the chat into system, user and assistant turns. Code: `poc/src/e1_transcript.py`.
  - Simple and exact, but only works if `tokens[]` exists and was not tampered with: if it is missing, E1 has nothing; if it was edited, E1 reads the edit.
- **E2, recovery from the KV cache alone.**
  - Reads only the layer-0 V rows (and K rows) of the KV cache. Ignores `tokens[]` completely.
  - Reads from the GGUF the weights `token_embd`, `blk.0.attn_norm` and `blk.0.attn_v` (plus `blk.0.attn_k` and `blk.0.attn_k_norm` for K).
  - From those weights it computes a **table**: the layer-0 V every one of the 151,936 tokens produces. Layer-0 V depends only on the token, not on the text before it, so one table fits every chat. Tables are cached as `.npz` files: `poc/work/<model>_l0_tables.npz` (PoC) and `work/engine_tables/` (`recovery/`). Never committed.
  - Each cell's V is matched to its nearest table row, and that row's token is the answer. It **recovers** the text by lookup; nothing is generated or guessed by the model.
  - Needed whenever `tokens[]` is unavailable or untrusted: a damaged or partly carved file, a possibly edited `tokens[]` (E2 cross-checks E1), or KV data found in a memory dump with no slot file at all.
  - Needs the right model; `recovery/` checks this first (fingerprint, below).
  - **PoC E2** (`poc/src/e2_invert.py`): nearest V row, checked and re-ranked with K. Always picks one token.
  - **E2 v2** (`recovery/`): the same match, but every cell gets a verdict: `confident` (one token), `ambiguous` (candidates listed) or `duplicate` (tokens with identical rows, cannot be told apart).
  - **V-NN** ("V nearest neighbour"): the matching step alone, without K or verdicts. Used in simulations.
- **Fingerprint** (`recovery/fingerprint.py`): reads the slot file's header, the highest ID in `tokens[]` and the layer-0 K and V, and each candidate GGUF's header and weights, to name the GGUF that made the slot.
- **Key check** (`recovery/keycheck.py`): for each recovered token, recomputes its layer-0 K and V from the GGUF's weights and its position, and compares them with the slot file's stored K and V. Run on the E2 tokens and on `tokens[]`: a `tokens[]` entry that fails means `tokens[]` disagrees with the KV cache, a sign it was edited.
- **Truth**, in the experiments: the slot's own `tokens[]` (what E1 reads), and the client transcript logged when the chat was run (`poc/runs/<config>/`).

## Verify it yourself

A small public sample lets anyone check TokenTrail against a known answer. It holds two short invented chats on Qwen3-4B (llama.cpp b11793), their slot files, a copy with `tokens[]` edited, the expected output, and a `manifest.json` with every file's SHA-256.

Sample folder: [drive_upload](https://drive.google.com/drive/folders/1LxA0Q4kzB5NA8NmjoR8LTZ8NxuLI6grH)

1. **Download.** Clone this repo and run `pip install -r requirements.txt`. Put the sample folder in `work/public_sample/`, and save the [model](https://registry.ollama.ai/v2/library/qwen3/blobs/sha256:3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f) as `poc/models/qwen3-4b.gguf` (SHA-256 `3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f`).
2. **Check the hashes.** Compare `manifest.json` with the table below, then run `python acquisition/verify_sample.py work/public_sample`.
3. **Run one command.** `python -m recovery poc/models/qwen3-4b.gguf work/public_sample/slots/s1_canary.bin` (the first run takes about 30 s to build its table).
4. **Compare** the transcript with `work/public_sample/expected/s1_canary.e2.txt`. It contains the planted code `ZEPHYR-7429`.

To see tampering caught, run the same command on `slots/s1_canary_tampered.bin`: E2 still reads `ZEPHYR-7429` from the KV cache, while E1 (`python poc/src/e1_transcript.py poc/models/qwen3-4b.gguf <slot>`) reads the forged `ZEPHYR-1234` from `tokens[]`. The key check also warns that `tokens[]` disagrees with the KV cache at the 4 edited positions.

| File | SHA-256 |
|---|---|
| `manifest.json` | `685eafdecca94733f725c0ea70bf0492262269ea1bc7012d35eb0d77e875a9ff` |
| `slots/s1_canary.bin` | `a85a3c0bdc9d1a1f706f89f3c3bc908943354803b894a2b539886d9fa6e807f1` |
| `slots/s1_canary_tampered.bin` | `6649e7f76433a38b0443081aa73752803e8b80a7ce738f2ccbba678120ea37c5` |
| `slots/s2_plain.bin` | `5b02da24aec5d95ff0682b8801dc9e6326473b7ccebbc32c8b6b854efb4b4f3b` |

## Repository layout

```
poc/                 proof of concept (frozen reference)
  src/               parser, layer-0 inversion, acquisition and evaluation scripts
  data/              scripted test conversations with canary strings
  runs/<config>/     acquisition manifests (SHA-256), ground truth, server logs
  results/           scores and recovered transcripts
  reproduce.ps1      end-to-end reproduction on Windows
tokentrail/          the examiner tool (menu, or python -m tokentrail ingest|recover|report|search)
tokentrail.spec      PyInstaller spec; build_exe.py builds dist\tokentrail.exe on Windows
acquisition/         Part A: capture scripts, deleted-file disk and public sample builders
evidence/            Part A capture records and the final evaluation (manifests and hashes; the files are on the team drive)
recovery/            model file check, E2 with a verdict per KV cell, key check (python -m recovery); used by the tool
TokenTrail_User_Manual.pdf  user manual of the tool
case/                examiner cases written by the tool (git-ignored)
tests/               unit tests (python -m unittest discover -s tests -t .), run by CI
experiments/         one-off studies, each with its own README and results
  llama_server.py    shared helper that runs llama-server and saves a slot
  e2_engine_table/   acquisition and scoring behind recovery/'s results
  vocab_collision/   whole-vocabulary collision test of layer-0 V inversion
  mismatched_model/  layer-0 V inversion with a different file of the same model
  fingerprint/       which model file made a slot, from its header and layer-0 K and V
  key_check/         cutoff and catch rate of the per-token key check
  comparison/        strings, Volatility and LangurTrace against TokenTrail on the team's evidence
  langurtrace/       setup and checks of the LangurTrace comparison tool
scripts/             large-file check, and mock slots, disk image and carver for testing
```

## Working on the repo

Enable the large-file hook once per clone:

```
git config core.hooksPath .githooks
```

Model files, llama.cpp binaries, slot files and memory or disk images are never committed.
They are public downloads (fetched by `poc/reproduce.ps1`) or evidence kept on the team drive,
identified by the SHA-256 hashes in each `manifest.json`. Commits over 20 MB are blocked
locally and fail the CI check. Changes reach `main` through pull requests.

## Releases

- To publish one, either open **Actions > Release > Run workflow** on `main` and enter the version (for example `v1.1.0`; the tag is created for you), or tag a commit on `main` and push the tag:

  ```
  git tag v1.0.0
  git push origin v1.0.0
  ```

- `.github/workflows/release.yml` then runs the tests, builds `tokentrail.exe` on Windows (and smoke-tests it), and publishes a GitHub release with:
  - `tokentrail.exe`, the binary (Windows 10/11, no Python needed), and its SHA-256;
  - `tokentrail-v1.0.0.zip`, the tool's source, and its SHA-256;
  - `TokenTrail_User_Manual.pdf`.
- The zip holds the tool only: `tokentrail/`, `recovery/` and `poc/src/` (which the tool imports), `requirements.txt`, the user manual (`TokenTrail_User_Manual.pdf`) and this README. Experiments, tests, PoC evidence and other repo tooling stay out.
- To use the binary: download `tokentrail.exe` into a folder of its own and run it (steps in the user manual). To use the source: unzip, `pip install -r requirements.txt`, then `python -m tokentrail` (the menu; steps in `TokenTrail_User_Manual.pdf`), or `python -m recovery <model.gguf | models dir> <slot.bin>` for one slot file.
- A tag that is not on `main`, or failing tests, publishes nothing.
- When `TokenTrail_User_Manual.pdf` changes on `main`, `.github/workflows/release-manual.yml` replaces the manual on the latest release, so the two stay the same.
