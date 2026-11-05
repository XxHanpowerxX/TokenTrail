# TokenTrail

Forensic recovery of local LLM conversations from inference-engine state: llama.cpp
session (slot-save) files, and process memory of engines such as Ollama and LM Studio.
TokenTrail rebuilds a role-attributed transcript from the stored token IDs, and, where
only the KV cache remains, recovers the tokens from the layer-0 key/value tensors.

ICT3215 Digital Forensics project, Singapore Institute of Technology (group PA-G_1):
Daniel Lai, Joshua Gay Jun Han, Lee Tze Hern, Tan Yehan.

## Status

| Part | State |
|---|---|
| Proof of concept: llama.cpp slot files, Qwen3-4B, recovery from token IDs (E1) and from layer-0 KV alone (E2) | Done. 100% token recovery on 16 files, see [`poc/README.md`](poc/README.md) |
| TokenTrail tool (ingest, carve, recover, report) | `tokentrail.exe` with a menu (or `python -m tokentrail`), HTML report; see [`docs/tool-instructions.md`](docs/tool-instructions.md) |

## Repository layout

```
poc/                 proof of concept (frozen reference)
  src/               parser, layer-0 inversion, acquisition and evaluation scripts
  data/              scripted test conversations with canary strings
  runs/<config>/     acquisition manifests (SHA-256), ground truth, server logs
  results/           scores and recovered transcripts
  reproduce.ps1      end-to-end reproduction on Windows
tokentrail/          the examiner tool (menu, or python -m tokentrail ingest|recover|report)
tokentrail.spec      PyInstaller spec; build_exe.py (or build_exe.ps1) builds dist\tokentrail.exe on Windows
recovery/            E2 with a verdict per KV cell (python -m recovery); used by the tool
docs/                tool instructions
case/                examiner cases written by the tool (git-ignored)
tests/               unit tests (python -m unittest discover -s tests -t .)
experiments/         one-off studies, each with its own README and results
  llama_server.py    shared helper that runs llama-server and saves a slot
  e2_engine_table/   acquisition and scoring behind recovery/'s results
  vocab_collision/   whole-vocabulary collision test of layer-0 V inversion
  langurtrace/       setup and checks of the LangurTrace comparison tool
scripts/             repository tooling (large-file check)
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
