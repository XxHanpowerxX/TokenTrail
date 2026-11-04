# LangurTrace: can TokenTrail be compared against it?

Purpose: can LangurTrace, the tool the proposal cites, be obtained, run and fairly compared with TokenTrail?

## Verdict: usable with limits (observed on the authors' 2025 data only)

- The authors' source runs without KAPE and mostly reproduces their sample, with 2 code differences (below).
  No current client app was tested.
- It reads application records on disk. It has no parser for llama.cpp slot files, KV state or memory, so a 0 there
  means "out of scope", not "lost".
- Skip KAPE: the parser does not need it, and getting it needs a form on the
  [Kroll KAPE page](https://www.kroll.com/en/services/cyber/reactive-services/kroll-artifact-parser-and-extractor-kape)
  and personal acceptance of its [EULA](https://www.kroll.com/en/end-user-license-agreement) (not downloaded).
  Do not run `LangurTrace.exe`; commit `3ed4648` is the reference.
- The paper releases it as an "open-source tool" (abstract, contributions and tool section), but the repo has no
  LICENSE file, so no terms for modifying or redistributing the code are stated. We run and cite it and commit
  none of its code (`third_party/` is git-ignored).

## Source and hashes

| Item | Value |
|---|---|
| [jeongramon/LangurTrace](https://github.com/jeongramon/LangurTrace) (cited in the paper) | commit `3ed4648be420a79c8bcb806b061289e7bfe1e511` |
| `dist/LangurTrace.exe` in that commit (not run) | SHA-256 `bf9046a33e7c5e4b9c3c1c90c8d25c835a69bed4c54cc51b531941d9108f77bd` |
| Paper PDF, copy in [k0w4lzk1/LangurTrace-Implementation](https://github.com/k0w4lzk1/LangurTrace-Implementation) `933dd03` | SHA-256 `cfcbb1880910d532c8eeba8982e7576921fc0bb70bb508fb13f89a1aac04b4b8` |

Paper: S. Jeong, S. Lee, J. Park, FSI: Digital Investigation 54 (2025) 301987, [DOI 10.1016/j.fsidi.2025.301987](https://doi.org/10.1016/j.fsidi.2025.301987).
The paper is open access under CC BY-NC-ND 4.0: reuse its figures or tables only with credit, unmodified and non-commercially.
Tested by the authors: Ollama 0.6.5, Chatbox 1.11.8, LM Studio 0.3.14, Msty 1.8.5, Jan 0.5.16, GPT4All 3.10.0.

## Install, run and compare

Python 3.13. Clone the repo into `third_party/` (ignored by git). From this folder, install, run `run_langurtrace.py`
once per app (`ollama chatbox lmstudio msty jan gpt4all`), then compare. `--shift-hours 1` is UTC+9 (authors) minus UTC+8:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -I -m pip install -r requirements.txt
.venv\Scripts\python.exe -I -X utf8 scripts\run_langurtrace.py third_party\jeongramon_LangurTrace\src `
    --user USER --src third_party\jeongramon_LangurTrace\sample_dataset\collect --dst work\sample_out --app ollama
.venv\Scripts\python.exe -I -X utf8 scripts\diff_sample.py --shift-hours 1 `
    "third_party\jeongramon_LangurTrace\sample_dataset\parse\LLM application artifacts" work\sample_out
```

Result, as printed on 2026-11-03:

```text
tally: {'identical': 22, 'same after masking': 8, 'CONTENT DIFFERS': 9, 'cells identical': 3}
only authors: ['chatbox\\report\\conversation\\TS_.html']
only ours: ['chatbox\\report\\conversation\\TS_고추와 건강.html', 'gpt4all\\remote_config.csv']
```

- **Same after masking (8):** every date-time is exactly 1 hour apart; nothing else differs.
- **Code differences (2):** Jan `model_metadata.csv` has 127 lines against 5. The Ollama `server_log.csv` header says
  `File Path`, not `File Name` (`reporter/ollama/log_reporter.py:30`), and the column holds full paths. A separate
  check found all 113 rows equal on file base name and on every other column.
- **Explained (4):** the Ollama and Msty manifests (model blobs not in the repo, so the path is `-`; confirmed for
  Ollama, cause not confirmed for Msty), and the GPT4All and LM Studio model indexes (GGUFs not in the repo).
- **Cause not confirmed (3):** the Jan chats differ only by title and message timestamps, and a model shown as empty,
  not `nan`.
- **Unpaired:** the authors' untitled Chatbox chat is ours under its title; `remote_config.csv` is ours only and empty.
  Neither was compared by the script.

## What it can and cannot see

| Evidence | LangurTrace | TokenTrail |
|---|---|---|
| llama.cpp slot files, KV-cache tensors | No | Yes |
| Process memory | No (out of scope in the paper) | Planned |
| Ollama conversations | No; Ollama stores none, only API logs and model metadata | Via memory |
| LM Studio, Chatbox, Msty, Jan, GPT4All saved chats | Yes on the 2025 sample; current versions untested | No |
| Chats deleted in the LM Studio UI | No (paper: 0/50) | Possible while engine state survives |
| Uploads, model download history | Yes | No |
| API keys | Partly (Msty's `api_keys` failed to load; the value looks encrypted) | No |

## Defects that affect a comparison

Paths are under `src/` at commit `3ed4648`.
- `%APPDATA%` is expanded from the analyst's environment (`core/artifact.py:20`). Pass `--user <evidence user>`.
- Times use the analyst's timezone with no offset (`datetime.fromtimestamp`, e.g.
  `reporter/lmstudio/conversations_reporter.py:13`). Record the timezone and pass `--shift-hours`.
- Download lines need a `+hh:mm` offset (`reporter/ollama/log_reporter.py:16`), so `Z` logs lose download history
  (observed once, not recorded).
- Non-ASCII crashes under a legacy code page (observed once with Msty, not recorded). Always pass `-X utf8`.
- Evidence databases are opened read-write (`reporter/msty/conversations_reporter.py:137`,
  `reporter/jan/configuration_reporter.py:7`). Run on a copy.
- Model files are read whole (`parser/common_parser.py:18`). Exclude GGUFs from the collected copy.

## Open team decisions

- Report a per-scenario coverage matrix (including a disk-only case and one that suits LangurTrace) instead of one ranking.
- Licence: running and citing it is covered by the paper's open-source release. Ask the authors for a licence only
  if we want to publish their code or a modified copy.
- An authentic KAPE run is not recommended. If wanted, a member must fill in Kroll's form and accept the EULA personally.
- Check whether current LM Studio still writes the 0.3.14 format before building the test corpus.
