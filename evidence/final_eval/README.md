# Final evaluation captures (all engines)

One run of TokenTrail at a single commit over the whole Part A evidence set (the Drive upload):
ingest, recover and report for every case, then the comparison scorer.

- Tool commit: `dc848c6a3cb3679621d2e8cb448f33f518c086dc` (main, "Report: model check for memory images"); test suite 99 passed, 4 skipped
- Commit IDs: the history was rewritten on 2026-11-26 (author names and message trailers only;
  every commit's files are unchanged), so the IDs changed. `run_log.txt` is kept as recorded: its
  `cef3116…` is now `dc848c6…`; `e1b8fe9` is `4b7c22d`, `f5ebc30` is `ae9d515`, `e4a7121` is `684d323`.
- Run: 2026-11-24 20:35 to 22:19 SGT, Windows 11, Python 3.14, `poc/.venv` with `requirements.txt` (pytsk3 4.15.0), `OMP_NUM_THREADS=8`
- Model for recover: `model/Qwen3-8B-Q4_K_M.gguf` (sha256 `d98cdcbd…5785`)
- Inputs and their SHA-256: `inputs.sha256` (lines from the Drive upload's `SHA256SUMS.txt`; all 160 files checked OK)
- Script: `final_eval.sh` (`EV=<drive_upload> bash evidence/final_eval/final_eval.sh`); log: `run_log.txt`
- Scorer: `python -m experiments.comparison.run <drive_upload> <work> tokentrail`
- No ingest, recover or report failed. Every case's HTML report was written.

## Results (TokenTrail)

| Evidence | Engine | Ingest | Recover | E1 canaries | E2 canaries | E1 turns with role | E2 turns with role |
|---|---|---|---|---|---|---|---|
| slots/q8b_think_off_fa_on | llama.cpp slot | 1 s | 74 s | 20/20 | 20/20 | 26/26 | 26/26 |
| slots/q8b_think_on_fa_on | llama.cpp slot | 2 s | 60 s | 20/20 | 20/20 | 26/26 | 26/26 |
| disk_images/q8b_deleted | ext4 image, deleted slots | 7 s | 73 s | 20/20 | 20/20 | 29/39 | 29/39 |
| ollama_dumps/ollama_q8b_think_off | Ollama process dump | 48 s | 678 s | 20/20 | 20/20 | 26/26 | 26/26 |
| ollama_dumps/ollama_q8b_think_on | Ollama process dump | 54 s | 826 s | 20/20 | 20/20 | 26/26 | 26/26 |
| lmstudio_dumps/lmstudio_q8b_think_off | LM Studio process dump | 71 s | 944 s | 20/20 | 20/20 | 26/26 | 26/26 |
| lmstudio_dumps/lmstudio_q8b_think_on | LM Studio process dump | 80 s | 1127 s | 20/20 | 20/20 | 26/26 | 26/26 |
| ram_image_ollama_vm | Full RAM (WinPmem, 17 GB) | 177 s | 1985 s | 20/20 | 5/20 | 25/26 | 0/26 |

Report: 0 to 1 s per case.

The scores are identical to the earlier run at `4b7c22d` (2026-11-18) and to the TokenTrail rows in
`experiments/comparison/results/results.csv` (run at `ae9d515`). `results.csv` here is the full table after this
run; the strings, Volatility and LangurTrace rows and the "Volatility memmap, then E1/E2" rows were not rerun.

New in `dc848c6`, checked in the reports:
- Disk image: carved slots show their ext4 file name and created/modified/changed times (pytsk3), deleted files included.
- Process dumps: the timeline shows the process start and memory capture times from the minidump header; the report has the model check section for memory images.

## Known limits

- Full RAM image, E2: 5/20. Layer-0 KV pages are scattered across physical memory; running E2 on the
  Volatility memmap of the runner gives 20/20 (issue #65). E1 on the raw image gives 20/20.
- Disk image: assistant turns 16/26, because 3 of 4 deleted slots were partly overwritten (ext4 reuses the blocks).
  One of them (carve 00003) has a damaged KV header, so its model check reports "model not checked".
- No full RAM image with thinking on; thinking-on is covered by the process dumps.
- GPU offload: KV lives in VRAM, so a RAM image misses it (see `evidence/gpu_offload`).

## Test run (fresh install)

On 2026-11-24, a fresh clone of `dc848c6`, a new venv and `pip install -r requirements.txt`, then the README's
"Verify it yourself" steps on the public sample: hashes match the README table, `verify_sample.py` 17/17,
`python -m recovery` on `s1_canary.bin` reproduces `expected/s1_canary.e2.txt` (contains `ZEPHYR-7429`), and on
`s1_canary_tampered.bin` E2 still reads `ZEPHYR-7429` and warns at positions 34-37 while E1 reads `ZEPHYR-1234`.
`tokentrail ingest` (each slot), `recover` and `report --keywords-file` give the same results from source and from the
released `tokentrail.exe` (SHA-256 `37f326bb…d32e`, built from `684d323`, which predates the 4 newest commits).
