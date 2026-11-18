# Final evaluation captures (all engines)

One run of TokenTrail at a single commit over the whole Part A evidence set (the Drive upload).

- Tool commit: `e1b8fe932fe8ff05f806408673fe8a2fdaebdee4` (main, "fix(memkv): read the context size from the dump instead of guessing 4096")
- Run: 2026-11-18 18:33 to 20:13 SGT, Windows 11, `poc/.venv`, `OMP_NUM_THREADS=8`
- Model for recover: `model/Qwen3-8B-Q4_K_M.gguf` (sha256 `d98cdcbd…5785`)
- Inputs and their SHA-256: `inputs.sha256` (lines from the Drive upload's `SHA256SUMS.txt`, all 160 files checked OK before the run)
- Script: `final_eval.sh`; log: `run.log`; scorer: `python -m experiments.comparison.run <drive_upload> <work> tokentrail`
- No ingest or recover failed.

## Results (TokenTrail)

| Evidence | Engine | Ingest | Recover | E1 canaries | E2 canaries | E1 turns with role | E2 turns with role |
|---|---|---|---|---|---|---|---|
| slots/q8b_think_off_fa_on | llama.cpp slot | 1 s | 72 s | 20/20 | 20/20 | 26/26 | 26/26 |
| slots/q8b_think_on_fa_on | llama.cpp slot | 2 s | 61 s | 20/20 | 20/20 | 26/26 | 26/26 |
| disk_images/q8b_deleted | ext4 image, deleted slots | 7 s | 68 s | 20/20 | 20/20 | 29/39 | 29/39 |
| ollama_dumps/ollama_q8b_think_off | Ollama process dump | 46 s | 607 s | 20/20 | 20/20 | 26/26 | 26/26 |
| ollama_dumps/ollama_q8b_think_on | Ollama process dump | 54 s | 811 s | 20/20 | 20/20 | 26/26 | 26/26 |
| lmstudio_dumps/lmstudio_q8b_think_off | LM Studio process dump | 72 s | 913 s | 20/20 | 20/20 | 26/26 | 26/26 |
| lmstudio_dumps/lmstudio_q8b_think_on | LM Studio process dump | 82 s | 1100 s | 20/20 | 20/20 | 26/26 | 26/26 |
| ram_image_ollama_vm | Full RAM (WinPmem, 17 GB) | 171 s | 1930 s | 20/20 | 5/20 | 25/26 | 0/26 |

These match the TokenTrail rows already in `experiments/comparison/results/results.csv` (run at `f5ebc30`) exactly,
so the results hold at `e1b8fe9`. `results.csv` here is the full table after this run; the strings,
Volatility and LangurTrace rows and the "Volatility memmap, then E1/E2" rows were not rerun.

## Known limits

- Full RAM image, E2: 5/20. Layer-0 KV pages are scattered across physical memory; running E2 on the
  Volatility memmap of the runner gives 20/20 (issue #65). E1 on the raw image gives 20/20.
- Disk image: assistant turns 16/26, because 3 of 4 deleted slots were partly overwritten (ext4 reuses the blocks).
- No full RAM image with thinking on; thinking-on is covered by the process dumps.
- GPU offload: KV lives in VRAM, so a RAM image misses it (see `evidence/gpu_offload`).
