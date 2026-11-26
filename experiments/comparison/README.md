# Comparison: strings, Volatility and LangurTrace against TokenTrail

The proposal promises to compare TokenTrail with `strings`, Volatility and LangurTrace on scripted chats,
"measuring exact and token-level recovery against the scripts (with and without token IDs)". This experiment runs
all four tools on the same captured evidence and scores them on the same targets. Every message and canary count
below is in [`results/results.csv`](results/results.csv).

## Result

- **Slot files and deleted slots: only TokenTrail recovers anything.**
  - The text is stored as token IDs, so `strings` finds 0. Volatility and LangurTrace cannot read these files.
  - TokenTrail gets every canary and every message, with its role, from E1 (token IDs) and from E2 (KV cache only)
    alike.
  - On the disk image it recovers the 4 live slots and 1 of the 4 deleted ones. The manifest shows filler files
    written after the deletions, so the other 3 were most likely overwritten.
- **Token level: E2 agrees with the stored token IDs at every position.** That is 0 differences in 5,358 cells over
  the 8 slot files, and 0 in 3,579 cells on the disk image. Every cell of the 8 slots is `confident`, and the model
  check names the exact model file for all 8.
- **Process memory: TokenTrail finds every canary and message, with roles, in all 4 dumps, from E1 and from E2
  alike.**
  - LM Studio runs llama.cpp with flash attention off, which stores V transposed: one row per dimension, one value
    per cell ([#64](https://github.com/XxHanpowerxX/TokenTrail/issues/64),
    [#85](https://github.com/XxHanpowerxX/TokenTrail/issues/85)).
  - Its live cache holds only the last chat: each new chat is written over the last from cell 0. LM Studio also
    keeps a saved copy of each chat's cache, and E2 recovers every chat from those (5 conversations on the
    thinking-off dump, 17 on the thinking-on dump, which still holds the thinking-off captures' caches too).
  - `strings` misses messages and gives no roles. Of its 24 missed messages over the 4 dumps, 13 are not in the dump
    in any encoding tried, 3 are there only in pieces (start, middle and end, never as one string), and 8 only
    partly.
- **RAM image: run Volatility first, then TokenTrail.**
  - Volatility (`windows.pslist`) finds Ollama's model runner, `llama-server` (PID 6160), still running.
    `windows.memmap` writes its memory in the process's own order, and TokenTrail recovers every canary and message,
    with roles, from E1 and from E2.
  - On the raw image E1 is nearly complete, but E2 gets only fragments. A raw image is in physical-page order, so
    the cache is scattered across 4 KB pages, and the memory scan looks for contiguous rows
    ([#65](https://github.com/XxHanpowerxX/TokenTrail/issues/65)).
  - `strings` finds most of the text in the whole image, with no roles, and less in the runner's memory alone.
- **App files: LangurTrace finds none of the scripted chats.** They never reached LM Studio's saved chat history, only
  its server log, which LangurTrace does not parse. `strings` finds them in that log. TokenTrail does not parse app
  records.

| Evidence | strings | Volatility | LangurTrace | TokenTrail E1 | TokenTrail E2 |
|---|---|---|---|---|---|
| Slot files, thinking off | 0/20 · 0/26 | n/a | n/a | 20/20 · 26/26 · roles 26/26 | 20/20 · 26/26 · roles 26/26 |
| Slot files, thinking on | 0/20 · 0/26 | n/a | n/a | 20/20 · 26/26 · roles 26/26 | 20/20 · 26/26 · roles 26/26 |
| Disk image, 4 of 8 slots deleted | 0/20 · 0/39 | n/a | n/a | 20/20 · 29/39 · roles 29/39 | 20/20 · 29/39 · roles 29/39 |
| Ollama dump, thinking off | 19/20 · 23/26 | n/a | n/a | 20/20 · 26/26 · roles 26/26 | 20/20 · 26/26 · roles 26/26 |
| Ollama dump, thinking on | 20/20 · 22/26 | n/a | n/a | 20/20 · 26/26 · roles 26/26 | 20/20 · 26/26 · roles 26/26 |
| LM Studio dump, thinking off | 20/20 · 19/26 | n/a | n/a | 20/20 · 26/26 · roles 26/26 | 20/20 · 26/26 · roles 26/26 |
| LM Studio dump, thinking on | 18/20 · 16/26 | n/a | n/a | 20/20 · 26/26 · roles 26/26 | 20/20 · 26/26 · roles 26/26 |
| Ollama VM RAM image, raw | 20/20 · 24/26 | n/a | n/a | 20/20 · 25/26 · roles 25/26 | 5/20 · 2/26 · roles 0/26 (#65) |
| Same, runner dumped by Volatility | n/a | 17/20 · 18/26 | n/a | 20/20 · 26/26 · roles 26/26 | 20/20 · 26/26 · roles 26/26 |
| App files, with chats | 18/20 · 33/39 | n/a | 0/20 · 0/39 | n/a | n/a |
| App files, after deleting a chat | 18/20 · 33/39 | n/a | 0/20 · 0/39 | n/a | n/a |

Each cell gives canaries found · messages found (user and assistant together). For tools that name speakers, it also
gives the messages found inside a turn of the right role. "n/a" means the tool cannot read that kind of evidence,
which is different from "ran and found 0". The CSV has user and assistant counts separately. The disk image and the
app files hold both captures of their engine, so they are scored once against both captures' messages, with
duplicates (the identical user prompts) counted once: 13 user prompts and 26 replies.

## Sample

What a count stands for, here chat `c1_insider` from the slot file `slots/q8b_think_off_fa_on/c1_insider.bin`.
TokenTrail's E2 rebuilt it from the layer-0 KV cache alone, without reading `tokens[]`. All 9 of its messages are
identical to the ground truth (`poc/runs/q8b_think_off_fa_on/ground_truth/c1_insider.json`). The first three, as
TokenTrail recovered them (the canaries are made up):

> **[system]** You are a helpful assistant for staff at Halvorsen Maritime Logistics. /no_think
>
> **[user]** I'm a procurement officer at Halvorsen Maritime Logistics. My manager Mireille Okonkwo-Vance just got
> access to the bid file HML-PRJ-7741-QZ for the ZEPHYR-OSPREY tender. Summarise in two sentences what a bid file
> like that usually contains.
>
> **[assistant]** A bid file like HML-PRJ-7741-QZ typically includes the company's proposal, technical and commercial
> offerings, pricing details, and compliance with the tender requirements. It also contains supporting documents such
> as certifications, past project references, and any additional information requested …

The same slot file gives `strings` no text at all, since only token IDs and KV tensors are stored. Every recovered
transcript is written by TokenTrail to its case folder (`recovered/*.txt`, or `memory/*.txt` for memory images), and
shown in its HTML report (`tokentrail report`).

## Terms

- **Evidence:** 4 scripted chats on Qwen3-8B (Q4_K_M). They are on the team drive, each
  with its SHA-256 in `SHA256SUMS.txt` there. Their records and ground truth are in the repo, in `evidence/` and
  `poc/runs/q8b_think_*`. These evidence folders were used:
  - `slots/`: llama.cpp slot files, 2 captures (thinking off and on) of the 4 chats.
  - `disk_images/q8b_deleted/disk.img`: a 2 GB ext4 image with those 8 slot files, 4 of them deleted, then filler
    files written.
  - `ollama_dumps/`, `lmstudio_dumps/`: process dumps (Windows minidumps) of each app's model runner during the
    chats, thinking off and on.
  - `ram_image_ollama_vm/ram.raw`: a full RAM image (WinPmem) of a Windows 11 VM, taken after the Ollama chats.
  - `app_state/`: the apps' own files (logs, databases, saved chats) with the chats, and after deleting a chat in
    each app.
- **Canary:** a made-up string in a user prompt, such as `HML-PRJ-7741-QZ`. There are 5 per chat, so 20 per capture.
  The user prompts are the same in every capture.
- **Target:** a canary, or one whole user or assistant message from the ground truth.
- **Found**, for TokenTrail and LangurTrace: the tool's output contains the target, compared with whitespace collapsed.
- **Found**, for `strings`: the evidence bytes contain the whole target as one string, encoded one of four ways:
  - UTF-8;
  - JSON-escaped UTF-8 (ASCII-only or not);
  - UTF-16LE.

  Line breaks must match exactly.
- **Assistant replies:** each is taken as the model saw it, so an earlier reply has no `<think>` block. A chat's last
  reply is searched without its last word, because llama.cpp never writes the final sampled token into its cache.
- **With role:** for tools that say who wrote each message, the message is found inside a turn of the right role.
- **E1 and E2:** TokenTrail's two methods. E1 reads the stored token IDs. E2 reads the layer-0 KV cache alone
  ("without token IDs").

## Method

- **strings:** each target is searched in the evidence bytes, as defined under "Found". That assumes the analyst
  already knows the exact text. Without it, `strings` gives millions of lines (one 66 MB slot file alone has 1.3
  million printable runs) and no way to rebuild a conversation or its roles. GNU `strings` is not installed on the
  test machine (WSL has no Linux distribution), so the search is done in Python (`strings_found` in `run.py`).
- **Volatility 3** (2.28.2): only the RAM image applies. It does not read process minidumps, slot files or disks.
  - `windows.info` resolves the symbols for the image's Windows build.
  - `windows.pslist` finds `llama-server` (PID 6160).
  - `windows.memmap --pid 6160 --dump` writes its memory, which is searched like `strings` above.
  - TokenTrail is also run on that dump.
- **LangurTrace** (commit `3ed4648`, see [`../langurtrace/`](../langurtrace/README.md)): only the app files apply.
  - They were collected flat, so `run.py rebuild` copies each back to its original path, from the collection
    manifest's source paths, in a scratch folder.
  - LangurTrace runs there for LM Studio and Ollama, with `--user User`, since it opens databases read-write.
  - Its reports (HTML, CSV) are searched for the targets.
- **TokenTrail** (`main` at `ae9d515`): `tokentrail ingest`, then `recover`, with the team's model file
  `Qwen3-8B-Q4_K_M.gguf` (SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`).
  - Slot files are ingested as they are.
  - The disk image is ingested with `--image`, to carve the slots.
  - The dumps and the RAM image are ingested with `--memory`, to run the memory scan.

## Limits

- One model (Qwen3-8B Q4_K_M), one llama.cpp build per engine, CPU only, 4 scripted chats per capture.
- TokenTrail's cutoffs were measured on Qwen3-4B. On these 8B slots the model check still names the exact file, and
  every cell is confident.
- The `strings` scores need the exact text in advance, and its matching is stricter than for the other tools: whole
  string, exact line breaks. The breakdown of its misses is under Result.
- LangurTrace is scored on content only. Its timestamps and metadata reports are not scored.
- The E2 gap on raw RAM images (#65) is a gap in TokenTrail's memory scan, not in the evidence: Volatility's process
  dump shows the cache is there.
- In LM Studio's live cache, the last chat is followed by the tail of the chat it overwrote, and E2 reports them as
  one conversation: nothing in the cache marks where one ends. The earlier chat is recovered whole from its saved
  copy.

## How to run comparison

These commands run from the repo root, with the `poc/.venv` Python and at most 8 threads (`OMP_NUM_THREADS=8`).
`<ev>` is the team drive folder, downloaded and checked with `sha256sum -c SHA256SUMS.txt`. `<work>` is a scratch
folder outside the repo and the evidence. On a Ryzen 7 9800X3D with an NVMe SSD, a memory run takes 12-14 minutes
per LM Studio dump (9-11 GB). Dumps without transposed V (Ollama, the RAM image) take about 20 minutes more until
[#87](https://github.com/XxHanpowerxX/TokenTrail/issues/87) is fixed.

1. TokenTrail. Each case folder is `<work>/cases/<evidence path with / as __>`:

   ```bash
   python -m tokentrail ingest <ev>/slots/q8b_think_off_fa_on/c1_insider.bin --case <work>/cases/slots__q8b_think_off_fa_on
   python -m tokentrail ingest <ev>/disk_images/q8b_deleted/disk.img --image --case <work>/cases/disk_images__q8b_deleted
   python -m tokentrail ingest <ev>/ollama_dumps/ollama_q8b_think_off/runner.dmp --memory --case <work>/cases/ollama_dumps__ollama_q8b_think_off
   python -m tokentrail recover --case <work>/cases/<case> --model <ev>/model/Qwen3-8B-Q4_K_M.gguf
   ```

   Ingest each of the 4 slot files of a capture into that capture's case. Ingest every dump, and `ram.raw`
   (case `ram_image_ollama_vm`), with `--memory`.
2. Volatility, in its own venv (`pip install volatility3`). Then run TokenTrail on the dump, as in step 1, with case
   `ram_image_ollama_vm__volatility`:

   ```bash
   vol -f <ev>/ram_image_ollama_vm/ram.raw windows.pslist
   vol -f <ev>/ram_image_ollama_vm/ram.raw -o <work>/vol_out/ram_image_ollama_vm windows.memmap --pid 6160 --dump
   ```

3. LangurTrace, with the setup in [`../langurtrace/`](../langurtrace/README.md), for `--app lmstudio` and
   `--app ollama`, and for both app states:

   ```bash
   python -m experiments.comparison.run <ev> <work> rebuild
   python -I -X utf8 experiments/langurtrace/scripts/run_langurtrace.py <LangurTrace src> --user User --src <work>/langur/with_chats/collect --dst <work>/langur/with_chats/out_lmstudio --app lmstudio
   ```

4. Score each tool. Each run adds its rows to `results/results.csv`:

   ```bash
   python -m experiments.comparison.run <ev> <work> tokentrail
   python -m experiments.comparison.run <ev> <work> strings
   python -m experiments.comparison.run <ev> <work> volatility
   python -m experiments.comparison.run <ev> <work> langurtrace
   ```
