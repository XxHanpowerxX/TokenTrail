"""Does GPU offload change the slot file, and what does a process memory dump miss?

Runs one scripted chat on llama-server, takes a dump of that server process, then saves the
slot. The dump comes first so the save cannot copy the KV cache into RAM. KV rows sampled
from the slot file are then searched for in the dump, and so is the token array.

Windows only. Dumps only this script's own llama-server process, never the whole machine.

  python gpu_offload_test.py --server <llama-server.exe> --model m.gguf --ngl 99 --label gpu
"""

import argparse
import json
import mmap
import os
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from tokentrail import extract as tt  # noqa: E402
from capture_app import CONVERSATIONS, SEED, dump_process, sha256_file  # noqa: E402

PORT = 8282
BASE = f"http://127.0.0.1:{PORT}"
ROW_SAMPLE = 200          # KV rows checked per slot file


def wait_ready(proc) -> None:
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with {proc.returncode}")
        try:
            if requests.get(f"{BASE}/health", timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    raise TimeoutError("llama-server did not become ready")


def kv_rows(buf, kv_off: int, cell_count: int) -> list[tuple[int, int]]:
    """(offset, length) of every layer's K and V block in a non-transposed slot."""
    o = kv_off + 8 + cell_count * 12          # n_stream, cell_count, {pos, n_seq, seq_id}
    v_trans, n_layer = struct.unpack_from("<II", buf, o)
    if v_trans:
        raise ValueError("transposed V not handled by this test")
    o += 16
    blocks = []
    for _ in range(2 * n_layer):
        _typ, row = struct.unpack_from("<iQ", buf, o)
        blocks.append((o + 12, row))
        o += 12 + row * cell_count
    return blocks


def analyse(slot: Path, dump: Path) -> dict:
    ex = tt.parse_slot_file(slot)
    with open(slot, "rb") as f, open(dump, "rb") as d:
        s = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        m = mmap.mmap(d.fileno(), 0, access=mmap.ACCESS_READ)
        cells = ex.kv_info["cell_count"]
        blocks = kv_rows(s, ex.kv_blob_offset, cells)
        step = max(1, len(blocks) * cells // ROW_SAMPLE)
        found = checked = 0
        for n in range(0, len(blocks) * cells, step):
            start, row = blocks[n // cells]
            checked += 1
            found += m.find(s[start + (n % cells) * row:start + (n % cells + 1) * row]) != -1
        tokens = struct.pack(f"<{ex.n_tokens}i", *ex.tokens)
        token_hit = m.find(tokens) != -1
        s.close()
        m.close()
    return {"n_tokens": ex.n_tokens, "version": ex.version, "tokens_offset": ex.tokens_offset,
            "kv_blob_offset": ex.kv_blob_offset, "slot_end_equals_size": ex.slot_end == ex.size,
            "kv_info": ex.kv_info, "notes": ex.notes, "slot_size": ex.size,
            "kv_rows_checked": checked, "kv_rows_found_in_dump": found,
            "whole_token_array_in_dump": token_hit}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ngl", type=int, required=True, help="GPU layers: 0 for CPU, 99 for all")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default="work/gpu_offload")
    ap.add_argument("--keep-dump", action="store_true")
    a = ap.parse_args()

    run = Path(a.out) / a.label
    slots = run / "slots"
    slots.mkdir(parents=True, exist_ok=False)
    conv = next(c for c in json.loads(CONVERSATIONS.read_text(encoding="utf-8"))
                if c["id"] == "c2_medical")
    cmd = [a.server, "-m", os.path.abspath(a.model), "-c", "4096", "-np", "1", "--jinja",
           "--slot-save-path", str(slots.resolve()) + os.sep, "-fa", "on", "-ctk", "f16",
           "-ctv", "f16", "--seed", str(SEED), "-ngl", str(a.ngl), "--host", "127.0.0.1",
           "--port", str(PORT), "--no-webui"]
    log = open(run / "server.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_ready(proc)
        build = requests.get(f"{BASE}/props", timeout=10).json().get("build_info")
        msgs = [{"role": "system", "content": conv["system"] + " /no_think"}]
        for user in conv["turns"]:
            msgs.append({"role": "user", "content": user})
            r = requests.post(f"{BASE}/v1/chat/completions", timeout=900, json={
                "messages": msgs, "temperature": 0, "seed": SEED, "max_tokens": 300,
                "chat_template_kwargs": {"enable_thinking": False}}).json()
            msgs.append({"role": "assistant",
                         "content": r["choices"][0]["message"].get("content") or ""})
        dump = run / "llama-server.dmp"
        dump_process(proc.pid, dump)
        requests.post(f"{BASE}/slots/0?action=save", json={"filename": "slot.bin"}, timeout=300)
    finally:
        proc.terminate()
        proc.wait(30)
        log.close()

    slot = slots / "slot.bin"
    result = {"label": a.label, "ngl": a.ngl, "server_build": build, "cmd": cmd,
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "model_sha256": sha256_file(a.model), "slot_sha256": sha256_file(slot),
              "dump_size": dump.stat().st_size, "dump_sha256": sha256_file(dump),
              **analyse(slot, dump)}
    (run / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    if not a.keep_dump:
        dump.unlink()
    print(json.dumps({k: result[k] for k in (
        "label", "ngl", "server_build", "n_tokens", "version", "tokens_offset", "kv_blob_offset",
        "slot_end_equals_size", "slot_size", "kv_rows_checked", "kv_rows_found_in_dump",
        "whole_token_array_in_dump", "dump_size")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
