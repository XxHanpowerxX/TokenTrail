"""Run the scripted chats through Ollama or LM Studio and dump the model runner process.

Windows only (the dump uses MiniDumpWriteDump). Ground truth follows the layout of
poc/runs/<config>/ground_truth/. The model stays loaded while the dump is taken, so the
last chat is still open in the runner. No administrator rights are needed for a process
owned by the same user. The model runs on the CPU so the KV cache stays in process memory.

  python capture_app.py --engine ollama --model hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M \
      --config ollama_q8b_think_off --out ../work/app_captures
"""

import argparse
import ctypes
import hashlib
import json
import platform
import re
import subprocess
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parent.parent
CONVERSATIONS = REPO / "poc" / "data" / "conversations.json"
SEED = 42
MINIDUMP_WITH_FULL_MEMORY = 0x2
PROCESS_ALL_ACCESS = 0x1F0FFF


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ask_ollama(model: str, msgs: list, max_tokens: int, ctx: int) -> dict:
    body = {"model": model, "messages": msgs, "stream": False, "keep_alive": "60m",
            "options": {"temperature": 0, "seed": SEED, "num_predict": max_tokens,
                        "num_ctx": ctx, "num_gpu": 0}}
    r = requests.post("http://127.0.0.1:11434/api/chat", json=body, timeout=1800)
    r.raise_for_status()
    d = r.json()
    return {"content": d["message"].get("content") or "",
            "reasoning": d["message"].get("thinking"), "finish_reason": d.get("done_reason"),
            "usage": {"prompt_tokens": d.get("prompt_eval_count"),
                      "completion_tokens": d.get("eval_count")}}


def ask_lmstudio(model: str, msgs: list, max_tokens: int, ctx: int) -> dict:
    body = {"model": model, "messages": msgs, "temperature": 0, "seed": SEED,
            "max_tokens": max_tokens}
    r = requests.post("http://127.0.0.1:1234/v1/chat/completions", json=body, timeout=1800)
    r.raise_for_status()
    d = r.json()
    choice = d["choices"][0]
    return {"content": choice["message"].get("content") or "",
            "reasoning": choice["message"].get("reasoning_content"),
            "finish_reason": choice.get("finish_reason"), "usage": d.get("usage")}


def find_runner(engine: str) -> dict:
    """The largest process belonging to the engine: the one holding the loaded model."""
    match = {"ollama": "ollama", "lmstudio": "lm studio|lmstudio|llmworker|lms"}[engine]
    script = ("Get-CimInstance Win32_Process | Where-Object { $_.Name + ' ' + $_.CommandLine "
              f"-match '{match}' }} | Select-Object ProcessId,Name,CommandLine,WorkingSetSize "
              "| ConvertTo-Json -Compress")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                         capture_output=True, text=True, check=True).stdout
    procs = json.loads(out)
    procs = procs if isinstance(procs, list) else [procs]
    runner = max(procs, key=lambda p: int(p["WorkingSetSize"]))
    # LM Studio passes its server key on the command line; keep it out of the manifest
    runner["CommandLine"] = re.sub(r"(--api-key)(\s+|=)\S+", r"\1\2<redacted>",
                                   runner["CommandLine"] or "")
    return runner


def dump_process(pid: int, dest: Path) -> None:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    dbghelp = ctypes.WinDLL("dbghelp", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    process = kernel32.OpenProcess(PROCESS_ALL_ACCESS, False, pid)
    if not process:
        raise ctypes.WinError(ctypes.get_last_error())
    with open(dest, "wb") as f:
        import msvcrt
        handle = msvcrt.get_osfhandle(f.fileno())
        dbghelp.MiniDumpWriteDump.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.HANDLE,
                                              wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p,
                                              ctypes.c_void_p]
        ok = dbghelp.MiniDumpWriteDump(process, pid, handle, MINIDUMP_WITH_FULL_MEMORY,
                                       None, None, None)
    kernel32.CloseHandle(process)
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", choices=["ollama", "lmstudio"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", required=True, help="run folder name, never reused")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thinking", choices=["on", "off"], default="off")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--no-dump", action="store_true")
    a = ap.parse_args()

    run = Path(a.out) / a.config
    gt_dir = run / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=False)
    ask = {"ollama": ask_ollama, "lmstudio": ask_lmstudio}[a.engine]
    max_tokens = 2048 if a.thinking == "on" else 300
    convs = json.loads(CONVERSATIONS.read_text(encoding="utf-8"))

    for conv in convs:
        system = conv["system"] + (" /think" if a.thinking == "on" else " /no_think")
        msgs = [{"role": "system", "content": system}]
        exchanges = []
        for user in conv["turns"]:
            msgs.append({"role": "user", "content": user})
            t0 = now()
            reply = ask(a.model, msgs, max_tokens, a.ctx)
            exchanges.append({"t_request": t0, "t_response": now(), "user": user,
                              "assistant": reply["content"],
                              "reasoning_content": reply["reasoning"],
                              "finish_reason": reply["finish_reason"], "usage": reply["usage"]})
            msgs.append({"role": "assistant", "content": reply["content"]})
            print(f"[{a.config}] {conv['id']} turn {len(exchanges)}: {reply['usage']}", flush=True)
        gt = {"id": conv["id"], "system": system, "canaries": conv["canaries"],
              "exchanges": exchanges, "messages": msgs}
        (gt_dir / f"{conv['id']}.json").write_text(json.dumps(gt, ensure_ascii=False, indent=1),
                                                   encoding="utf-8")

    runner, dump = None, None
    if not a.no_dump:
        runner = find_runner(a.engine)
        path = run / "runner.dmp"
        t_dump = now()
        dump_process(int(runner["ProcessId"]), path)
        dump = {"file": path.name, "t_dump": t_dump, "size": path.stat().st_size,
                "sha256": sha256_file(path), "open_chat": convs[-1]["id"]}
        print("dumped", runner["Name"], runner["ProcessId"], dump["size"], dump["sha256"])

    manifest = {
        "engine": a.engine, "model": a.model, "config": a.config, "thinking": a.thinking,
        "ctx": a.ctx, "max_tokens": max_tokens, "created_utc": now(),
        "host": {"platform": platform.platform()}, "runner": runner, "dump": dump,
        "ground_truth": {p.name: sha256_file(p) for p in sorted(gt_dir.glob("*.json"))},
    }
    (run / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
