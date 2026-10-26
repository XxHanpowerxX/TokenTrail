"""Drive llama-server through the scripted conversations and slot-save each one.

For every configuration this starts a fresh llama-server, sends each conversation through
/v1/chat/completions (temperature 0, fixed seed), logs the exact client-side transcript as
ground truth, then saves slot 0 via POST /slots/0?action=save. Every artifact is hashed
into runs/<config>/manifest.json.

  python src/run_conversations.py --config fa_off_c4096 --fa off --ctx 4096
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

import requests

from tt_common import sha256_file

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # poc/ (scripts live in poc/src/)
SERVER = os.path.join(HERE, "third_party", "llama-bin", "llama-server.exe")
MODEL = os.path.join(HERE, "models", "qwen3-4b.gguf")
SEED = 42


def now():
    return datetime.now(timezone.utc).isoformat()


def wait_ready(base, proc, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with {proc.returncode}")
        try:
            if requests.get(f"{base}/health", timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    raise TimeoutError("llama-server did not become ready")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fa", choices=["on", "off"], default="off")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--ctk", default="f16")
    ap.add_argument("--ctv", default="f16")
    ap.add_argument("--port", type=int, default=8181)
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--reasoning-budget", type=int, default=16)  # 0 is ignored by b11793 with this template
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--conversations", default=os.path.join(HERE, "data", "conversations.json"))
    a = ap.parse_args()

    run = os.path.join(HERE, "runs", a.config)
    slots = os.path.join(run, "slots")
    gt_dir = os.path.join(run, "ground_truth")
    os.makedirs(slots, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    convs = json.load(open(a.conversations, encoding="utf-8"))

    cmd = [SERVER, "-m", MODEL, "-c", str(a.ctx), "-np", "1", "--jinja",
           "--slot-save-path", slots + os.sep, "-fa", a.fa, "-ctk", a.ctk, "-ctv", a.ctv,
           "--reasoning-budget", str(a.reasoning_budget), "--seed", str(SEED), "-t", str(a.threads),
           "--host", "127.0.0.1", "--port", str(a.port), "--no-webui"]
    log_path = os.path.join(run, "server.log")
    base = f"http://127.0.0.1:{a.port}"
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(base, proc)
            props = requests.get(f"{base}/props").json()
            saves = []
            for conv in convs:
                msgs = [{"role": "system", "content": conv["system"]}]
                exchanges = []
                for user in conv["turns"]:
                    msgs.append({"role": "user", "content": user})
                    body = {"messages": msgs, "temperature": 0, "seed": SEED, "max_tokens": a.max_tokens,
                            "chat_template_kwargs": {"enable_thinking": False}}
                    t0 = now()
                    resp = requests.post(f"{base}/v1/chat/completions", json=body, timeout=1800).json()
                    m = resp["choices"][0]["message"]
                    reply = m.get("content") or ""
                    exchanges.append({"t_request": t0, "t_response": now(), "user": user, "assistant": reply,
                                      "reasoning_content": m.get("reasoning_content"),
                                      "finish_reason": resp["choices"][0]["finish_reason"],
                                      "usage": resp.get("usage"), "timings": resp.get("timings")})
                    msgs.append({"role": "assistant", "content": reply})
                    print(f"[{a.config}] {conv['id']} turn {len(exchanges)}: {resp.get('usage')}", flush=True)
                # rendered form of the final conversation (what the server's template produces)
                rendered = requests.post(f"{base}/apply-template", json={"messages": msgs}).json().get("prompt")
                fname = f"{conv['id']}.bin"
                t_save = now()
                sr = requests.post(f"{base}/slots/0?action=save", json={"filename": fname}).json()
                saves.append({"conversation": conv["id"], "file": fname, "t_save": t_save, "response": sr})
                gt = {"id": conv["id"], "system": conv["system"], "canaries": conv["canaries"],
                      "exchanges": exchanges, "messages": msgs, "rendered_template": rendered,
                      "slot_file": fname}
                with open(os.path.join(gt_dir, f"{conv['id']}.json"), "w", encoding="utf-8") as f:
                    json.dump(gt, f, ensure_ascii=False, indent=1)
        finally:
            proc.terminate()
            proc.wait(30)

    files = {}
    for root, _, names in os.walk(run):
        for n in sorted(names):
            p = os.path.join(root, n)
            if n == "manifest.json":
                continue
            files[os.path.relpath(p, run).replace(os.sep, "/")] = {"sha256": sha256_file(p), "size": os.path.getsize(p)}
    manifest = {
        "config": vars(a), "server_cmd": cmd, "created_utc": now(),
        "host": {"platform": platform.platform(), "python": sys.version.split()[0]},
        "server_build": props.get("build_info"), "server_props": {k: props.get(k) for k in ("model_path", "n_ctx", "total_slots")},
        "model": {"path": os.path.relpath(MODEL, HERE), "sha256": sha256_file(MODEL)},
        "server_exe_sha256": sha256_file(SERVER),
        "slot_saves": saves, "artifacts": files,
    }
    with open(os.path.join(run, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print("manifest written:", os.path.join(run, "manifest.json"))


if __name__ == "__main__":
    main()
