"""Build the public sample evidence set: short chats, slot files, a tampered copy, answers.

Everything goes in --out, ready to upload as one folder. Needs poc/models/qwen3-4b.gguf,
poc/third_party/llama-bin and the repo requirements. The chats are invented test data.

  python acquisition/build_public_sample.py --out work/public_sample
"""

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODEL = REPO / "poc" / "models" / "qwen3-4b.gguf"
MODEL_SHA = "3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f"
MODEL_URL = f"https://registry.ollama.ai/v2/library/qwen3/blobs/sha256:{MODEL_SHA}"
CONFIG = "public_sample"
CANARY = "ZEPHYR-7429"
FORGED = "ZEPHYR-1234"
DIGIT_BASE = 15                     # Qwen token id of "0"; "1" is 16 and so on

CONVERSATIONS = [
    {"id": "s1_canary", "system": "You are a concise assistant.",
     "canaries": [CANARY, "Alex Testcase"],
     "turns": [f"My name is Alex Testcase and my locker code is {CANARY}. "
               "In one sentence, how should I store a code like that?"]},
    {"id": "s2_plain", "system": "You are a concise assistant.", "canaries": [],
     "turns": ["In one sentence, what does a file hash prove?"]},
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tamper(src: Path, dest: Path) -> dict:
    """Rewrite the canary's digits in tokens[] only; the KV cache is left as it was."""
    data = bytearray(src.read_bytes())
    if struct.unpack_from("<i", data, 12)[0] != -1:
        raise ValueError("expected the extended (server_tokens) layout")
    n = struct.unpack_from("<I", data, 20)[0]
    ids = list(struct.unpack_from(f"<{n}i", data, 24))
    want = [DIGIT_BASE + int(c) for c in CANARY.split("-")[1]]
    forged = [DIGIT_BASE + int(c) for c in FORGED.split("-")[1]]
    at = next(i for i in range(n - len(want)) if ids[i:i + len(want)] == want)
    struct.pack_into(f"<{len(forged)}i", data, 24 + at * 4, *forged)
    dest.write_bytes(data)
    return {"token_index": at, "original_ids": want, "forged_ids": forged,
            "original_text": CANARY, "forged_text": FORGED}


def run_tool(args: list[str], out: Path) -> None:
    r = subprocess.run([sys.executable, *args], cwd=REPO, capture_output=True, encoding="utf-8",
                       env={**__import__("os").environ, "PYTHONPATH": str(REPO / "poc" / "src"),
                            "PYTHONIOENCODING": "utf-8"})
    if r.returncode:
        raise RuntimeError(f"{args}: {r.stderr[-800:]}")
    out.write_text(r.stdout, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    (out / "slots").mkdir(parents=True, exist_ok=False)
    (out / "expected").mkdir()
    (out / "ground_truth").mkdir()
    conv_path = out / "conversations.json"
    conv_path.write_text(json.dumps(CONVERSATIONS, indent=1), encoding="utf-8")

    subprocess.run([sys.executable, "poc/src/run_conversations.py", "--config", CONFIG,
                    "--model", str(MODEL), "--fa", "on", "--ctx", "2048", "--ctk", "q8_0",
                    "--ctv", "q8_0", "--thinking", "off", "--max-tokens", "64",
                    "--conversations", str(conv_path)], cwd=REPO, check=True)
    run = REPO / "poc" / "runs" / CONFIG
    for c in CONVERSATIONS:
        shutil.copy2(run / "slots" / f"{c['id']}.bin", out / "slots")
        shutil.copy2(run / "ground_truth" / f"{c['id']}.json", out / "ground_truth")
    shutil.copy2(run / "manifest.json", out / "capture_manifest.json")
    shutil.rmtree(run)

    tampered = out / "slots" / "s1_canary_tampered.bin"
    change = tamper(out / "slots" / "s1_canary.bin", tampered)
    (out / "tamper.json").write_text(json.dumps(change, indent=1), encoding="utf-8")

    rel_model = str(MODEL.relative_to(REPO))
    for slot in sorted((out / "slots").glob("*.bin")):
        run_tool(["poc/src/e1_transcript.py", rel_model, str(slot)],
                 out / "expected" / f"{slot.stem}.e1.txt")
        report = out / "expected" / f"{slot.stem}.e2.json"
        run_tool(["-m", "recovery", rel_model, str(slot), "--json", str(report)],
                 out / "expected" / f"{slot.stem}.e2.txt")

    files = {p.relative_to(out).as_posix(): {"sha256": sha256(p), "size": p.stat().st_size}
             for p in sorted(out.rglob("*")) if p.is_file()}
    manifest = {"model": {"name": "Qwen3-4B (qwen3:4b)", "url": MODEL_URL, "sha256": MODEL_SHA},
                "engine": "llama.cpp b11793 (824eaecf4), win-cpu-x64 release", "files": files}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("sample written:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
