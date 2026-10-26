"""E1: recover a role-attributed transcript from the token IDs stored in a slot-save file.

Offline: parses the file, detokenises with the GGUF vocabulary (byte-level BPE, no engine),
then splits on Qwen ChatML control tokens.

  python src/e1_transcript.py models/qwen3-4b.gguf runs/<cfg>/slots/<conv>.bin
"""
import json
import sys

from parse_state import parse, summary
from tt_common import Model, split_chatml, strip_think


def transcript(model: Model, ids) -> list[dict]:
    turns = []
    for t in split_chatml(model, ids):
        d = dict(t)
        if t["role"] == "assistant":
            d["text"], d["reasoning"] = strip_think(t["text"])
        turns.append(d)
    return turns


def render(turns) -> str:
    out = []
    for t in turns:
        tag = (t["role"] or "?").upper() + ("" if t["closed"] else " [unterminated]")
        out.append(f"--- {tag}  (tokens {t['start']}..{t['end']})")
        if t.get("reasoning"):
            out.append(f"[reasoning] {t['reasoning']}")
        out.append(t["text"])
    return "\n".join(out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    m = Model(sys.argv[1])
    st = parse(sys.argv[2], want_layers=())
    print(json.dumps(summary(st), indent=1))
    print(render(transcript(m, st["tokens"])))
