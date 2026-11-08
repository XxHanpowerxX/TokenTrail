#!/usr/bin/env python3
"""Component 1: Generate 16 structurally valid ggsq v4 slot .bin files for testing.

Writes to work/mock_poc/runs/<config>/slots/<conv>.bin so Component 2 can build
a synthetic disk image immediately before downloading the multi-GB real PoC binaries.
"""

from __future__ import annotations

import json
import random
import struct
from pathlib import Path

# =========================================================================== #
# EDITABLE CONFIGURATION VARIABLES                                            #
# =========================================================================== #
REPO_ROOT = Path(__file__).resolve().parent.parent
POC_RUNS_DIR = REPO_ROOT / "poc" / "runs"
MOCK_OUT_DIR = REPO_ROOT / "work" / "mock_poc"

CONFIGS = [
    ("fa_off_c16384", 0, 1),    # (run_name, v_trans, ggml_type: 1=F16, 8=Q8_0)
    ("fa_off_c4096", 1, 1),
    ("fa_on_c4096", 0, 1),
    ("fa_on_c4096_q8_0", 0, 8),
]

CONVERSATIONS = [
    ("c1_insider", 572),        # (conv_name, fallback_n_tokens)
    ("c2_medical", 648),
    ("c3_finance", 794),
    ("c4_multilingual", 515),
]

MAGIC_GGSQ = 0x67677371
STATE_VERSION = 4
LLAMA_TOKEN_NULL = -1
# =========================================================================== #


def finite_random_bytes(rng: random.Random, n: int) -> bytearray:
    """Return random bytes that never form F16/F32/Q8_0 NaN or Inf values."""
    b = bytearray(rng.randbytes(n))
    for i in range(1, n, 2):
        b[i] &= 0xBF  # clears the high exponent bit in little-endian F16/F32
    return b


def _extract_tokens_from_gt(gt_path: Path, fallback_len: int, rng: random.Random) -> list[int]:
    """Read token IDs from ground_truth JSON if stored, else generate deterministic IDs."""
    if gt_path.exists():
        try:
            data = json.loads(gt_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for key in ("tokens", "token_ids", "input_ids", "ids"):
                    if key in data and isinstance(data[key], list) and data[key]:
                        return [int(x) for x in data[key]]
        except Exception:
            pass
    # Deterministic synthetic token list (e.g., Qwen vocab range)
    return [151644] + [rng.randint(100, 150000) for _ in range(fallback_len - 2)] + [151645]


def pack_server_tokens(token_ids: list[int]) -> tuple[bytes, int]:
    """Pack token IDs in llama-server's server_tokens v1 wrapper:
    i32 -1 | u32 version (1) | u32 n | i32 ids[n] | u32 n_media (0)
    Total int32 words = n + 4 (matches 572 tokens -> 576 words).
    """
    n = len(token_ids)
    words = [LLAMA_TOKEN_NULL, 1, n, *token_ids, 0]
    return struct.pack(f"<{len(words)}i", *words), len(words)


def build_ggsq_v4_bytes(
    token_ids: list[int],
    *,
    v_trans: int = 0,
    kv_ggml_type: int = 1,
    n_layer: int = 2,
    rng: random.Random,
) -> bytes:
    """Construct a byte-accurate ggsq v4 slot file parseable by poc/src/parse_state.py."""
    buf = bytearray()

    # 1. Header + packed server_tokens
    tok_blob, n_token_words = pack_server_tokens(token_ids)
    buf.extend(struct.pack("<III", MAGIC_GGSQ, STATE_VERSION, n_token_words))
    buf.extend(tok_blob)

    # 2. Streams header (1 stream, cell_count == len(token_ids))
    cell_count = len(token_ids)
    buf.extend(struct.pack("<I", 1))  # n_stream = 1
    buf.extend(struct.pack("<I", cell_count))

    # Per-cell metadata: i32 pos | u32 n_seq_id (1) | i32 seq_id (0)
    for pos in range(cell_count):
        buf.extend(struct.pack("<iIi", pos, 1, 0))

    # 3. KV stream config: u32 v_trans | u32 n_layer | u32 n_rot_k | u32 n_rot_v
    n_embd_gqa = 64
    el_size = 2 if kv_ggml_type == 1 else 4
    row_bytes = n_embd_gqa * el_size if kv_ggml_type == 1 else 68  # Q8_0 block = 34B * 2
    buf.extend(struct.pack("<IIII", v_trans, n_layer, 64, 64))

    # 4. K layers: n_layer x { i32 k_type | u64 k_row_bytes | k_row_bytes * cell_count }
    for il in range(n_layer):
        buf.extend(struct.pack("<iQ", kv_ggml_type, row_bytes))
        k_data = finite_random_bytes(rng, row_bytes * cell_count)
        # Plant "GGUF" inside layer 0 K tensor to test false signature inside slot
        if il == 0 and len(k_data) >= 32:
            k_data[16:20] = b"GGUF"
        buf.extend(k_data)

    # 5. V layers
    for _ in range(n_layer):
        if not v_trans:
            buf.extend(struct.pack("<iQ", kv_ggml_type, row_bytes))
            buf.extend(finite_random_bytes(rng, row_bytes * cell_count))
        else:
            # Transposed V must be F16 (1) or F32 (0)
            vt = 1 if kv_ggml_type == 1 else 0
            buf.extend(struct.pack("<iII", vt, el_size, n_embd_gqa))
            buf.extend(finite_random_bytes(rng, el_size * n_embd_gqa * cell_count))

    return bytes(buf)


def main() -> int:
    rng = random.Random(2026)
    created = 0

    for config_name, v_trans, ggml_type in CONFIGS:
        slots_dir = MOCK_OUT_DIR / "runs" / config_name / "slots"
        slots_dir.mkdir(parents=True, exist_ok=True)

        for conv_name, fallback_len in CONVERSATIONS:
            gt_path = POC_RUNS_DIR / config_name / "ground_truth" / f"{conv_name}.json"
            token_ids = _extract_tokens_from_gt(gt_path, fallback_len, rng)
            slot_bytes = build_ggsq_v4_bytes(
                token_ids, v_trans=v_trans, kv_ggml_type=ggml_type, rng=rng
            )
            out_file = slots_dir / f"{conv_name}.bin"
            out_file.write_bytes(slot_bytes)
            created += 1
            print(f"[{created:02d}/16] Wrote {out_file.relative_to(REPO_ROOT)} "
                  f"({len(slot_bytes):,} bytes, {len(token_ids)} real tokens / {len(token_ids)+4} words)")

    print(f"\nDone. Generated {created} mock slot files under {MOCK_OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
