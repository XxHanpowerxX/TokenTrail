#!/usr/bin/env python3
"""Component 1: Generate a matching tiny Qwen3 GGUF and 16 structurally and
mathematically valid ggsq v4 slot .bin files for end-to-end testing.

Writes to work/mock_poc/models/mock_qwen3.gguf and
work/mock_poc/runs/<config>/slots/<conv>.bin so Component 2 can build a
synthetic disk image that works with both carve_and_verify.py and tokentrail
(fingerprint, E1, E2, comparison, and HTML report).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import struct
import sys
from pathlib import Path

import gguf
from gguf import GGMLQuantizationType
from gguf.quants import quantize
import numpy as np

# =========================================================================== #
# EDITABLE CONFIGURATION VARIABLES                                            #
# =========================================================================== #
REPO_ROOT = Path(__file__).resolve().parent.parent
POC_RUNS_DIR = REPO_ROOT / "poc" / "runs"
MOCK_OUT_DIR = REPO_ROOT / "work" / "mock_poc"
MOCK_MODEL_FILENAME = "mock_qwen3.gguf"

CONFIGS = [
    ("fa_off_c16384", 1, 1),    # (run_name, v_trans, ggml_type: 1=F16, 8=Q8_0)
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

# Tiny Qwen3 geometry (n_embd divisible by 256, k/v width divisible by 32 & 128)
MOCK_N_LAYER = 2
MOCK_N_EMBD = 256
MOCK_N_HEAD = 2
MOCK_N_HEAD_KV = 1
MOCK_HEAD_DIM = 128
MOCK_ROPE_BASE = 5_000_000.0
MOCK_EPS = 1e-6

MAGIC_GGSQ = 0x67677371
STATE_VERSION = 4
LLAMA_TOKEN_NULL = -1
# =========================================================================== #

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "poc" / "src"))
from recovery.engine_table import to_cache  # noqa: E402
from recovery.fingerprint import simulate_kv  # noqa: E402
from tt_common import (  # noqa: E402
    Model,
    TT_CONTROL,
    TT_NORMAL,
    TT_USER_DEFINED,
    _bytes_to_unicode,
    detok,
    sha256_file,
    unrotate,
)

B2U = {b: c for c, b in _bytes_to_unicode().items()}
SPECIAL_TOKENS = [
    ("<|im_start|>", TT_CONTROL),
    ("<|im_end|>", TT_CONTROL),
    ("<think>", TT_USER_DEFINED),
    ("</think>", TT_USER_DEFINED),
]
SPECIAL_RE = re.compile(r"(<\|im_start\|>|<\|im_end\|>|<think>|</think>)")
PIECE_RE = re.compile(r"\n|[ ]?[A-Za-z0-9_]+|[ ]?[^\s\nA-Za-z0-9_]|[ \t]+")


def finite_random_bytes(rng: random.Random, n: int) -> bytearray:
    """Return random bytes that never form F16/F32 NaN/Inf or ASCII signatures."""
    b = bytearray(rng.randbytes(n))
    for i in range(1, n, 2):
        b[i] &= 0xBF  # clears bit 6 (exponent MSB in F16; prevents ASCII signatures)
    return b


def _load_chatml_text(gt_path: Path, conv_name: str) -> str:
    """Load rendered ChatML transcript from ground_truth JSON, or build a fallback."""
    if gt_path.exists():
        data = json.loads(gt_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if isinstance(data.get("rendered_template"), str) and data["rendered_template"]:
                return data["rendered_template"]
            if isinstance(data.get("messages"), list) and data["messages"]:
                parts = []
                for msg in data["messages"]:
                    role = msg.get("role", "user")
                    content = msg.get("content", "")
                    parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
                return "".join(parts)
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\nSynthetic test prompt for {conv_name}.<|im_end|>\n"
        f"<|im_start|>assistant\nSynthetic response for {conv_name}."
    )


class ByteBPEVocab:
    """Minimal lossless GPT-2/Qwen3 byte-level BPE vocabulary builder."""

    def __init__(self) -> None:
        self.vocab: list[str] = []
        self.token_types: list[int] = []
        self.tok2id: dict[str, int] = {}
        for tok, ttype in SPECIAL_TOKENS:
            self._add(tok, ttype)

    def _add(self, piece: str, ttype: int) -> int:
        if piece not in self.tok2id:
            self.tok2id[piece] = len(self.vocab)
            self.vocab.append(piece)
            self.token_types.append(ttype)
        return self.tok2id[piece]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        special_set = {t for t, _ in SPECIAL_TOKENS}
        for part in SPECIAL_RE.split(text):
            if not part:
                continue
            if part in special_set:
                ids.append(self.tok2id[part])
                continue
            pieces = PIECE_RE.findall(part)
            if "".join(pieces) != part:
                raise ValueError(f"Non-exhaustive tokenization on slice: {part!r}")
            for piece in pieces:
                bpe_str = "".join(B2U[b] for b in piece.encode("utf-8"))
                ids.append(self._add(bpe_str, TT_NORMAL))
        return ids


def write_mock_gguf(model_path: Path, vocab: list[str], token_types: list[int], seed: int) -> None:
    """Create a small Qwen3 GGUF with Q8_0 weights compatible with recovery/ and tokentrail."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    w = gguf.GGUFWriter(str(model_path), "qwen3")
    w.add_name("Qwen3-Mock-Test")
    w.add_block_count(MOCK_N_LAYER)
    w.add_embedding_length(MOCK_N_EMBD)
    w.add_head_count(MOCK_N_HEAD)
    w.add_head_count_kv(MOCK_N_HEAD_KV)
    w.add_key_length(MOCK_HEAD_DIM)
    w.add_value_length(MOCK_HEAD_DIM)
    w.add_layer_norm_rms_eps(MOCK_EPS)
    w.add_rope_freq_base(MOCK_ROPE_BASE)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    w.add_tokenizer_model("gpt2")
    w.add_token_list(vocab)
    w.add_token_types(token_types)

    kv_width = MOCK_N_HEAD_KV * MOCK_HEAD_DIM
    emb = rng.normal(0.0, 0.5, size=(len(vocab), MOCK_N_EMBD)).astype(np.float32)
    attn_norm = rng.normal(1.0, 0.1, size=(MOCK_N_EMBD,)).astype(np.float32)
    k_norm = rng.normal(1.0, 0.1, size=(MOCK_HEAD_DIM,)).astype(np.float32)
    wk = rng.normal(0.0, 0.25, size=(kv_width, MOCK_N_EMBD)).astype(np.float32)
    wv = rng.normal(0.0, 0.25, size=(kv_width, MOCK_N_EMBD)).astype(np.float32)

    w.add_tensor(
        "token_embd.weight",
        quantize(emb, GGMLQuantizationType.Q8_0),
        raw_dtype=GGMLQuantizationType.Q8_0,
    )
    w.add_tensor("blk.0.attn_norm.weight", attn_norm)
    w.add_tensor("blk.0.attn_k_norm.weight", k_norm)
    w.add_tensor(
        "blk.0.attn_k.weight",
        quantize(wk, GGMLQuantizationType.Q8_0),
        raw_dtype=GGMLQuantizationType.Q8_0,
    )
    w.add_tensor(
        "blk.0.attn_v.weight",
        quantize(wv, GGMLQuantizationType.Q8_0),
        raw_dtype=GGMLQuantizationType.Q8_0,
    )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def pack_server_tokens(token_ids: list[int]) -> tuple[bytes, int]:
    """Pack token IDs in llama-server's server_tokens v1 wrapper:
    i32 -1 | u32 version (1) | u32 n | i32 ids[n] | u32 n_media (0)
    Total int32 words = n + 4.
    """
    n = len(token_ids)
    words = [LLAMA_TOKEN_NULL, 1, n, *token_ids, 0]
    return struct.pack(f"<{len(words)}i", *words), len(words)


def _encode_kv_layer(rows_f32: np.ndarray, ggml_type: int, n_rot: int) -> tuple[bytes, int]:
    """Encode float32 (cc, width) KV rows into raw cache bytes and per-row byte size."""
    if ggml_type == 1:
        raw = to_cache(rows_f32, "F16", 0).astype(np.float16).tobytes()
        return raw, rows_f32.shape[1] * 2
    if ggml_type == 8:
        rotated = unrotate(rows_f32, n_rot)
        raw_q8 = quantize(rotated, GGMLQuantizationType.Q8_0)
        return raw_q8.tobytes(), raw_q8.shape[1]
    raise ValueError(f"Unsupported mock KV ggml_type: {ggml_type}")


def build_ggsq_v4_bytes(
    token_ids: list[int],
    model: Model,
    *,
    v_trans: int = 0,
    kv_ggml_type: int = 1,
    rng: random.Random,
) -> bytes:
    """Construct a ggsq v4 slot file whose layer-0 K/V match `model`'s weights."""
    buf = bytearray()

    # 1. Header + packed server_tokens
    tok_blob, n_token_words = pack_server_tokens(token_ids)
    buf.extend(struct.pack("<III", MAGIC_GGSQ, STATE_VERSION, n_token_words))
    buf.extend(tok_blob)

    # 2. Streams header (1 stream, cell_count == len(token_ids))
    cell_count = len(token_ids)
    pos = np.arange(cell_count, dtype=np.int64)
    buf.extend(struct.pack("<II", 1, cell_count))
    for p in range(cell_count):
        buf.extend(struct.pack("<iIi", p, 1, 0))

    # 3. KV stream config: u32 v_trans | u32 n_layer | u32 n_rot_k | u32 n_rot_v
    n_layer = model.n_layer
    kv_width = model.n_head_kv * model.head_dim
    n_rot_k, n_rot_v = (128, 64) if kv_ggml_type == 8 else (0, 0)
    buf.extend(struct.pack("<IIII", v_trans, n_layer, n_rot_k, n_rot_v))

    # Compute true layer-0 V and K from the GGUF weights
    v0, k0 = simulate_kv(model, np.asarray(token_ids, dtype=np.int64), pos)
    k0_bytes, row_bytes = _encode_kv_layer(k0, kv_ggml_type, n_rot_k)

    # 4. K layers: layer 0 real, remaining layers finite random filler
    for il in range(n_layer):
        buf.extend(struct.pack("<iQ", kv_ggml_type, row_bytes))
        if il == 0:
            buf.extend(k0_bytes)
        else:
            buf.extend(finite_random_bytes(rng, row_bytes * cell_count))

    # 5. V layers: layer 0 real, remaining layers finite random filler
    for il in range(n_layer):
        if not v_trans:
            if il == 0:
                v0_bytes, v_row_bytes = _encode_kv_layer(v0, kv_ggml_type, n_rot_v)
                buf.extend(struct.pack("<iQ", kv_ggml_type, v_row_bytes))
                buf.extend(v0_bytes)
            else:
                buf.extend(struct.pack("<iQ", kv_ggml_type, row_bytes))
                buf.extend(finite_random_bytes(rng, row_bytes * cell_count))
        else:
            vt = 1 if kv_ggml_type == 1 else 0
            el_size = 2 if vt == 1 else 4
            buf.extend(struct.pack("<iII", vt, el_size, kv_width))
            if il == 0:
                dt = np.float16 if vt == 1 else np.float32
                v0_trans = to_cache(v0, "F16" if vt == 1 else "F32", 0).astype(dt).T.tobytes()
                buf.extend(v0_trans)
            else:
                buf.extend(finite_random_bytes(rng, el_size * kv_width * cell_count))

    return bytes(buf)


def generate_mock_suite(
    poc_runs_dir: Path = POC_RUNS_DIR,
    out_dir: Path = MOCK_OUT_DIR,
    *,
    seed: int = 2026,
) -> tuple[Path, list[Path]]:
    """Build the matching mock Qwen3 GGUF and all 16 weight-consistent slot files."""
    vocab_builder = ByteBPEVocab()
    encoded: dict[tuple[str, str], list[int]] = {}
    chats: dict[tuple[str, str], str] = {}

    for config_name, _v_trans, _ggml_type in CONFIGS:
        for conv_name, _fallback_len in CONVERSATIONS:
            gt_path = poc_runs_dir / config_name / "ground_truth" / f"{conv_name}.json"
            text = _load_chatml_text(gt_path, conv_name)
            chats[(config_name, conv_name)] = text
            encoded[(config_name, conv_name)] = vocab_builder.encode(text)

    model_path = out_dir / "models" / MOCK_MODEL_FILENAME
    write_mock_gguf(model_path, vocab_builder.vocab, vocab_builder.token_types, seed=seed)
    model = Model(str(model_path))

    # Confirm lossless round-trip through the GGUF tokenizer before writing slots
    for key, ids in encoded.items():
        if detok(model, ids) != chats[key]:
            raise RuntimeError(f"Tokenizer round-trip mismatch for {key}")

    rng = random.Random(seed)
    written: list[Path] = []
    for config_name, v_trans, ggml_type in CONFIGS:
        slots_dir = out_dir / "runs" / config_name / "slots"
        slots_dir.mkdir(parents=True, exist_ok=True)
        for conv_name, _fallback_len in CONVERSATIONS:
            token_ids = encoded[(config_name, conv_name)]
            slot_bytes = build_ggsq_v4_bytes(
                token_ids, model, v_trans=v_trans, kv_ggml_type=ggml_type, rng=rng
            )
            out_file = slots_dir / f"{conv_name}.bin"
            out_file.write_bytes(slot_bytes)
            written.append(out_file)
            print(
                f"[{len(written):02d}/16] Wrote {out_file.relative_to(REPO_ROOT)} "
                f"({len(slot_bytes):,} bytes, {len(token_ids)} real tokens / {len(token_ids) + 4} words)"
            )

    print(
        f"\nModel GGUF : {model_path} ({model_path.stat().st_size:,} bytes, "
        f"{model.n_vocab} tokens, sha256 {sha256_file(str(model_path))[:16]}...)"
    )
    print(f"Done. Generated {len(written)} mock slot files under {out_dir}")
    return model_path, written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--poc-runs", type=Path, default=POC_RUNS_DIR,
                    help="PoC runs directory containing */ground_truth/*.json")
    ap.add_argument("--out-dir", type=Path, default=MOCK_OUT_DIR,
                    help="Destination root for mock_qwen3.gguf and runs/*/slots/*.bin")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    generate_mock_suite(args.poc_runs, args.out_dir, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
