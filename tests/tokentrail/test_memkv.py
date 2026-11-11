"""Unit tests for tokentrail.memkv (RAM layer-0 V-row scan + E2, token-ID array E1, best-effort report)."""

from __future__ import annotations

import contextlib
import gc
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tokentrail import memkv

VOCAB = [
    "<|im_start|>",
    "<|im_end|>",
    "system",
    "user",
    "assistant",
    "Ċ",
    "Hello",
    "Ġworld",
    "Ġsecret",
    "Ġanswer",
]
TYPES = [3, 3, 1, 1, 1, 1, 1, 1, 1, 1]
S, E, NL = 0, 1, 5
CONV = [S, 2, NL, 6, E, NL, S, 3, NL, 6, 7, 8, E, NL, S, 4, NL, 9, E]


def _write_q8_gguf(path: Path, *, head_dim: int = 64, seed: int = 11) -> None:
    """Write a minimal Q8_0 Qwen3 GGUF compatible with recovery.engine_table.build()."""
    import gguf
    from gguf import GGMLQuantizationType
    from gguf.quants import quantize

    n_embd, n_head, n_head_kv = 128, 2, 1
    rng = np.random.default_rng(seed)

    # Distinct Gaussian rows give well-separated layer-0 V vectors
    emb = rng.normal(0.0, 2.0, size=(len(VOCAB), n_embd)).astype(np.float32)
    wk = rng.normal(0.0, 1.0, size=(head_dim, n_embd)).astype(np.float32)
    wv = rng.normal(0.0, 1.0, size=(head_dim, n_embd)).astype(np.float32)

    w = gguf.GGUFWriter(str(path), "qwen3")
    w.add_name("Tiny-Test-Qwen3")
    w.add_block_count(1)
    w.add_context_length(512)
    w.add_embedding_length(n_embd)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head_kv)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(5_000_000.0)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    w.add_tokenizer_model("gpt2")
    w.add_token_list(VOCAB)
    w.add_token_types(TYPES)
    w.add_tensor(
        "token_embd.weight",
        quantize(emb, GGMLQuantizationType.Q8_0),
        raw_dtype=GGMLQuantizationType.Q8_0,
    )
    w.add_tensor("blk.0.attn_norm.weight", np.ones((n_embd,), dtype=np.float32))
    w.add_tensor("blk.0.attn_k_norm.weight", np.ones((head_dim,), dtype=np.float32))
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


class MemKVTests(unittest.TestCase):
    def setUp(self):
        import recovery  # noqa: F401
        from recovery.engine_table import EngineTables, build
        from tt_common import Model

        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        self.model_path = self.root / "tiny_q8.gguf"
        _write_q8_gguf(self.model_path)
        self.model = Model(str(self.model_path))
        self.V = build(self.model)
        self.tables = EngineTables(self.V)

    def tearDown(self):
        self.model = self.tables = self.V = None
        gc.collect()
        self.tmp.cleanup()

    def test_f16_v_rows_only_recovers_session_with_e2(self):
        f16_bytes = (
            self.tables.for_cache("F16", 0)
            .rows[self.tables.for_cache("F16", 0).row_of[CONV]]
            .astype(np.float16)
            .tobytes()
        )

        rng = np.random.default_rng(3)
        noise_a = rng.integers(0, 256, 4096 + 37, dtype=np.uint8).tobytes()  # odd offset
        zeros = b"\x00" * 2048
        noise_b = rng.integers(0, 256, 4096, dtype=np.uint8).tobytes()
        dump = self.root / "ram_f16.dmp"
        dump.write_bytes(noise_a + f16_bytes + zeros + noise_b)

        res = memkv.analyze_memory(dump, self.model_path, tables=self.tables)
        self.assertEqual(res["found"]["kv_v_sessions"], 1)
        self.assertEqual(res["found"]["kv_v_cells"], len(CONV))
        self.assertEqual(res["found"]["token_runs"], 0)
        self.assertTrue(any("token-ID arrays" in s for s in res["not_found"]))

        sess = res["e2_sessions"][0]
        self.assertEqual(sess["offset"], len(noise_a))
        self.assertEqual(sess["cache_type"], "F16")
        self.assertEqual([t["role"] for t in sess["turns"]], ["system", "user", "assistant"])
        self.assertEqual(sess["turns"][1]["text"], "Hello world secret")
        self.assertEqual(sess["turns"][2]["text"], " answer")

    def test_q8_0_v_rows_grouped_with_gap_and_deduped(self):
        from gguf import GGMLQuantizationType
        from gguf.quants import quantize
        from tt_common import unrotate

        v_conv = self.V[CONV]
        q8_rows = quantize(unrotate(v_conv, 64), GGMLQuantizationType.Q8_0)
        row_bytes = q8_rows.shape[1]
        self.assertEqual(row_bytes, (64 // 32) * 34)

        part1 = q8_rows[:9].tobytes()
        gap = b"\x00" * (2 * row_bytes)  # 2 cleared/overwritten cells inside user turn
        part2 = q8_rows[11:].tobytes()
        full_dup = part1 + gap + part2  # second identical copy later in RAM

        rng = np.random.default_rng(9)
        dump = self.root / "ram_q8.dmp"
        dump.write_bytes(
            rng.integers(0, 256, 1500, dtype=np.uint8).tobytes()
            + full_dup
            + rng.integers(0, 256, 3000, dtype=np.uint8).tobytes()
            + full_dup
            + rng.integers(0, 256, 1000, dtype=np.uint8).tobytes()
        )

        res = memkv.analyze_memory(dump, self.model_path, tables=self.tables)
        self.assertEqual(res["found"]["kv_v_sessions"], 1)  # two copies deduplicated into 1 session
        self.assertEqual(res["found"]["kv_v_blocks"], 2)  # part1 + part2
        sess = res["e2_sessions"][0]
        self.assertEqual(sess["cache_type"], "Q8_0")
        self.assertEqual(len(sess["blocks"]), 2)
        self.assertEqual(len(sess["gaps"]), 1)
        self.assertEqual(sess["gaps"][0]["missing_cells"], 2)
        self.assertEqual(len(sess["copies"]), 1)
        self.assertIn("MISSING 2 cell(s)", sess["text"])
        self.assertIn("answer", sess["turns"][-1]["text"])

    def test_both_e1_token_array_and_e2_v_rows_cross_checked(self):
        f16_bytes = (
            self.tables.for_cache("F16", 0)
            .rows[self.tables.for_cache("F16", 0).row_of[CONV]]
            .astype(np.float16)
            .tobytes()
        )
        tok_bytes = struct.pack(f"<{len(CONV)}i", *CONV)
        chat_text = b"<|im_start|>user\nHello world secret<|im_end|>"

        rng = np.random.default_rng(5)
        dump = self.root / "ram_both.dmp"
        dump.write_bytes(
            rng.integers(0, 256, 512, dtype=np.uint8).tobytes()
            + tok_bytes
            + b"\xff" * 256
            + f16_bytes
            + b"\x00" * 64
            + chat_text
            + b"\x00" * 64
        )

        res = memkv.analyze_memory(dump, self.model_path, tables=self.tables)
        self.assertEqual(res["found"]["kv_v_sessions"], 1)
        self.assertEqual(res["found"]["token_runs"], 1)
        self.assertEqual(res["found"]["chat_text_fragments"], 1)
        self.assertEqual(len(res["cross_check"]), 1)
        self.assertEqual(res["cross_check"][0]["match"], "exact_turns")
        self.assertEqual(res["e1_token_runs"][0]["text"], res["e2_sessions"][0]["text"])

    def test_empty_noise_dump_best_effort_reports_nothing_found(self):
        rng = np.random.default_rng(7)
        dump = self.root / "ram_empty.dmp"
        dump.write_bytes(rng.integers(0, 256, 8192, dtype=np.uint8).tobytes())

        out_dir = self.root / "out"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = memkv.main(
                ["--dump", str(dump), "--model", str(self.model_path), "--out", str(out_dir)]
            )
        self.assertEqual(rc, 0)
        report_data = json.loads((out_dir / "memory_recovery.json").read_text(encoding="utf-8"))
        self.assertEqual(report_data[0]["found"]["kv_v_sessions"], 0)
        self.assertEqual(report_data[0]["found"]["token_runs"], 0)
        self.assertGreaterEqual(len(report_data[0]["not_found"]), 2)
        self.assertIn("Not found:", buf.getvalue())

    def test_hardcoded_memory_dump_source_returns_path(self):
        p = memkv.get_memory_dump_source()
        self.assertIsInstance(p, Path)
        self.assertEqual(p, Path(r"work/memory_dumps"))


if __name__ == "__main__":
    unittest.main()
