"""Tests for tokentrail.memkv: the layer-0 V row scan (E2), token arrays (E1) and the report."""

from __future__ import annotations

import contextlib
import gc
import io
import json
import struct
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

# the repository root, when run as a script
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import recovery  # noqa: F401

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

    def test_transposed_f16_v_rows_recovers_session_with_e2(self):
        """LM Studio and llama.cpp with --flash-attn off store layer-0 V transposed."""
        tbl = self.tables.for_cache("F16", 0)
        rows = tbl.rows[tbl.row_of[CONV]].astype(np.float16)
        c_count, kv_dim = rows.shape
        n_ctx = 512

        tensor = np.zeros((kv_dim, n_ctx), dtype=np.float16)
        for c in range(c_count):
            tensor[:, c] = rows[c]
        transposed_bytes = tensor.tobytes()

        rng = np.random.default_rng(7)
        noise_a = rng.integers(0, 256, 2048, dtype=np.uint8).tobytes()
        zeros = b"\x00" * 1024
        noise_b = rng.integers(0, 256, 2048, dtype=np.uint8).tobytes()
        dump = self.root / "ram_transposed.dmp"
        dump.write_bytes(noise_a + transposed_bytes + zeros + noise_b)

        res = memkv.analyze_memory(dump, self.model_path, tables=self.tables, ctx_sizes=[n_ctx])
        self.assertEqual(res["found"]["kv_v_sessions"], 1)
        self.assertEqual(res["found"]["kv_v_cells"], len(CONV))
        self.assertTrue(any("F16(transposed" in s for s in res["layouts_checked"]))

        sess = res["e2_sessions"][0]
        self.assertEqual(sess["offset"], len(noise_a))
        self.assertEqual(sess["cache_type"], "F16")
        self.assertEqual([t["role"] for t in sess["turns"]], ["system", "user", "assistant"])
        self.assertEqual(sess["turns"][1]["text"], "Hello world secret")
        self.assertEqual(sess["turns"][2]["text"], " answer")

    def test_transposed_v_context_size_read_from_the_dump(self):
        """The live cache's stride is the context size, which llama.cpp logs as n_ctx = N."""
        tbl = self.tables.for_cache("F16", 0)
        rows = tbl.rows[tbl.row_of[CONV]].astype(np.float16)
        tensor = np.zeros((rows.shape[1], 512), dtype=np.float16)
        tensor[:, : len(rows)] = rows.T
        log = b"llama_context: n_ctx_train = 40960\nllama_context: n_ctx         = 512\n"
        dump = self.root / "ram_transposed_logged.dmp"
        dump.write_bytes(log + bytes(2048) + tensor.tobytes() + bytes(1024))

        res = memkv.analyze_memory(dump, self.model_path, tables=self.tables)
        self.assertIn("F16(transposed,ctx=512)", res["layouts_checked"])
        self.assertEqual(res["found"]["kv_v_cells"], len(CONV))

    def test_saved_state_transposed_v_found_at_its_own_stride(self):
        """LM Studio keeps saved per-chat states: V layers with a header, stride = cell count."""
        tbl = self.tables.for_cache("F16", 0)
        rows = tbl.rows[tbl.row_of[CONV]].astype(np.float16)
        n, kv_dim = rows.shape
        head = struct.pack("<iII", 1, 2, kv_dim)
        layer1 = np.random.default_rng(5).standard_normal((kv_dim, n)).astype(np.float16)
        noise = np.random.default_rng(9).integers(0, 256, 3001, dtype=np.uint8).tobytes()
        dump = self.root / "ram_saved_state.dmp"
        dump.write_bytes(noise + head + rows.T.tobytes() + head + layer1.tobytes() + noise)

        res = memkv.analyze_memory(dump, self.model_path, tables=self.tables, ctx_sizes=[512])
        self.assertEqual(res["found"]["kv_v_sessions"], 1)
        sess = res["e2_sessions"][0]
        self.assertEqual(sess["offset"], len(noise) + len(head))
        self.assertEqual(sess["cells_total"], n)
        self.assertEqual(sess["turns"][1]["text"], "Hello world secret")

    def test_transposed_hit_rejected_by_the_batched_recheck_is_skipped(self):
        """A column that matches alone but fails the batched re-check is no run; E2 must not crash."""
        tbl = self.tables.for_cache("F16", 0)
        rows = tbl.rows[tbl.row_of[CONV]].astype(np.float16)
        tensor = np.zeros((rows.shape[1], 512), dtype=np.float16)
        tensor[:, : len(rows)] = rows.T
        dump = self.root / "ram_transposed_recheck.dmp"
        dump.write_bytes(bytes(2048) + tensor.tobytes() + bytes(1024))
        real = memkv._min_rel_errors

        def single_columns_only(table, q, tol, *a, **k):
            errs = real(table, q, tol, *a, **k)
            return errs if len(q) == 1 else np.ones(len(q))

        with mock.patch.object(memkv, "_min_rel_errors", side_effect=single_columns_only):
            res = memkv.analyze_memory(dump, self.model_path, tables=self.tables, ctx_sizes=[512])
        self.assertFalse([n for n in res["not_found"] if n.startswith("E2 could not run")])

    def test_rows_hidden_in_dense_f16_data_are_found_and_the_rest_is_skipped(self):
        """Dense F16 data: the prefix lookup skips it, and the real run is still found.

        Real memory holds MBs of other 16-bit tensors. Nearly every offset there passes the cheap shape
        checks. Only offsets whose leading values are in the table may reach the full comparison.
        """
        tbl = self.tables.for_cache("F16", 0)
        rows = tbl.rows[tbl.row_of[CONV]].astype(np.float32)
        noisy = rows * (1 + np.random.default_rng(5).uniform(-1e-4, 1e-4, rows.shape))
        scale = float(np.abs(tbl.rows).mean())
        rng = np.random.default_rng(4)
        dense = (rng.standard_normal(1 << 19) * scale).astype(np.float16).tobytes()  # 1 MB
        dump = self.root / "ram_dense.dmp"
        dump.write_bytes(dense + b"\x07" + noisy.astype(np.float16).tobytes() + dense)

        cand = memkv._f16_candidates(memoryview(dense), 0, rows.shape[1], 0.0, float("inf"))
        idx = memkv.prefix_index(tbl, memkv.F16_MATCH_TOL)
        kept = memkv._f16_candidates_indexed(
            memoryview(dense), 0, rows.shape[1], 0.0, float("inf"), idx
        )
        self.assertGreater(len(cand), 100_000)  # the old filter keeps nearly every offset
        self.assertLess(len(kept), 50)  # the lookup keeps almost none

        seen = []
        res = memkv.analyze_memory(
            dump, self.model_path, tables=self.tables, progress=lambda *a: seen.append(a)
        )
        self.assertEqual(res["found"]["kv_v_sessions"], 1)
        sess = res["e2_sessions"][0]
        self.assertEqual((sess["offset"], sess["cells_read"]), (len(dense) + 1, len(CONV)))
        self.assertEqual(sess["turns"][1]["text"], "Hello world secret")
        stages = {a[0] for a in seen}
        self.assertIn("working memory (F16)", stages)
        self.assertIn("hashing the memory image", stages)

    def test_prefix_index_keeps_every_table_row(self):
        """Every table row, off by up to the tolerance its key allows, must still be found."""
        tbl = self.tables.for_cache("F16", 0)
        idx = memkv.prefix_index(tbl, memkv.F16_MATCH_TOL)
        lead = tbl.rows[:, : idx.dims]
        norm = np.sqrt(tbl.row_norm2)[:, None]
        for sign in (-1, 0, 1):
            nudged = lead + sign * 0.999 * memkv.F16_MATCH_TOL * norm
            self.assertTrue(memkv._in_index(idx, nudged).all(), ("F16", sign))
        tbl = self.tables.for_cache("Q8_0", 64)
        idx = memkv.prefix_index(tbl, memkv.Q8_0_MATCH_TOL, q8=True)
        codes = memkv._q8_codes(tbl.rows, idx.dims)
        for shift in (-2, -1, 0, 1, 2):  # rounding differences between engine and table
            nudged = np.clip(codes + shift, -127, 127)
            self.assertTrue(memkv._in_index(idx, nudged).all(), ("Q8_0", shift))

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
        self.assertEqual(res["found"]["kv_v_sessions"], 1)  # two copies dedup into 1 session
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


if __name__ == "__main__":
    unittest.main()
