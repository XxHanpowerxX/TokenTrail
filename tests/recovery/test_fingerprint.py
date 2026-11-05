"""Fingerprint decisions: shape checks, labels from the gaps, and which file may be used."""

import os
import struct
import tempfile
import unittest

import numpy as np

from recovery.fingerprint import (
    Candidate,
    Fingerprint,
    Gap,
    Match,
    ModelShape,
    NoModelMatch,
    SlotShape,
    classify,
    fingerprint,
    select,
    shape_mismatch,
    slot_shape,
)

F16, Q8_0 = 1, 8  # ggml type ids


def slot(**kw) -> SlotShape:
    base = dict(
        n_layer=36,
        k_width=(1024,) * 36,
        v_width=(1024,) * 36,
        k_type="F16",
        v_type="F16",
        n_rot_k=0,
        n_rot_v=0,
        n_cells=10,
        n_tokens=10,
        max_token=151_668,
    )
    return SlotShape(**{**base, **kw})


QWEN3_4B = ModelShape("qwen3", "Qwen3 4B", 36, (1024,) * 36, (1024,) * 36, 151_936, {})
LLAMA_3B = ModelShape("llama", "Llama 3.2 3B", 28, (1024,) * 28, (1024,) * 28, 128_256, {})


def gap(p50: float) -> Gap:
    return Gap(p50, p50 * 2, p50 * 3)


def cand(name: str, match: Match, p50: float = 0.0, digest: str = "") -> Candidate:
    return Candidate(name, match, v_gap=gap(p50), k_gap=gap(p50), layer0_digest=digest)


def fp(*candidates: Candidate) -> Fingerprint:
    return Fingerprint("slot.bin", slot(), list(candidates))


class Shape(unittest.TestCase):
    def test_same_family_and_size_fits(self):
        self.assertEqual(shape_mismatch(slot(), QWEN3_4B), [])

    def test_another_family_is_ruled_out_by_layers_and_vocabulary(self):
        reasons = shape_mismatch(slot(), LLAMA_3B)

        self.assertEqual(
            reasons, ["28 layers, slot has 36", "vocabulary 128256, slot has token 151668"]
        )

    def test_a_kv_width_that_differs_in_one_layer_is_named(self):
        widths = (1024,) * 35 + (512,)

        self.assertEqual(
            shape_mismatch(slot(v_width=widths), QWEN3_4B),
            ["V width 1024 at layer 35, slot has 512"],
        )

    def test_a_slot_without_tokens_passes_the_vocabulary_check(self):
        self.assertEqual(shape_mismatch(slot(n_tokens=0, max_token=-1), LLAMA_3B)[1:], [])


class Labels(unittest.TestCase):
    def test_noise_floor_gaps_are_the_exact_file(self):
        self.assertEqual(classify(gap(5e-5), gap(5e-5), slot()), Match.EXACT)
        q8 = slot(k_type="Q8_0", v_type="Q8_0")
        self.assertEqual(classify(gap(1e-3), gap(1e-3), q8), Match.EXACT)

    def test_q8_0_noise_on_an_f16_cache_is_not_exact(self):
        self.assertEqual(classify(gap(1e-3), gap(1e-3), slot()), Match.SAME_MODEL)

    def test_v_at_the_floor_with_k_off_is_another_file(self):
        # unsloth Q4_K_M and Q6_K: same layer-0 V bytes, different attn_k
        self.assertEqual(classify(gap(0.0), gap(0.015), slot()), Match.SAME_MODEL)

    def test_a_gap_over_ten_percent_is_no_match(self):
        self.assertEqual(classify(gap(0.067), gap(0.044), slot()), Match.SAME_MODEL)
        self.assertEqual(classify(gap(0.11), gap(0.01), slot()), Match.NO_MATCH)


class Select(unittest.TestCase):
    def test_the_exact_file_wins_over_same_model_files(self):
        s = select(fp(cand("a.gguf", Match.EXACT, 1e-7, "d"), cand("b.gguf", Match.SAME_MODEL)))

        self.assertEqual((s.path, s.match, s.tied, s.warning), ("a.gguf", Match.EXACT, (), ""))

    def test_exact_files_with_the_same_layer_0_are_a_tie_not_a_pick(self):
        s = select(fp(cand("a.gguf", Match.EXACT, 0, "d"), cand("b.gguf", Match.EXACT, 0, "d")))

        self.assertEqual(s.tied, ("b.gguf",))
        self.assertIn("TIE", s.warning)

    def test_exact_files_with_different_layer_0_are_refused(self):
        with self.assertRaisesRegex(NoModelMatch, "differ in layer 0"):
            select(fp(cand("a.gguf", Match.EXACT, 0, "d"), cand("b.gguf", Match.EXACT, 0, "e")))

    def test_a_same_model_file_is_refused_unless_allowed(self):
        f = fp(cand("b.gguf", Match.SAME_MODEL, 0.017), cand("c.gguf", Match.NO_MATCH, 1.0))
        with self.assertRaisesRegex(NoModelMatch, "--allow-same-model"):
            select(f)

        s = select(f, allow_same_model=True)

        self.assertEqual((s.path, s.match), ("b.gguf", Match.SAME_MODEL))
        self.assertTrue(s.warning.startswith("WARNING"))
        self.assertIn("1.7%", s.warning)

    def test_no_match_is_refused_even_when_allowed(self):
        f = fp(Candidate("llama.gguf", Match.NO_MATCH, "28 layers, slot has 36"))
        with self.assertRaisesRegex(NoModelMatch, "28 layers"):
            select(f, allow_same_model=True)

    def test_not_checked_is_never_used(self):
        with self.assertRaises(NoModelMatch):
            select(fp(Candidate("x.gguf", Match.NOT_CHECKED, "got llama")), allow_same_model=True)


class SlotHeader(unittest.TestCase):
    """slot_shape reads widths from a hand-built ggsq file, both V layouts."""

    def write(self, tokens, cells, layers, v_trans, k_type=F16, width=8):
        b = struct.pack("<II", 0x67677371, 4)
        b += struct.pack("<I", len(tokens)) + struct.pack(f"<{len(tokens)}i", *tokens)
        b += struct.pack("<II", 2, 0)  # two streams: the first is empty
        b += struct.pack("<I", cells)
        for c in range(cells):
            b += struct.pack("<iIii", c, 2, 0, 1)  # pos, two seq ids
        b += struct.pack("<IIII", v_trans, len(layers), 0, 64 if k_type == Q8_0 else 0)
        row = width * 2 if k_type == F16 else width // 32 * 34
        for _ in layers:
            b += struct.pack("<iQ", k_type, row) + bytes(row * cells)
        for w in layers:
            if v_trans:
                b += struct.pack("<iII", F16, 2, w) + bytes(2 * w * cells)
            else:
                b += struct.pack("<iQ", F16, 2 * w) + bytes(2 * w * cells)
        fd, path = tempfile.mkstemp(suffix=".bin")
        with os.fdopen(fd, "wb") as f:
            f.write(b)
        self.addCleanup(os.remove, path)
        return path

    def test_reads_layers_widths_types_and_token_range(self):
        for v_trans in (0, 1):
            with self.subTest(v_trans=v_trans):
                s = slot_shape(self.write([5, 9, 2], 3, [8, 16], v_trans))

                self.assertEqual((s.n_layer, s.k_width, s.v_width), (2, (8, 8), (8, 16)))
                self.assertEqual((s.n_cells, s.n_tokens, s.max_token), (3, 3, 9))

    def test_quantised_k_width_comes_from_the_block_size(self):
        s = slot_shape(self.write([], 2, [64], 0, k_type=Q8_0, width=64))

        self.assertEqual((s.k_width, s.k_type, s.n_rot_v, s.max_token), ((64,), "Q8_0", 64, -1))

    def test_a_truncated_file_is_refused(self):
        path = self.write([1], 4, [8], 0)
        with open(path, "r+b") as f:
            f.truncate(os.path.getsize(path) - 1)
        with self.assertRaises(ValueError):
            slot_shape(path)

    def test_an_unreadable_model_file_is_no_match_not_a_crash(self):
        slot_path = self.write([1], 1, [8], 0)
        junk = self.write([], 1, [8], 0)  # a slot file is not a GGUF

        c = fingerprint(slot_path, [junk]).candidates[0]

        self.assertEqual(c.match, Match.NO_MATCH)
        self.assertTrue(c.reason.startswith("unreadable GGUF"), c.reason)


class GapSummary(unittest.TestCase):
    def test_percentiles(self):
        g = Gap.of(np.arange(101, dtype=float))
        self.assertEqual((g.p50, g.p99, g.max), (50.0, 99.0, 100.0))


if __name__ == "__main__":
    unittest.main()
