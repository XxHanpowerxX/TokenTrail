"""Fingerprint decisions: shape check, labels from the median gaps, and which file may be used."""

import unittest

from recovery.fingerprint import (
    EXACT,
    NO_MATCH,
    SAME_MODEL,
    NoModelMatch,
    classify,
    select,
    shape_mismatch,
)

SLOT = {"n_layer": 36, "k_width": 1024, "v_width": 1024, "max_token": 151_668}
QWEN3_4B = {"n_layer": 36, "k_width": 1024, "v_width": 1024, "n_vocab": 151_936}
LLAMA_3B = {"n_layer": 28, "k_width": 1024, "v_width": 1024, "n_vocab": 128_256}


def fp(*candidates: tuple[str, str, float]) -> dict:
    return {
        "candidates": [
            {"path": p, "label": label, "reason": "", "v_gap": g, "k_gap": g}
            for p, label, g in candidates
        ]
    }


class Shape(unittest.TestCase):
    def test_same_family_and_size_fits(self):
        self.assertEqual(shape_mismatch(SLOT, QWEN3_4B), [])

    def test_another_family_is_ruled_out_by_layers_and_vocabulary(self):
        self.assertEqual(
            shape_mismatch(SLOT, LLAMA_3B),
            ["28 layers, slot has 36", "vocabulary 128256, slot has token 151668"],
        )


class Labels(unittest.TestCase):
    def test_noise_floor_gaps_are_the_exact_file(self):
        self.assertEqual(classify(5e-5, 5e-5, "F16", "F16"), EXACT)
        self.assertEqual(classify(1e-3, 1e-3, "Q8_0", "Q8_0"), EXACT)

    def test_q8_0_noise_on_an_f16_cache_is_not_exact(self):
        self.assertEqual(classify(1e-3, 1e-3, "F16", "F16"), SAME_MODEL)

    def test_v_at_the_floor_with_k_off_is_another_file(self):
        # unsloth Q4_K_M and Q6_K: same layer-0 V bytes, different attn_k
        self.assertEqual(classify(0.0, 0.015, "F16", "F16"), SAME_MODEL)

    def test_a_median_gap_over_ten_percent_is_no_match(self):
        self.assertEqual(classify(0.07, 0.044, "F16", "F16"), SAME_MODEL)
        self.assertEqual(classify(0.11, 0.01, "F16", "F16"), NO_MATCH)


class Select(unittest.TestCase):
    def test_the_exact_file_is_used_without_a_warning(self):
        sel, warning = select(fp(("a.gguf", EXACT, 1e-7), ("b.gguf", SAME_MODEL, 0.02)))

        self.assertEqual((sel["path"], warning), ("a.gguf", ""))

    def test_a_same_model_file_is_refused_unless_allowed(self):
        f = fp(("b.gguf", SAME_MODEL, 0.017), ("c.gguf", NO_MATCH, 1.0))
        with self.assertRaisesRegex(NoModelMatch, "--allow-same-model"):
            select(f)

        sel, warning = select(f, allow_same_model=True)

        self.assertEqual(sel["path"], "b.gguf")
        self.assertTrue(warning.startswith("WARNING"))
        self.assertIn("1.7%", warning)

    def test_no_match_is_refused_even_when_allowed(self):
        f = {"candidates": [{"path": "llama.gguf", "label": NO_MATCH, "reason": "28 layers"}]}
        with self.assertRaisesRegex(NoModelMatch, "28 layers"):
            select(f, allow_same_model=True)


if __name__ == "__main__":
    unittest.main()
