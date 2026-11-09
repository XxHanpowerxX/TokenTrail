"""Fingerprint decisions: shape check, labels from the median gaps, and which file may be used."""

import os
import unittest
from types import SimpleNamespace

import numpy as np
from gguf import GGMLQuantizationType
from gguf.quants import dequantize

from recovery.engine_table import to_cache
from recovery.fingerprint import (
    EXACT,
    NO_MATCH,
    SAME_MODEL,
    NoModelMatch,
    classify,
    rel_gap,
    select,
    shape_mismatch,
    simulate_kv,
)

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "layer0.npz")
WEIGHTS = (
    "token_embd.weight",
    "blk.0.attn_norm.weight",
    "blk.0.attn_v.weight",
    "blk.0.attn_k.weight",
    "blk.0.attn_k_norm.weight",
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


class FixtureModel:
    """A tt_common.Model stand-in: one KV head's layer-0 weights of one file in the fixture."""

    n_head_kv, head_dim = 1, 128

    def __init__(self, z: dict, key: str):
        self.z, self.key = z, key
        self.eps, self.rope_base = float(z[f"{key}:eps"]), float(z[f"{key}:rope_base"])
        # act_quantiser reads m.tensors[name].tensor_type
        self.tensors = {
            n: SimpleNamespace(tensor_type=GGMLQuantizationType[str(z[f"{key}:{n}:type"])])
            for n in WEIGHTS
        }
        self.row = {int(t): i for i, t in enumerate(z["embd_ids"])}

    def weight(self, name: str, ids=None) -> np.ndarray:
        data = self.z[f"{self.key}:{name}"]
        if ids is not None:  # a token missing from the fixture raises KeyError
            data = data[[self.row[int(i)] for i in ids]]
        w = dequantize(data, self.tensors[name].tensor_type)
        return w.reshape(-1, w.shape[-1]).astype(np.float32)


class Layer0Fixture(unittest.TestCase):
    """Real PoC cells and weights, one KV head (tests/recovery/data/build_layer0.py)."""

    @classmethod
    def setUpClass(cls):
        with np.load(FIXTURE) as z:
            cls.z = dict(z)

    def gaps(self, slot: str, model: str) -> tuple[np.ndarray, np.ndarray]:
        """Return the per-cell V and K gaps of the slot's cells against the model."""
        z = self.z
        v, k = simulate_kv(FixtureModel(z, model), z[f"{slot}:ids"], z[f"{slot}:pos"])
        v = to_cache(v, str(z[f"{slot}:v_type"]), int(z[f"{slot}:n_rot_v"]))
        k = to_cache(k, str(z[f"{slot}:k_type"]), int(z[f"{slot}:n_rot_k"]))
        return rel_gap(z[f"{slot}:v"], v), rel_gap(z[f"{slot}:k"], k)

    def label(self, slot: str, model: str) -> str:
        v, k = self.gaps(slot, model)
        types = (str(self.z[f"{slot}:v_type"]), str(self.z[f"{slot}:k_type"]))
        return classify(float(np.median(v)), float(np.median(k)), *types)

    def test_the_file_that_made_the_slots_recomputes_to_the_noise_floor(self):
        for slot in ("f16", "q8_0"):
            self.assertEqual(self.label(slot, "maker"), EXACT, slot)

    def test_f16_k_is_within_1e_6_on_every_cell(self):
        # needs RoPE angles built in float32 as ggml-cpu builds them: float64 leaves 1.5e-5 here
        _, k = self.gaps("f16", "maker")
        self.assertLess(k.max(), 1e-6)

    def test_another_file_of_the_same_model_is_same_model(self):
        for slot in ("f16", "q8_0"):
            self.assertEqual(self.label(slot, "q6_k"), SAME_MODEL, slot)


if __name__ == "__main__":
    unittest.main()
