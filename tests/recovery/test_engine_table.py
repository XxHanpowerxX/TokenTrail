"""Engine-table arithmetic: Q8_0 against hand-worked values, and build's activation quantiser."""

import unittest
from types import SimpleNamespace

import numpy as np

from recovery.engine_table import build, q8_0, q8k, rms_norm_engine

# Exact float comparisons on purpose: the table must match ggml's arithmetic bit for bit.


class Q8_0(unittest.TestCase):
    def test_rounds_half_to_even_and_keeps_the_scale_in_f16(self):
        x = np.zeros((1, 64), np.float32)
        x[0, :4] = [127, 2.5, -2.5, 3.5]  # scale 1: ties go to the even integer
        x[0, 32:35] = [1000, 500, -250]  # scale 1000/127 = 7.87402 is stored as F16 7.875
        y = q8_0(x)[0]
        np.testing.assert_array_equal(y[:4], [127, 2, -2, 4])
        np.testing.assert_array_equal(y[32:35], [127 * 7.875, 64 * 7.875, -32 * 7.875])
        self.assertFalse(y[4:32].any() or y[35:].any())


class FakeModel:
    """Stands in for the GGUF reader: random dequantised weights with chosen tensor types."""

    def __init__(self, embd_type, v_type, n_vocab=5, dim=256, kv=8):
        rng = np.random.default_rng(0)
        self.n_vocab, self.n_head_kv, self.head_dim, self.eps = n_vocab, 1, kv, 1e-6
        self.data = {
            "token_embd.weight": rng.normal(size=(n_vocab, dim)).astype(np.float32),
            "blk.0.attn_norm.weight": rng.normal(size=dim).astype(np.float32),
            "blk.0.attn_v.weight": rng.normal(size=(kv, dim)).astype(np.float32),
        }
        types = {"token_embd.weight": embd_type, "blk.0.attn_v.weight": v_type}
        self.tensors = {
            name: SimpleNamespace(tensor_type=SimpleNamespace(name=kind))
            for name, kind in types.items()
        }

    def weight(self, name, rows=None):
        return self.data[name] if rows is None else self.data[name][rows]

    def expected(self, quantise):
        h = rms_norm_engine(
            self.data["token_embd.weight"], self.data["blk.0.attn_norm.weight"], self.eps
        )
        w_v = self.data["blk.0.attn_v.weight"].astype(np.float64)
        return (quantise(h).astype(np.float64) @ w_v.T).astype(np.float32)


class Build(unittest.TestCase):
    def test_quantises_the_activation_to_q8_0_when_v_weights_are_q8_0(self):
        model = FakeModel("Q8_0", "Q8_0")

        table = build(model, chunk=3)

        np.testing.assert_array_equal(table, model.expected(q8_0))
        self.assertFalse(np.array_equal(table, model.expected(q8k)))

    def test_quantises_to_q8_k_whatever_the_embedding_type_when_v_weights_are_k_quants(self):
        for v_type in ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"):  # ggml-cpu.c type_traits_cpu
            with self.subTest(v_type):
                model = FakeModel("F16", v_type)

                table = build(model, chunk=3)

                np.testing.assert_array_equal(table, model.expected(q8k))

    def test_refuses_v_weights_without_a_known_activation_quantiser(self):
        with self.assertRaisesRegex(ValueError, "F16"):
            build(FakeModel("Q6_K", "F16"))


if __name__ == "__main__":
    unittest.main()
