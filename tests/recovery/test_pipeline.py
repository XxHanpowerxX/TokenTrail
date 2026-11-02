"""A parsed slot state through verdicts and transcript markers, without real files."""

import unittest
from types import SimpleNamespace

import numpy as np

from recovery.engine_table import EngineTables, to_f16
from recovery.render import transcript_ids
from recovery.slots import invert_state
from recovery.verdicts import Status


class Pipeline(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        a, b, c = to_f16(rng.normal(size=(3, 64)).astype(np.float32) * 100)
        b_near = b.copy()
        b_near[0] = np.nextafter(np.float16(b[0]), np.float16(np.inf))  # one F16 step from b
        tables = EngineTables(np.stack([a, a, b, b_near, c]))
        truth, order = np.array([4, 0, 2, 4, 1]), np.array([3, 0, 4, 2, 1])
        stream = {"cell_count": 5, "pos": order, "V": [tables.V[truth[order]]]}
        stream |= {"v_type": "F16", "n_rot_v": 0}
        self.r = invert_state(tables, {"streams": [{"cell_count": 0}, stream], "tokens": truth})

    def test_cells_come_back_in_position_order_with_verdicts(self):
        dup, amb, conf = Status.DUPLICATE, Status.AMBIGUOUS, Status.CONFIDENT
        self.assertEqual(list(self.r.pos), [0, 1, 2, 3, 4])
        self.assertEqual(list(self.r.status), [conf, dup, amb, conf, dup])
        self.assertEqual(list(self.r.ids), [4, -1, -1, 4, -1])

    def test_open_cells_become_markers_naming_their_candidates(self):
        model = SimpleNamespace(vocab=list("abcde"), token_type=[1] * 5, n_vocab=5)
        marked, ids = transcript_ids(model, self.r)
        self.assertEqual(ids, [4, 5, 6, 4, 7])
        self.assertEqual(len(model.vocab), 5)  # the caller's model is untouched
        self.assertIn("DUPLICATE", marked.vocab[5])
        self.assertTrue(all(s in marked.vocab[6] for s in ("AMBIGUOUS", "c", "d")))


if __name__ == "__main__":
    unittest.main()
