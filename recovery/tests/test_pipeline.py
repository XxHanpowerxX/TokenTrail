"""A parsed slot state through verdicts, E1 resolution, transcript markers and the report."""

import unittest
from types import SimpleNamespace

import numpy as np

from recovery.engine_table import EngineTables, to_f16
from recovery.render import report, transcript_ids
from recovery.slots import invert_state
from recovery.verdicts import Status, resolve_with_e1


def slot_state():
    """Return (tables, parsed state): 5 cells stored out of position order, tokens[] cut short."""
    rng = np.random.default_rng(4)
    a, b, c = to_f16(rng.normal(size=(3, 64)).astype(np.float32) * 100)
    b_near = b.copy()
    b_near[0] = np.nextafter(np.float16(b[0]), np.float16(np.inf))  # one F16 step from b
    tables = EngineTables(np.stack([a, a, b, b_near, c]))
    truth = np.array([4, 0, 2, 4, 1])  # token at positions 0..4
    order = np.array([3, 0, 4, 2, 1])
    stream = {"cell_count": 5, "pos": order, "V": [tables.V[truth[order]]], "v_type": "F16"}
    stream["n_rot_v"] = 0
    return tables, {"streams": [{"cell_count": 0}, stream], "tokens": truth[:4]}


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.tables, self.st = slot_state()
        self.r = invert_state(self.tables, self.st)
        self.model = SimpleNamespace(vocab=list("abcde"), token_type=[1] * 5, n_vocab=5)

    def test_cells_are_put_in_position_order(self):
        self.assertEqual(list(self.r.pos), [0, 1, 2, 3, 4])
        self.assertEqual(list(self.r.ids), [4, -1, -1, 4, -1])
        dup, amb, conf = Status.DUPLICATE, Status.AMBIGUOUS, Status.CONFIDENT
        self.assertEqual(list(self.r.status), [conf, dup, amb, conf, dup])

    def test_e1_resolves_only_cells_with_a_stored_token(self):
        e = resolve_with_e1(self.r, self.st["tokens"])
        self.assertEqual(list(e.ids), [4, 0, 2, 4, -1])
        self.assertEqual(e.status[4], Status.DUPLICATE)

    def test_open_cells_become_new_vocab_entries_naming_their_candidates(self):
        marked, ids = transcript_ids(self.model, self.r)
        self.assertEqual(ids, [4, 5, 6, 4, 7])
        self.assertEqual(len(self.model.vocab), 5)  # the caller's model is untouched
        dup, amb = marked.vocab[5], marked.vocab[6]
        self.assertIn("DUPLICATE", dup)
        self.assertIn("AMBIGUOUS", amb)
        self.assertTrue("c" in amb and "d" in amb)

    def test_report_lists_open_cells_and_their_duplicate_groups(self):
        rep = report(self.r)
        self.assertEqual([c["pos"] for c in rep["open_cells"]], [1, 2, 4])
        self.assertEqual(rep["duplicate_groups"], {"0": [0, 1]})


if __name__ == "__main__":
    unittest.main()
