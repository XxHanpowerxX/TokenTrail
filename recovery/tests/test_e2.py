"""Verdict rules on small synthetic tables."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import e2  # noqa: E402
from e2 import AMBIGUOUS, CONFIDENT, DUPLICATE, RESOLVED_E1  # noqa: E402
from engine_table import CacheTable, to_cache  # noqa: E402

NOISE = 1e-4


def table_rows():
    """Tokens 0 and 1 are identical, 2 and 3 are closer than the noise, 4 stands alone."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=(3, 64)).astype(np.float32) * 100
    base[1] *= 3
    near = base[1] * (1 + 3e-5)
    return np.stack([base[0], base[0], base[1], near, base[2]])


def run(cells, table, stored=None):
    """Return the verdicts for V rows at positions 0, 1, ..."""
    r = dict(e2.verdicts(table, np.asarray(cells, np.float64), NOISE), pos=np.arange(len(cells)))
    return r if stored is None else e2.resolve_with_e1(r, np.asarray(stored))


class Verdicts(unittest.TestCase):
    def setUp(self):
        self.rows = table_rows()
        self.table = CacheTable(self.rows)

    def test_identical_rows_share_a_table_row(self):
        self.assertEqual(len(self.table.rows), 4)
        self.assertEqual([list(g) for g in self.table.groups], [[0, 1]])

    def test_lone_row_is_confident(self):
        r = run([self.rows[4]], self.table)
        self.assertEqual(r["status"][0], CONFIDENT)
        self.assertEqual(r["ids"][0], 4)

    def test_duplicate_never_gets_a_token(self):
        r = run([self.rows[0]], self.table)
        self.assertEqual(r["status"][0], DUPLICATE)
        self.assertEqual(r["ids"][0], -1)
        self.assertEqual(e2.candidates(self.table, r["cells"][0]), {0, 1})

    def test_exact_hit_on_a_near_row_is_not_confident(self):
        r = run([self.rows[2]], self.table)
        self.assertEqual(r["status"][0], AMBIGUOUS)
        self.assertEqual(r["ids"][0], -1)
        self.assertEqual(e2.candidates(self.table, r["cells"][0]), {2, 3})

    def test_plain_margin_of_two_inside_the_noise_is_not_confident(self):
        a, b = self.rows[2], self.rows[3]
        r = run([a + (b - a) / 3], self.table)
        self.assertEqual(r["status"][0], AMBIGUOUS)

    def test_noise_cannot_hide_the_true_token(self):
        rng = np.random.default_rng(1)
        d = rng.normal(size=64)
        cell = self.rows[3] + d / np.linalg.norm(d) * 0.9 * NOISE * np.linalg.norm(self.rows[3])
        r = run([cell], self.table)
        self.assertNotEqual(r["status"][0], CONFIDENT)
        self.assertIn(3, e2.candidates(self.table, r["cells"][0]))

    def test_row_from_nowhere_is_not_confident(self):
        cell = (self.rows[0] + self.rows[4]) / 2
        self.assertNotEqual(run([cell], self.table)["status"][0], CONFIDENT)

    def test_candidates_past_the_shortlist_are_still_listed(self):
        base = np.random.default_rng(3).normal(size=(1, 64)) * 100
        rows = np.concatenate([base * (1 + i * 1e-5) for i in range(6)] + [base * 2])
        table = CacheTable(rows.astype(np.float32))
        short = e2.SHORTLIST
        e2.SHORTLIST = 3
        try:
            r = run(table.rows[:1], table)
        finally:
            e2.SHORTLIST = short
        self.assertEqual(e2.candidates(table, r["cells"][0]), set(range(6)))

    def test_unknown_cache_type_is_refused(self):
        with self.assertRaises(ValueError):
            to_cache(np.zeros((1, 64), np.float32), "F32", 0)


class ResolveWithE1(unittest.TestCase):
    def setUp(self):
        self.rows = table_rows()
        self.table = CacheTable(self.rows)

    def test_resolves_a_duplicate_and_an_ambiguous_cell(self):
        r = run([self.rows[0], self.rows[2], self.rows[4]], self.table, stored=[1, 3, 4])
        self.assertEqual(list(r["status"]), [RESOLVED_E1, RESOLVED_E1, CONFIDENT])
        self.assertEqual(list(r["ids"]), [1, 3, 4])

    def test_stored_token_outside_the_candidates_leaves_the_cell_open(self):
        r = run([self.rows[0]], self.table, stored=[4])
        self.assertEqual((r["status"][0], r["ids"][0]), (DUPLICATE, -1))

    def test_stored_token_never_overrides_a_confident_cell(self):
        r = run([self.rows[4]], self.table, stored=[0])
        self.assertEqual((r["status"][0], r["ids"][0]), (CONFIDENT, 4))

    def test_cell_past_the_stored_list_stays_open(self):
        r = run([self.rows[4], self.rows[0]], self.table, stored=[4])
        self.assertEqual(list(r["status"]), [CONFIDENT, DUPLICATE])


if __name__ == "__main__":
    unittest.main()
