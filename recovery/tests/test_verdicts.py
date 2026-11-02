"""Verdict rules on small synthetic tables, with distances set relative to the noise floor."""

import unittest

import numpy as np

from recovery.engine_table import CacheTable
from recovery.verdicts import MARGIN_MIN, Status, candidates, resolve_with_e1, verdicts

NOISE = 1e-4


def table_rows(gap):
    """Tokens 0 and 1 are identical, 3 is `gap` (relative) from 2, and 4 stands alone."""
    base = np.random.default_rng(0).normal(size=(3, 64)).astype(np.float32) * 100
    return np.stack([base[0], base[0], base[1], base[1] * (1 + gap), base[2]])


def run(cells, table, stored=None, shortlist=32):
    """Return the verdicts for cells at positions 0, 1, ..."""
    q = np.asarray(cells, np.float64)
    r = verdicts(table, q, np.arange(len(q)), NOISE, shortlist=shortlist)
    return r if stored is None else resolve_with_e1(r, np.asarray(stored))


class Verdicts(unittest.TestCase):
    def setUp(self):
        self.rows = table_rows(0.3 * NOISE)  # 2 and 3 are closer than the noise
        self.table = CacheTable(self.rows)

    def test_lone_row_is_confident(self):
        r = run([self.rows[4]], self.table)
        self.assertEqual((r.status[0], r.ids[0]), (Status.CONFIDENT, 4))

    def test_duplicate_never_gets_a_token(self):
        r = run([self.rows[0]], self.table)
        self.assertEqual((r.status[0], r.ids[0]), (Status.DUPLICATE, -1))
        self.assertEqual(candidates(self.table, r.cells[0]), {0, 1})

    def test_exact_hit_on_a_row_within_the_noise_of_another_is_ambiguous(self):
        r = run([self.rows[2]], self.table)
        self.assertEqual((r.status[0], r.ids[0]), (Status.AMBIGUOUS, -1))
        self.assertEqual(candidates(self.table, r.cells[0]), {2, 3})

    def test_cutoff_is_margin_min_times_the_noise_floor(self):
        for factor, want in ((1.5, Status.CONFIDENT), (0.5, Status.AMBIGUOUS)):
            rows = table_rows(factor * MARGIN_MIN * NOISE)
            self.assertEqual(run([rows[2]], CacheTable(rows)).status[0], want, factor)

    def test_plain_margin_of_two_inside_the_noise_is_not_confident(self):
        a, b = self.rows[2], self.rows[3]
        self.assertEqual(run([a + (b - a) / 3], self.table).status[0], Status.AMBIGUOUS)

    def test_noise_cannot_hide_the_true_token(self):
        d = np.random.default_rng(1).normal(size=64)
        cell = self.rows[3] + d / np.linalg.norm(d) * 0.9 * NOISE * np.linalg.norm(self.rows[3])
        r = run([cell], self.table)
        self.assertNotEqual(r.status[0], Status.CONFIDENT)
        self.assertIn(3, candidates(self.table, r.cells[0]))

    def test_cell_between_two_rows_is_not_confident(self):
        cell = (self.rows[0] + self.rows[4]) / 2
        self.assertNotEqual(run([cell], self.table).status[0], Status.CONFIDENT)

    def test_candidates_past_the_shortlist_are_still_listed(self):
        base = np.random.default_rng(3).normal(size=(1, 64)) * 100
        near = [base * (1 + i * 0.1 * NOISE) for i in range(6)]
        table = CacheTable(np.concatenate([*near, base * 2]).astype(np.float32))
        r = run(table.rows[:1], table, shortlist=3)
        self.assertEqual(candidates(table, r.cells[0]), set(range(6)))


class ResolveWithE1(unittest.TestCase):
    def setUp(self):
        self.rows = table_rows(0.3 * NOISE)
        self.table = CacheTable(self.rows)

    def test_resolves_a_duplicate_and_an_ambiguous_cell(self):
        r = run([self.rows[0], self.rows[2], self.rows[4]], self.table, stored=[1, 3, 4])
        self.assertEqual(list(r.status), [Status.RESOLVED_E1, Status.RESOLVED_E1, Status.CONFIDENT])
        self.assertEqual(list(r.ids), [1, 3, 4])

    def test_stored_token_outside_the_candidates_leaves_the_cell_open(self):
        r = run([self.rows[0]], self.table, stored=[4])
        self.assertEqual((r.status[0], r.ids[0]), (Status.DUPLICATE, -1))

    def test_stored_token_never_overrides_a_confident_cell(self):
        r = run([self.rows[4]], self.table, stored=[0])
        self.assertEqual((r.status[0], r.ids[0]), (Status.CONFIDENT, 4))

    def test_cell_past_the_stored_list_stays_open(self):
        r = run([self.rows[4], self.rows[0]], self.table, stored=[4])
        self.assertEqual(list(r.status), [Status.CONFIDENT, Status.DUPLICATE])


if __name__ == "__main__":
    unittest.main()
