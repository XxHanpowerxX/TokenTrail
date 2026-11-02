"""Verdict rules on small synthetic tables. No model or slot file needed.

  python -m unittest discover -s recovery/tests
"""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import e2  # noqa: E402
from e2 import AMBIGUOUS, CONFIDENT, CONFLICT_E1, DUPLICATE, RESOLVED_E1  # noqa: E402
from engine_table import CacheTable, to_cache, to_f16  # noqa: E402

NOISE = 1e-4


def table_rows():
    """Tokens 0 and 1 are identical, 2 and 3 are closer than the noise, 4 stands alone."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=(3, 64)).astype(np.float32) * 100
    base[1] *= 3  # the distances between these rows dwarf the noise
    near = base[1] * (1 + 3e-5)
    return np.stack([base[0], base[0], base[1], near, base[2]])


def run(cells, table, stored=None):
    """invert_file without the file: V rows in, result dict out."""
    q = np.asarray(cells, np.float64)
    rows, dist = e2.nearest(table, q)
    vnorm = np.linalg.norm(q, axis=1)
    c = e2.classify(table, rows, dist, vnorm, NOISE)
    best = np.array([table.tokens[r][0] for r in rows[:, 0]])
    status = c["status"]
    r = {"table": table, "pos": np.arange(len(q)), "status": status, "reason": np.full(len(q), "", dtype=object),
         "ids": np.where(status == CONFIDENT, best, -1), "margin": c["margin"], "cells": e2.open_cells(table, c),
         "v_err": dist[:, 0] / vnorm, "k_err": np.zeros(len(q)), "v_type": "F16", "n_rot_v": 0}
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
        """The plain ratio is infinite here, and the true row may still be the other one."""
        r = run([self.rows[2]], self.table)
        self.assertEqual(r["status"][0], AMBIGUOUS)
        self.assertEqual(r["ids"][0], -1)
        self.assertEqual(e2.candidates(self.table, r["cells"][0]), {2, 3})

    def test_plain_margin_of_two_inside_the_noise_is_not_confident(self):
        """Token 147815 in the F16 cluster file: wrong row at plain margin 2.0, gap 3.1e-5."""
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
        cell = (self.rows[0] + self.rows[4]) / 2  # equally far from two rows
        self.assertNotEqual(run([cell], self.table)["status"][0], CONFIDENT)


class Shortlist(unittest.TestCase):
    def test_candidates_past_the_shortlist_are_still_listed(self):
        base = np.random.default_rng(3).normal(size=(1, 64)) * 100
        rows = np.concatenate([base * (1 + i * 1e-5) for i in range(6)] + [base * 2]).astype(np.float32)
        table = CacheTable(rows)
        q = rows[:1].astype(np.float64)
        short = e2.SHORTLIST
        e2.SHORTLIST = 3
        try:
            r, d = e2.nearest(table, q)
        finally:
            e2.SHORTLIST = short
        c = e2.classify(table, r, d, np.linalg.norm(q, axis=1), NOISE)
        self.assertEqual(len(c["cand_rows"][0]), 3)
        e2.fill_truncated(table, q, c)
        self.assertEqual(len(c["cand_rows"][0]), 6)


class KVerdict(unittest.TestCase):
    def test_low_k_error_never_raises_a_verdict(self):
        status = np.array([AMBIGUOUS, DUPLICATE], dtype=object)
        e2.apply_k(status, np.full(2, "", dtype=object), np.zeros(2))
        self.assertEqual(list(status), [AMBIGUOUS, DUPLICATE])

    def test_high_k_error_lowers_a_confident_cell(self):
        status, reason = np.array([CONFIDENT], dtype=object), np.array([""], dtype=object)
        e2.apply_k(status, reason, np.array([e2.K_LIMIT_REL * 2]))
        self.assertEqual((status[0], reason[0]), (AMBIGUOUS, "k_mismatch"))


class ResolveWithE1(unittest.TestCase):
    def setUp(self):
        self.rows = table_rows()
        self.table = CacheTable(self.rows)

    def test_resolves_a_duplicate_and_an_ambiguous_cell(self):
        r = run([self.rows[0], self.rows[2], self.rows[4]], self.table, stored=[1, 3, 4])
        self.assertEqual(list(r["status"]), [RESOLVED_E1, RESOLVED_E1, CONFIDENT])
        self.assertEqual(list(r["ids"]), [1, 3, 4])

    def test_stored_token_outside_the_candidates_is_a_conflict(self):
        r = run([self.rows[0]], self.table, stored=[4])
        self.assertEqual(r["status"][0], CONFLICT_E1)
        self.assertEqual(r["ids"][0], -1)
        self.assertEqual(r["cells"][0]["stored_token"], 4)

    def test_stored_token_against_a_confident_cell_is_a_conflict(self):
        r = run([self.rows[4]], self.table, stored=[0])
        self.assertEqual(r["status"][0], CONFLICT_E1)
        self.assertEqual(r["ids"][0], -1)
        self.assertEqual((r["cells"][0]["candidates"], r["cells"][0]["stored_token"]), ([4], 0))

    def test_cell_past_the_stored_list_stays_open(self):
        r = run([self.rows[4], self.rows[0]], self.table, stored=[4])
        self.assertEqual(list(r["status"]), [CONFIDENT, DUPLICATE])
        self.assertEqual(r["cells_without_stored"], 1)


class Transcript(unittest.TestCase):
    def test_open_cells_show_as_markers(self):
        rows = table_rows()
        table = CacheTable(rows)
        m = SimpleNamespace(vocab=["a", "b", "c", "d", "e"], token_type=[1] * 5, n_vocab=5)
        marked, ids = e2.transcript_ids(m, run([rows[4], rows[0], rows[2]], table))
        self.assertEqual(ids, [4, 5, 6])
        self.assertIn("DUPLICATE pos 1: 1 of 2 tokens", marked.vocab[5])
        self.assertIn("AMBIGUOUS pos 2: c|d", marked.vocab[6])
        self.assertEqual(len(m.vocab), 5)  # the real model is untouched


class CacheForms(unittest.TestCase):
    def test_unknown_cache_type_is_refused(self):
        with self.assertRaises(ValueError):
            to_cache(np.zeros((1, 64), np.float32), "F32", 0)

    def test_q8_0_is_stable_and_f16_matches_numpy(self):
        x = np.random.default_rng(2).normal(size=(4, 64)).astype(np.float32)
        once = to_cache(x, "Q8_0", 0)
        np.testing.assert_allclose(to_cache(once, "Q8_0", 0), once, rtol=2e-2)
        np.testing.assert_array_equal(to_cache(x, "F16", 0), to_f16(x))


if __name__ == "__main__":
    unittest.main()
