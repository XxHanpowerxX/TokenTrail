"""PoC aggregation and requirement checks, on hand-made rows."""

import unittest

from recovery.score import check, poc_summary


def poc_row(cache, cells, correct=None, same=True):
    """Return a per-file PoC row."""
    return {
        "cache": cache,
        "cells": cells,
        "status": {"confident": cells},
        "correct": cells if correct is None else correct,
        "transcript_equals_e1": same,
        "roles_ok": True,
        "canaries_found": 5,
        "canaries_total": 5,
    }


def slot_row(**over):
    """Return a passing cluster/mixed file row, with fields from `over` replaced."""
    row = {"file": "x.bin", "cells": 10, "confident_wrong": 0, "truth_missing_from_candidates": 0}
    return row | {"correct_with_e1": 10} | over


class Score(unittest.TestCase):
    def setUp(self):
        self.rows = [poc_row("F16", 3), poc_row("Q8_0", 4), poc_row("F16", 5)]

    def test_poc_rows_are_summed_per_cache_type(self):
        f16, q8 = poc_summary(self.rows)
        self.assertEqual(
            (f16["cache"], f16["files"], f16["cells"], f16["confident"]), ("F16", 2, 8, 8)
        )
        self.assertEqual((q8["cache"], q8["files"], q8["canaries"]), ("Q8_0", 1, "5/5"))

    def test_a_passing_run_has_no_failures(self):
        res = {"poc": poc_summary(self.rows), "slots": [slot_row()]}
        self.assertEqual(check(res, self.rows, files=3, cells=12), [])

    def test_each_requirement_is_checked(self):
        cases = {
            "totals": ([], 4, 12),
            "transcript": ([poc_row("F16", 12, same=False)], 1, 12),
            "wrong token": ([], None, None, slot_row(confident_wrong=1)),
            "missing truth": ([], None, None, slot_row(truth_missing_from_candidates=1)),
            "e1": ([], None, None, slot_row(correct_with_e1=9)),
        }
        for name, (rows, files, cells, *slot) in cases.items():
            rows = rows or self.rows
            res = {"poc": poc_summary(rows), "slots": slot or [slot_row()]}
            files = files or len(rows)
            cells = cells or sum(r["cells"] for r in rows)
            self.assertEqual(len(check(res, rows, files, cells)), 1, name)


if __name__ == "__main__":
    unittest.main()
