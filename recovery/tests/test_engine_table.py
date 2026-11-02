"""CacheTable deduplication and cache-form conversion."""

import unittest

import numpy as np

from recovery.engine_table import CacheTable, to_cache, to_f16


class CacheTables(unittest.TestCase):
    def test_identical_rows_share_a_row_and_groups_are_numbered_by_lowest_token(self):
        b = np.random.default_rng(0).normal(size=(4, 8)).astype(np.float32)
        t = CacheTable(np.stack([b[2], b[0], b[1], b[0], b[2], b[3]]))
        self.assertEqual(len(t.rows), 4)
        self.assertEqual([list(g) for g in t.groups], [[0, 4], [1, 3]])
        self.assertEqual(t.group_of_row[int(t.row_of[1])], 1)

    def test_unknown_cache_type_is_refused(self):
        with self.assertRaises(ValueError):
            to_cache(np.zeros((1, 64), np.float32), "F32", 0)

    def test_cache_forms_are_stable(self):
        x = np.random.default_rng(2).normal(size=(4, 64)).astype(np.float32)
        np.testing.assert_array_equal(to_cache(x, "F16", 0), to_f16(x))
        once = to_cache(x, "Q8_0", 0)
        np.testing.assert_allclose(to_cache(once, "Q8_0", 0), once, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
