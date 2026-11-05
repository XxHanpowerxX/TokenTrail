"""Q8_0 round trip against values worked by hand from ggml-cpu's x86 quantize_row_q8_0."""

import unittest

import numpy as np

from recovery.engine_table import q8_0


class Q8_0(unittest.TestCase):
    def test_rounds_half_to_even_and_keeps_the_scale_in_f16(self):
        x = np.zeros((1, 64), np.float32)
        x[0, :4] = [127, 2.5, -2.5, 3.5]  # scale 1: ties go to the even integer
        x[0, 32:35] = [1000, 500, -250]  # scale 1000/127 = 7.87402 is stored as F16 7.875
        y = q8_0(x)[0]
        np.testing.assert_array_equal(y[:4], [127, 2, -2, 4])
        np.testing.assert_array_equal(y[32:35], [127 * 7.875, 64 * 7.875, -32 * 7.875])
        self.assertFalse(y[4:32].any() or y[35:].any())
