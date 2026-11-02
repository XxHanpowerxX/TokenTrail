"""E2 on the 16 real PoC slot files: every cell confident and correct.

Off by default: it needs the model and slot files and takes a few minutes. Set TT_POC_DIR to a
poc/ folder that has models/ and runs/*/slots/ to run it.
"""

import glob
import os
import unittest

from tt_common import Model

from recovery import REPO
from recovery.engine_table import load
from recovery.slots import invert_file
from recovery.verdicts import Status

POC = os.environ.get("TT_POC_DIR")


@unittest.skipUnless(POC, "set TT_POC_DIR to run against the real PoC slot files")
class PocRegression(unittest.TestCase):
    def test_every_poc_cell_is_confident_and_correct(self):
        m = Model(os.path.join(POC, "models", "qwen3-4b.gguf"))
        tables = load(m, os.path.join(REPO, "work", "engine_tables.npz"))
        paths = sorted(glob.glob(os.path.join(POC, "runs", "*", "slots", "*.bin")))
        self.assertEqual(len(paths), 16)
        cells = 0
        for p in paths:
            r = invert_file(tables, p)
            self.assertTrue((r.status == Status.CONFIDENT).all(), p)
            self.assertTrue((r.ids == r.state["tokens"][r.pos]).all(), p)
            cells += len(r.ids)
        self.assertEqual(cells, 12767)


if __name__ == "__main__":
    unittest.main()
