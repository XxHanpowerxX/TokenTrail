"""Fingerprint the 16 real PoC slot files against the model files in poc/models/.

Off by default, like test_poc_regression: set TT_POC_DIR to a poc/ folder with models/ and
runs/*/slots/. Uses whichever of the unsloth Qwen3-4B Thinking and Instruct 2507 files and
Llama 3.2 3B are there.
"""

import glob
import os
import unittest
from dataclasses import replace

from recovery.fingerprint import Match, NoModelMatch, Registry, fingerprint, model_files, select

POC = os.environ.get("TT_POC_DIR")
EXAMINER = "qwen3-4b.gguf"


def name(path: str) -> str:
    return os.path.basename(path)


@unittest.skipUnless(POC, "set TT_POC_DIR to run against the real PoC slot files")
class PocFingerprint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = Registry(model_files(os.path.join(POC, "models")))
        paths = sorted(glob.glob(os.path.join(POC, "runs", "*", "slots", "*.bin")))
        cls.fps = [fingerprint(p, cls.reg) for p in paths]

    def test_every_poc_slot_picks_the_examiner_file_and_nothing_else_is_exact(self):
        self.assertEqual(len(self.fps), 16)
        for fp in self.fps:
            with self.subTest(fp.slot):
                s = select(fp)
                self.assertEqual((name(s.path), s.match, s.tied), (EXAMINER, Match.EXACT, ()))
                others = [c for c in fp.candidates if name(c.path) != EXAMINER]
                self.assertNotIn(Match.EXACT, [c.match for c in others])

    def test_other_files_of_the_model_are_same_model_and_other_models_no_match(self):
        for fp in self.fps:
            for c in fp.candidates:
                if name(c.path).startswith("Qwen3-4B-Thinking-2507"):
                    self.assertEqual(c.match, Match.SAME_MODEL, (fp.slot, c.path))
                elif name(c.path).startswith("Qwen3-4B-Instruct-2507"):  # same shape, other tune
                    self.assertEqual(c.match, Match.NO_MATCH, (fp.slot, c.path))
                    self.assertGreater(c.v_gap.p50, 0.10)
                elif name(c.path).startswith("Llama"):
                    self.assertEqual(c.match, Match.NO_MATCH, (fp.slot, c.path))
                    self.assertIn("layers", c.reason)

    def test_without_the_examiner_file_recovery_needs_the_override(self):
        others = [c for c in self.fps[0].candidates if name(c.path) != EXAMINER]
        if not any(c.match == Match.SAME_MODEL for c in others):
            self.skipTest("no other Qwen3-4B file in models/")
        fp = replace(self.fps[0], candidates=others)
        with self.assertRaises(NoModelMatch):
            select(fp)

        s = select(fp, allow_same_model=True)

        self.assertEqual(s.match, Match.SAME_MODEL)
        self.assertIn("WARNING", s.warning)

    def test_the_kv_cache_alone_finds_the_examiner_file(self):
        # builds and caches a V table per file in work/engine_tables/ on first run (~30 s each)
        paths = [
            p for p in self.reg.paths if name(p) in (EXAMINER, "Qwen3-4B-Thinking-2507-Q6_K.gguf")
        ]
        for slot in (self.fps[0].slot, self.fps[-1].slot):  # an F16 and a q8_0 slot
            with self.subTest(slot):
                fp = fingerprint(slot, Registry(paths), use_tokens=False)

                self.assertEqual(fp.candidates[0].tokens_from, "nearest V row")
                self.assertEqual(name(select(fp).path), EXAMINER)


if __name__ == "__main__":
    unittest.main()
