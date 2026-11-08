"""Fingerprint the 16 real PoC slot files against the model files in poc/models/.

Off by default, like test_poc_regression: set TT_POC_DIR to a poc/ folder with models/ and
runs/*/slots/. Uses whichever other Qwen3-4B and Llama files are there.
"""

import glob
import os
import unittest

from recovery.fingerprint import (
    EXACT,
    NO_MATCH,
    SAME_MODEL,
    NoModelMatch,
    fingerprint,
    model_files,
    select,
)

POC = os.environ.get("TT_POC_DIR")
EXAMINER = "qwen3-4b.gguf"


@unittest.skipUnless(POC, "set TT_POC_DIR to run against the real PoC slot files")
class PocFingerprint(unittest.TestCase):
    def test_every_poc_slot_names_the_examiner_file(self):
        models = model_files(os.path.join(POC, "models"))
        slots = sorted(glob.glob(os.path.join(POC, "runs", "*", "slots", "*.bin")))
        self.assertEqual(len(slots), 16)
        for slot in slots:
            with self.subTest(slot):
                fp = fingerprint(slot, models)
                labels = {os.path.basename(c["path"]): c["label"] for c in fp["candidates"]}

                self.assertEqual(os.path.basename(select(fp)[0]["path"]), EXAMINER)
                self.assertEqual(list(labels.values()).count(EXACT), 1)
                for name, label in labels.items():
                    if name.startswith("Qwen3-4B-Thinking-2507"):
                        self.assertEqual(label, SAME_MODEL, name)
                    elif name.startswith(("Qwen3-4B-Instruct-2507", "Llama")):
                        self.assertEqual(label, NO_MATCH, name)
                # without the examiner file, recovery needs the override
                fp["candidates"] = [c for c in fp["candidates"] if c["label"] != EXACT]
                if fp["candidates"][0]["label"] == SAME_MODEL:
                    with self.assertRaises(NoModelMatch):
                        select(fp)


if __name__ == "__main__":
    unittest.main()
