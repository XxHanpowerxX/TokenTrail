"""Slot-file safety in experiments.mismatched_model.real_engine; importing it checks its imports."""

import os
import tempfile
import unittest

from experiments.mismatched_model.real_engine import acquire, score_slots

CONVERSATIONS = [{"id": "c1"}]


def write_junk_slot(directory):
    """Write a file named like a slot that the slot parser rejects; return its path."""
    path = os.path.join(directory, "c1.bin")
    with open(path, "wb") as handle:
        handle.write(b"not a slot file")
    return path


def score_junk(directory, *, delete):
    """Score the junk slot in directory; the parser fails before any table is used."""
    score_slots(
        slot_dir=directory, conversations=CONVERSATIONS, delete=delete,
        inverter=None, eng_e=None, own_v=None, n_rot_v=0,
    )  # fmt: skip


class Acquire(unittest.TestCase):
    def test_refuses_and_keeps_the_file_when_slot_dir_already_holds_a_slot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_junk_slot(directory)

            with self.assertRaisesRegex(FileExistsError, "already holds slot files"):
                acquire(
                    exe="unused", model=None, slot_dir=directory, cache="f16",
                    conversations=CONVERSATIONS, cli=None,
                )  # fmt: skip

            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), b"not a slot file")


class ScoreSlots(unittest.TestCase):
    def test_deletes_the_slot_and_raises_the_parse_error_when_scoring_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_junk_slot(directory)

            with self.assertRaisesRegex(ValueError, "not a ggsq state file"):
                score_junk(directory, delete=True)

            self.assertFalse(os.path.exists(path))

    def test_keeps_the_slot_when_delete_is_false(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_junk_slot(directory)

            with self.assertRaises(ValueError):
                score_junk(directory, delete=False)

            self.assertTrue(os.path.exists(path))


if __name__ == "__main__":
    unittest.main()
