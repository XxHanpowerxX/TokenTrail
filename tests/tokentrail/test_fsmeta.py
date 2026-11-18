"""File times for carved items from the file system inside a disk image (tokentrail/fsmeta.py)."""

import importlib.util
import os
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from tokentrail import fsmeta
from tokentrail.acquire import EvidenceItem, acquire
from tokentrail.extract import MAGIC_GGSQ, _build_synthetic

HAVE_TSK = importlib.util.find_spec("pytsk3") is not None
HAVE_E2FS = bool(shutil.which("mkfs.ext4") and shutil.which("debugfs"))


def epoch(s: str) -> float:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()


class FileSystemTimes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.t = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    @unittest.skipUnless(HAVE_TSK and HAVE_E2FS, "needs pytsk3 and e2fsprogs (mkfs.ext4, debugfs)")
    def test_ext4_image_gives_times_to_kept_and_deleted_slots(self):
        """A slot file kept and one deleted inside an ext4 image: both carved with their file times."""
        root = self.t / "root" / "slots"
        root.mkdir(parents=True)
        times = {
            "kept.slot": epoch("2026-11-13T10:00:00"),
            "gone.slot": epoch("2026-11-12T09:00:00"),
        }
        for i, (name, mt) in enumerate(times.items()):
            _build_synthetic(root / name, MAGIC_GGSQ, 4, list(range(1 + i, 3000 + i)))
            os.utime(root / name, (mt, mt))
        img = self.t / "disk.img"
        with open(img, "wb") as f:
            f.truncate(16 << 20)
        subprocess.run(
            ["mkfs.ext4", "-q", "-F", "-b", "4096", "-d", str(self.t / "root"), str(img)],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["debugfs", "-w", "-R", "rm /slots/gone.slot", str(img)],
            check=True,
            capture_output=True,
        )

        man = acquire(img, force_image=True)
        self.assertEqual(man["filesystem"]["items_with_times"], 2)
        self.assertIn("EXT4 at byte 0", man["filesystem"]["notes"][0])
        got = {it["fs_record"]["path"]: it for it in man["items"]}
        self.assertEqual(set(got), {"/slots/kept.slot", "/slots/gone.slot"})
        for name, mt in times.items():
            it = got[f"/slots/{name}"]
            self.assertEqual(it["discovered_via"], "carved")
            self.assertEqual(it["mtime"], mt)
            self.assertIsNotNone(it["ctime"])
            self.assertIsNotNone(it["atime"])
            self.assertEqual(it["fs_record"]["deleted"], name == "gone.slot")
        self.assertTrue(
            any("deleted file /slots/gone.slot" in n for n in got["/slots/gone.slot"]["notes"])
        )

    def test_image_without_a_file_system_leaves_carved_items_without_times(self):
        """Random bytes around a slot: carved as before, no file times, and a note why."""
        slot = self.t / "s.slot"
        _build_synthetic(slot, MAGIC_GGSQ, 4, list(range(1, 200)))
        img = self.t / "noise.bin"
        img.write_bytes(os.urandom(1 << 20) + slot.read_bytes() + os.urandom(4096))
        man = acquire(img, force_image=True)
        self.assertEqual(len(man["items"]), 1)
        self.assertIsNone(man["items"][0]["mtime"])
        self.assertEqual(man["filesystem"]["items_with_times"], 0)
        want = "no file system found" if HAVE_TSK else "pytsk3 is not installed"
        self.assertIn(want, man["filesystem"]["notes"][0])

    def test_apply_copies_the_record_whose_data_starts_at_the_carve_offset(self):
        rec = {
            "fs": "partition 2, NTFS",
            "path": "/Users/x/slots/a.bin",
            "inode": 41,
            "size": 9,
            "deleted": True,
            "mtime": 3.0,
            "ctime": 4.0,
            "atime": 5.0,
            "crtime": 2.0,
        }
        hit = EvidenceItem(
            id="carve-00000",
            kind="llama_slot",
            discovered_via="carved",
            source="d.img@4096",
            size=9,
            sha256="",
            offset=4096,
        )
        miss = EvidenceItem(
            id="carve-00001",
            kind="llama_slot",
            discovered_via="carved",
            source="d.img@9000",
            size=9,
            sha256="",
            offset=9000,
        )
        self.assertEqual(fsmeta.apply([hit, miss], {4096: rec}), 1)
        self.assertEqual((hit.crtime, hit.mtime, hit.ctime, hit.atime), (2.0, 3.0, 4.0, 5.0))
        self.assertEqual(hit.fs_record, rec)
        self.assertIn(
            "deleted file /Users/x/slots/a.bin (inode/MFT entry 41, partition 2, NTFS)",
            hit.notes[-1],
        )
        self.assertIsNone(miss.mtime)
        self.assertIsNone(miss.fs_record)


if __name__ == "__main__":
    unittest.main()
