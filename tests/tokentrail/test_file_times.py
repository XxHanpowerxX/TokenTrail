"""File times of evidence read in place: taken before any read, and labelled for the platform."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tokentrail import acquire
from tokentrail.extract import MAGIC_GGSQ, _build_synthetic


class StatTimes(unittest.TestCase):
    def test_windows_ctime_is_the_creation_time(self):
        st = SimpleNamespace(st_mtime=3.0, st_atime=4.0, st_ctime=1.0, st_birthtime=1.0)
        with mock.patch.object(acquire.os, "name", "nt"):
            self.assertEqual(acquire._stat_times(st), {"mtime": 3.0, "atime": 4.0, "crtime": 1.0})

    def test_windows_before_python_3_12_falls_back_to_st_ctime(self):
        st = SimpleNamespace(st_mtime=3.0, st_atime=4.0, st_ctime=1.0)
        with mock.patch.object(acquire.os, "name", "nt"):
            self.assertEqual(acquire._stat_times(st)["crtime"], 1.0)
            self.assertNotIn("ctime", acquire._stat_times(st))

    def test_elsewhere_ctime_is_the_metadata_change(self):
        st = SimpleNamespace(st_mtime=3.0, st_atime=4.0, st_ctime=5.0)
        with mock.patch.object(acquire.os, "name", "posix"):
            self.assertEqual(acquire._stat_times(st), {"mtime": 3.0, "atime": 4.0, "ctime": 5.0})
        st.st_birthtime = 1.0  # macOS
        with mock.patch.object(acquire.os, "name", "posix"):
            self.assertEqual(acquire._stat_times(st)["crtime"], 1.0)


class TimesBeforeRead(unittest.TestCase):
    def test_last_access_is_taken_before_the_tool_reads_the_file(self):
        """The recorded last access is the file's own, not this acquisition's read."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.slot"
            _build_synthetic(p, MAGIC_GGSQ, 4, list(range(1, 50)))
            os.utime(
                p, (1_000_000_000, 2_000_000_000)
            )  # last access before last change: any read updates it
            stats = []
            real_stat = Path.stat

            def spy(self, *a, **k):
                st = real_stat(self, *a, **k)
                if self == p:
                    stats.append(st.st_atime)
                return st

            real_read = acquire._read_head
            reads = []

            def read_spy(path, *a, **k):
                reads.append(len(stats))
                return real_read(path, *a, **k)

            with (
                mock.patch.object(Path, "stat", spy),
                mock.patch.object(acquire, "_read_head", read_spy),
            ):
                it = acquire.acquire_file(p, "fs-00000")
            self.assertEqual(reads, [1])  # one stat before the header is read
            self.assertEqual(it.atime, 1_000_000_000)


if __name__ == "__main__":
    unittest.main()
