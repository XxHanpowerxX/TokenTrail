"""Times for memory images: capture time from .dmp headers, and times written near chats."""

import os
import struct
import tempfile
import unittest
from pathlib import Path

from tokentrail import memtimes
from tokentrail.acquire import EvidenceItem, acquire

CAP = 1794564000  # 13 Nov 2026 10:00:00 UTC
CHAT = (
    b"<|im_start|>user\nWhat is a good way to store my locker code safely?<|im_end|>\n"
    b"<|im_start|>assistant\nUse a password manager.<|im_end|>"
)


def minidump(cap: int, started: int, pid: int, exe: str) -> bytes:
    """A minidump header with a misc-info stream (pid, start time) and a one-module list."""
    name = exe.encode("utf-16-le")
    dir_rva, misc_rva = 32, 56
    mod_rva = misc_rva + 24
    name_rva = mod_rva + 4 + 108
    buf = bytearray(4096)
    struct.pack_into("<4sIIIIIQ", buf, 0, b"MDMP", 0xA793, 2, dir_rva, 0, cap, 0)
    struct.pack_into("<III", buf, dir_rva, 15, 24, misc_rva)
    struct.pack_into("<III", buf, dir_rva + 12, 4, 4 + 108, mod_rva)
    struct.pack_into("<IIIIII", buf, misc_rva, 24, 3, pid, started, 0, 0)
    struct.pack_into("<I", buf, mod_rva, 1)
    struct.pack_into("<I", buf, mod_rva + 4 + 20, name_rva)
    struct.pack_into("<I", buf, name_rva, len(name))
    buf[name_rva + 4 : name_rva + 4 + len(name)] = name
    return bytes(buf)


class MemoryTimes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.t = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name: str, data: bytes) -> Path:
        p = self.t / name
        p.write_bytes(data)
        return p

    def test_minidump_header_gives_capture_process_and_start(self):
        p = self.write(
            "o.dmp", minidump(CAP, CAP - 3600, 4242, "C:\\Program Files\\Ollama\\ollama.exe")
        )
        info = memtimes.capture_info(p)
        self.assertEqual(info["captured"], CAP)
        self.assertEqual(info["source"], "minidump header")
        self.assertEqual(info["process"], "ollama.exe")
        self.assertEqual(info["process_id"], 4242)
        self.assertEqual(info["process_started"], CAP - 3600)

    def test_crash_dump_header_gives_system_time(self):
        buf = bytearray(0x2000)
        buf[:8] = b"PAGEDU64"
        struct.pack_into("<Q", buf, 0xFA8, CAP * 10_000_000 + memtimes.FILETIME_EPOCH)
        info = memtimes.capture_info(self.write("m.dmp", bytes(buf)))
        self.assertEqual((info["captured"], info["source"]), (CAP, "crash dump header"))

    def test_raw_capture_uses_file_time_unless_the_examiner_gives_one(self):
        p = self.write("ram.raw", os.urandom(4096))
        os.utime(p, (CAP + 60, CAP + 60))
        info = memtimes.capture_info(p)
        self.assertEqual(info["captured"], CAP + 60)
        self.assertTrue(info["source"].startswith("dump file modified time"))
        info = memtimes.capture_info(p, captured=CAP)
        self.assertEqual((info["captured"], info["source"]), (CAP, "given by the examiner"))

    def test_times_near_a_chat_ascii_and_utf16_nearest_first_implausible_dropped(self):
        reply = (
            b"HTTP/1.1 200 OK\r\nDate: Fri, 13 Nov 2026 09:58:11 GMT\r\n\r\n"
            b'{"model":"qwen","created_at":"2026-11-13T09:58:09.123456789Z","done":true}'
        )
        api = b'{"object":"chat.completion","created":1794563890,"choices":[]}'
        utf16 = '"createdAt":1794563000000,'.encode("utf-16-le")
        data = (
            os.urandom(5000)
            + reply
            + os.urandom(3000)
            + CHAT
            + os.urandom(500)
            + api
            + b'"created":1300000000'
            + os.urandom(1001)
            + utf16
            + os.urandom(5000)
        )
        p = self.write("ram.raw", data)
        off = data.index(CHAT)
        it = EvidenceItem(
            id="mem-txt-00000",
            kind="chat_text",
            discovered_via="memory-scan",
            source="ram.raw@0",
            size=len(CHAT),
            sha256="",
            offset=off,
        )
        self.assertEqual(memtimes.content_times(p, [it], latest=CAP + 86400), 1)
        got = [(x["what"], x["time"]) for x in it.memory_times]
        self.assertEqual(got[0], ('"created" (API reply)', 1794563890))
        self.assertIn('"createdAt" (LM Studio)', [w for w, _ in got])  # UTF-16
        self.assertEqual(len(got), memtimes.MAX_PER_ITEM)
        self.assertNotIn(1300000000, [t for _, t in got])  # 2011: before 2015, dropped
        self.assertEqual(
            sorted(x["distance"] for x in it.memory_times), [x["distance"] for x in it.memory_times]
        )
        self.assertIn("not verified", it.notes[-1])

    def test_memory_ingest_records_capture_and_times_in_the_manifest(self):
        data = (
            minidump(CAP, CAP - 3600, 7, "llama-server.exe")
            + os.urandom(20000)
            + CHAT
            + b'{"created":1794563890}'
            + os.urandom(20000)
        )
        man = acquire(self.write("l.dmp", data), force_image=True, mem_scan=True)
        self.assertEqual(man["capture"]["captured"], CAP)
        self.assertEqual(man["capture"]["process"], "llama-server.exe")
        self.assertEqual(man["capture"]["items_with_times"], 1)
        chat = next(it for it in man["items"] if it["kind"] == "chat_text")
        self.assertEqual(chat["memory_times"][0]["time"], 1794563890)

    def test_report_lists_one_reply_once_with_the_nearest_chat_and_the_others(self):
        from tokentrail.report_html import _memory_time_rows

        x = {
            "time": 1794563890,
            "what": '"created" (API reply)',
            "offset": 5000,
            "text": '"created":1794563890',
        }
        y = {"time": 1794563000, "what": '"createdAt" (LM Studio)', "offset": 80, "text": "x"}
        near = {
            ("o.dmp", 5000, 1794563890): (
                x,
                [
                    (4360, "I01-mem-txt-00002"),
                    (762, "I01-mem-txt-00000"),
                    (1816, "I01-mem-txt-00001"),
                ],
            ),
            ("o.dmp", 80, 1794563000): (y, [(0, "I01-mem-tok-00000")]),
        }
        rows = sorted(_memory_time_rows(near))
        self.assertEqual(len(rows), 2)
        self.assertEqual(
            rows[1][:3], (1794563890, "I01-mem-txt-00000", 'o.dmp@5000: "created":1794563890')
        )
        self.assertEqual(
            rows[1][3],
            'Reply time ("created"), found 762 bytes from this chat in memory; also near '
            "2 other chats (I01-mem-txt-00001, I01-mem-txt-00002), not verified",
        )
        self.assertEqual(
            rows[0][3],
            'LM Studio message time ("createdAt"), found inside this chat in memory, '
            "not verified",
        )


if __name__ == "__main__":
    unittest.main()
