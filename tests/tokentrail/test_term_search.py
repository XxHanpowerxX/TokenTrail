"""Tests for tokentrail.term_search: token positions and byte offsets of hits.

Covers transcripts, carved data and memory results, with and without a model, and the CLI.
"""

from __future__ import annotations

import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

# the repository root, when run as a script
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import recovery  # noqa: F401

from tokentrail.case import Case, write_json
from tokentrail.term_search import (
    TokenAlignment,
    main,
    search_carved_data,
    search_decoded_transcripts,
    search_terms,
)


class DummyModel:
    """Mock model with ChatML vocabulary for testing alignment."""

    def __init__(self):
        self.vocab = [
            "<|im_start|>",  # 0
            "<|im_end|>",  # 1
            "system",  # 2
            "user",  # 3
            "assistant",  # 4
            "Ċ",  # 5 (\n)
            "Hi",  # 6
            "Ġthere",  # 7 (" there")
            "Ok",  # 8
            "Ġsecret",  # 9 (" secret")
            "Ġpassword",  # 10 (" password")
        ]
        self.n_vocab = len(self.vocab)
        self.tok_id = {s: i for i, s in enumerate(self.vocab)}
        self.token_type = [3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1]


class TestTokenAlignment(unittest.TestCase):
    def setUp(self):
        self.model = DummyModel()

    def test_alignment_maps_char_to_token_position(self):
        # Tokens: [Hi (6),  there (7),  secret (9)]
        ids = [6, 7, 9]
        aligner = TokenAlignment(self.model, ids, start_pos=10)
        self.assertEqual(aligner.full_text, "Hi there secret")

        # "Hi": chars 0..2 -> pos 10
        pos, tid, piece = aligner.find_token_for_char(0)
        self.assertEqual((pos, tid, piece), (10, 6, "Hi"))

        # " there": chars 2..8 -> pos 11
        pos, tid, piece = aligner.find_token_for_char(3)
        self.assertEqual((pos, tid, piece), (11, 7, " there"))

        # " secret": chars 8..15 -> pos 12
        pos, tid, piece = aligner.find_token_for_char(9)
        self.assertEqual((pos, tid, piece), (12, 9, " secret"))

    def test_alignment_multi_token_span(self):
        ids = [6, 7, 9]
        aligner = TokenAlignment(self.model, ids, start_pos=5)
        # "Hi there" spans chars 0..8 -> tokens 5 and 6
        span = aligner.find_token_span_for_chars(0, 8)
        self.assertEqual(span, [5, 6])


class TestTranscriptSearch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.case_dir = self.root / "case01"
        self.case = Case(self.case_dir)
        self.case.create_if_missing("Examiner", "Test")
        self.model = DummyModel()

    def tearDown(self):
        self.tmp.cleanup()

    def test_search_decoded_transcript_exact_token_and_offset(self):
        # User turn at pos 6..12:
        # [im_start(0), user(3), \n(5), Hi(6), there(7), im_end(1)]
        tokens = [0, 2, 5, 6, 1, 5, 0, 3, 5, 6, 7, 1, 5, 0, 4, 5, 8, 1]
        manifest = {
            "ingest": "I01",
            "items": [
                {
                    "id": "I01-slot-00000",
                    "kind": "llama_slot",
                    "discovered_via": "carved",
                    "source": "evidence.raw@4096",
                    "container": str(self.root / "evidence.raw"),
                    "offset": 4096,
                    "carved_path": "ingest/I01/carved/00000.slot.bin",
                    "extraction": {
                        "tokens": tokens,
                        "tokens_offset": 4096 + 12,  # acquire stores it as a position in the image
                        "n_tokens": len(tokens),
                    },
                }
            ],
        }
        man_dir = self.case.root / "ingest" / "I01"
        man_dir.mkdir(parents=True)
        write_json(man_dir / "manifest.json", manifest)

        rec = {
            "item": "I01-slot-00000",
            "source": "evidence.raw@4096",
            "offset": 4096,
            "status": "ok",
            "shown": "e1",
            "e1": {
                "status": "ok",
                "turns": [
                    {
                        "role": "system",
                        "text": "Hi",
                        "start": 0,
                        "end": 5,
                        "closed": True,
                    },
                    {
                        "role": "user",
                        "text": "Hi there",
                        "start": 6,
                        "end": 12,
                        "closed": True,
                    },
                    {
                        "role": "assistant",
                        "text": "Ok",
                        "start": 13,
                        "end": 18,
                        "closed": True,
                    },
                ],
            },
        }
        rec_dir = self.case.root / "recovered"
        rec_dir.mkdir(parents=True)
        write_json(rec_dir / "I01-slot-00000.json", rec)

        hits = search_decoded_transcripts(self.case, ["there"], model=self.model)
        self.assertEqual(len(hits), 1)
        h = hits[0]

        # Token 10 is " there" (within user turn 6..12)
        self.assertEqual(h.token_pos, 10)
        self.assertEqual(h.token_id, 7)
        self.assertEqual(h.role, "user")
        self.assertEqual(h.source_file, str(self.root / "evidence.raw"))

        # slot at 4096, tokens[] 12 bytes into it, token 10
        expected_offset = 4096 + 12 + 10 * 4
        self.assertEqual(h.file_offset, expected_offset)
        self.assertIn("there", h.context)

    def test_search_decoded_transcript_proportional_fallback(self):
        rec = {
            "item": "slot-no-model",
            "source": "slot.bin",
            "offset": 0,
            "status": "ok",
            "shown": "transcript",
            "turns": [
                {
                    "role": "user",
                    "text": "find the secret key",
                    "start": 10,
                    "end": 20,
                    "closed": True,
                }
            ],
        }
        rec_dir = self.case.root / "recovered"
        rec_dir.mkdir(parents=True, exist_ok=True)
        write_json(rec_dir / "slot-no-model.json", rec)

        hits = search_decoded_transcripts(self.case, ["secret"], model=None)
        self.assertEqual(len(hits), 1)
        h = hits[0]
        # Should map proportionally between 10 and 20
        self.assertGreaterEqual(h.token_pos, 10)
        self.assertLessEqual(h.token_pos, 20)
        self.assertEqual(h.role, "user")

    def test_search_memory_result_names_the_image(self):
        turns = [{"role": "user", "text": "the secret plan", "start": 0, "end": 3}]
        write_json(
            self.case.root / "memory" / "I02.json",
            {
                "ingest": "I02",
                "input": "E:/ram.raw",
                "status": "ok",
                "e2_sessions": [{"id": "mem-kv-00000", "offset": 64, "turns": turns}],
            },
        )
        hits = search_decoded_transcripts(self.case, ["secret"], model=None)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].item, "I02-mem-kv-00000")
        self.assertEqual(hits[0].source_file, "E:/ram.raw")


class TestCarvedDataSearch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.case_dir = self.root / "case02"
        self.case = Case(self.case_dir)
        self.case.create_if_missing("Examiner", "Test")
        self.model = DummyModel()

    def tearDown(self):
        self.tmp.cleanup()

    def test_search_carved_slot_file_and_tokens(self):
        carved_dir = self.case.root / "ingest" / "I01" / "carved"
        carved_dir.mkdir(parents=True)
        slot_file = carved_dir / "00000.slot.bin"

        # Slot: magic, version, n_tokens, tokens: [Hi(6), there(7), password(10)]
        token_words = [6, 7, 10]
        with open(slot_file, "wb") as f:
            f.write(struct.pack("<III", 0x67677371, 4, len(token_words)))
            f.write(struct.pack(f"<{len(token_words)}i", *token_words))
            f.write(b"EXTRA_DEBUG_DATA_WITH_PASSWD")

        manifest = {
            "ingest": "I01",
            "items": [
                {
                    "id": "I01-carve-00000",
                    "kind": "llama_slot",
                    "discovered_via": "carved",
                    "source": "mem.raw@8192",
                    "container": str(self.root / "mem.raw"),
                    "offset": 8192,
                    "carved_path": "ingest/I01/carved/00000.slot.bin",
                    "extraction": {
                        "tokens": token_words,
                        "tokens_offset": 8192 + 12,  # a position in mem.raw, as acquire stores it
                        "n_tokens": len(token_words),
                    },
                }
            ],
        }
        write_json(self.case.root / "ingest" / "I01" / "manifest.json", manifest)

        hits = search_carved_data(self.case, ["password"], model=self.model)
        self.assertGreaterEqual(len(hits), 1)

        token_hits = [h for h in hits if h.method == "carved_slot_tokens"]
        self.assertEqual(len(token_hits), 1)
        th = token_hits[0]
        self.assertEqual(th.token_pos, 2)  # 3rd token (pos 2)
        self.assertEqual(th.token_id, 10)  # " password"
        self.assertEqual(th.source_file, str(self.root / "mem.raw"))
        # Offset: container_offset(8192) + tokens_offset(12) + 2*4 = 8212
        self.assertEqual(th.file_offset, 8192 + 12 + 2 * 4)

    def test_search_carved_token_array(self):
        tokens = [6, 7, 9, 10]
        manifest = {
            "ingest": "I01",
            "items": [
                {
                    "id": "I01-token-run-01",
                    "kind": "llama_token_array",
                    "discovered_via": "memory-scan",
                    "source": "mem.dmp@16384",
                    "container": str(self.root / "mem.dmp"),
                    "offset": 16384,
                    "extraction": {
                        "tokens": tokens,
                        "width": 4,
                        "stride": 1,
                        "n_tokens": len(tokens),
                    },
                }
            ],
        }
        man_dir = self.case.root / "ingest" / "I01"
        man_dir.mkdir(parents=True, exist_ok=True)
        write_json(man_dir / "manifest.json", manifest)

        hits = search_carved_data(self.case, ["secret"], model=self.model)
        self.assertEqual(len(hits), 1)
        h = hits[0]
        self.assertEqual(h.token_pos, 2)  # pos 2 is " secret"
        self.assertEqual(h.token_id, 9)
        self.assertEqual(h.file_offset, 16384 + 2 * 4)
        self.assertEqual(h.source_file, str(self.root / "mem.dmp"))

    def test_search_carved_text_run(self):
        manifest = {
            "ingest": "I01",
            "items": [
                {
                    "id": "I01-chat-01",
                    "kind": "carved_text",
                    "discovered_via": "carved",
                    "source": "disk.raw@20480",
                    "container": str(self.root / "disk.raw"),
                    "offset": 20480,
                    "extraction": {
                        "preview": "User: Where is the secret key stored?",
                    },
                }
            ],
        }
        man_dir = self.case.root / "ingest" / "I01"
        man_dir.mkdir(parents=True, exist_ok=True)
        write_json(man_dir / "manifest.json", manifest)

        hits = search_carved_data(self.case, ["secret"], model=None)
        self.assertEqual(len(hits), 1)
        h = hits[0]
        self.assertEqual(h.source_file, str(self.root / "disk.raw"))
        self.assertEqual(h.file_offset, 20480 + 19)  # "secret" starts at index 19


class TestUnifiedSearchAndCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.case_dir = self.root / "case03"
        self.case = Case(self.case_dir)
        self.case.create_if_missing("Examiner", "Test")

        rec = {
            "item": "I01-slot-001",
            "source": "evidence.img@1000",
            "offset": 1000,
            "status": "ok",
            "shown": "e1",
            "turns": [
                {
                    "role": "user",
                    "text": "transfer confidential files",
                    "start": 5,
                    "end": 15,
                    "closed": True,
                }
            ],
        }
        rec_dir = self.case.root / "recovered"
        rec_dir.mkdir(parents=True)
        write_json(rec_dir / "I01-slot-001.json", rec)

    def tearDown(self):
        self.tmp.cleanup()

    def test_search_terms_unified(self):
        res = search_terms(self.case, ["confidential", "transfer"])
        self.assertEqual(res["total_hits"], 2)
        self.assertEqual(len(res["hits_by_term"]["confidential"]), 1)
        self.assertEqual(len(res["hits_by_term"]["transfer"]), 1)
        self.assertEqual(res["transcript_hits_count"], 2)

    def test_case_sensitivity(self):
        res_ci = search_terms(self.case, ["CONFIDENTIAL"], case_sensitive=False)
        self.assertEqual(res_ci["total_hits"], 1)

        res_cs = search_terms(self.case, ["CONFIDENTIAL"], case_sensitive=True)
        self.assertEqual(res_cs["total_hits"], 0)

    def test_cli_execution_with_json_output(self):
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            code = main(
                [
                    "--case",
                    str(self.case.root),
                    "--terms",
                    "confidential",
                    "--json",
                ]
            )
        self.assertEqual(code, 0)
        parsed = json.loads(out.getvalue())
        self.assertEqual(parsed["total_hits"], 1)
        self.assertEqual(parsed["all_hits"][0]["term"], "confidential")

    def test_tokentrail_cli_search_subcommand(self):
        from tokentrail.cli import main as cli_main

        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            code = cli_main(
                [
                    "search",
                    "--case",
                    str(self.case.root),
                    "--terms",
                    "confidential",
                    "--json",
                ]
            )
        self.assertEqual(code, 0)
        parsed = json.loads(out.getvalue())
        self.assertEqual(parsed["total_hits"], 1)
        self.assertEqual(parsed["all_hits"][0]["term"], "confidential")


if __name__ == "__main__":
    unittest.main()
