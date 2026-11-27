"""Keyword search: the token and byte of a transcript hit, and the search command."""

import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import recovery  # noqa: F401  (puts poc/src on sys.path)

from tokentrail import extract
from tokentrail.case import Case, write_json
from tokentrail.cli import ingest, main
from tokentrail.search import search


class Vocab:
    """A tiny gpt2-style vocabulary (Ġ is a space); 3 = CONTROL, 1 = NORMAL."""

    vocab = ["<|im_start|>", "<|im_end|>", "user", "Hi", "Ġthere", "Ġpassword"]
    token_type = [3, 3, 1, 1, 1, 1]
    n_vocab = len(vocab)


class TranscriptHits(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.case = Case(self.root / "case")
        self.tokens = tokens = [0, 2, 3, 4, 5, 1]  # <|im_start|>user Hi there password<|im_end|>
        slot = self.root / "slot.bin"
        extract._build_synthetic_ext(slot, 4, tokens, kv_blob=extract._build_kv_section(6))
        self.image = b"\0" * 4096 + slot.read_bytes() + b"\0" * 512
        (self.root / "disk.img").write_bytes(self.image)
        (self.root / "model.gguf").write_bytes(b"")  # read through the mocked tt_common.Model
        man = ingest(self.root / "disk.img", self.case, image=True, first_name="A")
        self.item = next(it for it in man["items"] if it["kind"] == "llama_slot")

    def recovered(self, text: str):
        turn = {"role": "user", "text": text, "start": 0, "end": 6}
        rec = {
            "item": self.item["id"],
            "offset": self.item["offset"],
            "status": "ok",
            "shown": "e1",
            "e1": {"status": "ok", "turns": [turn]},
            "model": {"path": str(self.root / "model.gguf")},
        }
        write_json(self.case.root / "recovered" / f"{self.item['id']}.json", rec)

    def test_hit_names_the_token_and_its_byte_in_the_image(self):
        self.recovered("Hi there password")
        with mock.patch("tt_common.Model", return_value=Vocab()):
            hits = search(self.case, ["password", "there"])["hits"]
        self.assertEqual(
            [(h["keyword"], h["token"]) for h in hits], [("password", 4), ("there", 3)]
        )
        for h in hits:  # the ID stored at that byte of the image is the token found
            self.assertEqual(
                struct.unpack_from("<i", self.image, h["offset"])[0], self.tokens[h["token"]]
            )
            self.assertEqual(Path(h["file"]), (self.root / "disk.img").resolve())  # 8.3 temp paths

    def test_no_token_is_guessed_when_the_text_does_not_match_the_tokens(self):
        self.recovered("Hi there passwords")  # not what the tokens decode to
        with mock.patch("tt_common.Model", return_value=Vocab()):
            (h,) = search(self.case, ["passwords"])["hits"]
        self.assertEqual((h["token"], h["offset"]), (None, None))
        self.assertEqual(h["message"], 0)

    def test_search_command_saves_and_logs_and_can_match_case(self):
        self.recovered("Hi there password")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(
                [
                    "search",
                    "--case",
                    str(self.case.root),
                    "-k",
                    "PASSWORD",
                    "--case-sensitive",
                    "--json",
                ]
            )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())["counts"], {"PASSWORD": 0})
        self.assertEqual(self.case.actions()[-1]["action"], "search")
        self.assertTrue((self.case.root / "search.json").exists())
        with contextlib.redirect_stdout(io.StringIO()) as out:
            main(["search", "--case", str(self.case.root), "-k", "PASSWORD"])
        self.assertIn("1 hit(s): PASSWORD 1", out.getvalue())


if __name__ == "__main__":
    unittest.main()
