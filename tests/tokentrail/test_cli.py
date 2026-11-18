"""ingest -> recover (E1) -> report on synthetic evidence and a tiny Qwen3-shaped GGUF."""

import contextlib
import gc
import hashlib
import json
import os
import re
import io
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from unittest import mock

from tokentrail import case as case_mod
from tokentrail import extract, menu, report_html, tokens
from tokentrail.case import Case
from tokentrail.cli import main

# ChatML vocabulary: ids 0, 1 are control tokens; "Ċ" is "\n" in byte-level BPE
VOCAB = ["<|im_start|>", "<|im_end|>", "system", "user", "assistant", "Ċ", "Hi", "Ġthere", "Ok"]
TYPES = [3, 3, 1, 1, 1, 1, 1, 1, 1]
S, E, NL = 0, 1, 5
CONV = [S, 2, NL, 6, E, NL, S, 3, NL, 6, 7, E, NL, S, 4, NL, 8, E]  # system, user, assistant


def write_gguf(path: Path, arch="qwen3", vocab=VOCAB, types=TYPES, tokenizer="gpt2") -> None:
    import gguf

    w = gguf.GGUFWriter(str(path), arch)
    w.add_block_count(1)
    w.add_embedding_length(8)
    w.add_head_count(2)
    w.add_head_count_kv(1)
    w.add_key_length(4)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(1e6)
    w.add_tokenizer_model(tokenizer)
    w.add_token_list(vocab)
    w.add_token_types(types)
    w.add_tensor("token_embd.weight", np.ones((len(vocab), 8), np.float32))
    w.add_tensor("blk.0.attn_k.weight", np.ones((4, 8), np.float32))
    w.add_tensor("blk.0.attn_v.weight", np.ones((4, 8), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def server_words(ids: list[int]) -> list[int]:
    """llama-server's packed token list: -1, version 1, n, ids, n_media 0."""
    return [-1, 1, len(ids), *ids, 0]


def run(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(list(argv))
    return code, out.getvalue()


class Tokens(unittest.TestCase):
    def test_plain_and_packed(self):
        self.assertEqual(tokens.unpack([5, 6])["ids"], [5, 6])
        tk = tokens.unpack(server_words([7, 8, 9]))
        self.assertEqual((tk["format"], tk["ids"]), ("server_tokens_v1", [7, 8, 9]))
        with self.assertRaises(ValueError):
            tokens.unpack([-1, 1, 50, 3])


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.ev, self.case = t / "evidence", t / "case"
        self.ev.mkdir()
        self.slot = self.ev / "c1.slot"
        extract._build_synthetic(self.slot, extract.MAGIC_GGSQ, 4, server_words(CONV))
        (self.ev / "chat.sqlite").write_bytes(b"SQLite format 3\x00" + b"\x00" * 100)
        write_gguf(self.ev / "model.gguf")

    def tearDown(self):
        self.tmp.cleanup()

    def ingest(self, *extra):
        code, _ = run(
            "ingest",
            *extra,
            "--case",
            str(self.case),
            "--first-name",
            "Ada",
            "--last-name",
            "Lovelace",
        )
        self.assertEqual(code, 0)

    def ingest_files(self, *names):
        """Ingest evidence files one by one (folders are not ingested)."""
        for n in names:
            self.ingest(str(self.ev / n))

    def test_ingest_records_hashes_and_unpacks_server_tokens(self):
        self.ingest_files("c1.slot", "chat.sqlite", "model.gguf")
        items = {it["kind"]: it for it in Case(self.case).items()}
        self.assertEqual(set(items), {"llama_slot", "sqlite_db", "gguf_model"})
        slot = items["llama_slot"]
        self.assertTrue(slot["id"].startswith("I01-"))
        self.assertEqual(slot["sha256"], extract.sha256_file(self.slot))
        self.assertEqual(slot["extraction"]["token_format"], "server_tokens_v1")
        self.assertEqual(slot["extraction"]["n_tokens"], len(CONV))
        self.assertIsNone(items["sqlite_db"]["collected_path"])  # hashed in place, not copied
        self.assertEqual(list(self.case.glob("ingest/*/carved/*")), [])

    def test_recover_e1_transcript_starts_with_system_and_report_is_written(self):
        self.ingest_files("c1.slot", "model.gguf")
        code, _ = run("recover", "--case", str(self.case))  # model picked from the ingested GGUF
        self.assertEqual(code, 0)
        res = Case(self.case).recovered()[0]
        self.assertEqual((res["status"], res["shown"], res["e1"]["status"]), ("ok", "e1", "ok"))
        self.assertEqual(res["e2"]["status"], "failed")  # this synthetic slot has no real KV cache
        self.assertEqual(res["model"]["check"]["label"], "not checked")  # nor a layout to check
        self.assertEqual([t["role"] for t in res["turns"]], ["system", "user", "assistant"])
        self.assertTrue(res["text"].startswith("--- SYSTEM"))
        self.assertEqual(res["turns"][1]["text"], "Hi there")
        self.assertEqual(run("report", "--case", str(self.case))[0], 0)
        self.assertEqual(
            [x["action"] for x in Case(self.case).actions()],
            ["case_created", "ingest", "ingest", "recover", "report"],
        )
        page = (self.case / "case.html").read_text(encoding="utf-8")
        for s in (
            "Ada Lovelace",
            "Case <b>case</b>",
            "Fully reconstructed conversations",
            "Hi there",
            "hash chain is unbroken",
            "not changed between acquisition",
        ):
            self.assertIn(s, page)
        self.assertEqual(
            sorted(p.name for p in self.case.iterdir() if p.is_file()),
            ["actions.jsonl", "case.html", "case.json"],
        )

    def test_changed_evidence_fails_the_hash_check(self):
        self.ingest_files("c1.slot")
        with open(self.slot, "ab") as f:
            f.write(b"x")
        code, _ = run("recover", "--case", str(self.case), "--model", str(self.ev / "model.gguf"))
        self.assertEqual(code, 1)
        res = Case(self.case).recovered()[0]
        self.assertFalse(res["hash_verified"])
        self.assertIn("evidence changed", res["error"])

    def test_carved_slot_from_an_image_is_recovered(self):
        img = self.case.parent / "mem.raw"
        img.write_bytes(b"\x00" * 100 + self.slot.read_bytes() + b"\xff" * 50)
        self.ingest(str(img))
        man = Case(self.case).manifests()[0]
        self.assertEqual((man["mode"], man["input_unchanged"]), ("image-carve", True))
        code, _ = run("recover", "--case", str(self.case), "--model", str(self.ev / "model.gguf"))
        self.assertEqual(code, 0)
        res = Case(self.case).recovered()[0]
        self.assertEqual((res["discovered_via"], res["offset"]), ("carved", 100))
        self.assertEqual(res["turns"][2]["text"], "Ok")

    def test_edited_action_log_breaks_the_chain(self):
        self.ingest_files("c1.slot")
        self.ingest(str(self.slot))
        log = self.case / "actions.jsonl"
        lines = log.read_text(encoding="utf-8").splitlines()
        lines[1] = lines[1].replace('"ingest"', '"ingestX"', 1)
        log.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.assertEqual(Case(self.case).verify_log(), (False, 3))

    def test_a_missing_manifest_or_log_is_flagged_not_skipped_or_a_crash(self):
        self.ingest_files("c1.slot")
        (self.case / "ingest" / "I01" / "manifest.json").unlink()
        self.assertEqual(run("report", "--case", str(self.case))[0], 0)
        self.assertIn(
            "I01: manifest missing", (self.case / "case.html").read_text(encoding="utf-8")
        )
        (self.case / "actions.jsonl").unlink()
        self.assertEqual(run("report", "--case", str(self.case))[0], 0)
        self.assertIn(
            "activity log is missing", (self.case / "case.html").read_text(encoding="utf-8")
        )

    def test_raw_search_skips_model_files_and_a_removed_ingest_label_is_not_reused(self):
        from tokentrail.search import evidence_files

        self.ingest_files("c1.slot", "model.gguf")
        names = [Path(p).name for p in evidence_files(Case(self.case))]
        self.assertIn("c1.slot", names)
        self.assertNotIn("model.gguf", names)
        self.ingest(str(self.slot))
        shutil.rmtree(self.case / "ingest" / "I01")
        self.ingest(str(self.slot))
        self.assertTrue((self.case / "ingest" / "I04" / "manifest.json").exists())

    def test_ingest_without_case_opens_the_next_numbered_case(self):
        cases = self.case.parent / "cases"
        with mock.patch.object(case_mod, "CASES", cases):
            for _ in range(2):
                self.assertEqual(run("ingest", str(self.slot))[0], 0)
            self.assertEqual(sorted(p.name for p in cases.iterdir()), ["case01", "case02"])
            self.assertEqual(run("report", "--case", "case02")[0], 0)  # a bare name is under CASES
            self.assertTrue((cases / "case02" / "case02.html").exists())
            self.assertEqual(Case(cases / "case01").meta()["case_id"], "case01")

    def test_two_saves_of_one_chat_merge_into_one_conversation(self):
        longer = CONV + [NL, S, 3, NL, 7, E]
        extract._build_synthetic(
            self.ev / "c1_later.slot", extract.MAGIC_GGSQ, 4, server_words(longer)
        )
        self.ingest_files("c1.slot", "c1_later.slot", "model.gguf")
        self.assertEqual(run("recover", "--case", str(self.case))[0], 0)
        convs = report_html.merge(Case(self.case).recovered())
        self.assertEqual(len(convs), 1)
        self.assertEqual(len(convs[0]["turns"]), 4)
        self.assertEqual([len(x) for x in convs[0]["per_turn"]], [2, 2, 2, 1])

    def test_markers_become_readable_highlights(self):
        out = report_html._text(
            "a ⟦AMBIGUOUS pos 3: Ġbank|Ġbanks +2 more⟧ <b> ⟦DUPLICATE pos 4: 1 of 5 tokens, group 1⟧"
        )
        self.assertIn("[Ġbank / Ġbanks?]", out)
        self.assertIn("+2 other possibilities", out)
        self.assertIn("[unreadable word]", out)
        self.assertIn("&lt;b&gt;", out)

    def test_menu_ingest_assigns_a_case_number_and_records_the_examiner(self):
        cases = self.case.parent / "cases"
        answers = iter(["1", "1", str(self.slot), "Ada", "Lovelace", "", "0"])
        with (
            mock.patch.object(case_mod, "CASES", cases),
            mock.patch("builtins.input", lambda _: next(answers)),
        ):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(menu.run(), 0)
        meta = Case(cases / "case01").meta()
        self.assertEqual(
            (meta["examiner_first_name"], meta["examiner_last_name"]), ("Ada", "Lovelace")
        )
        self.assertIn(f"SHA-256:   {extract.sha256_file(self.slot)}", out.getvalue())

    def menu(self, answers, cases):
        """Run the menu with these answers, cases under `cases`; return what it printed."""
        it = iter(answers)
        with (
            mock.patch.object(case_mod, "CASES", cases),
            mock.patch("builtins.input", lambda _: next(it)),
            mock.patch("webbrowser.open"),
        ):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(menu.run(), 0)
        return out.getvalue()

    def test_menu_shows_the_formats_each_evidence_type_accepts(self):
        out = self.menu(["1", "0", "0"], self.case.parent / "cases")
        for s in (
            "Session file: .bin",
            "Disk image: .img, .dd, .raw",
            "Memory image: .raw, .mem, .dmp",
        ):
            self.assertIn(s, out)

    def test_menu_recover_asks_straight_for_the_model_path(self):
        cases = self.case.parent / "cases"
        self.menu(["1", "1", str(self.slot), "Ada", "Lovelace", "", "0"], cases)
        out = self.menu(["2", "1", str(self.ev / "model.gguf"), "0"], cases)
        self.assertNotIn("Which model file(s) should be checked", out)
        self.assertIn("1 of 1 session(s) / memory image(s) recovered", out)

    def test_menu_lists_cases_and_deletes_one_after_confirmation(self):
        cases = self.case.parent / "cases"
        self.menu(["1", "1", str(self.slot), "Ada", "Lovelace", "", "0"], cases)
        self.menu(["1", "1", str(self.slot), "Ada", "Lovelace", "", "0"], cases)
        out = self.menu(["4", "1", "2", "wrong", "0", "0"], cases)  # wrong name: not deleted
        self.assertIn("case01  |  Ada Lovelace", out)
        self.assertIn("Not deleted.", out)
        self.assertTrue((cases / "case01").exists())
        out = self.menu(["4", "1", "2", "case01", "0", "0"], cases)
        self.assertIn("Deleted case01", out)
        self.assertEqual(sorted(p.name for p in cases.iterdir() if p.is_dir()), ["case02"])
        rec = json.loads((cases / "deleted_cases.jsonl").read_text(encoding="utf-8"))
        self.assertEqual((rec["case_id"], rec["examiner"]), ("case01", "Ada Lovelace"))
        self.assertEqual(rec["evidence"][0]["sha256"], extract.sha256_file(self.slot))
        self.assertTrue(self.slot.exists())  # the evidence is never touched

    def fake_memkv(self, dump, model, **kw):
        """tokentrail.memkv.analyze_memory stand-in: one E2 conversation and one E1 word list."""
        turns = [
            {"role": "user", "text": "where is the vault key", "start": 0, "end": 5, "closed": True}
        ]
        text = "--- USER  (tokens 0..5)\nwhere is the vault key"
        found = {
            "kv_v_sessions": 1,
            "kv_v_blocks": 1,
            "kv_v_blocks_total": 1,
            "kv_v_cells": 5,
            "token_runs": 1,
            "token_runs_failed": 0,
            "chat_text_fragments": 1,
            "headered_slots": 0,
        }
        return {
            "dump": {"path": str(dump), "size": 1, "sha256": "x"},
            "model": {"path": str(model), "sha256": "m" * 64, "fingerprint": {}},
            "layouts_checked": ["F16"],
            "found": found,
            "not_found": ["No headered llama.cpp slot/session artifacts (ggsq/ggsn) found."],
            "e2_sessions": [
                {
                    "id": "mem-kv-00000",
                    "status": "ok",
                    "offset": 4096,
                    "end_offset": 5000,
                    "cache_type": "F16",
                    "n_rot_v": 0,
                    "verdicts": {"confident": 5},
                    "cells_read": 5,
                    "blocks": [{}],
                    "gaps": [],
                    "copies": [],
                    "median_v_gap": 1e-5,
                    "turns": turns,
                    "text": text,
                }
            ],
            "e1_token_runs": [
                {
                    "id": "mem-tok-00000",
                    "status": "ok",
                    "offset": 9000,
                    "end_offset": 9020,
                    "token_format": "raw_int32",
                    "n_tokens": 5,
                    "copies": [],
                    "turns": turns,
                    "text": text,
                }
            ],
            "chat_texts": [
                {
                    "offset": 100,
                    "end": 140,
                    "encoding": "utf-8",
                    "chars": 40,
                    "preview": '{"role":"user","content":"vault"}',
                    "copies": 0,
                }
            ],
            "headered_slots": [],
            "cross_check": [
                {
                    "e2_session": "mem-kv-00000",
                    "e1_session": "mem-tok-00000",
                    "match": "exact_turns",
                }
            ],
        }

    def test_memory_image_is_scanned_by_memkv_at_recover_and_reported(self):
        ram = self.ev / "ram.raw"
        ram.write_bytes(b"\x00" * 4096 + b"\x11" * 4096)
        self.ingest("--memory", str(ram))
        man = Case(self.case).manifests()[0]
        self.assertEqual(man["evidence_type"], "memory image")
        self.assertIn("memory-scan", man["mode"])
        with mock.patch("tokentrail.memkv.analyze_memory", self.fake_memkv):
            code, out = run(
                "recover", "--case", str(self.case), "--model", str(self.ev / "model.gguf")
            )
        self.assertEqual(code, 0)  # no slot file, but the memory image is recovered
        self.assertIn("I01-memory", out)
        res = Case(self.case).memory_results()[0]
        self.assertEqual((res["status"], res["hash_verified"]), ("ok", True))
        self.assertEqual(res["found"]["kv_v_sessions"], 1)
        self.assertTrue((self.case / "memory" / "I01-mem-kv-00000.txt").exists())
        self.assertEqual(run("report", "--case", str(self.case), "-k", "vault")[0], 0)
        page = (self.case / "case.html").read_text(encoding="utf-8")
        for s in (
            "Recovered from memory images",
            "mem-kv-00000: E2",
            "I01-mem-tok-00000 (RAM, byte 0x2328)",
            "where is the vault key",
            "1 conversation(s) rebuilt",
            "I01-mem-kv-00000",
        ):
            self.assertIn(s, page)

    def test_word_lists_from_ram_become_conversations_and_the_rest_is_shown_as_found(self):
        def turn(role, text):
            return {"role": role, "text": text, "start": 0, "end": 1, "closed": True}

        chat = [
            turn("system", "You are a careful assistant."),
            turn("user", "Is invoice INV-9 real?"),
            turn("assistant", "Call the supplier on a known number."),
        ]

        def fake(dump, model, **kw):
            res = self.fake_memkv(dump, model)
            res["e2_sessions"] = []
            res["e1_token_runs"] = [
                {
                    "id": "mem-tok-00000",
                    "status": "ok",
                    "offset": 100,
                    "end_offset": 200,
                    "token_format": "raw_int32",
                    "n_tokens": 80,
                    "copies": [],
                    "turns": chat,
                    "text": "full chat",
                },
                {
                    "id": "mem-tok-00001",
                    "status": "ok",
                    "offset": 900,
                    "end_offset": 960,
                    "token_format": "raw_int32",
                    "n_tokens": 30,
                    "copies": [],
                    "turns": [turn(None, "<|im_end|>")] + chat[:2],
                    "text": "copy",
                },  # a later copy
                {
                    "id": "mem-tok-00002",
                    "status": "ok",
                    "offset": 5000,
                    "end_offset": 5040,
                    "token_format": "raw_int32",
                    "n_tokens": 10,
                    "copies": [],
                    "turns": [turn(None, "ыш flipped_error Muslim")],
                    "text": "ыш flipped_error Muslim",
                },
            ]
            return res

        ram = self.ev / "ram.raw"
        ram.write_bytes(b"\x00" * 4096)
        self.ingest("--memory", str(ram))
        with mock.patch("tokentrail.memkv.analyze_memory", fake):
            run("recover", "--case", str(self.case), "--model", str(self.ev / "model.gguf"))
        run("report", "--case", str(self.case))
        page = (self.case / "case.html").read_text(encoding="utf-8")
        conv = page[
            page.index(
                '<h2 id="conversations">Fully reconstructed conversations</h2>'
            ) : page.index("<h2 id='memory'>Recovered from memory images</h2>")
        ]
        self.assertEqual(conv.count("'>Conversation "), 1)  # the copy is merged into the full chat
        for s in (
            "Found in 2 copies in memory images",
            "I01-mem-tok-00000 (RAM, byte 0x64)",
            "I01-mem-tok-00001 (RAM, byte 0x384)",
            "Call the supplier on a known number.",
            "Other word lists found in RAM (1, not recognised as a conversation)",
            "ыш flipped_error Muslim",
        ):
            self.assertIn(s, conv)
        self.assertNotIn("&lt;|im_end|&gt;", conv)  # the template-marker fragment is dropped
        self.assertIn("<b>1 distinct conversation(s)</b> were reconstructed", page)

    def test_a_changed_memory_image_is_not_recovered(self):
        ram = self.ev / "ram.raw"
        ram.write_bytes(b"\x00" * 4096)
        self.ingest("--memory", str(ram))
        ram.write_bytes(b"\x01" * 4096)
        with mock.patch("tokentrail.memkv.analyze_memory", self.fake_memkv):
            run("recover", "--case", str(self.case), "--model", str(self.ev / "model.gguf"))
        res = Case(self.case).memory_results()[0]
        self.assertEqual((res["status"], res["hash_verified"]), ("failed", False))
        self.assertIn("evidence changed", res["error"])

    def test_menu_memory_image_turns_on_the_memory_scan(self):
        cases = self.case.parent / "cases"
        ram = self.ev / "ram.raw"
        ram.write_bytes(b"\x00" * 4096)
        self.menu(["1", "3", str(ram), "Ada", "Lovelace", "", "0"], cases)
        man = Case(cases / "case01").manifests()[0]
        self.assertEqual(man["evidence_type"], "memory image")
        self.assertIn("memory-scan", man["mode"])

    def test_a_folder_is_not_ingested(self):
        with self.assertRaisesRegex(SystemExit, "folders are not ingested"):
            run("ingest", str(self.ev), "--case", str(self.case))
        self.assertFalse(self.case.exists())

    def test_evidence_inside_the_case_is_refused(self):
        inner = self.case / "c1.slot"
        self.case.mkdir()
        shutil.copy(self.slot, inner)
        with self.assertRaisesRegex(SystemExit, "must not be inside"):
            run("ingest", str(inner), "--case", str(self.case))


if __name__ == "__main__":
    unittest.main()


def write_slot(
    path: Path, words: list[int], cells: list[int], V: np.ndarray, n_layer: int = 36
) -> None:
    """A llama-server slot file (ggsq v4): header, tokens[], one stream of F16 K and V for every layer.
    Layer 0's V row of cell p is V[cells[p]]; the other layers are filler."""
    cc, row = len(cells), V.shape[1] * 2
    with open(path, "wb") as f:
        f.write(struct.pack("<III", extract.MAGIC_GGSQ, 4, len(words)))
        f.write(struct.pack(f"<{len(words)}i", *words))
        f.write(struct.pack("<II", 1, cc))
        for p in range(cc):
            f.write(struct.pack("<iIi", p, 1, 0))  # pos, one seq id, seq 0
        f.write(struct.pack("<IIII", 0, n_layer, 0, 0))  # v_trans, n_layer, n_rot_k, n_rot_v
        for _ in range(n_layer):
            f.write(struct.pack("<iQ", 1, row) + b"\x11" * row * cc)  # K, F16
        f.write(struct.pack("<iQ", 1, row) + V[cells].astype(np.float16).tobytes())
        for _ in range(n_layer - 1):
            f.write(struct.pack("<iQ", 1, row) + b"\x22" * row * cc)


def fake_fingerprint(label="exact_file"):
    """recovery.fingerprint.fingerprint stand-in: the tiny test GGUF has F32 weights, which the real
    check cannot recompute layer-0 K and V for."""

    def fp(slot, paths, use_tokens=True):
        c = {"path": paths[0], "label": label, "v_gap": 0.0, "k_gap": 0.0, "reason": "test"}
        return {"slot": slot, "shape": {}, "candidates": [c]}

    return fp


class SlotCase(unittest.TestCase):
    """Real slot layouts, a tiny GGUF, its V table and a model check that names it."""

    def setUp(self):
        from recovery.engine_table import EngineTables

        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        t = Path(self.tmp.name)
        self.ev, self.case = t / "evidence", t / "case"
        self.ev.mkdir()
        write_gguf(self.ev / "model.gguf")
        rng = np.random.default_rng(7)
        self.V = (rng.normal(size=(len(VOCAB), 4)) * 50).astype(np.float16).astype(np.float32)
        self.tables = EngineTables(self.V)
        self.patches = [
            mock.patch("recovery.engine_table.load", return_value=self.tables),
            mock.patch("recovery.fingerprint.fingerprint", fake_fingerprint()),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        # the mock's recorded call holds the Model, whose memory map keeps model.gguf open; Windows
        # cannot delete an open file, so drop it before removing the folder
        self.patches = self.tables = None
        gc.collect()
        self.tmp.cleanup()

    def recover(self, words, cells=CONV, cut=None):
        write_slot(self.ev / "s.slot", words, cells, self.V)
        if cut:
            os.truncate(self.ev / "s.slot", (self.ev / "s.slot").stat().st_size - cut)
        run("ingest", str(self.ev / "s.slot"), "--case", str(self.case))
        code, out = run("recover", "--case", str(self.case), "--model", str(self.ev / "model.gguf"))
        return code, out, Case(self.case).recovered()[0]


class E2(SlotCase):
    """E1 and E2 as two methods on real slot layouts: layer 0 only, comparison, cut files, carving."""

    def test_e2_reads_only_layer0_and_recovers_the_chat_without_tokens(self):
        from tokentrail.layer0 import read_layer0

        write_slot(self.ev / "big.slot", server_words(CONV), CONV, self.V)
        st = read_layer0(self.ev / "big.slot")
        cc, row, n_layer = len(CONV), 8, 36
        # header, stream count, cells (pos + seq count; seq ids skipped), layer info, 36 K headers,
        # layer-0 K rows, layer-0 V header + rows; tokens[] and every other layer's data are skipped
        expected = 12 + 4 + 4 + 8 * cc + 16 + 12 * n_layer + row * cc + 12 + row * cc
        self.assertEqual(st["read_bytes"], expected)
        np.testing.assert_array_equal(st["streams"][0]["V"][0], self.V[CONV])
        self.assertEqual(st["streams"][0]["K"][0].shape, (cc, 4))

        code, _, res = self.recover([])
        self.assertEqual((code, res["shown"]), (0, "e2"))
        self.assertEqual(res["e1"]["status"], "no data")
        self.assertEqual([t["role"] for t in res["turns"]], ["system", "user", "assistant"])
        self.assertEqual(res["turns"][1]["text"], "Hi there")
        self.assertNotIn("comparison", res)

    def test_both_methods_run_and_agree(self):
        code, out, res = self.recover(server_words(CONV))
        self.assertEqual((code, res["shown"]), (0, "e1"))
        self.assertEqual((res["e1"]["status"], res["e2"]["status"]), ("ok", "ok"))
        self.assertEqual(res["e1"]["read_bytes"], 12 + 4 * len(server_words(CONV)))
        self.assertEqual(res["e1"]["text"], res["e2"]["text"])
        self.assertEqual(
            (res["comparison"]["compared"], res["comparison"]["disagree"]), (len(CONV), 0)
        )
        self.assertEqual(res["model"]["check"]["label"], "exact_file")
        self.assertIn("E1 vs E2: 0 of 18 positions differ", out)

    def test_edited_tokens_are_flagged_and_reported(self):
        edited = list(CONV)
        edited[9] = 8  # user's "Hi" -> "Ok" in tokens[] only; the KV cache still says "Hi"
        code, out, res = self.recover(server_words(edited))
        self.assertEqual(res["e1"]["turns"][1]["text"], "Ok there")  # E1 reads the edit
        self.assertEqual(res["e2"]["turns"][1]["text"], "Hi there")  # E2 reads the KV cache
        cc = res["comparison"]
        self.assertEqual(cc["disagree"], 1)
        d = cc["differences"][0]
        self.assertEqual((d["pos"], d["stored_text"], d["kv_text"]), (9, "Ok", ["Hi"]))
        self.assertIn("1 of 18 positions differ", out)
        run("report", "--case", str(self.case))
        page = (self.case / "case.html").read_text(encoding="utf-8")
        self.assertIn("Possible tampering", page)
        self.assertIn("1 of 18 words differ", page)

    def test_e2_keeps_the_complete_cells_of_a_cut_file(self):
        code, out, res = self.recover(
            server_words(CONV), cut=35 * (12 + 8 * 18) + 8 * 8 - 5
        )  # 10 V rows + 5 bytes
        e2 = res["e2"]
        self.assertEqual((code, e2["status"], e2["truncated"]), (0, "ok", True))
        self.assertEqual((e2["cells_read"], e2["cells_total"]), (10, 18))
        self.assertEqual(res["comparison"]["compared"], 10)
        self.assertEqual(res["comparison"]["disagree"], 0)
        self.assertIn("E2 ok (cut short)", out)

    def test_a_model_that_did_not_make_the_slot_is_refused(self):
        with mock.patch("recovery.fingerprint.fingerprint", fake_fingerprint("no_match")):
            code, out, res = self.recover(server_words(CONV))
        self.assertEqual((code, res["status"]), (1, "failed"))
        self.assertIn("NoModelMatch", res["error"])
        self.assertNotIn("e1", res)

    def test_carving_cuts_each_slot_at_its_exact_end(self):
        write_slot(self.ev / "a.slot", server_words(CONV), CONV, self.V)
        write_slot(self.ev / "b.slot", [], CONV[:9], self.V)
        a, b = (self.ev / "a.slot").read_bytes(), (self.ev / "b.slot").read_bytes()
        img = self.case.parent / "disk.img"
        img.write_bytes(b"\x00" * 100 + a + b"\xff" * 300 + b + b"\x00" * 50)
        run("ingest", str(img), "--case", str(self.case))
        slots = [it for it in Case(self.case).items() if it["kind"] == "llama_slot"]
        self.assertEqual(
            [(it["offset"], it["size"], it["exact_length"]) for it in slots],
            [(100, len(a), True), (100 + len(a) + 300, len(b), True)],
        )
        self.assertEqual((self.case / slots[0]["carved_path"]).read_bytes(), a)
        self.assertEqual(
            run("recover", "--case", str(self.case), "--model", str(self.ev / "model.gguf"))[0], 0
        )
        shown = sorted(r["shown"] for r in Case(self.case).recovered())
        self.assertEqual(shown, ["e1", "e2"])

    def test_a_carved_slot_keeps_its_draft_section_and_passes_the_hash_check(self):
        write_slot(self.ev / "a.slot", server_words(CONV), CONV, self.V)
        draft = (
            struct.pack("<IIQ", extract.SLOT_DRAFT_MAGIC, 1, 5) + b"draft" + struct.pack("<Q", 0)
        )
        a = (self.ev / "a.slot").read_bytes() + draft  # llama-server's speculative-decoding state
        img = self.case.parent / "disk.img"
        img.write_bytes(b"\x00" * 100 + a + b"\xff" * 50)
        run("ingest", str(img), "--case", str(self.case))
        (slot,) = [it for it in Case(self.case).items() if it["kind"] == "llama_slot"]
        self.assertEqual((slot["size"], slot["exact_length"]), (len(a), True))
        self.assertEqual((self.case / slot["carved_path"]).read_bytes(), a)
        model = str(self.ev / "model.gguf")
        self.assertEqual(run("recover", "--case", str(self.case), "--model", model)[0], 0)


class OtherArchitecture(unittest.TestCase):
    """A slot from an architecture E2 does not cover (Llama here, as the example): E2 and the model
    check compute Qwen3's layer 0 only, so E1 runs alone, with a warning."""

    VOCAB = ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
             "system", "user", "assistant", "ĊĊ", "Hi", "Ġthere", "Ok"]  # fmt: skip
    CONV = [0, 1, 4, 2, 7, 8, 3, 1, 5, 2, 7, 8, 9, 3, 1, 6, 2, 7, 10, 3]

    def recover(self, qwen_too: bool = False, session: bool = False) -> dict:
        """Ingest a Llama slot (or session file) and recover it against llama.gguf, plus a Qwen3
        file of its shape with qwen_too."""
        t = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(t.cleanup)
        self.addCleanup(gc.collect)  # GGUF readers' memory maps hold the files open on Windows
        ev, case = Path(t.name) / "evidence", Path(t.name) / "case"
        ev.mkdir()
        write_gguf(ev / "llama.gguf", "llama", self.VOCAB, [3, 3, 3, 3] + [1] * 7)
        if qwen_too:
            write_gguf(ev / "qwen.gguf", "qwen3", VOCAB + ["a", "b"], TYPES + [1, 1])
        if session:  # ggsn: tokens[] only, which the model check cannot read
            extract._build_synthetic(ev / "c1.slot", extract.MAGIC_GGSN, 1, self.CONV)
        else:
            V = np.ones((len(self.VOCAB), 4))
            write_slot(ev / "c1.slot", server_words(self.CONV), self.CONV, V, n_layer=1)
        run("ingest", str(ev / "c1.slot"), "--case", str(case), "--examiner", "A B")
        model = ev if qwen_too else ev / "llama.gguf"
        run("recover", "--case", str(case), "--model", str(model))
        (res,) = Case(case).recovered()
        return res

    def test_e1_recovers_a_slot_from_another_architecture_and_e2_is_skipped(self):
        for session in (False, True):
            res = self.recover(session=session)
            self.assertEqual(
                [(x["role"], x["text"]) for x in res["e1"]["turns"]],
                [("system", "Hi"), ("user", "Hi there"), ("assistant", "Ok")],
                session,
            )
            self.assertNotIn("e2", res)
            self.assertTrue(res["model"]["check"]["e1_only"])
            self.assertIn("Only E1", res["model"]["check"]["warning"])

    def test_a_sentencepiece_vocabulary_and_an_unknown_chat_format_keep_every_word(self):
        vocab, conv = ["<s>", "▁Hi", "▁there", "<0x0A>", "Ok"], [0, 1, 2, 3, 4]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            ev, case = Path(t) / "evidence", Path(t) / "case"
            ev.mkdir()
            write_gguf(ev / "m.gguf", "gemma3", vocab, [3, 1, 1, 6, 1], tokenizer="llama")
            write_slot(ev / "c1.slot", server_words(conv), conv, np.ones((5, 4)), n_layer=1)
            run("ingest", str(ev / "c1.slot"), "--case", str(case), "--examiner", "A B")
            run("recover", "--case", str(case), "--model", str(ev / "m.gguf"))
            (res,) = Case(case).recovered()
            run("report", "--case", str(case))
            page = (case / "case.html").read_text(encoding="utf-8")
            gc.collect()  # the GGUF reader's memory map holds m.gguf open on Windows
        self.assertEqual([(x["role"], x["text"]) for x in res["e1"]["turns"]],
                         [(None, "<s> Hi there\nOk")])  # fmt: skip
        self.assertIn("roles are not split", page)

    def test_a_qwen3_file_of_the_same_shape_keeps_the_full_model_check(self):
        def no_match(slot, paths, use_tokens=True):  # the tiny Qwen3 file has no layer-0 weights
            shape = {"n_layer": 1, "k_width": 4, "v_width": 4, "max_token": 10}
            cands = [{"path": p, "label": "no_match", "reason": "test"} for p in paths]
            return {"slot": slot, "shape": shape, "candidates": cands}

        with mock.patch("recovery.fingerprint.fingerprint", no_match):
            res = self.recover(qwen_too=True)  # could be a Qwen3 slot with tokens[] edited
        self.assertEqual(res["status"], "failed")
        self.assertNotIn("e1", res)


class ReportSections(SlotCase):
    """Model check, per-session confidence, keyword hits, the timeline and possibly deleted chats."""

    def test_report_shows_model_check_confidence_keywords_and_file_times(self):
        self.recover(server_words(CONV))
        res = Case(self.case).recovered()[0]
        self.assertEqual(res["e2"]["verdicts"], {"confident": len(CONV)})
        self.assertEqual(res["model"]["shape"]["n_layer"], 1)
        self.assertEqual(res["model"]["check"]["candidates"][0]["label"], "exact_file")

        code, _ = run("report", "--case", str(self.case), "-k", "there", "-k", "absent", "--raw")
        self.assertEqual(code, 0)
        hits = json.loads((self.case / "search.json").read_text(encoding="utf-8"))["hits"]
        where = sorted({(h["where"], h.get("method")) for h in hits if h["keyword"] == "there"})
        self.assertEqual(where, [("transcript", "e1"), ("transcript", "e2")])  # not in the raw ids
        self.assertEqual(
            [x["action"] for x in Case(self.case).actions()][-2:], ["search", "report"]
        )
        page = (self.case / "case.html").read_text(encoding="utf-8")
        for s in (
            '<h2 id="keyword-hits">Keyword hits</h2>',
            "<mark>there</mark>",
            "<b>absent</b>: 0",
            '<h2 id="model-check">Model check</h2>',
            "Median gap V",
            "Model shape",
            "Layers",
            "Transcript per session",
            "18 confident, 0 ambiguous, 0 duplicate cells",
            "K check not possible",
            "s.slot",
        ):
            self.assertIn(s, page)
        self.assertIn('<h2 id="timeline">Timeline</h2>', page)
        self.assertIn("I01-fs-00000", page[page.index('id="timeline"') :])
        self.assertIn("modified", page[page.index('id="timeline"') :])
        self.assertNotIn("How was this recovered?", page)
        order = [
            page.index(h)
            for h in (
                '<h2 id="contents">Table of contents</h2>',
                '<h2 id="summary">Summary</h2>',
                '<h2 id="activity-log">Appendix: examiner activity log</h2>',
                '<h2 id="glossary">Glossary terms</h2>',
                '<h2 id="conversations">Fully reconstructed conversations</h2>',
            )
        ]
        self.assertEqual(order, sorted(order))
        self.assertIn("<tr><th>Item</th><th>Description</th></tr>", page)
        # every link in the table of contents points at an anchor in the report
        toc = page[page.index('<nav class="toc"') : page.index("</nav>")]
        links = re.findall(r'href="#([^"]+)"', toc)
        self.assertIn("conversation-1", links)
        for anchor in links:
            self.assertRegex(page, f"id=[\"']{anchor}[\"']")
        # conversations are listed in one column, each below the last, however many there are
        self.assertNotRegex(page, r"\.toc[^{]*\{\{?[^}]*columns")
        # logo next to the title, no tool version anywhere
        self.assertIn('<img class="logo" src="data:image/png;base64,', page)
        self.assertNotRegex(page, r"TokenTrail \d")
        self.assertNotIn("tool_version", (self.case / "case.json").read_text(encoding="utf-8"))

    def test_refused_model_shows_every_candidate(self):
        with mock.patch("recovery.fingerprint.fingerprint", fake_fingerprint("no_match")):
            self.recover(server_words(CONV))
        run("report", "--case", str(self.case))
        page = (self.case / "case.html").read_text(encoding="utf-8")
        self.assertIn("no file matches", page)
        self.assertIn("model.gguf", page)

    def test_a_chat_missing_from_the_app_history_is_flagged_possibly_deleted(self):
        import sqlite3

        long_chat = [
            S,
            2,
            NL,
            6,
            E,
            NL,
            S,
            3,
            NL,
            6,
            7,
            7,
            7,
            E,
            NL,
            S,
            4,
            NL,
            8,
            E,
        ]  # user: Hi there there there
        self.recover(server_words(long_chat), cells=long_chat)
        app = self.ev / "ollama"
        app.mkdir()
        db = app / "db.sqlite"
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE messages (chat_id TEXT, role TEXT, content TEXT)")
        con.execute("INSERT INTO messages VALUES ('a1', 'user', 'Plan the trip to Kyoto for May')")
        con.commit()
        con.close()
        (app / "app.log").write_text(
            'time=10:00 level=INFO msg=ok\ntime=10:01 level=INFO msg="DELETE /api/v1/chat/a2"\n',
            encoding="utf-8",
        )
        db_sha = hashlib.sha256(db.read_bytes()).hexdigest()
        code, _ = run("ingest", str(app), "--case", str(self.case), "--app-history")
        self.assertEqual(code, 0)
        man = Case(self.case).manifests()[-1]
        self.assertEqual(man["mode"], "app-history")
        self.assertEqual(sorted(it["kind"] for it in man["items"]), ["app_log", "sqlite_db"])
        run("report", "--case", str(self.case))
        page = (self.case / "case.html").read_text(encoding="utf-8")
        self.assertIn('href="#possibly-deleted"', page)
        self.assertIn("Possibly deleted: not in the app chat history", page)
        self.assertIn("1 conversation(s) are not in the app's chat history", page)
        self.assertIn("DELETE /api/v1/chat/a2", page)
        self.assertEqual(hashlib.sha256(db.read_bytes()).hexdigest(), db_sha)  # read-only

        # the same chat saved in the app: in the history, not flagged
        con = sqlite3.connect(db)
        con.execute("INSERT INTO messages VALUES ('a3', 'user', 'Hi there there there')")
        con.commit()
        con.close()
        case2 = self.case.parent / "case2"
        run("ingest", str(self.ev / "s.slot"), "--case", str(case2))
        run("recover", "--case", str(case2), "--model", str(self.ev / "model.gguf"))
        run("ingest", str(db), "--case", str(case2), "--app-history")
        run("report", "--case", str(case2))
        page = (case2 / "case2.html").read_text(encoding="utf-8")
        self.assertIn("In the app chat history ingested in this case", page)
        self.assertIn("All 1 compared conversation(s) are in the app's chat history", page)

    def test_report_without_keywords_says_so(self):
        self.recover(server_words(CONV))
        run("report", "--case", str(self.case))
        page = (self.case / "case.html").read_text(encoding="utf-8")
        self.assertIn("No keywords were given for this report.", page)

    def test_raw_search_finds_utf16_text_in_evidence(self):
        from tokentrail.search import search_raw

        f = self.ev / "blob.bin"
        f.write_bytes(
            b"\x00" * 50 + "Secret Plan".encode("utf-16-le") + b"\x00" * 50 + b"secret plan"
        )
        hits = search_raw(str(f), ["secret plan"])
        self.assertEqual(
            [(h["encoding"], h["offset"]) for h in hits], [("utf-8", 122), ("utf-16-le", 50)]
        )
