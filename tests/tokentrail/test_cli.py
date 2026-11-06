"""ingest -> recover (E1) -> report on synthetic evidence and a tiny Qwen3-shaped GGUF."""

import contextlib
import gc
import io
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


def write_gguf(path: Path) -> None:
    import gguf

    w = gguf.GGUFWriter(str(path), "qwen3")
    w.add_block_count(1)
    w.add_embedding_length(8)
    w.add_head_count(2)
    w.add_head_count_kv(1)
    w.add_key_length(4)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(1e6)
    w.add_tokenizer_model("gpt2")
    w.add_token_list(VOCAB)
    w.add_token_types(TYPES)
    w.add_tensor("token_embd.weight", np.ones((len(VOCAB), 8), np.float32))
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
        code, _ = run("ingest", *extra, "--case", str(self.case), "--first-name", "Ada", "--last-name", "Lovelace")
        self.assertEqual(code, 0)

    def test_ingest_records_hashes_and_unpacks_server_tokens(self):
        self.ingest(str(self.ev))
        items = {it["kind"]: it for it in Case(self.case).items()}
        self.assertEqual(set(items), {"llama_slot", "sqlite_db", "gguf_model"})
        slot = items["llama_slot"]
        self.assertTrue(slot["id"].startswith("I01-"))
        self.assertEqual(slot["sha256"], extract.sha256_file(self.slot))
        self.assertEqual(slot["extraction"]["token_format"], "server_tokens_v1")
        self.assertEqual(slot["extraction"]["n_token_ids"], len(CONV))

    def test_recover_e1_transcript_starts_with_system_and_report_is_written(self):
        self.ingest(str(self.ev))
        code, _ = run("recover", "--case", str(self.case))  # model picked from the ingested GGUF
        self.assertEqual(code, 0)
        res = Case(self.case).recovered()[0]
        self.assertEqual((res["status"], res["method"]), ("ok", "e1"))
        self.assertEqual([t["role"] for t in res["turns"]], ["system", "user", "assistant"])
        self.assertTrue(res["text"].startswith("--- SYSTEM"))
        self.assertEqual(res["turns"][1]["text"], "Hi there")
        self.assertEqual(run("report", "--case", str(self.case))[0], 0)
        self.assertEqual([x["action"] for x in Case(self.case).actions()],
                         ["case_created", "ingest", "recover", "report"])
        page = (self.case / "case.html").read_text(encoding="utf-8")
        for s in ("Ada Lovelace", "Case <b>case</b>", "Fully reconstructed conversations", "Hi there",
                  "has not been edited", "not changed between acquisition"):
            self.assertIn(s, page)
        self.assertEqual(sorted(p.name for p in self.case.iterdir() if p.is_file()),
                         ["actions.jsonl", "case.html", "case.json"])

    def test_changed_evidence_fails_the_hash_check(self):
        self.ingest(str(self.ev))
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
        self.ingest(str(self.ev))
        self.ingest(str(self.slot))
        log = self.case / "actions.jsonl"
        lines = log.read_text(encoding="utf-8").splitlines()
        lines[1] = lines[1].replace('"ingest"', '"ingestX"', 1)
        log.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.assertEqual(Case(self.case).verify_log(), (False, 3))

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
        extract._build_synthetic(self.ev / "c1_later.slot", extract.MAGIC_GGSQ, 4, server_words(longer))
        self.ingest(str(self.ev))
        self.assertEqual(run("recover", "--case", str(self.case))[0], 0)
        convs = report_html.merge(Case(self.case).recovered())
        self.assertEqual(len(convs), 1)
        self.assertEqual(len(convs[0]["turns"]), 4)
        self.assertEqual([len(x) for x in convs[0]["per_turn"]], [2, 2, 2, 1])

    def test_markers_become_readable_highlights(self):
        out = report_html._text("a ⟦AMBIGUOUS pos 3: Ġbank|Ġbanks +2 more⟧ <b> ⟦DUPLICATE pos 4: 1 of 5 tokens, group 1⟧")
        self.assertIn("[Ġbank / Ġbanks?]", out)
        self.assertIn("+2 other possibilities", out)
        self.assertIn("[unreadable word]", out)
        self.assertIn("&lt;b&gt;", out)

    def test_menu_ingest_assigns_a_case_number_and_records_the_examiner(self):
        cases = self.case.parent / "cases"
        answers = iter(["1", "1", str(self.slot), "Ada", "Lovelace", "", "0"])
        with mock.patch.object(case_mod, "CASES", cases), mock.patch("builtins.input", lambda _: next(answers)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(menu.run(), 0)
        meta = Case(cases / "case01").meta()
        self.assertEqual((meta["examiner_first_name"], meta["examiner_last_name"]), ("Ada", "Lovelace"))
        self.assertIn(f"SHA-256:   {extract.sha256_file(self.slot)}", out.getvalue())

    def test_case_inside_the_evidence_is_refused(self):
        with self.assertRaises(SystemExit):
            run("ingest", str(self.ev), "--case", str(self.ev / "case"))


if __name__ == "__main__":
    unittest.main()


def write_slot(path: Path, words: list[int], cells: list[int], V: np.ndarray, n_layer: int = 36) -> None:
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


class E2(unittest.TestCase):
    """E2 on layer 0 only, E1 cross-checked by E2, and edited tokens[] flagged."""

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
        self.patch = mock.patch("recovery.engine_table.load", return_value=self.tables)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        # the mock's recorded call holds the Model, whose memory map keeps model.gguf open; Windows
        # cannot delete an open file, so drop it before removing the folder
        self.patch = self.tables = None
        gc.collect()
        self.tmp.cleanup()

    def recover(self, words, cells=CONV):
        write_slot(self.ev / "s.slot", words, cells, self.V)
        run("ingest", str(self.ev / "s.slot"), "--case", str(self.case))
        code, out = run("recover", "--case", str(self.case), "--model", str(self.ev / "model.gguf"))
        return code, out, Case(self.case).recovered()[0]

    def test_e2_reads_only_layer0_and_recovers_the_chat_without_tokens(self):
        from tokentrail.layer0 import read_layer0_v

        write_slot(self.ev / "big.slot", server_words(CONV), CONV, self.V)
        st = read_layer0_v(self.ev / "big.slot")
        cc, row, n_layer = len(CONV), 8, 36
        # header, stream count, cells (pos + seq count; seq ids skipped), layer info, 36 K headers, layer-0 V header + rows; tokens[] and
        # every other layer's data are skipped
        self.assertEqual(st["read_bytes"], 12 + 4 + 4 + 8 * cc + 16 + 12 * n_layer + 12 + row * cc)
        np.testing.assert_array_equal(st["streams"][0]["V"][0], self.V[CONV])

        code, _, res = self.recover([])
        self.assertEqual((code, res["method"]), (0, "e2"))
        self.assertEqual([t["role"] for t in res["turns"]], ["system", "user", "assistant"])
        self.assertEqual(res["turns"][1]["text"], "Hi there")
        self.assertNotIn("cross_check", res)

    def test_e1_is_cross_checked_and_matches(self):
        code, out, res = self.recover(server_words(CONV))
        self.assertEqual((code, res["method"]), (0, "e1"))
        self.assertEqual(res["e1_read_bytes"], 12 + 4 * len(server_words(CONV)))
        cc = res["cross_check"]
        self.assertEqual((cc["status"], cc["compared"], cc["disagree"]), ("done", len(CONV), 0))

    def test_edited_tokens_are_flagged_and_reported(self):
        edited = list(CONV)
        edited[9] = 8  # user's "Hi" -> "Ok" in tokens[] only; the KV cache still says "Hi"
        code, out, res = self.recover(server_words(edited))
        self.assertEqual(res["turns"][1]["text"], "Ok there")  # E1 shows what tokens[] says
        cc = res["cross_check"]
        self.assertEqual(cc["disagree"], 1)
        d = cc["differences"][0]
        self.assertEqual((d["pos"], d["stored_text"], d["kv_text"]), (9, "Ok", ["Hi"]))
        self.assertIn("Hi there", res["e2_text"])
        self.assertIn("1 of 18 positions disagree", out)
        run("report", "--case", str(self.case))
        page = (self.case / "case.html").read_text(encoding="utf-8")
        self.assertIn("Possible tampering", page)
        self.assertIn("1 of 18 words differ", page)
