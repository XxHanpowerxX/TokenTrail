"""Parser, carving and acquisition checks on synthetic slots, images and memory dumps.

Moved from the --selftest runners of tokentrail/extract.py and tokentrail/acquire.py, so CI runs them.
"""

import struct
import unittest
from pathlib import Path

from tokentrail import extract as tt
from tokentrail.acquire import (
    SIG_GGUF,
    SIG_SQLITE,
    acquire,
    acquire_auto,
    acquire_directory,
    acquire_file,
    collect_items,
    sha256_bytes,
)
from tokentrail.extract import (
    MAGIC_GGSQ,
    SLOT_DRAFT_MAGIC,
    _build_kv_section,
    _build_synthetic,
    _build_synthetic_ext,
    differential_locate_tokens,
    find_state_headers,
    parse_slot_buffer,
    parse_slot_file,
)


class Acquisition(unittest.TestCase):
    def test_extract_parses_both_layouts_finds_slot_ends_and_carves(self):
        """Classic and extended layouts, differential check, exact slot end, carving."""
        import tempfile

        toks = [1, 15043, 29892, 920, 526, 366, 29973, 2]  # arbitrary ids
        with tempfile.TemporaryDirectory() as d:
            a = Path(d) / "a.bin"
            b = Path(d) / "b.bin"
            _build_synthetic(a, MAGIC_GGSQ, 2, toks)
            _build_synthetic(b, MAGIC_GGSQ, 2, toks + [31854, 99])  # continuation

            # classic layout
            ex = parse_slot_file(a)
            assert ex.magic == MAGIC_GGSQ and ex.n_tokens == len(toks), ex.summary()
            assert ex.tokens == toks, ex.tokens
            assert ex.tokens_offset == 12, ex.tokens_offset
            assert ex.kv_blob_offset == 12 + len(toks) * 4 and ex.kv_blob_size == 64

            # extended (build-11889-style) layout
            e = Path(d) / "ext.bin"
            _build_synthetic_ext(e, 4, toks)
            exe = parse_slot_file(e)
            assert exe.n_tokens == len(toks), exe.summary()
            assert exe.tokens == toks, exe.tokens
            assert exe.tokens_offset == 24, exe.tokens_offset  # tokens after 3 extra fields
            assert exe.kv_blob_offset == 24 + len(toks) * 4 + 4, exe.kv_blob_offset  # + media_count
            assert exe.kv_blob_size == 64, exe.kv_blob_size

            # differential (now layout-aware, prefix-based)
            diff = differential_locate_tokens(a, b)
            assert diff["token_prefix_confirmed"] is True, diff
            assert diff["layout_confirmed"] is True, diff

            # carving still finds + parses an embedded slot (classic and extended)
            for payload_path in (a, e):
                payload = payload_path.read_bytes()
                blob = b"\x11" * 7 + payload + b"\x22" * 5
                plausible = [h for h in find_state_headers(blob) if h["plausible"]]
                assert plausible and plausible[0]["offset"] == 7, plausible
                carved = parse_slot_buffer(blob, 7, region_end=7 + len(payload))
                assert carved.tokens == toks, (payload_path.name, carved.tokens)

            # exact slot end: real KV structure + draft appendix, standalone and carved
            draft = (
                struct.pack("<II", SLOT_DRAFT_MAGIC, 1)
                + struct.pack("<Q", 5)
                + b"draft"
                + struct.pack("<Q", 0)
            )
            for ext in (False, True):
                k = Path(d) / f"kv{int(ext)}.bin"
                _build_synthetic_ext(
                    k, 4, toks, kv_blob=_build_kv_section(len(toks), cell_ext=ext) + draft
                )
                exk = parse_slot_file(k)
                assert exk.slot_end == k.stat().st_size, (exk.slot_end, exk.notes)
                assert exk.kv_info["cell_count"] == len(toks) and exk.kv_info["cell_ext"] == ext
                assert exk.kv_info["appendices"][0]["kind"] == "draft_state", exk.kv_info
                payload = k.read_bytes()
                blob = b"\x11" * 7 + payload + b"GGUF" + b"\x22" * 99  # junk after the slot
                carved = parse_slot_buffer(blob, 7)
                assert carved.slot_end == 7 + len(payload), (carved.slot_end, carved.notes)

            # a structure that doesn't parse falls back to region bounding, no crash
            assert exe.slot_end is None and any("not recognised" in n for n in exe.notes)

    def test_acquire_triages_carves_collects_and_scans_memory(self):
        """Folder triage, image carving, auto-triage, collection, --no-db, memory scan."""
        import tempfile

        toks = [1, 15043, 29892, 920, 526, 366, 29973, 2]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)

            # 1) directory triage: a real-format slot file + a fake sqlite DB
            tt._build_synthetic(d / "session_0.bin", tt.MAGIC_GGSQ, 2, toks)
            (d / "chat.sqlite").write_bytes(SIG_SQLITE + b"\x00" * 200)
            dir_items = acquire_directory(d)
            kinds = {it.kind for it in dir_items}
            assert "llama_slot" in kinds, kinds
            assert "sqlite_db" in kinds, kinds
            slot_item = next(it for it in dir_items if it.kind == "llama_slot")
            assert slot_item.extraction["tokens"] == toks, slot_item.extraction

            # 2) image carve: embed a slot + sqlite + gguf inside junk
            slot_bytes = (d / "session_0.bin").read_bytes()
            img = (
                b"\x00" * 100
                + slot_bytes
                + b"\xff" * 50
                + SIG_SQLITE
                + b"db" * 30
                + b"\x00" * 20
                + SIG_GGUF
                + struct.pack("<IQQ", 3, 10, 10)
                + b"model" * 10
                + b"\x00" * 8
                + SIG_GGUF
                + b"noise in weights!!!!!!!!"
            )
            (d / "mem.raw").write_bytes(img)
            man = acquire(d / "mem.raw", out_dir=d / "out", force_image=True)
            ck = man["counts_by_kind"]
            assert ck.get("llama_slot") == 1, ck
            assert ck.get("sqlite_db") == 1 and ck.get("gguf_model") == 1, ck
            carved = next(i for i in man["items"] if i["kind"] == "llama_slot")
            assert carved["offset"] == 100, carved
            assert carved["extraction"]["tokens"] == toks, carved["extraction"]
            assert carved["carved_path"] and Path(carved["carved_path"]).exists()

            # 3) auto-triage under a mounted-image-root layout
            ollama = d / "img" / "home" / "alice" / ".ollama"
            ollama.mkdir(parents=True)
            tt._build_synthetic(ollama / "session.bin", tt.MAGIC_GGSQ, 2, toks)
            (ollama / "history.sqlite").write_bytes(SIG_SQLITE + b"\x00" * 128)
            (ollama / "history.sqlite-wal").write_bytes(b"\x37\x7f\x06\x82" + b"\x00" * 60)
            (ollama / "server-1.log").write_text("time=now level=INFO msg=request\n")
            (ollama / "history").write_text("what is a run key\n")
            (ollama / "notes.txt").write_text("not an artifact\n")
            lmchat = d / "img" / "home" / "alice" / ".lmstudio" / "conversations"
            lmchat.mkdir(parents=True)
            (lmchat / "1.conversation.json").write_text('{"name": "x"}')
            auto_items, scanned = acquire_auto(roots=[d / "img"])
            kinds3 = {it.kind for it in auto_items}
            assert str(ollama) in scanned, scanned
            assert "llama_slot" in kinds3 and "sqlite_db" in kinds3, (kinds3, scanned)
            assert {"sqlite_wal", "app_log", "cli_history", "lmstudio_json"} <= kinds3, kinds3
            assert not any(it.source.endswith("notes.txt") for it in auto_items), auto_items
            # a same-named log outside an LLM app's folder is not touched
            (d / "server.log").write_text("unrelated\n")
            assert "app_log" not in {it.kind for it in acquire_directory(d / "out")}
            assert acquire_file(d / "server.log", "x") is None or "ollama" in str(d).lower()

            # 4) collection: copy the discovered artifacts out
            coll = d / "collected"
            collect_items(auto_items, coll)
            copied = list(coll.glob("*"))
            assert len(copied) >= 2, copied
            for it in auto_items:
                if it.kind in ("llama_slot", "sqlite_db"):
                    assert it.collected_path and Path(it.collected_path).exists(), it

            # 5) --no-db skips SQLite databases (privacy guard)
            nodb_items, _ = acquire_auto(roots=[d / "img"], skip_db=True)
            assert not {"sqlite_db", "sqlite_wal"} & {it.kind for it in nodb_items}, nodb_items
            assert "llama_slot" in {it.kind for it in nodb_items}, nodb_items
            # ... and in image mode it drops only SQLite, not GGUF models
            ck_nodb = acquire(d / "mem.raw", force_image=True, skip_db=True)["counts_by_kind"]
            assert "sqlite_db" not in ck_nodb and ck_nodb.get("gguf_model") == 1, ck_nodb

            # 6) exact-end carve: a structurally real slot with "GGUF" bytes in its KV
            kv = bytearray(tt._build_kv_section(len(toks)))
            kv[-20:-16] = SIG_GGUF  # chance signature inside KV data
            tt._build_synthetic_ext(d / "real.bin", 4, toks, kv_blob=bytes(kv))
            real = (d / "real.bin").read_bytes()
            (d / "mem2.raw").write_bytes(b"\x00" * 64 + real + b"\xee" * 300)
            man2 = acquire(d / "mem2.raw", out_dir=d / "out2", force_image=True)
            assert man2["counts_by_kind"] == {"llama_slot": 1}, man2["counts_by_kind"]
            c2 = man2["items"][0]
            assert c2["size"] == len(real) and Path(c2["carved_path"]).read_bytes() == real, c2
            assert c2["sha256"] == sha256_bytes(real)

            # 7) memory scan: header-less int32 + int64 runs and UTF-8 / UTF-16 text
            conv = [
                151644,
                8948,
                198,
                2610,
                525,
                1207,
                151645,
                198,
                151644,
                872,
                198,
                852,
                2326,
                4185,
                5515,
                151645,
                198,
                151644,
                77091,
            ]
            text = "<|im_start|>user\nList three persistence techniques.<|im_end|>"
            mem = (
                b"\xff" * 40
                + struct.pack(f"<{len(conv)}i", *conv)
                + b"\x00" * 128
                + b"\xff" * 8
                + struct.pack(f"<{len(conv)}q", *conv)
                + b"\xff" * 8
                + b"\x00"
                + text.encode()
                + b"\x00\x00"
                + text.encode("utf-16-le")
                + b"\x00\x00"
                + struct.pack(f"<{len(conv)}i", *conv)
                + b"\xff" * 8  # duplicate copy
                + b"".join(struct.pack("<iii", t, 0, 0) for t in conv)
                + b"\xff" * 8
            )  # struct field
            (d / "proc.dmp").write_bytes(mem)
            man3 = acquire(d / "proc.dmp", out_dir=d / "out3", mem_scan=True)
            runs = [i for i in man3["items"] if i["kind"] == "token_run"]
            assert len(runs) == 1 and runs[0]["extraction"]["tokens"] == conv, runs
            assert runs[0]["offset"] == 40, runs
            assert sorted((c["width"], c["stride"]) for c in runs[0]["extraction"]["copies"]) == [
                (4, 1),
                (4, 3),
                (8, 1),
            ], runs
            texts = [i for i in man3["items"] if i["kind"] == "chat_text"]
            assert len(texts) == 1 and "persistence" in texts[0]["extraction"]["preview"], texts
            assert texts[0]["extraction"]["preview"].startswith("<|im_start|>user"), texts
            assert texts[0]["extraction"]["copies"] == [
                {"offset": texts[0]["offset"] + len(text) + 2, "encoding": "utf-16-le"}
            ], texts
            assert all(Path(i["carved_path"]).exists() for i in runs + texts)

            # 8) empty input doesn't crash
            (d / "empty.raw").write_bytes(b"")
            assert acquire(d / "empty.raw", mem_scan=True)["item_count"] == 0


if __name__ == "__main__":
    unittest.main()
