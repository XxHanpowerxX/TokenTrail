"""tokentrail.apphistory: app chat history read as text, matched against recovered conversations."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from tokentrail import apphistory


def conv(*user_messages, source="I01-fs-00000"):
    turns = [{"role": "system", "text": "You are helpful."}]
    for m in user_messages:
        turns += [{"role": "user", "text": m}, {"role": "assistant", "text": "Sure."}]
    return {"turns": turns, "sources": [{"item": source}]}


def hist(live=(), raw=()):
    return {
        "comparable": True,
        "live": [apphistory._norm(x) for x in live],
        "raw": list(raw),
        "sources": [{"kind": "sqlite_db", "error": ""}],
        "deletes": [],
    }


class Matching(unittest.TestCase):
    def test_a_saved_chat_is_in_history_and_a_missing_one_possibly_deleted(self):
        h = hist(live=["Can you draft a payment reminder for invoice 4471?"])
        kept, gone = apphistory.check(
            [
                conv("Can you draft a payment reminder for invoice 4471?"),
                conv("Move the funds to the new account before the audit."),
            ],
            h,
        )
        self.assertEqual(kept["status"], "in_history")
        self.assertEqual(gone["status"], "possibly_deleted")

    def test_case_punctuation_and_a_copy_cut_mid_word_still_match(self):
        h = hist(live=["CAN you draft a payment-reminder, for invoice 4471??"])
        cut = conv("ou draft a payment reminder for invoice 44")  # a RAM copy, cut at both ends
        self.assertEqual(apphistory.check([cut], h)[0]["status"], "in_history")

    def test_uncertain_or_short_messages_are_not_compared(self):
        h = hist(live=["something else entirely"])
        res = apphistory.check(
            [conv("hi"), conv("Move the ⟦AMBIGUOUS pos 3: funds|fund⟧ now please")], h
        )
        self.assertEqual([r["status"] for r in res], ["not_checked", "not_checked"])

    def test_no_history_means_nothing_is_flagged(self):
        self.assertEqual(
            apphistory.check([conv("Move the funds before the audit.")], {"comparable": False}),
            [None],
        )

    def test_text_left_in_a_database_file_is_reported(self):
        raw = [
            ("I02-fs-00000", b"\x00" * 40 + "Move the funds to the new account".encode("utf-16-le"))
        ]
        res = apphistory.check(
            [conv("Move the funds to the new account before the audit.")], hist(raw=raw)
        )[0]
        self.assertEqual(res["status"], "possibly_deleted")
        self.assertEqual(
            res["remnants"], [{"item": "I02-fs-00000", "offset": 40, "encoding": "utf-16-le"}]
        )


class Reading(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_classify_and_read_sqlite_json_and_log(self):
        db = self.d / "db.sqlite"
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE chats (id TEXT, title TEXT)")
        con.execute("CREATE TABLE messages (chat TEXT, content BLOB)")
        con.execute("INSERT INTO chats VALUES ('1', 'Trip planning')")
        con.execute("INSERT INTO messages VALUES ('1', ?)", ("Plan the trip to Kyoto".encode(),))
        con.commit()
        con.close()
        (self.d / "c.conversation.json").write_text(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "Draft the invoice"}]}
                    ]
                }
            )
        )
        (self.d / "app.log").write_text("ok\nDELETE /api/v1/chat/7\n")
        (self.d / "notes.txt").write_text("not app history")
        kinds = {p.name: apphistory.classify(p) for p in apphistory.scan(self.d)}
        self.assertEqual(
            kinds,
            {
                "app.log": "app_log",
                "c.conversation.json": "lmstudio_json",
                "db.sqlite": "sqlite_db",
            },
        )
        texts, rows = apphistory._sqlite_texts(db.read_bytes())
        self.assertEqual(rows, 2)
        self.assertIn("Plan the trip to Kyoto", texts)

    def test_a_deleted_row_can_leave_its_text_in_the_file(self):
        db = self.d / "db.sqlite"
        con = sqlite3.connect(db)
        con.execute("PRAGMA secure_delete = OFF")
        con.execute("CREATE TABLE messages (content TEXT)")
        con.execute("INSERT INTO messages VALUES ('DELTEST-OLLAMA-5521 is the code')")
        con.commit()
        con.execute("DELETE FROM messages")
        con.commit()
        con.close()
        data = db.read_bytes()
        texts, _ = apphistory._sqlite_texts(data)
        self.assertEqual(texts, [])  # gone from what the app shows ...
        self.assertTrue(
            apphistory._remnant([("db", data)], "DELTEST-OLLAMA-5521 is the code")
        )  # ... not from the file


if __name__ == "__main__":
    unittest.main()
