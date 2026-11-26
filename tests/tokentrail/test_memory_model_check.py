"""The report's model check for a memory image.

RAM has no session header, so the model is the one that rebuilt the most.
"""

import unittest

from tokentrail.report_html import _memory_model_check

SHAPE = {
    "name": "Qwen3 8B",
    "architecture": "qwen3",
    "file_type": "Q4_K_M",
    "n_layer": 36,
    "n_vocab": 151936,
}


def result(e2=(), token_runs=0):
    return {
        "ingest": "I01",
        "input": "/case/case04.dmp",
        "status": "ok",
        "model": {"path": "/models/Qwen3-8B-Q4_K_M.gguf", "sha256": "ab" * 32, "shape": SHAPE},
        "found": {"kv_v_cells": sum(x["cells_read"] for x in e2), "token_runs": token_runs},
        "e2_sessions": list(e2),
        "candidates": [
            {
                "path": "/models/Qwen3-8B-Q4_K_M.gguf",
                "found": {"kv_v_cells": 268, "token_runs": token_runs},
            },
            {"path": "/models/Llama-3-8B.gguf", "found": {"kv_v_cells": 0, "token_runs": 0}},
            {"path": "/models/broken.gguf", "error": "ValueError: not a GGUF file"},
        ],
    }


class MemoryModelCheck(unittest.TestCase):
    def test_e2_at_the_noise_floor_is_the_exact_file(self):
        page = _memory_model_check(
            result(
                [{"id": "mem-kv-0", "cache_type": "f16", "cells_read": 268, "median_v_gap": 3e-5}]
            )
        )
        self.assertIn("I01 (memory image <code>case04.dmp</code>): ✔ exact file", page)
        self.assertIn("<tr><td>Quantisation (file type)</td><td>Q4_K_M</td></tr>", page)
        self.assertIn(
            "<td>mem-kv-0</td><td>f16</td><td>268</td><td>3.00e-05 (0.0030%)</td>"
            "<td>exact file</td>",
            page,
        )
        self.assertIn("<td><code>Qwen3-8B-Q4_K_M.gguf</code></td><td>used</td><td>268</td>", page)
        self.assertIn(
            "<td><code>Llama-3-8B.gguf</code></td><td>not used</td><td>0</td><td>0</td>"
            "<td>rebuilt less</td>",
            page,
        )
        self.assertIn(
            "<td>failed</td><td>-</td><td>-</td><td>ValueError: not a GGUF file</td>", page
        )

    def test_e2_above_the_noise_floor_is_another_file_of_the_same_model(self):
        page = _memory_model_check(
            result(
                [{"id": "mem-kv-0", "cache_type": "f16", "cells_read": 10, "median_v_gap": 0.02}]
            )
        )
        self.assertIn("⚠ same model, another file", page)

    def test_word_lists_alone_show_only_the_vocabulary(self):
        page = _memory_model_check(result(token_runs=4))
        self.assertIn("⚠ vocabulary only", page)
        self.assertIn("does not prove the exact file", page)
        self.assertNotIn("E2 conversation", page)

    def test_failed_recovery_is_not_checked(self):
        page = _memory_model_check(
            {
                "ingest": "I01",
                "input": "x.dmp",
                "status": "failed",
                "error": "RuntimeError: hash check failed",
            }
        )
        self.assertIn("⚠ not checked", page)
        self.assertIn("hash check failed", page)


if __name__ == "__main__":
    unittest.main()
