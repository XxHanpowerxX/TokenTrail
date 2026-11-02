"""Cluster token list, mixed prompt and llama-server failure handling, without a real server."""

import os
import socket
import sys
import tempfile
import unittest

from recovery.acquire import CLUSTER_TOKENS, MIXED_RANDOM, mixed_tokens, read_tokens
from recovery.llama_server import server


class Prompts(unittest.TestCase):
    def test_cluster_list_has_the_2172_tokens(self):
        ids = read_tokens(CLUSTER_TOKENS)
        self.assertEqual((len(ids), len(set(ids))), (2172, 2172))

    def test_mixed_prompt_holds_every_cluster_token_plus_random_ones(self):
        ids = read_tokens(CLUSTER_TOKENS)
        mixed = mixed_tokens(ids, 151936)
        self.assertEqual(len(mixed), len(ids) + MIXED_RANDOM)
        self.assertTrue(set(ids) <= set(mixed))
        self.assertEqual(mixed, mixed_tokens(ids, 151936))  # fixed seed


class LlamaServer(unittest.TestCase):
    def test_a_server_that_exits_is_reported(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        # python -m <missing module> exits at once, standing in for a failing llama-server
        with tempfile.TemporaryDirectory() as d, self.assertRaises(RuntimeError):
            log = os.path.join(d, "log")
            with server(sys.executable, "no_such_module_xyz", [], port, log):
                pass


if __name__ == "__main__":
    unittest.main()
