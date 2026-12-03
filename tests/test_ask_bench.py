"""The Ask bench seals each request to the evaluator and walks the aspect list."""

import builtins
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ask"))

import bench_ask  # noqa: E402


def _openssl(*args):
    subprocess.run(["openssl", *args], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class AskBenchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "inbox").mkdir()
        self.key = self.root / "key.pem"
        _openssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(self.key),
                 "-out", str(self.root / "recipient.pem"), "-days", "1", "-subj", "/CN=throwaway")
        der = subprocess.run(["openssl", "x509", "-in", str(self.root / "recipient.pem"), "-outform", "DER"],
                             check=True, stdout=subprocess.PIPE).stdout
        import hashlib
        (self.root / "recipient.sha256").write_text(hashlib.sha256(der).hexdigest() + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, lines, *extra):
        answers = iter(lines)

        def fake_input(prompt=""):
            try:
                return next(answers)
            except StopIteration:
                raise EOFError

        with mock.patch.object(builtins, "input", fake_input), redirect_stdout(io.StringIO()):
            return bench_ask.main(["--root", str(self.root), *extra])

    def _records(self):
        out = []
        for f in sorted((self.root / "inbox").glob("*.cms"), key=lambda p: p.stat().st_mtime_ns):
            plain = subprocess.run(["openssl", "cms", "-decrypt", "-inform", "DER", "-in", str(f),
                                    "-inkey", str(self.key), "-recip", str(self.root / "recipient.pem")],
                                   check=True, stdout=subprocess.PIPE).stdout
            out.append(json.loads(plain))
        return out

    def test_seals_requests_with_their_case_numbers(self):
        self._run(["open the calculator plz", "/skip", "/back", "ouvre le bloc-notes", "/done"], "--start", "19")
        records = self._records()
        self.assertEqual([r["bench_case"] for r in records], [19, 20])
        self.assertEqual(records[1]["request"], "ouvre le bloc-notes")
        self.assertEqual(records[0]["source"], "kilix-bench-ask")

    def test_no_plaintext_is_written(self):
        self._run(["a very distinctive sentence", "/done"])
        for f in self.root.rglob("*"):
            if f.is_file() and f.name != "key.pem":
                self.assertNotIn(b"distinctive", f.read_bytes(), f.name)

    def test_refuses_a_certificate_that_does_not_match(self):
        (self.root / "recipient.sha256").write_text("0" * 64 + "\n")
        with self.assertRaises(SystemExit):
            self._run(["anything"])
        self.assertEqual(list((self.root / "inbox").iterdir()), [])

    def test_aspect_list_is_numbered_in_order(self):
        rows = bench_ask.load_aspects(bench_ask.HERE / "aspects.tsv")
        self.assertEqual([r[0] for r in rows], list(range(1, len(rows) + 1)))
        self.assertGreaterEqual(sum(1 for r in rows if r[1] == "no-act"), 8)


if __name__ == "__main__":
    unittest.main()
