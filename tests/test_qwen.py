"""The catalog offer is lazy, identifies the actual file and uses a full slot."""
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from kilix_bench.yesno import qwen, worker
from kilix_bench.yesno.records import model_id


class SharedModel(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="bench model ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "assets" / qwen.ID / qwen.FILE
        self.path.parent.mkdir(parents=True)
        with self.path.open("wb") as handle:
            handle.truncate(2_740_937_888)
        self.record = dict(verified=qwen.ID, root=str(self.root), manifest_digest=qwen.MANIFEST,
                           declared_files_verified=2)

    def test_one_choice_without_setup(self):
        with patch.dict(os.environ, PUZZLLM_MODEL=str(self.path), KILIX_LLM_MODELS_DIR=str(self.root)), \
                patch("subprocess.Popen") as start:
            self.assertEqual(worker.local_models("llama.cpp"), [qwen.ID])
            self.assertEqual(model_id("llama.cpp", qwen.ID), qwen.ID)
            start.assert_not_called()

    def test_selection_resolves_actual_path_for_snapshot(self):
        binding = dict(asset_id=qwen.ID, manifest_digest=qwen.MANIFEST)
        record = dict(root=str(self.root), binding=binding)
        with patch("subprocess.run", return_value=Mock(stdout=json.dumps(record))) as show:
            path = qwen.locate(verify=False)
            self.assertEqual(path, self.path)
            self.assertEqual(worker.gguf_snapshot(path)[0], [path])
            self.assertEqual(show.call_args.args[0], ["kilix", "models", "show", qwen.ID])

    def test_worker_rejects_missing_receipt_wrong_revision_and_mismatched_path(self):
        with patch("subprocess.Popen") as start, patch("subprocess.run") as verify:
            verify.side_effect = subprocess.CalledProcessError(2, "kilix")
            with self.assertRaisesRegex(RuntimeError, "kilix models install"):
                with worker.llama_server(qwen.ID, self.root, self.fail):
                    self.fail("failed verification was ignored")
            verify.side_effect = None
            verify.return_value.stdout = json.dumps({**self.record, "manifest_digest": "other"})
            with self.assertRaises(RuntimeError):
                qwen.command(self.path, 1234)
            verify.return_value.stdout = json.dumps(self.record)
            with self.assertRaises(ValueError):
                qwen.command(self.root / qwen.FILE, 1234)
            self.path.write_bytes(b"short")
            with self.assertRaises(RuntimeError):
                qwen.command(qwen.ID, 1234)
            start.assert_not_called()

    def test_worker_starts_and_stops_the_pinned_runtime(self):
        response = BytesIO(json.dumps({"data": [{"id": qwen.FILE}]}).encode())
        process = Mock()
        process.poll.return_value = None
        with patch("subprocess.run", return_value=Mock(stdout=json.dumps(self.record))) as verify, \
                patch("subprocess.Popen", return_value=process) as start, \
                patch.object(worker, "request", return_value=response), \
                patch.object(worker, "stop_child") as stop:
            with worker.llama_server(str(self.path), self.root, lambda _: None) as (url, alias):
                argv = start.call_args.args[0]
                self.assertEqual(verify.call_args.args[0], ["kilix", "models", "verify", qwen.ID])
                self.assertEqual(argv[:3], ["kilix", "llama", "serve"])
                for name, value in (("--model", str(self.path)), ("--model-id", qwen.ID),
                                    ("--ctx", "32768"), ("--host", "127.0.0.1")):
                    self.assertEqual(argv[argv.index(name) + 1], value)
                self.assertEqual(alias, qwen.FILE)
                self.assertEqual(url, "http://127.0.0.1:" + argv[argv.index("--port") + 1])
            stop.assert_called_once_with(process)

    def test_other_ggufs_keep_their_context(self):
        other = self.root / "other.gguf"
        other.touch()
        with patch.dict(os.environ, PUZZLLM_LLAMA_SERVER="llama-server"):
            _, args, _, _ = worker.local_command(other, 1234, 4096)
        self.assertEqual(args[args.index("--ctx-size") + 1], "4096")
