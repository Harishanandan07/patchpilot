import os
import tempfile
import unittest
from pathlib import Path

from patchpilot.tools import Workspace


class ToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.root = base / "repo"
        (self.root / "pkg").mkdir(parents=True)
        (self.root / "pkg" / "a.py").write_text("def f(x):\n    return x - 1\n\ndef g(x):\n    return x\n")
        (self.root / "pkg" / "dup.py").write_text("x = 1\nx = 1\n")
        (self.root / ".env").write_text("GEMINI_API_KEY=secret\n")
        (self.root / ".git").mkdir()
        (self.root / ".git" / "config").write_text("token=secret\n")
        (base / "outside.txt").write_text("outside secret\n")
        self.ws = Workspace(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    # --- path confinement ---------------------------------------------------

    def test_rejects_parent_dir(self):
        self.assertTrue(self.ws.call("read_file", {"path": "../outside.txt"}).startswith("ERROR"))
        self.assertTrue(self.ws.call("read_file", {"path": "pkg/../../outside.txt"}).startswith("ERROR"))

    def test_rejects_absolute_path(self):
        out = self.ws.call("read_file", {"path": str(Path(self.tmp.name) / "outside.txt")})
        self.assertTrue(out.startswith("ERROR"))
        self.assertTrue(self.ws.call("read_file", {"path": "/etc/passwd"}).startswith("ERROR"))
        self.assertTrue(self.ws.call("list_files", {"path": "~"}).startswith("ERROR"))

    def test_rejects_symlink_escape(self):
        os.symlink(Path(self.tmp.name) / "outside.txt", self.root / "link.txt")
        out = self.ws.call("read_file", {"path": "link.txt"})
        self.assertTrue(out.startswith("ERROR"), out)
        os.symlink(Path(self.tmp.name), self.root / "linkdir")
        self.assertTrue(self.ws.call("list_files", {"path": "linkdir"}).startswith("ERROR"))
        # The escaping symlinks never show up in search results either.
        self.assertNotIn("outside secret", self.ws.call("search_code", {"text": "secret"}))

    def test_secrets_hidden(self):
        listing = self.ws.call("list_files", {"path": "."})
        self.assertNotIn(".env", listing)
        self.assertNotIn(".git", listing)
        self.assertTrue(self.ws.call("read_file", {"path": ".env"}).startswith("ERROR"))
        self.assertTrue(self.ws.call("read_file", {"path": ".git/config"}).startswith("ERROR"))
        self.assertIn("no matches", self.ws.call("search_code", {"text": "secret"}))

    def test_edit_cannot_escape(self):
        out = self.ws.call("edit_file", {"path": "../outside.txt", "old_text": "outside", "new_text": "x"})
        self.assertTrue(out.startswith("ERROR"))
        self.assertEqual((Path(self.tmp.name) / "outside.txt").read_text(), "outside secret\n")

    # --- normal behaviour --------------------------------------------------------

    def test_list_files(self):
        self.assertEqual(self.ws.call("list_files", {}).splitlines(), ["pkg/a.py", "pkg/dup.py"])

    def test_read_file_numbered_range(self):
        out = self.ws.call("read_file", {"path": "pkg/a.py", "start_line": 2, "end_line": 2})
        self.assertIn("lines 2-2 of 5", out)
        self.assertIn("2|     return x - 1", out)
        self.assertNotIn("def f", out)

    def test_read_missing_file(self):
        self.assertIn("not found", self.ws.call("read_file", {"path": "nope.py"}))

    def test_search_code(self):
        out = self.ws.call("search_code", {"text": "return x"})
        self.assertIn("pkg/a.py:2: return x - 1", out)
        self.assertIn("pkg/a.py:5: return x", out)

    def test_edit_exact_match_once(self):
        out = self.ws.call("edit_file", {"path": "pkg/a.py", "old_text": "return x - 1", "new_text": "return x + 1"})
        self.assertTrue(out.startswith("edited"), out)
        self.assertIn("return x + 1", (self.root / "pkg" / "a.py").read_text())

    def test_edit_no_match(self):
        before = (self.root / "pkg" / "a.py").read_text()
        out = self.ws.call("edit_file", {"path": "pkg/a.py", "old_text": "return x * 2", "new_text": "y"})
        self.assertIn("not found", out)
        self.assertEqual(before, (self.root / "pkg" / "a.py").read_text())

    def test_edit_multiple_matches_rejected(self):
        out = self.ws.call("edit_file", {"path": "pkg/dup.py", "old_text": "x = 1", "new_text": "x = 2"})
        self.assertIn("matches 2 places", out)
        self.assertEqual("x = 1\nx = 1\n", (self.root / "pkg" / "dup.py").read_text())

    def test_bad_arguments_and_unknown_tool(self):
        self.assertIn("bad arguments", self.ws.call("read_file", {"file": "pkg/a.py"}))
        self.assertIn("unknown tool", self.ws.call("rm_rf", {}))

    def test_output_truncated(self):
        (self.root / "big.py").write_text("\n".join("x" * 100 for _ in range(500)))
        out = self.ws.call("read_file", {"path": "big.py"})
        self.assertLess(len(out), 8200)
        self.assertIn("truncated", out)

    def test_run_tests_and_finish(self):
        ws = Workspace(self.root, run_tests_fn=lambda: {"status": "failed", "output": "1 failed"})
        self.assertIn("status: failed", ws.call("run_tests", {}))
        self.assertEqual(ws.last_test["status"], "failed")
        ws.call("finish", {"summary": "done"})
        self.assertTrue(ws.finished)
        self.assertEqual(ws.summary, "done")


if __name__ == "__main__":
    unittest.main()
