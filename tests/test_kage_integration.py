"""End-to-end through the real Kage sandbox. Skipped when Kage is not built
or we cannot run it (it needs root, or passwordless sudo)."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from patchpilot import __main__ as cli
from patchpilot import sandbox
from patchpilot.config import get_settings

BUG = Path(__file__).resolve().parents[1] / "examples" / "bugs" / "mathkit-001"


def kage_usable():
    s = get_settings()
    return Path(s.kage_bin).is_file() and hasattr(os, "geteuid") and os.geteuid() == 0


@unittest.skipUnless(kage_usable(), "Kage not built or not running as root")
class KageIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.env = {"PP_PROVIDER": "scripted", "PP_MODEL": "scripted-kage-test", "PP_SANDBOX": "kage",
                    "PP_SCRIPT": "", "PP_EVENTS_DIR": str(t / "events"),
                    "PP_RESULTS_DIR": str(t / "results"), "PP_WORKSPACE_DIR": str(t / "ws")}

    def tearDown(self):
        self.tmp.cleanup()

    def test_buggy_repo_fails_in_kage(self):
        work = Path(self.tmp.name) / "repo"
        shutil.copytree(BUG / "repo", work)
        with mock.patch.dict(os.environ, self.env):
            r = sandbox.run_tests(get_settings(), work, "python3 run_tests.py; hostname")
        self.assertEqual(r["status"], "passed")  # last command (hostname) decides the exit code
        self.assertIn("FAIL tests/test_numbers.py::test_is_prime_squares", r["output"])
        self.assertIn("kage", r["output"].splitlines()[-1])

    def test_fix_local_through_kage(self):
        with mock.patch.dict(os.environ, self.env):
            r = cli.fix_local(BUG, get_settings(), max_tries=3, echo=False)
        self.assertTrue(r["fixed"], r.get("test_output"))
        self.assertEqual(r["final_status"], "passed")


if __name__ == "__main__":
    unittest.main()
