"""Events format, benchmark result format and cache skipping."""

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from patchpilot import __main__ as cli
from patchpilot.config import get_settings
from patchpilot.events import EventLog, new_run_id
from patchpilot.issue import Task

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class EventsTest(unittest.TestCase):
    def test_event_line_format(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, "r-20261228-101500", "mathkit-007", echo=False)
            log.emit("agent", "read_file", "ok", "mathkit/stats.py lines 1-40")
            log.emit("kage", "run_tests", "fail", "failed in 10 ms")
            lines = (Path(d) / "r-20261228-101500.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 2)
        e = json.loads(lines[0])
        self.assertEqual(list(e), ["ts", "run_id", "bug_id", "component", "stage", "status", "detail"])
        self.assertRegex(e["ts"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")
        self.assertEqual((e["component"], e["stage"], e["status"]), ("agent", "read_file", "ok"))

    def test_invalid_event_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, "r-x", "b", echo=False)
            with self.assertRaises(ValueError):
                log.emit("wizard", "start", "ok")
            with self.assertRaises(ValueError):
                log.emit("agent", "dance", "ok")

    def test_run_id_format(self):
        self.assertRegex(new_run_id(), r"^r-\d{8}-\d{6}-[0-9a-f]{4}$")


class BenchFormatTest(unittest.TestCase):
    def test_summarize_matches_section_9(self):
        tasks = [Task("mathkit-001", "", "", "", {"seed": "mathkit", "operator": "CMP_SWAP"}),
                 Task("mathkit-002", "", "", "", {"seed": "mathkit", "operator": "ARITH_SWAP"}),
                 Task("strkit-001", "", "", "", {"seed": "strkit", "operator": "CMP_SWAP"})]
        runs = {"mathkit-001": {"fixed": True, "tries": 1, "tool_calls": 5, "duration_s": 3.2, "extra": 1},
                "mathkit-002": {"fixed": True, "tries": 2, "tool_calls": 9, "duration_s": 7.0},
                "strkit-001": {"fixed": False, "tries": 3, "tool_calls": 12, "duration_s": 20.0}}
        r = cli.summarize("gemini-2.5-flash", "a", "b", tasks, runs)
        self.assertEqual(list(r), ["model", "started", "finished", "total", "fixed", "success_rate",
                                   "by_operator", "by_seed", "runs"])
        self.assertEqual((r["total"], r["fixed"], r["success_rate"]), (3, 2, 0.6667))
        self.assertEqual(r["by_operator"]["CMP_SWAP"], {"total": 2, "fixed": 1})
        self.assertEqual(r["by_seed"]["mathkit"], {"total": 2, "fixed": 2})
        self.assertEqual(r["runs"][0], {"bug_id": "mathkit-001", "fixed": True, "tries": 1,
                                        "tool_calls": 5, "duration_s": 3.2})


class BenchEndToEndTest(unittest.TestCase):
    """Runs the real bench command on the example bugs with the scripted
    provider and the unsafe local runner (no Kage needed for unit tests)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.env = {"PP_PROVIDER": "scripted", "PP_MODEL": "scripted", "PP_SANDBOX": "none",
                    "PP_SCRIPT": "", "PP_EVENTS_DIR": str(t / "events"),
                    "PP_RESULTS_DIR": str(t / "results"), "PP_WORKSPACE_DIR": str(t / "ws")}

    def tearDown(self):
        self.tmp.cleanup()

    def run_bench(self, workers):
        args = mock.Mock(bugs_dir=str(EXAMPLES / "bugs"), limit=50, workers=workers, max_tries=3)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, self.env), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            cli.cmd_bench(args, get_settings())
        return out.getvalue()

    def test_bench_then_cache(self):
        first = self.run_bench(workers=2)
        self.assertIn("0 cached", first)
        results = sorted((Path(self.tmp.name) / "results").glob("bench-*.json"))
        self.assertEqual(len(results), 1)
        data = json.loads(results[0].read_text())
        self.assertEqual((data["total"], data["fixed"]), (4, 3))
        self.assertEqual(data["by_operator"]["DROP_GUARD"], {"total": 1, "fixed": 0})
        self.assertEqual(data["by_seed"]["mathkit"], {"total": 3, "fixed": 3})
        by_id = {r["bug_id"]: r for r in data["runs"]}
        self.assertEqual(by_id["mathkit-002"]["tries"], 2)
        self.assertEqual(by_id["strkit-001"]["tries"], 3)
        self.assertEqual(len(list((Path(self.tmp.name) / "events").glob("*.jsonl"))), 4)

        # Second run: everything comes from the cache, nothing is re-run.
        second = self.run_bench(workers=2)
        self.assertIn("4 cached", second)
        self.assertIn("0 to run", second)
        self.assertEqual(len(list((Path(self.tmp.name) / "events").glob("*.jsonl"))), 4)

    def test_cache_is_per_model(self):
        self.run_bench(workers=1)
        self.env["PP_MODEL"] = "another-model"
        out = self.run_bench(workers=1)
        self.assertIn("0 cached", out)

    def test_bench_from_command_line(self):
        # Regression: run it the way a user does. On Windows, pool workers
        # start fresh and cannot find functions defined in __main__.py.
        cmd = [sys.executable, "-m", "patchpilot", "bench", str(EXAMPLES / "bugs"), "--workers", "2"]
        p = subprocess.run(cmd, cwd=EXAMPLES.parent, env={**os.environ, **self.env},
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(" of 4 ", p.stdout)
        self.assertEqual(len(list((Path(self.tmp.name) / "events").glob("*.jsonl"))), 4)


if __name__ == "__main__":
    unittest.main()
