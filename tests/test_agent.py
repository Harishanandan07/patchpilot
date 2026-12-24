import json
import tempfile
import unittest
from pathlib import Path

from patchpilot.agent import run_agent
from patchpilot.events import EventLog
from patchpilot.issue import Task, load_local_bug
from patchpilot.llm import LLMError, LLMResponse, ScriptedProvider, ToolCall


class SpyProvider:
    """Wraps a provider and records every message list it is sent."""

    def __init__(self, inner):
        self.inner = inner
        self.seen = []

    def chat(self, messages, tools):
        self.seen.append(json.dumps(messages))
        return self.inner.chat(messages, tools)


class LoopingProvider:
    """A model that never stops reading files."""

    def chat(self, messages, tools):
        return LLMResponse(tool_calls=[ToolCall("x", "list_files", {"path": "."})])


class FailingProvider:
    def chat(self, messages, tools):
        raise LLMError("HTTP 400 from LLM API")


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "ws"
        self.root.mkdir()
        (self.root / "calc.py").write_text("def add(a, b):\n    return a - b\n")
        self.events = EventLog(Path(self.tmp.name) / "events", "r-test", "calc-001", echo=False)
        self.task = Task("calc-001", "add() subtracts", "add(2, 2) returns 0", "python3 run_tests.py",
                         hidden={"file": "calc.py", "line": 2, "operator": "ARITH_SWAP_SECRET"})
        self.test_runs = 0

    def tearDown(self):
        self.tmp.cleanup()

    def fake_tests(self):
        # Stand-in for the sandbox: "passes" when the bug is fixed.
        self.test_runs += 1
        ok = "a + b" in (self.root / "calc.py").read_text()
        return {"status": "passed" if ok else "failed", "duration_ms": 5,
                "output": "1 passed" if ok else "FAIL test_add: expected 4, got 0"}

    def events_list(self):
        return [json.loads(line) for line in self.events.path.read_text().splitlines()]

    def test_fixes_on_first_try(self):
        p = ScriptedProvider(steps=[
            {"tool": "read_file", "args": {"path": "calc.py"}},
            {"tool": "edit_file", "args": {"path": "calc.py", "old_text": "a - b", "new_text": "a + b"}},
            {"tool": "run_tests", "args": {}},
            {"tool": "finish", "args": {"summary": "add used minus"}},
        ])
        r = run_agent(self.task, self.root, p, self.fake_tests, self.events, max_tries=3)
        self.assertTrue(r["fixed"])
        self.assertEqual(r["tries"], 1)
        self.assertEqual(r["tool_calls"], 4)  # 3 work calls + the summary finish
        self.assertEqual(r["summary"], "add used minus")
        self.assertEqual(self.test_runs, 1)  # the passing run is reused, not repeated
        stages = [(e["component"], e["stage"], e["status"]) for e in self.events_list()]
        self.assertEqual(stages[0], ("agent", "start", "start"))
        self.assertIn(("agent", "read_file", "ok"), stages)
        self.assertIn(("kage", "run_tests", "ok"), stages)
        self.assertEqual(stages[-1], ("agent", "finish", "ok"))

    def test_retry_feeds_back_failure(self):
        steps = [
            {"tool": "edit_file", "args": {"path": "calc.py", "old_text": "a - b", "new_text": "b - a"}},
            {"tool": "finish", "args": {"summary": "swapped"}},
            {"tool": "edit_file", "args": {"path": "calc.py", "old_text": "b - a", "new_text": "a + b"}},
            {"tool": "run_tests", "args": {}},
        ]
        spy = SpyProvider(ScriptedProvider(steps=steps))
        r = run_agent(self.task, self.root, spy, self.fake_tests, self.events, max_tries=3)
        self.assertTrue(r["fixed"])
        self.assertEqual(r["tries"], 2)
        # The second attempt's prompt contains the real failure output.
        self.assertIn("attempt 2 of 3", spy.seen[2])
        self.assertIn("expected 4, got 0", spy.seen[2])
        self.assertIn(("agent", "retry", "start"),
                      [(e["component"], e["stage"], e["status"]) for e in self.events_list()])

    def test_gives_up_after_max_tries(self):
        p = ScriptedProvider(steps=[])  # gives up immediately every attempt
        r = run_agent(self.task, self.root, p, self.fake_tests, self.events, max_tries=3)
        self.assertFalse(r["fixed"])
        self.assertEqual(r["tries"], 3)
        self.assertEqual(r["final_status"], "failed")
        self.assertEqual(self.events_list()[-1]["status"], "fail")

    def test_tool_call_cap(self):
        r = run_agent(self.task, self.root, LoopingProvider(), self.fake_tests, self.events,
                      max_tries=1, max_tool_calls=25)
        self.assertEqual(r["tool_calls"], 25)
        self.assertFalse(r["fixed"])

    def test_llm_error_stops_cleanly(self):
        r = run_agent(self.task, self.root, FailingProvider(), self.fake_tests, self.events, max_tries=3)
        self.assertFalse(r["fixed"])
        self.assertEqual(r["tries"], 1)  # no point retrying a broken API call
        self.assertIn("error", [e["stage"] for e in self.events_list()])

    def test_hidden_answer_never_sent(self):
        spy = SpyProvider(ScriptedProvider(steps=[{"tool": "list_files", "args": {}}]))
        run_agent(self.task, self.root, spy, self.fake_tests, self.events, max_tries=1)
        everything = "".join(spy.seen)
        self.assertIn("add() subtracts", everything)
        self.assertNotIn("ARITH_SWAP_SECRET", everything)

    def test_local_bug_hides_answer_key(self):
        bug = Path(__file__).resolve().parents[1] / "examples" / "bugs" / "mathkit-001"
        task = load_local_bug(bug)
        self.assertEqual(task.test_command, "python3 run_tests.py")
        self.assertEqual(task.hidden["operator"], "CMP_SWAP")
        prompt_fields = task.title + task.body + task.test_command
        self.assertNotIn("CMP_SWAP", prompt_fields)
        self.assertNotIn("mathkit/numbers.py", prompt_fields)


if __name__ == "__main__":
    unittest.main()
