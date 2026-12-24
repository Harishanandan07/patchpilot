"""The agent loop.

All prompts live at the top of this file so they are easy to find and show.

The loop in one sentence: ask the model what to do, run the tool it asked
for, send the result back, repeat, until it finishes, runs out of tool calls,
or the tests pass. Then WE run the tests to check, and retry if they fail.
"""

import time

from .llm import LLMError, assistant_message, chat
from .tools import TOOL_SCHEMAS, Workspace

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are PatchPilot, a careful software engineer who fixes bugs in Python repositories.

You can only act through the tools you are given:
- list_files, read_file, search_code: look around. Read before you edit.
- edit_file: replace ONE exact snippet. old_text must match the file exactly once,
  including indentation. Make the smallest change that fixes the bug.
- run_tests: run the test suite in a sandbox and see the result.
- finish: call when the tests pass, or when you cannot make progress.

Rules:
- Fix the source code, never the tests. Do not delete or weaken tests.
- Do not add new dependencies or files unless truly needed.
- After editing, call run_tests to check your fix.
"""

TASK_PROMPT = """Fix this issue.

Issue title: {title}

Issue description:
{body}

The tests are run with: {test_command}
Start by listing the files, then find and read the code related to the issue."""

RETRY_PROMPT = """

NOTE: This is attempt {attempt} of {max_tries}. Your previous attempt did not make the tests pass.
Your earlier edits are still in the files. The last test run ended with status '{status}':
--- test output (last lines) ---
{output}
--- end ---
Read the relevant code again and try a different fix."""

NUDGE_PROMPT = "Please continue by calling one of the tools. Call finish if you are done."

SUMMARY_PROMPT = ("The tests pass now. Call finish with a short summary: what the bug was "
                  "and what you changed.")

MAX_TOOL_CALLS = 25  # per attempt; keeps cost bounded even if the model loops


def _detail(name, args, result):
    """Short human-readable description of a tool call for the event log."""
    a = args or {}
    if name == "read_file":
        s = a.get("start_line") or 1
        e = a.get("end_line") or "end"
        d = f"{a.get('path')} lines {s}-{e}"
    elif name == "list_files":
        d = a.get("path") or "."
    elif name == "search_code":
        d = f"'{a.get('text')}'"
    elif name == "edit_file":
        d = str(a.get("path"))
    elif name == "finish":
        d = a.get("summary", "")
    else:
        d = ""
    if result.startswith("ERROR"):
        d = f"{d} -> {result}"
    return d


def run_agent(task, workdir, provider, run_tests_fn, events, max_tries=3,
              max_tool_calls=MAX_TOOL_CALLS):
    """Try to fix `task` inside `workdir`.

    run_tests_fn() runs the tests in the sandbox and returns a dict with
    "status" and "output". Returns a result dict for the benchmark.
    """
    started = time.monotonic()
    total_calls = 0
    failure = None
    summary = ""
    verdict = {"status": "error", "output": ""}

    def sandboxed_tests():
        # Wrap the sandbox call so every test run shows up as a Kage event.
        events.emit("kage", "run_tests", "start", "running tests in the cage")
        r = run_tests_fn()
        ok = r["status"] == "passed"
        events.emit("kage", "run_tests", "ok" if ok else "fail",
                    f"{r['status']} in {r.get('duration_ms', 0)} ms")
        return r

    events.emit("agent", "start", "start", task.title)
    attempt = 0
    for attempt in range(1, max_tries + 1):
        if attempt > 1:
            events.emit("agent", "retry", "start", f"attempt {attempt} of {max_tries}")
        prompt = TASK_PROMPT.format(title=task.title, body=task.body, test_command=task.test_command)
        if failure:
            prompt += RETRY_PROMPT.format(attempt=attempt, max_tries=max_tries,
                                          status=failure["status"], output=failure["output"])
        # Fresh conversation each attempt: old reasoning that led to a wrong
        # fix would only mislead; the failure output carries the lesson.
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}]
        ws = Workspace(workdir, run_tests_fn=sandboxed_tests)
        calls = 0
        idle_turns = 0
        tests_passed = False
        dirty = True  # has code changed since the last passing test run?

        try:
            while calls < max_tool_calls and not ws.finished and not tests_passed:
                resp = chat(messages, TOOL_SCHEMAS, provider)
                messages.append(assistant_message(resp))
                if not resp.tool_calls:
                    # A text-only answer: nudge once, then give up this attempt.
                    idle_turns += 1
                    if idle_turns >= 2:
                        break
                    messages.append({"role": "user", "content": NUDGE_PROMPT})
                    continue
                for call in resp.tool_calls:
                    calls += 1
                    result = ws.call(call.name, call.args)
                    stage = call.name if call.name in {t["name"] for t in TOOL_SCHEMAS} else "error"
                    if stage not in ("run_tests", "finish"):  # those log themselves
                        events.emit("agent", stage, "fail" if result.startswith("ERROR") else "ok",
                                    _detail(call.name, call.args, result))
                    if call.name == "edit_file" and not result.startswith("ERROR"):
                        dirty = True
                    if call.name == "run_tests" and ws.last_test:
                        tests_passed = ws.last_test["status"] == "passed"
                        dirty = False
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "name": call.name, "content": result})
            if tests_passed and not ws.finished:
                # One extra, cheap turn so the model can explain its change.
                # The summary becomes the commit message / PR description.
                messages.append({"role": "user", "content": SUMMARY_PROMPT})
                resp = chat(messages, TOOL_SCHEMAS, provider)
                for call in resp.tool_calls:
                    if call.name == "finish":
                        calls += 1
                        ws.call("finish", call.args)
                if not ws.summary and resp.text:
                    ws.summary = resp.text.strip()
        except LLMError as e:
            events.emit("agent", "error", "fail", str(e))
            failure = {"status": "error", "output": str(e)}
            break  # API problems will not fix themselves by retrying the bug

        total_calls += calls
        summary = ws.summary  # only the latest attempt's explanation matters
        # Never trust the model's "done": verify with our own test run,
        # unless its last action was a passing test run on unchanged code.
        if tests_passed and not dirty:
            verdict = ws.last_test
        else:
            verdict = sandboxed_tests()
        if verdict["status"] == "passed":
            break
        failure = verdict

    fixed = verdict["status"] == "passed"
    events.emit("agent", "finish", "ok" if fixed else "fail",
                (summary or ("tests pass" if fixed else f"not fixed ({verdict['status']})")))
    return {
        "bug_id": task.bug_id,
        "fixed": fixed,
        "tries": attempt,
        "tool_calls": total_calls,
        "duration_s": round(time.monotonic() - started, 2),
        "final_status": verdict["status"],
        "summary": summary,
        "test_output": verdict.get("output", "")[-2000:],
    }
