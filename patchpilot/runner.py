"""Fixing one local bug folder: used by `fix-local` and by each `bench` worker.

This is separate from __main__.py on purpose. On Windows (and macOS) the
process pool starts fresh Python processes that import the worker function by
module name, and they cannot import it from a package's __main__.
"""

import json
import re
import shutil
from pathlib import Path

from . import sandbox
from .agent import run_agent
from .events import EventLog, new_run_id
from .issue import load_local_bug
from .llm import LLMError, make_provider

JUNK = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")


def safe_name(text):
    """Model names like 'models/gemini-2.5-flash' -> safe folder names."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def cache_path(settings, bug_id):
    # One small file per (model, bug). Written as soon as a bug finishes, so a
    # crashed or interrupted benchmark never redoes (and re-pays for) work.
    return Path(settings.results_dir) / "cache" / safe_name(settings.model) / f"{bug_id}.json"


def fix_local(bug_dir, settings, max_tries=3, echo=True):
    task = load_local_bug(bug_dir)
    run_id = new_run_id()
    workdir = Path(settings.workspace_dir) / run_id
    # Work on a copy: the original bug folder must stay buggy so the
    # benchmark can be re-run with another model.
    shutil.copytree(Path(bug_dir) / "repo", workdir, ignore=JUNK)
    events = EventLog(settings.events_dir, run_id, task.bug_id, echo=echo)
    if echo:
        print(f"[AGENT] run {run_id}: bug {task.bug_id} -> workspace {workdir}", flush=True)
    try:
        provider = make_provider(settings, task.bug_id)
        result = run_agent(task, workdir, provider,
                           lambda: sandbox.run_tests(settings, workdir, task.test_command),
                           events, max_tries=max_tries)
    except LLMError as e:
        events.emit("agent", "error", "fail", str(e))
        result = {"bug_id": task.bug_id, "fixed": False, "tries": 0, "tool_calls": 0,
                  "duration_s": 0, "final_status": "error", "error": str(e)}
    result.update({"run_id": run_id, "model": settings.model,
                   "seed": task.hidden.get("seed"), "operator": task.hidden.get("operator")})
    # Do not cache setup/API errors: those say nothing about the model's skill.
    if "error" not in result:
        cp = cache_path(settings, task.bug_id)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def bench_worker(bug_dir, settings, max_tries):
    """Runs in a separate process. Logs are off because 4 processes printing
    at once is unreadable; the parent prints one line per finished bug."""
    try:
        return fix_local(bug_dir, settings, max_tries, echo=False)
    except Exception as e:  # one broken bug folder must not kill the benchmark
        return {"bug_id": Path(bug_dir).name, "fixed": False, "tries": 0, "tool_calls": 0,
                "duration_s": 0, "error": f"{type(e).__name__}: {e}"}
