"""Command line: python -m patchpilot fix | fix-local | bench

  fix ISSUE_URL [--max-tries 3] [--no-pr]   GitHub issue on YOUR test repo -> PR
  fix-local BUG_DIR [--max-tries 3]         BugForge bug folder -> fix -> test
  bench BUGS_DIR [--limit 50] [--workers 4] many bug folders -> results/bench-*.json
"""

import argparse
import json
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from . import sandbox
from .agent import run_agent
from .config import get_settings
from .events import EventLog, new_run_id, now_iso
from .github import Git, GitHub, GitHubError
from .issue import load_local_bug, parse_issue_url, task_from_github
from .llm import LLMError, make_provider

JUNK = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")


def safe_name(text):
    """Model names like 'models/gemini-2.5-flash' -> safe folder names."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def cache_path(settings, bug_id):
    # One small file per (model, bug). Written as soon as a bug finishes, so a
    # crashed or interrupted benchmark never redoes (and re-pays for) work.
    return Path(settings.results_dir) / "cache" / safe_name(settings.model) / f"{bug_id}.json"


def print_sandbox_mode(settings):
    if settings.sandbox == "none":
        print("[KAGE] sandbox: NONE (dev mode, unsafe)", flush=True)
    else:
        print(f"[KAGE] sandbox: kage at {settings.kage_bin}", flush=True)


# ---------------------------------------------------------------------------
# fix-local
# ---------------------------------------------------------------------------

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


def cmd_fix_local(args, settings):
    print_sandbox_mode(settings)
    r = fix_local(args.bug_dir, settings, args.max_tries)
    verdict = "FIXED" if r["fixed"] else "NOT FIXED"
    print(f"[AGENT] {r['bug_id']}: {verdict} after {r['tries']} tries, {r['tool_calls']} tool calls, "
          f"{r['duration_s']} s (events/{r['run_id']}.jsonl)")
    return 0 if r["fixed"] else 1


# ---------------------------------------------------------------------------
# bench
# ---------------------------------------------------------------------------

def _bench_worker(bug_dir, settings, max_tries):
    """Runs in a separate process. Logs are off because 4 processes printing
    at once is unreadable; the parent prints one line per finished bug."""
    try:
        return fix_local(bug_dir, settings, max_tries, echo=False)
    except Exception as e:  # one broken bug folder must not kill the benchmark
        return {"bug_id": Path(bug_dir).name, "fixed": False, "tries": 0, "tool_calls": 0,
                "duration_s": 0, "error": f"{type(e).__name__}: {e}"}


def summarize(model, started, finished, bugs, runs_by_id):
    """Build the section-9 benchmark JSON. `bugs` is a list of Task objects."""
    by_operator, by_seed, runs = {}, {}, []
    fixed_total = 0
    for task in bugs:
        r = runs_by_id[task.bug_id]
        fixed = bool(r.get("fixed"))
        fixed_total += fixed
        for table, key in ((by_operator, task.hidden.get("operator") or "UNKNOWN"),
                           (by_seed, task.hidden.get("seed") or "UNKNOWN")):
            row = table.setdefault(key, {"total": 0, "fixed": 0})
            row["total"] += 1
            row["fixed"] += int(fixed)
        runs.append({"bug_id": task.bug_id, "fixed": fixed, "tries": r.get("tries", 0),
                     "tool_calls": r.get("tool_calls", 0), "duration_s": r.get("duration_s", 0)})
    total = len(bugs)
    return {"model": model, "started": started, "finished": finished,
            "total": total, "fixed": fixed_total,
            "success_rate": round(fixed_total / total, 4) if total else 0.0,
            "by_operator": by_operator, "by_seed": by_seed, "runs": runs}


def find_bug_dirs(bugs_dir):
    return sorted(p for p in Path(bugs_dir).iterdir() if (p / "bug.json").is_file())


def cmd_bench(args, settings):
    print_sandbox_mode(settings)
    bug_dirs = find_bug_dirs(args.bugs_dir)[: args.limit]
    if not bug_dirs:
        print(f"[BATCH] no bug folders found in {args.bugs_dir}")
        return 1
    tasks = {d: load_local_bug(d) for d in bug_dirs}
    runs_by_id, todo = {}, []
    for d, task in tasks.items():
        cp = cache_path(settings, task.bug_id)
        if cp.is_file():
            runs_by_id[task.bug_id] = json.loads(cp.read_text(encoding="utf-8"))
        else:
            todo.append(d)
    print(f"[BATCH] {len(bug_dirs)} bugs, {len(runs_by_id)} cached for model '{settings.model}', "
          f"{len(todo)} to run with {args.workers} workers", flush=True)

    started = now_iso()
    errors = 0
    # A process pool, not threads: each bug runs subprocesses and file I/O and
    # is fully independent, and processes cannot share state by accident.
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(_bench_worker, str(d), settings, args.max_tries): d for d in todo}
        for fut in as_completed(futures):
            r = fut.result()
            runs_by_id[tasks[futures[fut]].bug_id] = r
            if "error" in r:
                errors += 1
                print(f"[BATCH] {r['bug_id']}: ERROR {r['error']}", flush=True)
            else:
                print(f"[BATCH] {r['bug_id']}: {'FIXED' if r['fixed'] else 'not fixed'} "
                      f"(tries {r['tries']}, tool calls {r['tool_calls']}, {r['duration_s']} s)", flush=True)
    finished = now_iso()

    result = summarize(settings.model, started, finished, list(tasks.values()), runs_by_id)
    out_dir = Path(settings.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = out_dir / f"bench-{stamp}.json"
    n = 2
    while out.exists():  # two runs in the same second must not overwrite each other
        out = out_dir / f"bench-{stamp}-{n}.json"
        n += 1
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    fixed_runs = [r for r in result["runs"] if r["fixed"]]
    print(f"[BATCH] fixed {result['fixed']} of {result['total']} "
          f"({result['success_rate'] * 100:.0f}%) -> {out}")
    if fixed_runs:
        n = len(fixed_runs)
        print(f"[BATCH] per fixed bug: avg tries {sum(r['tries'] for r in fixed_runs) / n:.2f}, "
              f"avg tool calls {sum(r['tool_calls'] for r in fixed_runs) / n:.1f}, "
              f"avg time {sum(r['duration_s'] for r in fixed_runs) / n:.1f} s")
    if errors:
        print(f"[BATCH] {errors} bug(s) hit setup/API errors and were not cached")
    return 0


# ---------------------------------------------------------------------------
# fix (GitHub)
# ---------------------------------------------------------------------------

PR_BODY = """## PatchPilot fix for #{number}

**Issue:** {title}

**What changed:** {summary}

**Tests:** `{test_command}` -> **{status}** (run inside the Kage sandbox; {tries} attempt(s), {calls} tool calls)

---
Opened automatically by PatchPilot. Please review before merging.

Fixes #{number}
"""


def cmd_fix(args, settings):
    owner, repo, number = parse_issue_url(args.issue_url)
    gh = GitHub(settings.github_token)
    gh.check_allowed(owner, settings.allowed_owners)  # safety rule: own repos only
    task = task_from_github(gh, args.issue_url, settings.test_command)
    print(f"[AGENT] issue #{number}: {task.title}", flush=True)
    print_sandbox_mode(settings)

    run_id = new_run_id()
    workdir = Path(settings.workspace_dir) / run_id
    workdir.parent.mkdir(parents=True, exist_ok=True)
    events = EventLog(settings.events_dir, run_id, task.bug_id)
    git = Git(settings.github_token)
    try:
        print(f"[AGENT] cloning {owner}/{repo} into {workdir}", flush=True)
        git.clone(owner, repo, workdir)
        provider = make_provider(settings, task.bug_id)
        r = run_agent(task, workdir, provider,
                      lambda: sandbox.run_tests(settings, workdir, task.test_command),
                      events, max_tries=args.max_tries)
        if not r["fixed"]:
            print(f"[AGENT] not fixed after {r['tries']} tries; no PR opened.")
            return 1
        if args.no_pr:
            print(f"[AGENT] fixed! (--no-pr) changes are in {workdir}")
            return 0
        # Test caches created inside the box should not end up in the commit.
        for junk in list(workdir.rglob("__pycache__")) + list(workdir.rglob(".pytest_cache")):
            shutil.rmtree(junk, ignore_errors=True)
        if not git.has_changes(workdir):
            print("[AGENT] tests pass but nothing changed; no PR needed.")
            return 0
        branch = f"patchpilot/issue-{number}"
        git.create_branch(workdir, branch)
        git.commit_all(workdir, f"Fix #{number}: {task.title}\n\n{r['summary']}")
        git.push(workdir, branch)
        base = gh.get_repo(owner, repo).get("default_branch", "main")
        pr = gh.create_pull(owner, repo, branch, base, f"PatchPilot: fix #{number} {task.title}",
                            PR_BODY.format(number=number, title=task.title,
                                           summary=r["summary"] or "(no summary)",
                                           test_command=task.test_command, status=r["final_status"],
                                           tries=r["tries"], calls=r["tool_calls"]))
        events.emit("agent", "pr", "ok", pr.get("html_url", ""))
        print(f"[AGENT] pull request opened: {pr.get('html_url')}")
        return 0
    except (GitHubError, LLMError) as e:
        events.emit("agent", "error", "fail", str(e))
        print(f"[AGENT] error: {e}", file=sys.stderr)
        return 1
    finally:
        git.cleanup()


# ---------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(prog="patchpilot", description="PatchPilot - an AI agent that fixes bugs")
    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fix", help="fix a GitHub issue on your own test repo and open a PR")
    f.add_argument("issue_url")
    f.add_argument("--max-tries", type=int, default=3)
    f.add_argument("--no-pr", action="store_true", help="fix and test, but do not push or open a PR")

    fl = sub.add_parser("fix-local", help="fix a local BugForge bug folder")
    fl.add_argument("bug_dir")
    fl.add_argument("--max-tries", type=int, default=3)

    b = sub.add_parser("bench", help="run many bug folders and write results/bench-*.json")
    b.add_argument("bugs_dir")
    b.add_argument("--limit", type=int, default=50)
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--max-tries", type=int, default=3)

    args = p.parse_args(argv)
    if getattr(args, "max_tries", 1) < 1 or getattr(args, "max_tries", 1) > 3:
        # Cost rule from the project bible: never more than 3 tries per bug.
        p.error("--max-tries must be between 1 and 3")
    settings = get_settings()
    try:
        if args.command == "fix":
            return cmd_fix(args, settings)
        if args.command == "fix-local":
            return cmd_fix_local(args, settings)
        return cmd_bench(args, settings)
    except (ValueError, FileNotFoundError, GitHubError) as e:
        print(f"[AGENT] error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
