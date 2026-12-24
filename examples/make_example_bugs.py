"""Build the example bug folders in examples/bugs/ from examples/seed/.

This is a hand-written stand-in for BugForge: each bug is one planted change
in a copy of a seed library, saved in BugForge's format (repo/ + bug.json).
It lets you try `fix-local` and `bench` before BugForge exists.

    python3 examples/make_example_bugs.py
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = HERE / "seed"
OUT = HERE / "bugs"

BUGS = [
    {
        "id": "mathkit-001", "seed": "mathkit", "operator": "CMP_SWAP",
        "file": "mathkit/numbers.py", "old": "while i * i <= n:", "new": "while i * i < n:",
        "failing_tests": ["tests/test_numbers.py::test_is_prime_squares"],
        "issue_title": "is_prime() says perfect squares like 9 are prime",
        "issue_body": ("Running test_is_prime_squares fails: AssertionError: is_prime(9) should be False. "
                       "Squares of primes (9, 25, 49) are reported as prime numbers."),
    },
    {
        "id": "mathkit-002", "seed": "mathkit", "operator": "ARITH_SWAP",
        "file": "mathkit/stats.py", "old": "(s[mid - 1] + s[mid]) / 2", "new": "(s[mid - 1] - s[mid]) / 2",
        "failing_tests": ["tests/test_stats.py::test_median_even"],
        "issue_title": "median() returns the wrong value for even-length lists",
        "issue_body": ("Running test_median_even fails: AssertionError: expected 2.5, got -0.5. "
                       "Odd-length lists work fine."),
    },
    {
        "id": "mathkit-003", "seed": "mathkit", "operator": "OFF_BY_ONE",
        "file": "mathkit/numbers.py", "old": "range(2, n + 1)", "new": "range(2, n + 2)",
        "failing_tests": ["tests/test_numbers.py::test_factorial_five",
                          "tests/test_numbers.py::test_factorial_small"],
        "issue_title": "factorial() gives results that are too big",
        "issue_body": ("Running test_factorial_five fails: AssertionError: expected 120, got 720. "
                       "test_factorial_small also fails."),
    },
    {
        "id": "strkit-001", "seed": "strkit", "operator": "DROP_GUARD",
        "file": "strkit/text.py", "old": "    if len(s) <= n:\n        return s\n", "new": "",
        "failing_tests": ["tests/test_text.py::test_shorten_short_text_unchanged"],
        "issue_title": "shorten() changes text that is already short enough",
        "issue_body": ("Running test_shorten_short_text_unchanged fails: AssertionError: "
                       "expected 'hi', got 'hi...'. Short strings should be returned unchanged."),
    },
]

TEST_COMMAND = "python3 run_tests.py"


def find_line(text, snippet):
    return text[: text.index(snippet)].count("\n") + 1


def main():
    for bug in BUGS:
        dest = OUT / bug["id"]
        if dest.exists():
            shutil.rmtree(dest)
        repo = dest / "repo"
        shutil.copytree(SEEDS / bug["seed"], repo,
                        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        target = repo / bug["file"]
        src = target.read_text()
        assert src.count(bug["old"]) == 1, f"{bug['id']}: snippet must appear exactly once"
        line = find_line(src, bug["old"])
        target.write_text(src.replace(bug["old"], bug["new"], 1))

        # Like BugForge's verify step: keep the bug only if a test now fails.
        proc = subprocess.run([sys.executable, "run_tests.py"], cwd=repo, capture_output=True, text=True)
        assert proc.returncode != 0, f"{bug['id']}: planted bug is not caught by the tests"

        meta = {"id": bug["id"], "seed": bug["seed"], "operator": bug["operator"],
                "file": bug["file"], "line": line, "failing_tests": bug["failing_tests"],
                "issue_title": bug["issue_title"], "issue_body": bug["issue_body"],
                "test_command": TEST_COMMAND}
        (dest / "bug.json").write_text(json.dumps(meta, indent=2) + "\n")
        for junk in repo.rglob("__pycache__"):
            shutil.rmtree(junk)
        print(f"made {dest.relative_to(HERE.parent)} ({bug['operator']} in {bug['file']}:{line})")


if __name__ == "__main__":
    main()
