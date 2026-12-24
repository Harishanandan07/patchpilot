"""GitHub URL parsing / request building (mocked) and sandbox helpers."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from patchpilot import sandbox
from patchpilot.config import load_dotenv
from patchpilot.github import Git, GitHub, GitHubError
from patchpilot.issue import parse_issue_url, task_from_github


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOpener:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        return FakeResponse(json.dumps(self.replies.pop(0)).encode())


class IssueUrlTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_issue_url("https://github.com/harish/test-repo/issues/7"),
                         ("harish", "test-repo", 7))
        self.assertEqual(parse_issue_url("https://github.com/a-b/c.d_e/issues/12/"), ("a-b", "c.d_e", 12))
        self.assertEqual(parse_issue_url("https://github.com/a/b/issues/3#issuecomment-1"), ("a", "b", 3))

    def test_reject_bad_urls(self):
        for bad in ("https://github.com/a/b/pull/3", "https://gitlab.com/a/b/issues/3",
                    "https://github.com/a/b/issues/x", "github.com/a/b/issues/3",
                    "https://github.com/a/../issues/3"):
            with self.assertRaises(ValueError, msg=bad):
                parse_issue_url(bad)


class GitHubApiTest(unittest.TestCase):
    def test_request_headers(self):
        req = GitHub("tok").build_request("POST", "/repos/a/b/pulls", {"title": "t"})
        self.assertEqual(req.full_url, "https://api.github.com/repos/a/b/pulls")
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.get_header("Authorization"), "Bearer tok")
        self.assertEqual(req.get_header("Accept"), "application/vnd.github+json")
        self.assertEqual(json.loads(req.data), {"title": "t"})

    def test_get_issue_and_task(self):
        opener = FakeOpener([{"number": 7, "title": "median broken", "body": "details"}])
        task = task_from_github(GitHub("tok", opener=opener),
                                "https://github.com/me/repo/issues/7", "python3 -m pytest -q")
        self.assertEqual(opener.requests[0].full_url, "https://api.github.com/repos/me/repo/issues/7")
        self.assertEqual(opener.requests[0].get_method(), "GET")
        self.assertEqual((task.bug_id, task.title, task.body), ("me-repo-7", "median broken", "details"))

    def test_pull_request_url_is_not_an_issue(self):
        opener = FakeOpener([{"title": "x", "pull_request": {}}])
        with self.assertRaises(ValueError):
            task_from_github(GitHub("tok", opener=opener), "https://github.com/me/repo/issues/7", "x")

    def test_create_pull(self):
        opener = FakeOpener([{"html_url": "https://github.com/me/repo/pull/8"}])
        GitHub("tok", opener=opener).create_pull("me", "repo", "patchpilot/issue-7", "main", "T", "B")
        body = json.loads(opener.requests[0].data)
        self.assertEqual(body, {"title": "T", "head": "patchpilot/issue-7", "base": "main", "body": "B"})

    def test_only_own_repos(self):
        gh = GitHub("tok", opener=FakeOpener([{"login": "Harish"}, {"login": "Harish"}]))
        gh.check_allowed("harish", [])  # own account: fine (case-insensitive)
        with self.assertRaises(GitHubError):
            gh.check_allowed("torvalds", [])
        GitHub("tok").check_allowed("my-org", ["my-org"])  # explicit allow list, no API call

    def test_empty_token(self):
        with self.assertRaises(GitHubError):
            GitHub("")


class GitAskpassTest(unittest.TestCase):
    def test_token_not_in_command_line(self):
        git = Git("ghp_SECRET")
        try:
            with mock.patch("subprocess.run") as run:
                run.return_value = mock.Mock(returncode=0, stdout="", stderr="")
                git.clone("me", "repo", "/tmp/x")
            argv = run.call_args.args[0]
            self.assertNotIn("ghp_SECRET", " ".join(argv))
            self.assertIn("https://github.com/me/repo.git", argv)
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["GIT_ASKPASS"], git.askpass)
            self.assertNotIn("ghp_SECRET", Path(git.askpass).read_text())
        finally:
            git.cleanup()
        self.assertFalse(os.path.exists(git.askpass))

    def test_token_scrubbed_from_errors(self):
        git = Git("ghp_SECRET")
        try:
            with mock.patch("subprocess.run") as run:
                run.return_value = mock.Mock(returncode=128, stdout="",
                                             stderr="fatal: could not read https://ghp_SECRET@github.com")
                with self.assertRaises(GitHubError) as ctx:
                    git.push("/tmp/x", "b")
            self.assertNotIn("ghp_SECRET", str(ctx.exception))
        finally:
            git.cleanup()


class SandboxTest(unittest.TestCase):
    def test_parse_kage_output(self):
        out = ('PASS a\nFAIL b: AssertionError\n\n1 passed, 1 failed\n'
               '{"status":"failed","exit_code":1,"duration_ms":812,"oom_killed":false,"timed_out":false}\n')
        report, rest = sandbox.parse_kage_output(out)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["duration_ms"], 812)
        self.assertIn("FAIL b", rest)
        self.assertNotIn("duration_ms", rest)

    def test_parse_kage_output_without_report(self):
        report, rest = sandbox.parse_kage_output("kage: chroot failed\n")
        self.assertIsNone(report)

    def test_tail(self):
        text = "\n".join(str(i) for i in range(100))
        t = sandbox.tail(text)
        self.assertEqual(t.splitlines()[-1], "99")
        self.assertEqual(len(t.splitlines()), 61)  # 60 lines + "cut" note

    def test_kage_command(self):
        s = mock.Mock(kage_bin="/opt/kage/kage", kage_timeout=60)
        with mock.patch.dict(os.environ, {"PP_KAGE_SUDO": "0", "PP_KAGE_ARGS": "--mem 512M",
                                          "PP_KAGE_ROOTFS": "/opt/rootfs"}):
            cmd = sandbox.build_kage_command(s, "/tmp/ws", "python3 run_tests.py")
        self.assertEqual(cmd[:4], ["/opt/kage/kage", "run", "--json", "--quiet"])
        self.assertIn("--mem", cmd)
        self.assertEqual(cmd[cmd.index("--mount") + 1], "/tmp/ws:/work")
        self.assertEqual(cmd[cmd.index("--rootfs") + 1], "/opt/rootfs")
        self.assertEqual(cmd[-4:], ["--", "/bin/sh", "-c", "python3 run_tests.py"])

    def test_missing_kage_binary(self):
        s = mock.Mock(kage_bin="/nonexistent/kage", kage_timeout=60, sandbox="kage")
        r = sandbox.run_tests(s, "/tmp", "true")
        self.assertEqual(r["status"], "error")
        self.assertIn("not found", r["output"])


class DotenvTest(unittest.TestCase):
    def test_load(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / ".env"
            p.write_text('# comment\nPP_T1=abc\nPP_T2="quoted value"\nPP_T3=x   # note\nPP_T4=keep\n')
            with mock.patch.dict(os.environ, {"PP_T4": "from-env"}):
                load_dotenv(p)
                self.assertEqual(os.environ["PP_T1"], "abc")
                self.assertEqual(os.environ["PP_T2"], "quoted value")
                self.assertEqual(os.environ["PP_T3"], "x")
                self.assertEqual(os.environ["PP_T4"], "from-env")  # real env wins
            for k in ("PP_T1", "PP_T2", "PP_T3"):
                os.environ.pop(k, None)


if __name__ == "__main__":
    unittest.main()
