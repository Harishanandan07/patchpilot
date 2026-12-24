"""GitHub REST API and git commands.

Safety rule: PatchPilot only works on repos owned by YOU (or owners listed in
PP_ALLOWED_OWNERS). It refuses anything else before making any change.

The token is never put in a URL or printed. For git we use GIT_ASKPASS: git
runs a tiny script that prints the token from an environment variable when it
needs a password, so the token never appears in `ps`, in .git/config or in logs.
"""

import json
import os
import stat
import subprocess
import tempfile
import urllib.error
import urllib.request

API = "https://api.github.com"


class GitHubError(Exception):
    pass


class GitHub:
    def __init__(self, token, opener=None):
        if not token:
            raise GitHubError("GITHUB_TOKEN is empty. Create a fine-grained token with access "
                              "ONLY to your test repos and put it in patchpilot/.env")
        self.token = token
        self.opener = opener or urllib.request.urlopen

    def build_request(self, method, path, body=None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "patchpilot",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        return urllib.request.Request(API + path, data=data, method=method, headers=headers)

    def request(self, method, path, body=None):
        req = self.build_request(method, path, body)
        try:
            with self.opener(req, timeout=30) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:300]
            raise GitHubError(f"GitHub {method} {path} -> HTTP {e.code}: {msg}") from None

    def get_user(self):
        return self.request("GET", "/user")

    def get_issue(self, owner, repo, number):
        return self.request("GET", f"/repos/{owner}/{repo}/issues/{number}")

    def get_repo(self, owner, repo):
        return self.request("GET", f"/repos/{owner}/{repo}")

    def create_pull(self, owner, repo, head, base, title, body):
        return self.request("POST", f"/repos/{owner}/{repo}/pulls",
                            {"title": title, "head": head, "base": base, "body": body})

    def check_allowed(self, owner, allowed_owners):
        """Raise unless `owner` is the token's own account or explicitly allowed."""
        allowed = [o.lower() for o in allowed_owners]
        if not allowed:
            allowed = [self.get_user()["login"].lower()]
        if owner.lower() not in allowed:
            raise GitHubError(f"refusing to work on '{owner}/...': PatchPilot only touches your own "
                              f"test repos (allowed owners: {', '.join(allowed)})")


# ---------------------------------------------------------------------------
# git
# ---------------------------------------------------------------------------

ASKPASS_SCRIPT = """#!/bin/sh
case "$1" in
  Username*) echo "x-access-token" ;;
  *) echo "$PP_GIT_TOKEN" ;;
esac
"""


class Git:
    """Runs git with the token supplied through GIT_ASKPASS."""

    def __init__(self, token):
        self.token = token
        fd, self.askpass = tempfile.mkstemp(prefix="pp-askpass-", suffix=".sh")
        with os.fdopen(fd, "w") as f:
            f.write(ASKPASS_SCRIPT)
        os.chmod(self.askpass, stat.S_IRWXU)  # only we can read/run it

    def env(self):
        env = dict(os.environ)
        env.update({"GIT_ASKPASS": self.askpass, "PP_GIT_TOKEN": self.token,
                    "GIT_TERMINAL_PROMPT": "0"})
        return env

    def run(self, args, cwd=None):
        proc = subprocess.run(["git"] + args, cwd=cwd, env=self.env(),
                              capture_output=True, text=True)
        if proc.returncode != 0:
            # Scrub the token in case git ever echoes it back.
            err = (proc.stderr or proc.stdout).replace(self.token, "***")
            raise GitHubError(f"git {args[0]} failed: {err.strip()[:500]}")
        return proc.stdout

    def clone(self, owner, repo, dest):
        self.run(["clone", "--depth", "50", f"https://github.com/{owner}/{repo}.git", str(dest)])

    def create_branch(self, repo_dir, branch):
        self.run(["checkout", "-b", branch], cwd=repo_dir)

    def has_changes(self, repo_dir):
        return bool(self.run(["status", "--porcelain"], cwd=repo_dir).strip())

    def commit_all(self, repo_dir, message):
        self.run(["add", "-A"], cwd=repo_dir)
        self.run(["-c", "user.name=PatchPilot", "-c", "user.email=patchpilot@users.noreply.github.com",
                  "commit", "-m", message], cwd=repo_dir)

    def push(self, repo_dir, branch):
        self.run(["push", "origin", branch], cwd=repo_dir)

    def cleanup(self):
        try:
            os.remove(self.askpass)
        except OSError:
            pass
