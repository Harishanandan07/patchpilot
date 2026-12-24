"""Loading the task: a GitHub issue, or a local BugForge bug folder."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

ISSUE_URL_RE = re.compile(
    r"^https?://github\.com/([A-Za-z0-9-]+)/([A-Za-z0-9._-]+)/issues/(\d+)/?(?:[?#].*)?$")


@dataclass
class Task:
    """What the LLM is allowed to know about a bug."""
    bug_id: str
    title: str
    body: str
    test_command: str
    # Answer key and stats fields (operator, file, line, seed). Kept apart
    # from the prompt fields above and NEVER sent to the LLM.
    hidden: dict = field(default_factory=dict)


def parse_issue_url(url):
    """'https://github.com/me/repo/issues/7' -> ('me', 'repo', 7)."""
    m = ISSUE_URL_RE.match(url.strip())
    if not m:
        raise ValueError(f"not a GitHub issue URL: {url!r} "
                         "(expected https://github.com/OWNER/REPO/issues/NUMBER)")
    owner, repo, num = m.group(1), m.group(2), int(m.group(3))
    if set(repo) <= {"."}:  # "." or ".." would be a path trick, not a repo
        raise ValueError(f"bad repository name in {url!r}")
    if repo.endswith(".git"):
        repo = repo[:-4]
    return owner, repo, num


def task_from_github(gh, url, test_command):
    owner, repo, num = parse_issue_url(url)
    data = gh.get_issue(owner, repo, num)
    if "pull_request" in data:
        raise ValueError(f"{url} is a pull request, not an issue")
    return Task(bug_id=f"{owner}-{repo}-{num}", title=data.get("title", ""),
                body=data.get("body") or "", test_command=test_command,
                hidden={"owner": owner, "repo": repo, "number": num})


def load_local_bug(bug_dir):
    """Read a BugForge folder: bug_dir/repo/ + bug.json (CLAUDE.md section 7)."""
    bug_dir = Path(bug_dir)
    meta_path = bug_dir / "bug.json"
    if not meta_path.is_file() or not (bug_dir / "repo").is_dir():
        raise FileNotFoundError(f"{bug_dir} is not a bug folder (needs repo/ and bug.json)")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return Task(
        bug_id=meta.get("id", bug_dir.name),
        title=meta.get("issue_title", ""),
        body=meta.get("issue_body", ""),
        test_command=meta.get("test_command", "python3 -m pytest -q"),
        hidden={k: meta.get(k) for k in ("seed", "operator", "file", "line", "failing_tests")},
    )
