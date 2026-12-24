"""The tools the LLM can call.

The model never touches the disk itself. It asks for a tool by name with JSON
arguments, we run the Python function here, and send back a short text result.
Every path is checked so the model can only see files inside the workspace.
"""

import os
from pathlib import Path

MAX_READ_LINES = 200        # per read_file call, keeps prompts small
MAX_RESULT_CHARS = 8000     # hard cap on any tool result
MAX_SEARCH_HITS = 50
MAX_LIST_FILES = 300

# Never shown to the LLM: secrets, git internals, caches.
HIDDEN_NAMES = {".env", ".git", "__pycache__", ".venv", "venv", ".pytest_cache", "node_modules"}


# Tool descriptions in a provider-neutral JSON-schema form. llm.py converts
# them to the Gemini or OpenAI format.
TOOL_SCHEMAS = [
    {
        "name": "list_files",
        "description": "List files in the repository (recursively). Use '.' for the whole repo.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Folder relative to repo root"}},
            "required": [],
        },
    },
    {
        "name": "read_file",
        "description": f"Read lines of a file (1-based, inclusive). At most {MAX_READ_LINES} lines per call.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to repo root"},
                "start_line": {"type": "integer", "description": "First line, default 1"},
                "end_line": {"type": "integer", "description": "Last line, default start+199"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "search_code",
        "description": "Search all text files for an exact substring. Returns file:line: text matches.",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "Text to search for"}},
            "required": ["text"],
        },
    },
    {
        "name": "edit_file",
        "description": ("Replace old_text with new_text in a file. old_text must appear EXACTLY ONCE "
                        "(copy it exactly, including indentation). Include enough lines to make it unique."),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
    {
        "name": "run_tests",
        "description": "Run the project's test suite in the sandbox. Returns status and the last 60 lines of output.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "finish",
        "description": "Call when you are done. Give a one-paragraph summary of the bug and your change.",
        "parameters": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
        },
    },
]


class ToolError(Exception):
    """An error we report back to the LLM as text (so it can correct itself)."""


def truncate(text, limit=MAX_RESULT_CHARS):
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text) - limit} more characters]"


class Workspace:
    """A repo copy the agent is allowed to work in, and nothing else."""

    def __init__(self, root, run_tests_fn=None):
        self.root = Path(root).resolve()
        # run_tests_fn() -> dict with at least "status" and "output".
        # Injected so tools.py does not depend on the sandbox (easy to test).
        self.run_tests_fn = run_tests_fn
        self.last_test = None
        self.finished = False
        self.summary = ""

    # ---- safety -----------------------------------------------------------

    def safe_path(self, rel):
        """Map a path from the LLM to a real path inside the workspace.

        Three checks, because each one alone can be bypassed:
          1. no absolute paths ("/etc/passwd")
          2. no ".." parts ("../../.env")
          3. after resolving symlinks, the result must still be inside root
             (a symlink inside the repo could point anywhere).
        """
        rel = (rel or ".").strip()
        if rel in ("", "/"):
            rel = "."
        p = Path(rel)
        if p.is_absolute() or rel.startswith("~"):
            raise ToolError(f"path must be relative to the repo root, got '{rel}'")
        if ".." in p.parts:
            raise ToolError("'..' is not allowed in paths")
        if any(part in HIDDEN_NAMES for part in p.parts):
            raise ToolError(f"access to '{rel}' is not allowed")
        full = (self.root / p).resolve()
        if full != self.root and self.root not in full.parents:
            raise ToolError(f"'{rel}' points outside the workspace")
        return full

    def rel(self, full):
        return str(Path(full).relative_to(self.root))

    def _walk_files(self, start):
        """All visible files under start, sorted, skipping hidden folders.
        We do not follow symlinked folders, so the walk stays inside root."""
        out = []
        for dirpath, dirnames, filenames in os.walk(start):
            dirnames[:] = sorted(d for d in dirnames if d not in HIDDEN_NAMES)
            for name in sorted(filenames):
                if name in HIDDEN_NAMES or name.endswith((".pyc", ".pyo")):
                    continue
                full = Path(dirpath) / name
                try:
                    real = full.resolve()
                except OSError:
                    continue
                if self.root in real.parents:   # skip symlinks escaping root
                    out.append(full)
        return out

    # ---- tools --------------------------------------------------------------

    def list_files(self, path="."):
        start = self.safe_path(path)
        if not start.is_dir():
            raise ToolError(f"'{path}' is not a folder")
        files = [self.rel(f) for f in self._walk_files(start)]
        if not files:
            return "(no files)"
        extra = ""
        if len(files) > MAX_LIST_FILES:
            extra = f"\n... and {len(files) - MAX_LIST_FILES} more files"
            files = files[:MAX_LIST_FILES]
        return "\n".join(files) + extra

    def read_file(self, path, start_line=1, end_line=None):
        full = self.safe_path(path)
        if not full.is_file():
            raise ToolError(f"file not found: '{path}'")
        lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(start_line or 1))
        end = int(end_line) if end_line else start + MAX_READ_LINES - 1
        end = min(end, start + MAX_READ_LINES - 1, len(lines))
        if start > len(lines):
            return f"(file has only {len(lines)} lines)"
        # Line numbers help the model talk about locations precisely.
        body = "\n".join(f"{i:4d}| {lines[i - 1]}" for i in range(start, end + 1))
        header = f"{path} lines {start}-{end} of {len(lines)}\n"
        return truncate(header + body)

    def search_code(self, text):
        if not text:
            raise ToolError("search text must not be empty")
        hits = []
        for f in self._walk_files(self.root):
            try:
                content = f.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue  # binary file
            for n, line in enumerate(content.splitlines(), 1):
                if text in line:
                    hits.append(f"{self.rel(f)}:{n}: {line.strip()}")
                    if len(hits) >= MAX_SEARCH_HITS:
                        return truncate("\n".join(hits) + "\n... [more matches not shown]")
        return truncate("\n".join(hits)) if hits else f"no matches for '{text}'"

    def edit_file(self, path, old_text, new_text):
        """Exact-match replace. Refusing ambiguous edits is the point: if the
        model's old_text matches twice, we cannot know which one it meant."""
        full = self.safe_path(path)
        if not full.is_file():
            raise ToolError(f"file not found: '{path}'")
        if not old_text:
            raise ToolError("old_text must not be empty")
        content = full.read_text(encoding="utf-8")
        count = content.count(old_text)
        if count == 0:
            raise ToolError("old_text was not found. Read the file again and copy the text exactly, "
                            "including spaces and indentation.")
        if count > 1:
            raise ToolError(f"old_text matches {count} places. Include more surrounding lines so it is unique.")
        full.write_text(content.replace(old_text, new_text, 1), encoding="utf-8")
        return f"edited {path}: replaced {len(old_text.splitlines()) or 1} line(s) with {len(new_text.splitlines())} line(s)"

    def run_tests(self):
        if self.run_tests_fn is None:
            raise ToolError("running tests is not available")
        result = self.run_tests_fn()
        self.last_test = result
        return truncate(f"status: {result['status']}\n{result.get('output', '')}")

    def finish(self, summary=""):
        self.finished = True
        self.summary = summary or ""
        return "ok, finishing"

    # ---- dispatcher -----------------------------------------------------------

    def call(self, name, args):
        """Run tool `name` with dict `args`. Always returns text, never raises:
        errors become messages the LLM can read and react to."""
        funcs = {"list_files": self.list_files, "read_file": self.read_file,
                 "search_code": self.search_code, "edit_file": self.edit_file,
                 "run_tests": self.run_tests, "finish": self.finish}
        if name not in funcs:
            return f"ERROR: unknown tool '{name}'"
        try:
            return funcs[name](**(args or {}))
        except ToolError as e:
            return f"ERROR: {e}"
        except TypeError as e:  # wrong/missing arguments from the model
            return f"ERROR: bad arguments for {name}: {e}"
        except (OSError, ValueError) as e:
            return f"ERROR: {e}"
