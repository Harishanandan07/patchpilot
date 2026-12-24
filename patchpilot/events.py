"""Event log for Mission Control (format: README.md, "Event format").

Each run appends one JSON object per line to `events/<run_id>.jsonl`.
JSON Lines is used because appending a line is cheap and safe: the dashboard
can read a half-finished run, and a crash never corrupts earlier lines.
"""

import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

# Which part of the pipeline wrote the event.
COMPONENTS = {"kage", "batch", "agent", "bugforge", "dashboard"}
STAGES = {"start", "list_files", "read_file", "search_code", "edit_file",
          "run_tests", "retry", "pr", "finish", "error"}
STATUSES = {"start", "ok", "fail"}

# Terminal tag for each component, e.g. "[AGENT] read_file: stats.py"
TAGS = {c: "[" + c.upper() + "]" for c in COMPONENTS}


def now_iso():
    """UTC time like 2026-12-28T10:15:02.120Z (milliseconds, Z suffix)."""
    t = datetime.now(timezone.utc)
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def new_run_id():
    """r-YYYYMMDD-HHMMSS-xxxx. The random suffix keeps ids unique when the
    benchmark starts several runs in the same second from different processes."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"r-{stamp}-{random.randrange(16**4):04x}"


class EventLog:
    def __init__(self, events_dir, run_id, bug_id, echo=True):
        self.run_id = run_id
        self.bug_id = bug_id
        self.echo = echo
        Path(events_dir).mkdir(parents=True, exist_ok=True)
        self.path = Path(events_dir) / f"{run_id}.jsonl"

    def emit(self, component, stage, status, detail=""):
        # Validate here so a typo can never produce a line the dashboard
        # does not understand.
        if component not in COMPONENTS or stage not in STAGES or status not in STATUSES:
            raise ValueError(f"bad event: {component}/{stage}/{status}")
        detail = str(detail).replace("\n", " ")[:300]
        event = {"ts": now_iso(), "run_id": self.run_id, "bug_id": self.bug_id,
                 "component": component, "stage": stage, "status": status, "detail": detail}
        # Open in append mode for every event: simple, and each write is one
        # small line, so concurrent readers always see whole lines.
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if self.echo:
            print(f"{TAGS[component]} {stage}: {detail}" if detail else f"{TAGS[component]} {stage}",
                  flush=True)
        return event
