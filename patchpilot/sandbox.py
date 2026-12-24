"""Running tests safely inside Kage.

Test code in the workspace may have been written or changed by an LLM, so we
treat it as untrusted and run it inside a Kage container: no network, a
memory/CPU/pids limit, a timeout, and only the workspace mounted at /work.

PP_SANDBOX=none runs the tests directly on your machine. That is UNSAFE and
exists only for development before Kage is built.
"""

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

TAIL_LINES = 60
_warned = False


def tail(text, n=TAIL_LINES):
    lines = text.rstrip("\n").splitlines()
    if len(lines) > n:
        return f"... [{len(lines) - n} earlier lines cut]\n" + "\n".join(lines[-n:])
    return "\n".join(lines)


def parse_kage_output(stdout):
    """Kage prints the child's output first and its JSON report as the LAST
    JSON line. Returns (report_dict or None, the other output as text)."""
    lines = stdout.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        s = lines[i].strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                report = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(report, dict) and "status" in report:
                return report, "\n".join(lines[:i] + lines[i + 1:])
    return None, stdout


def kage_rootfs(settings):
    """Pick the root filesystem and any extra flags it needs.

    Kage's default is ./rootfs relative to the CURRENT folder, which breaks if
    we start from elsewhere, so we always pass an absolute --rootfs.
      - full rootfs (debootstrap, has its own python3): no extra flags
      - lite rootfs (empty skeleton): the host's /usr is bind-mounted
        READ-ONLY so the box can run python3 but cannot change it
    Returns (rootfs_path or None, extra_flags).
    """
    explicit = os.environ.get("PP_KAGE_ROOTFS")
    if explicit:
        path = Path(explicit).resolve()
        lite = not (path / "usr" / "bin").is_dir()
        return str(path), (["--ro", "/usr:/usr"] if lite else [])
    kage_dir = Path(settings.kage_bin).parent
    for cand in (kage_dir / "rootfs", kage_dir.parent / "rootfs"):
        if cand.is_dir():
            return str(cand.resolve()), []
    lite = kage_dir / "rootfs-lite"
    if lite.is_dir():
        return str(lite.resolve()), ["--ro", "/usr:/usr"]
    return None, []


def build_kage_command(settings, workdir, test_command):
    cmd = []
    # Kage needs root for namespaces and cgroups. Use sudo only when we are
    # not root already (on WSL you normally run as a normal user).
    if hasattr(os, "geteuid") and os.geteuid() != 0 and os.environ.get("PP_KAGE_SUDO", "1") != "0":
        cmd += ["sudo", "-n"]
    # --quiet: no [KAGE] log lines mixed into the test output we show the LLM
    cmd += [settings.kage_bin, "run", "--json", "--quiet", "--timeout", str(settings.kage_timeout)]
    rootfs, extra = kage_rootfs(settings)
    if rootfs:
        cmd += ["--rootfs", rootfs] + extra
    cmd += shlex.split(os.environ.get("PP_KAGE_ARGS", ""))  # e.g. "--mem 512M"
    cmd += ["--mount", f"{Path(workdir).resolve()}:/work", "--", "/bin/sh", "-c", test_command]
    return cmd


def run_in_kage(settings, workdir, test_command):
    if not Path(settings.kage_bin).is_file():
        return {"status": "error", "exit_code": -1, "duration_ms": 0,
                "output": f"Kage binary not found at {settings.kage_bin}. Build it (cd kage && make) "
                          f"or set KAGE_BIN. For development only: PP_SANDBOX=none."}
    cmd = build_kage_command(settings, workdir, test_command)
    start = time.monotonic()
    try:
        # Give Kage a little longer than the in-container timeout so Kage
        # itself reports "timeout"; our own timeout is only a safety net.
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                              timeout=settings.kage_timeout + 30)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "exit_code": -1,
                "duration_ms": int((time.monotonic() - start) * 1000),
                "output": "kage did not return in time"}
    report, rest = parse_kage_output(proc.stdout)
    output = (rest + ("\n" + proc.stderr if proc.stderr.strip() else "")).strip()
    if report is None:
        return {"status": "error", "exit_code": proc.returncode,
                "duration_ms": int((time.monotonic() - start) * 1000),
                "output": tail("kage gave no JSON report\n" + output)}
    return {"status": report.get("status", "error"),
            "exit_code": report.get("exit_code", proc.returncode),
            "duration_ms": report.get("duration_ms", 0),
            "oom_killed": report.get("oom_killed", False),
            "timed_out": report.get("timed_out", False),
            "output": tail(output)}


def run_unsandboxed(settings, workdir, test_command):
    """DEV ONLY. Runs LLM-modified code directly on this machine."""
    global _warned
    if not _warned:
        print("[KAGE] !!! WARNING: PP_SANDBOX=none -- tests run WITHOUT the Kage sandbox, "
              "directly on this machine. Only use this with code you trust. !!!",
              file=sys.stderr, flush=True)
        _warned = True
    start = time.monotonic()
    try:
        proc = subprocess.run(test_command, shell=True, cwd=workdir, capture_output=True,
                              text=True, errors="replace", timeout=settings.kage_timeout)
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else ""
        return {"status": "timeout", "exit_code": -1,
                "duration_ms": int((time.monotonic() - start) * 1000), "output": tail(out)}
    return {"status": "passed" if proc.returncode == 0 else "failed",
            "exit_code": proc.returncode,
            "duration_ms": int((time.monotonic() - start) * 1000),
            "output": tail(proc.stdout + proc.stderr)}


def run_tests(settings, workdir, test_command):
    """Returns {"status": passed|failed|timeout|oom|error, "exit_code", "duration_ms", "output"}."""
    if settings.sandbox == "none":
        return run_unsandboxed(settings, workdir, test_command)
    return run_in_kage(settings, workdir, test_command)
