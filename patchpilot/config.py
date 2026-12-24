"""Settings for PatchPilot.

Everything configurable comes from environment variables, which can be put in
`patchpilot/.env`. We write our own tiny .env loader instead of installing
python-dotenv: it is 20 lines and keeps PatchPilot dependency-free.
"""

import os
from dataclasses import dataclass
from pathlib import Path

# patchpilot/patchpilot/config.py -> patchpilot/ (project dir) -> parent folder
# (where the sibling repos kage/, bugforge/, mission-control/ are cloned)
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
REPO_ROOT = PROJECT_DIR.parent


def load_dotenv(path):
    """Read KEY=VALUE lines from a .env file into os.environ.

    Real environment variables win over the file, so you can override a value
    for one command:  PP_PROVIDER=scripted python -m patchpilot ...
    """
    path = Path(path)
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        # Allow "KEY=value   # comment" (only when the value is not quoted).
        if value and value[0] not in "\"'" and " #" in value:
            value = value.split(" #", 1)[0].strip()
        # Strip matching quotes: KEY="value"
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _resolve_kage_bin(value):
    """Turn KAGE_BIN into an absolute path.

    The documented value `../kage/kage` is relative to the patchpilot/ folder
    (where you run `python -m patchpilot`). We also accept paths relative to
    the current directory, so it works whichever folder you start from.
    """
    if not value:
        return str(REPO_ROOT / "kage" / "kage")
    p = Path(value).expanduser()
    if p.is_absolute():
        return str(p)
    for base in (PROJECT_DIR, Path.cwd(), REPO_ROOT):
        candidate = (base / p).resolve()
        if candidate.exists():
            return str(candidate)
    return str((PROJECT_DIR / p).resolve())


@dataclass
class Settings:
    provider: str          # gemini | openai | scripted
    model: str             # model name, also the cache key for results
    gemini_api_key: str
    openai_api_key: str
    openai_base_url: str
    github_token: str
    allowed_owners: list   # GitHub owners PatchPilot may touch (safety rule)
    kage_bin: str
    sandbox: str           # kage | none
    kage_timeout: int
    scripts_dir: str       # where scripted-provider scripts live
    script: str            # one fixed script file (optional)
    events_dir: str
    results_dir: str
    workspace_dir: str
    test_command: str      # default test command for `fix` on GitHub repos


def get_settings():
    """Build a Settings object from .env + environment."""
    # .env normally sits in patchpilot/; a shared one may sit in the parent
    # folder next to the sibling repos. Load both (first wins).
    load_dotenv(PROJECT_DIR / ".env")
    load_dotenv(REPO_ROOT / ".env")
    env = os.environ.get
    provider = env("PP_PROVIDER", "gemini").strip().lower()
    model = env("PP_MODEL", "").strip()
    if not model:
        model = {"scripted": "scripted", "openai": "llama-3.3-70b-versatile"}.get(
            provider, "gemini-2.5-flash")
    owners = [o.strip().lower() for o in env("PP_ALLOWED_OWNERS", "").split(",") if o.strip()]
    return Settings(
        provider=provider,
        model=model,
        gemini_api_key=env("GEMINI_API_KEY", ""),
        openai_api_key=env("OPENAI_API_KEY", ""),
        openai_base_url=env("OPENAI_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/"),
        github_token=env("GITHUB_TOKEN", ""),
        allowed_owners=owners,
        kage_bin=_resolve_kage_bin(env("KAGE_BIN", "")),
        sandbox=env("PP_SANDBOX", "kage").strip().lower(),
        kage_timeout=int(env("PP_KAGE_TIMEOUT", "60")),
        scripts_dir=env("PP_SCRIPTS_DIR", str(PROJECT_DIR / "examples" / "scripts")),
        script=env("PP_SCRIPT", ""),
        events_dir=env("PP_EVENTS_DIR", str(PROJECT_DIR / "events")),
        results_dir=env("PP_RESULTS_DIR", str(PROJECT_DIR / "results")),
        workspace_dir=env("PP_WORKSPACE_DIR", str(REPO_ROOT / "workspace")),
        test_command=env("PP_TEST_COMMAND", "python3 -m pytest -q"),
    )
