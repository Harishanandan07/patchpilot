# PatchPilot — an AI agent that fixes bugs

> Reads a bug report, explores the code with tools, forges a fix, and proves it by running the tests inside the Kage cage.

PatchPilot is the AI agent of a four-project bug-fixing pipeline
([Kage](https://github.com/Harishanandan07/kage), PatchPilot,
[BugForge](https://github.com/Harishanandan07/bugforge),
[Mission Control](https://github.com/Harishanandan07/mission-control)). It gives a language model (Gemini by default) six tools —
`list_files`, `read_file`, `search_code`, `edit_file`, `run_tests`, `finish` — and loops until the tests pass.
Every test run happens inside **Kage** (a container runtime written in C), so code written by the AI never runs directly on your machine.

![Demo: PatchPilot's first fix fails the tests, the second one passes](docs/demo.gif)

*Fixing `mathkit-002`, shown in [Mission Control](https://github.com/Harishanandan07/mission-control): the first fix fails the tests in Kage,
the second one passes. This is a slowed-down replay of a recorded run with the **scripted** provider, so the model's moves were fixed in advance.*

- Pure Python 3.10+, **standard library only** (HTTP with `urllib`, no SDKs, no `requests`).
- Providers: **Gemini** (REST), any **OpenAI-compatible** API (Groq, OpenRouter, ...), and a **scripted** fake model for tests and demos without an API key.
- Writes `events/<run_id>.jsonl` for Mission Control and `results/bench-<timestamp>.json` for the benchmark board.

## Setup: clone Kage next to PatchPilot

PatchPilot runs every test inside [Kage](https://github.com/Harishanandan07/kage), so clone both repos into the same folder:

```bash
cd ~
git clone https://github.com/Harishanandan07/kage
git clone https://github.com/Harishanandan07/patchpilot
cd kage && make && sudo ./scripts/make_rootfs.sh && cd ..     # or: sudo ./scripts/make_rootfs.sh --lite
cd patchpilot && cp .env.example .env                           # add GEMINI_API_KEY
python3 -m unittest discover -s tests -t .
sudo -v
PP_PROVIDER=scripted python3 -m patchpilot bench examples/bugs --workers 2   # demo, no API key
python3 -m patchpilot fix-local examples/bugs/mathkit-001                   # real Gemini
```

PatchPilot finds Kage at `../kage/kage` automatically. Set `KAGE_BIN` in `.env` if yours is elsewhere.

---

## How it works

```
   bug.json / GitHub issue
            │  title + body + test command   (never the answer key)
            ▼
   ┌──────────────────────────────────────────────────────────────┐
   │ attempt 1..3                                                 │
   │                                                              │
   │   prompt ──► LLM ──► tool call ──► tools.py ──► result ──┐   │
   │               ▲      (JSON)        (inside workspace)    │   │
   │               └──────────── result text ◄────────────────┘   │
   │                                                              │
   │   stops at: finish()  |  25 tool calls  |  tests pass        │
   │                                                              │
   │   verify: run tests in Kage ──► passed? ──► done ✔           │
   │                                   │ no                       │
   │                     failure output fed into next attempt     │
   └──────────────────────────────────────────────────────────────┘
            │                                  │
            ▼                                  ▼
   events/<run_id>.jsonl              fix: branch + commit + PR
   results/bench-*.json               (only on YOUR repos)
```

| File | Job |
|---|---|
| `patchpilot/__main__.py` | CLI: `fix`, `fix-local`, `bench` |
| `patchpilot/runner.py` | Fixes one local bug folder; `fix-local` and every `bench` worker use it |
| `patchpilot/agent.py` | The loop. **All prompts are at the top of this file.** |
| `patchpilot/tools.py` | The 6 tools + path safety (no `..`, no absolute paths, symlinks resolved, `.env`/`.git` hidden) |
| `patchpilot/llm.py` | `chat(messages, tools)`; Gemini / OpenAI-compatible / scripted providers; retry with backoff |
| `patchpilot/sandbox.py` | Runs the test command through `kage run --json`, parses the report, keeps the last 60 lines |
| `patchpilot/issue.py` | Parses issue URLs, loads GitHub issues and BugForge `bug.json` folders |
| `patchpilot/github.py` | GitHub REST (`urllib`) + git clone/branch/commit/push with the token via `GIT_ASKPASS` |
| `patchpilot/events.py` | Appends JSONL events (format below, under *Event format*) |
| `patchpilot/config.py` | Tiny `.env` loader + settings |

Key design choices:

- **Exact-match edits.** `edit_file` replaces one snippet that must appear exactly once. Small edits are cheap in tokens, easy to review, and an ambiguous edit is refused instead of guessed.
- **We verify, not the model.** When the model says "done", PatchPilot runs the tests itself. Only a passing run in Kage counts as fixed.
- **Fresh conversation per attempt.** A retry starts a new conversation with the failure output, rather than piling on the reasoning that led to the wrong fix. The file edits are kept.
- **The answer key stays hidden.** From `bug.json` only `issue_title`, `issue_body` and `test_command` reach the LLM; `file`, `line` and `operator` are used only for stats. A unit test checks this.

---

## Setup (WSL2 Ubuntu)

```bash
cd ~                                                  # kage/ and patchpilot/ cloned side by side
cd kage && make && cd ..                              # build Kage (the sandbox), see kage/README.md
cd patchpilot
python3 -m venv .venv && source .venv/bin/activate   # optional: nothing to pip install
cp .env.example .env && nano .env                     # fill in your keys
```

### `.env`

| Variable | Meaning |
|---|---|
| `GEMINI_API_KEY` | Key from Google AI Studio. |
| `GITHUB_TOKEN` | **Fine-grained** token with access **only to your own test repos** (Contents: read/write, Issues: read, Pull requests: read/write). |
| `PP_ALLOWED_OWNERS` | Optional extra GitHub owners allowed. Empty = only the token's own account. |
| `PP_PROVIDER` | `gemini` (default), `openai` (any OpenAI-compatible API) or `scripted`. |
| `PP_MODEL` | Default `gemini-2.5-flash`. Also the cache key for benchmark results. |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | Only for `PP_PROVIDER=openai` (default base URL is Groq's). |
| `KAGE_BIN` | Path to the Kage binary. Default `../kage/kage` (relative to `patchpilot/`). |
| `PP_SANDBOX` | `kage` (default). `none` = **unsafe dev mode**: runs AI-edited code directly on your machine, with a loud warning. Only for development before Kage is built. |
| `PP_KAGE_TIMEOUT` | Seconds before Kage kills a test run (default 60). |
| `PP_KAGE_ROOTFS`, `PP_KAGE_ARGS` | Optional: rootfs path and extra `kage run` flags such as `--mem 512M`. |

Kage needs root. When PatchPilot is not running as root it calls `sudo -n kage ...`, so either run
`sudo -v` first (caches your password for a few minutes) or set `PP_KAGE_SUDO=0` if Kage can run without it.

---

## Commands

```bash
cd ~/patchpilot

# Fix a local BugForge-style bug folder (no GitHub needed)
python -m patchpilot fix-local ../bugs/mathkit-007 [--max-tries 3]

# Benchmark many bug folders; already-done bugs (same model) are skipped
python -m patchpilot bench ../bugs --limit 50 --workers 4

# Fix a real issue on YOUR OWN test repo and open a pull request
python -m patchpilot fix https://github.com/<you>/<test-repo>/issues/1 [--no-pr]
```

Logs are tagged by component: `[AGENT]` agent steps, `[KAGE]` sandbox runs, `[BATCH]` benchmark progress.

### Demo without an API key

`examples/bugs/` has 4 small bug folders in BugForge format (made by `examples/make_example_bugs.py` from the
tiny `mathkit` and `strkit` libraries in `examples/seed/`). `examples/scripts/` has a scripted "model" for each bug:
a fixed list of tool calls that replays like a real model would answer.

```bash
cd ~/patchpilot
PP_PROVIDER=scripted python -m patchpilot fix-local examples/bugs/mathkit-002
PP_PROVIDER=scripted python -m patchpilot bench examples/bugs --workers 2
```

The scripted runs exercise everything except the real model: tools, the retry loop, Kage, events, caching and the results file.
One script (`strkit-001`) deliberately misreads the bug, so the benchmark is not a fake 100%.

---

## Benchmark result (example bugs, scripted provider)

Measured on the build machine (Linux, running as root, Kage with the lite rootfs: host `/usr` bind-mounted
read-only), `PP_PROVIDER=scripted python -m patchpilot bench examples/bugs --workers 2`:

```
[BATCH] 4 bugs, 0 cached for model 'scripted', 4 to run with 2 workers
[BATCH] mathkit-001: FIXED (tries 1, tool calls 6, 0.07 s)
[BATCH] mathkit-002: FIXED (tries 2, tool calls 8, 0.12 s)
[BATCH] mathkit-003: FIXED (tries 1, tool calls 6, 0.05 s)
[BATCH] strkit-001: not fixed (tries 3, tool calls 7, 0.23 s)
[BATCH] fixed 3 of 4 (75%) -> results/bench-20261222-153418.json
[BATCH] per fixed bug: avg tries 1.33, avg tool calls 6.7, avg time 0.1 s
```

| Operator | Fixed |  | Seed | Fixed |
|---|---|---|---|---|
| CMP_SWAP | 1 / 1 | | mathkit | 3 / 3 |
| ARITH_SWAP | 1 / 1 | | strkit | 0 / 1 |
| OFF_BY_ONE | 1 / 1 | | | |
| DROP_GUARD | 0 / 1 | | | |

- 8 test runs went through Kage (inside: hostname `kage`, PID 1, no `/home`, no network); average **52 ms** per caged test run.
- Running `bench` again immediately: `4 cached ... 0 to run` — nothing is re-run.
- Sample files for Mission Control: `events/sample-mathkit-002.jsonl` (a run with one retry) and `results/sample-bench.json`.

These numbers measure the **pipeline**, not a model: the scripted model's moves are fixed in advance.
The real resume number comes from running `bench` with Gemini on the BugForge benchmark (target: 50 bugs).

### Event format (read by Mission Control)

One JSON object per line in `events/<run_id>.jsonl`, appended as the run happens:

```json
{"ts":"2026-12-22T15:34:18.469Z","run_id":"r-20261222-153418-45ce","bug_id":"mathkit-002","component":"agent","stage":"read_file","status":"ok","detail":"mathkit/stats.py lines 1-40"}
```

| Field | Values |
|---|---|
| `component` | which part wrote it: `kage`, `batch`, `agent`, `bugforge`, `dashboard` |
| `stage` | `start`, `list_files`, `read_file`, `search_code`, `edit_file`, `run_tests`, `retry`, `pr`, `finish`, `error` |
| `status` | `start`, `ok`, `fail` |
| `detail` | one line of text, at most 300 characters |

---

## Tests

```bash
cd ~/patchpilot
python3 -m unittest discover -s tests -t .     # no install needed
# or: python3 -m pytest -q
```

62 tests (2 of them run through the real Kage binary and are skipped if it is not built) cover: path confinement (`..`, absolute paths, symlink escapes, hidden `.env`/`.git`), exact-match edits,
the agent loop with the scripted provider (first-try fix, retry with failure feedback, 25-call cap, max tries,
API errors), that hidden `bug.json` fields never reach the model, Gemini request/response translation against
recorded sample payloads (including thought signatures and parallel function calls), OpenAI translation,
429/5xx backoff, events format, benchmark file format, caching per model, GitHub URL parsing and request
building with a mocked opener, token never on the git command line, and Kage report parsing.

---

## Limitations (honest list)

- **Live Gemini was not tested** in the build environment (no network access to Google). Request building and
  response parsing are unit-tested against sample payloads written from the API docs. First real run: watch for
  schema errors in the tool declarations.
- **Live GitHub was not tested** either (no token). URL parsing and request construction are unit-tested with a mocked opener.
- Tests are the only judge. A fix that passes weak tests can still be wrong (BugForge's kill rate tells you how strong the tests are).
- Edits persist across attempts, so a bad first edit can mislead the second attempt (the failure output usually reveals it).
- No cost tracking in tokens yet; cost is bounded by 3 tries × 25 tool calls per bug and by the cache.
- `bench --workers N` runs N agents in parallel; with a free Gemini key you will hit rate limits (429) quickly — the backoff handles it, but `--workers 1` or `2` is kinder.
- Python repos only (the prompts and the example test commands assume Python).

## Safety rules

1. **Only your own repos.** `fix` refuses any repo whose owner is not the token's account (or in `PP_ALLOWED_OWNERS`). Never point PatchPilot at other people's projects.
2. **Fine-grained token**, scoped to your test repos only. The token is sent as an HTTP header and to git through `GIT_ASKPASS`; it never appears in URLs, command lines, `.git/config` or logs.
3. **Nothing outside the workspace reaches the LLM.** Tools reject absolute paths, `..`, and symlinks that leave the workspace, and hide `.env` and `.git`.
4. **AI-written code runs only inside Kage.** `PP_SANDBOX=none` exists for development and prints a warning every run.
5. **Cheap by default.** Max 3 tries, 25 tool calls per try, cached results, `--limit 50`.

## Interview concepts

- **Tool calling**: the model returns a structured request (`{"name": "read_file", "args": {...}}`); our code runs it and sends back the result. The model decides what to read from the issue text, file listing and search results.
- **Agent loop with a budget**: stop conditions (finish / 25 calls / tests pass) keep cost and runaway loops bounded.
- **Exact-match editing** vs rewriting whole files.
- **Sandboxing**: why AI-edited tests must run in a container (Kage).
- **Exponential backoff** for 429 rate limits.
- **Caching** benchmark results per (model, bug) so nothing is paid for twice.
- **Process pool** for parallel benchmark runs.

See `docs/INTERVIEW.md` for questions and answers.
