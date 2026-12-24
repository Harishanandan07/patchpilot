"""Tiny test runner so the tests work without pytest installed.

Finds tests/test_*.py, runs every function named test_*, prints one line per
test and exits with 1 if anything failed (the exit code is what Kage reports).
"""
import importlib.util
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    failed = passed = 0
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in sorted(n for n in dir(module) if n.startswith("test_")):
            try:
                getattr(module, name)()
                passed += 1
                print(f"PASS tests/{path.name}::{name}")
            except Exception as e:
                failed += 1
                tb = traceback.extract_tb(e.__traceback__)[-1]
                print(f"FAIL tests/{path.name}::{name}: {type(e).__name__}: {e}")
                print(f"     at {Path(tb.filename).name}:{tb.lineno}: {tb.line}")
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
