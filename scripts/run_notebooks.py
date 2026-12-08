"""Execute notebooks top to bottom and save their outputs in place (the build check).

Usage: python scripts/run_notebooks.py [notebook ...]   (default: notebooks/*.ipynb in name order)
Exit code 1 if any notebook fails.
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import nbformat
from nbconvert.preprocessors import CellExecutionError, ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"
KERNEL = "kapruka"  # registered by `make kernel`: the project .venv, never the global python3


def run(path: Path) -> bool:
    nb = nbformat.read(path, as_version=4)
    ep = ExecutePreprocessor(timeout=1800, kernel_name=KERNEL)
    start = time.perf_counter()
    try:
        ep.preprocess(nb, {"metadata": {"path": str(path.parent)}})
        ok = True
    except CellExecutionError as err:
        print(f"FAIL {path.relative_to(ROOT)}\n{str(err)[-1500:]}")
        ok = False
    nbformat.write(nb, path)  # keep outputs, including the failing cell's traceback
    if ok:
        print(f"PASS {path.relative_to(ROOT)} ({time.perf_counter() - start:.0f}s)")
    return ok


def main(argv: list[str]) -> int:
    if sys.platform == "win32":  # zmq needs a selector event loop on Windows
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    paths = [Path(a).resolve() for a in argv] or sorted(NOTEBOOK_DIR.glob("*.ipynb"))
    if not paths:
        print("no notebooks found")
        return 0
    results = [run(p) for p in paths]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
