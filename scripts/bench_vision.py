"""Speed test for the vision model on already-downloaded product images.

    .venv\Scripts\python scripts/bench_vision.py --n 20 [--dir data/images] [--total 2000]

Prints seconds per image, % valid JSON, and the estimated time for `--total` images.
Nothing is written to data/image_reads.json (the benchmark does not fill the real cache).
"""
from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from concierge.config import PROJECT_ROOT, get_settings
from concierge.crawler.image_reader import VisionReader, VisionUnavailable
from concierge.crawler.scope import load_scope


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20, help="images to read")
    ap.add_argument("--dir", type=Path, default=PROJECT_ROOT / "data" / "images", help="folder of .jpg files")
    ap.add_argument("--total", type=int, default=2000, help="images in the full crawl, for the estimate")
    ap.add_argument("--show", type=int, default=3, help="print this many reads")
    args = ap.parse_args()

    files = sorted(args.dir.glob("*_0.jpg"))[: args.n] or sorted(args.dir.glob("*.jpg"))[: args.n]
    if not files:
        print(f"no .jpg images in {args.dir}: run the images stage first, or pass --dir")
        return 1
    reader = VisionReader(get_settings(), timeout_s=load_scope().vision.timeout_s)
    try:
        reader.check()
    except VisionUnavailable as err:
        print(f"vision model not available: {err}")
        return 1

    print(f"model {reader.model} ({reader.provider}), {len(files)} images")
    reader.read(files[0].read_bytes())  # warm-up: the first call loads the model into memory
    times: list[float] = []
    valid = 0
    for i, f in enumerate(files, 1):
        t0 = time.monotonic()
        try:
            out = reader.read(f.read_bytes())
        except Exception as err:  # noqa: BLE001
            print(f"  {f.name}: error {type(err).__name__}: {err}")
            continue
        took = time.monotonic() - t0
        times.append(took)
        valid += out is not None
        if i <= args.show and out is not None:
            print(f"  {f.name} ({took:.1f} s): {out.model_dump_json()}")
    if not times:
        print("every read failed")
        return 1
    mean = statistics.mean(times)
    p95 = sorted(times)[max(0, int(len(times) * 0.95) - 1)]
    print(f"seconds/image: mean {mean:.1f}, median {statistics.median(times):.1f}, p95 {p95:.1f}")
    print(f"valid JSON: {valid}/{len(times)} ({100 * valid / len(times):.0f}%)")
    print(f"estimated total for {args.total} images: {mean * args.total / 3600:.1f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
