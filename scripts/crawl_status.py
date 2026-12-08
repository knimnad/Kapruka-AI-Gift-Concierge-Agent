"""Show how far the crawl is, in plain words (read-only: it never touches the running crawl).

    .venv\Scripts\python scripts/crawl_status.py          # once
    .venv\Scripts\python scripts/crawl_status.py --watch  # refresh every 60 s (Ctrl+C to quit)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "data" / "crawl_state"
LOG = STATE / "crawl.log"

STAGE_RE = re.compile(r"^(\S+ \S+) .*=== stage (\w+) (started|finished)")
TOTAL_RE = re.compile(r"^(\S+ \S+) .*(listing pages|product pages|images|image reads): (\d+) to (?:crawl|do|read)")
PROGRESS_RE = re.compile(r"^(\S+ \S+) .*(listing pages|product pages|images|image reads) (\d+)/(\d+)")
NAMES = {"discover": "Finding categories", "listings": "List pages", "products": "Product pages",
         "images": "Pictures", "catalog": "Writing catalog.json", "vision": "Picture reading (local AI)"}
STEPS = ["discover", "listings", "products", "images", "catalog", "vision"]


def _time(text: str) -> datetime:
    return datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S")


def _lines(name: str) -> int:
    p = STATE / name
    if not p.exists():
        return 0
    with p.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _running() -> bool:
    pid_file = STATE / "crawl.pid"
    if not pid_file.exists():
        return False
    pid = pid_file.read_text(encoding="ascii", errors="ignore").strip()
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
        return pid in out
    return Path(f"/proc/{pid}").exists()


def status() -> str:
    if not LOG.exists():
        return "No crawl has started yet (data/crawl_state/crawl.log is missing)."
    stage, stage_state, stage_start = None, None, None
    total = done = 0
    total_time = progress_time = None
    errors = 0
    for line in LOG.read_text(encoding="utf-8", errors="ignore").splitlines():
        if " | ERROR " in line:
            errors += 1
        if m := STAGE_RE.match(line):
            stage, stage_state = m.group(2), m.group(3)
            if stage_state == "started":
                stage_start, total, done, total_time, progress_time = _time(m.group(1)), 0, 0, None, None
        elif m := TOTAL_RE.match(line):
            total, done, total_time = int(m.group(3)), 0, _time(m.group(1))
        elif m := PROGRESS_RE.match(line):
            done, total, progress_time = int(m.group(3)), int(m.group(4)), _time(m.group(1))

    out = [f"Time now: {datetime.now():%H:%M}"]
    out.append(f"Crawler running: {'YES' if _running() else 'NO (stopped or finished)'}")
    if stage:
        step_no = STEPS.index(stage) + 1 if stage in STEPS else "?"
        state = "working" if stage_state == "started" else "finished"
        out.append(f"Current stage: {step_no}/{len(STEPS)} {NAMES.get(stage, stage)} ({state})")
    if stage_state == "started" and total:
        pct = 100 * done / total
        out.append(f"Progress in this stage: {done}/{total} ({pct:.0f}%)")
        if done and total_time and progress_time and progress_time > total_time:
            per_item = (progress_time - total_time).total_seconds() / done
            left = timedelta(seconds=per_item * (total - done))
            finish = progress_time + left
            out.append(f"Speed: {per_item:.1f} s per item; this stage ends at about {finish:%H:%M}")
    out.append(
        f"Saved so far: {_lines('listings.jsonl')} list pages, {_lines('products.jsonl')} products, "
        f"{_lines('images.jsonl')} products with pictures done"
    )
    reads = ROOT / "data" / "image_reads.json"
    if reads.exists():
        try:
            out.append(f"Pictures read by the AI: {len(json.loads(reads.read_text(encoding='utf-8')))}")
        except json.JSONDecodeError:
            pass
    if (ROOT / "data" / "catalog.json").exists():
        out.append("catalog.json: READY")
    out.append(f"Errors in the log: {errors}")
    out += _recent(stage)
    return "\n".join(out)


def _last_records(name: str, n: int = 5) -> list[dict]:
    p = STATE / name
    if not p.exists():
        return []
    with p.open("rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 200_000))
        lines = f.read().decode("utf-8", errors="ignore").splitlines()[1:]
    out = []
    for line in lines[-n:]:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def _recent(stage: str | None) -> list[str]:
    """The last 5 things the crawler did in the current stage."""
    rows: list[str] = []
    if stage == "listings":
        for r in _last_records("listings.jsonl"):
            what = f"ERROR {r['error']}" if r.get("error") else f"{len(r.get('cards') or [])} products"
            rows.append(f"  list page  {r.get('listing_name', r.get('listing_id'))}: {what}")
    elif stage == "products":
        for r in _last_records("products.jsonl"):
            if r.get("error"):
                rows.append(f"  product    {r.get('url')}: ERROR {r['error']}")
            else:
                price = f"Rs {r['price_lkr']:,.0f}" if r.get("price_lkr") else "no price"
                path = " > ".join(r.get("category_path") or [])
                rows.append(f"  product    {r.get('name')} | {price} | {r.get('availability')} | {path}")
    elif stage == "images":
        for r in _last_records("images.jsonl"):
            rows.append(f"  pictures   {r['id']}: {r['image_status']} ({len(r.get('image_paths') or [])} saved)")
    return (["Last things done:"] + rows) if rows else []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", action="store_true", help="refresh every 60 seconds")
    args = ap.parse_args()
    while True:
        text = status()
        if args.watch:
            print("\033[2J\033[H", end="")
        print(text)
        if not args.watch:
            return 0
        try:
            time.sleep(60)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
