"""Build the submission ZIP: the committed code and notebooks, plus the report PDF.

Only files committed to git go in (via ``git archive``), so ``.env``, CLAUDE.md,
images, raw HTML, Qdrant data, sessions and real profiles can never slip in.
The report is added on top because it is not committed.

Usage:  python scripts/make_submission_zip.py [--report reports/Kapruka_Gift_Concierge_Report.pdf] [--folder]
        --folder also unpacks the checked ZIP into a plain folder next to it (to zip and upload by hand).
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "kapruka-gift-concierge/"
BLOCKED = re.compile(
    r"(^|/)(\.env|CLAUDE\.md|recipient_profiles\.json|profile_embeddings\.json"
    r"|tavily_usage\.json)$|(^|/)(qdrant_data|node_modules|dist|crawl_state|images|raw"
    r"|superpowers)/"
)
KEY_LIKE = re.compile(rb"(?<![A-Za-z0-9])(sk-(?:proj-)?[A-Za-z0-9_]{20,}|tvly-[A-Za-z0-9]{16,}|sk-lf-[0-9a-f-]{20,})")


def git_tree() -> str:
    """Path of this project inside its git repo, as ``HEAD:<path>`` wants it."""
    out = subprocess.run(["git", "rev-parse", "--show-prefix"], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    return out.stdout.strip().rstrip("/")


def build(report: Path, out: Path) -> None:
    tree = git_tree()
    spec = f"HEAD:{tree}" if tree else "HEAD"
    subprocess.run(["git", "archive", "--format=zip", f"--prefix={PREFIX}",
                    "-o", str(out), spec], cwd=ROOT, check=True)
    with zipfile.ZipFile(out, "a", zipfile.ZIP_DEFLATED) as z:
        z.write(report, PREFIX + "reports/" + report.name)
    check(out)


def check(out: Path) -> None:
    """Fail if a blocked file or anything that looks like an API key is inside."""
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        files = [n for n in names if not n.endswith("/")]
        bad = [n for n in files if BLOCKED.search(n[len(PREFIX):])
               and not n.endswith(".gitkeep")]
        keys = [n for n in files if KEY_LIKE.search(z.read(n))]
    if bad or keys:
        out.unlink()
        sys.exit(f"Stopped: blocked files {bad} or key-like text in {keys}")
    size = out.stat().st_size / 1e6
    print(f"{out}  ({len(names)} entries, {size:.1f} MB)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", default="reports/Kapruka_Gift_Concierge_Report.pdf")
    p.add_argument("--out", default="kapruka-gift-concierge-submission.zip")
    p.add_argument("--folder", action="store_true", help="also unpack it into a plain folder")
    a = p.parse_args()
    report = (ROOT / a.report).resolve()
    if not report.exists():
        sys.exit(f"Report not found: {report}")
    out = (ROOT.parent / a.out).resolve()
    build(report, out)
    if a.folder:
        folder = out.parent / PREFIX.rstrip("/")
        if folder.exists():
            shutil.rmtree(folder)
        with zipfile.ZipFile(out) as z:
            z.extractall(out.parent)
        out.unlink()
        print(f"folder: {folder}")


if __name__ == "__main__":
    main()
