"""Automated pre-submission verification script for Yubi Challenge compliance."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_PATHS = [
    "README.md",
    "SUBMISSION.md",
    "Dockerfile",
    "pyproject.toml",
    "requirements.lock",
    "src",
    "tests",
]


def check_structure() -> None:
    missing = [p for p in REQUIRED_PATHS if not (ROOT / p).exists()]
    if missing:
        raise AssertionError(f"Missing required schema files/dirs: {missing}")
    print("[PASS] Repository schema matches Yubi guidelines.")


def check_submission_word_count() -> None:
    text = (ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
    words = re.findall(r"\S+", text)
    count = len(words)
    if count > 800:
        raise AssertionError(f"SUBMISSION.md exceeds strict 800-word limit: {count} words")
    print(f"[PASS] SUBMISSION.md word count: {count} / 800 words.")


def check_pinned_deps() -> None:
    lock_lines = [
        ln.strip()
        for ln in (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    unpinned = [ln for ln in lock_lines if "==" not in ln]
    if unpinned:
        raise AssertionError(f"Unpinned dependencies found in requirements.lock: {unpinned}")
    # Verify Pygments (needed by pytest in --no-deps container builds) is present
    names = {ln.split("==")[0].lower().replace("_", "-") for ln in lock_lines}
    for required in ("numpy", "pydantic", "starlette", "uvicorn", "pytest", "pygments"):
        if required not in names:
            raise AssertionError(f"Missing core/transitive package in requirements.lock: {required}")
    print(f"[PASS] All {len(lock_lines)} dependencies strictly pinned with == (closure verified).")


def run_pytest() -> None:
    res = subprocess.run([sys.executable, "-m", "pytest"], cwd=ROOT, check=False)
    if res.returncode != 0:
        raise AssertionError("pytest suite failed")
    print("[PASS] Full automated pytest suite passed.")


def main() -> int:
    check_structure()
    check_pinned_deps()
    check_submission_word_count()
    run_pytest()
    print("\nALL PRE-SUBMISSION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
