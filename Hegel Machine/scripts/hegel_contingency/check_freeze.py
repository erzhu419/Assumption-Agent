"""Read-only check for a clean V1 baseline and an additive contingency package."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

BASE = '516823d672d61e7826fe8b6e9247c83d1c335c98'
ALLOWED = tuple("Hegel Machine/" + d + "/hegel_contingency/"
                for d in ("src", "scripts", "tests", "docs"))


def check(base=BASE):
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"],
                                        text=True).rstrip("\n"))
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args])
    git("merge-base", "--is-ancestor", base, "HEAD")
    commands = {
        "committed": ("diff", "--no-renames", "--name-only", "-z", base, "HEAD", "--"),
        "staged": ("diff", "--no-renames", "--name-only", "-z", "--cached", "HEAD", "--"),
        "working": ("diff", "--no-renames", "--name-only", "-z", "--"),
        "untracked": ("ls-files", "--others", "--exclude-standard", "-z")
    }
    failures = []
    for label, args in commands.items():
        for raw in git(*args).split(b"\0"):
            if raw and not os.fsdecode(raw).startswith(ALLOWED):
                failures.append((label, os.fsdecode(raw)))
    return failures


if __name__ == "__main__":
    errors = check()
    if errors:
        for category, name in errors:
            print(category, repr(name), file=sys.stderr)
        raise SystemExit(1)
    print("PASS: parent is an ancestor and only contingency paths differ")
