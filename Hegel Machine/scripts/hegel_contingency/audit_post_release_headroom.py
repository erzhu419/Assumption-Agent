"""Compute the DEV-Criticality-21 post-release headroom gate without simulation."""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hegel_contingency.post_release_headroom_audit import audit_archive, validate_dev_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="DEV crit_v1 shard directory")
    parser.add_argument("--output", type=Path, help="new summary JSON outside the archive (default stdout)")
    parser.add_argument("--workers", type=int, default=1, help="parallel shard validators")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    archive = validate_dev_path(args.archive)
    if args.output:
        path = validate_dev_path(args.output)
        if (path.exists() or path.is_symlink() or not path.parent.is_dir()
                or archive.resolve() in path.resolve().parents):
            parser.error("choose a new output file outside the read-only archive")
    summary = audit_archive(archive, workers=args.workers)
    report = json.dumps(summary, sort_keys=True, allow_nan=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(report + "\n")
        print(summary["gate_verdict"], summary["sha256"])
    else:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
