"""Optional offline PTS bridge for local, audited files. Requires ffprobe on PATH."""
from __future__ import annotations
import argparse
from bisect import bisect_left, bisect_right
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path
import subprocess


@lru_cache(maxsize=2)
def frame_times(path: Path):
    # Demux the complete file so seeking cannot move a boundary or reset the clock.
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=time_base:frame=pts", "-of", "json", str(path.resolve(strict=True))]
    result = subprocess.run(command, capture_output=True, check=True, text=True)
    if result.stderr.strip():
        raise ValueError(f"decode error for {path}: {result.stderr[:250]}")
    body = json.loads(result.stdout)
    base = Fraction(body["streams"][0]["time_base"])
    t = tuple(float(int(f["pts"]) * base) for f in body["frames"])
    if not t or any(a >= b for a, b in zip(t, t[1:])):
        raise ValueError(f"missing or nonmonotone presentation times in {path}")
    return t


def attach(row, root):
    if (row["label"] != "target" or row.get("clean_to_event") is not True
            or row.get("event") is None or row.get("clock") is None):
        return row
    if "pts" in row:
        raise ValueError("refusing to replace existing PTS")
    base = Path(root).resolve(strict=True)
    path = (base / row["media"]).resolve(strict=True)
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError("expected regular local media under media root")
    times = frame_times(path)
    if row["event"][1] > times[-1] + 1e-9 or row["start"] < times[0] - 1e-9:
        raise ValueError("shot annotation outside video PTS, check time origin")
    i = bisect_left(times, row["start"])
    j = bisect_right(times, row["event"][0])
    return dict(row, pts=times[i:j])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--root", required=True, type=Path)
    args = ap.parse_args()
    with args.manifest.open(encoding="utf8") as rows:
        for raw in rows:
            print(json.dumps(attach(json.loads(raw), args.root), allow_nan=False))


if __name__ == "__main__":
    main()
