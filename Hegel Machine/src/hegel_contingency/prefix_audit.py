"""Count duration and 10 Hz sample eligibility from normalized shot records.

This module consumes *audited* event bounds and edit-free shot intervals.
It neither infers labels from a clip end nor estimates clocks from frame rate.
All media coordinates must use one presentation timestamp origin per row.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

LEADS = (2, 3, 4)
MIN_HISTORY = 1.5
EPS = 1e-9


def _number(x):
    if type(x) not in (float, int) or not isfinite(x):
        raise ValueError("expected finite JSON number")
    return float(x)


class Clock:
    """List of [media_start, media_end, min_rate, max_rate] on one clean shot."""
    def __init__(self, bounds):
        self.begin, self.lower, self.upper = [], [], []
        self.lo_rate, self.hi_rate = [], []
        last = None
        low = high = 0.
        for interval in bounds:
            a, b, lo, hi = map(_number, interval)
            if b <= a or not 0 < lo <= hi or (last is not None and a != last):
                raise ValueError("invalid or noncontiguous clock intervals")
            self.begin.append(a)
            self.lower.append(low)
            self.upper.append(high)
            self.lo_rate.append(lo)
            self.hi_rate.append(hi)
            low += lo * (b - a)
            high += hi * (b - a)
            last = b
        if last is None:
            raise ValueError("empty clock")
        self.end = last

    def at(self, t, upper=False):
        i = bisect_right(self.begin, t) - 1
        if i < 0 or t > self.end:
            raise ValueError("timestamp outside verified clock")
        accum, rate = (self.upper, self.hi_rate) if upper else (self.lower, self.lo_rate)
        return accum[i] + (t - self.begin[i]) * rate[i]


def _schedule(lo, hi, h, tolerance):
    # lo and hi are lower/upper physical leads, monotonically decreasing in PTS.
    # Every selected frame is at or before the requested physical cutoff.
    idx = []
    k = 0
    for j in range(15, -1, -1):
        target = h + j / 10
        while k < len(lo) and lo[k] + EPS >= target:
            k += 1
        i = k - 1
        if i < 0 or hi[i] > target + tolerance + EPS or (idx and i <= idx[-1]):
            return None
        idx.append(i)
    return idx


def assess(row, tolerance=.08):
    """Return per-lead outcomes. Unknowns stay in the original denominator."""
    if not 0 <= _number(tolerance) < .1:
        raise ValueError("tolerance must be in [0,0.1)")
    def all_h(status):
        return {str(h): {"status": status} for h in LEADS}
    label = row["label"]
    if label in ("unknown", "other", "non_event"):
        return all_h(label)
    if label != "target":
        raise ValueError("unrecognized label")
    if row.get("event") is None:
        return all_h("unknown_event")
    if row.get("clean_to_event") is not True:
        return all_h("unverified_shot")
    if row.get("clock") is None:
        return all_h("ordinal_only")
    clock = Clock(row["clock"])
    emin, emax = map(_number, row["event"])
    if emin > emax:
        raise ValueError("invalid event interval")
    s = _number(row["start"])
    if s > emin:
        raise ValueError("start must precede entire event interval")
    t0, t1 = clock.at(emin), clock.at(emax, True)
    dmin, dmax = t0 - clock.at(s), t1 - clock.at(s, True)
    pts = [_number(x) for x in row.get("pts", [])]
    if any(b <= a for a, b in zip(pts, pts[1:])) or (pts and pts[0] < s):
        raise ValueError("PTS must be strictly increasing within the clean shot")
    pts = [p for p in pts if p <= emin]
    lo = [t0 - clock.at(p) for p in pts]
    hi = [t1 - clock.at(p, True) for p in pts]
    out = {}
    for h in LEADS:
        item = out[str(h)] = {"seconds_min": dmin, "seconds_max": dmax}
        if dmax + EPS < h + MIN_HISTORY:
            item["status"] = "too_short"
        elif dmin + EPS < h + MIN_HISTORY:
            item["status"] = "duration_uncertain"
        elif not pts:
            item["status"] = "duration_only"
        else:
            indices = _schedule(lo, hi, h, tolerance)
            item["status"] = "grid_ok" if indices else "grid_unverified"
            if indices:
                item["indices"] = indices
    return out


def audit(path, tolerance=.08, expected=None, priority=None):
    digest = sha256()
    seen = set()
    counts = {group: {str(h): Counter() for h in LEADS}
              for group in ("all", "priority")}
    n_priority = 0
    with open(path, "rb") as f:
        for i, line in enumerate(f, 1):
            digest.update(line)
            try:
                row = json.loads(line)
                key = row["record_id"]
                if not isinstance(key, str) or not key.strip() or key in seen:
                    raise ValueError("empty or duplicate canonical record_id")
                if type(row["priority"]) is not bool:
                    raise ValueError("priority must be explicit boolean")
                seen.add(key)
                n_priority += int(row["priority"])
                for h, info in assess(row, tolerance).items():
                    counts["all"][h][info["status"]] += 1
                    if row["priority"]:
                        counts["priority"][h][info["status"]] += 1
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"invalid manifest row {i}: {exc}") from exc
    if not seen or (expected is not None and len(seen) != expected):
        raise ValueError("missing or unexpected population size")
    if priority is not None and n_priority != priority:
        raise ValueError("unexpected priority cohort size")
    return {"schema": "prefix-survival/1", "sha256": digest.hexdigest(),
            "n": len(seen), "n_priority": n_priority, "max_age_s": tolerance,
            "horizon_counts": counts}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--expect", type=int)
    ap.add_argument("--priority", type=int)
    ap.add_argument("--max-age", type=float, default=.08)
    args = ap.parse_args()
    print(json.dumps(audit(args.manifest, args.max_age, args.expect, args.priority),
                     allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
