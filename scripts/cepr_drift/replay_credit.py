"""Audit past decision bounds without using grades to update the selector."""
import gzip
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cepr_drift.procedure_credit import credit, profile, read_tape
from scripts.cepr_drift.paired_acquisition import method


def frozen_pair(f):
    pair = tuple(method(v["method"]) for v in f["family"]
                 if v["method"]["policy"] == "joint" and v["method"]["scope_weights"])
    if len(pair) != 2 or pair[-1].digest != f["digest"]:
        raise ValueError("wrong procedure bank")
    return pair[::-1]


def audit(f, records):
    pair = frozen_pair(f)
    counts, scores = Counter(), {}
    for r in records:
        if r["arm"] not in ("selected", "successful"):
            continue
        c = int(r["arm"] == "successful")
        t = r["trace"]
        raw = read_tape(t, f["bank"], pair[c])
        got = credit(pair, c, raw)
        key = t["scope"]
        assert c not in scores.setdefault(key, {})
        scores[key][c] = (got, r["row"]["private_completed_pass"])
    for both in scores.values():
        realized = int(both[1][1])-int(both[0][1])
        for c, (est, correct) in both.items():
            assert est.identified == correct
            assert realized in est.advantages
            counts[str((c, est.advantages, realized))] += 1
    assert len(scores) == 42
    return dict(pairs=len(scores), bounds=counts,
                populations=[dict(Counter(str(credit(pair, i, t).advantages)
                                          for t, _ in profile(m))) for i, m in enumerate(pair)])


if __name__ == "__main__":
    with gzip.open(sys.argv[2]) as log:
        print(json.dumps(audit(json.loads(Path(sys.argv[1]).read_text()), map(json.loads, log))))
