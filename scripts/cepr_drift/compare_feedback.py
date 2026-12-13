"""Post-hoc controls and order sensitivity for the frozen two-procedure panel."""
from collections import defaultdict, Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import gzip
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cepr_drift.procedure_credit import credit, estimate, read_tape
from scripts.cepr_drift.replay_credit import frozen_pair


@lru_cache(65536)
def forecast(signal):
    return int(estimate(signal)[0] > .5)


def information(t, methods, bank, c):
    tape = read_tape(t, bank, methods[c])
    determined = credit(methods, c, tape)
    ok = t["status"] == "admitted"
    if determined.identified != ok:
        raise ValueError("scope identification and admission differ")
    naive = c if ok else 1-c
    # Intentionally cheap post-hoc comparator. No counterfactual simulator.
    simple = None if ok and t["arity"] <= 1 else naive
    return dict(credit=determined.support, admission=naive, complexity=simple,
                recency=determined.support, fixed=None)


def replay(sequence, signal):
    history = ()
    solved = steps = 0
    decisions = []
    for candidates in sequence:
        if signal == "recency":
            choice = history[-1] if history else 0
        else:
            choice = forecast(history)
        decisions.append(choice)
        outcomes, correct, cost = candidates[choice]
        if outcomes[signal] is not None:
            history += (outcomes[signal],)
        solved += int(correct)
        steps += cost
    return solved, steps, decisions


def score(archive, frozen):
    pair = frozen_pair(frozen)
    codes = [m.digest for m in pair]
    streams = defaultdict(lambda: defaultdict(dict))
    with gzip.open(archive/"records.jsonl.gz") as file:
        for r in map(json.loads, file):
            t = r["trace"]
            if r["arm"] == "flat" or t["method"] not in codes:
                continue
            c = codes.index(t["method"])
            streams[r["stream"]][r["step"]][c] = (information(t, pair, frozen["bank"], c),
                                                  r["row"]["private_completed_pass"], t["steps"])
    names = ("credit", "admission", "complexity", "recency", "fixed")
    base, sums = {}, {n:[0,0] for n in names}
    with (archive/"choices.jsonl").open() as fp:
        actual = list(map(json.loads, fp))
    for label, rows in streams.items():
        seq = [rows[i] for i in range(18)]
        base[label] = {n:replay(seq,n) for n in names}
        assert base[label]["credit"][2] == [e["mixture"]["choice"] for k,_,e in actual if k==label]
        for n,(solved,steps,decisions) in base[label].items():
            sums[n][0] += solved
            sums[n][1] += steps
    # Scoring code alone defines permutations. Preserve within-class order and neutral slots.
    original = [streams["forward"][i] for i in range(18)]
    active = [i for i,v in enumerate(original) if v[0][1] != v[1][1]]
    by_choice = [[original[i] for i in active if original[i][c][1]] for c in range(2)]
    assert list(map(len,by_choice)) == [6,6]
    bins = defaultdict(Counter)
    stats = Counter()
    for selected in combinations(range(12),6):
        it = list(map(iter,by_choice))
        seq = original[:]
        choices = [int(j in selected) for j in range(12)]
        changes = sum(a!=b for a,b in zip(choices,choices[1:]))
        for i,c in zip(active,choices):
            seq[i] = next(it[c])
        hits = {n:replay(seq,n)[0] for n in names}
        delta = hits["credit"]-hits["recency"]
        for d in (stats,bins[changes]):
            d.update(hits)
            d["win" if delta>0 else "loss" if delta<0 else "tie"] += 1
            d["n"] += 1
    return dict(observed=base, totals=sums, orders=stats, changes=bins)


if __name__ == "__main__":
    print(json.dumps(score(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()))))
