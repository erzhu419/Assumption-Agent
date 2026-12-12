"""Descriptive endpoints for the fixed B2 panel interrupted at charges 1 and 29.

The callers bind the task order and receipt identities. Only completed cells
enter observed contrasts. Hypotheses refer to potential total trajectory length
and proof status, never to charges, tokens, timing or intervention provenance.
"""
from itertools import product

from .ab_decision import contrasts
from .ab_metrics import _CELLS, _validate
from .ab_partial import _pair, _scenario

MISSING_ARM = "M0R1"


def outcomes(known_failures):
    """Every feasible (total calls, proved) under stopping at first proof."""
    if type(known_failures) is not int or not 0 <= known_failures < 4:
        raise ValueError("Expected zero to three observed failures")
    return [(k, True) for k in range(known_failures + 1, 5)] + [(4, False)]


def _observed(rows, ids):
    if (len(ids) != 10 or not all(isinstance(i, str) and i.strip() == i and i for i in ids)
            or len(set(ids)) != 10):
        raise ValueError("Expected ten distinct ordered task identifiers")
    blocks = {i: {} for i in sorted(ids)}
    for row in rows:
        _validate(row)
        if row["timeout"] and row["proved"] and row["calls"] == 1:
            raise ValueError("A one-turn timeout cannot be a successful B2 cell")
        i = row["id"]
        arm = f"M{int(row['memory'])}R{int(row['repair'])}"
        if i not in blocks or arm in blocks[i]:
            raise ValueError("Unknown or duplicate cell")
        blocks[i][arm] = row
    for i, block in blocks.items():
        expected = set(_CELLS)
        if i in (ids[0], ids[2]):
            expected.remove(MISSING_ARM)
        if set(block) != expected:
            raise ValueError("Expected only the original two M0R1 gaps")
    return blocks


def _joint(blocks, first, third):
    for (t, u), (w, v) in product(outcomes(0), outcomes(2)):
        # Project to the two endpoints before introducing either hypothesis.
        projected = {i: {a: dict(calls=r["calls"], proved=r["proved"]) for a, r in block.items()}
                     for i, block in blocks.items()}
        projected[first][MISSING_ARM] = dict(calls=t, proved=u)
        scenario = _scenario(projected, third, w, v)
        del scenario["assumed_calls"], scenario["assumed_proved"]
        scenario["assumed"] = {first: dict(calls=t, proved=u), third: dict(calls=w, proved=v)}
        yield scenario


def two_gap_contrasts(rows, task_ids):
    """Score 38 complete cells. task_ids must follow the original panel order."""
    ids = tuple(task_ids)
    if isinstance(task_ids, (str, bytes, dict, set, frozenset)):
        raise ValueError("Expected ordered task identifiers")
    blocks = _observed(rows, ids)
    first, third = ids[0], ids[2]
    complete = contrasts([r for i, b in blocks.items() if i not in (first, third)
                          for r in b.values()])
    observed = [r for b in blocks.values() for r in b.values()]
    a = _pair(blocks, "M0R0", "M1R0")
    b = {}
    for m in ("M0", "M1"):
        pair = _pair(blocks, m+"R0", m+"R1")
        active = [block[m+"R1"] for block in blocks.values() if m+"R1" in block]
        pair["observed_repairs"] = dict(
            attempts=sum(x["proposed"] for x in active),
            rescued_ids=[x["id"] for x in active if x["rescued"]],
            early_ids=[x["id"] for x in active if x["rescued"] and x["calls"] < 4])
        b[m] = pair
    return dict(
        n_tasks=10, n_completed=len(observed), full_primary_status="undetermined",
        missing=[dict(id=i, arm=MISSING_ARM, ordinal=o, observed_failures=f,
                      reserved_requests=1, proved=None, calls=None, missing_usage=None,
                      missing_seconds=None, repair_source=None)
                 for i, o, f in [(first, 1, 0), (third, 29, 2)]],
        completed_calls=sum(r["calls"] for r in observed),
        timeout_cells=sorted([[i, a] for i, block in blocks.items()
                              for a, r in block.items() if r["timeout"]]),
        A=dict(endpoint="model_only_pass_at_4", **a),
        B=dict(endpoint="repair_assisted_R1_vs_model_only_R0", by_memory=b, overall=None),
        joint_complete=complete, joint_denominators={k: 8 for k in complete["summary"]["effects"]},
        sensitivity=list(_joint(blocks, first, third)),
        interpretation="Available pairs for A, B0, B1 use 10, 8, 10 tasks respectively. "
                       "Joint observed effects use the same eight complete tasks. "
                       "The 15 potential completions are not probabilities or billable requests. "
                       "Two earlier failures and two unconfirmed charges are outside completed_calls.")
