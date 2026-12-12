"""Fixed 10-block descriptive analysis with one unavailable M0R1 trajectory."""

from ha_hegel_b2.ab_decision import contrasts
from ha_hegel_b2.ab_metrics import _contrasts, _validate

_ARMS = {"M0R0", "M0R1", "M1R0", "M1R1"}
_MISSING = "M0R1"


def _blocks(rows, missing_id):
    if not isinstance(missing_id, str) or not missing_id or missing_id.strip() != missing_id:
        raise ValueError("Invalid missing task id")
    blocks = {}
    for row in rows:
        _validate(row)
        if row["proved"] and row["calls"] == 1 and row["timeout"]:
            raise ValueError("Contradictory one-turn timeout and success")
        block = blocks.setdefault(row["id"], {})
        arm = f"M{int(row['memory'])}R{int(row['repair'])}"
        if arm in block:
            raise ValueError(f"Duplicate {arm} on {row['id']}")
        block[arm] = row
    if len(blocks) != 10 or missing_id not in blocks:
        raise ValueError("Expected ten tasks including the specified incomplete task")
    for name, block in blocks.items():
        expected = _ARMS - {_MISSING} if name == missing_id else _ARMS
        if set(block) != expected:
            raise ValueError("Only M0R1 of the specified task may be missing")
    return {name: blocks[name] for name in sorted(blocks)}


def _pair(blocks, off, on):
    ids = [i for i, b in blocks.items() if off in b and on in b]
    before, after = (sum(blocks[i][arm]["calls"] for i in ids) for arm in (off, on))
    def outcomes(delta):
        return [i for i in ids if blocks[i][on]["proved"] - blocks[i][off]["proved"] == delta]
    gained, lost = outcomes(1), outcomes(-1)
    return dict(comparison=f"{on} vs {off}", n_pairs=len(ids),
                gained_ids=gained, lost_ids=lost, unchanged_ids=outcomes(0),
                pass_rate_difference=(len(gained) - len(lost)) / len(ids),
                calls_off=before, calls_on=after, calls_saved=before - after,
                mean_calls_difference=(after - before) / len(ids),
                fewer_calls_without_loss=not lost and after < before)


def _scenario(blocks, missing_id, calls, proved):
    # Hypotheses have only proof and request outcomes. No artificial usage,
    # timeout, repair-source or timing fields may enter any observed summary.
    full = {i: {a: dict(proved=int(x["proved"]), calls=x["calls"])
                for a, x in b.items()} for i, b in blocks.items()}
    full[missing_id][_MISSING] = dict(calls=calls, proved=int(proved))
    effects = [_contrasts(b) for b in full.values()]
    means = {
        key: dict(n_tasks=len(effects), **{
            v: sum(task[key][v] for task in effects) / len(effects)
            for v in ("proved", "calls")})
        for key in effects[0]
    }
    m0, m1 = (_pair(full, m+"R0", m+"R1") for m in ("M0", "M1"))
    saved = m0["calls_saved"] + m1["calls_saved"]
    overall = dict(n_tasks=len(full), n_pairs=2*len(full), calls_saved=saved,
                   calls_off=m0["calls_off"] + m1["calls_off"],
                   calls_on=m0["calls_on"] + m1["calls_on"],
                   fewer_calls_without_loss=saved > 0 and not m0["lost_ids"] and not m1["lost_ids"])
    return dict(assumed_calls=calls, assumed_proved=proved, effects=means,
                B_M0=m0, B_overall=overall)


def partial_contrasts(rows, missing_id):
    """Only observed pairs enter A or B. No 9-versus-10 marginal averages.

    Joint effects use nine complete tasks. On-minus-off means follow ab_metrics.
    Positive calls_saved denotes fewer requests. Sensitivity is hypothetical.
    """
    blocks = _blocks(rows, missing_id)
    complete = contrasts([x for i, b in blocks.items() if i != missing_id
                          for x in b.values()])
    observed = [x for b in blocks.values() for x in b.values()]
    n_joint = complete["summary"]["n_tasks"]
    a = _pair(blocks, "M0R0", "M1R0")
    b = {m: _pair(blocks, m+"R0", m+"R1") for m in ("M0", "M1")}
    for label, pair in b.items():
        active = [v[label+"R1"] for v in blocks.values() if label+"R1" in v]
        pair["observed_repairs"] = dict(
            attempts=sum(x["proposed"] for x in active),
            rescued_ids=[x["id"] for x in active if x["rescued"]],
            early_ids=[x["id"] for x in active if x["rescued"] and x["calls"] < 4])
    scenarios = [_scenario(blocks, missing_id, k, True) for k in range(1, 5)]
    scenarios.append(_scenario(blocks, missing_id, 4, False))
    return dict(
        n_tasks=len(blocks), n_completed=len(observed),
        full_primary_status="undetermined",
        missing=dict(id=missing_id, arm=_MISSING, proved=None, calls=None,
                     reserved_requests=1, usage=None, model_cost=None),
        completed_calls=sum(x["calls"] for x in observed),
        timeout_cells=sorted([[x["id"], arm] for block in blocks.values()
                              for arm, x in block.items() if x["timeout"]]),
        A=dict(endpoint="model_only_pass_at_4", **a),
        B=dict(endpoint="repair_assisted_R1_vs_model_only_R0", by_memory=b, overall=None),
        joint_complete=complete,
        joint_denominators={k: n_joint for k in complete["summary"]["effects"]},
        sensitivity=scenarios,
        interpretation="Original ten-task joint endpoint unresolved. Complete blocks and "
                       "available pairs are descriptive. Five hypothetical completions "
                       "represent the full missing trajectory including its first slot. No "
                       "missing usage, cost or time is imputed.",
    )
