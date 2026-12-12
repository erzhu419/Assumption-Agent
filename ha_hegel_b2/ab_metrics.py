"""Descriptive task-blocked contrasts for a complete memory-by-repair study."""

from math import isfinite

_FLAGS = ("memory", "repair", "proved", "rescued", "timeout")
_COUNTS = ("calls", "input_tokens", "cached_input_tokens", "output_tokens",
           "reasoning_output_tokens", "proposed")
_TIMES = ("model_seconds", "lean_seconds", "wall_seconds")
_FIELDS = frozenset(("id", *_FLAGS, *_COUNTS, *_TIMES))
_COSTS = (*_COUNTS, *_TIMES, "uncached_input_tokens", "tokens")
_CELLS = ("M0R0", "M0R1", "M1R0", "M1R1")


def _validate(row):
    if not isinstance(row, dict) or set(row) != _FIELDS:
        raise ValueError("Expected exactly the completed trajectory fields")
    name = row["id"]
    if not isinstance(name, str) or not name or name != name.strip():
        raise ValueError("Expected a nonempty, trimmed task id")
    for key in _FLAGS:
        if type(row[key]) is not bool:
            raise ValueError(f"{name}: expected Boolean {key}")
    for key in _COUNTS:
        if type(row[key]) is not int or row[key] < 0:
            raise ValueError(f"{name}: expected nonnegative integer {key}")
    for key in _TIMES:
        value = row[key]
        if type(value) not in (int, float) or value < 0 or not isfinite(value):
            raise ValueError(f"{name}: expected finite nonnegative {key}")
    if row["cached_input_tokens"] > row["input_tokens"] or (
            row["reasoning_output_tokens"] > row["output_tokens"]):
        raise ValueError(f"{name}: token subset exceeds its total")
    calls = row["calls"]
    if not 1 <= calls <= 4 or (not row["proved"] and calls != 4):
        raise ValueError(f"{name}: incomplete or over-budget trajectory")
    if not row["repair"] and row["proposed"]:
        raise ValueError(f"{name}: proposal in repair-off arm")
    if row["rescued"] and (not row["proved"] or not row["proposed"]):
        raise ValueError(f"{name}: rescue requires a verified proposal")
    # An unedited successful final response cannot also trigger a candidate.
    failures = calls - int(row["proved"] and not row["rescued"])
    if row["proposed"] > failures:
        raise ValueError(f"{name}: more proposals than failed model responses")
    if row["timeout"] and not failures:
        raise ValueError(f"{name}: timeout on the sole directly verified response")


def _values(row):
    return dict(
        proved=int(row["proved"]), timeout=int(row["timeout"]),
        rescued=int(row["rescued"]), triggered=int(row["proposed"] > 0),
        uncached_input_tokens=row["input_tokens"] - row["cached_input_tokens"],
        tokens=row["input_tokens"] + row["output_tokens"],
        **{key: row[key] for key in (*_COUNTS, *_TIMES)},
    )


def _contrasts(block):
    # All effects are computed within a task before taking equal-weight means.
    a, b, c, d = (block[label] for label in _CELLS)
    def subtract(x, y):
        return {key: x[key] - y[key] for key in x}

    def average(x, y):
        return {key: (x[key] + y[key]) / 2 for key in x}

    m0, m1 = subtract(c, a), subtract(d, b)
    r0, r1 = subtract(b, a), subtract(d, c)
    return dict(memory=average(m0, m1), repair=average(r0, r1),
                memory_at_repair_off=m0, memory_at_repair_on=m1,
                repair_at_memory_off=r0, repair_at_memory_on=r1,
                interaction=subtract(m1, m0))


def summarize(rows):
    """Require all four binary cells per task, including timeout-bearing runs.

    Input is a set of complete trajectories, not pending or failed client jobs.
    A timeout denotes one or more ordinary verifier timeouts in the trajectory.
    Cache and reasoning fields are subsets and never double counted.  The four
    rows per task are paired measurements, not independent replicates.
    """
    tasks = {}
    for row in rows:
        _validate(row)
        arm = f"M{int(row['memory'])}R{int(row['repair'])}"
        block = tasks.setdefault(row["id"], {})
        if arm in block:
            raise ValueError(f"Duplicate cell {arm} for {row['id']}")
        block[arm] = _values(row)
    if not tasks:
        raise ValueError("No complete tasks")
    for name, block in tasks.items():
        if set(block) != set(_CELLS):
            raise ValueError(f"Missing cells for {name}: {sorted(set(_CELLS) - set(block))}")

    ids = sorted(tasks)
    n = len(ids)
    metrics = tuple(tasks[ids[0]][_CELLS[0]])
    cells = {}
    for arm in _CELLS:
        total = {k: sum(tasks[i][arm][k] for i in ids) for k in metrics}
        passed = total["proved"]
        cells[arm] = dict(
            n=n, totals=total,
            mean={k: total[k] / n for k in metrics},
            cost_per_proof={k: total[k] / passed if passed else None for k in _COSTS},
            timeout_ids=[i for i in ids if tasks[i][arm]["timeout"]],
            rescued_ids=[i for i in ids if tasks[i][arm]["rescued"]],
        )
    by_task = {i: _contrasts(tasks[i]) for i in ids}
    effects = {}
    for contrast in by_task[ids[0]]:
        effects[contrast] = {}
        for key in metrics:
            delta = [by_task[i][contrast][key] for i in ids]
            effects[contrast][key] = dict(
                mean=sum(delta) / n,
                positive=sum(x > 0 for x in delta),
                zero=sum(x == 0 for x in delta),
                negative=sum(x < 0 for x in delta),
            )
    return dict(
        n_tasks=n, n_trajectories=4*n,
        scope="Descriptive complete blocks, retaining ordinary verifier timeouts.",
        direction="On minus off. Higher cost means more resources consumed.",
        interaction_definition="M1R1 - M1R0 - M0R1 + M0R0",
        cost_per_proof_definition="All cell costs divided by verified proofs. Undefined at zero proofs.",
        cells=cells, effects=effects, task_effects=by_task,
    )
