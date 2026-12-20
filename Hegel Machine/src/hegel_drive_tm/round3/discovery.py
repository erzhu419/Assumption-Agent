"""Round 3 first-verified discovery, blinded addressability and downstream probes.

Policy code is imported only by the label pass, after the proposal seal check.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from time import process_time

import numpy as np

from .. import scenarios, solvers, verifier
from ..phase1 import chart_forward, search_compare
from ..scenarios import REGIMES
from ..verifier import Status
from . import scores

ROOT_SEED = 20261222
FACTORIAL = tuple(f"{init}_{loss}" for init in "FZH" for loss in "SLD")
SCHEDULE_ARMS = FACTORIAL + ("F_template", "H_legacy", "F_L_notime")
INDEPENDENT = ("U", "F")
ARMS = INDEPENDENT + SCHEDULE_ARMS
ADDRESS_ARMS = ("F_chart", "R0", "H")
SCALES = (.025, .05, .10, .20)
PRIMARY = .05
GROUPS = {"all": REGIMES, "B0_joint": REGIMES[:1], "B0_standalone": REGIMES[:1],
          "B1_0.4": REGIMES[1:2], "B1_0.8": REGIMES[2:], "B1_joint": REGIMES[1:]}
LOCK = dict(seed=ROOT_SEED, arms=ARMS, schedule_independent=INDEPENDENT,
            address_arms=ADDRESS_ARMS, groups=GROUPS, attempts=8, attempt_cpu_s=.05,
            generation_cpu_s=.5, coordinate_radii=(.10, .025),
            prng="numpy.random.default_rng PCG64", numpy=np.__version__,
            stream="SHA256(seed:purpose:keys...) UTF-8 first 8 bytes little endian",
            frozen_streams="U,F,terminal use Gate 0 seed:token:channel:draw",
            template=chart_forward.LOCK, probes=SCALES, primary=PRIMARY,
            root_actions=("A", "R_F"), probe_actions=("A",), miss_ttc=None)


def rng_for_round3(purpose, *keys):
    key = ":".join(map(str, (ROOT_SEED, purpose, *keys))).encode("utf-8")
    seed = int.from_bytes(sha256(key).digest()[:8], "little")
    return np.random.default_rng(seed)


def schedule(blocks):
    """Replicate zero balanced by cell. Every donor starts with each ID once."""
    cells = defaultdict(list)
    seen = set()
    for block in blocks:
        if block.token in seen:
            raise ValueError("duplicate donor token")
        seen.add(block.token)
        cells[block.stratum, block.follower].append(block)
    result = {}
    for cell in sorted(cells):
        donors = sorted(cells[cell], key=lambda b: (b.parent, b.token))
        rng_for_round3("donor_order", *cell).shuffle(donors)
        cycle = rng_for_round3("id_cycle", *cell).permutation(8).tolist()
        for i, block in enumerate(donors):
            token, first = block.token, cycle[i % 8]
            rest = [d for d in range(8) if d != first]
            rng_for_round3("replicate_order", token).shuffle(rest)
            orders = result[token] = []
            for rep, draw in enumerate([first, *rest]):
                tail = [d for d in range(8) if d != draw]
                rng_for_round3("remaining_ids", token, rep).shuffle(tail)
                orders.append([draw, *tail])
    return result


def _digest(payload):
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode("utf-8")).hexdigest()


def proposal_hash(row):
    """Identify proposed inputs, decisions and the selected physical witness.

    Timings and derived diagnostic floats (occasionally a SIMD ulp apart)
    belong to the separate full-record seal. Deadline failures change both.
    """
    content = {k: row.get(k) for k in ("token", "parent", "stratum", "follower", "arm",
               "replicate", "order", "first_id", "realized_id", "request_hash", "chart",
               "n", "invalid", "eta", "history_hash")}
    content["attempts"] = [{k: a.get(k) for k in ("draw", "query", "eta", "status", "reason")}
                           for a in row["attempts"]]
    return _digest(content)


def _log_scores(components):
    return dict(components, ttc=None if math.isinf(components["ttc"]) else components["ttc"])


def _descent(block, initial, arm, log, deadline):
    """The two signs always refer to the same pre-coordinate center."""
    calls = log["calls"]
    loss_name = arm[2]
    changes = log["accepted_changes"] = []

    def evaluate(x):
        if process_time() >= deadline:
            raise TimeoutError("coordinate search CPU cap")
        if arm == "F_L_notime":
            return {"L": scores.legacy_score_notime(block, x, calls)}
        return _log_scores(scores.score_components(block, x, calls))

    x = np.asarray(initial)
    lo, hi = np.asarray(block.box).T
    log["initial_eta"] = x.tolist()
    log["initial_scores"] = current = evaluate(x)
    for radius in LOCK["coordinate_radii"]:
        for index, step in enumerate(radius * (hi - lo)):
            center = x[index]
            for value in (center - step, center + step):
                if not lo[index] <= value <= hi[index]:
                    continue
                candidate = x.copy()
                candidate[index] = value
                trial = evaluate(candidate)
                if trial[loss_name] < current[loss_name]:
                    changes.append(dict(radius=radius, index=index, center=float(center),
                                        value=float(value), scores=trial))
                    x, current = candidate, trial
    log["scores"] = current
    return x.tolist()


def _initialize(block, arm, draw, log, deadline):
    calls = log["calls"]
    if arm.startswith("F_"):
        return chart_forward.template(block, draw)
    z = log["query"] = solvers.terminal(block, draw, calls)
    if (z["branch"] != block.token or z["family"] != "committed-v1"
            or z["chart"] in ("ambiguous", "grazing")):
        log.update(status=Status.UNSUPPORTED_MODE, reason="unsupported chart or branch")
        return None
    proof = solvers.impossibility(block, z, calls)
    if proof:
        log.update(status=Status.PROVED_EMPTY, reason="analytic outer bound", proof=proof)
        return None
    if arm.startswith("Z_"):
        start, log["fit"] = chart_forward.chart_forward(block, z, calls, deadline)
    else:
        seed, log["projection"] = solvers.backward(block, z, calls)
        log["seed"] = seed
        start, log["steps"] = solvers.refine(block, z, seed, calls, deadline)
    return start


def _propose(block, arm, draw, best, request, log, deadline):
    if arm in FACTORIAL or arm == "F_L_notime":
        initial = _initialize(block, arm, draw, log, deadline)
        if initial is None:
            return None
        eta = _descent(block, initial, arm, log, deadline)
    elif arm in INDEPENDENT:
        eta, log["restart"] = search_compare._uniform_or_local(block, arm, draw, best)
    elif arm == "F_template":
        eta = chart_forward.template(block, draw)
    else:
        # Legacy H and exact solvers verify against their original query.
        legacy = "H" if arm == "H_legacy" else arm
        return search_compare._proposal(block, legacy, draw, best, request, log, deadline)

    # Resolve the achieved contact at audit precision before freezing its features.
    result = verifier.verify(block, eta, refined=True, calls=log["calls"], deadline=deadline)
    if result.trace is not None:
        # _witness and _miss consume 10 ms samples from the 5 ms replay.
        result.trace = result.trace[:, ::2]
    return result, eta


def _attempt(block, arm, draw, best, request):
    start = process_time()
    deadline = start + LOCK["attempt_cpu_s"]
    calls = verifier.counts()
    log = dict(draw=draw, calls=calls, steps=[], miss=None)
    witness = None
    try:
        proposed = _propose(block, arm, draw, best, request, log, deadline)
        if proposed is not None:
            result, eta = proposed
            log.update(status=result.status, reason=result.reason, eta=eta, achieved=result.event)
            if "query" in log and result.event and result.event["pair"] == [0, 1]:
                log["residual"] = verifier.residual(result.event, log["query"])
            if result.status == Status.VERIFIED:
                witness = solvers._witness(block, eta, result, calls)
            elif arm == "F" and result.event is None and result.status == Status.EVENT_MISS:
                miss = solvers._miss(block, eta, result.trace, calls, deadline)
                if miss is not None and math.isfinite(miss):
                    log["miss"] = miss
    except TimeoutError as exc:
        log.update(status=Status.BUDGET_EXHAUSTED, reason=str(exc))
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        log.update(status=Status.NUMERIC_UNKNOWN, reason=str(exc))
    log["cpu_s"] = process_time() - start
    if log["cpu_s"] > LOCK["attempt_cpu_s"]:
        log.update(status=Status.BUDGET_EXHAUSTED, reason="attempt CPU cap", miss=None)
        witness = None
    return log, witness


def _charge(row, calls):
    for key in row["calls"]:
        row["calls"][key] += int(calls[key])


def _audit(block, row, witness):
    start = process_time()
    calls = verifier.counts()
    log = row["attempts"][-1]
    eta = log["eta"]
    z = log.get("query")
    target = z if row["arm"] in ADDRESS_ARMS or row["arm"] == "H_legacy" else witness["event"]
    checked = verifier.audit_witness(block, eta, witness, calls, target)
    row.update(witness=witness, realized_id=log["draw"],
               audit=dict(status=checked.status, reason=checked.reason, calls=calls,
                          achieved=checked.event))
    if checked.status != Status.VERIFIED:
        row["invalid"] = 1
    else:
        row.update(n=1, eta=eta, chart=checked.event["chart"], history_hash=_digest(witness))
        if row["arm"] not in ADDRESS_ARMS:
            plan = scenarios.reference(block, eta, calls)
            components = scores.plan_components(block, plan, calls)
            fine = scores.fine_grid_check(block, plan, calls, coarse=components)
            row.update(_log_scores(components), **fine)
        if z is not None:
            row["residual"] = verifier.residual(checked.event, z)
    row["audit_cpu_s"] = process_time() - start
    _charge(row, calls)


def _search(block, arm, order, replicate, request=None):
    start = process_time()
    row = dict(token=block.token, parent=block.parent, stratum=block.stratum,
               follower=block.follower, arm=arm, replicate=replicate,
               order=list(order), first_id=order[0] if order else None, realized_id=None,
               attempts=[], n=0, invalid=0, calls=verifier.counts(), audit_cpu_s=0.,
               eta=None, history_hash=None, chart=None, initial_chart=None, residual=None,
               in_D_band=False, in_D_band_fine=False, in_S_band=False, in_S_band_fine=False)
    if arm in ADDRESS_ARMS:
        row["request_hash"] = _digest(request) if request is not None else None
        if request is None:
            row["rejection"] = "missing blinded request"
    best, best_miss, witness = None, math.inf, None
    for draw in order:
        if process_time() - start >= LOCK["generation_cpu_s"] - LOCK["attempt_cpu_s"]:
            row["rejection"] = "insufficient generation budget for full attempt"
            break
        log, witness = _attempt(block, arm, draw, best, request)
        row["attempts"].append(log)
        _charge(row, log["calls"])
        if witness is not None:
            break
        miss = log["miss"]
        if (log["status"] == Status.EVENT_MISS and log.get("achieved") is None
                and miss is not None and math.isfinite(miss) and miss < best_miss):
            best, best_miss = np.asarray(log["eta"]), miss
    row["generation_cpu_s"] = process_time() - start
    if row["attempts"]:
        row["initial_chart"] = log.get("query", {}).get("chart")
        row["residual"] = log.get("residual")
        if row["generation_cpu_s"] > LOCK["generation_cpu_s"]:
            log.update(status=Status.BUDGET_EXHAUSTED, reason="block CPU cap")
            witness = None
        if witness is None:
            row.setdefault("rejection", log["reason"])
        else:
            # Exactly one attempt enters independent audit, even on audit failure.
            _audit(block, row, witness)
    row["cpu_s"] = row["generation_cpu_s"] + row["audit_cpu_s"]
    row["proposal_hash"] = proposal_hash(row)
    row["seal_sha256"] = _digest(row)
    return row


def generate_block(block, orders, *, arms=ARMS):
    """No policy input. One U/F row per donor, one row per indexed arm and order."""
    orders = list(orders)
    if (not orders or any(sorted(o) != list(range(8)) for o in orders)
            or len({o[0] for o in orders}) != len(orders)
            or len(arms) != len(set(arms)) or not set(arms) <= set(ARMS)):
        raise ValueError("invalid crossover schedule or arm list")
    rows = [_search(block, arm, range(8), None) for arm in arms if arm in INDEPENDENT]
    rows.extend(_search(block, arm, order, rep)
                for rep, order in enumerate(orders) for arm in arms if arm in SCHEDULE_ARMS)
    return rows


def broadcast(rows, replicate):
    """References only. U/F are reusable within a panel, never extra measurements."""
    return [r for r in rows if r["replicate"] in (None, replicate)]


def address_block(block, z):
    """One original-query attempt per solver, with missing slots retained."""
    return [_search(block, arm, (0,) if z is not None else (), None, z)
            for arm in ADDRESS_ARMS]


# Each definition is (ego-only, lane authorization required).
DEFINITIONS = {"ego": (True, True), "allpair": (False, True),
               "drivable": (True, False), "drivable_allpair": (False, False)}


def _ineligibility(world, group):
    """Condition on the joint prefix except in the standalone B0 analysis."""
    if not world:
        return ["no_verified_root"]
    if "unavailable" in world:
        return [world["unavailable"]]
    prefix_modes = GROUPS[group] if group == "B0_standalone" else REGIMES
    prefix = [o for m in prefix_modes for o in world["modes"][m].values()]
    issues = []
    if len({o["prefix_hash"] for o in prefix}) != 1:
        issues.append("prefix_mismatch")
    if not all(o["prefix_feasible"] for o in prefix):
        issues.append("prefix_infeasible")
    outcomes = [o for m in GROUPS[group] for o in world["modes"][m].values()]
    for field in ("censored", "collision_tie_censored", "lane_auth_unknown"):
        if any(o[field] for o in outcomes):
            issues.append(field)
    return issues


def _qualified(issues, ego, lane):
    return all((x == "collision_tie_censored" and not ego)
               or (x == "lane_auth_unknown" and not lane) for x in issues)


def _metrics(root, probes, baseline, group):
    """Encode exactly which scales succeeded, including disconnected subsets."""
    modes = GROUPS[group]
    issues = _ineligibility(root, group)
    result = dict(eligible=not issues, ineligible_reasons=issues, scale_mask={})
    for name, (ego, lane) in DEFINITIONS.items():
        collision = "ego_collision" if ego else "all_pair_collision"
        safe = "collision_safe" if lane else "drivable_collision_safe"
        task = "task_success" if lane else "drivable_task_success"
        hit = (_qualified(issues, ego, lane)
               and any(root["modes"][m][baseline][collision] for m in modes))
        rescued = hit and all(root["modes"][m]["R_F"][safe] for m in modes)
        rescued_task = rescued and all(root["modes"][m]["R_F"][task] for m in modes)
        result["W_" + name] = int(rescued)
        result["W_task_" + name] = int(rescued_task)
        mask = task_mask = 0
        if rescued:
            for p in probes:
                if not _qualified(p["ineligibility"][group], ego, lane):
                    continue
                if all(p["modes"][m][baseline][safe] for m in modes):
                    bit = 1 << SCALES.index(p["scale"])
                    mask |= bit
                    if rescued_task and all(p["modes"][m][baseline][task] for m in modes):
                        task_mask |= bit
        primary = 1 << SCALES.index(PRIMARY)
        result["B5_" + name] = int(bool(mask & primary))
        result["B_task_" + name] = int(bool(task_mask & primary))
        result["scale_mask"]["B_" + name] = mask
        result["scale_mask"]["B_task_" + name] = task_mask
    return result


def _replay(block, eta, actions, external_policy_fn):
    from .policies_v31 import evaluate

    start = process_time()
    world = evaluate(block, eta, actions=actions, external_policy_fn=external_policy_fn)
    # Retain all response, event and censoring fields. Switch predicates belong
    # only to the separate history experiment.
    return dict(modes=world["modes"], supported=world["supported"], feasible=world["feasible"],
                calls=world["calls"], cpu_s=process_time() - start)


def _probe(block, eta, scale, sign, baseline, external_policy_fn):
    lo, hi = block.box[0]
    delta = sign * scale * (hi - lo)
    x = eta[0] + delta
    if lo <= x <= hi:
        probe = _replay(block, [x, *eta[1:]], (baseline,), external_policy_fn)
    else:
        probe = dict(unavailable="outside_box", calls=verifier.counts(), cpu_s=0.)
    probe.update(scale=scale, offset=x, delta=delta,
                 ineligibility={g: _ineligibility(probe, g) for g in GROUPS})
    return probe


def score_proposal(block, proposal, external_policy_fn=None):
    """Replay a sealed, audited proposal. PDM replaces A alone on its panel."""
    if (proposal["token"] != block.token or proposal["arm"] not in ARMS
            or proposal["parent"] != block.parent or proposal["stratum"] != block.stratum
            or proposal["follower"] != block.follower
            or proposal.get("seal_sha256") != _digest(
                {k: v for k, v in proposal.items() if k != "seal_sha256"})
            or proposal.get("proposal_hash") != proposal_hash(proposal)):
        raise ValueError("unsealed or mismatched proposal")
    if proposal["invalid"]:
        raise ValueError("invalid discovery witness")
    baseline = "A" if external_policy_fn is None else "PDM"
    if baseline == "PDM" and proposal["replicate"] not in (None, 0):
        raise ValueError("PDM requires the balanced panel")
    scales = SCALES if baseline == "A" else (PRIMARY,)
    row = dict(proposal, calls=proposal["calls"].copy(), baseline=baseline,
               evaluated_scales=scales)
    root, probes = None, []
    if row["n"]:
        eta = row["eta"]
        root = _replay(block, eta, (baseline, "R_F"), external_policy_fn)
        for scale in (PRIMARY,) + tuple(s for s in scales if s != PRIMARY):
            for sign in (-1, 1):
                probes.append(_probe(block, eta, scale, sign, baseline, external_policy_fn))
    primary = root["cpu_s"] if root else 0.
    primary += sum(p["cpu_s"] for p in probes if p["scale"] == PRIMARY)
    secondary = sum(p["cpu_s"] for p in probes if p["scale"] != PRIMARY)
    total = row["generation_cpu_s"] + row["audit_cpu_s"] + primary
    worlds = ([root] if root else []) + probes
    for w in worlds:
        _charge(row, w["calls"])
    outcomes = [o for w in worlds for mode in w.get("modes", {}).values() for o in mode.values()]
    by_mode = {g: _metrics(root, probes, baseline, g) for g in GROUPS}
    row.update(by_mode["all"], by_mode=by_mode, root=root, probes=probes,
               primary_downstream_cpu_s=primary, secondary_probes_cpu_s=secondary,
               primary_total_cpu_s=total, cpu_s=total + secondary,
               planner_evaluations=len(outcomes),
               planner_calls=sum(o["planner_calls"] for o in outcomes),
               planner_failures=sum(o["planner_failures"] for o in outcomes),
               planner_cpu_s=sum(o["planner_cpu_s"] for o in outcomes),
               execution_mismatch=any(o["status"] == Status.REPLAY_MISMATCH for o in outcomes))
    # Historical drivable-area endpoint, including external first collisions.
    row.update(W_collision=row["W_drivable_allpair"], B_collision=row["B5_drivable_allpair"],
               W_task=row["W_task_drivable_allpair"], B_task=row["B_task_drivable_allpair"])
    return row


def _event_counts(row):
    pairs = Counter()
    for key, world in [("root", row.get("root"))] + [
            (f"probe {p['scale']}", p) for p in row.get("probes", ())]:
        if world is None:
            continue
        for regime, actions in world.get("modes", {}).items():
            for action, out in actions.items():
                if out["pair"] is not None:
                    label = "tie" if out["collision_tie_censored"] else "first"
                    pairs[f"{key}/{regime}/{action}/{label}/{out['pair']}"] += 1
    return dict(pairs)


def summary_row(row):
    """Discard serialized traces only after the per-opportunity ledger is written."""
    if "attempts" not in row:
        return row
    omitted = {"attempts", "witness", "audit", "root", "probes", "order",
               "eta", "active_terms", "residual"}
    keep = {k: v for k, v in row.items() if k not in omitted}
    keep.update(attempt_statuses=[str(a["status"].value if isinstance(a["status"], Status)
                                      else a["status"]) for a in row["attempts"]],
                event_pairs=_event_counts(row))
    return keep


def _costs(rows):
    costs = {key: sum(r.get(key, 0) for r in rows) for key in
             ("generation_cpu_s", "audit_cpu_s", "primary_downstream_cpu_s",
              "secondary_probes_cpu_s", "primary_total_cpu_s", "cpu_s", "planner_cpu_s",
              "planner_evaluations", "planner_calls", "planner_failures", "invalid")}
    calls = {k: sum(r["calls"][k] for r in rows) for k in verifier.counts()}
    statuses = Counter(s for r in rows for s in r["attempt_statuses"])
    return dict(costs, calls=calls, simulator_calls=sum(calls.values()),
                attempts=sum(statuses.values()), attempt_statuses=dict(statuses),
                deadline_failures=statuses[Status.BUDGET_EXHAUSTED.value])


def address_report(rows):
    """Use all allocated attempts in both cost numerators, even failed solves."""
    paired = defaultdict(dict)
    for row in rows:
        arm = row["arm"]
        if arm not in ADDRESS_ARMS or arm in paired[row["token"]]:
            raise ValueError("invalid or duplicate addressability arm")
        paired[row["token"]][arm] = summary_row(row)
    for sample in paired.values():
        if set(sample) != set(ADDRESS_ARMS) or len({r["request_hash"] for r in sample.values()}) != 1:
            raise ValueError("unpaired exact requests")
    result = {}
    for arm in ADDRESS_ARMS:
        sample = [p[arm] for p in paired.values()]
        costs = _costs(sample)
        n = sum(r["n"] for r in sample)
        result[arm] = dict(costs, requests=len(sample), n=n,
                           missing=sum(r["request_hash"] is None for r in sample),
                           coverage=n / len(sample) if sample else None,
                           cpu_s_per_recovered=costs["cpu_s"] / n if n else None,
                           calls_per_recovered=costs["simulator_calls"] / n if n else None)
    return result


def _counts(rows):
    return dict(runs=len(rows), donors=len({r["token"] for r in rows}),
                **{k: sum(r[k] for r in rows) for k in
                   ("n", "eligible", "W_ego", "B5_ego", "B_task_ego", "W_allpair", "B5_allpair")})


def _mode_report(rows, group):
    records = [r["by_mode"][group] for r in rows]
    names = [k for k in records[0] if k.startswith(("W_", "B"))]
    counts = {k: sum(r[k] for r in records) for k in names}
    measured = rows[0]["evaluated_scales"]
    masks = {k: Counter(r["scale_mask"][k] for r in records)
             for k in records[0]["scale_mask"]}
    by_scale = {str(s): {k: sum(n for mask, n in counter.items()
                                if mask & (1 << SCALES.index(s)))
                         for k, counter in masks.items()} for s in measured}
    return dict(counts, eligible=sum(r["eligible"] for r in records),
                ineligible=dict(Counter(reason for r in records for reason in r["ineligible_reasons"])),
                by_scale=by_scale,
                exact_multiscale_patterns={k: {str(mask): n for mask, n in counter.items()}
                                           for k, counter in masks.items()})


def _arm_report(rows):
    interactions, realized = defaultdict(list), defaultdict(list)
    pairs = Counter()
    targets = defaultdict(dict)
    for row in rows:
        prefix = f"stratum={row['stratum']},follower={int(row['follower'])}"
        interactions[f"{prefix},first={row['first_id']}"].append(row)
        realized[f"{prefix},realized={row['realized_id']}"].append(row)
        pairs.update(row["event_pairs"])
        rep = "fixed" if row["replicate"] is None else str(row["replicate"])
        targets[row["token"]][rep] = row["scale_mask"]
    return dict(_counts(rows), **_costs(rows), event_pairs=dict(pairs),
                support_failures=sum(not r["eligible"] for r in rows),
                charts=dict(Counter(r["chart"] for r in rows if r["n"])),
                band_changes=sum(r.get("band_changed", False) for r in rows),
                by_first_id_and_follower={k: _counts(v) for k, v in interactions.items()},
                by_realized_id_and_follower={k: _counts(v) for k, v in realized.items()},
                by_mode={g: _mode_report(rows, g) for g in GROUPS},
                per_token_scale_masks=dict(targets))


def discovery_report(rows):
    """Exact mask bit i means at least one clearing sign at SCALES[i]."""
    grouped, seen = defaultdict(list), set()
    for raw in rows:
        row = summary_row(raw)
        arm, rep = row["arm"], row["replicate"]
        key = (arm, row["token"], rep)
        if key in seen or (arm in INDEPENDENT) != (rep is None):
            raise ValueError("duplicate or misindexed discovery opportunity")
        seen.add(key)
        grouped[arm].append(row)
    return dict(scale_bit_order=SCALES, arms={k: _arm_report(v) for k, v in grouped.items()},
                # A and R_F are both longitudinal. The separate lateral bank
                # enters only the fixed-contact experiment.
                no_lateral={k: _counts(v) for k, v in grouped.items()})
