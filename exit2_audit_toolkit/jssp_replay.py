"""Recorded, permanently exposed JSSP panel only.

Reconstruct instance identities and deadlines, check every returned schedule and
rescore the immutable observations. A miss has full-cap cost and proves nothing
about feasibility. No policy is invoked. The two passes share the same roots.
"""

from collections import Counter
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import count, product
import json
from math import isfinite
from pathlib import Path

from .schema import (
    CertificateVerdict as V, ClaimSpec, EvidenceLayer as L, canonical_json_bytes,
    certificate, frac_record, require, sha256_bytes,
)

PINS = {
    "attempts.jsonl": "792aaa4bfdb67f79fdf5632696f966b0d279c6fce53bd20e70b1ce5694f42df6",
    "pilot_exposure_ledger.json": "9c0d8a659723579c8babad7167abdb276f5c953a05f296068ac5c8863cc6eca0",
    "summary.json": "9642876ef3405d84bb32817b69d928326cb869c9310d630a245a7414369bee0f",
}
PANEL_DIGEST = "94b194cf19872ab252453d614455a9691e54a09543079f634d944fe13c61ede4"
SCHEMA = "hegel_dual.vnext_jssp_pilot.v1"
NAMESPACE = "exposed_ceiling_pilot"
SEED = "hegel-dual-vnext-jssp-ceiling-pilot-v1-2026-12-24"
POLICIES = ("cpsat_default", "cpsat_mwkr_hint", "shifting_bottleneck",
            "critical_block_tabu", "shared_incumbent_portfolio")
PC, BC = "per_client_oracle", "block_constant_oracle"
CAPS = (2.0, 2.5)
NS = 10**9
ROOTS = range(96)
BLOCKS = tuple(range(i, i + 8) for i in range(0, 96, 8))


def _load():
    base = Path(__file__).parent / "data" / "jssp_pilot_v1"

    def read(name):
        data = (base / name).read_bytes()
        require(sha256_bytes(data) == PINS[name], f"JSSP digest mismatch for {name}")
        return data

    return ([json.loads(line) for line in read("attempts.jsonl").splitlines()],
            json.loads(read("pilot_exposure_ledger.json")), json.loads(read("summary.json")))


def _key(block, slot, purpose):
    parts = (NAMESPACE, SCHEMA, block, str(slot), purpose, SEED)
    return sha256("|".join(f"{len(v.encode())}:{v}" for v in parts).encode()).digest()


def _draws(key):
    counter = count()

    def draw(n):
        cutoff = (1 << 256) // n * n
        while True:
            digest = sha256(key + next(counter).to_bytes(8, "big")).digest()
            sample = int.from_bytes(digest, "big")
            if sample < cutoff:
                return sample % n
    return draw


def _shuffle(machines, draw):
    order = list(machines)
    for i in range(len(order) - 1, 0, -1):
        j = draw(i + 1)
        order[i], order[j] = order[j], order[i]
    return order


def _deadlines(jobs):
    # Reproduce the generator's reference end time solely for ledger validation.
    loads = [0] * 15
    for job in jobs:
        for machine, duration in job:
            loads[machine] += duration
    lower = max(max(loads), max(sum(d for _, d in job) for job in jobs))
    ready_job, ready_machine = [0] * 20, [0] * 15
    pending = {j: 0 for j in range(20)}

    def finish(j):
        machine, duration = jobs[j][pending[j]]
        return max(ready_job[j], ready_machine[machine]) + duration

    while pending:
        end, job = min((finish(j), j) for j in pending)
        op = pending[job]
        machine = jobs[job][op][0]
        ready_job[job] = ready_machine[machine] = end
        if op == 14:
            del pending[job]
        else:
            pending[job] += 1
    reference = max(ready_machine)
    require(reference == max(ready_job) and reference >= lower, "invalid reference time")
    return lower, reference, (lower + reference) // 2


def _reconstruct(ledger, summary):
    require((summary["schema_version"], summary["namespace"], summary["master_seed"])
            == (SCHEMA, NAMESPACE, SEED), "pilot generator identity")
    require((summary["num_jobs"], summary["num_machines"], summary["instances_per_block"])
            == (20, 15, 8), "pilot dimensions")
    require(summary["policies"] == list(POLICIES) and summary["memory_limit_bytes"] == 2**31,
            "pilot policy order or memory cap")
    require(len(ledger) == 96, "ledger length")
    routes = ("UNIFORM_PERM", "STAGE_FORWARD", "STAGE_BIDIR")
    durations = ("UNIFORM_1_99", "BOTTLENECK_2X")
    panel = []
    for b, (law, dur, rep) in enumerate(product(routes, durations, range(2))):
        block = f"{law}/{dur}/{rep}"
        hot = []
        if dur == durations[1]:
            hot = sorted(_shuffle(range(15), _draws(_key(block, "block", "bottlenecks")))[:3])
        for slot in range(8):
            iid = "jssp-" + _key(block, slot, "instance_id").hex()[:16]
            route = _draws(_key(block, slot, "routing"))
            duration = _draws(_key(block, slot, "duration"))
            jobs = []
            for _ in range(20):
                if law == routes[0]:
                    order = _shuffle(range(15), route)
                else:
                    stages = [_shuffle(range(i, i + 5), route) for i in (0, 5, 10)]
                    if law == routes[2] and route(2):
                        stages.reverse()
                    order = [m for stage in stages for m in stage]
                jobs.append([(m, (duration(99) + 1) * (2 if m in hot else 1)) for m in order])
            lower, reference, deadline = _deadlines(jobs)
            semantics = [20, 15, deadline, jobs]
            record = dict(namespace=NAMESPACE, schema_version=SCHEMA, block_index=b,
                          block_id=block, routing_law=law, duration_law=dur, replicate=rep,
                          slot=slot, bottleneck_machines=hot, L=lower, R=reference, H=deadline,
                          semantic_digest=sha256_bytes(canonical_json_bytes(semantics)),
                          instance_id=iid, full_digest=sha256_bytes(canonical_json_bytes([iid] + semantics)),
                          eligible_for_future_evidence=False)
            require(record == ledger[len(panel)], "exposure ledger mismatch")
            panel.append(jobs)
    require(sha256_bytes(canonical_json_bytes(ledger)) == summary["panel_digest"] == PANEL_DIGEST,
            "panel digest")
    for field in ("instance_id", "semantic_digest", "full_digest"):
        require(len({row[field] for row in ledger}) == 96, "duplicate root")
    return panel


def _schedule(row, jobs, deadline):
    schedule = row.get("schedule")
    require(type(schedule) is dict and set(schedule) == {"starts", "machine_orders"},
            "missing or malformed schedule")
    starts, orders = schedule["starts"], schedule["machine_orders"]
    require(type(starts) is list and len(starts) == 20 and type(orders) is list
            and len(orders) == 15, "schedule dimensions")
    # Rebuild the machine sequences from time intervals before trusting any order.
    intervals = [[] for _ in range(15)]
    for j, job in enumerate(jobs):
        require(type(starts[j]) is list and len(starts[j]) == 15, "invalid job row")
        ready = 0
        for k, (machine, duration) in enumerate(job):
            start = starts[j][k]
            require(type(start) is int and start >= ready, "release or job precedence")
            ready = start + duration
            require(ready <= deadline, "horizon exceeded")
            intervals[machine].append((start, ready, j, k))
    for work, order in zip(intervals, orders):
        work.sort()
        require(len(work) == 20 and all(a[1] <= b[0] for a, b in zip(work, work[1:])),
                "machine overlap")
        require(order == [[j, k] for _, _, j, k in work]
                and all(type(x) is int for pair in order for x in pair), "machine order")
    require(type(row["makespan"]) is int and row["makespan"] == max(w[-1][1] for w in intervals),
            "makespan mismatch")
    return sha256_bytes(canonical_json_bytes(schedule))


def _ns(seconds):
    require(type(seconds) in (float, int) and isfinite(seconds) and seconds >= 0, "invalid time")
    return round(Fraction(str(seconds)) * NS)


def _resources(row, sec):
    clocks = [row[k] for k in ("child_cpu_s", "child_rusage_cpu_s", "live_tree_cpu_peak_s")]
    for clock in clocks:
        _ns(clock)
    require(row["cpu_s"] == clocks[0] and 0 <= row["process_clock_cpu_s"] <= clocks[0],
            "child CPU mismatch")
    require(row["effective_cpu_s"] == max(clocks), "effective CPU mismatch")
    require(max(clocks) <= sec and 0 <= row["wall_s"] <= 3 * sec, "resource cap exceeded")
    rss = [row[k] for k in ("child_vm_hwm_bytes", "peak_live_rss_bytes", "rusage_maxrss_bytes")]
    require(all(type(v) is int and v >= 0 for v in rss)
            and type(row["peak_tree_rss_bytes"]) is int
            and 0 < row["peak_tree_rss_bytes"] == max(rss) <= 2**31, "RSS envelope")
    require(row["exit_code"] == 0 and row["solver_error"] is row["accounting_error"] is None
            and all(row[k] is False for k in ("verification_error", "resource_error",
                                            "limit_exceeded", "unexpected_descendant")),
            "recorded process error")
    if row["policy_name"] == POLICIES[-1]:
        require(0 <= row["phase1_handoff_cpu_s"] <= sec / 4, "portfolio handoff exceeds allowance")
    return _ns(row["effective_cpu_s"])


def _attempts(rows, ledger, panel):
    require(len(rows) == 960, "attempt count")
    matrices = {c: {} for c in CAPS}
    checks = {c: [] for c in CAPS}
    witnesses = set()
    for pos, row in enumerate(rows):
        pass_id, offset = divmod(pos, 480)
        i, ordinal = divmod(offset, 5)
        sec = CAPS[pass_id]
        require(all(type(row[k]) is int for k in ("root_index", "block_index", "slot"))
                and row["cpu_cap_s"] == sec and row["root_index"] == i
                and all(row[k] == ledger[i][k] for k in ("instance_id", "block_index", "block_id", "slot")),
                "attempt identity")
        action = row["policy_name"]
        require((i, action) not in matrices[sec], "duplicate cell")
        require(action == POLICIES[(i + ordinal) % 5], "rotation order")
        raw = _resources(row, sec)
        solved = row["solved"]
        if solved is True:
            require(row["verified_ok"] is True and row["outcome"] == "SOLVED"
                    and row["check_reason"] == "OK", "inconsistent solve")
            check = _ns(row["check_cpu_s"])
            require(check <= raw, "unaccounted check cost")
            witnesses.add((i, _schedule(row, panel[i], ledger[i]["H"])))
            checks[sec].append(check)
        else:
            require(solved is False and row["verified_ok"] is False
                    and row["outcome"] == "NO_SOLUTION_IN_CAP"
                    and row.get("schedule") is row["check_reason"] is row["check_cpu_s"] is None,
                    "inconsistent miss")
        matrices[sec][i, action] = (int(solved), raw, raw if solved else _ns(sec))
    require(len({r["child_pid"] for r in rows}) == 960, "reused child PID")
    require([len(checks[c]) for c in CAPS] == [292, 294] and len(witnesses) == 227,
            "verified return totals")
    return matrices, checks, len(witnesses)


def _p95(samples):
    return sorted(samples)[(95 * len(samples) + 99) // 100 - 1]


def _timing(samples):
    total = sum(samples)
    return dict(total_ns=total, total_s=total / NS, mean_s=total / (NS * len(samples)),
                p95_s=_p95(samples) / NS, max_s=max(samples) / NS)


def _show(key, value):
    # Match the frozen summary's exact-fraction convention, including integers.
    return {key: float(value), key + "_exact": str(value)}


def _leaders(menu, score):
    """Retain every tie, in the frozen policy order. The first is selected."""
    values = {a: score(a) for a in menu}
    high = max(values.values())
    return [a for a in POLICIES if a in values and values[a] == high]


def _budget(sec, matrix, ledger, checks):
    cap = _ns(sec)

    def score(i, action):
        solved, _, billed = matrix[i, action]
        return 2 * cap * solved - billed

    def stats(plan, prefix=0):
        solves, raw, billed = zip(*(matrix[key] for key in plan))
        utility = Fraction(sum(solves)) - Fraction(prefix + sum(billed), 2 * cap)
        return dict(solved=sum(solves), **_show("mean_U", utility / len(plan)),
                    raw_cpu=_timing(raw), capped_cpu=_timing(billed))

    fixed = {}
    for action in POLICIES:
        parts = [dict(block_index=b, **stats([(i, action) for i in clients]))
                 for b, clients in enumerate(BLOCKS)]
        fixed[action] = dict(blocks=parts, **stats([(i, action) for i in ROOTS]))

    def champions(menu):
        return (_leaders(menu, lambda a: fixed[a]["solved"]),
                _leaders(menu, lambda a: sum(score(i, a) for i in ROOTS)))

    def oracle(menu, direct, kind):
        solve_leaders, utility_leaders = champions(direct)
        baseline = fixed[utility_leaders[0]]
        best_count = fixed[solve_leaders[0]]["solved"]
        per_client = [_leaders(menu, lambda a: score(i, a)) for i in ROOTS]
        per_block = [_leaders(menu, lambda a: sum(score(i, a) for i in clients)) for clients in BLOCKS]
        plan, blocks, thresholds = [], [], []
        for b, clients in enumerate(BLOCKS):
            selected = [(i, per_client[i][0] if kind == PC else per_block[b][0]) for i in clients]
            plan.extend(selected)
            part = stats(selected, cap)
            ref = baseline["blocks"][b]
            h = part["solved"] - ref["solved"]
            extra_work = part["capped_cpu"]["total_ns"] - ref["capped_cpu"]["total_ns"]
            threshold = 2 * cap * h - extra_work
            thresholds.append(threshold)
            blocks.append(dict(
                block_index=b, **part, h=h, delta_work_ns=extra_work,
                **_show("P_max_s", Fraction(threshold, NS)),
                **_show("gain_U", Fraction(threshold - cap, 2 * cap * len(clients))),
                best_block_policies=per_block[b],
                selected=({ledger[i]["instance_id"]: a for i, a in selected}
                          if kind == PC else per_block[b][0]),
            ))
        overall = stats(plan, len(blocks) * cap)
        gain = Fraction(overall["mean_U_exact"]) - Fraction(baseline["mean_U_exact"])
        require(gain == Fraction(sum(thresholds) - len(blocks) * cap, 2 * cap * len(plan)),
                "prefix accounting mismatch")
        positive = sum(t > cap for t in thresholds)
        unique_blocks = sorted({w[0] for w in per_block if len(w) == 1})
        unique_clients = sorted({w[0] for w in per_client if len(w) == 1})
        delta = overall["solved"] - best_count
        gates = dict(solved_gain_ge_5=delta >= 5, positive_paid_gain=gain > 0,
                     positive_blocks_ge_6=positive >= 6, unique_block_winners_ge_2=len(unique_blocks) >= 2,
                     no_verification_or_resource_errors=True, complete_check_p95_le_5pct=20 * _p95(checks) <= cap)
        overall.update(**_show("gain_U", gain), prefix_per_block_s=sec, solved_gain=delta,
                       positive_blocks=positive, blocks=blocks, gates=gates, passed=all(gates.values()),
                       unique_winning_strategies=unique_clients if kind == PC else unique_blocks,
                       unique_block_winners=unique_blocks)
        # A utility-maximizing block policy need not maximize its solve count.
        # Independently evaluate the solve bound before issuing an exclusion.
        if kind == PC:
            max_solves = sum(max(matrix[i, a][0] for a in menu) for i in ROOTS)
        else:
            max_solves = sum(max(fixed[a]["blocks"][b]["solved"] for a in menu)
                             for b in range(len(BLOCKS)))
        require(max_solves == overall["solved"], "unexpected solve/utility divergence in pilot")
        diagnostic = dict(oracle_solves=max_solves, fixed_solves=best_count, solved_gain=delta,
                          gain_U=frac_record(gain), positive_blocks=positive,
                          positive_block_indices=[b for b, t in enumerate(thresholds) if t > cap],
                          best_fixed_solve_champion=solve_leaders[0],
                          best_fixed_utility_champion=utility_leaders[0],
                          asymmetric=menu != direct)
        return overall, diagnostic, thresholds

    four = POLICIES[:4]
    _, matched_four, _ = oracle(four, four, PC)
    _, asymmetric, _ = oracle(POLICIES, four, PC)
    pc, matched_five, pc_prices = oracle(POLICIES, POLICIES, PC)
    bc, _, bc_prices = oracle(POLICIES, POLICIES, BC)
    solved, utility = champions(POLICIES)
    failed = [f"{kind}/{gate}" for kind, plan in ((PC, pc), (BC, bc))
              for gate, ok in plan["gates"].items() if not ok]
    budget = dict(
        cpu_cap_s=sec, attempt_count=len(matrix), policies=fixed,
        outcome_counts={"SOLVED": len(checks), "NO_SOLUTION_IN_CAP": len(matrix) - len(checks)},
        check_count=len(checks), valid_return_count=len(checks), submitted_candidate_count=len(checks),
        rejected_candidate_count=0, rejected_candidates=[], error_count=0,
        check_p95_cpu_s=_p95(checks) / NS, check_limit_cpu_s=sec / 20,
        best_fixed_solved=fixed[solved[0]]["solved"], best_fixed_solved_policies=solved,
        best_fixed_utility_policies=utility, utility_baseline=utility[0],
        per_client_oracle=pc, block_constant_oracle=bc, failed_gates=failed, passed=not failed,
        gates={key: ok and bc["gates"][key] for key, ok in pc["gates"].items()},
    )
    table = {"4/4": matched_four, "5/4": asymmetric, "5/5": matched_five}
    require(Fraction(asymmetric["gain_U"]["exact"]) > 0 and asymmetric["positive_blocks"] < 6
            and all(Fraction(d["gain_U"]["exact"]) < 0 for d in (matched_four, matched_five)),
            "menu reversal")
    mean = Fraction(sum(pc_prices), NS * len(pc_prices))
    sixth = Fraction(sorted(pc_prices, reverse=True)[5], NS)
    prices = dict(mean_s=frac_record(mean), sixth_largest_s=frac_record(sixth),
                  strict_ceiling_s=frac_record(min(mean, sixth)),
                  block_constant_max_s=frac_record(Fraction(max(bc_prices), NS)))
    return budget, table, prices


def _match_budget(sec, recorded, computed):
    for kind in (PC, BC):
        require(recorded[kind]["prefix_per_block_s"] == sec, "prefix price mismatch")
    require(canonical_json_bytes(recorded) == canonical_json_bytes(computed),
            "official budget summary mismatch")


def _flips(matrix):
    """One bit changes union and champion by at most one, in the same direction."""
    covered = {i for (i, a), cell in matrix.items() if cell[0]}
    counts = Counter(a for (i, a), cell in matrix.items() if cell[0])
    champion = _leaders(POLICIES, counts.get)[0]
    deficit = 5 - (len(covered) - counts[champion])
    hint = POLICIES[1]
    roots = sorted(set(ROOTS) - covered)[:deficit]
    after = counts.copy()
    after[hint] += len(roots)
    require(len(roots) == deficit > 0 and after[hint] < counts[champion]
            and len(covered.union(roots)) - max(after.values()) == 5, "cell-flip witness")
    return dict(distance=deficit, champion=champion, champion_solves=counts[champion],
                target_extra_solves=5, hint_count_before=counts[hint], hint_count_after=after[hint],
                witness=[dict(root_index=i, action=hint, before=0, after=1) for i in roots],
                lower_bound="One bit moves union and champion by at most one in the same direction.",
                scope="Binary sensitivity only. No new schedule or error probability is inferred.")


def _exclusion(sec, kind, budget):
    record = budget[kind]
    reasons = [gate for gate, passed in record["gates"].items() if not passed]
    require(reasons == ["solved_gain_ge_5", "positive_paid_gain", "positive_blocks_ge_6"],
            "unexpected failed conditions")
    claim = ClaimSpec(
        claim_id=f"jssp_v1_{kind}_{sec}", direct_menu=POLICIES, oracle_menu=POLICIES,
        legal_transcript_rights=("Perfect hindsight over recorded cells",),
        work_units="Integer CPU nanoseconds, rounded to nearest with even ties",
        scope=f"Exposed 96-root panel, {kind}, {sec} second cap",
        thresholds=dict(min_extra_solves=5, min_positive_blocks=6, strict_paid_gain_above=0,
                        prefix_ns_per_block=_ns(sec), unique_block_winners_at_least=2,
                        max_errors=0, max_check_p95_ns=_ns(sec) // 20),
        proof_obligations=("Reconstruct panel and verify schedules", "Reconcile resource invoices",
                           "Check solve and utility optima separately over both routing classes"),
        assumptions=("Each selected success earns two caps and pays its effective work.",
                     "Each miss pays one cap. Each block pays one hypothetical prefix cap.",
                     "One recorded outcome per cell, with ties resolved in menu order."),
    )
    evidence = dict(
        best_fixed_solve_champion=budget["best_fixed_solved_policies"][0],
        best_fixed_utility_champion=budget["utility_baseline"],
        fixed_solves=budget["best_fixed_solved"], max_solves=record["solved"],
        extra_solves=record["solved_gain"], paid_gain=frac_record(Fraction(record["gain_U_exact"])),
        positive_blocks=record["positive_blocks"], gates=record["gates"],
    )
    return claim, certificate(
        claim.claim_id, "III", V.IMPOSSIBLE, L.LOGICAL_REPLAY, claim.assumptions,
        evidence, reasons, {"population_or_new_compositions": V.INSUFFICIENT_EVIDENCE},
    )


def run_jssp_replay():
    """Reconcile all official records and compute the retrospective menu erratum."""
    rows, ledger, summary = _load()
    panel = _reconstruct(ledger, summary)
    matrices, checks, distinct = _attempts(rows, ledger, panel)
    require(len(rows) == summary["attempt_count"], "summary count")
    require(set(summary["budgets"]) == set(map(str, CAPS)), "budget names")
    budgets, prices, flips, coverage, measured = {}, {}, {}, {}, {}
    table = {label: {} for label in ("4/4", "5/4", "5/5")}
    claims, certificates, failed = [], [], []
    for sec, matrix in matrices.items():
        key = str(sec)
        budget, diagnostics, prices[key] = _budget(sec, matrix, ledger, checks[sec])
        _match_budget(sec, summary["budgets"][key], budget)
        budgets[key] = budget
        failed.extend(f"{key}/{gate}" for gate in budget["failed_gates"])
        for kind in (PC, BC):
            claim, result = _exclusion(sec, kind, budget)
            claims.append(claim)
            certificates.append(result)
        for menu in table:
            table[menu][key] = diagnostics[menu]
        flips[key] = _flips(matrix)
        standalone = {i for i in ROOTS if any(matrix[i, a][0] for a in POLICIES[:-1])}
        portfolio = {i for i in ROOTS if matrix[i, POLICIES[-1]][0]}
        coverage[key] = dict(portfolio_only=sorted(portfolio - standalone),
                             missed_by_portfolio=sorted(standalone - portfolio))
        attempts = [r for r in rows if r["cpu_cap_s"] == sec]
        measured[key] = {k: max(r[k] for r in attempts)
                         for k in ("effective_cpu_s", "wall_s", "peak_tree_rss_bytes")}
        measured[key]["phase1_handoff_cpu_s"] = max(
            r["phase1_handoff_cpu_s"] for r in attempts if r["policy_name"] == POLICIES[-1])
    require(failed == summary["failed_gates"] and len(failed) == 12, "failed gate list")
    require(summary["per_client_passed_both_budgets"] is summary["block_constant_passed_both_budgets"]
            is False and summary["verdict"] == "STOP_END_JSSP_DOMAIN_PROPOSAL", "pilot verdict")
    solved = sum(map(len, checks.values()))
    fixed_records = sum(len(p["blocks"]) for b in budgets.values() for p in b["policies"].values())
    oracle_records = sum(len(b[k]["blocks"]) for b in budgets.values() for k in (PC, BC))
    return dict(
        evidence_layer=L.LOGICAL_REPLAY, mode="TRACE_REPLAY_ONLY",
        jssp_rerun_retune_resize_or_learner="DENIED",
        provenance=dict(
            date="2026-12-24", sha256=PINS, panel_digest=PANEL_DIGEST,
            sheet_commit="9ca3c900ac5dce106ef94310dc95a7e29523e1d3",
            original_sheet_sha256="1ee1364a6e70ecde05edad2ee2870d3bc2087b9ca8ce2c62eca3369431c53840",
            pilot_commit="b93da9be3e85042895b6222d6cbbefd5f4b7e316",
            operative_sheet_sha256="1e7aea13abec313d22190f41b66f80b6582b80e74401d36301adcbdb49d9b6dc",
            note="Reported sheet hashes. The implementation commit amended hint conversion, "
                 "resource and algorithm details and disposition. Pre-run timing is author-attested.",
        ),
        scope="Both passes use the same 96 permanently exposed roots. A miss is not infeasibility. "
              "Only 5/5 is prespecified. The retrospective 5/4 utility reversal still fails breadth. "
              "These traces cannot establish population effects or authenticate run chronology.",
        roots=len(panel), attempts=len(rows), solved=solved, misses=len(rows) - solved,
        errors=sum(b["error_count"] for b in budgets.values()), operations=solved * 20 * 15,
        job_precedences=solved * 20 * 14, machine_constraints=solved * 15 * 19,
        distinct_root_schedule_pairs=distinct, fixed_block_records=fixed_records,
        oracle_block_records=oracle_records, block_records=fixed_records + oracle_records,
        recorded_resources=dict(evidence_layer=L.MEASURED_PERFORMANCE, maxima_by_cap=measured,
                                total_wall_ns=sum(_ns(r["wall_s"]) for r in rows),
                                total_effective_cpu_ns=sum(_ns(r["effective_cpu_s"]) for r in rows)),
        budgets=budgets, failed_gates=failed, menu_table=table, price_ceilings=prices,
        portfolio_coverage=coverage, cell_flips=flips, verdict=summary["verdict"],
        claims=claims, certificates=certificates,
    )


def run_jssp_corruption_controls():
    """Exercise the same validators on in-memory changes after the byte checks."""
    rows, ledger, summary = _load()
    panel = _reconstruct(ledger, summary)
    results = {}

    def reject(name, expected, test):
        try:
            test()
        except ValueError as exc:
            require(str(exc) == expected, f"{name} failed for an unrelated reason")
            results[name] = dict(status="REJECTED", reason=str(exc))
        else:
            raise ValueError(f"accepted corrupted {name}")

    def alter(name, expected, index=0, **fields):
        changed = rows.copy()
        changed[index] = dict(rows[index], **fields)
        reject(name, expected, lambda: _attempts(changed, ledger, panel))

    alter("instance_identity", "attempt identity", instance_id="unregistered")
    reordered = [rows[1], rows[0], *rows[2:]]
    reject("rotation_order", "rotation order", lambda: _attempts(reordered, ledger, panel))

    # Among 20 initial operations on 15 machines two start on the same
    # machine. Moving the later one back preserves its own job precedence.
    schedule = deepcopy(rows[0]["schedule"])
    starts = schedule["starts"]
    first = {}
    for j, job in enumerate(panel[0]):
        machine = job[0][0]
        if machine in first:
            other = first[machine]
            starts[j][0] = starts[other][0] = min(starts[j][0], starts[other][0])
            break
        first[machine] = j
    alter("machine_overlap", "machine overlap", schedule=schedule)
    alter("effective_cpu", "effective CPU mismatch", effective_cpu_s=0)
    over = CAPS[0] + 1
    alter("over_cap_solve", "resource cap exceeded", child_rusage_cpu_s=over, effective_cpu_s=over)
    reject("missing_attempt", "attempt count", lambda: _attempts(rows[:-1], ledger, panel))

    original = summary["budgets"]["2.0"]
    changed = deepcopy(original)
    changed[PC]["prefix_per_block_s"] = 0
    reject("prefix_price", "prefix price mismatch", lambda: _match_budget(2.0, changed, original))
    alter("duplicate_cell", "duplicate cell", index=1, policy_name=rows[0]["policy_name"])
    alter("rss_envelope", "RSS envelope", peak_tree_rss_bytes=rows[0]["peak_tree_rss_bytes"] + 1)

    schedule = deepcopy(rows[0]["schedule"])
    schedule["starts"][0][-1] = ledger[0]["H"]
    altered_finish = ledger[0]["H"] + panel[0][0][-1][1]
    alter("horizon", "horizon exceeded", schedule=schedule, makespan=altered_finish)
    miss = next(i for i, row in enumerate(rows) if not row["solved"])
    alter("forged_solve", "missing or malformed schedule", index=miss, solved=True, verified_ok=True,
          outcome="SOLVED", check_reason="OK", check_cpu_s=0)

    # Reverse the input order to separate the frozen tie rule from iteration order.
    utility = {POLICIES[1]: Fraction(3, 4), POLICIES[0]: Fraction(3, 4)}
    tied = _leaders(utility, utility.get)
    require(tied == list(POLICIES[:2]), "wrong utility tie break")
    results["utility_tie"] = dict(status="ACCEPTED", tied=tied, selected=tied[0])
    return results
