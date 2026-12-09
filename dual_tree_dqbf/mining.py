"""Source-only discovery. Raw certificates remain in the offline mining ledger."""

import time
from pathlib import Path

from .dqbf import parse_dqdimacs, verify_grounded_unsat
from .dual_tree import find_cex, first_two_way, fit_policy, freeze_guard
from .obstructions import RowGrounder, check_small_obstruction, extract_patterns
from .runtime import bounded_call, write_json


def positive_fragments(inst, trees):
    fragments = set()
    for output, tree in trees.items():
        dep = inst.dep_tuples[output]
        pending = [tree]
        while pending:
            node = pending.pop()
            if not isinstance(node, (tuple, list)):
                continue
            var, low, high = node
            if isinstance(low, (int, bool)) and isinstance(high, (int, bool)) and low != high:
                fragments.add((len(dep), dep.index(var), bool(low), bool(high)))
            else:
                pending.extend((low, high))
    return [dict(zip(("dep_arity", "relative_index", "low", "high"), values))
            for values in sorted(fragments)]


def _empty_source(anon_id):
    return {"anon_id": anon_id, "probes": 0, "max_commitments": 0, "certificates": [],
            "patterns": [], "positives": [], "mining_cpu_s": 0.0, "invalid_certs": 0}


def mine_source(source, cpu_s=30.0, *, checkpoint=None):
    started = time.process_time()
    inst = parse_dqdimacs(source["path"]) if isinstance(source, dict) else source
    if isinstance(source, dict) and inst.payload_sha256 != source["payload_sha256"]:
        raise RuntimeError("source payload changed after selection")
    receipt = _empty_source(inst.anon_id)
    previous_guards = set()
    positive_keys = set()
    pattern_ids = set()
    deadline = started + cpu_s
    def persist():
        receipt["mining_cpu_s"] = time.process_time() - started
        if checkpoint:
            checkpoint(receipt)

    def record(grounder):
        rows, core = grounder.minimize_unsat_core()
        verify_grounded_unsat(inst, rows, core)
        key = freeze_guard(core)
        if key in previous_guards:
            return
        previous_guards.add(key)
        certificate = {"rows": rows, "guard": key, "width": len(rows), "small_status": "FOUND_SMALL"
                       if len(rows) <= 3 else "NOT_RUN", "pattern_ids": []}
        receipt["certificates"].append(certificate)
        persist()
        if core and len(rows) > 3:
            patterns = extract_patterns(inst, rows, core)
            if patterns:
                budget = max(0., min(deadline - time.process_time(), cpu_s * 0.35))
                check = check_small_obstruction(inst, core, max_k=3, time_cap_s=budget)
                certificate["small_status"] = check["status"]
                certificate["small_audit"] = check
                if check["status"] == "PROVEN_NO_SMALL":
                    for pattern in patterns:
                        certificate["pattern_ids"].append(pattern.pattern_id)
                        if pattern.pattern_id not in pattern_ids:
                            pattern_ids.add(pattern.pattern_id)
                            receipt["patterns"].append(pattern.to_dict())
            persist()

    persist()
    if not inst.tseitin_verified:
        receipt["stop"] = "UNVERIFIED_CIRCUIT"
        return receipt
    # Walk both signs of live pivots, carrying the parent's observations.
    # A short fork refutes easy siblings, a longer independent CEGIS search
    # explores accumulated guards. All probes use source rows exclusively.
    frontier = [({}, (), 0)]
    while frontier and time.process_time() < deadline:
        guard, known, stride = frontier.pop()
        receipt["probes"] += 1
        receipt["max_commitments"] = max(receipt["max_commitments"], len(guard))
        with RowGrounder(inst, guard) as grounder:
            for row in known:
                grounder.add_row(row)
            pivot = None
            # Deposit live forks early even when this particular extension
            # takes many acquisitions before its first obstruction appears.
            for iteration in range(192):
                if time.process_time() >= deadline:
                    break
                if grounder.is_unsat():
                    record(grounder)
                    break
                trees = fit_policy(inst, grounder)
                row = find_cex(inst, trees)
                if row is None:
                    break
                grounder.add_row(row)
                if iteration % 8 == 0 and len(positive_keys) < 32:
                    for fragment in positive_fragments(inst, trees):
                        signature = tuple(fragment.values())
                        if signature not in positive_keys and len(positive_keys) < 32:
                            positive_keys.add(signature)
                            receipt["positives"].append(fragment)
                    persist()
                if pivot is None and len(guard) < 16 and not grounder.is_unsat():
                    pivot = first_two_way(inst, grounder, row)
                    if pivot is not None:
                        seed = tuple(grounder.rows)
                        for bit in (1, 0):
                            frontier.append(({**guard, pivot: bit}, seed, stride + 1))
                if pivot is not None and iteration >= (24 if stride % 3 == 0 else 5):
                    break
        persist()
    receipt["stop"] = "CPU_LIMIT" if time.process_time() >= deadline else "EXHAUSTED"
    persist()
    return receipt


def mine_ramsey_donor_bank(instances, donor_time_s=30.0, output_dir=None, *, wall_deadline=None):
    from .obstructions import ObstructionPattern
    started = time.process_time()
    per_source, pattern_map, positive_map = [], {}, {}
    for source in instances:
        remaining = None if wall_deadline is None else wall_deadline - time.monotonic()
        result, usage = bounded_call(mine_source, (source, donor_time_s), {}, donor_time_s,
                                     remaining, checkpoints=True)
        identifier = source["anon_id"] if isinstance(source, dict) else source.anon_id
        if result is None:
            result = _empty_source(identifier)
        result["mining_cpu_s"] = usage["cpu_s"]
        result["resource_usage"] = usage
        per_source.append(result)
        for pattern in result["patterns"]:
            key = ObstructionPattern.from_dict(pattern).pattern_id
            if len(pattern_map) < 32 or key in pattern_map:
                pattern_map[key] = pattern
        for fragment in result["positives"]:
            if len(positive_map) < 32:
                positive_map[tuple(sorted(fragment.items()))] = fragment
    witnessed = [(r["anon_id"], pid) for r in per_source for c in r["certificates"]
                 if c["guard"] and c["width"] >= 4 and c["small_status"] == "PROVEN_NO_SMALL"
                 for pid in c["pattern_ids"] if pid in pattern_map]
    worker_cpu = sum(r["mining_cpu_s"] for r in per_source)
    parent_cpu = time.process_time() - started
    passed = any(a != b and p != q for a, p in witnessed for b, q in witnessed)
    complete = all(r["resource_usage"]["status"] != "ERR" and
                   r["resource_usage"].get("cause") != "WALL_CAP" for r in per_source)
    bank = {"per_source": per_source, "patterns": list(pattern_map.values()),
            "positives": list(positive_map.values()),
            "mining_worker_cpu_s": worker_cpu, "mining_coordinator_cpu_s": parent_cpu,
            "mining_cpu_s": worker_cpu + parent_cpu,
            "qualified_sources": sorted({s for s, _ in witnessed}),
            "stage1_passed": passed and complete}
    if output_dir is not None:
        write_json(Path(output_dir) / "dqbf_donor_bank.json", bank)
    return bank
