"""Source mining, proof-bank provenance, and matched development policies."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import process_time

from .instances import (JSPInstance, PACKAGE, SOURCE, guard_name, guard_unsealed,
                        load_instance, verify_schedule)
from .policies import POLICY_NAMES, run_policy
from .propagator import classical_fixpoint
from .resolution import (InvalidBoundError, extract_proof_structure, proof_from_dict,
                         verify_resolution_proof)
from .scheduling import (Schedule, _critical_structure, _removals,
                         extract_incumbent_and_blocks, solve_under_partial_order)


def write_json(path, data):
    """Atomically publish only complete experiments and standard JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as f:
        try:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def _code_hashes():
    names = ("instances", "propagator", "scheduling", "resolution", "policies", "dual_tree_jsp")
    return {n: hashlib.sha256((PACKAGE / (n + ".py")).read_bytes()).hexdigest() for n in names}


def _identity(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _mining_params(time_limit_s, blocks_per_instance, max_checks):
    return dict(time_limit_s=time_limit_s, blocks_per_instance=blocks_per_instance,
                max_checks=max_checks, seed=42, incumbent_workers=4)


def block_receipt(inst, block, diagnostics):
    guard_unsealed(inst)
    return dict(source_name=inst.name, source_hash=inst.sha256,
                block_id=_identity((inst.sha256, block.critical_block)),
                deadline=block.deadline, critical_block=list(block.critical_block),
                base_arcs=sorted(block.base_arcs), removed_arcs=sorted(block.removed_arcs),
                incumbent_starts=list(block.incumbent.starts),
                incumbent_makespan=block.incumbent.makespan,
                best_incumbent_makespan=diagnostics["best_incumbent_makespan"],
                incumbent_trace_summary=diagnostics["incumbent_trace_summary"])


def mine_jsp_donor_bank(instances=SOURCE, *, time_limit_s=5., blocks_per_instance=16,
                        max_checks=256):
    """Mine exact two-pivot source proofs. Keep zero-yield source rows."""
    started = process_time()
    if isinstance(instances, (JSPInstance, str)):
        instances = (instances,)
    sources = []
    for entry in instances:
        inst = load_instance(entry) if isinstance(entry, str) else entry
        guard_unsealed(inst)
        if inst.name not in SOURCE or inst.sha256 != load_instance(inst.name).sha256:
            raise ValueError("expected a registered source benchmark")
        sources.append(inst)
    if len({i.name for i in sources}) != len(sources):
        raise ValueError("duplicate donor")
    bank = dict(version=1, code_hashes=_code_hashes(), records=[], sources={},
                params=_mining_params(time_limit_s, blocks_per_instance, max_checks))
    for inst in sources:
        t0 = process_time()
        extraction = extract_incumbent_and_blocks(inst, time_limit_s=time_limit_s,
                                                  blocks_per_instance=blocks_per_instance,
                                                  max_checks=max_checks)
        checks = hits = 0
        for block in extraction.blocks:
            result = run_policy(inst, block, "Generic_Target_Only", max_checks=max_checks)
            checks += result["checks"]
            if result["hit"]:
                receipt = block_receipt(inst, block, extraction.diagnostics)
                receipt.update(proof=result["proof"], fragments=result["fragments"],
                               cross_branch=result["cross_branch"],
                               depth=result["depth"], checks=result["checks"])
                receipt["source_id"] = _identity(receipt)
                bank["records"].append(receipt)
                hits += 1
        bank["sources"][inst.name] = dict(sha256=inst.sha256, hits=hits,
                                          retained=len(extraction.blocks), checks=checks,
                                          extraction=extraction.diagnostics,
                                          cpu_s=process_time() - t0)
    bank["mining_cpu_s"] = process_time() - started
    return bank


def _verify_source_receipt(receipt, inst, max_checks):
    guard_unsealed(inst)
    checks = receipt.get("checks")
    if type(max_checks) is not int or not 0 < max_checks <= 256:
        raise ValueError("invalid source check cap")
    if type(checks) is not int or not 0 < checks <= max_checks:
        raise InvalidBoundError("source discovery checks outside the integer check cap")
    if receipt["source_hash"] != inst.sha256 or receipt["source_id"] != _identity(
            {k: v for k, v in receipt.items() if k != "source_id"}):
        raise InvalidBoundError("source proof identity mismatch")
    starts, span = receipt["incumbent_starts"], receipt["incumbent_makespan"]
    verify_schedule(inst, starts, span)
    orders, full, critical = _critical_structure(inst, Schedule(tuple(starts), span))
    base = frozenset(map(tuple, receipt["base_arcs"]))
    removed = frozenset(map(tuple, receipt["removed_arcs"]))
    deadline = receipt["deadline"]
    block = tuple(receipt["critical_block"])
    if not (4 <= len(removed) <= 8 and removed <= full and base == full - removed
            and span == deadline + 1 and block in critical
            and removed in _removals(inst, orders, block)):
        raise InvalidBoundError("source relaxation does not match its witness")
    proof = proof_from_dict(receipt["proof"])
    depth, _ = verify_resolution_proof(inst, base, deadline, proof, min_depth=2)
    root = classical_fixpoint(inst, base, deadline)
    fragments, cross_branch = extract_proof_structure(
        inst, proof, root, deadline, receipt["critical_block"], starts)
    if (depth != receipt["depth"] or _identity(fragments) != _identity(receipt["fragments"])
            or _identity(cross_branch) != _identity(receipt.get("cross_branch"))):
        raise InvalidBoundError("source fragment mismatch")
    if solve_under_partial_order(inst, base, deadline).status != "INFEASIBLE":
        raise InvalidBoundError("source CP-SAT did not confirm refutation")


def load_or_mine_bank(path, time_limit_s, blocks_per_instance, max_checks):
    path = Path(path)
    if not path.exists():
        bank = mine_jsp_donor_bank(time_limit_s=time_limit_s, blocks_per_instance=blocks_per_instance,
                                   max_checks=max_checks)
        write_json(path, bank)
        return bank, False
    bank = json.loads(path.read_text())
    params = _mining_params(time_limit_s, blocks_per_instance, max_checks)
    if (bank["version"] != 1 or bank["code_hashes"] != _code_hashes()
            or bank["params"] != params or set(bank["sources"]) != set(SOURCE)):
        raise ValueError("incompatible donor cache; use a fresh cache path")
    for name in SOURCE:
        if bank["sources"][name]["sha256"] != load_instance(name).sha256:
            raise ValueError("donor cache benchmark mismatch")
    ids = set()
    critical_blocks = set()
    counts = Counter()
    for receipt in bank["records"]:
        name = receipt["source_name"]
        guard_name(name)
        if name not in SOURCE or receipt["source_id"] in ids:
            raise ValueError("invalid source proof provenance")
        key = (name, tuple(receipt["critical_block"]))
        if key in critical_blocks:
            raise ValueError("duplicate source critical block")
        critical_blocks.add(key)
        diagnostics = bank["sources"][name]["extraction"]
        if (receipt["block_id"] != _identity((receipt["source_hash"], key[1]))
                or receipt["incumbent_makespan"] != receipt["best_incumbent_makespan"]
                or receipt["best_incumbent_makespan"] != diagnostics["best_incumbent_makespan"]
                or receipt["incumbent_trace_summary"] != diagnostics["incumbent_trace_summary"]):
            raise ValueError("source receipt does not match its extraction")
        _verify_source_receipt(receipt, load_instance(name), max_checks)
        ids.add(receipt["source_id"])
        counts[name] += 1
    if any(counts[n] != bank["sources"][n]["hits"] for n in SOURCE):
        raise ValueError("donor proof count mismatch")
    return bank, True


def evaluate_instance(inst, bank, *, time_limit_s, blocks_per_instance, max_checks):
    guard_unsealed(inst)
    extraction = extract_incumbent_and_blocks(inst, time_limit_s=time_limit_s,
                                              blocks_per_instance=blocks_per_instance,
                                              max_checks=max_checks)
    rows = []
    for block in extraction.blocks:
        # The same ordered trace, guard, deadline, and common probes feed every arm.
        results = {name: run_policy(inst, block, name,
                                    bank=bank if name == "Donor_DualTree_Skeleton" else None,
                                    max_checks=max_checks)
                   for name in POLICY_NAMES}
        rows.append(dict(**block_receipt(inst, block, extraction.diagnostics),
                         eligible_pairs=len(block.eligible_pairs), common_checks=len(block.initial_probes),
                         policies=results))
    return dict(name=inst.name, sha256=inst.sha256, extraction=extraction.diagnostics,
                evaluation_complete=True, blocks=rows)
