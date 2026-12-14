"""Paired evaluations on disposable copies of learned RHT-2D states."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import replace
from itertools import product
from math import fsum
import threading

from .contracts import InteractiveArena, canonical_sha256
from .engine import RHT2DEngine
from .llm import CodexCLIProposer


def _snapshot(engine: RHT2DEngine) -> RHT2DEngine:
    """Clone the entire object graph, preserving internal ledger aliases."""
    memo = {}
    proposer = engine.proposer
    if isinstance(proposer, CodexCLIProposer):
        # Synchronization primitives cannot be pickled. Give each fork fresh
        # locks while copying proposal history, counters and routing state.
        memo[id(proposer._lock)] = threading.Lock()
        if proposer.account_pool is not None:
            memo[id(proposer.account_pool._cond)] = threading.Condition()
    return deepcopy(engine, memo)


def _targets(arena: InteractiveArena, episode_ids: Iterable[str]) -> tuple[InteractiveArena, list[str]]:
    """Adapters without a manifest must support independent deepcopy and start fresh."""
    ids = list(episode_ids)
    if not ids:
        raise ValueError("At least one evaluation episode is required")
    # Only the evaluator reconstructs the worlds. A copy of an existing
    # replica can carry paid observations and an already depleted budget.
    if hasattr(arena, "stream_summary"):
        specs = arena.stream_summary(include_audit=True).audit_metadata
        return type(arena)(specs[eid] for eid in dict.fromkeys(ids)), ids
    target = deepcopy(arena)
    if any(target.open_replica(eid).spent_cost for eid in ids):
        raise ValueError("Supply fresh evaluation replicas for an arena without a world manifest")
    return target, ids


class _BlindEpisode(InteractiveArena):
    """Expose exactly one world at a common public ID and economic time."""

    def __init__(self, arena: InteractiveArena, eid: str, alias: str, step: int):
        self.world = deepcopy(arena)
        self.eid = eid
        self.alias = alias
        self.step = step

    def semantics(self):
        return getattr(self.world, "semantics", super().semantics)()

    def episode_ids(self):
        return [self.alias]

    def observe_public(self, episode_id):
        return replace(self.world.observe_public(self.eid), episode_id=self.alias, step_index=self.step)

    def open_replica(self, episode_id):
        return self.world.open_replica(self.eid)

    def check_bridge_probe(self, episode_id, query):
        return self.world.check_bridge_probe(self.eid, query)

    def execute_production(self, episode_id, chosen_actions):
        outcome = self.world.execute_production(self.eid, chosen_actions)
        witness = outcome.counterexample_witness
        if witness and "episode_id" in witness:
            witness = {**witness, "episode_id": self.alias}
        return replace(outcome, episode_id=self.alias, counterexample_witness=witness)

    def evaluate_solver_replay(self, episode_id, solver_fn, extracted_features, probe_results):
        def solve(public, features, probes):
            return solver_fn(dict(public, episode_id=self.alias, step_index=self.step), features, probes)

        replay = self.world.evaluate_solver_replay(self.eid, solve, extracted_features, probe_results)
        return replace(replay, episode_id=self.alias)


def _summary(rows: list[dict]) -> dict:
    count = len(rows)
    abstentions = sum(r["abstained"] for r in rows)
    errors = sum(r["abstained"] or not r["passed"] for r in rows)
    probes = fsum(r["probe_cost"] for r in rows)
    calls = fsum(r["llm_cost"] for r in rows)
    cost = probes + calls
    return dict(
        episodes=rows, abstentions=abstentions, coverage=(count - abstentions) / count,
        error_rate=errors / count, optimal_rate=sum(r["optimal"] for r in rows) / count,
        mean_cost=cost / count, mean_probe_cost=probes / count, mean_llm_cost=calls / count,
        cost=cost, utility=fsum(r["utility"] for r in rows),
        G_tau=fsum(r["G_tau"] for r in rows),
    )


def _cost_comparison(before: dict, after: dict) -> tuple[bool, float | None, str]:
    before_ok = before["kappa_feasible_at_delta"]
    after_ok = after["kappa_feasible_at_delta"]
    both = before_ok and after_ok
    transition = {
        (True, True): "both_feasible", (False, True): "became_feasible",
        (True, False): "became_infeasible", (False, False): "neither_feasible",
    }[before_ok, after_ok]
    return both, before["mean_cost"] - after["mean_cost"] if both else None, transition


def evaluate_kappa_reg_fork(
    engine_before: RHT2DEngine, engine_after: RHT2DEngine,
    eval_arena: InteractiveArena, episode_ids: Iterable[str], *,
    delta: float = 0.05, engine_without_asset: RHT2DEngine | None = None,
) -> dict:
    """Measure the same blind worlds independently under each frozen selector.

    Error means failing the arena's action tolerance, including abstention.
    Feasibility uses empirical average error. The observed cost difference
    compares two qualifying policies only when both_feasible is true. It
    cannot establish an infimum over all implementable inquiry strategies.
    """
    if not 0 <= delta <= 1:
        raise ValueError("delta must be in [0, 1]")
    target, ids = _targets(eval_arena, episode_ids)
    snapshots = {"before": _snapshot(engine_before), "after": _snapshot(engine_after)}
    if engine_without_asset is not None:
        snapshots["without_asset"] = _snapshot(engine_without_asset)

    # Repeated stream seeds reuse IDs and step numbers. The same fresh
    # window avoids duplicate credit and never encodes which twin was drawn.
    used = {r.window_id for s in snapshots.values() for r in s.credit.settlements}
    step = max(len(s.credit.settlements) for s in snapshots.values())
    for s in snapshots.values():
        for asset in s.credit.assets.values():
            step = max(step, 1 + max([asset.build_step, *asset._uses]))
    while f"ep_{step:02d}" in used:
        step += 1
    alias = f"ep_{step:02d}"

    report = {"delta": delta, "episode_ids": ids}
    for name, snapshot in snapshots.items():
        rows = []
        for eid in ids:
            branch = _snapshot(snapshot)
            branch.arena = _BlindEpisode(target, eid, alias, step)
            row = branch.run_episode(alias)
            # Restore pairing metadata only after the decision is irrevocable.
            rows.append(dict(row, episode_id=eid, public_episode_id=alias))
        summary = _summary(rows)
        summary["kappa_feasible_at_delta"] = summary["error_rate"] <= delta
        report[name] = summary
    comparison = _cost_comparison(report["before"], report["after"])
    report["both_feasible"], report["delta_kappa_reg"], report["feasibility_transition"] = comparison
    if engine_without_asset is not None:
        asset = _cost_comparison(report["without_asset"], report["after"])
        report["asset_both_feasible"], report["asset_cost_saving"], report["asset_feasibility_transition"] = asset
    return report


def _trace_template_reads(flags: dict) -> type[dict]:
    """Observe actual probe accesses, including missing-key lookups in the sham."""
    def tracked(method):
        def read(self, *args, **kwargs):
            flags["read_template_fields"] = True
            return method(self, *args, **kwargs)
        return read

    class Template(dict):
        __slots__ = ()
        __getitem__ = tracked(dict.__getitem__)
        __contains__ = tracked(dict.__contains__)
        __iter__ = tracked(dict.__iter__)
        __len__ = tracked(dict.__len__)
        __eq__ = tracked(dict.__eq__)
        __ne__ = tracked(dict.__ne__)
        __or__ = tracked(dict.__or__)
        __ror__ = tracked(dict.__ror__)
        __repr__ = tracked(dict.__repr__)
        get = tracked(dict.get)
        items = tracked(dict.items)
        keys = tracked(dict.keys)
        values = tracked(dict.values)
        copy = tracked(dict.copy)
        pop = tracked(dict.pop)
        popitem = tracked(dict.popitem)
        setdefault = tracked(dict.setdefault)

    return Template


def _mask_template_calibration(branch: RHT2DEngine) -> None:
    """Erase authored calibration copies, preserving host-only proofs and measurements."""
    if not branch._template_calibrations:
        return

    def mask(family, params):
        if params and (family, canonical_sha256(params)) in branch._template_calibrations:
            params.clear()

    for scope, params in branch._calibration_contexts.items():
        mask(scope[0], params)
    for node in branch.graph.nodes.values():
        mask(node.observation_map.channel_id, node.observation_map.calibration_params)
    for case in branch._cases:
        mask(case.view.family_tag, case.probes.get("calibration"))
    for entry in branch.archive:
        mask(entry["scope"][0], entry["calibration"])
        mask(entry["scope"][0], entry["probes"].get("calibration"))


def _diagonal_cell(source, target, ids, visible, priority, *, sham=False) -> dict:
    branch = _snapshot(source)
    branch.arena = deepcopy(target)
    branch.template_visible = visible
    branch.template_metadata_visible = visible and not sham
    branch.transferred_priority = priority
    packages = [p for p in branch.template_programs() if "template" in p]
    if not branch.template_metadata_visible:
        for programs in packages:
            programs["template"] = {}
        _mask_template_calibration(branch)

    flags = dict(read_template_fields=False)
    if visible and packages:
        branch.sandbox.template_trace_type = _trace_template_reads(flags)
    has_template = visible and any(p.get("template") for p in packages)
    rows = [branch.run_episode(eid) for eid in ids]
    invoked = any((r["diagonal_transfer"] or r.get("cached_transfer"))
                  and any(t["kind"] == "predicate" for t in r["receipts"])
                  for r in rows)
    # Fresh package interventions historically report attempted lookups,
    # including missing keys. For a cached dispatch distinguish an empty
    # mapping lookup from consumption of the copied metadata.
    lookup = invoked and flags["read_template_fields"]
    fresh = any(r["diagonal_transfer"] for r in rows)
    changed = any(r.get("priority_changed_order", False) for r in rows)
    resynthesis = {"propose_hypotheses_and_inquiries", "invent_probe_and_predicate",
                   "propose_horizontal_revision"}
    return dict(
        template_visible=visible, transferred_priority=priority, sham=sham,
        transfers=sum(r["diagonal_transfer"] for r in rows),
        has_template=has_template, invoked_transfer_program=invoked,
        read_template_fields=lookup and (has_template or fresh),
        template_lookup_attempted=lookup, read_template_metadata=lookup and has_template,
        priority_changed_order=changed,
        resynthesized=any(resynthesis.intersection(r["calls"]) for r in rows),
        effective_intervention=invoked or changed, **_summary(rows),
    )


def evaluate_diagonal_snapshot_fork(
    source_engine: RHT2DEngine, target_arena: InteractiveArena, target_episode_ids: Iterable[str],
) -> dict:
    """Cross package transfer and general-law priority from one post-S4 state.

    Each cell learns online within its own S5 suffix. Source construction
    costs are sunk and excluded from every cell. The sham repeats F_10 with
    only its source metadata erased. Keep the original four-cell list for
    callers that unpack it, and expose all five cells by name.
    """
    source = _snapshot(source_engine)
    target, ids = _targets(target_arena, target_episode_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("Online target episodes must have distinct IDs")
    cells = {f"F_{int(visible)}{int(priority)}": _diagonal_cell(source, target, ids, visible, priority)
             for visible, priority in product((False, True), repeat=2)}
    sham = _diagonal_cell(source, target, ids, True, False, sham=True)

    effects = {}
    for metric in ("G_tau", "cost", "optimal_rate", "error_rate"):
        c00, c01, c10, c11 = (cell[metric] for cell in cells.values())
        effects[metric] = dict(
            template_without_priority=c10 - c00, priority_without_template=c01 - c00,
            template_with_priority=c11 - c01, priority_with_template=c11 - c10,
            interaction=(c11 - c01) - (c10 - c00),
        )
    g00, g01, g10, g11 = (cell["G_tau"] for cell in cells.values())
    diagnostics = {
        key: any(cell[key] for cell in (*cells.values(), sham))
        for key in ("has_template", "invoked_transfer_program", "read_template_fields",
                    "priority_changed_order", "resynthesized", "effective_intervention")
    }
    return dict(
        episode_ids=ids, cells=list(cells.values()), effects=effects, **cells, F_sham=sham, **diagnostics,
        delta_package=g10 - g00, delta_metadata=g10 - sham["G_tau"],
        delta_priority=g11 - g10, I_TP=g11 - g10 - g01 + g00,
    )
