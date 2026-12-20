"""Fit and seal the Gate 2 policies on Dev-E6 descendants only."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from hashlib import sha256
from json import dumps
from math import inf

from ..arena.world import Snapshot
from .arms import (
    Arm, BaseSharedShieldArm, FrozenBaseArm, HegelDrive2DM11Arm, HorizontalOnlyM01Arm,
    StrongFlatArm, StrongFlatDenseArm, VerticalOnlyM10Arm, rescore, simulate,
)
from .revision import BUDGET_PER_ROOT


class _AbstainWithoutExamples:
    """A nearest-neighbor vote needs at least one observed neighbor."""

    def rank(self, scene, history):
        return super().rank(scene, history) if self.bank else None


class _Flat(_AbstainWithoutExamples, StrongFlatArm):
    pass


class _Dense(_AbstainWithoutExamples, StrongFlatDenseArm):
    pass


def _plain(value):
    """Canonicalize immutable certificate mappings and unbounded regret gains."""
    if is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(x) for x in value]
    if isinstance(value, frozenset):
        return sorted(value)
    return "UNBOUNDED" if value == inf else value


def _digest(value):
    data = dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def _model(arm):
    def predicate(p):
        return dict(name=p.name, source=p.expression, version=p.version,
                    decoder=p.compile_scalar_contract().digest())

    result = dict(controller=type(arm).__name__, regime=arm.regime, choice=arm.choice,
                  predicates=[predicate(p) for p in arm.predicates],
                  rules=[dict(decision=r.decision_id, guard=r.guard, allowed=r.allowed,
                              predicate=predicate(r.predicate), policy=r.policy.digest())
                         for r in arm.rules])
    if isinstance(arm, StrongFlatArm):
        # Loss order breaks ties. Store ordered pairs in the digest.
        votes = [(point, list(w.losses.items()), weight) for point, w, weight in arm.bank]
        result.update(examples=len(votes), dense=arm.dense, strata=dict(arm.strata),
                      votes_sha256=_digest(votes))
    if isinstance(arm, VerticalOnlyM10Arm):
        result.update(actions=arm.actions, discovery=arm.discovery)
    graph = arm.graph
    if graph is not None:
        result["graph"] = dict(
            assumptions=graph.assumptions, certificates=graph.recertification.certificates,
            verified=graph.verified, adverse=graph.adverse_verdicts,
            eligible=sorted(k for k in graph.assumptions if graph.is_eligible(k)),
            contracts=sorted((cls.__name__, name, version, c.digest())
                             for (cls, name, version), c in graph.hybrid.contracts.items()),
        )
    return _plain(result)


def check_frozen(models: dict[str, Arm], manifest: dict) -> None:
    """Fail closed on a changed manifest, ranking, rule, contract or authorization."""
    payload = dict(manifest)
    digest = payload.pop("sha256")
    if (_digest(payload) != digest
            or payload["models"] != {k: _model(v) for k, v in models.items()}):
        raise ValueError("Policy freeze changed during evaluation")


def _partition(accepted, episodes):
    """Keep all siblings together, including descendants of different donor clips."""
    by_id = {}
    donors = {}
    for root in accepted:
        parts = root.world_id.split("/")
        if (len(parts) != 6 or parts[0] != "E6" or not parts[2] or root.tick
                or parts[3] not in ("A", "B", "C") or root.world_id in by_id):
            raise ValueError("Expected unique E6 proposal resets with donor provenance")
        episode = int(parts[1])
        by_id[root.world_id] = episode
        if donors.setdefault(parts[2], episode) != episode:
            raise ValueError("A donor cannot belong to multiple episodes")
    if len({key.split("/")[3] for key in by_id}) > 1:
        raise ValueError("Discovery arms cannot share training examples")

    # Use the same Dev donor list even for arms with different survival rates.
    order = sorted(set(by_id.values() if episodes is None else episodes),
                   key=lambda ep: _digest(["E6", ep]))
    cycle = ("discovery", "gain", "bridge", "sentinel", "discovery")
    roles = {ep: cycle[i % len(cycle)] for i, ep in enumerate(order)}
    if not set(by_id.values()) <= roles.keys():
        raise ValueError("Donor episode outside the Dev partition")
    banks = {role: [] for role in cycle}
    for root in sorted(accepted, key=lambda r: r.world_id):
        banks[roles[by_id[root.world_id]]].append(root)
    groups = {role: [ep for ep in order if roles[ep] == role] for role in banks}
    return banks, groups, len(donors)


def fit_policies(accepted: tuple[Snapshot, ...], regime: str, *,
                 episodes: tuple[int, ...] | None = None) -> tuple[dict[str, Arm], dict]:
    """Use one common action table per reset and independent Dev validation streams."""
    if regime not in ("A1", "A2"):
        raise ValueError("Expected A1 or A2")
    banks, groups, n_real = _partition(accepted, episodes)
    classes = (BaseSharedShieldArm, _Flat, _Dense, HorizontalOnlyM01Arm,
               VerticalOnlyM10Arm, HegelDrive2DM11Arm)
    base = FrozenBaseArm("A0")
    models = {base.name: base, **{cls.name: cls(regime) for cls in classes}}
    tables = {role: [rescore(r, regime) for r in banks[role]]
              for role in ("discovery", "gain", "bridge")}
    train, gain, held = tables["discovery"], tables["gain"], tables["bridge"]
    sentinel = banks["sentinel"]
    for cls in (_Flat, _Dense):
        models[cls.name].fit(train)
    if train and gain:
        for name in ("M_10", "M_11"):
            models[name].discover(train, gain)

    # One revision round. The previous policy is the unmodified base.
    budget = BUDGET_PER_ROOT * len(held)
    anchor = {}
    if train and held and sentinel:
        anchor = {r.world_id: simulate(r, base, "Reference") for r in sentinel}
        for name in ("M_01", "M_11"):
            arm = models[name]
            arm.bridge.revise(train, held, arm.predicates, sentinel, anchor, anchor, budget)

    diagnostics = {}
    for name in ("M_01", "M_11"):
        bridge = models[name].bridge
        diagnostics[name] = dict(budget=budget, queries=bridge.queries,
                                 rollouts=bridge.rollouts, audit=bridge.audit)
    manifest = dict(
        regime=regime, accepted=len(accepted), n_real=n_real, episodes=groups,
        roots_sha256=_digest(_plain(banks)), rows={k: len(v) for k, v in banks.items()},
        rescore_ticks={k: sum(s.search_ticks for s in v) for k, v in tables.items()},
        rescore_rollouts={k: sum(len(s.outcomes) + ("coast" not in s.outcomes) for s in v)
                          for k, v in tables.items()},
        sentinel_rollouts=len(anchor), bridge=diagnostics,
        models={k: _model(v) for k, v in models.items()},
    )
    manifest = _plain(manifest)
    manifest["sha256"] = _digest(manifest)
    return models, manifest
