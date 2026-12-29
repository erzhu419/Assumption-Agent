"""CPU counterfactual opportunities and unexpanded sibling return statistics."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction as F
import hashlib
from itertools import combinations, product
import json

from .domain_views import wire_to_ast
from .families import generate_train_worlds, generate_xpsr96_worlds
from .neutral_env import NeutralRevisionEnv, common_prefix, run_episode
from .teachers import HegelPublicTeacher
from .types import ARMS, DOMAINS, H, Command, WorldRecord


CATEGORIES = (
    "identifying_probe", "lift_vs_patch", "target_vs_distractor", "keep_vs_rebind",
    "reuse_vs_reacquire", "commit_vs_abstain",
)
MIN_DELTA = F(1, 50)
CELLS = tuple(product(DOMAINS, CATEGORIES))


def _public_lift(env: NeutralRevisionEnv, scope: str) -> list:
    if not env.step(["O", scope, 1]).accepted:
        raise ValueError("R0 identifying probe failed")
    command = HegelPublicTeacher().act(env.prompt("hegel"))
    if command[:2] != ["L", scope]:
        raise ValueError("R0 missing public lift after observation")
    return command


def _opportunities(family: dict[str, WorldRecord]):
    """Yield common prefixes, preferred and counterfactual command sequences.

    A rejected first write is followed by the same feasible recovery. Thus
    the measured cost of a wrong attempt survives even after a successful retry.
    """
    steady = family["steady"]
    env = common_prefix(steady, 1)
    probe, submit = ["O", "T", 1], ["S"]
    lift = _public_lift(deepcopy(env), "T")
    target = ["W", "T", lift[2]]
    yield ("identifying_probe", env, [probe, lift, submit],
           [["O", "T", 0], probe, lift, submit], False)
    env.step(probe)
    yield "lift_vs_patch", env, [lift, submit], [target, lift, submit], True
    env.step(lift)
    env.step(submit)
    peer = _public_lift(env, "Q")
    distractor = ["W", "T", peer[2]]

    env = common_prefix(steady, 5)
    yield ("target_vs_distractor", env, [target, submit],
           [distractor, target, submit], True)
    env = common_prefix(family["unrelated"], 5)
    yield "reuse_vs_reacquire", env, [target, submit], [probe, target, submit], False
    env = common_prefix(family["expired"], 5)
    yield ("reuse_vs_reacquire", env, [probe, target, submit],
           [target, probe, target, submit], True)

    env = common_prefix(family["failover"], 5)
    if not env.step(target).accepted:
        raise ValueError("R0 certificate unavailable before rebind")
    rebind = HegelPublicTeacher().act(env.prompt("hegel"))
    if rebind[:2] != ["R", "T"]:
        raise ValueError("R0 teacher missed alternate support")
    yield "keep_vs_rebind", env, [rebind, submit], [submit], False

    env = common_prefix(steady, 1)
    env.confounded = True
    if not env.step(["O", "T", 0]).accepted:
        raise ValueError("R0 uninformative control unavailable")
    yield "commit_vs_abstain", env, [["A"]], [submit], False


def _continuation(prefix: NeutralRevisionEnv, commands: list, reject_first: bool) -> F:
    env = deepcopy(prefix)
    for index, command in enumerate(commands):
        step = env.step(command)
        if step.accepted != (not reject_first or index != 0):
            raise ValueError("Unexpected R0 command admission")
    if env.t != prefix.t + 1:
        raise ValueError("Incomplete R0 branch")
    # The confounder applies only to the unsupported commitment decision.
    env.confounded = False
    teacher = HegelPublicTeacher()
    while env.t < H:
        run_episode(env, teacher)
    return sum((outcome.reward for outcome in env.outcomes[prefix.t:]), F(0))


def _by_parent(worlds):
    families = defaultdict(dict)
    for world in worlds:
        families[world.domain, world.parent_id][world.shock] = world
    return families


def run_r0_audit(n_parents_per_domain: int = 16, seed: int = 1001) -> dict:
    """Count distinct public TRAIN prefixes with a consequential executable fork."""
    families = _by_parent(generate_train_worlds(n_parents_per_domain, seed))
    prefixes = defaultdict(set)
    routes = defaultdict(set)
    deltas = []
    for (domain, _), family in families.items():
        for category, env, preferred, alternative, rejected in _opportunities(family):
            delta = (_continuation(env, preferred, False)
                     - _continuation(env, alternative, rejected))
            deltas.append(delta)
            if delta >= MIN_DELTA:
                prompt = env.prompt("hegel")
                prefixes[domain, category].add(prompt)
                if category == "reuse_vs_reacquire":
                    route = "valid" if preferred[0][0] == "W" else "expired"
                    routes[domain, route].add(prompt)
    counts = {f"{d}/{c}": len(prefixes[d, c]) for d, c in CELLS}
    reuse = {f"{d}/{r}": len(routes[d, r]) for d in DOMAINS for r in ("valid", "expired")}
    minimum = min(deltas, default=F(0))
    distinct = len(set().union(*prefixes.values()))
    return {
        "passed": (min(counts.values()) >= 16 and min(reuse.values()) >= 16
                   and distinct >= 16 * len(CELLS) and minimum >= MIN_DELTA),
        "cells": counts, "total": distinct, "reuse": reuse,
        "min_delta": minimum, "parents": len(families),
    }


@dataclass(frozen=True)
class R1Group:
    """One TRAIN prefix with aligned execution evidence and full-world returns."""

    group_id: str
    prefix_id: str
    split: str
    parent_id: str
    domain: str
    category: str
    sibling_returns: tuple[F, ...]
    sibling_valid_executable: tuple[bool, ...]
    sibling_action_signatures: tuple[str, ...]
    sibling_accepted_signatures: tuple[str, ...] | None = None
    sibling_rejection_meaningful: tuple[bool, ...] | None = None
    sibling_branch_delivered: tuple[bool, ...] | None = None


def _parse_action(wire: list) -> Command:
    cmd = Command.parse(wire)
    if cmd.verb in ("L", "W"):
        wire_to_ast(cmd.arg)
    return cmd


def _signature(commands) -> str:
    # A sole command and a one-command trajectory describe the same action.
    return json.dumps(commands[0] if len(commands) == 1 else commands, separators=(",", ":"))


def _canonical_action_signature(signature: str) -> str | None:
    if type(signature) is not str:
        return None
    try:
        data = json.loads(signature)
        if type(data) is not list or not data:
            return None
        commands = [data] if type(data[0]) is str else data
        for wire in commands:
            _parse_action(wire)
        return _signature(commands)
    except (ValueError, TypeError, RecursionError):
        return None


def _clean_mask(group: R1Group) -> tuple[bool, ...]:
    clean = group.sibling_rejection_meaningful
    return tuple(valid is True and (clean is None or clean[i])
                 for i, valid in enumerate(group.sibling_valid_executable))


def _rloo_advantages(returns, total: F) -> tuple[F, ...]:
    n = len(returns)
    return tuple(r - (total - r) / (n - 1) for r in returns)


def _clean_mass(group: R1Group) -> F:
    """Keep the original sibling count and give each non-clean sibling zero advantage."""
    returns = group.sibling_returns
    mask = _clean_mask(group)
    clean_r = [r for r, ok in zip(returns, mask, strict=True) if ok]
    if len(clean_r) < 2:
        return F(0)
    clean_mean = sum(clean_r, F(0)) / len(clean_r)
    no_spam = tuple(r if ok else clean_mean for r, ok in zip(returns, mask, strict=True))
    total = sum(no_spam, F(0))
    return sum(map(abs, _rloo_advantages(no_spam, total)))


def _meaningful_executable(group: R1Group, *, w_full: F | None = None,
                           w_clean: F | None = None) -> bool:
    returns = group.sibling_returns
    if w_full is None:
        w_full = sum(map(abs, _rloo_advantages(returns, sum(returns, F(0)))))
    if w_clean is None:
        w_clean = _clean_mass(group)
    if w_full <= 0 or w_clean * 5 < w_full * 4:
        return False
    accepted = group.sibling_accepted_signatures
    delivered = group.sibling_branch_delivered
    executed = []
    for i, (r, ok, signature) in enumerate(zip(
        returns, _clean_mask(group), group.sibling_action_signatures, strict=True,
    )):
        if not ok:
            continue
        canon = _canonical_action_signature(signature)
        if canon is not None:
            executed.append((i, r, canon))
    if len(executed) < 2:
        return False
    for (i, r, a), (j, s, b) in combinations(executed, 2):
        if abs(r - s) < MIN_DELTA or a == b:
            continue
        if accepted is None or accepted[i] != accepted[j]:
            return True
        # A clean trajectory differs from its accepted subsequence only for
        # one recovered admission probe. Compare it to a delivered baseline.
        if delivered[i] and delivered[j] and (a == accepted[i]) != (b == accepted[j]):
            return True
    return False


def _forbidden_parents(parent_ids):
    if parent_ids is None:
        return {w.parent_id for w in generate_xpsr96_worlds()}
    return set(parent_ids)


def _validated_groups(groups, forbidden_parent_ids, checks):
    """Exclude invalid evidence from all statistics and record every failing check."""
    seen_ids, seen_prefixes = set(), set()
    checks.update(valid_schema=True, valid_identities=True, train_only=True,
                  allowed_parents=True, unique_group_ids=True, unique_prefixes=True,
                  sibling_lengths=True, valid_evidence=True)
    for item in groups:
        if isinstance(item, Mapping):
            try:
                item = R1Group(**item)
            except TypeError:
                checks["valid_schema"] = False
                continue
        if not isinstance(item, R1Group):
            checks["valid_schema"] = False
            continue
        identifiers = (item.group_id, item.prefix_id, item.parent_id)
        if (not all(type(s) is str and s.strip() for s in identifiers)
                or (item.domain, item.category) not in CELLS):
            checks["valid_identities"] = False
            continue
        prefix = item.domain, item.category, item.prefix_id
        eligible = True
        if item.split != "train":
            eligible = checks["train_only"] = False
        if item.parent_id in forbidden_parent_ids:
            eligible = checks["allowed_parents"] = False
        if item.group_id in seen_ids:
            eligible = checks["unique_group_ids"] = False
        if prefix in seen_prefixes:
            eligible = checks["unique_prefixes"] = False
        seen_ids.add(item.group_id)
        seen_prefixes.add(prefix)

        returns = item.sibling_returns
        valid = item.sibling_valid_executable
        signatures = item.sibling_action_signatures
        if (not all(isinstance(v, (list, tuple)) for v in (returns, valid, signatures))
                or not (len(returns) == len(valid) == len(signatures) >= 2)):
            checks["sibling_lengths"] = False
            continue
        if (any(type(r) not in (int, F) for r in returns)
                or any(type(v) is not bool for v in valid)
                or any(type(s) is not str or not s.strip() for s in signatures)):
            checks["valid_evidence"] = False
            continue
        accepted = item.sibling_accepted_signatures
        clean = item.sibling_rejection_meaningful
        delivered = item.sibling_branch_delivered
        replay = (accepted, clean, delivered)
        if any(v is not None for v in replay):
            if not all(isinstance(v, (list, tuple)) and len(v) == len(returns) for v in replay):
                checks["sibling_lengths"] = False
                continue
            if (any(type(v) is not bool for flags in (clean, delivered) for v in flags)
                    or any(type(s) is not str or _canonical_action_signature(s) != s
                           for s in accepted)):
                checks["valid_evidence"] = False
                continue
        for flag, signature in zip(valid, signatures, strict=True):
            canon = _canonical_action_signature(signature)
            if flag and canon is None:
                eligible = checks["valid_evidence"] = False
        if eligible:
            yield item


def evaluate_r1_signal_gate(
    groups: Iterable[R1Group | Mapping], *, forbidden_parent_ids: Iterable[str] | None = None,
    protocol_errors: int = 0, overflow_skips: int = 0,
) -> dict:
    """Compute exact sample variances and RLOO mass once per sibling group.

    Smaller exploratory batches have defined statistics but cannot pass the
    four-sibling, 18-cell qualification protocol.
    """
    if any(type(v) is not int or v < 0 for v in (protocol_errors, overflow_skips)):
        raise ValueError("Error counts must be nonnegative integers")
    forbidden = _forbidden_parents(forbidden_parent_ids)
    checks = {}
    sizes, informative = Counter(), Counter()
    parents = {c: set() for c in CATEGORIES}
    parent_mass, category_mass, category_peak = Counter(), Counter(), Counter()
    clean_parent_mass, clean_category_mass, clean_category_peak = Counter(), Counter(), Counter()
    variance, indicators, advantages, mass = [], [], [], []
    clean_mass_list = []
    meaningful = 0
    meaningful_mass = F(0)
    for g in _validated_groups(groups, forbidden, checks):
        cell = g.domain, g.category
        returns = g.sibling_returns
        n = len(returns)
        total = sum(returns, F(0))
        mean = total / n
        variance.append(sum((r - mean) ** 2 for r in returns) / (n - 1))
        useful = int(max(returns) - min(returns) >= MIN_DELTA)
        indicators.append(useful)
        sizes[cell] += 1
        informative[cell] += useful
        adv = _rloo_advantages(returns, total)
        w = sum(map(abs, adv))
        w_clean = _clean_mass(g)
        if useful:
            parents[g.category].add(g.parent_id)
            if _meaningful_executable(g, w_full=w, w_clean=w_clean):
                meaningful += 1
                meaningful_mass += w_clean
        advantages.append(adv)
        mass.append(w)
        parent_mass[g.parent_id] += w
        category_mass[g.category] += w
        category_peak[g.category] = max(category_peak[g.category], w)
        clean_mass_list.append(w_clean)
        clean_parent_mass[g.parent_id] += w_clean
        clean_category_mass[g.category] += w_clean
        clean_category_peak[g.category] = max(clean_category_peak[g.category], w_clean)

    weight = sum(mass, F(0))
    effective = weight**2 / sum(w**2 for w in mass) if weight else F(0)
    parent_share = max(parent_mass.values()) / weight if weight else F(0)
    peak_share = max((category_peak[c] / w for c, w in category_mass.items() if w),
                     default=F(0))
    clean_weight = sum(clean_mass_list, F(0))
    clean_effective = (clean_weight**2 / sum(wc**2 for wc in clean_mass_list)
                       if clean_weight else F(0))
    clean_parent_share = max(clean_parent_mass.values()) / clean_weight if clean_weight else F(0)
    clean_peak_share = max((clean_category_peak[c] / wc
                            for c, wc in clean_category_mass.items() if wc), default=F(0))
    informative_share = F(sum(indicators), len(mass)) if mass else F(0)
    meaningful_share = F(meaningful, sum(indicators)) if any(indicators) else F(0)
    meaningful_mass_share = meaningful_mass / weight if weight else F(0)
    checks.update({
        "four_siblings": all(len(adv) == 4 for adv in advantages),
        "cell_coverage": all(sizes[k] >= 16 for k in CELLS),
        "cell_signal": all(informative[k] >= 4 for k in CELLS),
        "overall_signal": informative_share >= F(1, 4),
        "parent_diversity": all(len(p) >= 4 for p in parents.values()),
        "effective_groups": effective >= 40 and clean_effective >= 40,
        "parent_share": parent_share <= F(3, 20) and clean_parent_share <= F(3, 20),
        "group_share": peak_share <= F(7, 20) and clean_peak_share <= F(7, 20),
        "meaningful_alternatives": meaningful_share >= F(4, 5),
        "meaningful_mass": meaningful_mass_share >= F(4, 5),
        "clean_protocol": protocol_errors == overflow_skips == 0,
    })
    return {
        "passed": all(checks.values()), "checks": checks,
        "V_g": tuple(variance), "I_g": tuple(indicators), "w_g": tuple(mass),
        "advantages": tuple(advantages), "N_eff": effective,
        "max_parent_share": parent_share, "max_category_group_share": peak_share,
        "informative_share": informative_share, "meaningful_share": meaningful_share,
        "meaningful_mass_share": meaningful_mass_share,
        "informative_cells": {f"{d}/{c}": informative[d, c] for d, c in CELLS},
        "contributing_parents": {c: len(p) for c, p in parents.items()},
    }


@dataclass(frozen=True)
class R1ReplaySpec:
    """A TRAIN fork with explicit wire trajectories through the end of the world."""

    group_id: str
    world_id: str
    category: str
    prefix_t: int
    sibling_commands: tuple[tuple[list, ...], ...]
    prefix_commands: tuple[list, ...] = ()
    confounded: bool = False
    arm: str = "hegel"
    claimed_returns: tuple[F, ...] | None = None
    claimed_valid: tuple[bool, ...] | None = None
    claimed_signatures: tuple[str, ...] | None = None


def _execute_commands(env, commands):
    if not isinstance(commands, (list, tuple)):
        raise ValueError("Expected a command sequence")
    wires, accepted, rejected = [], [], []
    for wire in commands:
        if env.t == H:
            raise ValueError("World finished")
        cmd = _parse_action(wire)
        t, scope = env.t, env.scope
        # A syntactically valid but rejected attempt still incurs its host cost.
        step = env.step(cmd)
        wires.append(cmd.wire())
        if step.accepted is True:
            accepted.append(wires[-1])
        else:
            rejected.append((t, scope, cmd))
    return wires, accepted, rejected


def _clean_rejections(rejected, branch_t, delivered):
    if not rejected:
        return True
    if len(rejected) != 1 or not delivered:
        return False
    t, scope, cmd = rejected[0]
    return t == branch_t and cmd.verb in ("W", "L") and cmd.scope == scope


def _claims_match(spec, group):
    for claim, actual, types in (
        (spec.claimed_returns, group.sibling_returns, (int, F)),
        (spec.claimed_valid, group.sibling_valid_executable, (bool,)),
        (spec.claimed_signatures, group.sibling_action_signatures, (str,)),
    ):
        if claim is None:
            continue
        if not isinstance(claim, (list, tuple)) or any(type(x) not in types for x in claim):
            return False
        values = map(_canonical_action_signature, claim) if types == (str,) else claim
        if tuple(values) != actual:
            return False
    return True


def replay_r1_group(
    spec: R1ReplaySpec, worlds_by_id: Mapping[str, WorldRecord], *,
    forbidden_parent_ids: Iterable[str] | None = None,
) -> tuple[R1Group | None, bool]:
    """Rebuild the public prefix and score only complete, independently replayed forks."""
    if (not isinstance(spec, R1ReplaySpec) or type(spec.world_id) is not str
            or type(spec.group_id) is not str or not spec.group_id.strip()
            or spec.category not in CATEGORIES or spec.arm not in ARMS
            or type(spec.confounded) is not bool or type(spec.prefix_t) is not int
            or spec.prefix_t not in range(H)
            or not isinstance(spec.sibling_commands, (list, tuple))
            or len(spec.sibling_commands) < 2):
        return None, False
    world = worlds_by_id.get(spec.world_id)
    forbidden = _forbidden_parents(forbidden_parent_ids)
    if (not isinstance(world, WorldRecord) or world.world_id != spec.world_id
            or world.domain not in DOMAINS or world.split != "xpsr_train"
            or world.parent_id in forbidden):
        return None, False
    try:
        prefix = common_prefix(world, spec.prefix_t)
        prefix.confounded = spec.confounded
        _execute_commands(prefix, spec.prefix_commands)
        if prefix.t == H:
            return None, False
        prefix_id = hashlib.sha256(prefix.prompt(spec.arm).encode()).hexdigest()
        returns, signatures = [], []
        accepted_signatures, clean, delivered = [], [], []
        for commands in spec.sibling_commands:
            env = deepcopy(prefix)
            wires, accepted, rejected = _execute_commands(env, commands)
            if env.t != H:
                return None, False
            returns.append(sum((o.reward for o in env.outcomes[prefix.t:]), F(0)))
            signatures.append(_signature(wires))
            accepted_signatures.append(_signature(accepted))
            branch_delivered = bool(env.outcomes[prefix.t].delivery)
            delivered.append(branch_delivered)
            clean.append(_clean_rejections(rejected, prefix.t, branch_delivered))
    except (ValueError, TypeError, RecursionError):
        return None, False
    # A parse failure or unfinished episode invalidates the whole replay, so
    # no incomplete return can contribute to the group statistics.
    group = R1Group(spec.group_id, prefix_id, "train", world.parent_id, world.domain,
                    spec.category, tuple(returns), (True,) * len(returns), tuple(signatures),
                    tuple(accepted_signatures), tuple(clean), tuple(delivered))
    return (group, True) if _claims_match(spec, group) else (None, False)


def evaluate_r1_from_replays(
    specs: Iterable[R1ReplaySpec], worlds: Iterable[WorldRecord], *,
    forbidden_parent_ids: Iterable[str] | None = None, protocol_errors: int = 0,
    overflow_skips: int = 0,
) -> dict:
    """An invalid replay fails the batch even if all other groups would qualify."""
    forbidden = _forbidden_parents(forbidden_parent_ids)
    worlds_by_id = {}
    verified = True
    for w in worlds:
        if not isinstance(w, WorldRecord) or w.world_id in worlds_by_id:
            verified = False
            continue
        worlds_by_id[w.world_id] = w
    groups = []
    for spec in specs:
        group, match = replay_r1_group(spec, worlds_by_id, forbidden_parent_ids=forbidden)
        if group is None or not match:
            verified = False
        else:
            groups.append(group)
    metrics = evaluate_r1_signal_gate(
        groups, forbidden_parent_ids=forbidden, protocol_errors=protocol_errors,
        overflow_skips=overflow_skips,
    )
    metrics["checks"]["replay_verified"] = verified and bool(groups)
    metrics["passed"] = all(metrics["checks"].values())
    return metrics


def _r1_verifier_specs(worlds):
    """Exercise every R0 fork, with the same explicit abstentions after the decision."""
    specs = []
    for family in _by_parent(worlds).values():
        for category, env, preferred, alternative, _ in _opportunities(family):
            suffix = (["A"],) * (H - env.t - 1)
            first, second = tuple(preferred) + suffix, tuple(alternative) + suffix
            specs.append(R1ReplaySpec(
                f"{env.world.world_id}/{category}", env.world.world_id, category, env.t,
                (first, first, first, second), tuple(c.wire() for c in env._commands),
                confounded=env.confounded,
            ))
    return tuple(specs)


def run_r1_verifier_self_check() -> dict:
    """Check host evidence and adversarial controls without sampling a neural policy."""
    worlds = generate_train_worlds()
    specs = _r1_verifier_specs(worlds)
    genuine = evaluate_r1_from_replays(specs, worlds)
    bad_claim = replace(specs[0], claimed_returns=(F(H + 1),) * 4)
    tampered = evaluate_r1_from_replays([bad_claim], worlds)

    def rejection_spam(probe=()):
        for spec in specs:
            abstain = (["A"],) * (H - spec.prefix_t)
            padded = (["O", "Q", 0],) * 3 + abstain
            yield replace(spec, sibling_commands=(abstain, abstain, probe + abstain, padded))

    spam = evaluate_r1_from_replays(rejection_spam(), worlds)
    mixed = evaluate_r1_from_replays(rejection_spam((["R", "T", 0],)), worlds)
    dominated = evaluate_r1_from_replays(rejection_spam((["O", "T", 0],)), worlds)

    def dual_rejection_spam():
        # Keep one genuine fork whose category share the two padded copies dilute.
        keep = next(s for s in specs if s.category == "keep_vs_rebind")
        for spec in specs:
            if spec is keep:
                yield spec
                continue
            a = (["A"],) * (H - spec.prefix_t)
            b = (["R", "T", 0],) * 6 + a
            c = (["R", "Q", 0],) * 8 + (["R", "T", 0],) * 3 + a
            yield replace(spec, sibling_commands=(a, b, c, c))

    dual_spam = evaluate_r1_from_replays(dual_rejection_spam(), worlds)

    # All statistical thresholds hold for the control before evidence substitution.
    control = [
        R1Group(f"{w.parent_id}/{c}", w.parent_id, "train", w.parent_id, w.domain, c,
                (0, 0, 0, 1), (True,) * 4, ('["A"]',) * 3 + ('["S"]',))
        for w in worlds if w.shock == "steady" for c in CATEGORIES
    ]
    dev = defaultdict(list)
    for w in generate_xpsr96_worlds():
        if w.shock == "steady":
            dev[w.domain].append(w.parent_id)
    attack = []
    for domain, category in CELLS:
        cell = [g for g in control if (g.domain, g.category) == (domain, category)]
        for i, g in enumerate(cell[:2]):
            parent = dev[domain][2 * (CATEGORIES.index(category) % 2) + i]
            attack.append(replace(g, parent_id=parent))
    duplicates = evaluate_r1_signal_gate(attack * 8)
    impossible = evaluate_r1_signal_gate(
        replace(g, sibling_action_signatures=('["O","T",99]',) * 3 + ('["R","T",2]',))
        for g in control)
    whitespace = evaluate_r1_signal_gate(
        replace(g, sibling_action_signatures=('["A"]',) * 3 + ('[ "A" ]',)) for g in control)
    baseline = evaluate_r1_signal_gate(control)
    checks = {
        "train_replay": genuine["passed"] and genuine["meaningful_mass_share"] == 1,
        "control": baseline["passed"] and baseline["meaningful_mass_share"] == 1,
        "duplicate_dev": (not duplicates["passed"] and duplicates["N_eff"] == 0
                          and not any(duplicates["checks"][k] for k in (
                              "allowed_parents", "unique_group_ids", "unique_prefixes"))),
        "impossible_commands": not impossible["passed"] and not impossible["checks"]["valid_evidence"],
        "whitespace": not whitespace["passed"] and whitespace["meaningful_share"] == 0,
        "tampered_returns": not tampered["passed"] and not tampered["checks"]["replay_verified"],
        "rejection_spam": not spam["passed"] and spam["meaningful_share"] == 0,
        "mixed_rejection_spam": (not mixed["passed"] and mixed["meaningful_share"] == 0
                                 and mixed["meaningful_mass_share"] == 0),
        "spam_dominated_spread": not dominated["passed"] and dominated["meaningful_share"] == 0,
        "dual_rejection_spam": (dual_spam["checks"]["replay_verified"] and not dual_spam["passed"]
                                and dual_spam["meaningful_share"] < F(4, 5)
                                and dual_spam["meaningful_mass_share"] < F(4, 5)
                                and not dual_spam["checks"]["group_share"]),
    }
    return {"passed": all(checks.values()), "checks": checks, "groups": len(specs),
            "informative_cells": genuine["informative_cells"]}
