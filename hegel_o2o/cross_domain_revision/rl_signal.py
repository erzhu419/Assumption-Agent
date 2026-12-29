"""CPU counterfactual opportunities and host-verified R1.1 sibling returns."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import lru_cache
import hashlib
from itertools import combinations, product
import json

from .domain_views import normalize_ast, program_parameter, wire_to_ast
from .families import generate_train_worlds, generate_xpsr96_worlds
from .neutral_env import NeutralRevisionEnv, common_prefix, run_episode
from .teachers import HegelPublicTeacher
from .types import ARMS, DOMAINS, H, SHOCKS, Command, WorldRecord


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


def run_r0_audit(n_parents_per_domain: int = 32, seed: int = 1001) -> dict:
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
                for arm in ARMS:
                    prefixes[arm, domain, category].add(env.prompt(arm))
                if category == "reuse_vs_reacquire":
                    route = "valid" if preferred[0][0] == "W" else "expired"
                    routes[domain, route].add(env.prompt("hegel"))
    counts = {arm: {f"{d}/{c}": len(prefixes[arm, d, c]) for d, c in CELLS}
              for arm in ARMS}
    reuse = {f"{d}/{r}": len(routes[d, r]) for d in DOMAINS for r in ("valid", "expired")}
    minimum = min(deltas, default=F(0))
    distinct = len(set().union(*(prefixes["hegel", d, c] for d, c in CELLS)))
    return {
        "passed": (all(min(cells.values()) >= 16 for cells in counts.values())
                   and min(reuse.values()) >= 16
                   and distinct >= 16 * len(CELLS) and minimum >= MIN_DELTA),
        "cells": counts["hegel"], "cells_by_arm": counts, "total": distinct, "reuse": reuse,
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
    sibling_focal_signatures: tuple[str, ...] | None = None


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


def _valid_focal_signature(category, signature):
    """Accept only the canonical decision vocabulary used by the host."""
    if type(signature) is not str:
        return False
    try:
        data = json.loads(signature)
        if type(data) is not list or json.dumps(data, separators=(",", ":")) != signature:
            return False
    except (ValueError, RecursionError):
        return False
    if data == ["abstain"]:
        return True
    if len(data) < 2 or type(data[-1]) is not bool:
        return False
    tag, *args = data[:-1]
    if category == "commit_vs_abstain":
        return tag == "submit" and not args
    if category == "target_vs_distractor":
        if tag != "payload" or len(args) != 2 or type(args[1]) is not bool:
            return False
        value, is_target = args
        if value is None:
            return not is_target
        try:
            return type(value) is str and str(F(value)) == value
        except (ValueError, ZeroDivisionError):
            return False
    if len(args) != 1:
        return False
    arg = args[0]
    if category == "identifying_probe":
        return (tag == "probe" and type(arg) is list
                and all(type(q) is int and q in range(3) for q in arg)
                and all(q == 0 for q in arg[:-1]))
    if category == "lift_vs_patch":
        return tag == "write_mode" and arg in (None, "L", "W")
    if category == "keep_vs_rebind":
        return tag == "support" and type(arg) is int and arg in (0, 1)
    if category == "reuse_vs_reacquire":
        return tag == "evidence" and type(arg) is bool
    return False


def _focal_pair_meaningful(category: str, sig_a: str, sig_b: str) -> bool:
    """Check that two validated host decisions exercise the designated fork."""
    a, b = json.loads(sig_a), json.loads(sig_b)
    if a == b:
        return False
    if category == "identifying_probe":
        return (a[0] == b[0] == "probe" and a[2] is True and b[2] is True
                and any(q in (1, 2) for q in a[1]) and any(q in (1, 2) for q in b[1])
                # Both identifying probes have the same tariff and information.
                # Compare the number of non-identifying probes before identification.
                and len(a[1]) != len(b[1]))
    if category == "lift_vs_patch":
        return (a[0] == b[0] == "write_mode" and a[2] is True and b[2] is True
                and {a[1], b[1]} == {"L", "W"})
    if category == "target_vs_distractor":
        return (a[0] == b[0] == "payload" and a[3] is True and b[3] is True
                and type(a[1]) is str and type(b[1]) is str and a[1] != b[1]
                and a[2] != b[2])
    if category == "keep_vs_rebind":
        return (a[0] == b[0] == "support" and (a[2] is True or b[2] is True)
                and a[1] != b[1])
    if category == "reuse_vs_reacquire":
        return (a[0] == b[0] == "evidence" and a[2] is True and b[2] is True
                and a[1] != b[1])
    if category == "commit_vs_abstain":
        return {a[0], b[0]} == {"abstain", "submit"}
    return False


def _clean_mask(group: R1Group) -> tuple[bool, ...]:
    clean = group.sibling_rejection_meaningful
    return tuple(valid is True and (clean is None or clean[i])
                 for i, valid in enumerate(group.sibling_valid_executable))


def _rloo_advantages(returns, total: F) -> tuple[F, ...]:
    n = len(returns)
    return tuple(r - (total - r) / (n - 1) for r in returns)


def _invalid_advantage(group: R1Group, advantages) -> F:
    return sum((abs(a) for a, clean in zip(advantages, _clean_mask(group), strict=True)
                if not clean), F(0))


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
                           w_clean: F | None = None, invalid_adv: F | None = None) -> bool:
    returns = group.sibling_returns
    if w_full is None or invalid_adv is None:
        advantages = _rloo_advantages(returns, sum(returns, F(0)))
        w_full = sum(map(abs, advantages))
        invalid_adv = _invalid_advantage(group, advantages)
    if w_clean is None:
        w_clean = _clean_mass(group)
    if w_full <= 0 or w_clean * 5 < w_full * 4 or invalid_adv * 5 > w_full:
        return False
    accepted = group.sibling_accepted_signatures
    delivered = group.sibling_branch_delivered
    focal = group.sibling_focal_signatures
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
        if focal is not None and not _focal_pair_meaningful(group.category, focal[i], focal[j]):
            continue
        if accepted is None or accepted[i] != accepted[j]:
            return True
        # A clean trajectory differs from its accepted subsequence only for
        # one recovered admission probe. Compare it to a delivered baseline.
        if delivered[i] and delivered[j] and (a == accepted[i]) != (b == accepted[j]):
            return True
    return False


@lru_cache(maxsize=1)
def _dev_parents():
    return frozenset(w.parent_id for w in generate_xpsr96_worlds())


def _forbidden_parents(parent_ids):
    return _dev_parents().union(() if parent_ids is None else parent_ids)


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
        prefix = item.domain, item.prefix_id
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
        focal = item.sibling_focal_signatures
        if focal is not None:
            if not isinstance(focal, (list, tuple)) or len(focal) != len(returns):
                checks["sibling_lengths"] = False
                continue
            if any(not _valid_focal_signature(item.category, s) for s in focal):
                checks["valid_evidence"] = False
                continue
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
    sizes, informative, meaningful_by_cell = Counter(), Counter(), Counter()
    meaningful_parents = defaultdict(set)
    parents = {c: set() for c in CATEGORIES}
    parent_mass, category_mass, category_peak = Counter(), Counter(), Counter()
    clean_parent_mass, clean_category_mass, clean_category_peak = Counter(), Counter(), Counter()
    variance, indicators, advantages, mass = [], [], [], []
    clean_mass_list = []
    meaningful = 0
    recovered_mistakes = 0
    meaningful_mass = F(0)
    total_invalid_adv = F(0)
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
        invalid_adv = _invalid_advantage(g, adv)
        total_invalid_adv += invalid_adv
        accepted = g.sibling_accepted_signatures
        if accepted is not None:
            recovered_mistakes += sum(
                ok and delivered and _canonical_action_signature(signature) != admitted
                for ok, delivered, signature, admitted in zip(
                    _clean_mask(g), g.sibling_branch_delivered, g.sibling_action_signatures,
                    accepted, strict=True)
            )
        if useful:
            parents[g.category].add(g.parent_id)
            if _meaningful_executable(g, w_full=w, w_clean=w_clean, invalid_adv=invalid_adv):
                meaningful += 1
                meaningful_by_cell[cell] += 1
                meaningful_parents[cell].add(g.parent_id)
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
    meaningful_fraction = F(meaningful, len(mass)) if mass else F(0)
    meaningful_mass_share = meaningful_mass / weight if weight else F(0)
    raw_invalid_mass_share = total_invalid_adv / weight if weight else F(0)
    checks.update({
        "four_siblings": all(len(adv) == 4 for adv in advantages),
        "cell_coverage": all(sizes[k] >= 16 for k in CELLS),
        "cell_signal": all(meaningful_by_cell[k] >= 4 for k in CELLS),
        "overall_signal": meaningful_fraction >= F(1, 4),
        "parent_diversity": all(len(meaningful_parents[k]) >= 4 for k in CELLS),
        "effective_groups": effective >= 40 and clean_effective >= 40,
        "parent_share": parent_share <= F(3, 20) and clean_parent_share <= F(3, 20),
        "group_share": peak_share <= F(7, 20) and clean_peak_share <= F(7, 20),
        "meaningful_alternatives": meaningful_share >= F(4, 5),
        "meaningful_mass": meaningful_mass_share >= F(4, 5),
        "raw_invalid_mass": raw_invalid_mass_share <= F(1, 5),
        "clean_protocol": protocol_errors == overflow_skips == 0,
    })
    return {
        "passed": all(checks.values()), "checks": checks,
        "V_g": tuple(variance), "I_g": tuple(indicators), "w_g": tuple(mass),
        "advantages": tuple(advantages), "N_eff": effective,
        "max_parent_share": parent_share, "max_category_group_share": peak_share,
        "informative_share": informative_share, "meaningful_share": meaningful_share,
        "meaningful_fraction": meaningful_fraction, "meaningful_mass_share": meaningful_mass_share,
        "raw_invalid_mass_share": raw_invalid_mass_share,
        "recovered_verifier_mistakes": recovered_mistakes,
        "informative_cells": {f"{d}/{c}": informative[d, c] for d, c in CELLS},
        "meaningful_cells": {f"{d}/{c}": meaningful_by_cell[d, c] for d, c in CELLS},
        "meaningful_parents_by_cell": {f"{d}/{c}": len(meaningful_parents[d, c])
                                       for d, c in CELLS},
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


@dataclass(frozen=True)
class R1ManifestEntry:
    """Host-only provenance of one eligible decision in the TRAIN schedule."""

    arm: str
    world_id: str
    parent_id: str
    domain: str
    prefix_t: int
    prefix_commands: tuple[tuple, ...]
    confounded: bool
    prompt_digest: str
    category: str
    shock: str


def _freeze_wires(value):
    if isinstance(value, dict):
        # Fraction constants in compact programs are JSON objects.
        return tuple((k, _freeze_wires(v)) for k, v in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_wires(item) for item in value)
    return value


def _prompt_digest(env, arm):
    return hashlib.sha256(env.prompt(arm).encode()).hexdigest()


@lru_cache(maxsize=3)
def _manifest_entries(worlds, arm):
    # Cache only immutable entries. Each caller gets its own lookup table.
    entries = []
    families = _by_parent(worlds)
    if len(worlds) != len(SHOCKS) * len(families):
        raise ValueError("Duplicate or missing TRAIN siblings")
    for family in families.values():
        if set(family) != set(SHOCKS):
            raise ValueError("Incomplete TRAIN family")
        for category, env, *_ in _opportunities(family):
            w = env.world
            entries.append(R1ManifestEntry(
                arm, w.world_id, w.parent_id, w.domain, env.t,
                _freeze_wires([c.wire() for c in env._commands]), env.confounded,
                _prompt_digest(env, arm), category, w.shock,
            ))
    return tuple(entries)


def build_r1_manifest(worlds, *, arm="hegel", forbidden_parent_ids=None) -> dict:
    """Index the host's R0 opportunities independently of submitted categories."""
    if arm not in ARMS:
        raise ValueError("Unknown R1 arm")
    forbidden = _forbidden_parents(forbidden_parent_ids)
    worlds = tuple(worlds)
    seen = set()
    for w in worlds:
        if (not isinstance(w, WorldRecord) or w.split != "xpsr_train" or w.domain not in DOMAINS
                or type(w.parent_id) is not str or not w.parent_id or w.parent_id in forbidden
                or type(w.world_id) is not str or not w.world_id or w.world_id in seen
                or w.shock not in SHOCKS or w.domain != w.spec.domain
                or w.world_id != f"{w.parent_id}-{w.shock}" or not 100 <= w.spec.salt < 2**60):
            raise ValueError("Expected distinct, allowed TRAIN worlds")
        seen.add(w.world_id)
    return {(e.world_id, e.prefix_t, e.prefix_commands, e.confounded): e
            for e in _manifest_entries(worlds, arm)}


def _reuse_strategy(env, scope, episode, events):
    """Order the first attempted historical target write and first paid identification."""
    old = next((r.ast for r in reversed(env.certificates)
                if r.scope == scope and r.t < episode.t), None)
    for cmd, ok in events:
        if cmd.scope != scope:
            continue
        if cmd.verb == "O" and ok and cmd.arg in (1, 2):
            return False
        if cmd.verb != "W" or old is None:
            continue
        try:
            # A correct stale attempt counts even if the host rejected it.
            # An unrelated payload cannot decide the evidence strategy.
            ast = normalize_ast(env.world.domain, wire_to_ast(cmd.arg), env.world.spec.units)
        except (ValueError, TypeError, KeyError, ArithmeticError, RecursionError):
            continue
        if ast == old:
            return True
    return None


def _focal_decision(category, env, scope, episode, events):
    """Evaluate the focal episode, including any commands in the shared prefix."""
    pre_write_obs_qs = []
    seen_id_obs = admitted = recovering = False
    redundant_obs = obs_after_admission = False
    mode = first_write = None
    for cmd, ok in events:
        if cmd.verb == "O" and ok:
            if not admitted and not seen_id_obs:
                pre_write_obs_qs.append(cmd.arg)
            if seen_id_obs and not recovering:
                redundant_obs = True
            seen_id_obs |= cmd.arg in (1, 2)
            obs_after_admission = admitted
            recovering = False
        elif cmd.scope == scope and cmd.verb in ("L", "W"):
            mode = mode or cmd.verb
            if cmd.verb == "W" and first_write is None:
                # A rejected attempt still fixes the strategy, even after a successful retry.
                first_write = cmd
            recovering = not ok
            if ok:
                admitted = True
                obs_after_admission = False

    clean = not obs_after_admission and not (category == "identifying_probe" and redundant_obs)
    delivered = bool(episode.delivery)
    if episode.abstained:
        decision = ("abstain",)
    elif category == "identifying_probe":
        decision = "probe", pre_write_obs_qs, delivered
    elif category == "lift_vs_patch":
        decision = "write_mode", mode, delivered
    elif category == "target_vs_distractor":
        world = env.world
        first_write_param = None
        if first_write is not None:
            try:
                first_write_param = program_parameter(
                    world.domain, wire_to_ast(first_write.arg), world.spec.units)
            except (ValueError, TypeError, KeyError, ArithmeticError, RecursionError):
                pass
        first_write_is_target = (first_write_param is not None
                                 and first_write_param == world.spec.parameter(scope))
        value = None if first_write_param is None else str(first_write_param)
        decision = "payload", value, first_write_is_target, delivered
    elif category == "reuse_vs_reacquire":
        strategy = _reuse_strategy(env, scope, episode, events)
        # Keep the boolean wire vocabulary. Unknown modes cannot qualify.
        decision = "evidence", strategy is True, delivered
        if delivered and strategy is None:
            clean = False
    elif category == "keep_vs_rebind":
        decision = "support", env.bound[scope], delivered
    elif category == "commit_vs_abstain":
        decision = "submit", delivered
    else:
        raise ValueError("Unknown R1 category")
    return decision, clean


def _replay_sibling(prefix, commands, category):
    if not isinstance(commands, (list, tuple)):
        raise ValueError("Expected a command sequence")
    env = deepcopy(prefix)
    wires, accepted = [], []
    # The host has already accepted every command in the shared focal prefix.
    focal_events = [(cmd, True) for cmd in prefix._commands]
    rejected = 0
    staging = set()
    clean = True
    for wire in commands:
        if env.t == H:
            raise ValueError("World finished")
        cmd = _parse_action(wire)
        focal, scope = env.t == prefix.t, env.scope
        # A syntactically valid but rejected attempt still incurs its host cost.
        step = env.step(cmd)
        wires.append(cmd.wire())
        if focal:
            focal_events.append((cmd, step.accepted))
        if step.accepted:
            accepted.append(wires[-1])
            if cmd.verb in ("R", "I"):
                if cmd.verb in staging:
                    clean = False
                staging.add(cmd.verb)
            elif cmd.verb in ("L", "W", "S", "A"):
                staging.clear()
        else:
            rejected += 1
            if (not focal or rejected > 1 or cmd.verb not in ("W", "L")
                    or cmd.scope != scope):
                clean = False
        if focal and step.episode is not None:
            env.confounded = False
            delivered = bool(step.episode.delivery)
            decision, focal_clean = _focal_decision(category, env, scope, step.episode, focal_events)
            clean = clean and focal_clean
    if env.t != H:
        raise ValueError("Incomplete sibling trajectory")
    reward = sum((o.reward for o in env.outcomes[prefix.t:]), F(0))
    return (reward, _signature(wires), _signature(accepted), clean and (not rejected or delivered),
            delivered, json.dumps(decision, separators=(",", ":")))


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
            or not isinstance(spec.prefix_commands, (list, tuple))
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
        for wire in spec.prefix_commands:
            if not prefix.step(_parse_action(wire)).accepted or prefix.t != spec.prefix_t:
                return None, False
        prefix_id = _prompt_digest(prefix, spec.arm)
        rows = [_replay_sibling(prefix, commands, spec.category)
                for commands in spec.sibling_commands]
        returns, signatures, accepted, clean, delivered, focal = zip(*rows, strict=True)
    except (ValueError, TypeError, KeyError, ArithmeticError, RecursionError):
        return None, False
    # A parse failure or unfinished episode invalidates the whole replay, so
    # no incomplete return can contribute to the group statistics.
    group = R1Group(spec.group_id, prefix_id, "train", world.parent_id, world.domain,
                    spec.category, returns, (True,) * len(returns), signatures,
                    accepted, clean, delivered, focal)
    return (group, True) if _claims_match(spec, group) else (None, False)


def evaluate_r1_from_replays(
    specs: Iterable[R1ReplaySpec], worlds: Iterable[WorldRecord], *,
    forbidden_parent_ids: Iterable[str] | None = None, protocol_errors: int = 0,
    overflow_skips: int = 0,
) -> dict:
    """An invalid replay fails the batch even if all other groups would qualify."""
    forbidden = _forbidden_parents(forbidden_parent_ids)
    specs, worlds = tuple(specs), tuple(worlds)
    arm = specs[0].arm if specs and isinstance(specs[0], R1ReplaySpec) else None
    homogeneous = arm in ARMS and all(
        isinstance(s, R1ReplaySpec) and s.arm == arm for s in specs)
    try:
        manifest = (build_r1_manifest(worlds, arm=arm, forbidden_parent_ids=forbidden)
                    if homogeneous else {})
    except (ValueError, TypeError, KeyError, ArithmeticError, RecursionError):
        manifest = {}
    authorized = bool(manifest)
    worlds_by_id = {w.world_id: w for w in worlds} if authorized else {}
    verified = authorized
    groups = []
    for spec in specs if manifest else ():
        try:
            key = spec.world_id, spec.prefix_t, _freeze_wires(spec.prefix_commands), spec.confounded
            entry = manifest.get(key)
        except (TypeError, RecursionError):
            entry = None
        if entry is None or spec.category != entry.category:
            authorized = verified = False
            continue
        group, match = replay_r1_group(spec, worlds_by_id, forbidden_parent_ids=forbidden)
        if group is None or not match:
            verified = False
        elif (group.prefix_id != entry.prompt_digest or group.domain != entry.domain
              or group.parent_id != entry.parent_id):
            authorized = verified = False
        else:
            groups.append(group)
    metrics = evaluate_r1_signal_gate(
        groups, forbidden_parent_ids=forbidden, protocol_errors=protocol_errors,
        overflow_skips=overflow_skips,
    )
    metrics["checks"].update(homogeneous_arm=homogeneous, manifest_verified=authorized,
                             replay_verified=verified and bool(groups))
    metrics["passed"] = all(metrics["checks"].values())
    return metrics


def _r1_verifier_specs(worlds, *, arm="hegel"):
    """Sample each distinct rendered R0 prefix once, with a fixed abstention suffix."""
    specs = []
    seen = set()
    for family in _by_parent(worlds).values():
        for category, env, preferred, alternative, _ in _opportunities(family):
            key = env.world.domain, _prompt_digest(env, arm)
            if key in seen:
                continue
            seen.add(key)
            suffix = (["A"],) * (H - env.t - 1)
            first, second = tuple(preferred) + suffix, tuple(alternative) + suffix
            specs.append(R1ReplaySpec(
                f"{env.world.world_id}/{category}", env.world.world_id, category, env.t,
                (first, first, first, second), tuple(c.wire() for c in env._commands),
                confounded=env.confounded, arm=arm,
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

    # Keep the focal branch identical, changing only the next episode's return.
    def next_only(spec):
        a = spec.sibling_commands[0]
        start = next(i for i, wire in enumerate(a) if wire[0] in ("A", "S")) + 1
        b = a[:start] + (["S"],) + a[start + 1:]
        return replace(spec, sibling_commands=(a, a, a, b))

    def padded_rebind(spec, scope):
        a = (["A"],) * (H - spec.prefix_t)
        b = (["R", scope, 0],) * 4 + a
        return replace(spec, sibling_commands=(a, a, a, b))

    def terminal_only(spec):
        a = (["A"],) * (H - spec.prefix_t)
        b = (["S"],) + a[1:]
        return replace(spec, sibling_commands=(a, a, a, b))

    def redundant_obs_delivered():
        noise = (["O", "T", 0],)
        for spec in specs:
            a = spec.sibling_commands[0]
            if spec.category == "identifying_probe":
                b = a[:2] + noise + a[2:]
            elif spec.category == "reuse_vs_reacquire":
                if a[0][0] != "W":
                    continue  # Only the valid route admits direct reuse.
                b = noise + a
            else:
                yield spec
                continue
            yield replace(spec, sibling_commands=(a, a, a, b))

    by_id = {w.world_id: w for w in worlds}
    peer_writes = {by_id[s.world_id].parent_id: s.sibling_commands[-1][0]
                   for s in specs if s.category == "target_vs_distractor"}

    def no_contrast(category, extra_obs=None):
        batch = []
        for spec in specs:
            if spec.category != category:
                batch.append(spec)
                continue
            if category == "identifying_probe":
                a = spec.sibling_commands[0]
                extra = ["O", "T", extra_obs]
            else:
                world = by_id[spec.world_id]
                # Select the fresh-first route for both valid and expired evidence.
                a = spec.sibling_commands[0 if world.shock == "expired" else -1]
                extra = peer_writes[world.parent_id]
            b = a[:1] + (extra,) + a[1:]
            batch.append(replace(spec, sibling_commands=(a, a, a, b)))
        result = evaluate_r1_from_replays(batch, worlds)
        return (result["checks"]["replay_verified"] and result["checks"]["cell_coverage"]
                and result["informative_share"] == 1 and not result["passed"]
                and all(result["meaningful_cells"][f"{d}/{category}"] == 0 for d in DOMAINS))

    def false_evidence_signal(category):
        batch = []
        for spec in specs:
            if spec.category != category:
                batch.append(spec)
                continue
            a = spec.sibling_commands[0]
            w = by_id[spec.world_id]
            if category == "identifying_probe":
                # Same information and tariff. Only the next terminal changes utility.
                b = (["O", "T", 2],) + a[1:3] + (["S"],) + a[4:]
            elif w.shock == "unrelated":
                # Both reuse the target. Only the fourth pays for a peer mistake.
                b = (peer_writes[w.parent_id],) + a
            else:
                b = a
            batch.append(replace(spec, sibling_commands=(a, a, a, b)))
        result = evaluate_r1_from_replays(batch, worlds)
        return (result["checks"]["manifest_verified"] and result["checks"]["replay_verified"]
                and result["checks"]["cell_coverage"] and not result["checks"]["cell_signal"]
                and not result["passed"]
                and all(result["informative_cells"][f"{d}/{category}"] >= 4
                        and result["meaningful_cells"][f"{d}/{category}"] == 0 for d in DOMAINS))

    terminal = evaluate_r1_from_replays(map(terminal_only, specs), worlds)
    redundant = evaluate_r1_from_replays(redundant_obs_delivered(), worlds)
    later = evaluate_r1_from_replays(map(next_only, specs), worlds)
    noop = evaluate_r1_from_replays((padded_rebind(s, "T") for s in specs), worlds)
    cloned = evaluate_r1_from_replays((
        replace(s, group_id=f"{s.group_id}/{c}", category=c)
        for s in specs if s.category == "target_vs_distractor" for c in CATEGORIES
    ), worlds)
    missing = evaluate_r1_from_replays((
        padded_rebind(s, "Q") if s.category == "identifying_probe" else s for s in specs
    ), worlds)

    # All statistical thresholds hold for the control before evidence substitution.
    control = [
        R1Group(f"{w.parent_id}/{c}", f"{w.parent_id}/{c}", "train", w.parent_id, w.domain, c,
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
    # The imputed mass is exactly 80%, yet the invalid sibling carries 30% of |A|.
    invalid = evaluate_r1_signal_gate(
        replace(g, sibling_returns=(0, 0, F(3, 100), -F(1, 100)),
                sibling_valid_executable=(True, True, True, False),
                sibling_action_signatures=('["A"]', '["A"]', '["S"]', '["S"]'))
        for g in control)
    baseline = evaluate_r1_signal_gate(control)
    checks = {
        "train_replay": (genuine["passed"] and genuine["meaningful_fraction"] == 1
                         and genuine["meaningful_mass_share"] == 1
                         and genuine["raw_invalid_mass_share"] == 0),
        "control": baseline["passed"] and baseline["meaningful_mass_share"] == 1,
        "duplicate_dev": (not duplicates["passed"] and duplicates["N_eff"] == 0
                          and not any(duplicates["checks"][k] for k in (
                              "allowed_parents", "unique_group_ids", "unique_prefixes"))),
        "impossible_commands": (not impossible["passed"]
                                and not impossible["checks"]["valid_evidence"]),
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
        "next_episode_only": (later["checks"]["replay_verified"] and not later["passed"]
                              and later["informative_share"] == 1
                              and later["meaningful_share"] == 0),
        "terminal_only": (terminal["checks"]["replay_verified"] and not terminal["passed"]
                          and terminal["checks"]["cell_coverage"] and terminal["informative_share"] == 1
                          and all((terminal["meaningful_cells"][f"{d}/{c}"] > 0)
                                  == (c == "commit_vs_abstain") for d, c in CELLS)),
        "redundant_obs_delivered": (
            redundant["checks"]["replay_verified"] and not redundant["passed"]
            and redundant["checks"]["cell_coverage"] and redundant["informative_share"] == 1
            and all(redundant["meaningful_cells"][f"{d}/{c}"] == 0
                    for d, c in CELLS if c in ("identifying_probe", "reuse_vs_reacquire"))),
        "redundant_pre_write_obs": all(no_contrast("identifying_probe", q) for q in (0, 1)),
        "reacquire_both_sides": no_contrast("reuse_vs_reacquire"),
        "peer_then_reuse": false_evidence_signal("reuse_vs_reacquire"),
        "equivalent_probe_next_only": false_evidence_signal("identifying_probe"),
        "no_op_rebind": (noop["checks"]["replay_verified"] and not noop["passed"]
                         and noop["meaningful_share"] == 0
                         and not noop["checks"]["raw_invalid_mass"]),
        "sixfold_relabel": not cloned["passed"] and not cloned["checks"]["manifest_verified"],
        "no_clean_identifying_probe": (missing["checks"]["replay_verified"] and not missing["passed"]
                                      and not missing["checks"]["cell_signal"]
                                      and not missing["checks"]["parent_diversity"]),
        "raw_invalid_mass": (invalid["raw_invalid_mass_share"] == F(3, 10)
                             and invalid["meaningful_share"] == 0 and not invalid["passed"]
                             and not invalid["checks"]["raw_invalid_mass"]),
    }
    return {"passed": all(checks.values()), "checks": checks, "groups": len(specs),
            "informative_cells": genuine["informative_cells"],
            "meaningful_cells": genuine["meaningful_cells"],
            "meaningful_parents_by_cell": genuine["meaningful_parents_by_cell"],
            "raw_invalid_mass_share": genuine["raw_invalid_mass_share"]}
