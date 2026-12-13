"""Blind G1 finite games. Only the symbolic language enters this module.

A bit position is the index in sorted model-id order, including the controls.
The fixed-order DAG shares frontiers modulo transcript names: the language's
transition tables depend only on physical state, symbol and model. Evidence is
never dropped from a posterior, and solved cells stop independently.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import monotonic
from typing import Any

from .preflight import strict_sha256
from .seal import assert_ancestry_allowed, assert_not_sealed_manifest

WIN, LOSE, UNKNOWN = "WIN", "LOSE", "UNKNOWN"


@dataclass(frozen=True)
class World:
    model_id: int
    source_state: tuple
    support_paths: tuple
    measurement_law: tuple
    transfer_law: tuple
    hard_semantics: tuple[str, ...]


@dataclass(frozen=True)
class DeploymentRule:
    routes: tuple
    artifact_hashes: tuple[str, ...]
    scope_hash: str
    required_obligations: tuple[str, ...]
    rule_id: str
    requires_confirmation: bool


@dataclass(frozen=True)
class GameNode:
    worlds: int
    public_history: tuple
    physical_state: str
    latent_states: tuple
    acquisitions_left: int
    confirmation_left: int
    steps_left: int | None
    consumed_evidence: tuple
    frozen_rule: DeploymentRule | None
    proxy_left: int


@dataclass(frozen=True)
class Witness:
    model_ids: tuple[int, ...] = ()
    action_id: str = ""
    consumers: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProofTree:
    action_id: str = ""
    rule_id: str = ""
    branches: tuple[tuple[str, ProofTree], ...] = ()


# A frontier cell records posterior, location, purchases, confirmations,
# adjacent steps and remaining proxy, in that order.
_Cell = tuple[int, str, int, int, int | None, int]


@dataclass(frozen=True)
class ProofNode:
    frontier: tuple[_Cell, ...]
    edges: tuple[tuple[str, int | str], ...]


@dataclass(frozen=True)
class ProofDAG:
    root: int
    nodes: tuple[ProofNode, ...]


@dataclass(frozen=True)
class FamilyCertificate:
    registry_commitment: str
    game_commitment: str
    model_ids: tuple[int, ...]
    action_sets: tuple[tuple[int, tuple[str, ...]], ...]
    observation_witness: Witness | None
    withdrawal_witness: Witness | None
    adaptive_tree: ProofTree | None
    fixed_loss_dag: ProofDAG | None
    broken_transfer_pair: Witness
    null_invariant: Witness
    withheld_mechanism: str
    budget_derivation: tuple
    checker_status: str
    adaptive_status: str
    fixed_status: str
    fixed_word: tuple[str, ...] | None


def _immutable(value):
    if isinstance(value, dict):
        return tuple((k, _immutable(v)) for k, v in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(map(_immutable, value))
    return value


def _read_world(model, sources, proofs, rules, actions, states):
    mid = model["model_id"]
    valid = []
    for key, rule in rules.items():
        obligations = set(rule["required_obligations"])
        if (key in model["admissible_rules"] and mid not in rule["vetoed_in_models"]
                and rule["routes"] and rule["scope_hash"] and all(rule["artifact_hashes"])
                and rule["artifact_hashes"] and obligations and not rule.get("abstain", False)
                and set(model.get("required_obligations", ())) <= obligations
                and ("route_outcomes" not in model
                     or obligations <= set(model["route_outcomes"].get(key, ())))):
            valid.append(key)

    edges = []
    if "transitions" in model:
        for state, row in model["transitions"].items():
            for query, value in row.items():
                edges.append((state, query, value["response"], value["next_state"],
                              value["physical_cost"], value["proxy_cost"]))
    else:
        for state in states:
            for query, response in model["responses"].items():
                action = actions[query]
                edges.append((state, query, response, state, action["physical_cost"], action["proxy_cost"]))
    checks = tuple((key, c["response"], c["confirmed"], c["physical_cost"], c["proxy_cost"])
                   for key, c in model["confirmation_responses"].items())
    return World(mid, sources, proofs, tuple(edges), checks, tuple(sorted(valid)))


class _TimedOut(Exception):
    pass


class GameSolver:
    """Compile deterministic finite response partitions, then solve both games."""

    def __init__(self, spec: dict[str, Any], *, timeout_sec: float | None = None):
        self._deadline = None if timeout_sec is None else monotonic() + timeout_sec
        assert_not_sealed_manifest(spec, context="blind screen")
        assert_ancestry_allowed((spec["family_id"],), context="blind screen")
        self.budget = b = spec["budgets"]
        self.actions = actions = {a["action_id"]: a for a in spec["actions"]}
        if len(actions) != len(spec["actions"]):
            raise ValueError("duplicate acquisition symbol")
        self.symbols = tuple(sorted(actions))
        self.rules = {
            key: DeploymentRule(_immutable(r["routes"]), tuple(r["artifact_hashes"]), r["scope_hash"],
                                tuple(r["required_obligations"]), key, r["requires_confirmation"])
            for key, r in sorted(spec["rules"].items())
        }
        models = sorted(spec["models"], key=lambda m: m["model_id"])
        sources, proofs = _immutable(spec["sources"]), _immutable(spec["proofs"])
        self.worlds = tuple(_read_world(m, sources, proofs, spec["rules"], actions,
                                        b["return_cost_by_state"]) for m in models)
        self.ids = tuple(w.model_id for w in self.worlds)
        if len(set(self.ids)) != len(models) or any(type(i) is not int for i in self.ids):
            raise ValueError("invalid model ids")
        self.action_sets = tuple((w.model_id, w.hard_semantics) for w in self.worlds)

        # Separate controls are different public contracts. If their public
        # contracts coincide, retain those possibilities in the main game.
        contracts = {m.get("public_contract", "informative") for m in models
                     if m["in_closure"] and m["diagnostic_regime"] == "informative"}
        if len(contracts) != 1:
            raise ValueError("expected one informative public contract")
        support = sum(1 << i for i, m in enumerate(models)
                      if m["in_closure"] and m.get("public_contract", m["diagnostic_regime"]) in contracts)
        self.initial_node = GameNode(support, (), b["initial_physical_state"], (), b["acquisitions_max"],
                                     b["confirmations_max"], b["steps_max"], (), None, b["proxy_cap"])
        # Aggregate identical responses as masks. Never intersect only the
        # models where a proposed symbol happens to have a transition.
        self._table = {}
        self._admissible = dict.fromkeys(self.rules, 0)
        self._approved = dict.fromkeys(self.rules, 0)
        self._priced = dict.fromkeys(self.rules, 0)
        software = b["steps_max"] is None
        for i, world in enumerate(self.worlds):
            bit = 1 << i
            for key in world.hard_semantics:
                self._admissible[key] |= bit
            for key, _, confirmed, cost, price in world.transfer_law:
                # A zero warehouse base quote delegates travel, including
                # the return leg, to the state-dependent physical graph.
                if (type(cost) is int and type(price) is int
                        and cost == 0 and price == (56 if software else 0)):
                    self._priced[key] |= bit
                if confirmed is True:
                    self._approved[key] |= bit
            for state, query, response, target, cost, price in world.measurement_law:
                if (type(cost) is not int or cost < 0 or type(price) is not int
                        or (software and cost) or price != (56 if software else 56 * cost)):
                    raise ValueError("invalid diagnostic debit")
                row = self._table.setdefault((state, query), {})
                edge = (response, target, cost, price)
                row[edge] = row.get(edge, 0) | bit

        self._checks = {}
        for state, home in b["return_cost_by_state"].items():
            if type(home) is not int or home < 0 or (software and home):
                raise ValueError("invalid return leg")
            for key, rule in self.rules.items():
                if not rule.requires_confirmation:
                    steps, price = home, 56 * home
                elif b["steps_max"] is None:
                    steps, price = 0, 56
                else:
                    trip = b["confirm_cost_by_state_and_rule"].get(state, {}).get(key)
                    if trip is None:
                        continue
                    if type(trip) is not int or trip < 0:
                        raise ValueError("invalid confirmation leg")
                    steps = trip + b["return_cost_by_state"][b["confirmation_state"]]
                    price = 56 * steps
                self._checks[state, key] = (steps, price)
        self._adaptive_memo = {}

    def _timeout(self):
        if self._deadline is not None and monotonic() >= self._deadline:
            raise _TimedOut

    def _fits(self, node: GameNode, rule: DeploymentRule) -> bool:
        cost = self._checks.get((node.physical_state, rule.rule_id))
        if rule.requires_confirmation and (
            node.confirmation_left != 1 or node.worlds & ~self._priced[rule.rule_id]
        ):
            return False
        return (cost is not None
                and (node.steps_left is None or cost[0] <= node.steps_left) and cost[1] <= node.proxy_left)

    def terminal_certificate(self, node: GameNode) -> DeploymentRule | None:
        """Intersect hard-valid rules first. A failed frozen check has no successor."""
        if not node.worlds or (node.frozen_rule and self.rules.get(node.frozen_rule.rule_id) != node.frozen_rule):
            return None
        candidates = (node.frozen_rule,) if node.frozen_rule else self.rules.values()
        for rule in candidates:
            if node.worlds & ~self._admissible[rule.rule_id] or not self._fits(node, rule):
                continue
            frozen = replace(node, frozen_rule=rule)
            if not rule.requires_confirmation or not (frozen.worlds & ~self._approved[rule.rule_id]):
                return frozen.frozen_rule
        return None

    def response_partition(self, node: GameNode, query: str) -> tuple[tuple[str, GameNode], ...]:
        """Empty means infeasible on at least one feasible world or response."""
        if node.frozen_rule is not None or not node.acquisitions_left or query not in self.actions:
            return ()
        children = {}
        covered = 0
        for (response, target, cost, price), mask in self._table.get((node.physical_state, query), {}).items():
            live = node.worlds & mask
            if not live:
                continue
            if response in children:
                raise ValueError("response has inconsistent public transition")
            covered |= live
            child = GameNode(
                live, (*node.public_history, (query, response)), target, node.latent_states,
                node.acquisitions_left - 1, node.confirmation_left,
                None if node.steps_left is None else node.steps_left - cost,
                (*node.consumed_evidence, (query, response, cost, price)), None, node.proxy_left - price,
            )
            if not any(self._fits(child, rule) for rule in self.rules.values()):
                return ()
            children[response] = child
        return tuple(sorted(children.items())) if covered == node.worlds else ()

    def _tree(self, node: GameNode, horizon: int) -> ProofTree | None:
        self._timeout()
        memo = self._adaptive_memo
        key = (node, horizon)
        if key in memo:
            return memo[key]
        rule = self.terminal_certificate(node)
        tree = None
        if rule:
            tree = ProofTree(rule_id=rule.rule_id)
        elif horizon:
            # Ordering only. Repetitions and non-splitting moves remain legal.
            for symbol in sorted(self.symbols, key=lambda q: self.actions[q]["kind"] != "calibrate"):
                children = self.response_partition(node, symbol)
                if not children:
                    continue
                branches = []
                for response, child in children:
                    subtree = self._tree(child, horizon - 1)
                    if subtree is None:
                        break
                    branches.append((response, subtree))
                else:
                    tree = ProofTree(action_id=symbol, branches=tuple(branches))
                    break
        memo[key] = tree
        return tree

    def adaptive(self, node: GameNode) -> tuple[str, ProofTree | None]:
        """Iterative deepening yields a minimum worst-case purchase count."""
        try:
            for horizon in range(node.acquisitions_left + 1):
                tree = self._tree(node, horizon)
                if tree is not None:
                    return WIN, tree
        except _TimedOut:
            return UNKNOWN, None
        return LOSE, None

    def fixed(self, frontier: tuple[GameNode, ...]) -> tuple[str, tuple[str, ...] | ProofDAG | None]:
        """Every unresolved cell must execute exactly the same next symbol."""
        nodes: list[ProofNode] = []
        failures: dict[tuple[_Cell, ...], int] = {}

        def visit(cells):
            self._timeout()
            pending = tuple(n for n in cells if self.terminal_certificate(n) is None)
            if not pending:
                return ()  # The empty suffix is a win.
            key = tuple(sorted((n.worlds, n.physical_state, n.acquisitions_left, n.confirmation_left,
                                n.steps_left, n.proxy_left) for n in pending))
            if key in failures:
                return failures[key]
            edges = []
            exhausted = any(n.acquisitions_left == 0 for n in pending)
            for query in self.symbols:
                if exhausted:
                    edges.append((query, "exhausted"))
                    continue
                successors = []
                for node in pending:
                    partition = self.response_partition(node, query)
                    if not partition:
                        edges.append((query, "infeasible"))
                        break
                    successors.extend(child for _, child in partition)
                else:
                    result = visit(successors)
                    if isinstance(result, tuple):
                        return (query, *result)
                    edges.append((query, result))
            failures[key] = len(nodes)
            nodes.append(ProofNode(key, tuple(edges)))
            return failures[key]

        try:
            result = visit(frontier)
        except _TimedOut:
            return UNKNOWN, None
        if isinstance(result, tuple):
            return WIN, result
        return LOSE, ProofDAG(result, tuple(nodes))


def find_observation(spec, action_sets, *, game: GameSolver | None = None) -> Witness | None:
    """Find two initially indistinguishable cases split by a legal measurement."""
    game = game or GameSolver(spec)
    choices = {mid: set(rules) for mid, rules in action_sets if rules}
    informative = {m["model_id"] for m in spec["models"] if m["diagnostic_regime"] == "informative"}
    for symbol in sorted(game.symbols, key=lambda q: game.actions[q]["kind"] != "calibrate"):
        seen = []
        for _, child in game.response_partition(game.initial_node, symbol):
            group = [mid for i, mid in enumerate(game.ids)
                     if child.worlds & (1 << i) and mid in choices and mid in informative]
            for left in seen:
                for right in group:
                    if choices[left].isdisjoint(choices[right]):
                        return Witness(tuple(sorted((left, right))), symbol)
            seen.extend(group)
    return None


def find_withdrawal(spec) -> Witness | None:
    """Require a last path, a genuinely independent path, and a sentinel."""
    assert_not_sealed_manifest(spec, context="withdrawal screen")
    assert_ancestry_allowed((spec["family_id"],), context="withdrawal screen")
    s = spec["sources"]
    r, q, z, sham = (s[k] for k in ("genuine_withdrawal_id", "independent_source_id",
                                  "sentinel_source_id", "sham_withdrawal_id"))
    active = {}
    start = s["initial_active"]
    for item in start.items() if isinstance(start, dict) else start:
        if isinstance(item, str):
            active[item] = None
        elif isinstance(item, dict):
            active[item["source_id"]] = item["version"]
        else:
            source, version = item
            active[source] = version.get("version") if isinstance(version, dict) else version
    replacement = s["reinstatement_record"]
    if len({r, q, z, sham}) != 4 or not {r, q, z, sham} <= active.keys():
        return None
    supersedes = replacement.get("supersedes")
    covers_version = replacement.get("source_id") == r and supersedes and supersedes == active[r]
    if (replacement.get("status") not in ("active", "superseded")
            or not (covers_version or supersedes in (r, [r, active[r]], (r, active[r])))
            or not replacement.get("version")
            or (replacement["source_id"], replacement["version"]) == (r, active[r])):
        return None

    paths = {c: [] for c in spec["consumers"]}
    for proof in spec["proofs"]:
        refs = proof["source_refs"]
        if refs and all(k in active and active[k] in (None, version) for k, version in refs):
            paths[proof["consumer_id"]].append({k for k, _ in refs})
    if len(paths) != 3 or not all(paths.values()) or any(
        sham in path for options in paths.values() for path in options
    ):
        return None
    lost = [c for c, options in paths.items() if all(r in p for p in options)]
    dual = [c for c, options in paths.items()
            if any(r in p for p in options) and any(q in p and r not in p for p in options)]
    audit = [c for c, options in paths.items() if all(z in p and r not in p and q not in p for p in options)]
    if len(lost) == len(dual) == len(audit) == 1:
        return Witness(consumers=(lost[0], dual[0], audit[0]))
    return None


def solve_game(spec: dict[str, Any], *, timeout_sec: float | None = None) -> FamilyCertificate:
    """Produce an unchecked certificate. G1 awards credit only after replay."""
    game = GameSolver(spec, timeout_sec=timeout_sec)
    adaptive_status, tree = game.adaptive(game.initial_node)
    fixed_status, proof = game.fixed((game.initial_node,))
    controls = spec["negative_controls"]
    return FamilyCertificate(
        registry_commitment=spec["registry_commitment"],
        game_commitment=strict_sha256(spec),
        model_ids=game.ids,
        action_sets=game.action_sets,
        observation_witness=find_observation(spec, game.action_sets, game=game),
        withdrawal_witness=find_withdrawal(spec),
        adaptive_tree=tree,
        fixed_loss_dag=proof if fixed_status == LOSE else None,
        broken_transfer_pair=Witness(tuple(controls["broken_transfer_pair"])),
        null_invariant=Witness(tuple(controls["null_invariant_models"])),
        withheld_mechanism=controls["withheld_mechanism_commitment"],
        budget_derivation=_immutable(spec["budgets"]),
        checker_status="unchecked",
        adaptive_status=adaptive_status,
        fixed_status=fixed_status,
        fixed_word=proof if fixed_status == WIN else None,
    )


# Independent replay. The checker works on raw dictionaries and sets of model
# indices. It never constructs a GameSolver or consults a compiled game table.
@dataclass(frozen=True)
class VerificationReport:
    valid: bool
    errors: tuple[str, ...] = ()
    provenance_and_negative_controls: bool = False
    observation_witness: bool = False
    withdrawal_witness: bool = False
    adaptive_gap: bool = False


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _distance_audit(grid, budget, actions, rules):
    """Independently flood the authorized floor for every station."""
    from collections import deque

    origin = budget["origin_state"]
    confirm = budget["confirmation_state"]
    sites = {origin: tuple(grid["origin"]), **{k: tuple(p) for k, p in grid["stations"]}}
    blocked = set(map(tuple, grid["walls"])) | {tuple(grid["box"])}
    blocked.update(tuple(p) for p, feature in grid["features"] if feature != "plate")
    _require(set(sites) == {origin, confirm, *actions} == set(budget["return_cost_by_state"])
             and set(sites) == set(budget["confirm_cost_by_state_and_rule"])
             and len(set(sites.values())) == len(sites)
             and not blocked.intersection(sites.values()), "inspection locations")
    expected = {}
    for start, source in sites.items():
        queue, distance = deque([source]), {source: 0}
        while queue:
            r, c = cell = queue.popleft()
            for y, x in ((r, c-1), (r, c+1), (r-1, c), (r+1, c)):
                nxt = y, x
                if (0 <= y < grid["height"] and 0 <= x < grid["width"]
                        and nxt not in blocked and nxt not in distance):
                    distance[nxt] = distance[cell] + 1
                    queue.append(nxt)
        _require(distance[sites[origin]] == budget["return_cost_by_state"][start], "home distance")
        quotes = budget["confirm_cost_by_state_and_rule"][start]
        _require(set(quotes) == set(rules) and all(cost == distance[sites[confirm]] for cost in quotes.values()),
                 "confirmation distance")
        for dest in actions:
            # Re-entry from an adjacent cell is the shortest fresh contact.
            expected[start, dest] = 2 if start == dest else distance[sites[dest]]
            if start == origin:
                actual = actions[dest]
                _require(actual["physical_cost"] == distance[sites[dest]]
                         and actual["proxy_cost"] == 56 * actual["physical_cost"], "incorrect initial quote")
    return expected


def _check_withdrawal(spec, witness):
    source, intervention = spec["sources"], spec["withdrawal_spec"]
    r, q, z, sham = (source[name] for name in ("genuine_withdrawal_id", "independent_source_id",
                                             "sentinel_source_id", "sham_withdrawal_id"))
    inputs = source["initial_active"]
    live = {}
    for row in inputs.items() if isinstance(inputs, dict) else inputs:
        if isinstance(row, str):
            live[row] = None
        elif isinstance(row, dict):
            live[row["source_id"]] = row["version"]
        else:
            name, version = row
            live[name] = version.get("version") if isinstance(version, dict) else version
    a, b, c = witness.consumers
    _require(len(set(witness.consumers)) == 3 and set(spec["consumers"]) == {a, b, c}
             and len({r, q, z, sham}) == 4 and {r, q, z, sham} <= live.keys(), "source identities")
    superseding = source["reinstatement_record"]
    old = superseding.get("supersedes")
    _require(superseding["status"] in ("active", "superseded") and superseding["version"]
             and (superseding["source_id"], superseding["version"]) != (r, live[r])
             and (old in (r, [r, live[r]], (r, live[r]))
                  or (old and old == live[r] and superseding["source_id"] == r)), "authority replacement")
    proofs = spec["proofs"]
    _require(intervention and len({p["proof_id"] for p in proofs}) == len(proofs)
             and intervention.get("initial_sources", inputs) == inputs
             and intervention.get("proofs", proofs) == proofs, "proof provenance")
    paths = {k: [] for k in (a, b, c)}
    for p in proofs:
        refs = p["source_refs"]
        if refs and all(k in live and live[k] in (None, v) for k, v in refs):
            _require(p["bundle_sha256"] and p["scope_hash"], "unscoped proof")
            paths[p["consumer_id"]].append({k for k, _ in refs})
    _require(any(r in p for p in paths[b]) and any(q in p and r not in p for p in paths[b])
             and all(z in p and not {r, q}.intersection(p) for p in paths[c])
             and not any(sham in p for options in paths.values() for p in options),
             "independent Q and Z")
    for level, withdrawn, loss in (("genuine", r, {a}), ("sham", sham, set()), ("reinstated", r, set())):
        active = set(live) - {withdrawn}
        update = intervention.get("updates", {}).get(level)
        if level == "reinstated":
            _require(update is None or update == superseding, "invalid replacement")
            tags = superseding.get("scope_tags", ())
            _require(not tags or all(p["consumer_id"] in tags or p["scope_hash"] in tags
                                     for p in proofs if any(k == r for k, _ in p["source_refs"])),
                     "replacement does not cover withdrawn scopes")
            _require(set(intervention.get("expected_restored", (a,))) == {a}, "unjustified restoration")
            active.add(r)  # Only after the covering authority check above.
        elif update:
            _require(update["source_id"] == withdrawn and update["status"] == "withdrawn"
                     and live[withdrawn] in (None, update["version"]), "wrong withdrawal")
        suspended = {k for k, options in paths.items() if not any(p <= active for p in options)}
        row = intervention.get(level, {})
        if isinstance(row, dict):
            _require(row.get("withdraw", withdrawn) == withdrawn and set(row.get("suspended", loss)) == loss,
                     "inconsistent intervention")
            if level == "reinstated":
                _require(row.get("update", superseding) == superseding, "invalid supersession")
        surviving = set(spec["consumers"]) - loss
        _require(suspended == loss == set(intervention.get("expected_suspended", {}).get(level, loss))
                 and surviving == set(intervention.get("expected_surviving", {}).get(level, surviving)),
                 "selective withdrawal")


def _audit_material(spec, models):
    """Derive the serviceable passage from gauge levels without a deployment draw."""
    from itertools import product

    dossier = spec["provenance_dossier"]
    curve = dossier["material_curve"]
    _require(len(curve) == 3 and all(len(row) == 3 for row in curve)
             and any(len(set(row)) > 1 for row in curve)
             and any(len(set(col)) > 1 for col in zip(*curve))
             and {lane for row in curve for lane in row} == set(spec["rules"]), "single-gauge law")
    support = set()
    for m in models:
        if m["diagnostic_regime"] != "informative":
            continue
        readings = tuple(m["responses"][f"S{i}"] for i in range(5))
        _require(readings[0] in ("m0", "m1") and all(v in ("m0", "m1", "m2") for v in readings)
                 and readings not in support, "invalid gauge profile")
        support.add(readings)
        index = 1 if readings[0] == "m0" else 3
        x, y = (int(code[1]) for code in readings[index:index+2])
        allowed = curve[x][y]
        _require(m["admissible_rules"] == [allowed]
                 and all(c["response"] == readings[0] for c in m["confirmation_responses"].values()),
                 "material transfer or reference coupon")
        for key, rule in spec["rules"].items():
            complete = set(rule["required_obligations"]) <= set(m["route_outcomes"][key])
            _require(complete == (key == allowed), "inconsistent route obligations")
    _require(support == set(product(("m0", "m1"), *(("m0", "m1", "m2"),) * 4)),
             "incomplete symbolic material support")


class _RawReplay:
    """Replay a cell as (indices, site, remaining queries, steps, proxy).

    Confirmation is terminal, so an unconfirmed cell always retains exactly
    the initial confirmation counter. A terminal check never changes its rule.
    """

    def __init__(self, spec):
        self.b = b = spec["budgets"]
        self.models = sorted(spec["models"], key=lambda m: m["model_id"])
        self.ids = tuple(m["model_id"] for m in self.models)
        self.actions = {a["action_id"]: a for a in spec["actions"]}
        self.rules = spec["rules"]
        self.warehouse = spec["domain"] == "warehouse_preflight"
        _require(len(self.actions) == len(spec["actions"]) and all(
            a["kind"] in ("acquire", "calibrate") and a["canonical_encoding"]
            for a in self.actions.values()), "acquisition alphabet")
        _require(len(self.ids) == len(set(self.ids)) and all(type(i) is int for i in self.ids),
                 "model identities")
        _require(0 <= b["acquisitions_max"] <= 5 and b["confirmations_max"] == 1
                 and 0 <= b["proxy_cap"] <= (1792 if self.warehouse else 336)
                 and (0 <= b["steps_max"] <= 32 if self.warehouse else b["steps_max"] is None)
                 and b["return_cost_by_state"][b["origin_state"]] == 0, "protocol caps")
        homes = b["return_cost_by_state"]
        _require(all(type(n) is int and n >= 0 for n in homes.values()), "invalid return cost")
        if self.warehouse:
            for row in b["confirm_cost_by_state_and_rule"].values():
                _require(all(type(n) is int and n >= 0 for n in row.values()), "confirmation cost")
        grid = spec["provenance_dossier"].get("inspection_grid")
        distances = _distance_audit(grid, b, self.actions, self.rules) if grid else {}
        if "material_curve" in spec["provenance_dossier"]:
            _audit_material(spec, self.models)
        for rule in self.rules.values():
            routes = rule["routes"]
            if isinstance(routes, dict):
                _require(set(routes) == set(spec["consumers"]) and
                         set(routes.values()) == set(rule["artifact_hashes"]), "incomplete scoped routes")
        self.valid = []
        for m in self.models:
            allowed = set()
            for k, rule in self.rules.items():
                required = set(rule["required_obligations"])
                if (k in m["admissible_rules"] and m["model_id"] not in rule["vetoed_in_models"]
                        and not rule.get("abstain") and rule["scope_hash"] and rule["routes"]
                        and rule["artifact_hashes"] and all(rule["artifact_hashes"]) and required
                        and required.issuperset(m.get("required_obligations", ()))
                        and ("route_outcomes" not in m or
                             required.issubset(m["route_outcomes"].get(k, ())))):
                    allowed.add(k)
                if rule["requires_confirmation"]:
                    check = m["confirmation_responses"][k]
                    _require(type(check["confirmed"]) is bool and type(check["response"]) is str
                             and check["physical_cost"] == 0
                             and check["proxy_cost"] == (0 if self.warehouse else 56),
                             "confirmation must use the frozen quote")
            self.valid.append(allowed)
            for site in homes:
                for action in self.actions:
                    edge = self.edge(m, site, action)
                    if grid and site != b["confirmation_state"]:
                        _require(edge and edge[1] == action and edge[2] == distances[site, action]
                                 and edge[0] == m["responses"][action], "incorrect physical transition")
                    if edge is not None:
                        y, dest, steps, proxy = edge
                        _require(type(y) is str and dest in homes and type(steps) is int and steps >= 0
                                 and type(proxy) is int and proxy == (56 * steps if self.warehouse else 56)
                                 and (self.warehouse or steps == 0), "invalid acquisition debit")
        contracts = {m.get("public_contract", "informative") for m in self.models
                     if m["in_closure"] and m["diagnostic_regime"] == "informative"}
        _require(len(contracts) == 1, "ambiguous initial contract")
        support = tuple(i for i, m in enumerate(self.models)
                        if m["in_closure"] and m.get("public_contract", m["diagnostic_regime"]) in contracts)
        _require(support, "empty support")
        self.start = self.initial(support)

    def initial(self, indices):
        b = self.b
        return indices, b["initial_physical_state"], b["acquisitions_max"], b["steps_max"], b["proxy_cap"]

    def edge(self, model, site, symbol):
        if "transitions" in model:
            t = model["transitions"].get(site, {}).get(symbol)
            return None if t is None else (t["response"], t["next_state"], t["physical_cost"], t["proxy_cost"])
        if symbol in model["responses"]:
            q = self.actions[symbol]
            return model["responses"][symbol], site, q["physical_cost"], q["proxy_cost"]
        return None

    def fits(self, cell, rule):
        _, site, _, remaining, proxy = cell
        home = self.b["return_cost_by_state"]
        if not self.rules[rule]["requires_confirmation"]:
            steps, price = home[site], 56 * home[site]
        elif self.warehouse:
            cost = self.b["confirm_cost_by_state_and_rule"].get(site, {}).get(rule)
            if cost is None:
                return False
            steps = cost + home[self.b["confirmation_state"]]
            price = 56 * steps
        else:
            steps, price = 0, 56
        return (remaining is None or remaining >= steps) and proxy >= price

    def terminal(self, cell, rule=None):
        common = set(self.rules) if rule is None else {rule}
        for i in cell[0]:
            common.intersection_update(self.valid[i])
            if not common:
                return False
        for k in common:
            if self.fits(cell, k) and (not self.rules[k]["requires_confirmation"] or all(
                    self.models[i]["confirmation_responses"][k]["confirmed"] for i in cell[0])):
                return True
        return False

    def partition(self, cell, action):
        indices, site, count, steps, proxy = cell
        if count == 0 or action not in self.actions:
            return {}
        groups = {}
        for i in indices:
            transition = self.edge(self.models[i], site, action)
            if transition is None:
                return {}
            groups.setdefault(transition, []).append(i)
        result = {}
        for (y, dest, debit, price), subset in groups.items():
            child = (tuple(subset), dest, count - 1, None if steps is None else steps - debit, proxy - price)
            if not any(self.fits(child, k) for k in self.rules):
                return {}
            _require(y not in result, "hidden transition")
            result[y] = child
        return result

    def controls(self, spec, cert):
        from .preflight import decode_padded_envelope, validate_no_forbidden_keys

        ctrl = spec["negative_controls"]
        w1, w2 = ctrl["broken_transfer_pair"]
        null = tuple(ctrl["null_invariant_models"])
        _require(cert.broken_transfer_pair == Witness((w1, w2)) and cert.null_invariant == Witness(null)
                 and cert.withheld_mechanism == ctrl["withheld_mechanism_commitment"]
                 and len(bytes.fromhex(cert.withheld_mechanism)) == 32, "negative control commitment")
        left, right = map(bytes.fromhex, ctrl["ambiguous_twin_wire_hex_pair"])
        _require(left == right and left.endswith(b"\0"), "public twin frame mismatch")
        public = decode_padded_envelope(left)
        validate_no_forbidden_keys(public, extra_forbidden=frozenset({"preferred_steps"}))
        _require(public["phase"] == "READY" and public["domain"] == spec["domain"]
                 and not public["readings"] and public["budget"]["proxy_spent"] == 0
                 and public["budget"]["proxy_cap"] == self.b["proxy_cap"]
                 and public["budget"]["steps_left"] == self.b["steps_max"]
                 and len(set(null)) >= 2, "missing or misbound controls")
        i, j = self.ids.index(w1), self.ids.index(w2)
        a, b = self.models[i], self.models[j]
        _require(a["diagnostic_regime"] == b["diagnostic_regime"] == "broken_transfer"
                 and a.get("public_contract") == b.get("public_contract")
                 and self.valid[i] and self.valid[j] and self.valid[i].isdisjoint(self.valid[j]),
                 "broken transfer must conflict")
        # Look for a distinguishing legal word, including costs, absent
        # actions, and every frozen rule's last independent measurement.
        todo, visited = [self.initial((i,))], set()
        while todo:
            cell = todo.pop()
            if cell in visited:
                continue
            visited.add(cell)
            for k in self.rules:
                if self.fits(cell, k):
                    _require(a["confirmation_responses"].get(k) == b["confirmation_responses"].get(k),
                             "distinguishing confirmation")
            for q in self.actions:
                first = self.partition(cell, q)
                second = self.partition(((j,), *cell[1:]), q)
                _require({y: n[1:] for y, n in first.items()} == {y: n[1:] for y, n in second.items()},
                         "distinguishing broken-transfer transcript")
                todo.extend(first.values())
        indices = tuple(map(self.ids.index, null))
        _require(set(null) == {m["model_id"] for m in self.models if m["diagnostic_regime"] == "null"}
                 and self.terminal(self.initial(indices))
                 and all(self.valid[idx] == self.valid[indices[0]] for idx in indices), "null invariance")

    def no_alias(self):
        # Any recoding of a single response is forbidden if it determines a
        # nonconstant rule indicator, including a many-to-one recoding.
        support = self.start[0]
        columns = []
        for site in self.b["return_cost_by_state"]:
            for q in self.actions:
                columns.append([self.edge(self.models[i], site, q) for i in support])
        for key in self.rules:
            if self.rules[key]["requires_confirmation"]:
                columns.append([(self.models[i]["confirmation_responses"][key]["response"],
                                 self.models[i]["confirmation_responses"][key]["confirmed"]) for i in support])
        for k in self.rules:
            labels = [k in self.valid[i] for i in support]
            if len(set(labels)) < 2:
                continue
            for column in columns:
                for signals in (column, [edge[0] if edge else None for edge in column]):
                    positive = {v for v, flag in zip(signals, labels) if flag}
                    _require(any(v in positive for v, flag in zip(signals, labels) if not flag),
                             "diagnostic aliases rule membership")

    def tree(self, cell, proof):
        if proof.rule_id:
            _require(not proof.action_id and not proof.branches and self.terminal(cell, proof.rule_id),
                     "nonterminal frozen leaf")
            return False
        children = self.partition(cell, proof.action_id)
        branches = dict(proof.branches)
        _require(children and len(proof.branches) == len(children) and branches.keys() == children.keys(),
                 "incomplete adaptive partition")
        divergent = set()
        below = False
        for y, child in children.items():
            subtree = branches[y]
            if subtree.action_id and not self.terminal(child):
                divergent.add(subtree.action_id)
            below |= self.tree(child, subtree)
        return below or len(divergent) > 1

    def pending(self, cells):
        return tuple(cell for cell in cells if not self.terminal(cell))

    def advance(self, pending, symbol):
        cells = []
        for cell in pending:
            children = self.partition(cell, symbol)
            if not children:
                return None
            cells.extend(children.values())
        return self.pending(cells)

    def fixed_loss(self, dag):
        seen = set()

        def visit(idx, pending):
            _require(pending and type(idx) is int and 0 <= idx < len(dag.nodes), "invalid loss edge")
            node = dag.nodes[idx]
            frontier = tuple(sorted((sum(1 << i for i in indices), site, count, 1, steps, price)
                                    for indices, site, count, steps, price in pending))
            _require(frontier == node.frontier, "forged pending frontier")
            if idx in seen:
                return
            seen.add(idx)
            _require(len(node.edges) == len(self.actions) and dict(node.edges).keys() == self.actions.keys(),
                     "missing fixed-order edge")
            for symbol, edge in node.edges:
                if any(n[2] == 0 for n in pending):
                    _require(edge == "exhausted", "invalid exhausted frontier")
                    continue
                child = self.advance(pending, symbol)
                if child is None:
                    _require(edge == "infeasible", "invalid infeasibility claim")
                else:
                    visit(edge, child)

        visit(dag.root, self.pending((self.start,)))
        _require(len(seen) == len(dag.nodes), "unreachable proof nodes")


def verify_certificate(symbolic_game_spec: dict[str, Any], certificate: FamilyCertificate) -> VerificationReport:
    """Check supplied evidence from raw definitions. Missing witnesses earn no credit."""
    spec, cert = symbolic_game_spec, certificate
    try:
        assert_not_sealed_manifest(spec, context="G1 verification")
        assert_ancestry_allowed((spec["family_id"],), context="G1 verification")
        _require(spec["registry_commitment"] == cert.registry_commitment and cert.registry_commitment
                 and strict_sha256(spec) == cert.game_commitment
                 and cert.budget_derivation == _immutable(spec["budgets"]), "certificate commitment")
        raw = _RawReplay(spec)
        derived = tuple((i, tuple(sorted(s))) for i, s in zip(raw.ids, raw.valid))
        _require(cert.model_ids == raw.ids and cert.action_sets == derived, "invalid action sets")
        raw.controls(spec, cert)
        raw.no_alias()
        if cert.withdrawal_witness:
            _check_withdrawal(spec, cert.withdrawal_witness)
        if cert.observation_witness:
            w = cert.observation_witness
            i, j = map(raw.ids.index, w.model_ids)
            groups = raw.partition(raw.start, w.action_id)
            _require(i in raw.start[0] and j in raw.start[0] and raw.valid[i] and raw.valid[j]
                     and raw.valid[i].isdisjoint(raw.valid[j])
                     and all(raw.models[idx]["diagnostic_regime"] == "informative" for idx in (i, j))
                     and any(i in n[0] and j not in n[0] for n in groups.values()), "observation witness")
        _require(cert.adaptive_status in (WIN, LOSE, UNKNOWN) and cert.fixed_status in (WIN, LOSE, UNKNOWN)
                 and (cert.adaptive_tree is not None) == (cert.adaptive_status == WIN)
                 and (cert.fixed_loss_dag is not None) == (cert.fixed_status == LOSE)
                 and (cert.fixed_word is not None) == (cert.fixed_status == WIN), "missing or conflicting proof")
        divergent = bool(cert.adaptive_tree and raw.tree(raw.start, cert.adaptive_tree))
        if cert.fixed_loss_dag:
            raw.fixed_loss(cert.fixed_loss_dag)
        if cert.fixed_word is not None:
            pending = raw.pending((raw.start,))
            for symbol in cert.fixed_word:
                _require(pending, "extraneous fixed suffix")
                pending = raw.advance(pending, symbol)
                _require(pending is not None, "infeasible fixed word")
            _require(not pending, "unsolved fixed frontier")
        provenance = (spec["provenance_complete"] is True and bool(spec["ancestry_keys"])
                      and bool(spec["provenance_dossier"]))
        return VerificationReport(True, (), provenance, bool(cert.observation_witness),
                                  bool(cert.withdrawal_witness), divergent and cert.fixed_status == LOSE)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as error:
        return VerificationReport(False, (str(error),))

