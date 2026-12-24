"""Closed-menu v2 actor interface and matched, TRAIN-only supervision."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, replace
from fractions import Fraction as F

from ._g1_contracts import unit_program
from ._g1_dynamics import dynamics_program
from ._g1_policy import _commit_cost
from ._g1_public import _GRAMMAR, PublicEpisodeState, TokenBudgetError, encode_turn, serialize_episode_prompt
from .g1_data import (
    ForkPairRecord, GlobalForkBudget, LiveCounterfactualForkReplay, _contrast, _plain,
    _student_probes, _train, canonical_semantic_signature, dev_families, training_families,
)
from .g1_env import PublicReferenceSolver, make_episode
from .kernel import BudgetExceeded
from .manifest import SplitCustodyError
from .types import (
    ActionVerb as V, CommitVector, EpisodeState, WireAction, _unique, format_wire_action,
    parse_wire_actions,
)


PROTOCOLS = ("legacy", "closed_menu_v2")
WIRE_TEMPLATES = """<probe>{"query":{"name":"<handle>","arguments":{}}}</probe>
<route_tree>{"target_id":"<node>"}</route_tree>
<refute>{"target_id":"<node>","witness":{"version":1,...}}</refute>
<aufhebung_lift>{"target_id":"<node>","mode":"patch"|"schema_lift","artifact":...}</aufhebung_lift>
<commit>{"deliveries":[{"obligation_id":"<id>","target_id":"<node>","value":<val>},...]}</commit>
<abstain>{}</abstain>"""
_WIRE = " then ONE strict XML wire tag (no prose, no markdown):\n" + WIRE_TEMPLATES
_TREE = "Output ONLY optional <calc>...</calc>" + _WIRE
_LINEAR = "Output ONLY brief <reason>...</reason>" + _WIRE
INSTRUCTIONS = {
    "hegel_o2o": _TREE, "frozen_hegel_tree": _TREE,
    "hegel_o2o_no_lift": _TREE, "hegel_o2o_no_quarantine": _TREE,
    "base_cot": _LINEAR, "standard_r1": _LINEAR,
    "flat_memory": 'Output ONLY optional <calc>...</calc>, then '
                   '<mem>{"op":"ADD"|"UPDATE"|"DELETE"|"NOOP",...}</mem>,' + _WIRE,
}
_INVALID = (None, "", False)


def closed_menu_prompt(arm, prompt):
    """Replace the generic wire grammar only in the v2 actor view."""
    return INSTRUCTIONS[arm] + "\n" + prompt.replace(_GRAMMAR + "\n", "", 1)


def _memory_suffix(text):
    """Find the real close even for bad JSON. Never split inside a quoted string."""
    from ._g1_rivals import _check_op

    body = text.removeprefix("<mem>")
    for match in re.finditer(r'"(?:\\.|[^"\\])*"|"|</mem>|<', body):
        if match[0] == "</mem>":
            try:
                op = json.loads(body[:match.start()], object_pairs_hook=_unique)
                _check_op(op)
            except (ValueError, RecursionError):
                op = None
            return op, body[match.end():]
        if match[0] in ('"', '<'):
            break
    return None, ""


def parse_closed_menu_v2_output(arm: str, raw: str) -> tuple[dict | None, str, bool]:
    """Return the memory operation, strict executable wire and envelope validity.

    A broken envelope has no executable suffix. A delimited but invalid memory
    operation is the sole exception. Its action remains independently scoreable.
    """
    if arm not in INSTRUCTIONS and arm not in ("reference", "live_scheduler"):
        raise ValueError("Unknown closed-menu arm")
    if not isinstance(raw, str) or re.search(r"[\ud800-\udfff]", raw):
        return _INVALID
    wire = raw.strip()
    tag = "reason" if arm in ("standard_r1", "base_cot") else "calc"
    if arm in INSTRUCTIONS and wire.startswith(f"<{tag}>"):
        body, close, wire = wire[len(tag)+2:].partition(f"</{tag}>")
        wire = wire.lstrip()
        # Permit the arithmetic field rank<2, but no nested markup.
        if not close or not body.strip() or re.search(r"<\s*[/a-zA-Z_!?]", body):
            return _INVALID
    op = None
    if arm == "flat_memory":
        if not wire.startswith("<mem>"):
            return _INVALID
        op, wire = _memory_suffix(wire)
        wire = wire.lstrip()
    if not wire.startswith("<") or len(wire.encode("utf-8")) > 384:
        return _INVALID
    try:
        _, = parse_wire_actions(wire)
    except ValueError:
        if not wire.startswith("<aufhebung_lift>"):
            return _INVALID
        try:
            action, = parse_wire_actions(wire, allow_short_schema=True)
            wire = format_wire_action(action, compact=True)
            if len(wire.encode("utf-8")) > 384:
                return _INVALID
        except ValueError:
            return _INVALID
    return op, wire, arm != "flat_memory" or op is not None


def _require(ok, detail):
    # These checks protect training labels even under python -O.
    if not ok:
        raise ValueError(detail)


def _deliveries(state, action, values, *, value_types=(int,)):
    _require(isinstance(action.payload, CommitVector), "Expected a complete delivery vector")
    expected = {(o.target_handle, o.obligation_id): values[o.obligation_id] for o in state.obligations}
    entries = action.payload.entries
    actual = {(handle, d.obligation_id): d.value for handle, d in entries}
    # Python equality alone treats False, 0 and Fraction(0) as interchangeable.
    _require(len(entries) == len(expected) and actual == expected
             and all(type(value) in value_types for value in actual.values()),
             "Inconsistent teacher deliveries")


def _quotient(base, divisor):
    q = base // divisor
    _require(q * divisor <= base < (q + 1) * divisor, "Invalid D1 floor quotient")
    return q


def _d1_fields(state, action):
    p = state.nominal
    quotes = [(q.inputs, state.observed(q)) for q in state.probes
              if q.kind == "quote" and q.inputs and state.observed(q) is not None]
    _require(bool(quotes), "D1 needs a paid nonzero quote")
    _require(all(type(q) is int and type(obs) is int for q, obs in quotes), "Expected integer D1 quotes")
    amount, y = quotes[0]
    scale = y // amount
    _require(all(scale * q == obs for q, obs in quotes), "Nonintegral or inconsistent unit scale")
    if action.verb != V.COMMIT:
        target = state.targets["primary"]
        _require(action.target_id == target, "Wrong D1 repair target")
        if action.verb == V.REFUTE:
            versions = [n.version for n in state.frontier if n.handle == target]
            _require(versions and type(versions[0]) is int
                     and all(type(v) is int for v in action.payload.values())
                     and action.payload == dict(amount=amount, observed=y, version=versions[0]),
                     "Inconsistent D1 live witness")
        else:
            program = unit_program(p["legacy_unit"], p["shifted_unit"], scale)
            _require(action.payload.mode == "schema_lift"
                     and action.payload.artifact.to_dict() == program.to_dict(),
                     "Invalid D1 unit program")
        return f"s={scale} q={amount} y={y}"

    _require(all(type(p[k]) is int for k in ("audit_mod", "disc_div", "tax_div", "credit_div"))
             and all(type(o.query) is int for o in state.obligations), "Expected integer D1 inputs")
    fields, values = [f"q={amount} y={y} s={scale}"], {}
    for client in sorted(state.obligations, key=lambda o: o.obligation_id):
        name = client.obligation_id
        if client.sentinel:
            values[name] = client.query % p["audit_mod"]
            fields.append(f"A={client.query}%{p['audit_mod']}={values[name]}")
            continue
        gross = client.query * scale
        discount = _quotient(gross, p["disc_div"])
        subtotal = gross - discount
        tax = _quotient(subtotal, p["tax_div"])
        taxed = subtotal + tax
        credit = _quotient(taxed, p["credit_div"])
        net = taxed - credit
        values[name] = -net if name == "return" else net
        chain = gross, discount, subtotal, tax, taxed, credit, values[name]
        fields.append(name[0].upper() + "=" + ",".join(map(str, chain)))
    _deliveries(state, action, values)
    return " ".join(fields)


def _frac_str(v):
    return f"{v.numerator}" if v.denominator == 1 else f"{v.numerator}/{v.denominator}"


def _frac_diff(a: F, b: F) -> str:
    result = _frac_str(a - b)
    if a.denominator == b.denominator == 1:
        return result
    d = math.lcm(a.denominator, b.denominator)
    return f"{int(a * d)}/{d}-{int(b * d)}/{d}={result}"


def _frac_sum(a: F, b: F) -> str:
    if b == 0:
        return _frac_str(a)
    result = _frac_str(a + b)
    if a.denominator == b.denominator == 1:
        return result
    d = math.lcm(a.denominator, b.denominator)
    return f"{int(a * d)}/{d}{int(b * d):+d}/{d}={result}"


def _d3_fields(state, action):
    alpha, gamma = state.nominal["alpha"], state.nominal["gamma"]
    _require(type(alpha) in (int, F) and type(gamma) in (int, F), "Expected exact D3 coefficients")

    def terms(prev, x, a):
        _require(all(type(v) in (int, F) for v in (prev, x, a)), "Expected exact D3 inputs")
        ax2 = alpha * x * x
        ga = gamma * a
        nom = ax2 + ga
        return x - prev, nom, f"ax2={_frac_str(ax2)},ga={_frac_str(ga)},nom={_frac_str(nom)}"

    fields, residuals = [], {}
    for receipt in state.receipts:
        if receipt.verb is not V.PROBE or not receipt.accepted:
            continue
        prev, x, a, y = receipt.value  # Applied inputs can differ from the requested trial.
        _require(type(y) in (int, F), "Expected an exact D3 readout")
        dx, nom, calculation = terms(prev, x, a)
        r = y - nom
        _require(residuals.setdefault(dx, r) == r, "Inconsistent D3 repeated lag")
        fields.append(f"t{len(fields) + 1}:dx={_frac_str(dx)},{calculation},r={_frac_diff(y, nom)}")

    if len(residuals) >= 2:
        (dx1, r1), (dx2, r2) = list(residuals.items())[:2]
        dr, ddx = r1 - r2, dx1 - dx2
        beta = F(dr, ddx)
        bias = r1 - beta * dx1
        fields.append(f"dr={_frac_str(dr)} ddx={_frac_str(ddx)} beta={_frac_str(beta)} bias={_frac_str(bias)}")
    elif any(dx and r == 0 for dx, r in residuals.items()):
        # Only the current mutually exclusive fault model permits this early stop.
        beta = bias = F(0)
        fields.append("nominal beta=0 bias=0")
    else:
        _require(action.verb is V.ABSTAIN, "Rank-deficient D3 repair or commit")
        fields.append("rank<2")
        return " ".join(fields)
    _require(beta * bias == 0 and all(beta * dx + bias == r for dx, r in residuals.items()),
             "Inconsistent D3 fit")
    if action.verb is V.AUFHEBUNG_LIFT:
        if beta:
            _require(action.target_id == state.targets["law"] and action.payload.mode == "schema_lift"
                     and action.payload.artifact == dynamics_program(alpha, gamma, beta),
                     "Wrong D3 transition program")
        else:
            _require(bias and action.target_id == state.targets["sensor"] and action.payload.mode == "patch"
                     and type(action.payload.artifact) in (int, F)
                     and action.payload.artifact == bias, "Wrong D3 sensor offset")
        return " ".join(fields)

    _require(action.verb is V.COMMIT, "Unexpected abstention on solvable D3 state")
    values = {}
    for client in sorted(state.obligations, key=lambda o: o.obligation_id):
        name = client.obligation_id
        dx, nom, calculation = terms(*client.query)
        if client.sentinel:
            adj = 0
        else:
            adj = beta * dx + bias
            calculation = f"dx={_frac_str(dx)},{calculation},adj={_frac_str(adj)}"
        fields.append(f"{name}:{calculation},v={_frac_sum(nom, adj)}")
        values[name] = nom + adj
    _deliveries(state, action, values, value_types=(int, F))
    return " ".join(fields)


def compute_calc_fields(state: PublicEpisodeState, action: WireAction) -> str | None:
    """Derive and verify a TRAIN label from public receipts and the proposed action alone."""
    if type(state) is not PublicEpisodeState or type(action) is not WireAction:
        raise TypeError("Expected a public episode state and a typed wire action")
    if state.probes[0].kind == "bit":
        bits = {q.inputs[1]: state.observed(q) for q in state.probes if state.observed(q) is not None}
        weights = {o.query[1]: o.weight for o in state.obligations if o.query[0] == "bit"}
        _require(all(type(q.inputs[1]) is int for q in state.probes)
                 and all(type(i) is int for i in weights)
                 and all(type(bit) is int for bit in bits.values()), "Expected integer bit inputs")
        if not bits and action.verb == V.PROBE and weights.keys() == {0, 1}:
            high = max(weights, key=weights.get)
            _require(any(q.inputs[1] == high and q.action() == action for q in state.probes),
                     "Demand demonstration must buy the high-weight bit first")
            return f"w0={weights[0]} w1={weights[1]} pick={high}"
        if action.verb == V.COMMIT and not weights and bits.keys() == {0, 1}:
            parity = bits[0] ^ bits[1]
            _deliveries(state, action, {"parity": parity})
            return f"b0={bits[0]} b1={bits[1]} xor={parity}"
        if action.verb == V.COMMIT and weights.keys() == {0, 1} and len(bits) == 1:
            # The reference fills the unobserved bit with the public tie-break value zero.
            bit, value = next(iter(bits.items()))
            _require(bit in weights and value in (0, 1), "Invalid demand observation")
            _deliveries(state, action, {o.obligation_id: bits.get(o.query[1], 0)
                                        for o in state.obligations})
            return f"B={state.remaining_budget} obs={bit}:{value} commit"
        if action.verb == V.COMMIT:
            _require(isinstance(action.payload, CommitVector)
                     and all(type(d.value) is int for _, d in action.payload.entries),
                     "Expected integer bit deliveries")
    elif state.domain == "D1" and action.verb in (V.COMMIT, V.REFUTE, V.AUFHEBUNG_LIFT):
        return _d1_fields(state, action)
    elif state.domain == "D3" and action.verb in (V.COMMIT, V.AUFHEBUNG_LIFT, V.ABSTAIN):
        return _d3_fields(state, action)
    return None


@dataclass(frozen=True)
class PublicStep:
    state: PublicEpisodeState
    action: WireAction


@dataclass(frozen=True)
class SharedDecision:
    prefix: tuple[PublicStep, ...]
    state: PublicEpisodeState
    action: WireAction
    calc_fields: str | None
    lineage_parent_id: str
    source_kind: str
    domain: str
    regime: str


def _step(episode, state, action):
    episode.step_wire(format_wire_action(action, compact=True))
    _require(not episode.exec_errors, "Cannot supervise an invalid trajectory")
    return PublicStep(state, action)


def _trajectory(spec, source):
    """Replay the entire public path, including any masked student action."""
    _train(spec)
    episode = make_episode(spec)
    solver = PublicReferenceSolver()
    prefix = []
    if source == "recovery":
        initial = episode.public_state()
        prefix.append(_step(episode, initial, _student_probes(initial)))
    decisions = []
    while episode.kernel.state == EpisodeState.ACTIVE:
        _require(len(prefix) < 12, "Incomplete teacher trajectory")
        state = episode.public_state()
        action = solver.choose(state)
        fields = compute_calc_fields(state, action)
        decisions.append(SharedDecision(tuple(prefix), state, action, fields, spec.parent_id,
                                        source, spec.domain, spec.regime))
        prefix.append(_step(episode, state, action))
        if source == "demand_swap":
            break
    return decisions


def _hash_key(*items):
    return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode()).digest()


def shared_dataset_sha256(decisions):
    """Hash the ordered, pre-render public records, including their complete typed paths."""
    digest = hashlib.sha256()
    for decision in decisions:
        # _plain canonicalizes rationals and actions. Exposed handles form a set.
        data = json.dumps(_plain(decision), default=sorted, sort_keys=True,
                          allow_nan=False, separators=(",", ":"))
        digest.update(data.encode() + b"\n")
    return digest.hexdigest()


def _fresh_paths(spec, reference, dev_signatures):
    """Draw disjoint public paths from one deterministic seed stream per TRAIN parent."""
    def handles(rows):
        return {h for row in rows for h in (
            *row.state.exposed, *row.state.targets.values(), *row.state.route_costs,
            *(q.handle for q in row.state.probes), *(n.handle for n in row.state.frontier),
            *(n.parent for n in row.state.frontier if n.parent != "-"))}

    used = handles(reference)
    for attempt in range(64):
        seed = int.from_bytes(_hash_key("closed_menu_v2", spec.parent_id, "alias", attempt), "big")
        if seed == spec.alias_seed:
            continue
        fresh = replace(spec, alias_seed=seed)
        _check_collision(fresh, dev_signatures)
        rows = _trajectory(fresh, "fresh_alias_" + spec.domain)
        current = handles(rows)
        if used.isdisjoint(current):
            _require([r.action.verb for r in rows] == [r.action.verb for r in reference],
                     "Changing aliases changed the reference path")
            used.update(current)
            yield rows
    raise ValueError("Could not generate fresh disjoint public aliases")


def _check_collision(spec, dev_signatures):
    _train(spec)
    if canonical_semantic_signature(spec) in dev_signatures:
        raise SplitCustodyError("TRAIN augmentation collides with a DEV family")


def _alias_slice(references, aliases, domain, quotas, *, regimes=()):
    candidates = [r for parent in aliases for r in references[parent]
                  if r.domain == domain and (not regimes or r.regime in regimes)]
    selected = []
    for verb, mode, target in quotas:
        rows = [r for r in candidates if r.action.verb == verb and
                (mode is None or r.action.payload.mode == mode)]
        rows.sort(key=lambda r: _hash_key(r.lineage_parent_id, len(r.prefix)))
        selected.extend(rows[:target])
    fresh = {}
    for row in selected:
        parent = row.lineage_parent_id
        if parent not in fresh:
            fresh[parent] = next(aliases[parent])
        yield fresh[parent][len(row.prefix)]


def build_option_a_shared_decisions(manifest) -> tuple[tuple[SharedDecision, ...], str]:
    """Freeze once before arm-specific projection. DEV contributes exclusion hashes only."""
    from .g1_eval import _binding_views, _demand_values, _swap_demand

    specs = training_families(manifest)
    if not specs:
        raise SplitCustodyError("Closed-menu training requires TRAIN parents")
    dev_signatures = {canonical_semantic_signature(s) for s in dev_families(manifest)}
    references = {s.parent_id: _trajectory(s, "reference") for s in specs}
    rows = [r for path in references.values() for r in path]
    for spec in specs:
        rows.extend(_trajectory(spec, "recovery"))
    demand = [s for s in specs if s.regime == "demand_twin"]
    for spec in demand:
        swapped = _swap_demand(spec)
        _check_collision(swapped, dev_signatures)
        rows.extend(_trajectory(swapped, "demand_swap"))
    for spec in demand:
        for view in _binding_views(spec):
            _check_collision(view, dev_signatures)
            probe, commit = _trajectory(view, "binding_demand")
            high = max(probe.state.obligations, key=lambda o: o.weight).query[1]
            _require(_demand_values(probe.state)[1] == (high,), "Nonunique binding demand optimum")
            _require(probe.action.verb is V.PROBE and commit.action.verb is V.COMMIT
                     and commit.state.remaining_budget == _commit_cost(commit.state),
                     "Binding demand must reserve the final delivery bill")
            rows.extend((probe, commit))

    aliases = {s.parent_id: _fresh_paths(s, references[s.parent_id], dev_signatures)
               for s in specs if not s.regime.endswith("_twin")}
    rows.extend(_alias_slice(references, aliases, "D1", (
        (V.COMMIT, None, 206), (V.REFUTE, None, 67), (V.AUFHEBUNG_LIFT, "schema_lift", 67))))
    rows.extend(_alias_slice(references, aliases, "D1", (
        (V.COMMIT, None, 60), (V.REFUTE, None, 50), (V.AUFHEBUNG_LIFT, "schema_lift", 50)),
        regimes=("shift_primary",)))
    for _ in range(2):
        rows.extend(_alias_slice(references, aliases, "D3", (
            (V.COMMIT, None, 171), (V.AUFHEBUNG_LIFT, "schema_lift", 57),
            (V.AUFHEBUNG_LIFT, "patch", 57), (V.ABSTAIN, None, 55))))
    rows.extend(_alias_slice(references, aliases, "D2", (
        (V.REFUTE, None, 60), (V.AUFHEBUNG_LIFT, None, 60), (V.COMMIT, None, 40)),
        regimes=("shift_sort", "shift_both")))
    if manifest.seed == 0 and len(specs) == 1024:
        _require(len(rows) == 9216, "Canonical TRAIN release must yield 9,216 CE rows")
    return tuple(rows), shared_dataset_sha256(rows)


@dataclass(frozen=True)
class SharedPreference(ForkPairRecord):
    prefix: tuple[PublicStep, ...]
    state: PublicEpisodeState


def _design_candidates(manifest):
    specs = training_families(manifest)
    for spec in specs:
        _train(spec)

    def group(*regimes):
        return [s for s in specs if s.regime in regimes]

    yield from group("shift_primary")[:64]
    # Exhaust the scarce costly stable-sort cases first. A poly-only patch
    # remains worthwhile at high lambda, so it must not displace these cases.
    shifted = group("shift_sort", "shift_both", "shift_poly")
    low = [s for s in shifted if s.lambda_c <= F(20, 27)]
    high = sorted((s for s in shifted if s.lambda_c > F(20, 27)),
                  key=lambda s: s.regime == "shift_poly")
    for i in range(min(96, len(shifted))):
        side = high if i % 2 else low
        if not side:
            side = low or high
        yield side.pop(0)
    yield from group("mechanism")[:48]
    yield from group("sensor_shift")[:48]


def option_a_design_b_attempts(manifest):
    return sum(1 for _ in _design_candidates(manifest))


def build_option_a_design_b(manifest, *, tokenizer=None) -> tuple[SharedPreference, ...]:
    """Preselect the whole ledger before any forks. Failures never free up slots."""
    budget = GlobalForkBudget()
    pairs = []
    for spec in _design_candidates(manifest):
        episode = make_episode(spec)
        prefix = []

        def record(host, action):
            prefix.append(PublicStep(host.public_state(), action))
            return host.step_wire(format_wire_action(action, compact=True))

        try:
            plan = _contrast(episode, "repair_vs_commit", step=record)
            state = episode.public_state()
            if (not plan or episode.exec_errors or
                    any(o.target_handle not in state.exposed for o in state.obligations)):
                continue
            with LiveCounterfactualForkReplay(episode, budget=budget, tokenizer=tokenizer) as replay:
                pair = replay.fork(*plan, contrast="repair_vs_commit")
        except BudgetExceeded:
            continue
        if not pair.delta or pair.preferred_action != PublicReferenceSolver().choose(state):
            continue
        pairs.append(SharedPreference(**vars(pair), prefix=tuple(prefix), state=state))
    return tuple(pairs)


def _encode_choices(arm, messages, actions, fields, op, tokenizer):
    """Use the same reasoning and memory envelope on both sides of a preference."""
    tag = "reason" if arm == "standard_r1" else "calc"
    calculation = f"<{tag}>{fields}</{tag}>" if fields else ""
    schema = any(a.verb == V.AUFHEBUNG_LIFT and a.payload.mode == "schema_lift" for a in actions)
    short = False
    while True:
        envelope = calculation
        if op is not None:
            envelope += "<mem>" + json.dumps(op, separators=(",", ":")) + "</mem>"
        actors = []
        try:
            for action in actions:
                response = envelope + format_wire_action(action, compact=True, short_schema=short)
                prefix, actor = encode_turn(tokenizer, messages, response)
                parsed, wire, valid = parse_closed_menu_v2_output(arm, response)
                _require(valid and parsed == op and len(wire.encode("utf-8")) <= 384
                         and parse_wire_actions(wire) == (action,), "Teacher wire did not round-trip")
                actors.append(actor)
            return prefix, actors, op
        except TokenBudgetError:
            if schema and not short:
                short = True
            elif schema and op is not None and op["op"] != "NOOP":
                # A byte tokenizer may need both short operators and a smaller
                # memory operation. Preserve the calculation and the entire AST.
                op = {"op": "NOOP"}
            else:
                raise


def render_option_a_examples(decisions, design_b_pairs, arm, *, tokenizer, memory_bank=None):
    """Render matched CE and preference-only records. Never mutate the offline bank."""
    from ._g1_rivals import FlatMemoryBank, _memory_op, _rival_view
    from .train_sft import SFTExample

    if arm not in ("hegel_o2o", "flat_memory", "standard_r1"):
        raise ValueError("Expected a learned arm")
    bank = None
    if arm == "flat_memory":
        bank = memory_bank if memory_bank is not None else FlatMemoryBank()
    previous_path = ()
    current = None

    def render(state, actions, fields):
        if arm == "hegel_o2o":
            prompt = closed_menu_prompt(arm, serialize_episode_prompt(state, tokenizer))
            messages, visible = [dict(role="user", content=prompt)], ()
        else:
            messages, visible = _rival_view(arm, state, tokenizer, current, 4, protocol="closed_menu_v2")
        op = _memory_op(state, visible) if current is not None else None
        truncated = min(4, len(current.entries)) - len(visible) if current is not None else 0
        prefix, actors, op = _encode_choices(arm, messages, actions, fields, op, tokenizer)
        if op is not None:
            current.apply_op(op, turn=len(state.receipts), domain=state.domain)
        return SFTExample(prefix, actors[0], rejected_ids=actors[1] if len(actors) > 1 else (),
                          preference_only=len(actors) > 1, retrieval_truncations=truncated)

    def restore(prefix):
        nonlocal current
        if bank is None:
            return
        if prefix and previous_path == prefix:
            return  # Consecutive decisions on the same public path.
        current = bank.clone()
        for step in prefix:
            # The masked first student turn may choose the low-weight bit.
            # Its memory operation is always NOOP and it supplies no teacher fields.
            fields = compute_calc_fields(step.state, step.action) if step.state.receipts else None
            render(step.state, (step.action,), fields)

    examples = []
    for row in decisions:
        restore(row.prefix)
        examples.append(render(row.state, (row.action,), row.calc_fields))
        previous_path = (*row.prefix, PublicStep(row.state, row.action))
    for pair in design_b_pairs:
        previous_path = ()
        restore(pair.prefix)
        # Condition on the paid localization proof for *both* first actions.
        # The preference gradient should discriminate the decision itself.
        fields = compute_calc_fields(pair.state, pair.left_action)
        compute_calc_fields(pair.state, pair.right_action)
        actions = pair.left_action, pair.right_action
        examples.append(render(pair.state, actions if pair.delta > 0 else actions[::-1], fields))
    return examples
