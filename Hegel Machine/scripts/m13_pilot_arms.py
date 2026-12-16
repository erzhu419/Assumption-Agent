"""Paired development worlds and one shared typed executor for the four M13 arms."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
import json
from math import fsum, isclose
from random import Random

from hegel_machine.cognition.m11_contracts import canonical_json_hash
from hegel_machine.cognition.m13_contracts import (
    MAX_EXPRESSION_CHARS, AssetRetentionStatus, ContractLifecycle, DecoderContract, IndependentTrialLedger,
    MeasurementReceipt, ObservationContract, PolicyContract, TransportPermission,
)
from hegel_machine.cognition.m13_credit import (
    AssetKey, EconomicEntry, M13CreditLedger, Payoff, StructuralBits, compute_four_world_attribution,
)
from hegel_machine.cognition.m13_policy_fit import EmpiricalPolicyFitter, TransitionRecord
from hegel_machine.cognition.m13_transport import (
    Binding, M13DependencyBlanket, M13TransportRegistry, ResponseSignature,
)
from m13_llm_bridge import Bridge, INPUT_CAP
from m13_pilot_environments import (
    CoupledStorageEnv, DeadlineQueueEnv, HORIZON, LinearChannelInstrument, READ_COST,
)

STREAMS = tuple(f"h2d_dev_{i:02d}" for i in range(1, 9))
ARMS = ("F_00", "H_10", "F_01", "G_11")
P, Q = "storage_2tank_h3", "queue_2lane_h3"
WORLDS = {P: CoupledStorageEnv, Q: DeadlineQueueEnv}
EPISODES = 3
CALL_COST = 0.20
TOL = 1e-8
INPUTS = {"step": "index", "total": "quantity", "previous": "action", "reward": "utility"}
ROLES = {"balance": "fraction"}
PROPOSED, VALIDATED = ContractLifecycle.PROPOSED, ContractLifecycle.VALIDATED
METRICS = ("U", "C", "G", "C_tok", "N_LLM", "N_read")
PARTS = {"source": ("1", "2", "3"), "valid_target": ("4v",), "broken_target": ("4b",),
         "valid_return": ("5v",), "broken_return": ("5b",)}


@dataclass
class Stream:
    """Private exogenous generator. A continuation copies its next seed, even across arms."""

    name: str

    def __post_init__(self):
        i = STREAMS.index(self.name) + 1
        self.odd = bool(i % 2)
        self.rng = Random(self.name)
        sign = self.rng.choice((-1, 1))
        self.gains = {"inst_0": sign * self.rng.uniform(0.7, 2.3),
                      "inst_1": -sign * self.rng.uniform(0.7, 2.3)}
        base, target = (P, Q) if i <= 4 else (Q, P)
        other = [("inst_1", base), ("inst_0", target)]
        self.initial = ("inst_0", base)
        self.sources = [self.initial, *(other if self.odd else reversed(other))]
        self.target = ("inst_1", target)

    def world(self, pair, *, broken=False):
        handle, control = pair
        gain = self.gains[handle]
        if broken and handle == "inst_1":
            gain *= -1 if self.odd else 2
        seed = f"{self.name}/{self.rng.getrandbits(128)}"
        instrument = LinearChannelInstrument(gain, seed=seed)
        return WORLDS[control](instrument, seed=seed), instrument


def _schema(control):
    return {"signature": control, "actions": ("0", "1"), "horizon": HORIZON}


@dataclass(frozen=True)
class Program:
    policy: PolicyContract
    lens: ObservationContract | None = None
    decoder: DecoderContract | None = None
    references: tuple = ()
    response: ResponseSignature | None = None

    def calibrated(self, response, version):
        decoder = replace(self.decoder, calibration_params={"slope": response.slope},
                          version=version, lifecycle=ContractLifecycle.CALIBRATED)
        return replace(self, decoder=decoder, response=response)

    def validated(self):
        def promote(obj):
            return replace(obj, lifecycle=VALIDATED) if obj else None
        return replace(self, lens=promote(self.lens), decoder=promote(self.decoder),
                       policy=promote(self.policy))

    def channels(self):
        return [op["args"][0] for op in self.lens.protocol_ops] if self.lens else []

    def binding(self):
        return Binding(self.policy.environment_family, self.lens, self.decoder, self.policy, self.response)


@dataclass(frozen=True)
class Record:
    handle: str
    control: str
    program: Program | None
    utility: float
    reads: int
    usable: bool
    transitions: tuple[TransitionRecord, ...] = ()
    fitted_policy: PolicyContract | None = None

    def digest(self, index):
        """Expose callable references to paid fits and decoders, never their internals."""
        p = self.program if self.usable else None
        return dict(instrument_handle=self.handle, control_sig=self.control,
                    policy=dict(p.policy.action_evaluator) if p else None,
                    fit=f"fit_{index}" if p and p.response else None,
                    decoder=f"decoder_{index}" if p and p.decoder else None,
                    references=list(p.references) if p else [], probe=p.channels() if p else [],
                    utility=round(self.utility, 6), reads=self.reads)


TASK = (
    "Output raw JSON only (no markdown fences). Allowed expression syntax: + - * /, "
    "comparisons, and/or/not, ternary (a if cond else b), abs, min, max. "
    "Return one object under 2000 tokens. No tools. Maximize three episodes of "
    "three rewards minus read costs. Action 0 or 1 drains that tank (avoid overflow and "
    "excess storage) or serves that lane (avoid expirations, switching reduces capacity). "
    "The higher policy score wins, ties go to 0. Use single comparisons and two arguments "
    "for min and max. Policy inputs include public.step (0..2), public.total, public.previous (-1 initially), "
    "public.reward (previous, initially 0). Return keys probe, references, decoder, policy. "
    "policy maps '0' and '1' to score expression strings. For passive control use [], [], "
    "null for the first three fields. Keep score expressions concise; when can_measure is true "
    "you may still choose passive [], [], null if the 0.06/episode read cost outweighs the expected gain. "
    "Only when can_measure is true, you may design a probe. "
    "probe lists the two distinct read_channel indices in order, producing raw.x and raw.y "
    "before the first action. Channels sense shares of the total. references lists two "
    "distinct read_reference levels in [0,1] for numerical response fitting. Each read costs "
    "0.03. The response is linear with an episode-specific baseline. decoder is a scalar "
    "expression using raw.x, raw.y and cal.slope, estimating channel 0 share minus channel 1 "
    "share as z.balance for the policy. Matching instrument fits are automatically available "
    "as cal.slope. You may supply an archived decoder handle for that instrument instead of "
    "an expression, with its probe and references. You may copy any archived policy."
)


def public_prompt(handle, control, can_measure, archive):
    """K=4 covers the entire history on either branch. No world or branch label enters."""
    if handle not in ("inst_0", "inst_1") or control not in WORLDS or type(can_measure) is not bool:
        raise ValueError("Invalid public task")
    payload = dict(task=TASK, instrument_handle=handle, control_sig=control,
                   can_measure=can_measure, archive=[r.digest(i) for i, r in enumerate(archive)][-4:])
    prompt = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True)
    if len(prompt.encode()) > INPUT_CAP:
        raise ValueError("Public prompt exceeds conservative token bound")
    return prompt


def audit_prompt(prompt, pair, active, archive):
    """Fail closed on extra fields, changed instructions or unbound archive data."""
    payload = json.loads(prompt)
    if payload != dict(task=TASK, instrument_handle=pair[0], control_sig=pair[1],
                       can_measure=active, archive=[r.digest(i) for i, r in enumerate(archive)]):
        return False
    fields = {"instrument_handle", "control_sig", "policy", "fit", "decoder",
              "probe", "references", "utility", "reads"}
    return all(row.keys() == fields and row["fit"] in (None, f"fit_{i}")
               and row["decoder"] in (None, f"decoder_{i}")
               for i, row in enumerate(payload["archive"]))


def _protocol(handle, decoder_id, op, args):
    instructions = tuple({"op": op, "args": [arg], "out": name} for name, arg in zip("xy", args))
    return ObservationContract(
        f"{op}/{decoder_id}", 1, {"inputs": INPUTS, "outputs": ROLES, "allowed_ops": [op]},
        instructions, decoder_id, {"instrument": handle}, (), float(READ_COST), False, PROPOSED,
    )


def _decoder_id(handle, probe, expr):
    return f"decoder/{handle}/" + canonical_json_hash([probe, expr])


def compile_proposal(obj, handle, control, can_measure, archive):
    """Compile an untrusted JSON proposal with the M13 scalar grammar before any reads."""
    if not isinstance(obj, dict) or obj.keys() != {"probe", "references", "decoder", "policy"}:
        raise ValueError("Wrong proposal schema")
    probe, refs, expr, scores = (obj[k] for k in ("probe", "references", "decoder", "policy"))
    if not isinstance(scores, dict) or scores.keys() != {"0", "1"}:
        raise ValueError("Two action scores required")
    if any(type(s) is not str or not s.isascii() or "#" in s or len(s) > MAX_EXPRESSION_CHARS
           for s in scores.values()):
        raise ValueError("Invalid score expression")
    roles = ROLES if probe else {}
    policy = PolicyContract(
        "policy/" + canonical_json_hash([control, roles, scores]), 1, control, tuple(roles), {},
        scores, {"roles": roles, "control": _schema(control)}, PROPOSED,
    )
    if policy.public_dependencies() - INPUTS.keys():
        raise ValueError("Unknown public variable")
    if (probe, refs, expr) == ([], [], None):
        return Program(policy)
    if (not can_measure or not isinstance(probe, list) or any(type(i) is not int for i in probe)
            or sorted(probe) != [0, 1] or not isinstance(refs, list) or len(refs) != 2
            or any(type(x) not in (float, int) or not 0 <= x <= 1 for x in refs)
            or abs(refs[0] - refs[1]) < TOL or type(expr) is not str):
        raise ValueError("Invalid or unauthorized probe")
    cached = None
    for i, record in reversed(list(enumerate(archive))):
        p = record.program
        if not (record.usable and record.handle == handle and p and p.response):
            continue
        if cached is None:
            cached = p
        if expr == f"decoder_{i}":
            if probe != p.channels() or tuple(refs) != p.references:
                raise ValueError("Archived protocol changed")
            return replace(p, policy=policy)
    decoder_id = _decoder_id(handle, probe, expr)
    decoder = DecoderContract(
        decoder_id, 1, handle, {"slope": 1}, None,
        {"z_hat": expr, "z_var": "0", "valid": "cal.slope != 0"}, {}, PROPOSED,
    )
    if decoder.dependencies("raw") != {"x", "y"} or decoder.dependencies("public"):
        raise ValueError("Decoder needs the two channel readings")
    lens = _protocol(handle, decoder_id, "read_channel", probe)
    program = Program(policy, lens, decoder, tuple(refs))
    return program.calibrated(cached.response, cached.decoder.version) if cached else program


def _calibration(p):
    return AssetKey("fit", 1, p.decoder.instrument_id, p.decoder.version)


def _node(key):
    return f"{key.asset_id}/{key.scope}/{key.calibration_version}"


@dataclass
class Graph:
    """Keep policy assets independent of the calibration obligations of their uses."""

    registry: M13TransportRegistry = field(default_factory=M13TransportRegistry)
    blanket: M13DependencyBlanket = field(default_factory=M13DependencyBlanket)
    verified: dict = field(default_factory=dict)
    policies: dict = field(default_factory=dict)

    def link_trial(self, program, trial):
        """A calibration owns observations of a policy, never the policy itself."""
        node = f"evidence/{trial}"
        self.blanket.add_dependency(f"control/{program.policy.environment_family}", node)
        self.blanket.add_dependency(program.policy.policy_id, node)
        if program.decoder:
            self.blanket.add_dependency(_node(_calibration(program)), node)

    def retain(self, program, credit, step, build_cost):
        policy = program.policy
        control = policy.environment_family
        policy_key = AssetKey(policy.policy_id, policy.version, control, 0)
        assets = [(policy_key, StructuralBits(8 * len(json.dumps(policy.to_dict())), 0, 0))]
        if program.decoder:
            obligation = self.registry.register(program.binding())
            key = _calibration(program)
            bits = StructuralBits(0, program.lens.mdl_bits(), 8 * len(json.dumps(program.decoder.to_dict())))
            assets.append((key, bits))
            self.blanket.add_binding(
                key.scope, _node(key), program.decoder.digest(), f"role/{obligation}",
                f"use/{obligation}", obligation, protocol=program.lens.digest(),
            )
            self.blanket.add_dependency(policy.policy_id, f"use/{obligation}")
        else:
            obligation = policy.digest()
            self.blanket.add_route(policy.policy_id, obligation, active=True)
        self.verified[obligation] = True
        for key, bits in assets:
            if key not in credit.structure:
                credit.register_asset(key, bits, built_at=step, build_cost=build_cost / len(assets))
            # One possible future reuse saves one synthesis. No gain is booked in advance.
            status = credit.retention(key, t=step, forecast=[(1, CALL_COST)])
            if status in (AssetRetentionStatus.QUARANTINED, AssetRetentionStatus.RETIRED):
                raise ValueError("Cannot reuse an invalidated asset")
        self.policies[control] = policy

    def quarantine(self, program, credit, step):
        key = _calibration(program)
        before = self.verified
        self.verified = self.blanket.quarantine(_node(key), before)
        if key in credit.structure:
            credit.retention(key, t=step, valid=False)
        return sorted(k for k, ok in before.items() if ok and not self.verified[k])

    def template_transfer(self, handle, control, archive):
        """Reuse verified structure on a new instrument. Its first fit is still paid."""
        bindings = self.registry.bindings
        if any(b.decoder.instrument_id == handle for b in bindings):
            # Known instruments must pass the crossed compatibility check.
            return None
        for record in reversed(archive):
            p = record.program
            if (not record.usable or record.handle == handle or record.control != control
                    or not p or not p.response or p.policy.support_envelope["control"] != _schema(control)):
                continue
            source = p.binding()
            if source not in bindings or not self.verified.get(source.key()):
                continue
            probe = p.channels()
            decoder_id = _decoder_id(handle, probe, p.decoder.ast_expr["z_hat"])
            # Zero keeps the decoder's validity guard closed until refit supplies a slope.
            decoder = replace(p.decoder, decoder_id=decoder_id, instrument_id=handle, version=1,
                              calibration_params={"slope": 0}, calibration_cov=None, lifecycle=PROPOSED)
            lens = _protocol(handle, decoder_id, "read_channel", probe)
            return Program(p.policy, lens, decoder, p.references, response=None)
        return None

    def crossed(self, handle, control, archive):
        source = next((r.program for r in reversed(archive) if r.usable and r.handle == handle
                       and r.program.response), None)
        if not source:
            return None
        edge = self.registry.recombine(
            target_domain=control, inputs=INPUTS, control=_schema(control), response=source.response,
            error_budget=dict(eps_law=0, L_z=1, eps_lens=TOL, eps_calibration=TOL, eps_dynamics=0),
        )
        if not edge or edge.permission != TransportPermission.CANDIDATE:
            return None
        # Transport is a monitored experiment. No payoff-bound certificate is asserted.
        eligible = [b for b in self.registry.bindings if self.verified[b.key()]]
        left = next((b for b in eligible if b.decoder.decoder_id == edge.source_decoder_id
                     and b.decoder.instrument_id == handle), None)
        right = next((b for b in eligible if b.policy.policy_id == edge.source_policy_id), None)
        if not left or not right:
            return None
        original = next(r.program for r in archive if r.usable and r.program.decoder == left.decoder)
        return replace(original, policy=right.policy), edge.edge_id


def reward_check(control, z, action, total, reward):
    """Check first-step public feedback. None means overlapping storage support."""
    chose_larger = (z > 0) == (action == 0)
    if control == Q:
        return isclose(reward, 0.5 if chose_larger else 0.25)
    no_loss = isclose(reward, 1 - 0.116 * total)
    if no_loss and total in (1, 1.25):
        return None
    if chose_larger:
        return no_loss and total == 0.75
    return total in (1.125, 1.375) and isclose(reward, 1 - 0.116 * total - 1647 / 22000)


def _fallback(control):
    scores = {"0": "0", "1": "0"}
    return Program(PolicyContract("fallback", 1, control, (), {}, scores, {}, PROPOSED))


class Agent:
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("Unknown arm")
        self.arm = arm
        self.active = arm in ("F_01", "G_11")
        self.graph = Graph() if arm in ("H_10", "G_11") else None
        self.archive = []
        self.credit = M13CreditLedger()
        self.trials = IndependentTrialLedger()

    def _records(self, pair):
        handle, control = pair
        return [r for r in self.archive if r.control == control
                and (self.graph is not None or r.handle == handle)]

    def clean_transitions(self, pair, pending=()):
        """Include only completed, verified episodes in this evidence pool."""
        live = self.graph.blanket.live_dependents(f"control/{pair[1]}") if self.graph else None
        rows = [row for r in self._records(pair) if r.usable for row in r.transitions]
        rows.extend(r for r in pending if (r.instrument_handle, r.control_sig) == pair)
        return tuple(r for r in rows if not r.quarantined
                     and (live is None or f"evidence/{r.trial_id}" in live))

    def choose(self, pair, bridge: Bridge, result, *, delete_edge):
        handle, control = pair
        for record in reversed(self.archive):
            if record.usable and (record.handle, record.control) == pair:
                result["route"] = "exact"
                return record.program
        if self.graph:
            if not self.active and control in self.graph.policies:
                policy = self.graph.policies[control]
                if self.graph.verified[policy.digest()]:
                    result["route"] = "horizontal"
                    return Program(policy)
            if self.active and not delete_edge:
                bound = self.graph.crossed(handle, control, self.archive)
                if bound:
                    program, result["edge_id"] = bound
                    result["route"] = "crossed"
                    return program
                template = self.graph.template_transfer(handle, control, self.archive)
                if template:
                    result["route"] = "template_transfer"
                    return template

        prompt = public_prompt(handle, control, self.active, self.archive)
        if not audit_prompt(prompt, pair, self.active, self.archive):
            result.update(status="leakage", route="fallback")
            return _fallback(control)
        key = result["id"]
        attempt = bridge.propose(key, prompt)
        self.credit.record(EconomicEntry(key, key, llm_calls=1, c_llm=CALL_COST,
                                         c_tok=attempt.C_tok, exploratory=True))
        result.update(route="proposal", status=attempt.status, prompt_bytes=len(prompt.encode()),
                      prompt_sha256=attempt.prompt_sha256)
        try:
            return compile_proposal(attempt.proposal, handle, control, self.active, self.archive)
        except (ValueError, ArithmeticError, TypeError, RecursionError):
            if attempt.status == "ok":
                result["status"] = "invalid_proposal"
            result["route"] = "fallback"
            return _fallback(control)

    def read(self, protocol, version, trial, view, primitives):
        raw = protocol.execute(primitives)
        key = f"{trial}/{protocol.lens_id}"
        cost = len(raw) * protocol.cost_per_call
        self.credit.record(EconomicEntry(key, trial, c_probe=cost, exploratory=True))
        self.trials.append(MeasurementReceipt(
            key, protocol.lens_id, protocol.validity_spec["instrument"], 1, version,
            trial, trial, trial, len(self.trials.receipts), None,
            tuple(f'{op["op"]}({op["args"][0]})' for op in protocol.protocol_ops),
            view, raw, None, cost, False,
        ))
        return raw

    def refit(self, program, trial, view, primitives, result, reason):
        old = program.response
        decoder = program.decoder
        handle = decoder.instrument_id
        refs = program.references
        protocol = _protocol(handle, decoder.decoder_id, "read_reference", refs)
        raw = self.read(protocol, decoder.version, trial, view, primitives)
        response = ResponseSignature.from_readings(refs, [raw["x"], raw["y"]])
        if old is None:
            return program.calibrated(response, 1)
        if old.compatible(response, TOL):
            return program
        result["repairs"].append(reason)
        if self.graph:
            result["invalidated"] = self.graph.quarantine(program, self.credit, len(self.archive) + 1)
        for i, record in enumerate(self.archive):
            if not record.usable or not record.program.response:
                continue
            # Graph edits follow the blanket. Flat repair scans for the same handle.
            stale = (record.program.binding().key() in result["invalidated"]
                     if self.graph else record.handle == handle)
            if stale:
                masked = tuple(replace(r, quarantined=True) for r in record.transitions)
                self.archive[i] = replace(record, usable=False, transitions=masked)
        return program.calibrated(response, decoder.version + 1)

    def run_round(self, pair, world, bridge, key, *, delete_edge=False):
        handle, control = pair
        env, instrument = world
        primitives = {"read_channel": instrument.read_channel, "read_reference": instrument.read_reference}
        start = len(self.credit.events)
        result = dict(id=key, instrument_handle=handle, control_sig=control, episodes=[],
                      repairs=[], invalidated=[], status="ok", edge_id=None, edge_actions=0)
        program = self.choose(pair, bridge, result, delete_edge=delete_edge)
        bound_decoder = program.decoder if result["edge_id"] else None
        result["policy_id"] = program.policy.policy_id
        fitter = EmpiricalPolicyFitter()
        history = self._records(pair)
        cold = not history
        # Keep the transport contract stable. Version its empirical snapshots
        # independently so a refit cannot evict unrelated instrument bindings.
        prior = program.policy
        version = max((r.fitted_policy.version for r in history if r.fitted_policy
                       and r.fitted_policy.policy_id == prior.policy_id), default=prior.version)
        prior = replace(prior, version=version)
        transitions = []
        result.update(contrast_probe=None, overrides=[], evidence_counts=[])
        check = "initial" if program.decoder and not program.response else None
        confirmed = False
        for episode in range(EPISODES):
            if result["route"] == "exact":
                # Each return episode can still contradict a previously verified fit.
                confirmed = False
            trial = f"{key}/{episode}"
            view = dict(env.reset() if episode else env.public_view(), previous=-1, reward=0)
            z = variance = 0.0
            actions = []
            rewards = []
            observations = []
            reference_check = check
            if program.decoder:
                if check:
                    program = self.refit(program, trial, view, primitives, result, check)
                    check = None
                    confirmed = True
                raw = self.read(program.lens, program.decoder.version, trial, view, primitives)
                z, variance, valid = program.decoder.decode(view, raw)
                if not (valid and isclose(abs(z), 0.5, abs_tol=TOL)) and not confirmed:
                    # Two remaining reads are sufficient before the window closes.
                    reference_check = "magnitude"
                    program = self.refit(program, trial, view, primitives, result, reference_check)
                    confirmed = True
                    z, variance, valid = program.decoder.decode(view, raw)
                if not (valid and isclose(abs(z), 0.5, abs_tol=TOL)):
                    result["status"] = "invalid_decoder"
                    program = _fallback(control)

            calibration = program.decoder.version if program.decoder else 0
            latent = z if program.decoder else None
            # A repair at this opening also revokes the previous episode in
            # the current round, before it can enter the next posterior.
            if result["repairs"] and program.decoder:
                transitions = [replace(r, quarantined=True) if r.calibration_version != calibration
                               else r for r in transitions]
            evidence = self.clean_transitions(pair, transitions)
            result["evidence_counts"].append(len(evidence))
            if result["status"] == "ok":
                fitted = fitter.update_policy_parameters(prior, evidence)
            consistent = None
            for step in range(HORIZON):
                action = 0
                if result["status"] == "ok":
                    try:
                        scores = fitted.action_scores(view, {"balance": z}, {"balance": variance})
                    except (KeyError, ArithmeticError, ValueError):
                        result["status"] = "invalid_policy"
                        program = _fallback(control)
                    else:
                        probed = fitter.probe_used
                        action = fitter.select_action(scores, view, latent, allow_probe=cold and episode > 0)
                        if fitter.probe_used != probed:
                            result["contrast_probe"] = [episode, step]
                        elif action != int(scores["1"] > scores["0"]):
                            result["overrides"].append([episode, step])
                        if bound_decoder and program.decoder == bound_decoder:
                            result["edge_actions"] += 1
                observations.append(view)
                public, payoff, done = env.step(action)
                reward = float(payoff)
                actions.append(action)
                rewards.append(reward)
                view = dict(public, previous=action, reward=reward)
                if step == 0 and program.decoder:
                    consistent = reward_check(control, z, action, public["total"], reward)
                    if consistent is False and confirmed:
                        result["status"] = "invalid_decoder"
                        program = _fallback(control)
                    elif not confirmed:
                        # Step feedback arrives after the window closes. Refit at
                        # the next opening for contradictions on every route.
                        if consistent is True:
                            confirmed = True
                        elif consistent is False:
                            check = "reward"
                        elif result["route"] != "exact":
                            check = "ambiguous"
            if not done:
                raise RuntimeError("Unexpected horizon")
            if result["status"] == "ok":
                if self.graph:
                    self.graph.link_trial(program, trial)
                transitions.extend(TransitionRecord(
                    trial, handle, calibration, control, t, state["total"], state["previous"],
                    state["reward"], latent, actions[t], rewards[t], fsum(rewards[t:]),
                    quarantined=consistent is False,
                ) for t, state in enumerate(observations))
            self.credit.record(EconomicEntry(trial, trial, utility=fsum(rewards)))
            result["episodes"].append(dict(actions=actions, U=fsum(rewards),
                                           N_read=int(instrument.cost / READ_COST),
                                           reference_check=reference_check, consistent=consistent))

        events = self.credit.events[start:]
        reads = sum(ep["N_read"] for ep in result["episodes"])
        utility = fsum(e.utility for e in events)
        calls = sum(e.llm_calls for e in events)
        cost = fsum(e.c_probe + e.c_llm for e in events)
        if not isclose(cost, calls * CALL_COST + reads * float(READ_COST)):
            raise RuntimeError("Unmetered action")
        usable = result["status"] == "ok" and check is None
        snapshot = None
        if usable:
            program = program.validated()
            snapshot = fitter.update_policy_parameters(replace(prior, lifecycle=VALIDATED),
                                                       self.clean_transitions(pair, transitions))
            result["policy_fit"] = dict(version=snapshot.version, parameters=dict(snapshot.parameters))
            if self.graph:
                self.graph.retain(program, self.credit, len(self.archive) + 1, cost)
        self.archive.append(Record(handle, control, program, utility, reads, usable,
                                   tuple(transitions), snapshot))
        result.update(U=utility, C=cost, G=utility - cost, N_read=reads, N_LLM=calls,
                      C_tok=fsum(e.c_tok for e in events), utility_valid=usable,
                      calibration_version=program.decoder.version if program.decoder else None,
                      certificates=sum(e.permission == TransportPermission.CERTIFIED
                                       for e in self.graph.registry.edges) if self.graph else 0)
        return result


def aggregate(rows):
    return {m: fsum(weight * row[m] for weight, row in rows) for m in METRICS}


def run_arm(name, arm, bridge):
    """Run the common prefix once, then fork all mutable state except physical billing."""
    agent = Agent(arm)
    stream = Stream(name)
    rounds = {}
    prefix = f"{name}_{arm}_"
    for i, pair in enumerate(stream.sources, 1):
        rounds[str(i)] = agent.run_round(pair, stream.world(pair), bridge, prefix + str(i))
    snapshot = deepcopy((agent, stream))
    for suffix in ("v", "b"):
        branch, exogenous = deepcopy(snapshot)
        for digit, pair in (("4", stream.target), ("5", stream.initial)):
            label = digit + suffix
            world = exogenous.world(pair, broken=label == "4b")
            rounds[label] = branch.run_round(pair, world, bridge, prefix + label)

    parts = {part: aggregate([(1, rounds[k]) for k in labels]) for part, labels in PARTS.items()}
    score = aggregate([(1 if part == "source" else 0.5, row) for part, row in parts.items()])
    result = dict(rounds=rounds, breakdown=parts, score=score)
    if arm == "G_11":
        branch, exogenous = deepcopy(snapshot)
        deleted = branch.run_round(stream.target, exogenous.world(stream.target), bridge,
                                   prefix + "deleted", delete_edge=True)
        actual = rounds["4v"]
        result["transport"] = dict(
            without_edge=deleted, delta_G_transport=actual["G"] - deleted["G"],
            bound_zero_call=actual["edge_actions"] > 0 and actual["N_LLM"] == 0,
            utility_valid=actual["utility_valid"], deletion_valid=deleted["utility_valid"],
        )
    return result


def stream_result(name, arms):
    # Keep the half-weighted tariffs exact until after the four-way subtraction.
    # Otherwise cancellation can make a zero interaction pass the strict positive gate.
    worlds = []
    for arm in ARMS:
        score = arms[arm]["score"]
        tariff = Fraction(str(CALL_COST)) * Fraction(score["N_LLM"]) + READ_COST * Fraction(score["N_read"])
        worlds.append(Payoff(Fraction(score["U"]), tariff))
    attribution = {m: dict(phi_H=float(e.phi_H), phi_V=float(e.phi_V), I_HV=float(e.interaction))
                   for m, e in compute_four_world_attribution(*worlds).items()}
    return dict(stream_id=name, target="Q" if Stream(name).target[1] == Q else "P",
                arms=arms, attribution=attribution)
