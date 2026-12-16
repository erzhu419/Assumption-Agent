"""Paired development worlds and one shared typed executor for the six M13 arms."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import partial
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from random import Random

from hegel_machine.cognition.m11_contracts import canonical_json_hash
from hegel_machine.cognition.m13_contracts import (
    MAX_EXPRESSION_CHARS, AssetRetentionStatus, ContractLifecycle, DecoderContract, IndependentTrialLedger,
    EvidenceVerdict, MeasurementReceipt, ObservationContract, PolicyContract, TransportPermission,
)
from hegel_machine.cognition.m13_observation_design import within_explore_budget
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
ARMS = ("F_00_bundle", "F_01_bundle", "F_00_scan", "F_01_scan", "H_10", "G_11")
ALIASES = {"F_00": "F_00_bundle", "F_01": "F_01_bundle"}
FACTORIAL = ("F_00_scan", "H_10", "F_01_scan", "G_11")
P, Q = "storage_2tank_h3", "queue_2lane_h3"
WORLDS = {P: CoupledStorageEnv, Q: DeadlineQueueEnv}
EPISODES = 3
CALL_COST = 0.20
TOL = 1e-8
INPUTS = {"step": "index", "total": "quantity", "previous": "action", "reward": "utility"}
ROLES = {"balance": "fraction"}
PROPOSED, VALIDATED = ContractLifecycle.PROPOSED, ContractLifecycle.VALIDATED
WORK = ("archive_scans", "bindings_scanned", "obligations_reverified", "eligibility_checks")
METRICS = ("U", "C", "G", "C_tok", "N_LLM", "N_read", *WORK)
PARTS = {"source": ("1", "2", "3"), "valid_target": ("4v",), "broken_target": ("4b",),
         "valid_return": ("5v",), "broken_return": ("5b",)}


def _seed(name, substream, round_idx=0, episode_idx=0, *detail):
    """Address a physical draw independently of the arm, branch and read count."""
    key = json.dumps((name, substream, round_idx, episode_idx, *detail), separators=(",", ":"))
    return sha256(key.encode()).hexdigest()


def _first_half(name, substream):
    """Independently permute the eight streams for each balanced binary factor."""
    order = sorted(STREAMS, key=lambda stream: _seed(stream, substream))
    return order.index(name) < len(order) // 2


@dataclass
class Stream:
    """Private exogenous schedule with counter-based per-episode noise."""

    name: str
    round_idx: int = 0

    def __post_init__(self):
        self.gains = {}
        for handle in ("inst_0", "inst_1"):
            key = (self.name, "instrument_params", 0, 0, handle)
            sign = Random(_seed(*key, "sign")).choice((-1, 1))
            self.gains[handle] = sign * Random(_seed(*key, "magnitude")).uniform(0.7, 2.3)
        base, target = (P, Q) if _first_half(self.name, "topology") else (Q, P)
        self.fault_factor = -1 if _first_half(self.name, "fault_type") else 2
        first, held = ("inst_0", "inst_1") if _first_half(self.name, "fault_location") else ("inst_1", "inst_0")
        self.initial = (first, base)
        other = [(held, base), (first, target)]
        self.sources = [self.initial, *(other if _first_half(self.name, "source_order") else reversed(other))]
        self.target = (held, target)

    def world(self, pair, *, broken=False, round_idx=None):
        if round_idx is None:
            self.round_idx += 1
            round_idx = self.round_idx
        handle, control = pair
        gain = self.gains[handle]
        if broken and handle == self.target[0]:
            gain *= self.fault_factor
        measurement = partial(_seed, self.name, "measurement_noise", round_idx)
        process = partial(_seed, self.name, "process_noise", round_idx)
        instrument = LinearChannelInstrument(gain, seed=measurement)
        return WORLDS[control](instrument, seed=process), instrument


def _schema(control):
    return {"signature": control, "actions": ("0", "1"), "horizon": HORIZON}


@dataclass(frozen=True)
class Program:
    policy: PolicyContract
    lens: ObservationContract | None = None
    decoder: DecoderContract | None = None
    references: tuple = ()
    response: ResponseSignature | None = None
    reference_samples: tuple[tuple[float, float], ...] = ()

    def calibrated(self, response, version, *, reference_samples=()):
        decoder = replace(self.decoder, calibration_params={"slope": response.slope},
                          version=version, lifecycle=ContractLifecycle.CALIBRATED)
        # Legacy fits retained only the slope. Replay those at zero offset.
        if not reference_samples:
            reference_samples = tuple((x, response.slope * x) for x in self.references)
        return replace(self, decoder=decoder, response=response, reference_samples=reference_samples)

    def decodes_references(self, view):
        """Check paid readings and complementary shares under the fitted affine response."""
        if not self.response or len(self.reference_samples) != 2:
            return False
        slope = self.response.slope
        level, reading = self.reference_samples[0]
        baseline = reading - slope * level

        def affine_pair(share, shift=0.):
            return tuple((s, baseline + shift + slope * s) for s in (share, 1 - share))

        # Replay both assignments, then check the interior and a new common
        # offset without reading either channel or the instrument again.
        probes = [self.reference_samples, self.reference_samples[::-1]]
        if {s for s, _ in self.reference_samples} != {0., 1.}:
            probes.extend((affine_pair(0.), affine_pair(1.)))
        subdivisions = 4
        interior = [k / subdivisions for k in range(1, subdivisions)]
        probes.extend(affine_pair(s) for s in interior)
        probes.extend(affine_pair(s) for s in (.2, .35, .65, .8))
        probes.append(affine_pair(interior[-1], shift=.3))
        channels = self.channels()
        for pair in probes:
            expected = pair[0][0] - pair[1][0]
            raw = {name: pair[i][1] for name, i in zip("xy", channels)}
            z, _, valid = self.decoder.decode(view, raw)
            if not valid or not isfinite(z) or abs(z - expected) > 1e-2:
                return False
            # Retain the sign check for closely spaced paid reference levels.
            if expected != 0 and z * expected <= 0:
                return False
        return True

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
    if cached:
        return program.calibrated(cached.response, cached.decoder.version,
                                  reference_samples=cached.reference_samples)
    return program


def _calibration(p):
    return AssetKey("fit", 1, p.decoder.instrument_id, p.decoder.version)


def _node(key):
    return f"{key.asset_id}/{key.scope}/{key.calibration_version}"


@dataclass
class Graph:
    """Keep policy assets independent of the calibration obligations of their uses."""

    registry: M13TransportRegistry = field(init=False)
    blanket: M13DependencyBlanket = field(default_factory=M13DependencyBlanket)
    verified: dict = field(default_factory=dict)
    verified_evidence: dict = field(default_factory=dict)
    policies: dict = field(default_factory=dict)

    def __post_init__(self):
        self.registry = M13TransportRegistry(self.blanket, self.verified)

    def is_eligible(self, program):
        if program.decoder:
            return self.registry.is_eligible(program.binding().key())
        return self.blanket.is_eligible(program.policy.digest(), self.verified)

    def link_trial(self, program, trial, verdict):
        """A calibration owns observations of a policy, never the policy itself."""
        node = f"evidence/{trial}"
        self.verified_evidence[node] = verdict is EvidenceVerdict.VERIFIED
        self.blanket.add_dependency(f"control/{program.policy.environment_family}", node)
        self.blanket.add_dependency(program.policy.policy_id, node)
        if program.decoder:
            self.blanket.add_dependency(_node(_calibration(program)), node)

    def retain(self, program, credit, step, build_cost, *, on_scan=None):
        policy = program.policy
        control = policy.environment_family
        policy_key = AssetKey(policy.policy_id, policy.version, control, 0)
        assets = [(policy_key, StructuralBits(8 * len(json.dumps(policy.to_dict())), 0, 0))]
        if program.decoder:
            obligation = self.registry.register(program.binding(), on_scan=on_scan)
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

    def quarantine(self, program, credit, step, *, on_reverify=None):
        key = _calibration(program)
        before = self.verified.copy()
        updated = self.blanket.quarantine(_node(key), before, on_reverify=on_reverify)
        self.verified.clear()
        self.verified.update(updated)
        if key in credit.structure:
            credit.retention(key, t=step, valid=False)
        return sorted(k for k, ok in before.items() if ok and not self.verified.get(k))

    def template_transfer(self, handle, control, archive):
        return Retrieval(self.registry, VerificationWork()).template_transfer(handle, control, archive)

    def crossed(self, handle, control, archive):
        return Retrieval(self.registry, VerificationWork()).crossed(handle, control, archive)


@dataclass
class VerificationWork:
    """Count archive entries visited, binding visits, rechecks and eligibility queries."""

    archive_scans: int = 0
    bindings_scanned: int = 0
    obligations_reverified: int = 0
    eligibility_checks: int = 0

    def scan(self, records):
        for record in records:
            self.archive_scans += 1
            yield record

    def binding(self, key):
        self.bindings_scanned += 1
        self.eligibility_checks += 1

    def recheck(self, key):
        self.obligations_reverified += 1

    def check_version(self, key):
        self.bindings_scanned += 1
        self.recheck(key)


@dataclass
class Retrieval:
    registry: M13TransportRegistry
    work: VerificationWork

    def template_transfer(self, handle, control, archive):
        """Reuse verified structure on a new instrument. Its first fit is still paid."""
        for binding in self.registry.bindings:
            key = binding.key()
            self.work.binding(key)
            if self.registry.is_eligible(key) and binding.decoder.instrument_id == handle:
                return None
        for record in self.work.scan(reversed(archive)):
            p = record.program
            if (not record.usable or record.handle == handle or record.control != control
                    or not p or not p.response or p.policy.support_envelope["control"] != _schema(control)):
                continue
            key = p.binding().key()
            self.work.binding(key)
            if not self.registry.is_eligible(key):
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
        source = next((r.program for r in self.work.scan(reversed(archive)) if r.usable and r.handle == handle
                       and r.program.response), None)
        if not source:
            return None
        edge = self.registry.recombine(
            target_domain=control, inputs=INPUTS, control=_schema(control), response=source.response,
            error_budget=dict(eps_law=0, L_z=1, eps_lens=TOL, eps_calibration=TOL, eps_dynamics=0),
            instrument_id=handle, on_scan=self.work.binding,
        )
        if not edge or edge.permission != TransportPermission.CANDIDATE:
            return None
        # Transport is a monitored experiment. No payoff-bound certificate is asserted.
        left, right = self.registry.edge_sources(edge.edge_id)
        self.work.eligibility_checks += 2
        original = next(r.program for r in self.work.scan(archive)
                        if r.usable and r.program.response and r.program.binding() == left)
        return replace(original, policy=right.policy), edge.edge_id


class PredictiveConsistencyMonitor:
    """Empirical support learned only from episodes with paid reference readings."""

    def __init__(self):
        self.envelopes = {}
        self.support = {}

    @staticmethod
    def _alignment(z, action):
        return (1 - 2 * action) * (1 if z > 0 else -1 if z < 0 else 0)

    def observe_reference(self, control, z, action, total_after, reward):
        if not all(map(isfinite, (z, total_after, reward))) or abs(z) > 1 + TOL:
            raise ValueError("Invalid reference observation")
        magnitude = abs(z)
        low, high = self.envelopes.get(control, (magnitude, magnitude))
        self.envelopes[control] = min(low, magnitude), max(high, magnitude)
        key = control, self._alignment(z, action)
        self.support.setdefault(key, []).append((total_after, reward))

    def magnitude_supported(self, control, z):
        # A difference of normalized shares must lie in [-1, 1].
        low, high = self.envelopes.get(control, (0, 1))
        return isfinite(z) and low - TOL <= abs(z) <= high + TOL

    def has_both_alignments(self, control):
        return all((control, sign) in self.support for sign in (-1, 1))

    def assess(self, control, z, action, total_after, reward):
        if not self.magnitude_supported(control, z):
            return EvidenceVerdict.UNRESOLVED
        sign = self._alignment(z, action)

        def matches(direction):
            return any(abs(total_after - t) <= TOL and abs(reward - r) <= TOL
                       for t, r in self.support.get((control, direction), ()))

        predicted, opposite = matches(sign), matches(-sign)
        if not sign or (predicted and opposite):
            return EvidenceVerdict.UNRESOLVED
        if opposite or (not predicted and (control, sign) in self.support):
            return EvidenceVerdict.REJECTED
        if not self.has_both_alignments(control):
            return EvidenceVerdict.UNRESOLVED
        return EvidenceVerdict.VERIFIED


def _fallback(control):
    scores = {"0": "0", "1": "0"}
    return Program(PolicyContract("fallback", 1, control, (), {}, scores, {}, PROPOSED))


class Agent:
    def __init__(self, arm, *, explore_budget=None):
        arm = ALIASES.get(arm, arm)
        if arm not in ARMS:
            raise ValueError("Unknown arm")
        self.arm = arm
        self.active = arm in ("F_01_bundle", "F_01_scan", "G_11")
        self.graph = Graph() if arm in ("H_10", "G_11") else None
        self.empowered = self.graph is not None or arm.endswith("_scan")
        self.archive = []
        self.credit = M13CreditLedger()
        self.trials = IndependentTrialLedger()
        self.explore_budget = explore_budget
        self.monitor = PredictiveConsistencyMonitor()
        self.work = VerificationWork()
        self._pending_checks = {}
        self._revoked = set()

    def _eligible(self, record):
        self.work.eligibility_checks += 1
        if not record.usable or not record.program:
            return False
        if self.graph:
            return self.graph.is_eligible(record.program)
        return not record.program.decoder or _calibration(record.program) not in self._revoked

    def _records(self, pair):
        handle, control = pair
        return [r for r in self.work.scan(self.archive) if r.control == control
                and (self.empowered or r.handle == handle) and self._eligible(r)]

    def _eligible_row(self, row):
        self.work.eligibility_checks += 1
        if not row.is_verified:
            return False
        key = AssetKey("fit", 1, row.instrument_handle, row.calibration_version)
        if not self.graph:
            return key not in self._revoked
        if row.calibration_version:
            node = _node(key)
            if not self.graph.blanket.is_eligible(node, {node: row.is_verified}):
                return False
            self.work.eligibility_checks += 1
        return self.graph.blanket.is_eligible(f"evidence/{row.trial_id}", self.graph.verified_evidence)

    def clean_transitions(self, pair, pending=()):
        """Use the same verdict and version checks for archived and current trials."""
        rows = [row for r in self._records(pair) for row in r.transitions]
        rows.extend(r for r in pending if (r.instrument_handle, r.control_sig) == pair)
        return tuple(row for row in rows if self._eligible_row(row))

    def _retrieval(self, archive):
        if self.graph:
            return Retrieval(self.graph.registry, self.work)
        # Reconstruct the typed candidates without retaining a graph or an index.
        registry = M13TransportRegistry()
        for r in self.work.scan(archive):
            if r.usable and r.program.decoder:
                self.work.bindings_scanned += 1
                registry.register(r.program.binding(), on_scan=self.work.check_version)
                self.work.obligations_reverified += 1
        return Retrieval(registry, self.work)

    def choose(self, pair, bridge: Bridge, result, *, delete_edge):
        handle, control = pair
        # Keep indices stable while masking all ineligible prompt and decoder handles.
        archive = [r if self._eligible(r) else replace(r, usable=False)
                   for r in self.work.scan(self.archive)]
        for record in self.work.scan(reversed(archive)):
            if record.usable and (record.handle, record.control) == pair:
                result["route"] = "exact"
                return record.program
        if self.empowered:
            if self.graph and not self.active and control in self.graph.policies:
                indexed = Program(self.graph.policies[control])
                self.work.eligibility_checks += 1
                if self.graph.is_eligible(indexed):
                    result["route"] = "horizontal"
                    return indexed
            for record in self.work.scan(reversed(archive)):
                if record.usable and record.control == control and not record.program.decoder:
                    result["route"] = "horizontal"
                    return Program(record.program.policy)
            if self.active and not delete_edge:
                retrieval = self._retrieval(archive)
                bound = retrieval.crossed(handle, control, archive)
                if bound:
                    program, result["edge_id"] = bound
                    result["route"] = "crossed"
                    return program
                template = retrieval.template_transfer(handle, control, archive)
                if template:
                    result["route"] = "template_transfer"
                    return template

        prompt = public_prompt(handle, control, self.active, archive)
        if not audit_prompt(prompt, pair, self.active, archive):
            result.update(status="leakage", route="fallback")
            return _fallback(control)
        key = result["id"]
        attempt = bridge.propose(key, prompt)
        self.credit.record(EconomicEntry(key, key, llm_calls=1, c_llm=CALL_COST,
                                         c_tok=attempt.C_tok, exploratory=True))
        result.update(route="proposal", status=attempt.status, prompt_bytes=len(prompt.encode()),
                      prompt_sha256=attempt.prompt_sha256)
        try:
            program = compile_proposal(attempt.proposal, handle, control, self.active, archive)
            if self.graph and program.response:
                self.work.eligibility_checks += 1
                if not self.graph.registry.allows_candidate(program.validated().binding()):
                    raise ValueError("Proposal reproduces an ineligible binding")
            return program
        except (ValueError, ArithmeticError, TypeError, RecursionError):
            if attempt.status == "ok":
                result["status"] = "invalid_proposal"
            result["route"] = "fallback"
            return _fallback(control)

    def read(self, protocol, version, trial, view, primitives):
        """Reserve each scalar tariff before dispatch, preserving successful prefixes."""
        history = []
        cost = protocol.cost_per_call

        def metered(op, primitive):
            def invoke(*args):
                if self.explore_budget is not None and not within_explore_budget(
                    self.credit.explore_spent, cost, self.explore_budget
                ):
                    raise ValueError("Exploration budget exhausted")
                history.append(json.dumps([op, *args], separators=(",", ":")))
                key = f"{trial}/{protocol.lens_id}/{len(history)}"
                self.credit.record(EconomicEntry(key, trial, c_probe=cost, exploratory=True))
                value = primitive(*args)
                self.trials.append(MeasurementReceipt(
                    key, protocol.lens_id, protocol.validity_spec["instrument"], 1, version,
                    trial, trial, trial, len(self.trials.receipts), None, tuple(history),
                    view, {op: value}, None, cost, protocol.side_effect_flag,
                ))
                return value
            return invoke

        return protocol.execute({op: metered(op, fn) for op, fn in primitives.items()})

    def refit(self, program, trial, view, primitives, result, reason):
        old = program.response
        decoder = program.decoder
        handle = decoder.instrument_id
        refs = program.references
        protocol = _protocol(handle, decoder.decoder_id, "read_reference", refs)
        raw = self.read(protocol, decoder.version, trial, view, primitives)
        readings = raw["x"], raw["y"]
        response = ResponseSignature.from_readings(refs, readings)
        samples = tuple(zip(refs, readings))
        if old is None:
            previous = max((r.program.decoder.version for r in self.work.scan(self.archive)
                            if r.handle == handle and r.program and r.program.decoder), default=0)
            return program.calibrated(response, previous + 1, reference_samples=samples)
        self.work.obligations_reverified += 1
        if old.compatible(response, TOL):
            return replace(program, reference_samples=samples)
        result["repairs"].append(reason)
        if self.graph:
            invalidated = self.graph.quarantine(program, self.credit, len(self.archive) + 1,
                                                on_reverify=self.work.recheck)
        else:
            self._revoked.add(_calibration(program))
            invalidated = []
        for i, record in enumerate(self.work.scan(self.archive)):
            if not record.usable or not record.program.response:
                continue
            if not self.graph:
                self.work.obligations_reverified += 1
            if not self._eligible(record):
                if not self.graph:
                    invalidated.append(record.program.binding().key())
                masked = tuple(replace(r, quarantined=True) for r in record.transitions)
                self.archive[i] = replace(record, usable=False, transitions=masked)
        result["invalidated"] = sorted(set(result["invalidated"] + invalidated))
        return program.calibrated(response, decoder.version + 1, reference_samples=samples)

    def run_round(self, pair, world, bridge, key, *, delete_edge=False):
        handle, control = pair
        env, instrument = world
        self.work = VerificationWork()
        primitives = {"read_channel": instrument.read_channel, "read_reference": instrument.read_reference}
        start = len(self.credit.events)
        result = dict(id=key, instrument_handle=handle, control_sig=control, episodes=[],
                      repairs=[], invalidated=[], status="ok", edge_id=None, edge_actions=0)
        program = self.choose(pair, bridge, result, delete_edge=delete_edge)
        bound_decoder = program.decoder if result["edge_id"] else None
        result["policy_id"] = program.policy.policy_id
        fitter = EmpiricalPolicyFitter()
        history = self._records(pair)
        # Keep the transport contract stable. Version its empirical snapshots
        # independently so a refit cannot evict unrelated instrument bindings.
        prior = program.policy
        version = max((r.fitted_policy.version for r in history if r.fitted_policy
                       and r.fitted_policy.policy_id == prior.policy_id), default=prior.version)
        prior = replace(prior, version=version)
        transitions = []
        result.update(contrast_probe=None, overrides=[], evidence_counts=[])
        check = self._pending_checks.get(handle) if program.decoder else None
        if program.decoder and not program.response:
            check = "initial"
        for episode in range(EPISODES):
            trial = f"{key}/{episode}"
            view = dict(env.reset() if episode else env.public_view(), previous=-1, reward=0)
            z = variance = 0.0
            actions = []
            rewards = []
            observations = []
            verdict = EvidenceVerdict.UNRESOLVED
            pending_reference = None
            initial_verdict = None
            reference_check = None
            if program.decoder:
                # Pay to learn the missing alignment when testing a new contrast.
                if episode and not check and not self.monitor.has_both_alignments(control):
                    check = "coverage"
                reference_check = check
                if reference_check:
                    program = self.refit(program, trial, view, primitives, result, reference_check)
                    check = None
                    self._pending_checks.pop(handle, None)
                # A fit validates the instrument response alone. Check even a
                # newly proposed decoder that inherits an existing paid fit.
                valid = program.decodes_references(view)
                if valid:
                    raw = self.read(program.lens, program.decoder.version, trial, view, primitives)
                    z, variance, valid = program.decoder.decode(view, raw)
                    if not reference_check and not (valid and self.monitor.magnitude_supported(control, z)):
                        # Re-decode the same paid readings under the confirmed response.
                        initial_verdict = EvidenceVerdict.UNRESOLVED.value
                        reference_check = "magnitude"
                        program = self.refit(program, trial, view, primitives, result, reference_check)
                        z, variance, valid = program.decoder.decode(view, raw)
                        valid = valid and program.decodes_references(view)
                    if valid and isinstance(instrument, LinearChannelInstrument):
                        x, y = (raw[k] for k in ("xy" if program.channels()[0] == 0 else "yx"))
                        valid = abs(z - (x - y) / program.response.slope) <= 1e-2
                if not valid or not isfinite(z) or abs(z) > 1 + TOL:
                    result["status"] = "invalid_decoder"
                    verdict = EvidenceVerdict.REJECTED
                    program = _fallback(control)

            calibration = program.decoder.version if program.decoder else 0
            latent = z if program.decoder else None
            # A repair at this opening also revokes the previous episode in
            # the current round, before it can enter the next fit.
            if result["repairs"] and program.decoder:
                transitions = [replace(r, quarantined=True) if r.calibration_version != calibration
                               else r for r in transitions]
            evidence = self.clean_transitions(pair, transitions)
            result["evidence_counts"].append(len(evidence))
            if result["status"] == "ok":
                fitted = fitter.update_policy_parameters(prior, evidence)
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
                        action = fitter.select_action(scores, view, latent)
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
                    feedback = control, z, action, public["total"], reward
                    if reference_check:
                        pending_reference = feedback
                    else:
                        verdict = self.monitor.assess(*feedback)
                        if verdict != EvidenceVerdict.VERIFIED:
                            # Feedback arrives after closure. Carry the obligation even
                            # across a round boundary, without upgrading these rows.
                            check = "reward" if verdict == EvidenceVerdict.REJECTED else "ambiguous"
                            self._pending_checks[handle] = check
            if not done:
                raise RuntimeError("Unexpected horizon")
            if result["status"] == "ok":
                # Admit a reference episode only after the checked decoder
                # and the policy both executed successfully for the horizon.
                if pending_reference:
                    self.monitor.observe_reference(*pending_reference)
                    verdict = EvidenceVerdict.VERIFIED
                elif not program.decoder:
                    verdict = EvidenceVerdict.VERIFIED
                if self.graph:
                    self.graph.link_trial(program, trial, verdict)
                transitions.extend(TransitionRecord(
                    trial, handle, calibration, control, t, state["total"], state["previous"],
                    state["reward"], latent, actions[t], rewards[t], fsum(rewards[t:]),
                    verdict=verdict,
                ) for t, state in enumerate(observations))
            else:
                verdict = EvidenceVerdict.REJECTED
            self.credit.record(EconomicEntry(trial, trial, utility=fsum(rewards)))
            result["episodes"].append(dict(actions=actions, U=fsum(rewards),
                                           N_read=int(instrument.cost / READ_COST),
                                           initial_verdict=initial_verdict,
                                           reference_check=reference_check, verdict=verdict.value))

        events = self.credit.events[start:]
        reads = sum(ep["N_read"] for ep in result["episodes"])
        utility = fsum(e.utility for e in events)
        calls = sum(e.llm_calls for e in events)
        cost = fsum(e.c_probe + e.c_llm for e in events)
        if not isclose(cost, calls * CALL_COST + reads * float(READ_COST)):
            raise RuntimeError("Unmetered action")
        usable = result["status"] == "ok" and any(row.is_verified for row in transitions)
        snapshot = None
        if usable:
            program = program.validated()
            snapshot = fitter.update_policy_parameters(replace(prior, lifecycle=VALIDATED),
                                                       self.clean_transitions(pair, transitions))
            result["policy_fit"] = dict(version=snapshot.version, parameters=dict(snapshot.parameters))
            if self.graph:
                self.graph.retain(program, self.credit, len(self.archive) + 1, cost,
                                  on_scan=self.work.check_version)
        self.archive.append(Record(handle, control, program, utility, reads, usable,
                                   tuple(transitions), snapshot))
        result.update(**vars(self.work), pending_check=check,
                      U=utility, C=cost, G=utility - cost, N_read=reads, N_LLM=calls,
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
        world = stream.world(pair, round_idx=i)
        rounds[str(i)] = agent.run_round(pair, world, bridge, prefix + str(i))
    for suffix in ("v", "b"):
        branch = deepcopy(agent)
        for digit, pair in (("4", stream.target), ("5", stream.initial)):
            label = digit + suffix
            world = stream.world(pair, round_idx=int(digit), broken=label == "4b")
            rounds[label] = branch.run_round(pair, world, bridge, prefix + label)

    parts = {part: aggregate([(1, rounds[k]) for k in labels]) for part, labels in PARTS.items()}
    score = aggregate([(1 if part == "source" else 1 / 2, row) for part, row in parts.items()])
    result = dict(rounds=rounds, breakdown=parts, score=score)
    if arm == "G_11":
        branch = deepcopy(agent)
        deleted = branch.run_round(stream.target, stream.world(stream.target, round_idx=4), bridge,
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
    for arm in FACTORIAL:
        score = arms[arm]["score"]
        tariff = Fraction(str(CALL_COST)) * Fraction(score["N_LLM"]) + READ_COST * Fraction(score["N_read"])
        worlds.append(Payoff(Fraction(score["U"]), tariff))
    attribution = {m: dict(phi_H=float(e.phi_H), phi_V=float(e.phi_V), I_HV=float(e.interaction))
                   for m, e in compute_four_world_attribution(*worlds).items()}
    return dict(stream_id=name, target="Q" if Stream(name).target[1] == Q else "P",
                arms=arms, attribution=attribution)
