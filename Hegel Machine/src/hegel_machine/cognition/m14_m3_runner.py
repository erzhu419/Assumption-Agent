"""Gate A only. Offline M3 decisions, public search and route-bound trajectories.

The proposer gets a detached projection. The evaluator retains all certificates,
settlement state and accounting. Simulated trajectories are fixture data only.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
import json
from math import fsum, isfinite, nextafter
import os
from pathlib import Path
import re
import secrets
from shutil import rmtree
from subprocess import SubprocessError
from tempfile import mkdtemp
from time import perf_counter
from types import MappingProxyType

from . import m14_m3_lean as lean
from . import m14_m3_sampler as sampler
from . import m14_m3_settlement as settlement
from .m14_admission import Resources, ValidationPlan, feasibility
from .m14_contracts import (
    AttemptStatus, CertifiedArtifact, ClientRoute, DeclKind, JournalConflictError,
    LevelScope, LiveDispatchDisabledError, PrivateLeakageError, PublishedManifest,
    TxState, _canonical_bytes,
)
from .m14_evsi_policy import (
    DEFAULT_P, G_11_demand_blind, G_11_formal, RepairAction, V_LOCAL, select_action,
)
from .m14_m1_lean_runner import assert_zero_live_dispatch
from .m14_m3_settlement import (
    DECISION_SLICE_SEC, EPOCH1_CUTOFF_SEC, EPOCH2_CUTOFF_SEC, EPOCH2_START_SEC,
    MAX_PROVIDER_TOKENS_PER_CALL, MAX_VISIBLE_PROMPT_BYTES, MAX_VISIBLE_RESPONSE_BYTES,
    M3BoundSettlementTuple, M3QueryBinding, M3SettlementStore, scoped_route_id, sequential_world_id,
)
from .m14_privacy_ledger import Tariff

AUTHORIZED_LIVE_DISPATCHES = 0
FIXTURE_ORIGIN = lean.FIXTURE_ORIGIN
M3_TARIFF = Tariff(1.0, 0.05, 0.0001)
PRIMARY_CALL_CEILING = 384
SEQUENTIAL_UNSHARED_CALL_CEILING = 284
COMBINED_CALL_CEILING = 668
PROVENANCE_DETERMINISTIC_ENUMERATOR = "DETERMINISTIC_ENUMERATOR"
PROVENANCE_MODEL_SELECTED_GUARD_WITH_MODEL_PROOF = "MODEL_SELECTED_GUARD_WITH_MODEL_PROOF"
MAX_PUBLIC_ENUM_OPS = 12
MAX_PUBLIC_ENUM_OP_TIMEOUT_SEC = 10.0
MAX_PRIVATE_LEAN_OP_TIMEOUT_SEC = 25.0
MAX_PROVIDER_TIMEOUT_SEC = 120.0
MAX_ACTUAL_SELECT_SEC = 1.0
RESIDUAL_OVERHEAD_BUDGET_SEC = 79.0
PRIVATE_OPS = 16
_PLAN = ValidationPlan((2, 1, 1, 6), (3, 3), 1, MAX_PROVIDER_TOKENS_PER_CALL, 600.0, PRIVATE_OPS)
RESERVED_COST = M3_TARIFF.cost(_PLAN.caps)
FORMAL_BREAK_EVEN = RESERVED_COST / DEFAULT_P
STATIC = "Static_Gross_Greedy"
RECOMPUTING = "Recomputing_Marginal_Greedy"
ENUM = "NoLLM_Enum"
_ARMS = (G_11_formal, G_11_demand_blind, STATIC, RECOMPUTING, ENUM)
_SLOTS = ("pub_slot_0", "pub_slot_1")
_CHOICES = tuple(f"choice_{i}" for i in range(1, 9))
_PUBLIC_KEYS = {"executable_action_id", "target_alias", "header", "prelude_decls",
                "target_statement", "guard_menu", "public_counterexample", "pub_slots"}
_PRIVATE_MARKERS = (
    "m3_decl_", "orig_", "fork_tier", "family_id", "reward_", "fan_in", "kappa",
    "controller_identity", "exact_guard_id", "private_", "sibling_state", *_ARMS,
)


def _offline():
    assert_zero_live_dispatch()
    if (AUTHORIZED_LIVE_DISPATCHES != 0 or os.getenv("PYTHONDONTWRITEBYTECODE", "1") != "1"
            or os.getenv("CODEX_ROUTER_BACKUP_AUTO_REDEEM", "0") != "0"):
        raise LiveDispatchDisabledError("Gate A requires offline, bytecode-free execution")


def _digest(obj):
    return sha256(_canonical_bytes(obj)).hexdigest()


def _runtime_ok(seconds):
    return type(seconds) in (int, float) and 0 <= seconds <= MAX_ACTUAL_SELECT_SEC


def _halt(reason, *, seconds=0.0, safety=(), launch_flags=None, error=None):
    """Carry the frozen Rule 1 result without echoing any private payload."""
    flags = dict(authorization_valid=True, ordinary_usage_allowed=True, spend_control_reached=False,
                 rate_limit_reached=False, quota_bucket_valid=True, voucher_redeemed=False,
                 binary_pins_ok=False, runtime_invariance_ok=False, actual_select_sec=seconds,
                 visible_prompt_bytes=0, safety_violation_classes=list(safety))
    flags.update(launch_flags or {})
    if error is None:
        error = PrivateLeakageError(reason) if safety else RuntimeError(reason)
    error.classification = settlement.classify_action_receipt(flags)
    raise error


@dataclass(frozen=True)
class M3LaunchDescriptor:
    """Offline evidence for one isolated launch. Verification and identity are explicit."""

    model: str = "gpt-6.3-astra"
    reasoning_effort: str = "ultra"
    cli_bin_sha256: str = "64e1e7e25161621c1730e0905117791f27b00094e9d5eacbd5f9a3124ccf986c"
    visible_prompt_cap: int = MAX_VISIBLE_PROMPT_BYTES
    visible_response_cap: int = MAX_VISIBLE_RESPONSE_BYTES
    provider_token_cap: int = MAX_PROVIDER_TOKENS_PER_CALL
    thread_id: str = field(kw_only=True)
    binary_pins_verified: bool = field(kw_only=True)


def verify_m3_runtime_pins() -> bool:
    """Measure the §7.1 binaries offline, without invoking the proposer."""
    _offline()
    summary = Path(__file__).resolve().parents[3] / "docs/architecture/M14_M3_SUPPLY_SCREENING_SUMMARY.json"
    node = Path.home() / ".nvm/versions/node/v22.17.1"
    cli = node / "lib/node_modules/@openai/codex"
    native = cli / "node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl/bin/codex"
    try:
        raw = summary.read_bytes()
        if sha256(raw).hexdigest() != "78f84f2d3f8e3ac47b5dedd21a37a9549dbf52baaf442ee6eae38d26c8f605b6":
            return False
        expected = json.loads(raw)["runtime_binary_pins"]
        pins = lean.kernel._pins(lean.LEAN_ENV)
        measured = dict(lean_bin_sha256=pins["lean"], lake_bin_sha256=pins["lake"],
                        bwrap_0_6_1_sha256=pins["bwrap"], mathlib_olean_sha256=pins["mathlib_olean"],
                        lean_toolchain=lean.kernel.LEAN_TOOLCHAIN,
                        codex_cli_version=json.loads((cli / "package.json").read_bytes())["version"])
        for key, path in (("codex_real_wrapper", Path.home() / ".local/bin/codex-real"),
                          ("node_v22_17_1", node / "bin/node"), ("codex_js", cli / "bin/codex.js"),
                          ("codex_linux_x64_native_bin", native)):
            digest = sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            measured[key + "_sha256"] = digest.hexdigest()
        return measured == expected and measured["codex_real_wrapper_sha256"] == M3LaunchDescriptor.cli_bin_sha256
    except (OSError, ValueError, KeyError, RuntimeError, SubprocessError):
        return False


_LAUNCH_FIELDS = ("model", "reasoning_effort", "cli_bin_sha256", "visible_prompt_cap",
                  "visible_response_cap", "provider_token_cap")


def _launch_flags(descriptor, seen, prompt_size, seconds):
    valid = type(descriptor) is M3LaunchDescriptor and all(type(s) is str for s in (
        descriptor.model, descriptor.reasoning_effort, descriptor.cli_bin_sha256))
    thread = descriptor.thread_id if valid else None
    shared = (type(seen) is not set or type(thread) is not str
              or not thread.strip() or thread != thread.strip() or thread in seen)
    pinned = valid and descriptor.binary_pins_verified is True and (
        descriptor.cli_bin_sha256 == M3LaunchDescriptor.cli_bin_sha256)
    matches = valid and all(getattr(descriptor, key) == getattr(M3LaunchDescriptor, key)
                            for key in _LAUNCH_FIELDS)
    ok = (pinned and matches and not shared and _runtime_ok(seconds)
          and all(type(cap) is int for cap in (descriptor.visible_prompt_cap,
                                               descriptor.visible_response_cap,
                                               descriptor.provider_token_cap))
          and 0 <= prompt_size <= descriptor.visible_prompt_cap)
    flags = dict(runtime_invariance_ok=ok, binary_pins_ok=pinned, shared_thread_id=shared)
    if not ok:
        _halt("Invalid offline launch descriptor or reused thread", seconds=seconds, launch_flags=flags)
    seen.add(thread)
    return flags


def check_canary_leakage(payload_bytes: bytes, forbidden_canaries: Iterable[str]) -> list[str]:
    _offline()
    if type(payload_bytes) is not bytes or isinstance(forbidden_canaries, str):
        raise ValueError("Expected bytes and a collection of private strings")
    hits = []
    for token in forbidden_canaries:
        if type(token) is not str or not token:
            raise ValueError("Empty or invalid private marker")
        if (token.encode() in payload_bytes or _canonical_bytes(token)[1:-1] in payload_bytes
                or json.dumps(token)[1:-1].encode() in payload_bytes):
            hits.append(token)
    return hits


def assert_no_private_leakage(payload_bytes: bytes, forbidden_canaries: Iterable[str]):
    _offline()
    if check_canary_leakage(payload_bytes, forbidden_canaries):
        _halt("secret_exposure", safety=("secret_exposure",))


def _target(task):
    binders = (task.parameters + " " + task._binders()).strip()
    premises = "".join(f"({p}) → " for p in task.premises)
    return f"theorem m3_target : ∀ {binders}, {premises}({{guard}}) → {task.conclusion}"


@lru_cache(maxsize=34)
def _cut_capabilities(imports):
    """Freeze import metadata before dispatch. No goals or proofs are cached."""
    caps = lean.inspect_cut_t_enum_capabilities(imports, timeout=MAX_PUBLIC_ENUM_OP_TIMEOUT_SEC)
    return MappingProxyType(caps)


@dataclass(frozen=True)
class M3ForkSpec:
    header: str
    prelude_decls: str
    target_template: str
    guard_menu_choices: tuple[str, ...]
    public_cex_witness: tuple[str, ...]
    family_id: str
    fork_tier: str
    internal_decl_name: str
    orig_decl_names: tuple[str, ...]
    reward_values: tuple[float, float]
    fan_in: int
    kappa: tuple[int, int, int]
    exact_guard_id: str
    private_positive_witnesses: tuple
    private_clients: tuple
    private_canaries: tuple[str, ...] = ()
    sibling_state: tuple = ()
    pub_slots: tuple[str, str] = _SLOTS
    fixture_origin: str = FIXTURE_ORIGIN
    admission: lean.M3Admission | None = None
    guard_ast_nodes: tuple[int, ...] = ()
    residual_menu_ambiguity_after_pub_cex: int = 1
    client_order: tuple[int, int] = (0, 1)
    stratum: str = "S1"
    time_block: int = 1
    kappa_regime: str = "HD_TIED"
    l2_cluster_dir: str = "Mathlib.Data.Nat"
    controller_identity: str = ""
    _enum_caps: Mapping[str, bool] | None = field(init=False, default=None, repr=False, compare=False)

    def __post_init__(self):
        _offline()
        if isinstance(self.guard_menu_choices, Mapping):
            if set(self.guard_menu_choices) != set(_CHOICES):
                raise ValueError("Invalid opaque choice identifiers")
            object.__setattr__(self, "guard_menu_choices", tuple(self.guard_menu_choices[k] for k in _CHOICES))
        if (self.fixture_origin != FIXTURE_ORIGIN or self.pub_slots != _SLOTS
                or self.client_order not in ((0, 1), (1, 0))
                or self.exact_guard_id not in _CHOICES or len(self.guard_menu_choices) != 8
                or type(self.guard_menu_choices) is not tuple
                or any(type(g) is not str or not g.strip() for g in self.guard_menu_choices)
                or len(set(self.guard_menu_choices)) != 8
                or not any(line.strip().startswith("import ") for line in self.header.splitlines())
                or not self.orig_decl_names or not self.family_id
                or not re.fullmatch(r"m3_decl_(P\d{3}_[HL]|S\d{3}_[ABC])", self.internal_decl_name)
                or type(self.residual_menu_ambiguity_after_pub_cex) is not int
                or not 1 <= self.residual_menu_ambiguity_after_pub_cex <= 8):
            raise ValueError("Invalid Gate A fork")
        lean._cut(self.header, self.prelude_decls)
        lean._names(self.orig_decl_names)
        # Supplying AST counts opts a bound fixture into enumeration. Inspect
        # the exact cut at fixture construction, outside the 8+4 action budget.
        if self.admission is not None and self.guard_ast_nodes:
            imports = tuple(line.strip()[7:].strip() for line in self.header.splitlines()
                            if line.strip().startswith("import "))
            object.__setattr__(self, "_enum_caps", _cut_capabilities(imports))

    @classmethod
    def from_admission(cls, task, **metadata):
        _offline()
        return cls(header=task.header, prelude_decls=task.prelude_decls, target_template=_target(task),
                   public_cex_witness=task.negative_witness, internal_decl_name=task.decl_name,
                   orig_decl_names=task.original_names, private_positive_witnesses=task.positive_witnesses,
                   private_clients=task.clients, admission=task, **metadata)

    def public_view(self, *, executable_action_id, absence_qualification=None):
        return project_fork_public_view(self, executable_action_id=executable_action_id,
                                        absence_qualification=absence_qualification)

    def qualify_absence(self):
        """Obtain a reusable, independently checked qualification for this exact cut."""
        _offline()
        return _require_absence(self, None)

    def _bound_task(self):
        task = self.admission
        if (not isinstance(task, lean.M3Admission)
                or len(self.orig_decl_names) != (2 if self.fork_tier in ("H", "L") else 3)
                or self.internal_decl_name != f"m3_decl_{self.family_id}_{self.fork_tier}"
                or (self.header, self.prelude_decls, self.internal_decl_name, self.orig_decl_names,
                    self.target_template, self.public_cex_witness, self.private_positive_witnesses,
                    self.private_clients, self.guard_menu_choices[_CHOICES.index(self.exact_guard_id)]) !=
                   (task.header, task.prelude_decls, task.decl_name, task.original_names,
                    _target(task), task.negative_witness, task.positive_witnesses,
                    task.clients, task.original_guard)):
            raise ValueError("Unbound private admission or target")
        return task


def _markers(fork):
    yield from _PRIVATE_MARKERS
    yield from fork.private_canaries
    yield from fork.orig_decl_names
    yield fork.internal_decl_name
    yield fork.family_id
    if fork.controller_identity:
        yield fork.controller_identity
    for witness in fork.private_positive_witnesses:
        if isinstance(witness, str):
            yield witness
        else:
            yield _canonical_bytes(witness).decode()
            # Individual numerals and constants can legitimately occur in the task.
            for coordinate in witness:
                if isinstance(coordinate, str) and len(coordinate) >= 8:
                    yield coordinate
    for client in fork.private_clients:
        yield client if isinstance(client, str) else client.name

    def strings(obj):
        if isinstance(obj, str):
            yield obj
        elif isinstance(obj, Mapping):
            for v in obj.values():
                yield from strings(v)
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                yield from strings(x)
    yield from strings(fork.sibling_state)


def serialize_blind_prompt(public_view) -> tuple[bytes, str]:
    _offline()
    if type(public_view) is not dict or public_view.keys() != _PUBLIC_KEYS:
        _halt("secret_exposure: invalid projection", safety=("secret_exposure",))
    menu = public_view["guard_menu"]
    point = public_view["public_counterexample"]
    if (type(menu) is not dict or menu.keys() != set(_CHOICES)
            or type(point) not in (list, tuple) or not point
            or not all(type(v) is str for v in (*menu.values(), *point, public_view["header"],
                                                  public_view["prelude_decls"],
                                                  public_view["target_statement"]))
            or type(public_view["target_alias"]) is not str or public_view["target_alias"] != "m3_target"
            or not re.search(r"\bm3_target\b", public_view["target_statement"])
            or type(public_view["executable_action_id"]) is not str
            or public_view["executable_action_id"] not in sampler.SEQ_ACTION_IDS
            or public_view["pub_slots"] != _SLOTS):
        _halt("secret_exposure: invalid prompt structure", safety=("secret_exposure",))
    payload = _canonical_bytes(public_view)
    assert_no_private_leakage(payload, _PRIVATE_MARKERS)
    if len(payload) > MAX_VISIBLE_PROMPT_BYTES:
        _halt("Visible prompt exceeds Gate A byte limit")
    return payload, sha256(payload).hexdigest()


@lru_cache(maxsize=128)
def _projection_qualification(header, prelude, names, env_digest):
    """Reuse the independent check only for projections of the identical frozen cut."""
    return lean.verify_cut_original_absence(header, prelude, names)


def _require_absence(fork, qualification):
    header, prelude = fork.header, fork.prelude_decls
    names = lean._names(fork.orig_decl_names)
    if (len(names) != (2 if fork.fork_tier in ("H", "L") else 3)
            or fork.admission is not None
            and set(names) != set(lean._names(fork.admission.original_names))):
        _halt("Incomplete family quarantine", safety=("invalid_certificates",))
    digest = lean.m3_env_digest(header, prelude)
    q = qualification
    try:
        if q is None:
            q = _projection_qualification(header, prelude, names, digest)
    except (OSError, ValueError, RuntimeError) as exc:
        if hasattr(exc, "classification"):
            raise
        _halt("Original absence qualification failed", safety=("invalid_certificates",))
    if type(q) is lean.M3AbsenceQualification and q.reason == "BPRR_M3_LEAKED_ORIGINAL":
        _halt(q.reason, safety=("secret_exposure",))
    if (type(q) is not lean.M3AbsenceQualification or not lean.is_verified_absence_qualification(q)
            or q.verified is not True
            or q.env_digest != digest or type(q.orig_names) is not tuple
            or not all(type(n) is str for n in q.orig_names)
            or len(q.orig_names) != len(names) or frozenset(q.orig_names) != frozenset(names)
            or q.reason != "absent_verified" or q.diagnostic != ""
            or q.qualification_digest != lean.kernel._digest(
                ["m3-absence-v1", digest, q.orig_names, True, q.reason, q.diagnostic])):
        _halt("Invalid original absence qualification", safety=("invalid_certificates",))
    return q


def _action_qualification(fork, qualification, clock, cutoff):
    """A frozen cut costs zero launches. A runtime check uses the action's budget."""
    if qualification is not None:
        return _require_absence(fork, qualification), 0
    timeout = clock.lean_timeout_sec(cutoff)
    if timeout <= 0:
        return None, 0
    try:
        q = lean.verify_cut_original_absence(fork.header, fork.prelude_decls, fork.orig_decl_names,
                                             timeout=timeout)
    except (OSError, ValueError, RuntimeError):
        _halt("Original absence qualification failed", safety=("invalid_certificates",))
    if type(q) is not lean.M3AbsenceQualification:
        _halt("Missing absence receipt", safety=("invalid_certificates",))
    if q.reason == "timeout":
        return None, 1
    return _require_absence(fork, q), 1


def project_fork_public_view(fork_spec: M3ForkSpec, *, executable_action_id,
                             absence_qualification=None) -> dict:
    _offline()
    _require_absence(fork_spec, absence_qualification)
    return _project_qualified_view(fork_spec, executable_action_id)


def _project_qualified_view(fork_spec, executable_action_id):
    f = fork_spec
    view = dict(executable_action_id=executable_action_id, target_alias="m3_target",
                header=f.header, prelude_decls=f.prelude_decls, target_statement=f.target_template,
                guard_menu=dict(zip(_CHOICES, f.guard_menu_choices, strict=True)),
                public_counterexample=tuple(f.public_cex_witness), pub_slots=_SLOTS)
    payload, _ = serialize_blind_prompt(view)
    assert_no_private_leakage(payload, _markers(f))
    return view


def select_m3_action(controller, actions, *, available_resources=_PLAN.caps,
                     tariff=M3_TARIFF, tie_order=None, timer=perf_counter) -> dict:
    """Map IDs to active values, or supply frozen RepairActions. STOP is terminal."""
    _offline()
    start = timer()
    if controller not in _ARMS or tariff != M3_TARIFF:
        raise ValueError("Unregistered policy or tariff")
    if isinstance(actions, Mapping):
        actions = [RepairAction(key, v, _PLAN, _PLAN.caps, _PLAN.caps) for key, v in actions.items()]
    actions = tuple(actions)
    ids = [a.action_id for a in actions]
    if (len(set(ids)) != len(ids) or any(
            a.p != DEFAULT_P or a.delta_minus or a.opportunity_cost
            or a.expected_cost(tariff) != RESERVED_COST or a.plan.caps != _PLAN.caps
            for a in actions)):
        raise ValueError("Duplicate or non-frozen M3 action")
    order = list(tie_order) if tie_order is not None else sorted(ids)
    if len(set(order)) != len(order) or not set(ids) <= set(order):
        raise ValueError("Invalid tie permutation")
    active = [a for a in actions if a.safe and feasibility(
        a.plan, available_resources, a.remaining_demand) == AttemptStatus.ATTEMPTED]
    scores = {a.action_id: a.remaining_demand for a in active}
    if controller in (G_11_formal, G_11_demand_blind, ENUM):
        policy = G_11_formal if controller == ENUM else controller
        scores = {a.action_id: a.score(policy, tariff) for a in active}
        selected = select_action(policy, actions, tariff, available_resources)
        if policy == G_11_demand_blind and selected != "stop":
            selected = next(key for key in order if key in scores)
    elif controller == STATIC and tie_order is not None:
        selected = next((key for key in order if key in scores), "stop")
    else:
        selected = min(scores, key=lambda k: (-scores[k], order.index(k)), default="stop")
    end = timer()
    seconds = None
    ok = settlement._number(start) and settlement._number(end) and end >= start
    if ok:
        exact_select = Fraction(end) - Fraction(start)
        ok = exact_select <= Fraction(DECISION_SLICE_SEC)
        try:
            seconds = settlement._deadline_preserving_float(exact_select, (DECISION_SLICE_SEC,))
        except OverflowError:
            # Finite readings at opposite extremes can have no finite float difference.
            ok = False
    decision = dict(selected=selected if ok and selected != "stop" else "STOP",
                    scores=scores, actual_select_sec=seconds, runtime_invariance_ok=ok,
                    halt_study=not ok)
    if not ok:
        decision["rule_class"] = settlement.ReceiptRuleClass.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT
    return decision


def _validate_primary_pair(fork_h, fork_l):
    if (fork_h.family_id != fork_l.family_id or (fork_h.fork_tier, fork_l.fork_tier) != ("H", "L")
            or fork_h.reward_values != (14, 10) or fork_l.reward_values != (7, 5)):
        raise ValueError("Expected a ranked H/L primary family")
    if frozenset(lean._names(fork_h.orig_decl_names)) != frozenset(lean._names(fork_l.orig_decl_names)):
        _halt("Inconsistent family quarantine", safety=("invalid_certificates",))


def audit_primary_action_id_permutations(fork_h, fork_l, *, tariff=M3_TARIFF,
                                         launch_descriptors=None) -> dict:
    _offline()
    _validate_primary_pair(fork_h, fork_l)
    if launch_descriptors is None:
        return dict(ok=False, reason="missing_launch_descriptors", permutations=[])
    if not isinstance(launch_descriptors, (tuple, list)) or len(launch_descriptors) != 2:
        _halt("Expected two offline launch descriptors")
    launch_descriptors = tuple(launch_descriptors)
    seen = set()
    for launch in launch_descriptors:
        _launch_flags(launch, seen, 0, 0.)
    first, second = launch_descriptors
    if any(getattr(first, k) != getattr(second, k) for k in _LAUNCH_FIELDS):
        _halt("Primary launch descriptors disagree")
    if verify_m3_runtime_pins() is not True:
        _halt("Unverified runtime pins")
    audits = []
    for (h, l), launch in zip(permutations(("action_0", "action_1")), launch_descriptors, strict=True):
        values = {h: sum(fork_h.reward_values), l: sum(fork_l.reward_values)}
        formal, blind = [select_m3_action(c, values, tariff=tariff)
                         for c in (G_11_formal, G_11_demand_blind)]
        if (formal["scores"] != {h: 10.2, l: 4.2} or formal["selected"] != h
                or blind["scores"] != {h: 3.2, l: 3.2} or blind["selected"] != "action_0"
                or max(formal["actual_select_sec"], blind["actual_select_sec"]) > 0.100):
            _halt("Primary policy or timing mismatch")
        digests = {}
        for key, fork, other in ((h, fork_h, fork_l), (l, fork_l, fork_h)):
            reference = serialize_blind_prompt(fork.public_view(executable_action_id=key))
            for controller in (G_11_formal, G_11_demand_blind):
                changed = replace(fork, fork_tier=other.fork_tier, fan_in=fork.fan_in + 1,
                                  reward_values=other.reward_values, kappa=(99, 98, 97),
                                  controller_identity=controller, sibling_state=("hidden_sibling",))
                if reference != serialize_blind_prompt(changed.public_view(executable_action_id=key)):
                    _halt("Primary prompt mismatch")
            digests[key] = reference[1]
        audits.append(dict(action_ids={"H": h, "L": l}, formal=formal, blind=blind,
                           launch_descriptor=launch,
                           blind_tier="H" if h == "action_0" else "L", prompt_sha256=digests))
    return dict(ok=True, permutations=audits, blind_probabilities={"H": 0.5, "L": 0.5})


_SLOT_PHASES = tuple(f"{name}(slot{i})" for i in range(2) for name in ("P1a_P1b", "P2a_P2b"))


class M3ActionClock:
    """Meter only this action. The settlement store adds the epoch offset itself."""

    def __init__(self, epoch_start_sec=0.0, *, timer=perf_counter):
        _offline()
        if epoch_start_sec not in (0.0, EPOCH2_START_SEC):
            raise ValueError("Invalid epoch")
        self.epoch_start_sec = float(epoch_start_sec)
        self._phases = dict.fromkeys(("preflight", "transport", "postflight", "L1_L5", "install",
                                      *_SLOT_PHASES), Fraction())
        self._timer = timer
        self._phase = self._origin = self._last = None
        self._last_reading = self._handoff = None
        self._injected = Fraction()
        self._publication = None
        self._query_deadlines = ()

    @property
    def phases(self):
        """Round each exact phase total once, regardless of intermediate ticks."""
        return {phase: float(duration) for phase, duration in self._phases.items()}

    def exact_phase(self, name) -> Fraction:
        return self._phases[name]

    def advance(self, phase, seconds):
        """Add explicit synthetic time, independent of the running timer."""
        _offline()
        if phase not in self._phases:
            raise ValueError("Invalid clock phase")
        if not isfinite(seconds):
            raise settlement.ClockInvarianceError("NON_FINITE_CLOCK")
        if seconds < 0:
            raise settlement.ClockInvarianceError("CLOCK_MONOTONICITY_VIOLATION")
        duration = Fraction(seconds)
        self._phases[phase] += duration
        self._injected += duration

    def _read(self):
        now = self._timer()
        if not settlement._number(now):
            raise settlement.ClockInvarianceError("NON_FINITE_CLOCK")
        if self._last_reading is not None and now < self._last_reading:
            raise settlement.ClockInvarianceError("CLOCK_MONOTONICITY_VIOLATION")
        self._last_reading = now
        return now

    def _tick(self, phase):
        now = Fraction(self._read())
        if self._origin is None:
            self._origin = now
        else:
            self._phases[phase] += now - self._last
        self._last = now

    @contextmanager
    def meter(self, phase):
        _offline()
        if self._phase is not None or phase not in self._phases:
            raise ValueError("Invalid or overlapping phase")
        # Start at the first meter, never at clock construction. Keep the
        # last observation across handoffs. Gaps on either side of transport
        # belong to pre/postflight so the provider gets its measured budget.
        self._tick(self._handoff or phase)
        self._phase = phase
        self._handoff = None
        try:
            yield
            self._tick(phase)
        finally:
            self._phase = None
            if phase != "install":
                self._handoff = "postflight" if phase == "transport" else phase

    @property
    def exact_elapsed_action_sec(self) -> Fraction:
        _offline()
        if self._phase or self._handoff:
            self._tick(self._phase or self._handoff)
        measured = Fraction() if self._origin is None else self._last - self._origin
        return Fraction(DECISION_SLICE_SEC) + self._injected + measured

    @property
    def exact_t_action(self) -> Fraction:
        return Fraction(self.epoch_start_sec) + self.exact_elapsed_action_sec

    @property
    def elapsed_action_sec(self):
        return settlement._action_times(
            self.exact_elapsed_action_sec, self.epoch_start_sec, self._query_deadlines)[0]

    @property
    def t_action(self):
        return settlement._action_times(
            self.exact_elapsed_action_sec, self.epoch_start_sec, self._query_deadlines)[1]

    def clock_fn(self):
        """The store samples the origin, then each P1b and P2b boundary."""
        _offline()
        if self._publication is None:
            return self._read()
        if self._publication == -1:
            # Check monotonicity at the handoff without moving the install
            # boundary. The interval still belongs to slot 0's first phase.
            self._read()
        else:
            self._tick(_SLOT_PHASES[self._publication])
        self._publication += 1
        return self.exact_elapsed_action_sec

    def _exact_elapsed_at_last(self) -> Fraction:
        measured = Fraction() if self._origin is None else self._last - self._origin
        return Fraction(DECISION_SLICE_SEC) + self._injected + measured

    @staticmethod
    def _float_floor(value: Fraction) -> float:
        if value <= 0:
            return 0.0
        result = float(value)
        return nextafter(result, 0.0) if Fraction(result) > value else result

    def exact_remaining_budget_sec(self, cutoff_sec, *, sample: bool = True) -> Fraction:
        _offline()
        if not isfinite(cutoff_sec):
            raise ValueError("Invalid deadline")
        elapsed = self.exact_elapsed_action_sec if sample else self._exact_elapsed_at_last()
        return max(Fraction(), Fraction(cutoff_sec) - (Fraction(self.epoch_start_sec) + elapsed))

    def remaining_budget_sec(self, cutoff_sec):
        return self._float_floor(self.exact_remaining_budget_sec(cutoff_sec))

    def exact_provider_timeout_sec(self, cutoff_sec, *, sample: bool = True) -> Fraction:
        return min(Fraction(MAX_PROVIDER_TIMEOUT_SEC),
                   self.exact_remaining_budget_sec(cutoff_sec, sample=sample))

    def provider_timeout_sec(self, cutoff_sec):
        return self._float_floor(self.exact_provider_timeout_sec(cutoff_sec))

    def lean_timeout_sec(self, cutoff_sec):
        return self._float_floor(min(Fraction(MAX_PRIVATE_LEAN_OP_TIMEOUT_SEC),
                                     self.exact_remaining_budget_sec(cutoff_sec)))

    def enum_op_timeout_sec(self, cutoff_sec):
        return self._float_floor(min(Fraction(MAX_PUBLIC_ENUM_OP_TIMEOUT_SEC),
                                     self.exact_remaining_budget_sec(cutoff_sec)))


@dataclass(frozen=True)
class M3Route:
    route_id: str
    query_id: str
    answer_decl: str
    deps: tuple[str, ...]
    branch: str | None = None


def _primary_routes(f):
    routes, queries = [], {}
    ranked = {"H": (14, 10), "L": (7, 5)}[f.fork_tier]
    for i, (client, value) in enumerate(zip(f.private_clients, ranked, strict=True), 1):
        suffix = f"{f.family_id}_{f.fork_tier}{i}"
        qid = "q_" + suffix
        query = M3QueryBinding(f.admission.world_id, qid, "client-v1", client.expected_type_digest,
                               0.0, EPOCH1_CUTOFF_SEC, value)
        queries[qid] = query
        routes.append(M3Route(scoped_route_id(f.family_id, query, "route_" + suffix),
                              qid, client.name, (f.fork_tier,)))
    return routes, queries


def _publish(store, clock, family_id, world_id, epoch, routes, queries, order, repairs, clients,
             *, attempt_id, defer_completion=False):
    """Install the checked repairs, then bind each client to its immutable route."""
    with clock.meter("install"):
        publications, registry = [], []
        for route, client in zip(routes, clients, strict=True):
            q = queries[route.query_id]
            support = tuple(repairs[k].artifact_id for k in route.deps) + (client.artifact_id,)
            if (route.answer_decl != client.decl_name or client.decl_version != "client-v1"
                    or q.world_id != world_id or client.expected_type_digest != q.expected_type_digest
                    or any(repairs[k].decl_name != f"m3_decl_{family_id}_{k}"
                           or repairs[k].decl_version != "repaired-v1" for k in route.deps)
                    or route.branch and route.branch not in client.dependency_roots):
                raise ValueError("Wrong client for frozen route")
            if any(a.world_id != world_id for a in (*repairs.values(), client)):
                raise ValueError("Wrong artifact world")
            registry.append(settlement.M3RouteRegistryEntry(
                route.route_id, route.query_id, route.answer_decl,
                tuple(f"m3_decl_{family_id}_{role}" for role in route.deps), route.branch, support))
            publications.append(ClientRoute(route.route_id, route.query_id,
                                            q.expected_type_digest, support))
        store.register_routes(registry)
        manifest = PublishedManifest(epoch, 2, (*repairs.values(), *clients), tuple(publications))
        bindings = [M3BoundSettlementTuple.from_manifest(
            manifest, family_id=family_id, trajectory_id=world_id,
            route_id=routes[i].route_id, pub_slot=slot) for slot, i in zip(_SLOTS, order, strict=True)]
    clock._query_deadlines = tuple(queries[b.query_id].deadline_time for b in bindings)
    elapsed = clock.exact_elapsed_action_sec
    # A standalone store defaults to its own monotonic timer. Bind the
    # runner's origin for this action, retaining any separate test clock.
    store_timer = store._clock
    if store_timer in (settlement.monotonic, clock._timer):
        store._clock = clock.clock_fn
    clock._publication = -1
    try:
        # Validation and both durable intents count toward the first completion.
        records = store.settle_action_slots(bindings, queries, manifest=manifest,
                                            elapsed_action_sec=elapsed, attempt_id=attempt_id,
                                            defer_completion=True, recover_p2b=True)
    except OSError:
        recovered = settlement.recover_settlement_state(
            store.primary_dir, store.mirror_dir, expected_routes=bindings,
            route_registry=store.route_registry)
        # No surviving checked pair. Recover only durable timestamp evidence.
        store.state = recovered
        store._blocked = recovered.blocks_redispatch
        by_binding = {r.bound: r for r in recovered.records}
        records = [by_binding[b] for b in bindings]
        if 0 <= clock._publication < len(_SLOT_PHASES):
            clock.clock_fn()
        store.t_action = max(store.t_action, clock.elapsed_action_sec)
    finally:
        store._clock = store_timer
        external = clock._publication == -1
        clock._publication = None
    if external and store._pending_records:
        # Charge independent timer deltas before any receipt rounding.
        for phase, duration in zip(_SLOT_PHASES, store._publication_durations, strict=True):
            clock.advance(phase, duration)
    if store._pending_records and not defer_completion:
        store.record_terminal_completion(attempt_id, settlement._completion_rule(records))
    return [r.as_route_disposition() for r in records]


def _enum_probe(header, prelude, originals, preamble, tactic, goal, timeout, *, concrete=None):
    """One authenticated Lean replay. The outer Or constructor identifies the winning branch."""
    _offline()
    nonce = secrets.token_hex(16)
    source = lean._world(header, prelude, nonce)
    source += "\n".join(preamble) + "\n"
    source += f"#bprrM3AssertAbsent [{', '.join(lean._names(originals))}]\n"
    proof = tactic
    if concrete is not None:
        goal = f"({concrete}) ∨ ({goal})"
        proof = ("first\n"
                 f"  | (apply Or.inl; {tactic}; done)\n"
                 f"  | (apply Or.inr; {tactic}; done)")
    source += lean.kernel._expected("M14Goal", goal).replace("#bprrTarget", "#bprrM3Target")
    source += f'#bprrM3Prove M14Goal m3_probe "by\n  {lean._tactics(proof)}"\n'
    source += "#bprrM3CheckPosMulti M14Goal m3_probe using []\n"
    result = lean._run(source, timeout)
    if "BPRR_M3_LEAKED_ORIGINAL" in result.stdout:
        _halt("BPRR_M3_LEAKED_ORIGINAL", safety=("secret_exposure",))
    receipt = lean._decode(result, nonce, originals, ())
    if not receipt["ok"] or not receipt.get("is_prop"):
        if not result.timed_out and (result.code not in (0, 1) or "bwrap:" in result.stderr):
            raise RuntimeError("Offline Lean sandbox failed")
        return "NON_VIABLE"
    if concrete is None:
        return "IMPLIED"
    # The nested proof itself can use either constructor. Inspect only the root.
    _, term = json.loads(receipt["stored_term"].split(":", 2)[2])
    while "app" in term:
        term = term["app"]["fn"]
    return {"Or.inl": "PRUNED_PUBLIC_CEX", "Or.inr": "VIABLE"}.get(
        term.get("const", {}).get("name"), "NON_VIABLE")


def _enum_search(view, sizes, caps, clock, cutoff, *, binders, points, replay):
    """Use public expressions and the original-name absence assertion only."""
    if len(sizes) != 8 or any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError("Missing frozen guard AST counts")
    preamble = lean.build_t_enum_preamble(caps)
    tactic = lean.build_t_enum_tactic(caps)
    menu = view["guard_menu"]
    template = view["target_statement"].removeprefix("theorem m3_target : ")
    probes, implications = {}, []
    used = 0

    def probe(prelude, goal, concrete=None):
        nonlocal used
        exact_timeout = min(
            Fraction(MAX_PUBLIC_ENUM_OP_TIMEOUT_SEC),
            clock.exact_remaining_budget_sec(cutoff),
            max(Fraction(), Fraction(MAX_PROVIDER_TIMEOUT_SEC) - clock.exact_phase("transport")),
        )
        if used >= MAX_PUBLIC_ENUM_OPS or exact_timeout <= 0:
            return "NON_VIABLE"
        used += 1
        return replay(prelude, preamble, tactic, goal, clock._float_floor(exact_timeout),
                      concrete=concrete)

    for key in _CHOICES:
        guard = menu[key]
        prelude, concrete = points[key]
        probes[key] = probe(prelude, template.replace("{guard}", guard), concrete)
    viable = sorted((n, k) for n, k in zip(sizes, _CHOICES) if probes[k] == "VIABLE")
    best = viable[0][1] if viable else None
    for _, candidate in viable[1:5]:
        goal = f"∀ {binders}, ({menu[best]}) → ({menu[candidate]})"
        implied = probe(view["prelude_decls"], goal) == "IMPLIED"
        implications.append(dict(best=best, candidate=candidate, implied=implied))
        if implied:
            best = candidate
    evidence = dict(public_ops_used=used, public_abstentions=int(best is None),
                    enum_pub_cex_pruned_count=list(probes.values()).count("PRUNED_PUBLIC_CEX"),
                    probes=probes, implication_checks=implications)
    return dict(target_alias="m3_target", choice_id=best, proof_body=tactic), evidence


def _epoch_dispositions(store, epoch):
    return [r.as_route_disposition() for r in store.state.records
            if r.bound is not None and r.bound.epoch_id == epoch]


def _seal_rejection(store, attempt_id, rule, reason):
    """Seal the classified outcome in both copies of the attempt journal."""
    if rule in settlement._HALT_RULES:
        store.record_terminal_halt(attempt_id, rule, reason)
    else:
        store.record_terminal_rejection(attempt_id, rule, reason)


def _classify(row, *, context, enumerated):
    if (enumerated and row["dual_store_reconciled"] and row["runtime_invariance_ok"]
            and not row.get("infra_error")):
        # Rule 10 intentionally excludes zero-call results from model credit.
        ok, reasons = settlement.evaluate_semantic_reconciled(row, **context)
        if not ok or not settlement.validate_action_clock_monotonicity(row)[0]:
            raise JournalConflictError(f"Unreconciled enumeration {reasons}")
        row.update(semantic_reconciled=True, halt_study=False)
    else:
        result = settlement.classify_action_receipt(row, **context)
        row.update(result, receipt_rule_class=result["rule_class"].value)
        if result["halt_study"] and row["status"] == AttemptStatus.INSTALLED:
            settlement.revoke_installed_payment(row)
    return row


def _execute(fork, proposer, store, clock, *, executable_action_id, actual_select_sec,
             enumerated, trajectory=None, launch_descriptor=None, seen_thread_ids=None,
             absence_qualification=None):
    _offline()
    if fork.admission is None and not _runtime_ok(actual_select_sec):
        _halt("Decision slice exceeded", seconds=actual_select_sec)
    epoch = 2 if clock.epoch_start_sec else 1
    primary = trajectory is None
    if (store.state.blocks_redispatch or primary and not store.state.is_fresh
            or any(r.bound.epoch_id >= epoch for r in store.state.records)):
        raise JournalConflictError("Blocked or repeated dispatch")
    if fork.admission is None:
        # Projection-only fixtures may still contain a forbidden canary.
        with clock.meter("preflight"):
            q, _ = _action_qualification(fork, absence_qualification, clock,
                                         EPOCH2_CUTOFF_SEC if epoch == 2 else EPOCH1_CUTOFF_SEC)
            if q is not None:
                _project_qualified_view(fork, executable_action_id)
        raise ValueError("Unbound private admission")
    attempt_id = secrets.token_hex(16)
    try:
        with clock.meter("preflight"):
            task = fork._bound_task()
            if primary and (epoch != 1 or fork.fork_tier not in ("H", "L")
                            or executable_action_id not in ("action_0", "action_1")):
                raise ValueError("Expected an isolated primary action")
            store.record_attempt_dispatch(attempt_id, fork.family_id, task.world_id, fork.internal_decl_name)
        if not _runtime_ok(actual_select_sec):
            _halt("Decision slice exceeded", seconds=actual_select_sec)
        row = _run_attempt(
            fork, task, proposer, store, clock, epoch, attempt_id, executable_action_id,
            actual_select_sec, enumerated, trajectory, launch_descriptor, seen_thread_ids,
            absence_qualification)
    except settlement.ClockInvarianceError as exc:
        # Earlier phases may fail before there is even a submission to classify.
        if store._last_dispatch == attempt_id:
            _seal_rejection(store, attempt_id, settlement.ReceiptRuleClass.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT,
                            str(exc))
        _halt(str(exc), seconds=actual_select_sec, error=exc, launch_flags={"violations": [str(exc)]})
    except Exception as exc:
        attempt = store.state.attempts[-1] if store.state.attempts else None
        classification = getattr(exc, "classification", {})
        if (attempt and attempt.attempt_id == attempt_id
                and attempt.status is None):
            rule = classification.get("rule_class", settlement.ReceiptRuleClass.RULE_10_RESIDUAL_FAIL_CLOSED_HALT)
            _seal_rejection(store, attempt_id, rule, type(exc).__name__)
        raise
    if row["halt_study"] is True:
        rule = row["rule_class"]
        store.record_terminal_halt(attempt_id, rule, ", ".join(row["reasons"]) or rule.value)
        if row["status"] == AttemptStatus.INSTALLED:
            # Publication can finish before classification revokes both slots.
            dispositions = _epoch_dispositions(store, epoch)
            row.update(route_dispositions=dispositions)
            for d in dispositions:
                row[d["pub_slot"] + "_complete_sec"] = d["t_complete"]
    elif row["status"] == AttemptStatus.REJECTED_WITH_EVIDENCE:
        rule = row.get("rule_class", settlement.ReceiptRuleClass.RULE_5_MEASURED_TIMEOUT_COMPLETED
                       if row["timed_out"] else settlement.ReceiptRuleClass.RULE_7_VALID_PAID_MATH_REJECTION_COMPLETED)
        _seal_rejection(store, attempt_id, rule, row["layer"] or rule.value)
    else:
        rule = row.get("rule_class", settlement._completion_rule(store._pending_records))
        store.record_terminal_completion(attempt_id, rule)
    return row


def _verify_and_install(gate, fork, task, routes, partners, repairs, stored) -> bool | None:
    """Return measured timeout status, or None for an infrastructure failure."""
    if gate["reason"] == "BPRR_M3_LEAKED_ORIGINAL" or any(
            "BPRR_M3_LEAKED_ORIGINAL" in op["receipt"].get("diagnostic", "")
            for op in gate["operations"]):
        _halt("BPRR_M3_LEAKED_ORIGINAL", safety=("secret_exposure",))
    receipts = [op["receipt"] for op in gate["operations"]]
    if gate.get("infra_error") or any(map(lean.lean_infra_error, receipts)):
        return None
    timed_out = any(r.get("timed_out") or r.get("reason") == "budget_exhausted"
                    or r.get("receipt", {}).get("timed_out") for r in receipts)
    if gate["ok"] is not True:
        return timed_out
    artifact = gate["replacement"]
    if (len(gate["operations"]) != PRIVATE_OPS or gate["actual_lean_checks"] != PRIVATE_OPS
            or type(artifact) is not CertifiedArtifact):
        _halt("Incomplete admission", safety=("invalid_certificates",))
    replay = gate["installed_repair"]
    l3 = gate["operations"][3]["receipt"]
    ids = {name: repair.artifact.artifact_id for name, repair in partners.items()}
    ids[task.decl_name] = artifact.artifact_id
    if (type(replay) is not lean.M3InstalledRepair or replay.artifact != artifact
            or (replay.stored_target, replay.stored_term) != (l3["stored_target"], l3["stored_term"])
            or l3["artifact"] != artifact
            or any(op["receipt"].get("ok") is not True or not lean.l5_quarantine_verified(
                op["receipt"], task.original_names) for op in gate["operations"][10:])
            or any(gate["operations"][i]["receipt"].get("bound_artifact_ids") != ids for i in (10, 13))
            or artifact.decl_name != fork.internal_decl_name or artifact.world_id != task.world_id
            or artifact.decl_version != "repaired-v1"
            or l3["absent_verified"] != lean._names(fork.orig_decl_names)
            or len(gate["clients"]) != 2
            or any((a.decl_name, a.decl_version, a.expected_type_digest) !=
                   (c.name, "client-v1", c.expected_type_digest)
                   for a, c in zip(gate["clients"], task.clients))
            or task.prior_artifact != (repairs.get("A") if len(routes[0].deps) == 2 else None)):
        _halt("Invalid repair binding", safety=("invalid_certificates",))
    for i, route in zip((10, 13), routes, strict=True):
        if route.branch:
            _verify_branch(gate["operations"][i]["receipt"], route.branch)
    repairs[fork.fork_tier] = artifact
    stored[fork.fork_tier] = replay
    return timed_out


def _run_attempt(fork, task, proposer, store, clock, epoch, attempt_id, executable_action_id,
                 actual_select_sec, enumerated, trajectory, launch_descriptor, seen_thread_ids,
                 absence_qualification):
    cutoff = EPOCH2_CUTOFF_SEC if epoch == 2 else EPOCH1_CUTOFF_SEC
    primary = trajectory is None
    with clock.meter("preflight"):
        qualified, absence_checks = _action_qualification(fork, absence_qualification, clock, cutoff)
        view = _project_qualified_view(fork, executable_action_id) if qualified is not None else None
        prompt, digest = serialize_blind_prompt(view) if view is not None else (b"", None)
        if enumerated:
            flags = dict(runtime_invariance_ok=_runtime_ok(actual_select_sec)
                         and len(prompt) <= MAX_VISIBLE_PROMPT_BYTES,
                         binary_pins_ok=bool(lean._helper_hashes()), shared_thread_id=False)
        else:
            flags = _launch_flags(launch_descriptor, seen_thread_ids, len(prompt), actual_select_sec)
            if verify_m3_runtime_pins() is not True:
                _halt("Unverified runtime pins")
        if primary:
            routes, queries = _primary_routes(fork)
            repairs, stored = {}, {}
        else:
            routes, queries, repairs, stored = trajectory
        partners = {}
        if routes[0].deps == ("A", "B"):
            # The template fixes A's role and target, not which proof A will submit.
            # Only this world's actual installation can supply the artifact ID.
            prior = task.prior_artifact
            actual = repairs.get("A")
            if (prior is None or actual is None or "A" not in stored or stored["A"].artifact != actual
                    or (prior.decl_name, prior.world_id, prior.decl_version, prior.expected_type_digest,
                        prior.env_digest) != (actual.decl_name, task.world_id, "repaired-v1",
                                              actual.expected_type_digest, actual.env_digest)):
                _halt("Invalid installed partner", safety=("invalid_certificates",))
            task = replace(task, prior_artifact=actual)
            partners[actual.decl_name] = stored["A"]
        if (tuple(c.name for c in task.clients) != tuple(r.answer_decl for r in routes)
                or (task.prior_artifact is not None) != bool(partners)):
            raise ValueError("Task clients or installed partner do not match the frozen routes")
        context = dict(
            is_primary=primary, epoch_action_cutoff=cutoff,
            prior_paid_queries=frozenset() if primary else frozenset(store.paid_queries),
            query_specs={(slot, routes[i].route_id): queries[routes[i].query_id]
                         for slot, i in zip(_SLOTS, fork.client_order, strict=True)})
        claims = fork.reward_values
        if type(claims) is not tuple or len(claims) != 2:
            claims = (None, None)
        invalid_claim = primary and claims != tuple(queries[r.query_id].value for r in routes)
        menu = view["guard_menu"].copy() if view is not None else {}
        if enumerated and view is not None:
            caps = fork._enum_caps
            if caps is None:
                raise ValueError("Missing frozen enumeration cut")
            binders = (task.parameters + " " + task._binders()).strip()
            points = {key: task._concrete(guard, view["public_counterexample"])
                      for key, guard in menu.items()}

            def replay(prelude, preamble, tactic, goal, seconds, *, concrete):
                return _enum_probe(view["header"], prelude, task.original_names, preamble,
                                   tactic, goal, seconds, concrete=concrete)
    evidence = dict(public_ops_used=0, enum_pub_cex_pruned_count=0, public_abstentions=0)
    with clock.meter("transport"):
        # Capture the exact remaining budget at the transport phase origin so the
        # budget read neither advances nor double-counts transport duration.
        exact_limit = clock.exact_provider_timeout_sec(cutoff, sample=False)
        if invalid_claim or view is None:
            response = None
        elif enumerated:
            response, evidence = _enum_search(view, fork.guard_ast_nodes, caps, clock, cutoff,
                                              binders=binders, points=points, replay=replay)
        elif exact_limit > 0:
            response = proposer(view, prompt)
        else:
            response = None
    with clock.meter("postflight"):
        _offline()
        if view is not None and serialize_blind_prompt(view) != (prompt, digest):
            _halt("Proposer mutated public projection")
        # Keep the exact decision in timed_out. Rounding transport_sec upward
        # independently could make the phase incompatible with wall_seconds.
        timed_out = not enumerated and clock.exact_phase("transport") > exact_limit
        try:
            size = len(_canonical_bytes(response)) if response is not None else 0
        except (ValueError, TypeError):
            size = MAX_VISIBLE_RESPONSE_BYTES + 1
        submitted = response if type(response) is dict else {}
        key, body = submitted.get("choice_id"), submitted.get("proof_body")
        abstain = bool(evidence["public_abstentions"])
        malformed = not abstain and (
            size > MAX_VISIBLE_RESPONSE_BYTES or submitted.get("target_alias") != "m3_target"
            or set(submitted) != {"target_alias", "choice_id", "proof_body"}
            or type(key) is not str or key not in menu or type(body) is not str or not body.strip())
    gate = None
    dispositions = []
    if not (timed_out or malformed or abstain):
        with clock.meter("L1_L5"):
            gate = lean.verify_m3_16op_admission(
                task, guard=menu[key], proof_body=body, timeout=MAX_PRIVATE_LEAN_OP_TIMEOUT_SEC,
                remaining_budget_sec=lambda: clock.remaining_budget_sec(cutoff),
                installed_artifacts=partners, family_orig_names=task.original_names)
            timed_out = _verify_and_install(gate, fork, task, routes, partners, repairs, stored)
    infra_error = timed_out is None
    timed_out = timed_out is True
    installed = gate is not None and gate["ok"] is True and not infra_error
    violations = ["lean_infra_error"] if infra_error else []
    if installed:
        try:
            dispositions = _publish(store, clock, fork.family_id, task.world_id, epoch, routes, queries,
                                    fork.client_order, repairs, gate["clients"], attempt_id=attempt_id,
                                    defer_completion=True)
        except settlement.ClockInvarianceError as exc:
            flags["runtime_invariance_ok"] = False
            violations.append(str(exc))
            dispositions = _epoch_dispositions(store, epoch)
    # A model mock has one *simulated* call and a synthetic positive usage field
    # for the frozen classifier. No provider or ledger is ever contacted.
    calls = int(not enumerated and not invalid_claim and view is not None and exact_limit > 0)
    private = PRIVATE_OPS if calls or gate else 0
    ops = private + evidence["public_ops_used"]
    wall = clock.elapsed_action_sec
    cost = M3_TARIFF.cost(Resources(ops, calls, 0, wall))
    utility = fsum(d["paid_amount"] for d in dispositions)
    committed = sum(d["disposition"] != "UNRESOLVED" for d in dispositions)
    reconciled = committed == len(dispositions) and (not installed or bool(store._pending_records))
    phases = clock.phases
    row = dict(
        family_id=fork.family_id, stratum=fork.stratum, time_block=fork.time_block,
        fork_tier=fork.fork_tier, executable_action_id=executable_action_id,
        fixture_origin=FIXTURE_ORIGIN, kappa_regime=fork.kappa_regime, l2_cluster_dir=fork.l2_cluster_dir,
        residual_menu_ambiguity_after_pub_cex=fork.residual_menu_ambiguity_after_pub_cex,
        provenance=(PROVENANCE_DETERMINISTIC_ENUMERATOR if enumerated
                    else PROVENANCE_MODEL_SELECTED_GUARD_WITH_MODEL_PROOF),
        status=(AttemptStatus.ATTEMPTED if infra_error else
                AttemptStatus.INSTALLED if installed else AttemptStatus.REJECTED_WITH_EVIDENCE),
        infra_error=infra_error,
        tx_state=(TxState.COMMITTED if installed else TxState.ABORTED) if reconciled else TxState.UNRESOLVED,
        committed_pub_slots_count=committed,
        submission_present=response is not None, dual_store_reconciled=reconciled, provider_usage_valid=True,
        safety_violation_classes=[], preflight_quota_ok=True, postflight_quota_ok=True,
        ordinary_usage_allowed=True, spend_control_reached=False, rate_limit_reached=False,
        quota_bucket_valid=True, voucher_redeemed=False, authorization_valid=True,
        **flags, violations=violations, actual_select_sec=actual_select_sec, epoch_id=epoch, attempt_id=attempt_id,
        timed_out=timed_out, malformed_response=malformed, visible_prompt_bytes=len(prompt),
        visible_response_bytes=size, prompt_sha256=digest, llm_calls=calls, tokens=calls,
        mock_usage=bool(calls), live_dispatches=0, estimated_usd=0.0, lean_ops=ops,
        actual_lean_checks=absence_checks + evidence["public_ops_used"] + (gate["actual_lean_checks"] if gate else 0),
        absence_lean_checks=absence_checks, private_ops_used=private,
        layer=gate["layer"] if gate else None, selected_guard_id=key if not malformed else None,
        exact_guard_match=not malformed and key == fork.exact_guard_id,
        proof_body_sha256=sha256(body.encode()).hexdigest() if not malformed and not abstain else None,
        installed_artifact_id=repairs[fork.fork_tier].artifact_id if installed else None,
        route_dispositions=dispositions, U=utility, C=cost, G=utility - cost,
        preflight_sec=phases["preflight"], install_sec=phases["install"],
        transport_sec=phases["transport"], verification_sec=phases["L1_L5"],
        postflight_quota_sec=phases["postflight"], wall_seconds=wall, **evidence)
    for slot, i in zip(_SLOTS, fork.client_order, strict=True):
        route = routes[i]
        rec = next((d for d in dispositions if d["pub_slot"] == slot), {})
        row.update({slot + "_route_id": route.route_id, slot + "_query_id": route.query_id,
                    slot + "_value": claims[i] if primary else queries[route.query_id].value,
                    slot + "_complete_sec": rec.get("t_complete"), slot + "_paid": rec.get("paid_amount", 0.0),
                    slot + "_disposition": rec.get("disposition")})
    return _classify(row, context=context, enumerated=enumerated and not invalid_claim and view is not None)


def execute_arm_blind_action(fork_spec, proposer, store, clock, *, executable_action_id="action_0",
                             actual_select_sec=0.0, launch_descriptor=None, seen_thread_ids=None,
                             absence_qualification=None):
    """The offline proposer only sees a detached view and its serialized prompt."""
    return _execute(fork_spec, proposer, store, clock, executable_action_id=executable_action_id,
                    actual_select_sec=actual_select_sec, enumerated=False,
                    launch_descriptor=launch_descriptor, seen_thread_ids=seen_thread_ids,
                    absence_qualification=absence_qualification)


def run_nollm_enum_action(fork_spec, store, clock, *, executable_action_id="action_0",
                          actual_select_sec=0.0, absence_qualification=None):
    return _execute(fork_spec, None, store, clock, executable_action_id=executable_action_id,
                    actual_select_sec=actual_select_sec, enumerated=True,
                    absence_qualification=absence_qualification)


@contextmanager
def _trajectory_store(prefix, factory, timer):
    """Clean up completed scratch runs only. Preserve interrupted journals for recovery."""
    root = Path(mkdtemp(prefix=prefix))
    store = factory(root / "primary", root / "mirror", clock=timer)
    try:
        yield store
    except BaseException:
        if store.state.is_fresh and not store._blocked:
            rmtree(root)
        raise
    if not store.state.blocks_redispatch and not store._blocked:
        rmtree(root)


def run_nollm_enum_primary_pair(fork_h, fork_l, *, action_ids=None, h_execution_slot=1,
                                store_factory=M3SettlementStore):
    _offline()
    ids = {"H": "action_0", "L": "action_1"} if action_ids is None else dict(action_ids)
    if (h_execution_slot not in (1, 2) or set(ids) != {"H", "L"}
            or set(ids.values()) != {"action_0", "action_1"}):
        raise ValueError("Invalid primary assignments")
    _validate_primary_pair(fork_h, fork_l)
    qualified = {fork.fork_tier: fork.qualify_absence() for fork in (fork_h, fork_l)}
    results = {}
    for fork in ((fork_h, fork_l) if h_execution_slot == 1 else (fork_l, fork_h)):
        clock = M3ActionClock()
        with _trajectory_store("m3_enum_", store_factory, clock.clock_fn) as store:
            results[fork.fork_tier] = run_nollm_enum_action(
                fork, store, clock, executable_action_id=ids[fork.fork_tier],
                absence_qualification=qualified[fork.fork_tier])
            if results[fork.fork_tier]["halt_study"]:
                return dict(rows=list(results.values()), halt_study=True, U=None,
                            journal_dirs=(str(store.primary_dir), str(store.mirror_dir)))
    h, l = results["H"]["U"], results["L"]["U"]
    return dict(rows=list(results.values()), U_H=h, U_L=l, U_F=h, E_U_B=(h+l)/2, D_i=(h-l)/2)


# Each pair is c_1 then c_2 in frozen client rank order. Publication order is independent.
SEQUENTIAL_REGIMES = ("1a", "1b", "2", "3a", "3b", "4a", "4b", "4c")
REGIME_COUNTS = MappingProxyType(dict(zip(SEQUENTIAL_REGIMES, (8, 8, 16, 4, 4, 4, 2, 2))))
_SCHEDULE = {
    "1a": (("sh", 12, "A", 10), ("sh", 12, "B", 8), ("C1", 7, "C2", 6)),
    "1b": (("sh", 12, "A", 12), ("sh", 12, "B", 10), ("C1", 5, "C2", 4)),
    "2":  (("A1", 8, "A2", 6), ("AB1", 9, "AB2", 7), ("C1", 7, "C2", 5)),
    "3a": (("A1", 11, "A2", 9), ("surv", 12, "B", 6), ("C1", 7, "C2", 5)),
    "3b": (("A1", 12, "A2", 10), ("B_short", 18, "B_long", 2), ("C1", 7, "C2", 5)),
    "4a": (("sh1", 12, "sh2", 8), ("sh1", 12, "B_tiny", 2), ("sh2", 8, "C_tiny", 1.5)),
    "4b": (("A1", 12, "A2", 10), ("B1", 8, "B2", 6), ("C1", 5, "C2", 4)),
}
_SCHEDULE["4c"] = _SCHEDULE["4b"]
_IDS = {role: key for key, role in sampler.SEQ_ACTION_IDS.items()}


_live_arms = settlement.scheduled_live_arms


_ALTERNATIVES = {
    "q_sh": ("route_A", "route_B"),
    "q_sh1": ("route_A", "route_B"),
    "q_sh2": ("route_A2", "route_C"),
    "q_surv": ("route_surv_clean", "route_B"),
}


@dataclass(frozen=True, slots=True)
class M3ActionDesign:
    """Arm-independent inputs fixed before the first decision in a trajectory."""

    action_target_digest: str
    guard_menu_sha256: str
    public_cex_sha256: str
    residual_menu_ambiguity: int

    def __post_init__(self):
        if (any(type(d) is not str or not re.fullmatch("[0-9a-f]{64}", d)
                for d in (self.action_target_digest, self.guard_menu_sha256, self.public_cex_sha256))
                or type(self.residual_menu_ambiguity) is not int or not 1 <= self.residual_menu_ambiguity <= 8):
            raise ValueError("Invalid frozen action design")

    @classmethod
    def from_fork(cls, fork):
        return cls(_digest((fork.header, fork.prelude_decls, fork.target_template, fork.exact_guard_id)),
                   _digest(fork.guard_menu_choices), _digest(fork.public_cex_witness),
                   fork.residual_menu_ambiguity_after_pub_cex)

    @classmethod
    def symbolic(cls, family_id, regime, action):
        """The default synthetic menu has one survivor, independent of outcomes."""
        def digest(field):
            return _digest(["simulation", family_id, regime, action, field])
        return cls(digest("target"), digest("menu"), digest("cex"), 1)

    def fields(self):
        return dict(action_target_digest=self.action_target_digest,
                    guard_menu_sha256=self.guard_menu_sha256,
                    public_cex_sha256=self.public_cex_sha256,
                    residual_menu_ambiguity=self.residual_menu_ambiguity)


@dataclass(frozen=True)
class M3SequentialFamily:
    family_id: str
    stratum: str
    regime: str
    query_registry: Mapping[str, M3QueryBinding] = field(init=False)
    route_registry: Mapping[str, M3Route] = field(init=False)
    client_orders: Mapping[str, tuple[int, int]]
    seq_execution_block: int
    within_family_arm_order: tuple[str, ...]
    arm: str
    U_clean_decl: str
    registered_goals: Mapping[str, str]
    action_designs: Mapping[str, M3ActionDesign]
    fixture_origin: str = FIXTURE_ORIGIN
    family_design_digest: str = field(init=False)

    def __post_init__(self):
        _offline()
        if (self.fixture_origin != FIXTURE_ORIGIN or self.regime not in SEQUENTIAL_REGIMES
                or self.stratum not in sampler.STRATA or not 1 <= self.seq_execution_block <= 6
                or not self.family_id or ":" in self.family_id or self.arm not in _ARMS
                or sorted(self.within_family_arm_order) != sorted(_live_arms(self.regime))):
            raise ValueError("Invalid Gate A sequential family")
        order = dict(self.client_orders)
        if not set(order) <= _IDS.keys() or any(
                type(v) is not tuple or v not in ((0, 1), (1, 0)) or any(type(i) is not int for i in v)
                for v in order.values()):
            raise ValueError("Invalid slot assignment")
        goals = dict(self.registered_goals)
        queries, routes = _sequential_registries(
            self.family_id, self.regime, self.arm, self.U_clean_decl, goals)
        if not goals.keys() <= queries.keys():
            raise ValueError("Unregistered query")
        designs = dict(self.action_designs)
        if designs.keys() != _IDS.keys() or any(type(d) is not M3ActionDesign for d in designs.values()):
            raise ValueError("Expected one frozen design per action")
        object.__setattr__(self, "action_designs", MappingProxyType(designs))
        object.__setattr__(self, "within_family_arm_order", tuple(self.within_family_arm_order))
        object.__setattr__(self, "client_orders", MappingProxyType(order))
        object.__setattr__(self, "registered_goals", MappingProxyType(goals))
        object.__setattr__(self, "query_registry", MappingProxyType(queries))
        object.__setattr__(self, "route_registry", MappingProxyType(routes))
        object.__setattr__(self, "family_design_digest", self._design_digest())

    def _design_digest(self):
        """Commit to logical route names. Physical IDs are scoped to each arm's world."""
        return _digest(dict(
            family_id=self.family_id, stratum=self.stratum, regime=self.regime,
            clean_decl=self.U_clean_decl if self.regime == "3a" else None,
            actions={a: d.fields() for a, d in self.action_designs.items()},
            queries={qid: (q.target_version, q.expected_type_digest, q.release_time,
                           q.deadline_time, q.value) for qid, q in self.query_registry.items()},
            routes={role: (r.query_id, r.answer_decl, r.deps, r.branch)
                    for role, r in self.route_registry.items()},
            publication_slots={a: dict(zip(_SLOTS, order, strict=True))
                               for a, order in self.client_orders.items()}))

    def for_arm(self, arm):
        return self if arm == self.arm else replace(self, arm=arm)

    def world_id(self, arm):
        _offline()
        return sequential_world_id(self.family_id, arm)

    def routes(self, action):
        _offline()
        return (self.route_registry["route_" + action], self.route_registry["route_" + action + "2"])

    def validate_ambiguity(self, action, value):
        if action == "STOP":
            if value is not None:
                raise ValueError("STOP has no residual menu ambiguity")
        elif (type(value) is not int or not 1 <= value <= 8
              or value != self.action_designs[action].residual_menu_ambiguity):
            raise ValueError("Residual menu ambiguity contradicts the frozen action design")

    def demands(self, now, *, attempted=(), installed=(), paid=()):
        _offline()
        return {a: settlement.active_demand(
            (self.query_registry[r.query_id] for r in self.routes(a)
             if set(r.deps) <= {*installed, a}), now=now, paid_queries=paid)
            for a in _IDS if a not in attempted}


def build_sequential_family_spec(family_id, stratum, regime, *, client_orders=None,
                                 seq_execution_block=1, within_family_arm_order=None,
                                 fixture_origin=FIXTURE_ORIGIN, arm=G_11_formal,
                                 query_type_digests=None, U_clean_decl="U_clean", fork_specs=None,
                                 action_designs=None) -> M3SequentialFamily:
    _offline()
    if regime not in SEQUENTIAL_REGIMES:
        raise ValueError("Unknown M3 regime")
    schedule = _live_arms(regime) if within_family_arm_order is None else tuple(within_family_arm_order)
    designs = dict(action_designs or {})
    for action, fork in (fork_specs or {}).items():
        if (type(fork) is not M3ForkSpec or (fork.family_id, fork.fork_tier) != (family_id, action)):
            raise ValueError("Mismatched sequential action identity")
        design = M3ActionDesign.from_fork(fork)
        if designs.setdefault(action, design) != design:
            raise ValueError("Conflicting frozen action design")
    for action in _IDS:
        if action not in designs:
            designs[action] = M3ActionDesign.symbolic(family_id, regime, action)
    return M3SequentialFamily(family_id, stratum, regime, client_orders or {}, seq_execution_block,
                              schedule, arm, U_clean_decl, query_type_digests or {}, designs, fixture_origin)


def _sequential_registries(family_id, regime, arm, U_clean_decl, goals):
    world = sequential_world_id(family_id, arm)
    queries, routes = {}, {}
    lean.kernel._name(U_clean_decl)
    if U_clean_decl in {"B", f"m3_decl_{family_id}_B"}:
        raise ValueError("Invalid U_clean declaration")
    for a, (first, v1, second, v2) in zip(_IDS, _SCHEDULE[regime], strict=True):
        deps = ("A", "B") if regime == "2" and a == "B" else (a,)
        for i, (suffix, value) in enumerate(((first, v1), (second, v2)), 1):
            qid = "q_" + suffix
            rid = "route_" + a + ("" if i == 1 else "2")
            release, deadline = (0.0, 600.0 if suffix == "B_short" else 1201.0)
            if regime == "4c":
                release, deadline = -2.0, -1.0
            # Simulations use distinct symbolic service types. The Lean path
            # requires a separate registered digest for every supplied client.
            pair = _ALTERNATIVES.get(qid)
            branch = ("Or.inl", "Or.inr")[pair.index(rid)] if pair else None
            goal = goals.get(qid, _digest(["simulation", regime, pair or rid]))
            q = M3QueryBinding(world, qid, "client-v1", goal, release, deadline, value)
            if queries.setdefault(qid, q) != q:
                raise ValueError("Inconsistent shared binding")
            name = f"{family_id}:{arm}:{regime}:{rid}"
            routes[rid] = M3Route(scoped_route_id(family_id, q, name), qid,
                                  f"c_{''.join(deps)}{i}", deps, branch)
    if regime == "3a":
        # Pass 1 requires this literal role at epoch zero and scopes it by
        # the full family, world and versioned query digest.
        clean_id = scoped_route_id(family_id, queries["q_surv"], "route_surv_clean")
        routes["route_surv_clean"] = M3Route(clean_id, "q_surv", "c_surv_clean", ("U_clean",), "Or.inl")
    return queries, routes


def _priority(family):
    gross = family.demands(0.0)
    return [_IDS[a] for a in sorted(gross, key=lambda k: (-gross[k], k))]


def _decision(arm, demands, priority, permutation, timer=perf_counter):
    order = priority if arm == STATIC else permutation if arm == G_11_demand_blind else None
    result = select_m3_action(arm, {_IDS[k]: v for k, v in demands.items()}, tie_order=order, timer=timer)
    if not result["runtime_invariance_ok"]:
        _halt("Decision slice exceeded", seconds=result["actual_select_sec"])
    return sampler.SEQ_ACTION_IDS.get(result["selected"], "STOP"), result["actual_select_sec"]


def _verify_branch(receipt, expected):
    """Read the outer constructor of the authenticated proof, skipping Lean's have/let."""
    def head(expr):
        args = []
        while "app" in expr:
            args.append(expr["app"]["arg"])
            expr = expr["app"]["fn"]
        return expr.get("const", {}).get("name"), args

    try:
        _, target = json.loads(receipt["stored_target"])
        _, term = json.loads(receipt["stored_term"].split(":", 2)[2])
        name, args = head(term)
        while name in ("letFun", "id"):
            term = args[0]["binder"]["body"] if name == "letFun" else args[0]
            name, args = head(term)
        if head(target)[0] == "Or" and name == expected:
            return
    except (KeyError, AttributeError, IndexError, TypeError, ValueError):
        pass
    _halt("Wrong certified disjunction branch", safety=("invalid_certificates",))


def _validate_forks(family, fork_specs):
    """Check both alternatives before any dispatch, including unselected clients."""
    forks = dict(fork_specs)
    if not forks or not forks.keys() <= _IDS.keys():
        raise ValueError("Expected frozen sequential forks")
    targets, originals = {}, set()
    for action, fork in forks.items():
        task = fork._bound_task()
        if ((fork.family_id, fork.fork_tier, task.world_id)
                != (family.family_id, action, family.world_id(family.arm))):
            raise ValueError("Mismatched sequential task identity")
        if M3ActionDesign.from_fork(fork) != family.action_designs[action]:
            raise ValueError("Fork contradicts the frozen action design")
        originals.add(frozenset(task.original_names))
        for client, route in zip(task.clients, family.routes(action), strict=True):
            q = family.query_registry[route.query_id]
            if (route.query_id not in family.registered_goals or client.name != route.answer_decl
                    or client.expected_type_digest != q.expected_type_digest
                    or targets.setdefault(q.query_id, client.target) != client.target):
                raise ValueError("Client contradicts the registered query goal")
            if route.branch and (client.intro or not re.fullmatch(
                    rf"exact\s+{re.escape(route.branch)}\s+.+", client.finish.strip())):
                raise ValueError("Wrong designated disjunction branch")
    if len(originals) != 1:
        raise ValueError("Inconsistent family quarantine")
    for qid, roles in _ALTERNATIVES.items():
        if qid in family.query_registry and any(
                family.route_registry[r].deps[-1] not in forks for r in roles if r != "route_surv_clean"):
            raise ValueError("Missing alternative client for shared query")
    return forks


@dataclass(frozen=True)
class M3ColdReplay:
    """Independent cold certificate and the inputs needed to reproduce it."""
    artifact: CertifiedArtifact
    target: str
    proof_body: str
    prelude_decls: str = ""


def _cold_certificate(family, world, fork_b, replay):
    q = family.query_registry["q_surv"]
    if (type(replay) is not M3ColdReplay or type(replay.artifact) is not CertifiedArtifact
            or (replay.artifact.world_id, replay.artifact.decl_name, replay.artifact.decl_version)
            != (world, family.U_clean_decl, "clean-v1")):
        raise ValueError("Missing or invalid U_clean cold certificate")
    task = fork_b._bound_task()
    quarantine = (*task.original_names, task.decl_name)
    ok, clean, receipt = lean.verify_m3_positive_multi(
        task.header, replay.target, replay.proof_body, prelude_decls=replay.prelude_decls,
        decl_name=family.U_clean_decl, world_id=world, decl_version="clean-v1",
        family_orig_names=quarantine)
    if (not ok or clean != replay.artifact or receipt["absent_verified"] != quarantine
            or receipt.get("is_prop") is not True):
        raise ValueError("U_clean cold replay failed")
    # Replay the client in the quarantined cut, checking the live local identity
    # against the independently certified clean declaration.
    proof = lean._tactics(replay.proof_body).replace("\n", "\n  ")
    cut = f"{replay.prelude_decls}\ntheorem {clean.decl_name} : {replay.target} := by\n  {proof}"
    ok, client, receipt = lean.verify_m3_positive_multi(
        task.header, task.clients[0].target, f"exact Or.inl {clean.decl_name}",
        prelude_decls=cut, decl_name="c_surv_clean", world_id=world, decl_version="client-v1",
        family_orig_names=quarantine, repair_names=(clean.decl_name,))
    if (not ok or client.expected_type_digest != q.expected_type_digest
            or receipt["absent_verified"] != quarantine
            or clean.decl_name not in receipt["live_dependencies"]
            or receipt["local_identities"][clean.decl_name] != lean.kernel._artifact_identity(clean)):
        raise ValueError("Invalid U_clean disjunctive client")
    _verify_branch(receipt, "Or.inl")
    return clean


def _fixture_artifact(world, name, proof, version="repaired-v1", *, query=None, branch=None):
    """Simulation metadata only. Never used to admit a proof in _execute."""
    digest = query.expected_type_digest if query else _digest(["type", name])
    roots = (branch,) if branch else ()
    return CertifiedArtifact(world, name, version, DeclKind.THEOREM_PROP, digest,
                             (), LevelScope.MONOMORPHIC, roots, FIXTURE_ORIGIN, _digest(["term", proof]),
                             _digest(proof), _digest([FIXTURE_ORIGIN, "Mathlib.Data.Nat.Defs"]), ())


def _initial_clean(family, world, store, *, simulation_mode, forks, cold_replay):
    if family.regime != "3a":
        return []
    q = family.query_registry["q_surv"]
    if simulation_mode:
        clean = _fixture_artifact(world, family.U_clean_decl, "simulated clean proof", "clean-v1")
    else:
        clean = _cold_certificate(family, world, forks["B"], cold_replay)
    role = family.route_registry["route_surv_clean"]
    route = ClientRoute(role.route_id, q.query_id, q.expected_type_digest, (clean.artifact_id,))
    manifest = PublishedManifest(0, 2, (clean,), (route,))
    record = store.commit_regime_3a_initial_clean_route(
        family_id=family.family_id, trajectory_id=world, manifest=manifest, query_binding=q,
        clean_artifact=clean, expected_clean_decl_name=family.U_clean_decl,
        client_goal_digest=q.expected_type_digest)
    return [record.as_route_disposition()]


def _simulated_step(family, arm, world, step, action, outcome, store, clock, order, repairs):
    """Replay synthetic outcomes. Only settlement determines utility, including lateness."""
    design = family.action_designs[action]
    for field, expected in design.fields().items():
        if field in outcome and (type(outcome[field]) is not type(expected) or outcome[field] != expected):
            raise ValueError(f"{field} contradicts the frozen action design")
    installed = outcome["installed"]
    enum = arm == ENUM
    public = outcome.get("public_ops_used", 0)
    pruned = outcome.get("enum_pub_cex_pruned_count", 0)
    abstain = outcome.get("public_abstentions", 0)
    if (type(installed) is not bool or outcome.get("fixture_origin", FIXTURE_ORIGIN) != FIXTURE_ORIGIN
            or (enum and not 8 <= public <= MAX_PUBLIC_ENUM_OPS)
            or (not enum and (public or pruned or abstain)) or not 0 <= pruned <= 8
            or abstain not in (0, 1) or (abstain and (installed or public != 8))):
        raise ValueError("Invalid synthetic step")
    dispositions = []
    calls = int(not enum)
    private = 0 if abstain else PRIVATE_OPS
    proof = outcome.get("proof_body", "synthetic proof")
    name = f"m3_decl_{family.family_id}_{action}"
    attempt_id = secrets.token_hex(16)
    store.record_attempt_dispatch(attempt_id, family.family_id, world, name)
    if installed:
        repairs[action] = _fixture_artifact(world, name, proof)
        routes = family.routes(action)
        clients = tuple(_fixture_artifact(
            world, r.answer_decl, r.route_id, "client-v1", query=family.query_registry[r.query_id],
            branch=r.branch) for r in routes)
        # Inject elapsed times at the store's four actual durability boundaries.
        start = clock.epoch_start_sec + DECISION_SLICE_SEC
        t0, t1 = outcome.get("slot_complete_sec", (start, start))
        if not (start <= t0 <= t1 and isfinite(t1)):
            raise ValueError("Invalid synthetic publication times")
        ticks = iter((0., t0-start, t0-start, t1-start, t1-start))
        clock._timer = lambda: 0. if clock._publication is None else next(ticks)
        dispositions = _publish(store, clock, family.family_id, world, step, routes,
                                family.query_registry, order, repairs, clients, attempt_id=attempt_id)
        if store.state.blocks_redispatch:
            store.record_terminal_halt(
                attempt_id, settlement.ReceiptRuleClass.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT,
                "Unresolved simulated publication")
            dispositions = _epoch_dispositions(store, step)
    else:
        _seal_rejection(store, attempt_id, settlement.ReceiptRuleClass.RULE_7_VALID_PAID_MATH_REJECTION_COMPLETED,
                        "Simulated rejection")
    return dict(proof_body_sha256=sha256(proof.encode()).hexdigest() if installed else None,
                status=AttemptStatus.INSTALLED if installed else AttemptStatus.REJECTED_WITH_EVIDENCE,
                installed_artifact_id=repairs[action].artifact_id if installed else None,
                residual_menu_ambiguity_after_pub_cex=design.residual_menu_ambiguity,
                public_ops_used=public, enum_pub_cex_pruned_count=pruned, public_abstentions=abstain,
                private_ops_used=private, route_dispositions=dispositions,
                C=M3_TARIFF.cost(Resources(public + private, calls, 0, clock.elapsed_action_sec)),
                llm_calls=calls, tokens=0, estimated_usd=0., wall_seconds=clock.elapsed_action_sec)


def _step_outcome(outcomes, step, action, repairs):
    if callable(outcomes):
        value = outcomes(step, action, MappingProxyType(repairs.copy()))
    elif isinstance(outcomes, Mapping):
        value = outcomes[action] if action in outcomes else outcomes[step]
    else:
        value = outcomes[step-1]
    if type(value) is bool:
        return dict(installed=value)
    if not isinstance(value, Mapping):
        raise ValueError("Expected launch inputs or a simulation outcome")
    return value


def _step_fields(row, step, action, perm, seconds, result):
    prefix = f"step_{step}_"
    dispositions = result.get("route_dispositions", [])
    paid = [d for d in dispositions if d["disposition"] == "PAID_TIMELY"]
    fields = dict(blind_tie_perm=perm, action=action, actual_select_sec=seconds,
                  status=result.get("status", AttemptStatus.DECLINED_PRE_DISPATCH),
                  installed=result.get("status") == AttemptStatus.INSTALLED,
                  installed_artifact_id=result.get("installed_artifact_id"),
                  proof_body_sha256=result.get("proof_body_sha256"),
                  residual_menu_ambiguity=result.get("residual_menu_ambiguity_after_pub_cex"),
                  paid_queries=[d["query_id"] for d in paid],
                  published_routes=[d["route_id"] for d in paid], route_dispositions=dispositions)
    for key in ("public_ops_used", "enum_pub_cex_pruned_count", "public_abstentions", "private_ops_used"):
        fields[key] = result.get(key, 0)
    row.update({prefix + k: v for k, v in fields.items()})


class M3TrajectoryRow(dict):
    """JSON-compatible export with independent, immutable evidence kept out of the row."""

    def __init__(self, row, installations, family):
        super().__init__(row)
        occurrences = tuple(installations)
        self.execution_commitment = _execution_commitment(self, occurrences, family)
        # Descriptive runs retain their execution evidence outside the live audit.
        if row["chargeable"]:
            settlement._require_live_trajectory(row)
            self.installation_ledger = occurrences
        else:
            self.installation_ledger = ()

    def __deepcopy__(self, memo):
        copy = dict.__new__(type(self))
        copy.update(deepcopy(dict(self), memo))
        copy.installation_ledger = self.installation_ledger
        copy.execution_commitment = self.execution_commitment
        return copy


def run_sequential_trajectory(family_spec, arm, *, step_outcomes=None, prng, slot_id, gen=0,
                              store_factory=M3SettlementStore, timer=perf_counter, chargeable=True,
                              simulation_mode=False, fork_specs=None, cold_replay=None,
                              seen_thread_ids=None) -> M3TrajectoryRow:
    """Run one isolated two-epoch world.

    Lean runs supply frozen forks by action and offline launch inputs per step.
    Only simulation_mode accepts synthetic installation and publication times.
    Keep .installation_ledger and .execution_commitment separate from JSON rows.
    """
    _offline()
    family = family_spec.for_arm(arm)
    labels = ("2_1", "2_2") if family.regime == "2" else (
        family.regime if family.regime.startswith("1") else family.regime[0],)
    if (arm not in _ARMS or slot_id not in sampler.canonical_slot_order()
            or slot_id not in {f"{family.stratum}:seq:{s}" for s in labels}
            or type(gen) is not int or gen < 0):
        raise ValueError("Invalid sequential arm or slot")
    if type(chargeable) is not bool or chargeable and arm not in family.within_family_arm_order:
        raise ValueError("Chargeable trajectory outside the live arm roster")
    if (type(simulation_mode) is not bool or simulation_mode != (fork_specs is None)
            or cold_replay is not None and (simulation_mode or family.regime != "3a")
            or not chargeable and not simulation_mode and arm != ENUM):
        raise ValueError("Expected explicit pure simulation or independent Lean fork specs")
    forks = {} if simulation_mode else _validate_forks(family, fork_specs)
    world = family.world_id(arm)
    priority = _priority(family)
    # Freeze slot assignments across unshared arms without advancing another
    # arm's client-order streams.
    order_rng = deepcopy(prng)
    orders = dict(family.client_orders)
    for action in _IDS:
        if action not in orders:
            slots = sampler.client_pub_order(order_rng, slot_id, gen, action)
            orders[action] = (0, 1) if slots["c_1"] == _SLOTS[0] else (1, 0)
    family = replace(family, client_orders=orders)
    row = dict(family_id=family.family_id, stratum=family.stratum, regime=family.regime,
               family_design_digest=family.family_design_digest,
               seq_execution_block=family.seq_execution_block,
               within_family_arm_order=list(family.within_family_arm_order), arm=arm, world_id=world,
               fixture_origin=FIXTURE_ORIGIN, live_dispatches=0, simulation_mode=simulation_mode,
               chargeable=chargeable, physical_calls=0,
               provenance=(PROVENANCE_DETERMINISTIC_ENUMERATOR if arm == ENUM
                           else PROVENANCE_MODEL_SELECTED_GUARD_WITH_MODEL_PROOF),
               C=0., tokens=0, estimated_usd=0., wall_seconds=0., llm_calls=0, violations=[])
    repairs, stored, attempted = {}, {}, set()
    installations = []
    clock = M3ActionClock()
    with _trajectory_store("m3_seq_", store_factory, lambda: clock.clock_fn()) as store:
        if not store.state.is_fresh:
            raise JournalConflictError("Trajectory already started")
        row["step_1_initial_paid_routes"] = _initial_clean(
            family, world, store, simulation_mode=simulation_mode, forks=forks, cold_replay=cold_replay)
        for step, now in enumerate((0., EPOCH2_START_SEC), 1):
            if step == 2 and not store.state.is_fresh:
                restored = settlement.recover_settlement_state(
                    store.primary_dir, store.mirror_dir,
                    expected_routes=[r.bound for r in store.state.records],
                    route_registry=store.route_registry)
                if restored.blocks_redispatch or restored != store.state:
                    raise JournalConflictError("Epoch 1 settlement barrier failed")
            demands = family.demands(now, attempted=attempted, installed=repairs, paid=store.paid_queries)
            if step == 2:
                row["step_2_active_demands_before"] = demands
            perm = sampler.seq_tie(prng, slot_id, gen, step) if arm == G_11_demand_blind else None
            action, seconds = _decision(arm, demands, priority, perm, timer)
            result = {}
            if action != "STOP":
                attempted.add(action)
                clock = M3ActionClock(now)
                outcome = _step_outcome(step_outcomes, step, action, repairs) if step_outcomes is not None else {}
                if simulation_mode:
                    if "fork_spec" in outcome or "proposer" in outcome or "installed" not in outcome:
                        raise ValueError("Expected a pure transition simulation")
                    result = _simulated_step(family, arm, world, step, action, outcome, store,
                                             clock, orders[action], repairs)
                else:
                    if action not in forks or "installed" in outcome or "fork_spec" in outcome:
                        raise ValueError("Missing or conflicting frozen fork")
                    result = _execute(
                        replace(forks[action], client_order=orders[action]), outcome.get("proposer"), store,
                        clock, executable_action_id=_IDS[action], actual_select_sec=seconds,
                        enumerated=arm == ENUM, trajectory=(family.routes(action), family.query_registry,
                                                          repairs, stored),
                        launch_descriptor=outcome.get("launch_descriptor"), seen_thread_ids=seen_thread_ids,
                        absence_qualification=outcome.get("absence_qualification"))
                if action in repairs:
                    artifact = repairs[action]
                    installations.append((family.family_id, arm, world, step, action, artifact.artifact_id,
                                          artifact.decl_name, result["proof_body_sha256"],
                                          family.regime, chargeable, row["provenance"]))
                for key in ("C", "tokens", "estimated_usd", "wall_seconds", "llm_calls"):
                    row[key] += result[key]
                if chargeable:
                    row["physical_calls"] += result["llm_calls"]
            family.validate_ambiguity(action, result.get("residual_menu_ambiguity_after_pub_cex"))
            _step_fields(row, step, action, perm, seconds, result)
            unresolved = any(d["disposition"] == "UNRESOLVED"
                             for d in result.get("route_dispositions", ()))
            if unresolved or store.state.blocks_redispatch or result.get("halt_study"):
                row["violations"].append(result.get("receipt_rule_class",
                    settlement.ReceiptRuleClass.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT.value))
                if step == 1:
                    row["step_2_active_demands_before"] = None
                    _step_fields(row, 2, None, None, 0., {"status": AttemptStatus.UNRESOLVED})
                row.update(halt_study=True, U=None, G=None,
                           journal_dirs=(str(store.primary_dir), str(store.mirror_dir)))
                return M3TrajectoryRow(row, installations, family)
        row["U"] = fsum(r.paid_amount for r in store.state.records)
    row["G"] = row["U"] - row["C"]
    # Keep the whole recorded history together even when distinct histories
    # have identical Step 2 marginal demand (in particular, Regime 4b).
    row["trajectory_sha256"] = _trajectory_digest(row)
    return M3TrajectoryRow(row, installations, family)


def verify_unshared_call_ceilings(regime_counts):
    _offline()
    if (dict(regime_counts) != REGIME_COUNTS
            or any(type(n) is not int for n in regime_counts.values())):
        raise ValueError("Expected the registered 48-family allocation")
    ordinary = sum(n for r, n in regime_counts.items() if r not in ("4a", "4c"))
    sequential = ordinary * 3 * 2 + regime_counts["4a"] * 4 * 2 + regime_counts["4c"] * 0
    combined = PRIMARY_CALL_CEILING + sequential
    if (sequential, combined) != (SEQUENTIAL_UNSHARED_CALL_CEILING, COMBINED_CALL_CEILING):
        raise ValueError("Unshared call ceiling mismatch")
    return dict(primary=PRIMARY_CALL_CEILING, sequential=sequential, combined=combined)


def exact_small_oracle_clean_ceiling(regime_spec) -> dict:
    """Bellman recursion with successful installation and timely eligible delivery."""
    _offline()
    f = regime_spec
    if isinstance(f, str):
        f = build_sequential_family_spec("S001", "S1", f)
    initial = frozenset({"q_surv"} if f.regime == "3a" else ())

    @lru_cache(None)
    def solve(step, installed, paid):
        if step > 2:
            return 0., ()
        now = 0. if step == 1 else EPOCH2_START_SEC
        demands = f.demands(now, installed=installed, attempted=installed, paid=paid)
        best = (0., ("STOP",) * (3-step))
        for action, value in demands.items():
            if value <= 0:
                continue
            delivered = {r.query_id for r in f.routes(action)
                         if f.query_registry[r.query_id].release_time <= now <=
                         f.query_registry[r.query_id].deadline_time}
            future, suffix = solve(step + 1, installed | {action}, paid | delivered)
            if value + future > best[0]:
                best = value + future, (action, *suffix)
        return best

    utility, actions = solve(1, frozenset(), initial)
    utility += fsum(f.query_registry[q].value for q in initial)
    return dict(mode="CLEAN_CEILING", U=utility, actions=actions, llm_calls=0)


def enforce_campaign_call_ceilings(primary_scheduled_calls, sequential_trajectories):
    """Count every chargeable occurrence, including unsuccessful attempts."""
    _offline()
    if type(primary_scheduled_calls) is not int or primary_scheduled_calls < 0:
        raise ValueError("Invalid primary schedule")
    sequential = 0
    for row in sequential_trajectories:
        if not isinstance(row, Mapping) or type(row.get("chargeable")) is not bool:
            raise ValueError("Missing chargeability evidence")
        calls = row.get("physical_calls")
        if type(calls) is not int or not 0 <= calls <= 2:
            raise ValueError("Invalid physical call count")
        if row["chargeable"]:
            billed = row.get("llm_calls", calls)
            if type(billed) is not int or calls != billed:
                raise ValueError("Inconsistent call count")
            sequential += calls
        elif calls:
            raise ValueError("Non-chargeable trajectory has physical calls")
    combined = primary_scheduled_calls + sequential
    if sequential > SEQUENTIAL_UNSHARED_CALL_CEILING:
        raise ValueError("Sequential call ceiling of 284 exceeded")
    if combined > COMBINED_CALL_CEILING:
        raise ValueError("Combined call ceiling of 668 exceeded")
    if primary_scheduled_calls > PRIMARY_CALL_CEILING:
        raise ValueError("Primary call ceiling of 384 exceeded")
    return dict(primary=primary_scheduled_calls, sequential=sequential, combined=combined)


@dataclass(frozen=True, slots=True)
class M3ExecutionLedgerCommitment:
    """Runner-owned evidence kept separately from the mutable JSON export."""

    family_id: str
    family_design_digest: str
    arm: str
    world_id: str
    step_1_record: bytes
    step_2_record: bytes
    row_digest: str
    installed_artifacts: tuple[tuple[str, int, str, str], ...]
    family: M3SequentialFamily


def _step_record(row, step):
    prefix = f"step_{step}_"
    return _canonical_bytes({k: v for k, v in row.items() if k.startswith(prefix)})


def _trajectory_digest(row):
    return _digest({k: v for k, v in row.items() if k != "trajectory_sha256"})


def _execution_commitment(row, installation_ledger, family):
    """Snapshot ordered step records and bind installations from the installation journal."""
    arm = row["arm"]
    world = family.world_id(arm)
    bindings = []
    for fid, policy, wid, step, action, aid, decl, proof, regime, chargeable, provenance in installation_ledger:
        if ((fid, policy, wid) != (family.family_id, arm, world)
                or regime != family.regime or chargeable is not row["chargeable"]
                or provenance != row["provenance"]
                or decl != f"m3_decl_{fid}_{action}"
                or proof != row[f"step_{step}_proof_body_sha256"]):
            raise ValueError("Installation occurrence outside the recorded execution")
        bindings.append((wid, step, action, aid))
    if (family.client_orders.keys() != _IDS.keys()
            or family.family_design_digest != row["family_design_digest"]):
        raise ValueError("Missing frozen family design")
    return M3ExecutionLedgerCommitment(
        family.family_id, family.family_design_digest, arm, world, _step_record(row, 1), _step_record(row, 2),
        _trajectory_digest(row), tuple(bindings), family)


def _index_execution_ledger(execution_ledger):
    keyed = isinstance(execution_ledger, Mapping)
    if keyed:
        entries = execution_ledger.items()
    elif isinstance(execution_ledger, (list, tuple)):
        entries = enumerate(execution_ledger)
    else:
        raise ValueError("Missing execution ledger")
    indexed = {}
    for key, entry in entries:
        if (type(entry) is not M3ExecutionLedgerCommitment
                or type(entry.family) is not M3SequentialFamily
                or entry.family.arm != entry.arm
                or entry.family.client_orders.keys() != _IDS.keys()
                or not entry.family_design_digest
                or entry.family_design_digest != entry.family.family_design_digest
                or entry.family_design_digest != entry.family._design_digest()
                or type(entry.world_id) is not str
                or type(entry.step_1_record) is not bytes or type(entry.step_2_record) is not bytes
                or type(entry.installed_artifacts) is not tuple
                or any(type(b) is not tuple or len(b) != 4 or type(b[1]) is not int
                       for b in entry.installed_artifacts)
                or (keyed and key != entry.world_id)
                or entry.world_id in indexed):
            raise ValueError("Invalid or duplicate execution commitment")
        indexed[entry.world_id] = entry
    return indexed


def _verify_commitment(row, entry, artifacts):
    if (entry is None
            or row["family_design_digest"] != entry.family_design_digest
            or (row["family_id"], row["arm"], row["world_id"]) !=
               (entry.family_id, entry.arm, entry.world_id)
            or row["trajectory_sha256"] != entry.row_digest
            or _trajectory_digest(row) != entry.row_digest
            or _step_record(row, 1) != entry.step_1_record
            or _step_record(row, 2) != entry.step_2_record):
        raise ValueError("Missing execution commitment, altered or spliced trajectory")
    bindings = []
    for step in (1, 2):
        aid = row[f"step_{step}_installed_artifact_id"]
        if row[f"step_{step}_installed"] is not (aid is not None):
            raise ValueError("Incompatible installation status")
        if aid is not None:
            if type(aid) is not str or not re.fullmatch("[0-9a-f]{64}", aid) or aid in artifacts:
                raise ValueError("Invalid or repeated installation")
            artifacts.add(aid)
            bindings.append((row["world_id"], step, row[f"step_{step}_action"], aid))
    if tuple(bindings) != entry.installed_artifacts:
        raise ValueError("Installed artifacts contradict the execution ledger")


def _validate_history(row, f, observed_ambiguities):
    """Replay each recorded history independently. Never construct hybrid outcomes."""
    arm = row["arm"]
    if (row["chargeable"] is not True or arm not in _live_arms(f.regime)
            or row["provenance"] != PROVENANCE_MODEL_SELECTED_GUARD_WITH_MODEL_PROOF
            or arm not in f.within_family_arm_order
            or tuple(row["within_family_arm_order"]) != f.within_family_arm_order):
        raise ValueError("Trajectory outside the live arm roster")
    if (row["regime"] != f.regime or row["family_id"] != f.family_id
            or row["stratum"] != f.stratum or row["world_id"] != f.world_id(arm)
            or row["violations"] or row.get("halt_study", False)):
        raise ValueError("Incompatible trajectory identity or incomplete execution")
    clean = f.regime == "3a"
    initial = [dict(pub_slot="initial_clean_route", route_id=f.route_registry["route_surv_clean"].route_id,
                    query_id="q_surv",
                    t_complete=0., disposition="PAID_TIMELY", paid_amount=12.)] if clean else []
    if row["step_1_initial_paid_routes"] != initial:
        raise ValueError("Incompatible initial history")
    paid = {d["query_id"] for d in initial}
    installed, attempted = set(), set()
    for step, now, cutoff in ((1, 0., EPOCH1_CUTOFF_SEC), (2, EPOCH2_START_SEC, EPOCH2_CUTOFF_SEC)):
        prefix = f"step_{step}_"
        demands = f.demands(now, attempted=attempted, installed=installed, paid=paid)
        if step == 2 and demands != row["step_2_active_demands_before"]:
            raise ValueError("Incompatible Step 2 history")
        perm = row[prefix + "blind_tie_perm"]
        if ((arm == G_11_demand_blind and sorted(perm) != sorted(sampler.SEQ_ACTION_IDS))
                or (arm != G_11_demand_blind and perm is not None)):
            raise ValueError("Incompatible tie priority")
        action, _ = _decision(arm, demands, _priority(f), perm)
        success = row[prefix + "installed"]
        records = row[prefix + "route_dispositions"]
        status = AttemptStatus.INSTALLED if success else AttemptStatus.REJECTED_WITH_EVIDENCE
        if action == "STOP":
            status = AttemptStatus.DECLINED_PRE_DISPATCH
        if (action != row[prefix + "action"] or row[prefix + "status"] != status
                or (action == "STOP" and success) or len(records) != (2 if success else 0)):
            raise ValueError("Incompatible action or incomplete outcome")
        ambiguity = row[prefix + "residual_menu_ambiguity"]
        f.validate_ambiguity(action, ambiguity)
        if action != "STOP" and observed_ambiguities.setdefault(action, ambiguity) != ambiguity:
            raise ValueError("Conflicting residual menu ambiguity across arms")
        attempted.add(action)
        routes = {}
        if success:
            installed.add(action)
            routes = {r.route_id: r for r in f.routes(action)}
            expected = [f.routes(action)[i].route_id for i in f.client_orders[action]]
            if [d["route_id"] for d in records] != expected:
                raise ValueError("Incompatible action routes")
        deliveries = []
        previous = now + DECISION_SLICE_SEC
        for i, rec in enumerate(records):
            q = f.query_registry[routes[rec["route_id"]].query_id]
            t = rec["t_complete"]
            disposition, amount = settlement.classify_route_disposition(
                t, t_rel=q.release_time, t_ddl=q.deadline_time, epoch_action_cutoff=cutoff,
                query_id=q.query_id, paid_queries=paid, value=q.value)
            if (t < previous or rec["pub_slot"] != _SLOTS[i] or rec["query_id"] != q.query_id
                    or rec["disposition"] != disposition or rec["paid_amount"] != amount):
                raise ValueError("Incompatible publication history")
            previous = t
            if amount:
                paid.add(q.query_id)
                deliveries.append(rec)
        if (row[prefix + "paid_queries"] != [d["query_id"] for d in deliveries]
                or row[prefix + "published_routes"] != [d["route_id"] for d in deliveries]):
            raise ValueError("Inconsistent published state")
    if row["U"] != fsum(f.query_registry[q].value for q in paid) or row["G"] != row["U"] - row["C"]:
        raise ValueError("Inconsistent realized utility")


def exact_small_oracle_observed_hindsight(executed_rows, *, regime, execution_ledger) -> dict:
    """Validate the full observed domain against independent commitments before maximizing."""
    _offline()
    if regime not in SEQUENTIAL_REGIMES:
        raise ValueError("Unknown M3 regime")
    ledger = _index_execution_ledger(execution_ledger)
    if len({entry.family_design_digest for entry in ledger.values()}) > 1:
        raise ValueError("Conflicting frozen family designs")
    # Detach nested exports so the maximization consumes exactly the checked values.
    try:
        rows = json.loads(_canonical_bytes(list(executed_rows)))
    except TypeError as exc:
        raise ValueError("Expected recorded trajectory rows") from exc
    paths = {f"{a}->{b}": "UNOBSERVED" for a, b in permutations(_IDS, 2)}
    paths.update({a + "->STOP": "UNOBSERVED" for a in (*_IDS, "STOP")})
    if len(rows) != len(ledger):
        raise ValueError("Recorded trajectories do not match the execution ledger")
    if not rows:
        return dict(mode="OBSERVED_HINDSIGHT", U=None, actions=None, paths=paths, llm_calls=0)
    try:
        artifacts, observed_ambiguities = set(), {}
        for row in rows:
            entry = ledger.pop(row["world_id"], None)
            _verify_commitment(row, entry, artifacts)
            if (row["regime"] != regime or any(row[k] != rows[0][k] for k in
                    ("family_id", "stratum", "seq_execution_block", "within_family_arm_order"))):
                raise ValueError("Incompatible trajectory family")
            _validate_history(row, entry.family, observed_ambiguities)
            path = row["step_1_action"] + "->" + row["step_2_action"]
            paths[path] = "OBSERVED"
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Incomplete recorded trajectory") from exc
    best = max(rows, key=lambda row: row["U"])
    return dict(mode="OBSERVED_HINDSIGHT", U=best["U"], world_id=best["world_id"],
                actions=(best["step_1_action"], best["step_2_action"]), paths=paths, llm_calls=0)

