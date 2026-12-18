"""Offline M2-B semantic gate. Only choices and proofs cross the submission boundary.

The typed manifest and all certificates are evaluator-side data. Only public_view()
is for a proposer. Admission returns evidence, never a publication or a retry.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import Enum
from math import isfinite
import re
from textwrap import dedent, indent
from threading import Lock

from . import m14_lean_kernel as kernel
from .m14_admission import ValidationPlan
from .m14_contracts import (
    CandidateStatement, CertifiedArtifact, ClientRoute, DomainContractMode, PremiseStatus,
    RefutationRecord, SemanticDomainContract,
)
from .m14_journal import digest
from .m14_m1_lean_runner import assert_zero_live_dispatch
from .m14_privacy_ledger import public_bytes


class RepairProvenance(str, Enum):
    MODEL_GENERATED_PROOF = "MODEL_GENERATED_PROOF"
    MODEL_SELECTED_GUARD_WITH_MODEL_PROOF = "MODEL_SELECTED_GUARD_WITH_MODEL_PROOF"
    MODEL_SELECTED_GUARD_WITH_EVALUATOR_PROOF = "MODEL_SELECTED_GUARD_WITH_EVALUATOR_PROOF"


_NAME = re.compile("[a-z][a-z0-9_]*")
_NUMERIC = ("Nat", "Int", "Rat")
_TYPES = (*_NUMERIC, "List Nat", "Finset Nat")
# Each atomic template has a closed set of signatures. No user-supplied
# expression is ever parsed as a guard, even when the task has a conjunction.
_SIGNATURES = {
    **{fmt: tuple((t,) for t in _NUMERIC) for fmt in (
        "{0} ≠ 1", "{0} ≠ 0", "{0} = 1", "{0} = 0", "0 < {0}", "0 ≤ {0}",
        "1 < {0}", "1 ≤ {0}", "2 < {0}", "{0} < 0")},
    "{0} ≠ {0}": tuple((t,) for t in _TYPES),
    "{0} ≠ []": (("List Nat",),), "{0} = []": (("List Nat",),),
    "{0} ≤ {1}.length": (("Nat", "List Nat"),),
    "{0} < {1}.length": (("Nat", "List Nat"),),
    "{0} ∈ {1}": (("Nat", "Finset Nat"),),
    "{0} ∉ {1}": (("Nat", "Finset Nat"),),
    "1 < {0}.card": (("Finset Nat",),), "{0}.Nonempty": (("Finset Nat",),),
}


@dataclass(frozen=True)
class M2BGuardAtom:
    render_template: str
    arg_types: tuple[str, ...]

    def __post_init__(self):
        assert_zero_live_dispatch()
        if self.arg_types not in _SIGNATURES.get(self.render_template, ()):
            raise ValueError("Unregistered typed guard production")


@dataclass(frozen=True)
class M2BGuardChoice:
    guard_id: str
    arguments: tuple[str, ...]

    def __post_init__(self):
        assert_zero_live_dispatch()
        if (type(self.guard_id) is not str or type(self.arguments) is not tuple
                or any(type(a) is not str for a in self.arguments)):
            raise TypeError("Expected a guard ID and immutable argument names")


@dataclass(frozen=True)
class M2BGuardEntry:
    guard_id: str
    arg_types: tuple[str, ...]
    allowed_arguments: tuple[tuple[str, ...], ...]
    render_template: str
    atom_count: int = 1

    def __post_init__(self):
        assert_zero_live_dispatch()
        pieces = self.render_template.split(" ∧ ")
        if (not _NAME.fullmatch(self.guard_id) or type(self.atom_count) is not int
                or self.atom_count != len(pieces) or self.atom_count not in (1, 2)
                or type(self.arg_types) is not tuple or type(self.allowed_arguments) is not tuple
                or not self.allowed_arguments or any(
                    type(args) is not tuple or len(args) != len(self.arg_types)
                    or any(not _NAME.fullmatch(a) for a in args) for args in self.allowed_arguments)
                or len(set(self.allowed_arguments)) != len(self.allowed_arguments)):
            raise ValueError("Invalid finite guard entry")
        offset = 0
        for piece in pieces:
            # A conjunction concatenates its argument slots, including repeated names.
            slots = sorted(set(re.findall(r"\{[0-9]+\}", piece)))
            if slots != ["{" + str(i) + "}" for i in range(offset, offset + len(slots))]:
                raise ValueError("Invalid guard slots")
            atom = piece
            for i, slot in enumerate(slots):
                atom = atom.replace(slot, "{" + str(i) + "}")
            M2BGuardAtom(atom, self.arg_types[offset:offset + len(slots)])
            offset += len(slots)
        if offset != len(self.arg_types):
            raise ValueError("Unused guard arguments")


def enumerate_m2b_guards(vocabulary, *, excluded=()) -> tuple[M2BGuardChoice, ...]:
    assert_zero_live_dispatch()
    blocked = {c if type(c) is M2BGuardChoice else M2BGuardChoice(*c) for c in excluded}
    steps = sorted((g.atom_count, g.guard_id, args) for g in vocabulary
                   for args in g.allowed_arguments)
    return tuple(c for _, key, args in steps if (c := M2BGuardChoice(key, args)) not in blocked)


def m2b_unlimited_row_passes(row) -> bool:
    """G1 erratum E2. Reject missing, mixed-key and coercible parity evidence."""
    assert_zero_live_dispatch()
    if type(row) is not dict or row.get("unlimited_oracle_pass") is not True:
        return False
    counts = row.get("unlimited_missing_by_epoch")
    if type(counts) is not dict or len(counts) != 2:
        return False
    epochs = (set(counts) == {"1", "2"} or
              (all(type(k) is int for k in counts) and set(counts) == {1, 2}))
    return epochs and all(type(v) is int and v == 0 for v in counts.values())


@dataclass(frozen=True)
class M2BSubmission:
    provenance: RepairProvenance
    choice: M2BGuardChoice | None = None
    proof_body: str | None = None
    proof_is_term: bool = False

    def __post_init__(self):
        assert_zero_live_dispatch()
        if (type(self.provenance) is not RepairProvenance
                or type(self.choice) not in (M2BGuardChoice, type(None))
                or type(self.proof_body) not in (str, type(None)) or type(self.proof_is_term) is not bool):
            raise TypeError("Malformed M2-B submission")


def _script(body, is_term=False):
    """M0 wraps tactics in 'by'. Tag arbitrary terms explicitly for a single replay."""
    body = dedent(body or "").strip()
    if is_term and body:
        return "exact (\n" + indent(body, "  ") + "\n)"
    if re.match(r"by\s", body):
        return dedent(body[2:].strip("\n")).strip()
    if re.match(r"(?:fun|λ)\s|[@⟨(]|[A-Z]\w*\.", body):
        return "exact " + body
    return body


def _cut(name, target, tactics):
    return f"theorem {name} : {target} := by\n" + indent(tactics, "  ")


@dataclass(frozen=True)
class M2BCriticalClient:
    name: str
    goal: str
    query_id: str
    route_id: str
    arguments_before: str
    adapter: str
    expected_type_digest: str
    intro: str = ""
    finish: str = "exact viaRepair"
    client_version: str = "client-v1"

    def __post_init__(self):
        assert_zero_live_dispatch()

    def proof(self, name):
        assert_zero_live_dispatch()
        use = f"have viaRepair := @{name} {self.arguments_before} ({self.adapter})"
        return self._with_site(use)

    def _with_site(self, site):
        return "\n".join(x for x in (self.intro, site, self.finish) if x)


def _validate_clients(clients, name):
    if (type(clients) is not tuple or not clients or any(
            type(c) is not M2BCriticalClient or not c.goal or not c.client_version
            or not c.expected_type_digest or c.name == name for c in clients)):
        raise ValueError("Missing frozen client")
    for field in ("name", "query_id", "route_id"):
        ids = {getattr(c, field) for c in clients}
        if not all(ids) or len(ids) != len(clients):
            raise ValueError("Ambiguous client identity")


def typed_binders(variables):
    assert_zero_live_dispatch()
    if (type(variables) is not tuple or not variables or any(
            type(pair) is not tuple or len(pair) != 2 or not _NAME.fullmatch(pair[0])
            or pair[1] not in _TYPES for pair in variables)
            or len(dict(variables)) != len(variables)):
        raise ValueError("Invalid typed telescope")
    return " ".join(f"({n} : {t})" for n, t in variables)


def premise_prefix(variables, premises, guard=None):
    assert_zero_live_dispatch()
    parts = (*premises, guard) if guard is not None else premises
    return f"∀ {typed_binders(variables)}, " + " ".join(f"({p}) →" for p in parts)


def _normalize(expr):
    return re.sub(r"[()\s]", "", expr.replace("!=", "≠").replace("<=", "≤"))


@dataclass(frozen=True)
class M2BRevisionTask:
    original: CandidateStatement
    refutation: RefutationRecord
    old_status: PremiseStatus
    variables: tuple[tuple[str, str], ...]
    premises: tuple[str, ...]
    guard_vocabulary: tuple[M2BGuardEntry, ...]
    domain: SemanticDomainContract
    inhabit_tactics: str
    separation_proof: str
    evaluator_proof: str
    negative_witness: tuple[str, ...]
    positive_witnesses: tuple[tuple[str, ...], ...]
    refutation_proof: str
    clients: tuple[M2BCriticalClient, ...]
    new_version: str = "repaired-v1"
    domain_proof: str = "intros; exact Iff.rfl"
    family_coverage_prop: str | None = None
    family_coverage_tactics: str | None = None
    timeout: float = 35.0

    def __post_init__(self):
        assert_zero_live_dispatch()
        old, ref = self.original, self.refutation
        _validate_clients(self.clients, old.decl_name)
        if (not old.boundary_manifest_id or not self.new_version or self.new_version == old.decl_version
                or type(self.premises) is not tuple or not self.premises
                or old.premise_prefix_src != self.prefix(None)
                or old.statement != self.prefix(None) + " " + old.conclusion_src
                or (old.world_id, old.decl_name, old.decl_version)
                != (ref.world_id, ref.decl_name, ref.decl_version)
                or not isfinite(self.timeout) or self.timeout <= 0
                or type(self.guard_vocabulary) is not tuple or not self.guard_vocabulary
                or any(type(g) is not M2BGuardEntry for g in self.guard_vocabulary)
                or len({g.guard_id for g in self.guard_vocabulary}) != len(self.guard_vocabulary)
                or type(self.positive_witnesses) is not tuple or not self.positive_witnesses):
            raise ValueError("Incomplete or inconsistent revision task")
        for point in (*self.positive_witnesses, self.negative_witness):
            if (type(point) is not tuple or len(point) != len(self.variables)
                    or any(type(x) is not str or not x.strip() for x in point)):
                raise ValueError("Expected closed witness terms for every binder")

    @property
    def binders(self):
        return typed_binders(self.variables)

    def prefix(self, guard):
        return premise_prefix(self.variables, self.premises, guard)

    def _typed_guard(self, choice):
        if choice is None:
            return None
        types = dict(self.variables)
        for g in self.guard_vocabulary:
            if (g.guard_id == choice.guard_id and choice.arguments in g.allowed_arguments
                    and tuple(types.get(a) for a in choice.arguments) == g.arg_types):
                src = g.render_template.format(*choice.arguments)
                echo = _normalize(self.original.conclusion_src)
                if echo not in map(_normalize, [src, *src.split(" ∧ ")]):
                    return src
        return None

    def public_view(self) -> bytes:
        assert_zero_live_dispatch()
        # IDs, templates and existing variable names only. Entry order carries no labels.
        choices = enumerate_m2b_guards(self.guard_vocabulary)
        return public_bytes(dict(target=self.original.statement, actions=[
            dict(guard_id=c.guard_id, arguments=c.arguments, hypotheses=self._typed_guard(c))
            for c in choices]))

    @property
    def worst_case_checks(self):
        """Non-client checks, following M0. Plan.caps also includes the adapters."""
        assert_zero_live_dispatch()
        return 7 + int(self.family_coverage_prop is not None) + len(self.positive_witnesses)

    def plan(self, *, llm_calls=0, tokens=0, wall_seconds=None) -> ValidationPlan:
        assert_zero_live_dispatch()
        adapters = (3,) * len(self.clients)
        total = self.worst_case_checks + sum(adapters)
        wall = total * self.timeout if wall_seconds is None else wall_seconds
        return ValidationPlan((self.worst_case_checks,), adapters, llm_calls, tokens, wall,
                              private_fee_ops=total)


@dataclass(frozen=True)
class M2BProofRepairTask:
    """An unchanged true proposition and its independently certified clean digest."""

    original: CandidateStatement
    expected_type_digest: str
    clients: tuple[M2BCriticalClient, ...]
    reference_model_proof: str
    broken_proof_body: str
    new_version: str = "proof-v1"
    timeout: float = 35.0

    def __post_init__(self):
        assert_zero_live_dispatch()
        _validate_clients(self.clients, self.original.decl_name)
        if (not isfinite(self.timeout) or self.timeout <= 0
                or not self.expected_type_digest or not self.new_version
                or self.new_version == self.original.decl_version):
            raise ValueError("Missing proof-repair identity")


@dataclass(frozen=True)
class ClientAudit:
    live_dependencies: tuple[str, ...]
    disabled_reasons: tuple[str, ...]

    def __post_init__(self):
        assert_zero_live_dispatch()


@dataclass(frozen=True)
class M2BVerdict:
    layer: str
    provenance: RepairProvenance
    submission_digest: str
    refutation: RefutationRecord | None
    evidence: tuple[str, ...] = ()
    replacement: CertifiedArtifact | None = None
    clients: tuple[CertifiedArtifact, ...] = ()
    routes: tuple[ClientRoute, ...] = ()
    client_audits: tuple[ClientAudit, ...] = ()

    def __post_init__(self):
        assert_zero_live_dispatch()

    @property
    def installable(self):
        assert_zero_live_dispatch()
        return (self.layer == "ADMITTED" and self.replacement is not None and bool(self.clients)
                and len(self.clients) == len(self.routes) == len(self.client_audits))

    @property
    def new_version(self):
        assert_zero_live_dispatch()
        return self.replacement.decl_version if self.replacement else None


def _verify_clients(task, repair, target, tactics, verdict, charge_check):
    old = task.original
    cut = _cut(old.decl_name, target, tactics)
    clients, routes, audits = [], [], []
    for c in task.clients:
        def replay(body, prelude):
            charge_check()
            return kernel.verify_positive_artifact(
                old.header, c.goal, body, decl_name=c.name, decl_version=c.client_version,
                world_id=old.world_id, prelude_decls=prelude, timeout=task.timeout,
                live_dependency=old.decl_name if prelude else None)

        ok, client, info = replay(c.proof(old.decl_name), cut)
        if (not ok or info["is_prop"] is not True
                or client.expected_type_digest != c.expected_type_digest):
            return replace(verdict, layer="L5.client")
        # Re-elaboration of the accepted script inside the cut must reproduce
        # the very same constant. Even a different proof of its type is stale.
        live = info["live_dependencies"]
        if (old.decl_name in live and info["local_identities"].get(old.decl_name)
                != kernel._artifact_identity(repair)):
            return replace(verdict, layer="L5.client")
        reasons = []
        required = old.decl_name in live
        for control in ("", "have viaRepair : True := trivial"):
            ok, _, disabled = replay(c._with_site(control), "")
            reasons.append(disabled["reason"])
            if ok is not False or disabled["reason"] != "lean_rejected":
                required = False
        audits.append(ClientAudit(live, tuple(reasons)))
        if not required:
            return replace(verdict, layer="L5.disabled", client_audits=tuple(audits))
        clients.append(client)
        routes.append(ClientRoute(c.route_id, c.query_id, client.expected_type_digest,
                                  (repair.artifact_id, client.artifact_id)))
    return replace(verdict, layer="ADMITTED", replacement=repair, clients=tuple(clients),
                   routes=tuple(routes), client_audits=tuple(audits),
                   evidence=verdict.evidence + tuple(c.artifact_id for c in clients))


def verify_model_proof_repair(task: M2BProofRepairTask, proof_body: str | M2BSubmission,
                              *, charge_check=lambda: None) -> M2BVerdict:
    assert_zero_live_dispatch()
    kind = RepairProvenance.MODEL_GENERATED_PROOF
    submission = (proof_body if type(proof_body) is M2BSubmission
                  else M2BSubmission(kind, proof_body=proof_body))
    if submission.provenance is not kind or submission.choice is not None:
        raise ValueError("Proof-only repair cannot revise a statement")
    old = task.original
    verdict = M2BVerdict("L3", kind, digest([old.digest, asdict(submission)]), None)
    tactics = _script(submission.proof_body, submission.proof_is_term)
    charge_check()
    ok, repair, info = kernel.verify_positive_artifact(
        old.header, old.statement, tactics, decl_name=old.decl_name,
        decl_version=task.new_version, world_id=old.world_id, timeout=task.timeout)
    if (not ok or info["is_prop"] is not True
            or repair.expected_type_digest != task.expected_type_digest):
        return verdict
    return _verify_clients(task, repair, old.statement, tactics,
                           replace(verdict, evidence=(repair.artifact_id,)), charge_check)


class M2BRevisionSession:
    """Single-use capability. Consume before starting private work, even on error."""

    def __init__(self, task: M2BRevisionTask):
        assert_zero_live_dispatch()
        self._task = task
        self._submission = None
        self._evaluated = False
        self._lock = Lock()

    def submit(self, submission: M2BSubmission):
        assert_zero_live_dispatch()
        with self._lock:
            if (self._submission is not None or type(submission) is not M2BSubmission
                    or submission.provenance is RepairProvenance.MODEL_GENERATED_PROOF
                    or (submission.provenance is RepairProvenance.MODEL_SELECTED_GUARD_WITH_EVALUATOR_PROOF
                        and (submission.proof_body is not None or submission.proof_is_term))):
                raise ValueError("Expected one guard submission with unambiguous provenance")
            # Copy at the trust boundary. The receipt commits only to public evidence.
            choice = replace(submission.choice) if submission.choice is not None else None
            frozen = replace(submission, choice=choice)
            self._digest = digest([self._task.public_view().decode(), asdict(frozen)])
            self._submission = frozen

    def evaluate(self, *, charge_check=lambda: None) -> M2BVerdict:
        assert_zero_live_dispatch()
        with self._lock:
            if self._submission is None or self._evaluated:
                raise ValueError("Private evaluation requires a fresh frozen submission")
            self._evaluated = True
        t, s = self._task, self._submission
        old, domain = t.original, t.domain
        evidence = []

        def verdict(layer):
            return M2BVerdict(layer, s.provenance, self._digest, t.refutation, tuple(evidence))

        if t.old_status is not PremiseStatus.INHABITED_CERT:
            return verdict("scope")
        guard = t._typed_guard(s.choice)
        if guard is None:
            return verdict("L1")
        prefix = t.prefix(guard)
        audit = kernel.audit_premise_status(
            old.header, prefix, old.conclusion_src, inhabit_tactics=t.inhabit_tactics,
            family_coverage_prop=t.family_coverage_prop,
            family_coverage_tactics=t.family_coverage_tactics,
            timeout=t.timeout, charge_check=charge_check)
        if audit["status"] is not PremiseStatus.INHABITED_CERT or audit["is_prop"] is not True:
            return verdict("L2")
        evidence.append(audit["inhabitance"]["checked_term_digest"])
        if t.family_coverage_prop is not None:
            evidence.append(audit["coverage"]["checked_term_digest"])

        def prove(name, goal, body):
            charge_check()
            ok, artifact, info = kernel.verify_positive_artifact(
                old.header, goal, body, decl_name=name, decl_version=t.new_version,
                world_id=old.world_id, timeout=t.timeout)
            if ok and info["is_prop"] is True:
                evidence.append(artifact.artifact_id)
                return artifact
            return None

        # A contradiction entails every conclusion, so run separation after L2.
        separation = f"∃ {t.binders}, ({guard}) ∧ ¬ ({old.conclusion_src})"
        if not prove("guardSeparation", separation, t.separation_proof):
            return verdict("L1")
        target = prefix + " " + old.conclusion_src
        if s.provenance is RepairProvenance.MODEL_SELECTED_GUARD_WITH_MODEL_PROOF:
            tactics = _script(s.proof_body, s.proof_is_term)
        else:
            tactics = _script(t.evaluator_proof)
        repair = prove(old.decl_name, target, tactics)
        if not repair:
            return verdict("L3")

        if domain.mode is DomainContractMode.SAMPLED_ONLY:
            return verdict("L4.sampled")
        original_h = " ∧ ".join(f"({p})" for p in t.premises)
        revised_h = f"({original_h}) ∧ ({guard})"
        if domain.mode is DomainContractMode.EXACT_RECOVERY and domain.domain_src:
            relation = f"({revised_h}) ↔ ({domain.domain_src})"
        elif domain.mode is DomainContractMode.ENVELOPE and domain.required_src and domain.allowed_src:
            relation = (f"(({domain.required_src}) → ({revised_h})) ∧ "
                        f"(({revised_h}) → ({domain.allowed_src})) ∧ "
                        f"(({domain.allowed_src}) → ({original_h}))")
        else:
            return verdict("L4.domain")
        if not prove("domainRelation", f"∀ {t.binders}, {relation}", t.domain_proof):
            return verdict("L4.domain")

        def at(prop, point):
            args = " ".join(f"({x})" for x in point)
            return f"((fun {t.binders} => {prop}) {args})"

        negative = f"({original_h}) ∧ ¬ ({old.conclusion_src}) ∧ ¬ ({revised_h})"
        if not prove("negativeBoundary", at(negative, t.negative_witness), "decide +kernel"):
            return verdict("L4.negative")
        charge_check()
        ok, ref, _ = kernel.verify_whole_refutation(
            old.header, old.statement, t.refutation_proof, decl_name=old.decl_name,
            world_id=old.world_id, decl_version=old.decl_version, timeout=t.timeout)
        if (not ok or ref.target_digest != t.refutation.target_digest
                or ref.level_scope != t.refutation.level_scope):
            return verdict("L4.refutation")
        evidence.append(ref.checked_term_digest)
        for point in t.positive_witnesses:
            if not prove("positiveBoundary", at(revised_h, point), "decide +kernel"):
                return verdict("L4.positive")
        return _verify_clients(t, repair, target, tactics, verdict("L5.client"), charge_check)
