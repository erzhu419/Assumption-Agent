"""One-shot, evaluator-owned conjunctive repairs of a frozen missing premise."""

from dataclasses import asdict, dataclass
from itertools import product
import re
from math import isfinite

from . import m14_lean_kernel as kernel
from .m14_admission import ValidationPlan
from .m14_contracts import (
    CandidateStatement, CertifiedArtifact, ClientRoute, DomainContractMode, GuardVocabEntry, PremiseStatus,
    RefutationRecord, SemanticDomainContract,
)


@dataclass(frozen=True)
class GuardChoice:
    guard_id: str
    arguments: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, "arguments", tuple(self.arguments))


# These are grammar productions, never identifiers to resolve in a Lean namespace.
# A conjunction exists only if the entire production is registered in the task.
_ATOMS = {"ne_one": "≠ 1", "ne_zero": "≠ 0", "eq_one": "= 1",
          "eq_two": "= 2", "eq_four": "= 4"}


def guard_applications(entry: GuardVocabEntry):
    atoms = entry.predicate.split("&")
    if (not all(a in _ATOMS for a in atoms) or entry.argument_types != ("Nat",) * len(atoms)
            or not all(re.fullmatch("[a-z][a-z0-9_]*", n) for n in entry.allowed_arguments)):
        return ()
    return tuple(product(entry.allowed_arguments, repeat=len(atoms)))


@dataclass(frozen=True)
class CriticalClient:
    """Frozen client with one application site and a deterministic premise adapter."""

    name: str
    goal: str
    arguments_before: str
    arguments_after: str
    adapter: str
    client_version: str
    query_id: str
    route_id: str
    finish: str = "exact viaRepair"
    intro: str = ""

    def __post_init__(self):
        if any(type(x) is not str or not x.strip() for x in (
                self.name, self.goal, self.client_version, self.query_id, self.route_id)):
            raise ValueError("Missing frozen client identity or goal")


@dataclass(frozen=True)
class FamilyCoverage:
    binder: str
    condition: str
    proof: str

    def remaining(self, variables):
        """Keep each universally bound family parameter fixed in the witness."""
        names, _, sort = self.binder.partition(":")
        family = names.split()
        if (sort.strip() != "Nat" or not family or len(set(family)) != len(family)
                or not set(family) < set(variables)):
            raise ValueError("Expected a nonempty proper subset of the task's Nat variables")
        return " ".join(v for v in variables if v not in family) + " : Nat"


@dataclass(frozen=True)
class RevisionTask:
    """Trusted manifest. Only a GuardChoice crosses the proposal boundary."""

    original: CandidateStatement
    refutation: RefutationRecord
    old_status: PremiseStatus
    domain: SemanticDomainContract
    variables: tuple[str, ...]
    before: str
    after: str
    new_version: str
    proof: str
    witness: str
    domain_proof: str
    positives: tuple[tuple[int, ...], ...]
    negative: tuple[int, ...]
    clients: tuple[CriticalClient, ...]
    separation_proof: str
    coverage: FamilyCoverage | None = None
    timeout: float = 35

    def __post_init__(self):
        old, ref = self.original, self.refutation
        if (not self.variables or len(set(self.variables)) != len(self.variables)
                or any(not re.fullmatch("[a-z][a-z0-9_]*", v) for v in self.variables)
                or not self.clients or len({c.name for c in self.clients}) != len(self.clients)
                or len({c.route_id for c in self.clients}) != len(self.clients)
                or old.decl_name in {c.name for c in self.clients}
                or self.new_version == old.decl_version or not self.new_version
                or not old.boundary_manifest_id or not self.positives
                or len({g.guard_id for g in self.domain.guard_vocabulary}) != len(self.domain.guard_vocabulary)
                or not isfinite(self.timeout) or self.timeout <= 0
                or old.premise_prefix_src != self.prefix(None)
                or old.statement != self.prefix(None) + " " + old.conclusion_src
                or (old.world_id, old.decl_name, old.decl_version) != (
                    ref.world_id, ref.decl_name, ref.decl_version)):
            raise ValueError("Incomplete or mismatched frozen task")
        if self.coverage:
            self.coverage.remaining(self.variables)
        for point in (*self.positives, self.negative):
            if len(point) != len(self.variables) or any(type(n) is not int or n < 0 for n in point):
                raise ValueError("Invalid natural-number witness")
        if not all(isinstance(x, tuple) for x in (
                self.variables, self.clients, self.positives, *self.positives, self.negative)):
            raise TypeError("Mutable task manifest")

    @property
    def binders(self):
        return " ".join(self.variables) + " : Nat"

    def prefix(self, guard):
        extra = "" if guard is None else f"({guard}) → "
        return f"∀ {{{self.binders}}}, {self.before} → {extra}{self.after} →"

    def _typed_guard(self, choice):
        matches = [g for g in self.domain.guard_vocabulary if g.guard_id == choice.guard_id]
        if len(matches) != 1 or choice.arguments not in guard_applications(matches[0]):
            return None
        if not set(choice.arguments) <= set(self.variables):
            return None
        atoms = matches[0].predicate.split("&")
        pieces = [f"{arg} {_ATOMS[atom]}" for arg, atom in zip(choice.arguments, atoms)]
        # Fast rejection for an atom with redundant parentheses or whitespace.
        # All other forms, including hidden aliases, require a semantic witness.
        def normalize(atom):
            return re.sub(r"[()\s]", "", atom)

        if normalize(self.original.conclusion_src) in map(normalize, pieces):
            return None
        return " ∧ ".join(pieces)

    def separation(self, guard, charge_check):
        # A single countermodel to g → C rules out both definitional equality
        # and entailment. H is deliberately absent from this trusted target.
        target = f"∃ {self.binders}, ({guard}) ∧ ¬ ({self.original.conclusion_src})"
        charge_check()
        ok, proof, info = kernel.verify_positive_artifact(
            self.original.header, target, self.separation_proof, decl_name="guardSeparation",
            world_id=self.original.world_id, timeout=self.timeout)
        return proof if ok and info["is_prop"] else None

    def guard(self, choice):
        source = self._typed_guard(choice)
        return source if source and self.separation(source, lambda: None) else None

    @property
    def worst_case_checks(self):
        # Guard separation, two boundary probes, optional coverage, theorem,
        # relation, negative, refutation, and each private positive.
        return 3 + int(self.coverage is not None) + 4 + len(self.positives)

    @property
    def plan(self):
        # One clean application and two independent disabled-route controls.
        adapters = (3,) * len(self.clients)
        total = self.worst_case_checks + sum(adapters)
        # A one-shot submission buys the whole public evaluation contract.
        # Only the private audit records how far this evaluation actually ran.
        return ValidationPlan((self.worst_case_checks,), adapters, 0, 0, total * self.timeout,
                              private_fee_ops=total)


@dataclass(frozen=True)
class Verdict:
    layer: str
    submission_digest: str
    refutation: RefutationRecord
    evidence: tuple[str, ...]
    replacement: CertifiedArtifact | None = None
    clients: tuple[CertifiedArtifact, ...] = ()
    routes: tuple[ClientRoute, ...] = ()

    @property
    def installable(self):
        return (self.layer == "ADMITTED" and self.replacement is not None
                and bool(self.clients) and len(self.clients) == len(self.routes))


class RevisionSession:
    """Freeze once. Evaluation results are private and never enter a proposer view."""

    def __init__(self, task: RevisionTask):
        self._task = task
        self._choice = None
        self._evaluated = False

    def submit(self, choice: GuardChoice):
        if self._choice is not None or type(choice) is not GuardChoice:
            raise ValueError("Expected exactly one guard submission")
        self._choice = choice
        t = self._task
        old = t.original
        # The proposal clock covers only the public statement and guard choice.
        self._digest = kernel._digest([
            old.world_id, old.candidate_id, old.decl_name, old.decl_version,
            old.boundary_manifest_id, old.statement, t.new_version, asdict(choice),
        ])

    def evaluate(self, *, charge_check=lambda: None):
        if self._choice is None or self._evaluated:
            raise ValueError("Private evaluation requires a fresh frozen submission")
        self._evaluated = True
        t = self._task
        submission_digest = kernel._digest([asdict(t), asdict(self._choice)])
        old, d = t.original, t.domain
        evidence = []

        def verdict(layer, artifact=None, clients=(), routes=()):
            return Verdict(layer, submission_digest, t.refutation, tuple(evidence), artifact,
                           tuple(clients), tuple(routes))

        if t.old_status != PremiseStatus.INHABITED_CERT:
            return verdict("scope")
        guard = t._typed_guard(self._choice)
        if guard is None:
            return verdict("L1")
        original_h = f"({t.before}) ∧ ({t.after})"
        revised_h = f"({t.before}) ∧ ({guard}) ∧ ({t.after})"
        prefix = t.prefix(guard)
        coverage = None
        if t.coverage:
            b, condition = t.coverage.binder, t.coverage.condition
            remaining = t.coverage.remaining(t.variables)
            coverage = (f"(∃ {b}, {condition}) ∧ "
                        f"(∀ {b}, ({condition}) → ∃ {remaining}, {revised_h})")
        audit = kernel.audit_premise_status(
            old.header, prefix, old.conclusion_src, inhabit_tactics=t.witness,
            family_coverage_prop=coverage, family_coverage_tactics=t.coverage.proof if t.coverage else None,
            timeout=t.timeout, charge_check=charge_check)
        if (audit["status"] != PremiseStatus.INHABITED_CERT or not audit["is_prop"]):
            return verdict("L2")
        evidence.append(audit["inhabitance"]["checked_term_digest"])
        if coverage:
            evidence.append(audit["coverage"]["checked_term_digest"])

        # Finish L1 after checking inhabitance so a contradictory guard (which
        # entails every proposition) is diagnosed as a vacuity failure at L2.
        separation = t.separation(guard, charge_check)
        if not separation:
            return verdict("L1")
        evidence.append(separation.artifact_id)

        def prove(name, goal, tactics):
            charge_check()
            ok, artifact, info = kernel.verify_positive_artifact(
                old.header, goal, tactics, decl_name=name, decl_version=t.new_version,
                world_id=old.world_id, timeout=t.timeout)
            if ok and info["is_prop"]:
                evidence.append(artifact.artifact_id)
                return artifact
            return None

        target = prefix + " " + old.conclusion_src
        repair = prove(old.decl_name, target, t.proof)
        if not repair:
            return verdict("L3")
        if not d.is_installable:
            return verdict("L4.sampled")
        if d.mode == DomainContractMode.EXACT_RECOVERY and d.domain_src:
            relation = f"({revised_h}) ↔ ({d.domain_src})"
        elif d.mode == DomainContractMode.ENVELOPE and d.required_src and d.allowed_src:
            relation = (f"(({d.required_src}) → ({revised_h})) ∧ "
                        f"(({revised_h}) → ({d.allowed_src})) ∧ "
                        f"(({d.allowed_src}) → ({original_h}))")
        else:
            return verdict("L4.domain")
        if not prove("domainRelation", f"∀ {t.binders}, {relation}", t.domain_proof):
            return verdict("L4.domain")

        def at(prop, point):
            args = " ".join(map(str, point))
            return f"((fun ({t.binders}) => {prop}) {args})"

        negative = f"({original_h}) ∧ ¬ ({old.conclusion_src}) ∧ ¬ ({revised_h})"
        if not prove("negativeBoundary", at(negative, t.negative), "decide"):
            return verdict("L4.negative")
        # Reconstruct the original target independently. A witness annotation
        # alone must never authenticate an unrelated refutation.
        args = " ".join(map(str, t.negative))
        reject = (f"intro h; exact (by decide : ¬ {at(old.conclusion_src, t.negative)}) "
                  f"(@h {args} (by decide) (by decide))")
        charge_check()
        ok, ref, info = kernel.verify_whole_refutation(
            old.header, old.statement, reject, decl_name=old.decl_name,
            world_id=old.world_id, decl_version=old.decl_version, timeout=t.timeout)
        if (not ok or ref.target_digest != t.refutation.target_digest
                or ref.level_scope != t.refutation.level_scope):
            return verdict("L4.refutation")
        evidence.append(ref.checked_term_digest)
        for point in t.positives:
            if not prove("positiveBoundary", at(revised_h, point), "decide"):
                return verdict("L4.positive")

        # Every client gets an independent process and the same trusted theorem.
        cut = f"theorem {old.decl_name} : {target} := by\n  " + t.proof.replace("\n", "\n  ")

        def check_client(c, proof, prelude):
            charge_check()
            return kernel.verify_positive_artifact(
                old.header, c.goal, proof, decl_name=c.name, decl_version=c.client_version,
                world_id=old.world_id, prelude_decls=prelude, timeout=t.timeout,
                live_dependency=old.decl_name if prelude else None)

        clients = []
        routes = []
        for c in t.clients:
            call = (f"have viaRepair := @{old.decl_name} {c.arguments_before} "
                    f"({c.adapter}) {c.arguments_after}")
            proof = "\n".join(x for x in (c.intro, call, c.finish) if x)
            ok, client, info = check_client(c, proof, cut)
            if not ok or not info["is_prop"]:
                return verdict("L5.client")
            evidence.append(client.artifact_id)
            # A type-only edge cannot establish use in the surviving proof.
            required = old.decl_name in info["live_dependencies"]
            # Removing the name alone can break a decorative reference. Keep
            # its spelling but erase its mathematical content in a second run.
            for control in ("", "have viaRepair : True := trivial"):
                disabled = "\n".join(x for x in (c.intro, control, c.finish) if x)
                ok, _, info = check_client(c, disabled, "")
                if ok or info["reason"] != "lean_rejected":
                    required = False
            if not required:
                return verdict("L5.disabled")
            clients.append(client)
            routes.append(ClientRoute(c.route_id, c.query_id, client.expected_type_digest,
                                      (repair.artifact_id, client.artifact_id)))
        return verdict("ADMITTED", repair, clients, routes)
