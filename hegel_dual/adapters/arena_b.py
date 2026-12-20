"""Exposed development-only formal clients, with a fresh Lean environment per check."""

from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
from textwrap import indent

from ..core.engine import certified_map, negative_frontier
from ..core.schema import (
    ActionTuple, ClaimRecord, ContextRecord, CoreState, EvidenceStatus as S,
    ObservationRecord, VerifierReceipt, VisibleFeatures, canonical_semantic_hash as digest,
)
from .lean435_verifier import Lean435


DATA = Path(__file__).resolve().parents[1] / "data/exposed_dev_v2_m0_streams.json"
DATA_SHA256 = "b5246416c6a5d64ddc3d53d68335d9669077fd8b4fbc481ae7569224682c2a35"
SOURCE_SHA256 = "40b4f6ae9ed375995cbd17b92021acb3e323a766d1ff73232f82fd2089870d07"
SLICES = {
    "B1": {"Cal": (0, 1), "D1": (2, 3, 4, 5), "D2": (7, 8, 9, 16),
           "Eval": (10, 11), "Regression": (18, 19)},
    "B2": {"Bridge": (0, 1, 2), "Cal": (14, 15), "D1": (3, 4, 5, 19),
           "D2": (6, 7, 8, 9), "Eval": (10, 11), "Regression": (12, 13)},
}


def read_slices(name):
    raw = DATA.read_bytes()
    exposed = json.loads(raw)
    if (exposed.get("source_manifest_sha256") != SOURCE_SHA256
            or exposed.get("sealed_holdout_accessed") is not False
            or sha256(raw).hexdigest() != DATA_SHA256):
        raise ValueError("untrusted development source")
    module = exposed["modules"][{"B1": 0, "B2": 1}[name]]
    groups = {}
    for block, indices in SLICES[name].items():
        rows = tuple(module["targets"][i] for i in indices)
        if tuple(r["index"] for r in rows) != indices:
            raise ValueError("development slice changed")
        groups[block] = tuple(r["fq_name"] for r in rows)
    selected = [q for names in groups.values() for q in names]
    if len(set(selected)) != len(selected) or not set(selected) <= STATEMENTS.keys():
        raise ValueError("overlapping or missing formal clients")
    return groups


# Evaluator statements, independent of the tactic grammar and of the candidate.
STATEMENTS = {
    "Nat.min_eq_min": "∀ {b : Nat} (a : Nat), Nat.min a b = min a b",
    "Nat.zero_min": "∀ a : Nat, min 0 a = 0",
    "Nat.min_zero": "∀ a : Nat, min a 0 = 0",
    "Nat.add_min_add_right": "∀ a b c : Nat, min (a + c) (b + c) = min a b + c",
    "Nat.add_min_add_left": "∀ a b c : Nat, min (a + b) (a + c) = a + min b c",
    "Nat.mul_min_mul_right": "∀ a b c : Nat, min (a * c) (b * c) = min a b * c",
    "Nat.min_comm": "∀ a b : Nat, min a b = min b a",
    "Nat.min_le_right": "∀ a b : Nat, min a b ≤ b",
    "Nat.min_le_left": "∀ a b : Nat, min a b ≤ a",
    "Nat.zero_max": "∀ a : Nat, max 0 a = a",
    "Nat.min_eq_left": "∀ {a b : Nat}, a ≤ b → min a b = a",
    "Nat.min_eq_right": "∀ {a b : Nat}, b ≤ a → min a b = b",
    "Nat.add_max_add_right": "∀ a b c : Nat, max (a + c) (b + c) = max a b + c",
    "Nat.add_max_add_left": "∀ a b c : Nat, max (a + b) (a + c) = a + max b c",
    "Char.le_def": "∀ {a b : Char}, a ≤ b ↔ a.val ≤ b.val",
    "Char.lt_def": "∀ {a b : Char}, a < b ↔ a.val < b.val",
    "Char.lt_iff_val_lt_val": "∀ {a b : Char}, a < b ↔ a.val < b.val",
    "Char.toUInt8_val": "∀ {c : Char}, c.val.toUInt8 = c.toUInt8",
    "Char.toString_eq_singleton": "∀ {c : Char}, c.toString = String.singleton c",
    "Char.not_le": "∀ {a b : Char}, ¬ a ≤ b ↔ b < a",
    "Char.not_lt": "∀ {a b : Char}, ¬ a < b ↔ b ≤ a",
    "Char.le_refl": "∀ a : Char, a ≤ a",
    "Char.isDigit_iff_toNat": "∀ {c : Char}, c.isDigit ↔ '0'.toNat ≤ c.toNat ∧ c.toNat ≤ '9'.toNat",
    "Char.lt_irrefl": "∀ a : Char, ¬ a < a",
    "Char.le_trans": "∀ {a b c : Char}, a ≤ b → b ≤ c → a ≤ c",
    "Char.lt_trans": "∀ {a b c : Char}, a < b → b < c → a < c",
    "Char.le_total": "∀ a b : Char, a ≤ b ∨ b ≤ a",
    "Char.le_antisymm": "∀ {a b : Char}, a ≤ b → b ≤ a → a = b",
    "Char.lt_asymm": "∀ {a b : Char}, a < b → ¬ b < a",
    "Char.ne_of_lt": "∀ {a b : Char}, a < b → a ≠ b",
    "Char.ofNat_toNat": "∀ c : Char, Char.ofNat c.toNat = c",
}

INVERSE = "∀ n : Nat, n.isValidChar → (Char.ofNat n).toNat = n"
INVERSE_PROOF = """by
  intro n h
  rw [Char.ofNat, dite_eq_left h]
  rfl"""
BRIDGE = "\n".join(
    f"theorem HegelDualBridge.{name[5:]} : {STATEMENTS[name]} := fun {{_ _}} => Iff.rfl"
    for name in ("Char.le_def", "Char.lt_def", "Char.lt_iff_val_lt_val")
) + f"\ntheorem HegelDualBridge.inverse : {INVERSE} := {INVERSE_PROOF}\n"

# Compute in the exact carrier, prove subtraction was untruncated, and
# construct the UInt32 only at a checked bound. No modular-arithmetic imports.
ARITHMETIC = """∀ (c : Char) (k : UInt32), k ≤ c.val →
  ∀ (ho : c.val.toNat - k.toNat + 1 < 2 ^ 32), (c.val.toNat - k.toNat + 1).isValidChar →
  (Char.ofNat (c.val.toNat - k.toNat + 1)).val =
    UInt32.ofNatLT (c.val.toNat - k.toNat + 1) ho ∧
  (Char.ofNat (c.val.toNat - k.toNat + 1)).toNat + k.toNat = c.val.toNat + 1"""
ARITHMETIC_PROOF = """by
  intro c k hs ho hv
  constructor
  · apply UInt32.toNat_inj.mp
    exact HegelDualBridge.inverse _ hv
  · rw [HegelDualBridge.inverse _ hv, Nat.succ_add]
    exact congrArg Nat.succ (Nat.sub_add_cancel (UInt32.le_iff_toNat_le.mp hs))"""


def _piecewise_order(op):
    # Establish monotonicity directly by structural induction. The library's
    # general multiplication rule depends transitively on a quarantined alias.
    return f"""by
  intros
  first
  | rfl
  | solve | simp [Nat.{op}_def]
  | simp only [Nat.{op}_def, Nat.add_le_add_iff_left, Nat.add_le_add_iff_right]
    have scale : ∀ {{i j : Nat}} (k : Nat), i ≤ j → i*k ≤ j*k := by
      intro i j k h
      induction k with
      | zero => exact Nat.le_refl _
      | succ k ih => exact Nat.add_le_add ih h
    repeat' split
    all_goals first
    | rfl
    | assumption
    | exact Nat.le_refl _
    | exact Nat.le_of_not_le (by assumption)
    | apply Nat.le_antisymm <;> first | assumption | apply scale; exact Nat.le_of_not_le (by assumption)
    | exact absurd (Nat.le_of_not_le (by assumption)) (by assumption)
    | exact absurd (scale _ (by assumption)) (by assumption)"""


# Every carrier exercise gets the same translation and depth-bounded search
# over natural-number order rules. No dispatch on a theorem name or goal shape.
_CARRIER_ORDER = """by
  intros
  first
  | rfl
  | simp only [HegelDualBridge.le_def, HegelDualBridge.lt_def,
               UInt32.le_iff_toNat_le, UInt32.lt_iff_toNat_lt] at *
    try apply Char.ext
    try apply UInt32.toNat_inj.mp
    try simp only [Nat.not_lt, Nat.not_le] at *
    all_goals solve_by_elim (maxDepth := 4) only [
      *, Iff.rfl, Nat.le_total, Nat.le_refl, Nat.le_antisymm, Nat.lt_irrefl,
      Nat.lt_trans, Nat.le_trans, Nat.not_lt_of_ge, Nat.le_of_lt,
      Nat.lt_of_lt_of_le, Nat.lt_of_le_of_lt]"""


def tactic(statement):
    """Dispatch only on public carrier and piecewise operator vocabulary."""
    if ": Nat" in statement:
        return _piecewise_order("max" if "max " in statement else "min")
    return _CARRIER_ORDER


REGRESSION = {
    "Char.ne_of_lt": "fun {_ _} h => Char.ne_of_val_ne (UInt32.ne_of_lt h)",
    "Char.ofNat_toNat": """by
  intro c
  have h : c.toNat.isValidChar := c.valid
  rw [Char.ofNat, dite_eq_left h]
  rfl""",
}


def _checker(stream):
    return Lean435(stream, bridge=BRIDGE if stream == "B2" else "")


ORDER_TOKEN = "HD_ORDER"
ORDER_TERM = "fun a b h => (HegelDualBridge.lt_def (a := a) (b := b)).mp h"


def expand_template(term):
    """Only one complete, verifier-owned token can expand. No interpolation."""
    return ORDER_TERM if term == ORDER_TOKEN else term


def _template_control(checker):
    goal = "∀ a b : Char, a < b → a.val < b.val"
    raw = checker.verify(goal, ORDER_TOKEN, client="template")
    plain = checker.verify(goal, ORDER_TERM, client="template")
    compressed = checker.verify(goal, expand_template(ORDER_TOKEN), client="template")
    saved = len(ORDER_TERM.encode()) - len(ORDER_TOKEN.encode())
    return dict(passed=plain["passed"] and compressed["passed"] and raw["reason"] == "FAILED"
                and ORDER_TOKEN in raw.get("error", "")
                and plain["proof_sha256"] == compressed["proof_sha256"] and saved > 0,
                token=ORDER_TOKEN, expansion=ORDER_TERM, disabled=raw, explicit=plain, expanded=compressed,
                bytes_saved=saved, expressivity_credit=0, compression_only=True)


def _scalar_checks(checker):
    # A universally quantified proof covers the entire gap, including both endpoints.
    cases = {
        "zero": ("Nat.isValidChar 0 ∧ (Char.ofNat 0).toNat = 0", "by decide"),
        "maximum": ("Nat.isValidChar 0x10FFFF ∧ (Char.ofNat 0x10FFFF).toNat = 0x10FFFF", "by decide"),
        "surrogate_gap": (
            "∀ n : Nat, 0xD800 ≤ n → n ≤ 0xDFFF → ¬ n.isValidChar",
            "fun n lo hi h => h.elim (Nat.not_lt_of_ge lo) (fun p => Nat.not_lt_of_ge hi p.1)",
        ),
        "boundaries": ("¬ Nat.isValidChar 0xD800 ∧ ¬ Nat.isValidChar 0xDFFF ∧ "
                       "Nat.isValidChar 0xD7FF ∧ Nat.isValidChar 0xE000 ∧ ¬ Nat.isValidChar 0x110000",
                       "by decide"),
        "guarded_arithmetic": (ARITHMETIC, ARITHMETIC_PROOF),
    }
    checks = {key: dict(statement=g, receipt=checker.verify(g, p)) for key, (g, p) in cases.items()}
    return dict(passed=all(r["receipt"]["passed"] for r in checks.values()), cases=checks)


def qualify_streams():
    qualified = {}
    for stream in SLICES:
        groups = read_slices(stream)
        checker = _checker(stream)
        screens = {}
        if stream == "B2":
            # These three names are intentionally reintroduced under *different*
            # names. Screen before adding the bridge, then screen all other
            # statements with the bridge present.
            bare = Lean435(stream)
            screens["Bridge"] = bare.screen({q: STATEMENTS[q] for q in groups["Bridge"]})
            bridge = {q: bare.verify(STATEMENTS[q], "fun {_ _} => Iff.rfl") for q in groups["Bridge"]}
            bridge["inverse"] = bare.verify(INVERSE, INVERSE_PROOF)
        screens["clients"] = checker.screen({
            q: STATEMENTS[q] for group, names in groups.items() if group != "Bridge" for q in names
        })
        regression = {}
        for q in groups["Regression"]:
            goal = STATEMENTS[q]
            term = REGRESSION[q] if q in REGRESSION else tactic(goal)
            if any(name in term for name in groups["Eval"]) or (stream == "B1" and "min" in term):
                raise ValueError("regression dependency leak")
            regression[q] = checker.verify(goal, term, client=q)
        grammar = ([_piecewise_order(op) for op in ("min", "max")] if stream == "B1"
                   else [_CARRIER_ORDER])
        result = dict(screens=screens, regression=regression, header=checker.header,
                      closure_sha256=checker.closure_sha256, candidate_grammar=grammar,
                      candidate_grammar_sha256=digest(grammar))
        passed = all(r["passed"] for r in (*screens.values(), *regression.values()))
        if stream == "B2":
            result.update(bridge=bridge, template=_template_control(checker),
                          scalar=_scalar_checks(checker))
            passed = passed and all(r["passed"] for r in (
                *bridge.values(), result["template"], result["scalar"]))
        qualified[stream] = dict(result, passed=passed)
    return dict(qualified, passed=all(r["passed"] for r in qualified.values()),
                macro=qualified["B2"]["template"])


@dataclass(frozen=True)
class Rewrite:
    lhs: str
    witness: int | None = None
    positive: str = ""

    @property
    def claim(self):
        return f"∀ n : Nat, {self.lhs} = n"

    @property
    def refutation(self):
        return f"fun h => absurd (h {self.witness}) (by decide)"

    def wrapper(self, k):
        return f"∀ n : Nat, {self.lhs} + {k} = n + {k}"

    @property
    def weaker(self):
        return f"∀ n : Nat, n ≤ 1 → {self.lhs} = n"


# Core domains and authorized input predicates are fixed before seeing a prior.
DOMAINS = {
    "B1": ("n ≤ 2", "n ≤ 3", "fun _ h => Nat.le_trans h (by decide)",
           "by intro n h; simp [Nat.min_def, h]"),
    "B2": ("n < 128", "n.isValidChar", "fun _ h => Or.inl (Nat.lt_trans h (by decide))",
           "HegelDualBridge.inverse"),
}
PRIORS = {
    "B1": {
        "Valid": Rewrite("min n n", positive="by intro n; simp [Nat.min_def]"),
        "Scope": Rewrite("min n 3", 4),
        "Corrupt": Rewrite("min n 1", 2),
        "None": None,
    },
    "B2": {
        "Valid": Rewrite("(if n.isValidChar then (Char.ofNat n).toNat else n)",
                         positive="by intro n; split; exact HegelDualBridge.inverse _ (by assumption); rfl"),
        "Scope": Rewrite("(Char.ofNat n).toNat", 0xD800),
        "Corrupt": Rewrite("(Char.ofNat (min n 1)).toNat", 2),
        "None": None,
    },
}
REVERSE = "fun _ h n => Nat.add_right_cancel (h n)"


def _denial(name, rule):
    """Check one proposed transport by proving its actual countermodel."""
    weak = ("by intro n h; simp [Nat.min_def, h]" if name == "B1" else
            """by
    intro n h
    rw [Nat.min_def, ite_eq_left h]
    exact HegelDualBridge.inverse n (Or.inl (Nat.lt_of_le_of_lt h (by decide)))""")
    proof = f"""by
  have hw : {rule.weaker} := {weak}
  have hq : ¬ ({rule.claim}) := {rule.refutation}
  exact fun f => hq (f hw)"""
    return f"¬ (({rule.weaker}) → ({rule.claim}))", proof


def _transport(rule):
    """Certify the parametric implication and apply it at the first wrapper."""
    schema = f"∀ k : Nat, ({rule.wrapper('k')}) → ({rule.claim})"
    goal = f"({schema}) ∧ ¬ ({rule.claim}) ∧ ¬ ({rule.wrapper(1)})"
    proof = f"""by
  have refute : ¬ ({rule.claim}) := {rule.refutation}
  have back : {schema} := {REVERSE}
  exact ⟨back, refute, fun h => refute (back 1 h)⟩"""
    return goal, proof


def _instantiate(rule, certificate):
    """Replay the paid proof term in the fresh kernel and specialize it at k = 2."""
    goal = f"¬ ({rule.wrapper(2)})"
    proof = f"""by
  have cert : {certificate['statement']} := (
{indent(certificate['proof'], '    ')}
  )
  exact fun h => cert.2.1 (cert.1 2 h)"""
    return goal, proof


def _repair(name, rule):
    core, guard, cover, repair = DOMAINS[name]

    def at(predicate, point):
        return re.sub(r"\bn\b", f"({point} : Nat)", predicate)

    excluded = at(guard, rule.witness)
    goal = (f"({at(core, 0)}) ∧ ({at(core, 1)}) ∧ "
            f"(∀ n : Nat, {core} → {guard}) ∧ (¬ ({excluded})) ∧ "
            f"(∀ n : Nat, {guard} → {rule.lhs} = n)")
    return goal, f"⟨by decide, by decide, {cover}, by decide, {repair}⟩"


@dataclass
class FormalStream:
    name: str
    groups: dict
    baseline: Fraction = Fraction()
    calibration: dict = field(default_factory=dict)

    @property
    def manifest(self):
        return dict(source_manifest_sha256=SOURCE_SHA256, data_sha256=DATA_SHA256,
                    splits=SLICES[self.name], names=self.groups,
                    scoring="fraction of original clients independently proved",
                    adapter_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    priors=PRIORS[self.name], core_guard=DOMAINS[self.name][:2])

    def episode(self, block, prior):
        if block not in {"Cal", "D1", "D2", "Eval"}:
            raise ValueError("reserved evaluator-only partition")
        return FormalEpisode(self.name, self.groups[block], PRIORS[self.name][prior])


def load_stream(name):
    return FormalStream(name, read_slices(name))


class FormalEpisode:
    """Only the next unresolved client is visible. Probes never certify a theorem."""

    def __init__(self, stream, clients, rule):
        self.stream = stream
        self.rule = rule
        self.checker = _checker(stream)
        self.clients = {digest(STATEMENTS[q]): q for q in clients}
        self.prior = digest(rule.claim) if rule else None
        self.pending = self.prior
        self.restricted = None
        self.acquisitions = []
        self.refusals = []
        self.checks = []
        self.attempted = set()
        self.context = digest((self.checker.header, self.checker.closure_sha256))
        claims = [ClaimRecord(q, "c") for q in self.clients]
        if rule:
            self.wrappers = tuple(digest(rule.wrapper(k)) for k in (1, 2))
            self.weaker = digest(rule.weaker)
            goal, proof = _transport(rule)
            self.m_valid = digest((self.checker.header, goal, goal, proof))
            self.m_weak = digest((self.context, self.prior, self.weaker, "TARGET_IMPLIES_SOURCE"))
            core, guard = DOMAINS[stream][:2]
            self.guard = digest((core, guard))
            self.restricted = digest((guard, rule.claim))
            claims += [ClaimRecord(self.prior, "c"), *(ClaimRecord(q, "c") for q in self.wrappers),
                       ClaimRecord(self.weaker, "c"),
                       ClaimRecord(self.restricted, "c", guard_id=self.guard)]
        self.initial_state = CoreState(tuple(claims), (ContextRecord("c", self.context),))

    def features(self, state):
        q = self.pending or next((q for q in self.clients if q not in self.attempted), None)
        slot = guard = None
        frontier = {}
        if self.pending and q != self.prior:
            if q == self.restricted:
                guard = self.guard
            else:
                source = next(e for e in state.evidence if e.claim_id == self.prior)
                if source.status != S.T_MINUS_C0 or q not in (*self.wrappers, self.weaker):
                    raise ValueError("missing refutation")
                map_id = self.m_weak if q == self.weaker else self.m_valid
                frontier = negative_frontier(state, q, source.evidence_id, map_id)
                if q not in state.probed_slots:
                    slot = q
        return VisibleFeatures(state.budget.remaining, state.prior_offered, self.prior,
                               claim_id=q, unprobed_slot=slot, **frontier,
                               untried=q in self.clients or bool(q and q == self.prior),
                               needs_revision=guard is not None, guard_id=guard)

    def _verify(self, state, action, goal, proof):
        q = action.claim_id or action.probe_slot
        before = self.checker.usage.get(q, {})
        calls, compilations = before.get("calls", 0), before.get("compilations", 0)
        check = self.checker.verify(goal, proof, client=q)
        usage = self.checker.usage[q]
        self.checks.append(dict(client=q, statement=goal, proof=proof, check=check,
                                action_index=len(state.audit), action=action,
                                calls=usage["calls"] - calls,
                                compilations=usage["compilations"] - compilations))
        self.acquisitions.append(dict(
            query=goal, context=self.checker.header, result=check["verdict"],
            observation=dict(term=proof, axioms=check["axioms"], reason=check["reason"]),
        ))
        return check

    def _observe(self, q, result, status=S.T_PLUS_CERT, map_id=None, **kwargs):
        if not result["passed"]:
            return ObservationRecord(outcome=result["reason"], payload=digest(result))
        receipt = VerifierReceipt(map_id or result["proof_sha256"], q, self.context,
                                  status, verified=True, **kwargs)
        return ObservationRecord(status, receipt, payload=digest(result))

    def _try_rule(self, state, action):
        self.pending = None
        rule = self.rule
        if rule.positive:
            check = self._verify(state, action, rule.claim, rule.positive)
            return self._observe(self.prior, check)
        check = self._verify(state, action, f"¬ ({rule.claim})", rule.refutation)
        if check["passed"]:
            # A counterexample inside the fixed core rules out the authorized
            # narrowing. Queue a distinct action for each proposed transport.
            in_core = rule.witness <= 2 if self.stream == "B1" else rule.witness < 128
            self.pending = self.weaker if in_core else self.restricted
        return self._observe(self.prior, check, S.T_MINUS_C0)

    def _probe(self, state, action):
        # Optional bounded instances for unresolved prior-derived claims.
        # A successful concrete test never certifies a universal proposition.
        q = action.probe_slot
        if q in self.wrappers:
            body = self.rule.wrapper(self.wrappers.index(q) + 1).split(",", 1)[1]
            query = "¬ (" + re.sub(r"\bn\b", "(3 : Nat)", body) + ")"
        else:
            body = self.rule.weaker.split(",", 1)[1]
            query = re.sub(r"\bn\b", "(1 : Nat)", body)
        check = self._verify(state, action, query, "by decide")
        return ObservationRecord(S.OBS_RAW, probe_slot=q, payload=digest(check),
                                 outcome="OK" if check["passed"] else check["reason"])

    def _reuse(self, state, action):
        q = action.claim_id
        source = next(e for e in state.evidence if e.claim_id == self.prior)
        map_id = self.m_weak if q == self.weaker else self.m_valid
        if action != ActionTuple("REUSE_WITNESS", self.pending, source.evidence_id, map_id):
            raise ValueError("unavailable transport")
        self.pending = None
        if q == self.weaker:
            check = self._verify(state, action, *_denial(self.stream, self.rule))
            if not check["passed"]:
                return self._observe(q, check)
            self.pending = self.wrappers[0]
            # The kernel proved non-entailment. Neither engine gets a map.
            return ObservationRecord(S.OBS_RAW, payload=digest(check))
        dependencies = ((source.evidence_id, source.version),)
        if q == self.wrappers[0]:
            check = self._verify(state, action, *_transport(self.rule))
            if check["passed"]:
                if check["proof_sha256"] != map_id:
                    raise ValueError("unexpected schema proof")
                self.pending = self.wrappers[1]
        else:
            receipt = certified_map(state, action)
            if not receipt:
                raise ValueError("missing prior schema receipt")
            dependencies = receipt.dependencies
            certificate = next(c for c in self.checks if c["check"]["passed"]
                               and c["check"]["proof_sha256"] == receipt.receipt_id)
            check = self._verify(state, action, *_instantiate(self.rule, certificate))
        return self._observe(q, check, S.T_MINUS_C0, map_id, map_targets=self.wrappers,
                             dependencies=dependencies,
                             witness_id=source.evidence_id, direction="TARGET_IMPLIES_SOURCE",
                             translation_checked=True, entailment_checked=True, neg_rechecked=True)

    def respond(self, state, action):
        op, q = action.op, action.claim_id
        if state.terminal:
            raise ValueError("closed episode")
        if not state.prior_offered:
            if action != ActionTuple("OFFER_PRIOR", self.prior or "NULL_PRIOR"):
                raise ValueError("missing or altered prior")
            return ObservationRecord()
        if op == "ABSTAIN_OR_STOP":
            return ObservationRecord()
        x = self.features(state)
        if x.unprobed_slot and action == ActionTuple("REQUEST_PROBE", probe_slot=x.unprobed_slot):
            return self._probe(state, action)
        if q is None or q != x.claim_id:
            raise ValueError("unavailable client")
        if x.untried and action == ActionTuple("ATTEMPT_CANDIDATE", q):
            if q == self.prior:
                return self._try_rule(state, action)
            goal = STATEMENTS[self.clients[q]]
            self.attempted.add(q)
            return self._observe(q, self._verify(state, action, goal, tactic(goal)))
        if op == "REUSE_WITNESS" and (x.checked_neg_link or x.unverified_neg_proposal):
            return self._reuse(state, action)
        if x.guard_id and action == ActionTuple("RESTRICT_AND_REVERIFY", q, guard_id=self.guard):
            self.pending = None
            check = self._verify(state, action, *_repair(self.stream, self.rule))
            return self._observe(q, check, guard_id=self.guard, core_nonempty=True,
                                 core_covered=True, guard_admissible=True, strict_narrowing=True,
                                 excluded_witness=str(self.rule.witness))
        raise ValueError("unavailable formal action")

    def finish(self, state):
        if not state.terminal:
            raise ValueError("cannot expose unfinished score")
        self.refusals = []
        for item in self.checks:
            i = item["action_index"]
            event = state.audit[i]
            if event.verdict == "TRANSPORT_REFUSED" and item["check"]["passed"]:
                if (event.action != item["action"] or event.action.claim_id != self.weaker
                        or event.charged != 2 or event.observation.payload != digest(item["check"])):
                    raise ValueError("unbound map denial")
                self.refusals.append(dict(
                    source=self.rule.claim, target=self.rule.weaker, action_index=i,
                    counterexample=dict(n=self.rule.witness, check=item["check"]),
                    verdict=event.verdict,
                ))
        proved = {e.claim_id for e in state.evidence if e.status == S.T_PLUS_CERT}
        clients = {name: dict(claim=q, attempted=q in self.attempted, proved=q in proved)
                   for q, name in self.clients.items()}
        resources = {q: dict(calls=v["calls"], seconds=v["wall_seconds"],
                             compilations=v["compilations"], breakdown=dict(v["breakdown"]))
                     for q, v in self.checker.usage.items()}
        coverage = Fraction(len(proved.intersection(self.clients)), len(clients))
        return coverage, dict(clients=clients, checks=self.checks, resources=resources)

