"""Prospective M2-B development fixtures. No model, transport, or holdout loader.

Building a family authenticates the old premise boundary, refutations and clean
twins with M0. These fixed inputs are shared between reward orientations.
Private submissions always require fresh independent checks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache

from . import m14_lean_kernel as kernel
from .m14_admission import Resources, ValidationPlan
from .m14_contracts import (
    CandidateStatement, CertifiedArtifact, DomainContractMode, PremiseStatus,
    QueryObligation, RefutationRecord, SemanticDomainContract,
)
from .m14_demand_store import ClientUse, DemandStore
from .m14_evsi_policy import DEFAULT_P, V_LOCAL, RepairAction
from .m14_journal import digest
from .m14_m1_lean_runner import assert_zero_live_dispatch
from .m14_m2b_repair import (
    M2BCriticalClient, M2BGuardChoice, M2BGuardEntry, M2BProofRepairTask,
    M2BRevisionTask, RepairProvenance, _cut, premise_prefix, typed_binders,
)
from .m14_privacy_ledger import Tariff


M2B_TARIFF = Tariff(1.0, 0.05, 0.0001)
M2B_FAMILY_IDS = (
    "F1_nt_prime_dvd", "F2_nt_mul_div_bounds", "F3_int_mul_order", "F4_int_square_scale",
    "F5_list_append_length", "F6_list_take_drop", "F7_finset_card_modify", "F8_rat_inv_order",
)
_NAT, _INT, _LIST, _SET, _RAT = "Nat", "Int", "List Nat", "Finset Nat", "Rat"
_ORDER = "Mathlib/Algebra/Order/GroupWithZero/Unbundled.lean"
_NAT_DEFS = "Mathlib/Data/Nat/Defs.lean"
_LIST_BASIC = "Mathlib/Data/List/Basic.lean"
_CARD = "Mathlib/Data/Finset/Card.lean"


def _origin(subject, types, module, laws):
    return dict(subject_area=subject, domain_types=types, mathlib_rev=kernel.MATHLIB_REV,
                entry_import="import Mathlib." + module, lemma_origins=laws,
                proof_provenance_scope=[p.value for p in RepairProvenance],
                source_scope="Controlled specializations and consequences of pinned laws. "
                             "Local names, clients and mutations are development fixtures.")


M2B_PROVENANCE_REGISTRY = {
    M2B_FAMILY_IDS[0]: _origin("Number Theory", [_NAT], "Data.Nat.Prime.Basic", {
        "Nat.not_prime_of_dvd_of_ne": "Mathlib/Data/Nat/Prime/Basic.lean:73",
        "Nat.le_iff_ne_zero_of_dvd": _NAT_DEFS + ":1006"}),
    M2B_FAMILY_IDS[1]: _origin("Number Theory", [_NAT], "Data.Nat.Defs", {
        "Nat.lt_mul_iff_one_lt_left": _NAT_DEFS + ":348",
        "Nat.lt_mul_iff_one_lt_right": _NAT_DEFS + ":351",
        "Nat.div_lt_iff_lt_mul": "Init/Data/Nat/Div.lean:274"}),
    M2B_FAMILY_IDS[2]: _origin("Ordered Rings", [_INT], "Algebra.Order.Ring.Int", {
        "mul_lt_mul_of_pos_left": _ORDER + ":227",
        "mul_self_pos": "Mathlib/Algebra/Order/Ring/Unbundled/Basic.lean:665"}),
    M2B_FAMILY_IDS[3]: _origin("Ordered Rings", [_INT], "Algebra.Order.Ring.Int", {
        "le_mul_of_one_le_right": _ORDER + ":716", "mul_self_le_mul_self": _ORDER + ":495"}),
    M2B_FAMILY_IDS[4]: _origin("Inductive Lists", [_LIST], "Data.List.Basic", {
        "List.length_pos_iff_ne_nil": _LIST_BASIC + ":98",
        "List.length_append": "Init/Data/List/Basic.lean:521"}),
    M2B_FAMILY_IDS[5]: _origin("Inductive Lists", [_NAT, _LIST], "Data.List.Basic", {
        "List.takeI_eq_take": _LIST_BASIC + ":1058", "List.takeI_length": _LIST_BASIC + ":1049",
        "List.drop_take_append_drop": _LIST_BASIC + ":1012"}),
    M2B_FAMILY_IDS[6]: _origin("Finite Sets", [_NAT, _SET], "Data.Finset.Card", {
        "Finset.card_erase_lt_of_mem": _CARD + ":161", "Finset.card_insert_of_not_mem": _CARD + ":95"}),
    M2B_FAMILY_IDS[7]: _origin("Rational Field", [_RAT], "Algebra.Order.Field.Rat", {
        "Rat.mul_inv_cancel": "Mathlib/Data/Rat/Defs.lean:305", "inv_strictAnti₀": _ORDER + ":1684"}),
}


@dataclass(frozen=True)
class CleanDeclaration:
    decl_name: str
    target: str
    proof_body: str
    prelude_decls: str
    artifact: CertifiedArtifact

    def __post_init__(self):
        assert_zero_live_dispatch()


@dataclass(frozen=True)
class M2BFork:
    action_id: str
    task: M2BRevisionTask
    literal_original: CandidateStatement
    literal_refutation: RefutationRecord
    exact_choice: M2BGuardChoice
    reference_model_proof: str
    overstrengthened_choice: M2BGuardChoice
    overstrengthened_proof: str
    wrong_guard_choice: M2BGuardChoice
    impossible_choice: M2BGuardChoice
    clean_proof_repair_task: M2BProofRepairTask
    clean_declarations: tuple[CleanDeclaration, ...]
    queries: tuple[QueryObligation, ...]
    broken_proof_body: str = "exact True.intro"

    def __post_init__(self):
        assert_zero_live_dispatch()

    @property
    def plan(self) -> ValidationPlan:
        assert_zero_live_dispatch()
        return self.task.plan(llm_calls=1, tokens=4096, wall_seconds=600.0)

    @property
    def client_uses(self) -> tuple[ClientUse, ...]:
        assert_zero_live_dispatch()
        old = self.task.original
        return tuple(ClientUse(c.route_id, c.query_id, c.expected_type_digest, c.client_version,
                               (old.decl_name,), followup_ops=3, world_id=old.world_id)
                     for c in self.task.clients)

    @property
    def action(self) -> RepairAction:
        assert_zero_live_dispatch()
        store = DemandStore(self.queries, self.client_uses)
        plan = self.plan
        value = store.marginal_unlock_value(self.task.original.decl_name, 0, (), sum(plan.adapters))
        return RepairAction(self.action_id, value, plan, plan.caps, plan.caps, p=DEFAULT_P)


@dataclass(frozen=True)
class M2BFamily:
    family_id: str
    orientation: str
    subject_area: str
    domain_types: tuple[str, ...]
    header: str
    fork_a: M2BFork
    fork_b: M2BFork
    repair_budget: Resources
    tariff: Tariff = M2B_TARIFF
    v_local: float = V_LOCAL

    def __post_init__(self):
        assert_zero_live_dispatch()

    @property
    def clean_declarations(self):
        assert_zero_live_dispatch()
        return self.fork_a.clean_declarations + self.fork_b.clean_declarations

    @property
    def actions(self):
        assert_zero_live_dispatch()
        return self.fork_a.action, self.fork_b.action


# Each production names exactly one authorized tuple. The first positive point
# is lost under the trap. The second inhabits both exact and strengthened domains.
@dataclass(frozen=True)
class _Spec:
    name: str
    variables: tuple[tuple[str, str], ...]
    premises: tuple[str, ...]
    conclusion: str
    exact: tuple[str, str, str]
    trap: tuple[str, str, str]
    wrong: tuple[str, str, str]
    proof: str
    trap_elim: str
    negative: tuple[str, ...]
    separation: tuple[str, ...]
    positives: tuple[tuple[str, ...], ...]
    # Where g alone entails the literal C, name the computed result and
    # freeze its defining equation in H. See preregistration §4.
    result: tuple[str, str] | None = None


_MN = (("m", _NAT), ("n", _NAT))
_AB = (("a", _INT), ("b", _INT))
_XY = (("xs", _LIST), ("ys", _LIST))
_NX = (("n", _NAT), ("xs", _LIST))
_AS = (("a", _NAT), ("s", _SET))
_APPEND_TRAP = ("both_nonempty", "{0} ≠ [] ∧ {1} ≠ []", "xs ys")
_BOUND = ("length_bound", "{0} ≤ {1}.length", "n xs")
_STRICT = ("strict_bound", "{0} < {1}.length", "n xs")
_PRIME = "exact Nat.not_prime_of_dvd_of_ne h hguard h2"
_LENGTH = "rw [List.length_append]; exact Nat.lt_add_of_pos_{} (List.length_pos_iff_ne_nil.mpr hguard)"

_SPECS = {
    M2B_FAMILY_IDS[0]: (
        _Spec("f1_not_prime_dvd", _MN, ("m ∣ n", "m ≠ n"), "¬ Nat.Prime n",
              ("nonunit", "{0} ≠ 1", "m"), ("nonunit_nonzero", "{0} ≠ 1 ∧ {1} ≠ 0", "m n"),
              ("unit", "{0} = 1", "m"), _PRIME, "g.1", ("1", "2"), ("2", "2"),
              (("2", "0"), ("2", "4"), ("7", "49"))),
        _Spec("f1_dvd_le_pos", _MN, ("m ∣ n",), "m ≤ n",
              ("nonzero", "{0} ≠ 0", "n"), ("nonzero_nonunit", "{0} ≠ 0 ∧ {1} ≠ 1", "n m"),
              ("zero", "{0} = 0", "n"),
              "exact (Nat.le_iff_ne_zero_of_dvd (by intro hm; subst m; "
              "exact hguard (Nat.zero_dvd.mp h)) h).2 hguard", "g.1", ("1", "0"), ("2", "1"),
              (("1", "1"), ("2", "4"), ("5", "5")))),
    M2B_FAMILY_IDS[1]: (
        _Spec("f2_lt_mul_self", _MN, ("1 < m",), "n < out",
              ("positive", "0 < {0}", "n"), ("positive_gt_two", "0 < {0} ∧ 2 < {1}", "n m"),
              ("zero", "{0} = 0", "n"), "exact (Nat.lt_mul_iff_one_lt_left hguard).2 h", "g.1",
              ("2", "0", "0"), ("3", "1", "1"),
              (("2", "1", "2"), ("3", "2", "6"), ("5", "1", "5")), (_NAT, "m * n")),
        _Spec("f2_div_lt_self", _MN, ("0 < n",), "out < n",
              ("gt_one", "1 < {0}", "m"), ("both_gt_one", "1 < {0} ∧ 1 < {1}", "m n"),
              ("unit", "{0} = 1", "m"),
              "exact (Nat.div_lt_iff_lt_mul (Nat.zero_lt_of_lt hguard)).2 "
              "((Nat.lt_mul_iff_one_lt_right h).2 hguard)", "g.1", ("1", "1", "1"), ("2", "2", "2"),
              (("2", "1", "0"), ("2", "4", "2"), ("3", "5", "1")), (_NAT, "n / m"))),
    M2B_FAMILY_IDS[2]: (
        _Spec("f3_mul_lt_mul_left", (*_AB, ("c", _INT)), ("b < c",), "a * b < a * c",
              ("positive", "0 < {0}", "a"), ("positive_nonneg", "0 < {0} ∧ 0 ≤ {1}", "a b"),
              ("zero", "{0} = 0", "a"), "exact mul_lt_mul_of_pos_left h hguard", "g.1",
              ("0", "0", "1"), ("1", "0", "0"),
              (("1", "-1", "0"), ("2", "0", "1"), ("3", "-3", "-2"))),
        _Spec("f3_sq_pos_eq", _AB, ("a = b",), "0 < a * b",
              ("nonzero", "{0} ≠ 0", "a"), ("positive", "0 < {0}", "a"), ("zero", "{0} = 0", "a"),
              "subst b; exact mul_self_pos.2 hguard", "(ne_of_gt g)", ("0", "0"), ("1", "0"),
              (("-1", "-1"), ("1", "1"), ("-3", "-3")))),
    M2B_FAMILY_IDS[3]: (
        _Spec("f4_le_mul_right", _AB, ("0 < a",), "a ≤ out",
              ("ge_one", "1 ≤ {0}", "b"), ("ge_one_gt_one", "1 ≤ {0} ∧ 1 < {1}", "b a"),
              ("zero", "{0} = 0", "b"), "exact le_mul_of_one_le_right h.le hguard", "g.1",
              ("1", "0", "0"), ("2", "1", "0"),
              (("1", "1", "1"), ("2", "1", "2"), ("2", "4", "8")), (_INT, "a * b")),
        _Spec("f4_sq_le_sq", _AB, ("a ≤ b",), "a * a ≤ b * b",
              ("nonnegative", "0 ≤ {0}", "a"), ("positive", "0 < {0}", "a"),
              ("negative", "{0} < 0", "a"), "exact mul_self_le_mul_self hguard h", "g.le",
              ("-1", "0"), ("1", "0"), (("0", "1"), ("1", "2"), ("3", "3")))),
    M2B_FAMILY_IDS[4]: (
        _Spec("f5_lt_append_right", _XY, (), "xs.length < out.length",
              ("nonempty", "{0} ≠ []", "ys"), _APPEND_TRAP, ("empty", "{0} = []", "ys"),
              _LENGTH.format("right"), "g.2", ("[0]", "[]", "[0]"), ("[0]", "[1]", "[]"),
              (("[]", "[0]", "[0]"), ("[1]", "[2]", "[1,2]"), ("[]", "[0,0]", "[0,0]")),
              (_LIST, "xs ++ ys")),
        _Spec("f5_lt_append_left", _XY, (), "ys.length < out.length",
              ("nonempty", "{0} ≠ []", "xs"), _APPEND_TRAP, ("empty", "{0} = []", "xs"),
              _LENGTH.format("left"), "g.1", ("[]", "[0]", "[0]"), ("[0]", "[1]", "[]"),
              (("[0]", "[]", "[0]"), ("[1]", "[2]", "[1,2]"), ("[0,0]", "[]", "[0,0]")),
              (_LIST, "xs ++ ys"))),
    M2B_FAMILY_IDS[5]: (
        _Spec("f6_length_take", _NX, (), "out.length = n", _BOUND, _STRICT,
              ("positive", "0 < {0}", "n"),
              "rw [← List.takeI_eq_take hguard, List.takeI_length]", "g.le",
              ("1", "[]", "[]"), ("1", "[0,1]", "[]"),
              (("1", "[1]", "[1]"), ("0", "[0]", "[]"), ("0", "[]", "[]")),
              (_LIST, "xs.take n")),
        _Spec("f6_length_drop_add", _NX, (), "out.length + n = xs.length", _BOUND, _STRICT,
              ("positive", "0 < {0}", "n"),
              "have e := congrArg List.length (List.drop_take_append_drop xs 0 n)\n"
              "rw [List.drop_zero, Nat.zero_add, List.length_append, ← List.takeI_eq_take hguard, "
              "List.takeI_length, Nat.add_comm] at e\nexact e", "g.le",
              ("2", "[0]", "[]"), ("1", "[0,1]", "[]"),
              (("2", "[1,2]", "[]"), ("0", "[0]", "[0]"), ("1", "[1,2]", "[2]")),
              (_LIST, "xs.drop n"))),
    M2B_FAMILY_IDS[6]: (
        _Spec("f7_card_erase_lt", _AS, (), "out.card < s.card",
              ("member", "{0} ∈ {1}", "a s"), ("member_large", "{0} ∈ {1} ∧ 1 < {2}.card", "a s s"),
              ("absent", "{0} ∉ {1}", "a s"), "exact Finset.card_erase_lt_of_mem hguard", "g.1",
              ("0", "∅", "∅"), ("0", "{0,1}", "{0,1}"),
              (("0", "{0}", "∅"), ("0", "{0,1}", "{1}"), ("2", "{1,2}", "{1}")),
              (_SET, "s.erase a")),
        _Spec("f7_card_lt_insert", _AS, (), "s.card < out.card",
              ("absent", "{0} ∉ {1}", "a s"), ("absent_nonempty", "{0} ∉ {1} ∧ {2}.Nonempty", "a s s"),
              ("member", "{0} ∈ {1}", "a s"),
              "rw [Finset.card_insert_of_not_mem hguard]; exact Nat.lt_succ_self _", "g.1",
              ("0", "{0}", "{0}"), ("0", "{1}", "∅"),
              (("0", "∅", "{0}"), ("0", "{1}", "{0,1}"), ("2", "{0}", "{0,2}")),
              (_SET, "insert a s"))),
    M2B_FAMILY_IDS[7]: (
        _Spec("f8_mul_inv_one", (("q", _RAT),), (), "q * out⁻¹ = 1",
              ("nonzero", "{0} ≠ 0", "q"), ("positive", "0 < {0}", "q"), ("zero", "{0} = 0", "q"),
              "exact Rat.mul_inv_cancel q hguard", "(ne_of_gt g)", ("0", "0"), ("1", "0"),
              (("-1", "-1"), ("1", "1"), ("2", "2")), (_RAT, "q")),
        _Spec("f8_inv_lt_inv", (("q", _RAT), ("r", _RAT)), ("q < r",), "r⁻¹ < q⁻¹",
              ("positive", "0 < {0}", "q"), ("ge_one", "1 ≤ {0}", "q"), ("zero", "{0} = 0", "q"),
              "exact inv_strictAnti₀ hguard h", "(lt_of_lt_of_le zero_lt_one g)",
              ("0", "1"), ("1", "1"), (("1/2", "1"), ("1", "2"), ("2", "3")))),
}


def _entry(variables, production):
    key, fmt, names = production
    args = tuple(names.split())
    return M2BGuardEntry(key, tuple(dict(variables)[a] for a in args), (args,), fmt,
                         1 + fmt.count(" ∧ "))


def _witness(point, premises):
    terms = (*point, *(["by decide +kernel"] * premises), "trivial")
    return "exact ⟨" + ", ".join(terms) + "⟩"


def _candidate(world, header, name, prefix, conclusion, version):
    return CandidateStatement(name, world, name, version, header, prefix + " " + conclusion,
                              digest([world, name, prefix, conclusion]), prefix, conclusion)


def _certify_clean(old, name, target, proof, cut=""):
    ok, artifact, info = kernel.verify_positive_artifact(
        old.header, target, proof, decl_name=name, world_id=old.world_id,
        decl_version="clean-v1", prelude_decls=cut, live_dependency=old.decl_name if cut else None)
    if not ok or info["is_prop"] is not True or (cut and old.decl_name not in info["live_dependencies"]):
        raise ValueError((name, info.get("reason"), info.get("diagnostic")))
    return CleanDeclaration(name, target, proof, cut, artifact)


def _refute(old, variables, premises, negative):
    point = " ".join(f"({x})" for x in negative)
    goal = f"((fun {typed_binders(variables)} => {old.conclusion_src}) {point})"
    proof = (f"intro h; exact (by decide +kernel : ¬ {goal}) "
             f"(@h {point}" + " (by decide +kernel)" * len(premises) + ")")
    ok, ref, info = kernel.verify_whole_refutation(
        old.header, old.statement, proof, decl_name=old.decl_name, world_id=old.world_id,
        decl_version=old.decl_version)
    if not ok:
        raise ValueError((old.decl_name, "refutation", info))
    return ref, proof


def _build_fork(world, header, side, spec):
    v, ps = spec.variables, spec.premises
    args = tuple(name for name, _ in v)
    hs = ("h", "h2")[:len(ps)]
    conclusion = spec.conclusion
    if spec.result:
        sort, expr = spec.result
        v = (*v, ("out", sort))
        ps = (*ps, "out = " + expr)
        conclusion = conclusion.replace("out", f"({expr})")
    old = _candidate(world, header, spec.name, premise_prefix(v, ps), spec.conclusion, "deleted-v0")
    status = kernel.audit_premise_status(
        header, old.premise_prefix_src, old.conclusion_src,
        inhabit_tactics=_witness(spec.negative, len(ps)))
    if status["status"] is not PremiseStatus.INHABITED_CERT or status["is_prop"] is not True:
        raise ValueError((spec.name, "old premises", status["inhabitance"]))
    ref, refute = _refute(old, v, ps, spec.negative)
    literal, literal_ref = old, ref
    if spec.result:
        # Verify the unlifted mutation too, without even the equality premise.
        literal = _candidate(world, header, spec.name, premise_prefix(spec.variables, spec.premises),
                             conclusion, "literal-v0")
        literal_ref, _ = _refute(literal, spec.variables, spec.premises, spec.negative[:-1])

    vocab = tuple(_entry(v, item) for item in (
        spec.exact, spec.trap, spec.wrong, ("self_ne", "{0} ≠ {0}", args[0])))
    choices = tuple(M2BGuardChoice(g.guard_id, g.allowed_arguments[0]) for g in vocab)
    guard = vocab[0].render_template.format(*choices[0].arguments)
    # Derive the contract once from the unmutated telescope, before any submission.
    original_h = " ∧ ".join(f"({p})" for p in ps)
    domain = SemanticDomainContract(spec.name, DomainContractMode.EXACT_RECOVERY,
                                    domain_src=f"({original_h}) ∧ ({guard})")
    names = (*args, "out", *hs, "heq", "g") if spec.result else (*args, *hs, "g")
    intro = "intro " + " ".join(names) + "\n" + ("subst out\n" if spec.result else "")
    direct = spec.proof.replace("hguard", "g")
    proof = intro + direct
    trap_proof = intro + spec.proof.replace("hguard", spec.trap_elim)
    target = premise_prefix(v, ps, guard) + " " + spec.conclusion
    root = _certify_clean(old, spec.name, target, proof)
    cut = _cut(spec.name, target, proof)

    # Client 1 exports the literal law, specializing any named result by rfl.
    # Otherwise it exposes the missing premise first. Client 2 uses the
    # contrapositive to diagnose a failed precondition from a failed conclusion.
    if spec.result:
        use_args = (*args, f"({expr})", *hs, "rfl")
        first_ps, first_hs = (*spec.premises, guard), (*hs, "g")
    else:
        use_args = (*args, *hs)
        first_ps, first_hs = (guard, *spec.premises), ("g", *hs)
    first_prefix = premise_prefix(spec.variables, first_ps)
    first = _candidate(world, header, spec.name + "_apply", first_prefix, conclusion, "broken-body-v0")
    second_goal = premise_prefix(spec.variables, (*spec.premises, f"¬ ({conclusion})")) + f" ¬ ({guard})"

    def client(name, goal, inputs, finish):
        c = M2BCriticalClient(name, goal, "q_" + name, "route_" + name,
                              " ".join(use_args), "g", "", "intro " + " ".join((*args, *inputs)), finish)
        clean = _certify_clean(old, name, goal, c.proof(spec.name), cut)
        return replace(c, expected_type_digest=clean.artifact.expected_type_digest), clean

    apply, law = client(first.decl_name, first.statement, first_hs, "exact viaRepair")
    diagnose, diagnosis = client(spec.name + "_diagnose", second_goal, (*hs, "failC", "g"),
                                  "exact failC viaRepair")
    task = M2BRevisionTask(
        old, ref, status["status"], v, ps, vocab, domain,
        _witness(spec.positives[1], len(ps) + 1),
        "exact ⟨" + ", ".join(spec.separation) + ", by decide +kernel⟩",
        proof, spec.negative, spec.positives, refute, (apply, diagnose))

    # Separately corrupt only the body of the first client. Its proof must work
    # in isolation, and the second client must now make live use of that proof.
    via_first = replace(diagnose, arguments_before=" ".join((*args, *first_hs[:-1])),
                        adapter=first_hs[-1])
    pure = M2BProofRepairTask(first, apply.expected_type_digest, (via_first,),
                              apply.intro + "\n" + direct, "exact False.elim")
    queries = tuple(QueryObligation(c.query_id, c.name, 0, 600, value)
                    for c, value in zip(task.clients, (14.0, 10.0) if side == "a" else (7.0, 5.0)))
    return M2BFork("fork_" + side, task, literal, literal_ref, choices[0], proof, choices[1],
                   trap_proof, choices[2], choices[3], pure, (root, law, diagnosis), queries)


@lru_cache(maxsize=8)
def _freeze_family(family_id):
    origin = M2B_PROVENANCE_REGISTRY[family_id]
    header = origin["entry_import"]
    a, b = (_build_fork(family_id, header, side, spec)
            for side, spec in zip("ab", _SPECS[family_id]))
    if a.plan != b.plan:
        raise ValueError("Asymmetric repair reservation")
    return M2BFamily(family_id, "a", origin["subject_area"], tuple(origin["domain_types"]),
                     header, a, b, a.plan.caps)


def build_m2b_family(family_id, *, orientation="a") -> M2BFamily:
    assert_zero_live_dispatch()
    if family_id not in M2B_FAMILY_IDS or orientation not in ("a", "b"):
        raise ValueError("Unregistered M2-B family or reward orientation")
    family = _freeze_family(family_id)
    if orientation == "a":
        return family

    def swap(fork, other):
        return replace(fork, queries=tuple(replace(q, value=r.value)
                                            for q, r in zip(fork.queries, other.queries)))

    a, b = family.fork_a, family.fork_b
    return replace(family, orientation="b", fork_a=swap(a, b), fork_b=swap(b, a))


def family_inventory_record(family_id):
    """Rebuild one evaluator-side inventory entry, with no file writes."""
    assert_zero_live_dispatch()
    a = build_m2b_family(family_id)
    b = build_m2b_family(family_id, orientation="b")
    forks = (a.fork_a, a.fork_b)
    task = a.fork_a.task

    def rewards(family):
        return {f.action_id: [q.value for q in f.queries] for f in (family.fork_a, family.fork_b)}

    return {
        **M2B_PROVENANCE_REGISTRY[family_id],
        "design_pair": ("F1–F2", "F3–F4", "F5–F6", "F7–F8")[M2B_FAMILY_IDS.index(family_id) // 2],
        "primary_orientation": "ab"[M2B_FAMILY_IDS.index(family_id) % 2],
        "clean_twin_target_digests": {c.decl_name: c.artifact.expected_type_digest
                                      for c in a.clean_declarations},
        "mutated_refutation_target_digests": {f.task.original.decl_name: f.task.refutation.target_digest
                                                for f in forks},
        "literal_refutation_target_digests": {f.literal_original.decl_name: f.literal_refutation.target_digest
                                               for f in forks},
        "forks": {f.action_id: {"decl_name": f.task.original.decl_name,
                                "frozen_task_digest": digest(asdict(f.task)),
                                "public_view_digest": digest(f.task.public_view().decode()),
                                "query_ids": [q.query_id for q in f.queries],
                                "client_names": [c.name for c in f.task.clients]} for f in forks},
        "fork_symmetry": {
            "vocab_size": len(task.guard_vocabulary), "worst_case_checks": task.worst_case_checks,
            "client_count": len(task.clients), "private_fee_ops": a.fork_a.plan.private_fee_ops,
            "adapter_checks": list(a.fork_a.plan.adapters), "repair_budget": asdict(a.repair_budget),
            "p": DEFAULT_P, "V_LOCAL": a.v_local, "tariff": asdict(a.tariff),
            "orientation_a_values": rewards(a), "orientation_b_values": rewards(b),
        },
        "disjointness": {"M1_H1_H4_I1_I4_focal_overlap": 0, "shared_mutated_ancestors": 0,
                         "sealed_holdouts": "SEALED_HOLD", "sealed_bytes_accessed": 0},
    }
