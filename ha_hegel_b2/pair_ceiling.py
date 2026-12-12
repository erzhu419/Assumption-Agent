"""Post-freeze diagnostics. Never consumed by the paired driver."""
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path
import sys
from time import monotonic

from . import paired
from .checkpoint import write_json, digest
from .lean_verifier import validate_proof_body
from .pair_history import history, proposal
from .proof_dependencies import dependency_data
from .temporal_lemma import split_target, tokens
from .validation_transfer import LIMIT, certify, closed

NEGATIVE = {
    2: """intro h
refine h (x := Multiplicative.ofAdd (1 : ULift ℤ)) ?_ 0 0 rfl
rw [orderOf_ofAdd_eq_addOrderOf, addOrderOf_eq_zero_iff']
intro n hn he
have hm := congrArg ULift.down he
change n • (1 : ℤ) = 0 at hm
simp [hn.ne'] at hm""",
    7: """intro h
specialize h (V := EuclideanSpace ℂ PUnit)
have e := h (EuclideanSpace.single PUnit.unit 1) (I • EuclideanSpace.single PUnit.unit 1)
rw [inner_smul_right, inner_self_eq_norm_sq_to_K, smul_smul, I_mul_I, neg_one_smul, add_neg_cancel, norm_zero] at e
have q := congrArg Complex.im e
norm_num [← Complex.ofReal_pow] at q
nlinarith only [q]""",
    8: """intro h
obtain ⟨f, _, hA, _⟩ := h PEmpty (fun x => nomatch x) ∅ ∅
  isClosed_empty isClosed_empty (by simp) isCompact_empty
rw [image_empty] at hA
exact Set.singleton_nonempty (0 : I) |>.ne_empty hA.symm""",
    17: """intro h
obtain ⟨_, _, hfield⟩ := h (n := 1) (q := X) Nat.prime_two irreducible_X (by simp)
exact Polynomial.not_isField (ZMod 2) hfield""",
    18: """intro h
have hd : deriv (id : ℝ → ℝ) = fun _ => (1 : ℝ) := by
  ext x
  exact deriv_id x
have hd' : deriv (deriv (id : ℝ → ℝ)) = fun _ => (0 : ℝ) := by
  rw [hd]
  ext x
  exact deriv_const x _
have ex : ∃ x : ℝ, 0 ≤ x := ⟨0, le_rfl⟩
have q := h (f := id) 0 _ 1 0 differentiable_id.differentiableOn
  (by rw [hd]; exact differentiableOn_const _) rfl
  (by simp [hd, ex, eq_comm]) (by simp [hd', ex, eq_comm])
norm_num at q""",
    20: """intro h
have hz := (h 0).mpr (by simp)
simp at hz""",
}

PREFIX = """rw [Subgroup.characteristic_iff_map_eq]
intro ϕ
let e := (ϕ.subgroupMap H).toEquiv
letI := Fintype.ofEquiv H e
symm
apply hH _ (Fintype.ofEquiv H e)
"""
BRIDGES = {
    "selected": "simpa only [Nat.card_eq_fintype_card] using Nat.card_congr e",
    "alternative": "exact Fintype.card_congr e",
    "automatic": "simpa using Nat.card_congr e",
    "withdrawn": "simpa only using Nat.card_congr e",
}


def lexical():
    rows, spec = paired.load()
    tree, bank = history()
    result = []
    for i, (row, t) in enumerate(zip(rows, spec["targets"], strict=True), 1):
        _, ranks = proposal(tree, bank, row)
        if (ranks[0][0] if ranks else "") != t["name"]:
            raise ValueError("Name drift")
        binders, goal = split_target(row)

        def words(s):
            return {w.lower() for w in tokens(s) if len(w) > 1}

        name = words(t["name"])
        result.append(dict(index=i, id=row["id"], target_sha256=digest(row), name=t["name"],
                           tied=sum(score == t["overlap"] for _, score, _ in ranks),
                           binder=sorted(name & words(binders)), goal=sorted(name & words(goal))))
    return rows, result


def bounds(items, certificates):
    """Optimistic envelope only. Non-refuted targets may still fail in both arms."""
    result = {}
    for label, group in (("all", items), ("matched", [r for r in items if r["name"]])):
        refuted = [r["index"] for r in group if r["index"] in certificates]
        n = len(group) - len(refuted)
        optimistic = {}
        for losses in (0, 1):
            if n >= 2*losses and n:
                optimistic[str(losses)] = min(1, 2*sum(comb(n, j) for j in range(losses+1))/2**n)
        result[label] = dict(total=len(group), refuted=refuted, max_positive=n,
                             best_two_sided_p_given_losses=optimistic)
    return result


def refute(i, row):
    body = NEGATIVE[i]
    validate_proof_body(body)
    start = monotonic()
    axes = certify(row, False, body)
    return dict(axioms=axes, seconds=monotonic()-start, id=row["id"],
                target_sha256=digest(row), negation="¬ "+closed(row))


def positive(row, tactic):
    body = PREFIX+tactic
    validate_proof_body(body)
    text = row["header"].strip()+f"\nset_option maxHeartbeats {LIMIT} in\n"
    text += row["formal_statement"].strip().removesuffix("sorry")+"by\n  "+body.replace("\n", "\n  ")+"\n"
    try:
        return dependency_data(row["name"], text, body)
    except RuntimeError as exc:
        # Retain failed withdrawal controls only for actual tactic type mismatches.
        if "error: type mismatch" not in str(exc) or "Nat.card_congr e" not in str(exc):
            raise
        return dict(error=str(exc).split("'exercise_4_4_7'")[0].strip())


def run():
    rows, items = lexical()
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {i: pool.submit(refute, i, rows[i-1]) for i in NEGATIVE}
        pos = {key: pool.submit(positive, rows[15], tactic) for key, tactic in BRIDGES.items()}
        neg = {i: f.result() for i, f in jobs.items()}
        bridges = {key: f.result() for key, f in pos.items()}
    selected = items[15]["name"]
    if (selected not in bridges["selected"]["verified"]
            or selected in bridges["alternative"]["direct"]
            or "Fintype.card_congr" not in bridges["alternative"]["verified"]):
        raise ValueError("Unverified bridge contrast")
    return dict(panel=paired.PANEL_SHA, items=items, bounds=bounds(items, neg), refutations=neg,
                bridges_16=bridges, model_calls=0, post_hoc=True)


if __name__ == "__main__":
    result = run()
    write_json(Path(sys.argv[1]), result)
    print(result["bounds"])
    print({k: "Nat.card_eq_fintype_card" in v.get("direct", []) for k, v in result["bridges_16"].items()})
