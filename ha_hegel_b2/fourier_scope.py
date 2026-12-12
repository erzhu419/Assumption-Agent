"""Bind the derived frequency law to the exact 015 header and signature."""
from pathlib import Path
from difflib import SequenceMatcher
import sys
import json

from .integral_recovery import historical, extract, digest, SOURCE
from .temporal_lemma import lean
from .refutation_replay import check_axioms

LAW = SOURCE.with_name("FourierScope.lean")
NAMES = ["cosine_transform_pos", "cosine_transform", "cosine_limit_regular",
         "singular_not_integrable", "singular_limit", "sign_scope", "cosine_limit_all",
         "interval_scope", "naive_scope", "genuine_scope", "exercise_3_3",
         "negative_frequency", "negative_scale", "zero_accident"]
SPECIALIZE = "simpa only [one_mul, _root_.abs_of_pos ha, _root_.abs_one, mul_one] using cosine_limit_regular a 1 ha.ne'"


def bind(row, law):
    # Same header for both files. No import of the R8 recovery itself.
    extract(row, SOURCE.read_text())
    if not law.startswith(row["header"]) or "exercise_3_3" in law:
        raise ValueError("unexpected theorem or header")
    stmt = row["formal_statement"].removesuffix("sorry")
    # Check that the specialization tactic by itself cannot close the target.
    signature = stmt.replace("theorem exercise_3_3", "example", 1)
    witness = f"""
theorem negative_frequency :
    ¬ Tendsto (fun y : ℝ => ∫ x in -y..y, Real.cos ((-1)*x) / (x^2+(1:ℝ)^2))
      atTop (𝓝 (Real.pi * (Real.exp (-((1:ℝ) * (-1))) / 1))) := by
  rw [naive_scope]
  norm_num

theorem negative_scale :
    ¬ Tendsto (fun y : ℝ => ∫ x in -y..y, Real.cos (1*x) / (x^2+(-1:ℝ)^2))
      atTop (𝓝 (Real.pi * (Real.exp (-((-1:ℝ) * 1)) / (-1)))) := by
  rw [naive_scope]
  norm_num

theorem zero_accident (b : ℝ) :
    (Tendsto (fun y : ℝ => ∫ x in -y..y, Real.cos (b*x) / (x^2+(0:ℝ)^2))
      atTop (𝓝 (Real.pi * (Real.exp (-((0:ℝ) * b)) / 0)))) ∧
    ¬ IntervalIntegrable (fun x : ℝ => Real.cos (b*x) / (x^2+(0:ℝ)^2))
      MeasureTheory.volume (-1) 1 := by
  exact ⟨(naive_scope 0 b).mpr (Or.inl rfl), singular_not_integrable b 1 (by norm_num)⟩
"""
    positive = law + "\n" + stmt + "by\n  " + SPECIALIZE + "\n" + witness
    negative = row["header"] + "\n" + signature + "by\n  " + SPECIALIZE + "\n"
    return positive + "".join(f"#print axioms {name}\n" for name in NAMES), negative


def run(dest):
    row, _ = historical()
    law = LAW.read_text()
    src, withdrawal = bind(row, law)
    out = lean(src)
    checked = check_axioms(out, NAMES)
    try:
        lean(withdrawal)
    except RuntimeError as exc:
        if "unknown identifier 'cosine_limit_regular'" not in str(exc):
            raise
        (dest/"withdrawal.txt").write_text(str(exc))
    else:
        raise ValueError("unexpected reuse without law")
    old = SOURCE.read_text().splitlines()
    new = law.split("theorem cosine_transform (")[0].splitlines()
    same = sum(v.size for v in SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks())
    report = dict(recovered_sha256=digest(SOURCE.read_text()), law_sha256=digest(law),
                  bound_sha256=digest(src), statement_sha256=digest(row["formal_statement"]),
                  lines_common_to_positive_scale_proof=same, axioms=checked,
                  withdrawal="missing law", live_calls=0)
    (dest/"Bound.lean").write_text(src)
    (dest/"kernel.txt").write_text(out)
    (dest/"scope.json").write_text(json.dumps(report, indent=2))
    print(len(checked), same)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
