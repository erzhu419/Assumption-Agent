"""Run the R10 transfer with and without the two exact R9 dependencies."""
from pathlib import Path
import json
import sys
from time import monotonic

from .fourier_scope import LAW
from .integral_recovery import digest
from .refutation_replay import check_axioms
from .temporal_lemma import lean

R9_HASH = "9b48bee30eee0b588aac8413babcca9879606ef157a18e60783d5503b055fee7"
TRANSFER = LAW.with_name("Cancellation.lean")
NAMES = ["cancel_bound", "cancel_scalar_limit", "transfer_cancellation", "singular_default",
         "derive_sinc", "subtraction_criterion", "cancellation_checked", "sinc_checked",
         "subtraction_checked", "shortcut_refuted", "symmetric_limit_checked"]

BINDINGS = """
theorem cancellation_checked (b : ℝ) :
    Integrable (fun x : ℝ => (1 - Real.cos (b*x)) / x^2) ∧
      (∫ x : ℝ, (1 - Real.cos (b*x)) / x^2) = Real.pi * |b| :=
  transfer_cancellation cosine_transform_pos b

theorem sinc_checked :
    Integrable (fun x : ℝ => (Real.sin x / x)^2) ∧
      (∫ x : ℝ, (Real.sin x / x)^2) = Real.pi :=
  derive_sinc cancellation_checked

theorem subtraction_checked (b : ℝ) :
    ((∫ x : ℝ, (1 - Real.cos (b*x)) / x^2) =
      (∫ x : ℝ, 1 / x^2) - (∫ x : ℝ, Real.cos (b*x) / x^2)) ↔ b = 0 :=
  subtraction_criterion (fun t => (cancellation_checked t).2)
    (singular_default singular_not_integrable) b

theorem shortcut_refuted :
    (∫ x : ℝ, (1 - Real.cos (1*x)) / x^2) ≠
      (∫ x : ℝ, 1 / x^2) - (∫ x : ℝ, Real.cos (1*x) / x^2) := by
  rw [ne_eq, subtraction_checked]
  exact one_ne_zero

theorem symmetric_limit_checked (b : ℝ) :
    Tendsto (fun y : ℝ => ∫ x in -y..y, (1 - Real.cos (b*x)) / x^2)
      atTop (𝓝 (Real.pi * |b|)) := by
  obtain ⟨hi, hv⟩ := cancellation_checked b
  rw [← hv]
  exact intervalIntegral_tendsto_integral hi tendsto_neg_atTop_atBot tendsto_id
"""


def assemble(source, helpers):
    if digest(source) != R9_HASH or not helpers.startswith("import Mathlib\n"):
        raise ValueError("unexpected proof inputs")
    prefix = "import Mathlib\nsection\n" + source.removeprefix("import Mathlib\n") + "\nend\n"
    linked = prefix + helpers.removeprefix("import Mathlib\n") + BINDINGS
    return linked + "".join(f"#print axioms {n}\n" for n in NAMES), helpers + BINDINGS


def verify(dest):
    helpers = TRANSFER.read_text()
    linked, removal = assemble(LAW.read_text(), helpers)
    start = monotonic()
    output = lean(linked)
    axioms = check_axioms(output, NAMES)
    first = monotonic()-start
    try:
        lean(removal)
    except RuntimeError as exc:
        errors = str(exc)
        if not all("unknown identifier '" + k + "'" in errors
                   for k in ("cosine_transform_pos", "singular_not_integrable")):
            raise
    else:
        raise ValueError("unexpected success after removing both R9 premises")
    (dest/"Complete.lean").write_text(linked)
    (dest/"kernel.txt").write_text(output)
    (dest/"withdrawal.txt").write_text(errors)
    report = dict(source_sha256=R9_HASH, helper_sha256=digest(helpers), linked_sha256=digest(linked),
                  axioms=axioms, kernel_seconds=first, withdrawal_seconds=monotonic()-start-first,
                  mode="human_directed_generated", live_calls=0)
    (dest/"transfer.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]))))
