"""Compress the R4 counterexample matrix. Certify the result in a clean Lean process."""
from functools import reduce
from hashlib import sha256
import json
from operator import or_
from pathlib import Path
import sys

from .refutation_replay import check_axioms
from .scope_search import validation_row, GRID, PROBES
from .temporal_lemma import lean

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent / "workflow/03_diagnosis/batch_004_scope_search/scope.json"
FROZEN = "bf1c569dd67a2b95f96759ca6663b7ef2580339c24b9eda317a6d4e41423abea"
THEORY = HERE / "lean/RadiusBasis.lean"


def frozen_table(path=TABLE):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != FROZEN:
        raise ValueError("R4 table changed")
    data = json.loads(raw)
    if (list(map(tuple, data["grid_order"])) != GRID or list(map(tuple, data["probes"])) != PROBES
            or data["coefficient_denominator"] != 4):
        raise ValueError("wrong encoding")
    return data


def rare_first(masks, limit):
    """Prefer a candidate with the fewest witnesses, then maximize new coverage.

    Tie order is inherited from the candidate and direction arrays of R4.
    No signal from the analytic proof enters this selection.
    """
    todo = reduce(or_, masks, 0)
    if any(m < 0 for m in masks):
        raise ValueError("invalid mask")
    evidence = {i: [j for j, m in enumerate(masks) if m >> i & 1]
                for i in range(todo.bit_length()) if todo >> i & 1}
    steps = []
    for _ in range(limit):
        if not todo:
            break
        i = min((i for i in evidence if todo >> i & 1), key=lambda i: len(evidence[i]))
        j = max(evidence[i], key=lambda j: (todo & masks[j]).bit_count())
        todo &= ~masks[j]
        steps.append(dict(target_index=i, support=len(evidence[i]), probe_index=j,
                          unrefuted_invalid=todo.bit_count()))
    return steps


def analyze(data):
    masks = [int(v, 16) for v in data["eliminations_hex"]]
    if len(masks) != len(PROBES) or any(m.bit_length() > len(GRID) for m in masks):
        raise ValueError("wrong matrix dimensions")
    def survivors(probes):
        excluded = reduce(or_, (masks[PROBES.index(u)] for u in probes), 0)
        return [pair for i, pair in enumerate(GRID)
                if pair != (0, 0) and not excluded >> i & 1]

    steps = rare_first(masks, 4)
    for row in steps:
        row.update(target=GRID[row["target_index"]], direction=PROBES[row["probe_index"]])
    selected = sorted(row["direction"] for row in steps)
    truth = survivors(PROBES)
    if truth != list(map(tuple, data["exhaustive"])):
        raise ValueError("R4 baseline mismatch")
    greedy = [tuple(s["probe"]) for s in data["steps"]]
    controls = []
    for tag, group in [("greedy", greedy),
                       *((f"drop_{i+1}", [v for v in selected if v != u])
                         for i, u in enumerate(selected))]:
        kept = survivors(group)
        controls.append(dict(name=tag, directions=group, survivors=kept,
                             extra=[pair for pair in kept if pair not in truth]))
    return dict(selected=selected, steps=steps, survivors=survivors(selected),
                exhaustive=truth, vacuous=data["vacuous"], controls=controls,
                forward_only=data["forward_only"], first_count=data["first_count"],
                table_sha256=FROZEN)


def conjunction(directions, p, q):
    return " ∧ ".join(f"probe {p} {q} ({t}) ({d})" for t, d in directions)


def corrected(row):
    old, new = "(h₃ : 3 * r = 2 * ‖x - b‖)", "(h₃ : 3 * r = 2 * ‖b - a‖)"
    stmt = row["formal_statement"].strip()
    if stmt.count(old) != 1 or not stmt.endswith(":= sorry"):
        raise ValueError("unexpected radius premise")
    return stmt.removesuffix("sorry").replace(old, new).replace(
        "theorem exercise_1_19", "theorem corrected_016", 1)


def bind(result, row):
    # Definitional equality binds the actual selected list to the hand-written proof.
    names = ["specialize_law", "necessary", "radius_identity", "radius_correct",
             "classification", "nonzero_classification", "source_fails", "exact_basis",
             "selected_exact", "corrected_016", "failA", "failB", "failC", "failD", "minimum_size"]
    body = THEORY.read_text() + f"""
theorem selected_exact (p q : ℝ) :
    ({conjunction(result["selected"], "p", "q")}) ↔ radiusLaw p q := exact_basis p q

section
{row["header"].removeprefix("import Mathlib").strip()}
{corrected(row)}by
  exact radius_correct a b c x r h₁ h₂ h₃
end
"""
    for item in result["controls"]:
        if not item["extra"]:
            raise ValueError("control lacks counterexample")
        p, q = (f"(({z}:ℝ)/4)" for z in item["extra"][0])
        name = "counter_" + item["name"]
        names.append(name)
        body += f"""
theorem {name} :
    ({conjunction(item['directions'], p, q)}) ∧ ¬ radiusLaw {p} {q} := by
  norm_num [probe, classification, abs_div]
"""
    body += "".join(f"#print axioms {name}\n" for name in names)
    return body, names


def run(dest):
    data = frozen_table()
    row = validation_row()
    if sha256(row["formal_statement"].encode()).hexdigest() != data["declaration_sha256"]:
        raise ValueError("changed validation declaration")
    report = analyze(data)
    body, names = bind(report, row)
    output = lean(body)
    report.update(axioms=check_axioms(output, names),
                  proof_sha256=sha256(body.encode()).hexdigest(),
                  declaration_sha256=data["declaration_sha256"])
    (dest / "Certified.lean").write_text(body)
    (dest / "kernel.txt").write_text(output)
    (dest / "basis.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
