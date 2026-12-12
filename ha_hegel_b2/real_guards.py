"""Separate post-screen certificates on the frozen R13 validation rows."""
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from .spectrum import check, compile_text, digest
from .validation_transfer import closed, freeze

BASE = Path(__file__).parent
R13 = BASE.parent/"workflow/03_diagnosis/batch_013_validation_transfer"
SELECTION = "571352dba92e6fd1efb75ae1362a90b559e18368abf24477b3c2ce51914cc490"
DECL = re.compile(
    r"def (\w+) \{R : Type\*\} \[Ring R\] \((\w+) : ∀ (\w+) : R, "
    r"\3\s*\^\s*(\d+) = \3\) : CommRing R\s*:= sorry"
)


def rule(row):
    match = DECL.fullmatch(" ".join(row["formal_statement"].split()))
    if not match or match[1] != row["name"] or int(match[4]) < 2:
        return None
    return dict(name=match[1], assumption=match[2], exponent=int(match[4]))


def transfer(source, target):
    """A source expecting x^s=x can consume x^t=x if (t-1) divides (s-1)."""
    k, rest = divmod(source["exponent"]-1, target["exponent"]-1)
    if rest:
        return None
    h = target["assumption"]
    return f"{source['name']} (power_transport (d := {target['exponent']-1}) {h} {k})"


def selected():
    if digest((R13/"selection.json").read_text()) != SELECTION:
        raise ValueError("wrong R13 commitment")
    return freeze(R13)[1]


def compact(text):
    return "".join(text.split())


def block(row, proof):
    return row["formal_statement"].strip().removesuffix("sorry")+proof


def join(rows):
    modules = {}
    for fname in ("Tripotent", "PowerGuards", "Premises", "Mangoldt"):
        text = (BASE/f"lean/{fname}.lean").read_text()
        if not text.startswith("import Mathlib\n") or re.search(r"\b(sorry|admit|axiom|native_decide)\b", text):
            raise ValueError("invalid Lean source")
        modules[fname] = text.split("\n", 1)[1]
    # Tie every handwritten declaration back to the unchanged cache.
    cube, prime, sphere, square = [rows[i] for i in (0, 7, 8, 22)]
    for row, mod in ((cube, "Tripotent"), (prime, "Premises")):
        if compact(block(row, "")) not in compact(modules[mod]):
            raise ValueError("changed original signature")
    corrected = block(prime, "").replace(prime["name"], "corrected_2_21", 1)
    corrected = corrected.replace("p.Prime →", "p.Prime → 0 < n →", 1)
    if compact(corrected) not in compact(modules["Mangoldt"]):
        raise ValueError("unexpected mathematical change")
    pairs = [(i, rule(r)) for i, r in enumerate(rows) if rule(r)]
    if [i for i, _ in pairs] != [0, 22]:
        raise ValueError("unexpected construction coverage")
    src, dst = [r for _, r in pairs]
    term = transfer(src, dst)
    if not term or transfer(dst, src):
        raise ValueError("unexpected guard orientation")
    extra = f"""
section
{square['header'].strip().removeprefix('import Mathlib')}
{block(square, term)}
theorem square_preserves {{R : Type*}} [Ring R] (h : ∀ a : R, a^2 = a) :
    ({dst['name']} h).toRing = ‹Ring R› := rfl
end
section
{sphere['header'].strip().removeprefix('import Mathlib')}
theorem exact_negation : ¬ {closed(sphere)} :=
  no_antipodal_equality
end
#print axioms {dst['name']}
#print axioms square_preserves
#print axioms exact_negation
"""
    full = "import Mathlib\n" + "".join("section\n"+txt+"\nend\n" for txt in modules.values()) + extra
    return full, term


def run(dest):
    rows = selected()
    full, term = join(rows)
    names = re.findall(r"^#print axioms (\w+)$", full, re.M)
    if len(set(names)) != 15:
        raise ValueError("incomplete declaration set")
    (dest/"Complete.lean").write_text(full)
    with TemporaryDirectory() as tmp:
        out, dt = compile_text(Path(tmp), full, timeout=75)
    (dest/"kernel.txt").write_text(out)
    result = dict(seconds=dt, source=digest(full), term=term, selection=SELECTION,
                  axioms=check(out, names), live_calls=0, post_screen=True)
    (dest/"guards.json").write_text(json.dumps(result, indent=2))
    print(dt, term, len(names))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
