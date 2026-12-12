"""Two-polarity comparison on a sealed synthetic development panel."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory

from .spectrum import THEORY, build, check, compile_text, digest

INPUT = "6e7686766997f78d863931ef042da3a7bb5be3818645fd35ebaf139af50d2124"
REFERENCE = "9fa18eaece45509d25e09639567a4a532b4031417e8662a379e06c26b4922874"
THEORY_HASH = "7a7bfd02c3d4d7a0f115217d3608f959254c539a1aa6955644b937a871a16b4a"
HEADER = """import RelaySpectrum
open MeasureTheory Spectrum
set_option linter.unusedTactic false
set_option linter.unreachableTactic false
def tag {P : Prop} : Option (Decidable P) → Nat
  | some (.isTrue _) => 1
  | some (.isFalse _) => 2
  | none => 0
"""


def read_items(path, expected):
    text = path.read_text()
    if digest(text) != expected:
        raise ValueError("panel has changed")
    items = json.loads(text)
    if not isinstance(items, list) or len(items) != 48:
        raise ValueError("panel size")
    return items


def predict(row):
    a, pairs, claim = row["a"], row["terms"], row["claim"]
    if not (type(a) is int and abs(a) <= 3 and 2 <= len(pairs) <= 7 and
            all(len(p) == 2 and all(type(t) is int and abs(t) <= 7 for t in p)
                for p in pairs)):
        raise ValueError("outside declared input domain")
    if claim == "value":
        if a != 0 or type(row["q"]) is not int:
            raise ValueError("value queries require zero scale and integer target")
    elif claim != "integrable":
        raise ValueError("unknown claim")
    if a:
        return True
    if sum(c for c, b in pairs) != 0:
        return False
    return claim == "integrable" or -sum(c*abs(b) for c, b in pairs) == row["q"]


def schedule(rows):
    signs = [predict(row) for row in rows]
    shuffled = signs.copy()
    rng = random.Random(20261212)
    for kind in ("integrable", "value"):
        idx = [i for i, row in enumerate(rows) if row["claim"] == kind]
        src = idx.copy()
        rng.shuffle(src)
        for i, j in zip(idx, src):
            shuffled[i] = signs[j]
    return dict(guard=signs, direct=[True]*len(rows), permuted=shuffled,
                no_cancellation=[r["a"] != 0 for r in rows], shallow=[True]*len(rows))


def formula(r):
    predict(r)  # validate the numeric grammar before interpolation
    terms = "[" + ",".join(f"({c},{b})" for c, b in r["terms"]) + "]"
    f = f"signal {terms} ({r['a']})"
    prop = f"Integrable ({f})"
    if r["claim"] == "value":
        prop += f" ∧ (∫ x : ℝ, {f} x) = Real.pi*({r['q']})"
    return prop


def proof(r, shallow=False):
    lemma = "criterion" if r["claim"] == "integrable" else "zero_value_iff"
    return ("" if shallow else "rw ["+lemma+"]; ") + "norm_num [mass, moment]"


def declaration(r, i, first, shallow):
    s = f"def attempt{i} : Option (Decidable ({formula(r)})) := by\n  first\n"
    for polarity in (first, not first):
        kind = "isTrue" if polarity else "isFalse"
        s += f"  | refine some (.{kind} ?_); {proof(r, shallow)}; done\n"
    return s + f"  | exact none\n#print axioms attempt{i}\n#reduce ({i}, tag attempt{i})\n"


def cases(rows, order, shallow):
    return HEADER + "".join(declaration(r, i, order[i], shallow) for i, r in enumerate(rows))


def freeze(dest):
    rows = read_items(dest/"blind_questions.json", INPUT)
    if digest(THEORY.read_text()) != THEORY_HASH:
        raise ValueError("theory changed")
    plans = schedule(rows)
    sources = {k: cases(rows, v, k == "shallow") for k, v in plans.items()}
    manifest = dict(input=INPUT, reference=REFERENCE, theory=THEORY_HASH, first=plans,
                    code=digest(Path(__file__).read_text()),
                    programs={k: digest(s) for k, s in sources.items()})
    path = dest/"frozen.json"
    serial = json.dumps(manifest, indent=2)
    if path.exists():
        if path.read_text() != serial:
            raise ValueError("predictions or source changed")
    else:
        with path.open("x") as file:
            file.write(serial)
    return rows, plans, sources


def parse(out, n):
    check(out, [f"attempt{i}" for i in range(n)])
    found = re.findall(r"^\((\d+), ([012])\)$", out, re.M)
    if len(found) != n or {int(k) for k, v in found} != set(range(n)):
        raise ValueError("incomplete trial trace")
    tags = {int(k): [None, True, False][int(v)] for k, v in found}
    return [tags[i] for i in range(n)]


def run(tmp, dest):
    rows, plans, sources = freeze(dest)

    def evaluate(key):
        try:
            out, elapsed = compile_text(tmp, sources[key], timeout=150)
            (dest/(key+".txt")).write_text(out)
            answers = parse(out, len(rows))
            return dict(answers=answers, seconds=elapsed)
        except Exception as exc:
            return dict(answers=[None]*len(rows), error=str(exc))

    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = dict(zip(sources, pool.map(evaluate, sources)))
    (dest/"attempts.json").write_text(json.dumps(attempts, indent=2))
    certs = []
    for i, row in enumerate(rows):
        for polarity in (True, False):
            if any(v["answers"][i] is polarity for v in attempts.values()):
                name = f"verified{i}{int(polarity)}"
                prop = ("" if polarity else "¬ ") + "(" + formula(row) + ")"
                certs.append((name, f"theorem {name} : {prop} := by\n  {proof(row)}\n"
                                    f"#print axioms {name}\n"))
    signed = HEADER + "".join(text for _, text in certs)
    (dest/"Signed.lean").write_text(signed)
    out, dt = compile_text(tmp, signed, timeout=150)
    axioms = check(out, [name for name, text in certs])
    (dest/"signed.json").write_text(json.dumps(dict(axioms=axioms, seconds=dt), indent=2))
    print({k: (x.get("seconds"), x["answers"].count(None)) for k, x in attempts.items()})


if __name__ == "__main__":
    path = Path(sys.argv[1])
    freeze(path)
    if "--run" in sys.argv:
        with TemporaryDirectory() as d:
            build(Path(d))
            run(Path(d), path)
