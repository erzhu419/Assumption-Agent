"""Generate Mathlib certificates from the ordered 64-row synthetic panel."""
from hashlib import sha256
import json
from pathlib import Path
import sys

KEYS = ('target', 'calibration', 'heldout', 'valid')
HEADER = '''import Mathlib

abbrev transferPred (a b c m k : ℕ) (x : Fin 24) : Prop :=
  ((a * x.val * x.val + b * x.val + c) % m) < k

theorem transferShift (a b c m k : ℕ) (x : Fin 24) :
    transferPred a b c m k x ↔ transferPred a b (c + m) m k x := by
  unfold transferPred
  rw [← Nat.add_assoc, Nat.add_mod_right]
'''


def table(spec):
    if (type(spec) is not list or len(spec) != 5
            or any(type(v) is not int or v < 0 for v in spec)):
        raise ValueError('expected five natural numbers')
    a, b, c, m, k = spec
    if m == 0:
        raise ValueError('zero modulus')
    return tuple((a*x*x + b*x + c) % m < k for x in range(24))


def row_certificate(i, row):
    if type(row) is not dict or 'family' not in row:
        raise ValueError(f'row {i} lacks family')
    specs = [row[key] for key in KEYS]
    target, calibration, heldout, valid = map(table, specs)
    a, b, c, m, k = row['target']
    if row['valid'] != [a, b, c+m, m, k] or valid != target:
        raise ValueError(f'row {i} lacks shifted positive control')
    if len({target, calibration, heldout}) != 3:
        raise ValueError(f'row {i} requires three distinct truth tables')
    u, v = [next(x for x in range(24) if target[x] != other[x])
            for other in (calibration, heldout)]
    t, ca, he, va = ['transferPred ' + ' '.join(map(str, spec)) for spec in specs]
    name = f'transfer_{i:03d}'
    return f"""
theorem {name} :
    (∃ x : Fin 24, ¬ ({t} x ↔ {ca} x)) ∧
    (∃ x : Fin 24, ¬ ({t} x ↔ {he} x)) ∧
    (∀ x : Fin 24, {t} x ↔ {va} x) := by
  exact ⟨⟨{u}, by decide⟩, ⟨{v}, by decide⟩, transferShift {a} {b} {c} {m} {k}⟩
#print axioms {name}
"""


def source(rows):
    if type(rows) is not list or len(rows) != 64:
        raise ValueError('expected exactly 64 ordered cases')
    return HEADER + ''.join(row_certificate(i, row) for i, row in enumerate(rows))


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: python3 kernel_transfer.py samples.json')
    raw = Path(sys.argv[1]).read_bytes()
    body = source(json.loads(raw))
    sys.stdout.write(body.replace('import Mathlib\n',
                                  f'import Mathlib\n-- input SHA-256 {sha256(raw).hexdigest()}\n', 1))
