#!/usr/bin/env python3
"""Quick 2-second check of Lean 4.35.0 `trace_state` output format."""
import subprocess, tempfile
from pathlib import Path

LEAN_BIN = "/home/erzhu419/.elan/toolchains/leanprover--lean4---v4.35.0/bin/lean"
code = """module
prelude
public import Init.Data.List.ToArray
import Init.Data.Nat.Lemmas
import Init.Grind
import Init.Omega
public section
namespace Array
variable {α : Type u} {xs : Array α} {as : List α}
theorem _t : xs = List.toArray as ↔ xs.toList = as := by
  trace_state
  sorry
"""
with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as tf:
    tf.write(code)
    tmp = tf.name
r = subprocess.run([LEAN_BIN, tmp], capture_output=True, text=True)
Path(tmp).unlink(missing_ok=True)
print("RC:", r.returncode)
print("STDOUT:\n" + r.stdout)
print("STDERR:\n" + r.stderr)
