#!/usr/bin/env python3
"""Quick 2-second test of Lean 4.35.0 `#print` for generic inductive constructor extraction."""
import subprocess, tempfile
from pathlib import Path

LEAN_BIN = "/home/erzhu419/.elan/toolchains/leanprover--lean4---v4.35.0/bin/lean"
code = """module
prelude
import Init.Data.List.Attach
import Init.Data.List.Pairwise
import Init.Data.List.Sublist
public section
#print List.Perm
#print List.Pairwise
#print List.Sublist
"""
with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as tf:
    tf.write(code)
    tmp = tf.name
r = subprocess.run([LEAN_BIN, tmp], capture_output=True, text=True)
Path(tmp).unlink(missing_ok=True)
print("RC:", r.returncode)
print(r.stdout)
