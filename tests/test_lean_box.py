"""Synthetic checks only. Run the two staged Mathlib cases on the pinned host."""
import json
import os
from unittest.mock import patch
from pathlib import Path
import subprocess
import tempfile
import unittest

from ha_hegel_b2.lean_box import command
from ha_hegel_b2.lean_verifier import LEAN_ENV

_PACKAGES = ("batteries", "Qq", "aesop", "proofwidgets", "importGraph",
             "LeanSearchClient", "plausible", "mathlib")
_HEADER = "import Mathlib\n\ntheorem b2_preflight : (1 + 1 : ℕ) = 2 := by\n  "


class LeanBoxTest(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="b2_box_", dir="/tmp")
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.proof = self.folder / "b2_test.lean"
        self.fake = self.folder / "fake"
        for pkg in _PACKAGES:
            lib = self.fake / ".lake/packages" / pkg / ".lake/build/lib"
            lib.mkdir(parents=True)
            (lib / "marker").write_text("original")

    def run_lean(self, source, lean_env):
        self.proof.write_text(source, encoding="utf-8")
        args, cwd, env = command(self.proof, lean_env)
        self.assertEqual(env, {})
        self.assertIn("--unshare-all", args)
        self.assertNotIn("--share-net", args)
        return subprocess.run(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", timeout=35, check=False,
                              start_new_session=True)

    @patch.dict(os.environ, B2_SYNTHETIC_CANARY='hidden')
    def test_isolation(self):
        other = self.folder / "outside"
        other.write_text("outside")
        # Direct runtime probe, independent of the tactic filter. A writable
        # mount would affect only the synthetic marker in this private tempdir.
        result = self.run_lean(f'''def probe : IO Unit := do
  if ← System.FilePath.pathExists "{other}" then throw (IO.userError "visible sibling")
  if ← System.FilePath.pathExists "/proc/self/environ" then throw (IO.userError "procfs")
  if (← IO.getEnv "B2_SYNTHETIC_CANARY").isSome then throw (IO.userError "env leak")
  for pkg in {json.dumps(_PACKAGES)} do
    let path := "/deps/" ++ pkg ++ "/marker"
    unless (← IO.FS.readFile path) == "original" do throw (IO.userError "missing dependency")
    let writable ← try
      IO.FS.writeFile path "changed"
      pure true
    catch _ => pure false
    if writable then throw (IO.userError "writable dependency")
  IO.println "isolated"
#eval probe
''', self.fake)
        self.assertEqual((result.returncode, result.stdout.strip()), (0, "isolated"))
        for pkg in _PACKAGES:
            lib = self.fake / ".lake/packages" / pkg / ".lake/build/lib"
            self.assertEqual((lib / "marker").read_text(), "original")

    def test_refuse_symlink(self):
        target = self.folder / "outside"
        target.write_text("outside")
        self.proof.symlink_to(target)
        with self.assertRaises(ValueError):
            command(self.proof, self.fake)

    def test_norm_num(self):
        result = self.run_lean(_HEADER + "norm_num\n", LEAN_ENV)
        self.assertEqual((result.returncode, result.stdout), (0, ""))

    def test_bad_name(self):
        result = self.run_lean(_HEADER + "exact b2_preflight_missing\n", LEAN_ENV)
        self.assertEqual((result.returncode, result.stdout.strip()),
                         (1, f"{self.proof}:4:8: error: unknown identifier 'b2_preflight_missing'"))


if __name__ == "__main__":
    unittest.main()
