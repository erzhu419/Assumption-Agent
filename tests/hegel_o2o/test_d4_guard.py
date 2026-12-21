"""Structural and fresh-interpreter guards for the sealed benchmark packages."""

import ast
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "hegel_o2o"
FORBIDDEN = ("dm_alchemy", "alchemy", "xminigrid", "xland_minigrid")


def _references(source):
    """Scan imports, attribute references, aliases and literal dynamic module paths."""
    tree = ast.parse(source)
    # Constant folding also catches split strings passed to import helpers.
    compiled = compile(tree, "<custody check>", "exec")

    def literals(code):
        for item in code.co_consts:
            if isinstance(item, type(code)):
                yield from literals(item)
            elif isinstance(item, str):
                yield item

    names = set(literals(compiled))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
        elif isinstance(node, ast.alias):
            names.add(node.name)
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.add(node.value)
    return {name for name in names if set(name.split(".")) & set(FORBIDDEN)}


def test_no_sealed_package_references_anywhere_in_production():
    for path in SOURCE.rglob("*.py"):
        assert not _references(path.read_text(encoding="utf-8")), path


@pytest.mark.parametrize("source", [
    "from dm_alchemy.foo import bar", "import xminigrid as world",
    "load = importlib.import_module\nload('xland_' + 'minigrid')",
    "__import__('alchemy.foo')", "client.dm_alchemy.make()",
])
def test_guard_detects_direct_and_dynamic_references(source):
    assert _references(source)


def test_fresh_imports_and_verification_never_request_a_sealed_module():
    modules = [".".join(p.relative_to(ROOT).with_suffix("").parts)
               for p in SOURCE.rglob("*.py") if p.name != "__init__.py"]
    script = f"""
import importlib
import sys

class Guard:
    attempted = []

    def find_spec(self, fullname, path=None, target=None):
        if set(fullname.split(".")) & set({FORBIDDEN!r}):
            self.attempted.append(fullname)
            raise ImportError("Sealed domain access")
        return None

guard = Guard()
sys.meta_path.insert(0, guard)
for name in {modules!r}:
    importlib.import_module(name)
from hegel_o2o.domains import D1Contracts, D2FormalSpecs, D3Dynamics
for adapter in (D1Contracts, D2FormalSpecs, D3Dynamics):
    assert adapter().verify().parity
assert not guard.attempted, guard.attempted
"""
    subprocess.run([sys.executable, "-B", "-W", "error", "-c", script], cwd=ROOT, check=True)
