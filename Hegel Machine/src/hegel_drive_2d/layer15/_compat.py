"""Load only the frozen cognition dependency on Python 3.9.

The top-level legacy CLI imports slotted dataclasses and sys.orig_argv. Neither
is available in 3.9. Two cognition modules also evaluate PEP 604 type aliases
at runtime. Translate only those type declarations in memory, keeping the
engine code, the source tree and the standard library unchanged.
"""
from __future__ import annotations

import ast
from importlib import import_module, util
import sys
from types import ModuleType
from typing import Union


class _OptionalTypes(ast.NodeTransformer):
    def visit_BinOp(self, node):
        if (isinstance(node.op, ast.BitOr) and isinstance(node.right, ast.Constant)
                and node.right.value is None):
            return ast.Subscript(ast.Name("UnionType", ast.Load()),
                                 ast.Tuple([node.left, node.right], ast.Load()), ast.Load())
        return node


def load_cognition():
    if sys.version_info >= (3, 10):
        return
    if "hegel_machine" not in sys.modules:
        spec = util.find_spec("hegel_machine")
        package = ModuleType(spec.name)
        package.__path__ = spec.submodule_search_locations
        package.__spec__ = spec
        sys.modules[spec.name] = package
    cognition = import_module("hegel_machine.cognition")
    for name in ("m11_contracts", "m13_contracts"):
        full_name = cognition.__name__ + "." + name
        if full_name in sys.modules:
            continue
        spec = util.find_spec(full_name)
        tree = ast.parse(spec.loader.get_source(full_name), filename=spec.origin)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "types":
                node.names = [alias for alias in node.names if alias.name != "UnionType"]
            if isinstance(node, ast.AnnAssign) and name == "m13_contracts":
                node.annotation = _OptionalTypes().visit(node.annotation)
            if isinstance(node, ast.Assign) and any(
                    getattr(target, "id", None) == "ActiveQueryOracleFn" for target in node.targets):
                node.value = _OptionalTypes().visit(node.value)
        module = util.module_from_spec(spec)
        module.UnionType = Union
        sys.modules[full_name] = module
        try:
            exec(compile(ast.fix_missing_locations(tree), spec.origin, "exec"), vars(module))
        except BaseException:
            del sys.modules[full_name]
            raise
        setattr(cognition, name, module)
