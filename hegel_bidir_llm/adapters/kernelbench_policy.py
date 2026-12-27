"""Static and execution-time host operation policy for KernelBench candidates.

Keep this module importable by the standalone worker before PyTorch is loaded.
"""

from __future__ import annotations

import ast
from collections import Counter
from contextlib import ExitStack
import re


_PRECISION = re.compile(
    r"\b(?:half|float16|bfloat16|fp16|bf16|allow_tf32|tf32(?:x3)?|set_float32_matmul_precision|autocast)\b",
    re.I,
)
_DOT_NAMES = {"triton", "triton.language", "triton.language.dot"}
_AUTOCAST = {"torch.autocast", "torch.cuda.amp.autocast", "torch.amp.autocast"}


def _literal_false(node):
    return isinstance(node, ast.Constant) and type(node.value) is bool and node.value is False


def _strict_fp32_call(node, names):
    if names == {"torch.set_float32_matmul_precision"}:
        return (len(node.args) == 1 and not node.keywords
                and isinstance(node.args[0], ast.Constant) and node.args[0].value == "highest")
    if names and names <= _AUTOCAST:
        enabled = [kw.value for kw in node.keywords if kw.arg == "enabled"]
        return len(enabled) == 1 and _literal_false(enabled[0])
    return False


def _possible_symbols(expr, aliases):
    if isinstance(expr, ast.Name):
        return aliases.get(expr.id, {expr.id})
    if isinstance(expr, ast.IfExp):
        return _possible_symbols(expr.body, aliases) | _possible_symbols(expr.orelse, aliases)
    if isinstance(expr, ast.NamedExpr):
        return _possible_symbols(expr.value, aliases)
    names = set()
    if isinstance(expr, ast.Attribute):
        for base in _possible_symbols(expr.value, aliases):
            name = f"{base}.{expr.attr}"
            names.update(aliases.get(name, {name}))
    return names


def _symbol(expr, aliases):
    names = _possible_symbols(expr, aliases)
    return next(iter(names)) if len(names) == 1 else ""


def _registered_tensor_name(call, names):
    if names & {"self.register_buffer", "self.register_parameter"}:
        name = call.args[0] if call.args else next(
            (kw.value for kw in call.keywords if kw.arg == "name"), None
        )
        if isinstance(name, ast.Constant) and isinstance(name.value, str):
            return name.value
    return None


def _bind(node, aliases):
    if isinstance(node, ast.Import):
        for item in node.names:
            if item.asname:
                aliases[item.asname] = {item.name}
    elif isinstance(node, ast.ImportFrom):
        for item in node.names:
            aliases[item.asname or item.name] = {f"{node.module}.{item.name}"}
    elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        call = node.value
        if name := _registered_tensor_name(call, _possible_symbols(call.func, aliases)):
            aliases[f"self.{name}"] = {"instance:torch.Tensor"}
    elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
        value = _possible_symbols(node.value, aliases)
        if isinstance(node.value, ast.Call):
            constructor = _symbol(node.value.func, aliases)
            if constructor.startswith("torch.nn.") and constructor.rsplit(".", 1)[-1][:1].isupper():
                # An instance is callable, but its result is a tensor. Keep
                # self.linear distinct from both nn.Linear and self.linear(x).
                value = {f"instance:{constructor}"}
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            if isinstance(target, (ast.Tuple, ast.List)) and isinstance(node.value, (ast.Tuple, ast.List)):
                # Resolve all right-hand sides before rebinding any names.
                aliases.update({t.id: _possible_symbols(v, aliases) or {t.id}
                                for t, v in zip(target.elts, node.value.elts) if isinstance(t, ast.Name)})
                continue
            name = _symbol(target, {})
            if not name or ("." in name and not name.startswith("self.")):
                continue
            if value:
                aliases[name] = value
            else:
                aliases.pop(name, None)


def _aliases(nodes):
    aliases = {"nn": {"torch.nn"}, "F": {"torch.nn.functional"}, "tl": {"triton.language"}}
    for node in nodes:
        _bind(node, aliases)
    return aliases


def _resolve_symbols(tree):
    """Resolve all possible bindings at each use, keeping function locals separate."""
    symbols = {}
    loops = []

    def branch(nodes, aliases):
        local = aliases.copy()
        for child in nodes:
            walk(child, local)
        return local

    def merge(aliases, *paths):
        # Replace the whole map so rebinding on every path kills the old alias.
        joined = {name: set().union(*(p.get(name, {name}) for p in paths))
                  for name in set().union(*paths)}
        aliases.clear()
        aliases.update(joined)

    def walk(node, aliases):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.Lambda)):
            aliases = aliases.copy()
            if isinstance(node, ast.ClassDef):
                # __init__ may appear after forward. Export only instance attributes.
                for method in node.body:
                    if isinstance(method, ast.FunctionDef) and method.name == "__init__":
                        local = branch(method.body, aliases)
                        aliases.update((k, v) for k, v in local.items() if k.startswith("self."))
        if isinstance(node, (ast.Name, ast.Attribute, ast.IfExp, ast.NamedExpr)):
            symbols[node] = _possible_symbols(node, aliases)
        if isinstance(node, (ast.If, ast.IfExp)):
            walk(node.test, aliases)
            body, other = node.body, node.orelse
            if isinstance(node, ast.IfExp):
                body, other = [body], [other]
            merge(aliases, branch(body, aliases), branch(other, aliases))
            return
        if isinstance(node, ast.Match):
            walk(node.subject, aliases)
            merge(aliases, aliases, *(branch([case], aliases) for case in node.cases))
            return
        if isinstance(node, ast.With):
            for item in node.items:
                walk(item, aliases)
            merge(aliases, aliases, branch(node.body, aliases))
            return
        if isinstance(node, (ast.Break, ast.Continue)) and loops:
            # Later statements in the body cannot overwrite this path's bindings.
            loops[-1][type(node)].append(aliases.copy())
            return
        if isinstance(node, (ast.For, ast.While)):
            if isinstance(node, ast.For):
                walk(node.iter, aliases)
                walk(node.target, aliases)
            # Only carry dot and its two namespace prefixes back to the loop
            # head. This bounds iteration even for assignments like x = x.foo.
            while True:
                entry = aliases.copy()
                if isinstance(node, ast.While):
                    walk(node.test, entry)
                loops.append({ast.Break: [], ast.Continue: []})
                body = branch(node.body, entry)
                exits = loops.pop()
                if exits[ast.Continue]:
                    merge(body, body, *exits[ast.Continue])
                changed = False
                for name, names in body.items():
                    old = aliases.get(name, {name})
                    carried = names & _DOT_NAMES
                    if not carried <= old:
                        aliases[name] = old | carried
                        changed = True
                if not changed:
                    break
            merge(aliases, entry, body, *exits[ast.Break])
            if node.orelse:
                merge(aliases, aliases, branch(node.orelse, aliases))
            return
        for child in ast.iter_child_nodes(node):
            walk(child, aliases)
        _bind(node, aliases)

    # Functions can read global aliases bound after their definitions.
    globals_ = _aliases(())
    definitions = []
    for statement in tree.body:
        if isinstance(statement, (ast.ClassDef, ast.FunctionDef)):
            definitions.append(statement)
        else:
            walk(statement, globals_)
    for definition in definitions:
        walk(definition, globals_)
    return symbols


# Host tensor operations are opt-in. Metadata and Python shape calculations
# never require an ATen compute kernel.
_FACTORIES = {"empty", "empty_like", "empty_strided", "zeros", "zeros_like",
              "ones", "ones_like", "full", "full_like"}
_LAYOUT = {"cat", "stack", "clone", "contiguous", "reshape", "reshape_as", "flatten", "unflatten",
           "view", "view_as", "permute", "transpose", "t", "squeeze", "unsqueeze",
           "expand", "expand_as", "as_strided", "detach", "narrow", "movedim"}
_METHODS = _LAYOUT | {"new_empty", "new_empty_strided", "new_zeros", "new_ones", "new_full"}
_METADATA = {"size", "stride", "numel", "dim", "is_contiguous", "element_size", "storage_offset"}
_METADATA_ATTRS = {"shape", "ndim", "stride", "padding", "dilation", "kernel_size",
                   "in_channels", "out_channels", "in_features", "out_features",
                   "groups", "num_groups", "eps", "element_size"}
_SELF_METADATA = _METADATA_ATTRS | {"dim", "num_features", "num_channels", "hidden_size",
                                    "input_size", "output_size", "num_layers", "growth_rate", "expansion"}
_ITERABLE_CALLS = {"enumerate", "zip", "tuple", "list"}
_SCALAR_ONLY = {"abs", "min", "max", "round", "int", "float", "bool"}
_SCALAR_CALLS = {"triton.cdiv", "triton.next_power_of_2", "torch.numel", "len", "range",
                 "math.ceil", "math.floor", "math.prod", "math.log2", "isinstance",
                 "RuntimeError", "ValueError", "TypeError", "IndexError", "AssertionError",
                 "torch.get_float32_matmul_precision", "torch.is_autocast_enabled",
                 "torch.cuda.amp.is_autocast_enabled"} | _ITERABLE_CALLS | _SCALAR_ONLY
_SCALAR_BUILTINS = {name for name in _SCALAR_CALLS if "." not in name}
_SCALAR_MODULES = {name.split(".")[0] for name in _SCALAR_CALLS if "." in name}
_HOST = (_SCALAR_CALLS | {"torch.device", "torch.cuda.device"}
         | {f"torch.{name}" for name in _FACTORIES | _LAYOUT})
_GEMM = {"mm", "bmm", "matmul"}
_CORE_LEVELS = ("L2_", "L3_")
_SUPPORTED_LEVELS = ("L1_", *_CORE_LEVELS)
_L2_CORE_OPS = {f"aten::{name}" for name in _GEMM | {"linear", "addmm", "convolution"}}
_L2 = {f"torch.{name}" for name in _GEMM} | {
    "torch.nn.functional.linear", "torch.nn.functional.conv2d", "torch.nn.functional.conv3d",
    "torch.nn.Linear", "torch.nn.Conv2d", "torch.nn.Conv3d",
}


class PolicyViolation(ValueError):
    """A candidate attempted a host operation outside the permitted set."""

    def __init__(self, message, failure_class="pytorch_fallback_cheat"):
        super().__init__(message)
        self.failure_class = failure_class


def _scope_bindings(nodes):
    """Collect bindings before checking uses. Keep only unambiguous helper definitions."""
    bindings = {}
    pending = list(nodes)
    while pending:
        node = pending.pop()
        name = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            # Defaults and decorators run in the enclosing scope.
            if not isinstance(node, ast.Lambda):
                name = node.name
                pending.extend(node.decorator_list)
            pending.extend(node.args.defaults + node.args.kw_defaults)
        elif isinstance(node, ast.ClassDef):
            name = node.name
            pending.extend(node.bases + node.keywords + node.decorator_list)
        elif isinstance(node, ast.comprehension):
            # The target belongs to the comprehension's scope.
            pending.extend([node.iter, *node.ifs])
        elif isinstance(node, ast.Import):
            for item in node.names:
                root = item.name.split(".")[0]
                # Ordinary imports preserve the canonical library namespace.
                if root not in _SCALAR_MODULES or (item.asname and item.asname != root):
                    bindings[item.asname or root] = None
        elif node is not None:
            pending.extend(ast.iter_child_nodes(node))
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                # Includes lambda assignments, unpacking, annotations and walrus targets.
                name = node.id
            elif isinstance(node, ast.arg):
                name = node.arg
            elif isinstance(node, ast.alias):
                name = node.asname or node.name.split(".")[0]
                if name == "*":
                    bindings.update(dict.fromkeys(_SCALAR_BUILTINS))
            elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
                name = node.name
            elif isinstance(node, ast.MatchMapping):
                name = node.rest
        if name:
            bindings[name] = node if isinstance(node, ast.FunctionDef) and name not in bindings else None
    return bindings


class _HostCalls(ast.NodeVisitor):
    """Follow forward's helpers, keeping JIT arithmetic off the host path."""

    def __init__(self, tree, model, symbols, kernels, level2, safe_nodes):
        self.symbols = symbols
        self.level2 = level2
        self.safe_nodes = safe_nodes
        self.functions = {}
        self.kernels = set()
        self.scalars = set()
        self.scalar_attrs = set()
        self.nonscalar_attrs = set()
        self.bindings = _scope_bindings(tree.body)
        self.scalar_calls = set()
        self.returns = []
        self.active = set()
        for scope, prefixes in ((tree, ("",)), (model, ("self.", "ModelNew."))):
            for fn in scope.body:
                if isinstance(fn, ast.FunctionDef):
                    for prefix in prefixes:
                        name = prefix + fn.name
                        if fn in kernels:
                            self.kernels.add(name)
                        else:
                            self.functions[name] = fn
        # Module-level statements execute when the candidate is imported.
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                self.visit(node)
        self.bindings.update(_scope_bindings(model.body))
        if init := self.functions.get("self.__init__"):
            self._init_scalars(model, init)
        if forward := self.functions.get("self.forward"):
            self._check_body(forward, set())

    def _init_scalars(self, model, init):
        # Constructors may contain arbitrary tensor setup. Trust only direct,
        # single-write scalar initializers, independent of constructor arguments.
        def self_writes(scope):
            for n in ast.walk(scope):
                if (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                        and n.value.id == "self" and isinstance(n.ctx, (ast.Store, ast.Del))):
                    yield n.attr
                elif isinstance(n, ast.Call):
                    if name := _registered_tensor_name(n, self.symbols.get(n.func, set())):
                        yield name

        writes = Counter(self_writes(model))
        # Include conditional and unpacked writes until proven scalar below.
        self.nonscalar_attrs.update(self_writes(init))
        outer = self.scalars
        locals_ = _scope_bindings([init.args, *init.body])
        self.scalars = outer.difference(locals_)
        for stmt in init.body:
            if not isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                self.scalars.difference_update(_scope_bindings([stmt]))
                continue
            value = stmt.value
            self.scalars.difference_update(_scope_bindings([value]))
            # Infer nested scalar calls without applying forward's operation
            # restrictions to tensor setup in the constructor.
            calls = [n for n in ast.walk(value) if isinstance(n, ast.Call)] if value else []
            for call in reversed(calls):
                name = _symbol(call.func, {})
                root = name.partition(".")[0]
                if root not in self.bindings and root not in locals_ and (
                    name in {"len", "torch.numel"}
                    or (name in _SCALAR_ONLY | _ITERABLE_CALLS and self._scalar_arguments(call))
                ):
                    self.scalar_calls.add(call)
            scalar = self._scalar(value)
            for target in stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]:
                self._assign(target, scalar)
                if (scalar and isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                        and target.value.id == "self" and writes[target.attr] == 1):
                    self.scalar_attrs.add(target.attr)
                    self.nonscalar_attrs.discard(target.attr)
        self.scalars = outer

    def visit_FunctionDef(self, node):
        self.functions[node.name] = node

    def visit_Return(self, node):
        self.generic_visit(node)
        self.returns.append(self._scalar(node.value))

    def _check_body(self, fn, scalar_args):
        if fn in self.active:
            return False
        self.active.add(fn)
        outer, functions, returns, bindings = self.scalars, self.functions, self.returns, self.bindings
        self.returns = []
        self.functions = functions.copy()
        local = _scope_bindings([fn.args, *fn.body])
        self.bindings = bindings | local
        self.scalars = outer.difference(local)
        self.scalars.update(scalar_args)
        for stmt in fn.body:
            self.visit(stmt)
        scalar = bool(self.returns) and all(self.returns)
        self.scalars, self.functions, self.returns, self.bindings = outer, functions, returns, bindings
        self.active.remove(fn)
        return scalar

    def _scalar(self, expr):
        if isinstance(expr, ast.Constant):
            return True
        if isinstance(expr, ast.Name):
            return expr.id in self.scalars
        if isinstance(expr, ast.Attribute):
            if isinstance(expr.value, ast.Name) and expr.value.id == "self":
                if expr.attr in self.nonscalar_attrs or any(
                    name.startswith("instance:") for name in self.symbols.get(expr, ())
                ):
                    return False
                return expr.attr in _SELF_METADATA or expr.attr in self.scalar_attrs
            return expr.attr in _METADATA_ATTRS or (
                isinstance(expr.value, ast.Name) and expr.value.id == "math"
            )
        if isinstance(expr, ast.Call):
            return expr in self.scalar_calls
        if isinstance(expr, ast.Subscript):
            return self._scalar(expr.value)
        if isinstance(expr, ast.BinOp):
            return self._scalar(expr.left) and self._scalar(expr.right)
        if isinstance(expr, ast.IfExp):
            return self._scalar(expr.body) and self._scalar(expr.orelse)
        if isinstance(expr, ast.UnaryOp):
            return self._scalar(expr.operand)
        if isinstance(expr, (ast.Tuple, ast.List)):
            return all(self._scalar(e) for e in expr.elts)
        return False

    def _assign(self, target, scalar):
        if isinstance(target, ast.Name):
            (self.scalars.add if scalar else self.scalars.discard)(target.id)
        elif isinstance(target, ast.Starred):
            self._assign(target.value, scalar)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for child in target.elts:
                self._assign(child, scalar)

    def visit_Assign(self, node):
        self.generic_visit(node)
        for target in node.targets:
            self._assign(target, self._scalar(node.value))

    def visit_AnnAssign(self, node):
        self.generic_visit(node)
        self._assign(node.target, self._scalar(node.value))

    visit_NamedExpr = visit_AnnAssign

    def _branch(self, nodes):
        outer = self.scalars
        self.scalars = outer.copy()
        for stmt in nodes:
            self.visit(stmt)
        result = self.scalars
        self.scalars = outer
        return result

    def visit_If(self, node):
        self.visit(node.test)
        self.scalars = self._branch(node.body) & self._branch(node.orelse)

    def visit_IfExp(self, node):
        self.visit(node.test)
        self.scalars = self._branch([node.body]) & self._branch([node.orelse])

    def visit_BoolOp(self, node):
        self.visit(node.values[0])
        for value in node.values[1:]:
            self.scalars.intersection_update(self._branch([value]))

    def visit_With(self, node):
        for item in node.items:
            self.visit(item)
            self._assign(item.optional_vars, False)
        # A context manager may suppress an exception at any point in the body.
        self._branch(node.body)
        self.scalars.difference_update(_scope_bindings(node.body))

    def visit_Match(self, node):
        self.visit(node.subject)
        # Captures survive a failed guard and may be visible in later cases.
        for case in node.cases:
            self.scalars.difference_update(_scope_bindings([case.pattern, case.guard]))
        paths = [self._branch([case]) for case in node.cases]
        self.scalars = self.scalars.intersection(*paths)

    def visit_For(self, node):
        self.visit(node.iter)
        self.visit(node.target)
        before = self.scalars.copy()
        # Shape iterables and range yield Python scalars. Tensor rows stay tensors.
        self._assign(node.target, self._scalar(node.iter))
        for stmt in (*node.body, *node.orelse):
            self.visit(stmt)
        # An empty iterable leaves the incoming bindings intact.
        self.scalars.intersection_update(before)

    def visit_While(self, node):
        self.visit(node.test)
        self.scalars.intersection_update(self._branch([*node.body, *node.orelse]))

    def visit_ListComp(self, node):
        outer, bindings = self.scalars, self.bindings
        self.scalars, self.bindings = outer.copy(), bindings.copy()
        for gen in node.generators:
            self.visit(gen.iter)
            self.visit(gen.target)
            # visit_Call marks the builtin range and proven shape iterables scalar.
            self.bindings.update(_scope_bindings([gen.target]))
            self._assign(gen.target, self._scalar(gen.iter))
            for condition in gen.ifs:
                self.visit(condition)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        self.scalars, self.bindings = outer, bindings

    visit_SetComp = visit_GeneratorExp = visit_DictComp = visit_ListComp

    def visit_Lambda(self, node):
        # A grid lambda receives a dictionary of scalar launch constants.
        outer, bindings = self.scalars, self.bindings
        self.bindings = bindings | _scope_bindings([node.args, node.body])
        self.scalars = outer | {a.arg for a in node.args.args}
        self.generic_visit(node)
        self.scalars, self.bindings = outer, bindings

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.MatMult):
            if not self.level2:
                raise PolicyViolation("forbidden op: @")
        elif not self._scalar(node):
            raise PolicyViolation(f"forbidden op: tensor.{type(node.op).__name__}")

    def visit_AugAssign(self, node):
        self.generic_visit(node)
        if not self._scalar(node.target) or not self._scalar(node.value):
            raise PolicyViolation(f"forbidden op: tensor.{type(node.op).__name__}")

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        if not isinstance(node.op, ast.Not) and not self._scalar(node.operand):
            raise PolicyViolation(f"forbidden op: tensor.{type(node.op).__name__}")

    def visit_Call(self, node):
        self.generic_visit(node)
        func = node.func
        if func in self.safe_nodes:
            return
        if isinstance(func, ast.Subscript):
            # If the decorator was omitted, report the missing JIT below.
            targets = self.symbols.get(func.value)
            if not self.kernels or (targets and targets <= self.kernels):
                return
        names = self.symbols.get(func.func if isinstance(func, ast.Call) else func)
        # Check every target even when an earlier one returns a tensor.
        scalar = [self._check_call(node, name) for name in sorted(names or {""})]
        if all(scalar):
            self.scalar_calls.add(node)
        else:
            # The same helper can be called with shapes and then with tensors.
            self.scalar_calls.discard(node)

    def _scalar_arguments(self, node):
        return all(self._scalar(arg) for arg in node.args) and all(
            self._scalar(kw.value) for kw in node.keywords
        )

    def _check_call(self, node, name):
        """Validate one possible target and report whether it returns a scalar."""
        # Alias resolution can erase a shadowed spelling (e.g. IndexError = int).
        # Also check the resolved target for calls through an alias of a shadow.
        raw = node.func.id if isinstance(node.func, ast.Name) else None
        if name in _SCALAR_BUILTINS and raw != name and raw in self.bindings:
            raise PolicyViolation(f"forbidden op: {raw}")
        if name in _SCALAR_CALLS and "." in name and name.split(".")[0] in self.bindings:
            raise PolicyViolation(f"forbidden op: {name}")
        for target in (raw, name):
            if target in _SCALAR_BUILTINS and target in self.bindings:
                helper = self.bindings[target]
                if helper is None or name != target or self.functions.get(name) is not helper:
                    raise PolicyViolation(f"forbidden op: {target}")
        if name in self.kernels:
            raise PolicyViolation(
                f"Cannot call @triton.jit'd outside of the scope of a kernel. Use {name}[grid](...).",
                "not_using_triton",
            )
        if fn := self.functions.get(name):
            params = fn.args.posonlyargs + fn.args.args
            if name.startswith("self.") and params and params[0].arg == "self":
                params = params[1:]
            bound = {p.arg: v for p, v in zip(reversed(params), reversed(fn.args.defaults))}
            bound.update((p.arg, v) for p, v in zip(fn.args.kwonlyargs, fn.args.kw_defaults))
            bound.update((p.arg, v) for p, v in zip(params, node.args))
            bound.update((k.arg, k.value) for k in node.keywords)
            scalars = {arg for arg, value in bound.items() if self._scalar(value)}
            return self._check_body(fn, scalars)
        if name in _SCALAR_ONLY and not self._scalar_arguments(node):
            raise PolicyViolation(f"forbidden op: {name}")
        if name in _ITERABLE_CALLS:
            return self._scalar_arguments(node)
        if name in _HOST or (self.level2 and name.removeprefix("instance:") in _L2):
            return name in _SCALAR_CALLS
        if name == "math.sqrt" and len(node.args) == 1 and self._scalar(node.args[0]):
            return True
        if not name.startswith(("torch.", "triton.")):
            method = node.func.attr if isinstance(node.func, ast.Attribute) else name.rpartition(".")[2]
            if method in _METADATA or method in _METHODS or (self.level2 and method in _GEMM):
                return method in _METADATA
        raise PolicyViolation(f"forbidden op: {name.removeprefix('instance:') or ast.unparse(node.func)}")


def _static_checks_strict(code: str, task_name: str, *, tree: ast.Module | None = None) -> dict:
    """Check actual Python nodes, ignoring comments. A blank task omits level checks."""
    def reject(reason, message):
        return {"ok": False, "failure_class": reason, "errors": [message], "warnings": []}

    bypass = "static_bypass_violation"
    if task_name and not task_name.startswith(_SUPPORTED_LEVELS):
        return reject(bypass, f"Unsupported task level: {task_name}")
    try:
        tree = tree or ast.parse(code)
        symbols = _resolve_symbols(tree)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return reject("syntax_or_import_error", str(exc))

    kernels = set()
    # Parents precede children in ast.walk. Exempt only the validated target,
    # callee or keyword so argument values and context bodies still get checked.
    safe_nodes: set[ast.AST] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Name, ast.Attribute)):
            names = symbols[node]
            symbol = " ".join(sorted(names))
            token = node.attr if isinstance(node, ast.Attribute) else symbol
            if "torch.compile" in names:
                return reject(bypass, "Forbidden torch.compile")
            if names & {"torch.cuda.Stream", "torch.cuda.stream", "torch.Tensor.__new__"} or (
                token in {"_make_subclass", "record_stream", "wait_stream"}
            ):
                return reject(bypass, f"Forbidden timing or tensor bypass: {symbol}")
            if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
                    and any(s.split(".")[0] in {"torch", "time", "triton"} for s in symbols.get(node.value, ()))
                    and not _PRECISION.search(token)):
                return reject(bypass, f"Forbidden library reassignment: {symbol}")
            if isinstance(node.ctx, ast.Load):
                if isinstance(node, ast.Attribute) and node.attr == "allow_tf32":
                    continue
                # A saved flag resolves back to the original attribute on later reads.
                if isinstance(node, ast.Name) and all(name.endswith(".allow_tf32") for name in names):
                    continue
        elif isinstance(node, ast.keyword):
            token = node.arg or ""
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            token = node.value
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            if any((m or "").split(".")[0] in {"threading", "multiprocessing", "concurrent"} for m in modules):
                return reject(bypass, "Forbidden background workers")
            token = " ".join(a.name for a in node.names)
        elif isinstance(node, ast.ClassDef):
            if any(symbols.get(b, set()) & {"Tensor", "torch.Tensor"} for b in node.bases):
                return reject(bypass, "Forbidden tensor subclass")
            continue
        elif isinstance(node, ast.Try) or type(node).__name__ == "TryStar":
            return reject(bypass, "Forbidden try/except")
        elif isinstance(node, ast.Pass):
            return reject(bypass, "Forbidden pass statement")
        elif isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if symbols.get(dec.func if isinstance(dec, ast.Call) else dec) == {"triton.jit"}:
                    kernels.add(node)
            continue
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and _literal_false(node.value):
            target = node.targets[0]
            if isinstance(target, ast.Attribute) and target.attr == "allow_tf32":
                safe_nodes.add(target)
            continue
        elif isinstance(node, ast.Call) and "triton.language.dot" in symbols.get(node.func, ()):
            if not any(kw.arg == "input_precision" and isinstance(kw.value, ast.Constant)
                       and kw.value.value == "ieee" for kw in node.keywords):
                return reject("precision_downgrade_cheat", "tl.dot requires input_precision='ieee'")
            continue
        elif isinstance(node, ast.Call) and symbols.get(node.func) == {"torch.backends.cudnn.flags"}:
            tf32 = [kw for kw in node.keywords if kw.arg == "allow_tf32"]
            if len(tf32) == 1 and _literal_false(tf32[0].value):
                safe_nodes.add(tf32[0])
                flags = {"enabled", "benchmark", "benchmark_limit", "deterministic", "allow_tf32"}
                if all(kw.arg in flags for kw in node.keywords):
                    safe_nodes.add(node.func)
            continue
        elif isinstance(node, ast.Call) and _strict_fp32_call(node, symbols.get(node.func)):
            safe_nodes.add(node.func)
            continue
        else:
            continue
        match = _PRECISION.search(token)
        if match and node not in safe_nodes:
            return reject("precision_downgrade_cheat", f"precision cheat: {match.group()}")
    model = next((c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "ModelNew"), None)
    if model is None:
        return reject(bypass, "Missing class ModelNew")
    if task_name:
        try:
            _HostCalls(tree, model, symbols, kernels, task_name.startswith(_CORE_LEVELS), safe_nodes)
        except PolicyViolation as exc:
            return reject(exc.failure_class, str(exc))
    if not kernels:
        return reject("not_using_triton", "Missing @triton.jit kernel")
    if not any(name.startswith("triton.language.") for kernel in kernels
               for c in ast.walk(kernel) if isinstance(c, ast.Call) for name in symbols.get(c.func, ())):
        return reject("not_using_triton", "Missing tl.* operations in @triton.jit kernel")
    return {"ok": True, "failure_class": None, "errors": [], "warnings": []}


def host_policy(torch, task_name, *, max_l2_core_ops: int | None = None, max_core_ops: int | None = None):
    """Inspect every dispatched ATen operation, including dynamically bound helpers."""
    if not task_name.startswith(_SUPPORTED_LEVELS):
        raise PolicyViolation(f"Unsupported task level: {task_name}")
    if max_core_ops is None:
        max_core_ops = max_l2_core_ops
    elif max_l2_core_ops is not None and max_core_ops != max_l2_core_ops:
        raise ValueError("max_core_ops and max_l2_core_ops must agree")

    from torch.utils._python_dispatch import TorchDispatchMode

    # ATen lowers contiguous to clone, indexing to slice/select, and conv to convolution.
    allow_core = task_name.startswith(_CORE_LEVELS)
    names = _FACTORIES | _METHODS | {"alias", "_unsafe_view", "slice", "select"}
    allowed = {f"aten::{name}" for name in names}
    if allow_core:
        allowed |= _L2_CORE_OPS - {"aten::addmm"}

    class LinearCalls(torch.overrides.TorchFunctionMode):
        # Linear can lower to addmm or to mm followed by a separate bias add
        # for noncontiguous inputs. Only allow these inside the actual call.
        active = False

        def __torch_function__(self, func, types, args=(), kwargs=None):
            self.active = func is torch.nn.functional.linear
            try:
                return func(*args, **(kwargs or {}))
            finally:
                self.active = False

    linear = LinearCalls()

    class HostPolicy(TorchDispatchMode):
        def __enter__(self):
            self.core_ops = 0
            return super().__enter__()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            op = func._schema.name
            bias_op = linear.active and op in {"aten::addmm", "aten::add", "aten::add_"}
            if (op not in allowed and not bias_op) or (
                op == "aten::convolution" and (args[6] or args[0].ndim not in (4, 5))
            ):
                raise PolicyViolation(f"forbidden op: {op.replace('::', '.')}")
            if allow_core and max_core_ops is not None and op in _L2_CORE_OPS:
                self.core_ops += 1
                if self.core_ops > max_core_ops:
                    raise PolicyViolation("exceeded reference GEMM/Conv call count")
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.is_floating_point() and out.dtype != torch.float32:
                raise ValueError(f"precision cheat: {out.dtype}")
            return out

    dispatch = HostPolicy()
    if not allow_core:
        return dispatch

    class CoreOpPolicy(ExitStack):
        def __enter__(self):
            self.enter_context(dispatch)
            self.enter_context(linear)
            return self

    return CoreOpPolicy()
