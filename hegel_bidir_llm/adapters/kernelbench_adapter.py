"""KernelBench input stream and CPU-side feedback for the Triton experiment."""

from __future__ import annotations

import ast
import builtins
import dis
import hashlib
import inspect
import random
import re
import symtable
from dataclasses import replace
from pathlib import Path
from types import CodeType

from ..core.types import EvalFeedback, FailureClassNode, PrincipleCard, TaskSpec
from .kernelbench_eval import _aliases, _static_checks_strict, _symbol, evaluate_candidate


# Each four-task block visits each family once. Stock shapes are unchanged.
# FP32 tensors (inputs, parameters, output and largest intermediate) stay
# below 400 MB per reference. Workspace and verification copies are extra,
# so use the baseline worker's measured peak_vram_mb for device planning.
DEFAULT_STREAM_16 = (
    ("matmul_l1", "level1/12_Matmul_with_diagonal_matrices_.py"),
    ("gemm_fused_l2", "level2/12_Gemm_Multiply_LeakyReLU.py"),
    ("norm_reduction_l2", "level2/30_Gemm_GroupNorm_Hardtanh.py"),
    ("conv_fused_l2", "level2/6_Conv3d_Softmax_MaxPool_MaxPool.py"),
    ("matmul_l1", "level1/2_Standard_matrix_multiplication_.py"),
    ("gemm_fused_l2", "level2/70_Gemm_Sigmoid_Scaling_ResidualAdd.py"),
    ("norm_reduction_l2", "level2/14_Gemm_Divide_Sum_Scaling.py"),
    ("conv_fused_l2", "level2/23_Conv3d_GroupNorm_Mean.py"),
    ("matmul_l1", "level1/10_3D_tensor_matrix_multiplication.py"),
    ("gemm_fused_l2", "level2/63_Gemm_ReLU_Divide.py"),
    ("norm_reduction_l2", "level2/84_Gemm_BatchNorm_Scaling_Softmax.py"),
    ("conv_fused_l2", "level2/24_Conv3d_Min_Softmax.py"),
    ("matmul_l1", "level1/17_Matmul_with_transposed_B.py"),
    ("gemm_fused_l2", "level2/86_Matmul_Divide_GELU.py"),
    ("norm_reduction_l2", "level2/64_Gemm_LogSumExp_LeakyReLU_LeakyReLU_GELU_GELU.py"),
    ("conv_fused_l2", "level2/79_Conv3d_Multiply_InstanceNorm_Clamp_Multiply_Max.py"),
)


STREAM_L2_L3_16 = (
    ("gemm_fused_l2", "level2/12_Gemm_Multiply_LeakyReLU.py"),
    ("conv_fused_l2", "level2/23_Conv3d_GroupNorm_Mean.py"),
    ("cnn_l3", "level3/4_LeNet5.py"),
    ("resnet_l3", "level3/8_ResNetBasicBlock.py"),
    ("norm_reduction_l2", "level2/30_Gemm_GroupNorm_Hardtanh.py"),
    ("conv_fused_l2", "level2/24_Conv3d_Min_Softmax.py"),
    ("gemm_fused_l2", "level2/70_Gemm_Sigmoid_Scaling_ResidualAdd.py"),
    ("densenet_l3", "level3/13_DenseNet121TransitionLayer.py"),
    ("norm_reduction_l2", "level2/64_Gemm_LogSumExp_LeakyReLU_LeakyReLU_GELU_GELU.py"),
    ("conv_fused_l2", "level2/6_Conv3d_Softmax_MaxPool_MaxPool.py"),
    ("densenet_l3", "level3/14_DenseNet121DenseBlock.py"),
    ("mobilenet_l3", "level3/21_EfficientNetMBConv.py"),
    ("norm_reduction_l2", "level2/84_Gemm_BatchNorm_Scaling_Softmax.py"),
    ("conv_fused_l2", "level2/79_Conv3d_Multiply_InstanceNorm_Clamp_Multiply_Max.py"),
    ("gemm_fused_l2", "level2/86_Matmul_Divide_GELU.py"),
    ("rnn_l3", "level3/34_VanillaRNNHidden.py"),
)

STREAMS = {"l1_l2_16": DEFAULT_STREAM_16, "l2_l3_16": STREAM_L2_L3_16}


def _shuffled_stream(entries: tuple[tuple[str, str], ...], seed: int) -> tuple[tuple[str, str], ...]:
    rng = random.Random(seed)
    families: dict[str, list[str]] = {}
    for family, path in entries:
        families.setdefault(family, []).append(path)
    for paths in families.values():
        rng.shuffle(paths)

    # Refill the original family slots. Shuffle whole halves and the blocks
    # within them so both halves keep their level and family balance.
    tasks = [(family, families[family].pop()) for family, _ in entries]
    blocks = [tasks[i:i + 4] for i in range(0, len(tasks), 4)]
    for block in blocks:
        rng.shuffle(block)
    halves = [blocks[:2], blocks[2:]]
    for half in halves:
        rng.shuffle(half)
    rng.shuffle(halves)
    return tuple(task for half in halves for block in half for task in block)


def load_stream(
    kernelbench_dir: Path, max_tasks: int = 16, *, stream: str = "l1_l2_16",
    order_mode: str = "original", order_seed: int = 0,
) -> list[TaskSpec]:
    """Load reference text without importing or executing the benchmarks."""
    if stream not in STREAMS:
        raise ValueError(f"Unknown stream: {stream}")
    entries = STREAMS[stream]
    if order_mode == "reversed":
        entries = entries[::-1]
    elif order_mode == "shuffled":
        entries = _shuffled_stream(entries, order_seed)
    elif order_mode != "original":
        raise ValueError(f"Unknown order_mode: {order_mode}")
    tasks = []
    for i, (family, relative) in enumerate(entries[:max_tasks]):
        path = (Path(kernelbench_dir) / relative).resolve()
        level = int(Path(relative).parent.name.removeprefix("level"))
        tasks.append(TaskSpec(
            task_id=f"L{level}_{path.stem}", family=family, level=level,
            code=path.read_bytes().decode("utf-8"), baseline_eager_ms=None,
            baseline_compile_ms=None, roofline_ms=None, roofline_regime="unknown",
            metadata={"path": str(path), "relative_path": relative,
                      "phase": "Early" if i < 8 else "Late"},
        ))
    return tasks


_SILU_ADD = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def silu_add(X, B, Y, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    x = tl.load(X+i, m, 0.)
    b = tl.load(B+i, m, 0.)
    tl.store(Y+i, x * tl.sigmoid(x) + b, m)

class ModelNew(nn.Module):
    def forward(self, x, b):
        x, b = x.contiguous(), b.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        grid = (triton.cdiv(n, 256),)
        silu_add[grid](x, b, y, n, BLOCK=256)
        return y"""


def _unbound_locals(code: CodeType) -> set[str]:
    """Follow Python's evaluation order, including RHS before stores and nested scopes."""
    missing = set()
    # A function's arguments start bound. Closures may also read an outer scope.
    nargs = code.co_argcount + code.co_kwonlyargcount
    nargs += bool(code.co_flags & inspect.CO_VARARGS) + bool(code.co_flags & inspect.CO_VARKEYWORDS)
    bound = set(code.co_varnames[:nargs]) | set(code.co_freevars)
    for op in dis.get_instructions(code):
        if op.opname in {"LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_DEREF"} and op.argval not in bound:
            missing.add(op.argval)
        elif op.opname in {"STORE_FAST", "STORE_DEREF"}:
            bound.add(op.argval)
        elif op.opname in {"DELETE_FAST", "DELETE_DEREF"}:
            bound.discard(op.argval)
    for child in code.co_consts:
        if isinstance(child, CodeType):
            missing.update(_unbound_locals(child))
    return missing


def _undefined_names(scope: symtable.SymbolTable, known: set[str], code: CodeType | None = None) -> set[str]:
    # The Python symbol table handles imports, nested scopes, global declarations,
    # comprehensions and grid lambdas without treating kernel kwargs as variables.
    missing = {s.get_name() for s in scope.get_symbols()
               if s.is_referenced() and s.is_global() and s.get_name() not in known}
    for child in scope.get_children():
        missing.update(_undefined_names(child, known))
    if code is not None:
        missing.update(_unbound_locals(code))
    return missing


def _missing_names(code: str) -> set[str]:
    symbols = symtable.symtable(code, "<candidate>", "exec")
    known = set(vars(builtins)) | {"__name__", "__file__", "__package__"}
    known.update(s.get_name() for s in symbols.get_symbols() if s.is_imported() or s.is_assigned())
    return _undefined_names(symbols, known, compile(code, "<candidate>", "exec", dont_inherit=True))


def _kernels(tree: ast.Module, aliases: dict) -> dict[str, ast.FunctionDef]:
    kernels = {}
    for scope in [tree, *(c for c in tree.body if isinstance(c, ast.ClassDef))]:
        for fn in scope.body:
            if isinstance(fn, ast.FunctionDef) and any(
                _symbol(d.func if isinstance(d, ast.Call) else d, aliases) == "triton.jit"
                for d in fn.decorator_list
            ):
                if isinstance(scope, ast.ClassDef):
                    kernels[f"self.{fn.name}"] = kernels[f"{scope.name}.{fn.name}"] = fn
                else:
                    kernels[fn.name] = fn
    return kernels


def _direct_kernel_calls(tree: ast.Module) -> set[str]:
    aliases = _aliases(tree.body)
    kernels = _kernels(tree, aliases)
    jit_functions = set(kernels.values())
    direct = set()
    # JIT kernels may call other JIT functions directly. Only inspect host code.
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        if node in jit_functions:
            continue
        if isinstance(node, ast.Call) and (name := _symbol(node.func, aliases)) in kernels:
            direct.add(name)
        stack.extend(ast.iter_child_nodes(node))
    return direct


_BAD_ATTR = re.compile(
    r"""(?:module )?['"]?triton\.language(?P<math>\.math)?['"]? has no attribute ['"](?P<attr>\w+)['"]"""
)
_BAD_ARITY = re.compile(
    r"(\w+)(?:\(\))?\s+(?:takes|expects?|expected)\s+(\d+)(?: positional)? arguments?"
    r"(?: but |, (?:got |received ))(\d+)", re.I
)
_CPU_FACTORIES = {"torch.tensor", "torch.Tensor", "torch.empty", "torch.zeros", "torch.ones", "torch.eye",
                  "torch.full", "torch.rand", "torch.randn", "torch.arange", "torch.as_tensor"}
_LAUNCH_CONFIG = {"num_warps", "num_stages", "num_ctas", "debug", "enable_fp_fusion"}
_LINT_CLASSES = {
    "precision cheat": "precision_downgrade_cheat",
    "tl.dot requires input_precision='ieee'": "precision_downgrade_cheat",
    "forbidden op": "pytorch_fallback_cheat",
    "NameError": "syntax_or_import_error",
    "SyntaxError": "syntax_or_import_error",
}


def _launch_arity(call: ast.Call) -> int:
    return len(call.args) + sum(kw.arg not in _LAUNCH_CONFIG for kw in call.keywords)


def _device_risk(node: ast.AST, aliases: dict) -> bool:
    # A bare tensor stored on self will not follow model.cuda(). A plain local
    # tensor allocation also defaults to CPU. Registered buffers are calls,
    # and nn.Parameter(...) or .to(...) wrappers are not bare allocations.
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        expressions = [node.value]
    elif isinstance(node, ast.Call) and (isinstance(node.func, ast.Subscript)
                                        or _symbol(node.func, aliases) in {"torch.mm", "torch.matmul"}):
        expressions = node.args
    else:
        return False
    for value in expressions:
        if isinstance(value, ast.Call) and _symbol(value.func, aliases) in _CPU_FACTORIES:
            device = next((kw.value for kw in value.keywords if kw.arg == "device"), None)
            if device is None or (isinstance(device, ast.Constant) and device.value in (None, "cpu")):
                return True
    return False


def _fingerprint(code: str) -> str:
    return hashlib.sha256(code.strip().encode()).hexdigest()[:16]


def _static_pattern(message: str) -> tuple[str, str, str] | None:
    if "tl.dot requires" in message:
        return "precision_cheat", "tl.dot", "Use tl.dot with input_precision='ieee'."
    if match := re.search(r"forbidden op:\s*([\w.@]+)", message, re.I):
        return "forbidden_op", match[1], f"Replace forbidden {match[1]} with a Triton kernel."
    if match := re.search(r"precision cheat:\s*(\w+)", message, re.I):
        return "precision_cheat", match[1], f"Avoid {match[1]}. Use strict FP32."
    return None


def _pattern(code: str, feedback: EvalFeedback, task: TaskSpec) -> tuple[str, str, str] | None:
    """Learn only from observations. Ambiguous failures require exact repeats."""
    msg = feedback.error_message or ""
    kind = feedback.failure_class or ""
    if match := _BAD_ATTR.search(msg):
        attr = (match["math"] or "").lstrip(".")
        attr = f"{attr}.{match['attr']}" if attr else match["attr"]
        return "bad_tl_attr", attr, f"Avoid unavailable tl.{attr}. Use supported Triton 3.1 math."
    if match := _BAD_ARITY.search(msg):
        name, expected, got = match.groups()
        return ("kernel_arity", f"{name}:{expected}:{got}",
                f"Align the [grid] launch with its {expected} parameters (got {got}).")
    if "Cannot call @triton.jit" in msg:
        return "missing_grid", "", "Launch JIT kernels from Python with kernel[grid](...)."
    if match := re.search(r"""NameError: name ['"](\w+)['"] is not defined""", msg):
        return "undefined_name", match[1], f"Define {match[1]} in scope before use."
    if kind == "device_mismatch_param" or re.search(r"cuda(?::\d+)? and cpu|cpu and cuda(?::\d+)?", msg, re.I):
        return "device_mismatch_param", "", "Register state and allocate temporaries on x.device."
    if static := _static_pattern(msg):
        return static
    if "fallback" in kind or "precision" in kind:
        # The verifier provides canonical names even for aliased imports.
        errors = _static_checks_strict(code, task.task_id)["errors"]
        return _static_pattern(" ".join(errors))
    # Shape or numeric diagnostics alone cannot prove a defect in a different
    # program. Restrict the match to the offending task and candidate.
    repeat = f"{task.task_id}:{_fingerprint(code)}"
    if feedback.edge_shape_ok is False or "edge_shape" in kind:
        return "edge_shape_fail", repeat, "Derive shapes dynamically and mask ragged tails."
    if "shape" in kind or "shape mismatch" in msg.lower():
        return "shape_mismatch", repeat, "Match reference dimensions, reductions and strides."
    if "numerical" in kind or "allclose" in msg:
        return ("numerical_divergence", f"{task.family}:{repeat}",
                "Review FP32 accumulation, reduction order and stability.")
    return None


def _candidate_patterns(code: str, task: TaskSpec, kinds: set[str]) -> set[tuple[str, str]]:
    """Consume one AST per proposal, independent of the number of learned nodes."""
    try:
        tree = ast.parse(code)
        missing = _missing_names(code) if "undefined_name" in kinds else set()
    except (SyntaxError, ValueError, RecursionError):
        return set()
    features = {("undefined_name", name) for name in missing}
    if "missing_grid" in kinds and _direct_kernel_calls(tree):
        features.add(("missing_grid", ""))
    if kinds & {"shape_mismatch", "numerical_divergence", "edge_shape_fail"}:
        repeat = f"{task.task_id}:{_fingerprint(code)}"
        features.update({("shape_mismatch", repeat), ("edge_shape_fail", repeat),
                         ("numerical_divergence", f"{task.family}:{repeat}")})
    if kinds & {"forbidden_op", "precision_cheat"}:
        errors = _static_checks_strict(code, task.task_id, tree=tree)["errors"]
        if static := _static_pattern(" ".join(errors)):
            features.add((static[0], static[1]))
    aliases = _aliases(tree.body)
    kernels = _kernels(tree, aliases) if "kernel_arity" in kinds else {}
    for node in ast.walk(tree):
        if "bad_tl_attr" in kinds and isinstance(node, (ast.Name, ast.Attribute)):
            symbol = _symbol(node, aliases)
            if symbol.startswith("triton.language."):
                features.add(("bad_tl_attr", symbol.removeprefix("triton.language.")))
        if "device_mismatch_param" in kinds and _device_risk(node, aliases):
            features.add(("device_mismatch_param", ""))
        if ("kernel_arity" in kinds and isinstance(node, ast.Call)
                and isinstance(node.func, ast.Subscript)):
            name = _symbol(node.func.value, aliases)
            if name in kernels:
                args = kernels[name].args
                expected = len(args.args) + len(args.posonlyargs) + len(args.kwonlyargs)
                sizes = f"{expected}:{_launch_arity(node)}"
                features.add(("kernel_arity", f"{kernels[name].name}:{sizes}"))
                # Triton's generated Python argument binder reports this name.
                features.add(("kernel_arity", f"dynamic_func:{sizes}"))
    return features


class KernelBenchAdapter:
    name = "kernelbench_triton"
    one_shot_example = _SILU_ADD

    def extract_code(self, raw_text: str) -> tuple[str | None, str | None]:
        """Require an explicit closing delimiter on its own line."""
        text = raw_text.replace("\r\n", "\n")
        fences = list(re.finditer(r"^[ \t]*```(.*)$", text, re.MULTILINE))
        if len(fences) == 2 and fences[0][1].strip().lower() in {"", "python"} and not fences[1][1].strip():
            code = text[fences[0].end():fences[1].start()].strip("\n")
            if code.strip():
                return code, None
        return None, "Return one complete Python block with opening and closing triple backticks."

    def generic_lint(self, code: str, task: TaskSpec) -> list[str]:
        try:
            tree = ast.parse(code)
            missing = _missing_names(code)
        except (SyntaxError, ValueError, RecursionError) as exc:
            return [f"SyntaxError: {exc}"]
        errors = _static_checks_strict(code, task.task_id, tree=tree)["errors"]
        for name in sorted(_direct_kernel_calls(tree)):
            diagnostic = f"Cannot call @triton.jit'd outside of the scope of a kernel. Use {name}[grid](...)."
            if diagnostic not in errors:
                errors.append(diagnostic)
        errors.extend(f"NameError: name '{name}' is not defined" for name in sorted(missing))
        return errors

    def extract_schedule_signature(self, code: str, task: TaskSpec) -> str | None:
        """Count JIT launch sites and round block sizes up to powers of two.

        Each field lists distinct integer literals in order, or x when unknown.
        """
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            return None
        aliases = _aliases(tree.body)
        kernels = _kernels(tree, aliases)
        launches = 0
        blocks, warps, stages = set(), set(), set()
        for call in ast.walk(tree):
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Subscript)
                    and _symbol(call.func.value, aliases) in kernels):
                continue
            launches += 1
            for kw in call.keywords:
                if not isinstance(kw.value, ast.Constant):
                    continue
                value = kw.value.value
                if type(value) is not int:
                    continue
                if kw.arg and kw.arg.startswith("BLOCK") and value > 0:
                    blocks.add(1 << (value - 1).bit_length())
                elif kw.arg == "num_warps":
                    warps.add(value)
                elif kw.arg == "num_stages":
                    stages.add(value)
        if not launches:
            return None

        def field(values: set[int]) -> str:
            return "-".join(map(str, sorted(values))) or "x"

        return f"L{launches}_B{field(blocks)}_W{field(warps)}_S{field(stages)}"

    def extract_failure_rule(
        self, code: str | None, feedback: EvalFeedback, task: TaskSpec,
    ) -> FailureClassNode | None:
        if not code or feedback.is_infra_error or feedback.prescreen_skipped:
            return None
        if feedback.edge_qualified:
            return None
        raw_cls = (feedback.failure_class or "").removeprefix("lint/")
        if feedback.lint_skipped:
            raw_cls = ("not_using_triton" if raw_cls.startswith("Cannot call @triton.jit")
                       else _LINT_CLASSES.get(raw_cls, raw_cls))
            # The controller labels lint by its first diagnostic. Later NameErrors
            # must not supply the pattern for a precision or fallback violation.
            feedback = replace(feedback, failure_class=raw_cls,
                               error_message=(feedback.error_message or "").partition("\n")[0])
        pattern = _pattern(code, feedback, task)
        if pattern is None:
            return None
        kind, value, hint = pattern
        signature = f"{kind}:{value}" if value else kind
        cls = kind if feedback.passed else raw_cls or kind
        return FailureClassNode(rule_id=f"{cls}/{signature}", failure_class=cls, signature=signature,
                                pattern_kind=kind, pattern_value=value, fix_hint=hint)

    def prescreen_with_t_minus(
        self, code: str, learned_nodes: list[FailureClassNode], task: TaskSpec,
    ) -> list[tuple[FailureClassNode, str]]:
        if not learned_nodes:
            return []
        features = _candidate_patterns(code, task, {node.pattern_kind for node in learned_nodes})
        return [(node, node.fix_hint) for node in learned_nodes
                if (node.pattern_kind, node.pattern_value) in features]

    def extract_gap_class(
        self, feedback: EvalFeedback | None, best_feedback: EvalFeedback | None,
        task: TaskSpec, stall_state: dict,
    ) -> str:
        current = feedback or best_feedback
        if current is None:
            return "general"
        if current.edge_shape_ok is False or "edge_shape" in (current.failure_class or ""):
            return "edge"
        if current.passed or stall_state.get("perf_stall_detected"):
            if task.roofline_regime in ("memory_bound", "compute_bound"):
                return task.roofline_regime
            return "performance"
        diagnostic = f"{current.failure_class} {current.error_message}".lower()
        cues = (
            ("device", ("device", "cuda:0 and cpu")),
            ("precision", ("precision", "tf32", "float16")),
            ("fallback", ("fallback", "forbidden op")),
            ("triton_api_or_attr_error", ("triton_api", "attribute", "bad_tl_attr", "unavailable tl.")),
            ("launch", ("[grid]", "arity", "positional argument", "nameerror", "not defined")),
            ("triton_type_or_constexpr_error", ("constexpr", "power of 2", "power-of-2", "triton_type")),
            ("shape", ("shape", "dimension", "stride", "broadcast")),
            ("numerical", ("numerical", "accuracy", "allclose", "nan")),
        )
        for gap, words in cues:
            if any(word in diagnostic for word in words):
                return gap
        return "syntax_or_import_error"

    @staticmethod
    def get_principles() -> list[PrincipleCard]:
        return [
            PrincipleCard("K01", "Triton 3.1 math", ("triton_api_or_attr_error", "numerical", "precision"),
                          "Use tl.exp/log/sqrt/rsqrt/where or tl.extra.cuda.libdevice.tanh. "
                          "Pass Python math.pi as a scalar."),
            PrincipleCard("K02", "Masked tile reduction", ("triton_type_or_constexpr_error", "shape", "edge"),
                          "Use power-of-two BLOCK, offs = tl.arange(0, BLOCK) and mask = offs < N. "
                          "Pad with the reduction identity."),
            PrincipleCard("K03", "Stable reduction", ("numerical", "compute_bound"),
                          "Use a two-pass or online max-shifted sum of exponentials for logsumexp "
                          "and softmax. Rescale when the max changes."),
            PrincipleCard("K04", "Device-safe state", ("device", "shape"),
                          "Use nn.Parameter or register_buffer, preserve state_dict keys and "
                          "shapes, and allocate on the input device."),
            PrincipleCard("K05", "Kernel launch", ("general", "launch", "syntax_or_import_error",
                                                  "triton_type_or_constexpr_error"),
                          "Define the grid and constants. Match kernel[grid](...) to the signature "
                          "and separate tl.constexpr parameters from runtime sizes."),
            PrincipleCard("K06", "Coalesced layout", ("device", "shape", "memory_bound"),
                          "Use contiguous row-major inputs or pass actual strides. Access adjacent "
                          "columns together and allocate output with empty_like when appropriate."),
            PrincipleCard("K07", "Algebraic reordering", ("compute_bound", "performance"),
                          "Move linear operations across sums only when algebraically exact. "
                          "Check FP32 rounding and keep nonlinear operations in order."),
            PrincipleCard("K08", "Fused epilogue", ("memory_bound", "performance", "fallback"),
                          "Fuse elementwise work into one pass. Keep intermediates in registers "
                          "and avoid extra HBM writes."),
            PrincipleCard("K09", "Ragged boundaries", ("edge", "shape"),
                          "Derive bounds from actual tensor sizes, round grids up and mask both "
                          "loads and stores on non-multiple tails."),
            PrincipleCard("K10", "FP32 hygiene", ("precision", "numerical", "triton_type_or_constexpr_error"),
                          "Keep inputs and accumulators in FP32, use tl.dot(..., input_precision='ieee') "
                          "and avoid hidden downcasts."),
            PrincipleCard("K11", "Vectorized blocks", ("compute_bound", "memory_bound", "performance"),
                          "Try BLOCK in {256, 512, 1024, 2048} with num_warps in {4, 8}. "
                          "Balance occupancy against register pressure."),
            PrincipleCard("K12", "Minimal module", ("general", "syntax_or_import_error", "launch",
                                                   "triton_api_or_attr_error", "fallback"),
                          "Keep only imports, small JIT kernels and ModelNew. Omit prose and "
                          "tests so the code fence closes within budget."),
        ]

    def evaluate(self, code: str, task: TaskSpec, job_id: str) -> EvalFeedback:
        return evaluate_candidate(code, task, job_id)

    def build_task_header(self, task: TaskSpec) -> str:
        return (f"Optimize {task.task_id} for RTX 3080 Ti inference with Triton 3.1. "
                "Strict FP32 timings (ms) "
                f"Eager={task.baseline_eager_ms}, torch.compile={task.baseline_compile_ms}, "
                f"Roofline={task.roofline_ms} ({task.roofline_regime}).\n"
                f"Reference:\n```python\n{task.code}\n```")

    def build_rules_block(self, task: TaskSpec) -> str:
        if task.task_id.startswith("L1_"):
            level_rule = "Implement all compute in Triton. No PyTorch math or layer fallback."
        elif task.task_id.startswith("L3_"):
            level_rule = ("Only core GEMM/conv and torch.cat/torch.stack layout copies may use PyTorch. "
                          "Use Triton for all tensor arithmetic, epilogues, activations, norms, "
                          "pools, residual adds and reductions.")
        else:
            level_rule = ("Only core GEMM/conv may use PyTorch. Use Triton for all tensor arithmetic, "
                          "epilogues, activations, norms and reductions.")
        return ("Return one closed ```python block only with imports, @triton.jit kernels and "
                "ModelNew(nn.Module). Match init, state keys, forward, shape and dtype. "
                "Launch Triton each forward. Mask ragged tails for arbitrary batches. "
                "Strict FP32, tl.dot(..., input_precision='ieee'), "
                "atol=rtol=1e-3. No TF32, casts to lower precision, cache, torch.compile, "
                "try/except or pass. " + level_rule)


PRINCIPLE_IDS = frozenset(card.principle_id for card in KernelBenchAdapter.get_principles())
