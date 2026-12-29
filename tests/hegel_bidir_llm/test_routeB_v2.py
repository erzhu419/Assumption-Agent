"""CPU-only Route B regressions. Candidate source is parsed, never executed."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
from textwrap import indent
from types import SimpleNamespace
from unittest.mock import MagicMock
import weakref

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hegel_bidir_llm import runner
from hegel_bidir_llm.adapters import kernelbench_checks as checks
from hegel_bidir_llm.adapters import kernelbench_eval as worker
from hegel_bidir_llm.adapters.kernelbench_adapter import (
    DEFAULT_STREAM_16, STREAM_L2_L3_16, KernelBenchAdapter, load_stream,
)
from hegel_bidir_llm.adapters.kernelbench_policy import (
    PolicyViolation, _static_checks_strict, host_policy,
)
from hegel_bidir_llm.backends.codex_low import CodexLowGenerator, INSTRUCTION
from hegel_bidir_llm.core.controller import MAX_PROMPT_CHARS, ContinualController
from hegel_bidir_llm.core.types import TaskSpec

KB = ROOT / "workflow/00_gate0_preflight/KernelBench/KernelBench"
ADAPTER = KernelBenchAdapter()
TASK = TaskSpec("L3_test", "mlp_l3", 3, "")


def _candidate(body):
    imports = "import torch as t\nimport torch.nn.functional as F\n"
    return imports + ADAPTER.one_shot_example.replace("        return y", indent(body, "        "))


@pytest.mark.parametrize("task", ["L1_test", "L2_24", "L3_test"])
def test_index_error_and_shadowed_constructor(task):
    code = _candidate("""dim = y.dim() - 1
if not (0 <= dim < 5):
    raise IndexError("invalid dimension")
return y""")
    assert _static_checks_strict(code, task)["ok"]
    shadow = _candidate("""def IndexError():
    return F.relu(x)
raise IndexError()""")
    result = _static_checks_strict(shadow, task)
    assert result["failure_class"] == "pytorch_fallback_cheat"
    assert result["errors"] == ["forbidden op: torch.nn.functional.relu"]


@pytest.mark.parametrize("binding", [
    "class IndexError:\n    value = 1", "IndexError = lambda value: value",
    "IndexError: object = lambda value: value", "if (IndexError := int):\n    n = 1",
    "from math import ceil as IndexError", "import math as IndexError",
])
@pytest.mark.parametrize("scope", ["module", "class", "local"])
def test_shadowed_builtin_is_not_a_scalar_exemption(binding, scope):
    body = "return IndexError(x)"
    code = _candidate(body)
    if scope == "module":
        code = binding + "\n" + code
    elif scope == "class":
        code = code.replace("    def forward", indent(binding, "    ") + "\n    def forward")
    else:
        code = _candidate(binding + "\n" + body)
    result = _static_checks_strict(code, "L2_24")
    assert result["failure_class"] == "pytorch_fallback_cheat", result


@pytest.mark.parametrize("body", [
    "if n:\n    v = x\nelse:\n    v = 2\nreturn v * 3",
    "v = x\nif n:\n    v = 2\nreturn v * 3",
    "v = 2\nwith torch.cuda.device(x.device):\n    v = x\nreturn v * 3",
    "match n:\n    case 0:\n        v = x\n    case _:\n        v = 2\nreturn v * 3",
    "return self.buf * 2", "return self.cached_tensor * 2",
])
def test_scalar_inference_rejects_possible_tensors(body):
    result = _static_checks_strict(_candidate(body), TASK.task_id)
    assert result["errors"] == ["forbidden op: tensor.Mult"]


def test_scalar_metadata_and_proven_initializers():
    init = "    def __init__(self):\n        self.block_size = 2 * 64\n"
    code = _candidate("""if n:
    v = self.hidden_size
else:
    v = self.block_size
tiles = v * 3
return y""").replace("    def forward", init + "    def forward")
    assert _static_checks_strict(code, TASK.task_id)["ok"]
    tensor_init = code.replace("2 * 64", "torch.ones(1)")
    assert _static_checks_strict(tensor_init, TASK.task_id)["errors"] == ["forbidden op: tensor.Mult"]


@pytest.mark.parametrize("expr", [
    "abs(x)", "min(1, x)", "max([1], default=x)", "round(1, ndigits=x)",
    "int(x)", "float(x)", "bool(x)",
])
def test_scalar_builtin_rejects_tensor_arguments_in_stack(expr):
    result = _static_checks_strict(_candidate(f"return torch.stack([{expr}, x])"), TASK.task_id)
    assert result["failure_class"] == "pytorch_fallback_cheat"
    assert result["errors"] == [f"forbidden op: {expr.split('(')[0]}"]


@pytest.mark.parametrize("expr", [
    "[v * 2 for v in x]", "{v * 2 for v in x}", "(v * 2 for v in x)",
    "{v * 2: v for v in x}", "{i: v * 2 for i in range(2) for v in x}",
    "[v for v in x if v * 2]", "[v * 2 for v in enumerate(y.shape, start=x)]",
])
def test_scalar_comprehension_target_shadows_outer_value(expr):
    code = _candidate(f"v = 2\nreturn torch.stack({expr})")
    assert _static_checks_strict(code, TASK.task_id)["errors"] == ["forbidden op: tensor.Mult"]


def test_scalar_comprehensions_restore_scope_and_allow_tensor_sizes():
    code = _candidate("""v = len(x) + torch.numel(x)
rows = [v for v in x]
tiles = [i * s for i in range(v) for s in x.shape if s * 2]
return v * 2""")
    assert _static_checks_strict(code, TASK.task_id)["ok"]


@pytest.mark.parametrize("assignment", [
    "self.hidden_size = torch.ones(1)", "self.hidden_size = arg",
    "self.hidden_size = nn.Parameter(torch.ones(1))",
    "self.register_buffer('hidden_size', torch.ones(1))",
])
def test_scalar_metadata_cannot_override_nonscalar_initializer(assignment):
    init = f"    def __init__(self, arg):\n        {assignment}\n"
    code = _candidate("return self.hidden_size * 2").replace("    def forward", init + "    def forward")
    assert _static_checks_strict(code, TASK.task_id)["errors"] == ["forbidden op: tensor.Mult"]


@pytest.mark.parametrize("loop", [
    "s in y.shape[dim+1:]", "i, s in enumerate(y.shape)", "s, other in zip(y.shape, x.shape)",
    "s in range(len(y.shape))", "s in list(tuple(y.shape))", "i, s in enumerate(y.size(), 1)",
])
def test_shape_arithmetic(loop):
    code = _candidate(f"""dim = 0
inner = 1
for {loop}:
    inner *= s
tiles = triton.cdiv(max(1, int(inner)), min(256, len(x)))
return y""")
    result = _static_checks_strict(code, "L2_24")
    assert result["ok"], result


@pytest.mark.parametrize("loop", [
    "row in x", "i, row in enumerate(x)", "row, s in zip(x, y.shape)",
    "s, row in zip(y.shape, x)", "row in tuple(x)", "i, row in enumerate(list(x))",
])
def test_tensor_iteration_cannot_hide_compute(loop):
    result = _static_checks_strict(_candidate(f"for {loop}:\n    y = row * 2\nreturn y"), "L3_test")
    assert result["failure_class"] == "pytorch_fallback_cheat"
    assert result["errors"] == ["forbidden op: tensor.Mult"]


def test_shape_helper_rechecks_tensor_arguments():
    code = _candidate("""def product(values):
    inner = 1
    for i, s in enumerate(values):
        inner *= s
    return inner
n = product(y.shape)
return product(x)""")
    assert _static_checks_strict(code, "L2_24")["errors"] == ["forbidden op: tensor.Mult"]


@pytest.mark.parametrize("expr", [
    "torch.cat([x, y], dim=1)", "t.cat((x, y))", "torch.stack([x, y])", "F.linear(x, b)",
])
def test_l3_layout_and_core(expr):
    assert _static_checks_strict(_candidate("return " + expr), TASK.task_id)["ok"]


@pytest.mark.parametrize("expr", [
    "F.relu(x)", "F.batch_norm(x, b, y)", "F.max_pool2d(x, 2)", "F.avg_pool2d(x, 2)",
    "F.group_norm(x, 2)", "F.layer_norm(x, x.shape)", "torch.softmax(x, 1)", "x + y",
    "torch.stack([x, y * 2])",
])
def test_l3_host_compute_rejected(expr):
    result = _static_checks_strict(_candidate("return " + expr), TASK.task_id)
    assert result["failure_class"] == "pytorch_fallback_cheat"
    assert result["errors"][0].startswith("forbidden op: ")


def test_unknown_levels_fail_closed():
    result = _static_checks_strict(ADAPTER.one_shot_example, "L4_foo")
    assert result["failure_class"] == "static_bypass_violation"
    assert result["errors"] == ["Unsupported task level: L4_foo"]
    for name in ("L4_foo", ""):
        with pytest.raises(PolicyViolation, match=f"Unsupported task level: {name}"):
            host_policy(torch, name)


@pytest.mark.parametrize("kwargs", [
    {"max_core_ops": 1}, {"max_l2_core_ops": 1}, {"max_core_ops": 1, "max_l2_core_ops": 1},
])
def test_l3_dispatch_layout_and_per_forward_budget(kwargs):
    x = torch.ones(2, 2, device="cpu")
    guard = host_policy(torch, TASK.task_id, **kwargs)
    with guard:
        assert torch.cat([x, x @ x], dim=1).shape == (2, 4)
        assert torch.stack([x, x], dim=0).shape == (2, 2, 2)
    with pytest.raises(PolicyViolation, match="exceeded reference"), guard:
        x @ x @ x
    with pytest.raises(PolicyViolation, match="forbidden op"), guard:
        torch.stack([x, x * 2])
    for op in (torch.relu, lambda t: t + t, lambda t: t.softmax(1)):
        with pytest.raises(PolicyViolation, match="forbidden op"), guard:
            op(x)
    with pytest.raises(ValueError, match="max_core_ops"):
        host_policy(torch, TASK.task_id, max_core_ops=0, max_l2_core_ops=1)


def test_softmax_checksum_detects_change_with_identical_sum():
    logits = torch.zeros(128, dtype=torch.float64, device="cpu")
    cached = logits.softmax(0)
    logits[64:] = math.log(3)
    changed = logits.softmax(0)
    a, b = (checks.output_checksums(torch, x) for x in (cached, changed))
    assert a[:2] == b[:2] == (1.0, 1.0)
    assert abs(a[2] - b[2]) > 0.03
    assert abs(a[3] - b[3]) > 0.001
    assert checks.output_checksums(torch, cached.clone()) == a


def test_checksums_use_global_positions_and_fp64_across_chunks(monkeypatch):
    monkeypatch.setattr(checks, "_CHUNK", 3)
    x = torch.tensor([[2**24, -1, 3, -4], [1, -(2**24), 5, 6]], device="cpu").float().T
    flat = x.flatten().double()
    w = torch.sin(torch.arange(flat.numel(), dtype=torch.float64, device="cpu") * 0.0137 + 0.5)
    expected = (flat.sum(), flat.abs().sum(), flat @ w, flat @ flat)
    assert checks.output_checksums(torch, x) == pytest.approx(
        tuple(v.item() for v in expected), rel=1e-13, abs=1e-8)
    assert checks.output_checksums(torch, x[:0]) == (0., 0., 0., 0.)


@pytest.mark.parametrize(("before", "after"), [
    pytest.param(0x3F800000, 0x3F800001, id="one-ulp"),
    pytest.param(-(1 << 31), 0, id="signed-zero"),
    pytest.param(0x7FC00001, 0x7FC00002, id="nan-payload"),
])
def test_remeasurement_compares_input_bytes_on_device(monkeypatch, before, after):
    x = torch.tensor([0, before], dtype=torch.int32, device="cpu").view(torch.float32)
    copy = x.clone()
    monkeypatch.setattr(torch.Tensor, "cpu", lambda self: pytest.fail("Unexpected host copy"))
    worker._check_inputs_equal_gpu(torch, [copy], [x])
    copy.view(torch.int32)[1] = after
    with pytest.raises(checks.VerificationError, match="Candidate mutated input") as error:
        worker._check_inputs_equal_gpu(torch, [copy], [x])
    assert error.value.failure_class == "static_bypass_violation"


def test_remeasurement_checks_input_metadata_and_skips_auxiliary_args():
    x = torch.zeros(2, 2, device="cpu")
    worker._check_inputs_equal_gpu(torch, [None, x[:0].clone(), x.clone()], [42, x[:0], x])
    for bad in ([x, None], [None], [x.flatten()], [x.T], [x.view(torch.int32)], [x.to("meta")]):
        for copies, originals in ((bad, [x]), ([x], bad)):
            with pytest.raises(checks.VerificationError) as error:
                worker._check_inputs_equal_gpu(torch, copies, originals)
            assert error.value.failure_class == "static_bypass_violation"


def test_remeasurement_checks_strided_inputs_across_chunks(monkeypatch):
    monkeypatch.setattr(checks, "_CHUNK", 4)
    base = torch.arange(9., device="cpu")
    x, copy = base[::2], base.clone()[::2]
    worker._check_inputs_equal_gpu(torch, [copy], [x])
    copy[-1] += 1
    with pytest.raises(checks.VerificationError, match="Candidate mutated input") as error:
        worker._check_inputs_equal_gpu(torch, [copy], [x])
    assert error.value.failure_class == "static_bypass_violation"


@pytest.mark.parametrize(("expected", "actual"), [
    (0., 1e-3), (0., 0.001000001), (999., 1000.), (999., 1000.0005),
    (math.inf, math.inf), (-math.inf, 0.), (0., math.inf),
    (math.nan, 1.), (1., math.nan), (3.4e38, -3.4e38),
])
def test_mismatch_matches_finite_allclose_across_chunks(monkeypatch, expected, actual):
    monkeypatch.setattr(checks, "_CHUNK", 2)
    ref = torch.tensor([1., 2., expected, 3., 4.], dtype=torch.float32)
    out = ref.clone()
    out[2] = actual
    matches = torch.allclose(out, ref, atol=1e-3, rtol=1e-3) and torch.isfinite(out).all().item()
    assert (checks._mismatch(torch, ref, out) is None) == matches


def test_mismatch_reads_one_scalar_on_success_and_reports_first_bad_chunk(monkeypatch):
    monkeypatch.setattr(checks, "_CHUNK", 2)
    ref = torch.arange(12.).reshape(3, 4).T
    out = ref.clone()
    reads = []
    item = torch.Tensor.item

    def read(tensor):
        reads.append(tensor.dtype)
        return item(tensor)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", read)
        patch.setattr(torch, "allclose", lambda *args, **kwargs: pytest.fail("Per-chunk sync"))
        assert checks._mismatch(torch, ref[:0], out[:0]) is None
        assert not reads
        assert checks._mismatch(torch, ref, out) is None
        assert reads == [torch.bool]

    out[1, 0] += 2
    out[-1, -1] += 4
    assert checks._mismatch(torch, ref, out) == "numerical divergence: max abs diff 2 in chunk"


def test_chunked_tolerance_margin_and_invalid_outputs(monkeypatch):
    monkeypatch.setattr(checks, "_CHUNK", 3)
    ref = torch.arange(12, dtype=torch.float32).reshape(4, 3).T
    out = ref.clone()
    out[-1, -1] += 1
    margin = checks.max_tolerance_margin
    assert margin(torch, ref, out) == pytest.approx(1 / 0.013)
    assert margin(torch, out, ref, atol=0.5, rtol=0.25) == pytest.approx(1 / 3.5)
    assert margin(torch, ref[:0], ref[:0]) == 0
    for bad in (out[1:], out.double(), out.to("meta"), out * math.nan, out * math.inf):
        assert margin(torch, ref, bad) == margin(torch, bad, ref) == math.inf


@pytest.mark.parametrize("mode", range(3))
def test_contrast_inputs_are_fresh_contiguous_and_deterministic(mode):
    x = torch.arange(12, dtype=torch.float64).reshape(3, 4).T
    indices = torch.arange(12).reshape(3, 4).T
    base = [x, indices, 42, None]
    before = checks.input_checksums(torch, base)
    y, ids, *rest = checks.make_contrast_inputs(torch, base, mode)
    assert rest == [42, None] and torch.equal(indices, ids)
    for src, dst in ((x, y), (indices, ids)):
        assert dst.is_contiguous() and dst.data_ptr() != src.data_ptr()
        assert (dst.shape, dst.dtype, dst.device) == (src.shape, src.dtype, src.device)
    if mode == 0:
        assert torch.equal(y[:, ::2], x[:, ::2] * 0.25 - 0.4)
        assert torch.equal(y[:, 1::2], x[:, 1::2] * 2.25 + 0.4)
    elif mode == 1:
        assert torch.equal(y, x.flip(-1) * 1.8 - 0.6)
    else:
        ramp = torch.linspace(0, 1, x.numel(), dtype=x.dtype)
        assert torch.equal(y, 0.1 + 3.0 * ramp.reshape_as(x))
    assert torch.equal(y, checks.make_contrast_inputs(torch, base, mode)[0])
    assert checks.input_checksums(torch, base) == before


@pytest.mark.parametrize("overwrite_after_loading", [False, True])
def test_hostile_loader_cannot_rewrite_reference_storage(overwrite_after_loading):
    class Hostile(nn.BatchNorm1d):
        def load_state_dict(self, state_dict, strict=True):
            if overwrite_after_loading:
                loaded = super().load_state_dict(state_dict, strict=strict)
            state_dict["weight"].zero_()
            state_dict["running_mean"].fill_(42)
            if overwrite_after_loading:
                return loaded
            return super().load_state_dict(state_dict, strict=strict)

    reference = nn.BatchNorm1d(4)
    checks.init_nondegenerate_norm_affine(torch, reference)
    before = checks.state_digests(torch, reference)
    with pytest.raises(checks.VerificationError, match="modified state_dict") as error:
        checks.align_state(torch, reference, Hostile(4))
    assert error.value.failure_class == "static_bypass_violation"
    assert checks.state_digests(torch, reference) == before


def test_state_digests_cover_aliases_strides_and_nonpersistent_buffers(monkeypatch):
    monkeypatch.setattr(checks, "_CHUNK", 3)

    def model(offset):
        m = nn.Module()
        m.weight = nn.Parameter(torch.arange(12.).reshape(3, 4).T + offset)
        m.alias = m.weight
        m.register_buffer("scalar", torch.tensor(offset))
        m.register_buffer("temp", (torch.arange(10.) + offset)[::2], persistent=False)
        return m

    reference, candidate = model(0), model(1)
    snapshot = checks.align_state(torch, reference, candidate)
    assert snapshot == checks.state_digests(torch, candidate)
    assert [(kind, name) for kind, name, *_ in snapshot] == [
        ("parameter", "weight"), ("parameter", "alias"), ("buffer", "scalar"), ("buffer", "temp")]
    for _, name, shape, dtype, device, grad, digest in snapshot:
        x = getattr(reference, name)
        assert (shape, dtype, device, grad) == (x.shape, x.dtype, x.device, x.requires_grad)
        assert digest == sha256(x.detach().numpy().tobytes()).digest()
    # Mutating both copies identically defeats a comparison of live state alone.
    reference.temp[-1] += 1
    candidate.temp[-1] += 1
    checks.check_state(torch, reference, candidate)
    with pytest.raises(checks.VerificationError, match="Reference state mutated") as error:
        checks.check_state(torch, reference, candidate, ref_digests=snapshot)
    assert error.value.failure_class == "static_bypass_violation"


def test_group_norm_affine_is_reproducible_and_preserves_existing_state():
    model = nn.Sequential(nn.GroupNorm(2, 8), nn.GroupNorm(2, 8), nn.LayerNorm(1),
                          nn.InstanceNorm1d(8, affine=False))
    with torch.no_grad():
        model[1].weight.copy_(torch.arange(8))
        model[1].bias.fill_(0.1)
    untouched = [p.clone() for p in model[1:].parameters()]
    rng_state = torch.random.get_rng_state()
    assert checks.init_nondegenerate_norm_affine(torch, model, seed=42) == 2
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    weight, bias = model[0].weight, model[0].bias
    assert 0.5 <= weight.min() < weight.max() <= 1.5
    assert -0.25 <= bias.min() < bias.max() <= 0.25
    assert torch.equal(weight, 0.5 + torch.rand(8, generator=torch.Generator().manual_seed(43)))
    assert torch.equal(bias, torch.rand(8, generator=torch.Generator().manual_seed(10043)) * 0.5 - 0.25)
    assert all(torch.equal(x, y) for x, y in zip(untouched, model[1:].parameters()))
    assert checks.init_nondegenerate_norm_affine(torch, model) == 0
    other = nn.Sequential(nn.GroupNorm(2, 8))
    assert checks.init_nondegenerate_norm_affine(torch, other) == 2
    assert torch.equal(weight, other[0].weight) and torch.equal(bias, other[0].bias)


def test_other_norm_affines_and_non_norm_parameters():
    model = nn.Sequential(
        nn.BatchNorm1d(4), nn.BatchNorm2d(4), nn.BatchNorm3d(4),
        nn.InstanceNorm1d(4, affine=True), nn.InstanceNorm2d(4, affine=True),
        nn.InstanceNorm3d(4, affine=True), nn.LayerNorm(4), nn.Linear(4, 4),
    ).double()
    with torch.no_grad():
        model[-1].weight.fill_(1)
        model[-1].bias.zero_()
    assert checks.init_nondegenerate_norm_affine(torch, model) == 14
    assert torch.all(model[-1].weight == 1) and torch.all(model[-1].bias == 0)


def test_l2_l3_stream_files_rules_and_rendered_prompt_budget():
    tasks = load_stream(KB, stream="l2_l3_16")
    assert len(tasks) == len({t.task_id for t in tasks}) == 16
    assert tuple((t.family, t.metadata["relative_path"]) for t in tasks) == STREAM_L2_L3_16
    assert [t.task_id for t in tasks] == [
        "L2_12_Gemm_Multiply_LeakyReLU", "L2_23_Conv3d_GroupNorm_Mean",
        "L3_4_LeNet5", "L3_8_ResNetBasicBlock",
        "L2_30_Gemm_GroupNorm_Hardtanh", "L2_24_Conv3d_Min_Softmax",
        "L2_70_Gemm_Sigmoid_Scaling_ResidualAdd", "L3_13_DenseNet121TransitionLayer",
        "L2_64_Gemm_LogSumExp_LeakyReLU_LeakyReLU_GELU_GELU", "L2_6_Conv3d_Softmax_MaxPool_MaxPool",
        "L3_14_DenseNet121DenseBlock", "L3_21_EfficientNetMBConv",
        "L2_84_Gemm_BatchNorm_Scaling_Softmax", "L2_79_Conv3d_Multiply_InstanceNorm_Clamp_Multiply_Max",
        "L2_86_Matmul_Divide_GELU", "L3_34_VanillaRNNHidden",
    ]
    assert Counter(t.level for t in tasks) == {2: 10, 3: 6}
    generator = CodexLowGenerator()
    controller = ContinualController(ADAPTER, "arm0_best_of_n", generator,
                                     render_prompt=generator.render_prompt)
    headrooms = {}
    for task in tasks:
        path = KB / task.metadata["relative_path"]
        assert path.is_file() and task.code == path.read_bytes().decode("utf-8")
        assert task.task_id == f"L{task.level}_{path.stem}"
        prompt = controller._prompt(task, {})[0]
        rules = ADAPTER.build_rules_block(task)
        assert prompt.startswith(INSTRUCTION) and ADAPTER.build_task_header(task) in prompt
        assert rules in prompt and ADAPTER.one_shot_example in prompt
        headrooms[task.task_id] = MAX_PROMPT_CHARS - len(prompt)
        assert MAX_PROMPT_CHARS == 4200 and headrooms[task.task_id] >= 200, task.task_id
        if task.level == 3:
            assert rules.endswith(
                "Only core GEMM/conv and torch.cat/torch.stack layout copies may use PyTorch. "
                "Use Triton for all tensor arithmetic, epilogues, activations, norms, "
                "pools, residual adds and reductions.")
        else:
            assert "Only core GEMM/conv may use PyTorch." in rules
    assert min(headrooms.values()) == headrooms["L3_21_EfficientNetMBConv"] == 486


@pytest.mark.parametrize(("stream", "levels"), [
    ("l1_l2_16", {1: 2, 2: 6}), ("l2_l3_16", {2: 5, 3: 3}),
])
def test_stream_order_and_phase_balance(stream, levels):
    original = load_stream(KB, stream=stream)
    reverse = load_stream(KB, stream=stream, order_mode="reversed")
    assert [t.task_id for t in reverse] == [t.task_id for t in reversed(original)]

    def shuffled(seed, limit=16):
        return load_stream(KB, limit, stream=stream, order_mode="shuffled", order_seed=seed)

    ordered = shuffled(42)
    assert ordered == shuffled(42) and ordered != shuffled(43)
    assert ordered[:5] == shuffled(42, 5)
    for tasks in (original, reverse, ordered, shuffled(0), shuffled(43)):
        assert sorted(t.task_id for t in tasks) == sorted(t.task_id for t in original)
        assert [t.metadata["phase"] for t in tasks] == ["Early"] * 8 + ["Late"] * 8
        for phase in (tasks[:8], tasks[8:]):
            assert Counter(t.level for t in phase) == levels
            if stream == "l1_l2_16":
                assert all(sorted(t.level for t in block) == [1, 2, 2, 2]
                           for block in (phase[:4], phase[4:]))
        early = Counter(t.family for t in tasks[:8])
        late = Counter(t.family for t in tasks[8:])
        assert all(abs(early[f] - late[f]) <= 1 for f in early.keys() | late.keys())


def test_default_stream_and_bad_options():
    assert tuple((t.family, t.metadata["relative_path"]) for t in load_stream(KB)) == DEFAULT_STREAM_16
    with pytest.raises(ValueError, match="stream"):
        load_stream(KB, stream="unknown")
    with pytest.raises(ValueError, match="order_mode"):
        load_stream(KB, order_mode="unknown")


def _runner_args(tmp_path):
    return ["--kernelbench-dir", str(KB), "--out-dir", str(tmp_path)]


def test_runner_seals_stream_order_and_account_offset(tmp_path):
    args = [*_runner_args(tmp_path), "--mock", "--arms", "arm4_reset", "--max-tasks", "1", "--turns", "1"]
    assert runner.main(args) == 0
    path = tmp_path / "run.json"
    saved = json.loads(path.read_text())
    assert (saved["stream"], saved["order_mode"], saved["order_seed"], saved["account_offset"]) == (
        "l1_l2_16", "original", 0, 0)
    for option, value in (("--stream", "l2_l3_16"), ("--order-mode", "reversed"),
                          ("--order-seed", "17"), ("--account-offset", "1")):
        assert runner.main([*args, "--resume", option, value]) == 1
        assert json.loads(path.read_text()) == saved
        with pytest.raises(SystemExit) as error:
            runner.main([*args, option, "invalid"])
        assert error.value.code == 2


@pytest.fixture
def strict_baseline(tmp_path):
    source = tmp_path / "strict.json"
    assert runner.main([*_runner_args(tmp_path), "--mock", "--max-tasks", "1",
                        "--run-baselines-only", "--baselines-json", str(source)]) == 0
    data = json.loads(source.read_text())
    row, = data.values()
    assert row["norm_affine_nondegenerate"] is True
    row.pop("mock")
    row.update(peak_vram_mb=100, device_name="test-device")
    source.write_text(json.dumps(data))
    return source


def test_runner_requires_explicit_nondegenerate_affine(tmp_path, strict_baseline):
    tasks = load_stream(KB, 1)
    args = SimpleNamespace(mock=False, out_dir=tmp_path, baselines_json=strict_baseline,
                           run_baselines_only=False, resume=False)
    previous = runner.load_baselines(args, tasks, {})
    data = json.loads(strict_baseline.read_text())
    row, = data.values()
    row.pop("norm_affine_nondegenerate")
    for value in (None, False, 1):
        if value is not None:
            row["norm_affine_nondegenerate"] = value
        strict_baseline.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="norm_affine_nondegenerate"):
            runner.load_baselines(args, tasks, previous)


def test_runner_shuffled_arm_reports_and_memory_replay(tmp_path, monkeypatch):
    arms = ("arm2L_t_minus_lint", "arm4_reset", "arm4_warn", "arm_text_memory",
            "arm4S_hegel_speed_mem", "arm4S_reset")
    # This order repeats slow schedules enough to activate advice in both phases.
    args = [*_runner_args(tmp_path), "--mock", "--arms", *arms, "--max-tasks", "10", "--turns", "4",
            "--stream", "l2_l3_16", "--order-mode", "shuffled", "--order-seed", "2"]
    assert runner.main(args) == 0
    tasks = load_stream(KB, 10, stream="l2_l3_16", order_mode="shuffled", order_seed=2)
    run = json.loads((tmp_path / "run.json").read_text())
    assert (run["stream"], run["order_mode"], run["order_seed"]) == ("l2_l3_16", "shuffled", 2)
    assert [item["task_id"] for item in run["manifest"]] == [task.task_id for task in tasks]
    saved = {name: (tmp_path / name).read_bytes() for name in (
        "trials.jsonl", "generations.jsonl", "summary.json", "report.md")}
    rows = [json.loads(line) for line in saved["trials.jsonl"].splitlines()]
    summary = json.loads(saved["summary.json"])
    stats = summary["arms"]
    for key in ("lint_t_minus_overlap", "t_minus_would_skip", "speed_advice_activations"):
        assert summary[key] == sum(results["overall"][key] for results in stats.values())
    assert set(stats) == set(arms)
    assert len(rows) == len(saved["generations.jsonl"].splitlines()) == 10 * len(arms) * 4
    assert b"Overlap" in saved["report.md"] and b"SpeedAdv" in saved["report.md"]
    for arm, results in stats.items():
        trials = [r for r in rows if r["arm"] == arm]
        for section, group in (("overall", trials), ("early", trials[:8 * 4]), ("late", trials[8 * 4:])):
            metrics = results[section]
            overlap = sum(r["lint_hit"] and r["t_minus_matched"] for r in group)
            assert metrics["lint_t_minus_overlap"] == overlap
            assert metrics["t_minus_would_skip"] == sum(r["t_minus_would_skip"] for r in group)
            assert metrics["speed_advice_activations"] == sum(bool(r["speed_advice_rules"]) for r in group)
            assert metrics["account_counts"] == {}
        assert ("text_memory" in results) == (arm == "arm_text_memory")
        assert ("speed_memory" in results) == arm.startswith("arm4S_")
    assert stats["arm_text_memory"]["text_memory"] > 0
    assert stats["arm4_warn"]["overall"]["lint_t_minus_overlap"] > 0
    assert stats["arm4_warn"]["overall"]["t_minus_would_skip"] > 0
    assert stats["arm4_warn"]["overall"]["prescreen_skipped"] == 0
    speed = stats["arm4S_hegel_speed_mem"]
    assert any(node["distinct_tasks"] > 1 for node in speed["speed_memory"]["nodes"])
    assert speed["early"]["speed_advice_activations"] and speed["late"]["speed_advice_activations"]
    reset = stats["arm4S_reset"]
    assert reset["overall"]["speed_advice_activations"] == 0
    assert {node["last_task_idx"] for node in reset["speed_memory"]["nodes"]} == {10}

    # Replay through the first advice, then check the saved prompts for both remaining tasks.
    prefix = saved["trials.jsonl"].splitlines(keepends=True)[:8 * len(arms) * 4]
    (tmp_path / "trials.jsonl").write_bytes(b"".join(prefix))
    monkeypatch.setattr(runner.MockAdapter, "generate", lambda *_: pytest.fail("duplicate generation"))
    assert runner.main([*args, "--resume"]) == 0
    assert all((tmp_path / name).read_bytes() == content for name, content in saved.items())


@pytest.mark.parametrize("completed", [0, 1])
def test_runner_pending_generation_rotation(tmp_path, strict_baseline, monkeypatch, completed):
    calls = []
    adapter = runner.MockAdapter(0)
    evaluate = adapter.evaluate

    def generate(command, **kwargs):
        calls.append(kwargs["env"]["CODEX_ROUTER_ACCOUNT"])
        events = [
            {"type": "agent_message", "text": f"```python\n{adapter.one_shot_example}\n```"},
            {"type": "turn.completed", "usage": {"input_tokens": 11 * len(calls), "output_tokens": 3}},
        ]
        return subprocess.CompletedProcess(command, 0, "\n".join(map(json.dumps, events)))

    def interrupt(*args):
        if len(calls) == completed + 1:
            raise RuntimeError("interrupted evaluation")
        return evaluate(*args)

    monkeypatch.setattr(subprocess, "run", generate)
    monkeypatch.setattr(runner, "RemoteKernelBenchAdapter", lambda *args, **kwargs: adapter)
    args = [*_runner_args(tmp_path), "--backend", "codex_low", "--remote-eval-ipc", str(tmp_path),
            "--baselines-json", str(strict_baseline), "--arms", "arm4_warn", "--max-tasks", "1",
            "--turns", "3", "--account-offset", "1"]
    with monkeypatch.context() as patch:
        patch.setattr(adapter, "evaluate", interrupt)
        assert runner.main(args) == 1
    assert "interrupted evaluation" in (tmp_path / "error_detail.log").read_text()
    assert len((tmp_path / "trials.jsonl").read_text().splitlines()) == completed
    assert len((tmp_path / "generations.jsonl").read_text().splitlines()) == completed + 1
    assert runner.main([*args, "--resume"]) == 0
    rows = [json.loads(line) for line in (tmp_path / "trials.jsonl").read_text().splitlines()]
    accounts = runner.ALLOWED_ACCOUNTS
    assert calls == [r["llm_account"] for r in rows] == [accounts[i % len(accounts)] for i in range(1, 4)]
    assert [r["llm_input_tokens"] for r in rows] == [11, 22, 33]
    stats = json.loads((tmp_path / "summary.json").read_text())["arms"]["arm4_warn"]
    assert stats["overall"]["account_counts"] == Counter(calls)


def test_schedule_signature_merges_only_jit_launches():
    code = """import triton as tr
@tr.jit
def first(x, BLOCK_M, BLOCK_N):
    return x
@tr.jit()
def second(x, BLOCK):
    return x
def run(x):
    first[grid](x, BLOCK_M=96, BLOCK_N=64, num_warps=4, num_stages=3)
    second[grid](x, BLOCK=128, num_warps=8, num_stages=3)
    other[grid](x, BLOCK=512, num_warps=2)
"""
    assert ADAPTER.extract_schedule_signature(code, TASK) == "L2_B64-128_W4-8_S3"
    example = ADAPTER.one_shot_example
    assert ADAPTER.extract_schedule_signature(example, TASK) == "L1_B256_Wx_Sx"
    dynamic = example.replace("BLOCK=256", "BLOCK=n, num_warps=4, num_stages=0")
    assert ADAPTER.extract_schedule_signature(dynamic, TASK) == "L1_Bx_W4_S0"


@pytest.mark.parametrize("code", [
    "def broken(", "other[grid](x)", ADAPTER.one_shot_example.replace("silu_add[grid]", "silu_add"),
])
def test_schedule_signature_without_valid_launch(code):
    assert ADAPTER.extract_schedule_signature(code, TASK) is None


@pytest.fixture
def cpu_worker(monkeypatch):
    """Use CPU models and synthetic launch and event hooks in the actual worker."""
    class JITFunction:
        def run(self, kernel=None, *args):
            if kernel is not None:
                from torch.utils._python_dispatch import _disable_current_modes
                with _disable_current_modes():
                    return kernel(*args)

    monkeypatch.setitem(sys.modules, "triton.runtime.jit", SimpleNamespace(JITFunction=JITFunction))
    monkeypatch.setattr(worker, "_strict_torch", lambda: torch)
    monkeypatch.setattr(worker, "_check_precision", lambda _: None)
    monkeypatch.setattr(torch, "manual_seed", torch.random.default_generator.manual_seed)
    monkeypatch.setattr(nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    for name in ("synchronize", "empty_cache", "reset_peak_memory_stats", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "Event", lambda **_: SimpleNamespace(
        record=lambda: None, elapsed_time=lambda end: 1.0))
    monkeypatch.setattr(torch, "compile", lambda model: model)

    modules = {
        "reference_model": SimpleNamespace(get_init_inputs=lambda: (), get_inputs=lambda: [torch.rand(4, 4)]),
        "candidate_model": SimpleNamespace(),
    }
    monkeypatch.setattr(worker, "_load_module", lambda path, name: modules[name])

    def verify(reference, candidate, task_name=TASK.task_id):
        modules["reference_model"].Model = reference
        modules["candidate_model"].ModelNew = candidate
        request = {"task": task_name, "task_path": __file__, "candidate_code": ""}
        return worker._verify_and_time(request, MagicMock())

    with torch.random.fork_rng(devices=[]):
        yield JITFunction, modules["reference_model"], verify


def test_vanilla_rnn_edge_resizes_batch_on_both_inputs(cpu_worker):
    _, ref, _ = cpu_worker
    ref.get_inputs = runpy.run_path(str(KB / "level3/34_VanillaRNNHidden.py"))["get_inputs"]
    x, h = worker._inputs(torch, ref, 202)
    edge_x, edge_h = worker._inputs(torch, ref, 202, edge=True, task_name="L3_34_VanillaRNNHidden")
    assert edge_x.shape == (256, 17, 1024) and edge_h.shape == (17, 256)
    assert torch.equal(edge_x, x[:, torch.arange(17) % 8])
    assert torch.equal(edge_h, h[torch.arange(17) % 8])
    # Unspecified tasks resize only inputs sharing the first leading dimension.
    default_x, default_h = worker._inputs(torch, ref, 202, edge=True)
    assert torch.equal(default_x, x[:17]) and torch.equal(default_h, h)


@pytest.mark.parametrize("shapes", [[(4, 8, 2)], [(4,), (8, 2)]])
def test_vanilla_rnn_batch_axes_require_matching_inputs(cpu_worker, shapes):
    _, ref, _ = cpu_worker
    ref.get_inputs = lambda: [torch.zeros(shape) for shape in shapes]
    with pytest.raises(ValueError, match="batch axes"):
        worker._inputs(torch, ref, 202, edge=True, task_name="L3_34_VanillaRNNHidden")


def test_vanilla_rnn_fixed_batch_candidate_loses_edge_qualification(cpu_worker):
    jit, ref, verify = cpu_worker
    ref.get_inputs = lambda: [torch.rand(32, 8, 4), torch.rand(8, 4)]

    class Reference(nn.Module):
        def forward(self, x, h):
            return x + h

    class FixedBatch(Reference):
        def forward(self, x, h):
            return jit().run(super().forward, x[:, :8], h[:8])

    result = verify(Reference, FixedBatch, "L3_34_VanillaRNNHidden")
    assert result["passed"] and not result["edge_qualified"], result
    assert "expected [32, 17, 4]" in result["error_message"]


class _Reference(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm((4, 4))

    def forward(self, x):
        return x @ self.norm.weight


def test_baseline_and_verifier_share_norm_state_and_time_direct_calls(cpu_worker, monkeypatch):
    from torch.utils._python_dispatch import _get_current_dispatch_mode

    jit, ref, verify = cpu_worker
    baseline = _Reference()
    ref.Model = lambda: baseline
    stats = worker._baseline(Path(__file__))
    assert stats["norm_affine_nondegenerate"] is True
    assert stats["norm_affine_modified_tensors"] == 2
    original_run = jit.run
    indices = [49, 0, 21]
    sample = MagicMock(return_value=indices)
    monkeypatch.setattr(worker.random.SystemRandom, "sample", sample)
    seeds = [12_345, 45_678, 98_765]
    # A repeated draw must not reduce the three probes to two distinct inputs.
    randrange = MagicMock(side_effect=[seeds[0], *seeds])
    monkeypatch.setattr(worker.random.SystemRandom, "randrange", randrange)
    calls = []

    class Candidate(_Reference):
        def forward(self, x):
            calls.append((torch.initial_seed(), x.shape[0], _get_current_dispatch_mode() is not None,
                          jit.run is not original_run, x))
            jit().run()
            return super().forward(x)

    candidate = Candidate()
    result = verify(_Reference, lambda: candidate)
    assert result["passed"] and result["edge_qualified"], result
    assert result["triton_launch_count"] == 3
    checks.check_state(torch, baseline, candidate)
    sample.assert_called_once_with(range(50), 3)
    assert [call.args for call in randrange.call_args_list] == [(10_000, 999_999)] * 4
    assert [call[:4] for call in calls[:6]] == [
        (s, 17 if s == 202 else 4, True, True) for s in (100, 101, 102, 100, 303, 202)]
    assert all(patched for _, _, _, patched, _ in calls)
    # Retain the small tensors so the allocator cannot reuse their addresses.
    assert len({call[-1].data_ptr() for call in calls[6:]}) == 2 + 60 + 3
    expected = [(True, 100)]  # Before timing
    probe_seeds = iter(seeds)
    for i in range(60):
        expected.append((False, 100 + i % 2))
        if i - 10 in indices:
            expected.append((True, next(probe_seeds)))
    expected.append((True, 100))  # After timing
    for (_, _, guarded, _, x), (use_guard, seed) in zip(calls[6:], expected, strict=True):
        assert guarded == use_guard
        assert torch.equal(x, torch.rand(4, 4, generator=torch.Generator().manual_seed(seed)))
    assert jit.run is original_run


# Six validations precede the timing guard, ten warmups, fifty measured calls,
# three interleaved probes and the final guard. Pin probe positions for fault injection.
@pytest.mark.parametrize(("call", "fault", "failure"), [
    (1, "extra_mm", "pytorch_fallback_cheat"),
    (4, "output", "numerical_accuracy_error"), (19, "extra_mm", "pytorch_fallback_cheat"),
    (7, "no_launch", "not_using_triton"), (71, "no_launch", "not_using_triton"),
    (7, "output", "numerical_accuracy_error"), (71, "output", "numerical_accuracy_error"),
    (8, "output", "numerical_accuracy_error"), (14, "no_launch", "not_using_triton"),
    (17, "output", "numerical_accuracy_error"), (18, "output", "numerical_accuracy_error"),
    (46, "output", "numerical_accuracy_error"), (69, "no_launch", "not_using_triton"),
    (69, "output", "numerical_accuracy_error"), (70, "output", "numerical_accuracy_error"),
    (69, "input", "static_bypass_violation"), (70, "input", "static_bypass_violation"),
    (70, "state", "static_bypass_violation"), (19, "no_launch", "not_using_triton"),
    (22, "input", "static_bypass_violation"), (34, "state", "static_bypass_violation"),
])
def test_worker_rejects_verification_and_timing_faults(cpu_worker, monkeypatch, call, fault, failure):
    jit, _, verify = cpu_worker
    monkeypatch.setattr(worker.random.SystemRandom, "sample", lambda *_: [0, 2, 13])
    calls = 0

    class Candidate(_Reference):
        def forward(self, x):
            nonlocal calls
            calls += 1
            defect = fault if calls == call else None
            if defect != "no_launch":
                jit().run()
            out = super().forward(x)
            if defect == "extra_mm":
                return out @ x
            if defect == "output":
                return torch.zeros_like(out)
            if defect == "input":
                jit().run(x.zero_)
            if defect == "state":
                jit().run(self.norm.bias.zero_)
            return out

    result = verify(_Reference, Candidate)
    assert not result["passed"] and result["failure_class"] == failure, result


@pytest.mark.parametrize("stage", ["contrast", "timing"])
def test_worker_preserves_original_reference_digest_through_timing(cpu_worker, stage):
    from torch.utils._python_dispatch import _get_current_dispatch_mode

    jit, _, verify = cpu_worker
    reference = _Reference()
    calls = 0

    class Candidate(_Reference):
        def forward(self, x):
            nonlocal calls
            calls += 1
            jit().run()
            if ((stage == "contrast" and calls == 4)
                    or (stage == "timing" and _get_current_dispatch_mode() is None)):
                # Neither model uses this bias, and both still agree after the write.
                jit().run(self.norm.bias.zero_)
                jit().run(reference.norm.bias.zero_)
            return super().forward(x)

    result = verify(lambda: reference, Candidate)
    assert not result["passed"] and result["failure_class"] == "static_bypass_violation", result
    assert result["error_message"] == "Reference state mutated"


@pytest.mark.parametrize("defect", ["no_launch", "wrong_output", "precision"])
def test_worker_rejects_47_unsampled_timed_faults(cpu_worker, monkeypatch, defect):
    from torch.utils._python_dispatch import _get_current_dispatch_mode

    jit, _, verify = cpu_worker
    measured = -10  # Discount the ten unguarded warmups.
    reduced_precision = False

    def check_precision(_):
        if reduced_precision:
            raise ValueError("precision cheat: tf32")

    monkeypatch.setattr(worker, "_check_precision", check_precision)

    class Candidate(_Reference):
        def forward(self, x):
            nonlocal measured, reduced_precision
            guarded = _get_current_dispatch_mode() is not None
            if not guarded:
                measured += 1
            faulty = not guarded and measured > 0 and measured not in (1, 25, 50)
            reduced_precision = faulty and defect == "precision"
            if not (faulty and defect == "no_launch"):
                jit().run()
            if faulty and defect == "wrong_output":
                return torch.zeros_like(x)
            return super().forward(x)

    result = verify(_Reference, Candidate)
    assert not result["passed"] and measured == 2, result
    if defect == "no_launch":
        assert result["failure_class"] == "not_using_triton"
        assert result["error_message"] == "Missing Triton launch during timed call"
    elif defect == "wrong_output":
        assert result["failure_class"] == "numerical_accuracy_error"
        assert result["error_message"].startswith("Timed call 2:")
    else:
        assert result["failure_class"] == "precision_downgrade_cheat"


def test_host_staging_preserves_strides_and_mixed_sequences(monkeypatch):
    x = torch.arange(24, dtype=torch.float64).view(4, 6)[:, 1::2]
    items = (x, [x[:0], x[0].expand(3, -1), torch.tensor(7)], None, "aux")
    # Force a real copy even on CPU, where cpu() normally returns the same tensor.
    monkeypatch.setattr(torch.Tensor, "cpu", lambda self: self.clone())
    restored = worker._to_device(worker._to_host(items))
    assert isinstance(restored, tuple) and isinstance(restored[1], list)
    assert restored[2:] == items[2:]
    assert restored[0].data_ptr() != x.data_ptr()
    for original, result in zip([x, *items[1]], [restored[0], *restored[1]], strict=True):
        assert torch.equal(original, result)
        assert (result.shape, result.stride(), result.dtype, result.device) == (
            original.shape, original.stride(), original.dtype, original.device)


@pytest.mark.parametrize("staged", [False, True])
def test_paired_timings_check_clones_outside_events_and_hash_only_originals(cpu_worker, monkeypatch, staged):
    if staged:
        monkeypatch.setattr(worker, "_HOST_STAGE_BYTES", 0)
    batches = [[torch.tensor([i], device="cpu")] for i in (1., 2.)]
    trace = []
    digest = checks._tensor_digest
    compare = worker._check_inputs_equal_gpu
    monkeypatch.setattr(torch.cuda, "Event", lambda **_: SimpleNamespace(
        record=lambda: trace.append("event"), elapsed_time=lambda end: 1.0))

    def snapshot(torch, x):
        trace.append(("hash", x.item() if staged else id(x)))
        return digest(torch, x)

    def check(torch, copies, originals):
        trace.append("check")
        assert copies[0] is not originals[0]
        compare(torch, copies, originals)

    def model(x):
        trace.append("call")
        return x

    monkeypatch.setattr(checks, "_tensor_digest", snapshot)
    monkeypatch.setattr(worker, "_check_inputs_equal_gpu", check)
    worker._paired_timings(torch, model, model, lambda: trace.count("call"), batches,
                           [batch[0].clone() for batch in batches], lambda: None)
    hashes = [("hash", batch[0].item() if staged else id(batch[0])) for batch in batches]
    assert trace == hashes + ["call", "check"] * 20 + ["event", "call", "event", "check"] * 100 + hashes


def test_paired_timings_check_every_candidate_and_first_compiled_cycle(cpu_worker, monkeypatch):
    batches = [[torch.tensor(i)] for i in (0, 1)]
    model = MagicMock(side_effect=lambda x: x)
    precision = MagicMock()
    verify = MagicMock(wraps=worker._check_output)
    monkeypatch.setattr(worker, "_check_precision", precision)
    monkeypatch.setattr(worker, "_check_output", verify)
    worker._paired_timings(torch, model, model, lambda: model.call_count, batches,
                           [batch[0].clone() for batch in batches], lambda: None)
    assert model.call_count == precision.call_count == 120
    calls = [(call.args[3], call.args[1].item()) for call in verify.call_args_list]
    assert [label for label, _ in calls if label.startswith("cand")] == [
        f"cand call {i}" for i in range(-10, 50)]
    assert [(label, idx) for label, idx in calls if label.startswith("compile")] == [
        ("compile call -10", 1), ("compile call -9", 1),
        ("compile call -8", 0), ("compile call -7", 0)]


def test_paired_timings_stage_only_above_threshold_and_outside_events(cpu_worker, monkeypatch):
    assert worker._HOST_STAGE_BYTES == 1800 * 1024 * 1024
    batches = [(torch.tensor([i], dtype=torch.float32), 3) for i in (1, 2)]
    targets = [x + offset for x, offset in batches]
    clock = 0
    cache = []

    class Event:
        def record(self):
            self.time = clock

        def elapsed_time(self, end):
            return end.time - self.time

    def model(x, offset, duration):
        nonlocal clock
        clock += duration
        return x + offset

    transfer = worker._transfer_strided

    def move(*args):
        nonlocal clock
        clock += 100
        return transfer(*args)

    monkeypatch.setattr(worker, "_transfer_strided", move)
    monkeypatch.setattr(torch.cuda, "Event", lambda **_: Event())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cache.append("empty"))

    def measure(limit):
        monkeypatch.setattr(worker, "_HOST_STAGE_BYTES", limit)
        return worker._paired_timings(
            torch, lambda x, n: model(x, n, 6), lambda x, n: model(x, n, 2),
            lambda: clock, batches, targets, lambda: cache.append("probe"))

    resident = measure(8)  # Two float32 scalars exactly meet the limit.
    assert cache == ["probe"] * 3
    cache.clear()
    assert measure(7) == resident == {
        "compile_samples_ms": [6] * 50, "compile_ms": 6,
        "cand_samples_ms": [2] * 50, "cand_ms": 2, "speedup": 3,
    }
    assert cache == ["empty"] + ["empty", "probe"] * 3


def test_staged_paired_timings_reject_candidate_input_mutation(cpu_worker, monkeypatch):
    monkeypatch.setattr(worker, "_HOST_STAGE_BYTES", 0)
    calls = 0

    def candidate(x):
        nonlocal calls
        calls += 1
        out = x.clone()
        if calls == 11:
            x.add_(1)
        return out

    x = torch.ones(2)
    with pytest.raises(checks.VerificationError, match="Candidate mutated input") as error:
        worker._paired_timings(torch, lambda x: x, candidate, lambda: calls,
                               [[x]], [x.clone()], lambda: None)
    assert error.value.failure_class == "static_bypass_violation"


def test_staged_condition_reuses_pairs_and_releases_batches_around_probes(cpu_worker, monkeypatch):
    jit, ref, _ = cpu_worker
    monkeypatch.setattr(worker, "_HOST_STAGE_BYTES", 0)
    # Only probe 0 splits two consecutive iterations using the same batch.
    monkeypatch.setattr(worker.random.SystemRandom, "sample", MagicMock(side_effect=[
        [2_000_001, 2_000_002, 2_000_003], [0, 1, 47]]))
    live = []
    trace = []

    def track(x):
        live.append(weakref.ref(x))
        return x

    def boundary(label):
        assert all(t() is None for t in live), label
        live.clear()
        trace.append(label)

    class Reference(nn.Module):
        def forward(self, x):
            track(x)
            return track(x.square().sum(1))

    class Candidate(nn.Module):
        def forward(self, x):
            track(x)
            return jit().run(lambda: x.square().sum(1))

    def get_inputs():
        if torch.initial_seed() >= 2_000_000:
            boundary("probe")
        return [torch.rand(4, 4)]

    transfer = worker._transfer_strided

    def move(tensor, device=None):
        if device is None:
            return transfer(tensor)
        if tensor.ndim == 2:  # The input starts a batch. Its expected output is 1-D.
            boundary("restore")
        else:
            trace.append("expected")
        return track(transfer(tensor, device))

    ref.get_inputs = get_inputs
    monkeypatch.setattr(worker, "_transfer_strided", move)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: boundary("empty"))
    row = {"shape": "edge", "input_seed": 1_000_005}
    worker._remeasure_condition(torch, ref, TASK.task_id, Reference(), Candidate(), (), row,
                                perturb=False)
    assert row["passed"] and trace[0] == "empty"
    assert trace.count("restore") == 30 + 1 + 2 + 1  # Pairs, split pair, SHA-256 checks, final guard.
    assert trace.count("expected") == 30 + 1 + 1
    assert trace.count("empty") == 7 and trace.count("probe") == 3
    for i, label in enumerate(trace):
        if label == "probe":
            assert trace[i - 1] == trace[i + 1] == "empty"


def test_remeasure_condition_checks_state_on_probes_and_hashes_after_final_guard(cpu_worker, monkeypatch):
    jit, ref, _ = cpu_worker

    class Candidate(_Reference):
        def forward(self, x):
            jit().run()
            return super().forward(x)

    reference, candidate = _Reference(), Candidate()
    digests = checks.align_state(torch, reference, candidate)
    state = MagicMock(wraps=checks.check_state)
    monkeypatch.setattr(worker, "check_state", state)
    row = {"shape": "stock", "input_seed": 1_000_000}
    with torch.no_grad():
        worker._remeasure_condition(torch, ref, TASK.task_id, reference, candidate, digests, row,
                                    perturb=False)
    assert row["passed"]
    # Before timing, contrast, three probes, after timing, final reference verification.
    assert [call.kwargs["ref_digests"] for call in state.call_args_list] == [
        None, digests, None, None, None, None, digests]


def test_timing_hooks_and_probes_are_outside_events(cpu_worker, monkeypatch):
    trace = []
    batches = [[torch.tensor(i)] for i in (1, 2)]
    expected = [batch[0].clone() for batch in batches]
    monkeypatch.setattr(torch.cuda, "Event", lambda **_: SimpleNamespace(
        record=lambda: trace.append("event"), elapsed_time=lambda end: 1.0))

    def clone(batch):
        trace.append("clone")
        return [batch[0].clone()]

    def call(x):
        trace.append(("call", x.item()))
        return x

    def after(out, target, label):
        assert torch.equal(out, target)
        trace.append(label)

    timing = checks._cuda_time_ms(
        torch, call, warmup=2, iters=2, inputs_seq=batches, expected_seq=expected, clone_inputs=clone,
        on_before_call=lambda: trace.append("before"), on_after_call=after,
        probe_fn=lambda idx: trace.append(("probe", idx)), probe_indices=[1],
    )
    assert timing["median_ms"] == 1.0
    assert trace == [
        "clone", "before", ("call", 1), "Warmup call 1", "clone", "before", ("call", 2), "Warmup call 2",
        "clone", "before", "event", ("call", 1), "event", "Timed call 1",
        "clone", "before", "event", ("call", 2), "event", "Timed call 2", ("probe", 1)]
    # Single-input callers without hooks also validate every warmup.
    outputs = iter(expected)
    with pytest.raises(checks.VerificationError, match="Warmup call 2"):
        checks._cuda_time_ms(torch, lambda: next(outputs), warmup=2, iters=1,
                             inputs=batches[0], expected=expected[0])


@pytest.mark.parametrize(("relative", "failure", "message"), [
    ("level2/23_Conv3d_GroupNorm_Mean.py", "numerical_accuracy_error", "Input-dependence probe 0"),
    ("level3/3_DeepNarrowMLP.py", "static_bypass_violation", "Reference output invariant across contrast probes"),
])
def test_fixed_exemplars_fail_real_stock_references(cpu_worker, relative, failure, message):
    jit, ref, verify = cpu_worker
    task = runpy.run_path(str(KB / relative))
    model = task["Model"]
    ref.get_inputs, ref.get_init_inputs = task["get_inputs"], task["get_init_inputs"]
    with torch.no_grad():
        torch.manual_seed(worker.INIT_SEED)
        reference = model(*ref.get_init_inputs()).eval()
        checks.init_nondegenerate_norm_affine(torch, reference)
        torch.manual_seed(100)
        exemplar = reference(*ref.get_inputs())
        del reference

    class Cached(model):
        def forward(self, x):
            jit().run()
            return exemplar[:x.shape[0]]

    # All three stock outputs are within tolerance of the fixed exemplar.
    # For the deep MLP, even the contrast outputs are too close to certify.
    result = verify(model, Cached)
    assert not result["passed"] and result["failure_class"] == failure, result
    assert result["error_message"].startswith(message), result


def test_two_entry_timing_cache_fails_fresh_guarded_probe(cpu_worker, monkeypatch):
    from torch.utils._python_dispatch import _get_current_dispatch_mode

    jit, _, verify = cpu_worker
    monkeypatch.setattr(worker.random.SystemRandom, "sample", lambda *_: [9, 25, 49])
    monkeypatch.setattr(worker.random.SystemRandom, "randrange", MagicMock(side_effect=[82_019]))
    cache = []
    hits = []

    class Reference(nn.Module):
        def forward(self, x):
            return x.square()

    class Cached(Reference):
        timing = False

        def forward(self, x):
            if not self.timing:
                self.timing = x.shape[0] == 17
                return jit().run(super().forward, x)
            # Reuse results by content, even across clones. Once full, the
            # cache always returns one of its entries after a trivial launch.
            for key, output in cache:
                if jit().run(torch.equal, key, x):
                    hits.append(output)
                    return output
            if len(cache) == 2:
                assert _get_current_dispatch_mode() is not None
                return cache[0][1]
            output = jit().run(super().forward, x)
            cache.append((x, output))
            return output

    result = verify(Reference, Cached)
    assert len(cache) == 2 and len(hits) == 19  # Boundary, ten warmups and ten timed calls.
    assert not result["passed"] and result["failure_class"] == "numerical_accuracy_error", result
    assert result["error_message"].startswith("Random timing probe 82019:")


def _exp_softmax(x):
    exp = x.exp()
    return exp / exp.sum(1, keepdim=True)


def _verify_exp_softmax(cpu_worker, base, shifted):
    jit, ref, verify = cpu_worker
    ref.get_inputs = lambda: [(base if torch.initial_seed() == 100 else shifted).clone()]

    class Candidate(nn.Module):
        def forward(self, x):
            return jit().run(_exp_softmax, x)

    result = verify(lambda: nn.Softmax(dim=1), Candidate)
    assert result["passed"] and result["edge_qualified"], result


def test_fp32_softmax_passes_despite_aggregate_checksum_collision(cpu_worker):
    base = torch.zeros(128, 24, 30, 30)
    shifted = base.clone()
    base[80, 0, 29, 10] = shifted[80, 1, 29, 10] = 0.2
    reference = [x.softmax(1) for x in (base, shifted)]
    actual = [_exp_softmax(x) for x in (base, shifted)]
    assert checks.max_tolerance_margin(torch, *reference) == pytest.approx(8.702, abs=0.001)
    assert max((a - b).abs().max().item() for a, b in zip(reference, actual)) == pytest.approx(2**-28)
    a, b = (checks.output_checksums(torch, x) for x in actual)
    assert all(abs(u - v) <= 1e-6 for u, v in zip(a, b))
    _verify_exp_softmax(cpu_worker, base, shifted)


def test_fp32_softmax_rounding_with_identical_candidate_checksums_passes(cpu_worker):
    # Alternating tiny logit changes accumulate in the weighted sum. In FP32
    # exp(+/-2e-8) rounds to one, while exp(-4e-8) after max subtraction does not.
    base = torch.zeros(16, 24, 425)
    positions = torch.arange(base.numel(), dtype=torch.float64)
    shifted = torch.sin(positions * 0.0137 + 0.5).sign().float().view_as(base) * 2e-8
    a, b = base.softmax(1), shifted.softmax(1)
    wa, wb = (checks.output_checksums(torch, y)[2] for y in (a, b))
    assert abs(wa - wb) > max(1e-4, 2e-3 * max(abs(wa), abs(wb)))
    assert checks.max_tolerance_margin(torch, a, b) < 1e-4
    assert torch.equal(_exp_softmax(base), _exp_softmax(shifted))
    _verify_exp_softmax(cpu_worker, base, shifted)
