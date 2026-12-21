"""Validation of trainer summaries and paired precision reports."""

import json

import pytest

from hegel_o2o import _g1_bridge
from hegel_o2o._g1_curves import precision_bridge, training_curves


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.parametrize("summary", [
    {}, {"loss_curve": None}, {"loss_curve": []}, {"loss_curve": [1.0, None]},
    {"loss_curve": "loss"}, {"loss_curve": [True]}, {"steps": 2, "loss_curve": [1.0]},
])
def test_sft_requires_loss_observations(tmp_path, summary):
    with pytest.raises(ValueError, match="loss_curve"):
        training_curves(sft_summary=_write(tmp_path / "sft.json", summary))


@pytest.mark.parametrize("summary", [
    {}, {"history": None}, {"history": []}, {"history": {"step": 1}},
    {"history": [{"step": 1}, None]}, {"history": [{}]},
    {"steps": 2, "history": [{"step": 1}]},
    {"steps": 2, "history": [{"step": 1}, {"step": 1}]},
    {"history": [{"step": 0}, {"step": 2}]},
    {"steps": 1, "overflow_count": 1, "history": [{"step": 1}]},
    {"history": [{"step": 1, "max_abs_sampling_replay_logprob_diff": "missing"}]},
])
def test_rloo_requires_history_rows(tmp_path, summary):
    with pytest.raises(ValueError, match="history"):
        training_curves(rloo_summary=_write(tmp_path / "rloo.json", summary))


def test_optional_rloo_metrics_keep_their_attempt_positions(tmp_path):
    history = [{"step": 0, "updated": False}, {"step": 1, "updated": True, "sampled_kl": 0.2}]
    curves = training_curves(rloo_summary=_write(tmp_path / "rloo.json", {"history": history}))
    assert curves["rloo"]["sampled_kl"] == [None, 0.2]
    assert curves["rloo"]["replay_drift_observations"] == 0


def _bridge_report(path, dtype, **fields):
    report = dict(dtype=dtype, profile={}, digests={}, updates=[], overflow_count=0)
    report.update(fields)
    return _write(path, report)


@pytest.mark.parametrize("side", ["fp16", "bf16"])
@pytest.mark.parametrize("field", ["dtype", "profile", "digests", "updates", "overflow_count"])
def test_missing_bridge_field_rejected_before_comparison(tmp_path, monkeypatch, side, field):
    paths = {name: _bridge_report(tmp_path / f"{name}.json", name) for name in ("fp16", "bf16")}
    report = json.loads(paths[side].read_text())
    del report[field]
    _write(paths[side], report)
    monkeypatch.setattr(_g1_bridge, "compare_precision_bridges", lambda *_: pytest.fail("compared invalid reports"))
    with pytest.raises(ValueError, match=f"{side.upper()}.*{field}"):
        precision_bridge(paths["fp16"], paths["bf16"])


@pytest.mark.parametrize("field,value", [
    ("updates", {}), ("updates", [None]), ("profile", []), ("digests", None),
    ("overflow_count", True), ("memory", [None]),
])
def test_malformed_bridge_fields_raise_value_error(tmp_path, field, value):
    fp16 = _bridge_report(tmp_path / "fp16.json", "fp16", **{field: value})
    bf16 = _bridge_report(tmp_path / "bf16.json", "bf16")
    with pytest.raises(ValueError, match=f"FP16.*{field}"):
        precision_bridge(fp16, bf16)


def test_bridge_accepts_null_grad_norm_but_rejects_missing_norm_or_bad_logprobs(tmp_path):
    trajectory = dict(group=0, sibling=0, parent_id="parent", tokens_sha256="tokens", advantage=1.,
                      kl=.1, loss=.5, actor_logprobs=[-.5], post_update_probe_logprobs=[-.6])
    update = dict(overflow=True, grad_norm=None, param_delta_l2=0., param_delta_max=0.,
                  rloo_loss=.5, trajectories=[trajectory])
    fp16 = _bridge_report(tmp_path / "fp16.json", "fp16", updates=[update], overflow_count=1)
    bf16 = _bridge_report(tmp_path / "bf16.json", "bf16", updates=[update], overflow_count=1)
    assert precision_bridge(fp16, bf16)["comparison"]["unavailable_grad_norm_steps"] == 1

    del update["grad_norm"]
    with pytest.raises(ValueError, match=r"BF16.*updates\[0\]\.grad_norm"):
        precision_bridge(fp16, _bridge_report(bf16, "bf16", updates=[update], overflow_count=1))
    update["grad_norm"] = None
    trajectory["actor_logprobs"] = [None]
    with pytest.raises(ValueError, match=r"BF16.*trajectories\[0\]\.actor_logprobs"):
        precision_bridge(fp16, _bridge_report(bf16, "bf16", updates=[update], overflow_count=1))


@pytest.mark.parametrize("fp16,bf16", [
    ("float16", "float16"), ("bfloat16", "bfloat16"), ("fp16", "torch.float16"),
    ("bfloat16", "float16"), ("float32", "bfloat16"), ("float16", None),
])
def test_precision_bridge_rejects_invalid_pair(tmp_path, fp16, bf16):
    first = _bridge_report(tmp_path / "first.json", fp16)
    second = _bridge_report(tmp_path / "second.json", bf16)
    message = "Precision bridge comparison requires one float16 and one bfloat16 report"
    with pytest.raises(ValueError, match=f"^{message}$"):
        precision_bridge(first, second)


@pytest.mark.parametrize("fp16,bf16", [("float16", "bfloat16"), ("torch.float16", "torch.bfloat16")])
def test_precision_bridge_accepts_trainer_dtypes(tmp_path, fp16, bf16):
    result = precision_bridge(_bridge_report(tmp_path / "first.json", fp16),
                              _bridge_report(tmp_path / "second.json", bf16))
    assert result["fp16"]["dtype"] == fp16
    assert result["bf16"]["dtype"] == bf16
