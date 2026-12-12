import json

import pytest

from ha_hegel_b2 import checkpoint, paired, pair_replay, runner


def test_regenerate_and_recover():
    report = pair_replay.run()
    assert (report["changed_first"], report["identical_first"]) == (12, 8)
    assert report["matched_later"] == 60 and report["largest_addition"] <= 64
    assert report["interruptions"] == 160 and not report["model_calls"]


def test_frozen_manifest(monkeypatch, tmp_path):
    rows, manifest = paired.load()
    assert checkpoint.digest(rows[6]) == "064c9cfe3a79121e0e5685021b65d2d3d89fb52f7e668550f6630bd40503bc97"
    for exposed, count in [(True, 6), (False, 4)]:
        group = [t for t in manifest["targets"] if bool(t["line"]) == exposed]
        for arm in paired.ARMS:
            assert sum(t["order"][0] == arm for t in group) == count
    manifest["targets"][0]["order"].reverse()
    monkeypatch.setattr(paired, "MANIFEST", tmp_path/"test.json")
    checkpoint.write_json(paired.MANIFEST, manifest)
    with pytest.raises(ValueError, match="design"):
        paired.load()


@pytest.mark.parametrize("args", [dict(n_theorems=19), dict(turns=5), dict(turns=3),
                                  dict(arms=("ha_hegel",)), dict(effort="low")])
def test_fixed_protocol(args, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "validate_cli_pin", lambda *a: pytest.fail())
    with pytest.raises(ValueError, match="Frozen"):
        runner.run_experiment(out_dir=tmp_path, paired_panel=True, mode="live", **args)
    with pytest.raises(ValueError, match="distinct"):
        runner.run_experiment(out_dir=tmp_path, arms=paired.ARMS)


def test_gate_before_cli(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "validate_cli_pin", lambda *a: pytest.fail())
    results = iter(["abc", "", json.dumps(dict(head_sha="old", ok=True, allowed=True,
                                                has_head_tier1_audit=True))])
    monkeypatch.setattr(paired.subprocess, "check_output", lambda *a, **kw: next(results))
    with pytest.raises(ValueError, match="post-build"):
        runner.run_experiment(out_dir=tmp_path, paired_panel=True, mode="live")


def test_no_cross_arm_state_or_pending_retry(monkeypatch, tmp_path):
    monkeypatch.setattr(paired, "require_review", lambda: "fixture")
    monkeypatch.setattr(runner, "validate_cli_pin", lambda *a: None)
    monkeypatch.setattr(runner, "record_theorem_outcome", lambda *a: pytest.fail())
    monkeypatch.setattr(runner, "verify_proof", lambda *a: runner.LeanVerifyResult(True, False, [], 0, ""))
    calls = []

    def respond(prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 3:
            raise TimeoutError()
        return runner.LLMResponse("rfl", dict.fromkeys(runner.USAGE_KEYS, 0), 0.0)

    monkeypatch.setattr(runner, "live_response", respond)
    params = dict(out_dir=tmp_path, paired_panel=True, mode="live")
    with pytest.raises(TimeoutError):
        runner.run_experiment(**params)
    with pytest.raises(ValueError, match="Interrupted"):
        runner.run_experiment(**params)
    assert len(calls) == 3 and calls[1] == calls[0] + paired.load()[1]["targets"][0]["line"]
