"""Offline Stage 1 controls. No test dispatches a live proposer."""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
import json
from pathlib import Path
from statistics import fmean
import subprocess
import sys
from threading import Barrier

import numpy as np
import pytest

from hegel_machine.cognition import m13_policy_fit as fitting
from hegel_machine.cognition.m13_contracts import AssetRetentionStatus as Status, DecoderContract
from hegel_machine.cognition.m13_credit import AssetKey, EconomicEntry, M13CreditLedger, StructuralBits
from hegel_machine.cognition.m13_policy_fit import EmpiricalPolicyFitter, TransitionRecord
from hegel_machine.cognition.m13_transport import M13TransportRegistry, ResponseSignature
import m13_llm_bridge as llm
import m13_pilot_arms as pilot
from m13_pilot_arms import ARMS, METRICS, P, Q, STREAMS, Agent, Stream
import run_m13_stage1_pilot as runner


def test_existing_credit_asset_snapshot_is_not_a_live_alias():
    ledger = M13CreditLedger()
    key = AssetKey("fit", 1, "inst_1", 1)
    ledger.register_asset(key, StructuralBits(0, 5, 8), built_at=1, build_cost=0.2)
    snapshot = ledger.structural_snapshot()
    ledger.record_gain(key, step=2, delta_g=3)
    ledger.retention(key, t=2, valid=False)
    event = EconomicEntry("trial", "local", c_probe=0.06, c_llm=0.2, llm_calls=1)
    ledger.record(event)
    ledger.restore_structure(snapshot)
    assert ledger.events == (event,)
    assert ledger.lifecycle_value(key, 2) == -0.2
    assert ledger.retention(key, t=2, forecast=[(1, 1)]) == Status.PROVISIONAL


def test_prompt_projection_all_arms_and_real_public_fit_retrieval(monkeypatch):
    bridge = llm.Bridge(mock=True, limit=232)
    prompts, secrets = {}, set()
    propose = bridge.propose
    original_start = pilot.LinearChannelInstrument._start

    def capture_world(instrument, channels):
        original_start(instrument, channels)
        secrets.update([repr(instrument._gain), repr(instrument._offset)])

    def capture(key, prompt):
        prompts[key] = prompt
        return propose(key, prompt)

    monkeypatch.setattr(pilot.LinearChannelInstrument, "_start", capture_world)
    monkeypatch.setattr(bridge, "propose", capture)
    for name in STREAMS:
        for arm in ARMS:
            pilot.run_arm(name, arm, bridge)
            assert prompts[f"{name}_{arm}_1"] == prompts[f"{name}_{'F_01' if arm.endswith('1') else 'F_00'}_1"]
        for i, (handle, _) in enumerate(Stream(name).sources, 1):
            assert f"{name}_F_01_{i}" in prompts
            if handle == "inst_1":
                assert f"{name}_G_11_{i}" not in prompts
            else:
                assert prompts[f"{name}_F_01_{i}"] == prompts[f"{name}_G_11_{i}"]
        target = prompts[f"{name}_F_01_4v"]
        assert target == prompts[f"{name}_F_01_4b"] == prompts[f"{name}_G_11_deleted"]
        data = json.loads(target)
        assert len(data["archive"]) == 3
        lens, = [r for r in data["archive"] if r["instrument_handle"] == "inst_1"]
        policy, = [r for r in data["archive"] if r["control_sig"] == data["control_sig"]]
        assert lens["fit"] and lens["decoder"] and lens["probe"] == [0, 1] and policy["policy"]
        proposed = llm.mock_proposal(target)
        assert proposed["decoder"] == lens["decoder"] and proposed["policy"] == policy["policy"]

    assert len(prompts) == 120 and len(secrets) > 100
    for prompt in prompts.values():
        assert len(prompt.encode()) < llm.INPUT_CAP
        assert json.loads(prompt).keys() == {"instrument_handle", "control_sig", "can_measure", "task", "archive"}
        assert all(secret not in prompt for secret in secrets)
        guidance = ("Keep score expressions concise; when can_measure is true you may still choose "
                    "passive [], [], null if the 0.06/episode read cost outweighs the expected gain.")
        assert guidance in prompt
        audited = prompt.replace(guidance, "", 1).lower()
        assert all(s not in audited for s in (
            "offset", "gain", "hidden", "fault", "broken", "polarity", "reset_id", "calibration_version",
            "oracle", "ground_truth", "simulator", "raw.x - raw.y", "h2d_dev", "_state", "_rng",
        ))


def test_extra_prompt_field_rejected_before_dispatch(monkeypatch):
    stream, bridge = Stream(STREAMS[0]), llm.Bridge(mock=True, limit=1)
    original = pilot.public_prompt
    monkeypatch.setattr(pilot, "public_prompt", lambda *args: json.dumps(
        dict(json.loads(original(*args)), private_data="unexpected")))
    row = Agent("G_11").run_round(stream.initial, stream.world(stream.initial), bridge, "reject")
    assert row["status"] == "leakage" and not bridge.attempts and not row["utility_valid"]


@pytest.mark.parametrize("bad", [
    {"probe": [0, 0]}, {"probe": [False, True]}, {"references": [1, 1]},
    {"references": [0, float("nan")]}, {"decoder": "raw.x / raw._gain"},
    {"decoder": "__import__('os')"}, {"decoder": "decoder_99"}, {"gain": 42},
    {"policy": {"0": "public.hidden_split", "1": "1"}},
    {"policy": {"0": "1 # private", "1": "1"}},
    {"decoder": "raw.x - raw.y # comment"}, {"decoder": "raw.x - raw.y + π"},
])
def test_unsafe_or_incoherent_proposals_cannot_run(bad):
    prompt = pilot.public_prompt("inst_0", P, True, [])
    good = llm.mock_proposal(prompt)
    with pytest.raises(ValueError):
        pilot.compile_proposal(good | bad, "inst_0", P, True, [])
    with pytest.raises(ValueError):
        pilot.compile_proposal(good, "inst_0", P, False, [])


@pytest.mark.parametrize("arm", ARMS)
def test_shared_expression_grammar_and_short_circuiting(arm):
    active = Agent(arm).active
    prompt = pilot.public_prompt("inst_0", P, active, [])
    assert "Output raw JSON only (no markdown fences)." in prompt
    proposal = llm.mock_proposal(prompt)
    proposal["policy"] = {
        "0": "min(2, max(1, public.total)) if not (public.step > 0) else 1 / public.step",
        "1": "3 if (public.step == 0 or 1 / public.step > 2) and not False else -1",
    }
    if active:
        proposal["decoder"] = "max(-1, min(1, raw.x - raw.y)) if cal.slope != 0 else 1 / 0"
    program = pilot.compile_proposal(proposal, "inst_0", P, active, [])
    if active:
        decoder = program.calibrated(ResponseSignature(1, 0), 1).decoder
        assert decoder.decode({}, {"x": 1, "y": 0.5}) == (0.5, 0, True)
    values = {"balance": 0}
    for step, expected in [(0, (1.5, 3)), (2, (0.5, -1))]:
        scores = program.policy.action_scores(dict(step=step, total=1.5), values, values)
        assert scores == dict(zip("01", expected))


@pytest.mark.parametrize("expr", [
    "1 if True else open('x')", "False and (lambda: 0)()", "True or [x for x in []]",
    "min(1, public.total.__class__)", "max(1, public._secret)", "max(1, 2, 3)",
    "min(1)", "max(1, x=2)", "min(1, 1e999)", "+".join(["1"] * 87),
])
def test_unsafe_syntax_rejected_even_in_dead_branches(expr):
    proposal = llm.mock_proposal(pilot.public_prompt("inst_0", Q, False, []))
    proposal["policy"]["0"] = expr
    with pytest.raises(ValueError):
        pilot.compile_proposal(proposal, "inst_0", Q, False, [])


@pytest.mark.parametrize("arm", ARMS)
def test_shared_expression_size_boundaries(arm):
    active = Agent(arm).active
    proposal = llm.mock_proposal(pilot.public_prompt("inst_0", Q, active, []))
    # 86 constants, 85 binary expressions and 85 addition operators.
    limit = "+".join(["1"] * 86).ljust(1024)
    proposal["policy"] = {"0": limit, "1": "0"}
    policy = pilot.compile_proposal(proposal, "inst_0", Q, active, []).policy
    values = {"balance": 0}
    assert policy.action_scores({}, values, values)["0"] == 86
    for oversized in (limit + " ", "+".join(["1"] * 87)):
        proposal["policy"]["0"] = oversized
        with pytest.raises(ValueError):
            pilot.compile_proposal(proposal, "inst_0", Q, active, [])
        with pytest.raises(ValueError):
            replace(policy, action_evaluator=proposal["policy"])


def test_boolean_score_and_arithmetic_preserve_strict_contract_numbers():
    proposal = llm.mock_proposal(pilot.public_prompt("inst_0", Q, True, []))
    proposal["policy"] = {
        "0": "(z.balance < 0) if public.step == 0 else 0",
        "1": "min(1, max(0, not (z.balance >= 0)))",
    }
    program = pilot.compile_proposal(proposal, "inst_0", Q, True, [])
    for step, balance, expected in [(0, -0.5, 1.0), (0, 0.5, 0.0), (1, -0.5, 0.0)]:
        scores = program.policy.action_scores({"step": step}, {"balance": balance}, {"balance": 0})
        assert type(scores["0"]) is float and scores["0"] == expected
        assert scores["1"] == float(balance < 0)
    arithmetic = replace(program.policy, action_evaluator={
        "0": "abs(-(1 < 2)) + (+(1 > 2) - (2 == 2)) * (1 or 0) / (not False)",
        "1": "(1 < 2 and 2 < 3) or 3 < 2",
    })
    assert arithmetic.action_scores({}, {"balance": 0}, {"balance": 0}) == {"0": 0.0, "1": 1.0}
    with pytest.raises(ValueError):
        replace(program.policy, parameters={"scale": True})
    with pytest.raises(ValueError):
        replace(program.decoder, calibration_params={"slope": False})
    with pytest.raises(ValueError):
        program.policy.action_scores({"step": False}, {"balance": 0}, {"balance": 0})


def test_numeric_guards_and_ast_limit():
    proposal = llm.mock_proposal(pilot.public_prompt("inst_0", Q, False, []))
    proposal["policy"] = {"0": "+".join(["1"] * 32), "1": "1 if 0 and 1 / 0 else 2"}
    policy = pilot.compile_proposal(proposal, "inst_0", Q, False, []).policy
    assert policy.action_scores({}, {}, {}) == {"0": 32, "1": 2}
    for bad in ("min(0, 1e308 * 1e308)", "min(2, public.total)"):
        proposal["policy"]["1"] = bad
        policy = pilot.compile_proposal(proposal, "inst_0", Q, False, []).policy
        with pytest.raises(ValueError):
            policy.action_scores({"total": float("nan")}, {}, {})


def test_storage_overlap_is_not_fault_evidence():
    for total in (1, 1.25):
        for z in (-0.5, 0.5):
            assert pilot.reward_check(P, z, 0, total, 1 - total * 0.116) is None
    assert pilot.reward_check(P, 0.5, 0, 0.75, 1 - 0.75 * 0.116)
    assert not pilot.reward_check(P, -0.5, 0, 0.75, 1 - 0.75 * 0.116)
    assert pilot.reward_check(Q, -0.5, 0, 0, 0.25)
    assert not pilot.reward_check(Q, 0.5, 0, 0, 0.25)


@pytest.mark.parametrize("arm", ["F_01", "G_11"])
@pytest.mark.parametrize("factor,reason,reads", [(-1, "reward", [2, 4, 2]), (2, "magnitude", [4, 2, 2])])
def test_exact_reuse_still_refits_on_contradiction(arm, factor, reason, reads):
    agent, stream, bridge = Agent(arm), Stream("h2d_dev_05"), llm.Bridge(mock=True, limit=1)
    pair = stream.initial  # Queue feedback distinguishes polarity unambiguously.
    agent.run_round(pair, stream.world(pair), bridge, "first")
    stream.gains[pair[0]] *= factor
    row = agent.run_round(pair, stream.world(pair), bridge, "return")
    assert row["route"] == "exact" and row["N_LLM"] == 0
    assert row["utility_valid"] and row["repairs"] == [reason] and row["calibration_version"] == 2
    assert [ep["N_read"] for ep in row["episodes"]] == reads


@pytest.mark.parametrize("arm", ["F_01", "G_11"])
@pytest.mark.parametrize("name,initial_check,factor,checks", [
    ("h2d_dev_01", None, 2, [None, "magnitude", None]),
    ("h2d_dev_05", True, -1, [None, None, "reward"]),
])
def test_exact_reuse_rechecks_later_episodes(arm, name, initial_check, factor, checks, monkeypatch):
    agent, stream, bridge = Agent(arm), Stream(name), llm.Bridge(mock=True, limit=1)
    pair = stream.initial
    agent.run_round(pair, stream.world(pair), bridge, "first")
    env, instrument = stream.world(pair)
    reset = env.reset

    def delayed_fault():
        instrument._gain = factor * stream.gains[pair[0]]
        return reset()

    monkeypatch.setattr(env, "reset", delayed_fault)
    row = agent.run_round(pair, (env, instrument), bridge, "return")
    assert row["route"] == "exact" and row["utility_valid"] and row["calibration_version"] == 2
    assert row["episodes"][0]["consistent"] is initial_check
    assert [ep["reference_check"] for ep in row["episodes"]] == checks


def test_dev_02_guarded_decoder_crosses_with_unguarded_policy_source(monkeypatch):
    mock = llm.mock_proposal
    plain = "(raw.x - raw.y) / cal.slope"
    guarded = plain + " if abs(cal.slope) > 0.000001 else 0"

    def propose(prompt):
        decoder = guarded if json.loads(prompt)["control_sig"] == P else plain
        return mock(prompt) | {"decoder": decoder}

    monkeypatch.setattr(llm, "mock_proposal", propose)
    agent, stream, bridge = Agent("G_11"), Stream("h2d_dev_02"), llm.Bridge(mock=True, limit=2)
    for i, pair in enumerate(stream.sources):
        agent.run_round(pair, stream.world(pair), bridge, f"source_{i}")
    _, policy_source, instrument_source = [r.program for r in agent.archive]
    assert instrument_source.decoder.ast_expr["z_hat"] == guarded
    assert policy_source.decoder.ast_expr["z_hat"] == plain
    row = agent.run_round(stream.target, stream.world(stream.target), bridge, "target")
    assert row["route"] == "crossed" and row["N_LLM"] == 0 and row["utility_valid"]
    assert row["edge_actions"] == 9 and row["policy_id"] == policy_source.policy.policy_id
    assert agent.archive[-1].program.decoder == instrument_source.decoder


@pytest.mark.parametrize("name", STREAMS)
def test_counterbalancing_and_actual_matched_world_draws(name):
    stream = Stream(name)
    i = STREAMS.index(name) + 1
    base, target = (P, Q) if i <= 4 else (Q, P)
    rest = [("inst_1", base), ("inst_0", target)]
    assert stream.sources == [("inst_0", base)] + (rest if i % 2 else rest[::-1])
    assert stream.target == ("inst_1", target)
    assert all(0.7 <= abs(x) <= 2.3 for x in stream.gains.values())
    assert len(set(stream.gains.values())) == 2
    for pair in stream.sources:
        stream.world(pair)
    before = stream.rng.getstate()
    valid, broken = deepcopy(stream), deepcopy(stream)
    offsets = set()
    for pair in (stream.target, stream.initial):
        v, a = valid.world(pair)
        b, c = broken.world(pair, broken=pair == stream.target)
        factor = 1 if pair == stream.initial else (-1 if i % 2 else 2)
        assert c._gain == factor * a._gain
        for j in range(3):
            if j:
                v.reset()
                b.reset()
            assert v._state == b._state and a._offset == c._offset
            offsets.add(a._offset)
            for action in (1, 0, 1):
                assert v._rng.getstate() == b._rng.getstate()
                assert v.step(action) == b.step(action)
                assert v._state == b._state
    assert len(offsets) == 6 and stream.rng.getstate() == before


def test_transfer_reuses_only_verified_structure_and_pays_for_a_new_fit():
    agent, stream, bridge = Agent("G_11"), Stream(STREAMS[0]), llm.Bridge(mock=True, limit=2)
    agent.run_round(stream.initial, stream.world(stream.initial), bridge, "first")
    graph, archive = agent.graph, agent.archive
    donor = archive[0].program
    pair = stream.sources[1]
    assert graph.template_transfer("inst_1", Q, archive) is None
    assert graph.template_transfer(*stream.initial, archive) is None
    template = graph.template_transfer(*pair, archive)
    assert template.response is None and template.policy == donor.policy
    assert template.references == donor.references and template.lens.protocol_ops == donor.lens.protocol_ops
    assert template.lens.lens_id != donor.lens.lens_id and template.lens.validity_spec["instrument"] == "inst_1"
    assert template.decoder.decoder_id == template.lens.decoder_id != donor.decoder.decoder_id
    assert template.decoder.instrument_id == "inst_1" and template.decoder.version == 1
    assert template.decoder.ast_signature() == donor.decoder.ast_signature()
    assert template.decoder.calibration_params == {"slope": 0}
    assert not template.decoder.decode({}, {"x": 1, "y": 0})[2]
    assert graph.registry.bindings == (donor.binding(),)
    rejected = deepcopy(graph)
    rejected.quarantine(donor, deepcopy(agent.credit), 2)
    assert rejected.template_transfer(*pair, archive) is None
    deleted = deepcopy(agent).run_round(pair, deepcopy(stream).world(pair), bridge, "deleted",
                                        delete_edge=True)
    assert deleted["route"] == "proposal" and deleted["N_LLM"] == 1
    row = agent.run_round(pair, stream.world(pair), bridge, "transfer")
    assert row["route"] == "template_transfer" and row["N_LLM"] == 0 and row["utility_valid"]
    assert row["episodes"][0]["reference_check"] == "initial"
    assert [ep["N_read"] for ep in row["episodes"]] == [4, 2, 2]
    assert row["C"] == pytest.approx(0.24)
    fitted = archive[1].program
    assert fitted.response.slope == pytest.approx(stream.gains["inst_1"])
    assert fitted.response != donor.response and fitted.binding() in graph.registry.bindings
    assert graph.verified[fitted.binding().key()]
    assert graph.blanket.compute_impacted_set({"inst_1"}) == {fitted.binding().key()}
    assert graph.template_transfer(*pair, archive) is None


@pytest.mark.parametrize("name", STREAMS)
def test_graph_quarantine_is_local_and_branches_do_not_share_mutations(name):
    agent, stream, bridge = Agent("G_11"), Stream(name), llm.Bridge(mock=True, limit=4)
    for i, pair in enumerate(stream.sources):
        agent.run_round(pair, stream.world(pair), bridge, f"source_{i}")
    assert isinstance(agent.graph.registry, M13TransportRegistry)
    assert all(isinstance(b.response, ResponseSignature) and isinstance(b.decoder, DecoderContract)
               for b in agent.graph.registry.bindings)
    old = agent.credit.structural_snapshot()
    trials, events = agent.trials.receipts, agent.credit.events
    valid, stream_v = deepcopy((agent, stream))
    broken, stream_b = deepcopy((agent, stream))
    pair = stream.target
    a = valid.run_round(pair, stream_v.world(pair), bridge, "v")
    b = broken.run_round(pair, stream_b.world(pair, broken=True), bridge, "b")
    assert a["edge_id"] == b["edge_id"] and a["edge_id"] and not a["repairs"]
    assert b["N_read"] == 8 and len(b["invalidated"]) == 1 and b["utility_valid"]
    assert b["invalidated"] == [r.program.binding().key() for r in agent.archive if r.handle == "inst_1"]
    assert a["calibration_version"] == 1 and b["calibration_version"] == 2
    assert valid.graph.policies == broken.graph.policies == agent.graph.policies
    assert agent.archive[0] == valid.archive[0] == broken.archive[0]
    assert len(bridge.attempts) == 2 and all(valid.graph.verified.values())
    assert not broken.graph.verified[b["invalidated"][0]]
    stale = AssetKey("fit", 1, "inst_1", 1)
    assert broken.credit.retention(stale, t=4) == Status.QUARANTINED
    assert broken.graph.registry.edges[0].status == Status.DORMANT
    assert not agent.graph.registry.edges and len(agent.archive) == 3
    assert agent.credit.structural_snapshot() == old
    assert agent.trials.receipts == trials and agent.credit.events == events
    assert len(broken.trials.receipts) == len(trials) + 4


def _events(message='{"policy": {}}', input_count=100, cached=30, output=7):
    return "\n".join(json.dumps(event) for event in [
        dict(type="item.completed", item=dict(type="agent_message", text=message)),
        dict(type="turn.completed", usage=dict(input_tokens=input_count,
             cached_input_tokens=cached, output_tokens=output)),
    ])


@pytest.mark.parametrize("language", ["json", "", "JSON"])
def test_fenced_json_and_harmless_config_warning(language):
    message = '  ```' + language + '\r\n{"policy": {"0":"1","1":"0"}}\r\n```  '
    warning = json.dumps(dict(type="item.completed", item=dict(
        type="error", message="Codex is ignoring the following unrecognized configuration settings")))
    attempt = llm.parse_codex_json(warning + "\n" + _events(message))
    assert attempt.status == "ok" and attempt.C_tok == 101
    assert attempt.proposal == {"policy": {"0": "1", "1": "0"}}
    failed = llm.parse_codex_json(_events(message) + '\n{"type":"turn.failed","message":"failure"}')
    assert failed.status == "error" and failed.proposal is None


@pytest.mark.parametrize("body", ['[]', '{"x":NaN}', '{"x":1e999}', '{"x":-Infinity}', '{"x":}'])
def test_fences_do_not_weaken_json_validation(body):
    for text in (body, f"```json\n{body}\n```", 'explanation\n```json\n{"x":1}\n```',
                 '```json\n{"x":1}', '```python\n{"x":1}\n```'):
        result = llm.parse_codex_json(_events(text))
        assert result.status == "malformed" and result.proposal is None and result.C_tok == 101


def test_usage_is_exact_and_retained_for_every_completed_turn():
    one = llm.parse_codex_json(_events())
    assert (one.input_tokens, one.cached_input_tokens, one.output_tokens, one.C_tok) == (100, 30, 7, 101)
    two = llm.parse_codex_json(_events() + "\n" + _events("no JSON", cached=11))
    assert two.status == "malformed" and two.C_tok == 219.1
    assert llm.parse_codex_json(_events(cached=101)).status == "unknown_usage"
    assert llm.parse_codex_json(_events(output=2001)).status == "token_limit"
    assert llm.parse_codex_json(_events(input_count=12001)).status == "token_limit"
    assert llm.parse_codex_json(_events(output=2000, input_count=12000)).status == "ok"
    assert llm.parse_codex_json(_events(), returncode=1, stderr="429").C_tok == 101
    assert llm.parse_codex_json('{"type":"error","message":"rate_limit"}').status == "quota"
    partial = llm.parse_codex_json(_events() + '\n{"type":"turn.completed"}',
                                   returncode=1, stderr="429")
    assert partial.status == "quota" and partial.C_tok == 101 and partial.incomplete_usage
    tool = llm.parse_codex_json(_events() + '\n{"type":"item.started","item":{"type":"command_execution"}}')
    assert tool.tool_activity and tool.proposal is None and tool.C_tok == 101


@pytest.fixture
def fake_isolation(monkeypatch):
    """Require the isolation layer even with an entirely synthetic CLI."""
    class Wrapper:
        DEFAULT_GUEST_SANDBOX_DIR = "/home/hegel-codex/work"

        def __init__(self, cwd, guest_sandbox_dir):
            assert guest_sandbox_dir == self.DEFAULT_GUEST_SANDBOX_DIR
            self.cwd = cwd

        @contextmanager
        def verified_codex_argv(self, args, *, codex_home):
            assert codex_home.parent == Path.home() / ".codex-accounts"
            assert codex_home.name in llm.ACCOUNTS
            assert not list(Path(self.cwd).iterdir())
            assert not Path(self.cwd).is_relative_to(Path.cwd())
            assert {"exec", "--skip-git-repo-check", "--json", "--ephemeral", "gpt-6.2-sol",
                    'model_reasoning_effort="low"', "features.memories=false"} <= set(args)
            assert args[args.index("--sandbox") + 1] == "read-only" and args[-1] == "-"
            yield ["synthetic", *args]

    monkeypatch.setattr(llm, "BwrapCodexIsolationWrapper", Wrapper)
    monkeypatch.setattr(llm.subprocess, "run", lambda *a, **kw: pytest.fail("Real process attempted"))


def test_meter_failure_quota_failover_and_idempotent_resume(tmp_path, monkeypatch, fake_isolation):
    bridge = llm.Bridge(mock=False, limit=5, journal=tmp_path)
    aliases, paths = [], []

    def synthetic(command, **kwargs):
        aliases.append(Path(kwargs["env"]["CODEX_HOME"]).name)
        paths.append(Path(kwargs["cwd"]))
        assert not list(paths[-1].iterdir())
        assert kwargs["input"] == "request" and kwargs["env"]["CODEX_ROUTER_DISABLED"] == "1"
        assert bridge.physical_calls == bridge.billed_calls == len(aliases)
        record = json.loads((tmp_path / f"round{len(aliases)}.json").read_text())
        assert record["status"] == "pending" and record["account"] == aliases[-1]
        if len(aliases) == 1:
            return subprocess.CompletedProcess(command, 1, "", "quota exhausted")
        if len(aliases) == 2:
            raise subprocess.TimeoutExpired(command, 5, output=_events().encode())
        if len(aliases) == 3:
            return subprocess.CompletedProcess(command, 0, _events("broken"), "")
        if len(aliases) == 4:
            raise OSError("dispatch failed")
        return subprocess.CompletedProcess(command, 0, _events(), "")

    monkeypatch.setattr(llm.subprocess, "run", synthetic)
    with pytest.raises(ValueError, match="input budget"):
        bridge.propose("large", "x" * (llm.INPUT_CAP + 1))
    responses = [bridge.propose(f"round{i}", "request") for i in range(1, 6)]
    assert [a.status for a in responses] == ["quota", "timeout", "malformed", "error", "ok"]
    assert [a.C_tok for a in responses] == [0, 101, 101, 0, 101]
    assert aliases[:3] == list(llm.ACCOUNTS) and aliases[0] not in aliases[1:]
    assert all(not p.exists() for p in paths)
    replay = llm.Bridge(mock=False, limit=5, journal=tmp_path)
    for i, original in enumerate(responses, 1):
        assert replay.propose(f"round{i}", "request") == original
    assert len(aliases) == replay.physical_calls == replay.billed_calls == 5
    with pytest.raises(ValueError, match="different prompt"):
        replay.propose("round1", "changed")
    with pytest.raises(RuntimeError, match="exhausted"):
        replay.propose("round6", "request")
    (tmp_path / "round1.json").write_text(json.dumps(asdict(llm.Attempt("pending"))))
    with pytest.raises(RuntimeError, match="Unresolved dispatch"):
        llm.Bridge(mock=False, limit=5, journal=tmp_path)


def test_concurrent_dispatch_round_robin_two_slots_per_account(tmp_path, monkeypatch, fake_isolation):
    rendezvous = Barrier(6, timeout=10)
    bridge = llm.Bridge(mock=False, limit=6, journal=tmp_path)

    def simulate(command, **kwargs):
        rendezvous.wait()
        return subprocess.CompletedProcess(command, 0, _events(), "")

    monkeypatch.setattr(llm.subprocess, "run", simulate)
    with ThreadPoolExecutor(max_workers=6) as pool:
        attempts = list(pool.map(lambda i: bridge.propose(f"round{i}", "request"), range(6)))
    assert bridge.physical_calls == bridge.billed_calls == 6
    assert sorted(a.account for a in attempts) == sorted(2 * llm.ACCOUNTS)


def test_failure_rounds_keep_both_tariffs_and_safe_fallback(tmp_path, monkeypatch, fake_isolation):
    bridge = llm.Bridge(mock=False, limit=7, journal=tmp_path)
    malformed = _events("not JSON")
    monkeypatch.setattr(llm.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, 0, malformed, ""))
    result = pilot.run_arm(STREAMS[0], "F_01", bridge)
    assert bridge.physical_calls == bridge.billed_calls == len(result["rounds"]) == 7
    for r in result["rounds"].values():
        assert r["route"] == "fallback" and not r["utility_valid"]
        assert r["C"] == 0.20 and r["C_tok"] == 101 and r["N_read"] == 0
        assert r["G"] == r["U"] - r["C"]
    assert result["score"]["C"] == 1 and result["score"]["C_tok"] == 505


def test_scoreboard_detects_bad_integrity_and_requires_all_go_gates():
    a = dict(G0=True, G1=True)
    p = dict(wins=6, mean=dict(U=0.1, C=-0.2))
    means = {arm: dict(G=float(arm == "G_11"), C=1) for arm in ARMS}
    attr = {"G": {"I_HV": 0.1}}
    transport = [dict(target="Q" if i < 4 else "P", bound_zero_call=True,
                      utility_valid=True, deletion_valid=True, delta_G_transport=0.2) for i in range(8)]
    controls = {k: {"G": 0} for k in ("broken_target", "valid_return", "broken_return")}
    failures = {}

    def verdict():
        return runner._diagnose(a, p, means, attr, transport, controls, failures)["verdict"]

    assert verdict() == "GO"
    controls["broken_return"]["G"] = -0.1
    assert verdict() == "PIVOT"
    p["wins"] = 5
    assert verdict() == "PIVOT"
    failures["h2d_dev_06_G_11_4v"] = "malformed"
    assert verdict() == "TUNE"
    p["wins"] = 3
    assert verdict() == "PIVOT"
    a["G0"] = False
    assert verdict() == "HARD_STOP"


def test_full_cli_mock_checkpoint_expansion_replay_and_deterministic_report(tmp_path, monkeypatch):
    directory = tmp_path / "expanded"

    def invoke(n):
        cmd = [sys.executable, "scripts/run_m13_stage1_pilot.py", "--mock", "--streams", str(n),
               "--workers", "4", "--out-dir", str(directory)]
        result = subprocess.run(cmd, text=True, capture_output=True, check=True)
        summary = json.loads((directory / "summary.json").read_text())
        assert json.loads(result.stdout)["integrity"] == summary["integrity"]
        return summary

    first = invoke(4)
    assert first["verdict"] == "CHECKPOINT" and first["streams"] == 4
    assert first["integrity"]["call_cap"] == 116 and first["integrity"]["simulated_calls"] == 60
    times = {p: p.stat().st_mtime_ns for p in directory.glob("stream_*.json")}
    assert len(times) == 4
    summary = invoke(8)
    assert all(p.stat().st_mtime_ns == mtime for p, mtime in times.items())
    assert len(list(directory.glob("stream_*.json"))) == 8
    a = summary["integrity"]
    assert a["G0"] and a["G1"] and a["calls_match"] and a["journal_matches"] and a["tariff_matches"]
    assert a["physical_calls"] == a["billed_calls"] == 0
    assert a["simulated_calls"] == a["prompts_audited"] == 120 <= a["call_cap"] == 232
    assert a["arm_rounds"] == 224 and a["deletion_rounds"] == 8 and a["episodes"] == 696
    assert a["budget_violations"] == a["leakage"] == a["invalid_certificates"] == a["missing_usage"] == 0
    executed = summary["executed"]
    assert executed["N_LLM"] == 120 and executed["C_tok"] == 0
    assert executed["C"] == pytest.approx(0.2 * 120 + 0.03 * executed["N_read"])
    assert not summary["errors"] and summary["verdict"] == "PIVOT"
    assert summary["positive_stable_queue_targets"] == 4
    assert summary["paired"]["ci95_G"] == pytest.approx([0.4, 0.4])
    assert summary["cost_reduction_fraction"] >= 0.20
    assert summary["attribution"]["G"]["I_HV"] == 0
    assert not summary["gates"]["positive_interaction"]
    assert summary["paired"]["wins"] == len(summary["paired"]["loso_G"]) == 8
    assert set(summary["paired"]["directional"]) == {"P", "Q"}
    assert summary["paired"]["mean"]["U"] == 0

    for name in STREAMS:
        stream = json.loads((directory / f"stream_{name}.json").read_text())
        arms = stream["arms"]
        assert [arms[arm]["score"]["N_LLM"] for arm in ARMS] == [4, 2, 4, 2]
        origin = "2" if STREAMS.index(name) % 2 == 0 else "3"
        assert arms["G_11"]["rounds"][origin]["route"] == "template_transfer"
        assert arms["F_01"]["rounds"][origin]["route"] == "proposal"
        assert arms["G_11"]["rounds"]["4v"]["route"] == "crossed"
        for arm in ARMS:
            rows = arms[arm]["rounds"]
            assert set(rows) == {"1", "2", "3", "4v", "4b", "5v", "5b"}
            assert all(len(r["episodes"]) == 3 and r["N_LLM"] <= 1 for r in rows.values())
            assert all(r["contrast_probe"] is None and not r["overrides"] for r in rows.values())
            assert all(r["C"] == pytest.approx(0.20*r["N_LLM"] + 0.03*r["N_read"])
                       and r["G"] == pytest.approx(r["U"] - r["C"]) for r in rows.values())
            for metric in METRICS:
                score = sum(rows[x][metric] for x in ("1", "2", "3"))
                score += 0.5 * sum(rows[x][metric] for x in ("4v", "5v", "4b", "5b"))
                assert score == pytest.approx(arms[arm]["score"][metric])
                assert score == pytest.approx(summary["scores"][name][arm][metric])
            if arm in ("F_00", "H_10"):
                assert all(r["N_read"] == 0 for r in rows.values())
                continue
            assert rows["4b"]["repairs"] and not rows["4v"]["repairs"]
            assert rows["4b"]["policy_id"] == rows["4v"]["policy_id"]
            if STREAMS.index(name) % 2:
                assert rows["4b"]["repairs"] == ["magnitude"]
            else:
                assert rows["4b"]["repairs"] in (["reward"], ["ambiguous"])
            assert rows["5v"]["episodes"] == rows["5b"]["episodes"]
            for k in ("5v", "5b"):
                assert rows[k]["N_LLM"] == 0 and rows[k]["route"] == "exact"
                assert rows[k]["N_read"] == 6
                assert all(ep["reference_check"] is None for ep in rows[k]["episodes"])
                assert rows[k]["policy_id"] == rows["1"]["policy_id"]
                assert rows[k]["calibration_version"] == 1 and not rows[k]["repairs"]
        for k in arms["F_01"]["rounds"]:
            assert arms["F_01"]["rounds"][k]["episodes"] == arms["G_11"]["rounds"][k]["episodes"]
        transport = arms["G_11"]["transport"]
        assert transport["delta_G_transport"] == pytest.approx(0.2)
        assert transport["bound_zero_call"] and transport["utility_valid"] and transport["deletion_valid"]
        assert transport["without_edge"]["N_LLM"] == 1 and not transport["without_edge"]["edge_id"]
        assert transport["without_edge"]["episodes"] == arms["F_01"]["rounds"]["4v"]["episodes"]
        for metric in ("U", "C", "G"):
            att = stream["attribution"][metric]
            x00, x10, x01, x11 = [arms[arm]["score"][metric] for arm in ARMS]
            assert att["phi_H"] + att["phi_V"] == pytest.approx(x11 - x00)
            assert att["I_HV"] == pytest.approx(x11 - x10 - x01 + x00)

    clean = tmp_path / "clean"
    monkeypatch.setattr(llm.subprocess, "run", lambda *a, **k: pytest.fail("Mock dispatched a process"))
    assert runner.run(clean, mock=True, streams=8, workers=1) == summary
    for file in ["stage1_pilot_report.md", "summary.json"]:
        assert (clean / file).read_bytes() == (directory / file).read_bytes()
    with pytest.raises(ValueError, match="different mode"):
        runner.run(directory, mock=False, streams=8, workers=2)
    # After a crash before checkpoint publication, replay only already paid proposals.
    (clean / f"stream_{STREAMS[-1]}.json").rename(clean / "unpublished")
    monkeypatch.setattr(llm, "mock_proposal", lambda *a: pytest.fail("Proposal replayed twice"))
    assert runner.run(clean, mock=True, streams=8, workers=2) == summary
    path = clean / f"stream_{STREAMS[0]}.json"
    path.write_text(path.read_text().replace('"target": "Q"', '"target": "P"'))
    with pytest.raises(ValueError, match="damaged checkpoint"):
        runner.run(clean, mock=True, streams=8, workers=1)


def test_offline_worst_case_calls_and_missing_usage_hard_stop(tmp_path, monkeypatch, fake_isolation):
    # All rounds fail, so exact reuse is unavailable. The checkpoint consumes the full 116.
    monkeypatch.setattr(llm.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 1, "", "error"))
    summary = runner.run(tmp_path, mock=False, streams=8, workers=6)
    a = summary["integrity"]
    assert summary["streams"] == 4 and summary["verdict"] == "HARD_STOP"
    assert not a["G0"] and a["G1"] and a["journal_matches"]
    assert a["missing_usage"] == a["physical_calls"] == a["billed_calls"] == a["call_cap"] == 116
    assert a["budget_violations"] == 0 and summary["executed"]["C"] == 23.2


def test_real_kernel_isolation_with_synthetic_cli(tmp_path, monkeypatch):
    """Exercise the exact guest launch with a local assertion script and dummy credentials."""
    profile = tmp_path / ".codex-accounts" / llm.ACCOUNTS[0]
    profile.mkdir(parents=True)
    (profile / "auth.json").write_text('{"dummy":true}')
    (profile / "history.jsonl").write_text("private")
    test_cli = tmp_path / "synthetic-cli"
    repo_file = Path(pilot.__file__).resolve()
    test_cli.write_text(
        "#!/usr/bin/python3 -I\n"
        "import os, pathlib, sys\n"
        "assert not os.listdir('.') and sys.stdin.read() == 'offline'\n"
        "assert 'PYTHONPATH' not in os.environ\n"
        "home = pathlib.Path(os.environ['CODEX_HOME'])\n"
        "assert sorted(os.listdir(home)) == ['auth.json', 'config.toml']\n"
        "assert (home / 'auth.json').read_text() == '{\"dummy\":true}'\n"
        f"assert not pathlib.Path(*{repo_file.parts!r}).exists()\n"
        f"print({_events()!r})\n", encoding="utf-8")
    test_cli.chmod(0o700)
    monkeypatch.setenv("HEGEL_CODEX_REAL_BIN", str(test_cli))
    monkeypatch.setenv("HOME", str(tmp_path))
    bridge = llm.Bridge(mock=False, limit=1, journal=tmp_path / "journal")
    attempt = bridge.propose("offline", "offline")
    assert attempt.status == "ok" and attempt.C_tok == 101


def test_failed_legacy_preflight_stops_before_proposing(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "legacy_parity", lambda: False)
    monkeypatch.setattr(llm.Bridge, "propose", lambda *a: pytest.fail("G1 gate bypassed"))
    result = runner.run(tmp_path, mock=True, streams=4, workers=2)
    assert not result["integrity"]["G1"] and result["executed"]["N_LLM"] == 0
    assert result["verdict"] == "HARD_STOP" and result["streams"] == 0
    assert "HARD_STOP" in (tmp_path / "stage1_pilot_report.md").read_text()


def test_map_posterior_contrast_and_versioned_parameters():
    proposal = llm.mock_proposal(pilot.public_prompt("inst_0", P, True, []))
    policy = pilot.compile_proposal(proposal, "inst_0", P, True, []).policy
    policy = replace(policy, parameters={"map_step_size": 3, "map_step0_align": 0},
                     action_evaluator={"0": "param.map_step0_align * z.balance", "1": "0"})
    first = TransitionRecord("a", "left", 1, P, 0, 3, -1, 0, 1, 0, 1, 2)
    second = replace(first, trial_id="b", z_hat=-1, return_to_go=6)
    with pytest.raises(FrozenInstanceError):
        first.action = 1
    for bad in (dict(step=-1), dict(action=True), dict(previous=1), dict(total=float("inf")),
                dict(z_hat=float("nan")), dict(return_to_go=False), dict(calibration_version=-1)):
        with pytest.raises(ValueError):
            replace(first, **bad)
    with pytest.raises(ValueError):
        EmpiricalPolicyFitter(ridge=0)
    fitter = EmpiricalPolicyFitter(ridge=0.2)
    with pytest.raises(ValueError, match="Duplicate"):
        fitter.update_policy_parameters(policy, [first, first])
    excluded = [replace(second, quarantined=True, return_to_go=-999),
                replace(first, control_sig=Q, return_to_go=999)]
    updated = fitter.update_policy_parameters(policy, [first, second, *excluded])
    assert updated.version == policy.version + 1 and updated.policy_id == policy.policy_id
    assert updated.parameters["map_step_size"] == 3 and policy.parameters["map_step0_align"] == 0
    design = np.array([[1, 1, 1, 0, 3, 0, 0], [1, -1, 1, 0, 3, 0, 0]])
    inv = np.linalg.inv(design.T @ design + fitter.ridge * np.eye(7))
    weights = inv @ design.T @ [2, 6]
    covariance = inv * np.mean((design @ weights - [2, 6]) ** 2)
    fit = fitter.fits[0]
    assert fit.weights == pytest.approx(weights)
    for phi in (*design, design[1] - design[0]):
        assert fit.predict(phi) == pytest.approx((phi @ weights, phi @ covariance @ phi))
    assert updated.action_scores({}, {"balance": 1}, {"balance": 0})["0"] == pytest.approx(weights[1])
    # Both orientations were observed with the same physical action. The data
    # favor negative alignment, contrary to the initial vote.
    public = dict(step=0, total=3, previous=-1, reward=0)
    assert fitter.select_action({"0": 9, "1": 0}, public, 1) == 1
    assert not fitter.probe_used
    reset = fitter.update_policy_parameters(updated, excluded)
    assert reset.parameters["map_step0_align"] == 0 and not fitter.fits


def test_contrast_budget_is_one_shot_and_uncertain_fits_keep_the_prior():
    policy = pilot.compile_proposal(llm.mock_proposal(pilot.public_prompt(
        "inst_0", Q, True, [])), "inst_0", Q, True, []).policy
    first = TransitionRecord("a", "inst_0", 1, Q, 0, 3, -1, 0, 1, 1, 0.25, 2.0)
    first_next = TransitionRecord("a", "inst_0", 1, Q, 1, 2, 1, 0.25, 1, 1, 0.875, 1.75)
    first_end = TransitionRecord("a", "inst_0", 1, Q, 2, 2, 1, 0.875, 1, 0, 0.875, 0.875)
    mirrored = replace(first, trial_id="b", action=0, z_hat=-1)
    mirrored_next = replace(first_next, trial_id="b", previous=0, action=0, z_hat=-1)
    mirrored_end = replace(first_end, trial_id="b", previous=0, action=1, z_hat=-1)
    opposite = replace(first, trial_id="c", action=0, reward=0.6, return_to_go=3.0)
    scores = {"0": 0, "1": 1}
    public = dict(step=0, total=3, previous=-1, reward=0)
    fitter = EmpiricalPolicyFitter()
    assert fitter.select_action(scores, public, 1) == 1
    fitter.update_policy_parameters(policy, [first, first_next, first_end, mirrored, mirrored_next, mirrored_end])
    assert fitter.select_action(scores, public, 1, allow_probe=False) == 1
    assert fitter.select_action(scores, public, 1) == 0
    assert fitter.probe_used
    # Sign-inversion symmetry: an equally severe Step-0 drop with direction > 0
    # must also trigger the single contrast probe (no hardcoded sign preference).
    pos_scores = {"0": 1, "1": 0}
    pos_first = replace(first, trial_id="p", action=0, z_hat=1)
    pos_next = replace(first_next, trial_id="p", previous=0, action=0, z_hat=1)
    pos_end = replace(first_end, trial_id="p", previous=0, action=1, z_hat=1)
    pos_fitter = EmpiricalPolicyFitter()
    pos_fitter.update_policy_parameters(policy, [pos_first, pos_next, pos_end])
    assert pos_fitter.select_action(pos_scores, public, 1) == 1
    assert pos_fitter.probe_used
    fitter.update_policy_parameters(policy, [first, replace(opposite, quarantined=True)])
    assert fitter.select_action(scores, public, 1) == 1
    uncertain = EmpiricalPolicyFitter(kappa=1e6)
    uncertain.update_policy_parameters(policy, [first, opposite])
    assert uncertain.select_action(scores, public, 1) == 1
    assert not uncertain.probe_used


def _override_mock(monkeypatch, score, **changes):
    mock = llm.mock_proposal

    def propose(prompt):
        return mock(prompt) | dict(policy={"0": "0", "1": score}, **changes)

    monkeypatch.setattr(llm, "mock_proposal", propose)


@pytest.mark.parametrize("name,world_type", [
    ("h2d_dev_05", pilot.DeadlineQueueEnv),
])
def test_reversed_first_action_corrects_from_one_contrast(monkeypatch, name, world_type):
    _override_mock(monkeypatch, "z.balance")
    stream = Stream(name)
    pair = stream.initial
    world = stream.world(pair)
    assert isinstance(world[0], world_type)
    bridge = llm.Bridge(mock=True, limit=1)
    agent = Agent("G_11")
    result = agent.run_round(pair, deepcopy(world), bridge, "fit")
    assert result["contrast_probe"] == [1, 0] and [2, 0] in result["overrides"]
    first_steps = agent.archive[0].transitions[::pilot.HORIZON]
    assert [(1 - 2 * r.action) * r.z_hat > 0 for r in first_steps] == [False, True, True]
    assert len(bridge.attempts) == result["N_LLM"] == 1 and bridge.physical_calls == 0

    # Repeat the exact same draws with just the proposal vote.
    monkeypatch.setattr(EmpiricalPolicyFitter, "select_action",
                        lambda self, scores, *a, **kw: int(scores["1"] > scores["0"]))
    original = Agent("G_11").run_round(pair, world, llm.Bridge(mock=True, limit=1), "prior")
    assert result["C"] == original["C"]
    assert result["episodes"][2]["U"] > original["episodes"][2]["U"]
    assert result["U"] > original["U"]


@pytest.mark.parametrize("bad_step,threshold", [
    (1, "(0.01 if public.previous == 0 else -0.01) if public.step == 1 "
        "else (1 if public.previous == 0 else -1)"),
    (2, "1 if public.previous == 1 else -1"),
])
def test_switching_threshold_learned_from_completed_returns(monkeypatch, bad_step, threshold):
    _override_mock(monkeypatch, "-z.balance if public.step == 0 else " + threshold)
    agent, stream = Agent("G_11"), Stream("h2d_dev_07")
    bridge = llm.Bridge(mock=True, limit=1)
    pair, transfer = stream.sources[:2]
    first = agent.run_round(pair, stream.world(pair), bridge, "first")
    assert first["contrast_probe"] == [1, bad_step] and [2, bad_step] in first["overrides"]
    initial, probe, learned = agent.archive[0].transitions[bad_step::pilot.HORIZON]
    if bad_step == 1:
        # Immediate rewards are uninformative. Only the final payoff separates the actions.
        assert initial.reward == probe.reward == learned.reward
    assert initial.return_to_go < probe.return_to_go == learned.return_to_go
    later = agent.run_round(transfer, stream.world(transfer), bridge, "later")
    assert later["route"] == "template_transfer" and later["N_LLM"] == 0
    assert later["contrast_probe"] is None
    assert later["overrides"] == [[i, bad_step] for i in range(pilot.EPISODES)]
    for episode in later["episodes"]:
        a, b, c = episode["actions"]
        assert a == b != c


@pytest.mark.parametrize("arm", ARMS)
def test_common_executor_and_evidence_scope(arm, monkeypatch):
    agent, stream = Agent(arm), Stream(STREAMS[0])
    bridge = llm.Bridge(mock=True, limit=3)
    select = EmpiricalPolicyFitter.select_action
    calls = []

    def trace(fitter, scores, public_view, z_hat, **kwargs):
        calls.append((fitter.ridge, fitter.kappa, z_hat is not None))
        return select(fitter, scores, public_view, z_hat, **kwargs)

    monkeypatch.setattr(EmpiricalPolicyFitter, "select_action", trace)
    left, right = stream.sources[:2]
    for i, pair in enumerate([left, right, left]):
        result = agent.run_round(pair, stream.world(pair), bridge, f"round{i}")
        offset = (0, 9, 18)[i] if agent.graph else (0, 0, 9)[i]
        assert result["evidence_counts"] == [offset, offset + 3, offset + 6]
        assert result["contrast_probe"] is None and not result["overrides"]
        record = agent.archive[-1]
        assert len(record.transitions) == 9
        assert record.fitted_policy.version == 2 + offset // 9
        assert result["policy_fit"]["parameters"] == record.fitted_policy.parameters
        assert "transitions" not in record.digest(i)
        for j, row in enumerate(record.transitions):
            assert row.instrument_handle == pair[0] and row.control_sig == pair[1]
            assert row.calibration_version == int(agent.active)
            assert row.return_to_go == pytest.approx(sum(
                x.reward for x in record.transitions[j:] if x.trial_id == row.trial_id))
    assert len(calls) == 27
    defaults = EmpiricalPolicyFitter()
    assert set(calls) == {(defaults.ridge, defaults.kappa, agent.active)}
    assert not agent.clean_transitions(("inst_0", Q))
    assert len(agent.clean_transitions(right)) == (27 if agent.graph else 9)


def test_blanket_masks_bad_polarity_even_if_trial_flag_is_missing():
    agent, stream = Agent("G_11"), Stream(STREAMS[0])
    bridge = llm.Bridge(mock=True, limit=2)
    for i, pair in enumerate(stream.sources):
        agent.run_round(pair, stream.world(pair), bridge, f"source{i}")
    pair = stream.target
    assert pair == ("inst_1", Q)
    original = agent.clean_transitions(pair)
    assert len(original) == 9 and len(agent.clean_transitions(stream.initial)) == 18
    result = agent.run_round(pair, stream.world(pair, broken=True), bridge, "fault")
    assert result["repairs"] == ["reward"] and result["evidence_counts"] == [9, 9, 12]
    record = agent.archive[-1]
    old, new = record.transitions[:3], record.transitions[3:]
    assert all(t.quarantined and t.calibration_version == 1 for t in old)
    assert all(not t.quarantined and t.calibration_version == 2 for t in new)
    assert result["episodes"][0]["consistent"] is False
    assert len(agent.clean_transitions(stream.initial)) == 9
    # Reintroduce the faulty readings without their flag. The calibration edge
    # alone must exclude them, even when their targets would dominate the fit.
    corrupted = tuple(replace(t, quarantined=False, return_to_go=-1e6) for t in old)
    agent.archive[-1] = replace(record, transitions=corrupted + new)
    pool = agent.clean_transitions(pair)
    assert pool == original + new
    fitter = EmpiricalPolicyFitter()
    expected = fitter.update_policy_parameters(record.program.policy, pool)
    assert expected.parameters == record.fitted_policy.parameters
    assert fitter.update_policy_parameters(expected, pool + corrupted).parameters != expected.parameters
    assert result["N_LLM"] == 0


@pytest.mark.parametrize("score,changes,status,initial", [
    ("1", {"decoder": "2 * (raw.x - raw.y) / cal.slope"}, "invalid_decoder", 0),
    ("1 / 0 if public.step == 1 else 1", {}, "invalid_policy", 1),
])
def test_invalid_program_does_not_continue_fitting(monkeypatch, score, changes, status, initial):
    _override_mock(monkeypatch, score, **changes)
    agent, stream = Agent("G_11"), Stream(STREAMS[0])
    pair = stream.initial
    result = agent.run_round(pair, stream.world(pair), llm.Bridge(mock=True, limit=1), "failure")
    assert result["status"] == status
    assert [ep["actions"] for ep in result["episodes"]] == [[initial, 0, 0], [0, 0, 0], [0, 0, 0]]
    assert not agent.clean_transitions(pair) and agent.archive[-1].fitted_policy is None


def test_policy_fit_has_no_simulator_dependencies_or_reward_literals():
    source = Path(fitting.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    modules.update(alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                   for alias in node.names)
    assert modules <= {"__future__", "collections", "collections.abc", "dataclasses",
                       "math", "re", "numpy", "m13_contracts"}
    for forbidden in ("m13_pilot_environments", "CoupledStorageEnv", "DeadlineQueueEnv",
                      P, Q, "__import__", "importlib", "h2d_dev"):
        assert forbidden not in source
    numbers = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)
               and type(node.value) in (float, int)}
    assert not numbers.intersection({0.5, 0.25, 0.116, 1647, 2750, 22000})


def test_policy_parameters_are_bound_immutable_and_scoped():
    proposal = llm.mock_proposal(pilot.public_prompt("inst_0", Q, True, []))
    program = pilot.compile_proposal(proposal, "inst_0", Q, True, [])
    weights = {"scale": -2, "bias": 3}
    scores = {"0": "param.bias if public.step == 0 else 0",
              "1": "param.scale * z.balance + var.balance"}
    policy = replace(program.policy, parameters=weights, action_evaluator=scores)
    weights["scale"] = 20
    restored = type(policy).from_dict(policy.to_dict())
    assert restored.public_dependencies() == {"step"}
    assert restored.action_scores({"step": 0, "scale": 99}, {"balance": -1}, {"balance": 0}) == {
        "0": 3, "1": 2,
    }
    with pytest.raises(TypeError):
        policy.parameters["scale"] = 9
    for expr in ("param", "param.__class__", "param.scale.real", "param['scale']",
                 "param.scale()", "cal.slope", "0 if True else param.missing"):
        with pytest.raises(ValueError):
            replace(policy, action_evaluator={"0": expr, "1": "1"})
    for name in ("_private", "class", "a.b", "1st", "π", "ground_truth"):
        with pytest.raises(ValueError):
            replace(policy, parameters={**policy.parameters, name: 1})
    for bad in (True, float("inf"), float("nan"), "2"):
        with pytest.raises(ValueError):
            replace(policy, parameters={"scale": bad, "bias": 3})
    with pytest.raises(ValueError):
        replace(program.decoder, ast_expr={**program.decoder.ast_expr, "z_hat": "param.scale"})


def test_imperfect_first_shot_mock_balanced_over_all_streams(monkeypatch):
    """Rotate two sign and two persistence errors over 16 stream/control pairs."""
    mock = llm.mock_proposal
    summaries = []
    parity = runner.legacy_parity()
    for rotation in range(len(STREAMS)):
        # Every pair sees each error once across the eight matched schedules.
        schedule = {(STREAMS[(rotation + i) % len(STREAMS)], control): i % 2
                    for i, control in enumerate((P, Q, Q, P))}
        first_shots, errors = [], []

        def imperfect(prompt):
            task = json.loads(prompt)
            proposal = mock(prompt)
            control = task["control_sig"]
            if any(r["control_sig"] == control for r in task["archive"]):
                return proposal
            pair = (name, control)
            first_shots.append(pair)
            if pair not in schedule:
                return proposal
            errors.append(pair)
            if task["can_measure"] and schedule[pair] == 0:
                proposal["policy"] = {k: expr.replace("z.balance", "(-z.balance)")
                                      for k, expr in proposal["policy"].items()}
            else:
                # Passive arms have no latent sign, so both errors are persistence errors.
                first = "-z.balance" if task["can_measure"] else "0"
                proposal["policy"] = {"0": "0", "1": first + " if public.step == 0 else "
                                      "(1 if public.previous == 1 else -1)"}
            return proposal

        monkeypatch.setattr(llm, "mock_proposal", imperfect)
        bridge = llm.Bridge(mock=True, limit=232)
        streams = []
        for name in STREAMS:
            arms = {arm: pilot.run_arm(name, arm, bridge) for arm in ARMS}
            streams.append(pilot.stream_result(name, arms))
        assert len(errors) * 4 == len(first_shots) == 64
        assert all(errors.count(key) == len(ARMS) for key in schedule)
        summary = runner.summarize(streams, bridge, parity)
        assert summary["integrity"]["G0"] and summary["integrity"]["G1"]
        assert not summary["errors"] and bridge.physical_calls == 0
        summaries.append(summary)
    assert fmean(s["paired"]["mean"]["U"] for s in summaries) > 0
    assert fmean(s["paired"]["mean"]["C"] for s in summaries) < 0
    assert fmean(s["attribution"]["G"]["I_HV"] for s in summaries) > 0


def test_saved_stage1_proposals_offline_replay():
    """Run a fixed-proposal counterfactual when the local development archive is present."""
    root = Path(__file__).resolve().parents[2] / "workflow/04_pilots/stage1_live_tune_4ea3b198e"
    if not root.exists():
        pytest.skip("Local development proposals are outside the public repository")
    attempts = {path.stem: llm.Attempt(**json.loads(path.read_text(encoding="utf-8")))
                for path in (root / "attempts").glob("*.json")}

    class Replay:
        def propose(self, key, prompt):
            # Utilities in later prompts can change. Never dispatch or substitute a proposal.
            return attempts.pop(key)

    original = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert len(attempts) == original["executed"]["N_LLM"]
    replay = Replay()
    results = {}
    for name in STREAMS:
        arms = {arm: pilot.run_arm(name, arm, replay) for arm in ARMS}
        graph = arms["G_11"]
        rounds = graph["rounds"]
        assert any(r["route"] == "template_transfer" and not r["N_LLM"] for r in rounds.values())
        for label in ("4v", "4b"):
            assert rounds[label]["route"] == "crossed" and rounds[label]["N_LLM"] == 0
        assert graph["transport"]["bound_zero_call"]
        assert graph["score"]["U"] >= original["scores"][name]["G_11"]["U"]
        results[name] = pilot.stream_result(name, arms)
    assert not attempts
    for name in ("h2d_dev_02", "h2d_dev_05", "h2d_dev_07"):
        graph = results[name]["arms"]["G_11"]
        assert graph["score"]["U"] > original["scores"][name]["G_11"]["U"]
        if name == "h2d_dev_05":
            assert graph["rounds"]["1"]["contrast_probe"] == [1, 0]
            for label in ("2", "5v"):
                assert all([i, 0] in graph["rounds"][label]["overrides"] for i in range(3))
        else:
            for row in graph["rounds"].values():
                if row["control_sig"] == Q and row["route"] != "proposal":
                    assert all(ep["actions"][0] == ep["actions"][1] != ep["actions"][2]
                               for ep in row["episodes"])
    assert all(results[n]["arms"]["G_11"]["score"]["G"] > results[n]["arms"]["F_01"]["score"]["G"]
               for n in STREAMS)
