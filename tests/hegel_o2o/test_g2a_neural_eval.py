"""CPU-only checks of the public generation boundary and frozen DEV gates."""

import json
import sys
from dataclasses import replace
from fractions import Fraction as F
from types import SimpleNamespace

import pytest

from hegel_o2o.manifest import SplitCustodyError
from hegel_o2o.g2a import neural_eval as ev
from hegel_o2o.g2a.neural_data import ArmTeacher, collect_teacher_examples, train_worlds
from hegel_o2o.g2a.neural_protocol import G2aNeuralSession, NEURAL_ARMS, _G2aSyntaxMask, render_prompt
from hegel_o2o.g2a.types import H, Split

ADAPTERS = {arm: str(i) * 64 for i, arm in enumerate(NEURAL_ARMS, 1)}


@pytest.fixture(scope="module")
def worlds():
    return ev.evaluation_worlds()


def _scripts(worlds, arm):
    """Compile public prefix -> action tables independently of the evaluated sessions."""
    teacher = ArmTeacher(arm)
    native, swapped = {}, {}
    for world in worlds:
        s = G2aNeuralSession(world, arm)
        for _ in range(H):
            s.open_episode()
            while s.ep is not None:
                action = teacher(s)
                prompt = render_prompt(s)
                assert native.setdefault(prompt, action) == action
                if s.alternate:
                    other = render_prompt(s, memory_override=s.alternate_arm)
                    assert swapped.setdefault(other, action) == action
                assert s.apply_command(action).exec_valid
    return native, swapped


@pytest.fixture(scope="module")
def experiment(worlds):
    cells, audits = {}, {}
    for arm in NEURAL_ARMS:
        _, audits[arm] = collect_teacher_examples(arm, train_blocks=1)
        native, swapped = _scripts(worlds, arm)
        for key, (weights, override) in ev.CELLS.items():
            if weights != arm:
                continue
            table = swapped if override else native
            sizes = []

            def generate(prompts):
                sizes.append(len(prompts))
                assert all(isinstance(p, str) and "motif" not in p for p in prompts)
                return [table[p] for p in prompts]

            cells[key] = ev.evaluate_arm_on_worlds(worlds, arm, generate, memory_override=override,
                                                   batch_size=16, adapter_sha256=ADAPTERS[arm])
            assert max(sizes) == 16 and min(sizes) < 16
    return cells, audits


@pytest.fixture(scope="module")
def controls(worlds):
    # All voluntary abstentions give deterministic losses on all three endpoints.
    return {mode: ev.evaluate_arm_on_worlds(worlds, ev.HEGEL, lambda p: ['["A"]'] * len(p),
                                             control_mode=mode, adapter_sha256=ADAPTERS[ev.HEGEL])
            for mode in ev.CONTROLS}


def _with_rows(cell, rows):
    return dict(cell, worlds=rows, telemetry=ev._telemetry(rows))


@pytest.mark.parametrize("split", [Split.SEALED_CONFIRM, "SEALED_CONFIRM", "D4", "locked_pilot", "train"])
def test_custody_before_generation_or_model_import(split, monkeypatch):
    monkeypatch.setattr(ev, "generate_worlds", lambda *a: pytest.fail("forbidden generator call"))
    with pytest.raises(SplitCustodyError):
        ev.evaluate_arm_on_worlds(split=split)


def test_custody_checks_every_world_before_sharding_and_disjoint_diagnostics(worlds):
    assert len(worlds) == 128 and len({w.cluster_id for w in worlds}) == 108
    with pytest.raises(SplitCustodyError):
        ev.evaluate_arm_on_worlds([worlds[0], replace(worlds[1], split=Split.SEALED_CONFIRM)],
                                  world_size=2, world_rank=0)
    with pytest.raises(SplitCustodyError):
        ev.evaluate_arm_on_worlds([worlds[64]], block=0)
    with pytest.raises(SplitCustodyError):
        ev.evaluate_arm_on_worlds(train_worlds(1), split="train_diag", block=8)
    with pytest.raises(SplitCustodyError):
        ev.evaluate_arm_on_worlds(split="train_diag", block=7)
    diag = ev.evaluation_worlds("train_diag", 8)
    assert len(diag) == 64
    cell = ev.evaluate_arm_on_worlds(diag[:1], split="train_diag", block=8,
                                     generate_batch_fn=lambda p: ['["A"]'] * len(p))
    assert cell["worlds"][0]["block"] == 8
    with pytest.raises(SplitCustodyError):
        ev.certify_phase_b_dev({ev.HEGEL: cell})


def test_full_teacher_crossover_and_gates(experiment, controls):
    cells, audits = experiment
    for cell in cells.values():
        assert len(cell["worlds"]) == 128
        assert all(len(r["episodes"]) == H for r in cell["worlds"])
        stats = cell["telemetry"]
        assert stats["total_decisions"] == stats["syntax_valid_decisions"] == stats["exec_valid_decisions"]
        assert stats["valid_terminal_episodes"] == 1024
        assert not stats["turn_truncations"] and not stats["incomplete_literal_rejections"]
        assert 0 < stats["max_prompt_tokens"] <= 1152 and 0 < stats["mean_gen_tokens"] <= 384
        assert all(stats[k] == 0 for k in ev._ERRORS)
    r1 = cells[ev.R1]["telemetry"]["action_counts"]
    assert (r1["env_reads"], r1["redundant_writes"]) == (4618, 96)
    assert r1["env_reads"] == r1["read"]
    report = ev.certify_phase_b_dev(cells, teacher_audits=audits, controls=controls, allow_synthetic=True)
    assert report["synthetic_mode"] and not report["official_certification_eligible"]
    assert report["gates"] == dict(B1=True, B2=True, B3=True, B4=True)
    assert report["B1"]["primary_episodes"] == 4096
    assert report["bootstrap"] == dict(worlds=128, clusters=108, draws=10000, seed=0,
                                       strata=["block", "motif", "anti_transfer", "cluster_size"])
    for b, score, reuse in (("0", "7.321640625", "0.3142578125"), ("1", "7.323828125", "0.3267578125")):
        b2, b3 = report["B2"][b], report["B3"][b]
        assert b2["mean_task_b"] == b2["mean_task_a"] == F(score)
        assert b2["stationary_task_b"] == F("7.47")
        assert b2["solvable_delivery"] == b2["solvable_held_out"] == 1
        assert b2["episode_execution_failure_rate"] == b2["mean_stale"] == 0
        assert b3["twin_pairs_correct"] == 8 and b3["mean_twin_regret"] == 0
        assert b3["or_preserved"] == 12 and b3["or_by_assignment"] == dict.fromkeys(ev.ASSIGNMENTS, 4)
        assert b3["localized"] == b3["global"] == 4 and b3["second_shocks"] == 8
        assert b3["d3_solvable"] == b3["d3_unidentifiable"] == 2
        assert b3["verified_reuse"] == F(reuse)
        assert b3["unsupported_off_clamp_deployments"] == b3["spurious_stationary_lifts"] == 0
    assert all(v == dict(mean=0, ci95_low=0, ci95_high=0) for v in report["crossover"].values())
    assert report["B4"]["wins"] == {ev.FLAT: True, ev.R1: True}
    assert report["B4"]["graph_noninferiority"] and not report["B4"]["full_thesis_superiority"]
    assert report["verdict"] == "SYNTHETIC_GO_REQUEST_SEALED_CONFIRM_BOUNDED_THESIS"


def test_bootstrap_inverse_cdf_retains_histories_parents_blocks_and_strata(worlds):
    values = list(range(128))
    expected = dict(mean=F(127, 2), ci95_low=F(8029, 128), ci95_high=F(8229, 128))
    for _ in range(2):
        assert ev.stratified_paired_bootstrap(worlds, values) == expected
    assert ev.stratified_paired_bootstrap(worlds, values, seed=12) != expected
    design = ev._Bootstrap(worlds, 10000, 0)
    assert design.clusters == 108 and design.counts.shape == (10000, 128)
    assert (design.counts.sum(axis=1) == 128).all()
    parents, strata = {}, {}
    for i, w in enumerate(worlds):
        if w.cluster_id in parents:
            assert (design.counts[:, i] == design.counts[:, parents[w.cluster_id]]).all()
        parents[w.cluster_id] = i
        strata.setdefault((i // 64, w.motif, w.anti_transfer), []).append(i)
    for ids in strata.values():
        assert (design.counts[:, ids].sum(axis=1) == len(ids)).all()
    shuffled = {w.world_id: v - F(1, 100) for w, v in reversed(list(zip(worlds, values)))}
    for metric in ("task_b", "task_a", ev.OR, "anti_transfer"):
        ci = ev.stratified_paired_bootstrap(worlds, values, shuffled, metric=metric)
        assert ci["mean"] == ci["ci95_low"] == ci["ci95_high"] == F(1, 100)


def test_exact_crossover_vector_arithmetic_and_same_renderer_internalization():
    result = ev.compute_crossover_2x2([10, 11], [4, 5], [3, 4], [2, 3], draws=29, step_0=[9, 10])
    for k, value in {"delta_M": F(7, 2), "delta_theta": F(9, 2), "delta_int": 5,
                     "J_HH - J_GG": 8, "internalization": 1}.items():
        assert result[k] == dict(mean=value, ci95_low=value, ci95_high=value)
    with pytest.raises(ValueError, match="Unpaired"):
        ev.compute_crossover_2x2([1, 2], [1], [1, 2], [1, 2])


def test_full_and_hold_verdict_paths(experiment, worlds, controls):
    cells, audits = experiment

    def certify(**changes):
        return ev.certify_phase_b_dev({**cells, **changes}, teacher_audits=audits, controls=controls,
                                      allow_synthetic=True)

    # Synthetic interventions use entire measured histories, leaving pair/episode alignment intact.
    weaker_graph = dict(cells[ev.FLAT], arm=ev.GRAPH, adapter_sha256=ADAPTERS[ev.GRAPH])
    full = certify(graph_cache=weaker_graph,
                   J_HG=dict(weaker_graph, arm=ev.HEGEL, memory_override=ev.GRAPH,
                             adapter_sha256=ADAPTERS[ev.HEGEL]))
    assert full["crossover"]["delta_M"]["mean"] > 0 and full["B4"]["full_thesis_superiority"]
    assert full["verdict"] == "SYNTHETIC_GO_REQUEST_SEALED_CONFIRM_FULL_THESIS"
    for rival in (ev.FLAT, ev.R1):
        failed = certify(**{rival: dict(cells[ev.HEGEL], arm=rival)})
        assert failed["B4"]["wins"][rival] is False
        assert failed["verdict"] == "HOLD_CONFIRM_ARCHITECTURAL_DISCRIMINATION"
    for gate, motif in (("B2", ev.CONTROL), ("B3", ev.D3)):
        i = next(i for i, w in enumerate(worlds) if i >= 64 and w.motif == motif)
        abstain = ev.evaluate_arm_on_worlds([worlds[i]], ev.HEGEL, lambda p: ['["A"]'] * len(p))
        rows = cells[ev.HEGEL]["worlds"].copy()
        rows[i] = abstain["worlds"][0]
        failed = certify(hegel_o2o=dict(cells[ev.HEGEL], worlds=rows, telemetry=ev._telemetry(rows)))
        assert failed["gates"]["B1"] and failed[gate]["0"]["passed"] and not failed[gate]["1"]["passed"]
        assert failed["verdict"] == "HOLD_CONFIRM_NEURAL_CAPABILITY"
    truncated = dict(cells[ev.HEGEL], worlds=cells[ev.HEGEL]["worlds"][:-1])
    assert certify(hegel_o2o=truncated)["verdict"] == "HOLD_CONFIRM_PROTOCOL"
    duplicate = [cells[ev.HEGEL]["worlds"][0]] * 128
    assert not certify(hegel_o2o=dict(cells[ev.HEGEL], worlds=duplicate))["gates"]["B1"]
    with pytest.raises(SplitCustodyError):
        certify(flat_rl=dict(cells[ev.FLAT], split="train_diag"))
    assert ev.certify_phase_b_dev(cells)["verdict"] == "HOLD_CONFIRM_PROTOCOL"
    bad = {**audits, ev.GRAPH: dict(audits[ev.GRAPH], prefix_conflicts=1)}
    assert not ev.certify_phase_b_dev(cells, teacher_audits=bad, allow_synthetic=True)["B1"]["teachers"][ev.GRAPH]
    assert not ev.certify_phase_b_dev(cells, teacher_audits=audits, allow_synthetic=True,
                                      audit={"replay_mismatches": 1})["gates"]["B1"]


def test_b1_cutoffs_errors_and_exclusions(experiment):
    cells, audits = experiment
    for k in (*ev._ERRORS, "teacher_exclusions", "prefix_conflicts"):
        assert not ev._b1(cells, audits, {k: 1}, True, allow_synthetic=True)["passed"]

    def check(syntax, terminal):
        stats = dict(cells[ev.R1]["telemetry"], total_decisions=2000,
                     syntax_valid_decisions=syntax, valid_terminal_episodes=terminal)
        changed = {**cells, ev.R1: dict(cells[ev.R1], telemetry=stats)}
        return ev._b1(changed, audits, {}, True, allow_synthetic=True)["passed"]

    assert check(1980, 973)
    assert not check(1979, 973)
    assert not check(1980, 972)


def test_every_b2_b3_inclusive_boundary_and_release_precedence():
    b2 = dict(mean_task_b=F("6.60"), mean_task_a=F("6.40"), solvable_held_out=F(".90"),
              solvable_delivery=F(".90"), mean_stale=F(".02"), stationary_task_b=7,
              episode_execution_failure_rate=F(".02"))
    assert ev._b2_pass(b2)
    for key in b2:
        sign = 1 if key in ("mean_stale", "episode_execution_failure_rate") else -1
        assert not ev._b2_pass({**b2, key: b2[key] + sign * F(1, 1000000)})
    b3 = dict(twin_pairs_correct=7, mean_twin_regret=F(".10"), or_preserved=11,
              or_by_assignment=dict(rebind_1=3, rebind_0=4, keep_0=4), localized=3, second_shocks=7,
              d3_solvable=2, d3_unidentifiable=2, unsupported_off_clamp_deployments=0,
              verified_reuse=F(".20"), spurious_stationary_lifts=0)
    b3["global"] = 4
    assert ev._b3_pass(b3)
    assert ev._b3_pass({**b3, "localized": 4, "global": 3})
    for key, value in b3.items():
        if key == "or_by_assignment":
            for assignment in ev.ASSIGNMENTS:
                assert not ev._b3_pass(dict(b3, or_by_assignment={**value, assignment: 2}))
        elif key in ("unsupported_off_clamp_deployments", "spurious_stationary_lifts", "mean_twin_regret"):
            assert not ev._b3_pass({**b3, key: value + F(1, 1000000)})
        else:
            assert not ev._b3_pass({**b3, key: 0})
    for failed in ("B2", "B3"):
        assert ev._verdict({**dict.fromkeys(("B1", "B2", "B3"), True), failed: False, "B4": False},
                           True) == "HOLD_CONFIRM_NEURAL_CAPABILITY"


def test_graph_strict_noninferiority_and_superiority():
    # All synthetic strata contain exactly one parent, so endpoints equal their means.
    rows = [dict(world_id=i, cluster_id=i, block=i // 3, motif=m, anti_transfer=m == "shock",
                 task_b=7, task_a=7, or_preservation=1, episodes=[dict(cost=1, stale=0)],
                 telemetry=dict(spurious_stationary_lifts=0))
            for i, m in enumerate([ev.CONTROL, "shock", ev.OR] * 2)]
    design = ev._Bootstrap(rows, 100, 0)

    def measure(stationary, shock, other, *, flat_block0=1):
        def rival(gains):
            return [dict(r, task_b=7 - g) for r, g in zip(rows, gains)]

        graph = rival([F(stationary), F(shock), F(other)] * 2)
        flat = rival([flat_block0] * 3 + [1] * 3)
        cross = ev._crossover(design, rows, rows, graph, graph)
        controls = {k: [dict(r, or_preservation=0, task_b=6) for r in rows] for k in ev.CONTROLS}
        return ev._b4(design, {ev.HEGEL: rows, ev.FLAT: flat, ev.R1: flat, ev.GRAPH: graph}, cross, controls)

    assert not measure("-.05", "-.09", "-.10")["graph_noninferiority"]  # exactly -0.08
    assert measure("-.05", "-.09", "-.099999")["passed"]
    assert not measure(0, 1, 1, flat_block0=0)["passed"]  # positive pooled LCB alone is insufficient
    assert not measure(0, 0, 1)["full_thesis_superiority"]  # positive weight effect alone
    assert measure(0, "0.00001", 1)["full_thesis_superiority"]


def test_cli_default_rejects_injected_and_keeps_report_private(experiment, tmp_path):
    cells, audits = experiment
    paths = []
    for name, cell in {**cells, "sft": dict(cells[ev.HEGEL], step=0)}.items():
        path = tmp_path / f"{name}.json"
        ev._write_json(path, cell)
        paths.append(str(path))
    headers = {k: dict(audit=v, arm=k, protocol="g2a_v1", split="train") for k, v in audits.items()}
    teacher_path = tmp_path / "teachers.json"
    teacher_path.write_text(json.dumps(headers))
    assert ev.main(["--certify", "--cells", *reversed(paths), "--teacher-audits", str(teacher_path),
                    "--out-dir", str(tmp_path)]) == 1
    md = (tmp_path / "g2a_neural_dev_report.md").read_text()
    raw = (tmp_path / "g2a_neural_dev_report.json").read_text()
    report = json.loads(raw)
    assert not report["gates"]["B1"] and not report["official_certification_eligible"]
    assert report["verdict"] == "HOLD_CONFIRM_PROTOCOL" and report["verdict"] in md
    assert report["generator"] == "injected" and "Injected generator" in md
    assert report["internalization"][ev.HEGEL]["mean"] == 0
    assert "4,096" in md and "10,000" in md and "delta_M" in md
    for text in (raw, md):
        assert str(tmp_path) not in text and "world_id" not in text and "prompt_text" not in text
        assert cells[ev.HEGEL]["worlds"][0]["world_id"] not in text
    crossed = dict(cells["J_HG"], adapter_sha256="different")
    assert not ev.certify_phase_b_dev({**cells, "J_HG": crossed}, teacher_audits=audits,
                                      allow_synthetic=True)["B1"]["passed"]
    bad_step = dict(cells[ev.HEGEL], step=0)
    with pytest.raises(ValueError, match="renderer"):
        ev.compute_crossover_2x2(cells[ev.HEGEL], cells["J_HG"], cells["J_GH"], cells[ev.GRAPH],
                                 step_0=bad_step, step_16=cells["J_HG"], draws=3)


def test_four_rank_merge_is_identical_and_rejects_missing_or_mixed_shards(worlds, tmp_path):
    sample = worlds[39:43] + worlds[118:124]

    def generate(prompts):
        return ['["S"]'] * len(prompts)

    reference = ev.evaluate_arm_on_worlds(sample, ev.R1, generate)
    for rank in (2, 3, 1):
        ev.evaluate_arm_on_worlds(sample, ev.R1, generate, world_size=4, world_rank=rank, out_dir=tmp_path)
    with pytest.raises(ValueError, match="Missing ranks"):
        ev.merge_eval_shards(tmp_path)
    ev.evaluate_arm_on_worlds(sample, ev.R1, generate, world_size=4, world_rank=0, out_dir=tmp_path)
    assert ev.main(["--merge", str(tmp_path), "--out-dir", str(tmp_path)]) == 0
    assert ev.load_eval_cell(tmp_path / "eval_arm.json") == reference
    path = tmp_path / "eval_shard_rank1.json"
    shard = json.loads(path.read_text())
    for key, value in (("adapter_sha256", "different"), ("worlds", []), ("arm", ev.FLAT),
                       ("control_mode", "episode_reset"), ("generator_kind", "model_bundle"),
                       ("sft_adapter_sha256", "b" * 64), ("dataset_sha256", "c" * 64)):
        path.write_text(json.dumps({**shard, key: value}))
        with pytest.raises(ValueError, match="Incompatible"):
            ev.merge_eval_shards(tmp_path)


@pytest.mark.parametrize("options,limit", [([], 96), (["--max-new-tokens", "384"], 384)])
def test_live_wrapper_cli_lazy_mask_full_turn_and_prompt_overflow(worlds, tmp_path, monkeypatch, options, limit):
    bundle = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda s, **kw: list(s)),
                             digests=ev.LOCKED_G0_DIGESTS, adapter_arm=ev.HEGEL, sft_adapter_sha256="f" * 64)
    masks = set()

    def generate(model, prompts, *, mask, **kwargs):
        assert model is bundle and isinstance(mask, _G2aSyntaxMask) and mask.tokenizer is bundle.tokenizer
        masks.add(mask)
        assert kwargs == dict(greedy=True, syntax_only=True, return_logprobs=False, max_new_tokens=limit)
        assert all("M G" in p for p in prompts)
        if any(p.startswith("t=1/") and p == first for p in prompts):
            raise ValueError("g2a_v1 prompt length 1154 outside 1..1152")
        return [SimpleNamespace(text='["S"]', actor_ids=(1, 2), prefix_ids=(1,) * 800, stop_reason="eos")
                for p in prompts]

    session = G2aNeuralSession(worlds[0], ev.HEGEL)
    session.open_episode()
    first = render_prompt(session, memory_override=ev.GRAPH)
    def load_model(name, *, precision, expected_digests):
        assert name == "base" and precision == "fp16" and expected_digests == ev.LOCKED_G0_DIGESTS
        return bundle

    def load_adapter(model, path, *, arm, mode, expected_stage=None):
        assert model is bundle and mode == "inference" and arm == ev.HEGEL
        sft = path.name == "step_0"
        model.adapter_stage = f"sft_{arm}" if sft else f"rloo_{arm}"
        assert expected_stage is None or expected_stage == model.adapter_stage
        return dict(arm=arm, stage=model.adapter_stage, model_digests=model.digests, sft_updates=64,
                    dataset_sha256="d" * 64, preference_sha256="e" * 64, rloo_updates=0 if sft else 8,
                    adapter_sha256=model.sft_adapter_sha256 if sft else ADAPTERS[arm],
                    sft_adapter_sha256=model.sft_adapter_sha256)

    stub = SimpleNamespace(g2a_generate_batch=generate, DEFAULT_MODEL="base", load_model=load_model,
                           load_g2a_adapter=load_adapter)
    monkeypatch.setitem(sys.modules, "hegel_o2o.g2a.neural_train", stub)
    (tmp_path / "step_0").mkdir()
    args = ["--arm", ev.HEGEL, "--memory-override", ev.GRAPH, "--adapter", str(tmp_path / "step_8"),
            "--out-dir", str(tmp_path), "--world-size", "64", "--world-rank", "0", *options]
    with pytest.raises(SplitCustodyError):
        ev.main([*args, "--split", "D4"])
    with pytest.raises(ValueError, match="max_new_tokens"):
        ev.main([*args, "--max-new-tokens", "385"])
    assert ev.main(args) == 0
    cell = ev.load_eval_cell(tmp_path / "eval_shard_rank0.json")
    assert cell["max_new_tokens"] == limit
    assert len(masks) == 1 and cell["adapter_sha256"] == ADAPTERS[ev.HEGEL]
    assert cell["step"] == cell["rloo_updates"] == 8 and cell["generator_kind"] == "model_bundle"
    assert cell["sft_checkpoint_sha256"] == cell["sft_adapter_sha256"] == bundle.sft_adapter_sha256
    assert cell["worlds"][0]["episodes"][0]["execution_failed"]
    with pytest.raises(ValueError, match="step"):
        ev.main([*args, "--checkpoint", str(tmp_path / "step_8"), "--step", "16"])
    stats = cell["telemetry"]
    assert stats["mean_gen_tokens"] == 2 and stats["max_prompt_tokens"] == 1154
    assert cell["worlds"][1]["telemetry"]["max_prompt_tokens"] == 800
    assert stats["prompt_overflows"] == stats["turn_truncations"] == 1
    assert stats["total_decisions"] == stats["valid_terminal_episodes"] == 15


def test_protocol_rejections_truncations_and_unsupported_d3(worlds):
    with pytest.raises(ValueError, match="crossover"):
        ev.evaluate_arm_on_worlds(worlds[:1], ev.FLAT, memory_override=ev.GRAPH)
    with pytest.raises(ValueError, match="one generated turn"):
        ev.evaluate_arm_on_worlds(worlds[:1], ev.FLAT, lambda p: [])
    invalid = ev.evaluate_arm_on_worlds(worlds[:1], ev.HEGEL, lambda p: ['["S",{"99":"0"}]'] * len(p))
    stats = invalid["telemetry"]
    assert stats["incomplete_literal_rejections"] == 3 * H
    assert stats["valid_terminal_episodes"] == stats["incomplete_literal_acceptances"] == 0
    assert stats["turn_truncations"] == H and stats["syntax_valid_decisions"] == 4 * H
    assert stats["exec_valid_decisions"] == 0
    assert all(e["execution_failed"] for e in invalid["worlds"][0]["episodes"])
    d3 = next(w for w in worlds if not w.solvable)
    unsupported = ev.evaluate_arm_on_worlds([d3], ev.R1, lambda p: ['["S"]'])
    assert unsupported["telemetry"]["unsupported_off_clamp_deployments"] == H
    assert not unsupported["worlds"][0]["d3_success"]
    invalid = ev.evaluate_arm_on_worlds([d3], ev.R1,
                                        lambda p: [SimpleNamespace(text='["S"]', stop_reason="max_new_tokens")])
    stats = invalid["telemetry"]
    assert stats["turn_truncations"] == stats["total_decisions"] == 24 * H
    assert stats["syntax_valid_decisions"] == stats["valid_terminal_episodes"] == 0


def test_stationary_lift_and_unidentified_abstention_are_scored_from_actions(worlds):
    world = next(w for w in worlds if w.motif == ev.CONTROL)
    sensor = world.episodes[0].probes[0].node_id
    root = next(n for n in world.nodes if n.node_id == sensor)
    lift = json.dumps(["L", int(sensor[1:]), str(root.scale), str(root.offset)])
    actions = iter([lift, '["S"]'] + ['["S"]'] * 7)
    result = ev.evaluate_arm_on_worlds([world], ev.HEGEL, lambda prompts: [next(actions)])
    assert result["telemetry"]["spurious_stationary_lifts"] == 1
    assert result["telemetry"]["action_counts"]["schema_lift"] == 1
    unidentifiable = next(w for w in worlds if not w.solvable)
    result = ev.evaluate_arm_on_worlds([unidentifiable], ev.HEGEL, lambda prompts: ['["A"]'])
    assert not result["worlds"][0]["d3_success"]
    assert result["telemetry"]["valid_terminal_episodes"] == H
    assert not any(e["execution_failed"] for e in result["worlds"][0]["episodes"])


def test_b0_real_tokenizer_audits_and_incomplete_histories_fail_closed(experiment):
    cells, _ = experiment
    data = {arm: dict(teacher_actions=2304, teacher_rejected=0, prompt_overflows=0,
                      teacher_truncations=0, max_prompt_tokens=1152) for arm in NEURAL_ARMS}
    audit = dict(datasets=data, budget_version_mismatches=0)
    assert ev.certify_phase_b_dev(cells, audit=audit, allow_synthetic=True)["B1"]["passed"]
    audit["budget_version_mismatches"] = 1
    assert ev.certify_phase_b_dev(cells, audit=audit, allow_synthetic=True)["verdict"] == "HOLD_CONFIRM_PROTOCOL"
    audit["budget_version_mismatches"] = 0
    data[ev.R1]["teacher_rejected"] = 1
    assert not ev.certify_phase_b_dev(cells, audit=audit, allow_synthetic=True)["B1"]["teachers"][ev.R1]
    data[ev.R1]["teacher_rejected"] = 0
    rows = cells[ev.R1]["worlds"].copy()
    rows[-1] = dict(rows[-1], episodes=rows[-1]["episodes"][:-1])
    partial = dict(cells, r1_tool=dict(cells[ev.R1], worlds=rows))
    held = ev.certify_phase_b_dev(partial, audit=audit, allow_synthetic=True)
    assert held["B1"]["primary_episodes"] == 4095
    assert held["verdict"] == "HOLD_CONFIRM_PROTOCOL"


def _certification_fixture(experiment, controls, step):
    """Simulate the trainer's signed-off evidence in memory. No actual GPU run is certified."""
    cells, _ = experiment
    profile = {8: "scaled_8u", 16: "full_16u"}[step]
    banks, headers = {}, {}
    for i, arm in enumerate(NEURAL_ARMS):
        bank = dict(sft_rows=2048, pref_pairs=128, dataset_sha256=f"{10+i:064x}",
                    preference_sha256=f"{20+i:064x}")
        banks[arm] = dict(bank, teacher_actions=2304, teacher_rejected=0, teacher_truncations=0,
                          teacher_exclusions=0, syntax_accepted=2304, truncations=0,
                          prompt_overflows=0, prefix_conflicts=0, max_prompt_tokens=850)
        headers[arm] = dict(bank, arm=arm, split="train", protocol="g2a_v1",
                            provenance=dict(bank, train_blocks=8),
                            audit=dict(worlds=512, clusters=432, episodes=4096, examples=10617,
                                       syntax_accepted=10617, prefix_conflicts=0, illegal_actions=0,
                                       truncations=0, max_prompt_tokens=817))
    b0 = dict(protocol="g2a_v1", B0_CANARY_PASS=True, qualification_profile=profile, datasets=banks,
              projected_gpu_hours_full_16u=32, projected_gpu_hours_scaled_8u=25,
              precision="torch.float16", replay_tolerance=.50, replay_p95_tolerance=.025,
              p50_abs_sampling_replay_logprob_diff=.001, p95_abs_sampling_replay_logprob_diff=.012,
              p99_abs_sampling_replay_logprob_diff=.03, max_abs_sampling_replay_logprob_diff=.306,
              checks=dict(dict.fromkeys(ev._B0_CHECKS, True), rloo_throughput=step == 16),
              model_digests=ev.LOCKED_G0_DIGESTS)

    def stamped(cell):
        arm = cell["arm"]
        sft = f"{30+NEURAL_ARMS.index(arm):064x}"
        return dict(cell, step=step, generator="model_bundle", generator_kind="model_bundle",
                    stage=f"rloo_{arm}", model_digests=ev.LOCKED_G0_DIGESTS,
                    sft_adapter_sha256=sft, sft_checkpoint_sha256=sft, reference_sha256=sft,
                    dataset_sha256=banks[arm]["dataset_sha256"], preference_sha256=banks[arm]["preference_sha256"],
                    sft_updates=64, target_rloo_updates=step, rloo_updates=step, qualification_profile=profile)

    final = {k: stamped(c) for k, c in cells.items()}
    h = final[ev.HEGEL]
    sft = dict(h, stage=f"sft_{ev.HEGEL}", step=0, rloo_updates=0, adapter_sha256=h["sft_adapter_sha256"])
    return dict(cells=final, controls={k: stamped(c) for k, c in controls.items()}, b0_report=b0,
                teacher_audits=headers, step_0={ev.HEGEL: sft})


@pytest.mark.parametrize("step", [8, 16])
def test_production_profiles_and_internalization(experiment, controls, step):
    inputs = _certification_fixture(experiment, controls, step)
    # Step 0 can also supply the matching SFT hash when the sibling was not bundled.
    inputs["cells"][ev.HEGEL].pop("sft_checkpoint_sha256")
    report = ev.certify_phase_b_dev(**inputs)
    assert report["official_certification_eligible"] and not report["synthetic_mode"]
    assert all(report["gates"].values()) and report["B1"]["b0_verified"]
    assert report["verdict"] == "GO_REQUEST_SEALED_CONFIRM_BOUNDED_THESIS"
    assert report["internalization"][ev.HEGEL] == dict(mean=0, ci95_low=0, ci95_high=0)
    assert f"step {step} minus step 0" in ev._markdown(report)
    cells = inputs["cells"]
    cross = ev.compute_crossover_2x2(cells[ev.HEGEL], cells["J_HG"], cells["J_GH"], cells[ev.GRAPH],
                                     step_0=inputs["step_0"][ev.HEGEL], draws=10)
    assert cross["internalization"]["mean"] == 0


@pytest.mark.parametrize("section,name,key,value", [
    ("cells", ev.HEGEL, "generator_kind", "injected"),
    ("cells", "J_GH", "generator_kind", "injected"),
    ("controls", "episode_reset", "generator_kind", "injected"),
    ("step_0", ev.HEGEL, "generator_kind", "injected"),
    ("cells", ev.FLAT, "adapter_sha256", None),
    ("cells", ev.R1, "adapter_sha256", "z" * 64),
    ("cells", "J_HG", "adapter_sha256", "e" * 64),
    ("cells", "J_GH", "sft_adapter_sha256", "e" * 64),
    ("controls", "scope_blind", "sft_adapter_sha256", "e" * 64),
    ("step_0", ev.HEGEL, "adapter_sha256", "e" * 64),
    ("cells", ev.R1, "sft_checkpoint_sha256", "e" * 64),
    ("cells", ev.GRAPH, "model_digests", dict(ev.LOCKED_G0_DIGESTS, tokenizer_sha256="e" * 64)),
    ("cells", ev.GRAPH, "sft_updates", 63),
    ("cells", ev.R1, "rloo_updates", 8),
    ("cells", "J_HG", "target_rloo_updates", 8),
    ("cells", ev.HEGEL, "qualification_profile", "scaled_8u"),
    ("cells", ev.GRAPH, "dataset_sha256", "e" * 64),
    ("controls", "blanket_invalidation", "preference_sha256", "e" * 64),
])
def test_official_b1_rejects_mismatched_cells(experiment, controls, section, name, key, value):
    inputs = _certification_fixture(experiment, controls, 16)
    inputs[section][name][key] = value
    report = ev.certify_phase_b_dev(**inputs)
    assert not report["gates"]["B1"] and not report["official_certification_eligible"]
    assert report["verdict"] == "HOLD_CONFIRM_PROTOCOL"


@pytest.mark.parametrize("fault", ["missing", "failed", "wrong_profile", "unlinked_bank",
                                   "bad_checks", "dummy_b0", "dummy_teacher", "missing_audits"])
def test_official_b1_requires_passing_linked_b0_and_full_teachers(experiment, controls, fault):
    inputs = _certification_fixture(experiment, controls, 16)
    b0 = inputs["b0_report"]
    if fault == "missing":
        inputs.pop("b0_report")
    elif fault == "failed":
        b0["B0_CANARY_PASS"] = False
    elif fault == "wrong_profile":
        b0["qualification_profile"] = "scaled_8u"
    elif fault == "unlinked_bank":
        b0["datasets"][ev.FLAT]["preference_sha256"] = "e" * 64
    elif fault == "bad_checks":
        b0["checks"]["teacher_inclusion"] = False
    elif fault == "dummy_b0":
        b0["datasets"][ev.HEGEL]["teacher_actions"] = 1
    elif fault == "dummy_teacher":
        inputs["teacher_audits"][ev.R1]["audit"] = dict(teacher_actions=1, teacher_rejected=0,
            teacher_truncations=0, prompt_overflows=0, max_prompt_tokens=1)
    else:
        inputs.pop("teacher_audits")
    report = ev.certify_phase_b_dev(**inputs)
    assert not report["gates"]["B1"] and report["verdict"] == "HOLD_CONFIRM_PROTOCOL"


def test_full_teacher_audit_rejects_partial_coverage_and_errors(experiment, controls):
    inputs = _certification_fixture(experiment, controls, 16)
    header = inputs["teacher_audits"][ev.HEGEL]
    bank = inputs["b0_report"]["datasets"][ev.HEGEL]
    assert ev._teacher_ok(ev.HEGEL, header, bank=bank)
    for field in ("episodes", "worlds", "illegal_actions", "prefix_conflicts", "truncations"):
        assert not ev._teacher_ok(ev.HEGEL, dict(header, audit={**header["audit"], field: 1}), bank=bank)
    for field in ("pref_pairs", "sft_rows"):
        assert not ev._teacher_ok(ev.HEGEL, {**header, field: 1}, bank=bank)
    assert not ev._teacher_ok(ev.HEGEL, dict(header, provenance={"train_blocks": 1}), bank=bank)


def test_b2_twelve_forced_terminations_despite_1600_valid_commands(experiment, worlds):
    cells, audits = experiment
    teacher, commands = ArmTeacher(ev.HEGEL), []
    forced = [w for w in worlds[:64] if w.motif == ev.LIFT][:12]
    for w in worlds[:64]:
        session = G2aNeuralSession(w, ev.HEGEL)
        for t in range(H):
            session.open_episode()
            while session.ep is not None:
                if t == H - 1 and w in forced:
                    # Alternate free reads to hit the decision cap without a repeat or budget error.
                    node = session.ep.nodes[session.model_decisions % 2]
                    action = f'["V",{int(node.node_id[1:])}]'
                elif t == H - 1 and w.motif == ev.CONTROL:
                    action = '["S"]'
                else:
                    action = teacher(session)
                commands.append(action)
                assert session.apply_command(action).exec_valid
    turns = iter(commands)
    block = ev.evaluate_arm_on_worlds(block=0, batch_size=1, generate_batch_fn=lambda p: [next(turns)])
    stats = block["telemetry"]
    assert stats["total_decisions"] == stats["exec_valid_decisions"] == stats["syntax_valid_decisions"] == 1600
    assert stats["turn_truncations"] == 12 and stats["valid_terminal_episodes"] == 500
    failures = [e for w in block["worlds"] for e in w["episodes"] if e["execution_failed"]]
    assert len(failures) == 12 and all(e["telemetry"]["total_decisions"] == 24 for e in failures)
    h = _with_rows(cells[ev.HEGEL], block["worlds"] + cells[ev.HEGEL]["worlds"][64:])
    report = ev.certify_phase_b_dev(dict(cells, hegel_o2o=h), teacher_audits=audits, allow_synthetic=True)
    assert report["gates"]["B1"] and not report["gates"]["B2"]
    b2 = report["B2"]["0"]
    assert not b2["passed"] and report["B2"]["1"]["passed"]
    assert b2["episode_execution_failure_rate"] == F(12, 512) == F("0.0234375")
    assert ev._b2_pass(dict(b2, episode_execution_failure_rate=0))


def test_primitive_limit_and_recovered_invalid_command(worlds):
    ids = [int(n.node_id[1:]) for n in worlds[0].nodes[:2]]
    turns = iter([json.dumps(["V"] + [k] * 8) for k in ids * 2] + ["invalid", '["S"]'] + ['["A"]'] * 6)
    cell = ev.evaluate_arm_on_worlds(worlds[:1], generate_batch_fn=lambda p: [next(turns)])
    episodes = cell["worlds"][0]["episodes"]
    assert episodes[0]["execution_failed"] and episodes[0]["telemetry"]["turn_truncations"] == 1
    assert episodes[1]["telemetry"]["exec_valid_decisions"] == 1
    assert not any(e["execution_failed"] for e in episodes[1:])


@pytest.mark.parametrize("mode", ev.CONTROLS)
def test_b4_missing_or_impersonated_control_fails_closed(experiment, controls, mode):
    cells, audits = experiment
    others = {k: v for k, v in controls.items() if k != mode}
    flat = dict(cells[ev.FLAT], control_mode=mode, adapter_sha256=ADAPTERS[ev.HEGEL])
    wrong_tag = dict(controls[mode], control_mode=next(iter(others)))
    wrong_actor = dict(controls[mode], adapter_sha256=ADAPTERS[ev.GRAPH])
    for invalid in (others, {**others, mode: flat}, {**others, mode: wrong_tag}, {**others, mode: wrong_actor}):
        report = ev.certify_phase_b_dev(cells, teacher_audits=audits, controls=invalid, allow_synthetic=True)
        assert not report["gates"]["B4"] and not report["B4"]["control_endpoints"][mode]["verified"]
        assert report["verdict"] == "HOLD_CONFIRM_ARCHITECTURAL_DISCRIMINATION"


@pytest.mark.parametrize("mode,metric,count", [
    ("episode_reset", "persistent_memory", 112),
    ("scope_blind", "anti_transfer", 16),
    ("blanket_invalidation", "or_preservation", 24),
])
def test_b4_controls_use_only_their_prescribed_endpoint(experiment, controls, mode, metric, count):
    cells, audits = experiment
    h = cells[ev.HEGEL]
    rival = controls[mode]
    # Tie the prespecified subset only. The overall Task B gain remains positive.
    def on_endpoint(row):
        if mode == "episode_reset":
            return row["motif"] not in (ev.CONTROL, ev.D3)
        if mode == "scope_blind":
            return row["anti_transfer"]
        return row["motif"] == ev.OR

    rows = [a if on_endpoint(a) else b for a, b in zip(h["worlds"], rival["worlds"])]
    if mode == "blanket_invalidation":
        # Preserve all OR clauses, but spend more on the OR tasks. Task B still favors Hegel.
        for i, r in enumerate(rows):
            if on_endpoint(r):
                episodes = [dict(e) for e in r["episodes"]]
                episodes[0]["cost"] += F(".04")
                episodes[0]["task_b"] -= F(".01")
                episodes[0]["task_a"] -= F(".01")
                rows[i] = dict(r, episodes=episodes, task_a=r["task_a"] - F(".01"),
                               task_b=r["task_b"] - F(".01"))
    tie = _with_rows(rival, rows)
    assert ev.stratified_paired_bootstrap(h, h, tie)["ci95_low"] > 0
    report = ev.certify_phase_b_dev(cells, teacher_audits=audits, controls={**controls, mode: tie},
                                    allow_synthetic=True)
    assert not report["gates"]["B4"]
    b4 = report["B4"]
    assert b4["controls"] == {k: k != mode for k in ev.CONTROLS}
    endpoint = b4["control_endpoints"][mode]
    assert endpoint["verified"] and endpoint["metric"] == metric and endpoint["worlds"] == count
    assert endpoint["mean"] == endpoint["ci95_low"] == endpoint["ci95_high"] == 0


@pytest.mark.parametrize("excess,stale,lifts,passed", [
    ("0.20", 0, 0, True), ("0.200001", 0, 0, False), ("0", 1, 0, False), ("0", 0, 1, False),
])
def test_b4_paired_stationary_cost_and_harm(experiment, controls, excess, stale, lifts, passed):
    cells, audits = experiment
    h = cells[ev.HEGEL]
    rows = h["worlds"].copy()
    i = next(i for i, row in enumerate(rows) if row["motif"] == ev.CONTROL)
    episodes = rows[i]["episodes"].copy()
    last = episodes[-1]  # Commissioning in episode zero already uses the whole budget.
    stats = dict(last["telemetry"], spurious_stationary_lifts=lifts)
    episodes[-1] = dict(last, cost=last["cost"] + F(excess), stale=F(stale), telemetry=stats)
    rows[i] = dict(rows[i], episodes=episodes, telemetry=ev._telemetry(episodes))
    report = ev.certify_phase_b_dev(dict(cells, hegel_o2o=_with_rows(h, rows)),
                                    teacher_audits=audits, controls=controls, allow_synthetic=True)
    b4 = report["B4"]
    assert b4["stationary_gain"] == 0 and b4["passed"] is passed
    check = b4["stationary"]
    assert check["worlds"] == 8 and check["cost_margin"] == F("0.20") and check["passed"] is passed
    assert check["max_world_cost_excess"] == F(excess)
    assert check["hegel_stationary_cost"] - check["graph_stationary_cost"] == F(excess) / 8
    assert check["hegel_stationary_stale"] == stale and check["hegel_stationary_spurious_lifts"] == lifts


def test_control_runtime_modifies_only_hegel_memory(worlds):
    def replay(world, mode):
        # Replay identical primitive histories through the native and intervened renderers.
        s, teacher = G2aNeuralSession(world, ev.HEGEL), ArmTeacher(ev.HEGEL)
        original, commands, modified = [], [], []
        for _ in range(H):
            s.open_episode()
            while s.ep is not None:
                original.append(render_prompt(s))
                commands.append(teacher(s))
                assert s.apply_command(commands[-1]).exec_valid

        def actor(prompts):
            modified.extend(prompts)
            return [commands[len(modified) - 1]]

        cell = ev.evaluate_arm_on_worlds([world], ev.HEGEL, actor, control_mode=mode,
                                         adapter_sha256=ADAPTERS[ev.HEGEL])
        assert cell["control_mode"] == mode and cell["arm"] == ev.HEGEL
        assert cell["adapter_sha256"] == ADAPTERS[ev.HEGEL]
        assert len(original) == len(modified)
        assert all(a.split("\nM H")[0] == b.split("\nM H")[0] for a, b in zip(original, modified))
        return original, modified

    native, reset = replay(worlds[0], "episode_reset")
    assert native[0] == reset[0]
    second = next(i for i, prompt in enumerate(native) if prompt.startswith("t=2/"))
    assert "changed=" in native[second] and "changed=" not in reset[second]
    localized = next(w for w in worlds if w.anti_transfer and ev._second_shock(w) == "localized")
    native, blind = replay(localized, "scope_blind")
    for tag in (" W[", " X["):
        assert any(tag in p for p in native) and not any(tag in p for p in blind)
    native, blanket = replay(next(w for w in worlds if w.motif == ev.OR), "blanket_invalidation")
    assert any(" G[]" not in p for p in native) and all(" G[]" in p for p in blanket)
    assert any(" Q[]" not in p for p in blanket)
    for arm, override, mode in ((ev.FLAT, None, "episode_reset"), (ev.HEGEL, ev.GRAPH, "scope_blind"),
                                (ev.HEGEL, None, "unknown")):
        with pytest.raises(ValueError, match="native Hegel"):
            ev.evaluate_arm_on_worlds(worlds[:1], arm, memory_override=override, control_mode=mode)


def test_certify_cli_reads_trainer_headers_and_control_cells(experiment, controls, tmp_path):
    inputs = _certification_fixture(experiment, controls, 8)
    b0 = tmp_path / "b0_canary_report.json"
    ev._write_json(b0, inputs["b0_report"])
    for arm, header in inputs["teacher_audits"].items():
        (tmp_path / f"g2a_train_{arm}.json").write_text(json.dumps(header) + "\n{}\n")
    args = ["--certify", "--b0-report", str(b0), "--teacher-audits", str(tmp_path),
            "--out-dir", str(tmp_path), "--cells"]
    for name, cell in {**inputs["cells"], "sft": inputs["step_0"][ev.HEGEL]}.items():
        path = tmp_path / f"{name}.json"
        ev._write_json(path, cell)
        args.append(str(path))
    for name, control in inputs["controls"].items():
        path = tmp_path / f"{name}.json"
        ev._write_json(path, control)
        args.extend(["--control", name, str(path)])
    assert ev.main(args) == 0
    report = json.loads((tmp_path / "g2a_neural_dev_report.json").read_text())
    assert report["official_certification_eligible"] and report["step"] == 8
    md = (tmp_path / "g2a_neural_dev_report.md").read_text()
    assert "step 8 minus step 0" in md and "OR preservation rate" in md
    assert "0.20" in md and all(mode in md for mode in ev.CONTROLS)


@pytest.mark.parametrize("bad_field", [
    {"world_size": 1},
    {"precision": "torch.float32"},
    {"nvml_peak_gib": 12.3},
    {"nvml_peak_gib_by_rank": [8.1, 8.2, 9.6, 8.0]},
    {"gpu_uuids": ["GPU-1", "GPU-1", "GPU-2", "GPU-3"]},
    {"sibling_leaks": 1},
    {"budget_version_mismatches": 1},
    {"max_abs_sampling_replay_logprob_diff": 0.05, "replay_tolerance": 0.01},
])
def test_b0_ok_rejects_contradictory_hardware_measurements(experiment, controls, bad_field):
    b0 = dict(_certification_fixture(experiment, controls, 16)["b0_report"], **bad_field)
    assert not ev._b0_ok(b0)


@pytest.mark.parametrize("step", [8, 16])
def test_b0_reconciles_both_token_replay_limits_even_without_reported_tolerances(experiment, controls, step):
    b0 = _certification_fixture(experiment, controls, step)["b0_report"]
    p95, maximum = "p95_abs_sampling_replay_logprob_diff", "max_abs_sampling_replay_logprob_diff"
    b0.update({p95: .025, maximum: .50})
    assert ev._b0_ok(b0)
    assert not ev._b0_ok(dict(b0, replay_tolerance=.51))
    assert not ev._b0_ok(dict(b0, replay_p95_tolerance=.03))
    del b0["replay_tolerance"], b0["replay_p95_tolerance"]
    assert ev._b0_ok(b0)
    for key in (p95, maximum):
        assert not ev._b0_ok({k: v for k, v in b0.items() if k != key})
        for value in (b0[key] + 1e-7, -1, float("nan"), None, False, "0"):
            assert not ev._b0_ok({**b0, key: value})
    assert not ev._b0_ok({**b0, maximum: .02})


def test_evaluate_rejects_stale_checkpoint_metadata_against_live_weights(worlds):
    import torch
    from types import SimpleNamespace

    param = torch.nn.Parameter(torch.ones(2, 2))
    bundle = SimpleNamespace(
        adapter_arm=ev.HEGEL,
        adapter_stage="rloo_hegel_o2o",
        sft_adapter_sha256="a" * 64,
        digests=dict(ev.LOCKED_G0_DIGESTS),
        trainable={"w": param},
        training_provenance={"adapter_sha256": "b" * 64},
        tokenizer=None,
    )
    stale_meta = {
        "arm": ev.HEGEL,
        "stage": "rloo_hegel_o2o",
        "model_digests": dict(ev.LOCKED_G0_DIGESTS),
        "sft_adapter_sha256": "a" * 64,
        "adapter_sha256": "c" * 64,
        "rloo_updates": 8,
    }
    with pytest.raises(ValueError, match="Stale checkpoint metadata"):
        ev.evaluate_arm_on_worlds(worlds[:1], ev.HEGEL, bundle=bundle, checkpoint_metadata=stale_meta)
