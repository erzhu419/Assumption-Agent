"""CPU-only checks of the public generation boundary and frozen DEV gates."""

import json
import sys
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
from functools import lru_cache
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
    for b, score, reuse in (("0", "7.319140625", "0.3142578125"), ("1", "7.321328125", "0.3267578125")):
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


@pytest.fixture(scope="module")
def normalized_pair(worlds):
    def run(arm, command):
        def generate(prompts):
            assert all("\nM X" in prompt for prompt in prompts)
            return [command] * len(prompts)

        return ev.evaluate_arm_on_worlds(worlds, arm, generate, adapter_sha256=ADAPTERS[arm],
                                         header_controlled=True)
    return {ev.HEGEL: run(ev.HEGEL, '["S"]'), ev.GRAPH: run(ev.GRAPH, '["A"]')}


def test_full_and_hold_verdict_paths(experiment, worlds, controls, normalized_pair):
    cells, audits = experiment

    def certify(header=None, **changes):
        return ev.certify_phase_b_dev({**cells, **changes}, teacher_audits=audits, controls=controls,
                                      allow_synthetic=True, header_controlled_cells=header)

    # Synthetic interventions use entire measured histories, leaving pair/episode alignment intact.
    weaker_graph = dict(cells[ev.FLAT], arm=ev.GRAPH, adapter_sha256=ADAPTERS[ev.GRAPH])
    changes = dict(graph_cache=weaker_graph, J_HG=dict(weaker_graph, arm=ev.HEGEL,
                   memory_override=ev.GRAPH, adapter_sha256=ADAPTERS[ev.HEGEL]))
    bounded = certify(**changes)
    assert bounded["crossover"]["J_HH - J_GG"]["ci95_low"] > 0
    assert not bounded["B4"]["full_thesis_superiority"]
    assert bounded["verdict"] == "SYNTHETIC_GO_REQUEST_SEALED_CONFIRM_BOUNDED_THESIS"
    assert bounded["legacy_B4_v1_verdict"] == "SYNTHETIC_GO_REQUEST_SEALED_CONFIRM_FULL_THESIS"
    declaration = dict(verified=True, preregistered=True, ci95_low="1/10000")
    invalid = ev.certify_phase_b_dev({**cells, **changes}, teacher_audits=audits, controls=controls,
                                     allow_synthetic=True, header_controlled_contrast=declaration)
    assert not invalid["B4"]["header_controlled_contrast"]["verified"]
    assert invalid["verdict"] == certify(declaration, **changes)["verdict"] == bounded["verdict"]
    full = certify(normalized_pair, **changes)
    assert full["crossover"]["delta_M"]["mean"] > 0 and full["B4"]["full_thesis_superiority"]
    assert full["verdict"] == "SYNTHETIC_GO_REQUEST_SEALED_CONFIRM_FULL_THESIS"
    contrast = full["B4"]["header_controlled_contrast"]
    assert contrast["verified"] and contrast["worlds"] == 128 and contrast["draws"] == 10000
    assert contrast["ci95_low"] > 0
    hh, gg = normalized_pair[ev.HEGEL], normalized_pair[ev.GRAPH]
    for k, v in ev.stratified_paired_bootstrap(worlds, hh, gg).items():
        assert contrast[k] == v
    tied = certify((hh, dict(hh, arm=ev.GRAPH, adapter_sha256=ADAPTERS[ev.GRAPH])), **changes)
    assert tied["B4"]["header_controlled_contrast"]["ci95_low"] == 0
    assert tied["verdict"] == bounded["verdict"]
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


def test_header_pair_requires_matching_full_dev_histories(experiment, normalized_pair, worlds):
    cells, _ = experiment
    hh, gg = normalized_pair[ev.HEGEL], normalized_pair[ev.GRAPH]
    assert ev._header_contrast((hh, gg), cells) == (hh, gg)
    for fault in (dict(split="train_diag"), dict(adapter_sha256="d" * 64), dict(mask_current_witnesses=True),
                  dict(mask_historical_scope=True), dict(memory_header_override="M H"), dict(max_new_tokens=1),
                  dict(memory_override=ev.GRAPH), dict(step=8), dict(worlds=hh["worlds"][:-1]),
                  dict(telemetry=dict(hh["telemetry"], replay_mismatches=1))):
        assert ev._header_contrast(({**hh, **fault}, gg), cells) is None
    for options in (dict(arm=ev.FLAT), dict(control_mode="scope_blind"), dict(mask_current_witnesses=True),
                    dict(memory_override=ev.GRAPH), dict(block=1), dict(worlds=worlds[:-1])):
        with pytest.raises(SplitCustodyError):
            ev.evaluate_arm_on_worlds(header_controlled=True, **options)


def test_b1_cutoffs_errors_and_exclusions(experiment):
    cells, audits = experiment
    for k in (*ev._ERRORS, "teacher_exclusions", "prefix_conflicts"):
        assert not ev._b1(cells, audits, {k: 1}, True, allow_synthetic=True)["passed"]
    errors = dict(cells[ev.R1]["telemetry"], replay_mismatches=1)
    changed = dict(cells, r1_tool=dict(cells[ev.R1], telemetry=errors))
    b1 = ev._b1(changed, audits, dict(replay_mismatches=-1), True, allow_synthetic=True)
    assert not b1["passed"] and b1["errors"]["replay_mismatches"] == 1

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

    def measure(stationary, shock, other, *, flat_block0=1, header=None):
        def rival(gains):
            return [dict(r, task_b=7 - g) for r, g in zip(rows, gains)]

        graph = rival([F(stationary), F(shock), F(other)] * 2)
        flat = rival([flat_block0] * 3 + [1] * 3)
        cross = ev._crossover(design, rows, rows, graph, graph)
        controls = {k: [dict(r, or_preservation=0, task_b=6) for r in rows] for k in ev.CONTROLS}
        return ev._b4(design, {ev.HEGEL: rows, ev.FLAT: flat, ev.R1: flat, ev.GRAPH: graph},
                      cross, controls, header_controlled_cells=header)

    assert not measure("-.05", "-.09", "-.10")["graph_noninferiority"]  # exactly -0.08
    assert measure("-.05", "-.09", "-.099999")["passed"]
    assert not measure(0, 1, 1, flat_block0=0)["passed"]  # positive pooled LCB alone is insufficient
    assert not measure(0, 0, 1)["full_thesis_superiority"]  # positive weight effect alone
    good = dict(verified=True, preregistered=True, ci95_low=F(".00001"))
    legacy = measure(0, "0.00001", 1, header=good)
    assert legacy["legacy_full_thesis_superiority"] and not legacy["full_thesis_superiority"]
    assert not measure(0, 0, 1)["legacy_full_thesis_superiority"]
    assert not measure(0, 0, 0, header=good)["full_thesis_superiority"]
    assert not measure(0, 1, 1, header=good, flat_block0=0)["full_thesis_superiority"]
    for bad in (None, dict(good, verified=False), dict(good, preregistered=False),
                dict(good, ci95_low=0), dict(good, ci95_low=-1), dict(good, ci95_low=float("nan"))):
        assert not measure(0, 1, 1, header=bad)["full_thesis_superiority"]


def test_cli_default_rejects_injected_and_keeps_report_private(experiment, tmp_path):
    cells, audits = experiment
    paths = []
    for name, cell in {**cells, "sft": dict(cells[ev.HEGEL], step=0),
                       "graph_sft": dict(cells[ev.GRAPH], step=0)}.items():
        path = tmp_path / f"{name}.json"
        ev._write_json(path, cell)
        paths.append(str(path))
    headers = {k: dict(audit=v, arm=k, protocol="g2a_v2", split="train") for k, v in audits.items()}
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
    assert not report["B1"]["stage3_verified"]
    assert "4,096" in md and "Stage 3 authorization" in md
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
    for args in (["--merge", str(tmp_path), "--split", "train_diag"],
                 ["--certify-diag", "stage2", "--cells", str(tmp_path)]):
        with pytest.raises(SplitCustodyError):
            ev.main([*args, "--out-dir", str(tmp_path)])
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
    stage3 = dict(_stage3_authorization(8), max_new_tokens=limit)
    checkpoint = stage3["checkpoints"][ev.HEGEL]
    bundle = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda s, **kw: list(s)),
                             digests=ev.LOCKED_G0_DIGESTS, adapter_arm=ev.HEGEL,
                             sft_adapter_sha256=checkpoint["sft_adapter_sha256"])
    masks = set()

    def generate(model, prompts, *, mask, **kwargs):
        assert model is bundle and isinstance(mask, _G2aSyntaxMask) and mask.tokenizer is bundle.tokenizer
        masks.add(mask)
        assert kwargs == dict(greedy=True, syntax_only=True, return_logprobs=False, max_new_tokens=limit)
        assert all("M G" in p for p in prompts)
        if any(p.startswith("t=1/") and p == first for p in prompts):
            raise ValueError("g2a_v2 prompt length 1154 outside 1..1152")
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
        assert path.name == "step_8"
        model.adapter_stage = f"rloo_{arm}"
        assert expected_stage is None or expected_stage == model.adapter_stage
        return dict(arm=arm, stage=model.adapter_stage, protocol=ev.PROTOCOL,
                    renderer_version=ev.RENDERER_VERSION, repair_mode="affine", model_digests=model.digests,
                    sft_updates=256, sft_target_updates=256, rloo_updates=8, target_rloo_updates=8,
                    dataset_sha256="d" * 64, preference_sha256="e" * 64, qualification_profile="scaled_8u",
                    adapter_sha256=ADAPTERS[arm], reference_sha256=model.sft_adapter_sha256,
                    sft_adapter_sha256=model.sft_adapter_sha256, sft_checkpoint_sha256=model.sft_adapter_sha256)

    stub = SimpleNamespace(g2a_generate_batch=generate, DEFAULT_MODEL="base", load_model=load_model,
                           load_g2a_adapter=load_adapter)
    monkeypatch.setitem(sys.modules, "hegel_o2o.g2a.neural_train", stub)
    (tmp_path / "step_0").mkdir()
    args = ["--arm", ev.HEGEL, "--memory-override", ev.GRAPH, "--adapter", str(tmp_path / "step_8"),
            "--out-dir", str(tmp_path), "--world-size", "64", "--world-rank", "0", *options]
    with pytest.raises(SplitCustodyError):
        ev.main([*args, "--split", "D4"])
    with pytest.raises(SplitCustodyError, match="stage3-report"):
        ev.main(args)
    path = tmp_path / "stage3.json"
    args.extend(["--stage3-report", str(path)])
    with monkeypatch.context() as guard:
        guard.setattr(ev, "evaluation_worlds", lambda *a, **kw: pytest.fail("DEV was opened"))
        for fault in (dict(passed=False), dict(official_authorization_eligible=False), dict(repair_mode="ast"),
                      dict(checkpoints={**stage3["checkpoints"], ev.HEGEL: dict(checkpoint, adapter_sha256="e" * 64)})):
            ev._write_json(path, {**stage3, **fault})
            with pytest.raises(SplitCustodyError, match="Stage 3"):
                ev.main(args)
    ev._write_json(path, stage3)
    with pytest.raises(ValueError, match="max_new_tokens"):
        ev.main([*args, "--max-new-tokens", "385"])
    b0 = tmp_path / "b0.json"
    ev._write_json(b0, _qualification_fixture(8)[0])
    with pytest.raises(ValueError, match="48 GPU-hour cap"):
        ev.main([*args, "--b0-report", str(b0), "--prior-gpu-hours", "47.60"])
    assert not masks
    assert ev.main(args) == 0
    with pytest.raises(FileExistsError, match="once-only custody guard"):
        ev.main(args)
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
    assert stats["terminal_forcing_reasons"] == {"prompt_overflow": 1}
    assert stats["forced_abstention_episodes"] == 1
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
    assert stats["terminal_forcing_reasons"] == {"repeat_limit": H}
    assert stats["exec_valid_decisions"] == 0
    assert all(e["execution_failed"] for e in invalid["worlds"][0]["episodes"])
    d3 = next(w for w in worlds if not w.solvable)
    unsupported = ev.evaluate_arm_on_worlds([d3], ev.R1, lambda p: ['["S"]'])
    assert unsupported["telemetry"]["unsupported_off_clamp_deployments"] == H
    assert not unsupported["worlds"][0]["d3_success"]
    invalid = ev.evaluate_arm_on_worlds([d3], ev.R1,
                                        lambda p: [SimpleNamespace(text='["S"]', stop_reason="max_new_tokens")])
    stats = invalid["telemetry"]
    # Truncated turns are submitted as the same malformed attempt, including on the fourth turn.
    assert stats["turn_truncations"] == stats["total_decisions"] == 4 * H
    assert stats["syntax_valid_decisions"] == stats["valid_terminal_episodes"] == 0
    assert stats["terminal_forcing_reasons"] == {"repeat_limit": H}


def test_clean_recovered_and_forced_probe_histograms_across_shards(tmp_path):
    sample = ev.evaluation_worlds("train_diag")[:4]

    def generate(prompts):
        actions = []
        for p in prompts:
            if p.startswith("t=1/") and ":probe" in p:
                actions.append('["S"]')
            elif p.startswith(("t=1/", "t=2/")):
                node = int(p.split("\nD ")[1].partition(":")[0])
                actions.append(f'["O",{node},"999999"]')
            else:
                actions.append('["A"]')
        return actions

    reference = ev.evaluate_arm_on_worlds(sample, generate_batch_fn=generate, split="train_diag")
    for rank in (1, 0):
        ev.evaluate_arm_on_worlds(sample, generate_batch_fn=generate, split="train_diag", world_rank=rank,
                                  world_size=2, out_dir=tmp_path)
    assert ev.merge_eval_shards(tmp_path) == reference
    first, second, third = reference["worlds"][0]["episodes"][:3]
    assert [first["telemetry"][k] for k in ev._TERMINALS] == [1, 0, 1, 0]
    assert first["telemetry"]["first_error_counts"] == {"probe": 1}
    assert [second["telemetry"][k] for k in ev._TERMINALS] == [0, 0, 0, 1]
    assert [third["telemetry"][k] for k in ev._TERMINALS] == [1, 1, 0, 0]
    stats = reference["telemetry"]
    assert stats["first_error_counts"] == {"probe": 8}
    assert stats["terminal_forcing_reasons"] == {"repeat_limit": 4}
    assert [stats[k] for k in ev._TERMINALS] == [28, 24, 4, 4]
    assert stats["by_episode"]["0"]["valid_terminal_rate"] == 1
    assert stats["by_episode"]["1"]["valid_terminal_rate"] == 0
    assert sum(t["mean_task_b"] for t in stats["by_episode"].values()) == ev._mean(
        r["task_b"] for r in reference["worlds"])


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


def test_attempted_lifts_count_rejections_and_recovery_once_per_episode(diag_teachers):
    world = next(w for w in ev.evaluation_worlds(ev.DIAG) if w.motif == ev.CONTROL)
    key = world.episodes[0].probes[0].node_id
    sensor = next(n for n in world.nodes if n.node_id == key)

    def lift(offset):
        return json.dumps(["L", int(key[1:]), str(sensor.scale), str(sensor.offset + offset)])

    # Bad write, another rejected L, then a valid actor terminal. The next
    # episode hits the repeat cap. Neither forced terminals nor repeated
    # rejections should inflate the episode recovery count.
    script = iter([lift(1), lift(1), '["S"]', *([lift(1)] * 4), lift(0), '["S"]', *(['["A"]'] * (H - 3))])
    cell = ev.evaluate_arm_on_worlds([world], generate_batch_fn=lambda _: [next(script)], split=ev.DIAG)
    stats = cell["telemetry"]
    first, second, third = cell["worlds"][0]["episodes"][:3]
    assert first["telemetry"]["first_error_counts"] == {"write": 1}
    assert first["telemetry"]["action_counts"]["recovered_after_rejected_lift"] == 1
    assert second["execution_failed"] and second["telemetry"]["action_counts"]["recovered_after_rejected_lift"] == 0
    assert third["telemetry"]["accepted_lifts"] == 1
    assert [stats["action_counts"][k] for k in ev._LIFT_COUNTS] == [7, 6, 1]
    baseline = diag_teachers[ev.HEGEL]
    rows = [cell["worlds"][0] if r["world_id"] == world.world_id else r for r in baseline["worlds"]]
    report = ev.summarize_mastery_diagnostics(_with_rows(baseline, rows))
    assert report["p_construct"] == F(report["accepted_lifts"], report["accepted_lifts"] + 6)
    assert report["p_recover"] == F(1, 2)


def test_b0_real_tokenizer_audits_and_incomplete_histories_fail_closed(experiment):
    cells, _ = experiment
    data = {arm: dict(teacher_actions=8448, teacher_rejected=0, prompt_overflows=0,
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


def _provenance_digest(provenance):
    from hashlib import sha256

    from hegel_o2o.g2a.neural_data import _json_line

    return sha256(_json_line(provenance).encode()).hexdigest()


def _qualification_fixture(step):
    """Production-shaped TRAIN headers and B0 report, with simulated measurements."""
    from hegel_o2o.g2a.neural_data import (
        B0_REQUIRED_CHECKS, _train_coverage, _world_ids_sha256, project_run2_gpu_hours,
    )

    profile = {8: "scaled_8u", 16: "full_16u"}[step]
    banks, headers = {}, {}
    coverage = _world_ids_sha256(_train_coverage(8)[0])
    for i, arm in enumerate(NEURAL_ARMS):
        bank = dict(sft_rows=8192, repair_mode="affine", pref_pairs=128, dataset_sha256=f"{10+i:064x}",
                    preference_sha256=f"{20+i:064x}", protocol=ev.PROTOCOL)
        banks[arm] = dict(bank, renderer_version=ev.RENDERER_VERSION,
                          teacher_actions=8448, teacher_rejected=0, teacher_truncations=0,
                          teacher_exclusions=0, syntax_accepted=8448, truncations=0,
                          prompt_overflows=0, prefix_conflicts=0, max_prompt_tokens=850)
        provenance = dict(bank, arm=arm, train_blocks=8, renderer_version=ev.RENDERER_VERSION,
                          world_count=512, cluster_count=432, world_ids_sha256=coverage,
                          alt_view_fraction=.1 if arm in (ev.HEGEL, ev.GRAPH) else 0.0,
                          seed=0, tokenizer_kind="hf",
                          tokenizer_sha256=ev.LOCKED_G0_DIGESTS["tokenizer_sha256"],
                          chat_template_sha256=ev.LOCKED_G0_DIGESTS["chat_template_sha256"])
        headers[arm] = dict(bank, arm=arm, split="train", provenance=provenance,
                            provenance_sha256=_provenance_digest(provenance),
                            audit=dict(repair_mode="affine", worlds=512, clusters=432, episodes=4096, examples=10617,
                                       world_ids_sha256=coverage, unique_preference_pairs=128,
                                       syntax_accepted=10617, prefix_conflicts=0, illegal_actions=0,
                                       truncations=0, max_prompt_tokens=817))
    rloo = .5 if step == 16 else .25
    b0 = dict(protocol=ev.PROTOCOL, renderer_version=ev.RENDERER_VERSION, repair_mode="affine",
              world_size=4, nvml_peak_gib=9.5, nvml_peak_gib_by_rank=[8, 8.5, 9, 9.5], max_new_tokens=96,
              gpu_uuids=[f"GPU-{i}" for i in range(4)], B0_CANARY_PASS=True,
              qualification_profile=profile, datasets=banks,
              dataset_sha256={arm: b["dataset_sha256"] for arm, b in banks.items()},
              preference_sha256={arm: b["preference_sha256"] for arm, b in banks.items()},
              sibling_leaks=0, budget_version_mismatches=0, rollout_prompt_overflows=0,
              precision="torch.float16", replay_tolerance=.50, replay_p95_tolerance=.025,
              p50_abs_sampling_replay_logprob_diff=.001, p95_abs_sampling_replay_logprob_diff=.012,
              p99_abs_sampling_replay_logprob_diff=.03, max_abs_sampling_replay_logprob_diff=.306,
              checks=dict(dict.fromkeys(B0_REQUIRED_CHECKS, True), rloo_throughput=step == 16),
              digests=ev.LOCKED_G0_DIGESTS.copy(), model_digests=ev.LOCKED_G0_DIGESTS.copy(),
              elapsed_seconds=600, sft_rows_per_sec=5, sampled_episodes_per_sec=rloo, eval_episodes_per_sec=1,
              **project_run2_gpu_hours(600, 5, rloo, 1))
    return b0, headers


def _stamped_inputs(experiment, controls, step):
    """Simulate the trainer's signed-off evidence in memory. No actual GPU run is certified."""
    cells, _ = experiment
    b0, headers = _qualification_fixture(step)
    banks, profile = b0["datasets"], b0["qualification_profile"]

    def stamped(cell):
        arm = cell["arm"]
        sft = f"{30+NEURAL_ARMS.index(arm):064x}"
        return dict(cell, step=step, repair_mode="affine", generator="model_bundle", generator_kind="model_bundle",
                    stage=f"rloo_{arm}", model_digests=ev.LOCKED_G0_DIGESTS.copy(),
                    sft_rows=8192, pref_pairs=128, max_new_tokens=b0["max_new_tokens"],
                    sft_adapter_sha256=sft, sft_checkpoint_sha256=sft, reference_sha256=sft,
                    dataset_sha256=banks[arm]["dataset_sha256"], preference_sha256=banks[arm]["preference_sha256"],
                    sft_updates=256, sft_target_updates=256, target_rloo_updates=step,
                    rloo_updates=step, qualification_profile=profile)

    final = {k: stamped(c) for k, c in cells.items()}
    sft = {arm: dict(final[arm], stage=f"sft_{arm}", step=0, rloo_updates=0, reference_sha256="f" * 64,
                     adapter_sha256=final[arm]["sft_adapter_sha256"]) for arm in (ev.HEGEL, ev.GRAPH)}
    return dict(cells=final, controls={k: stamped(c) for k, c in controls.items()}, b0_report=b0,
                teacher_audits=headers, step_0=sft)


@lru_cache(maxsize=2)
def _stage3_authorization(step):
    return ev.certify_train_diag_stage("stage3", **_stage3_inputs(_diag_histories(), step))


def _certification_fixture(experiment, controls, step):
    return dict(_stamped_inputs(experiment, controls, step), stage3_report=deepcopy(_stage3_authorization(step)))


@pytest.mark.parametrize("step", [8, 16])
def test_production_profiles_and_internalization(experiment, controls, step):
    inputs = _certification_fixture(experiment, controls, step)
    report = ev.certify_phase_b_dev(**inputs)
    assert report["official_certification_eligible"] and not report["synthetic_mode"]
    assert all(report["gates"].values()) and report["B1"]["b0_verified"]
    assert report["B1"]["stage3_verified"] and set(report["internalization"]) == {ev.HEGEL, ev.GRAPH}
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
    ("cells", ev.GRAPH, "sft_target_updates", 128),
    ("cells", ev.HEGEL, "protocol", "g2a_v1"),
    ("cells", ev.R1, "renderer_version", "g2a_v2_r1"),
    ("cells", ev.FLAT, "repair_mode", "ast"),
    ("controls", "scope_blind", "repair_mode", "ast"),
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


@pytest.mark.parametrize("section,name", [
    ("cells", ev.HEGEL), ("cells", "J_GH"), ("step_0", ev.GRAPH), ("controls", "scope_blind"),
])
@pytest.mark.parametrize("key,value", [("mask_current_witnesses", True), ("mask_historical_scope", True),
                                       ("memory_header_override", "M X")])
def test_dev_attribution_overrides_raise_before_certification(experiment, controls, section, name, key, value):
    inputs = _certification_fixture(experiment, controls, 16)
    inputs[section][name][key] = value
    with pytest.raises(SplitCustodyError, match="Attribution overrides are forbidden in official DEV certification"):
        ev.certify_phase_b_dev(**inputs)


@pytest.mark.parametrize("arm", [ev.HEGEL, ev.GRAPH])
def test_dev_requires_both_initial_cells(experiment, controls, arm):
    inputs = _certification_fixture(experiment, controls, 8)
    initial = inputs["step_0"].pop(arm)
    assert ev._stage3_ok(inputs["stage3_report"], arm, initial, 0, 96)
    assert not ev._stage3_ok(inputs["stage3_report"], arm, dict(initial, adapter_sha256="d" * 64), 0, 96)
    report = ev.certify_phase_b_dev(**inputs)
    assert not report["B1"]["complete"] and not report["B1"]["checkpoints"][f"{arm}_step_0"]
    assert not report["gates"]["B1"] and not report["official_certification_eligible"]


def test_checkpoint_evidence_cannot_be_filled_in_from_other_cells(experiment, controls):
    inputs = _certification_fixture(experiment, controls, 16)
    h, sft = inputs["cells"][ev.HEGEL], inputs["step_0"][ev.HEGEL]
    for cell in (h, sft):
        for key in ("renderer_version", "repair_mode", "sft_rows", "pref_pairs", "sft_checkpoint_sha256",
                    "dataset_sha256", "preference_sha256", "model_digests"):
            partial = cell.copy()
            del partial[key]
            assert not ev._checkpoint_ok(partial, h, sft, inputs["b0_report"], initial=cell is sft), key
    del h["sft_checkpoint_sha256"]
    report = ev.certify_phase_b_dev(**inputs)
    assert not report["gates"]["B1"]
    assert report["provenance"]["checkpoints"][ev.HEGEL]["sft_checkpoint_sha256"] is None


@pytest.mark.parametrize("fault", ["missing", "stage", "mode", "failed", "synthetic", "step",
                                   "flags_only", "contradictory", *NEURAL_ARMS])
def test_dev_b1_requires_matching_official_stage3(experiment, controls, fault):
    inputs = _certification_fixture(experiment, controls, 8)
    stage = inputs["stage3_report"]
    if fault == "missing":
        del inputs["stage3_report"]
    elif fault in NEURAL_ARMS:
        stage["checkpoints"][fault]["adapter_sha256"] = "e" * 64
    elif fault == "step":
        stage["checkpoints"][ev.GRAPH]["step"] = 16
    elif fault == "flags_only":
        del stage["arms"], stage["attribution"]
    elif fault == "contradictory":
        stage.update(worlds=0, attribution=None)
        stage["arms"][ev.HEGEL]["passed"] = False
    else:
        stage.update({"stage": dict(stage="stage2"), "mode": dict(repair_mode="ast"),
                      "failed": dict(passed=False), "synthetic": dict(official_authorization_eligible=False)}[fault])
    report = ev.certify_phase_b_dev(**inputs)
    assert not report["B1"]["stage3_verified"] and not report["gates"]["B1"]
    assert not report["official_certification_eligible"] and report["verdict"] == "HOLD_CONFIRM_PROTOCOL"


def test_stage3_authorization_checks_all_arms_and_attribution_for_one_dev_actor():
    checkpoint = _stage3_inputs(_diag_histories())["cells"][ev.HEGEL]
    original = _stage3_authorization(8)
    assert ev._stage3_ok(original, ev.HEGEL, checkpoint, 8, 96)
    for path in (
        ("worlds",), ("arms", ev.R1), ("arms", ev.GRAPH, "passed"),
        ("arms", ev.HEGEL, "B2", "passed"), ("arms", ev.HEGEL, "B3", "passed"),
        ("arms", ev.HEGEL, "checks", "B2"), ("arms", ev.HEGEL, "checks", "B3"),
        ("attribution", "passed"), ("attribution", "header_swap"), ("attribution", "content_swap"),
        ("attribution", "content_swap", 0, "baseline"), ("attribution", "header_swap", 0, "intervention"),
        ("attribution", "witness_matrix"), ("attribution", "witness_matrix", 0, "cells", "01"),
        ("attribution", "witness_matrix", 0, "cells", "11", "task_b"),
        ("checkpoints", ev.FLAT, "reference_sha256"),
    ):
        report = deepcopy(original)
        record = report
        for key in path[:-1]:
            record = record[key]
        del record[path[-1]]
        assert not ev._stage3_ok(report, ev.HEGEL, checkpoint, 8, 96), path
    for key, value in (("adapter_sha256", "e" * 64), ("step", 16), ("repair_mode", "ast")):
        report = deepcopy(original)
        report["checkpoints"][ev.GRAPH][key] = value
        assert not ev._stage3_ok(report, ev.HEGEL, checkpoint, 8, 96), key


@pytest.mark.parametrize("section,name", [
    *(("cells", name) for name in ev.CELLS),
    *(("controls", name) for name in ev.CONTROLS),
    ("step_0", ev.HEGEL), ("step_0", ev.GRAPH),
])
@pytest.mark.parametrize("limit", [None, 1])
def test_budget_parity_on_every_comparator(experiment, controls, section, name, limit):
    inputs = _certification_fixture(experiment, controls, 16)
    cell = inputs[section][name]
    if limit is None:
        del cell["max_new_tokens"]
    else:
        cell["max_new_tokens"] = limit
    report = ev.certify_phase_b_dev(**inputs)
    key = f"{name}_step_0" if section == "step_0" else name
    assert not report["B1"]["checkpoints"][key]
    assert not report["gates"]["B1"] and not report["gates"]["B4"]
    if section == "controls":
        assert not report["B4"]["control_endpoints"][name]["verified"]


def test_one_token_reset_cannot_create_architectural_win(experiment, controls, worlds):
    inputs = _certification_fixture(experiment, controls, 16)
    bad = ev.evaluate_arm_on_worlds(worlds, ev.HEGEL, lambda prompts: ["["] * len(prompts),
                                    control_mode="episode_reset", max_new_tokens=1)
    assert bad["telemetry"]["forced_abstention_episodes"] == 1024
    reset = inputs["controls"]["episode_reset"]
    reset.update(worlds=bad["worlds"], telemetry=bad["telemetry"], max_new_tokens=1)
    for synthetic in (False, True):
        report = ev.certify_phase_b_dev(**inputs, allow_synthetic=synthetic)
        assert not report["B1"]["token_budget_verified"]["episode_reset"]
        assert not report["B4"]["control_endpoints"]["episode_reset"]["verified"]
        assert not report["gates"]["B1"] and not report["gates"]["B4"]
    reset["adapter_sha256"] = "e" * 64
    assert not ev.certify_phase_b_dev(**inputs, allow_synthetic=True)["gates"]["B1"]
    reset["adapter_sha256"] = ADAPTERS[ev.HEGEL]
    reset["max_new_tokens"] = 96
    inputs["b0_report"]["max_new_tokens"] = 95
    report = ev.certify_phase_b_dev(**inputs)
    assert report["B1"]["b0_verified"] and not report["gates"]["B1"] and not report["gates"]["B4"]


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


def test_full_teacher_audit_rejects_partial_coverage_and_errors():
    b0, headers = _qualification_fixture(16)
    header = headers[ev.HEGEL]
    bank = b0["datasets"][ev.HEGEL]
    assert ev._teacher_ok(ev.HEGEL, header, bank=bank)
    for field in ("episodes", "worlds", "illegal_actions", "prefix_conflicts", "truncations"):
        assert not ev._teacher_ok(ev.HEGEL, dict(header, audit={**header["audit"], field: 1}), bank=bank)
    for field in ("pref_pairs", "sft_rows"):
        assert not ev._teacher_ok(ev.HEGEL, {**header, field: 1}, bank=bank)
    assert not ev._teacher_ok(ev.HEGEL, dict(header, provenance={"train_blocks": 1}), bank=bank)
    for bad in (dict(header, repair_mode="ast"), dict(header, audit=dict(header["audit"], repair_mode="ast")),
                dict(header, provenance=dict(header["provenance"], repair_mode="ast"))):
        assert not ev._teacher_ok(ev.HEGEL, bad, bank=bank)
    for field in ("repair_mode", "protocol", "sft_rows", "pref_pairs", "dataset_sha256", "preference_sha256",
                  "provenance_sha256"):
        assert not ev._teacher_ok(ev.HEGEL, {k: v for k, v in header.items() if k != field}, bank=bank), field
    for field in ("repair_mode", "world_ids_sha256"):
        bad = dict(header, audit={k: v for k, v in header["audit"].items() if k != field})
        assert not ev._teacher_ok(ev.HEGEL, bad, bank=bank), field
    assert not ev._teacher_ok(ev.HEGEL, dict(header, provenance_sha256="0" * 64), bank=bank)
    for field in ("renderer_version", "repair_mode", "protocol", "sft_rows", "pref_pairs", "dataset_sha256",
                  "preference_sha256", "tokenizer_kind", "tokenizer_sha256", "chat_template_sha256",
                  "world_ids_sha256", "world_count", "cluster_count", "seed", "alt_view_fraction"):
        provenance = header["provenance"].copy()
        del provenance[field]
        bad = dict(header, provenance=provenance, provenance_sha256=_provenance_digest(provenance))
        assert not ev._teacher_ok(ev.HEGEL, bad, bank=bank), field


@pytest.mark.parametrize("arm", NEURAL_ARMS)
def test_teacher_requires_typed_seed_and_arm_specific_alt_view_fraction(arm):
    b0, headers = _qualification_fixture(16)
    header, bank = headers[arm], b0["datasets"][arm]
    assert ev._teacher_ok(arm, header, bank=bank)
    wrong_fraction = 0.0 if arm in (ev.HEGEL, ev.GRAPH) else .1
    for changes in (dict(seed=False), dict(seed=0.0), dict(alt_view_fraction=0),
                    dict(alt_view_fraction=wrong_fraction)):
        provenance = {**header["provenance"], **changes}
        bad = dict(header, provenance=provenance, provenance_sha256=_provenance_digest(provenance))
        assert not ev._teacher_ok(arm, bad, bank=bank), changes


def test_complete_cell_recomputes_scores_and_outcomes_even_with_consistent_totals(experiment):
    cell = experiment[0][ev.HEGEL]
    rows = cell["worlds"].copy()
    row = rows[0]
    first = row["episodes"][0]
    for changes in (dict(task_b=first["task_b"] + F(1, 10**12)),
                    dict(task_a=float(first["task_a"])),
                    dict(telemetry=dict(first["telemetry"], accepted_lifts=50)),
                    dict(telemetry=dict(first["telemetry"], clean_no_rejection_episodes=0,
                                        recovered_terminal_episodes=1))):
        episodes = [{**first, **changes}, *row["episodes"][1:]]
        rows[0] = dict(row, episodes=episodes, telemetry=ev._telemetry(episodes),
                       task_a=sum(e["task_a"] for e in episodes), task_b=sum(e["task_b"] for e in episodes))
        assert not ev._complete_cell(_with_rows(cell, rows), (ev.HEGEL, None), 16)


def test_b2_twelve_forced_terminations_despite_1608_valid_commands(experiment, worlds):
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
    assert stats["total_decisions"] == stats["exec_valid_decisions"] == stats["syntax_valid_decisions"] == len(commands) == 1893
    assert stats["turn_truncations"] == 12 and stats["valid_terminal_episodes"] == 500
    assert stats["forced_abstention_episodes"] == 12 and stats["terminal_forcing_reasons"] == {"decision_limit": 12}
    assert not stats["first_error_counts"] and stats["clean_no_rejection_episodes"] == 500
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
                rows[i] = dict(r, episodes=episodes, telemetry=ev._telemetry(episodes),
                               task_a=r["task_a"] - F(".01"),
                               task_b=r["task_b"] - F(".01"))
    tie = _with_rows(rival, rows)
    assert ev.stratified_paired_bootstrap(h, h, tie)["ci95_low"] > 0
    report = ev.certify_phase_b_dev(cells, teacher_audits=audits, controls={**controls, mode: tie},
                                    allow_synthetic=True)
    assert report["gates"]["B4"] is (mode == "scope_blind")
    b4 = report["B4"]
    assert not b4["b4_v1_passed"]
    assert report["legacy_B4_v1_verdict"] == "HOLD_CONFIRM_ARCHITECTURAL_DISCRIMINATION"
    if mode == "scope_blind":
        assert report["verdict"] == "SYNTHETIC_GO_REQUEST_SEALED_CONFIRM_BOUNDED_THESIS"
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
    # Exercise the harm gate directly. These isolated changes to cost and harm
    # deliberately leave rewards unchanged and would fail score reconciliation.
    changes = dict(cells, hegel_o2o=_with_rows(h, rows))
    design = ev._Bootstrap(ev.evaluation_worlds(), 50, 0)
    b4 = ev._b4(design, changes, {"J_HH - J_GG": {"ci95_low": 0}}, controls)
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


def test_certify_cli_reads_trainer_headers_and_control_cells(experiment, controls, normalized_pair, tmp_path):
    inputs = _certification_fixture(experiment, controls, 8)
    b0 = tmp_path / "b0_canary_report.json"
    ev._write_json(b0, inputs["b0_report"])
    stage3 = tmp_path / "stage3.json"
    ev._write_json(stage3, inputs["stage3_report"])
    for arm, header in inputs["teacher_audits"].items():
        (tmp_path / f"g2a_train_{arm}_affine.json").write_text(json.dumps(header) + "\n{}\n")
    args = ["--certify", "--b0-report", str(b0), "--stage3-report", str(stage3), "--teacher-audits", str(tmp_path),
            "--out-dir", str(tmp_path), "--header-controlled-contrast", str(tmp_path / "pair.json"), "--cells"]
    initial = {f"{arm}_step_0": c for arm, c in inputs["step_0"].items()}
    # Use the weaker measured histories for Graph to isolate the independent header check.
    inputs["cells"][ev.GRAPH] = _with_rows(inputs["cells"][ev.GRAPH], inputs["cells"][ev.FLAT]["worlds"])
    paths = {}
    for arm, normalized in normalized_pair.items():
        paths[arm] = f"{arm}_normalized.json"
        stamped = dict(inputs["cells"][arm], memory_header_override="M X",
                       worlds=normalized["worlds"], telemetry=normalized["telemetry"])
        ev._write_json(tmp_path / paths[arm], stamped)
    ev._write_json(tmp_path / "pair.json", paths)
    for name, cell in {**inputs["cells"], **initial}.items():
        path = tmp_path / f"{name}.json"
        ev._write_json(path, dict(cell, checkpoint_path=str(tmp_path), private="PRIVATE_METADATA",
                                  prompt_text="PRIVATE_PROMPT"))
        args.append(str(path))
    for name, control in inputs["controls"].items():
        path = tmp_path / f"{name}.json"
        ev._write_json(path, control)
        args.extend(["--control", name, str(path)])
    assert ev.main(args) == 0
    report = json.loads((tmp_path / "g2a_neural_dev_report.json").read_text())
    assert report["official_certification_eligible"] and report["step"] == 8
    assert report["verdict"] == "GO_REQUEST_SEALED_CONFIRM_FULL_THESIS"
    assert report["B4"]["header_controlled_contrast"]["ci95_low"] > 0
    md = (tmp_path / "g2a_neural_dev_report.md").read_text()
    assert "step 8 minus step 0" in md and "OR preservation rate" in md
    assert "0.20" in md and all(mode in md for mode in ev.CONTROLS)
    assert report["development_iteration_label"] == "iterative_development_certification_run2"
    p = report["provenance"]
    assert report["protocol"] == p["protocol"] == "g2a_v2" and p["renderer_version"] == "g2a_v2_r2"
    assert p["step"] == 8 and p["qualification_profile"] == "scaled_8u" and p["repair_mode"] == "affine"
    assert p["split_access_ledger"] == dict(allowed_splits=["dev"],
                                            sealed_splits_untouched=["sealed_confirm", "locked_pilot", "d4"])
    expected = {**inputs["cells"], **inputs["controls"], **initial}
    assert set(p["cells"]) == set(expected)
    assert p["checkpoints"] == p["cells"]
    for name, cell in expected.items():
        for k in ("adapter_sha256", "sft_adapter_sha256", "sft_checkpoint_sha256", "reference_sha256", "dataset_sha256",
                  "preference_sha256", "model_digests"):
            assert p["cells"][name][k] == cell[k]
            if k != "model_digests":
                assert cell[k] in md
    stats = report["telemetry"][ev.HEGEL]
    assert set(stats["by_episode"]) == set(map(str, range(H)))
    assert stats["by_motif"][ev.CONTROL]["mean_task_b"] == 7.47
    for key in ("by_episode", "by_motif"):
        assert sum(m["valid_terminal_episodes"] for m in stats[key].values()) == 1024
    for label in ("B4_v2_BOUNDED_THESIS", "B4_v1", "Motif", "Episode index", "Clean", "Recovered",
                  "Forced abstention", "First errors", "Terminal forcing reasons", "sealed_confirm",
                  report["development_iteration_label"]):
        assert label in md
    for private in (str(tmp_path), "PRIVATE_METADATA", "PRIVATE_PROMPT", "world_id", "prompt_text"):
        assert private not in md and private not in json.dumps(report)
    with pytest.raises(FileExistsError):
        ev.certify_phase_b_dev(**inputs, out_dir=tmp_path)
    assert json.loads((tmp_path / "g2a_neural_dev_report.json").read_text()) == report


def test_b0_v2_budget_and_dataset_limits():
    from hegel_o2o.g2a.neural_data import project_run2_gpu_hours

    full, _ = _qualification_fixture(16)
    scaled, _ = _qualification_fixture(8)
    assert ev._b0_ok(full) and ev._b0_ok(scaled)
    assert not ev._b0_ok(dict(scaled, synthetic=True))
    assert ev._b0_ok(dict(scaled, synthetic=True), allow_synthetic=True)
    for report, limit in ((full, 48 / 1.10), (scaled, 48)):
        prior = limit - report["projected_gpu_hours_" + report["qualification_profile"]]
        for excess in (0, .000001):
            projection = project_run2_gpu_hours(600, 5, report["sampled_episodes_per_sec"], 1,
                                                prior_gpu_hours=prior + excess)
            assert ev._b0_ok(dict(report, **projection)) is (excess == 0)
    for value in (0, 48.000001, float("nan")):
        assert not ev._b0_ok(dict(scaled, projected_gpu_hours_scaled_8u=value))
    for key, value in (("protocol", "g2a_v1"), ("renderer_version", "g2a_v1_r1"), ("repair_mode", "ast"),
                       ("gpu_hour_cap", 35), ("eval_episodes_budget", 11263), ("gpu_uuids", None),
                       ("nvml_peak_gib", None)):
        assert not ev._b0_ok({**full, key: value})
    for key, value in (("sft_rows", 2048), ("teacher_actions", 2304), ("syntax_accepted", 8447),
                       ("teacher_rejected", 1), ("prefix_conflicts", 1), ("repair_mode", "ast")):
        banks = full["datasets"]
        assert not ev._b0_ok(dict(full, datasets={**banks, ev.R1: {**banks[ev.R1], key: value}}))


def test_b0_rejects_underpriced_run2_even_for_scaled_profile():
    from hegel_o2o.g2a.neural_data import project_run2_gpu_hours

    report, _ = _qualification_fixture(8)
    report.update(sampled_episodes_per_sec=.15, eval_episodes_per_sec=.60,
                  **project_run2_gpu_hours(600, 5, .15, .60))
    assert report["projected_gpu_hours_scaled_8u"] > 55
    assert not ev._b0_ok(report)
    # Audit reproduction with the old projection that omitted the second screen and attribution.
    report.update(projected_gpu_hours_scaled_8u=47.29659, b0_canaries_budget=1, sft_rows_budget=32768,
                  diag_episodes_budget=4352, attribution_episodes_budget=0)
    assert not ev._b0_ok(report)
    assert not ev._b0_ok(dict(report, synthetic=True), allow_synthetic=True)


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
def test_b0_ok_rejects_contradictory_hardware_measurements(bad_field):
    b0, _ = _qualification_fixture(16)
    assert not ev._b0_ok(dict(b0, **bad_field))


@pytest.mark.parametrize("step", [8, 16])
def test_b0_requires_both_token_replay_limits_and_reported_tolerances(step):
    b0, _ = _qualification_fixture(step)
    p95, maximum = "p95_abs_sampling_replay_logprob_diff", "max_abs_sampling_replay_logprob_diff"
    b0.update({p95: .025, maximum: .50})
    assert ev._b0_ok(b0)
    assert not ev._b0_ok(dict(b0, replay_tolerance=.51))
    assert not ev._b0_ok(dict(b0, replay_p95_tolerance=.03))
    for key in ("replay_tolerance", "replay_p95_tolerance"):
        assert not ev._b0_ok({k: v for k, v in b0.items() if k != key})
    for key in (p95, maximum):
        assert not ev._b0_ok({k: v for k, v in b0.items() if k != key})
        for value in (b0[key] + 1e-7, -1, float("nan"), None, False, "0"):
            assert not ev._b0_ok({**b0, key: value})
    assert not ev._b0_ok({**b0, maximum: .02})


def test_evaluation_prices_all_worlds_before_sharding(worlds):
    b0, _ = _qualification_fixture(8)
    options = dict(b0_report=b0, world_size=4, world_rank=3)
    limit = 48 - 4 * (len(worlds) * H / b0["eval_episodes_per_sec"]) / 3600
    with pytest.raises(ValueError, match="48 GPU-hour cap"):
        ev.evaluate_arm_on_worlds(worlds, prior_gpu_hours=limit + .001,
                                  generate_batch_fn=lambda _: pytest.fail("Generated over budget"), **options)
    cell = ev.evaluate_arm_on_worlds(worlds, prior_gpu_hours=limit,
                                     generate_batch_fn=lambda p: ['["A"]'] * len(p), **options)
    assert len(cell["worlds"]) == 32


@pytest.mark.parametrize("step", [0, 8])
def test_model_dev_requires_stage3_before_generation_and_refuses_repeat(worlds, tmp_path, monkeypatch, step):
    inputs = _stamped_inputs((_diag_cells(_diag_histories(), "stage3"), None), {}, 8)
    stamp = inputs["cells" if step else "step_0"][ev.HEGEL]
    bundle = SimpleNamespace(adapter_arm=ev.HEGEL, adapter_stage=stamp["stage"], digests=ev.LOCKED_G0_DIGESTS,
                             sft_adapter_sha256=stamp["sft_adapter_sha256"], tokenizer=None,
                             training_provenance=stamp)
    options = dict(bundle=bundle, out_dir=tmp_path)
    report = _stage3_authorization(8)
    calls = []

    def generate(prompts):
        calls.append(len(prompts))
        return ['["A"]'] * len(prompts)

    monkeypatch.setattr(ev, "_live_generator", lambda *a, **kw: generate)
    with pytest.raises(SplitCustodyError, match="Stage 3"):
        ev.evaluate_arm_on_worlds(worlds[:1], **options)
    changed = deepcopy(report)
    changed["checkpoints"][ev.HEGEL]["sft_adapter_sha256" if not step else "adapter_sha256"] = "e" * 64
    with pytest.raises(SplitCustodyError, match="Stage 3"):
        ev.evaluate_arm_on_worlds(worlds[:1], stage3_report=changed, **options)
    assert not calls
    cell = ev.evaluate_arm_on_worlds(worlds[:1], stage3_report=report, **options)
    assert cell["step"] == step and len(calls) == H
    with pytest.raises(FileExistsError, match="once-only custody guard"):
        ev.evaluate_arm_on_worlds(worlds[:1], stage3_report=report, **options)
    assert len(calls) == H and ev.load_eval_cell(tmp_path / "eval_arm.json") == cell


def test_evaluate_rejects_stale_checkpoint_metadata_against_live_weights(worlds, tmp_path):
    import torch

    param = torch.nn.Parameter(torch.ones(2, 2))
    stale_meta = _stage3_inputs(_diag_histories())["cells"][ev.HEGEL]
    bundle = SimpleNamespace(
        adapter_arm=ev.HEGEL,
        adapter_stage="rloo_hegel_o2o",
        sft_adapter_sha256=stale_meta["sft_adapter_sha256"],
        digests=dict(ev.LOCKED_G0_DIGESTS),
        trainable={"w": param},
        training_provenance={"adapter_sha256": "b" * 64},
        tokenizer=None,
    )
    with pytest.raises(ValueError, match="Stale checkpoint metadata"):
        ev.evaluate_arm_on_worlds(worlds[:1], ev.HEGEL, bundle=bundle, checkpoint_metadata=stale_meta,
                                  stage3_report=_stage3_authorization(8), out_dir=tmp_path)


def _diag_teacher(arm, worlds=None, *, recover=False, prompts=None, **options):
    """Replay the same paid actions even when an attribution mask hides evidence."""
    worlds = worlds or ev.evaluation_worlds("train_diag")
    teacher = ArmTeacher(arm)

    def script():
        for world in worlds:
            session = G2aNeuralSession(world, arm)
            for _ in range(H):
                ep = session.open_episode()
                if recover:
                    yield f'["O",{int(ep.nodes[0].node_id[1:])},"999999"]'
                while session.ep is not None:
                    action = teacher(session)
                    assert session.apply_command(action).exec_valid
                    yield action

    actions = script()

    def generate(batch):
        if prompts is not None:
            prompts.extend(batch)
        return [next(actions)]

    return ev.evaluate_arm_on_worlds(worlds, arm, generate, split="train_diag", batch_size=1,
                                     adapter_sha256=ADAPTERS[arm], **options)


@lru_cache(maxsize=1)
def _diag_histories():
    return {arm: _diag_teacher(arm) for arm in NEURAL_ARMS}


@pytest.fixture(scope="module")
def diag_teachers():
    return _diag_histories()


def _attribution_cells(h):
    return {
        "attr_mask_current_w": dict(h, mask_current_witnesses=True),
        "attr_mask_historical": dict(h, mask_historical_scope=True),
        "attr_mask_both": dict(h, mask_current_witnesses=True, mask_historical_scope=True),
        "attr_header_only": dict(h, memory_header_override="M X"),
        "attr_content_only": dict(h, memory_override=ev.GRAPH, memory_header_override="M H"),
    }


def _diag_cells(teachers, stage):
    screen = stage == "stage1"
    step = 16 if stage == "stage3" else 0
    cells = {}
    for arm in ((ev.HEGEL, ev.R1) if screen else NEURAL_ARMS):
        cell = teachers[arm]
        if screen:
            rows = [cell["worlds"][i] for i in ev.FROZEN_TRAIN_DIAG_SCREEN_INDICES]
            cell = dict(_with_rows(cell, rows), world_ids=[r["world_id"] for r in rows], screen_16=True)
        cells[arm] = dict(cell, step=step, rloo_updates=step, target_rloo_updates=16,
                          qualification_profile="full_16u", repair_mode="affine",
                          sft_updates=128 if screen else 256, sft_target_updates=256,
                          stage=f"rloo_{arm}" if step else f"sft_{arm}")
    return cells


def test_mastery_report_full_block_and_cli(diag_teachers, tmp_path):
    h = _diag_cells(diag_teachers, "stage2")[ev.HEGEL]
    cell = dict(h, diagnostic_proof=True, sft_updates=512, sft_target_updates=512)
    report = ev.summarize_mastery_diagnostics(cell)
    assert report["passed"] and not report["official_authorization_eligible"]
    assert report["diagnostic_proof"] and report["worlds"] == 64 and report["episodes"] == 512
    assert report["clean"] == 512 and report["t0_clean"] == 64 and report["exec_valid"] == 1
    assert report["checks"] == dict.fromkeys((
        "task_b", "clean", "exec_valid", "t0_clean", "solvable_held_out", "or_preserved",
        "twin_pairs_correct", "localized", "global", "d3_solvable", "d3_unidentifiable",
        "verified_reuse", "protocol_errors", "spurious_stationary_lifts"), True)
    assert report["p_construct"] == 1 and report["accepted_lifts"] == report["attempted_lifts"] > 0
    assert report["p_recover"] is None and report["rejected_lifts"] == 0
    assert (report["B2"], report["B3"]) == ev._block_metrics(cell["worlds"])
    assert sum(group["episodes"] for group in report["telemetry"]["by_motif"].values()) == 512
    ev._write_json(tmp_path / "eval_arm.json", cell)
    args = ["--mastery-report", str(tmp_path), "--out-dir", str(tmp_path)]
    assert ev.main(args) == 0
    saved = json.loads((tmp_path / "mastery_report.json").read_text())
    assert saved["checks"] == report["checks"] and saved["sft_updates"] == 512
    md = (tmp_path / "mastery_report.md").read_text()
    assert all(k in md for k in (*report["checks"], "B2", "B3", "p_construct", "Motif", "No DEV authorization"))
    assert "world_id" not in md and "world_id" not in json.dumps(saved)
    with pytest.raises(SplitCustodyError):
        ev.main([*args, "--split", "dev"])
    with pytest.raises(SplitCustodyError):
        ev.summarize_mastery_diagnostics(dict(cell, split="dev"))
    with pytest.raises(ValueError, match="64-world"):
        ev.summarize_mastery_diagnostics(_diag_cells(diag_teachers, "stage1")[ev.HEGEL])
    with pytest.raises(ValueError, match="64-world"):
        ev.summarize_mastery_diagnostics(dict(cell, telemetry=dict(cell["telemetry"], accepted_lifts=0)))


def test_mastery_failure_on_clean_abstention_shards(tmp_path):
    for rank in (1, 0):
        ev.evaluate_arm_on_worlds(split=ev.DIAG, generate_batch_fn=lambda p: ['["A"]'] * len(p), step=0,
                                  world_rank=rank, world_size=2, out_dir=tmp_path)
    assert ev.main(["--mastery-report", str(tmp_path), "--out-dir", str(tmp_path)]) == 1
    report = json.loads((tmp_path / "mastery_report.json").read_text())
    assert report["p_construct"] is None and report["attempted_lifts"] == 0
    assert report["checks"]["clean"] and not report["checks"]["task_b"] and not report["passed"]


def test_diagnostic_proof_cannot_enter_dev_even_with_approved_digest(diag_teachers, monkeypatch):
    inputs = _stamped_inputs((_diag_cells(diag_teachers, "stage3"), None), {}, 8)
    arm = ev.HEGEL
    final, sft = inputs["cells"][arm], inputs["step_0"][arm]
    proof = dict(sft, diagnostic_proof=True)
    stage3 = _stage3_authorization(8)
    assert ev._stage3_ok(stage3, arm, sft, 0, 96)
    assert not ev._stage3_ok(stage3, arm, proof, 0, 96)
    assert not ev._checkpoint_ok(proof, final, proof, inputs["b0_report"], initial=True)
    assert not ev._checkpoint_ok(final, final, proof, inputs["b0_report"])
    with pytest.raises(SplitCustodyError, match="Diagnostic proof"):
        ev.certify_phase_b_dev({arm: dict(final, split="dev")}, step_0={arm: dict(proof, split="dev")},
                               allow_synthetic=True)
    with pytest.raises(SplitCustodyError, match="Diagnostic proof"):
        ev.certify_phase_b_dev({}, header_controlled_cells=(proof, final))
    bundle = SimpleNamespace(adapter_arm=arm, adapter_stage=proof["stage"], digests=ev.LOCKED_G0_DIGESTS,
                             sft_adapter_sha256=proof["sft_adapter_sha256"], tokenizer=None, training_provenance=proof)
    sample = ev.evaluation_worlds(ev.DIAG)[:1]
    monkeypatch.setattr(ev, "evaluation_worlds", lambda *a, **kw: pytest.fail("DEV was opened"))
    monkeypatch.setattr(ev, "_live_generator", lambda *a, **kw: lambda prompts: ['["A"]'] * len(prompts))
    for metadata in (None, sft):
        with pytest.raises(SplitCustodyError, match="Diagnostic proof"):
            ev.evaluate_arm_on_worlds(bundle=bundle, stage3_report=stage3, checkpoint_metadata=metadata)
    with pytest.raises(ValueError, match="48 GPU-hour cap"):
        ev.evaluate_arm_on_worlds(sample, split=ev.DIAG, bundle=bundle, prior_gpu_hours=48)
    allowed = ev.evaluate_arm_on_worlds(sample, split=ev.DIAG, bundle=bundle)
    assert allowed["diagnostic_proof"] is True and allowed["sft_updates"] == 256


@pytest.mark.parametrize("stage", ["stage1", "stage2", "stage3"])
def test_two_epoch_diagnostics_require_matched_targets(diag_teachers, stage):
    cells = _diag_cells(diag_teachers, stage)
    for cell in cells.values():
        cell.update(sft_updates=128 if stage == "stage1" else 512, sft_target_updates=512)
    matrix = _attribution_cells(cells[ev.HEGEL]) if stage == "stage3" else None
    assert ev.certify_train_diag_stage(stage, cells, attribution=matrix)["passed"]
    cells[ev.R1].update(sft_updates=128 if stage == "stage1" else 256, sft_target_updates=256)
    assert not ev.certify_train_diag_stage(stage, cells, attribution=matrix)["passed"]


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_official_sft_diagnostics_bind_qualified_bank_and_native_checkpoint(diag_teachers, stage):
    b0, _ = _qualification_fixture(16)
    cells = _diag_cells(diag_teachers, stage)
    for arm, c in cells.items():
        bank = b0["datasets"][arm]
        c.update(generator="model_bundle", generator_kind="model_bundle", model_digests=ev.LOCKED_G0_DIGESTS,
                 sft_rows=8192, pref_pairs=128, reference_sha256="a" * 64, sft_adapter_sha256=ADAPTERS[arm],
                 sft_checkpoint_sha256=ADAPTERS[arm], dataset_sha256=bank["dataset_sha256"],
                 preference_sha256=bank["preference_sha256"])
    report = ev.certify_train_diag_stage(stage, cells, b0_report=b0)
    assert report["verdict"] == "PASS" and report["official_authorization_eligible"]
    assert not ev.certify_train_diag_stage(stage, cells)["passed"]
    cells[ev.R1]["dataset_sha256"] = b0["datasets"][ev.HEGEL]["dataset_sha256"]
    assert not ev.certify_train_diag_stage(stage, cells, b0_report=b0)["passed"]


@pytest.mark.parametrize("stage", ["stage1", "stage2", "stage3"])
def test_train_diag_gates_require_native_matched_arms_and_stage(diag_teachers, stage, tmp_path):
    cells = _diag_cells(diag_teachers, stage)
    matrix = _attribution_cells(cells[ev.HEGEL]) if stage == "stage3" else None
    report = ev.certify_train_diag_stage(stage, cells, attribution=matrix, out_dir=tmp_path)
    assert report["passed"] and set(report["arms"]) == set(cells)
    assert report["verdict"] == "SYNTHETIC_PASS" and not report["official_authorization_eligible"]
    assert all(arm["passed"] for arm in report["arms"].values())
    base = tmp_path / f"train_diag_{stage}_report"
    assert json.loads(base.with_suffix(".json").read_text())["passed"]
    assert stage in base.with_suffix(".md").read_text().lower()
    assert not ev.certify_train_diag_stage(stage, {ev.HEGEL: cells[ev.HEGEL]})["passed"]
    wrong = dict(sft_updates=256 if stage == "stage1" else 128)
    for fault in (wrong, dict(repair_mode="ast"), dict(mask_historical_scope=True),
                  dict(step=8, rloo_updates=8), dict(protocol="g2a_v1")):
        altered = dict(cells, r1_tool={**cells[ev.R1], **fault})
        assert not ev.certify_train_diag_stage(stage, altered, attribution=matrix)["passed"]
    for split in ("dev", "sealed_confirm"):
        with pytest.raises(SplitCustodyError):
            ev.certify_train_diag_stage(stage, dict(cells, r1_tool=dict(cells[ev.R1], split=split)))


def _selection_report(mode, repairs=(4, 4), scores=(5, 6), costs=(1, 1), held=("3/4", "3/4")):
    arms = {arm: dict(complete=True, passed=True, worlds=16, episodes=128,
                      genuine_lifts=n - 1, genuine_post_commissioning_patches=1,
                      shifted_opportunities=10, shifted_held_out=h, mean_task_b=score, mean_cost=cost)
            for arm, n, h, score, cost in zip((ev.HEGEL, ev.R1), repairs, held, scores, costs)}
    return dict(stage="stage1", split="train_diag", repair_mode=mode, passed=True, worlds=16, arms=arms,
                synthetic_mode=True, official_authorization_eligible=False,
                checkpoints={a: dict(adapter_sha256=ADAPTERS[a] if mode == "affine" else "f" * 64) for a in arms})


@pytest.mark.parametrize("affine,ast,expected", [
    # A stronger best arm and higher mean repair success cannot offset a weaker worst arm.
    ({}, {"repairs": (9, 3), "scores": (7, 7)}, "affine"),
    ({"held": ("2/3", 1)}, {}, "ast"),
    ({"scores": (5, 5)}, {"scores": (4, 8)}, "affine"),
    ({"scores": (5, 7)}, {"costs": (0, 0)}, "affine"),
    ({"costs": (0, "3/2")}, {}, "affine"),
    ({"scores": (5, "6000000000000000001/1000000000000000000")}, {}, "affine"),
    ({}, {}, "ast"),
])
def test_stage1_selector_order_and_bound_checkpoints(affine, ast, expected):
    reports = {"affine": _selection_report("affine", **affine), "ast": _selection_report("ast", **ast)}
    selected = ev.select_stage1_repair_mode(reports["affine"], reports["ast"])
    assert selected["passed"] and selected["selected_mode"] == expected
    assert selected["checkpoints"] == reports[expected]["checkpoints"]
    assert not selected["official_authorization_eligible"]
    assert json.loads(json.dumps(selected)) == selected
    for mode, report in reports.items():
        for arm, m in report["arms"].items():
            rate = F(selected["modes"][mode]["arms"][arm]["semantic_repair_success_rate"])
            assert rate == (F(m["genuine_lifts"] + 1, 10) + F(m["shifted_held_out"])) / 2


def test_stage1_selector_filters_failures_and_requires_matched_reports():
    affine, ast = _selection_report("affine"), _selection_report("ast")
    failed = dict(ast, passed=False)
    assert ev.select_stage1_repair_mode(affine, failed)["selected_mode"] == "affine"
    assert ev.select_stage1_repair_mode(dict(affine, passed=False), failed) == {
        "passed": False, "selected_mode": None, "reason": "Neither mode passed Stage 1"}
    with pytest.raises(SplitCustodyError):
        ev.select_stage1_repair_mode(dict(affine, split="dev"), ast)
    for fault in (dict(stage="stage2"), dict(repair_mode="affine"),
                  dict(arms={ev.HEGEL: ast["arms"][ev.HEGEL]})):
        with pytest.raises(ValueError):
            ev.select_stage1_repair_mode(affine, {**ast, **fault})
    ast["arms"][ev.R1].update(semantic_repair_success_rate=1, genuine_lifts=0)
    with pytest.raises(ValueError, match="metrics"):
        ev.select_stage1_repair_mode(affine, ast)


@pytest.mark.parametrize("loser", ["ast", "affine"])
@pytest.mark.parametrize("fault", [None, dict(complete=False), dict(worlds=15), dict(episodes=127)])
def test_stage1_selector_rejects_incomplete_losing_screen(loser, fault):
    reports = {mode: dict(_selection_report(mode), synthetic_mode=False, official_authorization_eligible=True)
               for mode in ("affine", "ast")}
    reports[loser].update(passed=False, official_authorization_eligible=False)
    arms = reports[loser]["arms"]
    if fault is None:
        del arms[ev.R1]
    else:
        arms[ev.R1].update(fault, passed=False)
    with pytest.raises(ValueError, match="Stage 1"):
        ev.select_stage1_repair_mode(reports["affine"], reports["ast"])


def test_stage1_selector_requires_official_winning_digests():
    affine, ast = (dict(_selection_report(mode), synthetic_mode=False, official_authorization_eligible=True)
                   for mode in ("affine", "ast"))
    assert ev.select_stage1_repair_mode(affine, ast)["official_authorization_eligible"]
    del ast["checkpoints"][ev.R1]
    with pytest.raises(ValueError, match="digest"):
        ev.select_stage1_repair_mode(affine, ast)


def test_stage1_selector_cli_matches_in_memory_reports(diag_teachers, tmp_path):
    cells = _diag_cells(diag_teachers, "stage1")
    paths, reports = [], []
    for mode in ("affine", "ast"):
        bank = {arm: dict(cell, repair_mode=mode) for arm, cell in cells.items()}
        reports.append(ev.certify_train_diag_stage("stage1", bank, out_dir=tmp_path / mode))
        paths.append(str(tmp_path / mode / "train_diag_stage1_report.json"))
    assert ev.main(["--select-stage1", *paths, "--out-dir", str(tmp_path)]) == 0
    selected = json.loads((tmp_path / "stage1_selection.json").read_text())
    assert selected == ev.select_stage1_repair_mode(*reports)
    assert selected["selected_mode"] == "ast" and not selected["official_authorization_eligible"]


def test_stage1_screen_exact_baseline_and_cli(diag_teachers, tmp_path):
    cells = _diag_cells(diag_teachers, "stage1")
    h = cells[ev.HEGEL]
    paths = []
    for arm, cell in cells.items():
        path = tmp_path / f"{arm}.json"
        ev._write_json(path, cell)
        paths.append(str(path))
    args = ["--certify-diag", "stage1", "--cells", *paths, "--out-dir", str(tmp_path)]
    assert ev.main(args) == 1
    assert ev.main([*args, "--allow-synthetic"]) == 0
    with pytest.raises(SplitCustodyError):
        ev.evaluate_arm_on_worlds(split="dev", screen_16=True)

    def screen(action):
        return ev.evaluate_arm_on_worlds(split="train_diag", screen_16=True,
                                         generate_batch_fn=lambda batch: [action] * len(batch))

    submit, abstain = screen('["S"]'), screen('["A"]')
    assert submit["world_ids"] == h["world_ids"] and len(h["world_ids"]) == 16
    baseline = sum(r["task_b"] for r in submit["worlds"]) / 16
    assert baseline == F("3.0703125")
    # Exact tie with both kinds of accepted repair, isolating the strict score inequality.
    rows = submit["worlds"].copy()
    for i in (4, 11, 12):
        rows[i] = abstain["worlds"][i]
    for i in (7, 15):
        rows[i] = h["worlds"][i]
    tied = _with_rows(h, rows)
    assert sum(r["task_b"] for r in rows) / 16 == baseline
    assert tied["telemetry"]["accepted_lifts"] and tied["telemetry"]["post_commissioning_patches"]
    report = ev.certify_train_diag_stage("stage1", dict(cells, hegel_o2o=tied))
    assert report["baseline_task_b"] == baseline and not report["arms"][ev.HEGEL]["passed"]
    rows[11] = h["worlds"][11]
    assert ev.certify_train_diag_stage("stage1", dict(cells, hegel_o2o=_with_rows(h, rows)))["passed"]
    rows[0] = diag_teachers[ev.HEGEL]["worlds"][1]
    wrong = dict(_with_rows(h, rows), world_ids=[r["world_id"] for r in rows])
    assert not ev.certify_train_diag_stage("stage1", dict(cells, hegel_o2o=wrong))["passed"]


def test_cli_train_diag_mid_sft_screen_and_masks(monkeypatch, tmp_path):
    arm = ev.HEGEL
    stamp = dict(protocol=ev.PROTOCOL, renderer_version=ev.RENDERER_VERSION, repair_mode="ast", arm=arm,
                 stage=f"sft_{arm}", model_digests=ev.LOCKED_G0_DIGESTS, qualification_profile="scaled_8u",
                 sft_updates=128, sft_target_updates=256, rloo_updates=0, target_rloo_updates=8,
                 adapter_sha256="a" * 64, sft_adapter_sha256="a" * 64, reference_sha256="b" * 64,
                 dataset_sha256="c" * 64, preference_sha256="d" * 64)
    bundle = SimpleNamespace(adapter_arm=arm, adapter_stage=stamp["stage"], digests=ev.LOCKED_G0_DIGESTS,
                             sft_adapter_sha256=stamp["sft_adapter_sha256"], tokenizer=None,
                             training_provenance=stamp)
    (tmp_path / "step_0").mkdir()

    def load(model, path, **kwargs):
        assert path.name == "step_sft_128"
        return stamp

    def generate(prompts):
        assert all("\nM X" in p for p in prompts)
        return ['["A"]'] * len(prompts)

    stub = SimpleNamespace(DEFAULT_MODEL="base", load_model=lambda *a, **kw: bundle, load_g2a_adapter=load)
    monkeypatch.setitem(sys.modules, "hegel_o2o.g2a.neural_train", stub)
    monkeypatch.setattr(ev, "_live_generator", lambda *a, **kw: generate)
    args = ["--arm", arm, "--checkpoint", str(tmp_path / "step_sft_128"), "--out-dir", str(tmp_path),
            "--screen-16", "--memory-header-override", "M X", "--mask-historical-scope", "--mask-current-witnesses"]
    with pytest.raises(SplitCustodyError):
        ev.main(args)
    assert ev.main([*args, "--split", "train_diag"]) == 0
    cell = ev.load_eval_cell(tmp_path / "eval_arm.json")
    assert cell["world_ids"] == [w.world_id for w in ev.train_diag_screen_worlds()]
    assert cell["repair_mode"] == "ast" and cell["sft_updates"] == 128 and cell["step"] == 0
    assert cell["memory_header_override"] == "M X" and cell["mask_historical_scope"] and cell["mask_current_witnesses"]
    assert not ev._diag_checkpoint_ok(cell, arm, "stage1", "scaled_8u", "ast")


def test_train_diag_clean_cutoffs_exclude_recoveries(diag_teachers):
    # A rejected probe has no effect on the scored actions, so these episodes are interchangeable.
    recovered = _diag_teacher(ev.HEGEL, recover=True)
    assert recovered["telemetry"]["recovered_terminal_episodes"] == 512
    by_id = {r["world_id"]: r for r in recovered["worlds"]}
    for stage, limit, commissioning in (("stage1", 25, 3), ("stage2", 51, 6), ("stage3", 25, 0)):
        cells = _diag_cells(diag_teachers, stage)
        h = cells[ev.HEGEL]

        def check(count, initial):
            rows = []
            for i, row in enumerate(h["worlds"]):
                dirty = by_id[row["world_id"]]["episodes"]
                episodes = [dirty[t] if (i < initial if t == 0 else i * (H - 1) + t <= count - initial)
                            else e for t, e in enumerate(row["episodes"])]
                rows.append(dict(row, episodes=episodes, telemetry=ev._telemetry(episodes)))
            mixed = _with_rows(h, rows)
            assert mixed["telemetry"]["recovered_terminal_episodes"] == count
            matrix = _attribution_cells(mixed) if stage == "stage3" else None
            return ev.certify_train_diag_stage(stage, dict(cells, hegel_o2o=mixed), attribution=matrix)["passed"]

        assert check(limit, commissioning)
        assert not check(limit + 1, commissioning)
        if commissioning:
            assert not check(limit, commissioning + 1)


def test_stage2_syntax_execution_repair_and_protocol_checks(diag_teachers):
    cell = _diag_cells(diag_teachers, "stage2")[ev.HEGEL]

    def check(**stats):
        counts = dict(cell["telemetry"], total_decisions=2000, syntax_valid_decisions=1990,
                      exec_valid_decisions=1900)
        return ev._diag_metrics("stage2", ev.HEGEL, dict(cell, telemetry={**counts, **stats}))["passed"]

    assert check()
    for key, value in (("syntax_valid_decisions", 1989), ("exec_valid_decisions", 1899),
                       ("genuine_lifts", 0), ("genuine_post_commissioning_patches", 0),
                       ("genuine_selective_rebinds", 0)):
        assert not check(**{key: value})
    for key in ev._ERRORS:
        assert not check(**{key: 1})


def _stage3_inputs(diag_teachers, step=8):
    """Stamp CPU teacher histories with the same simulated checkpoint metadata used in DEV tests."""
    inputs = _stamped_inputs((_diag_cells(diag_teachers, "stage3"), None), {}, step)
    cells = inputs["cells"]
    return dict(cells=cells, attribution=_attribution_cells(cells[ev.HEGEL]), b0_report=inputs["b0_report"])


def test_two_epoch_b0_stage3_binds_complete_512_update_ancestor(diag_teachers):
    from hegel_o2o.g2a.neural_data import project_run2_gpu_hours

    inputs = _stage3_inputs(diag_teachers)
    cells, b0 = inputs["cells"], inputs["b0_report"]
    for cell in (*cells.values(), *inputs["attribution"].values()):
        cell.update(sft_updates=512, sft_target_updates=512)
    assert not ev.certify_train_diag_stage("stage3", **inputs)["passed"]
    b0.update(project_run2_gpu_hours(600, 5, .25, 1, sft_epochs=2, gpu_hour_cap=88))
    report = ev.certify_train_diag_stage("stage3", **inputs)
    assert report["sft_target_updates"] == 512 and report["official_authorization_eligible"]
    arm = ev.HEGEL
    final = cells[arm]
    sft = dict(final, step=0, stage=f"sft_{arm}", rloo_updates=0, adapter_sha256=final["sft_adapter_sha256"])
    assert ev._stage3_ok(report, arm, final, 8, 96) and ev._stage3_ok(report, arm, sft, 0, 96)
    assert ev._checkpoint_ok(sft, final, sft, b0, initial=True)
    for updates in (256, 384):
        milestone = dict(sft, sft_updates=updates)
        assert not ev._stage3_ok(report, arm, milestone, 0, 96)
        assert not ev._checkpoint_ok(milestone, final, milestone, b0, initial=True)


def test_stage3_official_and_synthetic_authorization_are_distinct(diag_teachers):
    inputs = _stage3_inputs(diag_teachers)
    report = ev.certify_train_diag_stage("stage3", **inputs)
    assert report["passed"] and report["verdict"] == "PASS" and not report["synthetic_mode"]
    assert report["b0_verified"] and report["attribution_verified"] and report["official_authorization_eligible"]
    paired = dict(inputs["attribution"], attr_native=inputs["cells"][ev.HEGEL])
    assert report["attribution"] == dict(ev.summarize_attribution_diagnostics(paired), passed=True)
    synthetic = ev.certify_train_diag_stage("stage3", **inputs, allow_synthetic=True)
    assert synthetic["passed"] and synthetic["synthetic_mode"] and synthetic["verdict"] == "SYNTHETIC_PASS"
    assert not synthetic["official_authorization_eligible"]


@pytest.mark.parametrize("omitted", [
    None, "attr_mask_current_w", "attr_mask_historical", "attr_mask_both", "attr_header_only", "attr_content_only",
])
def test_stage3_requires_every_attribution_condition(diag_teachers, omitted):
    inputs = _stage3_inputs(diag_teachers)
    if omitted is None:
        del inputs["attribution"]
    else:
        del inputs["attribution"][omitted]
    report = ev.certify_train_diag_stage("stage3", **inputs)
    assert not report["passed"] and report["verdict"] == "FAIL"
    assert not report["attribution_verified"] and not report["official_authorization_eligible"]


@pytest.mark.parametrize("name,fault", [
    ("attr_native", dict(mask_historical_scope=True)),
    ("attr_mask_current_w", dict(mask_current_witnesses=False)),
    ("attr_mask_historical", dict(mask_current_witnesses=True)),
    ("attr_mask_both", dict(mask_historical_scope=False)),
    ("attr_header_only", dict(memory_header_override="M H")),
    ("attr_header_only", dict(memory_override=ev.GRAPH)),
    ("attr_content_only", dict(memory_override=None)),
    ("attr_content_only", dict(memory_header_override="M X")),
    ("attr_mask_both", dict(adapter_sha256=ADAPTERS[ev.GRAPH])),
    ("attr_mask_both", dict(generator_kind="injected", generator="injected")),
    ("attr_mask_both", dict(max_new_tokens=1)),
    ("attr_mask_both", dict(repair_mode="ast")),
    ("attr_mask_both", dict(world_ids=[])),
])
def test_stage3_rejects_mismatched_attribution(diag_teachers, name, fault):
    inputs = _stage3_inputs(diag_teachers)
    matrix = inputs["attribution"]
    matrix["attr_native"] = inputs["cells"][ev.HEGEL].copy()
    matrix[name].update(fault)
    report = ev.certify_train_diag_stage("stage3", **inputs)
    assert not report["passed"] and not report["attribution_verified"]
    assert report["verdict"] == "FAIL" and not report["official_authorization_eligible"]


def test_stage3_attribution_preserves_split_custody(diag_teachers):
    inputs = _stage3_inputs(diag_teachers)
    inputs["attribution"]["attr_header_only"]["split"] = "dev"
    with pytest.raises(SplitCustodyError):
        ev.certify_train_diag_stage("stage3", **inputs)


@pytest.mark.parametrize("fault", ["missing_b0", "failed_b0", "wrong_reference", "missing_sibling",
                                   "wrong_bank", "missing_sft_rows", "wrong_tokens"])
def test_stage3_requires_qualified_matched_checkpoint_provenance(diag_teachers, fault):
    inputs = _stage3_inputs(diag_teachers)
    r1 = inputs["cells"][ev.R1]
    if fault == "missing_b0":
        del inputs["b0_report"]
    elif fault == "failed_b0":
        inputs["b0_report"]["B0_CANARY_PASS"] = False
    elif fault == "wrong_reference":
        r1["reference_sha256"] = "c" * 64
    elif fault == "missing_sibling":
        del r1["sft_checkpoint_sha256"]
    elif fault == "wrong_bank":
        r1["dataset_sha256"] = inputs["cells"][ev.HEGEL]["dataset_sha256"]
    elif fault == "missing_sft_rows":
        del r1["sft_rows"]
    else:
        r1["max_new_tokens"] = 1
    report = ev.certify_train_diag_stage("stage3", **inputs)
    assert not report["passed"] and report["verdict"] == "FAIL"
    assert not report["official_authorization_eligible"]


def test_stage3_cli_exports_verified_attribution_and_checkpoint_identities(diag_teachers, tmp_path):
    inputs = _stage3_inputs(diag_teachers, step=16)
    native, matrix = inputs["cells"], inputs["attribution"]
    matrix["attr_native"] = native[ev.HEGEL]
    matrix["attr_header_only"]["memory_header_override"] = "M G"

    def save(name, data):
        path = tmp_path / f"{name}.json"
        ev._write_json(path, data)
        return str(path)

    args = ["--certify-diag", "stage3", "--b0-report", save("b0", inputs["b0_report"]),
            "--cells", *(save(arm, cell) for arm, cell in native.items())]
    assert ev.main([*args, "--out-dir", str(tmp_path / "missing")]) == 1
    for name, cell in matrix.items():
        args.extend(["--attribution", name, save(name, cell)])
    assert ev.main([*args, "--out-dir", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "train_diag_stage3_report.json").read_text())
    assert report["verdict"] == "PASS" and report["official_authorization_eligible"]
    summary = report["attribution"]
    assert summary["worlds"] == 64 and summary["header_swap"] and summary["content_swap"]
    assert set(summary["witness_matrix"][0]["cells"]) == {"00", "01", "10", "11"}
    assert set(report["checkpoints"]) == set(NEURAL_ARMS)
    for arm, cell in native.items():
        for key in ("adapter_sha256", "sft_adapter_sha256", "reference_sha256", "sft_checkpoint_sha256",
                    "repair_mode", "step"):
            assert report["checkpoints"][arm][key] == cell[key]
        assert ev._stage3_ok(report, arm, cell, 16, 96)


@pytest.mark.parametrize("stage,motif", [("stage2", ev.D3), ("stage3", ev.D3), ("stage3", ev.CONTROL)])
def test_diag_clean_terminals_alone_cannot_certify_competence(diag_teachers, stage, motif):
    cells = _diag_cells(diag_teachers, stage)
    h = cells[ev.HEGEL]
    worlds = ev.evaluation_worlds("train_diag")
    i = next(i for i, w in enumerate(worlds) if w.motif == motif and (motif != ev.D3 or not w.solvable))
    rows = h["worlds"].copy()
    rows[i], = ev.evaluate_arm_on_worlds([worlds[i]], split="train_diag",
                                         generate_batch_fn=lambda _: ['["A"]'])["worlds"]
    weaker = _with_rows(h, rows)
    assert weaker["telemetry"]["clean_no_rejection_episodes"] == 512
    matrix = _attribution_cells(weaker) if stage == "stage3" else None
    assert not ev.certify_train_diag_stage(stage, dict(cells, hegel_o2o=weaker), attribution=matrix)["passed"]


def test_train_diag_paired_attribution_holds_headers_or_contents_fixed():
    world = next(w for w in ev.evaluation_worlds("train_diag")
                 if w.anti_transfer and ev._second_shock(w) == "localized")
    cells, prompts = {}, {}
    for key in ("11", "10", "01", "00"):
        flags = dict(mask_current_witnesses=key[0] == "0", mask_historical_scope=key[1] == "0",
                     memory_header_override="M H")
        prompts[key] = []
        cells[key] = _diag_teacher(ev.HEGEL, [world], prompts=prompts[key], **flags)
        assert all(cells[key][name] == value for name, value in flags.items())
    assert prompts["01"] != prompts["11"] != prompts["10"]
    assert all("\nM H" in p for p in prompts["00"])
    assert all(" W[" not in p for p in prompts["00"])
    cells["graph"] = _diag_teacher(ev.HEGEL, [world], memory_override=ev.GRAPH, memory_header_override="M H")

    def abstain(batch):
        assert all("\nM X" in p for p in batch)
        return ['["A"]'] * len(batch)

    cells["neutral"] = ev.evaluate_arm_on_worlds([world], split="train_diag", generate_batch_fn=abstain,
                                                 memory_header_override="M X", adapter_sha256=ADAPTERS[ev.HEGEL])
    report = ev.summarize_attribution_diagnostics(cells)
    assert report["worlds"] == 1
    header, = report["header_swap"]
    content, = report["content_swap"]
    delta = header["delta"]
    assert abs(delta["task_b"]) == cells["11"]["worlds"][0]["task_b"] - cells["neutral"]["worlds"][0]["task_b"]
    assert delta["clean_no_rejection_episodes"] == delta["accepted_rebinds"] == 0
    assert all(abs(delta[k]) > 0 for k in ("accepted_lifts", "accepted_patches", "verified_reuse"))
    assert not any(content["delta"].values())
    matrix = next(group for group in report["witness_matrix"] if len(group["cells"]) == 4)
    assert set(matrix["cells"]) == {"11", "10", "01", "00"}
    assert not any(matrix["deltas"]["00"].values())
    assert not any(matrix["interaction"].values())
    with pytest.raises(ValueError, match="Unpaired"):
        ev.summarize_attribution_diagnostics({**cells, "neutral": dict(cells["neutral"], adapter_sha256="f" * 64)})
    with pytest.raises(SplitCustodyError):
        ev.summarize_attribution_diagnostics({**cells, "neutral": dict(cells["neutral"], split="dev")})


def test_stage1_rejects_nominal_lift_and_redundant_patch(diag_teachers):
    def actions():
        for i in range(16):
            for t in range(H):
                if i in (13, 14):
                    yield '["O",26,"4"]'
                    yield '["A"]'
                    continue
                if i == 15 and t == 0:
                    yield '["L",22,"7/4","8"]'
                if i == 15 and t == 1:
                    yield '["P",22,"302"]'
                yield '["S"]'

    cells = _diag_cells(diag_teachers, "stage1")
    passing = ev.certify_train_diag_stage("stage1", cells)
    assert passing["passed"]
    for arm, metrics in passing["arms"].items():
        assert metrics["genuine_lifts"] and metrics["genuine_post_commissioning_patches"]
        script = actions()
        fake = ev.evaluate_arm_on_worlds(arm=arm, split="train_diag", screen_16=True, batch_size=1,
                                         generate_batch_fn=lambda _: [next(script)])
        cells[arm] = _with_rows(cells[arm], fake["worlds"])
    report = ev.certify_train_diag_stage("stage1", cells)
    assert not report["passed"]
    for metrics in report["arms"].values():
        assert metrics["clean_no_rejection_episodes"] == 128
        assert metrics["mean_task_b"] == F("3.5446875")
        assert metrics["accepted_lifts"] == metrics["post_commissioning_patches"] == 1
        assert metrics["genuine_lifts"] == metrics["genuine_post_commissioning_patches"] == 0
        assert {k for k, ok in metrics["checks"].items() if not ok} == {"lift", "patch"}


@pytest.mark.parametrize("harmful", [False, True])
def test_stage2_rejects_noop_and_harmful_rebinds(diag_teachers, monkeypatch, harmful):
    cells = _diag_cells(diag_teachers, "stage2")
    passing = ev.certify_train_diag_stage("stage2", cells)
    assert passing["passed"]
    for cell in cells.values():
        assert {r["or_assignment"] for r in cell["worlds"]
                if r["telemetry"]["genuine_selective_rebinds"]} == {"rebind_1", "rebind_0"}
    target = ev.evaluation_worlds("train_diag")[12]
    assert ev._or_assignment(target) == "keep_0"
    last = target.episodes[7].public()

    def keep_binding(teacher, session):
        if session.memory.rebindings:
            return '["S"]'
        action = teacher.decide(session).text
        if harmful and action == '["S"]' and session.ep == last:
            return '["R",9,1]'
        if action.startswith('["R",'):
            _, node, _ = json.loads(action)
            active = session.memory.reads[f"n{node:02d}"].active_clause_idx
            return f'["R",{node},{active}]'
        return action

    monkeypatch.setattr(ArmTeacher, "__call__", keep_binding)
    worlds = [w for w in ev.evaluation_worlds("train_diag") if w.motif == ev.OR]
    for arm, cell in cells.items():
        fake = {r["world_id"]: r for r in _diag_teacher(arm, worlds)["worlds"]}
        assert fake[target.world_id]["episodes"][7]["or_preservation"] == (F(1, 2) if harmful else 1)
        cells[arm] = _with_rows(cell, [fake.get(r["world_id"], r) for r in cell["worlds"]])
    report = ev.certify_train_diag_stage("stage2", cells)
    assert not report["passed"]
    for metrics in report["arms"].values():
        assert metrics["clean_no_rejection_episodes"] == 512
        assert metrics["accepted_rebinds"] == (37 if harmful else 36)
        assert metrics["genuine_selective_rebinds"] == 0
        assert {k for k, ok in metrics["checks"].items() if not ok} == {"rebind"}


def test_genuine_repairs_use_immediate_pre_action_state_across_shards(tmp_path):
    worlds = [w for w in ev.evaluation_worlds("train_diag")
              if w.motif == ev.OR and w.shift_at <= H - 3 and ev._or_assignment(w) != "keep_0"][:2]

    def script(world):
        monitor = next(n for n in world.nodes if len(n.support_clauses) > 1)
        change = json.dumps(["R", int(monitor.node_id[1:]), 1 - monitor.initial_clause_idx])
        for ep in world.episodes:
            if ep.t >= world.shift_at:
                (key, a, b), = ep.overrides
                node = int(key[1:])
                patch = json.dumps(["P", node, str(a * ep.query + b)])
                if ep.t == world.shift_at:
                    yield from (change, change, patch, patch)
                else:
                    yield json.dumps(["L", node, str(a), str(b)])
                    yield patch
            yield '["S"]'

    for rank, world in enumerate(worlds):
        actions = script(world)
        ev.evaluate_arm_on_worlds(worlds, split="train_diag", generate_batch_fn=lambda _: [next(actions)],
                                  world_rank=rank, world_size=2, out_dir=tmp_path)
    stats = ev.merge_eval_shards(tmp_path)["telemetry"]
    assert stats["replay_mismatches"] == stats["scorer_mismatches"] == stats["budget_mismatches"] == 0
    assert stats["accepted_lifts"] > stats["genuine_lifts"] == 2
    assert stats["post_commissioning_patches"] > stats["genuine_post_commissioning_patches"] == 2
    assert stats["accepted_rebinds"] == 4 and stats["genuine_selective_rebinds"] == 2
