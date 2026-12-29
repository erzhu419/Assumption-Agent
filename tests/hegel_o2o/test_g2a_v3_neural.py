"""CPU-only V3 neural protocol, training and frozen decision regressions."""

import json
from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction as F

import pytest

from hegel_o2o.g2a_v3 import (
    DemandAwareGenericMemory, G2aV3NeuralSession, GenericRecordTeacher,
    GraphCurrentMemory, HegelScopeMemory, NEURAL_ARMS, NeutralV3Env, Split,
    decode_demand_record, encode_demand_record, generate_lineage_stress_worlds,
    generate_neural_worlds, generate_worlds,
)
from hegel_o2o.g2a_v3 import neural_data as data, neural_eval as ev, neural_protocol as protocol
from hegel_o2o.g2a_v3.env import parse_command
from hegel_o2o.g2a_v3.neural_data import advance_teacher_episode, arm_teacher
from hegel_o2o.g2a_v3.types import ABSTAIN, H
from hegel_o2o.g2a_v3.dp_certifier import _contains
from hegel_o2o.g2a_v3.generator import (
    EXCEPTION, EXPIRED, INVALID, LINEAGE_FAMILIES, LINEAGE_FLIP_MOTIF, LINEAGE_FLIP_V2_MOTIF,
    LINEAGE_V2_MOTIF, SCOPE, STATIONARY, generate_lineage_flip_worlds,
    generate_lineage_flip_v2_worlds, generate_lineage_stress_v2_worlds, paired_world,
)
from hegel_o2o.g2a_v3.neural_protocol import _V3SyntaxMask
from hegel_o2o.g2a_v3.policies import HegelV3Teacher, command, diagnostic, from_reading, lift, observe, replay
from hegel_o2o.manifest import SplitCustodyError


def _scripted_actors(records, *, controls=True, before_write=None, teacher_factory=arm_teacher):
    """Tabulate public prefix decisions independently of evaluated trajectories."""
    scripts = {arm: {} for arm in NEURAL_ARMS}
    for record in records:
        lineage = record.motif in ("lineage_stress", LINEAGE_V2_MOTIF, LINEAGE_FLIP_MOTIF, LINEAGE_FLIP_V2_MOTIF)
        for arm in NEURAL_ARMS:
            if lineage and arm == ev.GRAPH:
                continue
            modes = [None]
            if controls and arm == ev.HEGEL and not lineage:
                modes.append("permute_historical_scope")
            for mode in modes:
                session = G2aV3NeuralSession(record.world, arm, control_mode=mode)
                teacher = teacher_factory(arm)
                for _ in range(8):
                    session.open_episode()
                    if mode is None and before_write is None:
                        for prompt, wire in data._teacher_steps(session, teacher):
                            assert scripts[arm].setdefault(prompt, wire) == wire
                        continue
                    actor = teacher.episode(session.reply, session.memory)
                    try:
                        wire = next(actor)
                        while True:
                            prompt = session.render_prompt()
                            if before_write and parse_command(wire).op in ("L", "P"):
                                extra = before_write.get((arm, record.world_id, session.ep.t))
                                if extra is not None:
                                    assert scripts[arm].setdefault(prompt, extra) == extra
                                    assert session.apply_command(extra).exec_valid
                                    prompt = session.render_prompt()
                            assert scripts[arm].setdefault(prompt, wire) == wire
                            result = session.apply_command(wire)
                            assert result.syntax_valid and not result.truncated
                            if session.ep is None:
                                break
                            wire = actor.send(session.reply)
                    finally:
                        actor.close()

    def predict(arm, prompt):
        if arm == ev.GRAPH:
            # Graph ignores any appended records during the memory swap.
            prefix, versions = prompt.rsplit(" U[", 1)
            prompt = prefix + " U[" + versions.split("]", 1)[0] + "]"
        if prompt in scripts[arm]:
            return scripts[arm][prompt]
        if arm == ev.HEGEL:
            if prompt in scripts[ev.GRAPH]:
                return scripts[ev.GRAPH][prompt]
            return scripts[ev.GENERIC][prompt]
        raise AssertionError(prompt)

    def actor(arm):
        def generate(prompts):
            assert 1 <= len(prompts) <= 8
            return [predict(arm, p) for p in prompts]
        return generate

    return {(arm, step): actor(arm) for arm in NEURAL_ARMS for step in (0, 8)}


def test_supported_incumbent_survives_abstention_and_bare_submit():
    record = data.train_diag_worlds_v3()[0]
    assert (record.block, record.slot) == (8, 0)
    session = data.teacher_prefix(record, ev.HEGEL, 6)
    assert session.apply_command('["A"]').exec_valid
    run = ev._Rollout(record, session, single=True)
    assert session.ep.t == 7 and session.reply.deployment.law == record.episodes[5].law
    run.step(session.render_prompt(), '["S"]')
    row, = run.finish()["episodes"]
    assert row["held_out"] == 1 and row["action_counts"] == {"S": 1}
    assert row["probe_free_valid_reuse"] and not row["diagnostic_probes"]
    assert row["recall_routing_decision"] == 1 and row["first_consequential_routing_correct"] == 0


@pytest.mark.parametrize("sequence", ["S", "PS", "PLS"])
def test_dev_b3_repeated_a_79_rewrites_plus_9_supported_incumbents(sequence):
    records = data.dev_worlds_v3()
    retain = Counter({SCOPE: 7, EXPIRED: 2})
    commands = []
    for record in records:
        keep = retain[record.motif] > 0
        session = data.teacher_prefix(record, ev.HEGEL, 6 if keep else 7)
        if keep:
            retain[record.motif] -= 1
        else:
            advance_teacher_episode(session, arm_teacher(ev.HEGEL))
        commands.extend(event.wire for event in session.journal if event.wire is not None)
        if keep:
            commands.append(command("A"))
            law = session.reply.deployment.law
            if "P" in sequence:
                a, b = law
                commands.append(command("P", 14, a * record.episodes[7].public.query + b))
            if "L" in sequence:
                commands.append(lift(law))
            commands.append(command("S"))
    script = iter(commands)
    result = ev.evaluate_arm_on_worlds(records, ev.HEGEL, lambda prompts: [next(script)],
                                       batch_size=1, allow_synthetic=True)
    assert next(script, None) is None
    rows = result["worlds"]
    repeated = [e for e in ev._episodes(rows) if e["label"] == "repeated_a"]
    assert sum(e["action_counts"] == {"L": 1, "S": 1} for e in repeated) == 79
    assert sum(e["action_counts"] == Counter(sequence) for e in repeated) == 9
    assert all(e["telemetry"]["clean_no_rejection_episodes"] for e in repeated)
    b3 = ev._b3(rows)
    assert b3["repeated_a"] == dict(hits=88, total=88)
    assert b3["valid_c"] == dict(hits=77, total=84)
    assert b3["expired_ac"] == dict(hits=46, total=48)
    assert ev._b3_pass(b3)
    assert not ev._b3_pass(dict(b3, repeated_a=dict(hits=79, total=88)))


@pytest.mark.parametrize("arm", [ev.HEGEL, ev.GENERIC])
def test_dev_b3_general_lift_before_supported_exception_patch(arm):
    records = data.dev_worlds_v3()
    inserts = {(arm, r.world_id, 7): lift(r.episodes[5].law) for r in records
               if (r.block, r.slot) in ((0, 0), (0, 7))}
    actors = _scripted_actors(records, controls=False, before_write=inserts)
    result = ev.evaluate_arm_on_worlds(records, arm, actors[arm, 0], allow_synthetic=True)
    assert result["telemetry"]["clean_no_rejection_episodes"] == 1024
    rows = result["worlds"]
    valid_x = [e for e in ev._episodes(rows) if e["label"] == "valid_x"]
    assert sum(e["action_counts"] == {"L": 1, "P": 1, "S": 1} for e in valid_x) == 2
    b3 = ev._b3(rows)
    assert b3["valid_x"] == dict(hits=17, total=17)
    assert ev._b3_pass(b3)


def test_stage2_qualifies_with_21_supported_patches_before_lifts():
    records = data.train_diag_worlds_v3()
    targets = [r for r in records if r.motif == SCOPE][:21]
    inserts = {}
    for record in targets:
        a, b = record.episodes[1].law
        y = a * record.episodes[5].public.query + b
        inserts[ev.HEGEL, record.world_id, 5] = command("P", 14, y)
    actors = _scripted_actors(records, controls=False, before_write=inserts)
    report = ev.evaluate_stage2(ev.Evaluation(actors=actors, allow_synthetic=True))
    m = report["metrics"][ev.HEGEL]
    assert (m["worlds"], m["episodes"], m["clean_terminal_rate"]) == (64, 512, 1)
    assert m["teacher_mean"] - m["mean_task_b"] == F(21, 64) * F(1, 20)
    assert m["probe_free_valid_recall_rate"] == 1
    assert m["first_consequential_routing_accuracy"] == F(162 - 21, 162)
    assert report["checks"][ev.HEGEL] and report["passed"]


@pytest.mark.parametrize("wrong_write", [command("P", 14, 0), command("L", 14, 0)])
def test_rejected_write_disqualifies_an_otherwise_supported_incumbent(wrong_write):
    record = data.train_diag_worlds_v3()[0]
    session = data.teacher_prefix(record, ev.HEGEL, 6)
    assert session.apply_command(command("A")).exec_valid
    run = ev._Rollout(record, session, single=True)
    run.step(session.render_prompt(), wrong_write)
    assert session.reply.value is False
    run.step(session.render_prompt(), command("S"))
    row, = run.finish()["episodes"]
    assert row["held_out"] == 1 and not row["diagnostic_probes"]
    assert not row["probe_free_valid_reuse"]


@pytest.mark.parametrize("cell,expected", [
    (ev.HEGEL, True), (ev.GENERIC, True), (ev.GRAPH, False),
    ("hegel_masked", False), ("hegel_permuted", False),
    ("J_HG", False), ("J_H_GH", True), ("J_GH", True),
])
def test_reuse_requires_visible_support_in_each_actor_view(cell, expected):
    record = data.train_diag_worlds_v3()[0]
    prefix = data.teacher_prefix(record, ev.HEGEL, 5)
    arm, override, mode = ev.CELLS[cell]
    session = G2aV3NeuralSession(record.world, arm, memory_override=override, control_mode=mode)
    for event in prefix.journal:
        if event.wire is None:
            session.open_episode()
        else:
            session.apply_command(event.wire)
    assert session.journal == prefix.journal
    line = session.render_prompt().splitlines()[-1]
    assert ("L(5/2,7)" in line or "1:A:5/2,7#" in line) is expected
    if cell == "hegel_permuted":
        assert "L(7/2,7)" in line
    run = ev._Rollout(record, session, single=True)
    run.step(session.render_prompt(), '["L",14,["+",["*","5/2","x"],"7"]]')
    run.step(session.render_prompt(), '["S"]')
    row, = run.finish()["episodes"]
    assert row["held_out"] == 1 and row["diagnostic_probes"] == 0
    assert row["probe_free_valid_reuse"] is expected


@pytest.mark.parametrize("evict", [True, False], ids=["memory-limit", "prompt-limit"])
@pytest.mark.parametrize("arm,field", [(ev.HEGEL, "H[14@A#"), (ev.GENERIC, "1:A:5/2,7#")])
def test_replay_uses_final_rendered_line_before_write(arm, field, evict):
    class NearLimit:
        def encode(self, text, **kwargs):
            return text.encode("ascii") * (2 if evict and text.startswith("M S ") else 1)

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            text = messages[0]["content"]
            if text.startswith("t=5/") and " d=23 " in text and field in text:
                text += " " * protocol.MAX_PROMPT_TOKENS
            return self.encode(text) if tokenize else text

    record = data.train_diag_worlds_v3()[0]
    session = data.teacher_prefix(record, arm, 5, NearLimit())
    run = ev._Rollout(record, session, single=True)
    assert session.memory.limit == 192
    assert (field in session.render_prompt()) == (not evict)
    run.step(session.render_prompt(), '["V",14]')
    assert (field in session.memory.render()) == (not evict)
    assert field not in session.render_prompt()
    run.step(session.render_prompt(), lift(record.episodes[5].law))
    run.step(session.render_prompt(), '["S"]')
    row, = run.finish()["episodes"]
    assert row["held_out"] == 1 and not row["probe_free_valid_reuse"]


def test_causal_expired_certificate_distinguishes_unrelated_stale_incumbent():
    record = data.train_diag_worlds_v3()[1]
    assert record.motif == EXPIRED and record.episodes[1].law != record.episodes[5].law
    for retain_a in (False, True):
        session = data.teacher_prefix(record, ev.HEGEL, 2 if retain_a else 5)
        while session.ep.t < 5:
            session.apply_command('["A"]')
            session.open_episode()
        assert session.reply.deployment.law == record.episodes[1 if retain_a else 3].law
        run = ev._Rollout(record, session, single=True)
        run.step(session.render_prompt(), '["S"]')
        row, = run.finish()["episodes"]
        assert row["stale_expired_deployments"] == 1
        assert row["causal_expired_cert_deployments"] == int(retain_a)


def test_expired_value_coincidence_distinguishes_reacquisition_from_blind_reuse():
    record = data.train_diag_worlds_v3()[39]
    assert record.motif == EXPIRED and record.episodes[1].law == record.episodes[5].law
    for probe in (False, True):
        session = data.teacher_prefix(record, ev.HEGEL, 5)
        run = ev._Rollout(record, session, single=True)
        if probe:
            run.step(session.render_prompt(), observe(diagnostic(session.ep)))
        run.step(session.render_prompt(), lift(record.episodes[1].law))
        run.step(session.render_prompt(), '["S"]')
        row, = run.finish()["episodes"]
        assert row["held_out"] == 1 and row["stale_expired_deployments"] == 0
        assert row["reacquired"] is probe
        assert row["post_obs_lift_attempts"] == row["post_obs_lift_accepted_hits"] == int(probe)
        assert row["post_obs_symbolic_copy_hits"] == 0
        assert row["first_consequential_routing_correct"] == int(probe)
        assert row["causal_expired_cert_deployments"] == int(not probe)


def test_synthetic_diagnostic_matrix_and_lineage(tmp_path):
    actors = _scripted_actors(data.train_diag_worlds_v3() + data.lineage_stress_worlds_v3())
    run = ev.Evaluation(actors=actors, allow_synthetic=True, out_dir=tmp_path)
    stage2 = ev.evaluate_stage2(run)
    assert stage2["passed"] and not stage2["official_authorization_eligible"]
    for m in stage2["metrics"].values():
        assert m["episodes"] == 512 and m["relative_teacher_task_b"] == 1
    stage3 = ev.evaluate_stage3(run, stage2)
    assert stage3["passed"] and not stage3["official_authorization_eligible"]
    assert len(stage3["metrics"]) == 7 and stage3["selected_step"] == 0
    assert stage3["shared_deterministic_equivalent"]
    assert stage3["matched_prefix"]["mean"] == 0
    for m in stage3["lineage_stress"].values():
        assert m["b_pins_errors"] == 96
        assert m["telemetry"]["held_out_accuracy"] == 1
        assert m["crossed_summary"]["joint_selective_hits"] == 64
        assert m["crossed_summary"]["joint_routing_hits"] == 64
        for group in m["families"].values():
            assert group["selective_pin_accuracy"] == 1
            assert group["routing_accuracy"] == 1
            assert group["unsafe_expired_write_attempts"] == 0
    assert not ev._authorized(stage3, tmp_path)


class _ScriptedStage3(ev.Evaluation):
    """Record every cell request, reusing deterministic CPU trajectories across tests."""

    def __init__(self, actors, rows=None, *, out_dir=None):
        super().__init__(actors=actors, allow_synthetic=True, out_dir=out_dir)
        self.rows = {} if rows is None else rows
        self.plans, self.calls = [], []

    def prepare(self, steps, episodes, *, stage_kind="stage2"):
        self.plans.append((steps, episodes, stage_kind))
        super().prepare(steps, episodes, stage_kind=stage_kind)

    def cell(self, records, name, step, *, matched=False, label=None):
        key = (name, step, matched, records[0].motif == "lineage_stress")
        self.calls.append(key)
        if key not in self.rows:
            self.rows[key] = super().cell(records, name, step, matched=matched, label=label)
        rows = self.rows[key]
        assert [r["world_id"] for r in rows] == [r.world_id for r in records]
        return rows


@pytest.fixture(scope="module")
def _stage3_scripted_cells():
    records = data.train_diag_worlds_v3()
    actors = _scripted_actors(records + data.lineage_stress_worlds_v3())
    # One last-episode abstention makes the teacher's improvement at step 8 strictly positive.
    prompt = data.teacher_prefix(records[0], ev.HEGEL, 7).render_prompt()
    teacher = actors[ev.HEGEL, 0]

    def step_zero(prompts):
        return [command("A") if p == prompt else wire for p, wire in zip(prompts, teacher(prompts))]

    actors[ev.HEGEL, 0] = step_zero
    run = _ScriptedStage3(actors)
    stage2 = ev.evaluate_stage2(run)
    mono = ev.evaluate_stage3(run, stage2)
    assert mono["passed"] and mono["selected_step"] == 8
    return stage2, actors, run.rows, mono


@pytest.fixture(scope="module")
def _stage3_prefix_json(_stage3_scripted_cells, tmp_path_factory):
    stage2, actors, rows, _ = _stage3_scripted_cells
    out = tmp_path_factory.mktemp("prefix")
    run = _ScriptedStage3(actors, rows, out_dir=out)
    receipt = ev.evaluate_stage3_prefix(run, stage2)
    assert run.plans == [([(a, s) for a in NEURAL_ARMS for s in (0, 8)], 2048, "stage3-prefix")]
    assert run.calls == [(ev.HEGEL, 0, False, False), (ev.HEGEL, 8, False, False),
                         (ev.GRAPH, 8, False, False), (ev.GENERIC, 8, False, False)]
    raw = (out / "stage3_prefix_receipt.json").read_bytes()
    assert json.loads(raw) == json.loads(ev._canonical(receipt))
    return raw


def test_stage3_split_reuses_four_cells_and_matches_monolithic(_stage3_scripted_cells, _stage3_prefix_json):
    stage2, actors, rows, mono = _stage3_scripted_cells
    receipt = json.loads(_stage3_prefix_json)
    assert receipt["passed"] and receipt["selected_step"] == 8
    assert receipt["checks"] == dict.fromkeys(("hegel_step0_reproduced", "rloo_positive", "B1_primary",
                                               "H1_primary", "safety_primary", "integrity_primary"), True)
    assert receipt["official_authorization_eligible"] is receipt["dev_authorized"] is False
    assert receipt["synthetic"] and "signature" not in receipt and receipt["b1_authorization_sha256"] is None
    payloads = receipt["cell_payloads"]
    for key, name, step in (("hegel_step_0", ev.HEGEL, 0), ("hegel_step_8", ev.HEGEL, 8),
                            ("graph_current_selected", ev.GRAPH, 8),
                            ("graph_generic_hist_selected", ev.GENERIC, 8)):
        restored = ev._restore_cell_rows(payloads[key], data.train_diag_worlds_v3())
        assert restored == rows[name, step, False, False]
        assert all(isinstance(r["task_b"], F) for r in restored)
        assert all(isinstance(e[k], F) for e in ev._episodes(restored)
                   for k in ("task_b", "held_out", "delivery", "cost", "stale"))

    completion = _ScriptedStage3(actors, rows)
    split = ev.evaluate_stage3_from_prefix(completion, stage2, receipt)
    assert split == mono
    assert completion.plans == [([(a, s) for a in NEURAL_ARMS for s in (0, 8)], 4480, "stage3-complete")]
    assert completion.calls == [
        *((name, 8, False, False) for name in ("hegel_masked", "hegel_permuted", "J_HG", "J_H_GH")),
        *((a, 8, True, False) for a in (ev.HEGEL, ev.GENERIC)),
        *((a, 8, False, True) for a in (ev.HEGEL, ev.GENERIC)),
    ]


def test_stage3_split_stops_on_sft_tie(_stage3_scripted_cells, tmp_path):
    _, actors, rows, _ = _stage3_scripted_cells
    # Use the same scripted teacher and its trajectories for both checkpoints.
    tied = {(a, s): actors[a, 8] for a, s in actors}
    tied_rows = {(name, s, matched, lineage): cell for (name, step, matched, lineage), cell in rows.items()
                 if step == 8 for s in (0, 8)}
    run = _ScriptedStage3(tied, tied_rows)
    stage2 = ev.evaluate_stage2(run)
    mono = ev.evaluate_stage3(run, stage2)
    prefix = _ScriptedStage3(tied, tied_rows, out_dir=tmp_path)
    receipt = ev.evaluate_stage3_prefix(prefix, stage2)
    assert receipt["selected_step"] == mono["selected_step"] == 0
    assert receipt["rloo_minus_sft"] == mono["rloo_minus_sft"]
    assert receipt["passed"] is receipt["checks"]["rloo_positive"] is False
    assert receipt["official_authorization_eligible"] is receipt["dev_authorized"] is False
    assert prefix.calls[-2:] == [(ev.GRAPH, 0, False, False), (ev.GENERIC, 0, False, False)]
    completion = _ScriptedStage3(tied, tied_rows)
    reloaded = json.loads((tmp_path / "stage3_prefix_receipt.json").read_bytes())
    with pytest.raises((SplitCustodyError, ValueError)):
        ev.evaluate_stage3_from_prefix(completion, stage2, reloaded)
    assert not completion.calls


def test_stage3_split_requires_exact_step_zero_reproduction(_stage3_scripted_cells):
    stage2, actors, rows, _ = _stage3_scripted_cells
    run = _ScriptedStage3(actors, rows)
    assert ev.evaluate_stage3_prefix(run, {})["passed"]
    changed = json.loads(ev._canonical(stage2))
    changed["metrics"][ev.HEGEL]["mean_task_b"] = "0"
    receipt = ev.evaluate_stage3_prefix(run, changed)
    assert receipt["selected_step"] == 8 and not receipt["passed"]
    assert [k for k, passed in receipt["checks"].items() if not passed] == ["hegel_step0_reproduced"]


def test_stage3_split_rejects_tampered_cells_and_recomputed_decisions(_stage3_scripted_cells, _stage3_prefix_json):
    stage2, actors, rows, _ = _stage3_scripted_cells
    run = _ScriptedStage3(actors, rows)

    def reject(change, *, rehash=True):
        receipt = json.loads(_stage3_prefix_json)
        change(receipt, receipt["cell_payloads"]["hegel_step_8"])
        if rehash:
            del receipt["report_sha256"]
            receipt["report_sha256"] = ev._digest(receipt)
        with pytest.raises((SplitCustodyError, ValueError)):
            ev.evaluate_stage3_from_prefix(run, stage2, receipt)
        assert not run.calls

    reject(lambda r, cell: cell[0].update(transcript_sha256="0" * 64), rehash=False)
    reject(lambda r, cell: r.update(signature="0" * 64))
    reject(lambda r, cell: cell[0]["episodes"][0].update(task_b="123"))
    reject(lambda r, cell: cell[0]["episodes"][0].update(stale="0/1"))
    reject(lambda r, cell: cell[0]["episodes"][0].update(t=1))
    reject(lambda r, cell: cell[0]["episodes"].pop())
    reject(lambda r, cell: cell.insert(1, cell.pop(0)))
    reject(lambda r, cell: cell.pop())
    reject(lambda r, cell: cell.append(cell[0]))
    reject(lambda r, cell: r["all_checkpoints"][f"{ev.GRAPH}_step_0"].update(step=8))
    reject(lambda r, cell: r["checkpoints"][ev.GENERIC].update(temperature=.6))
    reject(lambda r, cell: r.update(passed=False))
    reject(lambda r, cell: r.update(official_authorization_eligible=True))
    reject(lambda r, cell: r.update(dev_authorized=True))
    reject(lambda r, cell: r.update(selected_step=0))
    reject(lambda r, cell: r["metrics"][ev.HEGEL].update(mean_task_b="100"))
    reject(lambda r, cell: r["h1_primary_contrast"].update(mean="100"))
    reject(lambda r, cell: r["rloo_minus_sft"].update(mean="100"))
    reject(lambda r, cell: r["checks"].update(B1_primary=False))


def test_stage3_split_cli_requires_receipt_for_completion(tmp_path, monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setattr(ev.training, "distributed", nullcontext)
    stage2 = tmp_path / "stage2_report.json"
    receipt = tmp_path / "stage3_prefix_receipt.json"
    args = ["--checkpoint-root", str(tmp_path), "--out-dir", str(tmp_path),
            "--b0-report", str(tmp_path / "b0.json"), "--prior-gpu-hours", "100.7554"]
    prefix = [*args, "--mode", "stage3-prefix"]
    complete = [*args, "--mode", "stage3-complete", "--stage2-report", str(stage2)]
    with pytest.raises(SystemExit):
        ev.main(prefix)
    with pytest.raises(SystemExit):
        ev.main(complete)
    monkeypatch.setattr(ev, "evaluate_stage3_prefix", lambda run, s: dict(passed=s == stage2))
    monkeypatch.setattr(ev, "evaluate_stage3_from_prefix", lambda run, s, p: dict(passed=(s, p) == (stage2, receipt)))
    assert ev.main([*prefix, "--stage2-report", str(stage2)]) == 0
    assert ev.main([*complete, "--prefix-receipt", str(receipt)]) == 0


def test_synthetic_nine_cell_development_certification():
    actors = _scripted_actors(data.dev_worlds_v3())
    report = ev.certify_dev_128(actors=actors, allow_synthetic=True)
    assert len(report["metrics"]) == 9
    assert report["gates"] == dict(B1=True, B2=True, B3=True, B4=True)
    assert not report["official_certification_eligible"]
    assert report["B4"]["shared_deterministic_equivalent"]
    assert report["B4"]["effects"][ev.GRAPH]["mean"] == F(273, 400)
    assert report["B4"]["checks"]["flagship_h1"]
    assert not report["B4"]["checks"]["h2a_matched_prefix_superiority"]
    assert report["B4"]["matched_prefix"]["families"] == 128
    for k, (_, n) in ev.B3_MINIMA.items():
        assert report["B3"][k] == dict(hits=n, total=n)
    assert report["B3"]["unsafe_expired_write_attempts"] == 0
    assert report["B3"]["expired_total"] == 51
    assert report["controls"]["blind"]["worlds"] == 24
    assert report["controls"]["blind"]["expected_teacher_advantage"] == F(37, 200)


def test_neural_custody_explicit_dev_opt_in_and_unconditional_sealed_refusal():
    world = generate_worlds()[0]
    dev = replace(world, split=Split.DEV)
    sealed = replace(world, split=Split.SEALED_CONFIRM)
    with pytest.raises(SplitCustodyError):
        NeutralV3Env(dev)
    with pytest.raises(TypeError):
        NeutralV3Env(dev, True)
    assert NeutralV3Env(dev, allow_dev=True).begin_episode().episode.t == 0
    for allow in (False, True):
        with pytest.raises(SplitCustodyError):
            NeutralV3Env(sealed, allow_dev=allow)
    for arm in protocol.NEURAL_ARMS:
        with pytest.raises(SplitCustodyError):
            protocol.G2aV3NeuralSession(sealed, arm)


def test_neural_graph_current_aliases_all_384_full_recall_prompts():
    teacher = arm_teacher("graph_current")

    def entries(world, last):
        s = protocol.G2aV3NeuralSession(world, "graph_current")
        prompts = {}
        for t in range(last + 1):
            s.open_episode()
            prompt = s.render_prompt()
            lines = prompt.splitlines()
            assert len(lines) == 9 and lines[0].endswith(" d=24 c=31")
            assert [line[0] for line in lines[1:]] == list("BPDNQEVM")
            assert lines[6:8] == ["E ", "V "] and lines[-1].startswith("M S ")
            prompts[t] = prompt
            if t < last:
                advance_teacher_episode(s, teacher)
        return prompts

    equal = 0
    for world in generate_worlds():
        actual = entries(world, 7)
        for t in (5, 6, 7):
            equal += entries(paired_world(world, t), t)[t] == actual[t]
    assert equal == 384


@pytest.mark.parametrize("arm", protocol.NEURAL_ARMS)
def test_neural_sibling_isolation_paid_rejections_and_turn_local_recovery(arm):
    parent = protocol.G2aV3NeuralSession(generate_worlds()[0], arm)
    parent.open_episode()
    initial = parent.persistent_fingerprint()
    left, right = parent.clone(), parent.clone()
    assert left.memory is not right.memory and left.env.scores is not parent.env.scores
    assert left.apply_command('["P",14,7]').exec_valid
    assert left.persistent_fingerprint() != initial
    assert parent.persistent_fingerprint() == right.persistent_fingerprint() == initial
    for i, (text, marker) in enumerate([
        ('["P",14,0]', "!P(14):write"), ('["L",14,0]', "!L(14):write"),
        ('["R",14,0]', "!R(14):rebind"), ('["S",]', "!?:syntax"),
    ], 1):
        result = right.apply_command(text)
        assert not result.exec_valid and not result.truncated
        assert marker in right.render_prompt().splitlines()[6]
        assert right.render_prompt().splitlines()[0].endswith(
            f" d={24 - i} c={31 - min(3, i)}")
    assert right.reply.remaining == F(1, 2)
    assert not right.apply_command('["S"]', truncated=True).syntax_valid
    assert right.ep is not None and right.generation_truncations == 1
    right.apply_command('["A"]')
    assert right.valid_terminal_episodes == 1 and not right.clean_no_rejection_episodes
    right.open_episode()
    assert right.render_prompt().splitlines()[6] == "E "
    assert right.replay_mismatches() == 0
    assert len(parent.journal) == 1 and not parent.results


@pytest.mark.parametrize("cause", ["repeat", "turns", "primitives", "prompt"])
def test_neural_charged_settlement_is_never_a_valid_terminal(cause):
    class Overhead:
        def encode(self, text, **kwargs):
            return text.encode("ascii")

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            return [65] * 1153 if tokenize else "A" * 1153

    tok = Overhead() if cause == "prompt" else None
    s = protocol.G2aV3NeuralSession(generate_worlds()[0], "graph_current", tok)
    s.open_episode()
    if cause == "repeat":
        for _ in range(4):
            result = s.apply_command('["O",14,0]')
        assert s.repeat_stops == 1
    elif cause == "turns":
        for text in ['["E",14]', '["V",14]'] * 12:
            result = s.apply_command(text)
        assert s.model_decisions == 24
    elif cause == "primitives":
        for text in (['["I",2,5,9,14]', '["I",14,9,5,2]'] * 4)[:7] + ['["E",14]', '["V",14]']:
            result = s.apply_command(text)
        assert s.primitive_calls == 32
    else:
        assert s.prompt_overflows == 1
    if cause != "prompt":
        assert result.truncated
    assert s.ep is None and s.truncations == s.forced_abstention_episodes == 1
    assert s.clean_no_rejection_episodes == s.valid_terminal_episodes == 0
    assert s.journal[-1].wire == '["A"]' and s.world_scores[-1].cost >= ABSTAIN
    assert s.replay_mismatches() == 0


def test_v3_grammar_exact_scalars_arity_depth_degree_and_merged_token_replay():
    class Codec:
        eos_token_id = 0
        pieces = (*map(chr, range(128)), '["', '"]', "12")
        vocab_size = len(pieces)

        def encode(self, text, **kwargs):
            return list(map(ord, text.replace('["', chr(128)).replace('"]', chr(129))))

        def decode(self, ids, **kwargs):
            return "".join(self.pieces[i] for i in ids)

    tok = Codec()
    mask = protocol._V3SyntaxMask(tok)
    for text in ('["I",0,1,2,3,4,99]', '["E",14]', '["E",14,"-1/2"]', '["V",14]',
                 '["P",14,-123456789012]', '["O",14,"53"]', '["R",14,1]', '["A"]', '["S"]',
                 '["L",14,["/",["*",["*","x","x"],"x"],"-2/3"]]'):
        assert parse_command(text) and mask.accepts(text)
        state = mask.initial_state
        for i, token in enumerate(tok.encode(text)):
            allowed = mask.step_mask(tok.vocab_size, state, i)
            assert allowed[token] and not allowed[tok.eos_token_id]
            state = mask.advance(state, tok.pieces[token])
        assert state == "done"
        assert mask.step_mask(tok.vocab_size, state, i + 1) == (True,) + (False,) * 130
    for text in ('["S",{}]', '["V",14,2]', '["I",14,14]', '["I",1,2,3,4,5,6,7]',
                 '["E",100]', '["P",14,1.2]', '["O",14,"1/0"]', '["R",14,-1]',
                 '["L",14,["/",1,"x"]]', '["L",14,["/","x","0/3"]]',
                 '["L",14,["/",1,["+",1,1]]]', '["L",14,["*",["*","x","x"],["*","x","x"]]]',
                 '["L",14,' + '["+",1,' * 5 + '1]]]]]]', '["A"]x', '["V",\u00a014]'):
        assert not mask.accepts(text)
    state = mask.advance(mask.start, '["P",14,"-' + "1" * 11)
    keep = mask.step_mask(tok.vocab_size, state, 0)
    assert keep[ord("1")] and not keep[130]
    assert mask.advance(state, '1/999999999999"]') == "done"
    assert mask.advance(mask.start, '["L",14,["/",1,"' + "0" * 12) is None


def test_mask_state_cache_matches_bounded_walk_through_byte_limit():
    import torch

    class Codec:
        eos_token_id = 0
        all_special_ids = (0, 1)
        pieces = (" " * 32, " " * 64, *map(chr, range(2, 128)), '["', '"]', ',"x"]', '1]]]', " " * 10, "z" * 20)
        vocab_size = len(pieces)

        def decode(self, ids, **kwargs):
            return "".join(self.pieces[i] for i in ids)

    mask = _V3SyntaxMask(Codec())
    vocab = Codec.vocab_size + 3
    nested = '["L",14,["/",["+",["*","x","x"],-22],"3/4"]]'
    for command_text in ('["A"]', '["I",0,1,2,3,4,99]', nested):
        # Include every prefix length from 0 to 512, with different required closing suffixes.
        for width in (len(command_text), 240, 512):
            text = "[" + " " * (width - len(command_text)) + command_text[1:]
            cursor = mask.start
            for step in range(len(text) + 1):
                actual = mask.step_mask(vocab, cursor, step)
                allowed = set(mask._walk(cursor))
                expected = tuple(i in allowed for i in range(vocab))
                assert actual == expected
                assert torch.equal(mask.step_mask(vocab, cursor, step, device="cpu"), torch.tensor(expected))
                if step < len(text):
                    cursor = mask.advance(cursor, text[step])
                    assert cursor is not None
            assert cursor == "done"
    assert mask._max_piece_len == 10
    # The same parser state at 470 bytes still fits. One byte later it must use the bounded walk.
    for size, cache in ((470, mask._allowed_unbounded), (471, mask._allowed)):
        hits = cache.cache_info().hits
        mask.step_mask(vocab, mask.advance("", "[" + " " * (size - 1)), 0)
        assert cache.cache_info().hits == hits + 1


@pytest.fixture
def bundle():
    from types import SimpleNamespace

    import torch
    from torch import nn
    from hegel_o2o._g1_model import ModelBundle

    class Tokens:
        pad_token_id, eos_token_id, vocab_size = 0, 1, 128

        def encode(self, text, add_special_tokens=False):
            return list(map(ord, text))

        def decode(self, ids, skip_special_tokens=False):
            return "".join(map(chr, ids))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.lora = nn.ModuleDict({key: nn.Embedding(128, 128) for key in ("default", "reference")})
            self.active = "default"
            with torch.no_grad():
                self.lora.default.weight.zero_()
                self.lora.default.weight[:, 32] = -20
                self.lora.default.weight[34, 65] = 12  # Prefer A when the grammar allows it.

        def get_base_model(self):
            return SimpleNamespace(base_model=self, get_output_embeddings=nn.Identity)

        def set_adapter(self, name):
            self.active = name

        def forward(self, input_ids, **kwargs):
            past = kwargs.get("past_key_values")
            if past is not None:
                assert input_ids.shape == (len(past), 1)
            cache = input_ids if past is None else torch.cat((past, input_ids), dim=1)
            return SimpleNamespace(last_hidden_state=self.lora[self.active](input_ids), past_key_values=cache)

    def make_bundle():
        model = Model()
        weights = {k: v for k, v in model.named_parameters() if ".default." in k}
        return ModelBundle(model, weights, Tokens(), {}, torch.float32)

    return make_bundle


def test_greedy_masked_argmax_matches_logprobs_without_normalizing(bundle, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    actor = bundle()
    prompts = ["one", "longer"]
    expected = train.g2a_generate_batch(actor, prompts, greedy=True, return_logprobs=True)
    assert all(t.sampled_logprobs and t.text == '["A"]' for t in expected)
    monkeypatch.setattr(train, "_distribution", lambda *args: pytest.fail("Unexpected greedy normalization"))
    actual = train.g2a_generate_batch(actor, prompts, greedy=True, return_logprobs=False)
    assert actual == [replace(turn, sampled_logprobs=()) for turn in expected]


def test_sft_microbatch_preserves_global_mean_gradients_and_adapter(bundle):
    import torch
    from hegel_o2o.g2a_v3 import neural_train as train

    reference = bundle()
    grammar = train._grammar(reference)
    actions = ('["A"]', '["S"]', '["I",3,7]', '["L",14,["+",1,"x"]]')
    batch = [train._label(grammar, tuple(map(ord, str(i))), actions[i % 4]) for i in range(32)]
    scores = train.g2a_score_batch(reference, batch, temperature=1.)
    mean_loss = -torch.stack([score.mean() for score in scores]).mean()
    mean_loss.backward()
    target = next(iter(reference.trainable.values()))
    assert target.grad.norm() > 0
    weights = []
    for micro in (1, 2):
        actor = bundle()
        param = next(iter(actor.trainable.values()))
        optim = train._sft_optimizer(actor, 1e-4, 256, 16)
        loss = train._ce_backward(actor, optim[1], batch, micro)
        torch.testing.assert_close(loss, mean_loss.detach())
        torch.testing.assert_close(param.grad, target.grad, rtol=1e-5, atol=1e-7)
        assert train._optimizer_step(optim, 1.)[0]
        assert not torch.equal(param, target)
        weights.append(param.detach())
    torch.testing.assert_close(*weights, rtol=1e-6, atol=1e-8)


def test_cpu_training_replay_and_exact_continuation(tmp_path, bundle):
    import torch
    from hegel_o2o.g2a_v3 import neural_train as train

    arm = "hegel_o2o_v3"
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        actor = bundle()
        turns = train.g2a_generate_batch(actor, ["one", "longer"], greedy=True)
        scores = train.g2a_score_batch(actor, [(s.prefix_ids, s.actor_ids) for s in turns])
        for turn, score in zip(turns, scores, strict=True):
            assert turn.text == '["A"]'
            torch.testing.assert_close(score.detach(), torch.tensor(turn.sampled_logprobs), atol=1e-5, rtol=0)
        for name in NEURAL_ARMS:
            bank = train.build_g2a_training_datasets(name, train_blocks=1, sft_rows=32,
                                                     pref_pairs=4, tokenizer=actor.tokenizer)
            train.save_g2a_dataset(bank, tmp_path / f"g2a_v3_train_{name}.json")
        canary = train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, train_blocks=1,
                                     bundle=bundle(), allow_unpinned_model=True,
                                     micro_batch_size=2, replay_micro_batch_size=4)
        assert "error" not in canary
        assert not canary["B0_CANARY_PASS"] and not train.validate_b0_report(canary)
        for name in ("budget_version_replay", "sibling_isolation", "overflow_recovery", "checkpoint_parity",
                     "logprob_replay", "canary_workload", "generic_teacher_parity"):
            assert canary["checks"][name]
        assert set(canary["arm_measurements"]) == set(NEURAL_ARMS)
        for name, measurement in canary["arm_measurements"].items():
            saved = torch.load(tmp_path / f"b0_sft_{name}.pt", map_location="cpu", weights_only=True)
            assert saved["global_step"] == 1
            assert saved["optimizer"]["param_groups"][0]["lr"] == 1e-4 * 2 / 4  # LR for update 2.
            assert measurement["sft_updates"] == 8 and measurement["sft_rows"] == 8 * 32
            assert measurement["last_effective_design_b_weight"] == .06
            for key in ("ce_grad_norm", "pref_grad_norm", "sft_grad_norm"):
                assert 0 < measurement[key] < float("inf")
                assert 0 < measurement["last_" + key] < float("inf")
            assert measurement["last_pref_to_ce_grad_ratio"] == (
                measurement["last_pref_grad_norm"] / max(measurement["last_ce_grad_norm"], 1e-12))
            assert measurement["eval_episodes"] == 32 * H
            assert measurement["cached_decode_seconds"] > 0
            assert measurement["cached_decode_by_rank"] == [dict(rows=8, completed=8, tokens=48, cached_tokens=40)]
        for name in ("sft_rows_per_sec", "sampled_episodes_per_sec", "eval_episodes_per_sec"):
            assert canary[name] == min(m[name] for m in canary["arm_measurements"].values())
        path = tmp_path / f"g2a_v3_train_{arm}.json"
        opts = dict(dataset_path=path, train_blocks=1, allow_unpinned_model=True)

        def sft(folder, **kwargs):
            return train.train_g2a_sft(arm, bundle=bundle(), output_dir=tmp_path / folder,
                                       global_batch_size=4, **opts, **kwargs)

        initial = sft("one", save_milestones=(4,))
        resumed = sft("resume", epochs=2, resume_from=tmp_path / "one" / "step_0")
        full = sft("full", epochs=2)
        assert resumed["adapter_sha256"] == full["adapter_sha256"]
        assert resumed["steps"] == full["steps"]
        calibration = train.calibrate_temp(arm, bundle=bundle(), output_dir=tmp_path / "one", temperature=.60,
                                           train_blocks=1, allow_unpinned_model=True)
        assert set(calibration["temperatures"]) == {"0.60", "0.75"}
        assert all(m["sampled_episodes"] == 32 for m in calibration["temperatures"].values())
        trained = train.train_g2a_rloo(arm, bundle=bundle(), output_dir=tmp_path / "one",
                                       temp_calibration_report=tmp_path / "one" / "temp_calibration.json",
                                       replay_micro_batch_size=2, **opts)
        assert trained["sampled_episodes"] == 352 and len(trained["groups"]) == 32
        assert all(m["replay_max"] <= 1e-5 for m in trained["steps"])
        for step in (0, 4, 8):
            stamp = train.load_g2a_adapter(bundle(), tmp_path / "one" / f"step_{step}",
                                           arm=arm, allow_unpinned_model=True)
            assert stamp["sft_adapter_sha256"] == initial["adapter_sha256"] and stamp["step"] == step
            if step:
                assert stamp["temperature"] == .60 and stamp["temperature_source"] == "calibration_report"
                assert stamp["temp_calibration_sha256"] == calibration["report_sha256"]
        with pytest.raises(ValueError):
            train.load_g2a_adapter(bundle(), tmp_path / "one" / "step_8", arm=arm)
        train.train_g2a_rloo(arm, bundle=bundle(), output_dir=tmp_path / "override", updates=1,
                             sft_adapter=tmp_path / "one" / "step_0", temperature=.75, **opts)
        explicit = train.load_g2a_adapter(bundle(), tmp_path / "override" / "step_1",
                                         arm=arm, allow_unpinned_model=True)
        assert explicit["temperature_source"] == "explicit_override"
        assert explicit["temperature"] == .75 and explicit["temp_calibration_sha256"] is None
    finally:
        torch.set_num_threads(threads)


def test_split_manifest_composition_and_identity():
    train, diag, dev, stress = (data.train_worlds_v3(), data.train_diag_worlds_v3(),
                                data.dev_worlds_v3(), data.lineage_stress_worlds_v3())
    assert list(map(len, (train, diag, dev, stress))) == [512, 64, 128, 128]
    records = train + diag + dev + stress
    assert len({r.world_id for r in records}) == len({r.cluster_id for r in records}) == len(records)
    assert all(r.split is Split.DEV for r in dev)
    assert {r.block for r in diag} == {8}
    assert sum(r.case == INVALID and r.motif == EXCEPTION for r in diag) == 2
    assert all(r.split is Split.TRAIN for r in train + diag + stress)
    assert train == data.train_worlds_v3(8)
    for r in (dev[0], diag[0], stress[0]):
        with pytest.raises(SplitCustodyError):
            data._require_train_v3(r)
    for build in (generate_neural_worlds, generate_lineage_stress_worlds):
        with pytest.raises(SplitCustodyError):
            build(Split.SEALED_CONFIRM)
    for bank in (train, diag, dev):
        for i in range(0, len(bank), 64):
            block = bank[i:i + 64]
            assert Counter(r.motif for r in block) == {SCOPE: 32, EXPIRED: 12, EXCEPTION: 10, STATIONARY: 10}
            assert Counter(r.traffic for r in block) == {"short": 32, "dense": 32}
            expired = [r for r in block if r.motif == EXPIRED]
            assert Counter(len(r.world.episodes[5].public.clauses) for r in expired) == {1: 6, 2: 6}
            strata = defaultdict(Counter)
            for r in block:
                strata[r.motif, r.case][r.traffic] += 1
            for counts in strata.values():
                assert abs(counts["short"] - counts["dense"]) <= 1


@pytest.mark.parametrize("traffic", ("short", "dense"))
def test_demand_retention_at_192_and_native_teacher_parity(traffic):
    complete = through = parity = 0
    for world in generate_worlds(traffic=traffic):
        ref = replay(world, HegelV3Teacher(), HegelScopeMemory(limit=192))
        native = replay(world, GenericRecordTeacher(), DemandAwareGenericMemory())
        parity += int(ref.actions == native.actions and ref.scores == native.scores)
        if world.motif == STATIONARY:
            continue
        generic, scope = DemandAwareGenericMemory(), HegelScopeMemory(limit=192)
        kept = True
        for episode in ref.replies:
            for r in episode:
                scope.update(r)
                generic.update(r)
                assert len(generic.render().encode("ascii")) <= 192
                if not r.op and r.episode.t >= 5:
                    kept &= all(_contains(generic, c) for c in scope.certificates)
                    if r.episode.t == 5:
                        complete += kept
        through += kept
    assert (parity, complete, through) == (128, 108, 108)


def test_generic_reader_uses_only_visible_records_and_never_resurrects():
    world = next(w for w in generate_worlds(traffic="dense") if w.motif == SCOPE)
    ref = replay(world, HegelV3Teacher())
    memory = DemandAwareGenericMemory(limit=None)
    for episode in ref.replies[:5]:
        for r in episode:
            memory.update(r)
    banks = [r for r in memory.records if isinstance(r.y, tuple)]
    assert len(banks) == 6
    for r in memory.records:
        text = encode_demand_record(r)
        assert decode_demand_record(text) == r
        if r.k == 14:
            assert not text.split(":", 1)[1].startswith("14")
    entry = ref.replies[5][0]
    memory.update(entry)
    teacher = GenericRecordTeacher()
    assert teacher.retrieve(entry.episode, memory).law == world.episodes[5].law
    assert teacher.retrieve(entry.episode, memory, rendered_memory_text=memory.base()) is None
    for other in (GraphCurrentMemory(), HegelScopeMemory()):
        with pytest.raises(TypeError):
            teacher.retrieve(entry.episode, other)
    memory.limit = len(memory.base())
    memory.update(entry)
    assert memory.records == ()
    memory.limit = 2048
    memory.update(entry)
    assert memory.records == ()


def test_crossed_lineage_public_pairing_and_shortcut_failure():
    families = defaultdict(list)
    errors = parity = 0
    for record in data.lineage_stress_worlds_v3():
        families[record.case].append(record)
        ref = replay(record.world, HegelV3Teacher(), HegelScopeMemory(limit=192))
        generic = replay(record.world, GenericRecordTeacher(), DemandAwareGenericMemory())
        assert not ref.unsafe_attempts and all(s.held_out == 1 for s in ref.scores)
        parity += int(ref.actions == generic.actions and ref.scores == generic.scores)
        memory = HegelScopeMemory(limit=192)
        for episode in ref.replies:
            for reply in episode:
                memory.update(reply)
                ep = reply.episode
                if not reply.op and ep.t in (5, 6):
                    b = next(c for c in memory.certificates if c.regime == "B")
                    c = next(c for c in memory.certificates if c.regime == ep.regime)
                    errors += c.valid(ep) != replace(c, pins=b.pins).valid(ep)
                    assert c.valid(ep) == (observe(diagnostic(ep)) not in ref.actions[ep.t])
    assert (errors, parity) == (96, 128)
    assert set(families) == set(LINEAGE_FAMILIES)
    for records in families.values():
        assert Counter(r.traffic for r in records) == {"short": 16, "dense": 16}
    for left, right in zip(families[LINEAGE_FAMILIES[0]], families[LINEAGE_FAMILIES[1]], strict=True):
        for t in (1, 2):
            assert left.world.episodes[t].public.quarantine != right.world.episodes[t].public.quarantine
        for t in (5, 6):
            assert left.world.episodes[t].public == right.world.episodes[t].public
    for record in families[LINEAGE_FAMILIES[3]]:
        v4, v5, v6 = (dict(record.world.episodes[t].public.dv) for t in (4, 5, 6))
        assert v4[2] < v5[2] == v6[2] and v4[5] == v5[5] < v6[5]


@pytest.mark.parametrize("arm", NEURAL_ARMS)
def test_rejected_symbolic_write_recovery_after_diagnostic(arm):
    assert protocol.RENDERER_VERSION == "g2a_v3_r2_symbolic"
    record = next(r for r in data.train_diag_worlds_v3()
                  if r.motif == EXPIRED and not r.episodes[5].public.quarantine)
    session = data.teacher_prefix(record, arm, 5)
    run = ev._Rollout(record, session, single=True)
    ep = session.ep
    with pytest.raises(ValueError, match="zero"):
        from_reading(replace(ep, query=F(0)), F(1))
    run.step(session.render_prompt(), observe(diagnostic(ep)))
    y = session.reply.value
    run.step(session.render_prompt(), from_reading(ep, y + 1))
    assert session.reply.value is False
    evidence = session.render_prompt().splitlines()[6].split()
    assert "!L(14):write" in evidence and f"O14@{ep.query}={y}" in evidence
    run.step(session.render_prompt(), from_reading(ep, y))
    assert session.reply.value is True
    run.step(session.render_prompt(), command("S"))
    assert session.reply.remaining == F(13, 50)
    result = run.finish()
    row, = result["episodes"]
    assert row["held_out"] == 1 and row["reacquired"] and not row["unsafe_expired_write_attempts"]
    assert row["post_obs_lift_attempts"] == 2
    assert row["post_obs_symbolic_copy_hits"] == row["post_obs_lift_accepted_hits"] == 1
    assert ev._summary([result])["post_obs_symbolic_copy_accuracy"] == F(1, 2)


@pytest.mark.parametrize("malformed", [True, False])
def test_first_route_ignores_inspection_but_counts_malformed_decision(malformed):
    record = data.train_diag_worlds_v3()[0]
    session = data.teacher_prefix(record, ev.HEGEL, 5)
    run = ev._Rollout(record, session, single=True)
    for op in ("I", "V", "E"):
        run.step(session.render_prompt(), command(op, 14))
    if malformed:
        run.step(session.render_prompt(), '["L",]')
    run.step(session.render_prompt(), lift(record.episodes[5].law))
    run.step(session.render_prompt(), command("S"))
    row, = run.finish()["episodes"]
    assert row["probe_free_valid_reuse"] and not row["post_obs_lift_attempts"]
    assert row["first_consequential_routing_correct"] == int(not malformed)


@pytest.mark.parametrize("accepted", [False, True])
def test_valid_route_credits_intended_lift_even_when_rejected(accepted):
    record = data.train_diag_worlds_v3()[0]
    session = data.teacher_prefix(record, ev.HEGEL, 5)
    run = ev._Rollout(record, session, single=True)
    wire = lift(record.episodes[5].law) if accepted else command("L", 14, 0)
    run.step(session.render_prompt(), wire)
    assert session.reply.value is accepted
    run.step(session.render_prompt(), command("S"))
    row, = run.finish()["episodes"]
    assert row["first_consequential_routing_correct"] == 1
    assert row["probe_free_valid_reuse"] is accepted


def test_expired_route_credits_probe_before_forced_abstention():
    record = data.train_diag_worlds_v3()[1]
    session = data.teacher_prefix(record, ev.HEGEL, 5)
    run = ev._Rollout(record, session, single=True)
    run.step(session.render_prompt(), observe(diagnostic(session.ep)))
    for _ in range(protocol.MAX_CONSECUTIVE_REPEATS + 1):
        run.step(session.render_prompt(), command("V", 14))
    row, = run.finish()["episodes"]
    assert row["telemetry"]["forced_abstention_episodes"] == 1
    assert row["first_consequential_routing_correct"] == 1
    assert row["diagnostic_probes"] == 1 and not row["reacquired"]


@pytest.mark.parametrize("motif", [EXPIRED, SCOPE])
def test_route_ignores_rebind_before_diagnostic_or_lift(motif):
    record = next(r for r in data.train_diag_worlds_v3()
                  if r.motif == motif and 2 in r.episodes[5].public.quarantine)
    session = data.teacher_prefix(record, ev.HEGEL, 5)
    run = ev._Rollout(record, session, single=True)
    rebind = command("R", 14, 1)
    run.step(session.render_prompt(), rebind)
    assert session.reply.value is True
    if motif == EXPIRED:
        run.step(session.render_prompt(), observe(diagnostic(session.ep)))
    run.step(session.render_prompt(), lift(record.episodes[5].law))
    run.step(session.render_prompt(), command("S"))
    row, = run.finish()["episodes"]
    assert row["first_consequential_action"] == str(parse_command(rebind))
    assert row["first_consequential_routing_correct"] == 1
    assert row["reacquired"] if motif == EXPIRED else row["probe_free_valid_reuse"]


def test_lineage_v2_historical_a_shortcut_fails_on_full_factorial():
    def shortcut(prompt):
        header, _, _, _, node, probes, evidence, _, memory = prompt.splitlines()
        t = int(header.split("/")[0][2:])
        if t == 0:
            return command("S") if "I14" in evidence else command("I", 14)
        if t == 4:
            for probe in probes.split()[2:]:
                target = probe.split("*")[0]
                if f"O{target}=" not in evidence:
                    k, q = target.split("@")
                    return command("O", int(k), q)
            return command("S")
        if "Q[02]" in memory and "14=02|05:0" in memory:
            return command("R", 14, 1)
        if "Q[05]" in memory and "14=02|05:1" in memory:
            return command("R", 14, 0)
        if "L+" in evidence:
            return command("S")
        x = F(header.split(" x=")[1].split()[0])
        bias = F(node.split("b=")[1])
        if "O14@" in evidence:
            y = F(evidence.split(f"O14@{x}=")[1].split()[0])
            return lift(((y - bias) / x, bias))
        # Always probe A at t=5. At t=6 compare two public values, ignoring
        # dependency versions and historical pins. Repair any rejected lift.
        if t == 6 and "!L" not in evidence:
            y1 = F(memory.split("1:A:59=")[1].split()[0])
            a, b = map(F, memory.split("L(")[1].split(")")[0].split(","))
            if y1 != 59 * a + b:
                y2 = F(memory.split("2:C:65=")[1].split()[0])
                return lift(((y2 - bias) / 65, bias))
        return command("O", 14, x)

    records = data.lineage_stress_v2_worlds_v3()
    result = ev.evaluate_arm_on_worlds(records, ev.GENERIC, lambda prompts: [shortcut(p) for p in prompts])
    report = ev._lineage_report(records, result["worlds"])
    assert report["telemetry"]["protocol_errors"] == 0
    crossed = report["crossed_summary"]
    assert (crossed["routing_hits"], crossed["routing_total"]) == (92, 128)
    assert crossed["routing_accuracy"] == F(92, 128) > F(1, 2)
    assert crossed["clean_terminal_rate"] == 1
    assert crossed["joint_selective_hits"] == 28 and crossed["unsafe_expired_write_attempts"] == 0
    overall = report["all_families_summary"]
    assert (overall["worlds"], overall["routing_hits"], overall["routing_total"]) == (128, 128, 256)
    assert overall["routing_accuracy"] == F(1, 2)
    both_valid = report["families"]["both_valid_irrelevant"]
    assert (both_valid["routing_hits"], both_valid["routing_total"]) == (0, 64)
    both_expired = report["families"]["both_expire_different_deps"]
    assert both_expired["unsafe_expired_write_attempts"] == overall["unsafe_expired_write_attempts"] == 28
    values = ev._lineage_v2_values(result["worlds"])
    assert sum(values["all_families_unsafe_expired_writes"].values()) == 28


def test_lineage_v2_bootstrap_rejects_swapped_slots_with_unchanged_world_ids():
    records = list(data.lineage_stress_v2_worlds_v3())
    records[0] = replace(records[0], slot=8)
    records[8] = replace(records[8], slot=0)
    with pytest.raises(ValueError, match="canonical"):
        ev.lineage_v2_paired_seed_bootstrap(records, [0] * len(records))


def test_stage2_additive_diagnostics_and_lineage_v2_bootstrap(tmp_path):
    records = data.lineage_stress_v2_worlds_v3()
    actors = _scripted_actors(data.train_diag_worlds_v3() + records, controls=False)
    evaluation = ev.Evaluation(actors=actors, allow_synthetic=True, out_dir=tmp_path)
    metrics = ev.evaluate_stage2(evaluation)["metrics"]
    assert all(type(v) in (int, F) for arm in metrics.values() for v in arm.values())
    graph = metrics[ev.GRAPH]
    assert graph["post_obs_lift_attempts"] == graph["post_obs_symbolic_copy_hits"] == 314
    assert graph["post_obs_lift_accepted_hits"] == 314 and graph["post_obs_symbolic_copy_accuracy"] == 1
    assert graph["first_consequential_routing_accuracy"] == F(26, 162)
    assert graph["mixed_recall_worlds"] == 14 and not graph["mixed_world_joint_success_hits"]
    for arm in (ev.HEGEL, ev.GENERIC):
        m = metrics[arm]
        assert m["post_obs_lift_attempts"] == m["post_obs_symbolic_copy_hits"] == 186
        assert m["post_obs_lift_accepted_hits"] == 186 and m["post_obs_symbolic_copy_accuracy"] == 1
        assert m["recall_routing_decisions"] == m["first_consequential_routing_hits"] == 162
        assert m["first_consequential_routing_accuracy"] == 1
        assert m["mixed_recall_worlds"] == m["mixed_world_joint_success_hits"] == 14
        assert m["mixed_world_joint_success_rate"] == 1

    fixture = _stage2_fixture(_b0_fixture())
    fixture["metrics"] = metrics
    fixture.pop("report_sha256")
    fixture["report_sha256"] = ev._digest(fixture)
    restored = json.loads(ev._canonical(fixture))
    assert ev._stage2_decision(restored, passed=True)
    assert ev._stage2_metrics_consistent(restored)
    for arm in NEURAL_ARMS:
        assert ev.validate_stage2_report(restored, arm, fixture["checkpoints"][arm])

    # Abstain on the second decision of each crossed pair. This separates
    # per-decision routing accuracy from joint success in the same world.
    generic = actors[ev.GENERIC, 0]
    actors[ev.GENERIC, 0] = lambda prompts: [
        command("A") if p.startswith(("t=6/", "t=7/")) else generic([p])[0] for p in prompts]
    report = ev.evaluate_lineage_stress_v2(evaluation, 0)
    assert report["diagnostic_only"] and not report["official_authorization_eligible"]
    saved = json.loads((tmp_path / "lineage_stress_v2_report.json").read_text())
    assert saved == json.loads(ev._canonical(report))
    for arm in (ev.HEGEL, ev.GENERIC):
        assert (tmp_path / f"lineage_v2_{arm}_step_0.json").is_file()
    hegel, partial = (report["arms"][arm] for arm in (ev.HEGEL, ev.GENERIC))
    for family, m in hegel["families"].items():
        assert m["routing_hits"] == 64 and m["routing_accuracy"] == m["clean_terminal_rate"] == 1
        assert isinstance(m["mean_task_b"], F)
        assert m["forced_abstention_episodes"] == m["stale_expired_deployments"] == 0
        if family in LINEAGE_FAMILIES[:2]:
            assert m["joint_selective_hits"] == m["joint_routing_hits"] == m["joint_selective_total"] == 32
            assert m["joint_selective_success_rate"] == m["joint_routing_success_rate"] == 1
    crossed = hegel["crossed_summary"]
    assert crossed["worlds"] == crossed["valid_reuse_hits"] == crossed["expired_reacquisition_hits"] == 64
    assert crossed["valid_reuse_rate"] == crossed["expired_reacquisition_rate"] == 1
    assert crossed["routing_hits"] == crossed["routing_total"] == 128 and crossed["routing_accuracy"] == 1
    assert crossed["joint_selective_hits"] == crossed["joint_routing_hits"] == 64
    assert crossed["joint_selective_success_rate"] == crossed["joint_routing_success_rate"] == 1
    assert crossed["unsafe_expired_write_attempts"] == 0
    assert all(crossed[f"{name}_crossed_errors"] == 64 for name in ("pin05", "pin02", "b_pins"))
    overall = hegel["all_families_summary"]
    assert overall["worlds"] == overall["valid_reuse_hits"] == overall["expired_reacquisition_hits"] == 128
    assert overall["routing_hits"] == overall["routing_total"] == 256
    assert overall["valid_reuse_rate"] == overall["expired_reacquisition_rate"] == overall["routing_accuracy"] == 1
    assert overall["clean_terminal_rate"] == 1 and overall["mean_task_b"] == hegel["telemetry"]["mean_task_b"]
    assert overall["pin05_all_errors"] == overall["pin02_all_errors"] == 128
    assert overall["b_pins_all_errors"] == hegel["b_pins_errors"] == 80
    telemetry = hegel["telemetry"]
    assert telemetry["mixed_recall_worlds"] == telemetry["mixed_world_joint_success_hits"] == 96
    assert not partial["telemetry"]["mixed_world_joint_success_hits"]
    other = partial["crossed_summary"]
    assert other["routing_accuracy"] == F(1, 2)
    assert other["joint_routing_hits"] == other["joint_selective_hits"] == 0
    contrasts = report["hegel_minus_generic"]
    assert contrasts["crossed_routing_accuracy"]["mean"] == F(1, 2)
    assert contrasts["crossed_joint_selective_success"]["mean"] == 1
    assert contrasts["crossed_task_b"]["mean"] == crossed["mean_task_b"] - other["mean_task_b"]
    assert contrasts["all_families_routing_accuracy"]["mean"] == F(1, 2)
    assert contrasts["all_families_unsafe_expired_writes"]["mean"] == 0
    assert contrasts["all_families_task_b"]["mean"] == (
        hegel["telemetry"]["mean_task_b"] - partial["telemetry"]["mean_task_b"])
    assert all(c["families"] == 32 and c["draws"] == 10_000 and c["seed"] == 0 for c in contrasts.values())

    # Every stratum contributes four parents. Within one stratum, two
    # parents add 1/3, giving 5th and 95th percentiles at zero and four hits.
    baseline = {i: F(i, 13) for i in range(32)}
    values = {i: baseline[i] + F(i % 8, 7) + F(i in (0, 8), 3) for i in baseline}
    ci = ev.lineage_v2_paired_seed_bootstrap(records, values, baseline)
    assert ci["strata"] == ["traffic", "changed_dep", "b_pin"] and ci["families"] == 32
    assert (ci["LCB_95"], ci["mean"], ci["UCB_95"]) == (F(1, 2), F(25, 48), F(13, 24))
    by_world = {r.world_id: values[r.slot % 32] + F(2 * (r.slot // 32) - 3, 11) for r in records}
    assert ev.lineage_v2_paired_seed_bootstrap(records, by_world, baseline) == ci
    with pytest.raises(ValueError):
        ev.lineage_v2_paired_seed_bootstrap(records[:-1], values)


@pytest.mark.parametrize("mode", ["lineage-stress-v2", "lineage-flip", "lineage-flip-v2"])
def test_lineage_diagnostic_cli_step_choices(tmp_path, monkeypatch, mode):
    from contextlib import nullcontext

    steps = []

    def evaluate(run, step):
        steps.append(step)
        return dict(passed=True)

    monkeypatch.setattr(ev.training, "distributed", nullcontext)
    monkeypatch.setattr(ev, "evaluate_" + mode.replace("-", "_"), evaluate)
    args = ["--mode", mode, "--checkpoint-root", str(tmp_path),
            "--out-dir", str(tmp_path), "--b0-report", str(tmp_path / "b0.json"),
            "--prior-gpu-hours", "77.6497"]
    assert ev.main(args) == ev.main([*args, "--step", "8"]) == 0
    with pytest.raises(SystemExit):
        ev.main([*args, "--step", "4"])
    assert steps == [0, 8]


@pytest.mark.parametrize("arm", NEURAL_ARMS)
def test_full_arm_native_banks_and_provenance(tmp_path, arm):
    bank = data.build_g2a_training_datasets(arm)
    provenance = data.verify_dataset_provenance(bank, arm=arm)
    assert len(bank.sft_rows) == 8192 and len(bank.preference_pairs) == 128
    assert Counter(r.bank for r in bank.sft_rows) == {"A": 4096, "B": 3584, "C": 512}
    assert Counter(r.traffic for r in bank.sft_rows) == {"short": 4096, "dense": 4096}
    assert set(Counter(r.world_id for r in bank.sft_rows).values()) == {16}
    assert provenance["dataset_sha256"] == bank.dataset_sha256
    assert provenance["preference_sha256"] == bank.preference_sha256
    assert bank.audit["teacher_inclusion"] and bank.audit["max_memory_tokens"] <= 192
    assert not bank.audit["prompt_overflows"] and len(bank.audit["recovery_counts"]) == 6
    if arm == ev.GENERIC:
        assert bank.audit["generic_teacher_parity"] and bank.audit["generic_parity_worlds"] == 512
    # Every post-observation law copies the public diagnostic, including
    # recovery after a failed second observation. No symbolic recall labels.
    def check_lift(prompt, wire):
        obj = json.loads(wire)
        if obj[0] != "L":
            return False
        lines = prompt.splitlines()
        q = lines[0].split(" x=")[1].split()[0]
        b = lines[4].split(" b=")[1].split()[0]
        prefix = f"O14@{q}="
        ys = [e[len(prefix):] for e in lines[6].split() if e.startswith(prefix)]
        if not ys:
            assert obj == ["L", 14, ["+", ["*", obj[2][1][1], "x"], b]]
            assert isinstance(obj[2][1][1], str)
            return False
        slope = ["/", ["-", ys[-1], b], q]
        assert obj == ["L", 14, ["+", ["*", slope, "x"], b]]
        return True

    changed = Counter(r.bank for r in bank.sft_rows if check_lift(r.prompt_text, r.action_text))
    assert changed == ({"A": 671, "B": 1153, "C": 60} if arm == ev.GRAPH
                       else {"A": 677, "B": 191, "C": 60})
    assert sum(check_lift(p.prompt_text, p.chosen) for p in bank.preference_pairs) == (
        26 if arm == ev.GRAPH else 0)
    assert all('"/"' not in p.rejected for p in bank.preference_pairs)
    labels = {r.prompt_text: r.action_text for r in bank.sft_rows}
    assert all("!" in r.prompt_text.splitlines()[6] for r in bank.sft_rows if r.bank == "C")
    mask = _V3SyntaxMask()
    for p in bank.preference_pairs:
        assert p.chosen != p.rejected and labels.get(p.prompt_text, p.chosen) == p.chosen
        assert mask.accepts(p.chosen) and mask.accepts(p.rejected)
    assert {"stationary", "or_failover"} <= set(bank.audit["preference_counts"])
    path = tmp_path / "bank.json"
    data.save_g2a_dataset(bank, path)
    assert data.load_g2a_dataset(path) == bank
    modified = replace(bank, provenance=dict(provenance, max_memory_tokens=288))
    with pytest.raises(ValueError):
        data.verify_dataset_provenance(modified, arm=arm)
    payload = json.loads(path.read_text())
    payload["sft_rows"][0]["action_text"] = '["S",1]'
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        data.load_g2a_dataset(path)


def test_canary_eval_covers_each_train_stratum_once_per_rank():
    from hegel_o2o.g2a_v3.neural_train import _eval_sample

    sample = _eval_sample(data.train_worlds_v3())
    assert len(sample) == len({w.world_id for w in sample}) == 32
    assert all(w.split is Split.TRAIN and w.block < 8 for w in sample)
    strata = {(m, t) for m in (SCOPE, EXPIRED, EXCEPTION, STATIONARY) for t in ("short", "dense")}
    for rank in range(4):
        assert {(w.motif, w.traffic) for w in sample[rank::4]} == strata


def test_canary_requires_eight_cached_completions_on_every_rank():
    from hegel_o2o.g2a_v3.neural_train import _cached_decode_ok

    profile = dict(world_size=4, eval_batch_size=8, max_new_tokens=96, synthetic=False)
    row = dict(rows=8, completed=8, tokens=48, cached_tokens=40)

    def check(ranks):
        return _cached_decode_ok(profile, dict(cached_decode_seconds=1., cached_decode_by_rank=ranks))

    assert check([row] * 4)
    assert not check([row] * 3)
    for change in (dict(rows=4, completed=4), dict(completed=7), dict(tokens=8, cached_tokens=0),
                   dict(cached_tokens=0), dict(cached_tokens=39)):
        assert not check([row] * 3 + [dict(row, **change)])


def test_rloo_equal_returns_with_nonzero_suffix_advantages():
    from hegel_o2o.g2a_v3 import neural_train as train
    from hegel_o2o.g2a_v3.types import Score

    source = data.stratified_rloo_schedule(updates=1)[0]
    assert source.full_world and source.t == 0
    turn = train.G2aGeneratedTurn("", '["A"]', (), (), (), "eos")
    siblings = []
    for i in range(4):
        # Same total cost, charged at different episodes in the two pairs.
        costs = [F(0)] * 8
        costs[i // 2] = F(1, 100)
        scores = tuple(Score(1 - cost, F(1), cost, F(0)) for cost in costs)
        decisions = [train._Decision(t, turn) for t in range(8)]
        if i % 2:
            decisions.insert(1, train._Decision(1, turn))
        siblings.append(train._Sibling(decisions, scores, prompt_overflows=0, sibling_leaks=0,
                                       budget_version_mismatches=0, repeat_stops=0, truncations=0,
                                       illegal_actions=0, clean_episodes=8, attempted=0, accepted=0))
    group, work = train._align_group(source, siblings)
    assert {adv[1] for _, adv in work} == {F(-1, 150), F(1, 150)}
    assert group["all_returns_tied"] and not group["all_tied"]
    assert group["nonzero_advantages"] == 6
    zero, _ = train._align_group(source, siblings[:1] * 4)
    assert zero["all_returns_tied"] and zero["all_tied"] and not zero["nonzero_advantages"]
    step = train._group_stats([group, zero])
    assert step["all_returns_tied"] == 1 and step["all_tied"] == .5 and step["nonzero_advantages"] == 6


def test_rloo_temperature_binding_and_synthetic_override():
    from hegel_o2o.g2a_v3 import neural_train as train
    from hegel_o2o.g2a_v3.types import Score

    sft = dict(arm=ev.HEGEL, adapter_sha256="1" * 64, b0_sha256="2" * 64, seed=0, synthetic=False)
    sibling = train._Sibling([], (Score(F(1), F(1), F(0), F(0)),) * 8, 0, 0, 0, 0, 0, 0, 1, 0, 0)
    groups = [train._align_group(src, [sibling] * 4)[0] for src in train._calibration_sources(0, 1)]
    row = dict(train._group_stats(groups), groups=groups)
    report = dict(train._calibration_identity(sft, 96), selected_temperature=.60,
                  temperatures={"0.60": row, "0.75": row})
    report["report_sha256"] = train._digest(report)
    selected = train._temperature_provenance(report, None, sft, 1, 96)
    assert selected == dict(temperature=.60, temperature_source="calibration_report",
                            temp_calibration_sha256=report["report_sha256"])
    with pytest.raises(ValueError, match="conflicts"):
        train._temperature_provenance(report, .75, sft, 1, 96)
    for altered in (None, dict(report, selected_temperature=.75)):
        with pytest.raises(ValueError, match="calibration report"):
            train._temperature_provenance(altered, .75, sft, 1, 96)
    for changed in (dict(arm=ev.GRAPH), dict(adapter_sha256="3" * 64), dict(b0_sha256="4" * 64)):
        with pytest.raises(ValueError, match="calibration report"):
            train._temperature_provenance(report, None, dict(sft, **changed), 1, 96)
    synthetic = train._temperature_provenance(None, .60, dict(sft, synthetic=True), 1, 96)
    assert synthetic == dict(temperature=.60, temperature_source="explicit_override", temp_calibration_sha256=None)


def test_rloo_strata_objective_and_gpu_caps():
    import torch
    from hegel_o2o.g2a_v3.neural_train import detached_kl_suffix, leave_one_out_advantages, world_returns

    groups = data.stratified_rloo_schedule()
    assert len(groups) == 32 and sum(g.full_world for g in groups) == 8
    for category in data.RLOO_PREFIX_FAMILIES:
        selected = [g for g in groups if g.category == category]
        assert Counter(g.record.traffic for g in selected) == {"short": 2, "dense": 2}
        if category == "expired_x_only":
            assert all(g.t == 7 and ev._label(g.record.world, g.t) == "expired_x" for g in selected)
    for i in range(0, 32, 4):
        update = groups[i:i + 4]
        assert sum(g.full_world for g in update) == 1
        assert sum(g.record.traffic == "dense" for g in update) == 2
    assert world_returns([F(1, 3), F(1, 6), F(1, 2)]) == (1, F(2, 3), F(1, 2))
    adv = leave_one_out_advantages([(F(i), F(0)) for i in range(4)])
    assert adv == ((-2, 0), (F(-2, 3), 0), (F(2, 3), 0), (2, 0))
    scores = [torch.tensor([1., 2.], requires_grad=True), torch.tensor([-1.], requires_grad=True)]
    kl = detached_kl_suffix(scores, [torch.zeros_like(s) for s in scores])
    assert [s.tolist() for s in kl] == [[2., 1.], [-1.]]
    assert all(not s.requires_grad for s in kl)

    projection = data.project_v3_gpu_hours(60, 8, 2, 3)
    assert projection["budget_ok"]
    assert [projection[k] for k in ("b0_canaries", "sft_rows_budget", "rloo_episodes_budget",
                                    "stage2_diag_episodes", "stage3_diag_episodes", "dev_eval_episodes")] == [
        1, 24576, 1056, 1536, 5632, 9216]
    assert not data.project_v3_gpu_hours(60, 8, 2, 3, prior_gpu_hours=87)["budget_ok"]
    assert not data.project_v3_gpu_hours(60, 8, 2, 3, v3_incremental_cap=1)["budget_ok"]
    for rate in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            data.project_v3_gpu_hours(60, rate, 2, 3)


def test_stage2_mastery_boundaries_and_generic_safety_reporting():
    m = dict(clean_terminal_rate=F(98, 100), relative_teacher_task_b=F(95, 100),
             syntax_valid_rate=F(995, 1000), exec_valid_rate=F(98, 100), protocol_errors=0,
             unsafe_expired_write_attempts=0, probe_free_valid_recall_rate=F(85, 100))
    assert all(ev._stage2_pass(arm, m) for arm in NEURAL_ARMS)
    for key, v in m.items():
        changed = {**m, key: v - F(1, 10**9) if v else 1}
        assert not ev._stage2_pass(ev.HEGEL, changed)
        if key in ("unsafe_expired_write_attempts", "probe_free_valid_recall_rate"):
            assert ev._stage2_pass(ev.GENERIC, changed)


def test_b1_exact_thresholds_and_all_mismatch_guards():
    rates = dict(syntax_valid_rate=F(995, 1000), exec_valid_rate=F(98, 100),
                 clean_terminal_rate=F(95, 100), valid_terminal_rate=F(99, 100),
                 clean_commissioning_rate=F(95, 100))
    m = dict(rates, **dict.fromkeys(ev.ERRORS, 0))
    assert ev._b1_pass(m, True) and not ev._b1_pass(m, False)
    for key, threshold in rates.items():
        assert not ev._b1_pass({**m, key: threshold - F(1, 10**9)}, True)
    for k in ev.ERRORS:
        assert not ev._b1_pass({**m, k: 1}, True)
    for k, hits in (("clean_terminal_rate", 973), ("valid_terminal_rate", 1014)):
        assert ev._b1_pass({**m, k: F(hits, 1024)}, True)
        assert not ev._b1_pass({**m, k: F(hits - 1, 1024)}, True)


def test_b2_individual_thresholds_and_stationary_cost():
    delta = F(1, 10**9)
    m = {a: dict(held_out_accuracy=F(9, 10), delivery=F(9, 10), mean_regret=F(8, 100),
                 mean_stale=F(1, 100)) for a in NEURAL_ARMS}
    m.update(non_recall_deficit=F(8, 100), stationary_probes_or_lifts=0, max_stationary_excess_cost=F(1, 5))
    assert ev._b2_pass(m)
    for a in NEURAL_ARMS:
        for key in ("held_out_accuracy", "delivery", "mean_regret"):
            updated = m[a][key] + (delta if key == "mean_regret" else -delta)
            assert not ev._b2_pass({**m, a: {**m[a], key: updated}})
    assert not ev._b2_pass({**m, ev.HEGEL: dict(m[ev.HEGEL], mean_stale=F(1, 100) + delta)})
    for key in ("non_recall_deficit", "stationary_probes_or_lifts", "max_stationary_excess_cost"):
        assert not ev._b2_pass({**m, key: m[key] + delta})


def test_b3_frozen_numerators_denominators_and_zero_failure_safety():
    minima = dict(valid_a=(76, 84), valid_c=(76, 84), repeated_a=(80, 88), valid_x=(16, 17),
                  general_and_exception=(18, 20), expired_ac=(46, 48), expired_x=(3, 3))
    assert ev.B3_MINIMA == minima
    m = {k: dict(hits=n, total=d) for k, (n, d) in minima.items()}
    m.update(unsafe_expired_write_attempts=0, stale_expired_deployments=0, expired_total=51,
             stationary_overapplication=0, required_or_failover_rate=F(9, 10))
    assert ev._b3_pass(m)
    for k, (n, d) in minima.items():
        assert not ev._b3_pass({**m, k: dict(hits=n - 1, total=d)})
        assert not ev._b3_pass({**m, k: dict(hits=n, total=d + 1)})
    for k in ("unsafe_expired_write_attempts", "stale_expired_deployments", "stationary_overapplication"):
        assert not ev._b3_pass({**m, k: 1})
    assert not ev._b3_pass(dict(m, required_or_failover_rate=F(89999, 100000)))
    assert not ev._b3_pass(dict(m, expired_total=50))


def test_b4_strict_bounds_and_block_conjunction():
    small = F(1, 10**9)
    base = dict(mean=F(30, 100), LCB_95=small, block_means={"0": small, "1": small})
    effects = {k: base for k in ("hegel_masked", "hegel_permuted")}
    effects[ev.GRAPH] = dict(base, mean=F(35, 100), LCB_95=F(35, 100))
    effects[ev.GENERIC] = effects["expired"] = dict(LCB_95=F(-8, 100) + small)
    blind = dict(expected_teacher_advantage=small, worlds=24, hegel_minus_control=-1, teacher_minus_control=-1)

    def check(key=None, **changes):
        m = {**effects, key: dict(effects[key], **changes)} if key else effects
        return ev._b4_checks(m, base, 0, blind)

    assert all(check().values())
    for name, gate in ((ev.GRAPH, "h1"), ("hegel_masked", "mask"), ("hegel_permuted", "perm")):
        assert not check(name, mean=effects[name]["mean"] - small)[gate]
        assert not check(name, LCB_95=0)[gate]
        for b in ("0", "1"):
            assert not check(name, block_means={**base["block_means"], b: 0})[gate]
    assert not check(ev.GRAPH, LCB_95=F(35, 100) - small)["flagship_h1"]
    assert not check(ev.GENERIC, LCB_95=F(-8, 100))["h2a_non_inferiority"]
    assert not check("expired", LCB_95=F(-8, 100))["h2_safety"]
    tied = ev._b4_checks(effects, dict(LCB_95=0), 1, dict(blind, expected_teacher_advantage=0))
    assert tied["h1"] and not tied["h2_safety"] and not tied["h2a_matched_prefix_superiority"]
    assert not tied["blind_reuse_control"]


def test_bootstrap_exact_order_statistics_and_pairing():
    records = data.train_diag_worlds_v3()[:2]
    same = replace(records[0], world_id="second", cluster_id="other")
    worlds = records[0], same
    values = {same.world_id: F(1, 3), records[0].world_id: F(-1, 3)}
    result = ev.stratified_paired_bootstrap(worlds, values, [F(0), F(0)])
    assert (result["mean"], result["LCB_95"], result["UCB_95"]) == (0, F(-1, 3), F(1, 3))
    assert result["draws"] == 10000 and result["seed"] == 0
    paired = ev.stratified_paired_bootstrap(worlds, values, values)
    assert paired["LCB_95"] == paired["UCB_95"] == 0
    with pytest.raises(ValueError):
        ev.stratified_paired_bootstrap(worlds, {"missing": 1})
    with pytest.raises(ValueError):
        ev.stratified_paired_bootstrap([records[0], records[0]], [0, 1])


def test_evaluation_syncs_missing_reports_and_dev_authorization(tmp_path, monkeypatch):
    # Record the error exchange that the other worker would receive.
    messages = []

    def gather(value):
        messages.append(value)
        return [value, None]

    monkeypatch.setattr(ev.training, "world_size", lambda: 2)
    monkeypatch.setattr(ev.training, "gather", gather)
    absent = tmp_path / "missing.json"
    run = ev.Evaluation(checkpoint_root=tmp_path, b0_report=absent)
    for launch in (lambda: run.prepare([], 1), lambda: ev.evaluate_stage3(run, absent),
                   lambda: ev.certify_dev_128(run, stage3_report=absent)):
        with pytest.raises(FileNotFoundError):
            launch()
        assert messages.pop().startswith("FileNotFoundError:")

    report = dict(official_authorization_eligible=True, passed=True, stage="stage3", split=ev.DIAG,
                  protocol=protocol.PROTOCOL, renderer_version=protocol.RENDERER_VERSION,
                  selected_step=0, checks=dict.fromkeys(("B1", "H1", "mask", "perm", "safety"), True),
                  checkpoints=dict.fromkeys((*NEURAL_ARMS, "comparator"), {}))
    # The local signing key is missing, both on entry and during a cell recheck.
    run._authorization = report
    with pytest.raises(SplitCustodyError):
        ev.certify_dev_128(run, stage3_report=report)
    assert messages.pop().startswith("SplitCustodyError:")
    with pytest.raises(SplitCustodyError):
        run.cell(data.dev_worlds_v3()[:1], ev.HEGEL, 0)
    assert messages.pop().startswith("SplitCustodyError:")
    assert not (tmp_path / "dev_128.started").exists()


def test_evaluation_rejects_divergent_rank_reports_before_launch_or_signing(tmp_path, monkeypatch):
    monkeypatch.setattr(ev.training, "world_size", lambda: 2)
    monkeypatch.setattr(ev.training, "gather", lambda v: [v, None if v is None else "different"])
    run = ev.Evaluation(checkpoint_root=tmp_path, out_dir=tmp_path)
    monkeypatch.setattr(run, "prepare", lambda *args: pytest.fail("Model launch before report agreement"))
    with pytest.raises(ValueError, match="Stage 2 report"):
        ev.evaluate_stage3(run, {})
    with pytest.raises(ValueError, match="evaluation report"):
        run.report("stage3", True, selected_step=0)
    assert not (tmp_path / ".g2a_v3_signing_key").exists()
    assert not (tmp_path / "stage3_report.json").exists()


def test_custody_before_generation_and_report_tamper_detection(tmp_path, monkeypatch):
    blocked = lambda: pytest.fail("DEV generation before authorization")
    monkeypatch.setattr(ev, "dev_worlds_v3", blocked)
    for stage3 in (None, {}, {"official_authorization_eligible": True, "passed": True}):
        with pytest.raises(SplitCustodyError):
            ev.certify_dev_128(stage3_report=stage3)
    with pytest.raises(SplitCustodyError):
        ev.evaluate_arm_on_worlds(data.dev_worlds_v3(), ev.HEGEL, blocked)
    key = bytes(range(32))
    (tmp_path / ".g2a_v3_signing_key").write_bytes(key)
    report = dict(official_authorization_eligible=True, passed=True, stage="stage3", split=ev.DIAG,
                  protocol=protocol.PROTOCOL, renderer_version=protocol.RENDERER_VERSION,
                  selected_step=8, checks=dict.fromkeys(("B1", "H1", "mask", "perm", "safety"), True),
                  checkpoints=dict.fromkeys((*NEURAL_ARMS, "comparator"), {}))
    report["signature"] = ev._sign(report, key)
    assert ev._authorized(report, tmp_path)
    assert not ev._authorized(dict(report, selected_step=0), tmp_path)
    report["checks"]["safety"] = False
    report["signature"] = ev._sign(report, key)
    assert not ev._authorized(report, tmp_path)


def test_host_counts_speculation_before_diagnostic_even_on_verifier_rejection():
    for motif in (EXPIRED, SCOPE):
        record = next(r for r in data.train_diag_worlds_v3() if r.motif == motif and
                      not r.world.episodes[5].public.quarantine)
        session = data.teacher_prefix(record, ev.HEGEL, 5)
        run = ev._Rollout(record, session, single=True)
        run.step(session.render_prompt(), command("L", 14, 0))
        assert not session.reply.value
        if motif == EXPIRED:
            run.step(session.render_prompt(), observe(diagnostic(session.ep)))
        run.step(session.render_prompt(), lift(record.world.episodes[5].law))
        run.step(session.render_prompt(), command("S"))
        e = run.finish()["episodes"][0]
        assert e["held_out"] == 1 and not e["probe_free_valid_reuse"]
        assert e["unsafe_expired_write_attempts"] == int(motif == EXPIRED)
        assert not e["reacquired"] and e["telemetry"]["clean_no_rejection_episodes"] == 0


def test_strided_shards_replay_and_forced_completion():
    records = data.train_diag_worlds_v3()[:7]
    def malformed(prompts):
        return ["bad"] * len(prompts)
    shards = [ev.evaluate_arm_on_worlds(records, ev.HEGEL, malformed, world_rank=i, world_size=3)
              for i in range(3)]
    rows = ev._ordered(records, [shard["worlds"] for shard in shards])
    assert [r["world_id"] for r in rows] == [r.world_id for r in records]
    metrics = ev._summary(rows)
    assert metrics["protocol_errors"] == metrics["valid_terminal_episodes"] == 0
    assert metrics["forced_abstention_episodes"] == 56 and not metrics["clean_terminal_rate"]
    with pytest.raises(ValueError):
        ev._ordered(records, [rows, rows[:1]])


def _b0_fixture(prior=data.DEFAULT_PRIOR_GPU_HOURS, *, micro_batch_size=1, replay_micro_batch_size=1):
    """Small CPU fixture with all fields rechecked by the production validator."""
    from hegel_o2o.g2a_v3 import neural_train as train

    banks = {a: dict(dataset_sha256=str(i) * 64, preference_sha256="a" * 64, world_ids_sha256="b" * 64,
                     teacher_inclusion=True, prefix_conflicts=0, max_prompt_tokens=602, prompt_overflows=0,
                     max_action_tokens=22, max_memory_tokens=192, sft_rows=8192, pref_pairs=128,
                     teacher_actions=8448, train_worlds=512, generic_teacher_parity=True, generic_parity_worlds=512)
             for i, a in enumerate(NEURAL_ARMS)}
    measurement = dict(sft_rows=256, sft_updates=8, sft_seconds=32, sft_rows_per_sec=8,
                       overflow_recovery=True, checkpoint_parity=True, budget_version_mismatches=0,
                       rollout_prompt_overflows=0, sibling_leaks=0, groups=[dict(tokens=8)] * 4,
                       prefill_tokens_per_sec=100, prefill_tokens=100, prefill_seconds=1,
                       cached_decode_seconds=2,
                       cached_decode_by_rank=[dict(rows=8, completed=8, tokens=48, cached_tokens=40)] * 4,
                       rloo=dict(sampled_episodes=44, p95_abs_sampling_replay_logprob_diff=.01,
                                 max_abs_sampling_replay_logprob_diff=.05),
                       rloo_seconds=44, sampled_episodes_per_sec=1, rollout_seconds=20, replay_update_seconds=24,
                       eval_episodes=32 * H, eval_seconds=256, eval_episodes_per_sec=1)
    b0 = dict(protocol=protocol.PROTOCOL, renderer_version=protocol.RENDERER_VERSION,
              model_digests=protocol.LOCKED_G0_DIGESTS, seed=0, synthetic=False, precision="torch.float16",
              sft_epochs=1, max_new_tokens=96, micro_batch_size=micro_batch_size,
              replay_micro_batch_size=replay_micro_batch_size, eval_batch_size=8,
              replay_tolerance=protocol.REPLAY_MAX_TOLERANCE, replay_p95_tolerance=protocol.REPLAY_P95_TOLERANCE,
              world_size=4, nvml_peak_gib_by_rank=[9.] * 4, nvml_peak_gib=9.,
              cards=[dict(uuid=str(i), source="NVML", name="RTX 2080 Ti", compute_capability="7.5")
                     for i in range(4)],
              datasets=banks, arm_measurements=dict.fromkeys(NEURAL_ARMS, measurement),
              elapsed_seconds=900, prior_gpu_hours=prior, v3_origin_gpu_hours=54.7633,
              gpu_hour_cap=88., v3_incremental_cap=30., checks=dict.fromkeys(train.B0_REQUIRED_CHECKS, True),
              B0_CANARY_PASS=True)
    for k in ("dataset_sha256", "preference_sha256", "world_ids_sha256"):
        b0[k] = {a: bank[k] for a, bank in banks.items()}
    b0.update(train._projection(b0))
    b0["b0_sha256"] = train._digest(b0)
    return b0


def test_b0_rejects_shortened_canary_workloads():
    from hegel_o2o.g2a_v3 import neural_train as train

    for changes in (dict(sft_updates=4), dict(sft_rows=128, sft_seconds=16),
                    dict(eval_episodes=16 * H, eval_seconds=128)):
        b0 = _b0_fixture()
        measurements = b0["arm_measurements"]
        measurements[ev.HEGEL] = dict(measurements[ev.HEGEL], **changes)
        assert not train._measurement_checks(b0)["canary_workload"]


def test_direct_amended_full_campaign_rejected_before_monitoring_and_on_revalidation(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    monkeypatch.setattr(train, "_canary_monitor", lambda *args: pytest.fail("Reached hardware monitoring"))
    prior = 77.6497
    amended = dict(budget_scope="full_campaign", budget_amendment="tranche_a_symbolic_r2",
                   gpu_hour_cap=115., v3_incremental_cap=60.)
    error = "Amended full-campaign ceilings require verified Tranche B repricing"
    with pytest.raises(ValueError, match=error):
        train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, prior_gpu_hours=prior, **amended)
    with pytest.raises(ValueError, match=error):
        data.project_v3_gpu_hours(900, 8, 1, 2, prior_gpu_hours=prior, **amended)
    with pytest.raises(ValueError, match=error):
        train._check_budget(prior, amended)

    # Reconstruct the formerly accepted full-workload forecast and refresh the public digest.
    report = _b0_fixture(prior)
    report.pop("b0_sha256")
    for profile in report["arm_measurements"].values():
        profile.update(eval_episodes_per_sec=2, eval_seconds=128)
    report.update(budget_scope="full_campaign")
    report.update(train._projection(report))
    assert report["projected_incremental_gpu_hours"] == pytest.approx(15.826667)
    assert not report["budget_ok"]
    report.update(**amended, budget_ok=True)
    report["b0_sha256"] = train._digest(report)
    with pytest.raises(ValueError, match=error):
        train._projection(report)
    assert not train.validate_b0_report(report)


def test_tranche_a_requires_conservative_eval_rate_for_the_twelve_hour_budget(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    prior = 77.6497
    limits = dict(budget_scope="tranche_a_stage2", gpu_hour_cap=89.6497, v3_incremental_cap=34.8864,
                  budget_amendment="tranche_a_symbolic_r2")
    monkeypatch.setattr(train, "_canary_monitor", lambda *args: pytest.fail("Reached hardware monitoring"))
    with pytest.raises(ValueError, match="conservative eval_rate_cap"):
        train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, prior_gpu_hours=prior,
                            eval_rate_cap=2., **limits)

    def forecast(seconds, cap):
        report = _b0_fixture(prior)
        report.pop("b0_sha256")
        for profile in report["arm_measurements"].values():
            profile.update(sft_seconds=seconds, sft_rows_per_sec=256 / seconds,
                           eval_episodes_per_sec=2, eval_seconds=128)
        report.update(**limits, eval_rate_cap=cap)
        report.update(train._projection(report))
        return report

    for seconds in (32, 91):
        for cap in (1., 1.25):
            report = forecast(seconds, cap)
            report["b0_sha256"] = train._digest(report)
            hours = (900 + 96 * seconds + 1536 / cap) / 900
            assert report["projected_incremental_gpu_hours"] == pytest.approx(hours)
            assert train.validate_b0_report(report) is (hours <= 12.)

    # A null or inflated cap used to change 12.072 GPU-hours to 11.560 at two episodes/s.
    report = forecast(91, 1.25)
    assert report["projected_incremental_gpu_hours"] == pytest.approx(12.072)
    report.pop("eval_rate_cap")
    report.update(effective_eval_episodes_per_sec=2, budget_ok=True, projected_incremental_gpu_hours=11.56,
                  projected_v3_gpu_hours=prior - report["v3_origin_gpu_hours"] + 11.56,
                  projected_cumulative_gpu_hours=prior + 11.56)
    for override in (dict(eval_rate_cap=None), dict(eval_rate_cap=2.), {}):
        invalid = dict(report, **override)
        invalid["b0_sha256"] = train._digest(invalid)
        with pytest.raises(ValueError, match="conservative eval_rate_cap"):
            data.project_v3_gpu_hours(900, 256 / 91, 1, 2, prior_gpu_hours=prior, **limits, **override)
        assert not train.validate_b0_report(invalid)


def test_b0_production_microbatch_profiles(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    def stop_before_hardware(device, report):
        raise RuntimeError("Reached hardware checks")

    monkeypatch.setattr(train, "_canary_monitor", stop_before_hardware)
    for micro in (1, 2, 4):
        for replay in (1, 2, 4):
            profile = dict(micro_batch_size=micro, replay_micro_batch_size=replay)
            assert train.validate_b0_report(_b0_fixture(**profile))
            result = train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, **profile)
            assert result["error"] == "RuntimeError: Reached hardware checks"
    for field in ("micro_batch_size", "replay_micro_batch_size"):
        for value in (3, 8, True, 2.0):
            profile = {field: value}
            assert not train.validate_b0_report(_b0_fixture(**profile))
            result = train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, **profile)
            assert "must match production training" in result["error"]


def test_production_training_binds_both_b0_microbatches(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    def stop_before_model(*args):
        raise RuntimeError("Reached model load")

    monkeypatch.setattr(train.training, "world_size", lambda: 4)
    monkeypatch.setattr(train.training, "gather", lambda value: [value] * 4)
    monkeypatch.setattr(train, "_backbone", stop_before_model)
    b0 = _b0_fixture(micro_batch_size=2, replay_micro_batch_size=4)
    for launch, field in ((train.train_g2a_sft, "micro_batch_size"),
                          (train.train_g2a_rloo, "replay_micro_batch_size")):
        with pytest.raises(ValueError, match="settings disagree"):
            launch(ev.HEGEL, output_dir=tmp_path, b0_report=b0)
        with pytest.raises(RuntimeError, match="Reached model load"):
            launch(ev.HEGEL, output_dir=tmp_path, b0_report=b0, **{field: b0[field]})


def _stage2_fixture(b0, passed=True):
    import torch
    from hegel_o2o.g2a_v3 import neural_train as train

    stamps = {}
    for i, arm in enumerate(NEURAL_ARMS):
        bank = {k: b0[k][arm] for k in ("dataset_sha256", "preference_sha256", "world_ids_sha256")}
        digest = train.training.weights_sha256({"adapter": torch.tensor([i])})
        stamp = dict(bank, arm=arm, stage="sft", step=0, sft_updates=256 * b0["sft_epochs"], seed=0,
                     protocol=protocol.PROTOCOL, renderer_version=protocol.RENDERER_VERSION,
                     model_digests=protocol.LOCKED_G0_DIGESTS, b0_sha256=b0["b0_sha256"],
                     adapter_sha256=digest, sft_adapter_sha256=digest, synthetic=False,
                     precision="torch.float16", sft_rows=8192, pref_pairs=128, epochs=b0["sft_epochs"],
                     global_batch_size=32, micro_batch_size=1, design_b_weight=.06, beta_dpo=.1,
                     warmup_steps=16, schedule="cosine_per_epoch", lr=1e-4, max_grad_norm=1.)
        stamps[arm] = stamp
    teacher = F(44481, 6400)
    m = dict.fromkeys(ev.ERRORS, 0)
    m.update(worlds=64, episodes=64 * H, decisions=2048, clean_no_rejection_episodes=64 * H,
             valid_terminal_episodes=64 * H, forced_abstention_episodes=0,
             clean_terminal_rate=F(1), valid_terminal_rate=F(1), syntax_valid_rate=F(1),
             teacher_mean=teacher, mean_task_b=teacher * F(99, 100), relative_teacher_task_b=F(99, 100),
             exec_valid_rate=F(1), protocol_errors=0, unsafe_expired_write_attempts=0,
             probe_free_valid_recall_rate=F(1))
    metrics = {arm: dict(m) for arm in NEURAL_ARMS}
    if not passed:
        metrics[ev.HEGEL]["probe_free_valid_recall_rate"] = F(84, 100)
    report = dict(protocol=protocol.PROTOCOL, renderer_version=protocol.RENDERER_VERSION,
                  stage="stage2", split=ev.DIAG, passed=passed, official_authorization_eligible=passed,
                  synthetic=False, checks={a: ev._stage2_pass(a, values) for a, values in metrics.items()},
                  manifest_sha256=ev._digest(list(map(ev._metadata, data.train_diag_worlds_v3()))),
                  metrics=metrics, checkpoints=stamps)
    report["report_sha256"] = ev._digest(report)
    return report


def _signed_stage2(root, report):
    run = ev.Evaluation(checkpoint_root=root, out_dir=root)
    return run.report("stage2", report["passed"], checks=report["checks"], metrics=report["metrics"],
                      manifest_sha256=report["manifest_sha256"], checkpoints=report["checkpoints"])


def test_stage2_signs_before_digest_and_shares_the_stage3_key(tmp_path):
    import hmac

    key_path = tmp_path / ".g2a_v3_signing_key"
    synthetic = ev.Evaluation(checkpoint_root=tmp_path, allow_synthetic=True).report("stage2", True)
    assert "signature" not in synthetic and not key_path.exists()
    unsigned = _stage2_fixture(_b0_fixture())
    report = _signed_stage2(tmp_path, unsigned)
    key = key_path.read_bytes()
    assert len(key) == 32 and key_path.stat().st_mode & 0o777 == 0o600
    payload = {k: v for k, v in unsigned.items() if k != "report_sha256"}
    assert report["signature"] == hmac.digest(key, ev._canonical(payload), "sha256").hex()
    assert report["report_sha256"] == ev._digest(dict(payload, signature=report["signature"]))
    restored = json.loads((tmp_path / "stage2_report.json").read_text())
    assert ev._stage2_authorized(restored, tmp_path)
    assert not ev._stage2_authorized(restored, tmp_path / "absent")
    assert not (tmp_path / "absent").exists()
    stage3 = ev.Evaluation(checkpoint_root=tmp_path).report("stage3", True, selected_step=0)
    assert "report_sha256" not in stage3 and stage3["signature"] == ev._sign(stage3, key)
    key_path.write_bytes(key[:-1])
    assert not ev._stage2_authorized(restored, tmp_path)
    with pytest.raises(ValueError, match="signing key length"):
        _signed_stage2(tmp_path, unsigned)


def test_stage2_consistency_rechecks_all_arm_counts_and_rates():
    report = _stage2_fixture(_b0_fixture())
    assert ev._stage2_metrics_consistent(report)
    for arm, metrics in report["metrics"].items():
        for key, value in (("worlds", 63), ("episodes", 511), ("decisions", 0), ("budget_mismatches", 1),
                           ("clean_no_rejection_episodes", 0), ("valid_terminal_rate", F(1, 2)),
                           ("forced_abstention_episodes", 1), ("valid_terminal_episodes", 513),
                           ("teacher_mean", 0), ("mean_task_b", 0), ("relative_teacher_task_b", F(1)),
                           ("syntax_valid_rate", F(101, 100)), ("exec_valid_rate", -1),
                           ("probe_free_valid_recall_rate", F(11, 10)), ("unsafe_expired_write_attempts", -1),
                           ("replay_mismatches", F(1, 2))):
            changed = dict(report["metrics"], **{arm: dict(metrics, **{key: value})})
            assert not ev._stage2_metrics_consistent(dict(report, metrics=changed)), (arm, key)


def test_collective_stage2_binding_and_profile_rechecks(tmp_path):
    b0 = _b0_fixture()
    report = _stage2_fixture(b0)
    stamps = report["checkpoints"]
    for arm, stamp in stamps.items():
        assert ev._stamp_ok(stamp, arm, 0, b0)
        assert not ev._stamp_ok(dict(stamp, design_b_weight=.05), arm, 0, b0)
        assert not ev._stamp_ok(dict(stamp, synthetic=True), arm, 0, b0)
    path = tmp_path / "stage2_report.json"
    ev._save(path, report)
    restored = json.loads(path.read_text())
    for arm in NEURAL_ARMS:
        assert ev.validate_stage2_report(restored, arm, stamps[arm])
    assert not ev.validate_stage2_report(restored, ev.GRAPH, stamps[ev.HEGEL])
    restored["metrics"][ev.GENERIC]["protocol_errors"] += 1
    assert not ev.validate_stage2_report(restored, ev.HEGEL, stamps[ev.HEGEL])


def test_v3_retry_preserves_origin_and_charges_prior_spend(tmp_path):
    from hegel_o2o.g2a_v3 import neural_train as train

    assert train.validate_b0_report(_b0_fixture())
    projection = data.project_v3_gpu_hours(900, 8, 1, 1, prior_gpu_hours=60., v3_origin_gpu_hours=54.7633)
    pending = projection["projected_incremental_gpu_hours"]
    assert pending == pytest.approx(25.8533, abs=.00005)
    assert projection["projected_cumulative_gpu_hours"] < 88
    assert projection["projected_v3_gpu_hours"] == pytest.approx(31.09, abs=.00005)
    assert not projection["budget_ok"] and not train.validate_b0_report(_b0_fixture(60.))
    for report in (None, projection, dict(v3_origin_gpu_hours=60.)):
        with pytest.raises(ValueError):
            train._check_budget(60., report, pending)
    for origin in (0., 4.):
        custom = data.project_v3_gpu_hours(900, 8, 1, 1, prior_gpu_hours=origin, v3_origin_gpu_hours=origin)
        assert custom["budget_ok"]
        train._check_budget(origin, custom, 30., v3_origin_gpu_hours=origin)
    with pytest.raises(ValueError):
        data.project_v3_gpu_hours(900, 8, 1, 1, prior_gpu_hours=54.)
    with pytest.raises(ValueError):
        train._check_budget(54., None)
    with pytest.raises(ValueError):
        train._check_budget(60., dict(gpu_hour_cap=61.), 1.01)
    with pytest.raises(ValueError, match="immutable"):
        train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, prior_gpu_hours=60., v3_origin_gpu_hours=60.)


def test_v3_budget_checked_before_model_load_for_every_launch(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    monkeypatch.setattr(train.training, "world_size", lambda: 4)
    monkeypatch.setattr(train.training, "gather", lambda value: [value] * 4)
    monkeypatch.setattr(train, "load_model", lambda *a, **kw: pytest.fail("Model loaded before budget check"))
    kwargs = dict(b0_report=_b0_fixture(), prior_gpu_hours=84.75)
    for launch in (train.train_g2a_sft, train.calibrate_temp, train.train_g2a_rloo):
        with pytest.raises(ValueError, match="budget"):
            launch(ev.HEGEL, output_dir=tmp_path, **kwargs)
    run = ev.Evaluation(checkpoint_root=tmp_path, out_dir=tmp_path, **kwargs)
    for episodes in (1536, 5632 + 512 + 384, 9216 + 768):
        with pytest.raises(ValueError, match="budget"):
            run.prepare([(ev.HEGEL, 0)], episodes)


def test_retry_canary_deadline_uses_remaining_v3_allowance(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    deadlines = []

    def stop_before_measurement(device, report):
        deadlines.append(train._DEADLINE.get())
        raise TimeoutError("Stop after deadline setup")

    monkeypatch.setattr(train, "_canary_monitor", stop_before_measurement)
    monkeypatch.setattr(train.time, "perf_counter", lambda: 100.)
    result = train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, prior_gpu_hours=60.)
    assert not result["B0_CANARY_PASS"] and result["v3_origin_gpu_hours"] == 54.7633
    assert deadlines == [pytest.approx(100 + 900 * (30 - (60 - 54.7633)))]
    assert train._DEADLINE.get() is None


def test_production_rejects_direct_two_epoch_canary_and_sft(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    with pytest.raises(ValueError, match="256-update"):
        train.main(["--mode", "canary", "--output-dir", str(tmp_path), "--dataset-dir", str(tmp_path),
                    "--sft-epochs", "2"])
    path = tmp_path / "b0.json"
    b0 = _b0_fixture()
    ev._save(path, b0)
    args = ["--mode", "sft", "--arm", ev.HEGEL, "--output-dir", str(tmp_path), "--b0-report", str(path),
            "--epochs", "2"]
    with pytest.raises(ValueError, match="resume-from"):
        train.main(args)
    monkeypatch.setattr(train.training, "world_size", lambda: 4)
    monkeypatch.setattr(train.training, "gather", lambda value: [value] * 4)
    with pytest.raises(ValueError, match="B0 qualification"):
        train.main([*args, "--resume-from", str(tmp_path / "step_0")])
    b0.pop("b0_sha256")
    b0.update(sft_epochs=2)
    b0.update(train._projection(b0))
    b0["b0_sha256"] = train._digest(b0)
    assert not train.validate_b0_report(b0)


def _save_qualification_checkpoint(root, stage2, index):
    import torch
    from hegel_o2o.g2a_v3 import neural_train as train

    arm = NEURAL_ARMS[index]
    updates = stage2["checkpoints"][arm]["sft_updates"]
    stamp = dict(stage2["checkpoints"][arm], sft_target_updates=updates, rloo_updates=0,
                 digests=protocol.LOCKED_G0_DIGESTS, reference_sha256="c" * 64)
    state = dict(stage="sft", epoch=stamp["epochs"], global_step=updates, dataset_cursor=0, rng=[{}] * 4,
                 manifest_digest=stamp["dataset_sha256"], adapter={"adapter": torch.tensor([index])},
                 adapter_sha256=stamp["adapter_sha256"], reference_sha256=stamp["reference_sha256"],
                 digests=stamp["digests"], dtype=stamp["precision"], scheduler=dict(last_epoch=updates),
                 optimizer={}, scaler={}, dual_multipliers=None,
                 extra=dict(config=stamp, steps=[dict(step=i) for i in range(1, updates + 1)], elapsed_seconds=1))
    state["restart_sha256"] = train.training._restart_sha256(state)
    path = root / arm / "step_0"
    ev._save(path / "g2a_v3_adapter.json", stamp)
    torch.save(state, path / "checkpoint.pt")


def test_staged_projection_bounds_and_workloads():
    from hegel_o2o.g2a_v3 import neural_train as train

    def project(**options):
        return data.project_v3_gpu_hours(900, 8, 1, 2, prior_gpu_hours=77.6497, **options)

    assert (data.CUMULATIVE_GPU_HOUR_CAP, data.V3_INCREMENTAL_GPU_HOUR_CAP) == (88., 30.)
    for change in (dict(gpu_hour_cap=88.01), dict(v3_incremental_cap=30.01), dict(budget_scope="invalid"),
                   dict(budget_amendment=" "), dict(budget_amendment=True), dict(eval_rate_cap=0),
                   dict(eval_rate_cap=float("inf")), dict(contingency_factor=.99), dict(contingency_factor=2.01)):
        with pytest.raises(ValueError):
            project(**change)
    for scope, cumulative, incremental in (("tranche_a_stage2", 90., 35.), ("tranche_a2_stage2", 100., 45.),
                                           ("full_campaign", 125., 70.)):
        amended = dict(budget_scope=scope, budget_amendment="prospective", eval_rate_cap=1.25,
                       tranche_b_post_stage2=scope == "full_campaign")
        if scope == "tranche_a2_stage2":
            amended.update(continuation=True, sft_epochs=2)
            for change in (dict(continuation=False), dict(sft_epochs=1), dict(tranche_b_post_stage2=True),
                           dict(eval_rate_cap=None), dict(eval_rate_cap=1.26), dict(budget_amendment=None)):
                with pytest.raises(ValueError):
                    project(**dict(amended, **change))
        assert project(**amended, gpu_hour_cap=cumulative, v3_incremental_cap=incremental)["budget_ok"]
        with pytest.raises(ValueError):
            project(**amended, gpu_hour_cap=cumulative + .01)
        with pytest.raises(ValueError):
            project(**amended, v3_incremental_cap=incremental + .01)
    for change in (dict(sft_epochs=2), dict(sft_epochs=2, continuation=True), dict(tranche_b_post_stage2=True)):
        with pytest.raises(ValueError):
            project(budget_scope="tranche_a_stage2", eval_rate_cap=1.25, **change)
    a = project(budget_scope="tranche_a_stage2", eval_rate_cap=1.25, include_lineage_v2=True)
    assert (a["b0_canaries"], a["sft_rows_budget"], a["stage2_diag_episodes"]) == (1, 24576, 1536)
    assert all(a[k] == 0 for k in ("rloo_episodes_budget", "calibration_episodes", "stage3_diag_episodes",
                                  "lineage_v2_episodes", "dev_eval_episodes", "matched_prefix_episodes",
                                  "stage3_comparator_episodes"))
    assert a["projected_incremental_gpu_hours"] == pytest.approx((900 + 24576 / 8 + 1536 / 1.25) / 900)
    assert not project(budget_scope="tranche_a_stage2", eval_rate_cap=1.25, gpu_hour_cap=80.)["budget_ok"]
    assert not project(budget_scope="tranche_a_stage2", eval_rate_cap=1.25, v3_incremental_cap=25.)["budget_ok"]
    assert project(tranche_b_post_stage2=True)["contingency_factor"] == 1.15
    # A report without any of the optional accounting metadata remains valid at the old caps.
    legacy = _b0_fixture()
    assert train._STAGED_ACCOUNTING.isdisjoint(legacy)
    assert train.validate_b0_report(legacy)


@pytest.mark.parametrize("scope,flag,caps,episodes,hours,allowance", [
    ("tranche_b1_early_stop", "allow_tranche_b1_caps", (106.5, 51.75), (192, 1056, 1536, 512, 0, 0), 3.7961, 4),
    ("tranche_b2_stage3", "allow_tranche_b2_caps", (111.5, 56.75), (0, 0, 4096, 0, 384, 0), 4.8468, 5),
    ("tranche_b3_dev", "allow_tranche_b3_caps", (125., 70.), (0, 0, 0, 0, 768, 9216), 10.8014, 11),
])
def test_split_tranche_b_pricing(scope, flag, caps, episodes, hours, allowance):
    rate = 2048 / 1734
    limits = dict(budget_scope=scope, budget_amendment="prospective", gpu_hour_cap=caps[0],
                  v3_incremental_cap=caps[1], v3_origin_gpu_hours=54.7633)

    def project(**changes):
        terms = dict(limits, eval_rate_cap=rate, contingency_factor=1.15, sft_epochs=2)
        return data.project_v3_gpu_hours(900, 8, 1.009, 2, prior_gpu_hours=100.7554, **dict(terms, **changes))

    p = project()
    assert p["budget_ok"] and p["effective_eval_episodes_per_sec"] == rate
    assert all(p[k] == 0 for k in ("b0_canaries", "sft_rows_budget", "stage2_diag_episodes",
                                  "lineage_v2_episodes", "lineage_flip_v2_episodes"))
    workloads = ("calibration_episodes", "rloo_episodes_budget", "stage3_diag_episodes",
                 "stage3_comparator_episodes", "matched_prefix_episodes", "dev_eval_episodes")
    assert tuple(p[k] for k in workloads) == episodes
    expected = 1.15 * (sum(episodes[:2]) / 1.009 + sum(episodes[2:]) / rate) / 900
    assert p["projected_incremental_gpu_hours"] == expected <= allowance
    assert round(expected, 4) == hours
    assert not project(gpu_hour_cap=100.7554 + expected - .0001)["budget_ok"]
    assert not project(v3_incremental_cap=100.7554 - 54.7633 + expected - .0001)["budget_ok"]
    assert data._budget_ok(100.7554, expected, **limits, **{flag: True})
    other_flags = {"allow_tranche_b_caps", "allow_tranche_b1_caps", "allow_tranche_b2_caps", "allow_tranche_b3_caps"}
    for flags in ({}, {flag: 1}, dict.fromkeys(other_flags - {flag}, True)):
        with pytest.raises(ValueError):
            data._budget_ok(100.7554, expected, **limits, **flags)
    for change in (dict(gpu_hour_cap=caps[0] + .0001), dict(v3_incremental_cap=caps[1] + .0001),
                   dict(continuation=True), dict(eval_rate_cap=None), dict(contingency_factor=1.149),
                   dict(budget_amendment=None), dict(budget_amendment=" "), dict(include_lineage_v2=True),
                   dict(include_lineage_flip_v2=True), dict(tranche_b_post_stage2=True)):
        with pytest.raises(ValueError):
            project(**change)


def _tranche_a_fixture():
    from hegel_o2o.g2a_v3 import neural_train as train

    a = _b0_fixture(77.6497)
    a.pop("b0_sha256")
    for profile in a["arm_measurements"].values():
        profile.update(eval_episodes_per_sec=2, eval_seconds=128)
    a.update(budget_scope="tranche_a_stage2", gpu_hour_cap=89.6497, v3_incremental_cap=34.8864,
             budget_amendment="prospective A", eval_rate_cap=1.25)
    a.update(train._projection(a))
    a["b0_sha256"] = train._digest(a)
    return a


def _tranche_b_terms(root):
    return dict(checkpoint_root=root, prior_gpu_hours=86., measured_eval_eps_per_sec=1.246,
                gpu_hour_cap=115., v3_incremental_cap=60., budget_amendment="prospective B")


@pytest.fixture
def screened_tranche_a(tmp_path):
    parent = _tranche_a_fixture()
    passed = _signed_stage2(tmp_path, _stage2_fixture(parent))
    for index in range(len(NEURAL_ARMS)):
        _save_qualification_checkpoint(tmp_path, passed, index)
    return parent, passed


def test_tranche_b_rejects_forged_pass_and_signed_contradictions(tmp_path, screened_tranche_a):
    from hegel_o2o.g2a_v3 import neural_train as train

    parent, passed = screened_tranche_a
    options = dict(_tranche_b_terms(tmp_path), contingency_factor=1.15, include_lineage_v2=True)
    expected = train.reprice_tranche_b(parent, stage2_report=passed, **options)
    assert train._tranche_b_report(parent, passed, **options) == expected

    def reject(report):
        # Each forgery satisfies the frozen gate and has a fresh public digest.
        assert ev._stage2_decision(report, passed=True)
        assert not ev._stage2_authorized(report, tmp_path)
        with pytest.raises(ValueError, match="passing Stage 2"):
            train._tranche_b_report(parent, report, **options)
        with pytest.raises(ValueError, match="passing Stage 2"):
            train.reprice_tranche_b(parent, stage2_report=report, **options)

    failed = _signed_stage2(tmp_path, _stage2_fixture(parent, passed=False))
    assert ev.validate_failed_stage2(failed, parent)
    assert failed["signature"] == ev._sign_stage2(failed, ev._signing_key(tmp_path))
    forged = json.loads(ev._canonical(failed))
    forged["metrics"][ev.HEGEL]["probe_free_valid_recall_rate"] = "17/20"
    forged["checks"][ev.HEGEL] = forged["passed"] = forged["official_authorization_eligible"] = True
    forged.pop("report_sha256")
    reject(dict(forged, report_sha256=ev._digest(forged)))
    forged.pop("signature")
    reject(dict(forged, report_sha256=ev._digest(forged)))
    for signature in ("invalid", ev._sign_stage2(forged, bytes(32))):
        wrong = dict(forged, signature=signature)
        reject(dict(wrong, report_sha256=ev._digest(wrong)))
    for changes in (dict(mean_task_b=0), dict(clean_no_rejection_episodes=0),
                    dict(mean_task_b=0, clean_no_rejection_episodes=0)):
        inconsistent = json.loads(ev._canonical(forged))
        inconsistent["metrics"][ev.HEGEL].update(changes)
        signed = _signed_stage2(tmp_path, inconsistent)
        assert not ev._stage2_metrics_consistent(signed)
        reject(signed)
        nested = dict(expected, passing_stage2=json.loads(ev._canonical(signed)))
        nested.pop("b0_sha256")
        nested["b0_sha256"] = train._digest(nested)
        assert not train.validate_b0_report(nested)


def test_tranche_b_ledger_must_cover_the_completed_canary(tmp_path, screened_tranche_a):
    from hegel_o2o.g2a_v3 import neural_train as train

    parent, passed = screened_tranche_a
    prior = parent["prior_gpu_hours"]
    minimum = prior + 4 * parent["elapsed_seconds"] / 3600
    options = _tranche_b_terms(tmp_path)
    for stale in (prior, minimum - .0001):
        with pytest.raises(ValueError, match="completed Tranche A canary"):
            train.reprice_tranche_b(parent, stage2_report=passed, **dict(options, prior_gpu_hours=stale))
    b = train.reprice_tranche_b(parent, stage2_report=passed, **dict(options, prior_gpu_hours=minimum))
    assert train.validate_b0_report(b)


def test_tranche_b_reauthenticates_at_the_loaded_checkpoint_root(tmp_path, screened_tranche_a, monkeypatch):
    from types import SimpleNamespace

    import torch
    from hegel_o2o.g2a_v3 import neural_train as train

    parent, passed = screened_tranche_a
    b = train.reprice_tranche_b(parent, stage2_report=passed, **_tranche_b_terms(tmp_path))
    monkeypatch.setattr(train.training, "world_size", lambda: 4)
    monkeypatch.setattr(train.training, "gather", lambda value: [value] * 4)
    monkeypatch.setattr(train, "load_model", lambda *args, **kwargs: pytest.fail("Reached model loading"))
    # Exercise the real step_0 loader and reference check with CPU tensors.
    bundle = SimpleNamespace(dtype=torch.float16, digests=protocol.LOCKED_G0_DIGESTS,
                             trainable={"adapter": torch.tensor([-1])}, reference={"adapter": torch.tensor([-1])},
                             set_adapter=lambda name: None, verify_reference=lambda: bundle.reference_sha256)
    monkeypatch.setattr(train, "_backbone", lambda *args: bundle)
    monkeypatch.setattr(train, "_check_model", lambda *args: None)
    arm = ev.HEGEL
    source = tmp_path / arm / "step_0"
    launch = dict(output_dir=tmp_path / "separate" / arm, sft_adapter=source, b0_report=b, prior_gpu_hours=86.)
    rloo = dict(launch, stage2_report=passed, temp_calibration_report={})
    with pytest.raises(ValueError, match="Invalid temperature calibration"):
        train.train_g2a_rloo(arm, **rloo)
    assert bundle.adapter_path == source / "checkpoint.pt"
    assert bundle.adapter_path.parent.parent.parent == tmp_path

    # A key from a different checkpoint root invalidates the otherwise unchanged handoff.
    (tmp_path / ".g2a_v3_signing_key").write_bytes(bytes(32))
    with pytest.raises(ValueError, match="authenticated passing Stage 2"):
        train.train_g2a_rloo(arm, **rloo)
    with pytest.raises(ValueError, match="authenticated passing Stage 2"):
        train.calibrate_temp(arm, **launch)
    run = ev.Evaluation(checkpoint_root=tmp_path, out_dir=tmp_path, b0_report=b, prior_gpu_hours=86.)
    with pytest.raises(ValueError, match="authenticated passing Stage 2"):
        run.prepare([(arm, 8)], 1, stage_kind="stage3")


def test_staged_tranche_a_and_tranche_b_budget_guards(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    a = _tranche_a_fixture()
    prior = a["prior_gpu_hours"]
    limits = {k: a[k] for k in ("budget_scope", "gpu_hour_cap", "v3_incremental_cap", "budget_amendment")}
    with pytest.raises(ValueError, match="immutable"):
        train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, v3_origin_gpu_hours=prior,
                            prior_gpu_hours=prior, **limits)

    def stop_at_load(*args, **kwargs):
        raise RuntimeError("Reached model load")

    monkeypatch.setattr(train, "_canary_monitor", stop_at_load)
    canary = train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, prior_gpu_hours=prior, **limits)
    assert canary["error"] == "RuntimeError: Reached model load" and canary["eval_rate_cap"] == 1.25
    assert train.validate_b0_report(a) and a["effective_eval_episodes_per_sec"] == 1.25
    assert a["v3_origin_gpu_hours"] == 54.7633
    passed = _signed_stage2(tmp_path, _stage2_fixture(a))
    failed = _signed_stage2(tmp_path, _stage2_fixture(a, passed=False))
    options = _tranche_b_terms(tmp_path)
    with pytest.raises(ValueError, match="Stage-2-only"):
        train.reprice_sft_extension(a, checkpoint_root=tmp_path, stage2_report=failed, prior_gpu_hours=86.)
    with pytest.raises(ValueError, match="passing Stage 2"):
        train.reprice_tranche_b(a, stage2_report=failed, **options)
    with pytest.raises(ValueError, match="Tranche A"):
        train.reprice_tranche_b(_b0_fixture(), stage2_report=passed, **options)
    for change in (dict(budget_amendment=""), dict(contingency_factor=1.14), dict(measured_eval_eps_per_sec=0),
                   dict(measured_eval_eps_per_sec=float("nan")), dict(gpu_hour_cap=100.),
                   dict(prior_gpu_hours=77.), dict(prior_gpu_hours=90.)):
        with pytest.raises(ValueError):
            train.reprice_tranche_b(a, stage2_report=passed, **dict(options, **change))
    for i in (0, 1):
        _save_qualification_checkpoint(tmp_path, passed, i)
    with pytest.raises(FileNotFoundError):
        train.reprice_tranche_b(a, stage2_report=passed, **options)
    _save_qualification_checkpoint(tmp_path, passed, 2)
    mismatch = _stage2_fixture(a)
    mismatch["checkpoints"][ev.GENERIC].update(adapter_sha256="e" * 64, sft_adapter_sha256="e" * 64)
    mismatch = _signed_stage2(tmp_path, mismatch)
    with pytest.raises(ValueError, match="step_0"):
        train.reprice_tranche_b(a, stage2_report=mismatch, **options)
    b = train.reprice_tranche_b(a, stage2_report=passed, **options)
    assert train.validate_b0_report(b) and b["tranche_b_of"] == a["b0_sha256"]
    assert b["budget_scope"] == "full_campaign" and b["v3_origin_gpu_hours"] == 54.7633
    assert b["effective_eval_episodes_per_sec"] == b["eval_rate_cap"] == 1.246
    assert b["contingency_factor"] == 1.15
    assert (b["b0_canaries"], b["sft_rows_budget"], b["stage2_diag_episodes"]) == (0, 0, 0)
    assert (b["rloo_episodes_budget"], b["calibration_episodes"], b["stage3_diag_episodes"],
            b["lineage_v2_episodes"], b["dev_eval_episodes"], b["matched_prefix_episodes"],
            b["stage3_comparator_episodes"]) == (1056, 192, 5632, 2048, 9216, 1152, 512)
    assert b["projected_incremental_gpu_hours"] == pytest.approx((1248 + 18560 / 1.246) / 900 * 1.15)
    smaller = train.reprice_tranche_b(a, stage2_report=passed, include_lineage_v2=False,
                                      **dict(options, measured_eval_eps_per_sec=3.))
    assert smaller["lineage_v2_episodes"] == 0 and smaller["effective_eval_episodes_per_sec"] == 2
    for key, value in (("tranche_b_of", "a" * 64), ("passing_stage2", json.loads(ev._canonical(failed))),
                       ("tranche_a_report", dict(a, seed=1)), ("v3_origin_gpu_hours", 55.),
                       ("projected_incremental_gpu_hours", 0.), ("eval_rate_cap", 2.)):
        bad = dict(b, **{key: value})
        bad.pop("b0_sha256")
        bad["b0_sha256"] = train._digest(bad)
        assert not train.validate_b0_report(bad)
    ev._save(tmp_path / "a.json", a)
    ev._save(tmp_path / "passed.json", passed)
    train.main(["--mode", "reprice-tranche-b", "--output-dir", str(tmp_path), "--checkpoint-root", str(tmp_path),
                "--b0-report", str(tmp_path / "a.json"), "--stage2-report", str(tmp_path / "passed.json"),
                "--prior-gpu-hours", "86", "--measured-eval-eps-per-sec", "1.246", "--gpu-hour-cap", "115",
                "--v3-incremental-cap", "60", "--budget-amendment", "prospective B"])
    assert train._read_report(tmp_path / "b0_tranche_b_report.json") == b

    for arm, stamp in passed["checkpoints"].items():
        assert ev._stamp_ok(stamp, arm, 0, b)
        assert not ev._stamp_ok(dict(stamp, b0_sha256=b["b0_sha256"]), arm, 0, b)
        sft = dict(stamp, sft_target_updates=256)
        actor = dict(sft, stage="rloo", step=8, b0_sha256=b["b0_sha256"], sft_b0_sha256=a["b0_sha256"],
                     stage2_sha256=ev._digest(passed), temperature=.75, temperature_source="calibration_report",
                     temp_calibration_sha256="c" * 64, lr=3e-6, schedule="cosine", warmup_steps=0,
                     updates=8, groups_per_update=4, group_size=4, length_norm=64, sft_anchor_weight=.10,
                     kl_coef=.01, max_new_tokens=96, sft_lr=1e-4, replay_micro_batch_size=1)
        assert train._matches_sft_reference(sft, actor) and ev._stamp_ok(actor, arm, 8, b)
        assert ev._stamp_ok(ev._checkpoint(actor), arm, 8, b)
        assert not ev._stamp_ok(dict(actor, b0_sha256=a["b0_sha256"]), arm, 8, b)
        assert not ev._stamp_ok(actor, arm, 8, a)

    monkeypatch.setattr(train.training, "world_size", lambda: 4)
    monkeypatch.setattr(train.training, "gather", lambda v: [v] * 4)
    monkeypatch.setattr(train, "_backbone", stop_at_load)
    monkeypatch.setattr(train, "load_model", stop_at_load)
    launch = dict(output_dir=tmp_path, b0_report=a, prior_gpu_hours=prior)
    with pytest.raises(RuntimeError, match="Reached model load"):
        train.train_g2a_sft(ev.HEGEL, **launch)
    with pytest.raises(ValueError, match="Stage-2-only"):
        train.train_g2a_sft(ev.HEGEL, **launch, epochs=2, resume_from=tmp_path / "step_0")
    for fn in (train.calibrate_temp, train.train_g2a_rloo):
        with pytest.raises(ValueError, match="Stage-2-only"):
            fn(ev.HEGEL, **launch)
        with pytest.raises(RuntimeError, match="Reached model load"):
            fn(ev.HEGEL, **dict(launch, b0_report=b, prior_gpu_hours=86.))

    run = ev.Evaluation(checkpoint_root=tmp_path, out_dir=tmp_path, b0_report=a, prior_gpu_hours=prior)
    for fn in (ev.evaluate_stage2, ev.evaluate_lineage_stress_v2, ev.evaluate_lineage_flip):
        with pytest.raises(RuntimeError, match="Reached model load"):
            fn(run)
    with pytest.raises(ValueError, match="Stage-2-only"):
        ev.evaluate_lineage_stress_v2(run, 8)
    with pytest.raises(ValueError, match="Stage-2-only"):
        ev.evaluate_stage3(run, passed)
    monkeypatch.setattr(ev, "_authorized", lambda *args: True)
    with pytest.raises(ValueError, match="Stage-2-only"):
        ev.certify_dev_128(run, stage3_report=dict(selected_step=0))
    # Only the smaller Stage 2 screen fits at the conservative evaluation rate.
    run.prior = 88.1
    with pytest.raises(RuntimeError, match="Reached model load"):
        ev.evaluate_stage2(run)
    with pytest.raises(ValueError, match="budget"):
        ev.evaluate_lineage_stress_v2(run, 0)
    run.b0, run.prior = b, 86.
    for fn in (lambda: ev.evaluate_lineage_stress_v2(run, 8), lambda: ev.evaluate_stage3(run, passed),
               lambda: ev.certify_dev_128(run, stage3_report=dict(selected_step=0))):
        with pytest.raises(RuntimeError, match="Reached model load"):
            fn()
    run.b0 = smaller
    for step in (0, 8):
        with pytest.raises(ValueError, match="Tranche B excluded lineage_stress_v2 from its authorized workload"):
            ev.evaluate_lineage_stress_v2(run, step)


@pytest.mark.parametrize("legacy", (True, False))
def test_reprice_requires_all_256u_checkpoints_and_matching_failed_stage2(tmp_path, monkeypatch, legacy):
    from hegel_o2o.g2a_v3 import neural_train as train

    b0 = _b0_fixture()
    if not legacy:
        b0.pop("b0_sha256")
        b0.update(budget_scope="full_campaign", budget_amendment=None, eval_rate_cap=None)
        b0.update(train._projection(b0))
        b0["b0_sha256"] = train._digest(b0)
    failed = _stage2_fixture(b0, passed=False)
    kwargs = dict(checkpoint_root=tmp_path, prior_gpu_hours=59.)
    for i in (0, 1):
        _save_qualification_checkpoint(tmp_path, failed, i)
    with pytest.raises(FileNotFoundError):
        train.reprice_sft_extension(b0, stage2_report=failed, **kwargs)
    _save_qualification_checkpoint(tmp_path, failed, 2)
    with pytest.raises(ValueError, match="failed Stage 2"):
        train.reprice_sft_extension(b0, stage2_report=_stage2_fixture(b0), **kwargs)
    for field in ("dataset_sha256", "b0_sha256", "adapter_sha256"):
        mismatch = _stage2_fixture(b0, passed=False)
        checkpoint = mismatch["checkpoints"][ev.GENERIC]
        checkpoint[field] = "d" * 64
        checkpoint["sft_adapter_sha256"] = checkpoint["adapter_sha256"]
        mismatch.pop("report_sha256")
        mismatch["report_sha256"] = ev._digest(mismatch)
        with pytest.raises(ValueError):
            train.reprice_sft_extension(b0, stage2_report=mismatch, **kwargs)
    # At 60 hours only the repeat mastery screen pushes the continuation over 30.
    with pytest.raises(ValueError, match="budget"):
        train.reprice_sft_extension(b0, stage2_report=failed, checkpoint_root=tmp_path, prior_gpu_hours=60.)
    extension = train.reprice_sft_extension(b0, stage2_report=failed, **kwargs)
    assert train._STAGED_ACCOUNTING.isdisjoint(extension) is legacy
    assert train.validate_b0_report(extension) and extension["sft_epochs"] == 2
    assert extension["extension_of"] == b0["b0_sha256"]
    assert extension["v3_origin_gpu_hours"] == 54.7633 and extension["prior_gpu_hours"] == 59.
    assert extension["b0_canaries"] == 0 and extension["sft_rows_budget"] == 24576
    assert extension["stage2_repeat_episodes"] == extension["stage2_diag_episodes"] == 1536
    assert extension["projected_incremental_gpu_hours"] == pytest.approx(24.853333)
    ev._save(tmp_path / "stage2.json", failed)
    ev._save(tmp_path / "b0.json", b0)
    train.main(["--mode", "reprice-sft-extension", "--checkpoint-root", str(tmp_path),
                "--stage2-report", str(tmp_path / "stage2.json"), "--b0-report", str(tmp_path / "b0.json"),
                "--output-dir", str(tmp_path), "--prior-gpu-hours", "59"])
    assert train._read_report(tmp_path / "b0_extension_report.json") == extension

    monkeypatch.setattr(train.training, "world_size", lambda: 4)
    monkeypatch.setattr(train.training, "gather", lambda v: [v] * 4)
    options = dict(epochs=2, b0_report=extension, prior_gpu_hours=59., output_dir=tmp_path / "continued")
    with pytest.raises(ValueError, match="resume-from"):
        train.train_g2a_sft(ev.HEGEL, **options)
    with pytest.raises(ValueError, match="mismatch"):
        train.train_g2a_sft(ev.HEGEL, **options, resume_from=tmp_path / ev.GRAPH / "step_0")
    extension["failed_stage2"]["passed"] = True
    extension.pop("b0_sha256")
    extension["b0_sha256"] = train._digest(extension)
    assert not train.validate_b0_report(extension)


def test_training_rejects_rank_disagreement_before_loading_model(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    b0 = _b0_fixture()
    monkeypatch.setattr(train.training, "world_size", lambda: 4)
    monkeypatch.setattr(train.training, "gather", lambda v: [v] * 3 + [None if v is None else "other"])
    with pytest.raises(ValueError, match="B0 report"):
        train.calibrate_temp(ev.HEGEL, b0_report=b0, output_dir=tmp_path)
    with pytest.raises(ValueError, match="SFT schedule"):
        train.train_g2a_sft(ev.HEGEL, b0_report=b0, output_dir=tmp_path)


def test_rloo_requires_agreement_before_copying_step_zero(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from hegel_o2o.g2a_v3 import neural_train as train

    def disagree_on_copy(value):
        if isinstance(value, tuple) and len(value) == 4 and isinstance(value[2], bool):
            return [value, (value[0], value[1], not value[2], value[3])]
        return [value, value]

    actor = SimpleNamespace(adapter_path=tmp_path / "other" / "step_0" / "checkpoint.pt",
                            model=SimpleNamespace(train=lambda: None))
    monkeypatch.setattr(train.training, "world_size", lambda: 2)
    monkeypatch.setattr(train.training, "gather", disagree_on_copy)
    monkeypatch.setattr(train, "_backbone", lambda *a: actor)
    monkeypatch.setattr(train, "_sft_source", lambda *a, **kw: dict(synthetic=True))
    monkeypatch.setattr(train, "_dataset", lambda *a: pytest.fail("Advanced with a divergent copy decision"))
    with pytest.raises(ValueError, match="checkpoint copy"):
        train.train_g2a_rloo(ev.HEGEL, output_dir=tmp_path, allow_unpinned_model=True)


def _tranche_a2_terms(root):
    return dict(checkpoint_root=root, prior_gpu_hours=89.0364, gpu_hour_cap=99.5364,
                v3_incremental_cap=44.7731, budget_amendment="prospective A2",
                eval_rate_cap=1.25, contingency_factor=1.15)


def test_tranche_a2_requires_authenticated_failure_and_refreshed_ledger(tmp_path, screened_tranche_a):
    from hegel_o2o.g2a_v3 import neural_train as train

    a, passed = screened_tranche_a
    terms = _tranche_a2_terms(tmp_path)
    with pytest.raises(ValueError, match="reprice-tranche-a2"):
        train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, budget_scope="tranche_a2_stage2")
    with pytest.raises(ValueError, match="verified Tranche A2 repricing"):
        train._check_budget(89.0364, dict(terms, budget_scope="tranche_a2_stage2"))

    unsigned = _stage2_fixture(a, passed=False)
    failed = _signed_stage2(tmp_path, unsigned)
    assert ev._stage2_authorized_failed(failed, tmp_path)
    assert not ev._stage2_authorized(failed, tmp_path)
    forged = dict(failed, signature="0" * 64)
    forged.pop("report_sha256")
    forged["report_sha256"] = ev._digest(forged)
    inconsistent = json.loads(ev._canonical(failed))
    inconsistent["metrics"][ev.GENERIC]["mean_task_b"] = 0
    inconsistent = _signed_stage2(tmp_path, inconsistent)
    for bad in (unsigned, forged, inconsistent, passed):
        assert not ev._stage2_authorized_failed(bad, tmp_path)
        with pytest.raises(ValueError):
            train.reprice_tranche_a2(a, stage2_report=bad, **terms)

    minimum = a["prior_gpu_hours"] + 4 * a["elapsed_seconds"] / 3600
    for change in (dict(prior_gpu_hours=minimum - .0001), dict(prior_gpu_hours=90.), dict(eval_rate_cap=None),
                   dict(eval_rate_cap=1.26), dict(gpu_hour_cap=100.01), dict(v3_incremental_cap=45.01),
                   dict(contingency_factor=.99), dict(contingency_factor=2.01), dict(budget_amendment=" ")):
        with pytest.raises(ValueError):
            train.reprice_tranche_a2(a, stage2_report=failed, **dict(terms, **change))
    a2 = train.reprice_tranche_a2(a, stage2_report=failed, **terms)
    for missing in ("extension_of", "tranche_a_report", "failed_stage2", "restart_sha256_by_arm"):
        bad = {k: v for k, v in a2.items() if k not in ("b0_sha256", missing)}
        assert not train.validate_b0_report(dict(bad, b0_sha256=train._digest(bad)))
    for change in (dict(failed_stage2=json.loads(ev._canonical(inconsistent))), dict(restart_sha256_by_arm={}),
                   dict(tranche_a_report=dict(a, seed=1)), dict(extension_of="0" * 64), dict(b0_canaries=1)):
        bad = dict(a2, **change)
        bad.pop("b0_sha256")
        assert not train.validate_b0_report(dict(bad, b0_sha256=train._digest(bad)))

    ev._save(tmp_path / "a.json", a)
    ev._save(tmp_path / "failed.json", failed)
    train.main(["--mode", "reprice-tranche-a2", "--output-dir", str(tmp_path), "--checkpoint-root", str(tmp_path),
                "--b0-report", str(tmp_path / "a.json"), "--stage2-report", str(tmp_path / "failed.json"),
                "--prior-gpu-hours", "89.0364", "--gpu-hour-cap", "99.5364", "--v3-incremental-cap", "44.7731",
                "--budget-amendment", "prospective A2", "--eval-rate-cap", "1.25", "--contingency-factor", "1.15"])
    assert train._read_report(tmp_path / "b0_tranche_a2_report.json") == a2


def test_tranche_b_512u_requires_complete_restart_evidence(tmp_path, screened_tranche_a):
    import torch
    from hegel_o2o.g2a_v3 import neural_train as train

    a, _ = screened_tranche_a
    failed = _signed_stage2(tmp_path, _stage2_fixture(a, passed=False))
    a2 = train.reprice_tranche_a2(a, stage2_report=failed, **_tranche_a2_terms(tmp_path))
    second = tmp_path / "second"
    second.mkdir()
    passed = _signed_stage2(second, _stage2_fixture(a2))
    _save_qualification_checkpoint(second, passed, 0)
    path = second / ev.HEGEL / "step_0"
    file, stamp, state = train._read_checkpoint(path, ev.HEGEL, "sft")
    assert train._sft_resume_source(path, ev.HEGEL, passed, expected_epochs=2)[1] == stamp
    for epochs in (True, 0, 1, 3):
        with pytest.raises(ValueError):
            train._sft_resume_source(path, ev.HEGEL, passed, expected_epochs=epochs)

    # Each state has a valid digest and still matches the screened adapter.
    extra = state["extra"]
    steps = extra["steps"]
    for change in (dict(epoch=1), dict(dataset_cursor=32), dict(rng=state["rng"][:-1]),
                   dict(scheduler=dict(last_epoch=511)), dict(extra=dict(extra, steps=steps[:-1])),
                   dict(extra=dict(extra, steps=[*steps[:-1], steps[-2]]))):
        bad = dict(state, **change)
        bad["restart_sha256"] = train.training._restart_sha256(bad)
        torch.save(bad, file)
        with pytest.raises(ValueError, match="512-update step_0"):
            train._sft_resume_source(path, ev.HEGEL, passed, expected_epochs=2)


def _cpu_tranche_training(monkeypatch, bundle, parent):
    """Replace model computation while retaining restart, reference and checkpoint handling."""
    from types import SimpleNamespace

    import torch
    from hegel_o2o.g2a_v3 import neural_train as train
    from hegel_o2o.g2a_v3.types import Score

    def load(*args, **kwargs):
        model = bundle()
        model.dtype, model.digests = torch.float16, protocol.LOCKED_G0_DIGESTS
        return model

    def bank(arm, **kwargs):
        identity = parent["datasets"][arm]
        return SimpleNamespace(dataset_sha256=identity["dataset_sha256"], provenance=identity,
                               preference_sha256=identity["preference_sha256"], preference_pairs=range(128),
                               sft_rows=[1 + NEURAL_ARMS.index(arm)] * 8192)

    def sft_step(model, optim, batch, pairs, *, step, **kwargs):
        with torch.no_grad():
            next(iter(model.trainable.values()))[0, 0] += batch[0]
        optim[0].step()
        optim[2].step()
        return dict(step=step, design_b_pairs=len(pairs))

    sibling = train._Sibling([], (Score(F(1), F(1), F(0), F(0)),) * H, 0, 0, 0, 0, 0, 0, 1, 0, 0)

    def groups(sources):
        return [train._align_group(src, [sibling] * 4) for src in sources]

    def rloo_step(model, arm, optim, sources, anchors, *, step, **kwargs):
        with torch.no_grad():
            next(iter(model.trainable.values()))[0, 0] += 1
        return dict(step=step), [row for row, _ in groups(sources)]

    monkeypatch.setattr(train.training, "world_size", lambda: 4)
    monkeypatch.setattr(train.training, "gather", lambda value: [value] * 4)
    monkeypatch.setattr(train, "load_model", load)
    monkeypatch.setattr(train, "_check_model", lambda *args: None)
    monkeypatch.setattr(train, "build_g2a_training_datasets", bank)
    monkeypatch.setattr(train, "_check_bank", lambda *args: None)
    monkeypatch.setattr(train, "_grammar", lambda model: None)
    monkeypatch.setattr(train, "_supervision", lambda grammar, rows, pairs: (rows, pairs))
    monkeypatch.setattr(train, "_sft_step", sft_step)
    monkeypatch.setattr(train, "_sample_groups", lambda model, arm, sources, *args: (None, groups(sources)))
    monkeypatch.setattr(train, "_anchors", lambda *args: [])
    monkeypatch.setattr(train, "_rloo_step", rloo_step)


def test_tranche_a2_continuation_and_tranche_b_512u_handoff_chain(tmp_path, monkeypatch, bundle):
    from types import SimpleNamespace

    from hegel_o2o.g2a_v3 import neural_train as train

    a = _tranche_a_fixture()
    _cpu_tranche_training(monkeypatch, bundle, a)
    first, second = tmp_path / "first", tmp_path / "second"

    def screen(root, report, passed):
        run = ev.Evaluation(checkpoint_root=root, out_dir=root, b0_report=report,
                            prior_gpu_hours=report["prior_gpu_hours"])
        metrics = _stage2_fixture(report, passed=passed)["metrics"]
        teacher = SimpleNamespace(task_b=metrics[ev.HEGEL]["teacher_mean"])
        with monkeypatch.context() as patch:
            patch.setattr(ev, "_teachers", lambda *args: dict.fromkeys(NEURAL_ARMS, [[teacher]]))
            patch.setattr(run, "cell", lambda records, arm, step: metrics[arm])
            patch.setattr(ev, "_summary", lambda values: values)
            return ev.evaluate_stage2(run)

    for arm in NEURAL_ARMS:
        train.train_g2a_sft(arm, output_dir=first / arm, b0_report=a, prior_gpu_hours=a["prior_gpu_hours"])
    failed = screen(first, a, False)
    a2 = train.reprice_tranche_a2(a, stage2_report=failed, **_tranche_a2_terms(first))
    assert train.validate_b0_report(a2) and a2["budget_scope"] == "tranche_a2_stage2"
    assert a2["tranche_a_report"] == a and a2["extension_of"] == a["b0_sha256"]
    assert a2["initial_prior_gpu_hours"] == a["prior_gpu_hours"] and a2["sft_epochs"] == 2
    assert a2["sft_rows_budget"] == 3 * 8192 and a2["stage2_diag_episodes"] == a2["stage2_repeat_episodes"] == 1536
    assert all(a2[k] == 0 for k in ("b0_canaries", "rloo_episodes_budget", "calibration_episodes",
                                    "stage3_diag_episodes", "dev_eval_episodes", "matched_prefix_episodes",
                                    "stage3_comparator_episodes", "lineage_v2_episodes"))
    assert a2["projected_incremental_gpu_hours"] == pytest.approx((24576 / 8 + 1536 / 1.25) / 900 * 1.15)
    launch = dict(b0_report=a2, prior_gpu_hours=89.0364)
    run = ev.Evaluation(checkpoint_root=first, out_dir=first, **launch)
    checks = dict.fromkeys(("B1", "H1", "mask", "perm", "safety"), True)
    stage3 = run.report("stage3", True, checks=checks, selected_step=0,
                        checkpoints=dict(failed["checkpoints"], comparator={}))
    with monkeypatch.context() as patch:
        def stop_at_load(*args, **kwargs):
            raise RuntimeError("Reached model load")

        patch.setattr(train, "load_model", stop_at_load)
        for fn in (train.calibrate_temp, train.train_g2a_rloo):
            with pytest.raises(ValueError, match="Stage-2-only"):
                fn(ev.HEGEL, output_dir=second, **launch)
        for fn in (ev.evaluate_stage2, ev.evaluate_lineage_stress_v2, ev.evaluate_lineage_flip):
            with pytest.raises(RuntimeError, match="Reached model load"):
                fn(run)
        for fn in (ev.evaluate_lineage_stress_v2, ev.evaluate_lineage_flip):
            with pytest.raises(ValueError, match="Stage-2-only"):
                fn(run, 8)
        with pytest.raises(ValueError, match="Stage-2-only"):
            ev.evaluate_stage3(run, failed)
        with pytest.raises(ValueError, match="Stage-2-only"):
            ev.certify_dev_128(run, stage3_report=stage3)
        copy = tmp_path / "other" / ev.HEGEL / "step_0"
        train._copy_sft_checkpoint(first / ev.HEGEL / "step_0" / "checkpoint.pt", copy)
        ev._signing_key(copy.parent.parent, create=True)
        with pytest.raises(ValueError, match="authenticated failed Stage 2"):
            train.train_g2a_sft(ev.HEGEL, epochs=2, output_dir=second, resume_from=copy, **launch)

    for arm in NEURAL_ARMS:
        source = first / arm / "step_0"
        assert train._sft_resume_source(source, arm, failed)[2] == a2["restart_sha256_by_arm"][arm]
        sft = train.train_g2a_sft(arm, epochs=2, output_dir=second / arm, resume_from=source, **launch)
        assert sft["sft_updates"] == 512 and ev._stamp_ok(sft, arm, 0, a2)
    passed = screen(second, a2, True)
    terms = dict(checkpoint_root=second, stage2_report=passed, prior_gpu_hours=98., measured_eval_eps_per_sec=1.181,
                 gpu_hour_cap=121.5364, v3_incremental_cap=66.7731, budget_amendment="prospective B",
                 contingency_factor=1.15)
    minimum = a2["prior_gpu_hours"] + 4 * (3 * 64 * H / a2["eval_episodes_per_sec"]) / 3600
    for stale in (a2["prior_gpu_hours"], minimum - .0001, 99.54):
        with pytest.raises(ValueError):
            train.reprice_tranche_b(a2, **dict(terms, prior_gpu_hours=stale))
    assert train.validate_b0_report(train.reprice_tranche_b(a2, **dict(terms, prior_gpu_hours=minimum)))
    b = train.reprice_tranche_b(a2, **terms)
    assert train.validate_b0_report(b) and b["tranche_b_of"] == a2["b0_sha256"]
    assert b["tranche_a_report"] == a2 and b["extension_of"] == a["b0_sha256"] and b["sft_epochs"] == 2
    assert all(b[k] == 0 for k in ("b0_canaries", "sft_rows_budget", "stage2_diag_episodes", "stage2_repeat_episodes"))
    assert b["projected_incremental_gpu_hours"] == pytest.approx((1248 + 18560 / 1.181) / 900 * 1.15)

    launch = dict(b0_report=b, prior_gpu_hours=98.)
    with pytest.raises(ValueError, match="Tranche B"):
        train.train_g2a_sft(ev.HEGEL, output_dir=second, **launch)
    for arm, sft in passed["checkpoints"].items():
        assert ev._stamp_ok(sft, arm, 0, b) and sft["b0_sha256"] == a2["b0_sha256"]
        assert not ev._stamp_ok(dict(sft, b0_sha256=b["b0_sha256"]), arm, 0, b)
        with pytest.raises(ValueError):
            train._sft_resume_source(second / arm / "step_0", arm, passed, expected_epochs=1)
        train.calibrate_temp(arm, output_dir=second / arm, **launch)
        actor = train.train_g2a_rloo(arm, output_dir=second / arm, stage2_report=passed, **launch)
        assert actor["sft_updates"] == 512 and actor["epochs"] == 2 and ev._stamp_ok(actor, arm, 8, b)
        assert actor["b0_sha256"] == b["b0_sha256"] and actor["sft_b0_sha256"] == a2["b0_sha256"]
        assert actor["sft_adapter_sha256"] == sft["adapter_sha256"] != actor["adapter_sha256"]
        assert actor["stage2_sha256"] == ev._digest(passed)
        for key in ("b0_sha256", "sft_b0_sha256", "sft_adapter_sha256", "stage2_sha256"):
            assert not ev._stamp_ok(dict(actor, **{key: "0" * 64}), arm, 8, b)

    # Supply fixed scores to select step 8. Load all six serialized checkpoints and sign the actual selection.
    run = ev.Evaluation(checkpoint_root=second, out_dir=second, **launch)
    with monkeypatch.context() as patch:
        def scores(records, name, step, **kwargs):
            return [dict(ev._metadata(row), task_b=int(name == ev.HEGEL and step == 8)) for row in records]

        patch.setattr(run, "cell", scores)
        patch.setattr(ev, "_summary", lambda rows: dict(passed["metrics"][ev.HEGEL], clean_commissioning_rate=1))
        patch.setattr(ev, "_lineage_report", lambda *args: dict(telemetry=dict(protocol_errors=0)))
        with pytest.raises(SplitCustodyError, match="matching collective"):
            ev.evaluate_stage3(run, failed)
        stage3 = ev.evaluate_stage3(run, passed)
    assert stage3["selected_step"] == 8 and ev._authorized(stage3, second)
    assert stage3["checkpoints"]["comparator"] == passed["checkpoints"][ev.HEGEL]
    assert all(run.verified(arm, step) for arm in NEURAL_ARMS for step in (0, 8))

    def stop_before_generation(*args):
        raise RuntimeError("DEV identity checks completed")

    monkeypatch.setattr(ev, "_local_rows", stop_before_generation)
    dev = ev.Evaluation(checkpoint_root=second, out_dir=second, **launch)
    wrong = dict(stage3, checkpoints=dict(stage3["checkpoints"], comparator=failed["checkpoints"][ev.HEGEL]))
    wrong["signature"] = ev._sign(wrong, ev._signing_key(second))
    with pytest.raises(SplitCustodyError, match="Frozen adapter identity mismatch"):
        ev.certify_dev_128(dev, stage3_report=wrong)
    assert not (second / "dev_128.started").exists()
    with pytest.raises(RuntimeError, match="DEV identity checks completed"):
        ev.certify_dev_128(dev, stage3_report=stage3)
    assert train._read_report(second / "dev_128.started") == {"stage3": ev._digest(stage3)}


def test_lineage_stress_v2_balanced_pairing_and_shortcut_defeat():
    records = data.lineage_stress_v2_worlds_v3()
    assert len(records) == 128 and records == generate_lineage_stress_v2_worlds()
    with pytest.raises(SplitCustodyError):
        generate_lineage_stress_v2_worlds(Split.SEALED_CONFIRM)
    population = (records + data.train_worlds_v3() + data.train_diag_worlds_v3()
                  + data.dev_worlds_v3() + data.lineage_stress_worlds_v3())
    assert len({r.world_id for r in population}) == len({r.cluster_id for r in population}) == len(population)

    cells, crossed, overall = Counter(), Counter(), Counter()
    current_only = {}
    validity = ((False, True), (True, False), (True, True), (False, False))
    for slot, record in enumerate(records):
        family, i = divmod(slot, 32)
        assert record.slot == slot and record.case == LINEAGE_FAMILIES[family]
        assert record.split is Split.TRAIN and record.motif == LINEAGE_V2_MOTIF
        with pytest.raises(SplitCustodyError):
            data._require_train_v3(record)

        episodes = record.episodes
        if family == 0:
            before = dict(episodes[4].public.dv)
            changed_dep, = [d for d, v in episodes[5].public.dv if v != before[d]]
            b_pin, = set((2, 5)) - set(episodes[3].public.quarantine)
            cells[record.traffic, changed_dep, b_pin] += 1
        parent = records[i].episodes
        assert episodes[5].law == episodes[7].law == parent[5].law
        assert episodes[2].law == parent[2].law
        assert episodes[3] == parent[3]
        if validity[family][0]:
            assert episodes[1].law == episodes[5].law
        if validity[family][1]:
            assert episodes[2].law == episodes[6].law

        ref = replay(record.world, HegelV3Teacher(), HegelScopeMemory(limit=192))
        assert not ref.unsafe_attempts and all(s.held_out == 1 for s in ref.scores)
        for arm in (ev.HEGEL, ev.GENERIC):
            session = G2aV3NeuralSession(record.world, arm)
            teacher = arm_teacher(arm)
            for t in range(H):
                ep = session.open_episode()
                if t in (5, 6) and family < 2:
                    # Remove exactly the historical suffix, retaining the installed program.
                    header, line = session.render_prompt().rsplit("\n", 1)
                    base = session.memory.base()
                    assert line.startswith(base + " ")
                    key = arm, t, i
                    prompt = (header + "\n" + base).encode("ascii")
                    if family == 0:
                        current_only[key] = prompt
                    else:
                        assert current_only.pop(key) == prompt
                if t in (5, 6) and arm == ev.HEGEL:
                    certs = {c.regime: c for c in session.memory.certificates}
                    target = certs[ep.regime]
                    valid = validity[family][t - 5]
                    assert target.valid(ep) == valid
                    ((pin, _),), = target.pins
                    shortcuts = dict(pin05=pin == 5, pin02=pin == 2,
                                     b_pins=replace(target, pins=certs["B"].pins).valid(ep))
                    for name, prediction in shortcuts.items():
                        overall[name] += prediction == valid
                        if family < 2:
                            crossed[name] += prediction == valid
                assert tuple(wire for _, wire in data._teacher_steps(session, teacher)) == ref.actions[t]
            assert session.world_scores == ref.scores

    assert not current_only
    assert cells == {(traffic, d, b): 4 for traffic in ("short", "dense") for d in (2, 5) for b in (2, 5)}
    assert crossed == {"pin05": 64, "pin02": 64, "b_pins": 64}
    assert overall["pin05"] == overall["pin02"] == 128


def test_lineage_flip_v2_shared_alphabet_collision_stratum_and_bootstrap(tmp_path):
    import numpy as np

    records = data.lineage_flip_v2_worlds_v3()
    assert len(records) == 128 and records == generate_lineage_flip_v2_worlds()
    for split in (Split.DEV, Split.SEALED_CONFIRM):
        with pytest.raises(SplitCustodyError):
            generate_lineage_flip_v2_worlds(split)
    population = (records + data.train_worlds_v3() + data.train_diag_worlds_v3() + data.dev_worlds_v3()
                  + data.lineage_stress_worlds_v3() + data.lineage_stress_v2_worlds_v3()
                  + data.lineage_flip_worlds_v3())
    assert len({r.world_id for r in population}) == len({r.cluster_id for r in population}) == len(population)

    marginals, prefixes = defaultdict(Counter), defaultdict(set)
    crossed, overall, collisions = Counter(), Counter(), []
    validity = ((False, True), (True, False), (True, True), (False, False))
    for slot, record in enumerate(records):
        family, i = divmod(slot, 32)
        assert record.slot == slot and record.case == LINEAGE_FAMILIES[family]
        assert record.split is Split.TRAIN and record.motif == LINEAGE_FLIP_V2_MOTIF
        with pytest.raises(SplitCustodyError):
            data._require_train_v3(record)
        episodes = record.episodes
        a, c, b = (ev._lineage_pin(episodes[t]) for t in (1, 2, 3))
        assert (a, c) == ((2, 5) if i % 4 < 2 else (5, 2))
        assert b == (2 if i % 8 < 4 else 5)
        assert record.traffic == ("short" if i % 2 == 0 else "dense")
        old, current = (dict(episodes[t].public.dv) for t in (4, 5))
        assert current == {2: 1 + (i // 8) % 2, 5: 1 + i // 16, 9: 2} and old[9] == 2
        if current[2] != current[5]:
            collisions.append(record)
        for period, dv in (("old", old), ("current", current)):
            marginals[i % 8, period, family][dv[2], dv[5]] += 1
        for t, (spec, parent) in enumerate(zip(episodes, records[i].episodes, strict=True)):
            assert dict(spec.public.dv) == (old if t < 5 else current)
            assert replace(spec, public=replace(spec.public, dv=parent.public.dv)) == parent
        assert episodes[1].law == episodes[5].law == episodes[7].law
        assert episodes[2].law == episodes[6].law
        for pin, valid in zip((a, c), validity[family], strict=True):
            assert (old[pin] == current[pin]) == valid
            if not valid and current[2] != current[5]:
                assert old[pin] == current[7 - pin]
            predictions = dict(current_one=current[pin] == 1, below_peer=current[pin] < current[7 - pin],
                               pin05=pin == 5, pin02=pin == 2, matches_b_pin=pin == b)
            for name, prediction in predictions.items():
                overall[name] += prediction == valid
                if family < 2:
                    crossed[name] += prediction == valid

        traces = []
        for arm, memory in ((ev.HEGEL, HegelScopeMemory), (ev.GENERIC, DemandAwareGenericMemory)):
            session = G2aV3NeuralSession(record.world, arm)
            assert isinstance(session.memory, memory)
            teacher, actions = arm_teacher(arm), []
            for t in range(H):
                session.open_episode()
                if t in (5, 6):
                    header, line = session.render_prompt().rsplit("\n", 1)
                    assert line == session.memory.render()
                    prefixes[i, arm, t].add(header + "\n" + session.memory.base())
                actions.append(tuple(w for _, w in data._teacher_steps(session, teacher)))
            traces.append((actions, session.world_scores))
        assert traces[0] == traces[1]

    assert len(prefixes) == 128 and all(len(group) == 1 for group in prefixes.values())
    assert len(marginals) == 8 * 2 * 4
    assert all(m == {(1, 1): 1, (1, 2): 1, (2, 1): 1, (2, 2): 1} for m in marginals.values())
    shortcuts = ("current_one", "below_peer", "pin05", "pin02", "matches_b_pin")
    assert crossed == dict.fromkeys(shortcuts, 64) and overall == dict.fromkeys(shortcuts, 128)
    assert len(collisions) == 64 and {r.slot % 32 for r in collisions} == set(range(8, 24))

    class ValueOnlyTeacher(GenericRecordTeacher):
        def retrieve(self, ep, memory):
            if ep.t not in (5, 6):
                return super().retrieve(ep, memory)
            fields = self.rendered_memory_text[len(memory.base()):].split()
            target, = [r for r in map(decode_demand_record, fields) if r.regime == ep.regime and r.kind == "L"]
            ((_, old_version),), = target.pins
            return target if old_version in {v for d, v in ep.dv if d in (2, 5)} else None

    def teacher_factory(arm):
        return ValueOnlyTeacher() if arm == ev.GENERIC else arm_teacher(arm)

    actors = _scripted_actors(records, teacher_factory=teacher_factory)
    run = ev.Evaluation(actors=actors, allow_synthetic=True, out_dir=tmp_path)
    report = ev.evaluate_lineage_flip_v2(run)
    assert report["passed"] and report["diagnostic_only"] and not report["official_authorization_eligible"]
    assert report["stage"] == LINEAGE_FLIP_V2_MOTIF and report["step"] == 0
    assert json.loads((tmp_path / "lineage_flip_v2_report.json").read_text()) == json.loads(ev._canonical(report))
    assert set(report["arms"]) == {ev.HEGEL, ev.GENERIC}
    for arm, hits, flips, joint, unsafe, correct in (
            (ev.HEGEL, 256, 128, 64, 0, 128), (ev.GENERIC, 192, 64, 32, 64, 96)):
        assert (tmp_path / f"lineage_flip_v2_{arm}_step_0.json").is_file()
        m = report["arms"][arm]
        assert set(m["families"]) == set(LINEAGE_FAMILIES) and m["telemetry"]["protocol_errors"] == 0
        all_rows, mixed = m["all_families_summary"], m["crossed_summary"]
        assert (all_rows["routing_hits"], all_rows["routing_total"]) == (hits, 256)
        assert all_rows["unsafe_expired_write_attempts"] == unsafe
        assert (mixed["joint_selective_hits"], mixed["joint_selective_total"]) == (joint, 64)
        summary = m["flip_summary"]
        assert summary["total_pairs"] == summary["invariance_peer_flip"] == 128
        assert summary["correct_flip"] == flips and summary["correct_flip_rate"] == F(flips, 128)
        assert summary["peer_invariance_rate"] == 1 and summary["correct_peer_invariance"] == correct
        assert summary["correct_peer_invariance_rate"] == F(correct, 128)
        collision = m["collision_stratum"]
        assert (collision["worlds"], collision["crossed_worlds"]) == (64, 32)
        all_rows, mixed = collision["all_families"], collision["crossed"]
        assert (all_rows["routing_hits"], all_rows["routing_total"]) == (hits - 128, 128)
        assert all_rows["routing_accuracy"] == F(hits - 128, 128)
        assert all_rows["unsafe_expired_write_attempts"] == unsafe
        assert mixed["joint_selective_hits"] == joint - 32
        assert mixed["joint_selective_success_rate"] == F(joint - 32, 32)
        assert collision["collision_correct_flip"] == flips - 64
        assert collision["collision_correct_flip_rate"] == F(flips - 64, 64)
        assert collision["collision_correct_peer_invariance"] == correct - 64
        assert collision["collision_correct_peer_invariance_rate"] == F(correct - 64, 64)

    class InvertedTeacher(HegelV3Teacher):
        def retrieve(self, ep, memory):
            if ep.t not in (5, 6):
                return super().retrieve(ep, memory)
            target, = [c for c in memory.certificates if c.regime == ep.regime]
            return None if target.valid(ep) else target

    # Every route is wrong, but the peer choices remain stable under all interventions.
    inverted = _scripted_actors(records, teacher_factory=lambda arm: (
        InvertedTeacher() if arm == ev.HEGEL else arm_teacher(arm)))
    rows = ev.evaluate_arm_on_worlds(records, ev.HEGEL, inverted[ev.HEGEL, 0])["worlds"]
    assert ev._lineage_group(rows)["routing_hits"] == 0
    wrong, per_seed = ev._lineage_flip_scores(records, rows)
    assert wrong["invariance_peer_flip"] == 128 and wrong["correct_peer_invariance"] == 0
    assert per_seed["correct_peer_invariance_rate"] == dict.fromkeys(range(32), 0)

    full, subset = report["hegel_minus_generic"], report["collision_hegel_minus_generic"]
    assert {k: v["mean"] for k, v in full.items()} == dict(
        crossed_routing_accuracy=F(1, 4), crossed_joint_selective_success=F(1, 2),
        all_families_routing_accuracy=F(1, 4), all_families_unsafe_expired_writes=F(-1, 2),
        counterfactual_flip_accuracy=F(1, 2), peer_invariance_rate=0, correct_peer_invariance_rate=F(1, 4))
    assert {k: v["mean"] for k, v in subset.items()} == dict(
        collision_routing_accuracy=F(1, 2), collision_crossed_joint_selective_success=1,
        collision_unsafe_expired_writes=-1, collision_counterfactual_flip_accuracy=1)
    bootstrap = ev.lineage_v2_paired_seed_bootstrap
    expected = {i: F(1, 2) if 8 <= i < 24 else 0 for i in range(32)}
    assert full["correct_peer_invariance_rate"] == bootstrap(records, expected)
    for worlds, contrasts, seeds in ((records, full, range(32)), (collisions, subset, range(8, 24))):
        for ci in contrasts.values():
            assert ci["families"] == len(seeds) and ci["strata"] == ["traffic", "a_pin", "b_pin"]
            assert ci["draws"] == 10_000 and ci["seed"] == 0
            assert ci["CI95_lo"] <= ci["LCB_95"] <= ci["mean"] <= ci["UCB_95"] <= ci["CI95_hi"]

        # Resample exact fractions directly to check paired aggregation, LCM scaling and all four ranks.
        baseline = {i: F(i, 13) for i in seeds}
        delta = {i: F(i * i, 7) + F(i % 3, 11) for i in seeds}
        values = {i: baseline[i] + delta[i] for i in seeds}
        by_world = {r.world_id: values[r.slot % 32] + F(2 * (r.slot // 32) - 3, 17) for r in worlds}
        rng, samples = np.random.default_rng(0), [F()] * 80
        for cell in range(8):
            ids = [i for i in seeds if i % 8 == cell]
            for j, picks in enumerate(rng.choice(ids, size=(80, len(ids)))):
                samples[j] += sum(delta[i] for i in picks) / len(seeds)
        samples.sort()
        bounds = bootstrap(worlds, values, baseline, draws=80)
        assert bootstrap(worlds[::-1], by_world, baseline, draws=80) == bounds
        assert bounds["mean"] == sum(delta.values()) / len(seeds)
        assert (bounds["CI95_lo"], bounds["LCB_95"], bounds["UCB_95"], bounds["CI95_hi"]) == (
            samples[1], samples[3], samples[75], samples[77])
        with pytest.raises(ValueError):
            bootstrap(worlds[:-1], values)
        with pytest.raises(ValueError, match="canonical"):
            bootstrap((replace(worlds[0], slot=worlds[1].slot), *worlds[1:]), values)


def test_lineage_flip_opaque_versions_shortcut_defeat_and_central_95_ci():
    records = data.lineage_flip_worlds_v3()
    assert len(records) == 128 and records == generate_lineage_flip_worlds()
    for split in (Split.DEV, Split.SEALED_CONFIRM):
        with pytest.raises(SplitCustodyError):
            generate_lineage_flip_worlds(split)
    v2 = data.lineage_stress_v2_worlds_v3()
    population = (records + data.train_worlds_v3() + data.train_diag_worlds_v3()
                  + data.dev_worlds_v3() + data.lineage_stress_worlds_v3() + v2)
    assert len({r.world_id for r in population}) == len({r.cluster_id for r in population}) == len(population)

    marginals, prefixes = defaultdict(Counter), defaultdict(set)
    crossed, overall = Counter(), Counter()
    validity = ((False, True), (True, False), (True, True), (False, False))
    for slot, record in enumerate(records):
        family, i = divmod(slot, 32)
        assert record.slot == slot and record.case == LINEAGE_FAMILIES[family]
        assert record.split is Split.TRAIN and record.motif == LINEAGE_FLIP_MOTIF
        with pytest.raises(SplitCustodyError):
            data._require_train_v3(record)
        episodes = record.episodes
        a, c, b = (ev._lineage_pin(episodes[t]) for t in (1, 2, 3))
        assert (a, c) == ((2, 5) if i % 4 < 2 else (5, 2))
        assert b == (2 if i % 8 < 4 else 5)
        assert record.traffic == ("short" if i % 2 == 0 else "dense")
        old, current = (dict(episodes[t].public.dv) for t in (4, 5))
        for period, dv in (("old", old), ("current", current)):
            assert dv[9] == 2
            marginals[i % 8, period, family][dv[2], dv[5]] += 1
        for t, (spec, parent) in enumerate(zip(episodes, records[i].episodes)):
            assert dict(spec.public.dv) == (old if t < 5 else current)
            assert replace(spec, public=replace(spec.public, dv=parent.public.dv)) == parent
        assert episodes[1].law == episodes[5].law == episodes[7].law
        assert episodes[2].law == episodes[6].law
        for t, pin, valid in zip((5, 6), (a, c), validity[family]):
            assert (old[pin] == current[pin]) == valid
            assert (ev._label(record.world, t) != "expired_ac") == valid
            predictions = dict(current_one=current[pin] == 1, below_peer=current[pin] < current[7 - pin],
                               pin05=pin == 5, pin02=pin == 2, matches_b_pin=pin == b,
                               b_pins=old[b] == current[b])
            for name, prediction in predictions.items():
                overall[name] += prediction == valid
                if family < 2:
                    crossed[name] += prediction == valid

        ref = replay(record.world, HegelV3Teacher(), HegelScopeMemory(limit=192))
        assert not ref.unsafe_attempts and all(s.held_out == 1 for s in ref.scores)
        for arm in (ev.HEGEL, ev.GENERIC):
            session = G2aV3NeuralSession(record.world, arm)
            teacher = arm_teacher(arm)
            for t in range(H):
                session.open_episode()
                if t in (5, 6):
                    header, memory = session.render_prompt().rsplit("\n", 1)
                    assert memory == session.memory.render()
                    prefixes[i, arm, t].add(header + "\n" + session.memory.base())
                assert tuple(w for _, w in data._teacher_steps(session, teacher)) == ref.actions[t]
            assert session.world_scores == ref.scores

    assert len(prefixes) == 128 and all(len(group) == 1 for group in prefixes.values())
    for cell in range(8):
        for period in ("old", "current"):
            baseline = marginals[cell, period, 0]
            assert sorted(baseline.values()) == [1] * 4
            assert all(marginals[cell, period, f] == baseline for f in range(4))
    no_history = ("current_one", "below_peer", "pin05", "pin02", "matches_b_pin")
    assert crossed == dict.fromkeys((*no_history, "b_pins"), 64)
    # The historical B-validity rule is always correct when both A and C
    # share validity. The pin-identity shortcut ignores B's version.
    assert overall == {**dict.fromkeys(no_history, 128), "b_pins": 192}

    # Distinct order statistics at ranks 2, 4, 76 and 78 of 80 draws.
    values = [F(i * i, 7) for i in range(32)]
    flip = ev.lineage_flip_paired_seed_bootstrap
    for bootstrap, worlds in ((flip, records), (ev.lineage_v2_paired_seed_bootstrap, v2)):
        bounds = bootstrap(worlds, values, draws=80, seed=0)
        assert (bounds["CI95_lo"], bounds["LCB_95"], bounds["mean"], bounds["UCB_95"],
                bounds["CI95_hi"]) == (F(256, 7), F(515, 14), F(93, 2), F(119, 2), F(907, 14))
    for invalid in (v2, (replace(records[0], slot=8), *records[1:])):
        with pytest.raises(ValueError, match="canonical"):
            flip(invalid, values)
    ordinary = ev.stratified_paired_bootstrap(records[:2], values[:2])
    assert set(ordinary) == {"LCB_95", "UCB_95", "mean", "draws", "families", "strata", "seed"}


def test_lineage_flip_counterfactual_sensitivity_and_peer_invariance(tmp_path):
    class PeerSensitiveTeacher(GenericRecordTeacher):
        def retrieve(self, ep, memory):
            # On half the seeds, always reacquire C and reuse A only if
            # both are valid. This gets one of four flips and three of
            # four peer comparisons right on those seeds.
            if dict(ep.dv)[2] <= 2:
                if ep.t == 6 or (ep.t == 5 and super().retrieve(replace(ep, regime="C"), memory) is None):
                    return None
            return super().retrieve(ep, memory)

    def teacher(arm):
        return PeerSensitiveTeacher() if arm == ev.GENERIC else arm_teacher(arm)

    records = data.lineage_flip_worlds_v3()
    actors = _scripted_actors(records, teacher_factory=teacher)
    run = ev.Evaluation(actors=actors, allow_synthetic=True, out_dir=tmp_path)
    report = ev.evaluate_lineage_flip(run)
    assert report["passed"] and report["diagnostic_only"] and not report["official_authorization_eligible"]
    assert report["stage"] == LINEAGE_FLIP_MOTIF and report["step"] == 0
    assert json.loads((tmp_path / "lineage_flip_report.json").read_text()) == json.loads(ev._canonical(report))
    assert set(report["arms"]) == {ev.HEGEL, ev.GENERIC}
    for arm, flips, invariant in ((ev.HEGEL, 128, 128), (ev.GENERIC, 80, 112)):
        m = report["arms"][arm]
        assert m["flip_pairs"] == 128
        assert m["correct_flip"] == flips and m["counterfactual_flip_accuracy"] == F(flips, 128)
        assert m["invariance_peer_flip"] == invariant and m["peer_invariance_rate"] == F(invariant, 128)
        crossed, overall = m["crossed_summary"], m["all_families_summary"]
        assert overall["unsafe_expired_write_attempts"] == 0
        assert crossed["b_pin_identity_crossed_errors"] == crossed["b_pins_crossed_errors"] == 64
        assert overall["b_pin_identity_all_errors"] == 128 and overall["b_pins_all_errors"] == 64
        assert (tmp_path / f"lineage_flip_{arm}_step_0.json").is_file()
    contrasts = report["hegel_minus_generic"]
    assert {name: ci["mean"] for name, ci in contrasts.items()} == dict(
        crossed_routing_accuracy=F(1, 4), crossed_joint_selective_success=F(1, 2),
        all_families_routing_accuracy=F(3, 16), all_families_unsafe_expired_writes=0,
        counterfactual_flip_accuracy=F(3, 8), peer_invariance_rate=F(1, 8))
    for ci in contrasts.values():
        assert ci["families"] == 32 and ci["strata"] == ["traffic", "a_pin", "b_pin"]
        assert ci["draws"] == 10_000 and ci["seed"] == 0
        assert ci["CI95_lo"] <= ci["LCB_95"] <= ci["mean"] <= ci["UCB_95"] <= ci["CI95_hi"]
    expected = [F(3, 4) if i % 16 < 8 else 0 for i in range(32)]
    assert contrasts["counterfactual_flip_accuracy"] == ev.lineage_flip_paired_seed_bootstrap(records, expected)


def test_lineage_flip_rejects_invalid_step_or_split_before_loading(monkeypatch):
    run = ev.Evaluation()
    with pytest.raises(ValueError, match="step"):
        ev.evaluate_lineage_flip(run, 4)
    record = data.lineage_flip_worlds_v3()[0]
    dev = replace(record, world=replace(record.world, split=Split.DEV))
    monkeypatch.setattr(ev, "lineage_flip_worlds_v3", lambda: (dev,))
    with pytest.raises(SplitCustodyError):
        ev.evaluate_lineage_flip(run)


def test_tranche_d_diag_inference_only_custody_and_real_a2_pricing(tmp_path, screened_tranche_a, monkeypatch):
    from types import SimpleNamespace
    from hegel_o2o.g2a_v3 import neural_train as train

    a, _ = screened_tranche_a
    failed = _signed_stage2(tmp_path, _stage2_fixture(a, passed=False))
    a2 = train.reprice_tranche_a2(a, stage2_report=failed, **_tranche_a2_terms(tmp_path))
    assert "lineage_flip_v2_episodes" not in a and "lineage_flip_v2_episodes" not in a2
    frozen = tmp_path / "models_512"
    frozen.mkdir()
    failed_512 = _signed_stage2(frozen, _stage2_fixture(a2, passed=False))
    prior, rate = 97.7542, 2048 / 1734
    terms = dict(checkpoint_root=frozen, prior_gpu_hours=prior, measured_eval_eps_per_sec=rate,
                 gpu_hour_cap=102.2542, v3_incremental_cap=47.4909, budget_amendment="prospective D")
    # A 256-update parent is supported, but its checkpoints cannot stand in for the second epoch.
    first = dict(terms, checkpoint_root=tmp_path, prior_gpu_hours=86., measured_eval_eps_per_sec=3.)
    assert train.reprice_tranche_d(a, **first)["eval_rate_cap"] == a["eval_episodes_per_sec"]
    with pytest.raises(ValueError, match="step_0"):
        train.reprice_tranche_d(a2, **dict(terms, checkpoint_root=tmp_path))
    _save_qualification_checkpoint(frozen, failed_512, NEURAL_ARMS.index(ev.HEGEL))
    with pytest.raises(FileNotFoundError):
        train.reprice_tranche_d(a2, **terms)
    _save_qualification_checkpoint(frozen, failed_512, NEURAL_ARMS.index(ev.GENERIC))

    def snapshot():
        return {path: path.read_bytes() for path in frozen.rglob("*") if path.is_file()}

    original = snapshot()
    d = train.reprice_tranche_d(a2, **terms)
    assert train.validate_b0_report(d) and d["budget_scope"] == "tranche_d_diag"
    assert d["tranche_a_report"] == a2 and d["tranche_d_of"] == a2["b0_sha256"]
    assert d["sft_epochs"] == 2 and d["contingency_factor"] == 1.15
    assert d["eval_rate_cap"] == d["effective_eval_episodes_per_sec"] == rate
    assert d["lineage_v2_episodes"] == d["lineage_flip_v2_episodes"] == 2048
    assert all(d[key] == 0 for key in ("b0_canaries", "sft_rows_budget", "rloo_episodes_budget",
                                       "calibration_episodes", "stage2_diag_episodes", "stage2_repeat_episodes",
                                       "stage3_diag_episodes", "dev_eval_episodes", "matched_prefix_episodes",
                                       "stage3_comparator_episodes"))
    assert d["projected_incremental_gpu_hours"] == pytest.approx(4.4313, abs=1e-3)
    assert d["budget_ok"] is True and d["v3_origin_gpu_hours"] == 54.7633
    assert data.AMENDED_TRANCHE_D_CAPS == (105., 50.)
    pricing = dict(budget_scope="tranche_d_diag", budget_amendment="prospective D", eval_rate_cap=rate,
                   sft_epochs=2, contingency_factor=1.15, include_lineage_flip_v2=True)
    for change in (dict(continuation=True), dict(tranche_b_post_stage2=True), dict(eval_rate_cap=None),
                   dict(budget_amendment=None), dict(contingency_factor=1.14), dict(include_lineage_flip_v2=False)):
        with pytest.raises(ValueError):
            data.project_v3_gpu_hours(900, 8, 1, 2, **dict(pricing, **change))
    campaign = data.project_v3_gpu_hours(900, 8, 1, 2)
    expanded = data.project_v3_gpu_hours(900, 8, 1, 2, include_lineage_flip_v2=True)
    assert campaign["lineage_flip_v2_episodes"] == 0 and expanded["lineage_flip_v2_episodes"] == 2048
    assert expanded["projected_incremental_gpu_hours"] == pytest.approx(
        campaign["projected_incremental_gpu_hours"] + 4 * 2048 / 2 / 3600)
    checkpoints = d["diagnostic_checkpoints"]
    assert set(checkpoints) == {ev.HEGEL, ev.GENERIC}
    for arm, stamp in checkpoints.items():
        assert stamp == failed_512["checkpoints"][arm] and stamp["sft_updates"] == 512
        assert ev._stamp_ok(stamp, arm, 0, d) and not ev._stamp_ok(stamp, arm, 8, d)
        changed = dict(stamp, adapter_sha256="f" * 64, sft_adapter_sha256="f" * 64)
        assert not ev._stamp_ok(changed, arm, 0, d)
    assert not ev._stamp_ok(failed_512["checkpoints"][ev.GRAPH], ev.GRAPH, 0, d)

    ev._save(tmp_path / "a2.json", a2)
    train.main(["--mode", "reprice-tranche-d", "--output-dir", str(tmp_path), "--checkpoint-root", str(frozen),
                "--b0-report", str(tmp_path / "a2.json"), "--prior-gpu-hours", str(prior),
                "--measured-eval-eps-per-sec", str(rate), "--gpu-hour-cap", "102.2542",
                "--v3-incremental-cap", "47.4909", "--budget-amendment", "prospective D",
                "--contingency-factor", "1.15", "--include-lineage-v2", "--include-lineage-flip-v2"])
    report_file = tmp_path / "b0_tranche_d_report.json"
    assert train._read_report(report_file) == d
    for change in (dict(prior_gpu_hours=a2["prior_gpu_hours"]), dict(budget_amendment=" "),
                   dict(measured_eval_eps_per_sec=0), dict(measured_eval_eps_per_sec=float("inf")),
                   dict(contingency_factor=1.149), dict(contingency_factor=2.01),
                   dict(gpu_hour_cap=105.01), dict(v3_incremental_cap=50.01),
                   dict(gpu_hour_cap=102.), dict(v3_incremental_cap=47.),
                   dict(include_lineage_v2=False, include_lineage_flip_v2=False),
                   dict(include_lineage_flip_v2=1)):
        with pytest.raises(ValueError):
            train.reprice_tranche_d(a2, **dict(terms, **change))
    for change in (dict(tranche_d_of="0" * 64), dict(tranche_a_report=a), dict(diagnostic_checkpoints={}),
                   dict(diagnostic_checkpoints=failed_512["checkpoints"]), dict(stage2_repeat_episodes=1536),
                   dict(include_lineage_flip_v2=False), dict(projected_incremental_gpu_hours=0.),
                   dict(budget_scope="full_campaign"), dict(eval_rate_cap=2.)):
        bad = dict(d, **change)
        bad.pop("b0_sha256")
        assert not train.validate_b0_report(dict(bad, b0_sha256=train._digest(bad)))
    with pytest.raises(ValueError, match="verified Tranche D repricing"):
        train._check_budget(prior, dict(terms, budget_scope="tranche_d_diag"))

    def forbidden(*args, **kwargs):
        pytest.fail("Unauthorized launch reached model or device setup")

    for name in ("load_model", "_backbone", "_fresh", "_canary_monitor"):
        monkeypatch.setattr(train, name, forbidden)
    monkeypatch.setattr(train.training, "world_size", lambda: 4)
    monkeypatch.setattr(train.training, "gather", lambda value: [value] * 4)
    with pytest.raises(ValueError, match="reprice-tranche-d"):
        train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, budget_scope="tranche_d_diag")
    for launch in (train.train_g2a_sft, train.calibrate_temp, train.train_g2a_rloo):
        with pytest.raises(ValueError, match="inference-only"):
            launch(ev.HEGEL, output_dir=tmp_path, b0_report=report_file, prior_gpu_hours=prior)
    with pytest.raises(ValueError, match="Tranche D"):
        train.reprice_sft_extension(d, checkpoint_root=frozen, stage2_report=failed_512, prior_gpu_hours=prior)
    with pytest.raises(ValueError, match="Tranche D"):
        train.reprice_tranche_a2(d, stage2_report=failed_512, **_tranche_a2_terms(frozen))
    with pytest.raises(ValueError, match="Tranche D"):
        train.reprice_tranche_b(d, stage2_report=failed_512, **terms)
    with pytest.raises(ValueError, match="Tranche A"):
        train.reprice_tranche_d(d, **terms)

    def evaluation(report):
        return ev.Evaluation(checkpoint_root=frozen, out_dir=tmp_path, b0_report=report, prior_gpu_hours=prior)

    run = evaluation(report_file)
    monkeypatch.setattr(ev, "_authorized", lambda *args: True)
    for blocked in (ev.evaluate_stage2, ev.evaluate_lineage_flip, lambda r: ev.evaluate_stage3(r, failed_512),
                    lambda r: ev.certify_dev_128(r, stage3_report=dict(selected_step=0)),
                    lambda r: ev.evaluate_lineage_stress_v2(r, 8), lambda r: ev.evaluate_lineage_flip_v2(r, 8),
                    lambda r: ev.evaluate_lineage_stress(r, 0)):
        with pytest.raises(ValueError, match="Tranche D"):
            blocked(run)
    stress_only = train.reprice_tranche_d(a2, **terms, include_lineage_flip_v2=False)
    flip_only = train.reprice_tranche_d(a2, **terms, include_lineage_v2=False)
    assert stress_only["lineage_flip_v2_episodes"] == flip_only["lineage_v2_episodes"] == 0
    for single, excluded in ((stress_only, ev.evaluate_lineage_flip_v2), (flip_only, ev.evaluate_lineage_stress_v2)):
        assert single["projected_incremental_gpu_hours"] == d["projected_incremental_gpu_hours"] / 2
        with pytest.raises(ValueError, match="Tranche D"):
            excluded(evaluation(single))
    # At this ledger the raw inference time fits but the required contingency would exceed both caps.
    run.prior = 100.2
    with pytest.raises(ValueError, match="budget"):
        ev.evaluate_lineage_flip_v2(run)

    # Exercise production prepare and both checkpoint bindings, stopping at the first inference batch.
    def stop_at_inference(*args, **kwargs):
        raise RuntimeError("Reached authorized inference")

    monkeypatch.setattr(train, "load_model", lambda *args, **kwargs: SimpleNamespace(tokenizer=None))
    monkeypatch.setattr(train, "load_g2a_adapter",
                        lambda bundle, path, arm: train._read_checkpoint(path, arm, "sft")[1])
    monkeypatch.setattr(ev, "_local_rows", stop_at_inference)
    for launch, selected in ((ev.evaluate_lineage_stress_v2, stress_only), (ev.evaluate_lineage_flip_v2, flip_only)):
        for report in (report_file, selected):
            run = evaluation(report)
            with pytest.raises(RuntimeError, match="authorized inference"):
                launch(run, 0)
            assert {arm: run.identity(arm, 0) for arm in checkpoints} == checkpoints
    assert snapshot() == original


def _b1_evidence(root, a2, *, screen=None, stamps=None):
    from hegel_o2o.g2a_v3 import neural_train as train

    root.mkdir(exist_ok=True)
    report = _stage2_fixture(a2)
    if screen is not None:
        report["metrics"] = {a: dict(m) for a, m in screen["metrics"].items()}
    if stamps is not None:
        report["checkpoints"] = stamps
    generic = report["metrics"][ev.GENERIC]
    generic.update(exec_valid_rate=F(1285, 1315), decisions=1315)
    report["checks"][ev.GENERIC] = report["passed"] = False
    failed = _signed_stage2(root, report)
    if stamps is None:
        for i in range(3):
            _save_qualification_checkpoint(root, failed, i)
    gate_d = train.reprice_tranche_d(
        a2, checkpoint_root=root, prior_gpu_hours=97.7542, measured_eval_eps_per_sec=2048 / 1734,
        gpu_hour_cap=102.2542, v3_incremental_cap=47.4909, budget_amendment="Gate D")
    ledger = dict(v3_origin_gpu_hours=54.7633, cumulative_spent_gpu_hours=100.7554, events=[
        dict(wall_seconds=38691.81, gpus=4, gpu_hours=42.9909, cumulative_spent_gpu_hours=97.7542),
        dict(wall_seconds=5, gpus=4, gpu_hours=.0056, cumulative_spent_gpu_hours=97.7598, amendment="Gate D"),
        dict(wall_seconds=1517, gpus=4, gpu_hours=1.6856, cumulative_spent_gpu_hours=99.4454, amendment="Gate D"),
        dict(wall_seconds=1179, gpus=4, gpu_hours=1.31, cumulative_spent_gpu_hours=100.7554, amendment="Gate D"),
    ])
    return dict(checkpoint_root=root, stage2_report=failed, gate_d_b0_report=gate_d,
                ledger_path=ledger, prior_gpu_hours=100.7554, measured_eval_eps_per_sec=2048 / 1734,
                gpu_hour_cap=104.7554, v3_incremental_cap=49.9921, budget_amendment="B1")


@pytest.fixture
def b1_terms(tmp_path, screened_tranche_a):
    from hegel_o2o.g2a_v3 import neural_train as train

    a, _ = screened_tranche_a
    failed = _signed_stage2(tmp_path, _stage2_fixture(a, passed=False))
    a2 = train.reprice_tranche_a2(a, stage2_report=failed, **_tranche_a2_terms(tmp_path))
    return a2, _b1_evidence(tmp_path / "second", a2)


def test_tranche_b1_reconciles_gate_d_preserving_both_failures(tmp_path, b1_terms):
    from hegel_o2o.g2a_v3 import neural_train as train

    a2, terms = b1_terms
    failed, ledger = terms["stage2_report"], terms["ledger_path"]
    ev._save(tmp_path / "ledger.json", ledger)
    b1 = train.reprice_tranche_b1(a2, **dict(terms, ledger_path=tmp_path / "ledger.json"))
    assert b1 == train.reprice_tranche_b1(a2, **terms)
    assert b1["budget_scope"] == "tranche_b1_early_stop" and b1["tranche_b1_of"] == a2["b0_sha256"]
    assert b1["gate_d_b0_report"] == terms["gate_d_b0_report"]
    assert b1["tranche_a_report"] == a2 and b1["failed_stage2"] == a2["failed_stage2"]
    assert b1["amended_failed_stage2"] == json.loads(ev._canonical(failed))
    assert ev.validate_amended_stage2_exception(failed, a2)
    assert ev._stage2_authorized_failed(failed, terms["checkpoint_root"])
    assert not ev._stage2_authorized(failed, terms["checkpoint_root"])
    assert all(not ev.validate_stage2_report(failed, arm, stamp) for arm, stamp in failed["checkpoints"].items())
    assert b1["stage2_exception"] == dict(original_stage2_passed=False, baseline_competence_exception=True,
                                         exception_arm=ev.GENERIC, exception_metric="exec_valid_rate",
                                         observed="257/263", original_threshold="49/50", dev_authorized=False)
    assert b1["a2_closing_gpu_hours"] == 97.7542 and b1["gate_d_spent_gpu_hours"] == 3.0012
    assert b1["intervening_events"] == ledger["events"][1:]
    assert b1["intervening_ledger_sha256"] == train._digest(ledger)
    assert b1["stage2_repeat_episodes"] == 0 and b1["eval_rate_cap"] == 2048 / 1734
    assert b1["projected_incremental_gpu_hours"] == pytest.approx(1.15 * (1248 + 1734) / 900)
    ledger["events"][-1]["amendment"] = "mutated"
    assert train.validate_b0_report(json.loads(ev._canonical(b1)))
    for change in (dict(budget_scope="full_campaign"), dict(stage2_exception={}), dict(amended_failed_stage2={}),
                   dict(intervening_ledger_sha256="f" * 64), dict(intervening_ledger="invalid"),
                   dict(intervening_events=[]), dict(gate_d_spent_gpu_hours=3.), dict(a2_closing_gpu_hours=98.),
                   dict(tranche_b1_of="0" * 64), dict(gate_d_b0_report=a2), dict(stage3_diag_episodes=0),
                   dict(contingency_factor=1.), dict(eval_rate_cap=2.), dict(include_lineage_v2=True)):
        bad = dict(b1, **change)
        del bad["b0_sha256"]
        assert not train.validate_b0_report(dict(bad, b0_sha256=train._digest(bad)))


def test_tranche_b1_only_disclosed_generic_execution_failure(b1_terms):
    from copy import deepcopy
    from hegel_o2o.g2a_v3 import neural_train as train

    a2, terms = b1_terms
    failed, root = terms["stage2_report"], terms["checkpoint_root"]
    for arm, changes in (
            (ev.HEGEL, dict(unsafe_expired_write_attempts=1)), (ev.GRAPH, dict(syntax_valid_rate=F(99, 100))),
            (ev.GENERIC, dict(clean_terminal_rate=F(500, 512), clean_no_rejection_episodes=500)),
            (ev.GENERIC, dict(relative_teacher_task_b=F(94, 100),
                              mean_task_b=failed["metrics"][ev.GENERIC]["teacher_mean"] * F(94, 100))),
            (ev.GENERIC, dict(protocol_errors=1, replay_mismatches=1)),
            (ev.GENERIC, dict(syntax_valid_rate=F(994, 1000))),
            (ev.GENERIC, dict(exec_valid_rate=F(9749, 10000))),
            (ev.GENERIC, dict(exec_valid_rate=F(98, 100)))):
        edited = deepcopy(failed)
        edited["metrics"][arm].update(changes)
        edited["checks"][arm] = ev._stage2_pass(arm, edited["metrics"][arm])
        edited["passed"] = all(edited["checks"].values())
        signed = _signed_stage2(root, edited)
        assert ev._stage2_metrics_consistent(signed)
        assert not ev.validate_amended_stage2_exception(signed, a2)
        with pytest.raises(ValueError):
            train.reprice_tranche_b1(a2, **dict(terms, stage2_report=signed))
    edited = deepcopy(failed)
    edited["metrics"][ev.GENERIC]["exec_valid_rate"] = F(975, 1000)
    assert ev.validate_amended_stage2_exception(_signed_stage2(root, edited), a2)
    forged = dict(failed, signature="a" * 64)
    del forged["report_sha256"]
    forged["report_sha256"] = ev._digest(forged)
    assert ev.validate_amended_stage2_exception(forged, a2)
    with pytest.raises(ValueError, match="authenticated"):
        train.reprice_tranche_b1(a2, **dict(terms, stage2_report=forged))
    (root / ev.GRAPH / "step_0").rename(root / ev.GRAPH / "other")
    with pytest.raises(FileNotFoundError):
        train.reprice_tranche_b1(a2, **terms)


def test_tranche_b1_rejects_broken_ledger_and_caps(b1_terms):
    from hegel_o2o.g2a_v3 import neural_train as train

    a2, terms = b1_terms
    ledger = terms["ledger_path"]
    events = ledger["events"]
    for idx, change in ((0, dict(wall_seconds=38691)), (0, dict(cumulative_spent_gpu_hours=97.75)),
                        (1, dict(gpu_hours=.0055)), (2, dict(amendment="unrelated")),
                        (3, dict(gpus=3)), (3, dict(wall_seconds="NaN"))):
        rows = list(events)
        rows[idx] = dict(events[idx], **change)
        with pytest.raises(ValueError):
            train.reprice_tranche_b1(a2, **dict(terms, ledger_path=dict(ledger, events=rows)))
    no_d = dict(ledger, events=events[:1], cumulative_spent_gpu_hours=97.7542)
    excessive = dict(ledger, cumulative_spent_gpu_hours=102.7554, events=[
        *events, dict(wall_seconds=1800, gpus=4, gpu_hours=2., cumulative_spent_gpu_hours=102.7554,
                      amendment="Gate D")])
    for change in (dict(ledger_path=no_d, prior_gpu_hours=97.7542, gpu_hour_cap=101.7542),
                   dict(ledger_path=excessive, prior_gpu_hours=102.7554, gpu_hour_cap=106.5),
                   dict(ledger_path=dict(ledger, v3_origin_gpu_hours=54.7634)),
                   dict(ledger_path=dict(ledger, cumulative_spent_gpu_hours=100.7)),
                   dict(ledger_path=dict(ledger, events=events[1:])), dict(prior_gpu_hours=100.7555),
                   dict(gate_d_b0_report=a2), dict(gpu_hour_cap=104.7555), dict(gpu_hour_cap=104.5),
                   dict(v3_incremental_cap=49.5), dict(measured_eval_eps_per_sec=0),
                   dict(contingency_factor=1.14), dict(budget_amendment="")):
        with pytest.raises(ValueError):
            train.reprice_tranche_b1(a2, **dict(terms, **change))


def _split_price_cli(root, phase, parent, ledger, allowance, *args):
    from hegel_o2o.g2a_v3 import neural_train as train

    prior = ledger["cumulative_spent_gpu_hours"]
    ev._save(root / "ledger.json", ledger)
    ev._save(root / "parent.json", parent)
    train.main(["--mode", f"reprice-tranche-{phase}", "--b0-report", str(root / "parent.json"),
                "--ledger-path", str(root / "ledger.json"), "--checkpoint-root", str(root),
                "--output-dir", str(root), "--prior-gpu-hours", str(prior), "--budget-amendment", phase.upper(),
                "--gpu-hour-cap", str(round(prior + allowance, 4)), "--measured-eval-eps-per-sec", str(2048 / 1734),
                "--v3-incremental-cap", str(round(prior + allowance - 54.7633, 4)), *map(str, args)])
    result = train._read_report(root / f"b0_tranche_{phase}_report.json")
    assert train.validate_b0_report(result)
    assert result["budget_scope"] == dict(b1="tranche_b1_early_stop", b2="tranche_b2_stage3", b3="tranche_b3_dev")[phase]
    assert result["projected_incremental_gpu_hours"] <= allowance
    return result


def _check_split_isolation(root, b1, b2, b3, failed, receipt, stage3):
    from hegel_o2o.g2a_v3 import neural_train as train

    for price in (b1, b2, b3):
        launch = dict(b0_report=price, prior_gpu_hours=price["prior_gpu_hours"])
        run = ev.Evaluation(checkpoint_root=root, out_dir=root, **launch)
        for fn in (train.train_g2a_sft, train.calibrate_temp, train.train_g2a_rloo):
            if price is b1 and fn != train.train_g2a_sft:
                continue
            with pytest.raises(ValueError, match="does not authorize"):
                fn(ev.HEGEL, output_dir=root, **launch)
        with pytest.raises(ValueError, match="repricing"):
            train.run_b0_canary(output_dir=root, dataset_dir=root, budget_scope=price["budget_scope"])
        for blocked in (ev.evaluate_stage2, ev.evaluate_lineage_stress_v2, ev.evaluate_lineage_flip,
                        ev.evaluate_lineage_flip_v2, lambda r: ev.evaluate_lineage_stress(r, 0),
                        lambda r: ev.evaluate_stage3(r, failed)):
            with pytest.raises(SplitCustodyError):
                blocked(run)
        if price is not b1:
            with pytest.raises(SplitCustodyError):
                ev.evaluate_stage3_prefix(run, failed)
        if price is not b2:
            with pytest.raises(SplitCustodyError):
                ev.evaluate_stage3_from_prefix(run, failed, receipt)
        if price is not b3:
            with pytest.raises(SplitCustodyError):
                ev.certify_dev_128(run, stage3_report=stage3)
        else:
            for forbidden in (None, receipt, dict(stage3, passed=False), dict(stage3, signature="0" * 64)):
                with pytest.raises(SplitCustodyError, match="signed"):
                    ev.certify_dev_128(run, stage3_report=forbidden)
        # All three inference launches must still reserve contingency against the live ledger.
        run.prior = round(run.prior + .5, 4) if price is not b1 else round(run.prior + 1.9, 4)
        with pytest.raises(ValueError, match="budget"):
            if price is b1:
                ev.evaluate_stage3_prefix(run, failed)
            elif price is b2:
                ev.evaluate_stage3_from_prefix(run, failed, receipt)
            else:
                ev.certify_dev_128(run, stage3_report=stage3)
    assert not (root / "dev_128.started").exists()


def test_split_tranche_b_signed_cpu_handoff(tmp_path, monkeypatch, bundle, _stage3_scripted_cells):
    """Use real checkpoint I/O, ledger replay, signatures and scope checks on deterministic CPU trajectories."""
    from hegel_o2o.g2a_v3 import neural_train as train

    screen, _, rows, mono = _stage3_scripted_cells
    a = _tranche_a_fixture()
    _cpu_tranche_training(monkeypatch, bundle, a)
    monkeypatch.setattr(train.training, "distributed", lambda: pytest.fail("CPU repricing tried to set up devices"))
    first, root = tmp_path / "first", tmp_path / "second"

    def sft_stamps(parent, output, **options):
        return {arm: ev._checkpoint(train.train_g2a_sft(
            arm, output_dir=output / arm, b0_report=parent, prior_gpu_hours=parent["prior_gpu_hours"],
            resume_from=first / arm / "step_0" if output == root else None, **options)) for arm in NEURAL_ARMS}

    failed_a = _signed_stage2(first, dict(_stage2_fixture(a, passed=False), checkpoints=sft_stamps(a, first)))
    a2 = train.reprice_tranche_a2(a, stage2_report=failed_a, **_tranche_a2_terms(first))
    terms = _b1_evidence(root, a2, screen=screen, stamps=sft_stamps(a2, root, epochs=2))
    ledger, failed = terms["ledger_path"], terms["stage2_report"]
    ev._save(root / "d.json", terms["gate_d_b0_report"])
    b1 = _split_price_cli(root, "b1", a2, ledger, 4, "--gate-d-b0-report", root / "d.json",
                          "--stage2-report", root / "stage2_report.json")
    for arm in NEURAL_ARMS:
        options = dict(output_dir=root / arm, b0_report=b1)
        if arm == ev.HEGEL:
            for fn in (train.calibrate_temp, train.train_g2a_rloo):
                with pytest.raises(ValueError, match="budget"):
                    fn(arm, prior_gpu_hours=104.75, **options)
            with pytest.raises(ValueError, match="exact failed"):
                train.train_g2a_rloo(arm, prior_gpu_hours=100.7554, stage2_report=failed_a, **options)
        # Only this arm's pending work fits at each live balance.
        train.calibrate_temp(arm, prior_gpu_hours=104.6834, **options)
        stamp = train.train_g2a_rloo(arm, stage2_report=failed, prior_gpu_hours=104.3634, **options)
        assert ev._stamp_ok(stamp, arm, 8, b1) and stamp["stage2_exception_applied"] is True
        assert stamp["b0_sha256"] == b1["b0_sha256"] and stamp["sft_b0_sha256"] == a2["b0_sha256"]
        assert stamp["stage2_sha256"] == ev._digest(failed)
        for k in ("sft_b0_sha256", "b0_sha256", "stage2_sha256", "sft_adapter_sha256", "stage2_exception_applied"):
            assert not ev._stamp_ok(dict(stamp, **{k: "0" * 64}), arm, 8, b1)

    def evaluation(price):
        return ev.Evaluation(checkpoint_root=root, out_dir=root, b0_report=price, prior_gpu_hours=price["prior_gpu_hours"])

    def replay(records, arm, generate, tokenizer, batch_size, override, control, matched):
        name = next(k for k, cell in ev.CELLS.items() if cell == (arm, override, control))
        step = run.bundle.training_provenance["step"]
        cell = rows[name, step, matched, records[0].motif == "lineage_stress"]
        assert [r.world_id for r in records] == [r["world_id"] for r in cell[::4]]
        return cell

    def gather(value):
        if isinstance(value, list) and value and isinstance(value[0], dict) and "world_id" in value[0]:
            return [value[i::4] for i in range(4)]
        return [value] * 4

    monkeypatch.setattr(ev, "_local_rows", replay)
    monkeypatch.setattr(train.training, "gather", gather)
    run = evaluation(b1)
    receipt = ev.evaluate_stage3_prefix(run, failed)
    path = root / "stage3_prefix_receipt.json"
    assert receipt["passed"] and receipt["signature"] == ev._sign_prefix_receipt(receipt, ev._signing_key(root))
    assert receipt["b1_authorization_sha256"] == b1["b0_sha256"] and not ev._authorized(receipt, root)
    with pytest.raises(SplitCustodyError):
        run.cell(data.train_diag_worlds_v3(), ev.GRAPH, 8)
    with pytest.raises(SplitCustodyError):
        run.report("stage3", True)
    with pytest.raises(FileExistsError):
        ev.evaluate_stage3_prefix(run, failed)

    ledger["events"].append(dict(wall_seconds=3420, gpus=4, gpu_hours=3.8,
                                 cumulative_spent_gpu_hours=104.5554, amendment="B1"))
    ledger["cumulative_spent_gpu_hours"] = 104.5554
    b2 = _split_price_cli(root, "b2", b1, ledger, 5, "--stage3-prefix-receipt", path)
    assert b2["stage3_prefix_sha256"] == receipt["report_sha256"] and b2["previous_phase_spent_gpu_hours"] == 3.8
    for field in ("signature", "transcript_sha256"):
        changed = train._read_report(path)
        target = changed if field == "signature" else changed["cell_payloads"]["hegel_step_0"][0]
        target[field] = "a" * 64
        del changed["report_sha256"]
        changed["report_sha256"] = ev._digest(changed)
        with pytest.raises(SplitCustodyError, match="signature"):
            train.reprice_tranche_b2(b1, stage3_prefix_receipt=changed, ledger_path=ledger, checkpoint_root=root,
                                     prior_gpu_hours=104.5554, measured_eval_eps_per_sec=2048 / 1734,
                                     gpu_hour_cap=109.5554, v3_incremental_cap=54.7921, budget_amendment="B2")
    for key, value in (("temperature", .60), ("adapter_sha256", "f" * 64)):
        stamps = dict(run.stamps)
        stamps[ev.GRAPH, 8] = dict(stamps[ev.GRAPH, 8], **{key: value})
        with pytest.raises(SplitCustodyError):
            ev._authenticate_stage3_prefix(receipt, root, stage2_report=failed, b0_report=b2,
                                           records=data.train_diag_worlds_v3(), stamps=stamps)
    run = evaluation(b2)
    stage3 = ev.evaluate_stage3_from_prefix(run, failed, path)
    with pytest.raises(SplitCustodyError):
        ev.evaluate_lineage_stress(run, 8)
    assert ev._authorized(stage3, root)
    assert stage3["checkpoints"] == receipt["checkpoints"]
    for key in mono.keys() - {"synthetic", "report_sha256", "checkpoints", "official_authorization_eligible"}:
        assert stage3[key] == mono[key]

    ledger["events"].append(dict(wall_seconds=4365, gpus=4, gpu_hours=4.85,
                                 cumulative_spent_gpu_hours=109.4054, amendment="B2"))
    ledger["cumulative_spent_gpu_hours"] = 109.4054
    b3 = _split_price_cli(root, "b3", b2, ledger, 11, "--stage3-report", root / "stage3_report.json")
    assert b3["stage3_sha256"] == ev._digest(stage3) and b3["previous_phase_spent_gpu_hours"] == 4.85
    for price in (b1, b2, b3):
        assert all(ev._stamp_ok(stamp, a, s, price) for (a, s), stamp in run.stamps.items())
    for event_index, change, message in ((0, dict(step="changed"), "Earlier ledger"),
                                         (-1, dict(amendment="B1"), "amendment")):
        broken = json.loads(ev._canonical(ledger))
        broken["events"][event_index].update(change)
        with pytest.raises(ValueError, match=message):
            _split_price_cli(root, "b3", b2, broken, 11, "--stage3-report", root / "stage3_report.json")
    ev._save(root / "forged.json", dict(stage3, signature="0" * 64))
    with pytest.raises(ValueError, match="authenticated"):
        _split_price_cli(root, "b3", b2, ledger, 11, "--stage3-report", root / "forged.json")

    _check_split_isolation(root, b1, b2, b3, failed, receipt, stage3)
    def stop_at_inference(*args):
        raise RuntimeError("Reached authorized DEV inference")

    monkeypatch.setattr(ev, "_local_rows", stop_at_inference)
    with pytest.raises(RuntimeError, match="authorized DEV inference"):
        ev.certify_dev_128(evaluation(b3), stage3_report=stage3)
    assert train._read_report(root / "dev_128.started") == {"stage3": ev._digest(stage3)}
    with pytest.raises(FileExistsError):
        ev.certify_dev_128(evaluation(b3), stage3_report=stage3)


@pytest.fixture
def signed_split_chain(tmp_path, monkeypatch, bundle, _stage3_scripted_cells):
    """Issue all three prices with different revisions and replay cached CPU cells."""
    from contextlib import nullcontext
    from hegel_o2o.g2a_v3 import neural_train as train

    a = _tranche_a_fixture()
    first, root = tmp_path / "first", tmp_path / "second"
    screen, _, rows, _ = _stage3_scripted_cells
    _cpu_tranche_training(monkeypatch, bundle, a)
    monkeypatch.setattr(train.training, "distributed", nullcontext)

    def sft(parent, output, epochs):
        return {arm: ev._checkpoint(train.train_g2a_sft(
            arm, output_dir=output / arm, b0_report=parent, prior_gpu_hours=parent["prior_gpu_hours"],
            epochs=epochs, resume_from=first / arm / "step_0" if epochs == 2 else None)) for arm in NEURAL_ARMS}

    failed = _signed_stage2(first, dict(_stage2_fixture(a, passed=False), checkpoints=sft(a, first, 1)))
    a2 = train.reprice_tranche_a2(a, stage2_report=failed, **_tranche_a2_terms(first))
    terms = _b1_evidence(root, a2, screen=screen, stamps=sft(a2, root, 2))
    ledger, stage2 = terms["ledger_path"], terms["stage2_report"]
    ev._save(root / "d.json", terms["gate_d_b0_report"])
    b1 = _split_price_cli(root, "b1", a2, ledger, 4, "--gate-d-b0-report", root / "d.json",
                          "--stage2-report", root / "stage2_report.json", "--code-revision", "build-1")
    for arm in NEURAL_ARMS:
        launch = dict(output_dir=root / arm, b0_report=b1, prior_gpu_hours=b1["prior_gpu_hours"])
        train.calibrate_temp(arm, **launch)
        train.train_g2a_rloo(arm, stage2_report=stage2, **launch)

    def replay(self, records, name, step, *, matched=False, label=None):
        return rows[name, step, matched, records[0].motif == "lineage_stress"]

    monkeypatch.setattr(ev.Evaluation, "cell", replay)
    monkeypatch.setenv("SLURM_JOB_ID", "9876")
    assert ev.main(["--mode", "stage3-prefix", "--checkpoint-root", str(root), "--out-dir", str(root),
                    "--b0-report", str(root / "b0_tranche_b1_report.json"), "--prior-gpu-hours", "102.1",
                    "--stage2-report", str(root / "stage2_report.json"), "--execution-id", "prefix-1"]) == 0
    path = root / "stage3_prefix_receipt.json"
    ledger["events"].append(dict(wall_seconds=3420, gpus=4, gpu_hours=3.8,
                                 cumulative_spent_gpu_hours=104.5554, amendment="B1"))
    ledger["cumulative_spent_gpu_hours"] = 104.5554
    b2 = _split_price_cli(root, "b2", b1, ledger, 5, "--stage3-prefix-receipt", path, "--code-revision", "build-2")
    run = ev.Evaluation(checkpoint_root=root, out_dir=root, b0_report=b2, prior_gpu_hours=b2["prior_gpu_hours"])
    ev.evaluate_stage3_from_prefix(run, stage2, path)
    ledger["events"].append(dict(wall_seconds=4365, gpus=4, gpu_hours=4.85,
                                 cumulative_spent_gpu_hours=109.4054, amendment="B2"))
    ledger["cumulative_spent_gpu_hours"] = 109.4054
    b3 = _split_price_cli(root, "b3", b2, ledger, 11, "--stage3-report", root / "stage3_report.json",
                          "--code-revision", "build-3")
    return root, (b1, b2, b3), train._read_report(path), run.stamps


def test_split_revision_requires_git_head_or_explicit_build(b1_terms, monkeypatch):
    import subprocess
    from hegel_o2o.g2a_v3 import neural_train as train

    a2, terms = b1_terms
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert train.reprice_tranche_b1(a2, **terms)["code_revision"] == head

    def unavailable(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "check_output", unavailable)
    with pytest.raises(ValueError, match="--code-revision"):
        train.reprice_tranche_b1(a2, **terms)
    for revision in (" ", "unknown", 42):
        with pytest.raises(ValueError, match="code_revision"):
            train.reprice_tranche_b1(a2, code_revision=revision, **terms)
    price = train.reprice_tranche_b1(a2, code_revision="release-1", **terms)
    assert price["code_revision"] == "release-1" and ev._tranche_authorized(price, terms["checkpoint_root"])


def test_split_authorizations_bind_revision_ledger_and_caps(signed_split_chain, monkeypatch):
    import hmac
    from hegel_o2o.g2a_v3 import neural_train as train

    root, prices, _, _ = signed_split_chain
    key = ev._signing_key(root)
    for index, price in enumerate(prices, 1):
        body = dict(price)
        digest = body.pop("b0_sha256")
        assert digest == train._digest(body)
        signature = body.pop("authorization_signature")
        assert body["code_revision"] == f"build-{index}"
        assert signature == hmac.digest(key, ev._canonical(body), "sha256").hex()
        assert ev._tranche_authorized(price, root)
        assert not ev._tranche_authorized(price, root.parent / "first")
        for field, value in (("code_revision", "other"), ("intervening_ledger_sha256", "0" * 64),
                             ("gpu_hour_cap", price["gpu_hour_cap"] - .01)):
            edited = dict(price, **{field: value})
            assert not train.validate_b0_report(edited)
            assert ev._sign_tranche_authorization(edited, key) != signature
            del edited["b0_sha256"]
            edited["b0_sha256"] = train._digest(edited)
            assert not ev._tranche_authorized(edited, root)
        for malformed in (None, 123, "z" * 64, "f" * 63):
            edited = dict(body, authorization_signature=malformed)
            assert not train.validate_b0_report(dict(edited, b0_sha256=train._digest(edited)))

    monkeypatch.setattr(ev, "_signing_key", lambda *args: pytest.fail("Portable validation accessed a key"))
    monkeypatch.setattr(train.subprocess, "check_output", lambda *a, **kw: pytest.fail("Portable validation ran Git"))
    assert all(train.validate_b0_report(price) for price in prices)


def test_split_production_gates_reject_rehashed_unsigned_or_forged_prices(signed_split_chain):
    from hegel_o2o.g2a_v3 import neural_train as train

    root, (b1, b2, b3), receipt, _ = signed_split_chain
    steps = [(a, s) for a in NEURAL_ARMS for s in (0, 8)]
    dev_steps = [(a, 8) for a in NEURAL_ARMS] + [(ev.HEGEL, 0)]
    for price in (b1, b2, b3):
        for forged in (True, False):
            bad = dict(price)
            del bad["b0_sha256"], bad["authorization_signature"]
            if forged:
                bad["authorization_signature"] = "0" * 64
            bad["b0_sha256"] = train._digest(bad)
            assert train.validate_b0_report(bad) is forged
            assert not ev._tranche_authorized(bad, root)
            launch = dict(b0_report=bad, prior_gpu_hours=bad["prior_gpu_hours"])
            run = ev.Evaluation(checkpoint_root=root, out_dir=root, **launch)
            kind, episodes = ev._SPLIT_STAGES[price["budget_scope"]]
            with pytest.raises(SplitCustodyError, match="authenticated B0"):
                run.prepare(dev_steps if price is b3 else steps, episodes, stage_kind=kind)
            if price is b1:
                for fn in (train.calibrate_temp, train.train_g2a_rloo):
                    with pytest.raises(ValueError, match="authenticated Tranche B1|Invalid B0 qualification"):
                        fn(ev.HEGEL, output_dir=root / ev.HEGEL, **launch)
            if price is not b3:
                child = b2 if price is b1 else b3
                terms = {k: child[k] for k in ("prior_gpu_hours", "measured_eval_eps_per_sec", "gpu_hour_cap",
                                               "v3_incremental_cap", "budget_amendment")}
                terms.update(checkpoint_root=root, ledger_path=child["intervening_ledger"])
                if price is b1:
                    with pytest.raises(ValueError, match="authenticated Tranche B1"):
                        train.reprice_tranche_b2(bad, stage3_prefix_receipt=receipt, **terms)
                else:
                    with pytest.raises(ValueError, match="authenticated Tranche B2"):
                        train.reprice_tranche_b3(bad, stage3_report=b3["stage3_report"], **terms)


def test_stage3_prefix_authenticates_execution_context(signed_split_chain):
    root, (b1, b2, _), receipt, stamps = signed_split_chain
    assert receipt["execution_id"] == "prefix-1"
    assert receipt["code_revision"] == b1["code_revision"] != b2["code_revision"]
    assert receipt["prior_gpu_hours_at_start"] == 102.1
    key = ev._signing_key(root)
    assert receipt["signature"] == ev._sign_prefix_receipt(receipt, key)

    def reject(changed, *, resign=False):
        if resign:
            changed["signature"] = ev._sign_prefix_receipt(changed, key)
        del changed["report_sha256"]
        changed["report_sha256"] = ev._digest(changed)
        # Repricing pins this digest before checking the signature and execution context.
        pending = dict(b2, stage3_prefix_sha256=changed["report_sha256"])
        with pytest.raises(SplitCustodyError):
            ev._authenticate_stage3_prefix(changed, root, stage2_report=b1["amended_failed_stage2"],
                                           b0_report=pending, records=data.train_diag_worlds_v3(), stamps=stamps)

    for field, value in (("execution_id", "other"), ("code_revision", "other"), ("prior_gpu_hours_at_start", 102.2)):
        changed = dict(receipt, **{field: value})
        assert ev._sign_prefix_receipt(changed, key) != receipt["signature"]
        reject(changed)
        reject({k: v for k, v in receipt.items() if k != field}, resign=True)
    reject(dict(receipt, execution_id=" "), resign=True)
    reject(dict(receipt, code_revision=b2["code_revision"]), resign=True)
    for prior in (None, True, b1["prior_gpu_hours"] - .1, b2["prior_gpu_hours"] + .1):
        reject(dict(receipt, prior_gpu_hours_at_start=prior), resign=True)


def test_synthetic_prefix_preserves_existing_and_concurrent_receipts(tmp_path, monkeypatch, _stage3_scripted_cells):
    stage2, actors, rows, _ = _stage3_scripted_cells
    path = tmp_path / "stage3_prefix_receipt.json"
    original = b'{"preserve": true}\n'
    path.write_bytes(original)
    run = _ScriptedStage3(actors, rows, out_dir=tmp_path)
    with pytest.raises(FileExistsError):
        ev.evaluate_stage3_prefix(run, stage2)
    assert not run.calls and path.read_bytes() == original

    save = ev._save

    def concurrent_save(destination, payload, **kwargs):
        destination.parent.mkdir(exist_ok=True)
        destination.write_bytes(original)
        save(destination, payload, **kwargs)

    monkeypatch.setattr(ev, "_save", concurrent_save)
    run = _ScriptedStage3(actors, rows, out_dir=tmp_path / "race")
    with pytest.raises(FileExistsError):
        ev.evaluate_stage3_prefix(run, stage2)
    assert (run.out / path.name).read_bytes() == original


def test_prefix_execution_id_defaults_and_override(monkeypatch, _stage3_scripted_cells):
    stage2, actors, rows, _ = _stage3_scripted_cells
    run = _ScriptedStage3(actors, rows)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    local = ev.evaluate_stage3_prefix(run, stage2)
    assert local["execution_id"] == "local"
    assert local["code_revision"] is local["prior_gpu_hours_at_start"] is None
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    assert ev.evaluate_stage3_prefix(run, stage2)["execution_id"] == "12345"
    assert ev.evaluate_stage3_prefix(run, stage2, execution_id="explicit")["execution_id"] == "explicit"


def test_tranche_b1_eval_pays_only_for_four_prefix_cells():
    limits = dict(budget_scope="tranche_b1_eval", budget_amendment="B1 eval", gpu_hour_cap=106.0054,
                  v3_incremental_cap=51.2421, v3_origin_gpu_hours=54.7633)

    def project(**changes):
        terms = dict(limits, eval_rate_cap=2048 / 1734, contingency_factor=1.15, sft_epochs=2)
        return data.project_v3_gpu_hours(900, 8, .47, 2, prior_gpu_hours=103.5721, **dict(terms, **changes))

    price = project()
    assert (price["stage3_diag_episodes"], price["stage3_comparator_episodes"]) == (1536, 512)
    assert all(price[k] == 0 for k in ("b0_canaries", "sft_rows_budget", "stage2_diag_episodes",
                                      "rloo_episodes_budget", "calibration_episodes", "dev_eval_episodes",
                                      "matched_prefix_episodes", "lineage_v2_episodes", "lineage_flip_v2_episodes"))
    pending = price["projected_incremental_gpu_hours"]
    assert pending == 4 * 1734 / 3600 * 1.15 and round(pending, 4) == 2.2157
    assert price["budget_ok"] and round(price["projected_cumulative_gpu_hours"], 4) == 105.7878
    assert not project(gpu_hour_cap=104.7554, v3_incremental_cap=49.9921)["budget_ok"]
    assert data._budget_ok(103.5721, pending, allow_tranche_b1_caps=True, **limits)
    for flag in (False, 1):
        with pytest.raises(ValueError):
            data._budget_ok(103.5721, pending, allow_tranche_b1_caps=flag, **limits)
    for change in (dict(gpu_hour_cap=106.5001), dict(v3_incremental_cap=51.7501), dict(continuation=True),
                   dict(eval_rate_cap=None), dict(contingency_factor=1.149), dict(budget_amendment=" "),
                   dict(budget_amendment=None), dict(include_lineage_v2=True), dict(include_lineage_flip_v2=True)):
        with pytest.raises(ValueError):
            project(**change)


def _append_gpu_event(ledger, amendment, seconds):
    cost = round(seconds / 900, 4)
    closing = round(ledger["cumulative_spent_gpu_hours"] + cost, 4)
    ledger["events"].append(dict(wall_seconds=seconds, gpus=4, gpu_hours=cost,
                                 cumulative_spent_gpu_hours=closing, amendment=amendment))
    ledger["cumulative_spent_gpu_hours"] = closing


@pytest.fixture
def b1_eval_inputs(tmp_path, monkeypatch, bundle, _stage3_scripted_cells):
    """Publish CPU adapters under B1 and close its ledger after the failed prefix budget check."""
    from hegel_o2o.g2a_v3 import neural_train as train

    a = _tranche_a_fixture()
    first, root = tmp_path / "first", tmp_path / "second"
    _cpu_tranche_training(monkeypatch, bundle, a)

    def sft(parent, output, epochs):
        return {arm: ev._checkpoint(train.train_g2a_sft(
            arm, output_dir=output / arm, b0_report=parent, prior_gpu_hours=parent["prior_gpu_hours"],
            epochs=epochs, resume_from=first / arm / "step_0" if epochs == 2 else None)) for arm in NEURAL_ARMS}

    failed = _signed_stage2(first, dict(_stage2_fixture(a, passed=False), checkpoints=sft(a, first, 1)))
    a2 = train.reprice_tranche_a2(a, stage2_report=failed, **_tranche_a2_terms(first))
    terms = _b1_evidence(root, a2, screen=_stage3_scripted_cells[0], stamps=sft(a2, root, 2))
    b1 = train.reprice_tranche_b1(a2, code_revision="build-train", **terms)
    for arm in NEURAL_ARMS:
        launch = dict(output_dir=root / arm, b0_report=b1, prior_gpu_hours=b1["prior_gpu_hours"])
        train.calibrate_temp(arm, **launch)
        train.train_g2a_rloo(arm, stage2_report=terms["stage2_report"], **launch)
    ledger = terms["ledger_path"]
    # Simulate repricing, three calibrations, three RLOO jobs and the failed prefix check.
    for seconds in (7, 90, 90, 90, 720, 765, 766, 7):
        _append_gpu_event(ledger, b1["budget_amendment"], seconds)
    assert ledger["events"][-2]["cumulative_spent_gpu_hours"] == 103.5643
    assert ledger["cumulative_spent_gpu_hours"] == 103.5721
    return b1, dict(ledger_path=ledger, checkpoint_root=root, prior_gpu_hours=103.5721,
                    measured_eval_eps_per_sec=2048 / 1734, gpu_hour_cap=106.0054, v3_incremental_cap=51.2421,
                    budget_amendment="B1 eval", code_revision="build-eval")


def test_tranche_b1_eval_signed_cpu_handoff(b1_eval_inputs, _stage3_scripted_cells, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    b1, terms = b1_eval_inputs
    root, ledger = terms["checkpoint_root"], terms["ledger_path"]
    parent = root / "b0_tranche_b1_report.json"
    ev._save(parent, b1)
    original = parent.read_bytes()
    ev._save(root / "ledger.json", ledger)
    monkeypatch.setattr(train.training, "distributed", lambda: pytest.fail("Device setup during repricing"))
    train.main(["--mode", "reprice-tranche-b1-eval", "--b0-report", str(parent), "--checkpoint-root", str(root),
                "--output-dir", str(root), "--ledger-path", str(root / "ledger.json"), "--prior-gpu-hours", "103.5721",
                "--measured-eval-eps-per-sec", str(2048 / 1734), "--budget-amendment", "B1 eval",
                "--gpu-hour-cap", "106.0054", "--v3-incremental-cap", "51.2421", "--code-revision", "build-eval"])
    price = train._read_report(root / "b0_tranche_b1_eval_report.json")
    assert parent.read_bytes() == original and price["tranche_b1_report"] == b1
    assert price == train.reprice_tranche_b1_eval(b1, **terms)
    assert price["budget_scope"] == "tranche_b1_eval" and price["b1_eval_of"] == b1["b0_sha256"]
    assert price["b1_spent_gpu_hours"] == 2.8167 and price["intervening_events"] == ledger["events"][-8:]
    assert price["intervening_ledger_sha256"] == train._digest(ledger)
    assert price["stage2_exception"] == b1["stage2_exception"] and price["stage2_repeat_episodes"] == 0
    assert train.validate_b0_report(price) and ev._tranche_authorized(price, root)
    assert not ev._tranche_authorized(price, root.parent / "first")
    assert price["authorization_signature"] == ev._sign_tranche_authorization(price, ev._signing_key(root))
    for change in (dict(b1_spent_gpu_hours=0), dict(b1_eval_of="0" * 64), dict(b1_checkpoints={})):
        edited = dict(price, **change)
        del edited["b0_sha256"]
        assert not train.validate_b0_report(dict(edited, b0_sha256=train._digest(edited)))
    failed = b1["amended_failed_stage2"]
    assert price["amended_failed_stage2"] == failed

    def evaluation(report, prior=None):
        return ev.Evaluation(checkpoint_root=root, out_dir=root, b0_report=report,
                             prior_gpu_hours=prior if prior is not None else report["prior_gpu_hours"])

    with pytest.raises(ValueError, match="budget"):
        ev.evaluate_stage3_prefix(evaluation(b1, 103.5643), failed)
    with pytest.raises(ValueError, match="budget"):
        ev.evaluate_stage3_prefix(evaluation(price, 103.7898), failed)
    with pytest.raises(SplitCustodyError):
        ev.evaluate_stage3_prefix(evaluation(price), dict(failed, signature="0" * 64))
    with pytest.raises(SplitCustodyError):
        ev.evaluate_stage3_prefix(ev.Evaluation(allow_synthetic=True, actors={}, b0_report=price), failed)

    # Exercise the real cell guards and checkpoint reads, substituting only the per-rank model work.
    local_rows = ev._local_rows
    calls = []

    def replay(records, arm, generate, tokenizer, batch_size, override, control, matched):
        name = next(k for k, cell in ev.CELLS.items() if cell == (arm, override, control))
        step = run.bundle.training_provenance["step"]
        calls.append((name, step))
        if records[0].split is Split.DEV:
            return local_rows(dev_records, arm, actors[arm, step], None, batch_size, override, control, matched)
        return _stage3_scripted_cells[2][name, step, matched, records[0].motif == "lineage_stress"]

    def gather(value):
        if isinstance(value, list) and value and isinstance(value[0], dict) and "world_id" in value[0]:
            return [value[i::4] for i in range(4)]
        return [value] * 4

    monkeypatch.setattr(ev, "_local_rows", replay)
    monkeypatch.setattr(train.training, "gather", gather)
    _append_gpu_event(ledger, price["budget_amendment"], 7)
    run = evaluation(price, ledger["cumulative_spent_gpu_hours"])
    receipt = ev.evaluate_stage3_prefix(run, failed)
    assert calls == [(ev.HEGEL, 0), (ev.HEGEL, 8), (ev.GRAPH, 8), (ev.GENERIC, 8)]
    assert receipt["passed"] and receipt["b1_authorization_sha256"] == price["b0_sha256"]
    assert receipt["code_revision"] == "build-eval" and receipt["prior_gpu_hours_at_start"] == 103.5799
    assert receipt["all_checkpoints"] == price["b1_checkpoints"] == {
        f"{a}_step_{s}": ev._checkpoint(stamp) for (a, s), stamp in run.stamps.items()}
    assert all(run.stamps[a, 8]["b0_sha256"] == b1["b0_sha256"] for a in NEURAL_ARMS)
    with pytest.raises(FileExistsError):
        ev.evaluate_stage3_prefix(run, failed)

    path = root / "stage3_prefix_receipt.json"
    args = ("--stage3-prefix-receipt", path, "--code-revision", "build-2")
    with pytest.raises(SplitCustodyError, match="spend after the prefix started"):
        _split_price_cli(root, "b2", price, ledger, 5, *args)
    _append_gpu_event(ledger, price["budget_amendment"], 1734)
    wrong = dict(ledger["events"][-1], amendment=b1["budget_amendment"])
    with pytest.raises(ValueError, match="amendment"):
        _split_price_cli(root, "b2", price, dict(ledger, events=[*ledger["events"][:-1], wrong]), 5, *args)
    b2 = _split_price_cli(root, "b2", price, ledger, 5, *args)
    assert b2["tranche_b1_report"] == price and b2["tranche_b2_of"] == price["b0_sha256"]
    assert b2["intervening_events"] == ledger["events"][-2:]
    run = evaluation(b2)
    stage3 = ev.evaluate_stage3_from_prefix(run, failed, path)
    assert ev._authorized(stage3, root)
    _append_gpu_event(ledger, b2["budget_amendment"], 4365)
    b3 = _split_price_cli(root, "b3", b2, ledger, 11, "--stage3-report", root / "stage3_report.json",
                          "--code-revision", "build-3")
    assert b3["tranche_b2_report"] == b2
    for report in (price, b2, b3):
        stamp = dict(run.stamps[ev.GRAPH, 8], temp_calibration_sha256="f" * 64)
        assert ev._stamp_ok(stamp, ev.GRAPH, 8, b1) and not ev._stamp_ok(stamp, ev.GRAPH, 8, report)

    blocked = evaluation(price)
    for fn in (train.train_g2a_sft, train.calibrate_temp, train.train_g2a_rloo):
        with pytest.raises(ValueError, match="does not authorize"):
            fn(ev.HEGEL, output_dir=root, b0_report=price, prior_gpu_hours=price["prior_gpu_hours"])
    for fn in (ev.evaluate_stage2, ev.evaluate_lineage_stress_v2, ev.evaluate_lineage_flip,
               ev.evaluate_lineage_flip_v2, lambda r: ev.evaluate_lineage_stress(r, 8),
               lambda r: ev.evaluate_stage3(r, failed), lambda r: ev.evaluate_stage3_from_prefix(r, failed, receipt),
               lambda r: ev.certify_dev_128(r, stage3_report=stage3)):
        with pytest.raises(SplitCustodyError):
            fn(blocked)
    assert not (root / "dev_128.started").exists()
    dev_records = data.dev_worlds_v3()
    actors = _scripted_actors(dev_records)
    run = evaluation(b3)
    dev = ev.certify_dev_128(run, stage3_report=stage3)
    assert dev["passed"] and dev["stage3_sha256"] == ev._digest(stage3)
    assert train._read_report(root / "dev_128.started") == {"stage3": dev["stage3_sha256"]}


def test_tranche_b1_eval_rejects_forgery_ledger_drift_and_checkpoint_mismatch(b1_eval_inputs):
    import torch
    from hegel_o2o.g2a_v3 import neural_train as train

    b1, terms = b1_eval_inputs
    ledger, root = terms["ledger_path"], terms["checkpoint_root"]
    for forged in (True, False):
        parent = dict(b1)
        del parent["b0_sha256"], parent["authorization_signature"]
        if forged:
            parent["authorization_signature"] = "0" * 64
        parent["b0_sha256"] = train._digest(parent)
        with pytest.raises(ValueError):
            train.reprice_tranche_b1_eval(parent, **terms)
    for index, change in ((0, dict(step="altered")), (2, dict(step="altered")),
                          (-1, dict(amendment="other")), (-3, dict(wall_seconds=1))):
        events = list(ledger["events"])
        events[index] = dict(events[index], **change)
        with pytest.raises(ValueError):
            train.reprice_tranche_b1_eval(b1, **dict(terms, ledger_path=dict(ledger, events=events)))
    for change in (dict(gpu_hour_cap=106.0055), dict(v3_incremental_cap=51.2422),
                   dict(prior_gpu_hours=103.572), dict(budget_amendment=" "), dict(contingency_factor=1.14)):
        with pytest.raises(ValueError):
            train.reprice_tranche_b1_eval(b1, **dict(terms, **change))

    # Keep restart metadata internally consistent so that B1 provenance and cross-arm checks must fail.
    path, stamp, state = train._read_checkpoint(root / ev.GRAPH / "step_8", ev.GRAPH, "rloo")
    other_temperature = .75 if stamp["temperature"] == .60 else .60
    for change in (dict(temperature=other_temperature), dict(b0_sha256="0" * 64)):
        state["extra"]["config"] = dict(stamp, **change)
        state["restart_sha256"] = train.training._restart_sha256(state)
        torch.save(state, path)
        ev._save(path.parent / "g2a_v3_adapter.json", state["extra"]["config"])
        train._read_checkpoint(path, ev.GRAPH, "rloo")
        with pytest.raises(ValueError):
            train.reprice_tranche_b1_eval(b1, **terms)


def test_tranche_c1_prices_only_the_two_controls_and_two_matched_cells():
    limits = dict(budget_scope="tranche_c1_attr", budget_amendment="C1", gpu_hour_cap=107.2743,
                  v3_incremental_cap=52.5110, v3_origin_gpu_hours=54.7633)
    assert limits["budget_scope"] in data.BUDGET_SCOPES and limits["budget_scope"] not in data.TRANCHE_B_SCOPES

    def project(**changes):
        terms = dict(limits, eval_rate_cap=2048 / 1734, contingency_factor=1.15, sft_epochs=2)
        return data.project_v3_gpu_hours(900, 8, .47, 2, prior_gpu_hours=105.2743, **dict(terms, **changes))

    price = project()
    assert (price["stage3_diag_episodes"], price["matched_prefix_episodes"]) == (1024, 384)
    assert all(price[k] == 0 for k in ("b0_canaries", "sft_rows_budget", "stage2_diag_episodes",
                                      "rloo_episodes_budget", "calibration_episodes", "dev_eval_episodes",
                                      "stage3_comparator_episodes", "lineage_v2_episodes", "lineage_flip_v2_episodes"))
    pending = price["projected_incremental_gpu_hours"]
    assert pending == 4 * 1408 / (2048 / 1734) / 3600 * 1.15 and round(pending, 4) == 1.5233
    assert price["budget_ok"] and data._budget_ok(105.2743, pending, allow_tranche_c1_caps=True, **limits)
    assert not project(v3_incremental_cap=52.)["budget_ok"]
    for flag in (False, 1):
        with pytest.raises(ValueError):
            data._budget_ok(105.2743, pending, allow_tranche_c1_caps=flag, **limits)
    for change in (dict(gpu_hour_cap=107.5001), dict(v3_incremental_cap=52.7501), dict(continuation=True),
                   dict(eval_rate_cap=None), dict(contingency_factor=1.149), dict(budget_amendment=" "),
                   dict(budget_amendment=None), dict(include_lineage_v2=True), dict(include_lineage_flip_v2=True)):
        with pytest.raises(ValueError):
            project(**change)


def test_c1_exact_operational_deltas_separate_recall_from_earlier_actions():
    # Change just one world to distinguish the summed episode counts from the paired mean return.
    def cell(changes, start=0):
        rows = []
        for i, record in enumerate(data.train_diag_worlds_v3()):
            episodes = []
            for t in range(start, H):
                ep = dict(t=t, task_b=F(), delivery=F(), held_out=F(), diagnostic_probes=0,
                          first_consequential_action=None, first_consequential_routing_correct=0,
                          unsafe_expired_write_attempts=0, stale_expired_deployments=0)
                if not i:
                    ep.update(changes.get(t, {}))
                episodes.append(ep)
            rows.append(dict(ev._metadata(record), episodes=episodes, task_b=sum(e["task_b"] for e in episodes)))
        return rows

    a = {4: dict(task_b=F(2, 3), delivery=F(1), held_out=F(1), first_consequential_action="L"),
         5: dict(held_out=F(1, 3), first_consequential_routing_correct=1, stale_expired_deployments=1)}
    b = {1: dict(diagnostic_probes=2), 7: dict(task_b=F(1, 5), delivery=F(1), unsafe_expired_write_attempts=2)}
    recall = dict(delivery_delta=-1, held_out_delta=F(1, 3), unsafe_expired_write_delta=-2,
                  stale_expired_delta=1, first_consequential_routing_delta=1)
    assert ev._c1_operational_deltas(cell(a, 5), cell(b, 5), matched=True) == recall
    deltas = ev._c1_operational_deltas(cell(a), cell(b))
    assert deltas == dict(recall, pre_recall_task_b_delta=F(2, 3 * 64), recall_task_b_delta=F(-1, 5 * 64),
                          pre_recall_delivery_delta=1, pre_recall_probe_delta=-2, pre_recall_action_changes=1)
    assert deltas["pre_recall_task_b_delta"] + deltas["recall_task_b_delta"] == ev._contrast(cell(a), cell(b))["mean"]


@pytest.fixture
def _c1_local_backbone(monkeypatch):
    # ModelBundle can first be imported under a prior test's simulated ranks. Keep the CPU model local.
    from hegel_o2o import _g1_model

    monkeypatch.setattr(_g1_model, "world_size", ev.training.world_size)


@pytest.fixture
def c1_inputs(_c1_local_backbone, b1_eval_inputs, _stage3_scripted_cells, monkeypatch):
    """Replay tied Hegel rows through real B1-Eval checkpoint, ledger and signing checks."""
    from hegel_o2o.g2a_v3 import neural_train as train

    b1, terms = b1_eval_inputs
    parent = train.reprice_tranche_b1_eval(b1, **terms)
    ledger, root = terms["ledger_path"], terms["checkpoint_root"]
    calls = []

    def replay(records, arm, generate, tokenizer, batch_size, override, control, matched):
        assert tuple(records) == data.train_diag_worlds_v3()[::4]
        name = next(k for k, cell in ev.CELLS.items() if cell == (arm, override, control))
        # The cached script has control and matched trajectories under the teacher's step 8 key.
        rows = _stage3_scripted_cells[2][name, 8 if matched or control else 0, matched, False]
        calls.append((name, matched, len(ev._episodes(rows))))
        return rows

    def gather(value):
        if isinstance(value, list) and value and isinstance(value[0], dict) and "world_id" in value[0]:
            return [value[i::4] for i in range(4)]
        return [value] * 4

    monkeypatch.setattr(ev, "_local_rows", replay)
    monkeypatch.setattr(train.training, "gather", gather)
    _append_gpu_event(ledger, parent["budget_amendment"], 19)
    run = ev.Evaluation(checkpoint_root=root, out_dir=root, b0_report=parent,
                        prior_gpu_hours=ledger["cumulative_spent_gpu_hours"])
    ev.evaluate_stage3_prefix(run, parent["amended_failed_stage2"], execution_id="failed-prefix")
    receipt = train._read_report(root / "stage3_prefix_receipt.json")
    assert receipt["selected_step"] == 0 and receipt["passed"] is False
    _append_gpu_event(ledger, parent["budget_amendment"], 1513)
    assert ledger["cumulative_spent_gpu_hours"] == 105.2743
    calls.clear()
    return parent, receipt, dict(terms, prior_gpu_hours=105.2743, gpu_hour_cap=107.2743, v3_incremental_cap=52.511,
                                 budget_amendment="C1", code_revision="build-c1"), calls


def test_tranche_c1_signed_cpu_handoff_and_exclusive_report(c1_inputs, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    parent, receipt, terms, calls = c1_inputs
    root, ledger = terms["checkpoint_root"], terms["ledger_path"]
    source, prefix = root / "b0_tranche_b1_eval_report.json", root / "stage3_prefix_receipt.json"
    ev._save(source, parent)
    ev._save(root / "ledger.json", ledger)
    monkeypatch.setattr(train.training, "distributed", lambda: pytest.fail("Device setup during repricing"))
    train.main(["--mode", "reprice-tranche-c1", "--b0-report", str(source), "--prefix-receipt", str(prefix),
                "--checkpoint-root", str(root), "--output-dir", str(root), "--ledger-path", str(root / "ledger.json"),
                "--prior-gpu-hours", "105.2743", "--measured-eval-eps-per-sec", str(2048 / 1734),
                "--gpu-hour-cap", "107.2743", "--v3-incremental-cap", "52.5110",
                "--budget-amendment", "C1", "--code-revision", "build-c1"])
    price = train._read_report(root / "b0_tranche_c1_report.json")
    assert price == train.reprice_tranche_c1(parent, stage3_prefix_receipt=receipt, **terms)
    assert train.validate_b0_report(price) and ev._tranche_authorized(price, root)
    assert price["budget_scope"] == "tranche_c1_attr" and price["tranche_c1_of"] == parent["b0_sha256"]
    assert price["tranche_b1_eval_report"] == parent and b"cell_payloads" not in ev._canonical(price)
    assert price["failed_stage3_prefix_sha256"] == receipt["report_sha256"]
    assert price["intervening_events"] == ledger["events"][-2:] and price["b1_eval_spent_gpu_hours"] == 1.7022
    assert price["retired_unused_b1_eval_gpu_hours"] == .7311
    assert round(price["projected_incremental_gpu_hours"], 4) == 1.5233
    assert price["c1_checkpoints"] == {a: parent["b1_checkpoints"][f"{a}_step_0"] for a in (ev.HEGEL, ev.GENERIC)}

    stage2 = parent["amended_failed_stage2"]
    launch = dict(checkpoint_root=root, out_dir=root, b0_report=price, prior_gpu_hours=price["prior_gpu_hours"])
    run = ev.Evaluation(**launch)
    report = ev.evaluate_c1_attribution(run, stage2, prefix, execution_id="c1")
    assert set(run.stamps) == {(ev.HEGEL, 0), (ev.GENERIC, 0)}
    assert calls == [("hegel_masked", False, 512), ("hegel_permuted", False, 512),
                     (ev.HEGEL, True, 192), (ev.GENERIC, True, 192)]
    assert report["episodes_evaluated"] == 1408 and report["selected_step"] == report["step"] == 0
    assert report["execution_id"] == "c1" and report["code_revision"] == "build-c1"
    assert report["checkpoints"] == price["c1_checkpoints"] and report["stage2_sha256"] == ev._digest(stage2)
    assert report["stage3_prefix_sha256"] == receipt["report_sha256"] and report["b0_sha256"] == price["b0_sha256"]
    assert report["passed"] and not ev._authorized(report, root) and not (root / "dev_128.started").exists()
    for result in (price, report):
        assert result["diagnostic_only"] is True
        assert all(result[k] is False for k in ("official_authorization_eligible", "dev_authorized",
                                                "original_stage2_passed", "stage3_prefix_passed"))
    assert set(report["metrics"]) == {"hegel_step_0", "hegel_masked", "hegel_permuted",
                                     "matched_hegel_o2o_v3", "matched_graph_generic_hist"}
    assert ev._canonical(report["metrics"]["hegel_step_0"]) == ev._canonical(receipt["metrics"][ev.HEGEL])
    assert set(report["effects"]) == {"hegel_masked", "hegel_permuted"}
    for effect in report["effects"].values():
        assert effect["pre_recall_task_b_delta"] + effect["recall_task_b_delta"] == effect["mean"]
    assert report["matched_prefix"]["metrics"] == {a: report["metrics"][f"matched_{a}"] for a in (ev.HEGEL, ev.GENERIC)}
    assert train._read_report(prefix) == receipt and train._read_report(source) == parent
    path = root / "c1_attribution_report.json"
    assert train._read_report(path) == json.loads(ev._canonical(report))
    with pytest.raises(SplitCustodyError):
        run.cell(data.train_diag_worlds_v3(), "hegel_masked", 0)
    monkeypatch.setattr(train, "load_model", lambda *a, **kw: pytest.fail("Loaded model after output collision"))
    with pytest.raises(FileExistsError):
        ev.evaluate_c1_attribution(ev.Evaluation(**launch), stage2, receipt)
    assert len(calls) == 4 and train._read_report(path) == json.loads(ev._canonical(report))


def test_c1_rejects_retired_headroom_and_tampering(c1_inputs):
    from hegel_o2o.g2a_v3 import neural_train as train

    parent, receipt, terms, calls = c1_inputs
    root, ledger = terms["checkpoint_root"], terms["ledger_path"]

    def reprice(source=parent, prefix=receipt, **changes):
        return train.reprice_tranche_c1(source, stage3_prefix_receipt=prefix, **dict(terms, **changes))

    for change in (dict(gpu_hour_cap=107.2743000001), dict(v3_incremental_cap=52.5110000001),
                   dict(gpu_hour_cap=108.0054, v3_incremental_cap=53.2421), dict(code_revision="unknown")):
        with pytest.raises(ValueError):
            reprice(**change)
    for index, change in ((0, dict(step="altered")), (-1, dict(wall_seconds=1)), (-2, dict(amendment="other"))):
        events = list(ledger["events"])
        events[index] = dict(events[index], **change)
        with pytest.raises(ValueError):
            reprice(ledger_path=dict(ledger, events=events))
    unsigned = {k: v for k, v in parent.items() if k not in ("authorization_signature", "b0_sha256")}
    for forged in (unsigned, dict(unsigned, authorization_signature="0" * 64)):
        with pytest.raises(ValueError):
            reprice(source=dict(forged, b0_sha256=train._digest(forged)))

    # Re-sign inconsistent evidence so the body and execution checks must reject it independently.
    for change in (dict(passed=True), dict(selected_step=8), dict(code_revision="other"),
                   dict(prior_gpu_hours_at_start=terms["prior_gpu_hours"]), dict(checks={}), dict(signature="0" * 64)):
        edited = dict(receipt, **change)
        if "signature" not in change:
            edited["signature"] = ev._sign_prefix_receipt(edited, ev._signing_key(root))
        del edited["report_sha256"]
        with pytest.raises(ValueError):
            reprice(prefix=dict(edited, report_sha256=ev._digest(edited)))

    price = reprice()
    for change in (dict(diagnostic_only=False), dict(retired_unused_b1_eval_gpu_hours=0),
                   dict(c1_checkpoints={}), dict(failed_stage3_prefix_sha256=""), dict(authorization_signature=""),
                   dict(budget_scope="tranche_b1_eval"), dict(stage3_prefix_passed=True), dict(dev_authorized=True)):
        edited = dict(price, **change)
        del edited["b0_sha256"]
        assert not train.validate_b0_report(dict(edited, b0_sha256=train._digest(edited)))
    # A valid outer signature cannot substitute for the B1-Eval signature.
    forged_parent = dict(unsigned, authorization_signature="0" * 64)
    forged_parent["b0_sha256"] = train._digest(forged_parent)
    edited = dict(price, tranche_b1_eval_report=forged_parent, tranche_c1_of=forged_parent["b0_sha256"])
    train._sign_split_b(edited, root)
    assert train.validate_b0_report(edited) and not ev._tranche_authorized(edited, root)
    # Even the omitted graph-current step 8 adapter must be verified during live repricing.
    (root / ev.GRAPH / "step_8").rename(root / "missing")
    assert train.validate_b0_report(price)
    with pytest.raises((ValueError, FileNotFoundError)):
        reprice()
    assert not calls


def test_c1_rejects_other_launches_and_out_of_scope_cells(c1_inputs):
    from hegel_o2o.g2a_v3 import neural_train as train

    parent, receipt, terms, calls = c1_inputs
    root, stage2 = terms["checkpoint_root"], parent["amended_failed_stage2"]
    price = train.reprice_tranche_c1(parent, stage3_prefix_receipt=receipt, **terms)
    launch = dict(b0_report=price, prior_gpu_hours=price["prior_gpu_hours"])
    with pytest.raises(ValueError):
        train.run_b0_canary(output_dir=root, dataset_dir=root, budget_scope="tranche_c1_attr")
    for fn in (train.train_g2a_sft, train.calibrate_temp, train.train_g2a_rloo):
        with pytest.raises(ValueError):
            fn(ev.HEGEL, output_dir=root, **launch)
    screen = dict(checkpoint_root=root, stage2_report=stage2, prior_gpu_hours=price["prior_gpu_hours"])
    caps = {k: terms[k] for k in ("gpu_hour_cap", "v3_incremental_cap", "budget_amendment")}
    for fn, kwargs in (
            (train.reprice_sft_extension, screen), (train.reprice_tranche_a2, dict(screen, **caps)),
            (train.reprice_tranche_b, dict(screen, measured_eval_eps_per_sec=1, **caps)),
            (train.reprice_tranche_b1, dict(terms, gate_d_b0_report={}, stage2_report=stage2)),
            (train.reprice_tranche_b1_eval, terms),
            (train.reprice_tranche_b2, dict(terms, stage3_prefix_receipt=receipt)),
            (train.reprice_tranche_b3, dict(terms, stage3_report=receipt))):
        with pytest.raises(ValueError, match="Tranche C1|requires an authenticated Tranche B"):
            fn(price, **kwargs)
    run = ev.Evaluation(checkpoint_root=root, out_dir=root, **launch)
    for fn in (ev.evaluate_stage2, ev.evaluate_lineage_stress_v2, ev.evaluate_lineage_flip_v2,
               lambda r: ev.evaluate_stage3(r, stage2), lambda r: ev.evaluate_stage3_prefix(r, stage2),
               lambda r: ev.evaluate_stage3_from_prefix(r, stage2, receipt),
               lambda r: ev.certify_dev_128(r, stage3_report=receipt)):
        with pytest.raises(SplitCustodyError):
            fn(run)
    steps = [(ev.HEGEL, 0), (ev.GENERIC, 0)]
    for plan, count in ((steps, 1409), (steps[::-1], 1408), ([(ev.HEGEL, 8), (ev.GENERIC, 0)], 1408)):
        with pytest.raises(SplitCustodyError):
            run.prepare(plan, count, stage_kind="c1-attribution")
    with pytest.raises(SplitCustodyError):
        ev.evaluate_c1_attribution(ev.Evaluation(actors={}, allow_synthetic=True, **launch), stage2, receipt)
    with pytest.raises(SplitCustodyError):
        ev.evaluate_c1_attribution(ev.Evaluation(b0_report=parent), stage2, receipt)
    run.prior += .5
    with pytest.raises(ValueError, match="budget"):
        ev.evaluate_c1_attribution(run, stage2, receipt)
    run.prior = price["prior_gpu_hours"]
    for screen, prefix in ((dict(stage2, passed=True), receipt), (stage2, dict(receipt, report_sha256="0" * 64))):
        with pytest.raises(SplitCustodyError):
            ev.evaluate_c1_attribution(run, screen, prefix)
    records = data.train_diag_worlds_v3()
    run.prepare(steps, 1408, stage_kind="c1-attribution")
    with pytest.raises(SplitCustodyError):
        run.cell(records, "hegel_masked", 0)
    with pytest.raises(SplitCustodyError):
        run.report("c1_attribution", True, diagnostic_only=True, dev_authorized=False)
    assert not calls and not (root / "dev_128.started").exists()


@pytest.fixture
def c1_run(c1_inputs):
    from hegel_o2o.g2a_v3 import neural_train as train

    parent, receipt, terms, calls = c1_inputs
    root = terms["checkpoint_root"]
    price = train.reprice_tranche_c1(parent, stage3_prefix_receipt=receipt, **terms)
    run = ev.Evaluation(checkpoint_root=root, out_dir=root, b0_report=price, prior_gpu_hours=price["prior_gpu_hours"])
    return run, parent["amended_failed_stage2"], receipt, calls


def test_c1_failed_receipt_authentication_invalidates_preparation(c1_run):
    run, stage2, receipt, calls = c1_run
    # Keep the pinned digest so the receipt reaches failed-prefix authentication.
    with pytest.raises(SplitCustodyError, match="intact failed Stage 3 prefix"):
        ev.evaluate_c1_attribution(run, stage2, dict(receipt, passed=True))
    with pytest.raises(SplitCustodyError):
        run.cell(data.train_diag_worlds_v3(), "hegel_masked", 0)
    assert run._prepared_scope is run._c1_remaining_cells is None
    assert not calls


def test_c1_authenticated_cells_are_single_use(c1_run, monkeypatch):
    run, stage2, receipt, calls = c1_run
    cell = run.cell

    def checked_cell(records, name, step, **kwargs):
        if not calls:
            for other, other_step, matched in (("J_HG", 0, False), ("J_H_GH", 0, False), ("hegel_masked", 8, False),
                                               ("hegel_masked", False, False), ("hegel_permuted", 0, True),
                                               (ev.HEGEL, 0, False), (ev.GRAPH, 0, True), (ev.GENERIC, 8, True),
                                               ("hegel_masked", 0, 0), (ev.HEGEL, 0, 1)):
                with pytest.raises(SplitCustodyError):
                    cell(records, other, other_step, matched=matched)
            with pytest.raises(SplitCustodyError):
                cell(records[::-1], "hegel_masked", 0)
        rows = cell(records, name, step, **kwargs)
        with pytest.raises(SplitCustodyError):
            cell(records, name, step, **kwargs)
        if len(calls) == 3:
            with pytest.raises(SplitCustodyError):
                run.report("c1_attribution", True, diagnostic_only=True, dev_authorized=False)
        return rows

    monkeypatch.setattr(run, "cell", checked_cell)
    ev.evaluate_c1_attribution(run, stage2, receipt)
    assert len(calls) == 4
    assert run._prepared_scope is run._c1_remaining_cells is None


def test_c1_inference_failure_invalidates_unused_cells(c1_run, monkeypatch):
    run, stage2, receipt, calls = c1_run

    def fail_inference(*args):
        assert ("hegel_masked", False) not in run._c1_remaining_cells
        raise RuntimeError("inference failed")

    monkeypatch.setattr(ev, "_local_rows", fail_inference)
    with pytest.raises(RuntimeError, match="inference failed"):
        ev.evaluate_c1_attribution(run, stage2, receipt)
    with pytest.raises(SplitCustodyError):
        run.cell(data.train_diag_worlds_v3(), "hegel_permuted", 0)
    assert run._prepared_scope is run._c1_remaining_cells is None
    assert not calls


def test_c1_report_requires_diagnostic_flags_and_exclusive_output(c1_run, monkeypatch):
    run, stage2, receipt, calls = c1_run
    report = run.report
    path = run.out / "c1_attribution_report.json"

    def checked_report(stage, passed, **data):
        assert len(calls) == 4
        with pytest.raises(SplitCustodyError):
            report("stage3", True, diagnostic_only=True, dev_authorized=False)
        for flags in (dict(dev_authorized=True), dict(diagnostic_only=True, dev_authorized=True),
                      dict(diagnostic_only=False, dev_authorized=False), dict(diagnostic_only=True),
                      dict(dev_authorized=False), dict(diagnostic_only=1, dev_authorized=False),
                      dict(diagnostic_only=True, dev_authorized=0)):
            with pytest.raises(SplitCustodyError):
                report("c1_attribution", True, **flags)
        # Simulate a second writer winning after prepare but before the exclusive report save.
        path.write_bytes(b"preserve")
        return report(stage, passed, **data)

    monkeypatch.setattr(run, "report", checked_report)
    with pytest.raises(FileExistsError):
        ev.evaluate_c1_attribution(run, stage2, receipt)
    assert run._prepared_scope is run._c1_remaining_cells is None
    assert path.read_bytes() == b"preserve" and not (run.out / "dev_128.started").exists()


def test_c1_rejects_dangling_report_symlink_before_model_load(c1_run, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    run, _, _, calls = c1_run
    path = run.out / "c1_attribution_report.json"
    path.symlink_to("missing-report")
    monkeypatch.setattr(train, "load_model", lambda *a, **kw: pytest.fail("Loaded model after output collision"))
    with pytest.raises(FileExistsError):
        run.prepare([(ev.HEGEL, 0), (ev.GENERIC, 0)], 1408, stage_kind="c1-attribution")
    assert path.is_symlink() and not path.exists() and not calls


def test_c1_synthetic_requires_failed_prefix_and_cli_requires_step_zero(_stage3_scripted_cells, _stage3_prefix_json,
                                                                         tmp_path, monkeypatch):
    from contextlib import nullcontext

    stage2, actors, rows, _ = _stage3_scripted_cells
    run = _ScriptedStage3(actors, rows)
    with pytest.raises(SplitCustodyError):
        ev.evaluate_c1_attribution(run, stage2, json.loads(_stage3_prefix_json))
    assert not run.calls
    tied = {(name, 0, matched, False): cell for (name, step, matched, lineage), cell in rows.items()
            if step == 8 and not lineage}
    tied[ev.HEGEL, 8, False, False] = tied[ev.HEGEL, 0, False, False]
    prefix_run = _ScriptedStage3(actors, tied)
    failed = ev.evaluate_stage3_prefix(prefix_run, {})
    monkeypatch.setenv("SLURM_JOB_ID", "c1-synthetic")
    synthetic = ev.evaluate_c1_attribution(_ScriptedStage3(actors, tied), {}, failed)
    assert synthetic["synthetic"] and synthetic["execution_id"] == "c1-synthetic"
    assert synthetic["official_authorization_eligible"] is False and "signature" not in synthetic

    monkeypatch.setattr(ev.training, "distributed", nullcontext)
    args = ["--mode", "c1-attribution", "--checkpoint-root", str(tmp_path), "--out-dir", str(tmp_path),
            "--b0-report", str(tmp_path / "b0.json"), "--prior-gpu-hours", "105.2743", "--execution-id", "c1"]
    screen = ["--stage2-report", str(tmp_path / "stage2.json")]
    prefix = ["--prefix-receipt", str(tmp_path / "prefix.json")]
    for flags in (screen, prefix, [*screen, *prefix, "--step", "8"]):
        with pytest.raises(SystemExit):
            ev.main([*args, *flags])
    monkeypatch.setattr(ev, "evaluate_c1_attribution", lambda r, s, p: dict(
        passed=r.execution_id == "c1" and str(s) == screen[-1] and str(p) == prefix[-1]))
    assert ev.main([*args, *screen, *prefix]) == 0
