"""Deterministic CPU checks for Gate G1b rivals and paired reports."""

import json
import math
import re
import shutil
import sys
from contextlib import nullcontext
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import torch

from hegel_o2o import (
    _g1_model, _g1_rivals as rivals, _g1_training as training, g1_eval, g1_report,
    parse_wire_actions, train_rivals, train_rloo,
)
from hegel_o2o._g1_objective import variable_length_rloo_loss
from hegel_o2o._g1_public import encode_prompt, encode_turn, serialize_episode_prompt
from hegel_o2o._g1_rivals import (
    RIVAL_ARMS, FlatMemoryBank, build_offline_flat_memory_bank, build_rival_sft_dataset,
    format_rival_messages, parse_rival_output, strip_tree_parent_links,
)
from hegel_o2o.canary import PEAKS
from hegel_o2o.g1_data import (
    REGIMES, build_release_manifest, build_sft_dataset, make_family_spec, save_release_manifest,
)
from hegel_o2o.g1_env import make_episode
from hegel_o2o.g1_eval import paired_family_bootstrap_ci
from hegel_o2o.manifest import Split, SplitCustodyError
from hegel_o2o.reward_and_replay import CONSTRAINTS
from hegel_o2o.schema_lift import SchemaAST
from test_g1_training import _SFTTokenizer, _TinyLM, _stub_qlora, _tiny_model


ABSTAIN = "<abstain>{}</abstain>"


@pytest.fixture
def folder():
    with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        yield Path(tmp)


def test_flat_memory_fifo_operations_similarity_and_integrity(folder):
    bank = FlatMemoryBank(max_entries=2)

    def apply(turn, **op):
        return bank.apply_op(op, turn=turn, domain="D1")

    assert apply(0, op="ADD", text="amount scale") == "ADD"
    apply(1, op="ADD", text="amount discount")
    first, second = bank.entries
    assert bank.retrieve("DiScOuNt", top_k=1) == (second,)
    assert bank.retrieve("amount") == (first, second) and bank.retrieve("", top_k=0) == ()
    assert apply(2, op="UPDATE", id=second.entry_id, text="credit") == "UPDATE"
    assert bank.entries[-1].updated_turn == 2 and bank.entries[-1].text == "credit"
    apply(3, op="ADD", text="tax")
    assert first not in bank.entries and len(bank.entries) == 2
    before = bank.bank_sha256()
    assert apply(4, op="NOOP") == "NOOP" and bank.bank_sha256() == before
    copy = bank.clone()
    assert apply(4, op="DELETE", id=second.entry_id) == "DELETE"
    assert len(bank.entries) == 1 and copy.bank_sha256() == before
    assert FlatMemoryBank.from_dict(copy.to_dict()).bank_sha256() == before
    for op in ({}, {"op": "BAD"}, {"op": []}, {"op": "ADD"}, {"op": "ADD", "text": " "},
               {"op": "UPDATE", "text": "new"}, {"op": "DELETE", "id": second.entry_id}):
        with pytest.raises(ValueError):
            apply(5, **op)
    path = folder / "bank.json"
    copy.save(path)
    assert FlatMemoryBank.load(path, before).to_dict() == copy.to_dict()
    with pytest.raises(ValueError, match="SHA-256"):
        FlatMemoryBank.load(path, bank.bank_sha256())
    path.write_text(path.read_text().replace("credit", "tampered"))
    with pytest.raises(ValueError, match="SHA-256"):
        FlatMemoryBank.load(path)


@pytest.mark.parametrize("split", [Split.DEV, Split.LOCKED_PILOT, Split.CONFIRM])
def test_train_only_custody_for_memory_rows_and_updates(split, monkeypatch):
    release = build_release_manifest(1, 1, 1, 1, confirm_count=1)
    held = next(s for s in release.families if s.split is split)
    with pytest.raises(SplitCustodyError):
        build_offline_flat_memory_bank(replace(release, families=(held,)))
    for spec in (held, replace(held, split=Split.TRAIN)):
        monkeypatch.setattr(rivals, "training_families", lambda _: (spec,))
        with pytest.raises(SplitCustodyError):
            build_offline_flat_memory_bank(release)
        for name in RIVAL_ARMS:
            arm = training.TrainingArm(name, FlatMemoryBank() if name == "flat_memory" else None)
            with pytest.raises(SplitCustodyError):
                build_rival_sft_dataset(release, name, split=split)
            with pytest.raises(SplitCustodyError):
                build_rival_sft_dataset(spec, name)
            with pytest.raises(SplitCustodyError):
                train_rloo.rloo_update(None, [spec], {}, None, None, None, arm=arm)


def test_offline_bank_invariant_to_held_parents_and_hidden_initial_conditions():
    a = build_offline_flat_memory_bank(build_release_manifest(2, 18, 0, 0))
    release = build_release_manifest(2, 18, 4, 3, confirm_count=2)
    b = build_offline_flat_memory_bank(release)
    assert a.bank_sha256() == b.bank_sha256()
    assert build_rival_sft_dataset(release, "flat_memory") == build_rival_sft_dataset(
        release, "flat_memory", memory_bank=a)
    assert {e.domain for e in a.entries} == set(REGIMES)
    for e in a.entries:
        assert not any(r in e.text for r in REGIMES[e.domain])
    for domain in REGIMES:
        specs = [make_family_spec(domain, r, seed=11) for r in REGIMES[domain] if not r.endswith("twin")]
        for arm in RIVAL_ARMS:
            first = [build_rival_sft_dataset(s, arm, memory_bank=a)[0] for s in specs]
            assert len({row["prompt_messages"][0]["content"] for row in first}) == 1
            assert len({row["assistant_wire_action"] for row in first}) == 1


def test_flat_memory_idf_tracks_current_entry_frequencies():
    bank = FlatMemoryBank()
    for text in ("probe", "trial"):
        bank.apply_op(dict(op="ADD", text=text), turn=0, domain="D3")
    first, second = bank.entries
    assert bank.retrieve("probe trial", top_k=1) == (first,)
    bank.apply_op(dict(op="ADD", text="probe audit"), turn=1, domain="D1")
    assert bank.retrieve("probe trial", top_k=1) == (second,)
    bank.apply_op(dict(op="DELETE", id=bank.entries[-1].entry_id), turn=2, domain="D1")
    assert bank.retrieve("probe trial", top_k=1) == (first,)


def test_offline_bank_matches_all_train_openings():
    release = build_release_manifest(dev_count=0, locked_pilot_count=0)
    bank = build_offline_flat_memory_bank(release)
    assert len({e.text for e in bank.entries}) == len(bank.entries)
    keywords = {
        "D1": {"quote", "audit", "amount", "scale"},
        "D2": {"poly", "sort", "stable", "records"},
        "D3": {"trial", "prev_x", "lag", "sensorpatch"},
    }
    counts = dict.fromkeys((*keywords, "bit", "parity"), 0)
    for spec in rivals.training_families(release):
        state = make_episode(spec).public_state()
        entries = bank.retrieve(strip_tree_parent_links(serialize_episode_prompt(state)))
        assert len(entries) == 4
        words = [set(re.findall(r"\w+", e.text.casefold())) for e in entries]
        if state.probes[0].kind == "bit":
            task = state.obligations[0].query[0]
            assert all("bit" in tokens for tokens in words)
            assert ("parity" if task == "parity" else "weight") in words[0]
        else:
            task = state.domain
            assert all(e.domain == task for e in entries)
            assert all(keywords[task] & tokens for tokens in words)
            assert keywords[task] <= set.union(*words)
        counts[task] += 1
    assert counts == dict(D1=206, D2=228, D3=228, bit=182, parity=180)


def test_flat_views_preserve_all_public_fields_and_drop_lowest_ranked_notes():
    state = make_episode(make_family_spec("D2", "shift_sort")).public_state()
    original = serialize_episode_prompt(state)
    flat = strip_tree_parent_links(original)
    assert " p=" in original and " p=" not in flat
    assert flat == re.sub(r" p=[^\n]*", "", original)
    assert strip_tree_parent_links("price p=1") == "price p=1"
    bank = FlatMemoryBank()
    for note in ("D2 stable rank", "irrelevant " * 150):
        bank.apply_op(dict(op="ADD", text=note), turn=0, domain="D2")
    tokenizer = _SFTTokenizer()
    messages = format_rival_messages("flat_memory", state, tokenizer=tokenizer, memory_bank=bank)
    text, ids = encode_prompt(tokenizer, messages)
    assert flat in text and "[FLAT_MEMORY]" in text and "D2 stable rank" in text
    assert "irrelevant" not in text and len(ids) <= 1152
    assert format_rival_messages("standard_r1", state)[0]["content"].endswith(flat)
    with pytest.raises(TypeError):
        format_rival_messages("flat_memory", object())


def test_rival_envelopes_and_stop_conditions():
    op = {"op": "ADD", "text": "paid"}
    mem = '<mem>{"op":"ADD","text":"paid"}</mem>'
    for envelope, arm, result in ((mem, "flat_memory", op), ("<reason>ok</reason>", "standard_r1", None)):
        raw = "  " + envelope + "\n" + ABSTAIN
        assert parse_rival_output(arm, raw) == (result, ABSTAIN, True)
        assert g1_eval.BASELINES[arm].wire(raw) == ABSTAIN
        assert _g1_model._wire_complete(raw) == (arm == "standard_r1")
        assert _g1_model._wire_complete(raw, allow_mem=arm == "flat_memory")
        assert not _g1_model._wire_complete(raw[:-1], allow_mem=arm == "flat_memory")
        assert not _g1_model._wire_complete(envelope + envelope + ABSTAIN, allow_mem=True)
    assert parse_rival_output("standard_r1", ABSTAIN) == (None, ABSTAIN, True)
    assert parse_rival_output("flat_memory", ABSTAIN) == (None, ABSTAIN, False)
    assert not parse_rival_output("standard_r1", "<reason>oops")[2]
    assert not _g1_model._wire_complete("<mem>" + ABSTAIN)
    for invalid in ("oops", "[]", '{"op":[]}', '{"op":"UNKNOWN"}', '{"op":"UPDATE"}'):
        raw = f"<mem>{invalid}</mem>" + ABSTAIN
        assert parse_rival_output("flat_memory", raw) == (None, ABSTAIN, False)


def test_memory_stops_at_the_json_boundary_only_for_flat_memory():
    op = dict(op="ADD", text='remember "</mem>" and </mem>' + ABSTAIN)
    raw = " <mem>\n" + json.dumps(op) + " \n</mem>\n" + ABSTAIN
    assert parse_rival_output("flat_memory", raw) == (op, ABSTAIN, True)
    assert g1_eval.BASELINES["flat_memory"].wire(raw) == ABSTAIN
    assert not _g1_model._wire_complete(raw)
    assert _g1_model._wire_complete(raw, allow_mem=True)
    # At a token boundary inside the still-open string, the apparent wire is data.
    partial = raw[:raw.index(ABSTAIN) + len(ABSTAIN)]
    assert not _g1_model._wire_complete(partial, allow_mem=True)
    assert parse_rival_output("flat_memory", partial) == (None, partial, False)
    model = _tiny_model()
    model.tokenizer.decode = lambda ids, **kwargs: partial if len(ids) == 1 else raw
    messages = [dict(role="user", content="prompt")]
    flat = model.generate(messages, greedy=True, allow_mem=True, max_new_tokens=3)
    other = model.generate(messages, greedy=True, max_new_tokens=3)
    assert flat.stop_reason == "wire_complete" and len(flat.actor_ids) == 2
    assert other.stop_reason == "max_new_tokens" and len(other.actor_ids) == 3


@pytest.mark.parametrize("prefix", [
    "<reason>open", "<reason>outer<reason>inner</reason>", "<reason><reason></reason></reason>",
    "<reason>first</reason><reason>second</reason>", "</reason>", "<reason>oops</think>",
    "<reason></reason>", "<reason> \n </reason>", "<think>legacy</think>",
])
def test_malformed_reasoning_is_never_stripped_for_execution(prefix):
    raw = prefix + ABSTAIN
    assert parse_rival_output("standard_r1", raw) == (None, raw, False)
    assert g1_eval.BASELINES["standard_r1"].wire(raw) == raw
    with pytest.raises(ValueError):
        parse_wire_actions(raw)


@pytest.mark.parametrize("suffix", ["", ABSTAIN + " garbage", ABSTAIN + ABSTAIN])
def test_standard_r1_requires_one_complete_wire_after_reasoning(suffix):
    raw = "<reason>done</reason>" + suffix
    assert parse_rival_output("standard_r1", raw) == (None, raw, False)
    assert g1_eval.BASELINES["standard_r1"].wire(raw) == raw
    assert not _g1_model._wire_complete(raw, allow_short_schema=True)


def test_standard_r1_and_base_cot_keep_distinct_reasoning_rules():
    raw = "<reason></reason>" + ABSTAIN
    assert g1_eval.BASELINES["standard_r1"].wire(raw) == raw
    assert g1_eval.BASELINES["base_cot"].wire(raw) == ABSTAIN


def test_short_lift_spelling_still_requires_checked_arity_and_public_fields():
    spec = make_family_spec("D3", "mechanism", seed=4)
    rows = build_rival_sft_dataset(spec, "standard_r1")
    response = next(row["assistant_wire_action"] for row in rows
                    if row["turn_metadata"]["verb"] == "aufhebung_lift")
    short = response.split("</reason>")[1]
    assert '{"S":["prev_x"]}' in short and '{"F":["x"]}' in short
    assert not _g1_model._wire_complete(short) and not _g1_model._wire_complete(response)
    assert _g1_model._wire_complete(response, allow_short_schema=True)
    with pytest.raises(ValueError):
        parse_wire_actions(short)
    _, wire, _ = parse_rival_output("standard_r1", response)
    assert '{"StateField":["prev_x"]}' in wire and '{"Field":["x"]}' in wire
    action, = parse_wire_actions(wire)
    assert parse_wire_actions(short, allow_short_schema=True) == (action,)
    compact = action.payload.artifact.to_compact(short_ops=True)
    with pytest.raises(ValueError):
        SchemaAST.from_compact(compact)
    assert SchemaAST.from_compact(compact, allow_short_schema=True) == action.payload.artifact
    for malformed in (short.replace('["prev_x"]', '["reward"]'),
                      short.replace('{"F":["x"]}', '{"F":[]}')):
        with pytest.raises(ValueError):
            parse_wire_actions(malformed, allow_short_schema=True)
        assert parse_rival_output("standard_r1", malformed)[1] == malformed
        assert not _g1_model._wire_complete(malformed, allow_short_schema=True)


@pytest.mark.parametrize("arm", RIVAL_ARMS)
def test_rloo_stops_on_rival_short_lifts_and_replays_unexpanded_tokens(arm, monkeypatch):
    spec = make_family_spec("D3", "mechanism", seed=4)
    responses = [r["assistant_wire_action"] for r in build_rival_sft_dataset(spec, arm)]
    assert any('{"S":["prev_x"]}' in text for text in responses)
    model = _tiny_model()
    sequence = iter(responses * train_rloo.GROUP_SIZE)
    model.tokenizer.decode = lambda ids, **kw: next(sequence)
    monkeypatch.setattr(torch, "multinomial", lambda *a, **kw: torch.tensor([[0]]))
    policy = training.TrainingArm(arm, FlatMemoryBank() if arm == "flat_memory" else None)
    for sibling in train_rloo.sample_group(model, spec, arm=policy, max_new_tokens=1):
        assert sibling.outcome.parse_ok and sibling.outcome.exec_ok and not sibling.outcome.truncated
        assert [turn.text for turn in sibling.turns] == responses
        for turn in sibling.turns:
            assert turn.stop_reason == "wire_complete" and turn.actor_ids == (0,)
            replay = model.score(turn.prefix_ids, turn.actor_ids)
            torch.testing.assert_close(replay, torch.tensor(turn.sampled_logprobs))


@pytest.mark.parametrize("arm", RIVAL_ARMS)
def test_sft_public_reference_actions_and_budgets_all_regimes(arm):
    bank = build_offline_flat_memory_bank(build_release_manifest(12, 18, 1, 1))
    before = bank.bank_sha256()
    specs = [make_family_spec(d, r, seed=4) for d in REGIMES for r in REGIMES[d]]
    tokenizer = _SFTTokenizer()
    rows = build_rival_sft_dataset(specs, arm, memory_bank=bank, tokenizer=tokenizer)
    assert bank.bank_sha256() == before
    operations = set()
    for row, reference in zip(rows, build_sft_dataset(specs), strict=True):
        messages, response = row["prompt_messages"], row["assistant_wire_action"]
        meta = row["turn_metadata"]
        assert meta["split"] == "train" and not meta["student"] and meta["rollout"] == "reference"
        prompt = messages[0]["content"]
        assert " p=" not in prompt and meta["parent_id"] not in prompt + response
        assert strip_tree_parent_links(reference["prompt_messages"][0]["content"]) in prompt
        op, wire, valid = parse_rival_output(arm, response)
        assert valid and _g1_model._wire_complete(
            response, allow_mem=arm == "flat_memory", allow_short_schema=True)
        assert wire == reference["assistant_wire_action"]
        assert parse_wire_actions(wire) == parse_wire_actions(reference["assistant_wire_action"])
        if arm == "flat_memory":
            operations.add(op["op"])
        else:
            assert prompt.startswith("Check your plan in <reason>...</reason>, then emit one wire action.\n")
            assert response.startswith("<reason>") and "receipts" in response and "</reason>" in response
            assert all(tag not in prompt + response for tag in ("<think>", "</think>"))
        prefix, actor = encode_turn(tokenizer, messages, response)
        assert len(prefix) == meta["prefix_tokens"] <= 1152
        assert len(actor) == meta["actor_tokens"] <= 384
        assert len(prefix) + len(actor) == meta["total_tokens"] <= 1536
    if arm == "flat_memory":
        assert operations == set(rivals.MEMORY_OPS)


@pytest.fixture
def report_dirs():
    regimes = ("aligned", "shifted", "demand_twin", "xor_twin", "confounded",
               "rare_shift", "sham_noise", "shift_poly")
    # Standard R1 is stronger on R2 but weaker overall than flat memory.
    metrics = {
        "hegel_o2o": ([.70] * 8, "41/50", .30),
        "frozen_hegel_tree": ([.66] * 8, .80, .40),
        "standard_r1": ([.45, .61, .62, .63, .64, .45, .45, .65], .82, .40),
        "flat_memory": ([.60] * 8, .70, .40),
    }
    with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        dirs = {}
        for group in (("hegel_o2o", "frozen_hegel_tree"), ("standard_r1",), ("flat_memory",)):
            path = Path(tmp) / group[0]
            path.mkdir()
            meta = dict(manifest_digest="release", split="dev", trained_arms=[group[0]],
                        adapter_sha256=f"adapter-{group[0]}")
            if len(group) > 1:
                meta["arms"] = {arm: dict(episodes=len(regimes)) for arm in group}
            else:
                meta["arm"] = group[0]
                meta["episodes"] = len(regimes)
            if group[0] == "flat_memory":
                meta["profile"] = dict(precision="bf16")
                meta["flat_memory_bank_sha256"] = FlatMemoryBank().bank_sha256()
            else:
                meta["dtype"] = "torch.float16"
            (path / "eval_summary.json").write_text(json.dumps(meta))
            with (path / "raw_traces.jsonl").open("w") as stream:
                for arm in group:
                    dirs[arm] = path
                    utilities, accuracy, cost = metrics[arm]
                    deficit = .01 if arm == "hegel_o2o" else 0
                    for i, regime in enumerate(regimes):
                        outcome = dict(net_utility=utilities[i], delivery_accuracy=accuracy, total_cost=cost,
                                       violations=dict(coverage_deficit=deficit, collateral_harm=0))
                        row = dict(arm=arm, parent_id=f"p{i}", domain=f"D{1+i%3}", regime=regime,
                                   outcome=outcome, demand_swap=dict(outcome={"net_utility": -999}))
                        stream.write(json.dumps(row) + "\n")
                        if arm == "standard_r1" and i == 1:  # Repeats get one family vote.
                            stream.write(json.dumps(row) + "\n")
        yield dirs


def test_paired_report_mixed_dirs_and_exact_boundaries(report_dirs):
    out = report_dirs["hegel_o2o"].parent / "report"
    args = ["--output-dir", str(out)]
    for arm, directory in report_dirs.items():
        args.extend(["--eval-dir", f"{arm}={directory}"])
    g1_report.main(args)
    report = json.loads((out / "g1_comparison_report.json").read_text())
    markdown = (out / "g1_comparison_table.md").read_text()
    assert "R2" in markdown and "fp16" in markdown and "bf16" in markdown
    assert not report["same_precision_profile"] and report["precision_warnings"]
    assert report["n_parents"] == 8 and report["n_r2_parents"] == 5
    effects = report["comparisons"]["standard_r1"]
    rival = dict(zip(("p1", "p2", "p3", "p4", "p7"), (.61, .62, .63, .64, .65)))
    expected = paired_family_bootstrap_ci(dict.fromkeys(rival, .70), rival, n_boot=2000, seed=0)
    assert effects["r2"]["net_utility"] == list(expected)
    assert effects["per_regime"]["shifted"]["n_parents"] == 2
    assert effects["per_regime"]["sham_shift"]["n_parents"] == 1
    assert effects["per_domain"]["D3"]["delivery_accuracy"] == [0, 0, 0]
    assert effects["overall"]["total_cost"] == pytest.approx([-.10] * 3)
    assert report["strongest_learned_rival"] == "standard_r1"
    assert report["dev_selected_rival"] == "standard_r1"
    assert not report["confirmatory_pass"]
    assert report["collateral_harm_95_ub"] == pytest.approx(1 - .05 ** (1 / 8))
    assert report["gate_g1b_checks"] == dict(
        primary_vs_strongest_learned_r2_ci_positive=True, collateral_harm_ub_lt_0_05=False,
        coverage_non_inferior_1pp=True, vs_standard_r1_practical_bar=True,
        vs_flat_memory_stale_error_reduction_40pct=True, vs_frozen_hegel_tree_plus_4pp=True,
        stop_loss_triggered=False)


def test_report_stop_loss_and_explicitly_frozen_rival(report_dirs):
    del report_dirs["flat_memory"]
    summary = report_dirs["standard_r1"] / "eval_summary.json"
    summary.write_text(json.dumps({**json.loads(summary.read_text()), "trained_arms": []}))
    traces = report_dirs["hegel_o2o"] / "raw_traces.jsonl"
    rows = [json.loads(s) for s in traces.read_text().splitlines()]
    for row in rows:
        row["outcome"]["net_utility"] = .66
        if row["arm"] == "hegel_o2o":
            row["outcome"]["violations"] = dict(collateral_harm="1/20", coverage_deficit=.02)
    traces.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = g1_report.build_report(report_dirs)
    assert report["same_precision_profile"] and not report["precision_warnings"]
    assert report["strongest_learned_rival"] is None
    checks = report["gate_g1b_checks"]
    assert checks["stop_loss_triggered"] and not checks["vs_frozen_hegel_tree_plus_4pp"]
    assert not checks["collateral_harm_ub_lt_0_05"] and not checks["coverage_non_inferior_1pp"]
    assert checks["primary_vs_strongest_learned_r2_ci_positive"] is None
    assert checks["vs_standard_r1_practical_bar"] is None


def test_multi_arm_precision_and_provenance(report_dirs):
    summary = report_dirs["hegel_o2o"] / "eval_summary.json"
    meta = _read_json(summary)
    meta["arms"]["hegel_o2o"].update(dtype="torch.bfloat16", adapter_sha256="observed")
    summary.write_text(json.dumps(meta))
    report = g1_report.build_report({k: report_dirs[k] for k in meta["arms"]})
    assert not report["same_precision_profile"] and report["precision_warnings"]
    assert report["arms"]["hegel_o2o"]["adapter_sha256"] == "observed"
    assert "adapter_sha256" not in report["arms"]["frozen_hegel_tree"]


@pytest.mark.parametrize("field", ["manifest_digest", "split", "parent_id"])
def test_report_rejects_unpaired_inputs(report_dirs, field):
    path = report_dirs["flat_memory"]
    if field == "parent_id":
        traces = path / "raw_traces.jsonl"
        traces.write_text(traces.read_text().replace('"p0"', '"alternate"'))
    else:
        summary = path / "eval_summary.json"
        summary.write_text(json.dumps({**json.loads(summary.read_text()), field: "different"}))
    with pytest.raises(ValueError, match=field):
        g1_report.build_report(report_dirs)


def _read_json(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize("arm", ("hegel_o2o", *RIVAL_ARMS))
def test_smoke_checkpoint_is_not_a_trained_adapter(folder, arm, monkeypatch):
    release = build_release_manifest(1, 1, 1, 0)
    save_release_manifest(release, folder / "manifest.json")
    model = _tiny_model()
    checkpoint = folder / "smoke.pt"
    training.save_checkpoint(checkpoint, model, *training.make_optimizer(model, .001, 2),
                             manifest_digest=release.manifest_digest(), global_step=1,
                             epoch=0, dataset_cursor=1)
    assert torch.load(checkpoint, weights_only=True)["stage"] is None
    restart = _tiny_model(adapter=checkpoint)
    assert restart.adapter_arm is None
    for trained in (None, {arm}):
        with pytest.raises(ValueError, match="stage"):
            g1_eval.evaluate(release, arm, output_dir=folder, model=restart, trained_arms=trained)
    monkeypatch.setattr(_g1_model, "load_model", lambda *a, **kw: pytest.fail("Loaded smoke weights"))
    with pytest.raises(ValueError, match="stage"):
        g1_eval.main(["--manifest-path", str(folder / "manifest.json"), "--output-dir", str(folder),
                      "--adapter", str(checkpoint), "--arm", arm])


@pytest.mark.parametrize("stage", ["sft", "rloo"])
@pytest.mark.parametrize("source", ["hegel_o2o", *RIVAL_ARMS])
def test_only_matching_trained_arm_can_use_directory_export(folder, monkeypatch, stage, source):
    release = build_release_manifest(1, 1, 1, 0)
    digest = release.manifest_digest()
    model = _tiny_model()
    raw = {"lora.weight": model.model.lora.default.weight.detach().clone()}
    monkeypatch.setattr(model.model, "save_pretrained", lambda *a, **kw: None, raising=False)
    monkeypatch.setitem(sys.modules, "safetensors.torch",
                        SimpleNamespace(load_file=lambda path, device: raw))
    bank = FlatMemoryBank() if source == "flat_memory" else None
    training.TrainingArm(source, bank).export(model, folder, stage, digest)
    stamp = _read_json(folder / "g1_adapter.json")
    if source == "hegel_o2o":  # The c9e0714d2 node007 stamp.
        assert "arm" not in stamp and stamp["stage"] == stage
    loaded = _tiny_model(adapter=folder, expected_manifest_digest=digest)
    assert loaded.adapter_arm == source and loaded.verify_reference() == stamp["adapter_sha256"]
    for target in ("hegel_o2o", *RIVAL_ARMS):
        if target == source:
            report = g1_eval.evaluate(release, target, model=loaded, output_dir=folder)
            assert report["trained_arms"] == [target]
            assert report["adapter_sha256"] == stamp["adapter_sha256"]
        else:
            with pytest.raises(ValueError, match="arm"):
                _g1_model.adapter_metadata(folder, arm=target, manifest_digest=digest)
            for trained in (None, {target}):
                with pytest.raises(ValueError, match="arm"):
                    g1_eval.evaluate(release, target, model=loaded, output_dir=folder, trained_arms=trained)


@pytest.mark.parametrize("arm", ("hegel_o2o", *RIVAL_ARMS))
def test_provenance_rejects_incomplete_or_inconsistent_stamps(folder, arm):
    path = folder / "g1_adapter.json"
    valid = dict(arm=arm, manifest_digest="release", stage="sft" if arm == "hegel_o2o" else f"sft_{arm}")
    if arm == "flat_memory":
        valid["flat_memory_bank_sha256"] = FlatMemoryBank().bank_sha256()
    training.write_json(path, valid)
    assert _g1_model.adapter_metadata(folder, arm=arm, manifest_digest="release") == valid
    required = set(valid) - ({"arm"} if arm == "hegel_o2o" else set())
    bad = [{k: v for k, v in valid.items() if k != field} for field in required]
    bad += [dict(valid, stage=None), dict(valid, stage="sft_unknown"), dict(valid, arm=None),
            dict(valid, manifest_digest=None), dict(valid, manifest_digest="wrong")]
    if arm != "hegel_o2o":
        bad.extend([dict(valid, stage="sft"), dict(valid, stage="rloo")])
    if arm == "flat_memory":
        bad.append(dict(valid, flat_memory_bank_sha256="z" * 64))
    for stamp in bad:
        training.write_json(path, stamp)
        with pytest.raises(ValueError):
            _g1_model.adapter_metadata(folder, arm=arm, manifest_digest="release")


def test_token_cap_telemetry_counts_failed_turns_and_primary_episodes(folder):
    release = build_release_manifest(1, 1, 2, 0)
    reasons = iter(("wire_complete", "max_new_tokens", "eos"))

    def generate(messages, **options):
        prompt = messages[0]["content"]
        reason = next(reasons)
        text = ABSTAIN
        if reason == "wire_complete":
            handle = re.search(r"\b(p[0-9a-f]{3})[@:]", prompt)[1]
            text = '<probe>{"query":{"name":"' + handle + '"}}</probe>'
        elif reason == "max_new_tokens":
            text = "<commit>"
        size = options["max_new_tokens"] if reason == "max_new_tokens" else 1
        return SimpleNamespace(prompt=prompt, text=text, actor_ids=(0,) * size, stop_reason=reason)

    model = SimpleNamespace(generate=generate, device="cpu", tokenizer=None, dtype=torch.float16, digests={})
    report = g1_eval.evaluate(release, "base_cot", model=model, output_dir=folder)
    rows = [json.loads(line) for line in (folder / "raw_traces.jsonl").read_text().splitlines()]
    assert [t["stop_reason"] for row in rows for t in row["turns"]] == [
        "wire_complete", "max_new_tokens", "eos"]
    assert len(rows[0]["turns"][1]["actor_ids"]) == 384
    assert report["token_cap_turn_rate"] == 1 / 3 and report["token_cap_episode_rate"] == 1 / 2
    assert report["parse_rate"] == 1 / 2


@pytest.mark.parametrize("arm", RIVAL_ARMS)
def test_trained_cli_evaluation_freezing_diagnostics_and_invalid_ops(folder, arm, monkeypatch, capsys):
    release = build_release_manifest(1, 3, 18, 0)
    save_release_manifest(release, folder / "manifest.json")
    model = SimpleNamespace(device="cpu", tokenizer=None, dtype=torch.float16, digests={},
                            trainable={"p": torch.ones(1)})
    calls = []

    def generate(messages, *, frozen, **options):
        prompt = messages[0]["content"]
        assert options["allow_mem"] == prompt.startswith("Use flat memory")
        calls.append((prompt, frozen))
        if prompt.startswith("Use flat memory"):
            if "first measurement" in prompt:
                text = "<mem>invalid</mem>" + ABSTAIN
            else:
                probe = re.search(r"\b(p[0-9a-f]{3})[@:]", prompt)[1]
                text = ('<mem>{"op":"ADD","text":"first measurement"}</mem>'
                        '<probe>{"query":{"name":"' + probe + '"}}</probe>')
        elif prompt.startswith("Check"):
            text = "<reason>stop</reason>" + ABSTAIN
        else:
            text = ABSTAIN
        return SimpleNamespace(prompt=prompt, text=text, actor_ids=tuple(text.encode()),
                               stop_reason="wire_complete")

    model.generate = generate
    monkeypatch.setattr(_g1_model, "load_model", lambda *a, **kw: model)
    bank = FlatMemoryBank()
    metadata = dict(arm=arm, stage=f"rloo_{arm}", manifest_digest=release.manifest_digest(),
                    adapter_sha256=training.weights_sha256(model.trainable))
    if arm == "flat_memory":
        bank.save(folder / "flat_memory_bank.json")
        metadata["flat_memory_bank_sha256"] = bank.bank_sha256()
    training.write_json(folder / "g1_adapter.json", metadata)
    args = ["--manifest-path", str(folder / "manifest.json"), "--output-dir", str(folder),
            "--adapter", str(folder), "--arm", "base_cot", "--arm", "frozen_hegel_tree", "--arm"]
    g1_eval.main([*args, arm])
    summary = _read_json(folder / "eval_summary.json")
    assert json.loads(capsys.readouterr().out) == summary
    assert summary["trained_arms"] == [arm]
    assert summary["adapter_sha256"] == training.weights_sha256(model.trainable)
    assert any(frozen for _, frozen in calls) and any(not frozen for _, frozen in calls)
    assert all(frozen != prompt.startswith(("Check", "Use flat memory")) for prompt, frozen in calls)
    if arm == "flat_memory":
        assert summary["flat_memory_bank_sha256"] == bank.bank_sha256()
        assert summary["arms"][arm]["flat_memory_ops"] == dict(
            ADD=18, UPDATE=0, DELETE=0, NOOP=0, invalid=18)
        rows = [json.loads(s) for s in (folder / "raw_traces.jsonl").read_text().splitlines()]
        parents = [row for row in rows if row["arm"] == arm]
        swaps = [row["demand_swap"] for row in parents if "demand_swap" in row]
        assert len(parents) == 18 and swaps
        for row in parents + swaps:
            first, second = row["turns"]
            assert "first measurement" not in first["prompt"] and first["mem_op"] == "ADD"
            assert "first measurement" in second["prompt"] and not second["mem_op_valid"]
            assert first["mem_op_valid"] and second["executed_wire_action"] == ABSTAIN
        assert not FlatMemoryBank.load(folder / "flat_memory_bank.json").entries
    for other in ("hegel_o2o", *set(RIVAL_ARMS).difference({arm})):
        with pytest.raises(ValueError, match="arm"):
            g1_eval.main([*args, other])
    with pytest.raises(SystemExit):
        g1_eval.main([*args, arm, "--arm", "hegel_o2o"])


def test_legacy_adapter_and_external_bank_custody(folder, monkeypatch, capsys):
    release = build_release_manifest(14, 3, 1, 0)
    save_release_manifest(release, folder / "manifest.json")
    model = _tiny_model()
    calls = []

    def generate(messages, *, frozen, **kwargs):
        calls.append(frozen)
        return SimpleNamespace(prompt=messages[0]["content"], text=ABSTAIN, actor_ids=(0,),
                               stop_reason="wire_complete")

    model.generate = generate
    monkeypatch.setattr(_g1_model, "load_model", lambda *a, **kw: model)
    args = ["--manifest-path", str(folder / "manifest.json"), "--output-dir", str(folder),
            "--arm", "flat_memory"]
    bank = FlatMemoryBank(1)
    bank.save(folder / "external.json")
    g1_eval.main([*args, "--flat-memory-bank", str(folder / "external.json")])
    summary = json.loads(capsys.readouterr().out)
    assert summary["flat_memory_bank_sha256"] == bank.bank_sha256()
    assert summary["trained_arms"] == [] and summary["flat_memory_ops"]["invalid"] == 1
    g1_eval.main(args)
    assert json.loads(capsys.readouterr().out)["flat_memory_bank_sha256"] == (
        build_offline_flat_memory_bank(release).bank_sha256())
    path = folder / "g1_adapter.json"
    args.extend(["--adapter", str(folder)])
    training.write_json(path, {"stage": "sft_flat_memory"})
    with pytest.raises(ValueError, match="arm"):
        g1_eval.main(args)
    valid = dict(stage="sft_flat_memory", arm="flat_memory", manifest_digest=release.manifest_digest(),
                 flat_memory_bank_sha256=bank.bank_sha256(), adapter_sha256=training.weights_sha256(model.trainable))
    training.write_json(path, valid)
    g1_eval.main([*args, "--flat-memory-bank", str(folder / "external.json")])
    assert calls == [True, True, False]
    for stamp in (dict(stage="sft"), dict(arm=None), dict(arm="hegel_o2o"), dict(manifest_digest="wrong"),
                  dict(arm="flat_memory", flat_memory_bank_sha256="wrong")):
        training.write_json(path, {**valid, **stamp})
        with pytest.raises(ValueError):
            g1_eval.main(args)

    model.adapter_arm = "flat_memory"
    model.adapter_path = folder
    model.flat_memory_bank_sha256 = bank.bank_sha256()
    bank.save(folder / "flat_memory_bank.json")
    training.write_json(path, valid)
    report = g1_eval.evaluate(release, "flat_memory", output_dir=folder, model=model)
    assert report["trained_arms"] == ["flat_memory"] and report["flat_memory_bank_sha256"] == bank.bank_sha256()
    with pytest.raises(ValueError, match="SHA-256"):
        g1_eval.evaluate(release, "flat_memory", output_dir=folder, model=model,
                         flat_memory_bank=FlatMemoryBank())
    with pytest.raises(ValueError, match="arm"):
        g1_eval.evaluate(release, "hegel_o2o", output_dir=folder, model=model)


def _rival_model(*args, **kwargs):
    """Give the four-token LM envelope-bearing wire tokens for cached sampling."""
    bundle = _tiny_model(*args, **kwargs)
    tokenizer = bundle.tokenizer
    encode, decode = tokenizer.encode, tokenizer.decode

    def encode_response(text, *, add_special_tokens):
        if text.startswith(("<mem>", "<reason>")):
            return [i % 3 for i in text.encode()]
        tokenizer.flat = text.startswith("Use flat memory")
        return encode(text, add_special_tokens=add_special_tokens)

    def decode_response(ids, **kwargs):
        envelope = '<mem>{"op":"ADD","text":"sampled"}</mem>' if tokenizer.flat else "<reason>ok</reason>"
        return envelope + decode(ids, **kwargs)

    tokenizer.encode, tokenizer.decode = encode_response, decode_response
    return bundle


@pytest.mark.parametrize("stage", ["sft", "rloo"])
@pytest.mark.parametrize("checkpoint", ["directory", ".pt"])
def test_trained_flat_memory_requires_saved_bank(folder, monkeypatch, stage, checkpoint):
    release = build_release_manifest(14, 3, 1, 0)
    manifest = folder / "manifest.json"
    save_release_manifest(release, manifest)
    # Reconstruction would give the identical digest, but cannot establish provenance.
    bank = build_offline_flat_memory_bank(release)
    arm = training.TrainingArm("flat_memory", bank)
    model = _rival_model()
    monkeypatch.setattr(_g1_model, "compute_dtype", lambda *args: torch.float16)
    model.digests, _, _ = _stub_qlora(monkeypatch)
    if checkpoint == "directory":
        adapter = folder
        raw = {"lora.weight": model.model.lora.default.weight.detach().clone()}
        monkeypatch.setattr(model.model, "save_pretrained", lambda *a, **kw: None, raising=False)
        monkeypatch.setitem(sys.modules, "safetensors.torch",
                            SimpleNamespace(load_file=lambda path, device: raw))
        arm.export(model, folder, stage, release.manifest_digest())
    else:
        adapter = folder / "latest.pt"
        training.save_checkpoint(adapter, model, *training.make_optimizer(model, .001, 1),
                                 stage=arm.stage(stage), manifest_digest=release.manifest_digest(),
                                 global_step=1, epoch=1, dataset_cursor=0, extra={"config": arm.metadata()},
                                 flat_memory_bank=bank)
    monkeypatch.setattr(g1_eval, "build_offline_flat_memory_bank",
                        lambda _: pytest.fail("Reconstructed a trained bank"))
    args = ["--manifest-path", str(manifest), "--output-dir", str(folder),
            "--arm", "flat_memory", "--adapter", str(adapter)]
    saved, external = folder / "flat_memory_bank.json", folder / "external.json"
    summary = folder / "eval_summary.json"
    loaded = _g1_model.load_model(adapter=adapter)
    assert loaded.flat_memory_bank_sha256 == bank.bank_sha256()
    g1_eval.main(args)
    assert _read_json(summary)["flat_memory_bank_sha256"] == bank.bank_sha256()
    missing = ("Trained flat_memory evaluation requires the saved flat_memory_bank.json "
               "matching the checkpoint digest")
    with pytest.raises(ValueError) as error:
        g1_eval.main([*args, "--flat-memory-bank", str(external)])
    assert str(error.value) == missing
    with pytest.raises(ValueError, match="flat_memory_bank.json"):
        _g1_model.load_model(adapter=adapter, flat_memory_bank_path=external)
    saved.rename(external)
    with pytest.raises(ValueError, match="flat_memory_bank.json"):
        _g1_model.load_model(adapter=adapter)
    with pytest.raises(ValueError) as error:
        g1_eval.main(args)
    assert str(error.value) == missing
    with pytest.raises(ValueError) as error:
        g1_eval.evaluate(release, "flat_memory", model=loaded, output_dir=folder)
    assert str(error.value) == missing
    relocated = _g1_model.load_model(adapter=adapter, flat_memory_bank_path=external)
    report = g1_eval.evaluate(release, "flat_memory", model=relocated, output_dir=folder)
    assert report["flat_memory_bank_sha256"] == bank.bank_sha256()
    g1_eval.main([*args, "--flat-memory-bank", str(external)])
    assert _read_json(summary)["flat_memory_bank_sha256"] == bank.bank_sha256()
    FlatMemoryBank(1).save(external)
    with pytest.raises(ValueError, match="SHA-256"):
        _g1_model.load_model(adapter=adapter, flat_memory_bank_path=external)
    with pytest.raises(ValueError, match="SHA-256"):
        g1_eval.main([*args, "--flat-memory-bank", str(external)])
    external.rename(saved)
    with pytest.raises(ValueError, match="SHA-256"):
        _g1_model.load_model(adapter=adapter)


@pytest.mark.parametrize("train_count", [0, 3])
def test_frozen_flat_memory_without_bank(folder, train_count):
    release = build_release_manifest(14, train_count, 1, 0)
    model = _rival_model()
    model.model.disable_adapter = nullcontext  # The tiny LM already has zero adapter weights.
    report = g1_eval.evaluate(release, "flat_memory", model=model, output_dir=folder)
    expected = build_offline_flat_memory_bank(release) if train_count else FlatMemoryBank()
    assert report["trained_arms"] == []
    assert report["flat_memory_bank_sha256"] == expected.bank_sha256()


@pytest.mark.parametrize("arm", RIVAL_ARMS)
def test_sft_then_rloo_cli_exact_midrun_resume(arm, folder, monkeypatch, capsys):
    release = build_release_manifest(2, 4, 2, 1)
    manifest = folder / "manifest.json"
    save_release_manifest(release, manifest)
    digest = release.manifest_digest()
    monkeypatch.setattr(training, "device", lambda: torch.device("cpu"))
    monkeypatch.setattr(train_rivals, "load_model", _rival_model)

    def save_export(self, directory, **kwargs):
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({"lora.weight": self.lora.default.weight.detach()},
                   directory / "adapter_model.safetensors")

    monkeypatch.setattr(_TinyLM, "save_pretrained", save_export, raising=False)
    monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(
        load_file=lambda path, device: torch.load(path, map_location=device, weights_only=True)))
    save = training.save_checkpoint

    def keep_first(path, *args, **kwargs):
        save(path, *args, **kwargs)
        if kwargs["global_step"] == 1:
            shutil.copyfile(path, path.with_name("first.pt"))

    monkeypatch.setattr(training, "save_checkpoint", keep_first)
    base = ["--arm", arm, "--manifest-path", str(manifest), "--manifest-digest", digest,
            "--save-steps", "1", "--seed", "7"]
    sft_dir = folder / "sft" / "final_adapter"
    reference = _tiny_model().verify_reference()
    for stage, flags in (
        ("sft", ["--grad-accum-steps", "3", "--max-memory-entries", "3"]),
        ("rloo", ["--adapter", str(sft_dir), "--groups-per-rank", "2", "--updates", "2",
                  "--max-turns", "2", "--max-new-tokens", "2", "--eval-steps", "0,2"]),
    ):
        args = [*base, "--stage", stage, *flags]
        full, resumed = folder / stage, folder / f"resumed_{stage}"
        train_rivals.main([*args, "--ckpt-dir", str(full)])
        stdout = capsys.readouterr().out
        with monkeypatch.context() as resume:
            resume.setattr(train_rivals, "build_offline_flat_memory_bank",
                           lambda *a, **kw: pytest.fail("Rebuilt TRAIN bank on resume"))
            train_rivals.main([*args, "--ckpt-dir", str(resumed), "--resume-from", str(full / "first.pt")])
        capsys.readouterr()
        summary = _read_json(full / f"{stage}_summary.json")
        assert summary == _read_json(resumed / f"{stage}_summary.json")
        assert summary["arm"] == arm and summary["steps"] > 1 and all(k in summary for k in PEAKS)
        assert summary["reference_sha256"] == reference
        checkpoint = torch.load(full / "latest.pt", weights_only=True)
        restart = torch.load(resumed / "latest.pt", weights_only=True)
        assert checkpoint["adapter_sha256"] == restart["adapter_sha256"] != reference
        assert checkpoint["stage"] == f"{stage}_{arm}" and checkpoint["reference_sha256"] == reference
        assert checkpoint["dual_multipliers"] == restart["dual_multipliers"]
        assert torch.equal(checkpoint["rng"][0]["cpu"], restart["rng"][0]["cpu"])
        stamp = _read_json(full / "final_adapter/g1_adapter.json")
        assert stamp["stage"] == f"{stage}_{arm}" and stamp["arm"] == arm
        assert stamp["manifest_digest"] == digest and stamp["adapter_sha256"] == checkpoint["adapter_sha256"]
        reference = stamp["adapter_sha256"]
        if arm == "flat_memory":
            bank = FlatMemoryBank.load(full / "final_adapter/flat_memory_bank.json",
                                       expected_sha256=stamp["flat_memory_bank_sha256"])
            for directory in (full, resumed):
                FlatMemoryBank.load(directory / "flat_memory_bank.json",
                                    expected_sha256=checkpoint["flat_memory_bank_sha256"])
            assert bank.max_entries == 3 and bank.bank_sha256() == summary["flat_memory_bank_sha256"]
            assert bank.bank_sha256() == FlatMemoryBank.load(sft_dir / "flat_memory_bank.json").bank_sha256()
            if stage == "sft":
                options = train_rivals._parse_args([*base, "--stage", "rloo", "--sft-adapter",
                                                    str(full / "latest.pt")])
                assert train_rivals._training_arm(options, release).bank.to_dict() == bank.to_dict()
        if stage == "sft":
            assert summary["tokens"] > 0 and all(map(math.isfinite, summary["loss_curve"]))
            assert summary["overflow_skips"] == summary["config"]["design_b_pairs"] == 0
        else:
            progress = [json.loads(line.removeprefix("SCHEDULEURM_PROGRESS ")) for line in stdout.splitlines()]
            assert progress == summary["history"] and len(progress) == 2
            assert all(m["trajectories"] == 8 and m["updated"] and math.isfinite(m["grad_norm"])
                       for m in progress)
            assert any(m["grad_norm"] > 0 for m in progress)
            for step in (0, 2):
                dev = _read_json(full / f"step_{step}/eval_summary.json")
                assert dev["split"] == "dev" and dev["episodes"] == 2 and dev["trained_arms"] == [arm]
                assert dev["adapter_sha256"] == _read_json(
                    full / f"step_{step}/adapter/g1_adapter.json")["adapter_sha256"]
                if arm == "flat_memory":
                    assert dev["flat_memory_bank_sha256"] == summary["flat_memory_bank_sha256"]
    with pytest.raises(ValueError, match="stage"):
        train_rivals.main([*args, "--ckpt-dir", str(folder / "bad"),
                           "--resume-from", str(folder / "sft/latest.pt")])
    if arm == "flat_memory":
        FlatMemoryBank().save(sft_dir / "flat_memory_bank.json")
        with pytest.raises(ValueError, match="SHA-256"):
            train_rivals.main([*args, "--ckpt-dir", str(folder / "bad")])
    else:
        training.write_json(sft_dir / "g1_adapter.json", dict(arm="flat_memory"))
        with pytest.raises(ValueError, match="arm"):
            train_rivals.main([*args, "--ckpt-dir", str(folder / "bad")])


@pytest.mark.parametrize("name", RIVAL_ARMS)
def test_ragged_rival_update_replays_envelopes_and_uses_fixed_normalizer(name, monkeypatch):
    bank = FlatMemoryBank() if name == "flat_memory" else None
    arm = training.TrainingArm(name, bank)
    model = _rival_model()
    with torch.no_grad():
        model.model.lora.default.weight[0, 0] = .25
    initial = model.verify_reference()
    spec = make_family_spec("D1", "aligned")
    # Two single-turn siblings and two two-turn siblings, starting from identical memory.
    choices = iter([0, 1, 0, 1, 0, 0])
    monkeypatch.setattr(torch, "multinomial", lambda *a, **kw: torch.tensor([[next(choices)]]))
    group = train_rloo.sample_group(model, spec, arm=arm)
    assert [len(r.turns) for r in group] == [1, 2, 2, 1]
    assert all(" p=" not in t.prompt for r in group for t in r.turns)
    assert all(t.text.startswith("<mem>" if bank else "<reason>") for r in group for t in r.turns)
    if bank:
        assert not bank.entries and all("sampled" not in r.turns[0].prompt for r in group)
        assert "sampled" in group[1].turns[1].prompt
    dual = dict.fromkeys(CONSTRAINTS.keys, Fraction())
    scores = [train_rloo.compute_lagrangian_surrogate(
        r.outcome.net_utility, r.outcome.violations, dual) for r in group]
    advantages = train_rloo.compute_rloo_advantages(scores)

    def replay(reference):
        return [[model.score(t.prefix_ids, t.actor_ids, reference=reference)
                 for t in r.turns] for r in group]

    dense = variable_length_rloo_loss(replay(False), replay(True), advantages, length_normalizer=384.)
    grad, = torch.autograd.grad(dense, model.model.lora.default.weight)
    monkeypatch.setattr(train_rloo, "sample_group", lambda *a, **kw: group)
    step = training.optimizer_step

    def check_gradient(optimizer, scaler, scheduler):
        actual = model.model.lora.default.weight.grad / scaler.get_scale()
        torch.testing.assert_close(actual, grad, rtol=1e-5, atol=1e-9)
        return step(optimizer, scaler, scheduler)

    monkeypatch.setattr(training, "optimizer_step", check_gradient)
    optim = training.make_optimizer(model, .001, 1)
    _, metrics = train_rloo.rloo_update(model, [spec], dual, *optim, arm=arm)
    assert metrics["loss"] == pytest.approx(dense.item()) and metrics["tokens"] == 6
    assert metrics["grad_norm"] > 0 and model.verify_reference() == initial
