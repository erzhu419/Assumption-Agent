"""C3-P2e TRAIN-only ID-role counterbalancing and four-rank campaign tests."""

from collections import Counter, defaultdict
from copy import deepcopy
from decimal import Decimal
import fcntl
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hegel_o2o import _g1_training as training
from hegel_o2o._g1_model import ModelBundle
from hegel_o2o.cross_domain_revision import (
    families, memory, neural_data, neural_eval, neural_protocol, neural_train,
    route_b_data, route_b_protocol, route_b_runner, route_c_data, route_c_runner,
    route_c_p2_data as original, route_c_p2_protocol as p2, route_c_p2_runner as p2_runner,
    route_c_p2b_protocol as p2b, route_c_p2b_runner as p2b_runner,
    route_c_p2c_data as curriculum, route_c_p2c_protocol as p2c, route_c_p2c_runner as p2c_runner,
    route_c_p2d_data as d, route_c_p2d_protocol as p2d, route_c_p2d_runner as p2d_runner,
    route_c_p2e_data as data, route_c_p2e_protocol as protocol, route_c_p2e_runner as runner,
)


PREFIX = "xpsr96_route_c_c3p2e_"
CERT = PREFIX + "cpu_certificate.json"
PLAN = "90fcb007beb304ed7bc748430a529b2f9078d6f924f43e1abe8f9f77b970b904"
ORIGINS = "37c0a6df7054488cc6b209cf069d23c4d8d72e5d96cd0bb7652bb854ff518209"
STAGES = ("canary", "train", "diag_eval", "exec_eval")
CUBES = ("train_ref", "standard_val", "reordered_val")
DIAGNOSTICS = (*CUBES, "recovery_probes", "id_renaming_pairs")
ORDER = "a429f4a3e49725c1f5d54c0f103e13ad2b91b5d604888e4f4e0ba0bffe00a29c"
GRAD_STEPS = (1, 64, 128, 192, 256, 320, 384)
BLOCKS = ("train_block0", "train_block1", "train_block2")
DOMAINS = ("D1", "D2", "D3")
BINDINGS = ("T0", "T1", "Q0", "Q1")
MARGINS = ("copy_t_margin", "copy_q_margin", "selected_bit_margin")
DIGITS = {"0": 15, "1": 16}
VERBS = dict(W=54, R=49, O=46, L=43, S=50, A=32)
MODULES = (original, p2, p2_runner, p2b, p2b_runner, curriculum, p2c, p2c_runner, d, p2d, p2d_runner,
           data, protocol, runner)


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _guard_dev(patch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected population access")

    for module in (families, neural_data, neural_eval, neural_train, route_b_data, route_b_runner,
                   route_c_data, route_c_runner, *MODULES):
        patch.setattr(module, "generate_xpsr96_worlds", forbidden, raising=False)


@pytest.fixture(scope="module")
def certified(tmp_path_factory):
    directory = tmp_path_factory.mktemp("c3p2e")
    model = Path(os.getenv("XPSR96_TOKENIZER_DIR") or Path.home() / ".cache" / "xpsr96_pinned_qwen_tok")
    published = directory / "published.json"
    source = SimpleNamespace()
    audit = data.audit_original_p2d_id_shortcut

    def capture(batches):
        result = audit(batches)
        if not hasattr(source, "batches"):
            source.batches = batches
            source.shortcut = result
        return result

    with pytest.MonkeyPatch.context() as patch:
        _guard_dev(patch)
        patch.setattr(data, "audit_original_p2d_id_shortcut", capture)
        data.certify_route_c_c3p2e_cpu(model, out_path=published, datasets_dir=directory)
        assert published.read_bytes() == (directory / CERT).read_bytes()
        cert = json.loads(published.read_bytes())
        banks = data.load_c3p2e_datasets(directory, cert)
    rows = {name: bank["rows"] for name, bank in banks.items()}
    blocks = [rows[k] for k in BLOCKS]
    paired = [block[i:i + 32] for block in blocks for i in range(0, len(block), 32)]
    return SimpleNamespace(directory=directory, report=cert, banks=banks, rows=rows, blocks=blocks,
                           paired=paired, source=source, tokenizer=neural_protocol.load_xpsr_tokenizer(model))


def test_custody_and_frozen_evaluation_banks(certified):
    cert = certified.report
    assert cert["passed"] and cert["protocol"] == protocol.ROUTE_C_C3P2E_PROTOCOL == PREFIX + "v1"
    assert cert["dev_openings"] == cert["rloo_updates"] == cert["custody"]["dev_openings"] == 0
    assert cert["val_seed"] == route_c_data.VAL_SEED == 2002
    assert cert["custody"]["passed"] and not any(cert["custody"]["overlap"].values())
    assert cert["source_adapter_sha256"] == p2.SOURCE_ADAPTER_SHA256
    assert cert["source_parent_ledger_sha256"] == p2.SOURCE_PARENT_LEDGER_SHA256
    assert len(cert["implementation_files_sha256"]) == 14
    assert cert["implementation_files_sha256"] == protocol.current_p2e_implementation_files_sha256() == {
        Path(m.__file__).name: _sha(Path(m.__file__)) for m in MODULES}
    assert cert["tokenizer"]["pinned"] and cert["tokenizer"]["assets_verified"]
    assert cert["tokenizer"]["asset_sha256"] == neural_protocol.PINNED_QWEN3_4B_ASSET_SHA256
    frozen = json.loads(p2d_runner._PUBLISHED_P2D_CERTIFICATE.read_bytes())
    assert cert["frozen_p2_cpu_certificate_sha256"] == p2c.FROZEN_P2_CPU_CERTIFICATE_SHA256
    assert cert["source_p2_eval_dataset_sha256s"] == p2c.FROZEN_P2_EVAL_DATASET_SHA256S
    assert cert["source_p2_eval_prompt_sha256s"] == frozen["source_p2_eval_prompt_sha256s"]
    assert len(cert["source_p2_eval_prompt_sha256s"]) == 5
    for name, digest in cert["source_p2_eval_prompt_sha256s"].items():
        prompts = [turn["prompt_text"] for turn in d._turns(certified.rows[name])]
        assert neural_data._digest(prompts) == digest
    assert {k: len(v) for k, v in certified.rows.items()} == data.DATASET_SIZES_P2E == dict(
        train_block0=4096, train_block1=4096, train_block2=4096, train_ref_cubes=384,
        standard_val_cubes=1536, reordered_val_cubes=1536, val_recovery_probes=256,
        val_exec_subset=288, val_id_renaming_pairs=192)
    assert cert["preflight"]["passed"]
    for k in ("conflicts", "train_val_prompt_overlap", "prompt_overflows", "action_overflows"):
        assert cert["preflight"][k] == 0
    prompts, targets = defaultdict(set), {}
    for name, bank in certified.banks.items():
        for turn in d._turns(bank["rows"]):
            prompt, action = turn["prompt_text"], turn["action_text"]
            assert targets.setdefault(prompt, action) == action
            prompts[name].add(prompt)
    train = set.union(*(prompts[name] for name in BLOCKS))
    validation = set.union(*(v for name, v in prompts.items() if not name.startswith("train")))
    assert train.isdisjoint(validation) and prompts["train_ref_cubes"].isdisjoint(validation)
    assert len(train & prompts["train_ref_cubes"]) == cert["preflight"]["train_ref_prompt_overlap"]
    overlap = {k: len(train & values) for k, values in prompts.items() if k not in BLOCKS}
    assert cert["preflight"]["train_eval_prompt_overlap"] == overlap
    assert cert["preflight"]["all_six_eval_banks_disjoint"] is (not any(overlap.values()))
    renamed = {t["prompt_text"] for b in certified.blocks for r in b if r["p2e_renamed"] for t in d._turns([r])}
    assert renamed.isdisjoint(validation | prompts["train_ref_cubes"])


def test_pinned_actor_partition_and_supervision_totals(certified):
    cert = certified.report
    assert d.P2D_CHECK_FIELDS == ("copy_t", "copy_q", *original.CHECK_FIELDS)
    assert d.P2D_SIX_FIELDS == original.CHECK_FIELDS[1:]
    assert cert["digit_token_ids"] == DIGITS and cert["verb_token_ids"] == VERBS
    longest = fastest = tokens = 0
    for name, bank in certified.banks.items():
        assert bank["protocol"] == cert["protocol"]
        assert bank["split"] == ("xpsr_train_b1b" if name.startswith("train") else "xpsr_train_c3p1_val")
        if name in BLOCKS:
            tokens += sum(len(r["actor_ids"]) for r in bank["rows"])
        for r in d._turns(bank["rows"]):
            prompt = r["prompt_text"]
            ids = r["actor_ids"]
            decision = r["decision_token_index"]
            longest = max(longest, len(ids))
            assert ids[decision - 1:decision + 1] == [1183, VERBS[r["verb"]]]
            assert ids[-1] == certified.tokenizer.eos_token_id
            required = original.requires_check_prefix(prompt)
            assert r["check_required"] is required
            fields = r["check_field_indices"]
            seen = [decision, *r["wrapper_indices"], *r["wire_indices"]]
            if required:
                fastest = max(fastest, decision + 1)
                assert set(fields) == set(d.P2D_CHECK_FIELDS)
                assert len(fields["scope_bound"]) == 2
                view = memory.decode_prompt(prompt)
                expected = [str(view["bound"][s]) for s in "TQ"]
                assert r["copy_bits"] == expected
                assert r["full_operands"] == expected + r["operands"]
                assert r["full_operands"] == expected + list(original.extract_check_operands(prompt, "hegel"))
                assert r["full_operands"] == list(d.extract_p2d_check_operands(prompt, "hegel"))
                for field, digit in zip(("copy_t", "copy_q"), expected, strict=True):
                    i, = fields[field]
                    assert ids[i] == DIGITS[digit] and i - 1 in r["wrapper_indices"]
                for span in fields.values():
                    seen.extend(span)
            else:
                assert r["copy_bits"] is r["full_operands"] is r["operands"] is None
                assert not fields and not r["wrapper_indices"] and r["action_text"].startswith('["')
            assert sorted(seen) == list(range(len(ids)))
    assert longest == cert["max_action_tokens"] == 93
    assert fastest == cert["max_check_plus_verb_tokens"] == 20
    assert fastest + 4 == cert["fast_max_new_tokens"] == protocol.EXPECTED_P2E_FAST_MAX_NEW_TOKENS == 24
    assert tokens == cert["total_supervised_actor_tokens"] == protocol.EXPECTED_P2E_SUPERVISED_ACTOR_TOKENS == 571005


def _swapped(ops):
    result = list(ops)
    result[1], result[4] = result[4], result[1]
    return result


def test_original_dag_and_exact_crossed_plan(certified):
    cert, source = certified.report, certified.source
    batches, audit = source.batches, source.shortcut
    assert d.c3p2d_origin_indices_sha256(batches) == cert["origin_indices_sha256"] == ORIGINS
    assert d.c3p2d_schedule_order_sha256(batches) == cert["source_p2d_schedule_order_sha256"] == ORDER
    assert cert["source_p2c_plan_sha256"] == p2c.EXPECTED_P2C_PLAN_SHA256
    assert cert["original_p2d_id_shortcut"] == audit
    assert audit["check_rows"] == audit["correct_by_global_id_priority"] == 7168
    assert audit["distinct_ids"] == 59 and audit["unordered_pairs"] == 46
    priority = {name: i for i, name in enumerate(audit["priority"])}
    for batch in batches:
        for row in batch:
            if row["check_required"]:
                assert priority[row["operands"][1]] < priority[row["operands"][4]]
    plan = data.make_c3p2e_plan(batches)
    assert len(plan) == len(certified.paired) == 384
    signatures = []
    for step, (expected, observed) in enumerate(zip(plan, certified.paired, strict=True)):
        assert len(expected) == len(observed) == 32
        signatures.append([[r["origin_index"], int(r["p2e_renamed"])] for r in observed])
        for (src, renamed), row in zip(expected, observed, strict=True):
            assert row["origin_index"] == src["origin_index"]
            assert row["source_epoch"] == src["source_epoch"] == row["origin_index"] // 4096
            assert row["p2e_block"] == step // 128 and row["p2e_update_index"] == step
            assert row["p2e_renamed"] is renamed
            assert row["p2e_layout_preserving"] is src["p2c_canonical"]
            assert row["p2e_byte_canonical"] is (src["p2c_canonical"] and not renamed)
            assert row["copy_bits"] == src["copy_bits"]
            assert row["operands"] == (_swapped(src["operands"]) if renamed else src["operands"])
            assert row["action_text"].split("\n")[-1] == src["action_text"].split("\n")[-1]
            assert (row["prompt_text"] != src["prompt_text"]) is renamed
    assert neural_data._digest(signatures) == cert["plan_sha256"] == cert["p2e_plan_sha256"] == PLAN
    first = {r["origin_index"]: r for r in certified.blocks[0]}
    assert set(first) == {r["origin_index"] for r in certified.blocks[2]}
    for row in certified.blocks[2]:
        assert (row["p2e_renamed"] != first[row["origin_index"]]["p2e_renamed"]) is row["check_required"]


def test_microbatch_twins_and_loss_weighted_counterbalancing(certified):
    cert = certified.report
    audit = data.audit_c3p2e_blocks(certified.blocks)
    assert audit == cert["pairing_audit"]
    assert audit["p2e_plan_sha256"] == PLAN
    assert audit["p2e_schedule_order_sha256"] == cert["p2e_schedule_order_sha256"] == cert["schedule_order_sha256"]
    assert audit["total_supervised_actor_tokens"] == 571005
    counts, ids, ys = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    micros = checks = renamed = 0
    for step, batch in enumerate(certified.paired):
        rows = [r for r in batch if r["check_required"]]
        n = len(rows)
        assert n in (24, 32)
        assert sum(r["p2c_y"] for r in rows) == sum(r["p2e_renamed"] for r in rows) == n // 2
        checks += n
        renamed += sum(r["p2e_renamed"] for r in rows)
        for r in rows:
            a, b = r["operands"][1], r["operands"][4]
            assert a != b and r["p2c_mixed"] is (n == 24)
            cell = step // 128, r["bank"], tuple(sorted((a, b)))
            counts[cell][a] += 1
            ids[cell][a] += Fraction(1, n)
            ys[cell][r["p2c_y"]] += Fraction(1, n)
        for rank in range(4):
            stripe = batch[rank::4]
            for lo in (0, 4):
                micro = stripe[lo:lo + 4]
                check = [r for r in micro if r["check_required"]]
                assert len(check) in (2, 4)
                assert sum(r["p2c_y"] for r in check) == sum(r["p2e_renamed"] for r in check) == len(check) // 2
                for a, b in (micro[:2], micro[2:]):
                    assert a["bank"] == b["bank"]
                    if a["bank"] != "retention":
                        assert a["p2c_source_index"] == b["p2c_source_index"] and a["flips"] == b["flips"]
                        assert a["p2c_y"] != b["p2c_y"] and a["p2e_renamed"] != b["p2e_renamed"]
                        assert _swapped(a["operands"])[1:] == b["operands"][1:]
                micros += 1
    assert audit["presentations"] == 12288 and audit["balanced_updates"] == 384
    assert audit["balanced_rank_microbatches"] == audit["rank_microbatches_with_check"] == micros == 3072
    assert checks == audit["check_presentations"] == 10752 and renamed == audit["renamed"] == 5376
    assert sum(max(tab.values()) for tab in counts.values()) == audit["best_pair_lookup_hits"] == 5376
    assert audit["best_pair_lookup_rate"] == .5
    for table in (counts, ids, ys):
        for tab in table.values():
            assert len(tab) == 2
            assert {Fraction(value, sum(tab.values())) for value in tab.values()} == {Fraction(1, 2)}
    balance = audit["loss_weighted_balance"]
    assert balance == cert["loss_weighted_balance"] and balance["passed"]
    assert balance["id_role_exact"] == balance["y_exact"] == "1/2" and balance["cells"] == len(counts)
    assert len(audit["id_role_cells"]) == len(counts)
    for result in audit["id_role_cells"]:
        key = BLOCKS.index(result["block"]), result["bank"], tuple(result["unordered_pair"])
        assert counts[key] == result["active_counts"]
        assert sum(ids[key].values()) == Fraction(result["check_weight"])
        assert result["first_id_active_exact"] == result["y_exact"] == "1/2"
    for name in BLOCKS:
        layout = audit["layout_preserving_counts"][name]
        canonical = audit["byte_identical_canonical_counts"][name]
        assert layout == dict(routing=768, recovery=128, retention=512)
        assert canonical == Counter(r["bank"] for r in certified.rows[name] if r["p2e_byte_canonical"])
        assert canonical["routing"] < layout["routing"] and canonical["recovery"] < layout["recovery"]
        assert canonical["retention"] == layout["retention"]


def test_replay_and_host_operand_parity(certified):
    audit = certified.report["replay_audit"]
    assert audit["passed"] and audit["presentations"] == 12288
    assert audit["deliveries"] == 10752 and audit["delivered_rebindings"] == 2688
    assert audit["renamed"] == audit["hegel_generic_parity"] == 5376
    assert audit["outcome_mismatches"] == audit["host_operand_interventions"] == 0
    # Recreate a renamed routing prompt and each kind of recovery at the pre-command point.
    worlds = {w.world_id: w for w in original.generate_c3p2_train_worlds()}
    teacher = route_b_data.B1bPublicTeacher("hegel")
    seen = set()
    for block in certified.blocks:
        for row in block:
            category = row["bank"], row["t"], row["recovery"]
            if not row["p2e_renamed"] or category in seen:
                continue
            seen.add(category)
            k, t = row["scope"], row["t"]
            world = data.renamed_world(worlds[row["world_id"]], k)
            env = curriculum._clean_prefix(world, t)
            if t != 7:
                env = neural_data._flip_history(env, row["flips"])
            curriculum.relabel_clean_env(env, k, row["p2c_y"])
            curriculum.relabel_clean_env(env, "Q" if k == "T" else "T", row["p2c_peer"])
            if row["bank"] == "recovery":
                route_c_data._historical_write(env, peer=row["verb"] == "W")
            hegel = d.extract_p2d_check_operands(env.prompt("hegel"), "hegel")
            assert hegel == d.extract_p2d_check_operands(env.prompt("generic"), "generic")
            assert list(hegel) == row["full_operands"]
            assert teacher.act(env.prompt("hegel")) == json.loads(row["action_text"].split("\n")[-1])
            route_b_data._episode(env, teacher)
            assert env.outcomes[-1].delivery == 1 and env.outcomes[-1].sentinel_preserved
    assert {bank for bank, _, _ in seen} == {"routing", "recovery"}
    assert {rec for bank, _, rec in seen if bank == "recovery"} == set(original.RECOVERIES)


def test_block_audit_and_loader_reject_mutations(certified):
    blocks = [list(b) for b in certified.blocks]
    i = next(i for i, r in enumerate(blocks[0]) if r["check_required"])
    row = blocks[0][i]
    for change in (dict(operands=_swapped(row["operands"])), dict(p2e_renamed=not row["p2e_renamed"]),
                   dict(p2c_y=1 - row["p2c_y"]), dict(p2c_source_index=-1)):
        blocks[0][i] = dict(row, **change)
        with pytest.raises(ValueError):
            data.audit_c3p2e_blocks(blocks)
    for key in ("p2e_plan_sha256", "p2e_schedule_order_sha256", "origin_indices_sha256"):
        with pytest.raises(ValueError):
            data.load_c3p2e_datasets(certified.directory, dict(certified.report, **{key: "0" * 64}))
    forged = deepcopy(certified.report)
    forged["source_p2_eval_dataset_sha256s"]["train_ref_cubes"] = "0" * 64
    with pytest.raises(ValueError):
        data.load_c3p2e_datasets(certified.directory, forged)


def test_renamed_validation_pairs_cover_all_cubes_and_replay_exactly(certified):
    rows = certified.rows["val_id_renaming_pairs"]
    audit = certified.report["id_renaming_audit"]
    assert len(rows) == audit["pairs"] == audit["deliveries"] == audit["hegel_generic_parity"] == 192
    assert len({r["source_reordered_index"] for r in rows}) == 192
    assert len({r["parent_id"] for r in rows}) == audit["parents"] == 48
    groups = Counter(r["group_id"] for r in rows)
    assert len(groups) == audit["cubes"] == 96 and set(groups.values()) == {2}
    assert Counter(r["domain"] for r in rows) == audit["by_domain"] == dict.fromkeys(DOMAINS, 64)
    assert Counter(r["scope"] for r in rows) == audit["by_scope"] == dict(T=96, Q=96)
    assert Counter(r["operands"][0] for r in rows) == audit["by_binding"] == dict.fromkeys(BINDINGS, 48)
    assert Counter(r["verb"] for r in rows) == audit["by_verb"] == dict(W=96, R=48, O=48)
    for domain, label in product(DOMAINS, BINDINGS):
        cell = [r for r in rows if r["domain"] == domain and r["operands"][0] == label]
        assert len({r["group_id"] for r in cell}) == 8
        assert Counter(r["verb"] for r in cell) == dict(W=8, R=4, O=4)
        assert {tuple(r["flips"]) for r in cell} == set(product((0, 1), repeat=4))
    val = {w.world_id: w for w in route_c_data.generate_c3p1_val_worlds(16, 2002)}
    teacher = route_b_data.B1bPublicTeacher("hegel")
    for row in rows:
        src = certified.rows["reordered_val_cubes"][row["source_reordered_index"]]
        for key in ("group_id", "parent_id", "world_id", "t", "scope", "domain", "flips", "bound"):
            assert row[key] == src[key]
        assert row["original_prompt_sha256"] == sha256(src["prompt_text"].encode()).hexdigest()
        assert row["copy_bits"] == row["original_copy_bits"] == src["copy_bits"]
        assert row["verb"] == row["original_verb"] == src["verb"]
        assert row["original_operands"] == src["operands"] and row["operands"] == _swapped(src["operands"])
        assert row["action_text"].split("\n")[-1] == src["action_text"].split("\n")[-1]
        world = data.renamed_world(val[row["world_id"]], row["scope"])
        env = neural_data._flip_history(curriculum._clean_prefix(world, row["t"]), row["flips"])
        assert d.extract_p2d_check_operands(env.prompt("hegel"), "hegel") == d.extract_p2d_check_operands(
            env.prompt("generic"), "generic")
        first = route_b_data._episode(env, teacher)[0]
        assert env.outcomes[-1].delivery == 1
        expected = route_c_data._reordered(dict(first, group_id=src["group_id"]), src["bound"])
        assert expected["prompt_text"] == row["prompt_text"] != src["prompt_text"]
        assert d.format_p2d_check_action(expected["prompt_text"], json.loads(expected["action_text"])) == (
            row["action_text"])


def test_pair_lookup_rejects_stale_or_reused_originals(certified):
    rows = certified.rows["val_id_renaming_pairs"]
    originals = [dict(row, expected_operands=row["operands"], expected_copy_bits=row["copy_bits"],
                      prompt_sha256=sha256(row["prompt_text"].encode()).hexdigest())
                 for row in certified.rows["reordered_val_cubes"]]
    paired = runner._matching_originals(originals, rows)
    assert paired == [originals[r["source_reordered_index"]] for r in rows]
    for mutation in (dict(source_reordered_index=-1), dict(source_reordered_index=rows[1]["source_reordered_index"]),
                     dict(original_prompt_sha256="0" * 64), dict(original_operands=rows[0]["operands"]),
                     dict(original_copy_bits=[]), dict(original_verb="S")):
        with pytest.raises(ValueError):
            runner._matching_originals(originals, [dict(rows[0], **mutation), *rows[1:]])


def test_unordered_triples_distinguish_orientation_and_wrong_content():
    expected = ["T0", "71", "A", "A", "93", "B", "D"]
    a, b = expected[1:4], expected[4:7]

    def pred(label, first, second, *, valid=True):
        return dict(expected_operands=expected, operands=[label, *first, *second], check_syntax_valid=valid)

    rows = [pred("T0", a, b), pred("T0", b, a), pred("T1", b, a), pred("Q0", a, b),
            pred("T0", a, a), pred("T0", a, b, valid=False), pred("T0", a, b[:-1])]
    assert protocol.summarize_unordered_triples(rows) == dict(
        prompts=7, unordered_triples_correct_count=4, unordered_triples_correct_rate=4 / 7,
        exact_7_count=1, correct_sb_swapped_triples_count=1, wrong_sb_reoriented_triples_count=2,
        wrong_triples_count=3)


def _predictions():
    original, renamed = [], []
    for domain, label, mask in product(DOMAINS, BINDINGS, product((0, 1), repeat=4)):
        ops = [label, "71", "A", "A", "93", "B", "D"]
        bits = [label[-1], "0"] if label[0] == "T" else ["0", label[-1]]
        for bank, target in ((original, ops), (renamed, _swapped(ops))):
            bank.append(dict(world_id=f"{domain}-{label}", domain=domain, t=5 if label[0] == "T" else 6,
                             flips=list(mask), expected_operands=target, operands=target.copy(),
                             expected_copy_bits=bits, copy_bits=bits.copy(), check_syntax_valid=True,
                             verb="W", first_verb="W"))
    return original, renamed


def test_pair_metrics_score_both_members_and_keep_malformed_predictions():
    left, right = _predictions()
    summarize = protocol.summarize_p2e_id_renaming_pairs
    assert summarize(left, right) == summarize(left, right[::-1])
    left[0]["operands"][1] = "00"
    right[1]["operands"][4] = "00"
    right[2]["operands"][0] = "Q1"
    left[3]["first_verb"] = "R"
    right[4]["copy_bits"][0] = "1"
    right[5]["check_syntax_valid"] = False
    stats = summarize(left, right)
    assert stats["pairs"] == 192
    assert stats["both_active_id_correct_rate"] == stats["both_alt_id_correct_rate"] == 190 / 192
    assert stats["both_id_transformed_correct_rate"] == 189 / 192
    assert stats["both_selected_binding_correct_rate"] == 190 / 192
    assert stats["both_verb_correct_rate"] == 191 / 192
    assert stats["both_exact_7_rate"] == 188 / 192 and stats["both_exact_9_rate"] == 187 / 192
    for field, key, size in (("by_domain", "D1", 64), ("by_binding", "T0", 48), ("by_scope", "T", 96)):
        assert stats[field][key]["count"] == size
        assert stats[field][key]["both_id_transformed_correct_rate"] == (size - 3) / size
    with pytest.raises(ValueError):
        summarize(left[:-1], right[:-1])
    for change in (dict(world_id="unknown"), dict(t=7), dict(flips=[]), dict(domain="D3"),
                   dict(verb="O"), dict(expected_copy_bits=["1", "1"])):
        with pytest.raises(ValueError):
            summarize(left, [dict(right[0], **change), *right[1:]])
    for index in range(7):
        broken = list(right[0]["expected_operands"])
        broken[index] = "?"
        with pytest.raises(ValueError):
            summarize(left, [dict(right[0], expected_operands=broken), *right[1:]])


def _qualification_scores():
    scores = []
    for name, target in zip(CUBES, (.95, .90, .85), strict=True):
        keys = ("T_T1Q0", "Q_T1Q0", "Q_T0Q1") if name == "reordered_val" else ("T_T1Q0", "Q_T1Q0")
        strata = {key: dict(count=20, correct=17, accuracy=.85) for key in keys}
        summary = dict(copy_t_by_digit={k: dict(count=100, accuracy=.98) for k in "01"},
                       copy_q_by_digit={k: dict(count=100, accuracy=.98)
                                        for k in ("01" if name == "reordered_val" else "0")},
                       selected_binding_accuracy=target, discordant_selection_by_stratum=strata)
        scores.append(dict(check_syntax_valid_rate=.99, exact_operand_tuple_rate=target, first_verb_accuracy=.85,
                           w_accuracy=.95, r_accuracy=.75, o_accuracy=.75, active_pin_sensitivity=.70,
                           alternate_pin_sensitivity=.70, irrelevant_peer_invariance=.90,
                           worst_domain_role_accuracy=.75, verb_acc_given_exact_operands=.95, decision_nll=.5,
                           copy_and_selection=summary))
    return scores


def _recovery():
    return dict(prompts=256, by_class=dict.fromkeys(original.RECOVERIES, 1.),
                by_class_full=dict.fromkeys(original.RECOVERIES, 55 / 64),
                by_class_full_counts=dict.fromkeys(original.RECOVERIES, 55))


def _id_thresholds():
    return dict(pairs=192, both_active_id_correct_rate=.90, both_alt_id_correct_rate=.90,
                both_selected_binding_correct_rate=.95, both_verb_correct_rate=.90,
                by_domain={k: dict(count=64, both_id_transformed_correct_rate=.80) for k in DOMAINS})


def test_all_gates_and_classification_precedence():
    for name in ("evaluate_p2d_g1", "evaluate_p2d_g2", "summarize_p2d_copy_and_selection",
                 "summarize_p2b_cube_diagnostics", "summarize_paired_layout_equivariance"):
        assert getattr(protocol, name) is getattr(p2d, name)
    for name in ("_loss_terms_p2d", "_update_metrics_p2d", "_apply_turn_c3p2d", "_rollout_batch_c3p2d",
                 "_execute_shard", "_score_recovery"):
        assert getattr(runner, name) is getattr(p2d_runner, name)
    scores = _qualification_scores()
    execution = dict(ordinary_episodes=192, pin_orbit_episodes=96, parity_count=96, stale_deployments=0,
                     integrity_errors=0, host_operand_interventions=0, exec_valid_rate=.95, syntax_valid_rate=.99,
                     discovery_lift_rate=.95, first_verb_parity=1., decision_nll_abs_diff_max=.05)
    g1, g2, classify = protocol.evaluate_p2e_g1, protocol.evaluate_p2e_g2, protocol.evaluate_p2e_g3
    projection = g1(*scores)
    assert projection["passed"] and projection["id_renaming_passed"] is None
    assert projection["p2d_g1"]["recovery_passed"] is None
    diag = g1(*scores, recovery_probes=_recovery(), id_renaming_pairs=_id_thresholds())
    final = g2(execution, _recovery())
    assert diag["passed"] and diag["id_renaming_passed"] and all(diag["id_renaming_checks"].values())
    assert len(diag["id_renaming_checks"]) == 6
    assert diag["p2d_g1"] == p2d.evaluate_p2d_g1(*scores, recovery_probes=_recovery())
    assert diag["p2_g1"] == p2.evaluate_p2_g1(*scores)
    assert final["passed"] and final["recovery_passed"]
    assert final["p2d_g2"] == p2d.evaluate_p2d_g2(execution, _recovery())
    assert final["p2_g2"] == p2.evaluate_p2_g2(execution, _recovery())
    assert classify(diag, final) == "ADVANCE_TO_3ARM_C2"
    assert classify(None) == classify(diag) == classify(diag, final, technical_stop=True) == (
        "INCONCLUSIVE_TECHNICAL_STOP")
    failed = g2(dict(execution, host_operand_interventions=1), _recovery())
    assert classify(diag, failed) == "EXECUTION_INTEGRATION_BOTTLENECK"
    reduced = _recovery()
    name = original.RECOVERIES[0]
    reduced["by_class_full"][name] = 54 / 64
    reduced["by_class_full_counts"][name] = 54
    assert not g2(execution, reduced)["passed"]
    assert classify(g1(*scores, reduced, _id_thresholds())) == "GRAMMAR_INTERFERENCE"
    for key in ("pairs", "both_active_id_correct_rate", "both_alt_id_correct_rate",
                "both_selected_binding_correct_rate", "both_verb_correct_rate"):
        ids = _id_thresholds()
        ids[key] -= 1 if key == "pairs" else .00001
        failed = g1(*scores, _recovery(), ids)
        assert failed["p2d_g1"]["passed"] and failed["id_renaming_passed"] is False
        assert not failed["passed"] and classify(failed, final) == "ID_GROUNDING_BOTTLENECK"
    for bad in (dict(count=63), dict(both_id_transformed_correct_rate=.79999), None):
        ids = _id_thresholds()
        if bad is None:
            del ids["by_domain"]["D2"]
        else:
            ids["by_domain"]["D2"].update(bad)
        assert classify(g1(*scores, _recovery(), ids)) == "ID_GROUNDING_BOTTLENECK"
    scores[2]["decision_nll"] = .650001
    assert classify(g1(*scores, _recovery(), _id_thresholds())) == "GRAMMAR_INTERFERENCE"
    assert classify(g1(*scores, _recovery(), {})) == "ID_GROUNDING_BOTTLENECK"
    summary = scores[2]["copy_and_selection"]
    summary["selected_binding_accuracy"] = .84999
    assert classify(g1(*scores, _recovery(), {})) == "LOCAL_SELECTION_BOTTLENECK"
    summary["copy_q_by_digit"]["1"]["accuracy"] = .97999
    assert classify(g1(*scores, _recovery(), {})) == "COPY_EXTRACTION_BOTTLENECK"


def test_schedule_and_lr_boundaries():
    assert protocol.ROUTE_C_C3P2E_SCHEDULE == dict(
        updates=384, blocks=3, rows_per_block=4096, total_presentations=12288, batch_size=32,
        micro_batch_size=4, lr=5e-5, min_lr=1e-5, warmup_steps=16, constant_until_step=320,
        max_grad_norm=1., precision="fp16", check_weight=.35, verb_weight=.4, wire_weight=.25)
    assert protocol.ROUTE_C_C3P2E_GRAD_DIAG_STEPS == GRAD_STEPS
    lr = protocol.c3p2e_lr_multiplier
    for i in range(1, 385):
        expected = min(i / 16, 1.) if i <= 320 else .2 + .4 * (1 + math.cos(math.pi * (i - 320) / 64))
        assert lr(i) == pytest.approx(expected)
    assert lr(384) == pytest.approx(.2)
    for invalid in (0, True, 1., 385, -1):
        with pytest.raises(ValueError):
            lr(invalid)


def test_budget_repricing_reserve_and_cli():
    assert protocol.ROUTE_C_C3P2E_STAGE_CAPS == dict(canary=.20, train=2.05, diag_eval=.55, exec_eval=.85, total=3.65)
    assert protocol.ROUTE_C_C3P2E_MARGIN_SECONDS == 30.
    assert protocol.ROUTE_C_C3P2E_NVML_LIMIT_BYTES == 9_500_000_000
    price, budget = protocol.c3p2e_repricing, protocol.check_c3p2e_budget
    exact = price(.20, 2.05, .55, .85)
    assert exact["repricing_passed"] and exact["pre_exec_proj_gpu_h"] == 2.80
    assert exact["total_proj_gpu_h"] == 3.65
    assert price(.15, 1.9, .70, .90)["repricing_passed"]
    assert price(.15, 1.9, .75, .10)["repricing_passed"]
    assert not price(.15, 1.9, Decimal(".750000000000000001"), .10)["repricing_passed"]
    assert not price(.15, 1.9, .75, Decimal(".850000000000000001"))["repricing_passed"]
    assert budget("diag_eval", 2.25) == .55 and budget("exec_eval", 2.80) == .85
    for costs in ((.201, 1., .5, .5), (.1, 2.051, .5, .5), (.15, 1.9, .751, .5), (.15, 1.9, .70, .901)):
        assert not price(*costs)["repricing_passed"]
    for value in (math.inf, math.nan, True, -.1):
        with pytest.raises(ValueError):
            price(.1, 1., .5, value)
    parser = runner._parser()
    assert parser.parse_args(["certify-cpu", "--model", "qwen"]).out.name == CERT
    assert parser.parse_args(["build-datasets", "--out-dir", "banks"]).out_dir == Path("banks")
    for stage, prior, cap in zip(STAGES, (0., .1, 2.05, 2.75), (.20, 2.05, .75, .90), strict=True):
        assert budget(stage, prior, cap) == pytest.approx(cap)
        with pytest.raises(ValueError):
            budget(stage, prior, cap + 1e-6)
        command = stage.replace("_", "-") + "-c3p2e"
        args = parser.parse_args([command, "--model", "qwen", "--out-dir", "run", "--datasets-dir", "banks",
                                  "--parent-ledger", "parent.json", "--source-adapter", "adapter.pt",
                                  "--prior-gpu-hours", str(prior)])
        assert args.command == command and args.prior_gpu_hours == prior


BINDING = dict(source_adapter_sha256=p2.SOURCE_ADAPTER_SHA256,
               source_parent_ledger_sha256=p2.SOURCE_PARENT_LEDGER_SHA256,
               cpu_certificate_sha256=sha256(b"test certificate").hexdigest())
TRAINED = sha256(b"test adapter").hexdigest()


@pytest.fixture
def clocked(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    return protocol.RouteCC3P2ELedger(tmp_path / protocol.ROUTE_C_C3P2E_LEDGER_NAME), clock


def _advance(clocked, through, *, fault=None):
    ledger, clock = clocked
    for stage, wall, allowance in zip(STAGES, (135, 1710, 675, 765), (180, 1845, 675, 765), strict=True):
        with ledger.stage(stage, **BINDING) as ticket:
            assert ticket["deadline"] - clock.now == pytest.approx(allowance - 30)
            with ledger.lock_path.open("a") as lock, pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if stage == "canary":
                ticket["metadata"] = lambda t: protocol.c3p2e_repricing(t["gpu_hours"], 1.90, .75, .85)
            elif stage == "train":
                ticket["metadata"] = dict(adapter_sha256=TRAINED)
            elif stage == "diag_eval":
                passed = fault != "failed_gate"
                gate = dict(passed=passed, id_renaming_passed=True, p2d_g1=dict(recovery_passed=True))
                body = dict(ledger_id=ticket["ledger_id"], adapter_sha256=TRAINED, p2e_diag_passed=passed,
                            protocol=protocol.ROUTE_C_C3P2E_PROTOCOL, p2e_g1=gate)
                if fault == "wrong_protocol":
                    body["protocol"] = p2b.ROUTE_C_C3P2B_PROTOCOL
                elif fault == "recovery_failed":
                    gate["p2d_g1"]["recovery_passed"] = False
                elif fault == "id_failed":
                    gate["id_renaming_passed"] = False
                elif fault == "id_missing":
                    del gate["id_renaming_passed"]
                elif fault == "id_nonbool":
                    gate["id_renaming_passed"] = 1
                elif fault == "receipt_failed":
                    body["p2e_diag_passed"] = False
                elif fault == "wrong_ledger":
                    body["ledger_id"] = "different-campaign"
                elif fault == "inconsistent_gate":
                    body["p2e_g1"]["passed"] = False
                receipt = protocol.sign_c3p2e_diag_receipt(body, ledger.key_path)
                assert protocol.verify_c3p2e_diag_receipt(receipt, ledger.key_path)
                if fault == "tamper":
                    body.update(extra=True)
                    receipt.update(extra=True, receipt_sha256=neural_data._digest(body))
                    assert not protocol.verify_c3p2e_diag_receipt(receipt, ledger.key_path)
                training.write_json(ledger.receipt_path, receipt)
                ticket["metadata"] = dict(p2e_diag_passed=passed, diag_gate_receipt_sha256=_sha(ledger.receipt_path))
            clock.now += wall
        if stage == through:
            return


def test_ledger_exact_boundary_key_and_canonical_digest(clocked):
    ledger, _ = clocked
    _advance(clocked, "exec_eval")
    state = ledger.verify_no_overruns()
    assert state["total_spent"] == 3.65
    assert ledger.path.name == PREFIX + "gpu_hours.json"
    assert ledger.key_path.name == PREFIX + "receipt_key.hex"
    assert ledger.receipt_path.name == PREFIX + "diag_gate_receipt.json"
    assert {k: path.name for k, path in ledger.marker_paths.items()} == {
        stage: PREFIX + stage + "_consumed.json" for stage in STAGES[1:]}
    assert state["stage_spent"] == dict(canary=.15, train=1.9, diag_eval=.75, exec_eval=.85)
    digest = state.pop("ledger_sha256")
    assert digest == neural_data._digest(state)
    assert ledger.key_path.stat().st_mode & 0o777 == 0o600 and ledger.key_path.stat().st_nlink == 1
    assert ledger.key_path.read_text() not in ledger.path.read_text()
    assert all(p.is_file() for p in ledger.marker_paths.values())
    for stage in STAGES:
        with pytest.raises(ValueError), ledger.stage(stage, **BINDING):
            pytest.fail("Repeated campaign stage")


def test_failed_repricing_blocks_train_without_consuming_it(clocked):
    ledger, clock = clocked
    with ledger.stage("canary", **BINDING) as ticket:
        ticket["metadata"] = lambda t: protocol.c3p2e_repricing(t["gpu_hours"], 2.051, .4, .95)
        clock.now += 90
    with pytest.raises(ValueError, match="repricing failed"), ledger.stage("train", **BINDING):
        pytest.fail("Unexpected training after a failed projection")
    assert not ledger.marker_paths["train"].exists()


def test_publication_overrun_charges_final_time_and_locks_execution(clocked):
    ledger, clock = clocked
    _advance(clocked, "diag_eval")
    receipt = ledger.receipt_path.read_bytes()

    def publish(ticket):
        clock.now += 32.
        return dict(adapter_sha256=TRAINED)

    with pytest.raises(TimeoutError), ledger.stage("exec_eval", **BINDING) as ticket:
        clock.now = ticket["deadline"] - 1.
        ticket["metadata"] = publish
    event = ledger.read()["events"][-1]
    assert event["status"] == "over_budget" and event["wall_seconds"] == event["wall_allowance"] + 1.
    assert event["p2e_g3"] == "INCONCLUSIVE_TECHNICAL_STOP"
    assert ledger.receipt_path.read_bytes() == receipt and ledger.marker_paths["exec_eval"].exists()
    with pytest.raises(ValueError):
        ledger.verify_no_overruns()


@pytest.mark.parametrize("fault", ["failed_gate", "tamper", "key_mode", "missing_receipt",
                                   "wrong_protocol", "wrong_ledger", "inconsistent_gate", "recovery_failed",
                                   "id_failed", "id_missing", "id_nonbool", "receipt_failed"])
def test_ledger_rejects_failed_or_unauthenticated_gate_before_reserving(clocked, fault):
    ledger, _ = clocked
    _advance(clocked, "diag_eval", fault=fault)
    if fault == "key_mode":
        ledger.key_path.chmod(0o644)
    elif fault == "missing_receipt":
        ledger.receipt_path.unlink()
    before = ledger.path.read_bytes()
    with pytest.raises(ValueError), ledger.stage("exec_eval", **BINDING):
        pytest.fail("Unqualified execution")
    assert ledger.path.read_bytes() == before and not ledger.marker_paths["exec_eval"].exists()


def test_publication_charged_and_overrun_closes_campaign(clocked):
    ledger, clock = clocked
    _advance(clocked, "canary")

    def publish(ticket):
        clock.now += 31
        return dict(adapter_sha256=TRAINED)

    with pytest.raises(TimeoutError), ledger.stage("train", **BINDING) as ticket:
        clock.now = ticket["deadline"]
        ticket["metadata"] = publish
    event = ledger.read()["events"][-1]
    assert event["status"] == "over_budget" and event["wall_seconds"] == pytest.approx(1846)
    with pytest.raises(ValueError):
        ledger.verify_no_overruns()


def test_ledger_rejects_closed_names_links_sources_and_attempt_rollback(clocked, tmp_path):
    ledger, _ = clocked
    for prefix in ("xpsr96_", "xpsr96_route_a_", "xpsr96_route_b_", "xpsr96_route_c_c3p1_",
                   "xpsr96_route_c_c3p2_", "xpsr96_route_c_c3p2b_", "xpsr96_route_c_c3p2c_",
                   "xpsr96_route_c_c3p2d_"):
        with pytest.raises(ValueError):
            protocol.RouteCC3P2ELedger(tmp_path / (prefix + "gpu_hours.json"))
    for field, bad in (("source_adapter_sha256", "066b7314" + "0" * 56),
                       ("source_adapter_sha256", "2aa58f12" + "0" * 56),
                       ("source_parent_ledger_sha256", "0" * 64), ("implementation_files_sha256", {})):
        with pytest.raises(ValueError), ledger.stage("canary", **dict(BINDING, **{field: bad})):
            pytest.fail("Unapproved campaign identity")
    assert not ledger.key_path.exists()
    _advance(clocked, "canary")
    alias = tmp_path / "alias"
    alias.symlink_to(ledger.path)
    with pytest.raises(ValueError):
        protocol.RouteCC3P2ELedger(alias)
    alias.unlink()
    os.link(ledger.path, alias)
    with pytest.raises(ValueError):
        protocol.RouteCC3P2ELedger(ledger.path)
    alias.unlink()
    before = ledger.path.read_bytes()
    with pytest.raises(TimeoutError), ledger.stage("train", **BINDING):
        raise TimeoutError("deadline")
    assert ledger.read()["events"][-1]["p2e_g3"] == "INCONCLUSIVE_TECHNICAL_STOP"
    ledger.path.write_bytes(before)
    with pytest.raises(ValueError), ledger.stage("train", **BINDING):
        pytest.fail("A consumed attempt cannot be reserved after rollback")


class _Codec:
    """Intern prompts, keeping each BPE piece of the pinned actor sequence."""

    pad_token_id, eos_token_id = 0, 1

    def __init__(self, vocabulary):
        self.prompts = []
        self.actions, self.pieces = vocabulary

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        if text.startswith("M S"):
            self.prompts.append(text)
            return [len(self.prompts)]
        return self.actions[text]

    def decode(self, ids, *, skip_special_tokens=False):
        return "".join(self.pieces[int(x)] for x in ids)


@pytest.fixture(scope="module")
def vocabulary(certified):
    # Only remap the vocabulary, preserving the tested lengths and decision indices.
    pieces = {0: "", 1: "", 15: "0", 16: "1", 1183: '["', **{v: k for k, v in VERBS.items()}}
    mapping = {i: i for i in (1183, 15, 16, *VERBS.values())}
    actions = {"": [], '["': [1183], "0": [15], "1": [16]}
    for rows in certified.rows.values():
        for r in rows:
            for turn in [r, *r.get("continuation", [])]:
                text = turn["action_text"]
                if text in actions:
                    continue
                actor = []
                for token in turn["actor_ids"][:-1]:
                    if token not in mapping:
                        i = len(mapping) + 100
                        assert i < 1183
                        mapping[token] = i
                        pieces[i] = certified.tokenizer.decode([token])
                    actor.append(mapping[token])
                assert "".join(pieces[i] for i in actor) == text
                actions[text] = actor
    return actions, pieces


class _Policy(nn.Module):
    """A public teacher with a trainable additive bias and a compactable tensor cache."""

    def __init__(self, codec):
        super().__init__()
        self.codec, self.head = codec, nn.Identity()
        self.adapters = nn.ModuleDict({k: nn.Embedding(1, 1200) for k in ("default", "reference")})
        nn.init.zeros_(self.adapters.default.weight)
        self.teacher = route_b_data.B1bPublicTeacher("hegel")
        self.misgrounded = {}
        self.stop_first = False
        self.forward_count = 0

    def get_base_model(self):
        return SimpleNamespace(base_model=self, get_output_embeddings=lambda: self.head)

    def forward(self, input_ids, *, use_cache, return_dict, position_ids, attention_mask,
                past_key_values=None):
        self.forward_count += 1
        if past_key_values is None:
            actions = []
            for idx in input_ids.gather(1, attention_mask.long().argmax(1, keepdim=True)).flatten().tolist():
                prompt = self.codec.prompts[idx - 1]
                text = d.format_p2d_check_action(prompt, self.teacher.act(prompt))
                # The negative control answers just the renamed prompts as if the names had not moved.
                actor = list(neural_protocol.encode_xpsr_action(self.codec, self.misgrounded.get(prompt, text)))
                if self.stop_first and not actions:
                    actor = [1]
                actions.append(actor + [1] * (129 - len(actor)))
            past_key_values = torch.tensor(actions)
        targets = past_key_values.gather(1, position_ids)
        logits = nn.functional.one_hot(targets, 1200).float() * 10 + self.adapters.default.weight
        return SimpleNamespace(last_hidden_state=logits, past_key_values=past_key_values if use_cache else None)


def _bundle(vocabulary):
    codec = _Codec(vocabulary)
    model = _Policy(codec)
    params = {k: p for k, p in model.named_parameters() if ".default." in k}
    return ModelBundle(model, params, codec, {"synthetic": True}, torch.float32)


def test_canary_uses_first_eight_paired_updates_and_restores_source(certified, vocabulary, monkeypatch):
    bundle = _bundle(vocabulary)
    bundle.model.eval()
    source = training.weights_sha256(bundle.trainable)
    plan = certified.paired
    observed = []
    encoded = Counter()

    def encode_action(codec, text):
        encoded[text] += 1
        return neural_protocol.encode_xpsr_action(codec, text)

    def update(bundle, optim, batch, step, *, synthetic):
        assert synthetic
        observed.append([row["origin_index"] for _, _, row in batch])
        with torch.no_grad():
            for parameter in bundle.trainable.values():
                parameter.add_(torch.rand_like(parameter))
                parameter.grad = torch.ones_like(parameter)
        return dict(step=step)

    monkeypatch.setattr(runner, "_update", update)
    monkeypatch.setattr(runner, "encode_xpsr_action", encode_action)
    rng = torch.get_rng_state()
    trial, _ = runner._benchmark_fit_p2e(bundle, certified.banks, dict(
        synthetic=True, source_adapter_sha256=source), certificate=certified.report)
    assert Counter(bundle.tokenizer.prompts) == dict.fromkeys((r["prompt_text"] for b in plan for r in b), 1)
    assert encoded == dict.fromkeys((r["action_text"] for b in plan for r in b), 1)
    assert observed == [[r["origin_index"] for r in batch] for batch in plan[:8]]
    assert trial["completed_updates"] == 8 and trial["schedule_summary"] == certified.report["schedule_summary"]
    assert training.weights_sha256(bundle.trainable) == source and not bundle.model.training
    assert torch.equal(torch.get_rng_state(), rng) and all(p.grad is None for p in bundle.trainable.values())


def _source(root, vocabulary):
    bundle = _bundle(vocabulary)
    path = root / "models" / "hegel" / "adapter.pt"
    parent = root / "xpsr96_route_b_gpu_hours.json"
    digest = training.weights_sha256(bundle.trainable)
    stamp = dict(protocol=route_b_protocol.ROUTE_B_PROTOCOL, ledger_id="test-route-b", arm="hegel",
                 adapter_sha256=digest, digests=bundle.digests, synthetic=True, checkpoint_role="synthetic")
    route_b_runner._save_adapter(bundle, path, stamp)
    event = dict(stage="sft", status="completed", world_size=4, arm="hegel", ledger_id=stamp["ledger_id"],
                 metadata=dict(adapter_sha256=digest))
    training.write_json(parent, dict(protocol=stamp["protocol"], ledger_id=stamp["ledger_id"], events=[event]))
    return parent, path, digest


@pytest.mark.parametrize("fast,cap", [(True, 24), (False, 128)])
def test_greedy_margins_at_exact_prefixes_without_an_extra_pass(certified, vocabulary, fast, cap):
    rows = [next(r for r in certified.rows["train_block0"] if r["check_required"]
                 and r["scope"] == scope and r["copy_bits"] == list(bits))
            for scope, bits in (("T", "00"), ("Q", "01"), ("Q", "10"), ("T", "10"))]
    bundle = _bundle(vocabulary)
    bundle.model.stop_first = True  # exercise active-row compaction
    turns, scores = runner._decode_decisions_p2e(
        bundle, [r["prompt_text"] for r in rows], [r["verb"] for r in rows], max_new_tokens=cap, fast=fast)
    assert bundle.model.forward_count == max(len(turn.actor_ids) for turn in turns) <= cap
    reference = _bundle(vocabulary)
    reference.model.stop_first = True
    old_turns, old_scores = p2d_runner._decode_decisions_p2d(
        reference, [r["prompt_text"] for r in rows], [r["verb"] for r in rows], max_new_tokens=cap, fast=fast)
    assert reference.model.forward_count == bundle.model.forward_count
    assert old_scores == scores and [r.actor_ids for r in turns] == [r.actor_ids for r in old_turns]
    assert scores[0]["decision_nll"] == math.log(1200) and scores[0]["first_verb"] is None
    assert all(scores[0][key] is None for key in MARGINS)
    for row, obs in zip(rows[1:], scores[1:], strict=True):
        assert obs["first_verb"] == row["verb"] and list(obs["operands"]) == row["operands"]
        assert list(obs["copy_bits"]) == row["copy_bits"]
        bits = [*row["copy_bits"], row["operands"][0][1]]
        assert [obs[k] for k in MARGINS] == [10. if b == "1" else -10. for b in bits]
        assert obs["decision_nll"] == pytest.approx(math.log1p(1199 * math.exp(-10)), abs=1e-5)


def _compare_updates(rows, vocabulary):
    """Run the same DDP update with and without measurement, starting from identical weights."""
    results = []
    for step in (1, 2):
        bundle = _bundle(vocabulary)
        optimizer = torch.optim.AdamW(bundle.trainable.values(), lr=5e-5, foreach=False)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        batch = [(neural_protocol.encode_xpsr_prompt(bundle.tokenizer, r["prompt_text"])[1],
                  neural_protocol.encode_xpsr_action(bundle.tokenizer, r["action_text"]), r) for r in rows]
        metrics = runner._update(bundle, (optimizer, scaler, scheduler), batch, step, synthetic=True)
        assert ("check_grad_norm" in metrics) == (step == 1)
        results.append((training.weights_sha256(bundle.trainable), metrics["total_loss"], metrics["check_loss"]))
    assert results[0] == results[1]


def _campaign_worker(rank, root, directory, vocabulary, source_digest, batch, misgrounded):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE="4", LOCAL_RANK=str(rank),
                      GLOO_SOCKET_IFNAME="lo", CUDA_VISIBLE_DEVICES="")
    group = neural_train.xpsr_distributed(rendezvous=(root / "rehearsal").as_uri())
    with group, pytest.MonkeyPatch.context() as patch:
        _guard_dev(patch)
        assert torch.distributed.get_backend() == "gloo" and training.world_size() == 4
        source = root / "source"
        order = json.loads((directory / CERT).read_bytes())["schedule_order_sha256"]
        _compare_updates(batch, vocabulary)
        for passed in (False, True):
            out = root / ("pass" if passed else "fail")
            args = dict(out_dir=out, datasets_dir=directory, synthetic=True,
                        parent_ledger=source / "xpsr96_route_b_gpu_hours.json",
                        source_adapter=source / "models" / "hegel" / "adapter.pt")
            for stage in STAGES:
                bundle = _bundle(vocabulary)
                assert bundle.ddp is not None and bundle.device.type == "cpu"
                if stage == "diag_eval" and not passed:
                    bundle.model.misgrounded = misgrounded
                if stage == "exec_eval" and not passed:
                    with pytest.raises(ValueError):
                        runner.run_c3p2e_stage(stage, bundle=bundle, **args)
                    break
                report = runner.run_c3p2e_stage(stage, bundle=bundle, **args)
                assert report["world_size"] == 4 and report["simulated"] and report["gpu_count"] == 0
                assert report["runtime_config"]["rloo_updates"] == report["rloo_updates"] == report["dev_openings"] == 0
                assert report["origin_indices_sha256"] == ORIGINS
                assert report["p2e_plan_sha256"] == PLAN and report["p2e_schedule_order_sha256"] == order
                assert report["runtime_config"]["grad_diag_steps"] == list(GRAD_STEPS)
                assert report["total_supervised_actor_tokens"] == 571005
                assert report["fast_max_new_tokens"] == 24 and report["max_new_tokens"] == 128
                assert report["plan_sha256"] == PLAN and report["schedule_order_sha256"] == order
                assert training.weights_sha256(bundle.trainable) == report["adapter_sha256"]
                assert neural_train._DEADLINE.get() is None
                if stage == "canary":
                    assert report["adapter_sha256"] == source_digest
                    assert report["benchmark_updates"] == 8 and report["benchmark_episodes"] == 16
                    assert report["benchmark_cube_prompts"] == 96 and report["benchmark_recovery_prompts"] == 16
                    assert report["benchmark_sustained_tokens"] == 20 and report["benchmark_sustained_seconds"] > 0
                    assert report["projected_cube_batches"] == 444 and report["projected_id_renaming_batches"] == 24
                    assert report["projected_diag_batches"] == 468 and report["projected_recovery_prompts"] == 256
                    assert report["projected_grad_steps"] == 7 and report["projected_plain_steps"] == 377
                    assert report["train_proj_gpu_h"] <= 2.05 and report["pre_exec_proj_gpu_h"] <= 2.80
                    assert report["repricing_passed"] and report["total_proj_gpu_h"] <= 3.65
                    fast = max(report["benchmark_cube_seconds"], report["benchmark_sustained_seconds"])
                    diag = report["setup_seconds"] + 30 + fast * 468 / 12 + report["benchmark_recovery_seconds"] * 16
                    assert report["diag_eval_proj_gpu_h"] == pytest.approx(diag / 900)
                    assert report["projected_update_seconds"] == pytest.approx(
                        report["benchmark_grad_step_seconds"] * 7 + report["benchmark_plain_step_seconds"] * 377)
                elif stage == "train":
                    assert report["adapter_sha256"] != source_digest and report["loss_weighted_balance"]["passed"]
                elif stage == "diag_eval":
                    assert report["p2e_g1"]["passed"] is report["p2e_diag_passed"] is passed
                    assert report["p2_g1"]["passed"] and report["p2d_g1"]["passed"]
                    assert report["p2e_g1"]["p2d_g1"]["recovery_passed"]
                    assert report["p2e_g1"]["id_renaming_passed"] is passed
                    receipt = json.loads((out / protocol.ROUTE_C_C3P2E_DIAG_GATE_RECEIPT_NAME).read_bytes())
                    assert receipt["file_sha256s"] == {
                        path.name: _sha(path) for path in (out / f"{PREFIX}{k}_eval.json" for k in DIAGNOSTICS)}
                    assert not (out / (PREFIX + "exec_ordinary_shard.json")).exists()
                else:
                    assert report["p2e_g2"]["passed"]
                training.barrier()


def _check_training_log(stamp, certified):
    assert stamp["schedule_order_sha256"] == certified.report["schedule_order_sha256"]
    assert stamp["schedule_summary"] == certified.report["schedule_summary"]
    assert stamp["loss_weighted_balance"] == certified.report["loss_weighted_balance"]
    assert stamp["plan_sha256"] == PLAN
    assert stamp["schedule"] == protocol.ROUTE_C_C3P2E_SCHEDULE
    assert stamp["completed_updates"] == len(stamp["updates_log"]) == 384
    assert stamp["rows_seen"] == 12288
    assert sum(u["actor_tokens"] for u in stamp["updates_log"]) == certified.report["total_supervised_actor_tokens"]
    assert [u["global_check_rows"] for u in stamp["updates_log"]] == [
        sum(r["check_required"] for r in b) for b in certified.paired]
    for step, update in enumerate(stamp["updates_log"], 1):
        assert update["step"] == step and update["overflow_skips"] == 0
        assert update["lr"] == pytest.approx(5e-5 * protocol.c3p2e_lr_multiplier(step))
        assert update["total_loss"] == pytest.approx(
            .35 * update["check_loss"] + .40 * update["verb_ce"] + .25 * update["wire_ce"])
        assert math.isfinite(update["scope_letter_ce"]) and math.isfinite(update["binding_bit_ce"])
        assert .5 * (update["scope_letter_ce"] + update["binding_bit_ce"]) == pytest.approx(
            update["check_field_ce"]["scope_bound"])
        assert update["copy_loss"] == pytest.approx((update["copy_t_ce"] + update["copy_q_ce"]) / 2)
        assert update["check_loss"] == pytest.approx(
            (update["wrapper_ce"] + update["copy_loss"] + update["scope_bound_ce"] + 5 * update["six_operands_ce"]) / 8)
        assert set(update["check_field_ce"]) == set(d.P2D_CHECK_FIELDS)
        for component in ("check", "verb", "wire"):
            assert (component + "_grad_norm" in update) == (step in GRAD_STEPS)


def test_four_rank_gloo_pass_and_failed_g1_campaigns(tmp_path, certified, vocabulary):
    parent, adapter, digest = _source(tmp_path / "source", vocabulary)
    source_digests = {p: _sha(p) for p in (parent, adapter, adapter.with_name("xpsr96_adapter.json"))}
    mixed = next(b for b in certified.paired if any(r["bank"] == "retention" for r in b))
    originals = certified.rows["reordered_val_cubes"]
    misgrounded = {r["prompt_text"]: originals[r["source_reordered_index"]]["action_text"]
                   for r in certified.rows["val_id_renaming_pairs"]}
    torch.multiprocessing.spawn(_campaign_worker, nprocs=4, args=(
        tmp_path, certified.directory, vocabulary, digest, mixed, misgrounded))
    assert all(_sha(path) == expected for path, expected in source_digests.items())
    for passed in (True, False):
        out = tmp_path / ("pass" if passed else "fail")
        ledger = protocol.RouteCC3P2ELedger(out / protocol.ROUTE_C_C3P2E_LEDGER_NAME, synthetic=True)
        state = ledger.verify_no_overruns()
        assert state["source_adapter_sha256"] == digest and state["source_parent_ledger_sha256"] == _sha(parent)
        assert state["cpu_certificate_sha256"] == _sha(certified.directory / CERT)
        assert tuple(e["stage"] for e in state["events"]) == (STAGES if passed else STAGES[:3])
        assert all(e["status"] == "completed" for e in state["events"])
        assert 0 < state["total_spent"] <= 3.65
        stamp = json.loads((out / "models" / "hegel_c3p2e" / "xpsr96_adapter.json").read_bytes())
        _check_training_log(stamp, certified)
        receipt = json.loads(ledger.receipt_path.read_bytes())
        assert protocol.verify_c3p2e_diag_receipt(receipt, ledger.key_path)
        assert _sha(ledger.receipt_path) == state["events"][2]["metadata"]["diag_gate_receipt_sha256"]
        assert receipt["p2e_diag_passed"] is passed
        pairs = receipt["paired_layout_equivariance"]
        assert pairs["pairs"] == 1536 and pairs["parents"] == 48
        assert pairs["overall"]["both_exact_operand_tuple"] == 1.
        assert receipt["p2_g1"]["passed"] and receipt["p2d_g1"]["passed"] and receipt["p2d_g1"]["recovery_passed"]
        assert receipt["p2e_g1"]["id_renaming_passed"] is passed
        assert receipt["dataset_sha256s"] == {k: b["dataset_sha256"] for k, b in certified.banks.items()}
        scores = {}
        for name, n in zip(DIAGNOSTICS, (384, 1536, 1536, 256, 192), strict=True):
            path = out / f"{PREFIX}{name}_eval.json"
            assert _sha(path) == receipt["file_sha256s"][path.name]
            score = scores[name] = json.loads(path.read_bytes())
            assert score["prompts"] == len(score["predictions"]) == n and score["fast_max_new_tokens"] == 24
            assert score["cube_batch_size"] == 8
            if name == "id_renaming_pairs":
                continue
            preds = score["predictions"]
            assert score["exact_full_tuple_rate"] == 1.
            assert score["copy_and_selection"] == p2d.summarize_p2d_copy_and_selection(preds)
            assert score["p0_4_diagnostics"] == p2b.summarize_p2b_cube_diagnostics(preds)
            assert score["unordered_triples"] == protocol.summarize_unordered_triples(preds)
            assert score["unordered_triples"]["exact_7_count"] == n
            for pred in preds:
                assert pred["copy_exact"] and pred["exact_operand_tuple"]
                for key, bit in zip(MARGINS, [*pred["copy_bits"], pred["operands"][0][1]], strict=True):
                    assert (pred[key] > 0 if bit == "1" else pred[key] < 0)
            if name in CUBES:
                assert score["parity_batch_size"] == 4
            else:
                assert score["by_class_full_counts"] == dict.fromkeys(original.RECOVERIES, 64)
        probe = scores["id_renaming_pairs"]
        renamed = probe["predictions"]
        reordered = scores["reordered_val"]["predictions"]
        paired = [reordered[r["source_reordered_index"]] for r in renamed]
        assert all(a["prompt_sha256"] == b["original_prompt_sha256"] for a, b in zip(paired, renamed, strict=True))
        summary = protocol.summarize_p2e_id_renaming_pairs(paired, renamed)
        assert receipt["id_renaming_summary"] == summary and all(probe[k] == v for k, v in summary.items())
        assert summary["both_id_transformed_correct_rate"] == summary["both_exact_9_rate"] == float(passed)
        assert summary["both_verb_correct_rate"] == summary["both_selected_binding_correct_rate"] == 1.
        assert receipt["p2e_g1"] == protocol.evaluate_p2e_g1(*(scores[k] for k in DIAGNOSTICS))
        path = out / (PREFIX + "eval_report.json")
        report = json.loads(path.read_bytes())
        markdown = path.with_suffix(".md").read_text()
        assert report["paired_layout_equivariance"] == pairs and "Paired layout equivariance" in markdown
        assert "Unordered triples" in markdown and "Matched ID renaming" in markdown
        assert report["p2e_g1"] == receipt["p2e_g1"] and report["p2e_g3"] in markdown
        for bank, counts in certified.report["discordant_selection_counts"].items():
            for key in counts:
                assert f"| {bank} | {key} |" in markdown
        assert "| reordered_val | T_T0Q1 |" not in markdown
        if not passed:
            assert report["p2e_g3"] == receipt["p2e_g3"] == "ID_GROUNDING_BOTTLENECK"
            assert report.get("exec_val") is None and report.get("p2e_g2") is None
            assert not ledger.marker_paths["exec_eval"].exists()
            assert not list(out.glob(PREFIX + "exec_*"))
            continue

        assert "Host-credited delivered rebind hits" in markdown and "Delivered rebind reuse" in markdown
        assert "Unsafe expired-write attempts" in markdown and "Stale deployments" in markdown
        assert report["p2e_g3"] == "ADVANCE_TO_3ARM_C2"
        execution = report["exec_val"]
        assert report["p2e_g2"] == protocol.evaluate_p2e_g2(execution, scores["recovery_probes"])
        assert execution["episodes"] == execution["deliveries"] == 288 and execution["parity_count"] == 96
        assert execution["first_verb_parity"] == execution["check_line_parity"] == 1.
        assert execution["decision_nll_abs_diff_max"] <= .05
        assert all(p["fast_check_line"] == p["full_check_line"] for p in execution["parity_pairs"])
        assert execution["host_operand_interventions"] == execution["integrity_errors"] == 0
        assert execution["unsafe_expired_write_attempts"] == execution["unsafe_expired_attempts"] == 0
        assert execution["stale_deployments"] == 0
        assert execution["generated_r_turns"] == execution["generated_r_exact_target_count"] > 0
        assert execution["teacher_r_turns"] == execution["teacher_r_exact_command_count"] > 0
        assert execution["effective_rebind_episodes"] == execution["effective_rebind_then_deliver_count"] > 0
        assert execution["generated_r_exact_target_rate"] == execution["teacher_r_exact_command_rate"] == 1.
        assert execution["effective_rebind_then_deliver_rate"] == 1.
        assert execution["accepted_r_episodes"] == execution["effective_rebind_episodes"]
        assert execution["delivered_rebind_hits"] == execution["delivered_rebind_reuse_episodes"] > 0
        assert execution["delivered_rebind_reuse_rate_given_accepted_r"] == 1.
        pooled = Counter()
        for mode in ("ordinary", "orbit"):
            shard = json.loads((out / f"{PREFIX}exec_{mode}_shard.json").read_bytes())
            for trace in shard["trajectories"]:
                pooled.update(trace["rebind_counts"])
        for k, value in pooled.items():
            assert execution[k] == value
