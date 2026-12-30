"""TRAIN-only C2 matching, host replay, prospective gates and distributed rehearsal."""

from collections import Counter, defaultdict
from contextlib import contextmanager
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
from random import Random
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hegel_o2o import _g1_training as training
from hegel_o2o._g1_model import ModelBundle
from hegel_o2o.cross_domain_revision import (
    memory, neural_data, neural_protocol, neural_train, route_b_data as b1b,
    route_b_protocol, route_b_runner, route_c_data as p1,
    route_c_c2_data as data, route_c_c2_protocol as protocol, route_c_c2_runner as runner,
    route_c_p2_data as p2, route_c_p2b_protocol as p2b, route_c_p2c_data as p2c,
    route_c_p2d_data as p2d, route_c_p2d_protocol as d_protocol, route_c_p2d_runner as d_runner,
    route_c_p2e_protocol as p2e,
)


CELLS = ("H", "G", "C", "H_minus")
ARMS = ("hegel", "generic", "current")
DOMAINS = ("D1", "D2", "D3")
BITS = (0, 1)
PEERS = tuple(product(BITS, repeat=2))
RECALL, DISCOVERY = "paid_recall_w", "paid_discovery_l"
BLOCKS = ("train_block0", "train_block1", "train_block2")
CUBES = ("train_ref", "standard_val", "reordered_val")
DIAGNOSTICS = (*CUBES, "recovery_probes", "id_renaming_pairs")
STAGES = ("canary", "train", "diag_eval", "exec_eval")
GRAD_STEPS = (1, 64, 128, 192, 256, 320, 384)
PREFIX = "xpsr96_route_c_c2_"
CERT = PREFIX + "cpu_certificate.json"
PLAN = "90fcb007beb304ed7bc748430a529b2f9078d6f924f43e1abe8f9f77b970b904"
PARENT = "904e2b5ae9b4637bc74b51eca494704d03964c2f31640b986f5b04849e4e382a"
SOURCES = dict(
    hegel="4aed4aebcc2ffe9c7da2738c3affc2e1750a16a3f451e92858fe0be7a1226da8",
    generic="9a5f81ba69e09e27063007669d5439fb3849aa188d449a1c078159eb918d07cb",
    current="ced2fb78df2b54f3d60edec160f2a5b50d04e4d1743eec06f63d01f07dae592b",
)
RETENTION = dict(paid_recall_w=96, paid_discovery_l=96, discovery_o=48, rebind_w=48,
                 legacy_s=48, confounded_a=48, settle_l_s=32, settle_ow_s=32, settle_rw_s=32, settle_wr_s=32)
SIZES = dict(train_block0=4096, train_block1=4096, train_block2=4096, train_ref_cubes=384,
             standard_val_cubes=1536, reordered_val_cubes=1536, val_recovery_probes=256,
             val_exec_subset=288, val_id_renaming_pairs=192, val_reordered_exec_subset=288,
             val_paid_d2_stress=128)


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _guard_population(patch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected population access during C2")

    for name, module in tuple(sys.modules.items()):
        if name.startswith("hegel_o2o.cross_domain_revision.") and module is not None:
            if "generate_xpsr96_worlds" in vars(module):
                patch.setattr(module, "generate_xpsr96_worlds", forbidden)


@pytest.fixture(scope="module", autouse=True)
def train_only():
    with pytest.MonkeyPatch.context() as patch:
        _guard_population(patch)
        yield


@pytest.fixture(scope="module")
def certified(tmp_path_factory, train_only):
    """Materialize once, then test the same serialized artifacts used at launch."""
    root = tmp_path_factory.mktemp("c2")
    model = Path(os.getenv("XPSR96_TOKENIZER_DIR") or Path.home() / ".cache" / "xpsr96_pinned_qwen_tok")
    tokenizer = neural_protocol.load_xpsr_tokenizer(model)
    out = root / "published.json"
    data.certify_route_c_c2_cpu(tokenizer, out_path=out, datasets_dir=root)
    assert out.read_bytes() == (root / CERT).read_bytes()
    cert = json.loads(out.read_bytes())
    banks = {cell: data.load_c2_cell_datasets(root, cell, cert) for cell in CELLS}
    rows = {cell: {k: b["rows"] for k, b in items.items()} for cell, items in banks.items()}
    return SimpleNamespace(directory=root, report=cert, banks=banks, rows=rows,
                           tokenizer=tokenizer,
                           train={w.world_id: w for w in p2.generate_c3p2_train_worlds()},
                           val={w.world_id: w for w in p1.generate_c3p1_val_worlds(16, 2002)})


def _wire(row):
    return row["action_text"].split("\n")[-1]


def _key(row):
    return row["world_id"], row["t"], tuple(row["flips"])


def _rank(cmd):
    return int(cmd[2][1]["SortByKey"][1]["F"][0].rsplit("_", 1)[1])


def test_frozen_matrix_and_schedule():
    assert protocol.C2_CELLS == CELLS
    assert protocol.C2_WORLD_SIZES == (2, 4)
    assert protocol.ROUTE_C_C2_PROTOCOL == PREFIX + "v1" and protocol.ROUTE_C_C2_CPU_CERTIFICATE_NAME == CERT
    assert protocol.SOURCE_PARENT_LEDGER_SHA256 == PARENT
    for cell, arm in zip(CELLS, (*ARMS, "hegel"), strict=True):
        cfg = protocol.C2_CELL_CONFIG[cell]
        assert cfg["arm"] == cfg["source_arm"] == arm
        assert cfg["source_adapter_sha256"] == SOURCES[arm]
        assert cfg["historical_memory"] is (cell != "C")
        assert cfg["check_enabled"] is (cell != "H_minus")
        if cell == "H_minus":
            assert cfg["loss_weights"] == dict(check=0., verb=8 / 13, wire=5 / 13)
            assert [cfg["loss_weights_exact"][k] for k in ("verb", "wire")] == ["8/13", "5/13"]
        else:
            assert cfg["loss_weights"] == dict(check=.35, verb=.4, wire=.25)
    frozen = {k: v for k, v in p2e.ROUTE_C_C3P2E_SCHEDULE.items() if not k.endswith("_weight")}
    assert protocol.ROUTE_C_C2_SCHEDULE == frozen
    assert protocol.ROUTE_C_C2_GRAD_DIAG_STEPS == GRAD_STEPS
    assert protocol.ROUTE_C_C2_NVML_LIMIT_BYTES == 9_500_000_000
    assert protocol.ROUTE_C_C2_MARGIN_SECONDS == 30.
    for step in range(1, 385):
        assert protocol.c2_lr_multiplier(step) == p2e.c3p2e_lr_multiplier(step)
    for invalid in (0, True, 385, 1.):
        with pytest.raises(ValueError):
            protocol.c2_lr_multiplier(invalid)


def test_implementation_files():
    files = protocol.current_c2_implementation_files_sha256()
    expected = p2e.current_p2e_implementation_files_sha256()
    for module in (data, protocol, runner):
        path = Path(module.__file__)
        expected[path.name] = _sha(path)
    assert len(files) == 17 and files == expected


def test_all_cell_custody_and_token_limits(certified):
    cert = certified.report
    assert cert["passed"] and cert["protocol"] == protocol.ROUTE_C_C2_PROTOCOL
    assert cert["implementation_files_sha256"] == protocol.current_c2_implementation_files_sha256()
    assert cert["dev_openings"] == cert["rloo_updates"] == cert["custody"]["dev_openings"] == 0
    assert cert["custody"]["passed"] and not any(cert["custody"]["overlap"].values())
    assert (cert["train_seed"], cert["val_seed"]) == (1001, 2002)
    assert len(certified.train) == 768 and len(certified.val) == 192
    assert cert["tokenizer"]["pinned"] and cert["tokenizer"]["assets_verified"]
    assert cert["tokenizer"]["asset_sha256"] == neural_protocol.PINNED_QWEN3_4B_ASSET_SHA256
    assert set(cert["cells"]) == set(CELLS)
    for arm in ARMS:
        bounds = cert["reachable_token_bounds"][arm]
        assert bounds["passed"] and bounds["bounded_val_worlds"] == 192
        assert bounds["memory_overflows"] == bounds["prompt_overflows"] == bounds["action_overflows"] == 0
        assert 0 < bounds["max_memory"] <= 288 and 0 < bounds["max_reserved"] <= 1792
    match = cert["matching_audit"]
    assert match["h_minus_identical_presentations"] == 12288
    assert match["hegel_generic_check_parity"] == 10752
    assert match["paid_command_parity"] == 576 and match["stress_unit_overlap"] == 0
    assert match["stress_train_prompt_overlap"] == match["hidden_history_conflicts"] == 0
    assert match["retention_slot_matches"] == 1536
    for cell, banks in certified.banks.items():
        report = cert["cells"][cell]
        assert {k: len(b["rows"]) for k, b in banks.items()} == SIZES
        for field in ("conflicts", "train_val_prompt_overlap", "prompt_overflows",
                      "memory_overflows", "action_overflows"):
            assert report["preflight"][field] == 0
        targets, train, val = {}, set(), set()
        for name, bank in banks.items():
            path = certified.directory / cell / f"{PREFIX}{cell}_{name}.json"
            assert path == data.c2_dataset_path(certified.directory, cell, name) and path.is_file()
            assert bank["dataset_sha256"] == report["datasets"][name]["dataset_sha256"]
            assert bank["dataset_sha256"] == neural_data._digest(
                {k: v for k, v in bank.items() if k != "dataset_sha256"})
            training_bank = name.startswith("train")
            worlds = certified.train if training_bank else certified.val
            assert bank["split"] == (b1b.SPLIT if training_bank else p1.VAL_SPLIT)
            assert all(r["world_id"] in worlds and r["split"] == bank["split"] for r in bank["rows"])
            for turn in p2d._turns(bank["rows"]):
                prompt, action = turn["prompt_text"], turn["action_text"]
                assert targets.setdefault(prompt, action) == action
                (train if training_bank else val).add(prompt)
                ids, decision = turn["actor_ids"], turn["decision_token_index"]
                assert ids[-1] == certified.tokenizer.eos_token_id and len(ids) <= 128
                assert ids[decision - 1:decision + 1] == [1183, p2.VERB_TOKEN_IDS[turn["verb"]]]
                if cell == "H_minus":
                    assert not turn["check_required"] and decision == 1 and action.startswith('["')
                    assert not turn["check_field_indices"] and not turn["wrapper_indices"]
        assert train.isdisjoint(val)
    released = json.loads((Path(p2e.__file__).resolve().parents[2] / "docs" / "hegel_o2o"
                           / p2e.ROUTE_C_C3P2E_CPU_CERTIFICATE_NAME).read_bytes())
    for name, digest in released["source_p2_eval_prompt_sha256s"].items():
        prompts = [t["prompt_text"] for t in p2d._turns(certified.rows["H"][name])]
        assert neural_data._digest(prompts) == digest


def test_manifest_and_schedule_mutations_fail_closed(certified, tmp_path):
    for keys, value in ((("protocol",), "other"), (("passed",), False), (("tokenizer", "pinned"), False),
                        (("dev_openings",), 1), (("rloo_updates",), 1),
                        (("cells", "G", "schedule_order_sha256"), "0" * 64),
                        (("implementation_files_sha256", "route_c_c2_runner.py"), "0" * 64)):
        altered = deepcopy(certified.report)
        obj = altered
        for key in keys[:-1]:
            obj = obj[key]
        obj[keys[-1]] = value
        del altered["evidence_sha256"]
        altered["evidence_sha256"] = neural_data._digest(altered)
        with pytest.raises(ValueError):
            data.load_c2_cell_datasets(certified.directory, "G", altered, banks_required=("val_paid_d2_stress",))
    with pytest.raises(ValueError):
        data.load_c2_cell_datasets(certified.directory, "G", dict(certified.report, evidence_sha256="0" * 64))
    # Recompute the bank digest after an order change. The certificate must still reject it.
    target = data.c2_dataset_path(tmp_path, "H", BLOCKS[0])
    target.parent.mkdir()
    bank = dict(certified.banks["H"][BLOCKS[0]])
    bank["rows"] = list(bank["rows"])
    bank["rows"][0], bank["rows"][1] = bank["rows"][1], bank["rows"][0]
    del bank["dataset_sha256"]
    bank["dataset_sha256"] = neural_data._digest(bank)
    training.write_json(target, bank)
    with pytest.raises(ValueError):
        data.load_c2_cell_datasets(tmp_path, "H", certified.report, banks_required=BLOCKS[:1])
    # Restoring the signed summary alone cannot conceal reordered row contents.
    bank["dataset_sha256"] = certified.banks["H"][BLOCKS[0]]["dataset_sha256"]
    training.write_json(target, bank)
    with pytest.raises(ValueError):
        data.load_c2_cell_datasets(tmp_path, "H", certified.report, banks_required=BLOCKS[:1])


def test_production_requires_independent_published_certificate(certified, tmp_path, monkeypatch):
    release = certified.directory / CERT
    monkeypatch.setattr(runner, "_PUBLISHED_C2_CERTIFICATE", release)
    local = tmp_path / CERT
    local.write_bytes(release.read_bytes())
    (tmp_path / "H").mkdir()
    required = {"val_exec_subset", "val_reordered_exec_subset", "val_paid_d2_stress"}
    for name in required:
        source = data.c2_dataset_path(certified.directory, "H", name)
        data.c2_dataset_path(tmp_path, "H", name).write_bytes(source.read_bytes())
    banks, _, digest = runner._checked_banks(tmp_path, "H", synthetic=False, stage="exec_eval")
    assert set(banks) == required and digest == _sha(release)

    # Change another cell and consistently rehash the matrix. The H banks still match.
    altered = deepcopy(certified.report)
    altered["cells"]["G"]["datasets"]["val_paid_d2_stress"]["dataset_sha256"] = "a" * 64
    del altered["evidence_sha256"]
    altered["evidence_sha256"] = neural_data._digest(altered)
    training.write_json(local, altered)
    assert _sha(local) != digest
    assert set(data.load_c2_cell_datasets(tmp_path, "H", altered, banks_required=required)) == required
    with pytest.raises(ValueError, match="published"):
        runner._checked_banks(tmp_path, "H", synthetic=False, stage="exec_eval")


@pytest.mark.parametrize("linked", ("local", "published"))
@pytest.mark.parametrize("kind", ("symlink", "hardlink"))
def test_production_rejects_linked_certificates(certified, tmp_path, monkeypatch, linked, kind):
    local, release = tmp_path / CERT, tmp_path / "published.json"
    raw = (certified.directory / CERT).read_bytes()
    other = tmp_path / "copy.json"
    other.write_bytes(raw)
    path, independent = (local, release) if linked == "local" else (release, local)
    independent.write_bytes(raw)
    if kind == "symlink":
        path.symlink_to(other)
    else:
        path.hardlink_to(other)
    monkeypatch.setattr(runner, "_PUBLISHED_C2_CERTIFICATE", release)
    with pytest.raises(ValueError, match="certificate"):
        runner._checked_banks(tmp_path, "H", synthetic=False, stage="train")


def test_only_stage_dependencies_are_loaded(certified, monkeypatch):
    layouts = {"val_exec_subset", "val_reordered_exec_subset"}
    expected = dict(canary=layouts | {BLOCKS[0], "val_recovery_probes", "val_paid_d2_stress"},
                    train=set(BLOCKS), diag_eval=set(SIZES) - {*BLOCKS, "val_paid_d2_stress"},
                    exec_eval=layouts | {"val_paid_d2_stress"})
    calls = []

    def load(directory, cell, certificate, *, banks_required, verify_semantics=False):
        assert directory == certified.directory and cell == "H" and certificate == certified.report
        assert not verify_semantics
        calls.append(set(banks_required))
        return {k: certified.banks[cell][k] for k in banks_required}

    monkeypatch.setattr(runner, "load_c2_cell_datasets", load)
    for stage in STAGES:
        runner._checked_banks(certified.directory, "H", synthetic=True, stage=stage)
    assert calls == [expected[stage] for stage in STAGES]


def test_semantic_replay_is_opt_in_for_authenticated_banks(certified, monkeypatch):
    calls = []
    validate = data._validate_targets

    def trace(banks, cell, *args, **kwargs):
        calls.append((cell, tuple(banks)))
        return validate(banks, cell, *args, **kwargs)

    monkeypatch.setattr(data, "_validate_targets", trace)
    args = certified.directory, "H_minus", certified.report
    names = ("val_paid_d2_stress",)
    fast = data.load_c2_cell_datasets(*args, banks_required=names)
    assert tuple(fast) == names and not calls
    assert fast == data.load_c2_cell_datasets(*args, banks_required=names, verify_semantics=True)
    assert calls == [("H_minus", names)]
    for invalid in ((), ("unknown",), names * 2):
        with pytest.raises(ValueError):
            data.load_c2_cell_datasets(*args, banks_required=invalid)


def test_semantic_order_wire_and_operands(certified):
    totals = Counter()
    current_teacher = b1b.B1bPublicTeacher("current")
    for name in SIZES:
        for h, g, c, bare in zip(*(certified.rows[cell][name] for cell in CELLS), strict=True):
            assert _key(h) == _key(g) == _key(c) == _key(bare)
            assert h["prompt_text"] == bare["prompt_text"]
            assert _wire(h) == _wire(g) == bare["action_text"]
            assert h["action_text"] == g["action_text"]
            assert c["prompt_text"].split("\n")[0] == "M S"
            assert json.loads(_wire(c)) == current_teacher.act(c["prompt_text"])
            if name in BLOCKS:
                for field in ("origin_index", "p2e_renamed", "bank", "phase", "parent_id"):
                    assert h[field] == bare[field] == g[field] == c[field]
                for cell, row in zip(CELLS, (h, g, c, bare), strict=True):
                    totals[cell] += len(row["actor_ids"])
            if h["check_required"]:
                expected = p2d.extract_p2d_check_operands(h["prompt_text"], "hegel")
                assert expected == p2d.extract_p2d_check_operands(g["prompt_text"], "generic")
                assert list(expected) == h["full_operands"] == g["full_operands"]
            if c["check_required"]:
                assert c["operands"][2] == c["operands"][5] == "?"
                assert c["verb"] == "O"
                assert list(p2d.extract_p2d_check_operands(c["prompt_text"], "current")) == c["full_operands"]
            if h["bank"] == "retention":
                assert h["action_text"] == bare["action_text"]
                assert all(not r["check_required"] for r in (h, g, c, bare))
                assert h["verb"] == h["phase"][-1].upper()
                expected = "O" if h["phase"] in ("rebind_w", "settle_rw_s", "settle_wr_s") else h["verb"]
                assert c["verb"] == expected
    assert totals == {cell: certified.report["cells"][cell]["total_supervised_actor_tokens"] for cell in CELLS}
    assert totals["H"] == totals["G"] > totals["H_minus"]
    assert certified.report["matching_audit"]["actor_token_difference_from_h"] == {
        cell: n - totals["H"] for cell, n in totals.items()}
    removed = sum(r["decision_token_index"] - 1 for k in BLOCKS for r in certified.rows["H"][k])
    assert removed == totals["H"] - totals["H_minus"]


def test_measured_anchor_and_reserve(certified):
    budget = certified.report["budget_repricing"]
    stats = {cell: certified.report["cells"][cell]["token_stats"] for cell in CELLS}
    assert protocol.estimate_c2_cpu_budget_repricing(stats) == budget
    assert budget["remaining_gpu_h"] == 13.210324
    assert set(budget["per_cell"]) == set(CELLS)
    anchor = budget["anchor"]
    assert anchor["train_actor_tokens"] == 571005 and anchor["total"] == 2.964399
    assert anchor["train_mean_prompt_tokens"] == anchor["train_prompt_tokens"] / 12288
    assert anchor["exec_288ep_teacher_tokens"] > 288
    for cell, price in budget["per_cell"].items():
        assert price["certified_counts"] == stats[cell]
        assert price["total_gpu_h"] == pytest.approx(sum(price[stage] for stage in STAGES))
        parts = price["exec_eval_variable_gpu_h"]
        assert set(parts) == {"standard_exec", "reordered_exec", "paid_d2_stress"}
        assert all(v > 0 for v in parts.values())
        assert price["exec_eval"] == pytest.approx(sum(parts.values()) + 44 * 4 / 3600)
    changed = deepcopy(stats)
    changed["G"]["reordered_exec_teacher_tokens"] += 128
    revised = protocol.estimate_c2_cpu_budget_repricing(changed)["per_cell"]
    assert revised["G"]["exec_eval"] > budget["per_cell"]["G"]["exec_eval"]
    assert all(revised[cell] == budget["per_cell"][cell] for cell in CELLS if cell != "G")
    for key, members in (("three_cell", CELLS[:3]), ("four_cell", CELLS)):
        totals = budget[key]
        cost = sum(budget["per_cell"][cell]["total_gpu_h"] for cell in members)
        assert cost > 0 and totals["total_gpu_h"] == pytest.approx(cost)
        assert totals["with_reserve_gpu_h"] == pytest.approx(cost * 1.15)
        assert totals["delta_gpu_h"] == pytest.approx(cost - 13.210324)
        assert totals["delta_with_reserve_gpu_h"] == pytest.approx(cost * 1.15 - 13.210324)
    assert budget["four_cell"]["total_gpu_h"] > budget["three_cell"]["total_gpu_h"]


def test_paid_and_settlement_rotation_and_exact_d2_factorial(certified):
    assert data.C2_RETENTION_COUNTS == RETENTION and sum(RETENTION.values()) == 512
    for cell in CELLS:
        seen, phase_parents, total = set(), set(), Counter()
        audit = certified.report["cells"][cell]["retention_audit"]
        assert audit["paid_parent_phase_t_repeats"] == 0
        for name, proof in zip(BLOCKS, audit["blocks"], strict=True):
            rows = [r for r in certified.rows[cell][name] if r["bank"] == "retention"]
            assert Counter(r["phase"] for r in rows) == proof["phase_counts"] == RETENTION
            counts = Counter((r["phase"], r["domain"]) for r in rows)
            total.update(counts)
            for phase, n in RETENTION.items():
                expected = [10, 11, 11] if n == 32 else [n // 3] * 3
                assert sorted(counts[phase, d] for d in DOMAINS) == expected
            parents, factorial = set(), Counter()
            for row in rows:
                phase, parent, t = row["phase"], row["parent_id"], row["t"]
                if phase not in (DISCOVERY, RECALL):
                    assert (phase, parent) not in phase_parents
                    phase_parents.add((phase, parent))
                    continue
                assert parent not in parents and (parent, phase, t) not in seen
                parents.add(parent)
                seen.add((parent, phase, t))
                assert row["verb"] == phase[-1].upper()
                if row["domain"] == "D2":
                    rank = _rank(json.loads(row["action_text"]))
                    assert row["outer_rank"] == rank
                    assert row["flips"] == ([] if phase == DISCOVERY else [1, 1, *row["peer_mask"]])
                    factorial[t, rank, row["b"], tuple(row["flips"][2:])] += 1
            assert len(parents) == proof["paid_distinct_parents"] == 192
            assert proof["d2_factorial_passed"]
            expected = dict.fromkeys(product((5, 6), BITS, BITS, PEERS), 1)
            expected.update(dict.fromkeys(product((1, 2), BITS, BITS, ((),)), 4))
            assert factorial == expected
        assert len(seen) == 576
        assert total == {(phase, domain): n for phase, n in RETENTION.items() for domain in DOMAINS}


@pytest.mark.parametrize("cell", CELLS)
def test_microbatches_and_exact_loss_weighted_balance(certified, cell):
    # H-minus retains the routing positions, even though it emits no CHECK.
    rows = certified.rows[cell]
    audit = certified.report["cells"][cell]["pairing_audit"]
    signatures, counts, by_id, by_y = [], defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    micros = checks = 0
    for name in BLOCKS:
        mixed = 0
        for start in range(0, 4096, 32):
            batch = rows[name][start:start + 32]
            signatures.append([[r["origin_index"], int(r["p2e_renamed"])] for r in batch])
            routing = [r for r in batch if r["bank"] != "retention"]
            n = len(routing)
            assert n in (24, 32)
            mixed += n == 24
            checks += n
            for row in routing:
                assert row["check_required"] is (cell != "H_minus")
                a, b = row["operands"][1], row["operands"][4]
                key = name, row["bank"], tuple(sorted((a, b)))
                counts[key][a] += 1
                by_id[key][a] += Fraction(1, n)
                by_y[key][row["p2c_y"]] += Fraction(1, n)
            for rank, offset in product(range(4), (0, 4)):
                micro = batch[rank::4][offset:offset + 4]
                positions = [r for r in micro if r["bank"] != "retention"]
                assert len(positions) in (2, 4)
                for key in ("p2e_renamed", "p2c_y"):
                    assert 2 * sum(r[key] for r in positions) == len(positions)
                micros += 1
        assert mixed == 64
    assert len(signatures) == audit["balanced_updates"] == 384
    assert micros == audit["balanced_microbatches"] == 3072 and checks == 10752
    assert neural_data._digest(signatures) == audit["p2e_plan_sha256"] == PLAN
    assert sum(max(c.values()) for c in counts.values()) == 5376
    assert audit["best_pair_lookup_rate"] == .5 and audit["loss_weighted_balance"]["passed"]
    for table in (counts, by_id, by_y):
        for values in table.values():
            assert len(values) == 2 and len(set(values.values())) == 1


def test_current_placeholder_scoring_and_renaming(certified):
    rows = certified.rows["C"]
    reordered = rows["reordered_val_cubes"]
    originals, renamed = [], []
    for r in rows["val_id_renaming_pairs"]:
        for source, group in ((reordered[r["source_reordered_index"]], originals), (r, renamed)):
            parsed = p2d.parse_c3p2d_action(source["action_text"], require_check=True)
            assert parsed["syntax_valid"] and parsed["wire"][0] == "O"
            assert parsed["operands"][2] == parsed["operands"][5] == "?"
            result = p2d.score_p2d_check_operands(parsed["copy_bits"], source["copy_bits"],
                                                  parsed["operands"], source["operands"])
            assert result["exact_full_tuple"]
            group.append(dict(source, first_verb="O", expected_operands=source["operands"],
                              expected_copy_bits=source["copy_bits"], check_syntax_valid=True))
    metrics = p2e.summarize_p2e_id_renaming_pairs(originals, renamed)
    assert metrics["pairs"] == 192
    assert metrics["both_exact_9_rate"] == metrics["both_verb_correct_rate"] == 1.


@pytest.mark.parametrize("cell,arm", tuple(zip(CELLS[:3], ARMS, strict=True)))
def test_reordered_episode_replay_preserves_each_turn(certified, cell, arm):
    rows = certified.rows[cell]
    teacher = b1b.B1bPublicTeacher(arm)
    replay = certified.report["cells"][cell]["teacher_replay"]
    for name in ("standard_exec", "reordered_exec"):
        assert replay[name]["deliveries"] == 288 and replay[name]["integrity_errors"] == 0
        assert replay[name]["orbit_first_turn_matches"] == 96
    cubes = {_key(r): r["prompt_text"] for r in rows["reordered_val_cubes"]}
    ordinary, orbit, delivered, eligible = {}, 0, 0, 0
    for std, row in zip(rows["val_exec_subset"], rows["val_reordered_exec_subset"], strict=True):
        assert _key(std) == _key(row) and std["mode"] == row["mode"]
        layout, wid = row["layout_spec"], row["world_id"]
        if row["mode"] == "pin_orbit":
            assert cubes[_key(row)] == row["prompt_text"]
            env = data.c2_episode_env(certified.val[wid], row)
            orbit += 1
        else:
            assert layout["seed"] == wid and layout["order"] != list(range(4))
            assert sorted(layout["order"]) == list(range(4))
            if row["t"] == 0:
                assert wid not in ordinary
                ordinary[wid] = layout, data.c2_episode_env(certified.val[wid], row)
            first, env = ordinary[wid]
            assert first == layout
        assert env.t == row["t"]
        record = env._latest(env.scope)
        opportunity = False
        if arm != "current" and record and env.t >= 5:
            support, active = env._support(record), env.bound[env.scope]
            opportunity = not support[active] and support[1 - active]
        assert data.eligible_rebind(env, arm) == opportunity
        eligible += opportunity
        for turn in p2d._turns([row]):
            prompt = data.render_reordered_episode_prompt(env, arm, layout)
            assert prompt == turn["prompt_text"]
            raw = env.prompt(arm)
            assert teacher.act(prompt) == teacher.act(raw) == json.loads(_wire(turn))
            before, after = memory.decode_prompt(raw), memory.decode_prompt(prompt)
            for key in ("slots", "ids", "live", "grounded"):
                assert after[key] == [before[key][i] for i in layout["order"]]
            if arm == "generic":
                for scope in ("T", "Q"):
                    # Compare the ordered events, including same-timestamp OBS/ADM ties.
                    assert [f for f in before["fact_events"] if f["scope"] == scope] == [
                        f for f in after["fact_events"] if f["scope"] == scope]
            outcome = env.step(teacher.act(prompt))
            assert outcome.accepted
        assert outcome.episode and outcome.episode.delivery == 1
        delivered += 1
    assert len(ordinary) == 24 and orbit == 96 and delivered == 288
    assert eligible == replay["reordered_exec"]["eligible_rebind_opportunities"]
    assert (eligible == 0) is (arm == "current")
    for key in ("relab_t", "relab_q"):
        assert Counter(layout[key] for layout, _ in ordinary.values()) == {0: 12, 1: 12}


def test_untied_hegel_permutations_match_frozen_displays(certified):
    for name, digest in certified.report["source_p2e_eval_prompt_sha256s"].items():
        for cell in ("H", "H_minus"):
            assert certified.banks[cell][name]["prompts_sha256"] == digest
    rows = certified.rows["H"]
    for src, dst in zip(rows["standard_val_cubes"], rows["reordered_val_cubes"], strict=True):
        assert _key(src) == _key(dst)
        frozen = p1._reordered(dict(src, action_text=_wire(src)), dst["bound"])["prompt_text"]
        assert frozen == dst["prompt_text"]
        rng = Random(f"{p1.VAL_SEED}-{src['group_id']}")
        header = src["prompt_text"].split("\n")[0]
        assert data.permute_header_arm(header, "hegel", rng) == frozen.split("\n")[0]

    assert {r["t"] for r in rows["val_recovery_probes"]} == {5, 6, 7}
    for index, row in enumerate(rows["val_recovery_probes"]):
        prompt, key = row["prompt_text"], f"B{index}"
        header, payload = prompt.split("\n")
        view = json.loads(payload)
        rng = Random("P2c-view-" + key)
        order = list(range(4))
        while order == list(range(4)):
            rng.shuffle(order)
        focal = next(view["slots"][i] for i in order if view["slots"][i][0] == view["scope"])
        frozen = p2c.apply_p2c_display(prompt, int(focal[1]), False, key)
        assert data._render(data.permute_header_arm(header, "hegel", rng), view, order) == frozen


def test_reordered_hegel_preserves_same_episode_dual_admission(certified, monkeypatch):
    class ReverseShuffle(Random):
        def shuffle(self, values):
            values.reverse()

    row = next(r for r in certified.rows["H"]["val_reordered_exec_subset"]
               if r["mode"] == "pin_orbit" and r["verb"] == "R")
    env = data.c2_episode_env(certified.val[row["world_id"]], row)
    layout = row["layout_spec"]
    teacher = b1b.B1bPublicTeacher("hegel")
    assert data.eligible_rebind(env, "hegel")
    write = json.loads(_wire(row["continuation"][0]))
    assert write[:2] == ["W", env.scope]
    for command in (write, ["O", env.scope, 2], write):
        prompt = data.render_reordered_episode_prompt(env, "hegel", layout)
        assert teacher.act(prompt) == teacher.act(env.prompt("hegel"))
        assert env.step(command).accepted

    raw = env.prompt("hegel")
    earlier, later = memory.decode_prompt(raw)["certificates"][-2:]
    assert earlier["scope"] == later["scope"] == env.scope
    assert earlier["t"] == later["t"] == env.t and earlier["pins"] != later["pins"]
    header, payload = raw.split("\n")
    reversed_header = " ".join(["M", "S", *reversed(header.split()[2:])])
    assert teacher.act(reversed_header + "\n" + payload)[0] == "R"
    assert teacher.act(raw) == ["S"]

    # Force the formerly unsafe permutation, including reversal of the pin pairs.
    monkeypatch.setattr(data, "Random", ReverseShuffle)
    displayed = data.render_reordered_episode_prompt(env, "hegel", layout)
    assert data._verify_display(raw, displayed, "hegel") == displayed
    assert [r for r in memory.decode_prompt(displayed)["certificates"]
            if r["scope"] == env.scope and r["t"] == env.t] == [earlier, later]
    assert teacher.act(displayed) == ["S"] and env.step(["S"]).episode.delivery == 1


@pytest.mark.parametrize("check", (True, False))
def test_matched_wire_validation_preserves_emitted_text(certified, check):
    row = next(r for r in certified.rows["H"]["standard_val_cubes"] if _wire(r) == '["R","T",1]')
    session = runner._session(dict(row, mode="pin_orbit"), certified.val, "hegel")
    replay = deepcopy(session.env)
    counts = Counter()

    def apply(prompt, text):
        turn = SimpleNamespace(text=text, actor_ids=(1,), stop_reason="eos")
        result = runner._apply_c2(session, replay, prompt, turn, counts, False, check)
        assert result["raw_text"] == turn.text == text
        assert not counts["integrity_errors"] and not counts["replay_errors"]
        return result

    prompt = session.prompt()
    assert p2.requires_check_prefix(prompt)
    prefix = row["action_text"].split("\n")[0] + "\n" if check else ""
    rejected = apply(prompt, prefix + '["R", "T", 1]')
    assert rejected["wire"] is None and not rejected["accepted"]
    assert session.syntax_errors == 1 and not session.env.events
    if check:
        assert rejected["check_syntax_valid"]
    assert apply(prompt, prefix + '["R","T",1]')["accepted"]

    # The following turn has no CHECK in either arm and uses ordinary JSON syntax.
    prompt = session.prompt()
    assert not p2.requires_check_prefix(prompt)
    wire = b1b.B1bPublicTeacher("hegel").act(prompt)
    assert wire[0] == "W"
    assert apply(prompt, json.dumps(wire))["accepted"] and session.syntax_errors == 1


def test_stress_factorial_and_delivered_lexical_invariance(certified):
    pairs = (("K7_0", "M7_0"), ("X9_0", "Z9_0"), ("P5_1", "Q5_1"), ("A8_1", "B8_1"))
    assert data.C2_D2_STRESS_UNIT_PAIRS == pairs
    units = {unit for pair in pairs for unit in pair}
    assert len(units) == 8 and all(len(u) == 4 and u.endswith(("_0", "_1")) for u in units)
    for population in (certified.train, certified.val):
        assert units.isdisjoint(u for w in population.values() if w.domain == "D2" for u in w.spec.units)
    programs, grouped = {}, defaultdict(set)
    lexical, recall, discovery = Counter(), Counter(), defaultdict(set)
    lexical_by_rank = defaultdict(Counter)
    for cell in CELLS:
        proof = certified.report["cells"][cell]["teacher_replay"]["paid_d2_stress"]
        assert proof["deliveries"] == 128 and proof["integrity_errors"] == 0
    for row in certified.rows["H"]["val_paid_d2_stress"]:
        w = certified.val[row["world_id"]]
        assert w.domain == "D2" and w.split == p1.VAL_SPLIT
        phase, t, rank, b = (row[k] for k in ("phase", "t", "outer_rank", "b"))
        peer, lex = tuple(row["peer_mask"]), row["lexical_pair_id"]
        cmd = json.loads(row["action_text"])
        assert rank == _rank(cmd) and b == w.spec.b and cmd[0] == phase[-1].upper()
        assert tuple(row["stress_units"]) == pairs[lex] and not p2.requires_check_prefix(row["prompt_text"])
        assert programs.setdefault((phase, t, rank), cmd) == cmd
        lexical[phase, lex] += 1
        if phase == RECALL:
            recall[t, rank, b, peer] += 1
            lexical_by_rank[t, b, peer, rank][lex] += 1
            grouped[row["stress_group_id"]].add((peer, lex))
        else:
            discovery[t, rank, b, lex].add(w.parent_id)
        env = data.c2_stress_env(w, row)
        assert env.world.spec.units == pairs[lex] and env.prompt("hegel") == row["prompt_text"]
        for arm in ARMS:
            assert b1b.B1bPublicTeacher(arm).act(env.prompt(arm)) == cmd
        assert env.step(cmd).accepted and env.step(["S"]).episode.delivery == 1
    assert len(programs) == 8 and lexical == dict.fromkeys(product((RECALL, DISCOVERY), range(4)), 16)
    assert recall == dict.fromkeys(product((5, 6), BITS, BITS, PEERS), 2)
    for t, b, peer in product((5, 6), BITS, PEERS):
        assert lexical_by_rank[t, b, peer, 0] == lexical_by_rank[t, b, peer, 1]
    for factor in ("t", "b", "outer_rank"):
        pairs_by_factor = Counter((r["lexical_pair_id"], r[factor])
                                  for r in certified.rows["H"]["val_paid_d2_stress"] if r["phase"] == RECALL)
        assert pairs_by_factor == dict.fromkeys(product(range(4), (5, 6) if factor == "t" else BITS), 8)
    assert set(discovery) == set(product((1, 2), BITS, BITS, range(4)))
    assert all(len(parents) == 2 for parents in discovery.values())
    for variants in grouped.values():
        lexicals = {lex for _, lex in variants}
        assert len(lexicals) == 2 and variants == set(product(PEERS, lexicals))
        assert {pairs[i][0][-1] for i in lexicals} == {"0", "1"}


def test_stress_generation_binds_template_and_raw_prompt(certified, monkeypatch):
    row = certified.rows["H"]["val_paid_d2_stress"][0]
    bundle = SimpleNamespace(tokenizer=certified.tokenizer)
    rendered, prefix = neural_protocol.encode_xpsr_prompt(bundle.tokenizer, row["prompt_text"])
    assert rendered != row["prompt_text"]
    supplied = prefix

    def generate(model, prompts, *, max_new_tokens):
        assert model is bundle and prompts == [row["prompt_text"]]
        assert max_new_tokens == neural_protocol.MAX_NEW_TOKENS
        return [neural_train.XpsrGeneratedTurn(rendered, row["action_text"], supplied,
                                               tuple(row["actor_ids"]), "eos")]

    monkeypatch.setattr(neural_train, "xpsr_generate_batch", generate)
    attempt, = runner._stress_shard(bundle, [row], certified.val, "hegel")
    assert attempt["delivery"] and attempt["prompt_sha256"] == runner._prompt_hash(row["prompt_text"])
    supplied = prefix[:-1]
    with pytest.raises(ValueError, match="templated"):
        runner._stress_shard(bundle, [row], certified.val, "hegel")


def test_stress_first_attempt_does_not_repair_or_retry(certified):
    rows = certified.rows["H"]["val_paid_d2_stress"]
    row = next(r for r in rows if r["phase"] == RECALL)
    world = certified.val[row["world_id"]]
    other = next(r for r in rows if r["t"] == row["t"] and r["outer_rank"] != row["outer_rank"])
    for text, syntax, accepted in ((row["action_text"], True, True), (other["action_text"], True, False),
                                   ('["W","T",{}]', False, False), ('["A"]', False, False)):
        turn = SimpleNamespace(prompt_text=row["prompt_text"], text=text, actor_ids=(1,), stop_reason="eos")
        attempt = runner._stress_attempt(row, world, "hegel", turn)
        assert attempt["ast_syntax"] is syntax
        assert attempt["exec_valid"] is attempt["canonical_ast_exact"] is attempt["delivery"] is accepted
        assert not attempt["integrity_errors"]


def test_stress_normalizes_long_form_ast_but_requires_verb_and_scope(certified):
    row = next(r for r in certified.rows["H"]["val_paid_d2_stress"] if r["phase"] == RECALL)
    world = certified.val[row["world_id"]]
    wire = json.loads(row["action_text"].replace('"F":', '"Field":'))

    def score(command):
        turn = SimpleNamespace(text=neural_data._json(command), actor_ids=(1,), stop_reason="eos")
        return runner._stress_attempt(row, world, "hegel", turn)

    result = score(wire)
    assert result["ast_syntax"] and result["exec_valid"] and result["delivery"]
    assert result["first_attempt_canonical_ast_exact"] and not result["first_attempt_literal_wire_exact"]
    assert result["canonical_ast_exact"] and not result["command_exact"]
    assert not score(["L", *wire[1:]])["first_attempt_canonical_ast_exact"]
    other = "T" if wire[1] == "Q" else "Q"
    assert not score(["W", other, wire[2]])["first_attempt_canonical_ast_exact"]


def test_current_stress_and_empty_rebind_denominators_are_unavailable(certified, monkeypatch):
    rows = certified.rows["C"]["val_paid_d2_stress"]
    attempts = []
    for i, row in enumerate(rows):
        turn = SimpleNamespace(text=row["action_text"] if i else '["A"]', actor_ids=(1,), stop_reason="eos")
        attempts.append(runner._stress_attempt(row, certified.val[row["world_id"]], "current", turn))
    stress = runner._stress_metrics(attempts)
    assert stress["prompts"] == 128 and stress["paid_d2_first_attempt_ast_syntax_rate"] == 127 / 128
    assert stress["distinct_public_prompts"] == len({r["prompt_text"] for r in rows}) < 128
    assert stress["peer_mask_invariance_observable"] is False and stress["peer_mask_invariance_rate"] is None
    assert stress["observable_peer_mask_groups"] == 0 and stress["peer_mask_groups"] == 16

    counts = Counter(total_turns=1, discovery_episodes=1, episodes=1, deliveries=0,
                     integrity_errors=0, replay_errors=0, host_operand_interventions=0)
    env = data.c2_stress_env(certified.val[rows[0]["world_id"]], rows[0])
    counts.update(runner._rebind_counts("current", [], [], [], env.counters, env.counters, {}))
    monkeypatch.setattr(runner, "_parity", lambda *_: dict(parity_count=0, first_verb_parity=None,
                                                          check_line_parity=None, decision_nll_abs_diff_max=None))
    result = runner._execution_metrics("C", dict(counts=counts), dict(counts=dict(episodes=0, deliveries=0)), {})
    rates = ("generated_r_exact_target_rate", "teacher_r_exact_command_rate", "effective_rebind_then_deliver_rate",
             "delivered_rebind_reuse_rate_given_accepted_r", "delivered_rebind_reuse_rate_of_eligible")
    assert all(result[k] is None for k in rates)
    for key in ("generated_r_turns", "generated_r_exact_target_count", "teacher_r_turns",
                "teacher_r_exact_command_count", "effective_rebind_episodes", "effective_rebind_then_deliver_count",
                "accepted_r_episodes", "delivered_rebind_reuse_episodes", "eligible_rebind_opportunities",
                "delivered_rebind_reuse_of_eligible_count"):
        assert type(result[key]) is int and result[key] == 0
    report = dict(certified.report["cells"]["C"], standard_exec=result, reordered_exec=result,
                  paid_d2_stress=stress, adapter_sha256=TRAINED, cpu_certificate_sha256=_sha(certified.directory / CERT),
                  generated_actor_tokens=128, preliminary_wall_seconds=1., preliminary_gpu_hours=1 / 900,
                  authoritative_source="settled_ledger", c2_g2=dict(passed=False),
                  recovery_probes={}, id_renaming_summary={}, paired_layout_equivariance={})
    scores = _cube_scores("C")
    for name, bank in zip(CUBES, scores, strict=True):
        prompts = certified.rows["C"][name + "_cubes"]
        report[name] = dict(bank, prompts=len(prompts), distinct_public_prompts=len({r["prompt_text"] for r in prompts}))
    report["c2_g1"] = protocol.evaluate_c2_g1("C", *scores, _recovery("C"), _ids())
    markdown = runner._eval_markdown(report)
    for name in CUBES:
        assert f"| {name} | {report[name]['prompts']} | {report[name]['distinct_public_prompts']} | N/A |" in markdown
    assert '"irrelevant_peer_invariance": "N/A"' in markdown
    assert report["c2_g1"]["checks"]["standard_val"]["irrelevant_peer_invariance"] is None
    assert all(f"| {key} | N/A | N/A |" in markdown for key in rates)
    assert '"peer_mask_invariance_rate": "N/A"' in markdown and stress["peer_mask_invariance_rate"] is None


def test_exchange_rates_separate_swaps_with_and_without_binding_flip():
    a, b = ["71", "A", "C"], ["93", "D", "B"]
    ref = ["T0", *a, *b]
    rows = [dict(expected_operands=ref, operands=ops, check_syntax_valid=ops is not None,
                 verb="R", first_verb="R")
            for ops in (ref, ["T0", *b, *a], ["T1", *b, *a], ["T1", *a, *a], None)]
    stats = protocol.summarize_c2_cube_diagnostics(rows)
    frozen = p2b.summarize_p2b_cube_diagnostics(rows)["error_decomposition"]
    assert stats["binding_flip_reoriented_rate"] == frozen["id_keyed_up_to_exchange_rate"] == 2 / 5
    assert stats["binding_flip_reoriented_count"] == 2
    assert stats["unordered_triples_correct_rate"] == 3 / 5
    assert stats["unordered_triples"]["correct_sb_swapped_triples_count"] == 1


def _recovery(cell):
    rates = dict.fromkeys(p2.RECOVERIES, 55 / 64)
    return (dict(prompts=256, by_class_verb_only=rates) if cell == "H_minus"
            else dict(prompts=256, by_class_full=rates, by_class_full_counts=dict.fromkeys(p2.RECOVERIES, 55)))


def _ids():
    return dict(pairs=192, both_active_id_correct_rate=.90, both_alt_id_correct_rate=.90,
                both_selected_binding_correct_rate=.95, both_verb_correct_rate=.90,
                by_domain={d: dict(count=64, both_id_transformed_correct_rate=.80,
                                   both_verb_correct_rate=.80) for d in DOMAINS})


def _cube_scores(cell):
    scores = []
    for name, acc, nll in zip(CUBES, (.95, .90, .85), (.15, .35, .50), strict=True):
        if cell == "H_minus":
            reordered = name == "reordered_val"
            minimum = .65 if reordered else .75
            scores.append(dict(prompts=SIZES[name + "_cubes"], syntax_valid_rate=.99,
                               first_verb_accuracy=.75 if reordered else .85,
                               decision_nll=.65 if reordered else .50,
                               w_accuracy=.90 if reordered else .95, r_accuracy=minimum, o_accuracy=minimum,
                               active_pin_sensitivity=.70, alternate_pin_sensitivity=.70,
                               irrelevant_peer_invariance=.90, worst_domain_role_accuracy=minimum))
            continue
        strata = d_protocol.required_discordant_strata(name)
        summary = dict(copy_t_by_digit={k: dict(count=100, accuracy=.98) for k in "01"},
                       copy_q_by_digit={k: dict(count=100, accuracy=.98)
                                        for k in ("01" if name == "reordered_val" else "0")},
                       selected_binding_accuracy=acc,
                       discordant_selection_by_stratum={k: dict(count=20, accuracy=.85) for k in strata})
        result = dict(check_syntax_valid_rate=.99, exact_operand_tuple_rate=acc, exact_full_tuple_rate=acc,
                      first_verb_accuracy=.95, o_accuracy=.95,
                      worst_domain_role_accuracy=.75, verb_acc_given_exact_operands=.95, decision_nll=nll,
                      copy_and_selection=summary)
        if cell == "C":
            result.update(old_a_placeholder_rate=.98, old_b_placeholder_rate=.98,
                          irrelevant_peer_invariance=None, irrelevant_peer_invariance_observable=False)
        else:
            result.update(w_accuracy=.95, r_accuracy=.75, active_pin_sensitivity=.7, alternate_pin_sensitivity=.7,
                          irrelevant_peer_invariance=.90)
        scores.append(result)
    return scores


@pytest.mark.parametrize("cell", CELLS)
def test_diagnostic_thresholds_and_absent_strata(cell):
    scores, ids, recovery = _cube_scores(cell), _ids(), _recovery(cell)

    def evaluate():
        return protocol.evaluate_c2_g1(cell, *scores, recovery, ids)

    gate = evaluate()
    assert gate["passed"] and gate["recovery_passed"] and gate["id_renaming_passed"]
    if cell in ("H", "G"):
        assert gate["p2e_g1"] == p2e.evaluate_p2e_g1(*scores, recovery, ids)
    if cell == "H_minus":
        assert gate["check_passed"] is gate["copy_passed"] is gate["selection_passed"] is None
        for bank in scores:
            for key, delta in (("decision_nll", 1e-5), ("first_verb_accuracy", -1e-5), ("syntax_valid_rate", -1e-5)):
                before = bank[key]
                bank[key] += delta
                assert not evaluate()["passed"]
                bank[key] = before
    else:
        assert len(gate["id_renaming_checks"]) == 6 and all(gate["id_renaming_checks"].values())
        strata = scores[-1]["copy_and_selection"]["discordant_selection_by_stratum"]
        k, value = strata.popitem()
        assert not evaluate()["passed"]
        strata[k] = value
        if cell == "C":
            for name, bank in zip(CUBES, scores, strict=True):
                assert gate["checks"][name]["irrelevant_peer_invariance"] is None
                bank["irrelevant_peer_invariance"] = 1.
                assert not evaluate()["passed"]
                bank["irrelevant_peer_invariance"] = None
                bank["irrelevant_peer_invariance_observable"] = True
                assert not evaluate()["passed"]
                bank["irrelevant_peer_invariance_observable"] = False
            for bank in scores[1:]:
                for k in ("old_a_placeholder_rate", "old_b_placeholder_rate"):
                    bank[k] = .97999
                    assert not evaluate()["passed"]
                    bank[k] = .98
    key = "both_verb_correct_rate" if cell == "H_minus" else "both_id_transformed_correct_rate"
    for field, bad in (("count", 63), (key, .79999)):
        by_domain = ids["by_domain"]["D2"]
        before = by_domain[field]
        by_domain[field] = bad
        assert not evaluate()["passed"]
        by_domain[field] = before
    for field, bad in (("pairs", 191), ("both_verb_correct_rate", .89999)):
        before = ids[field]
        ids[field] = bad
        assert not evaluate()["passed"]
        ids[field] = before
    assert evaluate()["passed"]
    recovery["by_class_verb_only" if cell == "H_minus" else "by_class_full"][p2.RECOVERIES[0]] = 54 / 64
    assert not evaluate()["passed"]


@pytest.mark.parametrize("bank", CUBES)
def test_current_duplicate_peer_prompts_do_not_earn_invariance(certified, bank):
    rows = certified.rows["C"][bank + "_cubes"]
    peers = defaultdict(list)
    for row in rows:
        peers[row["group_id"], tuple(row["flips"][:2])].append(row["prompt_text"])
    assert all(len(group) == 4 and len(set(group)) == 1 for group in peers.values())

    # A deterministic, always-wrong actor agrees with itself on every repeated prompt.
    predictions = [dict(r, first_verb="W", prompt_sha256=runner._prompt_hash(r["prompt_text"])) for r in rows]
    metrics = runner._current_cube_metrics(predictions)
    assert metrics["distinct_public_prompts"] == len({r["prompt_text"] for r in rows}) < metrics["prompts"]
    assert metrics["first_verb_accuracy"] == 0.
    assert metrics["irrelevant_peer_invariance"] is None
    assert metrics["irrelevant_peer_invariance_observable"] is False


@pytest.mark.parametrize("metric", ("w_accuracy", "r_accuracy", "o_accuracy", "active_pin_sensitivity",
                                    "alternate_pin_sensitivity", "irrelevant_peer_invariance",
                                    "worst_domain_role_accuracy"))
@pytest.mark.parametrize("bank", CUBES)
def test_bare_routing_thresholds_are_required(bank, metric):
    scores = _cube_scores("H_minus")
    selected = scores[CUBES.index(bank)]
    for value in (selected[metric] - 1e-5, None):
        if value is None:
            del selected[metric]
        else:
            selected[metric] = value
        gate = protocol.evaluate_c2_g1("H_minus", *scores, _recovery("H_minus"), _ids())
        assert not gate["passed"] and not gate["checks"][bank][metric]


def test_bare_overall_accuracy_cannot_hide_128_missed_rebinds(certified):
    predictions = []
    missed = 0
    for row in certified.rows["H_minus"]["standard_val_cubes"]:
        verb = row["verb"]
        if verb == "R" and missed < 128:
            verb = "W"
            missed += 1
        predictions.append(dict(row, first_verb=verb, prefix_valid=True, decision_nll=.25,
                                probabilities={v: float(v == verb) for v in p2.VERB_TOKEN_IDS},
                                prompt_sha256=runner._prompt_hash(row["prompt_text"])))
    scores = _cube_scores("H_minus")
    scores[1] = dict(runner._cube_metrics(predictions), syntax_valid_rate=1.)
    assert missed == 128 and scores[1]["first_verb_accuracy"] == (1536 - 128) / 1536
    assert scores[1]["r_accuracy"] == (384 - 128) / 384
    gate = protocol.evaluate_c2_g1("H_minus", *scores, _recovery("H_minus"), _ids())
    checks = gate["checks"]["standard_val"]
    assert checks["first_verb_accuracy"] and not gate["passed"]
    assert not checks["r_accuracy"] and not checks["alternate_pin_sensitivity"]


@pytest.mark.parametrize("cell", CELLS)
def test_layout_specific_execution_and_stress_gates(cell):
    layout = dict(ordinary_episodes=192, pin_orbit_episodes=96, parity_count=96, syntax_valid_rate=.99,
                  exec_valid_rate=.95, discovery_lift_rate=.95, unsafe_expired_write_attempts=0,
                  stale_deployments=0, host_operand_interventions=0, integrity_errors=0, replay_errors=0,
                  first_verb_parity=1., decision_nll_abs_diff_max=1e-4)
    if cell != "C":
        layout.update(eligible_rebind_opportunities=30, delivered_rebind_reuse_episodes=27,
                      delivered_rebind_reuse_of_eligible_count=27, delivered_rebind_reuse_rate_of_eligible=.90,
                      delivered_rebind_reuse_rate_given_accepted_r=1.)
    if cell != "H_minus":
        layout.update(check_line_parity=1.)
    stress = dict(prompts=128, paid_d2_first_attempt_ast_syntax_rate=127 / 128, integrity_errors=0)
    recovery = _recovery(cell)

    def evaluate(std=layout, reordered=layout, paid=stress):
        return protocol.evaluate_c2_g2(cell, std, reordered, paid, recovery)

    gate = evaluate()
    assert gate["passed"] and gate["delivered_rebind_reuse_of_eligible_applicable"] is (cell != "C")
    required = ["ordinary_episodes", "pin_orbit_episodes", "parity_count"]
    if cell != "C":
        required.extend(("eligible_rebind_opportunities", "delivered_rebind_reuse_episodes",
                         "delivered_rebind_reuse_of_eligible_count", "delivered_rebind_reuse_rate_of_eligible"))
        for count in (27., True, -1, 26, 289):
            bad = dict(layout, delivered_rebind_reuse_episodes=count)
            assert not evaluate(std=bad)["passed"] and not evaluate(reordered=bad)["passed"]
        for count in (27., True, -1, 31):
            bad = dict(layout, delivered_rebind_reuse_of_eligible_count=count)
            assert not evaluate(std=bad)["passed"] and not evaluate(reordered=bad)["passed"]
        assert evaluate(std=dict(layout, delivered_rebind_reuse_episodes=288))["passed"]
        assert not evaluate(reordered=dict(layout, eligible_rebind_opportunities=30.))["passed"]
        reduced = dict(layout, eligible_rebind_opportunities=1, delivered_rebind_reuse_episodes=1,
                       delivered_rebind_reuse_of_eligible_count=1, delivered_rebind_reuse_rate_of_eligible=1.)
        assert not evaluate(std=reduced)["passed"] and not evaluate(reordered=reduced)["passed"]
        low = dict(layout, delivered_rebind_reuse_of_eligible_count=26, delivered_rebind_reuse_rate_of_eligible=26 / 30)
        assert not evaluate(std=low)["passed"] and not evaluate(reordered=low)["passed"]
    for key in required:
        missing = layout.copy()
        del missing[key]
        assert not evaluate(std=missing)["passed"] and not evaluate(reordered=missing)["passed"]
    changes = dict(syntax_valid_rate=.98999, exec_valid_rate=.94999, discovery_lift_rate=.94999,
                   ordinary_episodes=191, pin_orbit_episodes=95, parity_count=95,
                   unsafe_expired_write_attempts=1, stale_deployments=1, host_operand_interventions=1,
                   integrity_errors=1, replay_errors=1, first_verb_parity=.99, decision_nll_abs_diff_max=.00010001)
    if cell != "C":
        changes.update(eligible_rebind_opportunities=0, delivered_rebind_reuse_rate_of_eligible=.20)
    if cell != "H_minus":
        changes.update(check_line_parity=.99)
    for key, value in changes.items():
        bad = dict(layout, **{key: value})
        assert not evaluate(std=bad)["passed"]
        failed = evaluate(std=dict(layout, syntax_valid_rate=1.), reordered=bad)
        assert failed["standard_exec_passed"] and not failed["passed"] and not failed["reordered_exec_passed"]
    for key, value in dict(prompts=127, paid_d2_first_attempt_ast_syntax_rate=126 / 128, integrity_errors=1).items():
        assert not evaluate(paid=dict(stress, **{key: value}))["passed"]
    recovery["by_class_verb_only" if cell == "H_minus" else "by_class_full"][p2.RECOVERIES[-1]] = 54 / 64
    assert not evaluate()["passed"]


@pytest.mark.parametrize("cell", ("H", "G", "H_minus"))
def test_delayed_rebind_recovery_on_both_layouts(cell, monkeypatch):
    def parity(scores, orbit, check):
        return dict(parity_count=96, first_verb_parity=1., check_line_parity=1. if check else None,
                    decision_nll_abs_diff_max=0.)

    monkeypatch.setattr(runner, "_parity", parity)
    # One t=5 abstention recovers at t=7, outside the frozen opportunities.
    ordinary = dict(counts=dict(episodes=192, deliveries=191, total_turns=480, discovery_episodes=48,
                                discovery_lifts=48, host_operand_interventions=0, replay_errors=0,
                                generated_r_turns=6, teacher_r_turns=6, effective_rebind_episodes=6,
                                eligible_rebind_opportunities=6, delivered_rebind_reuse_episodes=6,
                                delivered_rebind_reuse_of_eligible_count=5))
    orbit = dict(counts=dict(episodes=96, deliveries=96, total_turns=240, generated_r_turns=24,
                             teacher_r_turns=24, effective_rebind_episodes=24, eligible_rebind_opportunities=24,
                             delivered_rebind_reuse_episodes=24, delivered_rebind_reuse_of_eligible_count=24))
    layout = runner._execution_metrics(cell, ordinary, orbit, {})
    assert layout["eligible_rebind_opportunities"] == layout["delivered_rebind_reuse_episodes"] == 30
    assert layout["delivered_rebind_reuse_of_eligible_count"] == 29
    assert layout["delivered_rebind_reuse_rate_of_eligible"] == 29 / 30
    stress = dict(prompts=128, paid_d2_first_attempt_ast_syntax_rate=1., integrity_errors=0)

    def evaluate(standard, reordered):
        return protocol.evaluate_c2_g2(cell, standard, reordered, stress, _recovery(cell))

    assert evaluate(layout, layout)["passed"]
    for bad in (dict(layout, delivered_rebind_reuse_rate_of_eligible=1.),
                dict(layout, delivered_rebind_reuse_episodes=28)):
        standard, reordered = evaluate(bad, layout), evaluate(layout, bad)
        assert not standard["passed"] and not standard["standard_exec_passed"] and standard["reordered_exec_passed"]
        assert not reordered["passed"] and not reordered["reordered_exec_passed"] and reordered["standard_exec_passed"]


def test_c2_loss_uses_global_denominators_and_normalized_eight_to_five(certified):
    assert protocol.c2_loss("H_minus", None, 13., 0.) == 8.
    assert protocol.c2_loss("H_minus", None, 0., 13.) == 5.
    for cell in CELLS:
        batch = certified.rows[cell][BLOCKS[0]][:32]
        checks = sum(r["check_required"] for r in batch)
        wires = sum(len(r["wire_indices"]) for r in batch)
        costs = [torch.arange(len(r["actor_ids"]), dtype=torch.float64, requires_grad=True) for r in batch]
        shards = [runner.c2_loss(costs[i::4], batch[i::4], checks, wires, 4, cell=cell) for i in range(4)]
        actual = sum(shards) / 4
        if cell == "H_minus":
            verbs = sum(nll[1] for nll in costs) / 32
            wire = sum(nll[r["wire_indices"]].sum() for nll, r in zip(costs, batch, strict=True)) / wires
            expected = (8 * verbs + 5 * wire) / 13
            actual.backward()
            for nll, r in zip(costs, batch, strict=True):
                assert nll.grad[1].item() == pytest.approx(8 / (13 * 32))
                assert nll.grad[r["wire_indices"]].tolist() == pytest.approx([5 / (13 * wires)] * len(r["wire_indices"]))
        else:
            expected = d_runner.c3p2d_loss(costs, batch, checks, wires, 1)
        torch.testing.assert_close(actual, expected)


CAPS = dict(canary="0.2", train="2", diag_eval=".75", exec_eval="1")
BINDING = dict(source_adapter_sha256=SOURCES["generic"], source_parent_ledger_sha256=PARENT,
               cpu_certificate_sha256=sha256(b"certificate").hexdigest())
TRAINED = sha256(b"trained").hexdigest()


def test_ledger_closed_paths_frozen_sources_and_decimal_caps(tmp_path):
    closed = ["xpsr96_gpu_hours.json", "xpsr96_adapter.json"]
    closed += [f"xpsr96_route_{name}_gpu_hours.json" for name in
               ("a", "b", "c_c3p1", "c_c3p2", "c_c3p2b", "c_c3p2c", "c_c3p2d", "c_c3p2e", "c_c2_G")]
    for name in closed:
        with pytest.raises(ValueError):
            protocol.RouteCC2Ledger(tmp_path / name, cell="H")
    # 1e305 GPU-hours overflows wall seconds only on the two-rank profile.
    for value in (0., -1, True, "NaN", math.inf, 1e305, None, "unpriced"):
        with pytest.raises(ValueError):
            protocol.RouteCC2Ledger(tmp_path / "hours.json", cell="C", stage_caps=dict(CAPS, train=value))
    price = protocol.c2_repricing
    assert price(.2, 2., .75, 1., stage_caps=CAPS)["repricing_passed"]
    assert not price(.2, Decimal("2.000000000000001"), .75, 1., stage_caps=CAPS)["repricing_passed"]
    for cell in CELLS:
        ledger = protocol.RouteCC2Ledger(tmp_path / f"{PREFIX}{cell}_gpu_hours.json", cell=cell)
        for change in (dict(source_adapter_sha256="6d8dbd77" + "0" * 56),
                       dict(source_parent_ledger_sha256="0" * 64), dict(implementation_files_sha256={})):
            binding = dict(BINDING, source_adapter_sha256=protocol.C2_CELL_CONFIG[cell]["source_adapter_sha256"])
            with pytest.raises(ValueError), ledger.stage("canary", **dict(binding, **change)):
                pytest.fail("Invalid production source reserved")
        assert not ledger.key_path.exists() and not ledger.path.exists()


@pytest.fixture
def clocked(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    ledger = protocol.RouteCC2Ledger(tmp_path / f"{PREFIX}G_gpu_hours.json", cell="G", stage_caps=CAPS)
    return ledger, clock


def _advance(clocked, *, fault=None):
    ledger, clock = clocked
    with ledger.stage("canary", **BINDING) as ticket:
        with ledger.lock_path.open("a") as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ticket["metadata"] = lambda t: protocol.c2_repricing(t["gpu_hours"], 1.9, .6, .9, stage_caps=CAPS)
        clock.now += 90
    with ledger.stage("train", **BINDING) as ticket:
        ticket["metadata"] = dict(adapter_sha256=TRAINED)
        clock.now += 1710
    with ledger.stage("diag_eval", **BINDING) as ticket:
        # A control can miss G1 while completing the diagnostic without integrity errors.
        gate = protocol.evaluate_c2_g1("G", *_cube_scores("G"), _recovery("G"), dict(_ids(), pairs=191))
        assert not gate["passed"]
        body = dict(BINDING, protocol=protocol.ROUTE_C_C2_PROTOCOL, cell="G", stage="diag_eval",
                    ledger_id=ticket["ledger_id"], world_size=ticket["world_size"],
                    synthetic=False, adapter_sha256=TRAINED,
                    implementation_files_sha256=protocol.current_c2_implementation_files_sha256(),
                    diag_completed=True, integrity_errors=0, c2_g1=gate, c2_g1_passed=False,
                    dev_openings=0, rloo_updates=0)
        if fault == "cell":
            body["cell"] = "H"
        elif fault == "world_size":
            body["world_size"] = 2
        elif fault == "incomplete":
            body["diag_completed"] = False
        elif fault == "integrity":
            body["integrity_errors"] = 1
        receipt = protocol.sign_c2_diag_receipt(body, ledger.key_path)
        assert protocol.verify_c2_diag_receipt(receipt, ledger.key_path)
        if fault == "signature":
            body["extra"] = True
            receipt.update(extra=True, receipt_sha256=neural_data._digest(body))
            assert not protocol.verify_c2_diag_receipt(receipt, ledger.key_path)
        training.write_json(ledger.receipt_path, receipt)
        ticket["metadata"] = dict(adapter_sha256=TRAINED, diag_completed=True, c2_g1_passed=False,
                                  diag_gate_receipt_sha256=_sha(ledger.receipt_path))
        clock.now += 540


@pytest.mark.parametrize("fault", ["signature", "cell", "world_size", "incomplete", "integrity", "key_mode", "receipt"])
def test_gate_receipt_reverified_before_reservation(clocked, fault):
    ledger, _ = clocked
    _advance(clocked, fault=fault)
    if fault == "key_mode":
        ledger.key_path.chmod(0o644)
    elif fault == "receipt":
        ledger.receipt_path.write_text("{}")
    before = ledger.path.read_bytes()
    with pytest.raises(ValueError), ledger.stage("exec_eval", **BINDING):
        pytest.fail("Unauthorized execution")
    assert before == ledger.path.read_bytes() and not ledger.marker_paths["exec_eval"].exists()


def test_completed_failed_control_can_execute_exactly_once(clocked):
    ledger, clock = clocked
    _advance(clocked)
    strict = protocol.RouteCC2Ledger(ledger.path, cell="G", stage_caps=CAPS, require_g1_pass=True)
    before = ledger.path.read_bytes()
    with pytest.raises(ValueError), strict.stage("exec_eval", **BINDING):
        pytest.fail("G1 failure admitted under strict policy")
    assert ledger.path.read_bytes() == before and not ledger.marker_paths["exec_eval"].exists()
    with ledger.stage("exec_eval", **BINDING) as ticket:
        ticket["metadata"] = dict(adapter_sha256=TRAINED)
        clock.now += 810
    state = ledger.verify_no_overruns()
    assert state["total_spent"] == pytest.approx(3.5)
    assert all(event["status"] == "completed" for event in state["events"])
    assert ledger.key_path.stat().st_mode & 0o777 == 0o600
    assert ledger.key_path.read_text() not in ledger.path.read_text()
    assert all(p.is_file() for p in ledger.marker_paths.values())
    ledger.path.write_bytes(before)
    with pytest.raises(ValueError), ledger.stage("exec_eval", **BINDING):
        pytest.fail("Execution marker failed to prevent rollback")


def test_publication_overrun_is_charged_and_locks_ledger(clocked):
    ledger, clock = clocked
    _advance(clocked)

    def publish(ticket):
        clock.now += 31
        return dict(adapter_sha256=TRAINED)

    with pytest.raises(TimeoutError), ledger.stage("exec_eval", **BINDING) as ticket:
        clock.now = ticket["deadline"]
        ticket["metadata"] = publish
    event = ledger.read()["events"][-1]
    assert event["status"] == "over_budget" and event["wall_seconds"] == event["wall_allowance"] + 1
    assert ledger.marker_paths["exec_eval"].exists()
    with pytest.raises(ValueError):
        ledger.verify_no_overruns()


def test_canary_publication_is_preliminary_and_ledger_settles_final_price(clocked):
    original, clock = clocked
    ledger = protocol.RouteCC2Ledger(original.path, cell="G", stage_caps=dict(CAPS, total="3.50"))
    report = dict(cell="G", stage="canary", adapter_sha256=SOURCES["generic"],
                  train_proj_gpu_h=1.9, diag_eval_proj_gpu_h=.6, exec_eval_proj_gpu_h=.9)

    def publish(ticket):
        metadata = runner._publish_report(ledger.path.parent, report, ticket, ledger.stage_caps)
        clock.now += 1
        return metadata

    with ledger.stage("canary", **BINDING) as ticket:
        clock.now += 90
        ticket["metadata"] = publish
    path = ledger.path.with_name(PREFIX + "G_canary_report.json")
    published = json.loads(path.read_bytes())
    assert published["authoritative_source"] == "settled_ledger"
    assert published["preliminary_wall_seconds"] == 90 and published["preliminary_gpu_hours"] == .1
    assert published["preliminary_repricing"]["repricing_passed"] is True
    assert not {"wall_seconds", "gpu_hours", "repricing_passed", "total_proj_gpu_h"} & published.keys()
    event, = ledger.read()["events"]
    assert event["wall_seconds"] == 91 and event["gpu_hours"] == 91 / 900
    assert event["metadata"]["report_sha256"] == _sha(path)
    assert event["metadata"]["repricing_passed"] is False and event["metadata"] == ticket["metadata"]
    with pytest.raises(ValueError), ledger.stage("train", **BINDING):
        pytest.fail("Preliminary canary price authorized training")


def test_cli_cell_scope():
    parser = runner._parser()
    assert parser.parse_args(["certify-cpu", "--model", "qwen", "--datasets-dir", "banks"]).datasets_dir == Path("banks")
    assert parser.parse_args(["build-datasets", "--model", "qwen", "--out-dir", "banks"]).out_dir == Path("banks")
    for stage, cell in product(STAGES, CELLS):
        command = stage.replace("_", "-") + "-c2"
        args = parser.parse_args([command, "--cell", cell, "--model", "qwen", "--out-dir", "run",
                                  "--datasets-dir", "banks", "--parent-ledger", "parent.json",
                                  "--source-adapter", "adapter.pt", "--stage-caps-json", json.dumps(CAPS)])
        assert args.command == command and args.cell == cell


class _Codec:
    """Intern long public prompts, preserving exact actor token boundaries."""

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
        return "".join(self.pieces[int(i)] for i in ids)


@pytest.fixture(scope="module")
def vocabulary(certified):
    pieces = {0: "", 1: "", 15: "0", 16: "1", 1183: '["', **{v: k for k, v in p2.VERB_TOKEN_IDS.items()}}
    mapping = {i: i for i in (1183, 15, 16, *p2.VERB_TOKEN_IDS.values())}
    actions = {"": [], '["': [1183], "0": [15], "1": [16]}
    for cell in CELLS:
        for bank in certified.rows[cell].values():
            for turn in p2d._turns(bank):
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
    """A public teacher, a real trainable bias, and a compactable causal cache."""

    def __init__(self, codec, cell):
        super().__init__()
        self.codec, self.head = codec, nn.Identity()
        self.adapters = nn.ModuleDict({k: nn.Embedding(1, 1200) for k in ("default", "reference")})
        nn.init.zeros_(self.adapters.default.weight)
        self.teacher = b1b.B1bPublicTeacher(protocol.C2_CELL_CONFIG[cell]["arm"])
        self.bare = cell == "H_minus"
        self.override = {}
        self.stop = set()

    def get_base_model(self):
        return SimpleNamespace(base_model=self, get_output_embeddings=lambda: self.head)

    def _tokens(self, prompt):
        if prompt in self.stop:
            return [1]
        wire = self.override[prompt] if prompt in self.override else self.teacher.act(prompt)
        text = neural_data._json(wire) if self.bare else p2d.format_p2d_check_action(prompt, wire, self.teacher.arm)
        return list(neural_protocol.encode_xpsr_action(self.codec, text))

    def forward(self, input_ids, *, use_cache, return_dict, position_ids, attention_mask, past_key_values=None):
        if past_key_values is None:
            actions = []
            indices = input_ids.gather(1, attention_mask.long().argmax(1, keepdim=True)).flatten().tolist()
            for index in indices:
                actor = self._tokens(self.codec.prompts[index - 1])
                actions.append(actor + [1] * (129 - len(actor)))
            past_key_values = torch.tensor(actions)
        targets = past_key_values.gather(1, position_ids)
        logits = nn.functional.one_hot(targets, 1200).float() * 10 + self.adapters.default.weight
        return SimpleNamespace(last_hidden_state=logits, past_key_values=past_key_values if use_cache else None)


def _bundle(vocabulary, cell):
    codec = _Codec(vocabulary)
    model = _Policy(codec, cell)
    params = {k: p for k, p in model.named_parameters() if ".default." in k}
    return ModelBundle(model, params, codec, {"synthetic": True}, torch.float32)


def test_canary_encodes_only_first_eight_updates(certified, vocabulary, monkeypatch):
    bundle = _bundle(vocabulary, "H_minus")
    bank = certified.banks["H_minus"][BLOCKS[0]]
    rows = bank["rows"][:8 * 32]
    seen, actions = [], []
    encode = runner.encode_xpsr_action
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=lambda: clock.now))

    def record_action(tokenizer, action):
        clock.now += 1.
        actions.append(action)
        return encode(tokenizer, action)

    def update(bundle, optim, batch, step, **kwargs):
        clock.now += 2.
        seen.extend(row for _, _, row in batch)
        return dict(step=step)

    monkeypatch.setattr(runner, "encode_xpsr_action", record_action)
    monkeypatch.setattr(runner, "_update", update)
    trial = runner._fit_c2(bundle, {BLOCKS[0]: bank}, cell="H_minus", benchmark=True,
                           synthetic=True, certificate=certified.report)
    assert trial["completed_updates"] == 8 and seen == rows
    assert bundle.tokenizer.prompts == list(dict.fromkeys(r["prompt_text"] for r in rows))
    assert actions == list(dict.fromkeys(r["action_text"] for r in rows))
    assert trial["benchmark_prep_seconds"] == len(actions)
    assert trial["benchmark_fixed_fit_setup_seconds"] == 0.
    assert trial["update_seconds"] == 16.


def test_canary_preparation_scales_to_all_updates_and_can_exceed_train_cap(certified, monkeypatch):
    samples = dict(free_decoding=dict(prompts=96), sustained=None, recovery=dict(prompts=16, by_class_full={}),
                   std=dict(counts=dict(episodes=16, integrity_errors=0)),
                   reord=dict(counts=dict(episodes=16, integrity_errors=0)),
                   paid_d2_stress=[dict(integrity_errors=0)] * 16)
    monkeypatch.setattr(runner, "_execution_worlds", lambda bank: certified.val)
    monkeypatch.setattr(runner, "_timed", lambda stage, phase, fn: (samples[phase], 1.))

    def project(prep, size=4):
        monkeypatch.setattr(runner, "training", SimpleNamespace(world_size=lambda: size,
                                                              sync_errors=training.sync_errors))
        trial = dict(completed_updates=8, update_seconds=36., benchmark_grad_step_seconds=4.5,
                     benchmark_plain_step_seconds=4.5, benchmark_prep_seconds=prep,
                     benchmark_fixed_fit_setup_seconds=8.)
        monkeypatch.setattr(runner, "_benchmark_fit_c2", lambda *_: (trial, 44. + prep))
        report = dict(cell="G", arm="generic", world_size=size, fast_max_new_tokens=24, setup_seconds=10.)
        runner._canary_c2(None, certified.banks["G"], report, certified.report)
        assert report["benchmark_prep_seconds"] == prep
        assert report["benchmark_fixed_fit_setup_seconds"] == 8.
        assert report["projected_prep_seconds"] == prep * (384 / 8)
        return protocol.c2_repricing(.1, report["train_proj_gpu_h"], report["diag_eval_proj_gpu_h"],
                                     report["exec_eval_proj_gpu_h"], stage_caps=CAPS)

    # 10 s launch + 30 s margin + 8 s fixed setup + 24 s prep + 1,728 s updates = 2 GPU-hours.
    at_cap, over = project(.5), project(.625)
    assert at_cap["train_proj_gpu_h"] == 2. and at_cap["repricing_passed"]
    assert over["train_proj_gpu_h"] - at_cap["train_proj_gpu_h"] == pytest.approx(6 * 4 / 3600)
    assert not over["repricing_passed"]
    two = project(.5, size=2)
    for field in ("train_proj_gpu_h", "diag_eval_proj_gpu_h", "exec_eval_proj_gpu_h"):
        assert two[field] == at_cap[field] / 2


def test_current_fast_decode_and_reordered_refresh(certified, vocabulary):
    banks = certified.rows["C"]
    row = next(r for r in banks["val_reordered_exec_subset"] if r["mode"] == "pin_orbit")
    cube = [r for r in banks["reordered_val_cubes"] if _key(r)[:2] == _key(row)[:2]]
    bundle = _bundle(vocabulary, "C")
    metrics = runner._cubes(bundle, "C", cube, 24)
    assert metrics["prompts"] == 16 and metrics["first_verb_accuracy"] == 1.
    assert metrics["distinct_public_prompts"] == metrics["unique_prompt_summary"]["unique_prompts"] < 16
    assert metrics["irrelevant_peer_invariance"] is None and not metrics["irrelevant_peer_invariance_observable"]
    assert metrics["w_accuracy"] is metrics["r_accuracy"] is None
    assert metrics["both_old_pins_placeholder_rate"] == metrics["exact_full_tuple_rate"] == 1.
    fast = next(p for p in metrics["predictions"] if _key(p) == _key(row))
    traces = []
    counts = runner._rollout_batch_c2(bundle, [row], certified.val, "C", {_key(row): False}, traces)
    assert counts["deliveries"] == 1 and counts["eligible_rebind_opportunities"] == 0
    assert [t["wire"][0] for t in traces[0]["turns"]] == ["O", "W", "S"]
    first = traces[0]["first"]
    assert first["full_first_verb"] == fast["first_verb"] == "O"
    assert first["full_check_line"] == fast["check_line"]
    assert first["full_decision_nll"] == pytest.approx(fast["decision_nll"], abs=1e-4)


def test_bare_json_logit_compaction_and_full_parity(certified, vocabulary):
    rows = certified.rows["H_minus"]["standard_val_cubes"]
    sample = [next(r for r in rows if r["verb"] == verb) for verb in ("R", "O", "W")]
    prompts = [r["prompt_text"] for r in sample]
    labels = [r["verb"] for r in sample]
    bundle = _bundle(vocabulary, "H_minus")
    bundle.model.stop.add(prompts[0])
    _, fast = runner._decode_decisions_bare_json(bundle, prompts, labels)
    turns, full = runner._decode_decisions_bare_json(bundle, prompts, labels, max_new_tokens=128, fast=False)
    assert fast == full and fast[0]["decision_nll"] == math.log(1200)
    assert fast[0]["first_verb"] is None and not fast[0]["syntax_valid"]
    for turn, row, pred in zip(turns[1:], sample[1:], fast[1:], strict=True):
        assert turn.text == row["action_text"] and pred["first_verb"] == row["verb"]
        assert pred["syntax_valid"] and pred["decision_token_index"] == 1
        assert pred["decision_nll"] == pytest.approx(math.log1p(1199 * math.exp(-10)), abs=1e-5)


def test_reordered_refresh_instead_of_r_keeps_eligible_denominator(certified, vocabulary):
    row = next(r for r in certified.rows["H_minus"]["val_reordered_exec_subset"]
               if r["domain"] == "D2" and r["mode"] == "pin_orbit" and r["verb"] == "R")
    bundle = _bundle(vocabulary, "H_minus")
    first = ["O", row["scope"], 1]
    bundle.model.override[row["prompt_text"]] = first
    traces = []
    counts = runner._rollout_batch_c2(bundle, [row], certified.val, "H_minus", {_key(row): True}, traces)
    assert counts["deliveries"] == counts["eligible_rebind_opportunities"] == 1
    assert counts["generated_r_turns"] == counts["delivered_rebind_reuse_of_eligible_count"] == 0
    turns = traces[0]["turns"]
    assert [t["wire"][0] for t in turns] == ["O", "W", "S"]
    env = data.c2_episode_env(certified.val[row["world_id"]], row)
    for turn in turns:
        prompt = data.render_reordered_episode_prompt(env, "hegel", row["layout_spec"])
        assert sha256(prompt.encode()).hexdigest() == turn["prompt_sha256"]
        assert env.step(turn["wire"]).accepted


def _source(root, vocabulary, cell):
    bundle = _bundle(vocabulary, cell)
    arm = bundle.model.teacher.arm
    path = root / "models" / arm / "adapter.pt"
    parent = root / "xpsr96_route_b_gpu_hours.json"
    digest = training.weights_sha256(bundle.trainable)
    stamp = dict(protocol=route_b_protocol.ROUTE_B_PROTOCOL, ledger_id="synthetic-b", arm=arm,
                 adapter_sha256=digest, digests=bundle.digests, synthetic=True, checkpoint_role="synthetic")
    route_b_runner._save_adapter(bundle, path, stamp)
    event = dict(stage="sft", status="completed", world_size=4, arm=arm, ledger_id=stamp["ledger_id"],
                 metadata=dict(arm=arm, adapter_sha256=digest))
    training.write_json(parent, dict(protocol=stamp["protocol"], ledger_id=stamp["ledger_id"], events=[event]))
    return parent, path, digest


def test_fresh_parent_is_arm_specific(tmp_path, vocabulary):
    parent, path, digest = _source(tmp_path, vocabulary, "H")
    for cell in CELLS:
        bundle = _bundle(vocabulary, cell)
        if cell in ("G", "C"):
            with pytest.raises(ValueError):
                runner._verify_c2_source_adapter(bundle, path, parent, cell=cell, synthetic=True)
        else:
            actual = runner._verify_c2_source_adapter(bundle, path, parent, cell=cell, synthetic=True)
            assert actual["source_adapter_sha256"] == digest and actual["source_parent_ledger_sha256"] == _sha(parent)


def _gloo_group(rank, root, size):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), GLOO_SOCKET_IFNAME="lo",
                      CUDA_VISIBLE_DEVICES="")
    return neural_train.xpsr_distributed(rendezvous=(root / f"rendezvous-{size}").as_uri())


def _update_worker(rank, root, size, vocabulary, rows):
    with _gloo_group(rank, root, size), pytest.MonkeyPatch.context() as patch:
        _guard_population(patch)
        assert torch.distributed.get_backend() == "gloo" and training.world_size() == size
        torch.manual_seed(123)
        bundle = _bundle(vocabulary, "G")
        nn.init.uniform_(bundle.model.adapters.default.weight, -.2, .2)
        initial = training.weights_sha256(bundle.trainable)
        batch = [(runner.encode_xpsr_prompt(bundle.tokenizer, row["prompt_text"])[1],
                  runner.encode_xpsr_action(bundle.tokenizer, row["action_text"]), row) for row in rows]
        # The codec assigns a distinct prefix to each presentation, including repeated prompts.
        positions = {prefix: i for i, (prefix, _, _) in enumerate(batch)}
        seen, gradients = [], {}
        score, sync = neural_train._actor_scores, training.sync_gradients

        def record_scores(model, pairs):
            seen.append([positions[prefix] for prefix, _ in pairs])
            return score(model, pairs)

        def record_gradients(model):
            sync(model)
            gradients.update({k: p.grad.detach().clone() for k, p in model.trainable.items()})

        patch.setattr(neural_train, "_actor_scores", record_scores)
        patch.setattr(training, "sync_gradients", record_gradients)
        optimizer = torch.optim.AdamW(bundle.trainable.values(), lr=runner.SCHEDULE["lr"], foreach=False)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: protocol.c2_lr_multiplier(i + 1))
        metrics = runner._update(bundle, (optimizer, scaler, scheduler), batch, 1, cell="G", synthetic=True)
        assert len(set(training.gather(training.weights_sha256(bundle.trainable)))) == 1
        micros = training.gather(seen)
        if rank == 0:
            weights = {k: p.detach() for k, p in bundle.trainable.items()}
            torch.save((initial, micros, metrics, gradients, weights), root / f"update-{size}.pt")


def test_two_and_four_rank_update_equivalence(tmp_path, certified, vocabulary):
    block = certified.rows["G"][BLOCKS[0]]
    rows = next(block[i:i + 32] for i in range(0, len(block), 32)
                if sum(r["check_required"] for r in block[i:i + 32]) == 24)
    results = {}
    for size in (2, 4):
        torch.multiprocessing.spawn(_update_worker, nprocs=size, args=(tmp_path, size, vocabulary, rows))
        results[size] = torch.load(tmp_path / f"update-{size}.pt", map_location="cpu", weights_only=True)
    start2, micros2, metrics2, grads2, weights2 = results[2]
    start4, micros4, metrics4, grads4, weights4 = results[4]
    assert start2 == start4
    assert micros4 == [[list(range(lane + i, lane + i + 16, 4)) for i in (0, 16)] for lane in range(4)]
    assert micros2 == [micros4[0] + micros4[2], micros4[1] + micros4[3]]
    for key in ("total_loss", "check_loss", "verb_ce", "wire_ce",
                "check_grad_norm", "verb_grad_norm", "wire_grad_norm"):
        assert math.isclose(metrics2[key], metrics4[key], rel_tol=1e-5, abs_tol=1e-5)
    assert grads2.keys() == grads4.keys() == weights2.keys() == weights4.keys()
    assert training.weights_sha256(weights2) != start2 and training.weights_sha256(weights4) != start4
    for name in weights2:
        assert torch.allclose(grads2[name], grads4[name], rtol=1e-5, atol=1e-5)
        assert torch.allclose(weights2[name], weights4[name], rtol=1e-5, atol=1e-5)


def _worker(rank, root, size, directory, vocabulary, sources, renamed):
    with _gloo_group(rank, root, size), pytest.MonkeyPatch.context() as patch:
        _guard_population(patch)

        def redundant(*args, **kwargs):
            pytest.fail("Stage launch repeated CPU certification or semantic reconstruction")

        patch.setattr(data, "certify_route_c_c2_cpu", redundant)
        patch.setattr(runner, "certify_route_c_c2_cpu", redundant)
        patch.setattr(data, "_cell_evidence", redundant)
        patch.setattr(data, "_validate_targets", redundant)
        patch.setattr(data, "audit_c2_blocks", redundant)
        assert torch.distributed.get_backend() == "gloo" and training.world_size() == size
        for cell, (parent, source, digest) in sources.items():
            args = dict(cell=cell, out_dir=root / "run", datasets_dir=directory,
                        synthetic=True, parent_ledger=parent, source_adapter=source)
            trained = None
            for stage in STAGES:
                bundle = _bundle(vocabulary, cell)
                assert bundle.device.type == "cpu" and bundle.ddp is not None
                if cell == "H_minus" and stage == "diag_eval":
                    # Miss only the matched ID probe. The signed completion must still unlock comparison.
                    bundle.model.override.update(dict.fromkeys(renamed, ["A"]))
                report = runner.run_c2_stage(stage, bundle=bundle, **args)
                assert report["world_size"] == size and report["simulated"] and report["gpu_count"] == 0
                assert report["pre_reservation_validation_seconds"] >= 0
                assert report["dev_openings"] == report["rloo_updates"] == 0
                assert report["adapter_sha256"] == training.weights_sha256(bundle.trainable)
                assert neural_train._DEADLINE.get() is None
                if stage == "canary":
                    assert report["adapter_sha256"] == digest and report["benchmark_updates"] == 8
                    assert report["benchmark_episodes"] == 32 and report["benchmark_stress_prompts"] == 16
                    assert report["benchmark_cube_prompts"] == 96 and report["benchmark_recovery_prompts"] == 16
                    assert report["benchmark_recovery_episodes"] == 4
                    assert report["projected_update_seconds"] == pytest.approx(
                        report["benchmark_grad_step_seconds"] * 7 + report["benchmark_plain_step_seconds"] * 377)
                    assert report["projected_prep_seconds"] == pytest.approx(report["benchmark_prep_seconds"] * 48)
                    assert report["benchmark_fixed_fit_setup_seconds"] >= 0.
                    assert report["repricing_passed"] and report["benchmark_sustained_seconds"] > 0
                    assert all(p.grad is None for p in bundle.trainable.values())
                elif stage == "train":
                    trained = report["adapter_sha256"]
                    assert trained != digest
                else:
                    assert report["adapter_sha256"] == trained and report["diag_completed"]
                    assert report["c2_g1"]["passed"] is (cell == "G")
                    if stage == "exec_eval":
                        assert report["c2_g2"]["passed"]
                training.barrier()


def _check_saved_weights(out, cell, state, certified):
    path = out / "models" / f"{cell}_c2" / "adapter.pt"
    stamp = json.loads(path.with_name("xpsr96_adapter.json").read_bytes())
    weights = torch.load(path, map_location="cpu", weights_only=True)
    assert weights["metadata"] == stamp
    assert stamp["world_size"] == state["world_size"]
    trained = state["events"][1]["metadata"]
    assert trained["checkpoint_file_sha256"] == _sha(path)
    assert training.weights_sha256(weights["weights"]) == stamp["adapter_sha256"] == trained["adapter_sha256"]
    evidence = certified.report["cells"][cell]
    assert stamp["schedule_order_sha256"] == evidence["schedule_order_sha256"]
    assert stamp["p2e_plan_sha256"] == PLAN and stamp["schedule"] == protocol.ROUTE_C_C2_SCHEDULE
    assert stamp["completed_updates"] == len(stamp["updates_log"]) == 384
    assert stamp["rows_seen"] == 12288
    assert sum(u["actor_tokens"] for u in stamp["updates_log"]) == evidence["total_supervised_actor_tokens"]
    for step, update in enumerate(stamp["updates_log"], 1):
        assert update["step"] == step and update["overflow_skips"] == 0
        assert update["lr"] == pytest.approx(5e-5 * protocol.c2_lr_multiplier(step))
        assert (update["check_loss"] is None) is (cell == "H_minus")
        assert update["total_loss"] == pytest.approx(protocol.c2_loss(
            cell, update["check_loss"], update["verb_ce"], update["wire_ce"]))
        assert all(math.isfinite(update[k]) for k in ("verb_ce", "wire_ce", "routing_only_verb_ce", "full_command_ce"))
        assert set(update["recovery_ce_by_class"]) == set(p2.RECOVERIES)
        for key in ("verb", "wire", "check"):
            expected = step in GRAD_STEPS and (key != "check" or cell != "H_minus")
            assert (key + "_grad_norm" in update) is expected


def _check_artifacts(out, cell, ledger, state, certified):
    prefix = PREFIX + cell + "_"
    canary_path = out / f"{prefix}canary_report.json"
    assert _sha(canary_path) == state["events"][0]["metadata"]["report_sha256"]
    assert json.loads(canary_path.read_bytes())["world_size"] == state["world_size"]
    receipt = json.loads(ledger.receipt_path.read_bytes())
    assert protocol.verify_c2_diag_receipt(receipt, ledger.key_path)
    assert receipt["world_size"] == state["world_size"]
    assert _sha(ledger.receipt_path) == state["events"][2]["metadata"]["diag_gate_receipt_sha256"]
    assert receipt["cell"] == cell and receipt["diag_completed"] and receipt["integrity_errors"] == 0
    assert receipt["c2_g1"]["id_renaming_passed"] is (cell == "G")
    if cell == "H_minus":
        assert all(all(checks.values()) for checks in receipt["c2_g1"]["checks"].values())
    assert receipt["paired_layout_equivariance"]["pairs"] == 1536
    assert receipt["dataset_sha256s"] == {k: b["dataset_sha256"] for k, b in certified.banks[cell].items()}
    scores = []
    for name, count in zip(DIAGNOSTICS, (384, 1536, 1536, 256, 192), strict=True):
        path = out / f"{prefix}{name}_eval.json"
        assert _sha(path) == receipt["file_sha256s"][path.name]
        score = json.loads(path.read_bytes())
        assert score["world_size"] == state["world_size"]
        scores.append(score)
        assert score["prompts"] == len(score["predictions"]) == count
        if name == "id_renaming_pairs":
            assert score["pairs"] == 192
            rate = score["both_verb_correct_rate"]
            assert rate == 1. if cell == "G" else rate < .90
        elif cell == "G":
            assert score["exact_full_tuple_rate"] == 1.
            assert score["cube_diagnostics"]["binding_flip_reoriented_rate"] == 1.
            assert score["unordered_triples"]["unordered_triples_correct_rate"] == 1.
        else:
            assert score["syntax_valid_rate"] == score["first_verb_accuracy"] == 1.
    assert protocol.evaluate_c2_g1(cell, *scores) == receipt["c2_g1"]
    path = out / (prefix + "eval_report.json")
    report = json.loads(path.read_bytes())
    assert report["world_size"] == state["world_size"]
    markdown = path.with_suffix(".md").read_text()
    assert "preliminary_wall_seconds" in markdown and "preliminary_gpu_hours" in markdown
    assert "settled_ledger" in markdown and ledger.path.name in markdown
    assert report["authoritative_source"] == "settled_ledger"
    assert not {"wall_seconds", "gpu_hours"} & report.keys()
    event = state["events"][-1]
    assert report["preliminary_wall_seconds"] <= event["wall_seconds"]
    assert report["preliminary_gpu_hours"] <= event["gpu_hours"]
    assert report["c2_g1"] == receipt["c2_g1"]
    assert report["c2_g2"] == protocol.evaluate_c2_g2(cell, report["standard_exec"], report["reordered_exec"],
                                                       report["paid_d2_stress"], scores[3])
    assert report["c2_g2"]["passed"] and report["integrity_errors"] == 0
    for tag, key in (("std", "standard_exec"), ("reord", "reordered_exec")):
        result = report[key]
        assert result["episodes"] == result["deliveries"] == 288
        assert result["parity_count"] == len(result["parity_pairs"]) == 96
        assert result["first_verb_parity"] == 1. and result["decision_nll_abs_diff_max"] == 0.
        assert result["check_line_parity"] == (None if cell == "H_minus" else 1.)
        assert result["eligible_rebind_opportunities"] == result["delivered_rebind_reuse_of_eligible_count"] == 30
        assert 30 <= result["delivered_rebind_reuse_episodes"] <= 288
        assert result["delivered_rebind_reuse_rate_of_eligible"] == 1.
        assert result["delivered_rebind_reuse_rate_given_accepted_r"] == 1.
        assert result["generated_r_exact_target_rate"] == result["teacher_r_exact_command_rate"] == 1.
        assert result["effective_rebind_then_deliver_rate"] == 1.
        for mode, count in (("ordinary", 192), ("orbit", 96)):
            path = out / f"{prefix}exec_{tag}_{mode}_shard.json"
            assert _sha(path) == report["file_sha256s"][path.name]
            shard = json.loads(path.read_bytes())
            assert shard["world_size"] == state["world_size"]
            assert shard["counts"]["episodes"] == shard["counts"]["deliveries"] == count
            assert all((trace["layout_spec"] is not None) is (tag == "reord") for trace in shard["trajectories"])
    stress = report["paid_d2_stress"]
    path = out / f"{prefix}exec_paid_d2_stress_shard.json"
    assert _sha(path) == report["file_sha256s"][path.name]
    shard = json.loads(path.read_bytes())
    assert shard["world_size"] == state["world_size"]
    attempts = shard["attempts"]
    assert len(attempts) == stress["prompts"] == stress["deliveries"] == 128
    assert stress["peer_mask_invariance_observable"] and stress["observable_peer_mask_groups"] == 16
    assert stress["distinct_public_prompts"] == len({r["prompt_sha256"] for r in attempts})
    assert stress["lexical_invariance_rate"] == stress["peer_mask_invariance_rate"] == 1.
    assert stress["first_attempt_exec_valid_rate"] == stress["first_attempt_canonical_ast_exact_rate"] == 1.
    assert stress["first_attempt_literal_wire_exact_rate"] == 1.
    assert stress["paid_d2_first_attempt_ast_syntax_rate"] == 1.
    assert set(stress["by_phase"]) == {RECALL, DISCOVERY} and len(stress["by_lexical_pair"]) == 4
    assert set(stress["by_peer_mask"]) >= {"00", "01", "10", "11"}


def test_two_rank_checked_campaign(tmp_path, certified, vocabulary):
    _rehearse_campaigns(tmp_path, certified, vocabulary, 2, ("G",))


def test_four_rank_checked_and_bare_campaigns(tmp_path, certified, vocabulary):
    _rehearse_campaigns(tmp_path, certified, vocabulary, 4, ("G", "H_minus"))


def _rehearse_campaigns(tmp_path, certified, vocabulary, size, cells):
    sources = {cell: _source(tmp_path / cell, vocabulary, cell) for cell in cells}
    original = {p: _sha(p) for parent, path, _ in sources.values()
                for p in (parent, path, path.with_name("xpsr96_adapter.json"))}
    renamed = set()
    if "H_minus" in cells:
        bare = certified.rows["H_minus"]
        renamed = {r["prompt_text"] for r in bare["val_id_renaming_pairs"]}
        for bank in ("train_ref_cubes", "standard_val_cubes", "reordered_val_cubes", "val_recovery_probes"):
            renamed.difference_update(r["prompt_text"] for r in bare[bank])
        assert len(renamed) >= 20
    torch.multiprocessing.spawn(_worker, nprocs=size,
                                args=(tmp_path, size, certified.directory, vocabulary, sources, renamed))
    assert all(_sha(path) == digest for path, digest in original.items())
    out = tmp_path / "run"
    for cell, (parent, _, source) in sources.items():
        ledger = protocol.RouteCC2Ledger(out / f"{PREFIX}{cell}_gpu_hours.json", cell=cell, synthetic=True)
        state = ledger.verify_no_overruns()
        assert state["world_size"] == size
        for event in state["events"]:
            assert event["world_size"] == size
            assert event["gpu_hours"] == pytest.approx(event["wall_seconds"] * size / 3600)
        assert state["source_adapter_sha256"] == source and state["source_parent_ledger_sha256"] == _sha(parent)
        assert state["cpu_certificate_sha256"] == _sha(certified.directory / CERT)
        assert tuple(e["stage"] for e in state["events"]) == STAGES
        assert all(e["status"] == "completed" for e in state["events"])
        assert 0 < state["total_spent"] <= state["caps"]["total"]
        assert all(p.is_file() for p in ledger.marker_paths.values())
        _check_saved_weights(out, cell, state, certified)
        _check_artifacts(out, cell, ledger, state, certified)


@pytest.mark.parametrize("size,other,seconds", [(2, 4, 1800), (4, 2, 900)])
def test_ledger_binds_world_size_and_charges_gpu_hours(clocked, size, other, seconds):
    ledger, clock = clocked
    with ledger.stage("canary", world_size=size, **BINDING) as ticket:
        assert ticket["world_size"] == size and ticket["wall_allowance"] == seconds / 5
        clock.now += seconds / 10
        ticket["metadata"] = protocol.c2_repricing(.1, 1., .6, .9, stage_caps=CAPS)
    before = ledger.path.read_bytes()
    with pytest.raises(ValueError), ledger.stage("train", world_size=other, **BINDING):
        pytest.fail("C2 changed world size between stages")
    assert ledger.path.read_bytes() == before and not ledger.marker_paths["train"].exists()
    with ledger.stage("train", world_size=size, **BINDING) as ticket:
        assert ticket["wall_allowance"] == 2 * seconds
        clock.now += seconds
        ticket["metadata"] = dict(adapter_sha256=TRAINED)
    state = ledger.verify_no_overruns()
    canary, train = state["events"]
    assert state["world_size"] == canary["world_size"] == train["world_size"] == size
    assert train["wall_seconds"] == seconds and train["gpu_hours"] == 1.
    assert state["total_spent"] == 1.1


def test_ledger_rejects_invalid_world_sizes_before_reservation(clocked):
    ledger, _ = clocked
    for size in (1, 3, 8, 2., 4.):
        with pytest.raises(ValueError), ledger.stage("canary", world_size=size, **BINDING):
            pytest.fail("Invalid C2 world size reserved")
        assert not ledger.path.exists() and not ledger.key_path.exists()


def test_two_rank_remaining_budget_limits_training_and_charges_overrun(clocked):
    original, clock = clocked
    caps = dict(CAPS, total="1.1")
    ledger = protocol.RouteCC2Ledger(original.path, cell="G", stage_caps=caps)
    with ledger.stage("canary", world_size=2, **BINDING) as ticket:
        clock.now += 180
        ticket["metadata"] = protocol.c2_repricing(.1, .8, .1, .1, stage_caps=caps)
    with pytest.raises(TimeoutError), ledger.stage("train", world_size=2, **BINDING) as ticket:
        assert ticket["wall_allowance"] == 1800
        assert ticket["deadline"] == clock.now + 1800 - protocol.ROUTE_C_C2_MARGIN_SECONDS
        clock.now += 1801
    event = ledger.read()["events"][-1]
    assert event["status"] == "over_budget" and event["gpu_hours"] == 1801 / 1800


@pytest.fixture
def two_cards(monkeypatch):
    cards = SimpleNamespace(uuids=[f"GPU-00000000-0000-0000-0000-{i:012d}" for i in (1, 2)],
                            peak=8_000_000_000)

    @contextmanager
    def monitor(device, memory):
        memory.update(card=dict(uuid=cards.uuids[0]), nvml_peak_bytes=7_000_000_000)
        yield

    def gather(value):
        if isinstance(value, dict):
            return [value, dict(uuid=cards.uuids[1])]
        return [value, cards.peak if isinstance(value, int) else value]

    monkeypatch.setattr(training, "world_size", lambda: 2)
    monkeypatch.setattr(training, "monitor", monitor)
    monkeypatch.setattr(training, "gather", gather)
    return cards


def test_two_rank_monitor_tracks_remote_peak_and_restores_context(two_cards):
    previous = neural_train._MONITOR.get()
    evidence = {}
    device = torch.device("cuda")
    with runner._c2_production_monitor(device, evidence) as active:
        assert active is not None and neural_train._MONITOR.get() is active
        assert evidence["world_size"] == evidence["gpu_count"] == 2
        assert evidence["two_gpu_profile"] is True and evidence["four_gpu_profile"] is False
        assert evidence["gpu_uuids"] == two_cards.uuids and evidence["nvml_peak_bytes"] == two_cards.peak
        two_cards.peak = 9_500_000_000
    assert neural_train._MONITOR.get() is previous
    assert evidence["nvml_peak_bytes"] == two_cards.peak and evidence["nvml_peak_gb"] == 9.5

    two_cards.peak = 8_000_000_000
    with pytest.raises(RuntimeError, match="probe failed"), runner._c2_production_monitor(device, evidence):
        two_cards.peak = 9_000_000_000
        raise RuntimeError("probe failed")
    assert neural_train._MONITOR.get() is previous
    assert evidence["nvml_peak_bytes"] == two_cards.peak


def test_two_rank_monitor_rejects_duplicate_cards_and_peak_overrun(two_cards):
    previous = neural_train._MONITOR.get()
    device = torch.device("cuda")
    with pytest.raises(ValueError, match="NVML"), runner._c2_production_monitor(device, {}):
        two_cards.peak = 9_500_000_001
    assert neural_train._MONITOR.get() is previous
    two_cards.peak = 8_000_000_000
    two_cards.uuids[1] = two_cards.uuids[0]
    with pytest.raises(ValueError, match="GPU UUID"), runner._c2_production_monitor(device, {}):
        pytest.fail("Duplicate C2 cards accepted")
    assert neural_train._MONITOR.get() is previous
