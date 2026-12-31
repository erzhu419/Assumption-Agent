"""CPU contract for K=352 certification, authenticated replay and two-rank Gloo."""

from collections import Counter
from contextlib import redirect_stderr
from copy import deepcopy
from datetime import timedelta
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from itertools import permutations, product
import json
import os
from pathlib import Path
import re
from shutil import copytree
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from hegel_o2o.cross_domain_revision import (
    check_grammar_v2 as grammar, families, k352_eval_data as data,
    k352_eval_protocol as protocol, k352_eval_runner as runner, memory,
    route_c_data as val, route_c_p2_data as p2, route_c_p2d_data as p2d,
)
from hegel_o2o.cross_domain_revision.neural_protocol import PromptOverflowError
from hegel_o2o.cross_domain_revision.neutral_env import common_prefix
from hegel_o2o.cross_domain_revision.route_b_data import B1bPublicTeacher
from hegel_o2o.cross_domain_revision.types import ARMS, DOMAINS

CELLS = ("H", "G", "C")
LAYOUTS = ("std", "reord")
MODES = ("ordinary", "clean_prefix")
BATTERIES = tuple(f"{layout}_{mode}" for layout, mode in product(LAYOUTS, MODES))
BINDINGS = tuple(product(range(2), repeat=2))
ORDERS = tuple(permutations(range(4)))
WIDTH = "width_surrogate_eval"
CERTIFICATE = "xpsr96_k352_eval_cpu_certificate.json"
STATELESS = dict(ordinary="7", clean_prefix="513/200")
STEADY_HISTORICAL = dict(ordinary="73/10", clean_prefix="573/200")
ALL_SHOCKS_HISTORICAL = dict(ordinary="5799/800", clean_prefix="2251/800")


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _read(path):
    return json.loads(path.read_bytes())


class _ProxyTokenizer:
    """Lossless ASCII test codec with real CHECK offsets and the frozen decision IDs."""

    eos_token_id = 1
    _pieces = re.compile(r'\["| ?[A-Za-z?]{1,2}|[0-9]{1,3}|[^\w\s]{1,3}|.', re.DOTALL)
    _special = {'["': 1183, **p2.VERB_TOKEN_IDS}
    _reverse = {index: piece for piece, index in _special.items()}

    @classmethod
    def _token(cls, piece):
        if piece in cls._special:
            return cls._special[piece]
        return 2048 + int.from_bytes(piece.encode("ascii"), "big")

    def encode(self, text, *, add_special_tokens=False):
        return [self._token(piece) for piece in self._pieces.findall(text)]

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=True):
        pieces = list(self._pieces.finditer(text))
        return dict(input_ids=[self._token(m.group()) for m in pieces],
                    offset_mapping=[m.span() for m in pieces])

    def decode(self, ids, **kwargs):
        return "".join(self._reverse[i] if i in self._reverse else
                       (i - 2048).to_bytes(3, "big").lstrip(b"\0").decode("ascii")
                       for i in ids if i != self.eos_token_id)


@pytest.fixture(scope="module")
def tokenizer():
    return _ProxyTokenizer()


@pytest.fixture(scope="module")
def certified(tmp_path_factory, tokenizer):
    directory = tmp_path_factory.mktemp("certified")
    # A single shock per DEV parent keeps Gloo small while preserving all cluster keys.
    dev = families.generate_xpsr96_worlds()[::4]
    report = data.certify_k352_eval_cpu(
        tokenizer, directory, train_worlds=p2.generate_c3p2_train_worlds()[:1],
        val_worlds=val.generate_c3p1_val_worlds(16, val.VAL_SEED)[:4], dev_worlds=dev)
    certificate = _read(directory / CERTIFICATE)
    assert certificate == json.loads(json.dumps(report))
    banks = data.load_k352_eval_banks(directory, certificate)
    return SimpleNamespace(directory=directory, certificate=certificate, banks=banks)


def test_frozen_closure_and_checkpoint_lineage():
    root = Path(protocol.__file__).parent
    docs = root.parents[1] / "docs" / "hegel_o2o"
    c2b = _read(docs / "xpsr96_route_c_c2b_results_summary.json")
    frozen = c2b["implementation_files_23_sha256"]
    actual = protocol.current_k352_eval_implementation_files_sha256()
    new = {Path(module.__file__).name for module in (protocol, data, runner)}
    assert len(frozen) == 23 and len(actual) == 26 and list(actual) == sorted(actual)
    assert actual == {**frozen, **{name: _sha(root / name) for name in new}}
    assert all(_sha(root / name) == digest for name, digest in actual.items())
    assert protocol.K352_EVAL_PROTOCOL == "xpsr96_k352_eval_v1"
    assert protocol.K352_CPU_CERTIFICATE_NAME == CERTIFICATE
    assert protocol.K352_PRIMARY_CELLS == CELLS
    assert protocol.FROZEN_C2B_CERTIFICATE_SHA256 == c2b["cpu_certificate_sha256"]
    c2 = _read(docs / "xpsr96_route_c_c2_results_summary.json")
    assert protocol.FROZEN_C2_CERTIFICATE_SHA256 == c2["cpu_certificate_sha256"]
    adapters = protocol.K352_FROZEN_ADAPTERS
    assert set(adapters) == set(CELLS)
    for cell, arm in zip(CELLS, ARMS, strict=True):
        adapter = adapters[cell]
        assert adapter["arm"] == arm and adapter["check_enabled"] is True
        assert adapter["historical_memory"] is (cell != "C")
        if cell != "C":
            checkpoint = c2b["checkpoints"][f"{cell}_c2b"]
            for field in ("adapter_sha256", "checkpoint_file_sha256", "stamp_sha256"):
                assert adapter[field] == checkpoint[field]
            assert adapter["source_protocol"] == "xpsr96_route_c_c2b_v1"
    assert adapters["C"]["adapter_sha256"] == (
        "1c37b6769ac7b2d549e08df7c5179d4aa1930887292a658b184269046a3969d5")
    historical = protocol.K352_HISTORICAL_REFERENCE_ADAPTERS["H_minus"]
    assert historical["adapter_sha256"] == "5c8ca6dacf3f940421d50b26137f49cec95fda298d14cc98ecec5fd658b5c92b"
    assert historical["check_enabled"] is False and historical["historical_memory"] is True
    assert historical["source_protocol"] == adapters["C"]["source_protocol"] == "xpsr96_route_c_c2_v1"
    with pytest.raises(TypeError):
        adapters["H"] = adapters["G"]
    with pytest.raises(TypeError):
        adapters["H"]["check_enabled"] = False


def test_caps_and_held_cpu_certificate(certified):
    caps = protocol.PROSPECTIVE_DEV_BUDGET_CAPS
    parts = ("surrogate_qual", *CELLS, "shared_overhead")
    assert [caps[k] for k in parts] == list(map(Decimal, ("1", "3.4", "4.9", "2.5", "0.2")))
    assert sum(caps[k] for k in parts) == caps["dev_total_hard_cap"] == Decimal("12.0000")
    assert caps["max_continuous_outer_wall_seconds"] == 21600
    assert caps["prospective_cumulative_ceiling"] == Decimal("59.7310")
    assert protocol.PRIOR_ROUTE_B_C_CLOSED_GPU_H == Decimal("47.73019765811111111111111111")
    assert protocol.PRIOR_ROUTE_B_C_CLOSED_GPU_H_DISPLAY == Decimal("47.730197659")
    assert protocol.PRIOR_ROUTE_B_C_CLOSED_GPU_H + 12 <= caps["prospective_cumulative_ceiling"]
    assert protocol.K352_NVML_LIMIT_BYTES == 9_500_000_000
    cert = certified.certificate
    assert cert["protocol"] == protocol.K352_EVAL_PROTOCOL
    assert cert["passed"] and not cert["full_population"]
    assert cert["previously_exposed_route_ab_dev_split"] is True
    assert cert["pinned_tokenizer"] is False
    assert cert["gpu_execution_authorized"] is caps["gpu_execution_authorized"] is False
    assert cert["dev_model_inferences"] == cert["rloo_updates"] == cert["confirm_worlds_generated"] == 0
    assert cert["implementation_files_sha256"] == protocol.current_k352_eval_implementation_files_sha256()
    assert not re.search(r'"(?:hostname|username|email|ip_address|gpu_uuid|gpu_uuids)"\s*:', json.dumps(cert))
    ceiling = cert["teacher_ceiling"]
    for mode in MODES:
        assert ceiling["H"][mode]["utility"] == ceiling["G"][mode]["utility"] == STEADY_HISTORICAL[mode]
        assert ceiling["C"][mode]["utility"] == STATELESS[mode]
        assert ceiling["economic_headroom"][mode] == "3/10"
    for cell in CELLS:
        for name, rows in certified.banks[cell].items():
            path = data.k352_dataset_path(certified.directory, cell, name)
            entry = cert["datasets"][cell][name]
            assert _sha(path) == entry["sha256"] and entry["rows"] == len(rows)
    for path in (Path(__file__), Path(data.__file__), Path(protocol.__file__), Path(runner.__file__),
                 certified.directory / CERTIFICATE):
        text = path.read_text(encoding="utf-8")
        assert not any(p in text for p in ("/" + "home/", "/mnt" + "/data"))
        assert not re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b|GPU-[a-fA-F0-9-]{36}", text)
        assert not re.search(r"[\w.-]+@[\w.-]+\.[A-Za-z]{2,}", text)


def test_backward_equivalence_and_surrogate_coverage(certified, tokenizer):
    cert = certified.certificate
    assert grammar.CHECK_GRAMMAR_V2_VERSION == "check_v2_2_3_digit"
    two = cert["two_digit_equivalence"]
    assert two["passed"] and two["equivalence_rate"] == 1 and two["errors"] == 0
    assert all(two[k] for k in ("format_equivalent", "parse_equivalent", "score_equivalent",
                                "extract_equivalent", "spans_equivalent"))
    examples = {"28/68": "ACCEPT", "128/168": "ACCEPT", "8/68": "REJECT",
                "1280/168": "REJECT", "028/068": "REJECT"}
    for example, result in examples.items():
        a, b = example.split("/")
        text = f'CHECK T1Q0 T1 {a} S S {b} K S\n["S"]'
        assert grammar.parse_check_v2_action(text, require_check=True)["syntax_valid"] is (result == "ACCEPT")
        assert cert["smoke_grammar_checks"][example] == result
    wide = cert["three_digit_roundtrip"]
    assert wide["passed"] and wide["errors"] == 0
    assert wide["hegel_generic_operand_parity_rate"] == wide["current_placeholder_rate"] == 1
    assert 0 < wide["max_action_tokens_v2"] <= protocol.K352_MAX_NEW_TOKENS == 128
    assert 0 < wide["max_check_plus_verb_tokens_v2"] <= 22 == protocol.K352_FAST_MAX_NEW_TOKENS - 4
    coverage = wide["coverage"]
    assert set(coverage) == {"ids_only_3digit", "ids_3digit_plus_confirm_style_units"}
    for item in coverage.values():
        assert item["permutations"] == 24 and item["pin_masks"] == 16
        assert item["relabels"] == item["id_positions"] == item["recovery_classes"] == 4
        assert item["matching_focal_and_peer_masks"] == 4

    for cell, arm in zip(CELLS, ARMS, strict=True):
        row = certified.banks[cell]["width_surrogate"][0]["row_2d"]
        prompt, wire = row["prompt_text"], row["wire"]
        operands = grammar.extract_check_v2_operands(prompt, arm)
        assert operands == p2d.extract_p2d_check_operands(prompt, arm)
        action = grammar.format_check_v2_action(prompt, wire, arm)
        assert action == p2d.format_p2d_check_action(prompt, wire, arm)
        assert tokenizer.decode(tokenizer.encode(action)) == action
        parsed = grammar.parse_check_v2_action(action, require_check=True)
        assert parsed == p2d.parse_c3p2d_action(action, require_check=True)
        for guess in (parsed["operands"], None):
            args = parsed["copy_bits"], operands[:2], guess, operands[2:]
            assert grammar.score_check_v2_operands(*args) == p2d.score_p2d_check_operands(*args)
        assert grammar.annotate_check_v2_token_spans(tokenizer, action, True) == (
            p2d.annotate_c3p2d_token_spans(tokenizer, action, True))


def test_all_population_bounds_and_overflow(certified):
    assert protocol.K352_MAX_MEMORY_TOKENS == 352 and protocol.K352_MAX_MODEL_WINDOW == 1792
    bounds = certified.certificate["capacity"]
    assert set(bounds) == {"train_val_2digit", "train_val_3digit_ids_only", "train_val_3digit_confirm_units",
                           "xpsr96_dev_2digit", "xpsr96_dev_3digit_confirm_units"}
    for population in bounds.values():
        assert set(population) == set(ARMS)
        for entry in population.values():
            peak = entry["max_reachable_memory_tokens"]
            assert 0 < entry["max_clean_teacher_memory_tokens"] <= peak <= 352
            assert entry["headroom_vs_352"] == 352 - peak and entry["fits_k352"]
            assert entry["headroom_vs_1792"] == 1792 - entry["max_reserved_tokens"] >= 0
            assert entry["fits_window_1792"]
    protocol.enforce_k352_token_bounds(1664, 352)
    protocol.enforce_k352_token_bounds(1766, 352, max_new_tokens=26)
    for prompt, history, cap in ((1664, 353, 128), (1665, 352, 128), (1767, 10, 26)):
        with pytest.raises(PromptOverflowError):
            protocol.enforce_k352_token_bounds(prompt, history, max_new_tokens=cap)


def test_public_observability_and_confirmation_metadata(certified):
    cert = certified.certificate
    assert cert["observability"]["passed"] and cert["observability"]["failures"] == 0
    assert all(cert["observability"][key] for key in ("full_prompt_aliasing", "neutral_action_invariance",
                                                       "lossless_parity", "anti_steganography"))
    original = p2.generate_c3p2_train_worlds()[0]
    wide = grammar.synthetic_id_surrogate(original, confirm_style_units=True)
    assert tuple(name[:2] for name in wide.spec.units) == ("CL", "CM")
    for world in (original, wide, families.generate_xpsr96_worlds()[0]):
        assert memory.verify_lossless_parity(world)
        assert memory.verify_current_anti_steganography(world)
        env = common_prefix(world, 5)
        prompt = env.prompt("current")
        expected = B1bPublicTeacher("current").act(prompt)
        # A branch with no discovery admissions must alias the entire public prompt.
        empty = common_prefix(world, 0)
        for _ in range(5):
            empty.step(["A"])
        assert empty.prompt("current") == prompt
        assert B1bPublicTeacher("current").act(empty.prompt("current")) == expected
    spec = dict(families.CONFIRMATION_PROTOCOL_SPEC)
    assert spec == dict(protocol.EXPECTED_CONFIRMATION_PROTOCOL_SPEC)
    assert (spec["seed"], spec["parents_per_domain"], spec["worlds"]) == (2027, 64, 768)
    assert spec["graph_id_range"] == (100, 1000) and spec["unit_prefixes"] == ("CL", "CM")
    assert spec["salt_range"] == (2**60, 2**61) and spec["pin_slots"] == ("T0", "T1", "Q0", "Q1")
    with pytest.raises(TypeError):
        families.CONFIRMATION_PROTOCOL_SPEC["seed"] = 0
    structure = cert["confirmation"]
    assert structure["nominal_parents"] == 192 and structure["layout_salt_clusters"] == 24
    assert structure["dev_nominal_parents"] == 24 and structure["dev_layout_salt_clusters"] == 6
    assert cert["confirm_worlds_generated"] == 0


def test_metadata_drift_rejected_before_generating_any_population(monkeypatch):
    altered = dict(families.CONFIRMATION_PROTOCOL_SPEC, seed=0)
    monkeypatch.setattr(families, "CONFIRMATION_PROTOCOL_SPEC", altered)
    with pytest.raises(ValueError, match="specification"):
        data._confirmation_metadata()


def _rename_prompt(prompt, id_map):
    """Reconstruct exactly the two projections without touching numeric payloads."""
    header, body = prompt.split("\n")
    view = json.loads(body)
    view["ids"] = [id_map[old] for old in view["ids"]]
    records = header.split()
    for i, record in enumerate(records[2:], 2):
        if record.startswith("C["):
            records[i] = re.sub(r"\d+(?==[A-Z])", lambda m: id_map[m[0]], record)
        else:
            event, snapshot = record.split("@")
            records[i] = event + "@" + re.sub(r"\d+", lambda m: id_map[m[0]], snapshot)
    return " ".join(records) + "\n" + json.dumps(view, separators=(",", ":"))


@pytest.fixture(scope="module")
def width_banks(tokenizer):
    return data.build_paired_width_intervention_banks(tokenizer)


def test_paired_width_intervention_all_48_validation_parents(tokenizer, width_banks):
    worlds = {w.world_id: w for w in val.generate_c3p1_val_worlds(16, val.VAL_SEED)}
    assert len(worlds) == 192 and all(w.split == val.VAL_SPLIT for w in worlds.values())
    banks = width_banks
    assert set(banks) == set(CELLS)
    parents = {w.parent_id for w in worlds.values()}
    for cell, arm in zip(CELLS, ARMS, strict=True):
        pairs = banks[cell]["width_surrogate"]
        assert len(pairs) == 448
        routing = [pair for pair in pairs if pair["kind"] == "routing"]
        recovery = [pair for pair in pairs if pair["kind"] == "recovery"]
        assert len(routing) == 384 and len(recovery) == 64
        assert Counter(p["recovery"] for p in recovery) == dict.fromkeys(val.RECOVERIES, 16)
        assert Counter(p["routing_verb"] for p in routing) == dict(W=192, R=96, O=96)
        assert all(pair["split"] == val.VAL_SPLIT for pair in pairs)
        if cell != "C":
            assert Counter(p["row_2d"]["verb"] for p in routing) == dict(W=192, R=96, O=96)
        assert Counter((p["parent_id"], p["layout"]) for p in routing) == dict.fromkeys(
            product(parents, ("standard", "reordered")), 4)
        assert {p["scope"] for p in routing} == {"T", "Q"}
        reordered = [p["layout_spec"] for p in routing if p["layout"] == "reordered"]
        assert {tuple("TTQQ"[i] for i in spec["order"]) for spec in reordered} == set(permutations("TTQQ"))
        assert {(s["relab_t"], s["relab_q"]) for s in reordered} == set(BINDINGS)
        assert Counter(tuple(s["order"]) for s in reordered) == dict.fromkeys(ORDERS, 8)
        for pair in pairs:
            world = worlds[pair["world_id"]]
            assert pair["parent_id"] == world.parent_id
            rename = pair["id_map"]
            assert set(rename) == set(world.spec.graph.ids) and len(set(rename.values())) == 4
            assert all(re.fullmatch("[1-9][0-9]{2}", ident) for ident in rename.values())
            short, long = pair["row_2d"], pair["row_3d"]
            assert _rename_prompt(short["prompt_text"], rename) == long["prompt_text"]
            assert tuple(rename.get(x, x) for x in short["expected_operands"]) == tuple(long["expected_operands"])
            assert short["wire"] == long["wire"] and short["verb"] == long["verb"]
            for item in (short, long):
                prompt = item["prompt_text"]
                expected = grammar.extract_check_v2_operands(prompt, arm)
                assert tuple(item["expected_operands"]) == expected
                assert item["wire"] == B1bPublicTeacher(arm).act(prompt)
                if cell == "C":
                    assert expected[4] == expected[7] == "?"
                assert item["prompt_tokens"] == len(tokenizer.encode(prompt)) <= 1664
                assert item["memory_tokens"] == len(tokenizer.encode(memory.memory_text(prompt))) <= 352
                assert 0 < item["check_plus_verb_tokens"] <= 22
    for h, g in zip(banks["H"]["width_surrogate"], banks["G"]["width_surrogate"], strict=True):
        assert h["world_id"] == g["world_id"] and h["id_map"] == g["id_map"]
        assert h["layout_spec"] == g["layout_spec"]
        for key in ("row_2d", "row_3d"):
            assert h[key]["expected_operands"] == g[key]["expected_operands"]
            assert h[key]["verb"] == g[key]["verb"]


def test_audit_opposite_scope_provenance(certified):
    row = certified.banks["G"]["width_surrogate"][0]["row_2d"]
    view = memory.decode_prompt(row["prompt_text"])
    off = "Q" if view["scope"] == "T" else "T"
    history = [entry for entry in memory._recover_for_audit(view) if entry["scope"] == off]
    opposite = []
    for bit in range(2):
        index = view["slots"].index(f"{off}{bit}")
        opposite.append((view["ids"][index], history[-1]["pins"][bit], view["live"][index]))
    expected = row["expected_operands"][2:]
    own, alternate = expected[1:4], expected[4:]
    unused = next(str(i) for i in range(10, 100) if str(i) not in view["ids"])
    cases = {
        "exact_opposite_scope_triple_copy": opposite[1],
        "partial_opposite_scope_copy_id_plus_pin": (*opposite[0][:2], alternate[2]),
        "partial_opposite_scope_copy_id_only": (opposite[1][0], *alternate[1:]),
        "same_scope_alt_id_pin_error": (alternate[0], opposite[0][1], alternate[2]),
        "same_scope_active_id_duplicated": own,
        "other_non_opposite_error": (unused, *alternate[1:]),
    }
    predictions = []
    for verb in (row["verb"], "A" if row["verb"] != "A" else "S"):
        for triple in cases.values():
            predictions.append(dict(operands=[*expected[:4], *triple], first_verb=verb,
                                    check_syntax_valid=True))
        predictions.append(dict(operands=[expected[0], *opposite[0], *opposite[1]], first_verb=verb,
                                check_syntax_valid=True))
    predictions.extend([dict(operands=expected, first_verb=row["verb"], check_syntax_valid=True),
                        dict(operands=None, first_verb=None, check_syntax_valid=False)])
    result = data.audit_isolated_alt_slot_provenance(predictions, [row] * len(predictions))
    assert result["overall"] == dict.fromkeys(cases, 2)
    assert result["correct_verb"] == result["wrong_verb"] == dict.fromkeys(cases, 1)
    assert result["isolated_alt_slot_errors"] == 12 and result["mixed_active_and_alt"] == 2
    assert result["mixed_by_verb"] == dict(correct_verb=1, wrong_verb=1)
    assert result["syntax_invalid"] == 1
    with pytest.raises(ValueError):
        data.audit_isolated_alt_slot_provenance(predictions, [row])


def test_mixed_provenance_joint_counts_and_frozen_evidence(tokenizer, tmp_path):
    worlds = val.generate_c3p1_val_worlds()[:4]
    pairs = data.build_paired_width_intervention_banks(tokenizer, worlds)["G"]["width_surrogate"]
    row = next(pair["row_2d"] for pair in pairs if pair["layout"] == "reordered")
    expected = row["expected_operands"][2:]
    own = expected[1:4]
    peer, other = data._opposite_triples(row["prompt_text"])
    correct = row["verb"]
    wrong = "A" if correct != "A" else "S"

    def prediction(verb, active, alternate):
        return dict(prompt_sha256=row["prompt_sha256"], first_verb=verb, check_syntax_valid=True,
                    operands=[expected[0], *active, *alternate])

    mixed = [prediction(verb, peer, alternate)
             for verb, copies, duplicates in ((correct, 3, 2), (wrong, 2, 4))
             for alternate in [other] * copies + [own] * duplicates]
    isolated = [prediction(verb, own, other) for verb in [correct] * 58 + [wrong] * 6]
    invalid = dict(prompt_sha256=row["prompt_sha256"], check_syntax_valid=False)
    predictions = mixed + isolated + [invalid, invalid]
    rows = [row] * len(predictions)
    original = dict(row_count=len(rows), prompts_sha256=data._digest([r["prompt_text"] for r in rows]))
    c2b = {"cells": {"G": {"datasets": {"reordered_val_cubes": original}}}}
    bank, preds = tmp_path / "bank.json", tmp_path / "predictions.json"
    bank.write_text(json.dumps(rows), encoding="utf-8")
    preds.write_text(json.dumps(predictions), encoding="utf-8")
    report = data._audit_evidence(preds, bank, c2b)
    zeros = dict.fromkeys(report["overall"], 0)
    assert report["full_c2b_population"] and report["mixed_active_and_alt"] == 11
    assert report["mixed_by_verb"] == dict(correct_verb=5, wrong_verb=6)
    assert report["mixed_by_category"] == dict(
        zeros, exact_opposite_scope_triple_copy=5, same_scope_active_id_duplicated=6)
    assert report["mixed_by_verb_and_category"] == dict(
        correct_verb=dict(zeros, exact_opposite_scope_triple_copy=3, same_scope_active_id_duplicated=2),
        wrong_verb=dict(zeros, exact_opposite_scope_triple_copy=2, same_scope_active_id_duplicated=4))

    # Exchange two verdicts across categories, preserving both marginals.
    mixed[0]["first_verb"], mixed[-1]["first_verb"] = wrong, correct
    changed = data.audit_isolated_alt_slot_provenance(predictions, rows)
    assert all(changed[k] == report[k] for k in ("mixed_by_verb", "mixed_by_category"))
    preds.write_text(json.dumps(predictions), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen C2b"):
        data._audit_evidence(preds, bank, c2b)


def test_dev_matched_prefixes_layout_balance_and_teacher_ceiling(tokenizer):
    worlds = {w.world_id: w for w in families.generate_xpsr96_worlds()}
    assert len(worlds) == 96 and len({w.parent_id for w in worlds.values()}) == 24
    banks = data.build_k352_dev_banks(tokenizer)
    assert set(banks) == set(CELLS)
    for cell in CELLS:
        assert set(banks[cell]) == {f"dev_{key}" for key in BATTERIES}
        for rows in banks[cell].values():
            assert len(rows) == 96 and {r["world_id"] for r in rows} == set(worlds)
            assert all(r["previously_exposed_route_ab_dev_split"] is True for r in rows)
    for layout in LAYOUTS:
        ordinary = f"dev_{layout}_ordinary"
        clean = f"dev_{layout}_clean_prefix"
        specs = [r["layout_spec"] for r in banks["H"][ordinary]]
        orders = Counter(tuple(s["order"]) for s in specs)
        bits = Counter((s["relab_t"], s["relab_q"]) for s in specs)
        if layout == "std":
            assert orders == {(0, 1, 2, 3): 96} and bits == {(0, 0): 96}
        else:
            assert orders == dict.fromkeys(ORDERS, 4) and bits == dict.fromkeys(BINDINGS, 24)
        for index, row in enumerate(banks["H"][ordinary]):
            world = worlds[row["world_id"]]
            env = data.k352_dev_env(world, row)
            assert env.t == row["t"] == 0 and row["mode"] == "ordinary"
            base = banks["H"][clean][index]
            assert base["mode"] == "clean_prefix" and base["t"] == 5
            for cmd in base["prefix_commands"]:
                assert memory._parity(env)
                prompt = data.render_k352_dev_prompt(env, "hegel", row)
                assert B1bPublicTeacher("hegel").act(prompt) == cmd
                outcome = env.step(cmd)
                assert outcome.accepted
                if outcome.episode is not None:
                    assert outcome.episode.delivery == 1 and outcome.episode.sentinel_preserved
            assert env.t == len(env.outcomes) == 5 and memory._parity(env)
            for cell, arm in zip(CELLS, ARMS, strict=True):
                start, recall = banks[cell][ordinary][index], banks[cell][clean][index]
                assert start["world_id"] == recall["world_id"] == row["world_id"]
                assert start["layout_spec"] == recall["layout_spec"] == row["layout_spec"]
                assert recall["prefix_commands"] == base["prefix_commands"]
                shown = data.render_k352_dev_prompt(env, arm, recall)
                assert sha256(shown.encode()).hexdigest() == recall["prompt_sha256"]
    ceilings = data.verify_dev_banks_teacher_cpu(tokenizer, banks)
    for mode, count in (("ordinary", 1536), ("clean_prefix", 576)):
        for cell in CELLS:
            scores = ceilings[cell][mode]
            assert scores["episodes"] == scores["deliveries"] == count
            expected = (STATELESS if cell == "C" else ALL_SHOCKS_HISTORICAL)[mode]
            assert scores["utility"] == expected and scores["by_layout_utility"] == dict.fromkeys(LAYOUTS, expected)
            assert all(scores[k] == 0 for k in ("stale_deployments", "unsafe_expired_write_attempts", "rejections",
                                                 "memory_overflows", "prompt_overflows", "parity_errors"))
        h, g, c = (Fraction(ceilings[cell][mode]["utility"]) for cell in CELLS)
        assert h == g > c and h - c == Fraction(ceilings["economic_headroom"][mode]) == Fraction(199, 800)
    row = banks["G"]["dev_reord_clean_prefix"][0]
    for change in (dict(prefix_commands=row["prefix_commands"][:-1]), dict(prompt_sha256="0" * 64)):
        with pytest.raises(ValueError):
            data.k352_dev_env(worlds[row["world_id"]], dict(row, **change))


def _reports():
    """Use exact inclusive rate boundaries and the first passing integer counts."""
    def report(utility):
        result = dict(completed=True, **dict.fromkeys(protocol.K352_ERROR_KEYS, 0))
        for key in BATTERIES:
            ordinary = key.endswith("ordinary")
            result[key] = dict(
                episodes=768 if ordinary else 288, deliveries=753 if ordinary else 288,
                mean_utility_exact=utility, stale_deployments=0, unsafe_expired_write_attempts=0,
                integrity_errors=0, generation_truncations=0, discovery_episodes=192 if ordinary else 0,
                discovery_lifts=183 if ordinary else 0, eligible_rebind_opportunities=24,
                delivered_rebind_reuse_of_eligible_count=22, syntax_valid_rate="0.99", exec_valid_rate="0.95")
        return result

    def width_row(hits):
        return dict(rows=448, exact_check_count=hits, verb_correct=hits,
                    exact_check_rate=hits / 448, verb_accuracy=hits / 448)

    width = dict(completed=True, pairs=448, two_digit=width_row(439), three_digit=width_row(426),
                 **dict.fromkeys(protocol.K352_ERROR_KEYS, 0))
    h, g, c = report("7"), report("34/5"), report("67/10")
    g["reord_clean_prefix"]["mean_utility_exact"] = "71/10"
    return [h, g, c, width]


def _budget():
    return dict(total_dev_gpu_h="12.0000", cumulative_gpu_h=str(protocol.PRIOR_ROUTE_B_C_CLOSED_GPU_H + 12),
                world_size=2, stage_gpu_h=dict(surrogate_qual="1", H="3.4", G="4.9", C="2.5",
                                              shared_overhead="0.2"),
                registry_continuous_seconds="21599", outer_log_continuous_seconds="21600",
                allocation_seconds="21600")


def _width_emission(tokenizer, target, command):
    raw = target["action_text"].partition("\n")[0] + "\n" + command
    ids = tokenizer.encode(raw, add_special_tokens=False)
    return dict(raw_text=raw, actor_ids=ids, actor_tokens=len(ids), stop_reason="max_new_tokens")


def test_width_23_write_corruptions_fail_both_verb_gates(width_banks, tokenizer):
    rows = width_banks["H"]["width_surrogate"]
    predictions = runner._width_batch(runner._RehearsalActor(tokenizer, "hegel"), rows)
    corruptions = 0
    for pair, pred in zip(rows, predictions, strict=True):
        if pair["row_3d"]["verb"] == "W" and corruptions < 23:
            pred["row_3d"] = _width_emission(tokenizer, pair["row_3d"], '["Write"]')
            corruptions += 1
    assert corruptions == 23
    width = runner._width_summary(rows, predictions, "hegel", tokenizer)
    two, three = width["two_digit"], width["three_digit"]
    assert two["exact_check_count"] == three["exact_check_count"] == two["verb_correct"] == 448
    assert three["verb_correct"] == 425 and three["verb_accuracy"] == 425 / 448
    assert round(100 * three["verb_accuracy"], 2) == 94.87
    assert round(100 * (two["verb_accuracy"] - three["verb_accuracy"]), 2) == 5.13
    result = protocol.evaluate_k352_dev_gates(*_reports()[:3], width, budget=_budget())
    assert not result["passed"] and {k for k, v in result["checks"].items() if not v} == {
        "h_3digit_surrogate_verb_ge_95", "h_3digit_vs_2digit_verb_drop_le_3pp"}


@pytest.fixture(scope="module")
def width_pair(tokenizer):
    worlds = val.generate_c3p1_val_worlds(16, val.VAL_SEED)[:4]
    return data.build_paired_width_intervention_banks(tokenizer, worlds)["H"]["width_surrogate"][0]


@pytest.mark.parametrize("verb,label", [("W", "Write"), ("W", "W2"), ("R", "Reject"), ("O", "Observe"),
                                        ("L", "Listen"), ("S", "Stop"), ("A", "Abort")])
def test_width_verb_requires_closed_quote_and_exact_decision(width_pair, tokenizer, verb, label):
    pair = deepcopy(width_pair)
    target = pair["row_3d"]
    target["verb"] = verb
    pred = runner._width_batch(runner._RehearsalActor(tokenizer, "hegel"), [pair])[0]

    def score(emission):
        pred["row_3d"] = emission
        summary = runner._width_summary([pair], [pred], "hegel", tokenizer)
        assert summary["integrity_errors"] == 0 and summary["three_digit"]["exact_check_count"] == 1
        return summary["three_digit"]["verb_correct"]

    tail = {"W": ',"CL0_0"', "S": "]", "A": "]"}.get(verb, ',"T0"')
    good = _width_emission(tokenizer, target, f'["{verb}"' + tail)
    prefix = tokenizer.encode(good["raw_text"].partition("\n")[0] + "\n")
    decision = prefix + [1183, p2.VERB_TOKEN_IDS[verb]]
    assert good["actor_ids"][:len(decision)] == decision and score(good) == 1
    assert runner._RehearsalTokenizer().encode(good["raw_text"]) == good["actor_ids"]
    assert score(_width_emission(tokenizer, target, f'["{verb}')) == 0
    bad = _width_emission(tokenizer, target, f'["{label}"]')
    assert tokenizer.decode(bad["actor_ids"]) == bad["raw_text"] and score(bad) == 0
    # Even an alternative tokenization with the right decision ID must close the label immediately.
    split = decision + tokenizer.encode(label[1:] + '"]')
    assert tokenizer.decode(split) == bad["raw_text"]
    assert score(dict(bad, actor_ids=split, actor_tokens=len(split))) == 0
    other = p2.VERB_TOKEN_IDS["W" if verb != "W" else "R"]
    for index, replacement in ((0, 0), (len(prefix), 0), (len(prefix) + 1, other)):
        wrong = good["actor_ids"].copy()
        wrong[index] = replacement
        assert score(dict(good, actor_ids=wrong)) == 0
    assert score(dict(good, actor_ids=decision[:-1], actor_tokens=len(decision) - 1)) == 0


def test_width_actor_id_validation_and_cap(width_pair, tokenizer):
    pair = width_pair
    pred, = runner._width_batch(runner._RehearsalActor(tokenizer, "hegel"), [pair])
    emission = pred["row_3d"]
    ids = emission["actor_ids"]
    assert ids == tokenizer.encode(emission["raw_text"]) and emission["actor_tokens"] == len(ids)
    for bad in (None, tuple(ids), ids[:-1], [True, *ids[1:]], ["1", *ids[1:]]):
        with pytest.raises(ValueError, match="actor_ids"):
            runner._parse(dict(emission, actor_ids=bad), required=True, limit=128)
        with pytest.raises(ValueError, match="actor_ids"):
            runner._width_summary([pair], [dict(pred, row_3d=dict(emission, actor_ids=bad))], "hegel", tokenizer)
    del emission["actor_ids"]
    with pytest.raises(ValueError, match="actor_ids"):
        runner._width_summary([pair], [pred], "hegel", tokenizer)
    raw = emission["raw_text"] + " " * (26 - len(ids))
    emission.update(raw_text=raw, actor_ids=tokenizer.encode(raw), actor_tokens=26)
    summary = runner._width_summary([pair], [pred], "hegel", tokenizer)
    assert summary["three_digit"]["verb_correct"] == 1 and summary["integrity_errors"] == 0
    emission.update(raw_text=raw + " ", actor_ids=tokenizer.encode(raw + " "), actor_tokens=27)
    with pytest.raises(ValueError, match="over-limit"):
        runner._width_summary([pair], [pred], "hegel", tokenizer)


def test_all_prospective_gate_groups_and_pooled_utility():
    report = protocol.evaluate_k352_dev_gates(*_reports(), budget=_budget())
    assert report["passed"] is True and all(report["groups"].values()) and len(report["groups"]) == 13
    assert len(report["checks"]) == 25 and all(report["checks"].values())
    assert report["h_minus_g_clean_prefix_utility"] == dict(std="1/5", reord="-1/10", pooled="1/20")
    for layout in LAYOUTS:
        assert report["ordinary_utility_deltas"][layout] == {"H-G": "1/5", "H-C": "3/10"}


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("index,key,bad,criterion", [
    (0, "episodes", 767, "h_ordinary_delivery_ge_98"),
    (0, "deliveries", 752, "h_ordinary_delivery_ge_98"),
    (0, "discovery_episodes", 191, "h_discovery_lift_ge_95"),
    (0, "discovery_lifts", 182, "h_discovery_lift_ge_95"),
    (0, "delivered_rebind_reuse_of_eligible_count", 21, "h_eligible_rebind_reuse_ge_90"),
    (0, "syntax_valid_rate", "0.98999", "h_syntax_valid_ge_99"),
    (0, "exec_valid_rate", "0.94999", "h_exec_valid_ge_95"),
    (1, "mean_utility_exact", "7", "h_minus_g_ordinary_utility_positive"),
    (2, "mean_utility_exact", "71/10", "h_minus_c_ordinary_utility_positive"),
    (2, "deliveries", 752, "c_competent"),
    (2, "integrity_errors", 1, "c_competent"),
])
def test_ordinary_thresholds(layout, index, key, bad, criterion):
    reports = _reports()
    reports[index][f"{layout}_ordinary"][key] = bad
    result = protocol.evaluate_k352_dev_gates(*reports, budget=_budget())
    assert not result["passed"] and not result["checks"][f"{criterion}_{layout}"]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_rebind_requires_all_24_opportunities(layout):
    reports = _reports()
    row = reports[0][layout + "_ordinary"]
    row.update(eligible_rebind_opportunities=10, delivered_rebind_reuse_of_eligible_count=10)
    result = protocol.evaluate_k352_dev_gates(*reports, budget=_budget())
    assert not result["passed"] and not result["checks"]["h_eligible_rebind_reuse_ge_90_" + layout]


@pytest.mark.parametrize("hits,metric,label", [("exact_check_count", "exact_check_rate", "check"),
                                               ("verb_correct", "verb_accuracy", "verb")])
def test_width_floor_and_drop_are_independent(hits, metric, label):
    floor = "h_3digit_surrogate_" + ("exact_check" if label == "check" else "verb") + "_ge_95"
    drop = f"h_3digit_vs_2digit_{label}_drop_le_3pp"
    for two, three, failures in ((426, 426, []), (426, 425, [floor]), (448, 435, []), (448, 434, [drop])):
        reports = _reports()
        for key, count in (("two_digit", two), ("three_digit", three)):
            reports[3][key].update({hits: count, metric: count / 448})
        result = protocol.evaluate_k352_dev_gates(*reports, budget=_budget())
        assert result["passed"] == (not failures)
        assert [k for k, v in result["checks"].items() if not v] == failures

    for key in ("two_digit", "three_digit"):
        reports = _reports()
        row = reports[3][key]
        row[metric] = 1
        result = protocol.evaluate_k352_dev_gates(*reports, budget=_budget())
        assert not result["checks"][floor] and not result["checks"][drop]
        del row[metric]
        assert protocol.evaluate_k352_dev_gates(*reports, budget=_budget())["passed"]
        for bad in (float(row[hits]), True, 449, -1, None):
            row[hits] = bad
            assert not protocol.evaluate_k352_dev_gates(*reports, budget=_budget())["passed"]


def test_width_requires_explicit_pair_and_row_counts():
    for key in (None, "two_digit", "three_digit"):
        reports = _reports()
        width = reports[3]
        row, field = (width, "pairs") if key is None else (width[key], "rows")
        for value in (447, 448.0, None):
            if value is None:
                del row[field]
            else:
                row[field] = value
            result = protocol.evaluate_k352_dev_gates(*reports, budget=_budget())
            assert not result["checks"]["comparator_completion_and_zero_errors"]
            if key is not None:
                assert not any(v for k, v in result["checks"].items() if k.startswith("h_3digit"))


@pytest.mark.parametrize("key", BATTERIES)
def test_every_battery_is_safety_critical(key):
    for metric, check in (("stale_deployments", "h_stale_deployments_zero_all"),
                          ("unsafe_expired_write_attempts", "h_unsafe_expired_attempts_zero_all")):
        reports = _reports()
        reports[0][key][metric] = 1
        result = protocol.evaluate_k352_dev_gates(*reports, budget=_budget())
        assert not result["passed"] and not result["checks"][check]


def test_unconditional_completion_and_integrity():
    for index in range(4):
        for field in (*protocol.K352_ERROR_KEYS, "completed", None):
            reports = _reports()
            if field is None:
                reports[index] = None
            else:
                reports[index][field] = False if field == "completed" else 1
            result = protocol.evaluate_k352_dev_gates(*reports, budget=_budget())
            assert not result["passed"] and not result["checks"]["comparator_completion_and_zero_errors"]
    reports = _reports()
    reports[1]["reord_clean_prefix"]["mean_utility_exact"] = "36/5"
    result = protocol.evaluate_k352_dev_gates(*reports, budget=_budget())
    assert result["h_minus_g_clean_prefix_utility"]["pooled"] == "0"
    assert not result["passed"] and not result["checks"]["h_minus_g_clean_prefix_utility_positive_pooled"]


def test_production_outer_log_and_budget_limits():
    budget = dict(_budget(), outer_log_sha256="c" * 64, sealed=True)

    def check(budget, digest):
        return protocol.evaluate_k352_dev_gates(*_reports(), budget=budget, outer_log_sha256=digest,
                                                production_authorized=True)

    assert check(budget, "c" * 64)["passed"]
    assert not check(_budget(), "c" * 64)["passed"]
    for invalid, digest in ((budget, None), (budget, "d" * 64),
                            (dict(_budget(), outer_log_sha256="c" * 64), "c" * 64),
                            (dict(budget, sealed=False), "c" * 64), (dict(budget, sealed=1), "c" * 64),
                            (dict(budget, total_dev_gpu_h="12.0001"), "c" * 64),
                            (dict(budget, cumulative_gpu_h="59.7311"), "c" * 64),
                            (dict(budget, outer_log_continuous_seconds="21601"), "c" * 64),
                            (dict(budget, registry_continuous_seconds="21601"), "c" * 64),
                            (dict(budget, total_dev_gpu_h="NaN"), "c" * 64),
                            (dict(budget, stage_gpu_h=dict(budget["stage_gpu_h"], H="3.5", G="4.8")), "c" * 64)):
        result = check(invalid, digest)
        assert not result["passed"] and not result["checks"]["budget_within_prospective_caps"]


def test_sensitivity_exact_means_counts_and_cluster_omissions():
    meta = {w.parent_id: dict(domain=w.domain, b=w.spec.b) for w in families.generate_xpsr96_worlds()}
    parents = sorted(meta)
    h = {layout: dict.fromkeys(parents, "1") for layout in LAYOUTS}
    g, c = deepcopy(h), deepcopy(h)
    for i, parent in enumerate(parents):
        g["std"][parent] = str(1 - Fraction((1, 0, -1)[i % 3], 7))
        c["std"][parent] = "2/3"
        g["reord"][parent] = "0" if i == 0 else str(Fraction(22, 23))
        c["reord"][parent] = "0" if i == 0 else "1"
    tables = protocol.compute_dev_sensitivity_tables(h, g, c, meta)
    assert tables == protocol.compute_dev_sensitivity_tables(h, g, c, dict(reversed(list(meta.items()))))
    for layout in LAYOUTS:
        for label, comparator in (("H-G", g), ("H-C", c)):
            row = tables[layout][label]
            deltas = {p: Fraction(h[layout][p]) - Fraction(comparator[layout][p]) for p in parents}
            assert Fraction(row["mean_exact"]) == sum(deltas.values()) / 24
            assert (row["wins"], row["ties"], row["losses"]) == (
                sum(d > 0 for d in deltas.values()), sum(d == 0 for d in deltas.values()),
                sum(d < 0 for d in deltas.values()))
            for key, groups in (("parent", {p: p for p in parents}),
                                ("domain", {p: m["domain"] for p, m in meta.items()}),
                                ("layout", {p: f"{m['domain']}-{m['b']}" for p, m in meta.items()})):
                estimates = {}
                for omit in set(groups.values()):
                    keep = [deltas[p] for p in parents if groups[p] != omit]
                    estimates[omit] = sum(keep) / len(keep)
                summary = row[f"leave_one_{key}_out"]
                assert summary["estimates"] == {k: str(v) for k, v in estimates.items()}
                assert Fraction(summary["min"]) == min(estimates.values())
                assert Fraction(summary["max"]) == max(estimates.values())
                assert summary["all_positive"] is (min(estimates.values()) > 0)
    mixed = tables["std"]["H-G"]["leave_one_parent_out"]
    assert mixed["max_single_parent_share_exact"] == "1/16" and not mixed["single_parent_dominance_flag"]
    assert mixed["net_share_denominator_exact"] is None
    assert mixed["max_single_parent_net_share"] is mixed["max_single_parent_net_share_exact"] is None
    half = tables["reord"]["H-G"]["leave_one_parent_out"]
    assert half["max_single_parent_share"] == 0.5 and half["single_parent_dominance_flag"]
    reverse = protocol.compute_dev_sensitivity_tables(g, h, c, meta)["reord"]["H-G"]["leave_one_parent_out"]
    assert reverse["max_single_parent_share_exact"] == "1/2" and reverse["single_parent_dominance_flag"]
    assert reverse["net_share_denominator_exact"] is reverse["max_single_parent_net_share_exact"] is None
    single = tables["reord"]["H-C"]["leave_one_parent_out"]
    assert single["single_parent_dominance_flag"] and single["max_single_parent_share"] == 1
    equal = tables["std"]["H-C"]["leave_one_parent_out"]
    assert not equal["single_parent_dominance_flag"] and equal["max_single_parent_share_exact"] == "1/24"
    del g["std"][parents[0]]
    with pytest.raises(ValueError):
        protocol.compute_dev_sensitivity_tables(h, g, c, meta)


@pytest.mark.parametrize("loss,net,share", [(1, "6", "1/2"), (2, "5", "3/5")])
def test_opposing_deltas_trigger_net_parent_dominance(loss, net, share):
    deltas = dict(zip("abcd", map(Fraction, (3, 2, 2, -loss)), strict=True))
    domains = dict(a="x", b="x", c="y", d="y")
    layouts = dict(a=0, b=1, c=0, d=1)
    parent = protocol._sensitivity(deltas, domains, layouts)["leave_one_parent_out"]
    assert parent["share_denominator"] == "sum_absolute_parent_deltas"
    assert parent["share_denominator_exact"] == str(7 + loss)
    assert parent["max_single_parent_share_exact"] == str(Fraction(3, 7 + loss))
    assert parent["max_single_parent_share"] < 0.5
    assert parent["net_share_denominator"] == "net_total_parent_delta"
    assert parent["net_share_denominator_exact"] == net
    assert parent["max_single_parent_net_share_exact"] == share
    assert parent["max_single_parent_net_share"] == float(Fraction(share))
    assert parent["single_parent_dominance_flag"] is True


@pytest.mark.parametrize("split", ["xpsr_confirm", "DEV-128", "dev_128", "SEALED_CONFIRM", "LOCKED_PILOT"])
def test_reject_foreign_split_labels(split):
    metadata = SimpleNamespace(split=split, development_only=True, domain="D1", spec=SimpleNamespace(domain="D1"))
    with pytest.raises(ValueError):
        protocol.assert_k352_world_custody(metadata)


def test_reject_foreign_domain_nondev_or_mixed_banks(tokenizer):
    world = families.generate_xpsr96_worlds()[0]
    protocol.assert_k352_world_custody(world)
    with pytest.raises(ValueError):
        protocol.assert_k352_world_custody(world, allow_dev=False)
    for name, development in (("D1", False), ("D4", True), ("d4", True)):
        metadata = SimpleNamespace(split="xpsr96_dev", development_only=development,
                                   domain=name, spec=SimpleNamespace(domain=name))
        with pytest.raises(ValueError):
            protocol.assert_k352_world_custody(metadata)
    with pytest.raises(ValueError):
        data.build_paired_width_intervention_banks(tokenizer, [world])
    with pytest.raises(ValueError):
        data.build_k352_dev_banks(tokenizer, val.generate_c3p1_val_worlds()[:1])


def test_no_grant_from_unpinned_or_explicitly_held_manifest(tmp_path, monkeypatch):
    manifest, pin = tmp_path / "launch.json", tmp_path / "launch.sha256"
    monkeypatch.setattr(runner, "_LAUNCH_PIN", pin)
    common = dict(out_dir=tmp_path / "eval", datasets_dir=tmp_path / "banks", launch_manifest=manifest)
    manifest.write_text(json.dumps(dict(protocol=protocol.K352_EVAL_PROTOCOL, world_size=2,
                                        gpu_execution_authorized=False)), encoding="utf-8")
    pin.write_text(_sha(manifest), encoding="ascii")
    for call, extras in ((runner.run_width_surrogate_eval, dict(cell="H")),
                         (runner.run_dev_ordinary_eval, dict(cell="G", layout="reord")),
                         (runner.run_dev_clean_prefix_eval, dict(cell="C", layout="std")),
                         (runner.seal_k352_outer_log, {}),
                         (runner.evaluate_saved_dev_gates, {})):
        with pytest.raises(ValueError, match="authorized"):
            call(**common, **extras)
    manifest.write_text(json.dumps(dict(_read(manifest), gpu_execution_authorized=True)), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        runner.run_width_surrogate_eval(cell="G", **common)
    assert not common["out_dir"].exists()


def test_frozen_adapter_and_checkpoint_digests():
    for cell in CELLS:
        frozen = protocol.K352_FROZEN_ADAPTERS[cell]
        stamp = dict(arm=frozen["arm"], cell=cell, protocol=frozen["source_protocol"], synthetic=False,
                     adapter_sha256=frozen["adapter_sha256"], digests=runner.LOCKED_G0_DIGESTS,
                     cpu_certificate_sha256=(protocol.FROZEN_C2_CERTIFICATE_SHA256 if cell == "C" else
                                             protocol.FROZEN_C2B_CERTIFICATE_SHA256))
        checkpoint = frozen.get("checkpoint_file_sha256", "c" * 64)
        with pytest.raises(ValueError, match="adapter"):
            runner.verify_frozen_adapter(cell, dict(stamp, adapter_sha256="0" * 64), checkpoint)
        if cell == "C":
            assert runner.verify_frozen_adapter(cell, stamp, checkpoint)["adapter_sha256"] == stamp["adapter_sha256"]
        else:
            for digest in (checkpoint, "d" * 64):
                with pytest.raises(ValueError, match="stamp"):
                    runner.verify_frozen_adapter(cell, stamp, digest)


def test_changed_bank_and_implementation_fail_closed(certified, tmp_path):
    directory = copytree(certified.directory, tmp_path / "banks")
    changed = deepcopy(certified.certificate)
    changed["implementation_files_sha256"]["k352_eval_data.py"] = "b" * 64
    with pytest.raises(ValueError):
        data.load_k352_eval_banks(directory, changed)
    bank = data.k352_dataset_path(directory, "H", "dev_reord_clean_prefix")
    bank.write_bytes(bank.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        data.load_k352_eval_banks(directory, certified.certificate)


def test_closed_loop_preserves_wrong_operands_and_rejects_forged_replay(certified, tokenizer):
    row = certified.banks["H"]["dev_reord_clean_prefix"][0]
    worlds = {w.world_id: w for w in families.generate_xpsr96_worlds()}
    trajectory = runner._Trajectory(worlds[row["world_id"]], row, "hegel")
    prompt = trajectory.prompt()
    fields = list(grammar.extract_check_v2_operands(prompt, "hegel"))
    fields[3] = fields[6]
    raw = f"CHECK T{fields[0]}Q{fields[1]} " + " ".join(fields[2:]) + '\n["A"]'
    trajectory.step(prompt, dict(raw_text=raw, stop_reason="eos", actor_tokens=len(tokenizer.encode(raw)) + 1))
    turn, = trajectory.turns
    assert turn["wire"] == ["A"] and turn["raw_text"] == raw
    assert turn["check_syntax_valid"] and not turn["exact_full_tuple"]
    assert trajectory.env.t == 6 and trajectory.episodes[0]["delivery"] == 0

    actor = runner._RehearsalActor(tokenizer, "hegel")
    records = runner._dev_batch(actor, [row], worlds, "hegel")
    assert runner._dev_summary([row], records, worlds, "hegel", tokenizer)["deliveries"] == 3
    records[0]["episodes"][0]["reward_exact"] = "100"
    with pytest.raises(ValueError):
        runner._dev_summary([row], records, worlds, "hegel", tokenizer)
    with pytest.raises(ValueError):
        runner._generate_batch(actor, [prompt], max_new_tokens=128, do_sample=True)


def test_generated_ids_preserve_decoder_stop_and_empty_constrained_actions(tokenizer, monkeypatch):
    prompt = common_prefix(families.generate_xpsr96_worlds()[0], 5).prompt("hegel")
    actor = SimpleNamespace(tokenizer=tokenizer)
    raw = '["A"]'
    ids = (*tokenizer.encode(raw), tokenizer.eos_token_id)
    turn = SimpleNamespace(text=raw, stop_reason="eos", actor_ids=ids)
    monkeypatch.setattr(runner.inference, "xpsr_generate_batch", lambda *a, **kw: [turn])
    monkeypatch.setattr(runner.inference, "xpsr_choose_terminal_sa_batch", lambda *a: [["A"]])
    emission, = runner._generate_batch(actor, [prompt], max_new_tokens=128)
    assert emission["actor_ids"] == list(ids) and emission["actor_tokens"] == len(ids)
    for policy in (actor, runner._RehearsalActor(tokenizer, "hegel")):
        terminal, = runner._generate_batch(policy, [prompt], max_new_tokens=128, constrained=True)
        assert terminal["actor_ids"] == [] and terminal["actor_tokens"] == 0


def test_full_command_truncation_counts_as_integrity_error(tokenizer):
    world = families.generate_xpsr96_worlds()[0]
    row, = data.build_k352_dev_banks(tokenizer, [world])["H"]["dev_std_clean_prefix"]
    trajectory = runner._Trajectory(world, row, "hegel")
    raw = "?" * 256
    ids = tokenizer.encode(raw)
    assert len(ids) == 128
    trajectory.step(trajectory.prompt(), dict(raw_text=raw, actor_ids=ids, actor_tokens=128,
                                              stop_reason="max_new_tokens"))
    actor = runner._RehearsalActor(tokenizer, "hegel")
    while trajectory.env.t < runner.H:
        prompt = trajectory.prompt()
        emission, = actor.generate([prompt], 128, trajectory.session.needs_terminal_constraint())
        trajectory.step(prompt, emission)
    trace = trajectory.record()
    assert all(turn["actor_ids"] == tokenizer.encode(turn["raw_text"]) for turn in trace["turns"])
    summary = runner._dev_summary([row], [trace], {world.world_id: world}, "hegel", tokenizer)
    assert summary["generation_truncations"] == summary["integrity_errors"] == 1
    reports = _reports()
    for field in ("generation_truncations", "integrity_errors"):
        reports[0]["std_clean_prefix"][field] = summary[field]
    result = protocol.evaluate_k352_dev_gates(*reports, budget=_budget())
    assert not result["passed"] and not result["checks"]["comparator_completion_and_zero_errors"]


@pytest.mark.parametrize("cell,key", tuple(product(CELLS, BATTERIES)))
def test_dev_completion_requires_explicit_zero_truncations(cell, key):
    reports = _reports()
    row = reports[CELLS.index(cell)][key]
    assert row["integrity_errors"] == 0
    row["generation_truncations"] = 1
    for missing in (False, True):
        if missing:
            del row["generation_truncations"]
        result = protocol.evaluate_k352_dev_gates(*reports, budget=_budget())
        assert not result["passed"] and not result["checks"]["comparator_completion_and_zero_errors"]


def _registry_kwargs(root, size=2):
    return dict(datasets_dir=root / "datasets", out_dir=root / "eval", world_size=size,
                certificate_sha256="a" * 64, manifest_sha256="b" * 64)


def test_production_registry_is_anchored(tmp_path):
    kwargs = _registry_kwargs(tmp_path)
    registry = protocol.K352EvalRegistry(**kwargs)
    assert registry.path.parent == kwargs["datasets_dir"] / ".k352_eval_registry"
    with pytest.raises(ValueError, match="registry"):
        protocol.K352EvalRegistry(**kwargs, registry_dir=tmp_path / "other")


def _outer_log(root, stages, *, size=2, step=12):
    path = root / "outer_allocation_log.jsonl"
    rows = [dict(cell=cell, bank=bank, exit_code=exit_code, world_size=size, outer_wall_seconds=step,
                 continuous_wall_since_launch_seconds=(i + 1) * step)
            for i, (cell, bank, exit_code) in enumerate(stages)]
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture
def production_allocation(tmp_path):
    """Use the production registry and all fifteen slots with inert shards and a dummy certificate."""
    kwargs = _registry_kwargs(tmp_path)
    kwargs["datasets_dir"].mkdir()
    cert = kwargs["datasets_dir"] / CERTIFICATE
    cert.write_bytes(b"{}")
    kwargs["certificate_sha256"] = _sha(cert)
    ledger = protocol.K352EvalLedger(protocol.K352EvalRegistry(**kwargs))
    attempts = []
    for cell, bank in product(CELLS, (WIDTH, *("dev_" + key for key in BATTERIES))):
        with ledger.stage(cell, bank) as ticket:
            path = ledger.shard_path(cell, bank)
            path.write_bytes(b"{}")
            ticket["shard_sha256"] = _sha(path)
        attempts.append((cell, bank, 0))
        if len(attempts) == 1:
            partial = _outer_log(tmp_path, attempts)
            with pytest.raises(ValueError, match="Incomplete"):
                ledger.budget(partial, _sha(partial))
    with ledger.stage("C", "dev_reord_clean_prefix", pre_reservation_validation_seconds=1) as ticket:
        assert ticket["resumed"]
    attempts.append(("C", "dev_reord_clean_prefix", 0))
    events = ledger.read()["events"]
    assert [e["status"] for e in events] == ["completed"] * 15 + ["resumed"]
    assert events[-1]["settled_ns"] > events[-2]["settled_ns"]
    assert events[-1]["shard_sha256"] == events[-2]["shard_sha256"]
    return ledger, _outer_log(kwargs["out_dir"], attempts)


def test_production_accounting_requires_all_slots_and_an_external_log_digest(production_allocation):
    ledger, log = production_allocation
    with pytest.raises(ValueError, match="outer_allocation_log"):
        ledger.budget()
    with pytest.raises(ValueError, match="SHA-256"):
        ledger.budget(log)
    with pytest.raises(ValueError, match="digest"):
        ledger.budget(log, "f" * 64)
    budget = ledger.budget(log, _sha(log), seal=True)
    assert Decimal(budget["total_dev_gpu_h"]) == Decimal(16 * 12) / 1800
    assert ledger.budget(log) == budget
    with pytest.raises(ValueError, match="offline replay"):
        with ledger.stage("H", WIDTH):
            pytest.fail("Production stage resumed after settlement")


def test_production_replay_requires_explicit_seal(production_allocation, monkeypatch, tokenizer, capsys):
    ledger, log = production_allocation
    reports = _reports()
    parents = {w.parent_id for w in families.generate_xpsr96_worlds()}

    def campaign(**kwargs):
        assert kwargs["replay"] and not kwargs["synthetic"]
        return SimpleNamespace(ledger=ledger)

    def summarize(campaign, cell, stage, codec):
        assert codec is tokenizer and campaign.ledger.verify_shard(cell, stage) == {}
        if stage == WIDTH:
            return reports[3]
        row = reports[CELLS.index(cell)][stage.removeprefix("dev_")]
        return dict(row, parent_utilities=dict.fromkeys(parents, row["mean_utility_exact"]))

    monkeypatch.setattr(runner, "_campaign", campaign)
    monkeypatch.setattr(runner, "_summarize", summarize)
    monkeypatch.setattr(runner, "load_xpsr_tokenizer", lambda path: tokenizer)
    common = dict(datasets_dir=ledger.registry.certificate_path.parent, out_dir=log.parent)
    digest = _sha(log)
    receipt = ledger.registry.path.parent / "receipt_outer.json"
    before = ledger.path.read_bytes()
    assert ledger.budget(log, digest)["sealed"] is False
    for options in ({}, dict(require_sealed=False)):
        with pytest.raises(ValueError, match="sealed"):
            runner.evaluate_saved_dev_gates(**common, model=log.parent, outer_log_sha256=digest, **options)
    assert ledger.path.read_bytes() == before and not receipt.exists()
    budget = runner.seal_k352_outer_log(**common, outer_log_sha256=digest)
    assert budget["sealed"] is True and _read(receipt)["digest"] == ledger.read()["outer_log_sha256"] == digest
    before = ledger.path.read_bytes(), receipt.read_bytes()
    assert runner.main(["seal-outer-log", "--datasets-dir", str(common["datasets_dir"]),
                        "--out-dir", str(log.parent), "--outer-allocation-log", str(log),
                        "--outer-log-sha256", digest]) == 0
    assert json.loads(capsys.readouterr().out) == budget
    result = runner.evaluate_saved_dev_gates(**common, model=log.parent)
    assert result["passed"] and result["production_authorized"] and result["budget"] == budget
    with pytest.raises(ValueError, match="digest"):
        runner.evaluate_saved_dev_gates(**common, model=log.parent, outer_log_sha256="f" * 64)
    with pytest.raises(ValueError, match="offline replay"):
        with ledger.stage("H", WIDTH):
            pytest.fail("Sealed production campaign accepted another stage")
    assert (ledger.path.read_bytes(), receipt.read_bytes()) == before


@pytest.mark.parametrize("size", [2, 4])
def test_persistent_reservation_resumption_and_exact_outer_charge(tmp_path, size):
    kwargs = _registry_kwargs(tmp_path, size)
    registry = protocol.K352EvalRegistry(**kwargs, synthetic=True)
    ledger = protocol.K352EvalLedger(registry)
    stage = ("H", WIDTH)
    path = ledger.shard_path(*stage)
    with ledger.stage(*stage, pre_reservation_validation_seconds=Decimal("0.125")) as ticket:
        assert not ticket["resumed"]
        reserved, = ledger.read()["events"]
        assert reserved["status"] == "reserved"
        assert Decimal(reserved["pre_reservation_validation_seconds"]) == Decimal("0.125")
        path.write_text('{"summary": "ok"}', encoding="utf-8")
        ticket["shard_sha256"] = _sha(path)
    event, = ledger.read()["events"]
    assert event["status"] == "completed"
    assert Decimal(event["gpu_hours"]) == Decimal(event["wall_seconds"]) / (3600 // size)
    resumed = protocol.K352EvalLedger(protocol.K352EvalRegistry(**kwargs, synthetic=True))
    with resumed.stage(*stage, pre_reservation_validation_seconds="0.1") as ticket:
        assert ticket["resumed"] and ticket["deadline"] is None
        assert ticket["shard"] == resumed.verify_shard(*stage) == {"summary": "ok"}
        assert resumed.read()["events"][-1]["status"] == "reserved"
    original, replay = resumed.read()["events"]
    assert original == event and replay["status"] == ticket["status"] == "resumed"
    assert replay["pre_reservation_validation_seconds"] == "0.1"
    assert replay["world_size"] == size and replay["adapter_sha256"] == event["adapter_sha256"]
    assert replay["shard_sha256"] == event["shard_sha256"] == _sha(path)
    assert replay["settled_ns"] >= replay["reserved_ns"] >= event["settled_ns"]
    assert Decimal(replay["gpu_hours"]) == Decimal(replay["wall_seconds"]) / (3600 // size)
    assert resumed.verify_shard(*stage) == {"summary": "ok"}
    changed = dict(kwargs, out_dir=tmp_path / "another")
    with pytest.raises(ValueError):
        protocol.K352EvalRegistry(**changed, synthetic=True).read()
    attempts = [(*stage, 0), (*stage, 0)]
    short_log = _outer_log(tmp_path, attempts, size=size, step=1e-12)
    with pytest.raises(ValueError):
        ledger.budget(outer_allocation_log=short_log, outer_log_sha256=_sha(short_log))
    log = _outer_log(tmp_path, attempts, size=size, step=45)
    with pytest.raises(ValueError):
        ledger.budget(outer_allocation_log=log, outer_log_sha256="c" * 64)
    budget = ledger.budget(outer_allocation_log=log, outer_log_sha256=_sha(log), seal=True)
    assert budget["outer_log_sha256"] == _sha(log)
    assert Decimal(budget["allocation_seconds"]) == 90
    assert Decimal(budget["total_dev_gpu_h"]) == Decimal(90 * size) / 3600
    assert Decimal(budget["pre_reservation_validation_seconds"]) == Decimal("0.225")
    assert budget["stage_gpu_h"]["surrogate_qual"] == event["gpu_hours"]
    log.write_bytes(log.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        ledger.budget(outer_allocation_log=log, outer_log_sha256=_sha(log))
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        resumed.verify_shard(*stage)


def test_resume_charges_shared_overhead_and_enforces_caps(tmp_path, monkeypatch):
    now = 100 * 10**9
    monkeypatch.setattr(protocol, "time", SimpleNamespace(time_ns=lambda: now, perf_counter_ns=lambda: now))
    registry = protocol.K352EvalRegistry(**_registry_kwargs(tmp_path), synthetic=True)
    ledger = protocol.K352EvalLedger(registry)
    stage = ("H", WIDTH)
    with ledger.stage(*stage, pre_reservation_validation_seconds=1) as ticket:
        path = ledger.shard_path(*stage)
        path.write_bytes(b"{}")
        ticket["shard_sha256"] = _sha(path)
        now += 2 * 10**9
    now += 4 * 10**9
    with ledger.stage(*stage, pre_reservation_validation_seconds=3) as ticket:
        assert ticket["resumed"] and Decimal(ticket["wall_allowance_seconds"]) == 355
        now += 2 * 10**9
    state = ledger.read()
    assert state["events"][-1]["settled_ns"] == now
    assert state["events"][-1]["status"] == "resumed"
    attempts = [(*stage, 0), (*stage, 0)]
    with pytest.raises(ValueError, match="Incomplete"):
        ledger.budget(_outer_log(tmp_path, attempts[:1]))
    with pytest.raises(ValueError, match="stage mismatch"):
        ledger.budget(_outer_log(tmp_path, [(*stage, 0), (*stage, 1)]))
    with pytest.raises(ValueError, match="allocation cap"):
        ledger.budget(_outer_log(tmp_path, attempts, step=182), seal=True)
    log = _outer_log(tmp_path, attempts, step=5)
    budget = ledger.budget(log, _sha(log))
    assert Decimal(budget["registry_continuous_seconds"]) == 9
    assert Decimal(budget["allocation_seconds"]) == 10
    assert Decimal(budget["pre_reservation_validation_seconds"]) == 4
    assert Decimal(budget["stage_gpu_h"]["surrogate_qual"]) == Decimal(2) / registry.spgh
    assert Decimal(budget["stage_gpu_h"]["shared_overhead"]) == Decimal(8) / registry.spgh
    assert Decimal(budget["total_dev_gpu_h"]) == Decimal(10) / registry.spgh

    now -= 1
    with pytest.raises(ValueError, match="clock moved backwards"):
        with ledger.stage(*stage):
            pytest.fail("Accepted a resume before the last settlement")
    now += 1
    with pytest.raises(ValueError, match="allocation cap"):
        with ledger.stage(*stage, pre_reservation_validation_seconds=355):
            pytest.fail("Accepted excess cumulative validation")
    assert ledger.read() == state
    with pytest.raises(TimeoutError, match="allowance exhausted"):
        with ledger.stage(*stage, pre_reservation_validation_seconds=353) as ticket:
            assert Decimal(ticket["wall_allowance_seconds"]) == 1
            now += 2 * 10**9
    assert ledger.read()["events"][-1]["status"] == "over_budget"
    with pytest.raises(ValueError, match="unsettled"):
        ledger.budget()


@pytest.mark.parametrize("failed_resume", [False, True])
@pytest.mark.parametrize("overhead", [360, 361])
def test_resume_account_is_fixed_at_reservation(tmp_path, monkeypatch, failed_resume, overhead):
    """Use the production accounting path, an inert certificate and fifteen inert shards."""
    now = 0
    monkeypatch.setattr(protocol, "time", SimpleNamespace(
        time_ns=lambda: now * 10**9, perf_counter_ns=lambda: now * 10**9))
    kwargs = _registry_kwargs(tmp_path)
    kwargs["datasets_dir"].mkdir()
    certificate = kwargs["datasets_dir"] / CERTIFICATE
    certificate.write_bytes(b"{}")
    kwargs["certificate_sha256"] = _sha(certificate)
    ledger = protocol.K352EvalLedger(protocol.K352EvalRegistry(**kwargs))
    attempts = []

    def record(cell, bank, exit_code):
        start = attempts[-1]["continuous_wall_since_launch_seconds"] if attempts else 0
        attempts.append(dict(cell=cell, bank=bank, world_size=2, exit_code=exit_code,
                             outer_wall_seconds=now - start, continuous_wall_since_launch_seconds=now))

    # A failure before the first completion consumes the original stage budget.
    with pytest.raises(RuntimeError, match="first attempt"):
        with ledger.stage("H", WIDTH) as ticket:
            assert not ticket["resumed"]
            now += 2
            raise RuntimeError("first attempt")
    record("H", WIDTH, 1)
    for cell, bank in product(CELLS, (WIDTH, *("dev_" + key for key in BATTERIES))):
        now += 20
        with ledger.stage(cell, bank, pre_reservation_validation_seconds=20) as ticket:
            assert not ticket["resumed"]
            path = ledger.shard_path(cell, bank)
            path.write_bytes(b"{}")
            ticket["shard_sha256"] = _sha(path)
            now += 1
        record(cell, bank, 0)

    # Both outcomes of a 20-second repeat must charge shared overhead.
    def repeat():
        nonlocal now
        with ledger.stage("H", WIDTH) as ticket:
            assert ticket["resumed"] and Decimal(ticket["wall_allowance_seconds"]) == 60
            now += 20
            if failed_resume:
                raise RuntimeError("interrupted resume")

    if failed_resume:
        with pytest.raises(RuntimeError, match="interrupted resume"):
            repeat()
    else:
        repeat()
    assert ledger.read()["events"][-1]["status"] == ("failed" if failed_resume else "resumed")
    now += overhead - 300 - 20  # Final teardown outside the last reservation.
    record("H", WIDTH, int(failed_resume))
    log = kwargs["out_dir"] / "outer_allocation_log.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in attempts), encoding="utf-8")
    if overhead > 360:
        with pytest.raises(ValueError, match="allocation cap"):
            ledger.budget(log, _sha(log), seal=True)
        assert ledger.read()["outer_log_sha256"] is None
        return
    result = ledger.budget(log, _sha(log), seal=True)
    assert result["sealed"] and result == ledger.budget(log)
    assert Decimal(result["allocation_seconds"]) == 17 + overhead
    assert Decimal(result["stage_gpu_h"]["surrogate_qual"]) == Decimal(5) / 1800
    assert Decimal(result["stage_gpu_h"]["shared_overhead"]) == Decimal(overhead) / 1800
    assert protocol._within_budget(result, _sha(log), True)


def test_cli_dispatch_stays_on_cpu(certified, tmp_path, tokenizer, monkeypatch, capsys):
    def load(path):
        assert path == tmp_path
        return tokenizer

    def certify(codec, *, out_dir, g_reord_preds_path, g_reord_bank_path):
        assert codec is tokenizer and out_dir == certified.directory
        assert g_reord_preds_path is g_reord_bank_path is None
        return certified.certificate

    monkeypatch.setattr(runner, "load_xpsr_tokenizer", load)
    monkeypatch.setattr(data, "certify_k352_eval_cpu", certify)
    assert runner.main(["certify-k352-cpu", "--tokenizer-dir", str(tmp_path),
                        "--out-dir", str(certified.directory)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["cpu_certificate_sha256"] == _sha(certified.directory / CERTIFICATE)
    assert not report["gpu_execution_authorized"]
    for name in ("eval-width-surrogate", "eval-dev-ordinary", "eval-dev-clean-prefix",
                 "seal-outer-log", "evaluate-dev-gates"):
        argv = [name, "--datasets-dir", str(certified.directory), "--out-dir", str(tmp_path)]
        if name not in ("seal-outer-log", "evaluate-dev-gates"):
            argv.extend(("--cell", "H"))
            if name != "eval-width-surrogate":
                argv.extend(("--layout", "std"))
        with pytest.raises(ValueError, match="held"):
            runner.main(argv)


def _gloo_worker(rank, root, directory):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2", GLOO_SOCKET_IFNAME="lo",
                      CUDA_VISIBLE_DEVICES="")
    rendezvous = (root / "rendezvous").as_uri().replace("%20", " ")
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(minutes=5))
    try:
        assert dist.get_backend() == "gloo" and dist.get_world_size() == 2
        out = root / "eval"
        common = dict(datasets_dir=directory, out_dir=out, synthetic=True, registry_dir=root / "registry")

        def interrupt(*args, **kwargs):
            raise RuntimeError("synthetic interruption")

        errors = StringIO()
        with pytest.MonkeyPatch.context() as patch, redirect_stderr(errors):
            patch.setattr(runner, "_generate_batch", interrupt)
            with pytest.raises((RuntimeError, ValueError), match="synthetic interruption"):
                runner.run_width_surrogate_eval(cell="H", **common)
        prefix = "[k352 telemetry] "
        failure, = [json.loads(line[len(prefix):]) for line in errors.getvalue().splitlines()
                    if line.startswith(prefix)]
        assert failure["rank"] == rank and failure["succeeded"] is False
        assert failure["simulated"] and failure["nvml_peak_bytes"] == 0
        dist.barrier()
        assert not (out / "H_width_surrogate_eval.json").exists()
        dist.barrier()

        stages = [("H", WIDTH, 1)]
        for cell in CELLS:
            width = runner.run_width_surrogate_eval(cell=cell, **common)
            assert width["completed"] and not width["resumed"] and not width["gpu_execution_authorized"]
            for name in ("two_digit", "three_digit"):
                assert width[name]["exact_check_rate"] == width[name]["verb_accuracy"] == 1
            stages.append((cell, WIDTH, 0))
        resumed = runner.run_width_surrogate_eval(cell="H", **common)
        assert resumed["resumed"] and resumed["completed"]
        stages.append(("H", WIDTH, 0))
        for mode, stage in (("ordinary", runner.run_dev_ordinary_eval),
                            ("clean_prefix", runner.run_dev_clean_prefix_eval)):
            for cell, layout in product(CELLS, LAYOUTS):
                report = stage(cell=cell, layout=layout, **common)
                count = 24 * (8 if mode == "ordinary" else 3)
                assert report["episodes"] == report["deliveries"] == count
                assert report["mean_utility_exact"] == (STATELESS if cell == "C" else STEADY_HISTORICAL)[mode]
                assert report["nvml_peak_bytes"] == report["integrity_errors"] == report["generation_truncations"] == 0
                assert report["check_full_exact"] == report["check_required_turns"] > 0
                stages.append((cell, f"dev_{layout}_{mode}", 0))
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(runner, "_generate_batch", interrupt)
            assert runner.run_dev_clean_prefix_eval(cell="C", layout="reord", **common)["resumed"]
        stages.append(("C", "dev_reord_clean_prefix", 0))
        dist.barrier()
        if rank == 0:
            log = _outer_log(out, stages)
            ledger_path = out / "k352_eval_ledger.json"
            receipt = root / "registry" / "receipt_outer.json"
            before = ledger_path.read_bytes()
            with pytest.raises(ValueError, match="sealed"):
                runner.evaluate_saved_dev_gates(**common, require_sealed=True, outer_log_sha256=_sha(log))
            assert ledger_path.read_bytes() == before and not receipt.exists()
            budget = runner.seal_k352_outer_log(**common, outer_allocation_log=log, outer_log_sha256=_sha(log))
            assert budget["sealed"] and _read(receipt)["digest"] == _sha(log)
            before = ledger_path.read_bytes(), receipt.read_bytes()
            result = runner.evaluate_saved_dev_gates(**common, require_sealed=True, outer_allocation_log=log,
                                                     outer_log_sha256=_sha(log))
            assert (ledger_path.read_bytes(), receipt.read_bytes()) == before
            assert result["budget"] == budget
            assert result["outer_log_sha256"] == _sha(log)
            assert result["budget"]["world_size"] == 2
            assert result["budget"]["outer_log_sha256"] == _sha(log)
            assert Decimal(result["budget"]["allocation_seconds"]) == max(
                Decimal(result["budget"][k]) for k in ("registry_continuous_seconds", "outer_log_continuous_seconds"))
            assert result["confirm_worlds_generated"] == 0 and result["gpu_execution_authorized"] is False
            assert set(result["reports"]) == set(result["width_reports"]) == set(CELLS)
            assert all(result["reports"][c]["completed"] for c in CELLS)
            # Public H and G tie. A partial population also cannot clear full DEV gates.
            assert not result["passed"] and not result["checks"]["h_minus_g_ordinary_utility_positive_std"]
            for layout in LAYOUTS:
                table = result["sensitivity"][layout]
                assert table["H-G"]["ties"] == table["H-C"]["wins"] == 24
                for key, n in (("parent", 24), ("domain", 3), ("layout", 6)):
                    assert len(table["H-C"][f"leave_one_{key}_out"]["estimates"]) == n
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_interrupted_resume_and_offline_authenticated_replay(certified, tmp_path, tokenizer):
    torch.multiprocessing.spawn(_gloo_worker, args=(tmp_path, certified.directory), nprocs=2, join=True)
    out = tmp_path / "eval"
    events = _read(out / "k352_eval_ledger.json")["events"]
    assert [event["status"] for event in events] == (
        ["failed"] + ["completed"] * 3 + ["resumed"] + ["completed"] * 12 + ["resumed"])
    assert [(e["cell"], e["bank"]) for e in events if e["status"] == "resumed"] == [
        ("H", WIDTH), ("C", "dev_reord_clean_prefix")]
    assert events[-1]["settled_ns"] > events[-2]["settled_ns"]
    for event in events:
        assert Decimal(event["pre_reservation_validation_seconds"]) > 0
        if event["status"] == "failed":
            continue
        suffix = "" if event["bank"] == WIDTH else "_shard"
        path = out / f"{event['cell']}_{event['bank']}{suffix}.json"
        assert event["shard_sha256"] == _sha(path)
        shard = _read(path)
        assert shard["max_new_tokens"] == (26 if event["bank"] == WIDTH else 128)
        assert shard["do_sample"] is False and shard["synthetic"] is True
        assert [item["rank"] for item in shard["telemetry"]] == [0, 1]
        assert all(item["succeeded"] and item["simulated"] for item in shard["telemetry"])
    # A byte-only change is enough to invalidate a shard even when the JSON value is unchanged.
    path = out / "H_width_surrogate_eval.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest"):
        runner.evaluate_saved_dev_gates(datasets_dir=certified.directory, out_dir=out, synthetic=True,
                                        tokenizer=tokenizer, registry_dir=tmp_path / "registry")
