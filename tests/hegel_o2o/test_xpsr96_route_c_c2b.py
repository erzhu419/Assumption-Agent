"""CPU-only contract checks and two/four-rank Gloo rehearsals for the matched C2b harness."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch

from hegel_o2o import _g1_training as training
from hegel_o2o.cross_domain_revision import (
    check_grammar_v2 as grammar, memory, neural_data, neural_protocol, neural_train,
    route_b_data as b1b, route_c_c2_data as c2, route_c_c2_protocol as frozen,
    route_c_c2b_data as data, route_c_c2b_protocol as protocol, route_c_c2b_runner as runner,
    route_c_data as p1, route_c_p2_data as p2, route_c_p2d_data as p2d,
)
from hegel_o2o.cross_domain_revision.neutral_env import common_prefix, run_episode
from hegel_o2o.cross_domain_revision.types import ARMS, DOMAINS, MAX_MEMORY_TOKENS

# Reuse the frozen CPU model, TRAIN population guard, source and rendezvous fixtures.
from test_xpsr96_route_c_c2 import _bundle, _gloo_group, _guard_population, _source


CELLS = ("H", "G")
BITS = (0, 1)
BLOCKS = tuple(f"train_block{i}" for i in range(3))
STAGES = ("canary", "train", "diag_eval", "exec_eval")
PAID = ("paid_recall_w", "paid_discovery_l")
MASKS = tuple(product(BITS, repeat=2))
PATTERNS = ("TTQQ", "TQTQ", "TQQT", "QTTQ", "QTQT", "QQTT")
FILENAME = protocol.ROUTE_C_C2B_CPU_CERTIFICATE_NAME
HARDWARE = dict(nvml_peak_bytes=7_000_000_000, nvml_peak_gb=7.0)
BINDING = dict(source_adapter_sha256="a" * 64, source_parent_ledger_sha256="b" * 64,
               cpu_certificate_sha256="c" * 64, world_size=2)


@pytest.fixture(scope="module", autouse=True)
def train_only():
    with pytest.MonkeyPatch.context() as patch:
        _guard_population(patch)
        yield


@pytest.fixture(scope="module")
def tokenizer():
    model = Path(os.getenv("XPSR96_TOKENIZER_DIR") or Path.home() / ".cache" / "xpsr96_pinned_qwen_tok")
    return neural_protocol.load_xpsr_tokenizer(model)


@pytest.fixture(scope="module")
def certified(tmp_path_factory, tokenizer, train_only):
    # A fresh remote certification can be shared with the suite, read-only.
    supplied = os.getenv("XPSR96_C2B_DATASETS_DIR")
    directory = Path(supplied) if supplied else tmp_path_factory.mktemp("c2b")
    if not supplied:
        out = directory / "independent.json"
        data.certify_route_c_c2b_cpu(tokenizer, datasets_dir=directory, out_path=out)
        assert out.read_bytes() == (directory / FILENAME).read_bytes()
    cert = json.loads((directory / FILENAME).read_bytes())
    banks = {c: data.load_c2b_cell_datasets(directory, c, cert, verify_semantics=True) for c in CELLS}
    return SimpleNamespace(directory=directory, report=cert, banks=banks,
                           rows={c: {k: v["rows"] for k, v in banks[c].items()} for c in CELLS},
                           train={w.world_id: w for w in p2.generate_c3p2_train_worlds()},
                           val={w.world_id: w for w in p1.generate_c3p1_val_worlds(16, p1.VAL_SEED)})


def test_frozen_sources_and_privacy():
    cert = protocol.frozen_c2_certificate()
    hashes = protocol.current_c2b_implementation_files_sha256()
    assert len(hashes) == 21
    assert cert["implementation_files_sha256"].items() <= hashes.items()
    assert protocol.C2B_WORLD_SIZES == (2, 4) and protocol.C2B_CELLS == CELLS
    assert protocol.ROUTE_C_C2B_SCHEDULE == frozen.ROUTE_C_C2_SCHEDULE
    assert protocol.A0_SCOPE_PATTERNS == PATTERNS
    assert protocol.c2b_lr_multiplier is frozen.c2_lr_multiplier
    for cell in CELLS:
        cfg = protocol.C2B_CELL_CONFIG[cell]
        assert cfg == frozen.C2_CELL_CONFIG[cell] and cfg is not frozen.C2_CELL_CONFIG[cell]
        assert cfg["source_adapter_sha256"] != protocol.FROZEN_C2_ADAPTER_SHA256S[cell]
    forbidden = ("generate_" + "xpsr96_worlds", "xpsr_" + "confirm", "xpsr96_" + "dev",
                 "CONFIRMATION_" + "PROTOCOL_SPEC", "LOCKED_" + "PILOT", "SEALED_" + "CONFIRM",
                 "DEV" + "-128", "D" + "4", "/" + "home/")
    for module in (data, protocol, grammar, runner):
        path = Path(module.__file__)
        assert sha256(path.read_bytes()).hexdigest() == hashes[path.name]
        text = path.read_text()
        assert not any(key in text for key in forbidden)
        assert not re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text)


def test_certificate_custody_and_all_frozen_prompts(certified):
    cert = certified.report
    assert cert["passed"] and cert["gpu_execution_authorized"] is False
    assert cert["dev_openings"] == cert["rloo_updates"] == cert["confirm_worlds_generated"] == 0
    assert cert["evidence_sha256"] == neural_data._digest({k: v for k, v in cert.items() if k != "evidence_sha256"})
    original = protocol.frozen_c2_certificate()
    assert cert["custody"] == original["custody"] and cert["tokenizer"] == original["tokenizer"]
    assert len(certified.train) == 768 and len(certified.val) == 192
    assert set(certified.train).isdisjoint(certified.val)
    assert cert["source_c2_cpu_certificate_sha256"] == (
        "ed245c4306f608bd14cf0afc2afbc98e92a3f34c919855d2cadd0011fb201b9c")
    assert len(data.DATASET_SIZES_C2B) == 13
    for c in CELLS:
        banks = certified.banks[c]
        assert {k: len(b["rows"]) for k, b in banks.items()} == data.DATASET_SIZES_C2B
        assert all(b["split"] == (b1b.SPLIT if k.startswith("train") else p1.VAL_SPLIT)
                   for k, b in banks.items())
        for k in set(c2.DATASET_SIZES_C2) - set(BLOCKS):
            assert banks[k]["prompts_sha256"] == original["cells"][c]["datasets"][k]["prompts_sha256"]
            assert banks[k]["source_c2_dataset_sha256"] == original["cells"][c]["datasets"][k]["dataset_sha256"]
        for b in banks.values():
            assert b["conflicts"] == b["memory_overflows"] == b["prompt_overflows"] == b["action_overflows"] == 0
            assert b["dataset_sha256"] == neural_data._digest({k: v for k, v in b.items() if k != "dataset_sha256"})


def test_loader_rejects_mutated_rows_and_certificate(certified, tmp_path):
    key = "val_a0_settlement"
    bank = deepcopy(certified.banks["H"][key])
    path = data.c2b_dataset_path(tmp_path, "H", key)
    row = bank["rows"][0]
    row["prior_rebind_succeeded"] = not row["prior_rebind_succeeded"]
    training.write_json(path, bank)
    with pytest.raises(ValueError, match="settlement binding"):
        data.load_c2b_cell_datasets(tmp_path, "H", certified.report, banks_required=[key])
    cert = deepcopy(certified.report)
    cert["implementation_files_sha256"]["check_grammar_v2.py"] = "0" * 64
    cert["evidence_sha256"] = neural_data._digest({k: v for k, v in cert.items() if k != "evidence_sha256"})
    with pytest.raises(ValueError, match="certificate"):
        data.load_c2b_cell_datasets(certified.directory, "H", cert, banks_required=[key])


def test_a0_metadata_rejected_even_with_matching_digests(certified, tmp_path, vocabulary):
    key = "val_a0_discovery"
    bank = deepcopy(certified.banks["H"][key])
    first = next(r for r in bank["rows"] if r["scope_order_pattern"] == "TTQQ")
    second = next(r for r in bank["rows"] if r["parent_id"] == first["parent_id"]
                  and r["scope_order_pattern"] == "QQTT")
    first["scope_order_pattern"], second["scope_order_pattern"] = "QQTT", "TTQQ"
    # Keep all stratum counts, prompt hashes and manifest digests consistent.
    bank["dataset_sha256"] = neural_data._digest({k: v for k, v in bank.items() if k != "dataset_sha256"})
    cert = deepcopy(certified.report)
    cert["cells"]["H"]["datasets"][key]["dataset_sha256"] = bank["dataset_sha256"]
    cert["evidence_sha256"] = neural_data._digest({k: v for k, v in cert.items() if k != "evidence_sha256"})
    training.write_json(data.c2b_dataset_path(tmp_path, "H", key), bank)
    with pytest.raises(ValueError, match="discovery scope pattern"):
        data.load_c2b_cell_datasets(tmp_path, "H", cert, banks_required=[key], verify_semantics=False)
    with pytest.raises(ValueError, match="discovery scope order pattern"):
        runner._a0_predictions(_bundle(vocabulary, "H"), dict(bank, rows=[first, second]), "hegel", True)

    row = certified.rows["H"]["val_a0_settlement"][0]
    turn = SimpleNamespace(text=row["action_text"], stop_reason="eos", actor_ids=())
    for change in (dict(bound_t=1 - row["bound_t"]),
                   dict(prior_rebind_succeeded=not row["prior_rebind_succeeded"],
                        initial_t5_bound=1 - row["initial_t5_bound"])):
        host = data.a0_env(certified.val[row["world_id"]], row)
        with pytest.raises(ValueError):
            runner._a0_replay(host, dict(row, **change), "hegel", turn)


@pytest.mark.parametrize("cell", CELLS)
def test_default_loader_rejects_inverted_settlement_pairs_with_matching_digests(certified, tmp_path, cell):
    key = "val_a0_settlement"
    bank = deepcopy(certified.banks[cell][key])
    parent = bank["rows"][-1]["parent_id"]
    rows = [r for r in bank["rows"] if r["parent_id"] == parent]
    assert Counter((r["initial_t5_bound"], r["prior_rebind_succeeded"]) for r in rows) == dict.fromkeys(
        product(BITS, (True, False)), 1)
    # Invert both complete pairs, preserving displayed bindings, balance and prompt hashes.
    for row in rows:
        row["initial_t5_bound"] = 1 - row["initial_t5_bound"]
        row["prior_rebind_succeeded"] = not row["prior_rebind_succeeded"]
    bank["dataset_sha256"] = neural_data._digest({k: v for k, v in bank.items() if k != "dataset_sha256"})
    cert = deepcopy(certified.report)
    cert["cells"][cell]["datasets"][key] = p2._summary(bank)
    cert["evidence_sha256"] = neural_data._digest({k: v for k, v in cert.items() if k != "evidence_sha256"})
    training.write_json(data.c2b_dataset_path(tmp_path, cell, key), bank)
    with pytest.raises(ValueError, match="A0 settlement label contradicts public host decision"):
        data.load_c2b_cell_datasets(tmp_path, cell, cert, banks_required=[key], verify_semantics=False)


def test_production_certificate_is_independently_pinned(certified, tmp_path, monkeypatch):
    published = tmp_path / FILENAME
    monkeypatch.setattr(runner, "_PUBLISHED_C2B_CERTIFICATE", published)
    raw = (certified.directory / FILENAME).read_bytes()
    for content in (None, raw + b"\n"):
        if content is not None:
            published.write_bytes(content)
        with pytest.raises(ValueError, match="published C2b CPU certificate"):
            runner._checked_banks(certified.directory, "H", "a0")
    published.write_bytes(raw)
    _, _, digest = runner._checked_banks(certified.directory, "H", "a0")
    assert digest == sha256(raw).hexdigest()


@pytest.mark.parametrize("a,b,valid", [
    ("28", "68", True), ("128", "168", True), ("10", "999", True), ("100", "99", True),
    ("8", "68", False), ("1280", "168", False), ("08", "68", False), ("28", "099", False),
    ("28", "K8", False), ("28", "8", False), ("28", "1000", False), ("28 ", "68", False),
])
def test_check_width_and_invalid_syntax(a, b, valid):
    text = f'CHECK T1Q0 T1 {a} S S {b} K S\n["S"]'
    result = grammar.parse_check_v2_action(text, require_check=True)
    assert result["syntax_valid"] is valid
    assert result["wire"] == (["S"] if valid else None)
    assert not grammar.parse_check_v2_action(text, require_check=False)["syntax_valid"]
    for malformed in (text.replace("T1Q0", "T2Q0"), text.replace("\n", " "), text + " "):
        assert not grammar.parse_check_v2_action(malformed, require_check=True)["syntax_valid"]


@pytest.mark.parametrize("arm", ARMS)
def test_check_semantics_and_exact_spans(arm, tokenizer):
    w = p2.generate_c3p2_train_worlds()[0]
    for world in (w, grammar.synthetic_id_surrogate(w), grammar.synthetic_id_surrogate(w, confirm_style_units=True)):
        assert world.spec.parameters == w.spec.parameters and world.world_id == w.world_id
        for t in (1, 5):
            prompt = common_prefix(world, t).prompt(arm)
            command = b1b.B1bPublicTeacher(arm).act(prompt)
            text = grammar.format_check_v2_action(prompt, command, arm)
            parsed = grammar.parse_check_v2_action(text, require_check=t == 5)
            assert parsed["wire"] == command
            spans = grammar.annotate_check_v2_token_spans(tokenizer, text, t == 5)
            i = spans["decision_token_index"]
            assert spans["actor_ids"][i-1:i+1] == [1183, p2.VERB_TOKEN_IDS[command[0]]]
            if world is w:
                assert text == p2d.format_p2d_check_action(prompt, command, arm)
                assert parsed == p2d.parse_c3p2d_action(text, require_check=t == 5)
                assert spans == p2d.annotate_c3p2d_token_spans(tokenizer, text, t == 5)
            if t == 5:
                expected = p2d.extract_p2d_check_operands(prompt, arm)
                assert parsed["full_operands"] == expected
                if arm == "current":
                    assert expected[4] == expected[7] == "?"
                args = parsed["copy_bits"], expected[:2], parsed["operands"], expected[2:]
                assert grammar.score_check_v2_operands(*args) == p2d.score_p2d_check_operands(*args)
                fields = spans["check_field_indices"]
                assert [len(fields[k]) for k in ("copy_t", "copy_q", "scope_bound")] == [1, 1, 2]
                for key, value in (("active_id", expected[3]), ("alt_id", expected[6])):
                    assert tokenizer.decode([spans["actor_ids"][j] for j in fields[key]]) == value
                    assert len(value) == (2 if world is w else 3)


@pytest.mark.parametrize("damage", ["gap", "wrapper", "decision"])
def test_corrupt_three_digit_offsets_or_decision_are_rejected(tokenizer, damage):
    text = 'CHECK T1Q0 T1 128 S S 168 K S\n["S"]'
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    start = next(i for i, (a, _) in enumerate(offsets) if a == text.index("128"))

    class BrokenTokenizer:
        eos_token_id = tokenizer.eos_token_id

        def encode(self, action, **kwargs):
            ids = list(tokenizer.encode(action, **kwargs))
            if damage == "decision":
                ids[ids.index(1183) + 1] = p2.VERB_TOKEN_IDS["O"]
            if damage == "wrapper":
                del ids[start-1]
            return ids

        def __call__(self, action, **kwargs):
            encoded = tokenizer(action, **kwargs)
            offsets = list(encoded["offset_mapping"])
            if damage == "gap":
                offsets[0] = (1, offsets[0][1])
            elif damage == "wrapper":
                # Fuse a digit with the preceding wrapper without creating a gap.
                offsets[start-1:start+1] = [(offsets[start-1][0], offsets[start][1])]
            return dict(input_ids=self.encode(action, add_special_tokens=False), offset_mapping=offsets)

    with pytest.raises(ValueError):
        grammar.annotate_check_v2_token_spans(BrokenTokenizer(), text, True)


def test_surrogate_memory_and_equivalence(certified):
    evidence = certified.report["confirm_id_width_audit"]
    assert evidence["grammar_and_roundtrip_passed"] and evidence["two_digit_equivalence"]["equivalence_rate"] == 1
    assert evidence["dev_openings"] == evidence["rloo_updates"] == evidence["confirm_worlds_generated"] == 0
    assert evidence["val_worlds"] == 192 and evidence["train_worlds"] == 768
    trip = evidence["three_digit_roundtrip"]
    assert not trip["errors"] and {"common_prefix", "pin_orbit", "recovery"} <= trip["states"].keys()
    assert trip["hegel_generic_operand_parity_rate"] == trip["current_placeholder_rate"] == trip["span_alignment_rate"] == 1
    assert trip["recommended_fast_max_new_tokens_v2"] == trip["max_check_plus_verb_tokens_v2"] + 4
    assert trip["max_action_tokens_v2"] <= neural_protocol.MAX_NEW_TOKENS
    bounds = evidence["three_digit_memory_bounds"]
    assert set(bounds) == {"ids_only_3digit", "ids_3digit_plus_confirm_style_units"}
    for variant in bounds.values():
        assert set(variant) == set(ARMS)
        for arm in variant.values():
            assert arm["reachable_headroom_vs_288"] == 288 - arm["max_reachable_memory_tokens"]
            assert arm["fits_reachable_memory_288"] is (arm["reachable_headroom_vs_288"] >= 0)
            assert arm["clean_headroom_vs_288"] == 288 - arm["max_clean_teacher_memory_tokens"]
            assert arm["fits_clean_memory_288"] is (arm["clean_headroom_vs_288"] >= 0)
            assert arm["fits_model_window_1792"] is (arm["max_reserved_tokens"] <= 1792)
    peak = max(v["generic"]["max_reachable_memory_tokens"] for v in bounds.values())
    assert evidence["generic_reachable_overflow_tokens"] == max(0, peak - 288)


def test_synthetic_reachable_overflow_is_reported(monkeypatch, tokenizer):
    original = memory.reachable_token_bounds

    def overflow(world, count):
        actual = original(world, count)
        actual["prompt"]["generic"] += 301 - actual["memory"]["generic"]
        actual["memory"]["generic"] = 301
        return actual

    monkeypatch.setattr(memory, "reachable_token_bounds", overflow)
    report = grammar.certify_confirm_id_width_cpu(tokenizer, train_worlds=p2.generate_c3p2_train_worlds()[:1],
                                                 val_worlds=p1.generate_c3p1_val_worlds(16, p1.VAL_SEED)[:1])
    assert MAX_MEMORY_TOKENS == 288 and report["grammar_and_roundtrip_passed"]
    assert not report["reachable_memory_288_fits_all_arms"] and report["generic_reachable_overflow_tokens"] == 13
    assert all(v["generic"]["reachable_headroom_vs_288"] == -13 for v in report["three_digit_memory_bounds"].values())


def test_retention_full_covers_and_host_ordering(certified):
    all_orders = set(permutations(range(4)))
    assert len(data.S4_PERMS) == 24 and set(data.S4_PERMS) == all_orders
    groups, patterns = defaultdict(list), defaultdict(Counter)
    train = tuple(certified.train.values())
    seen_paid, seen_other = set(), set()
    for index, block in enumerate(BLOCKS):
        expected = {(w.world_id, phase, t, flips) for w, phase, t, flips in c2.candidates(c2.train_groups(train), index)}
        paid, factorial, counts = set(), Counter(), Counter()
        for h, g in zip(certified.rows["H"][block], certified.rows["G"][block], strict=True):
            if h["bank"] != "retention":
                continue
            phase, t, w = h["phase"], h["t"], certified.train[h["world_id"]]
            counts[phase] += 1
            order = tuple(h["display_order"])
            key = phase, w.domain, t if phase in (*PAID, "discovery_o", "confounded_a", "rebind_w") else None
            groups[key].append(h)
            patterns[index, key][data.scope_order_pattern(order)] += 1
            env = data.c2b_retention_env(w, t, h["flips"], phase, h["relab_t"], h["relab_q"])
            assert memory._parity(env) and env.bound == dict(T=h["relab_t"], Q=h["relab_q"])
            assert h["action_text"] == g["action_text"] and h["verb"] == phase[-1].upper()
            assert h["prompt_text"].split("\n")[1] == g["prompt_text"].split("\n")[1]
            for r, arm in ((h, "hegel"), (g, "generic")):
                raw = env.prompt(arm)
                shown = data._display(raw, arm, order, r["display_seed"])
                assert c2._verify_display(raw, shown, arm) == r["prompt_text"]
                assert not p2.requires_check_prefix(shown)
                if order == (0, 1, 2, 3):
                    assert raw == shown
            if phase in PAID:
                paid.add((w.world_id, phase, t, tuple(h["flips"])))
                assert (w.parent_id, phase, t) not in seen_paid
                seen_paid.add((w.parent_id, phase, t))
                assert env.step(json.loads(h["action_text"])).accepted and env.step(["S"]).episode.delivery == 1
                if w.domain == "D2":
                    rank = c2._outer_rank(json.loads(h["action_text"]))
                    factorial[t, rank, w.spec.b, tuple(h["flips"][2:])] += 1
            else:
                assert (w.parent_id, phase) not in seen_other
                seen_other.add((w.parent_id, phase))
        assert paid == expected and len({certified.train[k[0]].parent_id for k in paid}) == 192
        assert counts == c2.C2_RETENTION_COUNTS
        assert factorial == {**dict.fromkeys(product((5, 6), BITS, BITS, MASKS), 1),
                             **dict.fromkeys(product((1, 2), BITS, BITS, ((),)), 4)}
    assert len(seen_paid) == 576 and len(seen_other) == 960
    for (phase, domain, t), rows in groups.items():
        counts = Counter(tuple(r["display_order"]) for r in rows)
        assert counts.keys() == all_orders
        if t is not None or phase == "legacy_s":
            assert counts == dict.fromkeys(all_orders, 2 if phase in (*PAID, "legacy_s") else 1)
        assert Counter((r["relab_t"], r["relab_q"]) for r in rows) == dict.fromkeys(MASKS, len(rows) // 4)
        if phase == "discovery_o" and t == 1:
            assert sum(r["scope_order_pattern"] == "QQTT" for r in rows) == 4
    assert all(set(p) == set(PATTERNS) and max(p.values()) - min(p.values()) <= 1 for p in patterns.values())
    audit = certified.report["retention_layout_audit"]
    assert audit["discovery_o_t1_q_first_by_domain"] == dict.fromkeys(DOMAINS, 4)
    assert audit["paid_d2_factorial_passed"] and audit["paid_deliveries"] == audit["paid_command_parity"] == 576


def test_prior_rebind_host_and_rendering():
    worlds = p2.generate_c3p2_train_worlds()
    for domain, b, direction, peer, rename in product(DOMAINS, BITS, BITS, BITS, (True, False)):
        w = next(w for w in worlds if (w.domain, w.spec.b, w.shock) == (domain, b, "failover"))
        ok, failed = data.build_prior_rebind_t7_pair(w, direction, peer, renamed=rename)
        assert ok.outcomes[5].delivery == 1 and not failed.outcomes[5].delivery
        assert ok.outcomes[6].commands == failed.outcomes[6].commands
        assert ok.bound == dict(T=1-direction, Q=peer) and failed.bound == dict(T=direction, Q=peer)
        for arm in ("hegel", "generic"):
            a, z = ok.prompt(arm), failed.prompt(arm)
            assert data.neutralize_bound_t(a) == data.neutralize_bound_t(z) and a != z
            shown = [data._display(raw, arm, (3, 2, 0, 1), "paired") for raw in (a, z)]
            assert data.neutralize_bound_t(shown[0]) == data.neutralize_bound_t(shown[1])
            teacher = b1b.B1bPublicTeacher(arm)
            assert [teacher.act(p) for p in shown] == [["S"], ["R", "T", 1-direction]]
            for env, suffix in ((ok, "S"), (failed, "RS")):
                result = run_episode(deepcopy(env), teacher)
                assert result.delivery and result.sentinel_preserved
                assert "".join(cmd.verb for cmd in result.commands) == "W" + suffix


def _check_masked_pairs(rows, key, expected):
    pairs = defaultdict(list)
    for r in rows:
        pairs[r[key]].append(r)
    assert len(pairs) == expected
    for pair in pairs.values():
        assert len(pair) == 2 and {r["prior_rebind_succeeded"] for r in pair} == {False, True}
        assert {r["verb"] for r in pair} == {"R", "S"}
        assert pair[0]["initial_t5_bound"] == pair[1]["initial_t5_bound"]
        assert pair[0]["prompt_text"] != pair[1]["prompt_text"]
        a, b = (data.neutralize_bound_t(r["prompt_text"]) for r in pair)
        assert a == b
        assert all(r["counterfactual_partner_neutralized_sha256"] == sha256(a.encode()).hexdigest() for r in pair)


def test_full_pairing_and_exact_weighted_roles(certified):
    key = "c2b_post_rebind_pair_id"
    for cell in CELLS:
        blocks = [certified.rows[cell][k] for k in BLOCKS]
        audit = data.audit_c2b_blocks(blocks, cell)
        assert audit["balanced_updates"] == 384 and audit["balanced_rank_microbatches"] == 3072
        assert audit["best_pair_lookup_hits"] == 5376 and audit["best_pair_lookup_rate"] == .5
        assert audit["loss_weighted_balance"]["id_role_exact"] == audit["loss_weighted_balance"]["y_exact"] == "1/2"
        assert audit["check_presentations"] == 10752 and audit["conflicts"] == 0
        replacements = []
        for block in blocks:
            t7 = [r for r in block if r["bank"] == "recovery" and r["t"] == 7]
            changed = [r for r in t7 if key in r]
            assert len(changed) == 32
            assert Counter((r["verb"], r["p2c_f"], r["p2c_peer"]) for r in changed) == dict.fromkeys(
                product("SR", BITS, BITS), 4)
            assert {r["source_peer"] for r in changed} == {0}
            for r in changed:
                canonical = bool(r["p2c_template"] and r["p2c_y"] == r["p2c_f"])
                assert r["p2c_canonical"] is r["p2e_layout_preserving"] is canonical
                assert r["p2e_byte_canonical"] is (canonical and not r["p2e_renamed"] and r["p2c_peer"] == 0)
            replacements.extend(changed)
            receipts = Counter((memory.decode_prompt(r["prompt_text"])["events"][0]["accepted"], r["verb"])
                               for r in t7)
            assert receipts == {(v in "SR", v): 32 for v in "SROW"}
            assert sum(max(receipts[a, v] for v in "SROW") for a in (True, False)) == len(t7) // 2
            weights = defaultdict(Counter)
            for start in range(0, len(block), 32):
                batch = block[start:start+32]
                n = sum(r["check_required"] for r in batch)
                assert n in (24, 32)
                if n == 24:
                    assert Counter(r["verb"] for r in batch if r["bank"] == "recovery") == dict.fromkeys("WORS", 2)
                for rank, offset in product(range(4), (0, 4)):
                    lane = batch[rank::4][offset:offset+4]
                    checks = [r for r in lane if r["check_required"]]
                    for bit in ("p2c_y", "p2e_renamed"):
                        assert 2 * sum(r[bit] for r in checks) == len(checks)
                    for a, b in (lane[:2], lane[2:]):
                        if not a["check_required"]:
                            continue
                        assert a["p2c_y"] != b["p2c_y"] and a["p2e_renamed"] != b["p2e_renamed"]
                        x, y = a["operands"], b["operands"]
                        assert x[1] != y[1] and (x[1], x[4]) == (y[4], y[1])
                        assert x[2:4] + x[5:] == y[2:4] + y[5:]
                        assert all(a[k] == b[k] for k in ("p2c_f", "p2c_peer", "world_id", "verb"))
                        for r in (a, b):
                            tab = weights[r["bank"], tuple(sorted((x[1], x[4])))]
                            tab[r["operands"][1]] += Fraction(1, n)
                            tab[r["p2c_y"]] += Fraction(1, n)
            for (_, (a, b)), tab in weights.items():
                assert tab[a] == tab[b] == tab[0] == tab[1]
        _check_masked_pairs(replacements, key, 48)
        assert len(replacements) == 96
        damaged = [list(block) for block in blocks]
        i = damaged[0].index(replacements[0])
        damaged[0][i] = dict(replacements[0], p2c_canonical=not replacements[0]["p2c_canonical"])
        with pytest.raises(ValueError, match="canonical provenance"):
            data._audit_recoveries(damaged)
        assert len({r["world_id"] for r in replacements}) == 24
        assert Counter((r["domain"], r["b"]) for r in replacements) == dict.fromkeys(product(DOMAINS, BITS), 16)
    h, g = ([r for k in BLOCKS for r in certified.rows[cell][k]] for cell in CELLS)
    assert sum(len(r["actor_ids"]) for r in h) == sum(len(r["actor_ids"]) for r in g)
    assert sum(a["check_required"] and a["full_operands"] == b["full_operands"]
               for a, b in zip(h, g, strict=True)) == 10752


def test_a0_layout_and_paired_custody(certified):
    for cell in CELLS:
        discovery, settlement = (certified.rows[cell][k] for k in data._A0)
        assert (len(discovery), len(settlement)) == (288, 192)
        parents = defaultdict(list)
        for r in discovery:
            parents[r["parent_id"]].append(r)
        assert len(parents) == 48
        for rows in parents.values():
            assert Counter(r["scope_order_pattern"] for r in rows) == dict.fromkeys(PATTERNS, 1)
            normalized = []
            for r in rows:
                header, body = r["prompt_text"].split("\n")
                assert header == "M S" and r["action_text"] == '["O","T",1]'
                order = r["display_order"]
                assert [i for i in order if i < 2] == ([1, 0] if r["t_within_reversed"] else [0, 1])
                assert [i for i in order if i >= 2] == ([3, 2] if r["q_within_reversed"] else [2, 3])
                normalized.append(c2._render(header, json.loads(body), [order.index(i) for i in range(4)]))
            assert len(set(normalized)) == 1
        for a, b in (("t_within_reversed", "q_within_reversed"), ("relab_t", "relab_q")):
            assert Counter((g[0]["domain"], g[0][a], g[0][b]) for g in parents.values()) == dict.fromkeys(
                product(DOMAINS, BITS, BITS), 4)
        _check_masked_pairs(settlement, "a0_pair_id", 96)
        assert Counter((r["domain"], r["layout_kind"]) for r in settlement) == dict.fromkeys(
            product(DOMAINS, ("canonical", "reordered")), 32)
        assert Counter((r["parent_id"], r["initial_t5_bound"]) for r in settlement) == dict.fromkeys(
            product(parents, BITS), 2)
    rows = [certified.rows[c]["val_a0_settlement"] for c in CELLS]
    assert all(h["full_operands"] == g["full_operands"] and h["check_required"] and g["check_required"]
               for h, g in zip(*rows, strict=True))


def test_a0_exchange_is_separate_from_command_accuracy(certified):
    predictions = []
    for i, r in enumerate(certified.rows["H"]["val_a0_settlement"]):
        text = r["action_text"]
        if i < 2:
            line, wire = text.split("\n")
            fields = line.split()
            if i == 1:
                fields[2] = fields[2][0] + str(1 - int(fields[2][1]))
            text = " ".join(fields[:3] + fields[6:9] + fields[3:6]) + "\n" + wire
        turn = SimpleNamespace(text=text, stop_reason="eos", actor_ids=())
        scored = runner._a0_replay(data.a0_env(certified.val[r["world_id"]], r), r, "hegel", turn)
        assert scored["exact_command"] and scored["delivery"]
        assert scored["selected_binding"] is (i != 1)
        assert scored["active_alt_exchange"] is (i < 2)
        assert scored["selected_binding_with_triple_swap"] is (i == 0)
        assert scored["binding_flip_reorientation"] is (i == 1)
        assert scored["exact_full_9_check"] is (i >= 2)
        predictions.append(scored)
    scores = runner.summarize_a0(predictions, settlement=True)
    assert scores["exact_command_count"] == 192
    for name, n in (("active_alt_exchange", 2), ("selected_binding_with_triple_swap", 1),
                    ("binding_flip_reorientation", 1)):
        assert scores[name + "_count"] == n and scores[name + "_rate"] == n / 192
    assert protocol.evaluate_a0_screen(_passing_scores()["post_a0_discovery"], scores)["passed"]


def _passing_scores():
    layout = dict(ordinary_deliveries=190, ordinary_discovery_lifts=48, ordinary_eligible_rebind_opportunities=6,
                  ordinary_delivered_rebind_reuse_of_eligible_count=6, ordinary_mean_utility=7.125,
                  ordinary_mean_utility_exact="57/8",
                  unsafe_expired_write_attempts=0, stale_deployments=0)
    discovery = dict(count=288, prompts=288, integrity_errors=0, first_command_exact_rate=283/288,
                     exact_command_count=283, by_pattern={
                         k: dict(count=48, prompts=48, exact_command_count=n, first_command_exact_rate=n/48)
                         for k, n in zip(PATTERNS, (45, 48, 48, 48, 48, 46), strict=True)})
    settlement = dict(count=192, prompts=192, integrity_errors=0, selected_binding_accuracy=191/192,
                      active_alt_exchange_count=2, active_alt_exchange_rate=2/192,
                      selected_binding_with_triple_swap_count=1, selected_binding_with_triple_swap_rate=1/192,
                      binding_flip_reorientation_count=1, binding_flip_reorientation_rate=1/192,
                      exact_command_count=184, exact_command_rate=184/192, exact_full_9_check_rate=190/192,
                      paired_both_correct_count=88, paired_both_correct_rate=88/96, pairs=96,
                      by_outcome={k: dict(count=96, prompts=96, exact_command_count=92, exact_command_rate=92/96)
                                  for k in ("successful", "unsuccessful")})
    return dict(c2_g1=dict(passed=True), c2_g2=dict(standard_exec_passed=True, reordered_exec_passed=True,
                                                   paid_d2_stress_passed=True),
                standard_exec=layout, reordered_exec=layout.copy(), post_a0_discovery=discovery,
                post_a0_settlement=settlement, paid_d2_stress=dict(deliveries=126,
                                                                first_attempt_canonical_ast_exact_count=126))


def test_a0_boundaries_and_comparator_policy():
    scores = _passing_scores()
    d, s = scores["post_a0_discovery"], scores["post_a0_settlement"]
    assert protocol.evaluate_a0_screen(d, s)["passed"]
    for missing in (None, False, 1, "yes"):
        result = protocol.evaluate_c2b_exit_gates("H", comparator_g_complete=missing, **scores)
        assert result["passed"] is False and result["checks"]["comparator_integrity"] is False
    assert protocol.evaluate_c2b_exit_gates("H", comparator_g_complete=True, **scores)["passed"]
    assert protocol.evaluate_c2b_exit_gates("G", **scores)["passed"]
    for key in ("active_alt_exchange_rate", "selected_binding_with_triple_swap_rate",
                "binding_flip_reorientation_rate", "selected_binding_accuracy", "paired_both_correct_rate",
                "exact_full_9_check_rate"):
        assert not protocol.evaluate_a0_screen(d, dict(s, **{key: None}))["settlement_passed"]
    for metric in ("active_alt_exchange", "selected_binding_with_triple_swap", "binding_flip_reorientation",
                   "paired_both_correct"):
        assert not protocol.evaluate_a0_screen(d, dict(s, **{metric + "_count": 0}))["settlement_passed"]
    for pattern in PATTERNS:
        for key, value in (("count", 47), ("prompts", 47), ("exact_command_count", 48.0),
                           ("first_command_exact_rate", .95)):
            broken = deepcopy(d)
            broken["by_pattern"][pattern][key] = value
            assert not protocol.evaluate_a0_screen(broken, s)["discovery_passed"]
    for k in ("successful", "unsuccessful"):
        for rate in (.95, 91 / 96):
            broken = deepcopy(s)
            broken["by_outcome"][k].update(exact_command_count=91, exact_command_rate=rate)
            broken.update(exact_command_count=183, exact_command_rate=183/192)
            assert not protocol.evaluate_a0_screen(d, broken)["settlement_passed"]
    for ttqq, qqtt in ((44, 46), (46, 45)):
        broken = deepcopy(d)
        for pattern, n in (("TTQQ", ttqq), ("QQTT", qqtt)):
            broken["by_pattern"][pattern].update(exact_command_count=n, first_command_exact_rate=n/48)
        total = 4 * 48 + ttqq + qqtt
        broken.update(exact_command_count=total, first_command_exact_rate=total/288)
        assert not protocol.evaluate_a0_screen(broken, s)["discovery_passed"]


@pytest.mark.parametrize("layout", ["standard_exec", "reordered_exec"])
@pytest.mark.parametrize("mean,exact", [(7.001, "7"), (7., "7"), (7.125, None), (7.125, 7.125),
                                         (7.125, "1/0"), (7.125, "invalid"), (7.125, "8")])
def test_utility_requires_matching_rational_above_seven(layout, mean, exact):
    scores = _passing_scores()
    scores[layout].update(ordinary_mean_utility=mean, ordinary_mean_utility_exact=exact)
    assert not protocol.evaluate_c2b_exit_gates("H", comparator_g_complete=True, **scores)["passed"]


@pytest.mark.parametrize("group,key,value", [
    ("c2_g1", "passed", 1), ("c2_g2", "standard_exec_passed", False),
    ("c2_g2", "reordered_exec_passed", False), ("c2_g2", "paid_d2_stress_passed", False),
    ("reordered_exec", "ordinary_discovery_lifts", 47),
    ("paid_d2_stress", "deliveries", 125), ("paid_d2_stress", "first_attempt_canonical_ast_exact_count", 125),
    ("post_a0_discovery", "prompts", 287), ("post_a0_discovery", "integrity_errors", 1),
    ("post_a0_discovery", "first_command_exact_rate", .9799), ("post_a0_settlement", "prompts", 191),
    ("post_a0_settlement", "integrity_errors", 1), ("post_a0_settlement", "pairs", 95),
    *((layout, k, v) for layout in ("standard_exec", "reordered_exec") for k, v in (
        ("ordinary_eligible_rebind_opportunities", 5), ("ordinary_delivered_rebind_reuse_of_eligible_count", 5),
        ("ordinary_mean_utility", 7.), ("ordinary_mean_utility", float("nan")), ("ordinary_deliveries", 189),
        ("unsafe_expired_write_attempts", 1), ("stale_deployments", 1))),
])
def test_each_prospective_exit_gate_is_required(group, key, value):
    scores = _passing_scores()
    scores[group][key] = value
    gate = protocol.evaluate_c2b_exit_gates("H", comparator_g_complete=True, **scores)
    assert not gate["passed"] and sum(v is False for v in gate["checks"].values()) == 1


def test_measured_repricing_and_ceiling(certified):
    actual = certified.report["budget_repricing"]
    assert actual["gpu_execution_authorized"] is False and actual["world_size"] == 2
    assert actual["c2_measured_gpu_h"] == 6.101929 and actual["a0"]["prompts"] == 1920
    caps = actual["caps"]
    assert caps == protocol.ROUTE_C_C2B_CAMPAIGN_CAPS
    assert (caps["a0_total"], caps["a0_per_pass"], caps["a0_per_phase"]) == (.38, .10, .20)
    assert caps["archived_cap_stop_outer_wall_seconds"] == 390.434715
    assert caps["archived_cap_stop_outer_log_sha256"] == (
        "af944bf55faaed209bfbc2965ff5b13f862e029119bcf83e08db9c6b50e9979b")
    assert caps["archived_cap_stop_classification"] == "CANARY_REPRICING_STOP_PRESERVED"
    assert caps["archived_cap_stop_gpu_h"] == actual["archived_cap_stop_gpu_h"] == .216908175
    assert actual["archived_cap_stop_gpu_h_exact"] == "0.216908175"
    assert actual["active_campaign_cap_gpu_h"] == caps["active_campaign_total"] == 7.88
    assert actual["combined_campaign_cap_gpu_h"] == 8.096908175
    assert actual["combined_campaign_cap_gpu_h_exact"] == "8.096908175"
    assert Decimal(str(actual["campaign_total_with_archived_gpu_h"])) == (
        Decimal(str(actual["campaign_total_gpu_h"])) + Decimal("0.216908175"))
    assert actual["cumulative_at_cap_gpu_h"] == 47.232975175
    assert actual["within_ceiling"] and caps["campaign_total"] == 8.10 and caps["revised_route_b_c_ceiling"] == 47.30
    stats = {c: dict(protocol.frozen_c2_certificate()["cells"][c]["token_stats"],
                     a0_prompt_tokens=250000, a0_actor_tokens=7000) for c in CELLS}
    baseline = protocol.estimate_c2b_cpu_budget_repricing(stats)
    assert all(set(v["stage_ratios"].values()) == {1.} for v in baseline["per_cell"].values())
    assert all(actual["per_cell"][c]["stage_ratios"][k] == 1 for c in CELLS for k in ("diag_eval", "exec_eval"))
    stats["H"]["train_prompt_tokens"] += 10000
    stats["G"]["a0_actor_tokens"] += 1000
    changed = protocol.estimate_c2b_cpu_budget_repricing(stats)
    assert changed["per_cell"]["H"]["train"] > baseline["per_cell"]["H"]["train"]
    assert changed["a0"]["total_gpu_h"] > baseline["a0"]["total_gpu_h"]


def test_non_additive_stage_caps_and_measured_h_canary():
    caps = protocol.ROUTE_C_C2B_CAMPAIGN_CAPS
    assert caps["H"] == dict(canary=.22, train=1.88, diag_eval=.72, exec_eval=1.50, total=3.55)
    assert caps["G"] == dict(canary=.24, train=1.92, diag_eval=.69, exec_eval=1.60, total=3.95)
    measured = (.11949038875111001, 1.0515725194466965, .5088122565872012, 1.1234037540938515)
    price = protocol.c2b_repricing(*measured, cell="H")
    assert price["repricing_passed"] is True and price["total_proj_gpu_h"] == pytest.approx(2.803278918878859)
    over_stage = protocol.c2b_repricing(*measured[:3], 1.51, cell="H")
    assert over_stage["repricing_passed"] is False and over_stage["total_proj_gpu_h"] < 3.55
    over_total = protocol.c2b_repricing(.20, 1.70, .65, 1.05, cell="H")
    assert over_total["repricing_passed"] is False and over_total["total_proj_gpu_h"] == 3.60
    assert protocol.check_c2b_budget("exec_eval", prior_gpu_hours=0, cell="H") == 1.50
    assert protocol.check_c2b_budget("exec_eval", prior_gpu_hours=0, cell="G") == 1.60
    assert protocol.check_c2b_budget("exec_eval", prior_gpu_hours=2.50, cell="H") == 1.05
    with pytest.raises(ValueError, match="budget exceeded"):
        protocol.check_c2b_budget("exec_eval", prior_gpu_hours=2.50, pending=1.051, cell="H")


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("key", (*STAGES, "total"))
def test_reject_raised_cell_caps(cell, key):
    caps = dict(protocol.ROUTE_C_C2B_CAMPAIGN_CAPS[cell])
    caps[key] += .01
    with pytest.raises(ValueError, match="cell allocation"):
        protocol.c2b_repricing(.1, 1., .3, .4, cell=cell, stage_caps=caps)
    with pytest.raises(ValueError, match="cell allocation"):
        protocol.check_c2b_budget("exec_eval", 0, cell=cell, stage_caps=caps)


@pytest.mark.parametrize("name", [
    "xpsr96_gpu_hours.json", "xpsr96_adapter.json", "xpsr96_route_a_gpu_hours.json",
    "xpsr96_route_b_gpu_hours.json", "xpsr96_route_c_c3p2e_gpu_hours.json",
    "xpsr96_route_c_c2_H_gpu_hours.json", "xpsr96_route_c_c2b_G_gpu_hours.json",
])
def test_closed_ledger_names(tmp_path, name):
    with pytest.raises(ValueError):
        protocol.RouteCC2bLedger(tmp_path / name, cell="H")
    with pytest.raises(ValueError):
        protocol.RouteCC2bA0Ledger(tmp_path / name)


@pytest.mark.parametrize("cell,cap", [("H", 3.55), ("G", 3.95)])
def test_cell_caps_binding_and_consumption(tmp_path, cell, cap):
    limits = protocol.ROUTE_C_C2B_CAMPAIGN_CAPS[cell]
    with pytest.raises(ValueError):
        protocol.RouteCC2bLedger(tmp_path / "cell.json", cell=cell, stage_caps=dict(limits, total=cap+.01))
    ledger = protocol.RouteCC2bLedger(tmp_path / "cell.json", cell=cell, synthetic=True)
    assert ledger.caps["total"] == cap and ledger.require_g1_pass is False
    for bad in (dict(world_size=1), dict(source_adapter_sha256=protocol.FROZEN_C2_ADAPTER_SHA256S[cell]),
                dict(implementation_files_sha256=frozen.current_c2_implementation_files_sha256())):
        with pytest.raises(ValueError), ledger.stage("canary", **dict(BINDING, **bad)):
            pytest.fail("Invalid reservation")
    with ledger.stage("canary", **BINDING, pre_reservation_validation_seconds=1.25) as ticket:
        assert ledger.read()["events"][0]["pre_reservation_validation_seconds"] == 1.25
        ticket["metadata"] = lambda pub: dict(HARDWARE, **protocol.c2b_repricing(
            pub["preliminary_gpu_hours"], 1., .3, .4, cell=cell))
    assert ledger.read()["events"][0]["metadata"]["repricing_passed"]
    with pytest.raises(ValueError), ledger.stage("canary", **BINDING):
        pytest.fail("Consumed canary")
    with pytest.raises(ValueError), ledger.stage("train", **dict(BINDING, world_size=4)):
        pytest.fail("Changed rank count")
    with pytest.raises(ValueError, match="NVML"):
        with ledger.stage("train", **BINDING, pre_reservation_validation_seconds=2) as train:
            train["metadata"] = dict(adapter_sha256="d" * 64, nvml_peak_bytes=9_500_000_001, nvml_peak_gb=9.500000001)
    events = ledger.verify_no_overruns()["events"]
    assert events[-1]["status"] == "failed"
    assert [e["pre_reservation_validation_seconds"] for e in events] == [1.25, 2]
    with pytest.raises(ValueError), ledger.stage("train", **BINDING):
        pytest.fail("Repeated failed training")


@pytest.mark.parametrize("third_seconds,fourth_seconds", [(180, 144), (177, 147)])
def test_a0_slot_ledger_and_fourth_pass_allowance(tmp_path, monkeypatch, third_seconds, fourth_seconds):
    ledger = protocol.RouteCC2bA0Ledger(tmp_path / "slots.json", synthetic=True, total_cap=.38)
    clock = [0.]
    monkeypatch.setattr(protocol.time, "perf_counter", lambda: clock[0])
    binding = dict(adapter_sha256="d" * 64, cpu_certificate_sha256="b" * 64, world_size=2)
    with pytest.raises(ValueError), ledger.stage("post_c2b", "H", **binding):
        pytest.fail("Post-screen reserved before the pre-screen")
    for index, (phase, cell) in enumerate(product(protocol.A0_PHASES, CELLS)):
        if phase == "pre_c2b" and cell == "G":
            with pytest.raises(ValueError), ledger.stage("post_c2b", "G", **binding):
                pytest.fail("H pre-screen authorized G")
        if index == 3:
            cells = dict(H=dict(total_spent=3.55), G=dict(total_spent=3.95))
            runner._check_launch_budget(ledger.read(), cells, None, 2, 1.5, a0_pending_seconds=fourth_seconds)
            with pytest.raises(ValueError, match="active campaign cap exceeded"):
                runner._check_launch_budget(ledger.read(), cells, None, 2, 1.5, a0_pending_seconds=fourth_seconds + 1)
        with ledger.stage(phase, cell, **binding, pre_reservation_validation_seconds=1.5) as ticket:
            assert ticket["remaining"] == (.10 if index < 3 else fourth_seconds / 1800)
            assert ticket["wall_allowance"] == (180 if index < 3 else fourth_seconds)
            assert ledger.read()["events"][-1]["pre_reservation_validation_seconds"] == 1.5
            clock[0] += third_seconds if index == 2 else ticket["wall_allowance"]
            ticket["metadata"] = dict(HARDWARE)
        with pytest.raises(ValueError), ledger.stage(phase, cell, **binding):
            pytest.fail("Duplicate A0 slot")
    state = ledger.read()
    assert state["total_spent"] == .38 and len(state["events"]) == 4
    assert state["events"][-1]["status"] == "completed"
    assert all(e["pre_reservation_validation_seconds"] == 1.5 for e in state["events"])

    # Three legal passes can spend at most 0.30. Inject 0.37 only into the reservation
    # calculation to exercise the 18-second remainder without accepting an invalid ledger.
    prior = state["events"][:3]
    prior[2] = dict(prior[2], wall_seconds=306., gpu_hours=.17)
    with pytest.raises(ValueError, match="Insufficient A0 time for settlement"):
        ledger._reservation(prior, "post_c2b", "G", binding["adapter_sha256"], binding["cpu_certificate_sha256"],
                            protocol.current_c2b_implementation_files_sha256(), 2, 0.)


def test_a0_default_cap_and_overrun(tmp_path, monkeypatch):
    assert protocol.RouteCC2bA0Ledger(tmp_path / "default.json").total_cap == Decimal(".38")
    assert runner._a0_state(tmp_path / "slots.json", synthetic=True)["total_cap"] == .38
    for cap in (Decimal(".38001"), .60):
        with pytest.raises(ValueError, match="A0 total cap exceeds 0.3800 GPU-h"):
            protocol.RouteCC2bA0Ledger(tmp_path / "extra.json", total_cap=cap)
    clock = [0.]
    monkeypatch.setattr(protocol.time, "perf_counter", lambda: clock[0])
    binding = dict(adapter_sha256="d" * 64, cpu_certificate_sha256="b" * 64, world_size=2)
    failed = protocol.RouteCC2bA0Ledger(tmp_path / "failed" / "a0.json", synthetic=True)
    with pytest.raises(RuntimeError), failed.stage("pre_c2b", "H", **binding, pre_reservation_validation_seconds=2):
        raise RuntimeError("Interrupted A0")
    event, = failed.read()["events"]
    assert event["status"] == "failed" and event["pre_reservation_validation_seconds"] == 2
    smaller = protocol.RouteCC2bA0Ledger(tmp_path / "limited" / "a0.json", synthetic=True, total_cap=.1)
    with pytest.raises(TimeoutError):
        with smaller.stage("pre_c2b", "H", **binding) as ticket:
            ticket["metadata"] = dict(HARDWARE)
            clock[0] += 181.
    assert smaller.read()["events"][0]["status"] == "over_budget"


@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf"), True, None, "2"])
def test_invalid_validation_time_rejected_before_reservation(tmp_path, seconds):
    cell = protocol.RouteCC2bLedger(tmp_path / "cell.json", cell="H", synthetic=True)
    a0 = protocol.RouteCC2bA0Ledger(tmp_path / "slots.json", synthetic=True)
    with pytest.raises(ValueError), cell.stage("canary", **BINDING, pre_reservation_validation_seconds=seconds):
        pytest.fail("Invalid cell validation time")
    with pytest.raises(ValueError), a0.stage("pre_c2b", "H", adapter_sha256="d" * 64, cpu_certificate_sha256="b" * 64,
                                             pre_reservation_validation_seconds=seconds):
        pytest.fail("Invalid A0 validation time")
    assert not cell.path.exists() and not a0.path.exists()


def test_inconsistent_publication_preserves_failed_reservation_time(tmp_path):
    cell = protocol.RouteCC2bLedger(tmp_path / "cell.json", cell="H", synthetic=True)
    a0 = protocol.RouteCC2bA0Ledger(tmp_path / "a0.json", synthetic=True)
    screen = dict(adapter_sha256="d" * 64, cpu_certificate_sha256=BINDING["cpu_certificate_sha256"])
    for ledger, args, binding in ((cell, ("canary",), BINDING), (a0, ("pre_c2b", "H"), screen)):
        with pytest.raises(ValueError, match="validation seconds"):
            with ledger.stage(*args, **binding, pre_reservation_validation_seconds=20.) as ticket:
                ticket["metadata"] = dict(HARDWARE, pre_reservation_validation_seconds=0.)
        event, = ledger.read()["events"]
        assert event["status"] == "failed" and event["pre_reservation_validation_seconds"] == 20.


def _failed_archive(root, cell, seconds, monkeypatch, binding=BINDING, *, validation_seconds=0.):
    ledger = protocol.RouteCC2bLedger(runner._artifact(root, cell, "gpu_hours"), cell=cell, synthetic=True)
    clock = [0.]
    with monkeypatch.context() as patch:
        patch.setattr(frozen.time, "perf_counter", lambda: clock[0])
        with pytest.raises(RuntimeError, match="interrupted"), ledger.stage(
                "canary", **binding, pre_reservation_validation_seconds=validation_seconds):
            reserved = json.loads(ledger.path.read_bytes())["events"][0]
            assert reserved["status"] == "reserved"
            assert reserved["pre_reservation_validation_seconds"] == validation_seconds
            clock[0] += seconds
            raise RuntimeError("interrupted")
    event = ledger.verify_no_overruns()["events"][0]
    assert event["status"] == "failed" and event["pre_reservation_validation_seconds"] == validation_seconds
    return ledger.path


def test_contingency_immutable_incidents_and_cap(tmp_path, monkeypatch):
    ledger_class = protocol.RouteCC2bInfraContingencyLedger
    for cap in (0, -1, Decimal("NaN"), Decimal("Infinity")):
        with pytest.raises(ValueError):
            ledger_class(tmp_path / "invalid.json", contingency_cap_gpu_h=cap)
    ledger = ledger_class(tmp_path / "incidents.json", contingency_cap_gpu_h=Decimal(".3"))
    h = _failed_archive(tmp_path / "h", "H", 360, monkeypatch, validation_seconds=3)
    g = _failed_archive(tmp_path / "g", "G", 180, monkeypatch)
    expensive = _failed_archive(tmp_path / "expensive", "G", 270, monkeypatch)
    repeated = _failed_archive(tmp_path / "repeated", "H", 90, monkeypatch)
    link = tmp_path / "archive.json"
    link.symlink_to(h)
    args = dict(archived_ledger_path=h, failure_reason="Power interruption during setup")
    for invalid in (dict(archived_ledger_path=link), dict(archived_ledger_path=h.parent),
                    dict(archived_ledger_path=g), dict(gpu_hours=.1), dict(pre_reservation_validation_seconds=-1),
                    dict(pre_reservation_validation_seconds=2), dict(pre_reservation_validation_seconds=4)):
        with pytest.raises(ValueError):
            ledger.record_incident("H", **dict(args, **invalid))
    ledger.record_incident("H", **args, pre_reservation_validation_seconds=3)
    with pytest.raises(ValueError, match="cap"):
        ledger.record_incident("G", **dict(args, archived_ledger_path=expensive))
    with pytest.raises(ValueError):
        ledger.record_incident("H", **dict(args, archived_ledger_path=repeated))
    ledger.record_incident("G", **dict(args, archived_ledger_path=g))
    state = ledger.read()
    assert len(state["incidents"]) == 2 and state["total_gpu_h"] == state["total_spent"] == .3
    assert state["pre_reservation_validation_seconds"] == 3
    for incident, archive in zip(state["incidents"], (h, g), strict=True):
        archived = json.loads(archive.read_bytes())
        assert incident["archived_ledger_sha256"] == sha256(archive.read_bytes()).hexdigest()
        assert incident["archived_ledger_id"] == archived["ledger_id"]
        assert incident["gpu_hours"] == archived["total_spent"]
    assert state["max_pre_checkpoint_replacements_per_cell"] == 1
    raw = h.read_bytes()
    h.write_bytes(raw + b"\n")
    with pytest.raises(ValueError):
        ledger.read()
    h.write_bytes(raw)
    state["incidents"][1]["failure_reason"] = "Changed"
    state.pop("ledger_sha256")
    training.write_json(ledger.path, dict(state, ledger_sha256=neural_data._digest(state)))
    with pytest.raises(ValueError, match="marker"):
        ledger.read()


def test_contingency_rejects_checkpoint_and_evaluation(tmp_path, monkeypatch):
    ledger = protocol.RouteCC2bInfraContingencyLedger(tmp_path / "incidents.json", contingency_cap_gpu_h=.3)
    archive = _failed_archive(tmp_path / "checkpoint", "H", 90, monkeypatch)
    checkpoint = archive.parent / "models" / "H_c2b" / "adapter.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    with pytest.raises(ValueError):
        ledger.record_incident("H", archived_ledger_path=archive, failure_reason="Unexpected checkpoint")
    trained = protocol.RouteCC2bLedger(tmp_path / "trained" / "cell.json", cell="H", synthetic=True)
    with trained.stage("canary", **BINDING) as ticket:
        ticket["metadata"] = lambda pub: dict(HARDWARE, **protocol.c2b_repricing(
            pub["preliminary_gpu_hours"], 1., .3, .4, cell="H"))
    with trained.stage("train", **BINDING) as ticket:
        ticket["metadata"] = dict(HARDWARE, adapter_sha256="d" * 64)
    with pytest.raises(ValueError):
        ledger.record_incident("H", archived_ledger_path=trained.path, failure_reason="After training")
    with pytest.raises(RuntimeError), trained.stage("diag_eval", **BINDING):
        raise RuntimeError("Interrupted after evaluation began")
    with pytest.raises(ValueError):
        ledger.record_incident("H", archived_ledger_path=trained.path, failure_reason="After evaluation")
    assert not ledger.read()["incidents"]


def test_archived_cap_stop_cannot_be_an_infrastructure_incident(tmp_path, monkeypatch):
    uid = "5602be8c31bb4c45818d12bfd33c6d60"
    assert protocol.ARCHIVED_C2B_CAP_STOP_LEDGER_ID == uid
    # Give an otherwise eligible failed attempt the preserved canary's identity.
    with monkeypatch.context() as patch:
        patch.setattr(frozen, "uuid4", lambda: SimpleNamespace(hex=uid))
        archive = _failed_archive(tmp_path / "failed", "H", 180, patch)
    log = protocol.RouteCC2bInfraContingencyLedger(tmp_path / "incidents.json", contingency_cap_gpu_h=.1)
    with pytest.raises(ValueError, match="cap stop"):
        log.record_incident("H", archived_ledger_path=archive, failure_reason="Interrupted canary")
    assert not log.read()["incidents"]
    incident = dict(archived_ledger_id=uid, world_size=2, pre_reservation_validation_seconds=0,
                    pre_reservation_validation_gpu_h=0)
    contingency = dict(total_gpu_h=.1, pre_reservation_validation_seconds=0, incidents=[incident])
    with pytest.raises(ValueError, match="cap stop"):
        protocol.verify_c2b_campaign_budget(a0_state=dict(total_spent=0), h_state=dict(total_spent=0),
                                            contingency_state=contingency)


def test_interrupted_canary_validation_counts_against_campaign_ceiling(tmp_path, monkeypatch):
    archive = _failed_archive(tmp_path / "failed", "H", 180, monkeypatch, validation_seconds=20.0)
    assert not runner._artifact(archive.parent, "H", "canary_report").exists()
    log = protocol.RouteCC2bInfraContingencyLedger(tmp_path / "incidents.json", contingency_cap_gpu_h=.1)
    log.record_incident("H", archived_ledger_path=archive, failure_reason="Interrupted before publication")
    contingency = log.read()
    incident, = contingency["incidents"]
    assert incident["pre_reservation_validation_seconds"] == contingency["pre_reservation_validation_seconds"] == 20
    assert incident["pre_reservation_validation_gpu_h"] == pytest.approx(20 * 2 / 3600)

    def active(spent, *times):
        return dict(total_spent=spent, events=[dict(pre_reservation_validation_seconds=t) for t in times])

    # Hold active plus contingency spending at 7.88 while adding the interrupted validation.
    args = dict(a0_state=active(.38, 10, 15), h_state=active(3.55, 30), g_state=active(3.95, 46), world_size=2)
    budget = protocol.verify_c2b_campaign_budget(**args)
    assert budget["pre_reservation_validation_seconds"] == 101
    before = Decimal(budget["cumulative_with_residual_and_val_exact"])
    assert before == Decimal("47.232975175") + Decimal(101) / 1800
    args["h_state"]["total_spent"] = 3.45
    assert incident["gpu_hours"] == .1
    assert before + Decimal(20) / 1800 > Decimal("47.3000")
    with pytest.raises(ValueError, match="ceiling"):
        protocol.verify_c2b_campaign_budget(**args, contingency_state=contingency)


def test_incident_rejects_missing_validation_even_with_rehashed_archive(tmp_path, monkeypatch):
    archive = _failed_archive(tmp_path / "failed", "H", 180, monkeypatch, validation_seconds=20.0)
    state = json.loads(archive.read_bytes())
    del state["events"][0]["pre_reservation_validation_seconds"]
    del state["ledger_sha256"]
    training.write_json(archive, dict(state, ledger_sha256=neural_data._digest(state)))
    log = protocol.RouteCC2bInfraContingencyLedger(tmp_path / "incidents.json", contingency_cap_gpu_h=.1)
    with pytest.raises(ValueError):
        log.record_incident("H", archived_ledger_path=archive, failure_reason="Missing validation time")
    assert not log.read()["incidents"]


def test_interrupted_train_charges_both_archived_reservations(tmp_path):
    archive = protocol.RouteCC2bLedger(tmp_path / "failed" / "cell.json", cell="H", synthetic=True)
    with archive.stage("canary", **BINDING, pre_reservation_validation_seconds=1.25) as ticket:
        ticket["metadata"] = lambda pub: dict(HARDWARE, **protocol.c2b_repricing(
            pub["preliminary_gpu_hours"], 1., .3, .4, cell="H"))
    with pytest.raises(RuntimeError), archive.stage("train", **BINDING, pre_reservation_validation_seconds=20.):
        raise RuntimeError("Interrupted before checkpoint publication")
    log = protocol.RouteCC2bInfraContingencyLedger(tmp_path / "incidents.json", contingency_cap_gpu_h=.1)
    log.record_incident("H", archived_ledger_path=archive.path, failure_reason="Interrupted training")
    incident, = log.read()["incidents"]
    assert Decimal(incident["pre_reservation_validation_seconds_exact"]) == Decimal("21.25")
    assert incident["pre_reservation_validation_gpu_h"] == pytest.approx(21.25 * 2 / 3600)


def test_archived_cap_stop_debit_and_dual_card_ceiling():
    archived = Decimal("0.216908175")
    assert protocol.ARCHIVED_C2B_CAP_STOP_OUTER_WALL_SECONDS == Decimal("390.434715")
    assert protocol.ARCHIVED_C2B_CAP_STOP_GPU_H == Decimal("390.434715") / 1800 == archived
    args = dict(a0_state=dict(total_spent=.38), h_state=dict(total_spent=3.55), g_state=dict(total_spent=3.95),
                world_size=2)
    budget = protocol.verify_c2b_campaign_budget(**args)
    assert budget["archived_cap_stop_gpu_h_exact"] == "0.216908175"
    assert budget["active_plus_contingency_spent_exact"] == "7.88"
    assert budget["total_c2b_spent_exact"] == "8.096908175"
    assert budget["remaining_campaign_cap_gpu_h_exact"] == "0.003091825"
    assert budget["cumulative_with_residual_and_val_exact"] == "47.232975175"
    assert budget["remaining_ceiling_margin_gpu_h_exact"] == "0.067024825"
    assert protocol.verify_c2b_campaign_budget(**args, archived_cap_stop_gpu_h=archived) == budget
    for override in (0., .216908, Decimal("0.216908176")):
        with pytest.raises(ValueError, match="cap stop charge"):
            protocol.verify_c2b_campaign_budget(**args, archived_cap_stop_gpu_h=override)
    assert protocol.verify_c2b_campaign_budget(
        **args, pre_reservation_validation_seconds=120.644)["within_revised_ceiling"]
    with pytest.raises(ValueError, match="ceiling"):
        protocol.verify_c2b_campaign_budget(**args, pre_reservation_validation_seconds=120.646)


@pytest.mark.parametrize("size", (2, 4))
def test_campaign_budget_includes_contingency_and_allocation_overhead(size):
    args = dict(a0_state=dict(total_spent=.38), h_state=dict(total_spent=3.45), g_state=dict(total_spent=3.95),
                contingency_state=dict(total_gpu_h=.1, pre_reservation_validation_seconds=1), world_size=size)
    # Exactly exhaust both the active + contingency limit and residual-inclusive ceiling.
    seconds = Decimal("0.067024825") * 3600 / size - 1
    budget = protocol.verify_c2b_campaign_budget(**args, pre_reservation_validation_seconds=seconds)
    assert budget["within_campaign_cap"] and budget["within_revised_ceiling"]
    expected = dict(active_c2b_spent=7.78, contingency_spent=.1, active_plus_contingency_spent=7.88,
                    archived_cap_stop_gpu_h=.216908175, total_c2b_spent=8.096908175,
                    remaining_campaign_cap_gpu_h=.003091825, pre_reservation_validation_seconds=seconds + 1,
                    pre_reservation_validation_gpu_h=.067024825, cumulative_with_residual_and_val=47.30,
                    remaining_ceiling_margin_gpu_h=0)
    for field, value in expected.items():
        assert budget[field] == float(value)
        assert Decimal(budget[field + "_exact"]) == Decimal(str(value))
    for invalid in (seconds + Decimal("0.000001"), -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            protocol.verify_c2b_campaign_budget(**args, pre_reservation_validation_seconds=invalid)
    # At 7.880001 the combined charge still fits under 8.10. At 7.8831 it exceeds both caps.
    for spent in (3.450001, 3.4531):
        args["h_state"]["total_spent"] = spent
        with pytest.raises(ValueError, match="active campaign cap exceeded"):
            protocol.verify_c2b_campaign_budget(**args)


def test_cli_contract_and_clean_optimization():
    parser = runner._parser()
    args = ["--cell", "H", "--model", "model", "--datasets-dir", "banks", "--out-dir", "run"]
    for stage in STAGES:
        parsed = parser.parse_args([stage.replace("_", "-") + "-c2b", *args,
                                    "--source-adapter", "source", "--parent-ledger", "ledger",
                                    "--a0-ledger-path", "screens", "--contingency-ledger-path", "incidents"])
        assert parsed.a0_ledger_path.name == "screens" and parsed.contingency_ledger_path.name == "incidents"
        assert not getattr(parsed, "require_g1_pass", False)
    parsed = parser.parse_args(["eval-a0-c2b", *args, "--adapter", "model", "--phase", "pre_c2b"])
    assert parsed.a0_cap_gpu_h == .38 and parsed.expected_adapter_sha256 is None
    for command in (["canary-c2b", *args, "--source-adapter", "source", "--parent-ledger", "ledger"],
                    ["eval-a0-c2b", *args, "--adapter", "model", "--phase", "pre_c2b"]):
        with pytest.raises(SystemExit):
            parser.parse_args([*command, "--campaign-registry-dir", "override"])
    gates = ["evaluate-gates-c2b", "--diag-report", "diag", "--exec-report", "exec", "--post-a0-report", "post"]
    assert parser.parse_args(gates).allow_synthetic is False
    with pytest.raises(SystemExit):
        parser.parse_args([*gates, "--comparator-g-complete"])
    parsed = parser.parse_args([*gates, "--allow-synthetic", "--comparator-g-diag-report", "g-diag",
                                "--comparator-g-exec-report", "g-exec", "--comparator-g-post-a0-report", "g-post",
                                "--pre-a0-report", "pre", "--comparator-g-pre-a0-report", "g-pre"])
    assert parsed.allow_synthetic and parsed.comparator_g_pre_a0_report.name == "g-pre"
    with pytest.raises(FloatingPointError):
        runner._require_clean_updates(dict(completed_updates=1, updates_log=[dict(step=1, overflow_skips=1)]), 1)


@pytest.fixture(scope="module")
def vocabulary(certified, tokenizer):
    # The frozen rehearsal model interns prompts and uses the real actor boundaries.
    pieces = {0: "", 1: "", 15: "0", 16: "1", 1183: '["', **{v: k for k, v in p2.VERB_TOKEN_IDS.items()}}
    mapping = {i: i for i in (1183, 15, 16, *p2.VERB_TOKEN_IDS.values())}
    actions = {"": [], '["': [1183], "0": [15], "1": [16]}
    for cell in CELLS:
        for rows in certified.rows[cell].values():
            for turn in p2d._turns(rows):
                text = turn["action_text"]
                if text in actions:
                    continue
                actor = []
                for token in turn["actor_ids"][:-1]:
                    if token not in mapping:
                        index = len(mapping) + 100
                        assert index < 1183
                        mapping[token] = index
                        pieces[index] = tokenizer.decode([token])
                    actor.append(mapping[token])
                assert "".join(pieces[i] for i in actor) == text
                actions[text] = actor
    return actions, pieces


def _check_hardware(report, size):
    assert report["simulated"] and report["gpu_count"] == report["nvml_peak_bytes"] == report["nvml_peak_gb"] == 0
    assert report["world_size"] == size and neural_train._DEADLINE.get() is None
    assert report["dev_openings"] == report["rloo_updates"] == report["confirm_worlds_generated"] == 0


def test_launch_requires_pre_screen_and_enforces_stop_loss(tmp_path, certified, vocabulary, monkeypatch):
    parent, adapter, digest = _source(tmp_path / "prior", vocabulary, "H")
    out = tmp_path / "run"
    args = dict(cell="H", datasets_dir=certified.directory, out_dir=out, synthetic=True,
                parent_ledger=parent, source_adapter=adapter, bundle=_bundle(vocabulary, "H"))
    cert = sha256((certified.directory / FILENAME).read_bytes()).hexdigest()
    binding = dict(BINDING, cpu_certificate_sha256=cert, source_adapter_sha256=digest,
                   source_parent_ledger_sha256=sha256(parent.read_bytes()).hexdigest())
    archive = _failed_archive(tmp_path / "failed", "H", 180, monkeypatch, binding, validation_seconds=10000)
    monkeypatch.setattr(training, "world_size", lambda: 2)
    monkeypatch.setattr(training, "gather", lambda x: [x, x])
    monkeypatch.setattr(runner, "_checked_banks", lambda *a, **kw: ({}, certified.report, cert))
    with pytest.raises(ValueError, match="pre-C2b"):
        runner.run_c2b_stage("train", **args)
    log = protocol.RouteCC2bInfraContingencyLedger(out / "xpsr96_route_c_c2b_infra_contingency.json",
                                                   contingency_cap_gpu_h=.2)
    log.record_incident("H", archived_ledger_path=archive, failure_reason="Interrupted")
    with pytest.raises(ValueError, match="ceiling"):
        runner.run_c2b_stage("canary", **args)
    with pytest.raises(ValueError):
        runner.run_c2b_stage("canary", **args, contingency_ledger_path=tmp_path / "empty.json")
    assert not runner._artifact(out, "H", "gpu_hours").exists()
    checkpoint = out / "models" / "H_c2b" / "adapter.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    with pytest.raises((FileExistsError, ValueError), match="checkpoint"):
        runner.run_c2b_stage("canary", **args)


def test_production_rejects_campaign_registry_override(tmp_path):
    args = dict(cell="H", out_dir=tmp_path / "run", datasets_dir=tmp_path / "banks",
                campaign_registry_dir=tmp_path / "override", synthetic=False)
    with pytest.raises(ValueError, match="registry"):
        runner.run_c2b_stage("canary", parent_ledger="parent", source_adapter="source", **args)
    with pytest.raises(ValueError, match="registry"):
        runner.run_a0_c2b(phase="pre_c2b", adapter="source", **args)
    assert not args["campaign_registry_dir"].exists()


def test_fresh_directory_requires_an_authenticated_incident_and_allows_one_replacement(
        tmp_path, certified, vocabulary, monkeypatch):
    parent, source, _ = _source(tmp_path / "prior", vocabulary, "H")
    digest = sha256((certified.directory / FILENAME).read_bytes()).hexdigest()
    registry = tmp_path / "registry"
    first, second, third = (tmp_path / name for name in ("first", "second", "third"))
    args = dict(cell="H", datasets_dir=certified.directory, synthetic=True, campaign_registry_dir=registry,
                parent_ledger=parent, source_adapter=source, bundle=_bundle(vocabulary, "H"))
    monkeypatch.setattr(training, "world_size", lambda: 2)
    monkeypatch.setattr(training, "gather", lambda x: [x, x])
    monkeypatch.setattr(runner, "_checked_banks", lambda *a, **kw: ({}, certified.report, digest))

    def interrupt(*args):
        raise RuntimeError("Interrupted canary")

    def finish(bundle, banks, report, cert):
        report.update(train_proj_gpu_h=1., diag_eval_proj_gpu_h=.3, exec_eval_proj_gpu_h=.4, overflow_skips=0)

    monkeypatch.setattr(runner, "_canary_c2b", interrupt)
    with pytest.raises(RuntimeError, match="Interrupted canary"):
        runner.run_c2b_stage("canary", out_dir=first, **args)
    archive = runner._artifact(first, "H", "gpu_hours")
    failed = protocol.RouteCC2bLedger(archive, cell="H", synthetic=True).read()
    assert failed["events"][0]["status"] == "failed"
    assert failed["events"][0]["pre_reservation_validation_seconds"] > 0
    monkeypatch.setattr(runner, "_canary_c2b", finish)
    with pytest.raises(ValueError, match="attempt|checkpoint"):
        runner.run_c2b_stage("canary", out_dir=second, **args)
    assert not runner._artifact(second, "H", "gpu_hours").exists()

    log = protocol.RouteCC2bInfraContingencyLedger(first / runner._CONTINGENCY_LEDGER, contingency_cap_gpu_h=.2)
    log.record_incident("H", archived_ledger_path=archive, failure_reason="Interrupted canary")
    for override in (dict(a0_ledger_path=second / runner._A0_LEDGER),
                     dict(contingency_ledger_path=second / runner._CONTINGENCY_LEDGER)):
        with pytest.raises(ValueError):
            runner.run_c2b_stage("canary", out_dir=second, **args, **override)
    replacement = runner.run_c2b_stage("canary", out_dir=second, **args)
    assert replacement["repricing_passed"] and replacement["ledger_id"] != failed["ledger_id"]
    assert replacement["archived_ledger_sha256"] == sha256(archive.read_bytes()).hexdigest()
    state = json.loads((registry / f"campaign_{digest}.json").read_bytes())
    assert Path(state["a0_ledger_path"]) == first / runner._A0_LEDGER
    assert Path(state["contingency_ledger_path"]) == log.path
    cell = state["cells"]["H"]
    assert Path(cell["cell_ledger_path"]) == runner._artifact(second, "H", "gpu_hours")
    assert cell["ledger_id"] == replacement["ledger_id"] and cell["checkpoint_completed"] is False
    assert cell["archived_ledger_ids"] == [failed["ledger_id"]]
    with pytest.raises(ValueError, match="attempt|checkpoint|replacement"):
        runner.run_c2b_stage("canary", out_dir=third, **args)
    assert not runner._artifact(third, "H", "gpu_hours").exists()
    # A corrupt or deleted registry must not acquire a fresh campaign identity.
    record = registry / f"campaign_{digest}.json"
    training.write_json(record, dict(registry_sha256=neural_data._digest({})))
    with pytest.raises(ValueError, match="registry"):
        runner.run_c2b_stage("canary", out_dir=third, **args)
    record.unlink()
    with pytest.raises(ValueError):
        runner.run_c2b_stage("canary", out_dir=third, **args)
    assert not runner._artifact(third, "H", "gpu_hours").exists()


def _campaign_worker(rank, root, size, directory, vocabulary, sources, missed_prompts):
    with _gloo_group(rank, root, size), pytest.MonkeyPatch.context() as patch:
        _guard_population(patch)
        assert torch.distributed.get_backend() == "gloo"
        out = root / "run"

        def screen(phase, checkpoint, expected):
            bundle = _bundle(vocabulary, cell)
            # The comparator completes every evaluation but misses the QQTT threshold.
            failing = cell == "G" and phase == "post_c2b"
            if failing:
                bundle.model.stop.update(missed_prompts)
            report = runner.run_a0_c2b(phase=phase, adapter=checkpoint, bundle=bundle,
                                       expected_adapter_sha256=expected, **args)
            _check_hardware(report, size)
            assert report["a0_screen"]["passed"] is (not failing) and report["integrity_errors"] == 0
            for name, n in (("discovery", 288), ("settlement", 192)):
                bank = report[name]
                misses = 3 if name == "discovery" and failing else 0
                assert bank["prompts"] == n and bank["deliveries"] == bank["exact_command_count"] == n - misses
                boot = bank["parent_bootstrap"]
                assert boot["parents"] == 48 and boot["bootstrap_resamples"] == 10000 and boot["seed"] == 0
                if misses:
                    assert bank["by_pattern"]["QQTT"]["exact_command_count"] == 45
                else:
                    assert boot["metrics"]["syntax_valid_rate"]["ci95"] == [1., 1.]
            assert report["settlement"]["paired_both_correct_count"] == 96
            assert report["settlement"]["exact_full_9_check_rate"] == 1.
            training.barrier()
            return report["adapter_sha256"]

        for cell in CELLS:
            parent, adapter, digest = sources[cell]
            args = dict(cell=cell, datasets_dir=directory, out_dir=out, synthetic=True,
                        campaign_registry_dir=root / "registry")
            assert screen("pre_c2b", adapter, digest) == digest
            for stage in STAGES:
                bundle = _bundle(vocabulary, cell)
                report = runner.run_c2b_stage(stage, parent_ledger=parent, source_adapter=adapter, bundle=bundle, **args)
                _check_hardware(report, size)
                assert report["adapter_sha256"] == training.weights_sha256(bundle.trainable)
                if stage == "canary":
                    assert report["repricing_passed"] and report["adapter_sha256"] == digest
                elif stage == "train":
                    assert report["completed_updates"] == 384 and report["rows_seen"] == 12288
                    assert report["overflow_skips"] == 0 and report["adapter_sha256"] != digest
                    trained = report["adapter_sha256"]
                else:
                    assert report["adapter_sha256"] == trained and report["c2_g1"]["passed"]
                training.barrier()
            assert report["c2_g2"]["passed"] and report["paid_d2_stress"]["first_attempt_canonical_ast_exact_count"] == 128
            for name in ("standard_exec", "reordered_exec"):
                scores = report[name]
                assert scores["ordinary_discovery_lifts"] == 48 and scores["ordinary_deliveries"] == 192
                assert scores["ordinary_eligible_rebind_opportunities"] == 6
                assert scores["ordinary_delivered_rebind_reuse_of_eligible_count"] == 6
                exact = (192 - Fraction(scores["ordinary_raw_cost_exact"]) / 4) / 24
                assert Fraction(scores["ordinary_mean_utility_exact"]) == exact
                assert scores["ordinary_mean_utility"] == float(exact) > 7.
            assert screen("post_c2b", out / "models" / f"{cell}_c2b", None) == trained


def _reports(out, cell):
    return dict(diag_report=runner._artifact(out, cell, "diag_gate_receipt"),
                exec_report=runner._artifact(out, cell, "eval_report"),
                pre_a0_report=runner._artifact(out, cell, "a0_pre_c2b_report"),
                post_a0_report=runner._artifact(out, cell, "a0_post_c2b_report"))


@pytest.fixture(scope="module", params=(2, 4))
def rehearsal(request, tmp_path_factory, certified, vocabulary):
    size = request.param
    root = tmp_path_factory.mktemp(f"campaign-{size}")
    sources = {c: _source(root / "prior" / c, vocabulary, c) for c in CELLS}
    # Both cells restore the same parent ledger and their own original SFT weights.
    parent = root / "prior" / "xpsr96_route_b_gpu_hours.json"
    combined = json.loads(sources["H"][0].read_bytes())
    combined["events"].extend(json.loads(sources["G"][0].read_bytes())["events"])
    training.write_json(parent, combined)
    sources = {c: (parent, path, digest) for c, (_, path, digest) in sources.items()}
    prior = {path: sha256(path.read_bytes()).digest() for source in sources.values() for path in source[:2]}
    out = root / "run"
    if size == 2:
        binding = dict(world_size=size, source_adapter_sha256=sources["H"][2],
                       source_parent_ledger_sha256=sha256(parent.read_bytes()).hexdigest(),
                       cpu_certificate_sha256=sha256((certified.directory / FILENAME).read_bytes()).hexdigest())
        with pytest.MonkeyPatch.context() as patch:
            archive = _failed_archive(root / "interrupted", "H", 180, patch, binding, validation_seconds=3)
        log = protocol.RouteCC2bInfraContingencyLedger(out / "xpsr96_route_c_c2b_infra_contingency.json",
                                                       contingency_cap_gpu_h=.1)
        log.record_incident("H", archived_ledger_path=archive, failure_reason="Interrupted canary")
    prompts = Counter(r["prompt_text"] for r in certified.rows["G"]["val_a0_discovery"]
                      if r["scope_order_pattern"] == "QQTT")
    misses = [prompt for prompt, count in prompts.items() if count == 1][:3]
    assert len(misses) == 3
    torch.multiprocessing.spawn(_campaign_worker, nprocs=size,
                                args=(root, size, certified.directory, vocabulary, sources, misses))
    assert all(sha256(path.read_bytes()).digest() == digest for path, digest in prior.items())
    ledgers = {c: protocol.RouteCC2bLedger(runner._artifact(out, c, "gpu_hours"), cell=c, synthetic=True)
               for c in CELLS}
    a0 = protocol.RouteCC2bA0Ledger(out / "xpsr96_route_c_c2b_a0_gpu_hours.json", synthetic=True)
    paths = _reports(out, "H")
    paths.update({"comparator_g_" + k: v for k, v in _reports(out, "G").items()})
    return SimpleNamespace(size=size, out=out, ledgers=ledgers, a0=a0, paths=paths, sources=sources)


def test_distributed_campaign_and_authenticated_gates(rehearsal):
    r = rehearsal
    screen = r.a0.read()
    assert [(e["cell"], e["phase"]) for e in screen["events"]] == list(product(CELLS, protocol.A0_PHASES))
    events = list(screen["events"])
    reports = list(r.paths.values())
    for cell in CELLS:
        state = r.ledgers[cell].verify_no_overruns()
        assert tuple(e["stage"] for e in state["events"]) == STAGES
        events.extend(state["events"])
        reports.extend((runner._artifact(r.out, cell, "canary_report"),
                        r.out / "models" / f"{cell}_c2b" / "xpsr96_adapter.json"))
    assert len(reports) == len(events) == 12
    for event in events:
        assert event["status"] == "completed" and event["world_size"] == r.size
        assert event["gpu_hours"] == pytest.approx(event["wall_seconds"] * r.size / 3600)
        assert event["metadata"]["nvml_peak_bytes"] == event["metadata"]["nvml_peak_gb"] == 0
        assert event["pre_reservation_validation_seconds"] == event["metadata"]["pre_reservation_validation_seconds"]
    seconds = Decimal(3 if r.size == 2 else 0)
    for path in reports:
        saved = json.loads(path.read_bytes())
        assert saved["nvml_peak_bytes"] == 0 and saved["nvml_peak_gb"] == 0.
        seconds += Decimal(str(saved["pre_reservation_validation_seconds"]))
    with pytest.raises(ValueError, match="Refusing to issue a production C2b verdict"):
        runner.evaluate_saved_gates(**r.paths)
    with pytest.raises(ValueError, match="G comparator"):
        runner.evaluate_saved_gates(**_reports(r.out, "H"), allow_synthetic=True)
    comparator = runner.evaluate_saved_gates(**_reports(r.out, "G"), allow_synthetic=True)
    assert not comparator["passed"] and not comparator["checks"]["post_a0_passed"]
    # Test automatic pre-screen path discovery as well as explicitly supplied paths.
    paths = {k: v for k, v in r.paths.items() if r.size == 2 or not k.endswith("pre_a0_report")}
    gate = runner.evaluate_saved_gates(**paths, allow_synthetic=True)
    assert gate["passed"] and gate["checks"]["comparator_integrity"] is True
    assert gate["synthetic"] is True and gate["production_authorized"] is False
    budget = gate["budget"]
    assert budget["within_campaign_cap"] and budget["within_revised_ceiling"]
    assert budget["active_c2b_spent"] == pytest.approx(sum(e["gpu_hours"] for e in events))
    assert budget["contingency_spent"] == (.1 if r.size == 2 else 0)
    assert budget["archived_cap_stop_gpu_h_exact"] == "0.216908175"
    active = Decimal(budget["active_c2b_spent_exact"]) + Decimal(budget["contingency_spent_exact"])
    assert Decimal(budget["active_plus_contingency_spent_exact"]) == active
    assert Decimal(budget["total_c2b_spent_exact"]) == active + Decimal("0.216908175")
    assert budget["total_c2b_spent"] == float(active + Decimal("0.216908175"))
    assert budget["pre_reservation_validation_gpu_h"] == pytest.approx(float(seconds * r.size / 3600))


def test_second_output_directory_cannot_restart_completed_campaign(rehearsal, certified, vocabulary,
                                                                    tmp_path, monkeypatch):
    r = rehearsal
    parent, source, _ = r.sources["H"]
    digest = sha256((certified.directory / FILENAME).read_bytes()).hexdigest()
    monkeypatch.setattr(training, "world_size", lambda: r.size)
    monkeypatch.setattr(training, "gather", lambda x: [x] * r.size)
    monkeypatch.setattr(runner, "_checked_banks", lambda *a, **kw: ({}, certified.report, digest))
    registry = r.out.parent / "registry"
    state = json.loads((registry / f"campaign_{digest}.json").read_bytes())
    for cell in CELLS:
        assert state["cells"][cell]["checkpoint_completed"] is True
        assert state["cells"][cell]["ledger_id"] == r.ledgers[cell].read()["ledger_id"]
    args = dict(cell="H", datasets_dir=certified.directory, out_dir=tmp_path, synthetic=True,
                campaign_registry_dir=registry, bundle=_bundle(vocabulary, "H"))
    with pytest.raises(ValueError, match="attempt|checkpoint"):
        runner.run_c2b_stage("canary", parent_ledger=parent, source_adapter=source, **args)
    original = r.a0.path.read_bytes()
    for phase, adapter in (("pre_c2b", source), ("post_c2b", r.out / "models" / "H_c2b")):
        with pytest.raises(ValueError, match="Duplicate|slot"):
            runner.run_a0_c2b(phase=phase, adapter=adapter, **args)
    assert r.a0.path.read_bytes() == original
    assert not runner._artifact(tmp_path, "H", "gpu_hours").exists()
    assert not (tmp_path / runner._A0_LEDGER).exists()


@contextmanager
def _restore_files(*paths):
    originals = {path: path.read_bytes() for path in paths}
    try:
        yield
    finally:
        for path, raw in originals.items():
            path.write_bytes(raw)


def _replace_signed_report(path, body, ledger, key_path):
    # Keep the outer synthetic signature and final ledger digest valid. Only
    # independently reducing the saved predictions or trajectories exposes the edit.
    body = {k: v for k, v in body.items() if k not in ("receipt_sha256", "hmac_sha256")}
    signed = protocol.sign_c2b_diag_receipt(body, key_path)
    training.write_json(path, signed)
    state = ledger.read()
    state["events"][-1]["metadata"]["report_sha256"] = sha256(path.read_bytes()).hexdigest()
    state.pop("ledger_sha256")
    training.write_json(ledger.path, dict(state, ledger_sha256=neural_data._digest(state)))
    ledger.read()


def test_saved_gates_require_both_pre_screens_and_complete_comparator(rehearsal):
    r = rehearsal
    for cell in CELLS:
        with _restore_files(r.a0.path):
            state = r.a0.read()
            state["events"] = [e for e in state["events"] if (e["cell"], e["phase"]) != (cell, "pre_c2b")]
            training.write_json(r.a0.path, state)
            with pytest.raises(ValueError):
                runner.evaluate_saved_gates(**r.paths, allow_synthetic=True)
    for key in ("comparator_g_diag_report", "comparator_g_exec_report", "comparator_g_post_a0_report"):
        with pytest.raises(ValueError):
            runner.evaluate_saved_gates(**{k: v for k, v in r.paths.items() if k != key}, allow_synthetic=True)
    path = r.paths["comparator_g_diag_report"]
    with _restore_files(path):
        receipt = json.loads(path.read_bytes())
        receipt["c2_g1"]["passed"] = False
        training.write_json(path, receipt)
        with pytest.raises(ValueError):
            runner.evaluate_saved_gates(**r.paths, allow_synthetic=True)


def test_saved_gates_reject_validation_time_inconsistent_with_signed_report(rehearsal):
    ledger = rehearsal.ledgers["G"]
    with _restore_files(ledger.path):
        state = ledger.read()
        event = state["events"][-1]
        event["pre_reservation_validation_seconds"] += 1
        event["metadata"]["pre_reservation_validation_seconds"] = event["pre_reservation_validation_seconds"]
        del state["ledger_sha256"]
        training.write_json(ledger.path, dict(state, ledger_sha256=neural_data._digest(state)))
        assert ledger.read()["events"][-1] == event
        with pytest.raises(ValueError, match="stage report differs"):
            runner.evaluate_saved_gates(**_reports(rehearsal.out, "G"), allow_synthetic=True)


def test_saved_gates_replay_signed_summaries_and_verify_shards(rehearsal):
    r = rehearsal
    ledger = r.ledgers["G"]
    paths = _reports(r.out, "G")
    post, execution = paths["post_a0_report"], paths["exec_report"]
    with _restore_files(post, r.a0.path):
        changed = json.loads(post.read_bytes())
        changed["settlement"]["deliveries"] -= 1
        _replace_signed_report(post, changed, r.a0, ledger.key_path)
        with pytest.raises(ValueError, match="A0 summary"):
            runner.evaluate_saved_gates(**paths, allow_synthetic=True)

    ordinary = runner._artifact(r.out, "G", "exec_std_ordinary_shard")
    with _restore_files(ordinary, execution, ledger.path):
        shard = json.loads(ordinary.read_bytes())
        changed = json.loads(execution.read_bytes())
        exact = Fraction(shard["ordinary_mean_utility_exact"]) + Fraction(1, 96)
        for target in (shard, changed["standard_exec"]):
            target.update(ordinary_mean_utility=float(exact), ordinary_mean_utility_exact=str(exact))
        training.write_json(ordinary, shard)
        changed["file_sha256s"][ordinary.name] = sha256(ordinary.read_bytes()).hexdigest()
        _replace_signed_report(execution, changed, ledger, ledger.key_path)
        with pytest.raises(ValueError, match="ordinary shard summary"):
            runner.evaluate_saved_gates(**paths, allow_synthetic=True)

    for name in ("exec_paid_d2_stress_shard", "recovery_probes_eval"):
        shard = runner._artifact(r.out, "G", name)
        with _restore_files(shard):
            shard.write_bytes(shard.read_bytes() + b"\n")
            with pytest.raises(ValueError):
                runner.evaluate_saved_gates(**paths, allow_synthetic=True)


def test_signed_diagnostic_nvml_must_match_settlement(rehearsal):
    r = rehearsal
    ledger = r.ledgers["G"]
    state = ledger.read()
    metadata = state["events"][2]["metadata"]
    ticket = dict(ledger_id=state["ledger_id"], diag_eval_metadata=metadata,
                  train_metadata=state["events"][1]["metadata"])
    binding = dict(cell="G", world_size=r.size, synthetic=True)
    ledger._verify_gate_receipt(state)
    runner._read_diagnostics(r.out, ticket, binding)
    marker = ledger.marker_paths["exec_eval"]
    with _restore_files(ledger.receipt_path, ledger.path, marker):
        body = json.loads(ledger.receipt_path.read_bytes())
        for k in ("receipt_sha256", "hmac_sha256"):
            body.pop(k)
        # Both values agree with each other and the HMAC, but differ from the settled peak.
        signed = protocol.sign_c2b_diag_receipt(dict(body, **HARDWARE), ledger.key_path)
        training.write_json(ledger.receipt_path, signed)
        metadata["diag_gate_receipt_sha256"] = sha256(ledger.receipt_path.read_bytes()).hexdigest()
        with pytest.raises(ValueError, match="NVML"):
            ledger._verify_gate_receipt(state)
        with pytest.raises(ValueError, match="NVML"):
            runner._read_diagnostics(r.out, ticket, binding)
        # Rebuild the surrounding synthetic ledger to isolate the hardware check
        # in saved evaluation from failures in the earlier file digest checks.
        state.pop("ledger_sha256")
        training.write_json(ledger.path, dict(state, ledger_sha256=neural_data._digest(state)))
        fields = {k: state[k] for k in frozen._BINDINGS}
        training.write_json(marker, ledger._marker("exec_eval", state["ledger_id"], fields, state["events"]))
        ledger.read()
        with pytest.raises(ValueError, match="NVML"):
            runner.evaluate_saved_gates(**_reports(r.out, "G"), allow_synthetic=True)
