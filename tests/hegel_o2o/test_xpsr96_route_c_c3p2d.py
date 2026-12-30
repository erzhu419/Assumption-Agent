"""C3-P2d TRAIN-only copy, complementary pairing and four-rank campaign tests."""

from collections import Counter, defaultdict
from copy import deepcopy
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import fmean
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
    route_c_p2d_data as data, route_c_p2d_protocol as protocol, route_c_p2d_runner as runner,
)


PREFIX = "xpsr96_route_c_c3p2d_"
CERT = PREFIX + "cpu_certificate.json"
PLAN = "d159d4d10ceecda4fcdbf4a277c79e1be753deed7950be527d76eb13f1803688"
ORIGINS = "37c0a6df7054488cc6b209cf069d23c4d8d72e5d96cd0bb7652bb854ff518209"
STAGES = ("canary", "train", "diag_eval", "exec_eval")
CUBES = ("train_ref", "standard_val", "reordered_val")
DIAGNOSTICS = (*CUBES, "recovery_probes")
MARGINS = ("copy_t_margin", "copy_q_margin", "selected_bit_margin")
DIGITS = {"0": 15, "1": 16}
VERBS = dict(W=54, R=49, O=46, L=43, S=50, A=32)
MODULES = (original, p2, p2_runner, p2b, p2b_runner, curriculum, p2c, p2c_runner, data, protocol, runner)


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _guard_dev(patch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected population access")

    for module in (families, neural_data, neural_eval, neural_train, route_b_data, route_b_runner,
                   route_c_data, route_c_runner, *MODULES):
        patch.setattr(module, "generate_xpsr96_worlds", forbidden, raising=False)


def test_syntax_only_parser_preserves_inconsistent_fields_and_wire():
    # Wrong selected bit, identical IDs and an unrelated R target are all syntax-valid.
    line = "CHECK T0Q1 Q0 82 ? V 82 A Z"
    command = '["R","T",1]'
    parse = data.parse_c3p2d_action
    raw = line + "\n" + command
    record = parse(raw, require_check=True)
    seven = ("Q0", "82", "?", "V", "82", "A", "Z")
    assert record["syntax_valid"] and record["check_required"] and record["check_present"]
    assert record["check_syntax_valid"] and record["check_line"] == line
    assert record["copy_bits"] == ("0", "1") and record["operands"] == seven
    assert record["full_operands"] == ("0", "1", *seven) and record["wire"] == ["R", "T", 1]
    prefix = parse(line + '\n["', require_check=True)
    assert prefix["check_syntax_valid"] and prefix["full_operands"] == record["full_operands"]
    assert prefix["wire"] is None and not prefix["syntax_valid"]
    assert not parse(raw, require_check=False)["syntax_valid"]
    assert not parse(command, require_check=True)["syntax_valid"]
    bare = parse(command, require_check=False)
    assert bare["syntax_valid"] and bare["wire"] == record["wire"] and not bare["check_present"]
    assert bare["operands"] is bare["copy_bits"] is bare["full_operands"] is None
    assert not parse(raw + "\n" + command, require_check=True)["syntax_valid"]

    score = data.score_p2d_check_operands
    bits = record["copy_bits"]
    perfect = score(bits, bits, seven, seven)
    assert perfect["exact_full_tuple"] and perfect["copy_exact"] and all(perfect["field_correct"].values())
    miss = score(("0", "0"), bits, list(seven), seven)
    assert miss["copy_t_correct"] and not miss["copy_q_correct"]
    assert miss["exact_operand_tuple"] and not miss["exact_full_tuple"] and not miss["copy_exact"]
    other = score(bits, bits, [*seven[:-1], "B"], seven)
    assert other["copy_exact"] and not other["exact_full_tuple"]
    assert other["field_correct"] == {k: k != "live_b" for k in original.CHECK_FIELDS}
    empty = score(None, bits, None, seven)
    assert not empty["copy_exact"] and not empty["exact_full_tuple"] and not any(empty["field_correct"].values())


@pytest.mark.parametrize("line", [
    "", "CHECK T0 90 B B 61 D E", "CHECK T0 Q1 T0 90 B B 61 D E", "CHECK Q0T1 T0 90 B B 61 D E",
    "CHECK T2Q0 T0 90 B B 61 D E", "CHECK T1Q2 T0 90 B B 61 D E", "CHECK T0Q1 S0 90 B B 61 D E",
    "CHECK T0Q1 T2 90 B B 61 D E", "CHECK T1Q1 T1 9 B B 61 D E", "CHECK T1Q1 T1 90 B ? 61 D E",
    " CHECK T1Q1 T1 90 B B 61 D E", "CHECK T1Q1  T1 90 B B 61 D E", "CHECK T1Q1 T1 90 B B 61 D E\r",
])
def test_malformed_prefix_cannot_authorize_a_valid_command(line):
    parsed = data.parse_c3p2d_action(line + '\n["S"]', require_check=True)
    assert not parsed["syntax_valid"] and not parsed["check_syntax_valid"]
    assert parsed["wire"] is parsed["copy_bits"] is parsed["operands"] is parsed["full_operands"] is None


def _turns(rows):
    for row in rows:
        yield row
        yield from row.get("continuation", ())


@pytest.fixture(scope="module")
def certified(tmp_path_factory):
    directory = tmp_path_factory.mktemp("c3p2d")
    model = Path(os.getenv("XPSR96_TOKENIZER_DIR") or Path.home() / ".cache" / "xpsr96_pinned_qwen_tok")
    published = directory / "published.json"
    load = original.load_c3p2_datasets
    source = SimpleNamespace()

    def capture(datasets_dir, certificate):
        banks = load(datasets_dir, certificate)
        source.frozen = {}
        for name, digest in p2c.FROZEN_P2_EVAL_DATASET_SHA256S.items():
            assert banks[name]["dataset_sha256"] == digest
            source.frozen[name] = [
                (r["prompt_text"], r["action_text"].split("\n")[-1], len(r["actor_ids"]))
                for r in _turns(banks[name]["rows"])]
        source.epoch0 = banks["train_epoch0"]["rows"]
        return banks

    with pytest.MonkeyPatch.context() as patch:
        _guard_dev(patch)
        patch.setattr(original, "load_c3p2_datasets", capture)
        data.certify_route_c_c3p2d_cpu(model, out_path=published, datasets_dir=directory)
        assert published.read_bytes() == (directory / CERT).read_bytes()
        cert = json.loads(published.read_bytes())
        banks = data.load_c3p2d_datasets(directory, cert)
    rows = {name: bank["rows"] for name, bank in banks.items()}
    paired = data.make_c3p2d_paired_batches(rows["train_epoch0"], rows["train_epoch1"])
    return SimpleNamespace(directory=directory, report=cert, banks=banks, rows=rows, paired=paired,
                           source=source, tokenizer=neural_protocol.load_xpsr_tokenizer(model))


def test_executor_strips_syntax_without_repairing_or_consulting_operands(certified, monkeypatch):
    bank = certified.banks["val_exec_subset"]
    row = next(r for r in bank["rows"] if r["mode"] == "pin_orbit" and r["verb"] == "R")
    worlds = runner._execution_worlds(bank)
    prompt = row["prompt_text"]
    line, wire = row["action_text"].split("\n")
    wrong_bit = str(1 - int(line[7]))
    wrong_scope = "Q" if row["scope"] == "T" else "T"
    wrong = line[:7] + wrong_bit + line[8:11] + wrong_scope + line[12:]

    def forbidden(*args, **kwargs):
        pytest.fail("Operand semantics must wait until the trajectory closes")

    monkeypatch.setattr(runner, "extract_p2d_check_operands", forbidden)
    monkeypatch.setattr(runner, "score_p2d_check_operands", forbidden)
    for prefix, stop, valid in ((wrong, "eos", True), (wrong, "max_new_tokens", False),
                                (wrong.replace("CHECK T", "CHECK X"), "eos", False)):
        session = runner._start_session(row, worlds)
        replay = deepcopy(session.env)
        response = SimpleNamespace(text=prefix + "\n" + wire, stop_reason=stop)
        counts = Counter()
        record, operands = runner._apply_turn_c3p2d(session, replay, prompt, response, counts, constrained=False)
        assert record["raw_text"] == response.text and record["accepted"] is valid
        assert session.emitted_commands[-1]["raw_text"] == (wire if valid else "")
        assert record["wire"] == (json.loads(wire) if valid else None)
        if valid:
            assert record["copy_bits"][0] == wrong_bit and operands[0][0] == wrong_scope
        assert counts["integrity_errors"] == counts["host_operand_interventions"] == 0


def test_certified_eval_prompts_and_commands_are_frozen(certified):
    cert = certified.report
    assert cert["passed"] and cert["protocol"] == protocol.ROUTE_C_C3P2D_PROTOCOL == PREFIX + "v1"
    assert cert["dev_openings"] == cert["rloo_updates"] == cert["custody"]["dev_openings"] == 0
    assert cert["custody"]["passed"] and not any(cert["custody"]["overlap"].values())
    assert cert["source_adapter_sha256"] == p2.SOURCE_ADAPTER_SHA256
    assert cert["source_parent_ledger_sha256"] == p2.SOURCE_PARENT_LEDGER_SHA256
    assert cert["implementation_files_sha256"] == protocol.current_p2d_implementation_files_sha256() == {
        Path(m.__file__).name: _sha(Path(m.__file__)) for m in MODULES}
    assert len(cert["implementation_files_sha256"]) == 11
    assert cert["tokenizer"]["pinned"] and cert["tokenizer"]["assets_verified"]
    assert cert["tokenizer"]["asset_sha256"] == neural_protocol.PINNED_QWEN3_4B_ASSET_SHA256
    assert cert["frozen_p2_cpu_certificate_sha256"] == _sha(curriculum._PUBLISHED_P2_CERTIFICATE)
    assert cert["frozen_p2_cpu_certificate_sha256"] == protocol.FROZEN_P2_CPU_CERTIFICATE_SHA256
    assert cert["source_p2_eval_dataset_sha256s"] == p2c.FROZEN_P2_EVAL_DATASET_SHA256S
    assert set(cert["source_p2_eval_prompt_sha256s"]) == set(certified.source.frozen)
    assert len(certified.source.frozen) == 5
    for name, frozen in certified.source.frozen.items():
        assert cert["source_p2_eval_prompt_sha256s"][name] == neural_data._digest([p for p, _, _ in frozen])
        for r, (prompt, command, length) in zip(_turns(certified.rows[name]), frozen, strict=True):
            assert r["prompt_text"] == prompt and r["action_text"].split("\n")[-1] == command
            assert len(r["actor_ids"]) == length + 4 * r["check_required"]
    assert {k: len(v) for k, v in certified.rows.items()} == original.DATASET_SIZES
    assert cert["preflight"]["passed"]
    for k in ("conflicts", "train_val_prompt_overlap", "prompt_overflows", "action_overflows"):
        assert cert["preflight"][k] == 0


def test_pinned_actor_partition_and_supervision_totals(certified):
    cert = certified.report
    assert data.P2D_CHECK_FIELDS == ("copy_t", "copy_q", *original.CHECK_FIELDS)
    assert data.P2D_SIX_FIELDS == original.CHECK_FIELDS[1:]
    assert cert["digit_token_ids"] == DIGITS and cert["verb_token_ids"] == VERBS
    longest = fastest = tokens = 0
    prompts = {True: set(), False: set()}
    for name, bank in certified.banks.items():
        assert bank["protocol"] == cert["protocol"]
        assert bank["split"] == ("xpsr_train_b1b" if name.startswith("train") else "xpsr_train_c3p1_val")
        if name.startswith("train_epoch"):
            tokens += sum(len(r["actor_ids"]) for r in bank["rows"])
        for r in _turns(bank["rows"]):
            prompt = r["prompt_text"]
            prompts[name.startswith("train")].add(prompt)
            ids = r["actor_ids"]
            d = r["decision_token_index"]
            longest = max(longest, len(ids))
            assert ids[d - 1:d + 1] == [1183, VERBS[r["verb"]]]
            assert ids[-1] == certified.tokenizer.eos_token_id
            required = original.requires_check_prefix(prompt)
            assert r["check_required"] is required
            fields = r["check_field_indices"]
            seen = [d, *r["wrapper_indices"], *r["wire_indices"]]
            if required:
                fastest = max(fastest, d + 1)
                assert set(fields) == set(data.P2D_CHECK_FIELDS)
                assert len(fields["scope_bound"]) == 2
                view = memory.decode_prompt(prompt)
                expected = [str(view["bound"][s]) for s in "TQ"]
                assert r["copy_bits"] == expected
                assert r["full_operands"] == expected + list(original.extract_check_operands(prompt, "hegel"))
                assert r["full_operands"] == list(data.extract_p2d_check_operands(prompt, "hegel"))
                for field, digit in zip(("copy_t", "copy_q"), expected, strict=True):
                    i, = fields[field]
                    assert ids[i] == DIGITS[digit] and i - 1 in r["wrapper_indices"]
                for span in fields.values():
                    seen.extend(span)
            else:
                assert not fields and not r["wrapper_indices"] and r["action_text"].startswith('["')
            assert sorted(seen) == list(range(len(ids)))
    assert prompts[True].isdisjoint(prompts[False])
    assert longest == cert["max_action_tokens"] == 93
    assert fastest == cert["max_check_plus_verb_tokens"] == 20
    assert fastest + 4 == cert["fast_max_new_tokens"] == protocol.EXPECTED_P2D_FAST_MAX_NEW_TOKENS == 24
    assert tokens == cert["total_supervised_actor_tokens"] == protocol.EXPECTED_P2D_SUPERVISED_ACTOR_TOKENS == 380622


@pytest.mark.parametrize("field,start", [("copy_t", 7), ("copy_q", 9)])
def test_copy_cannot_absorb_a_literal_wrapper_token(certified, field, start):
    row = next(r for r in certified.rows["train_epoch0"] if r["check_required"])
    tokenizer, text = certified.tokenizer, row["action_text"]
    span = data.annotate_c3p2d_token_spans(tokenizer, text, True)
    i, = span["check_field_indices"][field]
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    assert tuple(offsets[i]) == (start, start + 1)
    assert text[slice(*offsets[i - 1])] == (" T" if field == "copy_t" else "Q")

    class Merged:
        eos_token_id = tokenizer.eos_token_id

        def encode(self, text, **kwargs):
            ids = tokenizer.encode(text, **kwargs)
            return ids[:i - 1] + ids[i:]

        def __call__(self, text, **kwargs):
            out = tokenizer(text, **kwargs)
            spans = out["offset_mapping"]
            return dict(input_ids=self.encode(text, add_special_tokens=False),
                        offset_mapping=[*spans[:i - 1], (spans[i - 1][0], spans[i][1]), *spans[i + 1:]])

    with pytest.raises(ValueError):
        data.annotate_c3p2d_token_spans(Merged(), text, True)


def test_original_multiset_and_paired_provenance(certified):
    cert = certified.report
    epochs = [curriculum.make_c3p2c_epoch_batches(certified.rows[f"train_epoch{e}"], e) for e in (0, 1)]
    assert cert["plan_sha256"] == PLAN == protocol.EXPECTED_P2C_PLAN_SHA256
    balance = curriculum.audit_c3p2c_loss_weighted_balance(*epochs)
    assert balance == cert["loss_weighted_balance"] and len(balance["rates"]) == 16
    assert all(rate["exact"] == "1/2" for group in balance["rates"].values() for rate in group.values())
    original_batches = epochs[0] + epochs[1]
    flat = [r for b in original_batches for r in b]
    indices = data.paired_p2d_origin_indices(original_batches)
    assert len(indices) == 256 and sorted(i for b in indices for i in b) == list(range(8192))
    assert sha256(json.dumps(indices, separators=(",", ":")).encode()).hexdigest() == ORIGINS
    assert cert["origin_indices_sha256"] == ORIGINS == protocol.EXPECTED_P2D_ORIGIN_INDICES_SHA256
    order = []
    for step, (batch, positions) in enumerate(zip(certified.paired, indices, strict=True)):
        assert len(batch) == 32
        for row, j in zip(batch, positions, strict=True):
            assert row["source_epoch"] == flat[j]["source_epoch"] == j // 4096
            assert row["origin_index"] == j and row["schedule_half"] == step // 128
            assert all(row[k] == v for k, v in flat[j].items())
        order.append([[r["bank"], r["world_id"], r["t"], r["flips"], r["source_epoch"],
                       r["schedule_half"], r["prompt_text"], r["action_text"]] for r in batch])
    assert neural_data._digest(order) == cert["schedule_order_sha256"] != ORIGINS
    epoch0, epoch1 = (certified.rows[f"train_epoch{e}"] for e in (0, 1))
    for bank in ("retention", "recovery", "routing"):
        i = next(i for i, r in enumerate(epoch0) if r["bank"] == bank)
        bad = epoch0.copy()
        bad[i] = dict(bad[i], source_epoch=1)
        with pytest.raises(ValueError):
            data.make_c3p2d_paired_batches(bad, epoch1)


def test_balanced_pairs_at_every_optimizer_and_microbatch_boundary(certified):
    cert = certified.report
    audit = cert["pairing_audit"]
    micros = 0
    table = Counter()
    parity = defaultdict(set)
    for half in range(2):
        canonical, strata, checks = Counter(), Counter(), Counter()
        for batch in certified.paired[half * 128:(half + 1) * 128]:
            rows = [r for r in batch if r["check_required"]]
            n = len(rows)
            checks[n] += 1
            assert Counter(r["p2c_y"] for r in rows) == {0: n // 2, 1: n // 2}
            anchors = defaultdict(list)
            for r in rows:
                table[r["scope"] + "".join(r["copy_bits"])] += 1
                canonical[r["bank"]] += int(r["p2c_canonical"])
                strata[r["bank"], n, r["scope"], r["p2c_f"], r["b"], r["p2c_peer"], r["p2c_y"]] += 1
                if r["bank"] == "routing":
                    anchors[r["p2c_source_index"]].append(r)
            assert len(anchors) == (2 if n == 32 else 1)
            if n == 32:
                assert {r["scope"] for r in rows} == {"T", "Q"}
            else:
                assert Counter(r["recovery"] for r in rows if r["bank"] == "recovery") == dict.fromkeys(
                    original.RECOVERIES, 2)
            for anchor, group in anchors.items():
                bit, = {sum(r["flips"]) % 2 for r in group}
                parity[anchor].add(bit)
                for y in (0, 1):
                    assert Counter(r["verb"] for r in group if r["p2c_y"] == y) == dict(W=4, R=2, O=2)
            for rank in range(4):
                shard = batch[rank::4]
                for i in (0, 4):
                    micro = shard[i:i + 4]
                    bits = [r["p2c_y"] for r in micro if r["check_required"]]
                    assert len(bits) in (2, 4) and 2 * sum(bits) == len(bits)
                    micros += 1
                    for a, b in (micro[:2], micro[2:]):
                        assert a["bank"] == b["bank"]
                        if a["check_required"]:
                            assert a["p2c_source_index"] == b["p2c_source_index"] and a["flips"] == b["flips"]
                            assert a["p2c_y"] != b["p2c_y"] and a["source_epoch"] != b["source_epoch"]
                            assert a["operands"][1:] == b["operands"][1:]
                            if a["verb"] == "R":
                                assert [json.loads(r["action_text"].split("\n")[1])[2] for r in (a, b)] == [
                                    b["p2c_y"], a["p2c_y"]]
        assert checks == {24: 64, 32: 64}
        assert canonical == dict(routing=768, recovery=128)
        assert all(strata[(*key[:-1], 1 - key[-1])] == count for key, count in strata.items())
    assert len(parity) == 192 and all(bits == {0, 1} for bits in parity.values())
    assert audit["balanced_updates"] == 256
    assert audit["balanced_rank_microbatches"] == audit["rank_microbatches_with_check"] == micros == 2048
    assert table == cert["counts_scope_Tbit_Qbit"] == dict(Q00=864, Q01=864, Q10=864, Q11=864, T00=1856, T10=1856)
    assert cert["unsupported_copy_cells"] == ["T01", "T11"]
    assert cert["always_q0_copy_rate"] == 5440 / 7168


def test_host_delivery_and_peer_relabel_outside_training(certified, monkeypatch):
    _guard_dev(monkeypatch)
    replay = certified.report["replay_audit"]
    assert replay["passed"] and replay["deliveries"] == 7168 and replay["delivered_rebindings"] == 1792
    assert replay["host_operand_interventions"] == 0
    peer = data.audit_peer_relabel_invariance(certified.source.epoch0, original.generate_c3p2_train_worlds())
    assert peer == certified.report["peer_relabel_invariance"] and peer["passed"]
    assert peer["invariant_selection_and_operands"] == peer["invariant_commands"] == 1536
    assert peer["deliveries"] == peer["t_focal_rows"] == 1536
    assert all(r["copy_bits"][1] == "0" for b in certified.paired for r in b
               if r["check_required"] and r["scope"] == "T")


def test_loader_rejects_altered_evidence(certified):
    for k in ("origin_indices_sha256", "schedule_order_sha256", "plan_sha256"):
        with pytest.raises(ValueError):
            data.load_c3p2d_datasets(certified.directory, dict(certified.report, **{k: "0" * 64}))
    forged = deepcopy(certified.report)
    forged["source_p2_eval_dataset_sha256s"]["train_ref_cubes"] = "0" * 64
    with pytest.raises(ValueError):
        data.load_c3p2d_datasets(certified.directory, forged)


@pytest.mark.parametrize("n_checks", [24, 32])
def test_loss_gradients_global_denominators_and_split_ce(certified, n_checks):
    rows = next(b for b in certified.paired if sum(r["check_required"] for r in b) == n_checks)
    batch = [(None, r["actor_ids"], r) for r in rows]
    nll = [torch.arange(len(actor), dtype=torch.float64, requires_grad=True) + i
           for i, (_, actor, _) in enumerate(batch)]
    wires = sum(len(r["wire_indices"]) for r in rows)
    terms = runner._loss_terms_p2d(nll, rows, n_checks, wires)
    loss = runner.c3p2d_loss(nll, rows, n_checks, wires, 1)
    assert loss.detach().item() == pytest.approx(
        (.35 * terms["check"] + .40 * terms["verb"] + .25 * terms["wire"]).detach().item())
    shards = [runner.c3p2d_loss(nll[rank::4][i:i + 4], rows[rank::4][i:i + 4], n_checks, wires, 4)
              for rank in range(4) for i in (0, 4)]
    torch.testing.assert_close(sum(shards) / 4, loss)
    for row, grad in zip(rows, torch.autograd.grad(loss, nll), strict=True):
        if row["check_required"]:
            spans = row["check_field_indices"]
            for key in ("copy_t", "copy_q", "scope_bound"):
                for index in spans[key]:
                    assert grad[index].item() == pytest.approx(.021875 / n_checks)
            for key in data.P2D_SIX_FIELDS:
                assert grad[spans[key]].sum().item() == pytest.approx(.35 * .625 / 6 / n_checks)
            assert grad[row["wrapper_indices"]].sum().item() == pytest.approx(.35 * .125 / n_checks)
        assert grad[row["decision_token_index"]].item() == pytest.approx(.40 / 32)
        assert torch.all(grad[row["wire_indices"]] == .25 / wires)
    values = [x.detach().tolist() for x in nll]
    metrics = runner._update_metrics_p2d(1, 5e-5, 0, batch, values)
    fields = metrics["check_field_ce"]
    checks = [(r, v) for r, v in zip(rows, values, strict=True) if r["check_required"]]
    assert fields == {k: fmean(fmean(v[i] for i in r["check_field_indices"][k]) for r, v in checks)
                      for k in data.P2D_CHECK_FIELDS}
    assert metrics["copy_t_ce"] == fields["copy_t"] and metrics["copy_q_ce"] == fields["copy_q"]
    assert metrics["copy_loss"] == pytest.approx((fields["copy_t"] + fields["copy_q"]) / 2)
    for i, key in enumerate(("scope_letter_ce", "binding_bit_ce")):
        assert metrics[key] == fmean(v[r["check_field_indices"]["scope_bound"][i]] for r, v in checks)
    assert fields["scope_bound"] == metrics["scope_bound_ce"] == pytest.approx(
        (metrics["scope_letter_ce"] + metrics["binding_bit_ce"]) / 2)
    assert metrics["six_operands_ce"] == pytest.approx(fmean(fields[k] for k in data.P2D_SIX_FIELDS))
    assert metrics["wrapper_ce"] == pytest.approx(fmean(fmean(v[i] for i in r["wrapper_indices"]) for r, v in checks))
    assert metrics["check_loss"] == pytest.approx(
        (metrics["wrapper_ce"] + metrics["copy_loss"] + metrics["scope_bound_ce"] + 5 * metrics["six_operands_ce"]) / 8)
    assert metrics["total_loss"] == pytest.approx(loss.detach().item())
    assert metrics["full_command_ce"] == pytest.approx(fmean(v for row in values for v in row))
    assert set(metrics["recovery_ce_by_class"]) == set(original.RECOVERIES)


def _prediction(scope, bits):
    binding = scope + bits["TQ".index(scope)]
    ops = [binding, "82", "V", "V", "67", "A", "Z"]
    return dict(expected_copy_bits=list(bits), copy_bits=list(bits), expected_operands=ops, operands=ops[:],
                check_syntax_valid=True, copy_t_margin=2 if bits[0] == "1" else -2,
                copy_q_margin=3 if bits[1] == "1" else -3, selected_bit_margin=4 if binding[1] == "1" else -4)


def test_digit_and_discordant_denominators_and_signed_margins():
    preds = [_prediction(scope, bits) for scope in "TQ" for bits in ("10", "01", "00")]
    preds[0]["copy_bits"][0] = "0"
    preds[1]["operands"][0] = "Q0"  # The right bit with the wrong scope fails selection.
    preds[2].update(operands=None, copy_bits=None, check_syntax_valid=False, copy_q_margin=None)
    preds[3]["copy_t_margin"] = 0.
    preds[4]["selected_bit_margin"] = -6
    stats = protocol.summarize_p2d_copy_and_selection(preds)
    assert stats["copy_t_by_digit"] == {"0": dict(count=4, accuracy=.75), "1": dict(count=2, accuracy=.5)}
    assert stats["copy_q_by_digit"] == {"0": dict(count=4, accuracy=.75), "1": dict(count=2, accuracy=1.)}
    assert stats["selected_binding_accuracy"] == 4 / 6
    assert stats["discordant_selection_by_stratum"] == {
        key: dict(count=1, correct=int(key != "T_T0Q1"), accuracy=float(key != "T_T0Q1"))
        for key in ("T_T1Q0", "T_T0Q1", "Q_T1Q0", "Q_T0Q1")}
    margins = stats["margin_summary"]
    assert margins["copy_t_margin"]["1"] == dict(count=2, observed=2, mean=1., min=0., max=2., sign_accuracy=.5)
    assert margins["copy_q_margin"]["0"]["observed"] == 3 and margins["copy_q_margin"]["0"]["count"] == 4
    assert margins["copy_q_margin"]["0"]["mean"] == -3
    assert margins["selected_bit_margin"]["1"] == dict(
        count=2, observed=2, mean=-1., min=-6., max=4., sign_accuracy=.5)
    assert margins["selected_bit_margin"]["0"]["sign_accuracy"] == 1.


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


def test_frozen_gates_and_classifications():
    for name in ("ROUTE_C_C3P2_SCHEDULE", "ROUTE_C_C3P2_GRAD_DIAG_STEPS", "c3p2_lr_multiplier",
                 "evaluate_p2_g1", "evaluate_p2_g2"):
        assert getattr(protocol, name) is getattr(p2, name)
    for name in ("summarize_p2b_cube_diagnostics", "summarize_paired_layout_equivariance"):
        assert getattr(protocol, name) is getattr(p2b, name)
    scores = _qualification_scores()
    execution = dict(ordinary_episodes=192, pin_orbit_episodes=96, parity_count=96, stale_deployments=0,
                     integrity_errors=0, host_operand_interventions=0, exec_valid_rate=.95, syntax_valid_rate=.99,
                     discovery_lift_rate=.95, first_verb_parity=1., decision_nll_abs_diff_max=.05)
    g1, g2, classify = protocol.evaluate_p2d_g1, protocol.evaluate_p2d_g2, protocol.evaluate_p2d_g3
    diag = g1(*scores, recovery_probes=_recovery())
    final = g2(execution, _recovery())
    assert diag["passed"] and diag["p2_g1"] == p2.evaluate_p2_g1(*scores)
    assert final["passed"] and final["p2_g2"] == p2.evaluate_p2_g2(execution, _recovery())
    assert classify(diag, final) == "ADVANCE_TO_3ARM_C2"
    assert classify(None) == classify(diag) == classify(diag, final, technical_stop=True) == (
        "INCONCLUSIVE_TECHNICAL_STOP")
    for key in ("host_operand_interventions", "stale_deployments"):
        failed = g2(dict(execution, **{key: 1}), _recovery())
        assert classify(diag, failed) == "EXECUTION_INTEGRATION_BOTTLENECK"
    for name in original.RECOVERIES:
        reduced = _recovery()
        reduced["by_class_full"][name] = 54 / 64
        reduced["by_class_full_counts"][name] = 54
        fail = g1(*scores, recovery_probes=reduced)
        assert fail["p2_g1"]["passed"] and not fail["recovery_passed"]
        assert classify(fail) == "GRAMMAR_INTERFERENCE"
        assert not g2(execution, reduced)["passed"] and p2.evaluate_p2_g2(execution, reduced)["passed"]
        reduced["by_class_full"][name] = 1.
        assert not g2(execution, reduced)["passed"]
        del reduced["by_class_full"][name]
        assert not g1(*scores, recovery_probes=reduced)["passed"]
    scores[2]["decision_nll"] = .650001
    assert classify(g1(*scores)) == "GRAMMAR_INTERFERENCE"


@pytest.mark.parametrize("index", range(3))
def test_every_digit_and_available_selection_stratum_is_conjunctive(index):
    g1, classify = protocol.evaluate_p2d_g1, protocol.evaluate_p2d_g3
    scores = _qualification_scores()
    summary = scores[index]["copy_and_selection"]
    assert g1(*scores)["passed"]
    for field in ("copy_t_by_digit", "copy_q_by_digit"):
        cells = summary[field]
        for digit in list(cells):
            cells[digit]["accuracy"] = .97999
            fail = g1(*scores)
            assert fail["p2_g1"]["passed"] and classify(fail) == "COPY_EXTRACTION_BOTTLENECK"
            saved = cells.pop(digit)
            assert not g1(*scores)["copy_passed"]
            cells[digit] = dict(saved, accuracy=.98)
    cells = summary["discordant_selection_by_stratum"]
    for key in list(cells):
        saved = cells[key]
        cells[key] = dict(count=100_000, correct=84_999, accuracy=.84999)
        low = g1(*scores)
        assert not low["passed"] and classify(low) == "LOCAL_SELECTION_BOTTLENECK"
        del cells[key]
        missing = g1(*scores)
        assert not missing["passed"] and classify(missing) == "LOCAL_SELECTION_BOTTLENECK"
        assert missing["missing_discordant_strata"][CUBES[index]] == [key]
        cells[key] = saved
    summary["selected_binding_accuracy"] -= .00001
    assert classify(g1(*scores)) == "LOCAL_SELECTION_BOTTLENECK"


def test_reordered_optional_discordant_stratum_is_gated_when_present():
    scores = _qualification_scores()
    cells = scores[2]["copy_and_selection"]["discordant_selection_by_stratum"]
    assert set(cells) == {"T_T1Q0", "Q_T1Q0", "Q_T0Q1"}
    assert protocol.evaluate_p2d_g1(*scores)["passed"]
    cells["T_T0Q1"] = dict(count=100, correct=85, accuracy=.85)
    assert protocol.evaluate_p2d_g1(*scores)["passed"]
    cells["T_T0Q1"] = dict(count=100, correct=84, accuracy=.84)
    gate = protocol.evaluate_p2d_g1(*scores)
    assert not gate["passed"] and not gate["selection_passed"]
    assert protocol.evaluate_p2d_g3(gate) == "LOCAL_SELECTION_BOTTLENECK"


def test_budget_repricing_reserve_and_cli():
    assert protocol.ROUTE_C_C3P2D_STAGE_CAPS == dict(canary=.20, train=1.35, diag_eval=.60, exec_eval=.85, total=3.)
    assert protocol.ROUTE_C_C3P2D_MARGIN_SECONDS == 30.
    assert protocol.ROUTE_C_C3P2D_NVML_LIMIT_BYTES == 9_500_000_000
    price, budget = protocol.c3p2d_repricing, protocol.check_c3p2d_budget
    exact = price(.20, 1.35, .60, .85)
    assert exact["repricing_passed"] and exact["pre_exec_proj_gpu_h"] == 2.15
    assert exact["total_proj_gpu_h"] == 3.
    assert price(.15, 1.2, .60, 1.05)["repricing_passed"]
    assert price(.15, 1.2, .80, .10)["repricing_passed"]
    assert not price(.15, 1.2, .8000000001, .10)["repricing_passed"]
    assert budget("diag_eval", 1.55) == .60 and budget("exec_eval", 2.15) == .85
    for costs in ((.201, 1., .5, .5), (.1, 1.351, .5, .5), (.15, 1.2, .801, .5), (.15, 1.2, .6, 1.051)):
        assert not price(*costs)["repricing_passed"]
    for value in (math.inf, math.nan, True, -.1):
        with pytest.raises(ValueError):
            price(.1, 1., .5, value)
    parser = runner._parser()
    assert parser.parse_args(["certify-cpu", "--model", "qwen"]).out.name == CERT
    assert parser.parse_args(["build-datasets", "--out-dir", "banks"]).out_dir == Path("banks")
    for stage, prior, cap in zip(STAGES, (0., .1, 1.35, 1.95), (.20, 1.35, .80, 1.05), strict=True):
        assert budget(stage, prior, cap) == pytest.approx(cap)
        with pytest.raises(ValueError):
            budget(stage, prior, cap + 1e-6)
        command = stage.replace("_", "-") + "-c3p2d"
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
    return protocol.RouteCC3P2DLedger(tmp_path / protocol.ROUTE_C_C3P2D_LEDGER_NAME), clock


def _advance(clocked, through, *, fault=None):
    ledger, clock = clocked
    for stage, wall, allowance in zip(STAGES, (135, 1080, 720, 765), (180, 1215, 720, 765), strict=True):
        with ledger.stage(stage, **BINDING) as ticket:
            assert ticket["deadline"] - clock.now == pytest.approx(allowance - 30)
            with ledger.lock_path.open("a") as lock, pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if stage == "canary":
                ticket["metadata"] = lambda t: protocol.c3p2d_repricing(t["gpu_hours"], 1.2, .8, .85)
            elif stage == "train":
                ticket["metadata"] = dict(adapter_sha256=TRAINED)
            elif stage == "diag_eval":
                passed = fault != "failed_gate"
                body = dict(ledger_id=ticket["ledger_id"], adapter_sha256=TRAINED, p2d_diag_passed=passed,
                            protocol=protocol.ROUTE_C_C3P2D_PROTOCOL, p2d_g1=dict(passed=passed, recovery_passed=passed))
                if fault == "wrong_protocol":
                    body["protocol"] = p2b.ROUTE_C_C3P2B_PROTOCOL
                elif fault == "recovery_failed":
                    body["p2d_g1"]["recovery_passed"] = False
                elif fault == "wrong_ledger":
                    body["ledger_id"] = "different-campaign"
                elif fault == "inconsistent_gate":
                    body["p2d_g1"]["passed"] = False
                receipt = protocol.sign_c3p2d_diag_receipt(body, ledger.key_path)
                assert protocol.verify_c3p2d_diag_receipt(receipt, ledger.key_path)
                if fault == "tamper":
                    body.update(extra=True)
                    receipt.update(extra=True, receipt_sha256=neural_data._digest(body))
                    assert not protocol.verify_c3p2d_diag_receipt(receipt, ledger.key_path)
                training.write_json(ledger.receipt_path, receipt)
                ticket["metadata"] = dict(p2d_diag_passed=passed, diag_gate_receipt_sha256=_sha(ledger.receipt_path))
            clock.now += wall
        if stage == through:
            return


def test_ledger_exact_boundary_key_and_canonical_digest(clocked):
    ledger, _ = clocked
    _advance(clocked, "exec_eval")
    state = ledger.verify_no_overruns()
    assert state["total_spent"] == 3.
    assert ledger.path.name == PREFIX + "gpu_hours.json"
    assert ledger.key_path.name == PREFIX + "receipt_key.hex"
    assert ledger.receipt_path.name == PREFIX + "diag_gate_receipt.json"
    assert {k: path.name for k, path in ledger.marker_paths.items()} == {
        stage: PREFIX + stage + "_consumed.json" for stage in STAGES[1:]}
    assert state["stage_spent"] == dict(canary=.15, train=1.2, diag_eval=.8, exec_eval=.85)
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
        ticket["metadata"] = lambda t: protocol.c3p2d_repricing(t["gpu_hours"], 1.351, .4, .95)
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
    assert event["p2d_g3"] == "INCONCLUSIVE_TECHNICAL_STOP"
    assert ledger.receipt_path.read_bytes() == receipt and ledger.marker_paths["exec_eval"].exists()
    with pytest.raises(ValueError):
        ledger.verify_no_overruns()


@pytest.mark.parametrize("fault", ["failed_gate", "tamper", "key_mode", "missing_receipt",
                                   "wrong_protocol", "wrong_ledger", "inconsistent_gate", "recovery_failed"])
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
    assert event["status"] == "over_budget" and event["wall_seconds"] == 1216
    with pytest.raises(ValueError):
        ledger.verify_no_overruns()


def test_ledger_rejects_closed_names_links_sources_and_attempt_rollback(clocked, tmp_path):
    ledger, _ = clocked
    for prefix in ("xpsr96_", "xpsr96_route_a_", "xpsr96_route_b_", "xpsr96_route_c_c3p1_",
                   "xpsr96_route_c_c3p2_", "xpsr96_route_c_c3p2b_", "xpsr96_route_c_c3p2c_"):
        with pytest.raises(ValueError):
            protocol.RouteCC3P2DLedger(tmp_path / (prefix + "gpu_hours.json"))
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
        protocol.RouteCC3P2DLedger(alias)
    alias.unlink()
    os.link(ledger.path, alias)
    with pytest.raises(ValueError):
        protocol.RouteCC3P2DLedger(ledger.path)
    alias.unlink()
    before = ledger.path.read_bytes()
    with pytest.raises(TimeoutError), ledger.stage("train", **BINDING):
        raise TimeoutError("deadline")
    assert ledger.read()["events"][-1]["p2d_g3"] == "INCONCLUSIVE_TECHNICAL_STOP"
    ledger.path.write_bytes(before)
    with pytest.raises(ValueError), ledger.stage("train", **BINDING):
        pytest.fail("A consumed attempt cannot be reserved after rollback")


def test_frozen_discordant_support_and_perfect_selection_pass_g1(certified):
    counts = certified.report["discordant_selection_counts"]
    assert set(counts["reordered_val"]) == {"T_T1Q0", "Q_T1Q0", "Q_T0Q1"}
    assert certified.report["unsupported_eval_discordant_strata"] == {
        "train_ref": ["Q_T0Q1", "T_T0Q1"],
        "standard_val": ["Q_T0Q1", "T_T0Q1"],
        "reordered_val": ["T_T0Q1"],
    }
    assert certified.report["missing_discordant_strata"] == dict(train_ref=[], standard_val=[], reordered_val=[])
    scores = _qualification_scores()
    for bank, score in zip(CUBES, scores, strict=True):
        rows = certified.rows[bank + "_cubes"]
        perfect = [dict(expected_copy_bits=r["copy_bits"], copy_bits=r["copy_bits"],
                        expected_operands=r["operands"], operands=r["operands"], check_syntax_valid=True)
                   for r in rows]
        summary = score["copy_and_selection"] = protocol.summarize_p2d_copy_and_selection(perfect)
        assert set(summary["copy_q_by_digit"]) == ({"0", "1"} if bank == "reordered_val" else {"0"})
        assert {k: v["count"] for k, v in summary["discordant_selection_by_stratum"].items()} == counts[bank]
    gate = protocol.evaluate_p2d_g1(*scores, recovery_probes=_recovery())
    assert gate["passed"] and gate["copy_passed"] and gate["selection_passed"] and gate["p2_g1"]["passed"]
    assert gate["missing_discordant_strata"] == certified.report["missing_discordant_strata"]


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
        self.corrupt_copy = False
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
                text = data.format_p2d_check_action(prompt, self.teacher.act(prompt))
                actor = list(neural_protocol.encode_xpsr_action(self.codec, text))
                if self.corrupt_copy and text.startswith("CHECK"):
                    # Isolate the P2d gate by corrupting only T's unconditional copy.
                    index = next(i for i, token in enumerate(actor) if token in (15, 16))
                    assert self.codec.decode(actor[:index]) == "CHECK T"
                    actor[index] = 31 - actor[index]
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

    def update(bundle, optim, batch, step, *, synthetic):
        assert synthetic
        observed.append([row["origin_index"] for _, _, row in batch])
        with torch.no_grad():
            for parameter in bundle.trainable.values():
                parameter.add_(torch.rand_like(parameter))
                parameter.grad = torch.ones_like(parameter)
        return dict(step=step)

    monkeypatch.setattr(runner, "_update", update)
    rng = torch.get_rng_state()
    trial, _ = runner._benchmark_fit_p2d(bundle, certified.banks, dict(
        synthetic=True, source_adapter_sha256=source))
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
    rows = [next(r for r in certified.rows["train_epoch0"] if r["check_required"]
                 and r["scope"] == scope and r["copy_bits"] == list(bits))
            for scope, bits in (("T", "00"), ("Q", "01"), ("Q", "10"), ("T", "10"))]
    bundle = _bundle(vocabulary)
    bundle.model.stop_first = True  # exercise active-row compaction
    turns, scores = runner._decode_decisions_p2d(
        bundle, [r["prompt_text"] for r in rows], [r["verb"] for r in rows], max_new_tokens=cap, fast=fast)
    assert bundle.model.forward_count == max(len(turn.actor_ids) for turn in turns) <= cap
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


def _campaign_worker(rank, root, directory, vocabulary, source_digest, batch):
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
                bundle.model.corrupt_copy = stage == "diag_eval" and not passed
                if stage == "exec_eval" and not passed:
                    with pytest.raises(ValueError):
                        runner.run_c3p2d_stage(stage, bundle=bundle, **args)
                    break
                report = runner.run_c3p2d_stage(stage, bundle=bundle, **args)
                assert report["world_size"] == 4 and report["simulated"] and report["gpu_count"] == 0
                assert report["runtime_config"]["rloo_updates"] == report["rloo_updates"] == report["dev_openings"] == 0
                assert report["origin_indices_sha256"] == ORIGINS
                assert report["fast_max_new_tokens"] == 24 and report["max_new_tokens"] == 128
                assert report["plan_sha256"] == PLAN and report["schedule_order_sha256"] == order
                assert training.weights_sha256(bundle.trainable) == report["adapter_sha256"]
                assert neural_train._DEADLINE.get() is None
                if stage == "canary":
                    assert report["adapter_sha256"] == source_digest
                    assert report["benchmark_updates"] == 8 and report["benchmark_episodes"] == 16
                    assert report["benchmark_cube_prompts"] == 96 and report["benchmark_recovery_prompts"] == 16
                    assert report["benchmark_sustained_seconds"] > 0 and report["pre_exec_proj_gpu_h"] <= 2.15
                    assert report["repricing_passed"] and report["total_proj_gpu_h"] <= 3.
                elif stage == "train":
                    assert report["adapter_sha256"] != source_digest and report["loss_weighted_balance"]["passed"]
                elif stage == "diag_eval":
                    assert report["p2d_g1"]["passed"] is report["p2d_diag_passed"] is passed
                    assert report["p2_g1"]["passed"] and report["p2d_g1"]["recovery_passed"] is passed
                    receipt = json.loads((out / protocol.ROUTE_C_C3P2D_DIAG_GATE_RECEIPT_NAME).read_bytes())
                    assert receipt["file_sha256s"] == {
                        path.name: _sha(path) for path in (out / f"{PREFIX}{k}_eval.json" for k in DIAGNOSTICS)}
                    assert not (out / (PREFIX + "exec_ordinary_shard.json")).exists()
                else:
                    assert report["p2d_g2"]["passed"]
                training.barrier()


def _check_training_log(stamp, certified):
    assert stamp["schedule_order_sha256"] == certified.report["schedule_order_sha256"]
    assert stamp["schedule_summary"] == certified.report["schedule_summary"]
    assert stamp["loss_weighted_balance"] == certified.report["loss_weighted_balance"]
    assert stamp["plan_sha256"] == PLAN
    assert stamp["schedule"] == p2.ROUTE_C_C3P2_SCHEDULE
    assert stamp["completed_updates"] == len(stamp["updates_log"]) == 256
    assert sum(u["actor_tokens"] for u in stamp["updates_log"]) == certified.report["total_supervised_actor_tokens"]
    assert [u["global_check_rows"] for u in stamp["updates_log"]] == [
        sum(r["check_required"] for r in b) for b in certified.paired]
    for step, update in enumerate(stamp["updates_log"], 1):
        assert update["step"] == step and update["overflow_skips"] == 0
        assert update["lr"] == pytest.approx(5e-5 * p2.c3p2_lr_multiplier(step))
        assert update["total_loss"] == pytest.approx(
            .35 * update["check_loss"] + .40 * update["verb_ce"] + .25 * update["wire_ce"])
        assert math.isfinite(update["scope_letter_ce"]) and math.isfinite(update["binding_bit_ce"])
        assert .5 * (update["scope_letter_ce"] + update["binding_bit_ce"]) == pytest.approx(
            update["check_field_ce"]["scope_bound"])
        assert update["copy_loss"] == pytest.approx((update["copy_t_ce"] + update["copy_q_ce"]) / 2)
        assert update["check_loss"] == pytest.approx(
            (update["wrapper_ce"] + update["copy_loss"] + update["scope_bound_ce"] + 5 * update["six_operands_ce"]) / 8)
        assert set(update["check_field_ce"]) == set(data.P2D_CHECK_FIELDS)
        for component in ("check", "verb", "wire"):
            assert (component + "_grad_norm" in update) == (step in (1, 64, 128, 192, 256))


def test_four_rank_gloo_pass_and_failed_g1_campaigns(tmp_path, certified, vocabulary):
    parent, adapter, digest = _source(tmp_path / "source", vocabulary)
    source_digests = {p: _sha(p) for p in (parent, adapter, adapter.with_name("xpsr96_adapter.json"))}
    mixed = next(b for b in certified.paired if any(r["bank"] == "retention" for r in b))
    torch.multiprocessing.spawn(_campaign_worker, nprocs=4, args=(
        tmp_path, certified.directory, vocabulary, digest, mixed))
    assert all(_sha(path) == expected for path, expected in source_digests.items())
    for passed in (True, False):
        out = tmp_path / ("pass" if passed else "fail")
        ledger = protocol.RouteCC3P2DLedger(out / protocol.ROUTE_C_C3P2D_LEDGER_NAME, synthetic=True)
        state = ledger.verify_no_overruns()
        assert state["source_adapter_sha256"] == digest and state["source_parent_ledger_sha256"] == _sha(parent)
        assert state["cpu_certificate_sha256"] == _sha(certified.directory / CERT)
        assert tuple(e["stage"] for e in state["events"]) == (STAGES if passed else STAGES[:3])
        assert all(e["status"] == "completed" for e in state["events"])
        assert 0 < state["total_spent"] <= 3.
        stamp = json.loads((out / "models" / "hegel_c3p2d" / "xpsr96_adapter.json").read_bytes())
        _check_training_log(stamp, certified)
        receipt = json.loads(ledger.receipt_path.read_bytes())
        assert protocol.verify_c3p2d_diag_receipt(receipt, ledger.key_path)
        assert _sha(ledger.receipt_path) == state["events"][2]["metadata"]["diag_gate_receipt_sha256"]
        assert receipt["p2d_diag_passed"] is passed
        pairs = receipt["paired_layout_equivariance"]
        assert pairs["pairs"] == 1536 and pairs["parents"] == 48
        assert pairs["overall"]["both_exact_operand_tuple"] == 1.
        assert receipt["p2_g1"]["passed"] and receipt["p2d_g1"]["copy_passed"] is passed
        assert receipt["p2d_g1"]["recovery_passed"] is passed
        certified_digest = certified.banks["reordered_val_cubes"]["dataset_sha256"]
        assert receipt["dataset_sha256s"]["reordered_val_cubes"] == certified_digest
        scores = {}
        for name, n in zip(DIAGNOSTICS, (384, 1536, 1536, 256), strict=True):
            path = out / f"{PREFIX}{name}_eval.json"
            assert _sha(path) == receipt["file_sha256s"][path.name]
            score = scores[name] = json.loads(path.read_bytes())
            assert score["prompts"] == len(score["predictions"]) == n and score["fast_max_new_tokens"] == 24
            assert score["cube_batch_size"] == 8 and score["exact_full_tuple_rate"] == float(passed)
            assert score["copy_and_selection"] == protocol.summarize_p2d_copy_and_selection(score["predictions"])
            for pred in score["predictions"]:
                assert pred["copy_exact"] is passed and pred["exact_operand_tuple"]
                for key, bit in zip(MARGINS, [*pred["copy_bits"], pred["operands"][0][1]], strict=True):
                    assert (pred[key] > 0 if bit == "1" else pred[key] < 0)
            if name in CUBES:
                assert score["parity_batch_size"] == 4
                assert score["p0_4_diagnostics"] == protocol.summarize_p2b_cube_diagnostics(score["predictions"])
            else:
                assert score["by_class_verb_only"] == dict.fromkeys(original.RECOVERIES, 1.)
                assert score["by_class"] == dict.fromkeys(original.RECOVERIES, 1.)
                assert score["by_class_full"] == dict.fromkeys(original.RECOVERIES, float(passed))
                assert score["by_class_full_counts"] == dict.fromkeys(original.RECOVERIES, 64 if passed else 0)
        assert receipt["p2_g1"] == p2.evaluate_p2_g1(*(scores[k] for k in CUBES))
        assert receipt["p2d_g1"] == protocol.evaluate_p2d_g1(*(scores[k] for k in DIAGNOSTICS))
        path = out / (PREFIX + "eval_report.json")
        report = json.loads(path.read_bytes())
        markdown = path.with_suffix(".md").read_text()
        assert report["paired_layout_equivariance"] == pairs and "Paired layout equivariance" in markdown
        assert report["p2d_g1"] == receipt["p2d_g1"] and report["p2d_g3"] in markdown
        for bank, counts in certified.report["discordant_selection_counts"].items():
            for key in counts:
                assert f"| {bank} | {key} |" in markdown
        assert "| reordered_val | T_T0Q1 |" not in markdown
        if not passed:
            assert report["p2d_g3"] == receipt["p2d_g3"] == "COPY_EXTRACTION_BOTTLENECK"
            assert report.get("exec_val") is None and report.get("p2d_g2") is None
            assert not ledger.marker_paths["exec_eval"].exists()
            assert not list(out.glob(PREFIX + "exec_*"))
            continue

        assert "Host-credited delivered rebind hits" in markdown and "Delivered rebind reuse" in markdown
        assert "Unsafe expired-write attempts" in markdown and "Stale deployments" in markdown
        assert report["p2d_g3"] == "ADVANCE_TO_3ARM_C2"
        execution = report["exec_val"]
        assert report["p2d_g2"] == protocol.evaluate_p2d_g2(execution, scores["recovery_probes"])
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
