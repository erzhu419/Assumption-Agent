"""Frozen C3-P2 banks, order-only interleaving and prospective C3-P2b accounting."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
from decimal import Decimal
import fcntl
from hashlib import sha256
from itertools import chain, product
import json
import math
import os
from pathlib import Path
from random import Random
from statistics import fmean
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from .. import _g1_training as training
from . import route_c_p2_data as data
from .neural_data import _digest
from .neural_protocol import PROD_WORLD_SIZE, _hours, _unique_object, valid_sha256
from .route_c_p2_protocol import (
    ROUTE_C_C3P2_GRAD_DIAG_STEPS, ROUTE_C_C3P2_SCHEDULE, SOURCE_ADAPTER_SHA256,
    SOURCE_PARENT_LEDGER_SHA256, _create_receipt_key, _publish_once, _read_receipt_key,
    _read_record, c3p2_lr_multiplier, evaluate_p2_g1, evaluate_p2_g2, evaluate_p2_g3,
    sign_c3p2_diag_receipt as sign_c3p2b_diag_receipt,
    verify_c3p2_diag_receipt as verify_c3p2b_diag_receipt,
)
from .teachers import HegelPublicTeacher


ROUTE_C_C3P2B_PROTOCOL = "xpsr96_route_c_c3p2b_v1"
ROUTE_C_C3P2B_LEDGER_NAME = "xpsr96_route_c_c3p2b_gpu_hours.json"
ROUTE_C_C3P2B_DIAG_GATE_RECEIPT_NAME = "xpsr96_route_c_c3p2b_diag_gate_receipt.json"
ROUTE_C_C3P2B_RECEIPT_KEY_NAME = "xpsr96_route_c_c3p2b_receipt_key.hex"
ROUTE_C_C3P2B_TRAIN_MARKER_NAME = "xpsr96_route_c_c3p2b_train_consumed.json"
ROUTE_C_C3P2B_DIAG_EVAL_MARKER_NAME = "xpsr96_route_c_c3p2b_diag_eval_consumed.json"
ROUTE_C_C3P2B_EXEC_EVAL_MARKER_NAME = "xpsr96_route_c_c3p2b_exec_eval_consumed.json"
ROUTE_C_C3P2B_CPU_CERTIFICATE_NAME = "xpsr96_route_c_c3p2b_cpu_certificate.json"
ROUTE_C_C3P2B_STAGE_CAPS = dict(canary=0.20, train=1.35, diag_eval=0.50, exec_eval=0.95, total=3.00)
ROUTE_C_C3P2B_MARGIN_SECONDS = 30.0
ROUTE_C_C3P2B_NVML_LIMIT_BYTES = 9_500_000_000

FROZEN_P2_CPU_CERTIFICATE_SHA256 = "cb23ff516b3b0ec7c7ec3cecb84cbddb649ab4b78a2a7e3c42eba33138a40285"
FROZEN_P2_DATASET_SHA256S = dict(
    train_epoch0="30a70d4ae9347ca36246e0378112704ca2cf191f8d58334e12eb322da36dfc69",
    train_epoch1="76b8de542c1645223f552dcac8eaf923760096298e9e60e88f5da3d1b6196b12",
    train_ref_cubes="413d19fe8c65c6af447e3347eb2cbf84463eb9063daf7c3d10bbe8f972f05f3b",
    standard_val_cubes="271f182c3cc24955cb06806b97a296c6b1ce40d59692a81c1f6fad4793610836",
    reordered_val_cubes="12964d4f0bdd1ac4ff049b0b8aea43646a2ac6c312fec8c53de53a9043d98339",
    val_recovery_probes="359847425b06d44170b3722bd42df078d2a880c93430f7f67c6d74b9e59d0677",
    val_exec_subset="f26e7635f38edb5864cb698faf3ef0f1b06be6c9dd584391f1bbfb521cb04a34",
)
EXPECTED_P2B_ORDER_SHA256 = "5f1787e4ae9c85f16d7bc4b73ec1fda93999d2b1604e53d4d499f4aaf398050f"
EXPECTED_P2B_SUPERVISED_ACTOR_TOKENS = 351950
_P2_CERTIFICATE = "xpsr96_route_c_c3p2_cpu_certificate.json"
_PUBLISHED_P2_CERTIFICATE = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o" / _P2_CERTIFICATE

# Zero-based indices in sorted TRAIN (world_id, t) order that present layout 1 first.
C3P2B_EARLY_ANCHORS = frozenset([
    1, 6, 11, 13, 15, 16, 20, 21, 22, 25, 27, 30,
    31, 32, 33, 35, 38, 39, 40, 41, 42, 43, 44, 45,
    47, 48, 49, 50, 51, 55, 56, 62, 64, 65, 70, 72,
    73, 74, 76, 77, 78, 81, 83, 84, 88, 89, 91, 92,
    94, 95, 96, 102, 103, 104, 107, 109, 110, 117, 118, 123,
    124, 125, 126, 127, 129, 132, 135, 137, 138, 139, 143, 144,
    145, 146, 148, 149, 151, 152, 156, 157, 158, 159, 161, 166,
    169, 170, 172, 175, 177, 178, 180, 183, 184, 188, 189, 191,
])


def current_p2b_implementation_files_sha256():
    directory = Path(__file__).resolve().parent
    return {name: sha256((directory / name).read_bytes()).hexdigest()
            for name in ("route_c_p2_data.py", "route_c_p2_protocol.py", "route_c_p2_runner.py",
                         "route_c_p2b_protocol.py", "route_c_p2b_runner.py")}


def _pair_key(row):
    return row["world_id"], row["t"], tuple(row["flips"])


def _index_pairs(rows):
    result = {}
    for row in rows:
        key = _pair_key(row)
        if key in result:
            raise ValueError("Duplicate layout pair key")
        result[key] = row
    return result


def _binding(row):
    view = json.loads(row["prompt_text"].split("\n")[1])
    scope = view["scope"]
    target = row["operands"][0]
    if scope not in ("T", "Q") or target != scope + str(view["bound"][scope]):
        raise ValueError("Incorrect physical scope binding")
    first = next((slot for slot in view["slots"] if slot[0] == scope), None)
    if first is None:
        raise ValueError("Missing focal slot")
    return target, first


def _check_twins(a, b, teacher=None):
    if (a["parent_id"] != b["parent_id"] or a["verb"] != b["verb"]
            or a["operands"][1:] != b["operands"][1:]
            or a["operands"][0][0] != b["operands"][0][0]):
        raise ValueError("Layout exchange changed the parent, scope, keyed operands or verb")
    wires = []
    for row in (a, b):
        s, _ = _binding(row)
        if not row["check_required"] or row["bound"] != int(s[1]):
            raise ValueError("Routing metadata disagrees with the physical binding")
        parsed = data.parse_c3p2_action(row["action_text"], require_check=True)
        wire = parsed["wire"]
        if wire is None or wire[0] != row["verb"] or list(parsed["operands"]) != row["operands"]:
            raise ValueError("Inconsistent CHECK supervision")
        if row["verb"] == "R" and wire != ["R", s[0], 1 - int(s[1])]:
            raise ValueError("Incorrect physical R target")
        if teacher is not None and teacher.act(row["prompt_text"]) != wire:
            raise ValueError("Public teacher mismatch")
        wires.append(wire)
    flipped_r = a["verb"] == "R" and a["operands"][0] != b["operands"][0]
    if flipped_r and wires[0][2] != 1 - wires[1][2]:
        raise ValueError("R argument did not follow the binding flip")
    return flipped_r


def _epoch_summary(batches, e):
    pure = mixed = 0
    switched, canonical, conflicts, warm, labels = (Counter() for _ in range(5))
    masks = list(product((0, 1), repeat=4))
    for step, batch in enumerate(batches):
        groups = defaultdict(list)
        for row in batch:
            if row["bank"] == "routing":
                groups[row["world_id"], row["t"], row["epoch"]].append(row)
        if len(groups) == 2:
            pure += 1
            if {k[2] for k in groups} != {0, 1}:
                raise ValueError("Unbalanced pure batch")
        elif len(groups) == 1:
            mixed += 1
        else:
            raise ValueError("Invalid cube count per update")
        for cube in groups.values():
            if sorted(tuple(r["flips"]) for r in cube) != masks:
                raise ValueError("Split or incomplete routing cube")
            row = next(r for r in cube if not any(r["flips"]))
            key = f"{row['domain']}_t{row['t']}_b{row['b']}"
            layout = switched if row["epoch"] else canonical
            layout[key] += 1
            label, first = _binding(row)
            labels[label] += 1
            if label != first:
                conflicts[label[0]] += 1
                if step < 16:
                    warm[label] += 1
    if (pure != 64 or mixed != 64 or len(switched) != 12 or canonical != switched
            or set(switched.values()) != {8}):
        raise ValueError("Incorrect C3-P2b batch or stratum balance")
    if conflicts != {"T": 24, "Q": 28} or warm["Q1"] < 1:
        raise ValueError("Missing first-slot counterexamples")
    if labels != dict(T0=49, T1=47, Q0=76 + e, Q1=20 - e):
        raise ValueError("Incorrect C3-P2b label balance")
    return dict(epoch=e + 1, pure_batches=pure, mixed_batches=mixed,
                reserialized_by_stratum=dict(switched), canonical_by_stratum=dict(canonical),
                labels=dict(labels), conflicts=dict(conflicts), warm_conflicts=dict(warm))


def interleave_c3p2b_batches(original_batches):
    """Exchange complete twin layouts in the two already batched P2 epochs."""
    if len(original_batches) != 256 or any(len(b) != 32 for b in original_batches):
        raise ValueError("Expected 256 batches of 32 rows")
    plan = [list(batch) for batch in original_batches]
    positions = ({}, {})
    counts = Counter()
    for step, batch in enumerate(original_batches):
        e = step // 128
        for j, row in enumerate(batch):
            if row["check_required"] != (row["bank"] != "retention"):
                raise ValueError("Incorrect CHECK mask")
            if not row["check_required"]:
                continue
            label, first = _binding(row)
            counts["first_focal_correct"] += int(first == label)
            counts[label] += 1
            if row["bank"] == "routing":
                key = _pair_key(row)
                if key in positions[e] or row["epoch"] != e:
                    raise ValueError("Duplicate or wrong routing layout")
                positions[e][key] = step, j
    anchors = sorted({key[:2] for key in positions[0]})
    if (len(anchors) != 192 or len(positions[0]) != 3072 or positions[0].keys() != positions[1].keys()
            or len(C3P2B_EARLY_ANCHORS) != 96):
        raise ValueError("Incomplete routing pairs")
    early = {anchors[i] for i in C3P2B_EARLY_ANCHORS}
    for key, (i, j) in positions[0].items():
        h, k = positions[1][key]
        a, b = original_batches[i][j], original_batches[h][k]
        _check_twins(a, b)
        if key[:2] in early:
            plan[i][j], plan[h][k] = b, a
    if Counter(map(id, chain.from_iterable(plan))) != Counter(map(id, chain.from_iterable(original_batches))):
        raise ValueError("Training multiset changed")
    checks = sum(counts[k] for k in ("T0", "T1", "Q0", "Q1"))
    if checks != 7168:
        raise ValueError("Wrong number of supervised CHECK presentations")
    epochs = [_epoch_summary(plan[128 * e:128 * (e + 1)], e) for e in range(2)]
    order = _digest([[[r["bank"], r["world_id"], r["t"], r["flips"], r.get("epoch"),
                       r["prompt_text"], r["action_text"]] for r in batch] for batch in plan])
    if order != EXPECTED_P2B_ORDER_SHA256:
        raise ValueError("Unexpected C3-P2b order digest")
    return plan, dict(order_sha256=order, total_presentations=sum(map(len, plan)),
                      check_presentations=checks, check_counts=dict(counts), epochs=epochs,
                      early_anchors_count=len(early))


def verify_p2b_physical_binding_equivariance(banks, *, require_two_token_scope_bound=True):
    """Audit both routing populations and count actual physical R relabelings."""
    if set(banks) != set(data.DATASET_SIZES):
        raise ValueError("Expected all seven P2 banks")
    teacher = HegelPublicTeacher()
    audit = dict(teacher_mismatches=0, check_rows=0, two_token_scope_bound_rows=0)
    try:
        for name, bank in banks.items():
            if (len(bank["rows"]) != data.DATASET_SIZES[name]
                    or sum(row["check_required"] for row in bank["rows"]) != bank["check_rows"]):
                raise ValueError("Wrong P2 bank size or CHECK coverage")
            for row in bank["rows"]:
                for turn in (row, *row.get("continuation", ())):
                    if turn["check_required"]:
                        two_tokens = len(turn["check_field_indices"]["scope_bound"]) == 2
                        if require_two_token_scope_bound and not two_tokens:
                            raise ValueError("Expected two tokens for scope_bound")
                        if turn is row:
                            audit["check_rows"] += 1
                            audit["two_token_scope_bound_rows"] += int(two_tokens)
        for split, left, right, n in (
                ("train", "train_epoch0", "train_epoch1", 3072),
                ("val", "standard_val_cubes", "reordered_val_cubes", 1536)):
            a, b = (_index_pairs(r for r in banks[name]["rows"] if r["bank"] == "routing")
                    for name in (left, right))
            if len(a) != n or a.keys() != b.keys():
                raise ValueError("Unmatched C3-P2 routing populations")
            audit[split + "_pairs"] = len(a)
            audit[split + "_flipped_r_pairs"] = sum(_check_twins(a[k], b[k], teacher) for k in a)
            audit[split + "_r_pairs"] = sum(r["verb"] == "R" for r in a.values())
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Malformed C3-P2 physical binding evidence") from exc
    return dict(audit, passed=True)


def _certificate_from_banks(p2, banks, *, require_frozen_p2_digests):
    """Reconstruct certification from the authenticated seven P2 banks."""
    frozen = None
    if require_frozen_p2_digests:
        path = _PUBLISHED_P2_CERTIFICATE
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing published C3-P2 certificate")
        raw = path.read_bytes()
        frozen = sha256(raw).hexdigest()
        if frozen != FROZEN_P2_CPU_CERTIFICATE_SHA256:
            raise ValueError("Published C3-P2 certificate digest mismatch")
        if {k: v["dataset_sha256"] for k, v in banks.items()} != FROZEN_P2_DATASET_SHA256S:
            raise ValueError("C3-P2 bank digest mismatch")
        if p2 != json.loads(raw, object_pairs_hook=_unique_object) or p2["fast_max_new_tokens"] != 20:
            raise ValueError("C3-P2 certificate differs from the frozen release")
    original = [batch for e in (0, 1)
                for batch in data.make_c3p2_epoch_batches(banks[f"train_epoch{e}"]["rows"], e)]
    plan, summary = interleave_c3p2b_batches(original)
    tokens = sum(len(r["actor_ids"]) for batch in plan for r in batch)
    if require_frozen_p2_digests and tokens != EXPECTED_P2B_SUPERVISED_ACTOR_TOKENS:
        raise ValueError("Unexpected C3-P2b supervised token total")
    audit = verify_p2b_physical_binding_equivariance(
        banks, require_two_token_scope_bound=require_frozen_p2_digests)
    return dict(p2, protocol=ROUTE_C_C3P2B_PROTOCOL, passed=True,
                frozen_p2_cpu_certificate_sha256=frozen,
                implementation_files_sha256=current_p2b_implementation_files_sha256(),
                schedule_summary=summary, equivariance_audit=audit,
                total_supervised_actor_tokens=tokens, dev_openings=0, rloo_updates=0)


def certify_route_c_c3p2b_cpu(model, *, out_path=None, datasets_dir=None, require_frozen_p2_digests=True):
    """Build P2 once. Even certificate-only requests use the original on-disk loader."""
    if datasets_dir is None:
        with TemporaryDirectory() as directory:
            return certify_route_c_c3p2b_cpu(model, out_path=out_path, datasets_dir=directory,
                                            require_frozen_p2_digests=require_frozen_p2_digests)
    directory = Path(datasets_dir)
    p2_path = directory / _P2_CERTIFICATE
    if (p2_path.resolve() == _PUBLISHED_P2_CERTIFICATE.resolve()
            or (out_path is not None and Path(out_path).resolve() in (
                p2_path.resolve(), _PUBLISHED_P2_CERTIFICATE.resolve()))):
        raise ValueError("Cannot overwrite the frozen C3-P2 certificate")
    implementation = current_p2b_implementation_files_sha256()
    p2 = data.certify_route_c_c3p2_cpu(model, out_path=None, datasets_dir=directory)
    banks = data.load_c3p2_datasets(directory, p2)
    certificate = _certificate_from_banks(p2, banks, require_frozen_p2_digests=require_frozen_p2_digests)
    if certificate["implementation_files_sha256"] != implementation:
        raise ValueError("C3-P2b implementation changed during certification")
    training.write_json(p2_path, p2)
    local = directory / ROUTE_C_C3P2B_CPU_CERTIFICATE_NAME
    training.write_json(local, certificate)
    if out_path is not None and Path(out_path).resolve() != local.resolve():
        training.write_json(out_path, certificate)
    return certificate


_CATEGORIES = ("syntax_error", "exact", "exact_reorientation", "binding_correct_other_error",
               "binding_flipped_other_error", "wrong_scope")
_ID_KEYED = ("exact", "exact_reorientation")


def classify_check_prediction(row):
    """Partition CHECK predictions identically before and after JSON serialization."""
    if not row["check_syntax_valid"] or not row["operands"] or len(row["operands"]) != 7:
        return "syntax_error"
    ref, pred = list(row["expected_operands"]), list(row["operands"])
    flip = ref[0][0] + str(1 - int(ref[0][1]))
    if pred == ref:
        return "exact"
    if pred == [flip, *ref[4:], *ref[1:4]]:
        return "exact_reorientation"
    if pred[0] == ref[0]:
        return "binding_correct_other_error"
    if pred[0] == flip:
        return "binding_flipped_other_error"
    return "wrong_scope"


def summarize_p2b_cube_diagnostics(predictions):
    """Measure binding errors without changing any gate denominator."""
    counts, correct = (dict.fromkeys(_CATEGORIES, 0) for _ in range(2))
    groups = defaultdict(Counter)
    for row in predictions:
        cat = classify_check_prediction(row)
        verb_ok = row["verb"] == row["first_verb"]
        counts[cat] += 1
        correct[cat] += int(verb_ok)
        label = row["expected_operands"][0]
        pred = row["operands"][0] if cat != "syntax_error" else "--"
        groups[label].update(dict(
            count=1, scope_letter_accuracy=int(pred[0] == label[0]),
            binding_bit_accuracy=int(pred[1] == label[1]), scope_bound_accuracy=int(pred == label),
            exact_operand_tuple_rate=int(cat == "exact"), exact_reorientation_rate=int(cat == "exact_reorientation"),
            first_verb_accuracy=int(verb_ok)))
    by_scope = {}
    for label in ("T0", "T1", "Q0", "Q1"):
        if label in groups:
            n = groups[label]["count"]
            by_scope[label] = dict(count=n, **{k: v / n for k, v in groups[label].items() if k != "count"})
    errors = len(predictions) - counts["exact"]
    pure = counts["exact_reorientation"]
    wrong = pure + counts["binding_flipped_other_error"] + counts["wrong_scope"]
    decomposition = dict(counts=counts, non_exact_count=errors, correct_verbs_by_type=correct,
                         pure_binding_flip_share=pure / max(errors, 1),
                         any_wrong_binding_error_share=wrong / max(errors, 1),
                         id_keyed_up_to_exchange_rate=(counts["exact"] + pure) / max(len(predictions), 1))
    return dict(error_decomposition=decomposition, by_scope_bound=by_scope)


def _percentile(ordered, q):
    position = (len(ordered) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def summarize_paired_layout_equivariance(standard_predictions, reordered_predictions, parent_by_key, *,
                                         bootstrap_resamples=2000, seed=20261230, expected_parents=48):
    """Pair by physical evidence, resampling whole parents with equal parent weights."""
    left, right = map(_index_pairs, (standard_predictions, reordered_predictions))
    if (not left or left.keys() != right.keys() or left.keys() != parent_by_key.keys()
            or type(bootstrap_resamples) is not int or bootstrap_resamples < 1):
        raise ValueError("Expected complete one-to-one layout pairs and positive bootstrap size")
    by_parent = defaultdict(Counter)
    for key, a in left.items():
        b = right[key]
        ca, cb = classify_check_prediction(a), classify_check_prediction(b)
        by_parent[parent_by_key[key]].update(dict(
            pairs=1, both_exact_operand_tuple=int(ca == cb == "exact"),
            both_correct_binding_bit=int(all(c in ("exact", "binding_correct_other_error") for c in (ca, cb))),
            verb_agreement=int(a["first_verb"] is not None and a["first_verb"] == b["first_verb"]),
            both_correct_verb=int(a["first_verb"] == a["verb"] and b["first_verb"] == b["verb"]),
            both_id_keyed_up_to_exchange=int(ca in _ID_KEYED and cb in _ID_KEYED)))
    if (None in by_parent or (expected_parents is not None and (
            len(by_parent) != expected_parents or len(left) != 1536
            or any(c["pairs"] != 32 for c in by_parent.values())))):
        raise ValueError("Incomplete TRAIN-val parent clusters")
    clusters = [by_parent[k] for k in sorted(by_parent)]
    n = len(clusters)
    rng = Random(seed)
    # Share bootstrap draws across metrics and order clusters independently of input order.
    draws = [rng.choices(range(n), k=n) for _ in range(bootstrap_resamples)]
    overall, clustered = {}, {}
    for metric in clusters[0]:
        if metric == "pairs":
            continue
        overall[metric] = sum(c[metric] for c in clusters) / len(left)
        rates = [c[metric] / c["pairs"] for c in clusters]
        distribution = sorted(fmean(rates[i] for i in sample) for sample in draws)
        clustered[metric] = dict(mean=fmean(rates), min=min(rates), max=max(rates),
                                 ci95=[_percentile(distribution, q) for q in (.025, .975)])
    return dict(pairs=len(left), parents=n, overall=overall, parent_clustered=clustered,
                bootstrap_resamples=bootstrap_resamples, seed=seed)


_STAGES = ("canary", "train", "diag_eval", "exec_eval")
_BINDINGS = ("source_adapter_sha256", "source_parent_ledger_sha256",
             "cpu_certificate_sha256", "implementation_files_sha256", "synthetic")
_SECONDS_PER_GPU_H = 3600 / PROD_WORLD_SIZE


def c3p2b_repricing(canary_gpu_h, train_proj_gpu_h, diag_eval_proj_gpu_h, exec_eval_proj_gpu_h):
    """Preserve the execution reserve even if its projected cost is lower."""
    costs = (canary_gpu_h, train_proj_gpu_h, diag_eval_proj_gpu_h, exec_eval_proj_gpu_h)
    if not all(map(_hours, costs)):
        raise ValueError("Invalid C3-P2b projection")
    caps = ROUTE_C_C3P2B_STAGE_CAPS
    # Exact decimal comparisons admit the prospective 0.20 + 1.35 + 0.50 boundary.
    before_exec = sum(Decimal(str(value)) for value in costs[:3])
    total = before_exec + Decimal(str(exec_eval_proj_gpu_h))
    ceiling = Decimal(str(caps["total"]))
    passed = (canary_gpu_h <= caps["canary"] and train_proj_gpu_h <= caps["train"]
              and before_exec <= ceiling - Decimal(str(caps["exec_eval"])) and total <= ceiling)
    return dict(train_proj_gpu_h=train_proj_gpu_h, diag_eval_proj_gpu_h=diag_eval_proj_gpu_h,
                exec_eval_proj_gpu_h=exec_eval_proj_gpu_h, total_proj_gpu_h=float(total), repricing_passed=passed)


def check_c3p2b_budget(stage, prior_gpu_hours, pending=0.):
    """Only evaluations inherit settled underspend. Keep 0.95 GPU-h for execution."""
    if stage not in _STAGES or not _hours(prior_gpu_hours) or not _hours(pending):
        raise ValueError("Invalid C3-P2b GPU-hour reservation")
    caps = ROUTE_C_C3P2B_STAGE_CAPS
    remaining = Decimal(str(caps["total"])) - Decimal(str(prior_gpu_hours))
    if stage in ("canary", "train"):
        remaining = min(remaining, Decimal(str(caps[stage])))
    elif stage == "diag_eval":
        remaining -= Decimal(str(caps["exec_eval"]))
    if Decimal(str(pending)) > remaining:
        raise ValueError("C3-P2b GPU-hour budget exceeded")
    return float(remaining)


def _reservation(ledger_id, stage, events):
    if (len(events) >= len(_STAGES) or stage != _STAGES[len(events)]
            or any(e["status"] != "completed" for e in events)):
        raise ValueError("Duplicate, failed or out-of-order C3-P2b stage")
    if stage == "train" and events[0]["metadata"]["repricing_passed"] is not True:
        raise ValueError("C3-P2b canary repricing failed")
    if stage == "exec_eval" and events[2]["metadata"]["p2_g1_passed"] is not True:
        raise ValueError("C3-P2b execution requires a passing P2-G1 receipt")
    prior = math.fsum(e["gpu_hours"] for e in events)
    # Sum measured wall seconds before conversion to avoid rounding at the reserve boundary.
    elapsed = math.fsum(e["wall_seconds"] for e in events)
    allowance = check_c3p2b_budget(stage, elapsed / _SECONDS_PER_GPU_H)
    wall = allowance * _SECONDS_PER_GPU_H
    if wall <= ROUTE_C_C3P2B_MARGIN_SECONDS:
        raise ValueError("Insufficient C3-P2b time for settlement")
    return dict(ledger_id=ledger_id, stage=stage, status="reserved", world_size=PROD_WORLD_SIZE,
                prior_gpu_hours=prior, pending_gpu_hours=allowance, gpu_hours=allowance,
                wall_allowance=wall)


def _overrun(reservation, seconds):
    return (seconds > reservation["wall_allowance"]
            or reservation["prior_gpu_hours"] + seconds / _SECONDS_PER_GPU_H
            > ROUTE_C_C3P2B_STAGE_CAPS["total"])


def _canary_prices(charge, metadata):
    return c3p2b_repricing(charge, metadata.get("train_proj_gpu_h"),
                           metadata.get("diag_eval_proj_gpu_h"), metadata.get("exec_eval_proj_gpu_h"))


def _check_metadata(stage, metadata, charge, binding, events):
    if not isinstance(metadata, dict):
        raise ValueError("Invalid C3-P2b completion metadata")
    json.dumps(metadata, allow_nan=False, sort_keys=True)
    adapter = metadata.get("adapter_sha256")
    if stage == "canary":
        prices = _canary_prices(charge, metadata)
        if (metadata.get("repricing_passed") is not prices["repricing_passed"]
                or not _hours(metadata.get("total_proj_gpu_h"))
                or metadata["total_proj_gpu_h"] != prices["total_proj_gpu_h"]
                or metadata.get("adapter_sha256", binding["source_adapter_sha256"])
                != binding["source_adapter_sha256"]):
            raise ValueError("Inconsistent C3-P2b canary repricing or source adapter")
    elif stage == "train":
        if not valid_sha256(adapter) or adapter == binding["source_adapter_sha256"]:
            raise ValueError("Missing or unchanged C3-P2b trained adapter")
    else:
        if "adapter_sha256" in metadata and adapter != events[1]["metadata"]["adapter_sha256"]:
            raise ValueError("C3-P2b evaluation adapter mismatch")
        if stage == "diag_eval" and (type(metadata.get("p2_g1_passed")) is not bool
                                     or not valid_sha256(metadata.get("diag_gate_receipt_sha256"))):
            raise ValueError("Invalid C3-P2b diagnostic receipt metadata")


def _snapshot(ledger_id, binding, events):
    """Replay the entire ordered campaign, including any unfinished reservation."""
    if (not isinstance(ledger_id, str) or not ledger_id or not isinstance(events, list)
            or not all(valid_sha256(binding[k]) for k in _BINDINGS[:3])
            or binding["implementation_files_sha256"] != current_p2b_implementation_files_sha256()
            or type(binding["synthetic"]) is not bool):
        raise ValueError("Invalid C3-P2b ledger identity or implementation digest")
    if not binding["synthetic"] and (binding["source_adapter_sha256"] != SOURCE_ADAPTER_SHA256
                                     or binding["source_parent_ledger_sha256"] != SOURCE_PARENT_LEDGER_SHA256):
        raise ValueError("C3-P2b requires the frozen Route B source")
    spent = dict.fromkeys(_STAGES, 0.)
    for i, event in enumerate(events):
        stage, status = event["stage"], event["status"]
        expected = _reservation(ledger_id, stage, events[:i])
        if status != "reserved":
            seconds = event["wall_seconds"]
            if (status not in ("failed", "over_budget", "completed") or not _hours(seconds)
                    or (status == "over_budget") != _overrun(expected, seconds)):
                raise ValueError("Inconsistent C3-P2b measured status")
            charge = seconds / _SECONDS_PER_GPU_H
            expected.update(status=status, wall_seconds=seconds, gpu_hours=charge)
            if status == "completed":
                _check_metadata(stage, event["metadata"], charge, binding, events)
                expected["metadata"] = event["metadata"]
            else:
                expected["p2_g3"] = evaluate_p2_g3(None, technical_stop=True)
        if _digest(event) != _digest(expected):
            raise ValueError("Inconsistent C3-P2b reservation or settlement")
        spent[stage] = event["gpu_hours"]
    result = dict(protocol=ROUTE_C_C3P2B_PROTOCOL, ledger_id=ledger_id, **binding,
                  caps=dict(ROUTE_C_C3P2B_STAGE_CAPS), schedule=dict(ROUTE_C_C3P2_SCHEDULE),
                  events=events, stage_spent=spent, total_spent=math.fsum(spent.values()))
    return dict(result, ledger_sha256=_digest(result))


class RouteCC3P2BLedger:
    """One locked campaign with rollback-resistant markers for the three paid continuations."""

    def __init__(self, path=ROUTE_C_C3P2B_LEDGER_NAME, *, synthetic=False):
        self.path = Path(path)
        self.synthetic = synthetic
        if (self.path.name in ("xpsr96_gpu_hours.json", "xpsr96_adapter.json")
                or self.path.name.startswith(("xpsr96_route_a_", "xpsr96_route_b_",
                                             "xpsr96_route_c_c3p1_", "xpsr96_route_c_c3p2_"))):
            raise ValueError("Legacy, Route A, Route B, C3-P1 and C3-P2 records are closed")
        self.lock_path = self.path.with_name(ROUTE_C_C3P2B_LEDGER_NAME + ".lock")
        self.receipt_path = self.path.with_name(ROUTE_C_C3P2B_DIAG_GATE_RECEIPT_NAME)
        self.key_path = self.path.with_name(ROUTE_C_C3P2B_RECEIPT_KEY_NAME)
        self.marker_paths = dict(train=self.path.with_name(ROUTE_C_C3P2B_TRAIN_MARKER_NAME),
                                 diag_eval=self.path.with_name(ROUTE_C_C3P2B_DIAG_EVAL_MARKER_NAME),
                                 exec_eval=self.path.with_name(ROUTE_C_C3P2B_EXEC_EVAL_MARKER_NAME))
        self._check_paths()

    def _check_paths(self):
        paths = (self.path, self.lock_path, self.receipt_path, self.key_path, *self.marker_paths.values())
        if (len(set(paths)) != len(paths) or any(p.is_symlink() for p in self.path.parents)
                or any(p.is_symlink() or (p.exists() and (not p.is_file() or p.stat().st_nlink != 1))
                       for p in paths)):
            raise ValueError("Expected independent regular C3-P2b campaign files")

    def _marker(self, stage, ledger_id, binding, events):
        return dict(stage=stage, ledger_id=ledger_id, ledger_name=self.path.name,
                    binding_sha256=_digest(binding), prior_events_sha256=_digest(events[:_STAGES.index(stage)]))

    def read(self):
        self._check_paths()
        if not self.path.exists():
            if self.key_path.exists() or any(p.exists() for p in self.marker_paths.values()):
                raise ValueError("Missing C3-P2b ledger after a consumed attempt")
            return dict(protocol=ROUTE_C_C3P2B_PROTOCOL, ledger_id=uuid4().hex, events=[],
                        caps=dict(ROUTE_C_C3P2B_STAGE_CAPS), schedule=dict(ROUTE_C_C3P2_SCHEDULE),
                        stage_spent=dict.fromkeys(_STAGES, 0.), total_spent=0.)
        state = _read_record(self.path)
        try:
            binding = {k: state[k] for k in _BINDINGS}
            ledger_id, events = state["ledger_id"], state["events"]
            expected = _snapshot(ledger_id, binding, events)
            if not events or state["synthetic"] is not self.synthetic or _digest(state) != _digest(expected):
                raise ValueError("Inconsistent C3-P2b ledger identity, totals or digest")
        except (KeyError, TypeError, ArithmeticError) as exc:
            raise ValueError("Malformed C3-P2b ledger") from exc
        for stage, path in self.marker_paths.items():
            if _STAGES.index(stage) < len(events):
                if _read_record(path) != self._marker(stage, ledger_id, binding, events):
                    raise ValueError(f"C3-P2b {stage} consumption marker mismatch")
            elif path.exists():
                raise ValueError(f"C3-P2b {stage} already consumed")
        return expected

    def verify_no_overruns(self):
        state = self.read()
        for event in state["events"]:
            if event["status"] in ("reserved", "over_budget"):
                raise ValueError(f"C3-P2b locked by {event['status']} stage")
        return state

    def _verify_gate_receipt(self, state):
        diag = state["events"][2]["metadata"]
        receipt = _read_record(self.receipt_path, diag["diag_gate_receipt_sha256"])
        if (not verify_c3p2b_diag_receipt(receipt, self.key_path)
                or receipt.get("p2_g1_passed") is not True or receipt.get("ledger_id") != state["ledger_id"]
                or receipt.get("protocol", ROUTE_C_C3P2B_PROTOCOL) != ROUTE_C_C3P2B_PROTOCOL
                or ("p2_g1" in receipt and (not isinstance(receipt["p2_g1"], dict)
                                            or receipt["p2_g1"].get("passed") is not True))
                or receipt.get("adapter_sha256") != state["events"][1]["metadata"]["adapter_sha256"]):
            raise ValueError("C3-P2b diagnostic gate receipt does not authorize execution")

    @contextmanager
    def stage(self, stage, *, source_adapter_sha256, source_parent_ledger_sha256,
              cpu_certificate_sha256, implementation_files_sha256=None, world_size=PROD_WORLD_SIZE,
              prior_gpu_hours=0., preflight=None):
        """Validate inputs under lock, reserve, then charge through final artifact publication."""
        if (training.rank() != 0 or type(world_size) is not int or world_size != PROD_WORLD_SIZE
                or not _hours(prior_gpu_hours)):
            raise ValueError("Expected a rank-zero C3-P2b writer and four ranks")
        if implementation_files_sha256 is None:
            implementation_files_sha256 = current_p2b_implementation_files_sha256()
        binding = dict(source_adapter_sha256=source_adapter_sha256, synthetic=self.synthetic,
                       source_parent_ledger_sha256=source_parent_ledger_sha256,
                       cpu_certificate_sha256=cpu_certificate_sha256,
                       implementation_files_sha256=deepcopy(implementation_files_sha256))
        self._check_paths()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(self.lock_path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not os.path.samestat(os.fstat(lock.fileno()), self.lock_path.stat()):
                raise ValueError("C3-P2b lock changed during acquisition")
            state = self.verify_no_overruns()
            events, ledger_id = state["events"], state["ledger_id"]
            if prior_gpu_hours not in (0., state["total_spent"]):
                raise ValueError("C3-P2b prior must match the settled ledger")
            if events and any(state[k] != v for k, v in binding.items()):
                raise ValueError("C3-P2b source, certificate or implementation binding changed")
            event = _reservation(ledger_id, stage, events)
            reserved = _snapshot(ledger_id, binding, [*events, event])
            ticket = dict(ledger_id=ledger_id, remaining=event["gpu_hours"], **deepcopy(binding),
                          wall_allowance=event["wall_allowance"], prior_gpu_hours=state["total_spent"])
            for prior in events:
                ticket[prior["stage"] + "_metadata"] = deepcopy(prior["metadata"])
            if stage == "exec_eval":
                self._verify_gate_receipt(state)
            elif events:
                _read_receipt_key(self.key_path)
            if preflight is not None:
                preflight(deepcopy(ticket))
            if not events:
                _create_receipt_key(self.key_path)
            if stage in self.marker_paths:
                _publish_once(self.marker_paths[stage], self._marker(stage, ledger_id, binding, events))
            training.write_json(self.path, reserved)
            start = time.perf_counter()
            ticket.update(start=start, deadline=start + event["wall_allowance"] - ROUTE_C_C3P2B_MARGIN_SECONDS)

            def measure():
                seconds = time.perf_counter() - start
                charge = seconds / _SECONDS_PER_GPU_H
                cumulative = math.fsum([e["gpu_hours"] for e in events] + [charge])
                ticket.update(wall_seconds=seconds, gpu_hours=charge, cumulative_total_spent=cumulative)
                event.update(wall_seconds=seconds, gpu_hours=charge)
                if _overrun(event, seconds):
                    event["status"] = "over_budget"
                    raise TimeoutError("C3-P2b GPU-hour limit reached")
                return charge

            success = False
            try:
                yield ticket
                if self.read() != reserved:
                    raise ValueError("C3-P2b reservation changed during execution")
                success = True
            finally:
                event["status"] = "failed"
                try:
                    work_charge = measure()
                    if success:
                        metadata = ticket.get("metadata", {})
                        try:
                            if callable(metadata):
                                metadata = metadata(ticket)
                            _check_metadata(stage, metadata, work_charge, binding, events)
                        finally:
                            # A failed or slow publication must still consume the measured time.
                            final_charge = measure()
                        if stage == "canary":
                            metadata = dict(metadata, **_canary_prices(final_charge, metadata))
                        event.update(status="completed", metadata=metadata)
                        ticket["metadata"] = metadata
                finally:
                    if event["status"] in ("failed", "over_budget"):
                        event["p2_g3"] = evaluate_p2_g3(None, technical_stop=True)
                    self._check_paths()
                    training.write_json(self.path, _snapshot(ledger_id, binding, [*events, event]))
