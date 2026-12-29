"""Local B1b CPU qualification, four-rank canary, SFT and frozen DEV batteries."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
import gc
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

from .. import _g1_training as training
from ..canary import G0_VRAM_LIMIT
from ..g2a_v3.neural_protocol import LOCKED_G0_DIGESTS, tokenizer_provenance
from . import domain_views as views, neural_data, neural_eval as ev, neural_train as nt, route_b_data as data
from .certify import PINNED_QWEN3_4B_ASSET_SHA256
from .families import generate_xpsr96_worlds
from .neural_cli import _path
from .neural_data import _digest, build_pin_orbit_tasks
from .neural_protocol import (
    MAX_MODEL_WINDOW, MAX_NEW_TOKENS, NEURAL_ARMS, PROD_WORLD_SIZE,
    _hours, _unique_object, load_xpsr_tokenizer, valid_sha256, verify_xpsr_tokenizer,
)
from .neural_train import (
    adapter_path, check_deadline, load_xpsr_model, production_monitor, xpsr_distributed,
    xpsr_generate_batch,
)
from .route_b_protocol import (
    ROUTE_B_CAPS, ROUTE_B_PROD_SCHEDULE, ROUTE_B_PROTOCOL, ROUTE_B_STAGE1_CAP,
    ROUTE_B_EVAL_COMPLETION_MARGIN_SECONDS, ROUTE_B_EVAL_COMPLETION_PROTOCOL,
    RouteBEvalCompletionLedger, build_eval_completion_authorization,
    RouteBBudgetLedger, canary_metadata, check_route_b_budget, classify_syntax_failure,
    evaluate_gate_m, sft_metadata,
)

_IDENTITY = ("dataset_sha256", "world_ids_sha256", "world_specs_sha256", "semantic_keys_sha256")
_CERTIFICATE = "xpsr96_route_b_cpu_certificate.json"
_HARDWARE = ("gpu_count", "gpu_uuids", "four_gpu_profile", "nvml_peak_bytes", "nvml_peak_gb")
_SFT_ROLE = "route_b_production_sft"
_CANARY_ROLE = "route_b_canary"
# EOS-inclusive totals on the pinned DEV paths with paid symbolic writes.
_SYMBOLIC_TOKENS = dict(ordinary=104288, restored_t6=19380, pin_orbit=100576, permuted=18300)


def _schedule_ok(stamp):
    return all(type(stamp.get(k)) is type(v) and stamp[k] == v
               for k, v in ROUTE_B_PROD_SCHEDULE.items())


def _identity(bank, arm, tokenizer):
    if (bank["arm"] != arm or bank["protocol"] != ROUTE_B_PROTOCOL
            or bank["split"] != "xpsr_train_b1b" or bank["conflicts"] != 0
            or bank["n_parents_per_domain"] != 64 or bank["sft_rows"] != 8192
            or bank["tokenizer"] != tokenizer_provenance(tokenizer)):
        raise ValueError("Expected a certified B1b TRAIN bank")
    return {k: bank[k] for k in _IDENTITY}


def _matched(identities):
    return (set(identities) == set(NEURAL_ARMS)
            and all(valid_sha256(d[k]) for d in identities.values() for k in _IDENTITY)
            and len({d["dataset_sha256"] for d in identities.values()}) == len(NEURAL_ARMS)
            and all(len({d[k] for d in identities.values()}) == 1 for k in _IDENTITY[1:]))


def _preflight_ok(p):
    return (p["passed"] is True and p["train_worlds"] == 768 and p["dev_worlds"] == 96
            and p["bounded_max_worlds"] == 864 and p["prompt_overflows"] == 0
            and 0 < p["memory_tokens"] <= 288 and 0 < p["max_action_tokens"] <= MAX_NEW_TOKENS
            and 0 < p["bounded_max_tokens"] <= p["max_prompt_tokens"]
            and max(p["max_prompt_tokens"], p["max_reachable_tokens"]) + MAX_NEW_TOKENS
            == p["max_reserved_tokens"] <= MAX_MODEL_WINDOW)


def _training_ok(stamp, canary):
    updates = 8 if canary else ROUTE_B_PROD_SCHEDULE["sft_updates"]
    rows = updates * ROUTE_B_PROD_SCHEDULE["batch_size"]
    return (_schedule_ok(stamp) and stamp["protocol"] == ROUTE_B_PROTOCOL
            and stamp["synthetic"] is False and stamp["digests"] == LOCKED_G0_DIGESTS
            and stamp["pinned_tokenizer_verified"] is True and stamp["max_grad_norm"] == 1.
            and stamp["checkpoint_role"] == (_CANARY_ROLE if canary else _SFT_ROLE)
            and type(stamp["micro_batch_size"]) is int and stamp["micro_batch_size"] > 0
            and type(stamp["completed_updates"]) is int and stamp["completed_updates"] == updates
            and type(stamp["rows_seen"]) is int and stamp["rows_seen"] == rows
            and len(stamp["loss_curve"]) == updates
            and all(type(x) is float and math.isfinite(x) for x in stamp["loss_curve"])
            and nt._positive(stamp["wall_seconds"]) and nt._positive(stamp["rows_per_sec"])
            and math.isclose(stamp["rows_per_sec"] * stamp["wall_seconds"], rows)
            and all(valid_sha256(stamp[k]) for k in (*_IDENTITY, "adapter_sha256"))
            and nt._hardware_ok(stamp) and stamp["nvml_peak_bytes"] <= G0_VRAM_LIMIT)


def _symbolic_lengths(tokenizer, shard):
    """Reprice only paid O1 -> L/W completions on the frozen teacher paths."""
    action = neural_data._TokenAudit(tokenizer).action
    costs = {}
    for w in generate_xpsr96_worlds():
        if w.shock != "steady":
            continue
        for scope in ("T", "Q"):
            units, p = w.spec.units, w.spec.parameter(scope)
            native = views.ast_to_wire(views.make_program(w.domain, p, units))
            reading = views.observe(w.domain, p, units, 1)
            symbolic = data.paid_q1(w.domain, units, reading)
            for verb in ("L", "W"):
                key = neural_data._json([verb, scope, native])
                costs[key] = len(action(neural_data._json([verb, scope, symbolic])))

    def price(path):
        lengths = []
        for i, wire in enumerate(path):
            paid = i and path[i - 1] in ('["O","T",1]', '["O","Q",1]')
            lengths.append(costs[wire] if paid else len(action(wire)))
        return tuple(lengths)

    rollouts = [(name, [price(path) for path in paths])
                for name, paths in neural_data._teacher_actions(shard)]
    return dict(shard=shard, rollouts=rollouts)


def _projection(report):
    """Retain both frozen DEV estimates. Price a full 256-update epoch per arm."""
    result = nt._projection(report)
    seconds = report["setup_seconds"] + ROUTE_B_PROD_SCHEDULE["sft_rows"] / nt._throughputs(report)["rows_per_sec"]
    sft = nt._CONTINGENCY * (nt._FIXED_GPU_H + len(NEURAL_ARMS) * seconds * PROD_WORLD_SIZE / 3600)
    result.update(sft_proj_gpu_h=sft,
                  total_proj_gpu_h=report["canary_gpu_h"] + sft + result["eval_proj_gpu_h"])
    return result


def _canary_checks(r):
    tok, banks = r["tokenizer"], r["datasets"]
    # Only canary attempts can precede the qualifying canary in this ledger.
    prior = r["prior_gpu_hours"]
    width = r["eval_batch_size"]
    batch = width * PROD_WORLD_SIZE
    expected = math.ceil(nt._MIN_TURNS / batch) * batch
    times = ("sft_wall_seconds", "eval_wall_seconds", "prefill_wall_seconds")
    return dict(
        pinned=(tok["pinned"] is True and tok["assets_verified"] is True
                and tok["asset_sha256"] == PINNED_QWEN3_4B_ASSET_SHA256
                and all(tok[k] == v for k, v in LOCKED_G0_DIGESTS.items())),
        full_preflight=(_preflight_ok(r["preflight"]) and valid_sha256(r["cpu_certificate_sha256"])),
        matched_banks=(_matched(banks) and all(r[k] == banks["hegel"][k] for k in _IDENTITY)),
        sft=(_training_ok(r, True) and r["arm"] == "hegel" and r["canary_rows"] == 256
             and r["overflow_skips"] == 0),
        reload=(r["greedy_parity"] is True and r["adapter_sha256"] == r["reload_sha256"]),
        inference=(type(width) is int and 1 <= width <= 96 and r["canary_timed_turns"] == expected
                   and r["min_new_tokens"] == nt._MATURE_LENGTH
                   and r["canary_decode_tokens"] == expected * nt._MATURE_LENGTH
                   and r["long_prompt_tokens"] == 795 and r["long_prompt_batch_size"] == width
                   and r["terminal_scoring_batch_size"] == 2 * width
                   and nt._teacher_budget_ok(r["canonical_teacher_budget"], width, pinned=True)
                   and nt._teacher_budget_ok(r["teacher_budget"], width)
                   and all(r["teacher_budget"]["by_battery"][name]["actor_tokens"] == count
                           for name, count in _SYMBOLIC_TOKENS.items())
                   and r["teacher_budget"]["slowest_rank_forward_steps"]
                   >= r["canonical_teacher_budget"]["slowest_rank_forward_steps"]),
        measurements=(all(nt._positive(r[k]) for k in times) and nt._positive(r["setup_seconds"])
                      and r["canary_wall_seconds"] >= r["setup_seconds"] + sum(r[k] for k in times)
                      and r["wall_seconds"] == r["sft_wall_seconds"]
                      and r["eval_seconds"] == r["eval_wall_seconds"]
                      and all(r[k] == v for k, v in nt._throughputs(r).items())
                      and all(r[k] == v for k, v in _projection(r).items())),
        canary_cap=(0 < r["canary_gpu_h"] and prior + r["canary_gpu_h"] <= ROUTE_B_CAPS["canary"]
                    and r["canary_gpu_h"] == r["canary_wall_seconds"] * PROD_WORLD_SIZE / 3600),
        sft_cap=0 < r["sft_proj_gpu_h"] <= ROUTE_B_CAPS["sft"],
        eval_cap=0 < r["eval_proj_gpu_h"] <= ROUTE_B_CAPS["eval"],
        stage1_cap=0 < r["total_proj_gpu_h"] and prior + r["total_proj_gpu_h"] <= ROUTE_B_STAGE1_CAP,
        total_cap=0 <= prior and prior + r["total_proj_gpu_h"] <= ROUTE_B_CAPS["total"],
    )


def require_route_b_canary(report, *, ledger=None):
    """Recompute all raw qualification checks and authenticate the exact settled report."""
    if isinstance(report, (str, Path)):
        ledger = RouteBBudgetLedger.for_run(Path(report).parent, ledger)
        report = json.loads(_path(report).read_text(encoding="utf-8"))
    try:
        valid = (report["passed"] is True and report["checks"] == _canary_checks(report)
                 and all(ok is True for ok in report["checks"].values()))
    except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError):
        valid = False
    if not valid or ledger is None:
        raise ValueError("A passing, settled Route B hardware canary is required")
    campaign = ledger if isinstance(ledger, RouteBBudgetLedger) else RouteBBudgetLedger(ledger)
    campaign.verify_completed_canary(report)
    return report


def _qualification(report, campaign, width, key):
    payload = None
    with training.sync_errors():
        if training.rank() == 0:
            campaign.verify_no_overruns()
            validated = require_route_b_canary(report, ledger=campaign)
            payload = json.dumps(validated, allow_nan=False, sort_keys=True)
    snapshot = json.loads(training.gather(payload)[0])
    with training.sync_errors():
        if (training.world_size() != PROD_WORLD_SIZE or type(width) is not int
                or width != snapshot[key]):
            raise ValueError("Launch must match the four-card Route B canary")
    return snapshot


@contextmanager
def _budget(campaign, stage, prior, *, report=None, arm=None):
    """Use the frozen forward-pass watchdog with a separate Route B reservation."""
    size = training.world_size()
    with ExitStack() as stack:
        writer = None
        with training.sync_errors():
            if training.rank() == 0:
                pending = ledger_id = None
                if report is not None:
                    ledger_id = report["ledger_id"]
                    pending = report[stage + "_proj_gpu_h"] / (len(NEURAL_ARMS) if stage == "sft" else 1)
                writer = stack.enter_context(campaign.stage(
                    stage, world_size=size, prior_gpu_hours=prior, pending=pending,
                    ledger_id=ledger_id, canary_report=report, arm=arm))
        local = training.gather(writer)[0]
        if writer is not None:
            local = writer
        deadline = nt._DEADLINE.set(local["start"] + local["remaining"] * 3600 / size)
        try:
            with training.sync_errors():
                check_deadline()
            yield local
            with training.sync_errors():
                check_deadline()
        finally:
            nt._DEADLINE.reset(deadline)
        with training.sync_errors():
            stack.close()
        local.update(training.gather(writer)[0])


def _save_adapter(bundle, path, stamp):
    import torch

    with training.sync_errors():
        check_deadline()
        if training.rank() == 0:
            weights = {k: v.detach().cpu() for k, v in bundle.trainable.items()}
            if training.weights_sha256(weights) != stamp["adapter_sha256"]:
                raise ValueError("Adapter changed before checkpointing")
            with training.atomic_file(path) as tmp:
                torch.save(dict(metadata=stamp, weights=weights), tmp)
            training.write_json(path.with_name("xpsr96_adapter.json"), stamp)


def _read_adapter(bundle, path, arm, *, synthetic=False, canary=False):
    """Admit both copies of the evidence and retain exactly the tensors checked."""
    import torch

    with training.sync_errors():
        path = _path(path)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        stamp, weights = payload["metadata"], payload["weights"]
        if (stamp.get("protocol") != ROUTE_B_PROTOCOL or arm not in NEURAL_ARMS
                or stamp.get("arm") != arm or stamp.get("synthetic") is not synthetic
                or stamp.get("digests") != getattr(bundle, "digests", {})
                or weights.keys() != bundle.trainable.keys()
                or training.weights_sha256(weights) != stamp.get("adapter_sha256")):
            raise ValueError("Invalid Route B adapter identity or SHA-256")
        if synthetic:
            valid = bundle.device.type == "cpu" and stamp.get("checkpoint_role") == "synthetic"
        else:
            try:
                valid = bundle.dtype == torch.float16 and _training_ok(stamp, canary)
            except (KeyError, TypeError, ArithmeticError):
                valid = False
        if not valid:
            raise ValueError("Invalid Route B adapter profile or schedule")
        sidecar = _path(path.with_name("xpsr96_adapter.json"))
        if not sidecar.is_file() or json.loads(sidecar.read_text(encoding="utf-8")) != stamp:
            raise ValueError("Adapter sidecar mismatch")
        for name, p in bundle.trainable.items():
            if weights[name].shape != p.shape or weights[name].dtype != p.dtype:
                raise ValueError("Adapter layout mismatch")
    return stamp, weights


def load_route_b_adapter(bundle, path, *, arm, synthetic=False, ledger=None):
    stamp, weights = _read_adapter(bundle, path, arm, synthetic=synthetic)
    if not synthetic:
        with training.sync_errors():
            if training.rank() == 0:
                if ledger is None:
                    raise ValueError("Loading production weights requires the qualifying ledger")
                RouteBBudgetLedger.for_run(Path(path).parent, ledger).verify_completed_sft(arm, stamp)
    return nt._restore_adapter(bundle, stamp, weights, synthetic=synthetic)


def _fit_with_metrics(bundle, bank, *, synthetic=False, canary=False, **options):
    """Observe per-row log scores without changing the frozen token-mean optimizer."""
    import torch

    scores = nt._actor_scores
    batches = {}

    def observe(model, pairs):
        values = scores(model, pairs)
        # _fit holds every pair for the epoch. A scaler retry replaces the same
        # microbatch in place, so a rejected attempt contributes no extra mass.
        batches[id(pairs[0])] = (tuple(map(len, values)),
                                 torch.stack([x.detach().float().sum() for x in values]))
        return values

    with patch.object(nt, "_actor_scores", observe):
        stamp = nt._fit(bundle, bank, canary=canary, synthetic=synthetic, **options)
    with training.sync_errors():
        lengths = [n for sizes, _ in batches.values() for n in sizes]
        losses = (-torch.cat([v for _, v in batches.values()])).tolist()
        rows = bank["rows"][:stamp["rows_seen"]]
        if len(losses) != len(rows) // training.world_size():
            raise ValueError("Incomplete per-verb score accounting")
    # Restore the exact batch order to attribute each token-mean loss to its verbs.
    shards = training.gather(list(zip(lengths, losses, strict=True)))
    ordered = [pair for group in zip(*shards, strict=True) for pair in group]
    counts, contributions = Counter(), Counter()
    width = stamp["batch_size"]
    for start in range(0, len(rows), width):
        batch = ordered[start:start + width]
        denominator = sum(n for n, _ in batch) * stamp["completed_updates"]
        for row, (n, loss) in zip(rows[start:start + width], batch, strict=True):
            verb = json.loads(row["action_text"])[0]
            counts[verb] += n
            contributions[verb] += loss / denominator
    if not synthetic and not canary and counts != bank["verb_token_counts"]:
        raise ValueError("Training actor-token counts disagree with CPU certification")
    role = "synthetic" if synthetic else (_CANARY_ROLE if canary else _SFT_ROLE)
    stamp.update(protocol=ROUTE_B_PROTOCOL, checkpoint_role=role, actor_token_totals=sum(counts.values()),
                 verb_token_counts=dict(counts), verb_ce_contributions=dict(contributions),
                 world_specs_sha256=bank["world_specs_sha256"],
                 semantic_keys_sha256=bank.get("semantic_keys_sha256"))
    return stamp


def train_route_b_sft(arm, *, out_dir, model=None, datasets_dir=None, canary_report=None,
                      dataset=None, bundle=None, synthetic=False, sft_rows=8192, batch_size=32,
                      sft_updates=256, micro_batch_size=4, lr=1e-4, warmup_steps=32,
                      max_grad_norm=1., precision="fp16", require_pinned=True,
                      prior_gpu_hours=0., ledger=None):
    """Train a single fresh adapter. Only injected CPU fixtures can vary the recipe."""
    check_route_b_budget("sft", prior_gpu_hours)
    schedule = dict(lr=lr, warmup_steps=warmup_steps, sft_updates=sft_updates,
                    sft_rows=sft_rows, batch_size=batch_size, precision=precision)
    path = adapter_path(_path(out_dir), arm)
    with training.sync_errors():
        if path.exists() or path.with_name("xpsr96_adapter.json").exists():
            raise ValueError("Refusing to replace an existing checkpoint")
        if synthetic:
            if bundle is None or bundle.device.type != "cpu" or dataset is None:
                raise ValueError("Synthetic SFT needs an injected CPU model and dataset")
        elif (not _schedule_ok(schedule) or bundle is not None or dataset is not None
              or max_grad_norm != 1.):
            raise ValueError("Expected fresh Route B checkpoints and the frozen production schedule")
    if synthetic:
        budget = nullcontext()
    else:
        campaign = RouteBBudgetLedger.for_run(out_dir, ledger, canary_report)
        report = _qualification(canary_report, campaign, micro_batch_size, "micro_batch_size")
        budget = _budget(campaign, "sft", prior_gpu_hours, report=report, arm=arm)
    # The inner ledger must settle successfully before either file becomes public.
    with nt._stage_adapter(path) as staged, budget as ticket:
        with training.sync_errors():
            if not synthetic:
                dataset = data.load_route_b_dataset(_path(data.route_b_dataset_path(datasets_dir, arm)))
            if (dataset.get("protocol") != ROUTE_B_PROTOCOL or dataset.get("split") != data.SPLIT
                    or dataset.get("arm") != arm or dataset["sft_rows"] != sft_rows
                    or len(dataset["rows"]) != sft_rows or sft_rows != sft_updates * batch_size
                    or dataset.get("dataset_sha256") != _digest(
                        {k: v for k, v in dataset.items() if k != "dataset_sha256"})):
                raise ValueError("Wrong Route B TRAIN dataset, digest, arm or row count")
        profile = (arm, dataset["dataset_sha256"], schedule, micro_batch_size, max_grad_norm)
        if any(other != profile for other in training.gather(profile)):
            raise ValueError("SFT configuration differs across ranks")
        hardware = {}
        with nullcontext() if synthetic else production_monitor(training.device(), hardware):
            if not synthetic:
                bundle = load_xpsr_model(_path(model), precision=precision, require_pinned=True)
                with training.sync_errors():
                    if _identity(dataset, arm, bundle.tokenizer) != report["datasets"][arm]:
                        raise ValueError("Dataset differs from the qualified canary")
            stamp = _fit_with_metrics(bundle, dataset, synthetic=synthetic,
                                      micro_batch_size=micro_batch_size, sft_updates=sft_updates,
                                      batch_size=batch_size, lr=lr, warmup_steps=warmup_steps,
                                      max_grad_norm=max_grad_norm)
        if not synthetic:
            with training.sync_errors():
                stamp.update(hardware, ledger_id=ticket["ledger_id"])
                if not _training_ok(stamp, False) or stamp["adapter_sha256"] == report["adapter_sha256"]:
                    raise ValueError("Invalid production SFT evidence or reused canary weights")
                ticket["metadata"] = sft_metadata(stamp)
        _save_adapter(bundle, staged, stamp)
    return stamp


def _certificate(directory):
    path = _path(Path(directory) / _CERTIFICATE)
    cert = json.loads(path.read_text(encoding="utf-8"))
    if (cert["protocol"] != ROUTE_B_PROTOCOL or cert["split"] != data.SPLIT
            or cert["passed"] is not True or not _preflight_ok(cert["preflight"])):
        raise ValueError("Run build-datasets with the pinned tokenizer before the canary")
    return cert


def _parallel_preflight(model, directory, report):
    """Validate the CPU release and replay disjoint TRAIN and DEV blocks on all ranks."""
    with training.sync_errors():
        certificate = _certificate(directory)
        tokenizer = load_xpsr_tokenizer(_path(model))
        report["tokenizer"] = verify_xpsr_tokenizer(tokenizer, model, require_pinned=True)
        report["cpu_certificate_sha256"] = _digest(certificate)
        banks = {a: data.load_route_b_dataset(_path(data.route_b_dataset_path(directory, a)))
                 for a in NEURAL_ARMS}
        report["datasets"] = {a: _identity(b, a, tokenizer) for a, b in banks.items()}
        if (not _matched(report["datasets"])
                or any(b["seed"] != certificate["seed"] or
                       any(b[k] != certificate["datasets"][a][k] for k in _IDENTITY)
                       for a, b in banks.items())):
            raise ValueError("B1b banks differ from CPU release")
        shard = data.verify_route_b_shard(tokenizer, banks, seed=certificate["seed"],
                                          shard=(training.rank(), PROD_WORLD_SIZE))
    if len(set(training.gather(report["cpu_certificate_sha256"]))) != 1:
        raise ValueError("Ranks loaded different CPU releases")
    report["preflight"] = data.merge_route_b_preflight(training.gather(shard))
    if not _preflight_ok(report["preflight"]) or report["preflight"] != certificate["preflight"]:
        raise ValueError("B1b tokenizer or teacher replay failed")
    return banks["hegel"]


def run_route_b_canary(*, model, datasets_dir, out_dir, eval_batch_size=4, micro_batch_size=4,
                       require_pinned=True, prior_gpu_hours=0., ledger=None):
    """Measure eight updates, exact reload, full-window stress and mature greedy decoding."""
    import torch

    check_route_b_budget("canary", prior_gpu_hours)
    campaign = RouteBBudgetLedger.for_run(out_dir, ledger)
    profile = (eval_batch_size, micro_batch_size)
    if (training.world_size() != PROD_WORLD_SIZE or len(set(training.gather(profile))) != 1
            or any(type(n) is not int or n < 1 for n in profile) or eval_batch_size > 96):
        raise ValueError("Expected four ranks and matched positive batch sizes")
    path = _path(out_dir) / "xpsr96_route_b_canary_report.json"
    report = dict(protocol=ROUTE_B_PROTOCOL, passed=False, checks={}, prior_gpu_hours=prior_gpu_hours,
                  micro_batch_size=micro_batch_size, eval_batch_size=eval_batch_size)

    def finalize(settled):
        report.update(canary_wall_seconds=settled["wall_seconds"], canary_gpu_h=settled["gpu_hours"])
        report.update(nt._throughputs(report))
        report.update(_projection(report))
        report["checks"] = _canary_checks(report)
        report["passed"] = all(report["checks"].values())
        return canary_metadata(report)

    ticket = None
    try:
        with _budget(campaign, "canary", prior_gpu_hours) as ticket:
            report.update(prior_gpu_hours=ticket["prior_gpu_hours"], ledger_id=ticket["ledger_id"])
            bank = _parallel_preflight(model, datasets_dir, report)
            with production_monitor(training.device(), report) as memory:
                bundle = load_xpsr_model(model, require_pinned=True)
                report["setup_seconds"] = max(training.gather(time.perf_counter() - ticket["start"]))
                options = dict(ROUTE_B_PROD_SCHEDULE)
                del options["precision"], options["sft_rows"]
                stamp = _fit_with_metrics(bundle, bank, micro_batch_size=micro_batch_size,
                                          canary=True, **options)
                nt._sample_hardware(memory, report)
                stamp.update({key: report[key] for key in _HARDWARE}, ledger_id=ticket["ledger_id"])
                checkpoint = path.parent / "route_b_canary" / "adapter.pt"
                _save_adapter(bundle, checkpoint, stamp)
                report.update(stamp, canary_rows=stamp["rows_seen"], sft_wall_seconds=stamp["wall_seconds"])
                with training.sync_errors():
                    probes = [r["prompt_text"] for r in bank["rows"][:4]]
                    before = xpsr_generate_batch(bundle, probes)
                    with torch.no_grad():
                        for param in bundle.trainable.values():
                            param.zero_()
                verified = _read_adapter(bundle, checkpoint, "hegel", canary=True)
                restored = nt._restore_adapter(bundle, *verified)
                with training.sync_errors():
                    after = xpsr_generate_batch(bundle, probes)
                report["greedy_parity"] = all(training.gather(before == after and len(before) == 4))
                report["reload_sha256"] = restored["adapter_sha256"]
                with training.sync_errors():
                    gc.collect()
                    torch.cuda.empty_cache()
                # The frozen benchmark uses the 6O+6A prompts, split S/A scoring
                # and a rank-strided workload manifest for all four DEV batteries.
                report.update(nt._benchmark(bundle, eval_batch_size))
                report["canonical_teacher_budget"] = report.pop("teacher_budget")
                with training.sync_errors():
                    lengths = _symbolic_lengths(bundle.tokenizer, (training.rank(), PROD_WORLD_SIZE))
                report["teacher_budget"] = neural_data.merge_teacher_budget_shards(
                    training.gather(lengths), eval_batch_size, PROD_WORLD_SIZE)
            if training.rank() == 0:
                ticket["metadata"] = finalize
    except Exception as exc:
        if ticket is None:
            raise
        if "gpu_hours" in ticket:
            report.update(canary_wall_seconds=ticket["wall_seconds"], canary_gpu_h=ticket["gpu_hours"])
        report.update(passed=False, error=type(exc).__name__)
        report["checks"]["completed"] = False
    with training.sync_errors():
        if training.rank() == 0:
            if not report["passed"] and path.exists():
                path = path.with_name(f"xpsr96_route_b_canary_failed_{os.getpid()}.json")
            training.write_json(path, report)
    return training.gather(report if training.rank() == 0 else None)[0]


@contextmanager
def capture_syntax_failures():
    """Observe the frozen session's actual syntax verdict, including cached retries."""
    failures, seen = [], set()
    sources = dict(ordinary="actor", restored_t6="common_prefix",
                   pin_orbit="common_prefix_with_pin_flips", permuted="ordinary_hegel_t5_fork")

    class ObservedTrajectory(ev._Trajectory):
        def advance(self, prompt, response, constrained, samples):
            session = self.session
            errors = session.syntax_errors
            row = super().advance(prompt, response, constrained, samples)
            key = (session.arm, prompt)
            if session.syntax_errors > errors and key not in seen:
                seen.add(key)
                event = session.emitted_commands[-1]
                w = session.world
                stage, detail = classify_syntax_failure(response.text, w.domain, w.spec.units)
                if stage is None:
                    # Even complete JSON is discarded by the host if EOS was missing.
                    stage, detail = "Command", "Generation limit reached before the stop token"
                provenance = dict(source=sources[self.battery], parent_id=w.parent_id, shock=w.shock)
                if self.battery == "pin_orbit":
                    provenance.update(anchor_world_id=self.meta["anchor_world_id"], flips=self.meta["flips"])
                failures.append(dict(arm=session.arm, battery=self.battery, world_id=w.world_id,
                                     t=event["t"], domain=w.domain, prompt_text=prompt,
                                     raw_text=response.text, actor_ids=list(response.actor_ids),
                                     stop_reason=response.stop_reason, parser_stage=stage,
                                     parser_detail=detail, prefix_provenance=provenance))
            return row

    # The evaluator has no callback. Install only for this process's rollouts.
    with patch.object(ev, "_Trajectory", ObservedTrajectory):
        yield failures


def _merge_failures(shards):
    first = {}
    # Rollouts synchronize between batteries. Break concurrent ties by rank.
    for battery in ("ordinary", "permuted", "restored_t6", "pin_orbit"):
        for shard in shards:
            for f in shard:
                if f["battery"] == battery:
                    first.setdefault((f["arm"], f["prompt_text"]), f)
    return list(first.values())


def _batteries(bundle, checkpoints, eval_batch_size, synthetic):
    with training.sync_errors():
        worlds = generate_xpsr96_worlds()
        tasks = build_pin_orbit_tasks(worlds)
    ordinary, restored, orbit = {}, {}, {}
    with capture_syntax_failures() as failures:
        for arm in NEURAL_ARMS:
            stamp, weights = checkpoints.pop(arm)
            nt._restore_adapter(bundle, stamp, weights, synthetic=synthetic)
            snapshots = {} if arm == "hegel" else None
            ordinary[arm] = ev.evaluate_worlds_batched(
                bundle, arm, worlds, eval_batch_size=eval_batch_size, snapshots=snapshots)
            if arm == "hegel":
                permuted = ev.evaluate_permuted_batched(
                    bundle, worlds, snapshots, ordinary[arm], eval_batch_size=eval_batch_size)
            restored[arm] = ev.evaluate_focal_episodes_batched(
                bundle, arm, worlds, eval_batch_size=eval_batch_size)
            if arm in ("hegel", "generic"):
                orbit[arm] = ev.evaluate_focal_episodes_batched(
                    bundle, arm, tasks, eval_batch_size=eval_batch_size)
            with training.sync_errors():
                if training.weights_sha256(bundle.trainable) != stamp["adapter_sha256"]:
                    raise ValueError("Adapter changed during evaluation")
    failures = _merge_failures(training.gather(failures))
    with training.sync_errors():
        result = ev.aggregate_route_a_eval(ordinary, restored, orbit, permuted)
        mechanism = evaluate_gate_m(result["ordinary"], result["restored_t6"], result["pin_orbit"])
        result.update(protocol=ROUTE_B_PROTOCOL, synthetic=synthetic, mechanism_gate=mechanism,
                      r1_release_eligible=bool(result["competence_gate"]["passed"] and mechanism["passed"]),
                      r1_repricing_required=True, syntax_failure_prompts=len(failures))
    return result, failures


def eval_route_b(*, checkpoints_dir, out_dir, model=None, canary_report=None, eval_batch_size=4,
                 require_pinned=True, prior_gpu_hours=0., ledger=None, bundle=None, synthetic=False):
    """Authenticate all three adapters before executing any development episode."""
    check_route_b_budget("eval", prior_gpu_hours)
    out_dir = _path(out_dir)
    if synthetic:
        if bundle is None or bundle.device.type != "cpu":
            raise ValueError("Synthetic evaluation needs an injected CPU model")
        budget = nullcontext()
    else:
        if bundle is not None:
            raise ValueError("Production requires a fresh pinned model")
        campaign = RouteBBudgetLedger.for_run(out_dir, ledger, canary_report)
        canary = _qualification(canary_report, campaign, eval_batch_size, "eval_batch_size")
        budget = _budget(campaign, "eval", prior_gpu_hours, report=canary)
    hardware, checkpoints, adapters, identities = {}, {}, {}, {}
    with budget as ticket:
        with nullcontext() if synthetic else production_monitor(training.device(), hardware):
            if not synthetic:
                bundle = load_xpsr_model(_path(model), require_pinned=True)
            for arm in NEURAL_ARMS:
                checkpoints[arm] = _read_adapter(bundle, adapter_path(checkpoints_dir, arm), arm,
                                                 synthetic=synthetic)
                stamp, _ = checkpoints[arm]
                with training.sync_errors():
                    check_deadline()
                    adapters[arm] = stamp["adapter_sha256"]
                    identities[arm] = {k: stamp[k] for k in _IDENTITY}
                    if not synthetic:
                        if (stamp["ledger_id"] != ticket["ledger_id"]
                                or stamp["micro_batch_size"] != canary["micro_batch_size"]
                                or identities[arm] != canary["datasets"][arm]):
                            raise ValueError("Adapter outside qualified Route B campaign")
                        if training.rank() == 0:
                            campaign.verify_completed_sft(arm, stamp)
            if any(other != adapters for other in training.gather(adapters)):
                raise ValueError("Ranks loaded different adapters")
            report, failures = _batteries(bundle, checkpoints, eval_batch_size, synthetic)
    report.update(hardware, adapter_sha256=adapters, datasets=identities)
    if not synthetic:
        report.update(wall_seconds=ticket["wall_seconds"], eval_gpu_h=ticket["gpu_hours"],
                      prior_gpu_hours=ticket["prior_gpu_hours"], ledger_id=ticket["ledger_id"])
    with training.sync_errors():
        if training.rank() == 0:
            _write_report(report, failures, out_dir)
    return report


_COMPLETION_CELLS = (
    ("hegel", "ordinary"), ("generic", "ordinary"), ("current", "ordinary"),
    ("hegel", "permuted"),
    ("hegel", "restored_t6"), ("generic", "restored_t6"), ("current", "restored_t6"),
    ("hegel", "pin_orbit"), ("generic", "pin_orbit"),
)


def _completion_manifest(worlds, tasks):
    root = Path(__file__).parent
    implementation = sha256(b"".join((root / filename).read_bytes() for filename in (
        "route_b_protocol.py", "route_b_runner.py", "neural_eval.py"))).hexdigest()
    world_digest = _digest([w.world_id for w in worlds])
    orbit_digest = _digest([{k: v for k, v in vars(task).items() if k != "prepared_env"}
                            for task in tasks])
    cells = []
    for arm, battery in _COMPLETION_CELLS:
        count = 96 if battery == "restored_t6" else 768
        cells.append(dict(arm=arm, battery=battery, stored_rows=count,
                          new_episodes=288 if battery == "permuted" else count,
                          ordered_task_digest=orbit_digest if battery == "pin_orbit" else world_digest))
    return cells, dict(implementation_sha=implementation, evaluation_manifest_sha256=_digest(cells))


def _check_completion_rows(rows, cell, worlds, tasks, ordinary):
    """Check the evaluator's actual world-major order, including all four orbit bits."""
    battery = cell["battery"]
    if not isinstance(rows, list) or len(rows) != cell["stored_rows"]:
        raise ValueError("Incomplete evaluation cell")
    if battery == "pin_orbit":
        by_id = {w.world_id: w for w in worlds}
        expected = ((by_id[task.anchor_world_id], task.t, list(task.flips)) for task in tasks)
    else:
        times = (6,) if battery == "restored_t6" else range(8)
        expected = ((w, t, []) for w in worlds for t in times)
    for i, (row, (w, t, flips)) in enumerate(zip(rows, expected, strict=True)):
        if (not isinstance(row, dict) or row.get("arm") != cell["arm"]
                or row.get("world_id") != w.world_id or row.get("domain") != w.domain
                or row.get("parent_id") != w.parent_id or row.get("shock") != w.shock
                or type(row.get("t")) is not int or row["t"] != t or row.get("flips", []) != flips
                or (flips and (row.get("anchor_world_id") != w.world_id
                               or any(type(bit) is not int for bit in row["flips"])))):
            raise ValueError("Missing, duplicated or out-of-order evaluation episode")
        if battery == "permuted" and t < 5 and row != ordinary[i]:
            raise ValueError("Permutation prefix differs from the ordinary shard")


def _completion_shard_digest(shard, binding, worlds, tasks, ordinary):
    fields = {"rows", "failures_by_rank", "raw_rows_sha256", "syntax_failures_sha256",
              "wall_seconds", "cumulative_gpu_hours"}
    if (not isinstance(shard, dict) or set(shard) != set(binding) | fields
            or _digest({k: shard[k] for k in binding}) != _digest(binding)
            or not _hours(shard["wall_seconds"]) or not _hours(shard["cumulative_gpu_hours"])):
        raise ValueError("Invalid evaluation shard binding")
    rows, failures = shard["rows"], shard["failures_by_rank"]
    if (shard["raw_rows_sha256"] != _digest(rows) or shard["syntax_failures_sha256"] != _digest(failures)
            or not isinstance(failures, list) or len(failures) != binding["world_size"]
            or any(not isinstance(group, list) for group in failures)
            or any(not isinstance(f, dict) or f.get("arm") != binding["arm"]
                   or f.get("battery") != binding["battery"] or not isinstance(f.get("prompt_text"), str)
                   for group in failures for f in group)):
        raise ValueError("Invalid evaluation shard evidence")
    _check_completion_rows(rows, binding, worlds, tasks, ordinary)
    return _digest(shard)


def _publish_completion_shard(path, shard, digest, campaign, ticket):
    """The campaign lock covers both atomic publication and the execution's digest record."""
    if path.exists():
        raise ValueError("Refusing to overwrite a committed evaluation shard")
    with training.atomic_file(path) as tmp:
        # Preserve the insertion order of the frozen diagnostics across JSON replay.
        tmp.write_text(json.dumps(shard, allow_nan=False) + "\n", encoding="utf-8")
        if _digest(json.loads(tmp.read_bytes(), object_pairs_hook=_unique_object)) != digest:
            raise ValueError("Incomplete evaluation shard write")
    try:
        campaign.record_shard(ticket, path.stem, digest)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _completion_rollout(bundle, cell, worlds, tasks, width, snapshots, ordinary):
    arm, battery = cell["arm"], cell["battery"]
    if battery == "ordinary":
        return ev.evaluate_worlds_batched(bundle, arm, worlds, eval_batch_size=width,
                                          snapshots=snapshots if arm == "hegel" else None)
    if battery == "permuted":
        with training.sync_errors():
            if snapshots is None:
                prefixes = ev._prefixes(ordinary)
                snapshots = {w.world_id: ev._reconstruct_prefix(w.world_id, prefixes[w.world_id])
                             for w in worlds[training.rank()::training.world_size()]}
        return ev.evaluate_permuted_batched(bundle, worlds, snapshots, ordinary, eval_batch_size=width)
    return ev.evaluate_focal_episodes_batched(bundle, arm, tasks if battery == "pin_orbit" else worlds,
                                              eval_batch_size=width)


def _log_completion_cell(index, shard, timing, ordinary):
    battery = shard["battery"]
    summarize = ev.summarize_pin_orbit if battery == "pin_orbit" else ev.summarize_episodes
    metrics = summarize(shard["rows"])
    keys = ("utility", "public_reference_pct", "clean_terminal_rate", "exec_valid_rate",
            "syntax_errors", "exact_route_accuracy")
    print(f"[ROUTE B EVAL CELL {index}/9]", json.dumps({
        **timing, **{k: metrics[k] for k in keys if k in metrics}}, allow_nan=False), flush=True)
    if index == 3:
        contrasts = {f"{a}-{b}": ev.paired_bootstrap(ordinary[a], ordinary[b]) for a, b in (
            ("hegel", "generic"), ("hegel", "current"), ("generic", "current"))}
        summary = {arm: {k: v for k, v in ev.summarize_episodes(rows).items() if k in keys}
                   for arm, rows in ordinary.items()}
        print("[ROUTE B PROVISIONAL ORDINARY] provisional=True, final_gate_s=False",
              json.dumps(dict(ordinary=summary, paired_bootstrap=contrasts), allow_nan=False), flush=True)


def _completion_failures(diagnostics):
    first = {}
    for order, battery in enumerate(("ordinary", "permuted", "restored_t6", "pin_orbit")):
        for arm in NEURAL_ARMS:
            for rank, failures in enumerate(diagnostics.get((arm, battery), ())):
                for f in failures:
                    first.setdefault((f["arm"], f["prompt_text"]), (order, rank, f))
    # The original JSONL emits each battery in rank order. Stable ties retain
    # the original arm and prompt order without changing any selected record.
    return [f for _, _, f in sorted(first.values(), key=lambda item: item[:2])]


def _completion_cells(bundle, checkpoints, width, synthetic, campaign, ticket, out_dir):
    rank, size = training.rank(), training.world_size()
    with training.sync_errors():
        worlds = generate_xpsr96_worlds()
        tasks = build_pin_orbit_tasks(worlds)
        cells, manifest = _completion_manifest(worlds, tasks)
        common = dict(manifest, protocol=ROUTE_B_EVAL_COMPLETION_PROTOCOL, world_size=size, synthetic=synthetic,
                      eval_batch_size=width, parent_ledger_sha256=ticket["parent_ledger_sha256"],
                      completion_authorization_sha256=ticket["completion_authorization_sha256"])
        state = campaign.read()
        events = state["events"]
        if (not events or events[-1]["execution_id"] != ticket["execution_id"]
                or events[-1]["status"] != "reserved" or state["ledger_id"] != ticket["ledger_id"]
                or state["completion_authorization_sha256"] != common["completion_authorization_sha256"]):
            raise ValueError("Missing active evaluation reservation")
        receipts = {name: (event["execution_id"], digest) for event in events[:-1]
                    for name, digest in event["shard_digests"].items()}
        names = [f"{arm}_{battery}" for arm, battery in _COMPLETION_CELLS]
        if set(receipts) != set(names[:len(receipts)]):
            raise ValueError("Committed evaluation cells must form a prefix")
        directory = out_dir / "eval_shards"
        if {p.stem for p in directory.glob("*.json")} != set(receipts):
            raise ValueError("Missing or unauthenticated evaluation shard")
    if any(item != (common, receipts) for item in training.gather((common, receipts))):
        raise ValueError("Ranks disagree on the evaluation manifest or committed shards")

    ordinary, restored, orbit = {}, {}, {}
    batteries = dict(ordinary=ordinary, restored_t6=restored, pin_orbit=orbit, permuted={})
    snapshots = None if "hegel_ordinary" in receipts else {}
    diagnostics, timings, digests = {}, [], {}
    active_arm = prefix_sha = None
    for index, (name, cell) in enumerate(zip(names, cells, strict=True), 1):
        start = time.perf_counter()
        arm, battery = cell["arm"], cell["battery"]
        path = directory / (name + ".json")
        stamp, weights = checkpoints[arm]
        reused = name in receipts
        execution, recorded = receipts.get(name, (ticket["execution_id"], None))
        binding = dict(common, **cell, execution_id=execution, adapter_sha256=stamp["adapter_sha256"],
                       prefix_parent_sha256=prefix_sha if battery == "permuted" else None)
        with training.sync_errors():
            check_deadline()
            if path.exists() != reused or path.is_symlink():
                raise ValueError("Shard presence differs from the ledger")
            if reused:
                shard = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
        if active_arm != arm:
            nt._restore_adapter(bundle, stamp, weights, synthetic=synthetic)
            with training.sync_errors():
                if training.weights_sha256(bundle.trainable) != stamp["adapter_sha256"]:
                    raise ValueError("Completion adapter restore failed")
            active_arm = arm
        if not reused:
            # The frozen rollout already gathers all rows or a rank-local error.
            # Keep collectives outside sync_errors, which only accepts local work.
            with capture_syntax_failures() as local:
                rows = _completion_rollout(bundle, cell, worlds, tasks, width, snapshots, ordinary.get("hegel"))
            failures = training.gather(local)
            cell_start, now = training.gather((start, time.perf_counter()))[0]
            with training.sync_errors():
                shard = dict(binding, rows=rows, failures_by_rank=failures,
                             raw_rows_sha256=_digest(rows), syntax_failures_sha256=_digest(failures),
                             wall_seconds=now - cell_start,
                             cumulative_gpu_hours=ticket["completion_spent"] + (now - ticket["start"]) * size / 3600)
        with training.sync_errors():
            check_deadline()
            if training.weights_sha256(bundle.trainable) != stamp["adapter_sha256"]:
                raise ValueError("Adapter changed during evaluation cell")
            digest = _completion_shard_digest(shard, binding, worlds, tasks, ordinary.get("hegel"))
            if reused and recorded != digest:
                raise ValueError("Evaluation shard differs from the settled execution")
        if len(set(training.gather(digest))) != 1:
            raise ValueError("Ranks disagree on evaluation cell evidence")
        with training.sync_errors():
            if rank == 0 and not reused:
                _publish_completion_shard(path, shard, digest, campaign, ticket)
        digests[name] = digest
        if index == 1:
            prefix_sha = shard["raw_rows_sha256"]
        batteries[battery][arm] = shard["rows"]
        diagnostics[arm, battery] = shard["failures_by_rank"]
        with training.sync_errors():
            if rank == 0:
                now = time.perf_counter()
                elapsed = now - start
                new = 0 if reused else cell["new_episodes"]
                timing = dict(arm=arm, battery=battery, reused=reused, wall_s=elapsed,
                              cell_gpu_h=elapsed * size / 3600, new_episodes=new,
                              cum_gpu_h=ticket["completion_spent"] + (now - ticket["start"]) * size / 3600,
                              eps_per_s=new / elapsed if elapsed else 0.)
                timings.append(timing)
                _log_completion_cell(index, shard, timing, ordinary)

    with training.sync_errors():
        events = campaign.read()["events"]
        if {k: v for e in events for k, v in e["shard_digests"].items()} != digests:
            raise ValueError("Evaluation shards differ from the active reservation")
        failures = _completion_failures(diagnostics)
        report = ev.aggregate_route_a_eval(ordinary, restored, orbit, batteries["permuted"]["hegel"])
        if report["evaluated_episodes"] != 4416:
            raise ValueError("Incomplete Route B evaluation")
        mechanism = evaluate_gate_m(report["ordinary"], report["restored_t6"], report["pin_orbit"])
        report.update(manifest, protocol=ROUTE_B_PROTOCOL, synthetic=synthetic, mechanism_gate=mechanism,
                      r1_release_eligible=bool(report["competence_gate"]["passed"] and mechanism["passed"]),
                      r1_repricing_required=True, syntax_failure_prompts=len(failures),
                      eval_completion_protocol=common["protocol"], cell_timings=timings, shard_digests=digests)
        check_deadline()
    return report, failures


def _completion_checkpoints(bundle, directory, canary, campaign):
    checkpoints, adapters = {}, {}
    for arm in NEURAL_ARMS:
        path = adapter_path(directory, arm)
        checkpoints[arm] = _read_adapter(bundle, path, arm)
        stamp, _ = checkpoints[arm]
        with training.sync_errors():
            check_deadline()
            sidecar = json.loads(path.with_name("xpsr96_adapter.json").read_bytes(),
                                 object_pairs_hook=_unique_object)
            if (_digest(sidecar) != _digest(stamp) or stamp["micro_batch_size"] != canary["micro_batch_size"]
                    or {k: stamp[k] for k in _IDENTITY} != canary["datasets"][arm]):
                raise ValueError("Adapter differs from qualified Route B evidence")
            campaign.verify_parent_sft(arm, stamp)
            adapters[arm] = stamp["adapter_sha256"]
    if any(other != adapters for other in training.gather(adapters)):
        raise ValueError("Ranks loaded different adapters")
    return checkpoints, adapters


def _completion_deadline(ticket, size, margin, *, synthetic=False):
    if not _hours(margin) or (not synthetic and margin < ROUTE_B_EVAL_COMPLETION_MARGIN_SECONDS):
        raise ValueError("Invalid evaluation settlement margin")
    budget_seconds = ticket["remaining"] * 3600 / size
    if budget_seconds <= margin:
        raise ValueError("Insufficient evaluation time after settlement margin")
    return ticket["start"] + (budget_seconds - margin)


def _completion_canary(report, campaign, width):
    if isinstance(report, (str, Path)):
        report = json.loads(_path(report).read_bytes(), object_pairs_hook=_unique_object)
    try:
        checks = _canary_checks(report)
        if (report["passed"] is not True or report["checks"] != checks or not all(checks.values())
                or type(width) is not int or width != report["eval_batch_size"]):
            raise ValueError("Completion requires the passing four-card canary and its batch size")
        campaign.verify_parent_canary(report)
    except (KeyError, TypeError, ArithmeticError, AttributeError) as exc:
        raise ValueError("Invalid Route B canary evidence") from exc
    return report


def eval_route_b_complete(*, checkpoints_dir, out_dir, canary_report, parent_ledger, authorization,
                          completion_ledger, model=None, eval_batch_size=4, require_pinned=True,
                          prior_gpu_hours=0., settlement_margin_seconds=ROUTE_B_EVAL_COMPLETION_MARGIN_SECONDS,
                          synthetic=False, bundle=None):
    """Own the group lifetime so rank zero charges initialization through teardown."""
    rank, size = training.rank(), training.world_size()
    if size == 1:
        rank, size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    writer = error = None
    with ExitStack() as settlement:
        # A failed reservation must also rendezvous, otherwise peers hang in group setup.
        try:
            out_dir = _path(out_dir)
            campaign = RouteBEvalCompletionLedger(
                _path(completion_ledger), parent_ledger_path=_path(parent_ledger),
                authorization_path=_path(authorization))
            protected = {p.resolve() for p in (campaign.path, campaign.parent_ledger_path,
                         campaign.authorization_path, campaign.lock_path, campaign.binding_path)}
            if any((out_dir / name).resolve() in protected for name in (
                    "raw_traces_sample.jsonl", "syntax_failures_sample.jsonl",
                    "xpsr96_route_b_eval_report.md", "xpsr96_route_b_eval_report.json")):
                raise ValueError("Evaluation report would replace a campaign record")
            if (size != PROD_WORLD_SIZE or not _hours(settlement_margin_seconds)
                    or (synthetic and (bundle is None or bundle.device.type != "cpu"))
                    or (not synthetic and (bundle is not None or not require_pinned
                                            or settlement_margin_seconds < ROUTE_B_EVAL_COMPLETION_MARGIN_SECONDS))):
                raise ValueError("Invalid completion profile or settlement margin")
            if rank == 0:
                writer = settlement.enter_context(campaign.stage(
                    world_size=size, prior_gpu_hours=prior_gpu_hours,
                    minimum_wall_seconds=settlement_margin_seconds))
        except Exception as exc:
            error = exc
        with xpsr_distributed():
            with training.sync_errors():
                if error is not None:
                    raise error
                if training.rank() != rank or training.world_size() != size:
                    raise ValueError("Expected four matching evaluation ranks")
            training.check_launch(argparse.Namespace(
                command="eval-route-b-complete", eval_batch_size=eval_batch_size, synthetic=synthetic,
                prior_gpu_hours=prior_gpu_hours, settlement_margin_seconds=settlement_margin_seconds))
            ticket = training.gather(writer)[0]
            if rank == 0:
                ticket = writer
            deadline = _completion_deadline(ticket, size, settlement_margin_seconds, synthetic=synthetic)
            token = nt._DEADLINE.set(deadline)
            try:
                with training.sync_errors():
                    check_deadline()
                    canary = _completion_canary(canary_report, campaign, eval_batch_size)
                    directory = _path(checkpoints_dir)
                    if not synthetic:
                        model = _path(model)
                hardware = {}
                with nullcontext() if synthetic else production_monitor(training.device(), hardware):
                    if not synthetic:
                        bundle = load_xpsr_model(model, require_pinned=True)
                    checkpoints, adapters = _completion_checkpoints(bundle, directory, canary, campaign)
                    report, failures = _completion_cells(bundle, checkpoints, eval_batch_size, synthetic,
                                                         campaign, ticket, out_dir)
                with training.sync_errors():
                    check_deadline()
                    del checkpoints, bundle
            finally:
                nt._DEADLINE.reset(token)
    # The group is closed. Only the writer has the final measured charge.
    if rank == 0:
        report.update(hardware, datasets=canary["datasets"], adapter_sha256=adapters,
                      eval_batch_size=eval_batch_size, world_size=size,
                      settlement_margin_seconds=settlement_margin_seconds,
                      ledger_id=ticket["ledger_id"], execution_id=ticket["execution_id"],
                      parent_ledger_id=ticket["parent_ledger_id"], parent_ledger_sha256=ticket["parent_ledger_sha256"],
                      completion_authorization_sha256=ticket["completion_authorization_sha256"],
                      parent_stage1_spent_gpu_h=ticket["parent_stage1_spent_gpu_h"],
                      cumulative_stage1_gpu_h=ticket["cumulative_stage1_spent"],
                      cumulative_total_gpu_h=ticket["cumulative_total_spent"],
                      completion_gpu_h=ticket["completion_spent"], wall_seconds=ticket["wall_seconds"],
                      eval_gpu_h=ticket["gpu_hours"], prior_gpu_hours=ticket["prior_gpu_hours"])
        _write_report(report, failures, out_dir)
        return report


def _write_report(report, failures, directory):
    def verdict(ok):
        return "PASS" if ok else "FAIL"

    gate = report["mechanism_gate"]
    lines = ["# XPSR-96 Route B1b", "",
             f"Gate S **{verdict(report['competence_gate']['passed'])}**  ",
             f"Gate M **{verdict(gate['passed'])}**  ",
             f"R1.1 eligibility **{verdict(report['r1_release_eligible'])}**",
             "", "Fresh repricing is required before any R1.1 launch.", "",
             f"Evaluated {report['evaluated_episodes']:,} development episodes. "
             f"Captured {len(failures)} distinct syntax failures.", "",
             "| Arm | Utility | Reference | Clean | Executable | Unsafe expired attempts |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm, m in report["ordinary"].items():
        lines.append(f"| {arm} | {m['utility']} | {m['public_reference_pct']:.2f}% | "
                     f"{m['clean_terminal_rate']:.2%} | {m['exec_valid_rate']:.2%} | "
                     f"{m['unsafe_expired_write_attempts']} |")
    lines.extend(["", "## Mechanism qualification", "", "| Metric | Hegel | Generic |", "|---|---:|---:|"])
    arms = gate["by_arm"]
    for key in arms["hegel"]["checks"]:
        cells = [f"{a[key]:.5g} ({verdict(a['checks'][key])})" for a in arms.values()]
        lines.append(f"| {key} | {' | '.join(cells)} |")
    lines.extend(["", "## Paired parent bootstrap", ""])
    for pair, m in report["paired_bootstrap"].items():
        lines.append(f"- {pair} averaged {m['mean']} with central 95% CI [{m['CI95_lo']}, {m['CI95_hi']}].")
    control = report["permutation"]
    lines.extend(["", f"The Hegel permutation reduced recall utility by {control['recall_utility_drop']}. "
                  f"Deranged copies accounted for {control['deranged_payload_copy_rate']:.2%} of recall writes."])
    if report["synthetic"]:
        lines.insert(2, "**Synthetic CPU test. No hardware qualification.**\n")
    for name, samples in (("raw_traces_sample", report["raw_traces_sample"]),
                          ("syntax_failures_sample", failures)):
        with training.atomic_file(directory / (name + ".jsonl")) as path:
            path.write_text("".join(json.dumps(s, allow_nan=False) + "\n" for s in samples), encoding="utf-8")
    with training.atomic_file(directory / "xpsr96_route_b_eval_report.md") as path:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    training.write_json(directory / "xpsr96_route_b_eval_report.json", report)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    grant = commands.add_parser("authorize-eval-completion", allow_abbrev=False)
    grant.add_argument("--parent-ledger", type=_path, required=True)
    grant.add_argument("--out", type=_path, required=True)
    grant.add_argument("--completion-cap-gpu-h", type=float)
    complete = commands.add_parser("eval-route-b-complete", allow_abbrev=False)
    for option in ("model", "out-dir", "checkpoints-dir", "canary-report", "parent-ledger",
                   "authorization", "completion-ledger"):
        complete.add_argument("--" + option, type=_path, required=True)
    complete.add_argument("--eval-batch-size", type=int, default=4)
    complete.add_argument("--prior-gpu-hours", type=float, default=0.)
    complete.add_argument("--require-pinned", action="store_true", default=True,
                          help="Hardware always verifies pinned assets.")
    for name in ("certify-cpu", "build-datasets", "canary", "train-sft", "eval-route-b"):
        sub = commands.add_parser(name, allow_abbrev=False)
        sub.add_argument("--model", type=_path, required=True)
        sub.add_argument("--out" if name == "certify-cpu" else "--out-dir", type=_path, required=True)
        if name in ("certify-cpu", "build-datasets"):
            sub.add_argument("--seed", type=int, default=1001)
            continue
        sub.add_argument("--require-pinned", action="store_true", help="Hardware always verifies pinned assets.")
        sub.add_argument("--ledger", type=_path, help="Defaults to xpsr96_route_b_gpu_hours.json by the canary.")
        sub.add_argument("--prior-gpu-hours", type=float, default=0.)
        if name != "canary":
            sub.add_argument("--canary-report", type=_path, required=True)
        if name != "eval-route-b":
            sub.add_argument("--datasets-dir", type=_path, required=True)
            sub.add_argument("--micro-batch-size", type=int, default=4)
        else:
            sub.add_argument("--checkpoints-dir", type=_path, required=True)
        if name == "train-sft":
            sub.add_argument("--arm", choices=NEURAL_ARMS, required=True)
        else:
            sub.add_argument("--eval-batch-size", type=int, default=4)
    return parser


def main(argv=None):
    args = vars(_parser().parse_args(argv))
    command = args.pop("command")
    if command == "authorize-eval-completion":
        grant = build_eval_completion_authorization(
            args["parent_ledger"], completion_cap_gpu_h=args["completion_cap_gpu_h"], out_path=args["out"])
        print(json.dumps(grant, sort_keys=True))
        return 0
    if command == "eval-route-b-complete":
        result = eval_route_b_complete(**args)
        if result is not None:
            print(json.dumps({k: result[k] for k in (
                "competence_gate", "mechanism_gate", "completion_gpu_h", "cumulative_stage1_gpu_h")}))
        return 0
    if command in ("build-datasets", "certify-cpu"):
        directory = args.get("out_dir")
        target = directory / _CERTIFICATE if directory is not None else args["out"]
        cert = data.certify_route_b_cpu(args["model"], seed=args["seed"], out_path=target,
                                        datasets_dir=directory)
        print(json.dumps(cert["datasets"] if directory else cert, sort_keys=True))
        return int(not cert["passed"])
    stage, run = {"canary": ("canary", run_route_b_canary), "train-sft": ("sft", train_route_b_sft),
                  "eval-route-b": ("eval", eval_route_b)}[command]
    check_route_b_budget(stage, args["prior_gpu_hours"])
    args["ledger"] = RouteBBudgetLedger.for_run(
        args["out_dir"], args["ledger"], args.get("canary_report")).path
    if stage == "canary":
        _certificate(args["datasets_dir"])
    with xpsr_distributed():
        training.check_launch(argparse.Namespace(command=command, **args))
        result = run(**args)
        if training.rank() == 0:
            summary = result if stage != "eval" else {k: result[k] for k in (
                "competence_gate", "mechanism_gate", "r1_release_eligible", "r1_repricing_required")}
            print(json.dumps(summary, sort_keys=True))
    return int(stage == "canary" and not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
