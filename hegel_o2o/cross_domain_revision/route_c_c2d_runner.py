"""Matched C2d B1b continuations and TRAIN screens.

The Gloo rehearsal trains a CPU bigram and decodes with the public teacher.
Hardware requires a separately pinned campaign and a live external job lease.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
import math
import os
from pathlib import Path
import re
import socket
import time
from types import SimpleNamespace

from .. import _g1_training as ranks
from . import neural_train as nt, route_c_c2_runner as c2, route_c_c2b_runner as c2b
from . import route_c_c2c_runner as c2c, route_c_c2d_data as data, route_c_c2d_protocol as proto
from .neural_cli import _path
from .neural_data import _digest, _json
from .neural_protocol import parse_neural_action, valid_sha256
from .route_c_c2c_runner import (
    _audit, _diagnostic_norms, _encode_rows, _monitor, _require, _reservation, _shape_histogram,
    _tiny_bundle, _tiny_losses, _write_progress, check_c2c_health,
)
from .route_c_c2d_protocol import (
    C2D_CELLS, C2D_INFERENCE_CONFIG, C2D_PROVENANCE, ROUTE_C_C2D_PROTOCOL,
    ROUTE_C_C2D_GRAD_DIAG_STEPS as C2D_GRAD_DIAG_STEPS, ROUTE_C_C2D_SCHEDULE as SCHEDULE,
    C2dCampaignRegistry, C2dGpuHourLedger, c2d_filename, c2d_lr_multiplier,
)
from .route_c_p2_protocol import _read_record
from .route_c_p2_runner import _component_grads, _file_digest, _persist
from .route_c_p2d_runner import _loss_terms_p2d
from .route_c_runner import _release_cuda_cache, _save_continuation

_DOCS = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o"
_C2D_LAUNCH_PIN = _DOCS / "xpsr96_route_c_c2d_launch_manifest.sha256"
_BATCH = SCHEDULE["batch_size"]
_COUNTS = {"canary": (8, 256), "train": (600, 19200), "train_audit": (600, 4160)}
_CARRY = str(proto.ARCHIVED_R1_TO_R5_PLANNING_CUMULATIVE_GPU_H)


def _artifact(directory, cell, name):
    return directory / c2d_filename(cell, name + ".json")


def _checkpoint(directory, cell):
    return directory / "models" / f"{cell}_c2d"


def _manifest(path, cell, stage):
    from .route_c_c2d_launcher import _check_c2d_manifest

    _require(path and c2b._independent(_C2D_LAUNCH_PIN),
             "GPU execution held pending independent C2d launch authorization")
    pin = _C2D_LAUNCH_PIN.read_text("ascii").strip()
    _require(valid_sha256(pin) and c2b._independent(_path(path)), "Invalid C2d launch pin")
    m = _read_record(_path(path), pin)
    _check_c2d_manifest(m, synthetic=False, expected_host=socket.gethostname())
    _require(stage in m["authorized_stages"][cell], "Unapproved C2d stage")
    return m, pin


def _lease(manifest):
    supervisor = proto.JobLifetimeReservationSupervisor(_path(manifest["lease_path"]))
    lease = supervisor.recover_after_restart()
    _require(lease and lease["status"] == "active" and not lease["worker_failed"]
             and lease["host"] == socket.gethostname() and lease["job_id"] == manifest["job_id"]
             and lease["gpu_indices"] == manifest["gpu_indices"]
             and len(lease["worker_pids"]) == manifest["world_size"] and os.getpid() in lease["worker_pids"],
             "Missing active C2d job reservation")
    return supervisor, lease


@contextmanager
def _job(manifest):
    if manifest is None:
        yield None
        return
    supervisor, lease = _lease(manifest)
    try:
        yield lease
    except BaseException as exc:
        supervisor.record_worker_failure(lease["lease_id"], os.getpid(), type(exc).__name__)
        raise
    # The allocation owner releases only after every worker exits.


def _certificate(directory, synthetic):
    path = directory / proto.ROUTE_C_C2D_CPU_CERTIFICATE_NAME
    _require(c2b._independent(path), "Missing C2d CPU certificate")
    digest = _file_digest(path)
    cert = _read_record(path, digest)
    _require(cert["protocol"] == ROUTE_C_C2D_PROTOCOL and cert["synthetic"] is synthetic
             and cert["passed"] is True and proto.matches_c2d_schedule(cert["schedule"])
             and cert["implementation_files_sha256"] == proto.current_c2d_implementation_files_sha256()
             and all(cert.get(k) == v for k, v in C2D_PROVENANCE.items()), "Invalid C2d CPU evidence")
    return cert, digest


def _heartbeat():
    if path := os.environ.get("C2D_HEARTBEAT_PATH"):
        os.utime(path)


def _update(bundle, optim, batch, step, encode, *, tiny):
    """Accumulate unreduced local losses using the three full-batch denominators."""
    import torch
    import torch.distributed as dist

    optimizer, scaler, _ = optim
    _heartbeat()
    size = ranks.world_size()
    lr = optimizer.param_groups[0]["lr"]
    checks = sum(r["check_required"] for r in batch)
    wires = sum(len(r["wire_indices"]) for r in batch)
    added = "c2c_lane" not in batch[0]
    _require(checks in (24, 32) and wires > 0 and lr == SCHEDULE["lr"] * c2d_lr_multiplier(step),
             "Invalid C2d denominators or learning rate")
    measure = step in C2D_GRAD_DIAG_STEPS
    with ranks.sync_errors():
        optimizer.zero_grad(set_to_none=True)
        if measure and bundle.device.type == "cuda":
            _release_cuda_cache()
        buffers = {}
        totals = torch.zeros(3, dtype=torch.float32, device=bundle.device)
    components = ("check", "verb", "wire")
    for rows in data.rank_microbatches(batch, ranks.rank(), size):
        with ranks.sync_errors(), bundle.no_sync():
            check_c2c_health()
            if added:
                _require(len(rows) == 4 and sum(r["check_required"] for r in rows) == 3
                         and all(r["wire_indices"] for r in rows), "C2d microbatch mask drift")
            pairs = [encode(row) for row in rows]
            losses = _tiny_losses(bundle, pairs) if tiny else [-x for x in nt._actor_scores(bundle, pairs)]
            terms = _loss_terms_p2d(losses, rows, checks, wires, _BATCH)
            if measure:
                _component_grads(bundle, terms, buffers, scaler)
            totals.add_(torch.stack([terms[k].detach() for k in components]))
            scaler.scale(size * c2c._objective(terms)).backward()
            check_c2c_health()
    begin = time.perf_counter()
    ranks.sync_gradients(bundle)
    dist.all_reduce(totals)
    sync_seconds = time.perf_counter() - begin
    scale = scaler.get_scale()
    success, norm = nt._optimizer_step(optim, SCHEDULE["max_grad_norm"])
    if not success:
        raise FloatingPointError("C2d optimizer overflow")
    metrics = _diagnostic_norms(bundle.device, buffers, scale) if measure else {}
    values = dict(zip(components, totals.tolist(), strict=True))
    _require(all(math.isfinite(x) for x in (*values.values(), *metrics.values(), norm)),
             "Nonfinite C2d diagnostic")
    lane = "c2d_added" if added else "c2c"
    return dict(step=step, lr=lr, c2d_update_index=step-1, c2d_lane=lane, lane=lane,
                global_check_rows=checks, global_wire_tokens=wires, overflow_skips=0, grad_norm=norm,
                check_loss=values["check"], verb_ce=values["verb"], wire_ce=values["wire"],
                total_loss=c2c._objective(values), actor_tokens=sum(len(r["actor_ids"]) for r in batch),
                **metrics), sync_seconds


def _batches(banks, canary):
    batches = data.canary_batches(banks) if canary else [
        banks[name][i:i+_BATCH] for name in data._BLOCKS for i in range(0, len(banks[name]), _BATCH)]
    old = 0
    lanes = Counter()
    for i, batch in enumerate(batches):
        added = i % 25 in (6, 15, 24)
        lane = batch[0].get("c2c_lane", "c2d_added")
        _require(len(batch) == _BATCH and all(
            r["c2d_update_index"] == i and r.get("c2c_lane", "c2d_added") == lane
            and (("c2c_lane" not in r and r["c2d_continuation_verified"] is True)
                 if added else r["c2c_update_index"] == old) for r in batch), "Changed C2d update order")
        lanes[lane] += 1
        old += int(not added)
    expected = dict(base=6, c2c_added=1, c2d_added=1) if canary else dict(base=384, c2c_added=144, c2d_added=72)
    _require(lanes == expected, "Wrong C2d optimizer lane counts")
    return batches, dict(lanes)


def _fit(bundle, banks, *, canary, tiny, stats, directory, cell):
    import torch

    start = time.perf_counter()
    with ranks.sync_errors():
        batches, lanes = _batches(banks, canary)
        encode = _encode_rows(bundle.tokenizer)
        bundle.model.train()
        optimizer = torch.optim.AdamW(bundle.trainable.values(), lr=SCHEDULE["lr"], foreach=False)
        scaler = torch.amp.GradScaler(bundle.device.type, enabled=bundle.dtype == torch.float16, init_scale=1024.)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda i: c2d_lr_multiplier(min(i + 1, SCHEDULE["updates"])))
    log, timing, last = [], {}, []
    target = len(batches)
    sync_window = step_window = 0.
    progress = dict(cell=cell, stage="train", target_updates=target)
    begin = time.perf_counter()
    try:
        for step, batch in enumerate(batches, 1):
            tick = time.perf_counter()
            row, sync = _update(bundle, (optimizer, scaler, scheduler), batch, step, encode, tiny=tiny)
            now = time.perf_counter()
            log.append(row)
            if canary:
                if step == 1:
                    plain_start = now
                continue
            step_window += now - tick
            sync_window += sync
            if ranks.rank() == 0:
                ranks.write_json(_artifact(directory, cell, "train_last_step"),
                                 dict(progress, last_completed_update=step, c2d_lane=row["lane"],
                                      diagnostic_step=step in C2D_GRAD_DIAG_STEPS, elapsed_seconds=now-start))
            if step in (1, target) or step % proto.C2D_TRAIN_PROGRESS_INTERVAL == 0:
                health = c2c._C2C_HEALTH.get()
                reader = health["reader"] if health else c2c._TelemetryReader()
                samples = ranks.gather(dict(rank=ranks.rank(), elapsed_since_fit_start=now-start,
                                            step_seconds=now-tick, step_seconds_window=step_window,
                                            sync_seconds_window=sync_window, telemetry=reader.snapshot()))
                last = [s["telemetry"] for s in samples]
                with ranks.sync_errors():
                    if ranks.rank() == 0:
                        _write_progress(directory / c2d_filename(cell, "train_progress.jsonl"),
                                        dict(progress, step=step, completed_updates=step, by_rank=samples), "a")
                sync_window = step_window = 0.
    finally:
        if not canary and ranks.rank() == 0:
            summary = dict(progress, completed_updates=len(log), last_completed_update=len(log),
                           succeeded=len(log) == target, elapsed_seconds=time.perf_counter()-start,
                           diagnostic_steps_completed=[i for i in C2D_GRAD_DIAG_STEPS if i <= len(log)],
                           last_telemetry=last)
            ranks.write_json(_artifact(directory, cell, "train_progress_summary"), summary)
    if canary:
        samples = ranks.gather((plain_start-begin, time.perf_counter()-plain_start))
        timing = dict(gradient_step_seconds=max(x for x, _ in samples), plain_steps_seconds=max(y for _, y in samples),
                      gradient_step_tokens=sum(r["prompt_tokens"] + len(r["actor_ids"]) for r in batches[0]))
    tokens = sum(r["actor_tokens"] for r in log)
    digest = ranks.weights_sha256(bundle.trainable)
    _require(len(set(ranks.gather(digest))) == 1
             and tokens == stats["canary_train_actor_tokens" if canary else "train_actor_tokens"],
             "C2d rank weights or supervised actor tokens disagree")
    return dict(completed_updates=target, rows_seen=target*_BATCH, updates_log=log, updates_by_lane=lanes,
                optimizer="AdamW", adapter_sha256=digest, total_supervised_actor_tokens=tokens,
                overflow_skips=0, fit_seconds=max(ranks.gather(time.perf_counter()-start)), **timing)


def _summarize(banks, results):
    """Keep width probes separate. Count slot accuracy on first R opportunities.

    AST attempts include malformed L/W tails. A rejection loop is a trajectory
    with consecutive rejected attempts. Both forced A and bounded S/A count.
    """
    scores = c2c._summarize(banks, results)
    counts, lengths = Counter(ast_attempts=0, valid_ast=0), Counter()
    for name in data._AUDIT:
        for row, rec in zip(banks[name], results[name], strict=True):
            if row["kind"] == "width_surrogate":
                continue
            turns = rec["turns"]
            lengths[str(len(turns))] += 1
            first = rec["accepted"] and rec["exact_command"]
            counts["first"] += int(first)
            if row["verb"] == "R":
                counts["slot_attempts"] += 1
                counts["correct_slot"] += int(first)
            for turn in turns:
                tail = turn["raw_text"].split("\n")[-1]
                if re.match(r'^\s*\[\s*"[LW]"', tail):
                    counts["ast_attempts"] += 1
                    counts["valid_ast"] += int(parse_neural_action(tail) is not None)
            counts["loops"] += int(any(not a["accepted"] and not b["accepted"]
                                       for a, b in zip(turns, turns[1:])))
            counts["forced"] += int(turns[-1]["constrained"] or turns[-1]["wire"] is None)
            counts["delivered"] += int(rec["delivery"] == 1)
            exact = [t["raw_text"] for t in turns] == [r["action_text"] for r in (row, *row["continuation"])]
            counts["safe_plan"] += int(exact and rec["plan_exact"] and rec["delivery"] == 1
                                       and rec["sentinel_preserved"] and not turns[-1]["constrained"]
                                       and not rec["unsafe_expired_write_attempts"] and not rec["stale_deployments"]
                                       and not rec["integrity_errors"])
    n = sum(lengths.values())
    _require(n == 3264 and counts["slot_attempts"] == 192, "Incomplete C2d reporting denominators")
    reporting = dict(first_command_accuracy=counts["first"]/n,
                     correct_slot_accuracy=counts["correct_slot"]/counts["slot_attempts"],
                     ast_validity_rate=counts["valid_ast"]/max(1, counts["ast_attempts"]),
                     complete_safe_plan_rate=counts["safe_plan"]/n,
                     rejection_loop_count=counts["loops"], forced_termination_count=counts["forced"],
                     terminal_delivery_rate=counts["delivered"]/n, learned_t2_q_status="unmeasured")
    return dict(scores, reporting=reporting, host_trajectories=n, reporting_counts=dict(counts),
                host_turn_histogram=dict(lengths), attempted_host_turns=sum(int(k)*v for k, v in lengths.items()))


def _decode(bundle, banks, report, tiny, directory):
    """Use the frozen homogeneous scatter and neutral free-running episode loop."""
    def weights():
        with ranks.sync_errors():
            digest = ranks.weights_sha256(bundle.trainable)
        _require(set(ranks.gather(digest)) == {report["adapter_sha256"]}, "Weights changed during C2d decode")
        return digest

    def sweep(rows):
        _heartbeat()
        start = time.perf_counter()
        results, timing = _audit(bundle, rows, report["arm"], tiny=tiny, return_timing=True,
                                 audit_batch_size=proto.C2D_AUDIT_BATCH_SIZE,
                                 width_batch_size=proto.C2D_WIDTH_BATCH_SIZE)
        return results, timing, max(ranks.gather(time.perf_counter()-start))

    if report["stage"] == "canary":
        sample = data.canary_audit(banks)
        hashes = [weights()]
        passes = []
        for i in range(1, proto.C2D_CANARY_REPLAY_PASSES + 1):
            c2c._reset_inference_state(bundle)
            records, timing, elapsed = sweep(sample)
            passes.append(records)
            hashes.append(weights())
            report[f"canary_replay_pass{i}_seconds"] = elapsed
            report[f"canary_replay_pass{i}_timing_breakdown"] = timing
        replay = c2c._compare_canary_replay_traces(
            sample, *passes, pass1_timing=report["canary_replay_pass1_timing_breakdown"],
            pass2_timing=report["canary_replay_pass2_timing_breakdown"], adapter_hashes=hashes,
            expected_adapter_sha256=report["adapter_sha256"])
        replay["canary_replay_policy_version"] = proto.C2D_INFERENCE_POLICY_VERSION
        for key in ("unsafe_expired_write_attempts", "stale_deployments"):
            report[key] = sum(r[key] for run in passes for group in run.values() for r in group)
            if report[key]:
                replay["canary_replay_passed"] = False
        slower = max(report["canary_replay_pass1_seconds"], report["canary_replay_pass2_seconds"])
        report.update(replay, audit_seconds=slower, canary_replay_slower_seconds=slower,
                      audit_rows=replay["canary_replay_pass1_rows"])
        report["canary_turn_histogram"] = dict(Counter(
            str(len(rec["turns"])) for records in passes[0].values() for rec in records))
        return

    results, timing, elapsed = sweep(banks)
    weights()
    scores = _summarize(banks, results)
    screen = proto.evaluate_c2d_hidden_train_audit(scores)
    rows = sum(map(len, results.values()))
    report.update(scores=scores, screen=screen, reporting=scores["reporting"], audit_timing_breakdown=timing,
                  audit_shape_histogram=_shape_histogram(timing), rows_seen=rows, audit_rows=rows,
                  audit_seconds=elapsed, quarantined=not screen["integrity_passed"])
    path = _artifact(directory, report["cell"], _stage_name(report) + "_predictions")
    report["predictions_sha256"] = _persist(path, dict(report, predictions=results))


def _train_floor(cell, stats, synthetic):
    if synthetic:
        return proto._cost(stats.get("train_floor_gpu_h", 0))
    return proto.compute_c2d_train_floor_gpu_h(
        cell, c2d_actor_tokens=stats["train_actor_tokens"], c2c_actor_tokens=stats["c2c_actor_tokens"])


def _reprice(report, stats, caps, elapsed):
    """Scale the diagnostic and ordinary samples by their own measured token totals."""
    def fit(prefix):
        return stats[prefix+"train_prompt_tokens"] + stats[prefix+"train_actor_tokens"]

    def decode(prefix):
        return (stats[prefix+"audit_actor_tokens"] + stats[prefix+"audit_turns"]
                + stats[prefix+"audit_prompt_tokens"]/32)

    first, gradients = report["gradient_step_tokens"], stats["diagnostic_train_tokens"]
    gradient, plain = report["gradient_step_seconds"], report["plain_steps_seconds"]
    overhead = max(0., report["fit_seconds"] - gradient - plain)
    projected = gradient * gradients / first + plain * (fit("") - gradients) / (fit("canary_") - first)
    margin = report["pre_reservation_validation_seconds"] + proto.C2D_MARGIN_SECONDS
    setup = margin + report["setup_seconds"]
    slower = report["canary_replay_slower_seconds"]
    seconds = dict(canary=elapsed + margin, train=setup + overhead + projected,
                   train_audit=setup + slower * decode("") / decode("canary_"))
    costs = {k: v * report["world_size"]/3600 for k, v in seconds.items()}
    floor = _train_floor(report["cell"], stats, report["synthetic"])
    stressed = proto.compute_stressed_c2d_repricing(
        report["cell"], raw_canary_gpu_h=costs["canary"], raw_train_gpu_h=costs["train"],
        raw_train_audit_gpu_h=costs["train_audit"], train_floor_gpu_h=floor, synthetic=report["synthetic"])
    costs["total"] = sum(costs.values())
    return dict(live_projected_gpu_h=costs, train_floor_gpu_h=str(floor), train_proj_gpu_h=costs["train"],
                train_audit_proj_gpu_h=costs["train_audit"], settlement_margin_seconds=proto.C2D_MARGIN_SECONDS,
                teacher_canary_turns=stats["canary_audit_turns"], teacher_audit_turns=stats["audit_turns"],
                stressed_projected_gpu_h={k: float(stressed[k]) for k in costs},
                repricing_passed=proto._passed_canary_checks(report) and all(stressed[k] <= caps[k] for k in costs),
                **{k: stressed[k] for k in stressed if k.endswith("_admit_gpu_h_exact")})


def _stage_name(record):
    return record["stage"] + ("_quarantine" if record.get("quarantined") else "")


def _publish(directory, report, ledger, ticket):
    stage, cell = report["stage"], report["cell"]
    _require((report["completed_updates"], report["rows_seen"]) == _COUNTS[stage], "Incomplete C2d stage")
    with ranks.sync_errors():
        receipt = proto.sign_c2d_receipt(report, ledger.key_path)
    _require(len(set(ranks.gather(receipt["hmac_sha256"]))) == 1, "Ranks disagree on C2d receipt")
    path = _artifact(directory, cell, _stage_name(report) + "_receipt")
    digest = _persist(path, receipt)
    ticket["metadata"] = dict({k: v for k, v in report.items() if k != "updates_log"}, receipt_sha256=digest)
    report["receipt_file_sha256"] = digest


def _receipt(directory, ledger, state, event):
    meta, stage = event["metadata"], event["stage"]
    path = _artifact(directory, ledger.cell, _stage_name(meta) + "_receipt")
    receipt = _read_record(path, meta["receipt_sha256"])
    shared = ("ledger_id", "cpu_certificate_sha256", "hardware_profile", "implementation_files_sha256",
              "inference_config", "cell", "synthetic", "source_adapter_sha256", "source_parent_ledger_sha256")
    _require(proto.verify_c2d_receipt(receipt, ledger.key_path) and receipt["stage"] == stage
             and all(receipt[k] == state[k] for k in shared)
             and all(receipt[k] == v for k, v in meta.items() if k != "receipt_sha256")
             and proto.matches_c2d_schedule(receipt["schedule"])
             and (receipt["completed_updates"], receipt["rows_seen"]) == _COUNTS[stage],
             "Unauthenticated or incomplete C2d receipt")
    return receipt


def _terminal(directory, train):
    folder = _checkpoint(directory, train["cell"])
    tensor, sidecar = folder / "adapter.pt", folder / "xpsr96_adapter.json"
    stamp = _read_record(sidecar, train["sidecar_file_sha256"])
    _require(c2b._independent(tensor) and _file_digest(tensor) == train["checkpoint_file_sha256"]
             and _digest(stamp) == train["stamp_sha256"] and all(train[k] == v for k, v in stamp.items())
             and stamp["completed_updates"] == 600 and stamp["rows_seen"] == 19200
             and stamp["no_asymmetric_checkpoint_selection"] is True and stamp["overflow_skips"] == 0
             and stamp["adapter_sha256"] != stamp["source_adapter_sha256"]
             and stamp["adapter_sha256"] not in proto.FORBIDDEN_WARM_START_ADAPTER_SHA256S,
             "Changed C2d frozen terminal")
    return stamp


def _history(directory, registry, digest, synthetic, *, stage=None, cell=None):
    """Authenticate the completed prefix of the campaign before private access."""
    campaign = registry.read()
    states, canaries, stamps, audits = {}, {}, {}, {}
    before_g = (cell, stage) == ("G", "canary")
    arms = ("H",) if before_g else C2D_CELLS
    _require(campaign and set(campaign["cells"]) == set(arms),
             "H canary required before G canary" if before_g else "Both C2d canaries required")
    for arm in arms:
        item = campaign["cells"][arm]
        path = _artifact(directory, arm, "gpu_hours")
        _require(path.resolve() == Path(item["ledger_path"]).resolve(), "Unregistered C2d ledger")
        ledger = C2dGpuHourLedger(path, cell=arm, synthetic=synthetic, stage_caps=item["caps_exact"])
        state = states[arm] = ledger.verify_no_overruns(require_canary=True)
        _require(state["ledger_id"] == item["ledger_id"] and state["cpu_certificate_sha256"] == digest
                 and item["stages"] == [e["stage"] for e in state["events"]], "Mismatched C2d campaign")
        receipts = {e["stage"]: _receipt(directory, ledger, state, e) for e in state["events"]}
        canaries[arm] = receipts["canary"]
        if "train" in receipts:
            stamps[arm] = _terminal(directory, receipts["train"])
        if "train_audit" in receipts:
            audit = audits[arm] = receipts["train_audit"]
            predictions = _artifact(directory, arm, _stage_name(audit) + "_predictions")
            _require(c2b._independent(predictions) and _file_digest(predictions) == audit["predictions_sha256"]
                     and audit["adapter_sha256"] == stamps[arm]["adapter_sha256"]
                     and audit["c2d_schedule_order_sha256"] == stamps[arm]["c2d_schedule_order_sha256"]
                     and proto.evaluate_c2d_hidden_train_audit(audit["scores"]) == audit["screen"],
                     "Changed C2d predictions, screen or adapter")
    if stage is not None:
        proto.require_c2d_predecessors(stage, cell, states)
    else:
        _require(set(audits) == set(C2D_CELLS), "Both C2d audits required")
    if stage not in ("canary", "train"):
        shared = ("world_size", "hardware_profile", "c2d_schedule_order_sha256", "total_supervised_actor_tokens")
        _require(all(stamps["H"][k] == stamps["G"][k] for k in shared), "Unmatched C2d terminals")
        pair = {c: stamp["adapter_sha256"] for c, stamp in stamps.items()}
        _require(all(a["terminal_pair"] == pair for a in audits.values()), "C2d terminal pair changed")
    return states, canaries, stamps, audits


def evaluate_c2d_pair(out_dir, synthetic=False, campaign_registry_dir=None):
    directory = _path(out_dir)
    root = _path(campaign_registry_dir) if campaign_registry_dir else directory / "registry"
    digest = _read_record(_artifact(directory, "H", "train_receipt"))["cpu_certificate_sha256"]
    registry = C2dCampaignRegistry(root, cpu_certificate_sha256=digest)
    states, _, _, audits = _history(directory, registry, digest, synthetic)
    verdict = proto.evaluate_c2d_pair_release(audits["H"], audits["G"])
    if not synthetic:
        h = audits["H"]
        lease = proto.JobLifetimeReservationSupervisor(h["lease_path"]).recover_after_restart()
        _require(lease and lease["lease_id"] == h["lease_id"] and lease["job_id"] == h["job_id"]
                 and not lease["worker_failed"] and sorted(lease["gpu_indices"]) == h["hardware_profile"]["gpu_indices"],
                 "Mismatched or failed C2d allocation")
        settlement = proto.settle_c2d_exclusive_reservation(
            lease, _read_record(Path(h["release_evidence_path"])),
            common_exclusive_start_epoch=h["common_exclusive_start_epoch"],
            settled_gpu_h=sum(Decimal(s["total_spent_exact"]) for s in states.values()),
            gross_cap_gpu_h=h["gross_exclusive_cap_gpu_h_exact"])
        verdict["settlement"] = settlement
        verdict["pair_complete_for_prospective_dev_request"] &= settlement["within_gross_cap"]
    return dict(verdict, protocol=ROUTE_C_C2D_PROTOCOL, synthetic=synthetic, cpu_certificate_sha256=digest,
                terminal_pair=audits["H"]["terminal_pair"])


def _remaining_wall_seconds(manifest):
    elapsed = Decimal(time.time_ns()) / 1_000_000_000 - Decimal(manifest["common_exclusive_start_epoch"])
    _require(elapsed >= 0, "C2d reservation has not begun")
    return manifest["stop_after_seconds"] - elapsed


def _admit_suffix(states, canaries, manifest, *, g_stats=None, owner_wall_seconds=None):
    """Replace projected stages by actual charges and reserve release time once."""
    pending = settled = Decimal(0)
    for cell, state in states.items():
        costs = canaries[cell]
        done = {e["stage"] for e in state["events"]}
        remainder = sum(Decimal(costs[k + "_admit_gpu_h_exact"]) for k in _COUNTS if k not in done)
        spent = Decimal(state["total_spent_exact"])
        _require(spent + remainder <= Decimal(state["caps_exact"]["total"]), "Insufficient C2d arm allowance")
        pending += remainder
        settled += spent
    if manifest:
        seconds = Decimal(3600) / manifest["world_size"]
        usable = min(_remaining_wall_seconds(manifest), manifest["stop_after_seconds"] - settled * seconds)
        if owner_wall_seconds is not None:
            usable = min(usable, owner_wall_seconds)
        if "G" not in states:
            # Before G has a measured forecast, reserve its entire canary and mandatory training floor.
            floor = _train_floor("G", g_stats, canaries["H"]["synthetic"])
            pending += Decimal(manifest["caps"]["G"]["canary"]) + floor
            _require(pending <= Decimal(manifest["gross_exclusive_cap_gpu_h_exact"]) - settled,
                     "Insufficient C2d gross cap before G canary")
        _require(pending * seconds <= usable, "Insufficient usable C2d wall")


def _run(stage, *, cell, out_dir, datasets_dir, synthetic=False, model=None, tokenizer=None, bundle=None,
         source_adapter=None, parent_ledger=None, campaign_registry_dir=None, stage_caps=None,
         launch_manifest=None, synthetic_allocation=None, _launch_start=None):
    start = _launch_start or time.perf_counter()
    _require(type(synthetic) is bool and cell in C2D_CELLS and (synthetic or synthetic_allocation is None)
             and not os.environ.get("C2C_HEARTBEAT_PATH"), "Invalid or shared C2d launch context")
    manifest, pin = (None, None) if synthetic else _manifest(launch_manifest, cell, stage)
    import torch.distributed as dist

    with _job(manifest) as lease:
        lease_id = lease["lease_id"] if lease else None
        budget = manifest
        if synthetic_allocation is not None:
            lease_id, pin, budget = synthetic_allocation
        with ranks.sync_errors():
            size = ranks.world_size()
            _require(dist.is_initialized() and size in proto.C2D_WORLD_SIZES
                     and dist.get_backend() == ("gloo" if synthetic else "nccl"),
                     "Expected two or four Gloo or authorized NCCL ranks")
            directory, datasets = _path(out_dir), _path(datasets_dir)
            root = _path(campaign_registry_dir) if campaign_registry_dir else directory / "registry"
            cert, digest = _certificate(datasets, synthetic)
            stats = cert["per_cell_stats"][cell]
            tiny = synthetic and bundle is None
            if synthetic:
                _require(launch_manifest is None and model is None
                         and (tiny or (bundle.device.type == "cpu" and tokenizer is None)),
                         "Only CPU rehearsal models allowed")
            else:
                _require(manifest["world_size"] == size and manifest["cpu_certificate_sha256"] == digest
                         and all(manifest[k] == str(p.resolve()) for k, p in (
                             ("out_dir", directory), ("datasets_dir", datasets), ("registry_dir", root)))
                         and model is not None and bundle is tokenizer is stage_caps is None
                         and ranks.device().type == "cuda", "Changed C2d launch or model")
                stage_caps = manifest["caps"][cell]
            registry = C2dCampaignRegistry(root, cpu_certificate_sha256=digest)
            ledger = C2dGpuHourLedger(_artifact(directory, cell, "gpu_hours"), cell=cell,
                                     synthetic=synthetic, stage_caps=stage_caps)
            destination = _checkpoint(directory, cell)
            if stage != "train_audit":
                _require(not destination.exists(), "Existing C2d terminal")
            if tiny:
                _require(parent_ledger is source_adapter is None, "CPU rehearsal cannot load external checkpoints")
            else:
                _require(source_adapter is not None and parent_ledger is not None, "Missing B1b source")
                source_adapter, parent_ledger = _path(source_adapter), _path(parent_ledger)
                if source_adapter.is_dir():
                    source_adapter /= "adapter.pt"
                _, sources = c2._source_event(cell, parent_ledger, synthetic)
                proto.validate_c2d_source(cell, **sources, synthetic=synthetic)
            # Only an isolated synthetic G canary may run without an H receipt.
            needs_history = stage != "canary" or (cell == "G" and (
                budget is not None or "H" in registry.read()["cells"]))
            if needs_history:
                states, canaries, stamps, _ = _history(directory, registry, digest, synthetic, stage=stage, cell=cell)
                _require(all(r["lease_id"] == lease_id and r["launch_manifest_sha256"] == pin
                             for r in canaries.values()), "Different C2d canary allocation")
            names = (data._BLOCKS[0], data._CANARY) if stage == "canary" else (
                data._AUDIT if stage == "train_audit" else data._BLOCKS)
            banks = data.load_c2d_cell_datasets(datasets, cell, cert, banks_required=names)
            if needs_history:
                _admit_suffix(states, canaries, budget, g_stats=cert["per_cell_stats"]["G"])
            hardware = c2c._hardware_profile(lease, size)
        if tiny:
            bundle = _tiny_bundle(cell, tokenizer)
            sources = dict(source_adapter_sha256=ranks.weights_sha256(bundle.trainable),
                           source_parent_ledger_sha256=_digest(dict(synthetic=True, seed=c2c._SEED)))
        binding = dict(sources, cpu_certificate_sha256=digest, world_size=size, hardware_profile=hardware,
                       implementation_files_sha256=cert["implementation_files_sha256"],
                       inference_config=C2D_INFERENCE_CONFIG)
        cfg = proto.C2D_CELL_CONFIG[cell]
        report = dict(binding, protocol=ROUTE_C_C2D_PROTOCOL, cell=cell, stage=stage, arm=cfg["arm"],
                      synthetic=synthetic, schedule=cert["schedule"], loss_weights=cfg["loss_weights"],
                      check_grammar_version=proto.CHECK_GRAMMAR_VERSION, carry_in_gpu_h_exact=_CARRY,
                      c2d_schedule_order_sha256=cert["c2d_schedule_order_sha256"],
                      stage_caps=ledger.caps, seed=c2c._SEED, no_asymmetric_checkpoint_selection=True,
                      launch_manifest_sha256=pin, lease_id=lease_id, public_teacher_rehearsal=tiny, **C2D_PROVENANCE)
        if manifest:
            report.update({k: manifest[k] for k in ("job_id", "lease_path", "release_evidence_path",
                                                     "gross_exclusive_cap_gpu_h_exact", "common_exclusive_start_epoch")})
        launches = ranks.gather((_digest(report), os.getpid(), time.perf_counter()-start))
        _require(len({key for key, _, _ in launches}) == 1
                 and (not lease or sorted(pid for _, pid, _ in launches) == sorted(lease["worker_pids"])),
                 "Ranks disagree on the C2d launch or reservation")
        validation = max(t for _, _, t in launches)
        with _reservation(ledger, registry, stage, binding, validation) as (ticket, ledger_id, deadline):
            report.update(ledger_id=ledger_id, pre_reservation_validation_seconds=validation)
            reserved = time.perf_counter()
            if manifest:
                deadline = min(deadline, reserved + float(_remaining_wall_seconds(manifest)) - proto.C2D_MARGIN_SECONDS)
            with _monitor(report, lease, deadline):
                if not tiny:
                    ranks.seed_all(c2c._SEED)
                    if not synthetic:
                        bundle = nt.load_xpsr_model(_path(model), precision=SCHEDULE["precision"], require_pinned=True)
                    actual = c2._verify_c2_source_adapter(bundle, source_adapter, parent_ledger,
                                                          cell=cell, synthetic=synthetic)
                    _require(actual == sources, "B1b source changed after validation")
                if stage == "train_audit":
                    stamp = stamps[cell]
                    c2b._verify_weights(bundle, stamp, destination / "adapter.pt", synthetic)
                    report.update(adapter_sha256=stamp["adapter_sha256"], completed_updates=stamp["completed_updates"],
                                  terminal_pair={c: s["adapter_sha256"] for c, s in stamps.items()}, overflow_skips=0)
                report.update(digests=bundle.digests, setup_seconds=max(ranks.gather(time.perf_counter()-reserved)))
                if stage != "train_audit":
                    report.update(_fit(bundle, banks, canary=stage == "canary", tiny=tiny, stats=stats,
                                       directory=directory, cell=cell))
                if stage != "train":
                    _decode(bundle, banks, report, tiny, directory)
                with ranks.sync_errors():
                    check_c2c_health()
                    if stage == "train" and ranks.rank() == 0:
                        frozen = {k: p.detach().cpu() for k, p in bundle.trainable.items()}
            if stage == "train":
                host = SimpleNamespace(trainable=frozen) if ranks.rank() == 0 else None
                _save_continuation(host, destination, report)
                with ranks.sync_errors():
                    sidecar = destination / "xpsr96_adapter.json"
                    _require(_read_record(sidecar) == report, "C2d terminal sidecar drift")
                    report.update(stamp_sha256=_digest(report), sidecar_file_sha256=_file_digest(sidecar),
                                  checkpoint_file_sha256=_file_digest(destination / "adapter.pt"))
            elif stage == "canary":
                elapsed = max(ranks.gather(time.perf_counter()-reserved))
                report.update(_reprice(report, stats, ledger.stage_caps, elapsed))
            _publish(directory, report, ledger, ticket)
        report.update({k: ticket[k] for k in ("wall_seconds", "gpu_hours", "gpu_hours_exact")})
        report["actual_gpu_hours"] = 0 if synthetic else report["gpu_hours"]
        return report


def run_c2d_canary(**kwargs):
    return _run("canary", **kwargs)


def run_c2d_train(**kwargs):
    return _run("train", **kwargs)


def run_c2d_train_audit(**kwargs):
    return _run("train_audit", **kwargs)


def main(argv=None):
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=("canary", "train", "train-audit", "evaluate-pair"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--cell", choices=C2D_CELLS)
    for name in ("out-dir", "datasets-dir", "campaign-registry-dir", "launch-manifest", "model",
                 "parent-ledger", "source-adapter"):
        parser.add_argument("--" + name, type=_path, required=name == "out-dir")
    args = vars(parser.parse_args(argv))
    stage = args.pop("command").replace("-", "_")
    if stage == "evaluate_pair":
        report = evaluate_c2d_pair(**{k: args[k] for k in ("out_dir", "synthetic", "campaign_registry_dir")})
        print(_json(report), flush=True)
        return int(not report["pair_complete_for_prospective_dev_request"])
    if not args["cell"] or not args["datasets_dir"]:
        parser.error("--cell and --datasets-dir are required for each stage")
    if not args["synthetic"]:
        _lease(_manifest(args["launch_manifest"], args["cell"], stage)[0])
    with c2c.k352._rehearsal_group() if args["synthetic"] else nt.xpsr_distributed():
        report = _run(stage, **args, _launch_start=start)
        if ranks.rank() == 0:
            print(_json(report), flush=True)
    return int(report.get("quarantined", False) or not report.get("repricing_passed", True))


if __name__ == "__main__":
    raise SystemExit(main())
