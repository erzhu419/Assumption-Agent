"""Matched C2b continuation and frozen, one-command A0 probes on TRAIN validation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
from statistics import fmean
import sys
import time

from .. import _g1_training as training
from . import memory, neural_train as nt, route_b_data as b1b, route_c_c2_runner as c2
from . import route_c_c2b_data as data
from .neural_cli import _path
from .neural_data import _digest
from .neural_protocol import MAX_NEW_TOKENS, _unique_object, encode_xpsr_prompt, valid_sha256
from .route_c_c2_protocol import ROUTE_C_C2_PROTOCOL, evaluate_c2_g2
from .route_c_c2b_protocol import (
    A0_PHASES, A0_SCOPE_PATTERNS, C2B_CELLS, C2B_CELL_CONFIG, C2B_WORLD_SIZES,
    FROZEN_C2_ADAPTER_SHA256S, ROUTE_C_C2B_CPU_CERTIFICATE_NAME,
    ROUTE_C_C2B_GRAD_DIAG_STEPS, ROUTE_C_C2B_MARGIN_SECONDS, ROUTE_C_C2B_NVML_LIMIT_BYTES,
    ROUTE_C_C2B_PROTOCOL, ROUTE_C_C2B_SCHEDULE as SCHEDULE,
    RouteCC2bA0Ledger, RouteCC2bCampaignRegistry, RouteCC2bInfraContingencyLedger, RouteCC2bLedger,
    _validation_seconds, c2b_filename, c2b_repricing,
    current_c2b_implementation_files_sha256, evaluate_a0_screen, evaluate_c2b_exit_gates,
    sign_c2b_diag_receipt, verify_c2b_campaign_budget, verify_c2b_diag_nvml, verify_c2b_diag_receipt,
)
from .route_c_p2_protocol import _publish_once, _read_record
from .route_c_p2_runner import _execution_rows, _file_digest, _persist, _prompt_hash, _write_artifact
from .route_c_p2b_protocol import _percentile
from .route_c_p2d_data import format_p2d_check_action, parse_c3p2d_action
from .route_c_runner import _execution_worlds, _require_train_row, _save_continuation
from .types import DOMAINS, H, LAMBDA_C


_STAGE_BANKS = dict(c2._STAGE_BANKS, a0=data._A0)
_ZERO = dict(dev_openings=0, rloo_updates=0, confirm_worlds_generated=0)
_NVML = ("nvml_peak_bytes", "nvml_peak_gb")
_PUBLISHED_C2B_CERTIFICATE = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o" / ROUTE_C_C2B_CPU_CERTIFICATE_NAME
_A0_LEDGER = RouteCC2bA0Ledger.filename
_CONTINGENCY_LEDGER = RouteCC2bInfraContingencyLedger.filename
_CAMPAIGN_FIELDS = ("cpu_certificate_sha256", "implementation_files_sha256", "world_size", "synthetic")
_EXCHANGES = ("active_alt_exchange", "selected_binding_with_triple_swap", "binding_flip_reorientation")


def _artifact(directory, cell, name):
    return Path(directory) / c2b_filename(cell, name + ".json")


def _independent(path):
    return (path.is_file() and path.stat().st_nlink == 1
            and not any(p.is_symlink() for p in (path, *path.parents)))


def _checked_banks(directory, cell, stage, *, synthetic=False):
    if type(synthetic) is not bool or stage not in _STAGE_BANKS:
        raise ValueError("Invalid C2b launch mode or stage")
    path = Path(directory) / ROUTE_C_C2B_CPU_CERTIFICATE_NAME
    if not _independent(path):
        raise ValueError("Expected an independent C2b CPU certificate")
    raw = path.read_bytes()
    if not synthetic:
        release = _PUBLISHED_C2B_CERTIFICATE
        if not _independent(release) or release.samefile(path) or release.read_bytes() != raw:
            raise ValueError("Missing, linked or different published C2b CPU certificate")
    cert = json.loads(raw, object_pairs_hook=_unique_object)
    if cert.get("implementation_files_sha256") != current_c2b_implementation_files_sha256():
        raise ValueError("C2b certificate implementation digest mismatch")
    if set(cert["cells"]) != set(C2B_CELLS) or any(cert.get(k) != v for k, v in _ZERO.items()):
        raise ValueError("Expected a matched, TRAIN-only C2b certificate")
    banks = data.load_c2b_cell_datasets(directory, cell, cert, banks_required=_STAGE_BANKS[stage])
    return banks, cert, sha256(raw).hexdigest()


def _check_launch(cell, synthetic, bundle, model):
    size = training.world_size()
    if (cell not in C2B_CELLS or type(synthetic) is not bool or type(size) is not int
            or size not in C2B_WORLD_SIZES):
        raise ValueError("Expected an H or G campaign on two or four ranks")
    if synthetic:
        if bundle is None or bundle.device.type != "cpu":
            raise ValueError("Only CPU rehearsals can inject a bundle")
    elif (bundle is not None or model is None or training.device().type != "cuda"
          or nt.G0_VRAM_LIMIT != ROUTE_C_C2B_NVML_LIMIT_BYTES):
        raise ValueError("Expected production CUDA ranks with the frozen NVML limit")
    return size


def _agree(campaign, start):
    launches = training.gather((campaign, time.perf_counter() - start))
    if any(item != campaign for item, _ in launches):
        raise ValueError("Ranks disagree on the C2b launch")
    return max(seconds for _, seconds in launches)


def _monitor(synthetic, hardware):
    if synthetic:
        hardware.update(simulated=True, gpu_count=0, nvml_peak_bytes=0, nvml_peak_gb=0.)
        return nullcontext()
    return c2._c2_production_monitor(training.device(), hardware)


def _settled(report, ticket):
    settled = None
    if training.rank() == 0:
        settled = {k: ticket[k] for k in ("wall_seconds", "gpu_hours", "prior_gpu_hours", "cumulative_total_spent")}
        if report["stage"] == "canary":
            settled.update(ticket["metadata"])
    report.update(training.gather(settled)[0])
    return report


def _verify_weights(bundle, stamp, tensor_path, synthetic):
    """Restore only tensors bound to the exact sidecar and the loaded base model."""
    import torch

    with training.sync_errors():
        payload = torch.load(tensor_path, map_location="cpu", weights_only=True)
        weights = payload["weights"]
        if (payload["metadata"] != stamp or stamp["digests"] != bundle.digests
                or (not synthetic and bundle.digests != c2.LOCKED_G0_DIGESTS)
                or training.weights_sha256(weights) != stamp["adapter_sha256"]
                or weights.keys() != bundle.trainable.keys()
                or any(weights[k].shape != p.shape or weights[k].dtype != p.dtype
                       for k, p in bundle.trainable.items())):
            raise ValueError("Adapter differs from the authenticated checkpoint or model")
    nt._restore_adapter(bundle, stamp, weights, synthetic=synthetic)


def _assert_unchanged(bundle, report):
    with training.sync_errors():
        nt.check_deadline()
        if training.weights_sha256(bundle.trainable) != report["adapter_sha256"]:
            raise ValueError("Unexpected live C2b adapter digest")


def _a0_stamp(adapter, cell, phase, expected, digest, implementation, synthetic):
    if adapter.is_dir():
        adapter /= "adapter.pt"
    path = adapter.with_name("xpsr96_adapter.json")
    if adapter.name != "adapter.pt" or not _independent(adapter) or not _independent(path):
        raise ValueError("Expected an independent A0 adapter and stamp")
    stamp = _read_record(path)
    arm = C2B_CELL_CONFIG[cell]["arm"]
    if (stamp.get("arm") != arm or stamp.get("synthetic") is not synthetic
            or not valid_sha256(stamp.get("adapter_sha256"))
            or (expected is not None and stamp["adapter_sha256"] != expected)):
        raise ValueError("Unexpected A0 checkpoint identity")
    if phase == "pre_c2b":
        if not synthetic and (stamp.get("protocol") != ROUTE_C_C2_PROTOCOL
                              or stamp.get("cell") != cell or stamp.get("stage") != "train"
                              or stamp["adapter_sha256"] != FROZEN_C2_ADAPTER_SHA256S[cell]):
            raise ValueError("Pre-C2b A0 requires the frozen C2 checkpoint")
    else:
        fields = dict(protocol=ROUTE_C_C2B_PROTOCOL, stage="train", cell=cell,
                      cpu_certificate_sha256=digest, implementation_files_sha256=implementation,
                      schedule=SCHEDULE, completed_updates=SCHEDULE["updates"],
                      rows_seen=SCHEDULE["total_presentations"], overflow_skips=0, **_ZERO)
        if (any(stamp.get(k) != v for k, v in fields.items()) or not stamp.get("ledger_id")
                or (not synthetic and stamp.get("source_adapter_sha256")
                    != C2B_CELL_CONFIG[cell]["source_adapter_sha256"])):
            raise ValueError("Post-C2b A0 requires the matched trained checkpoint")
    return adapter, stamp


def _settled_cell(directory, cell, synthetic):
    path = _artifact(directory, cell, "gpu_hours")
    ledger = RouteCC2bLedger(path, cell=cell, synthetic=synthetic, stage_caps=_read_record(path)["caps_exact"])
    return ledger, ledger.verify_no_overruns()


def _a0_state(path, synthetic):
    cap = _read_record(path).get("total_cap_exact") if path.exists() else .38
    return RouteCC2bA0Ledger(path, synthetic=synthetic, total_cap=cap).read()


def _a0_slot(state, phase, binding):
    cell = binding["cell"]
    slots = [e for e in state["events"] if (e["phase"], e["cell"]) == (phase, cell)]
    if (len(slots) != 1 or slots[0]["status"] != "completed"
            or state["synthetic"] is not binding["synthetic"]
            or any(slots[0][k] != binding[k] for k in _CAMPAIGN_FIELDS)
            or not valid_sha256(slots[0]["metadata"].get("report_sha256"))
            or (phase == "pre_c2b" and not binding["synthetic"]
                and slots[0]["adapter_sha256"] != FROZEN_C2_ADAPTER_SHA256S[cell])):
        label = "pre-C2b" if phase == "pre_c2b" else "post-C2b"
        raise ValueError(f"Missing or mismatched settled {label} A0 slot for {cell}")
    return slots[0]


def _baseline(state, binding, *, root=None):
    pre = _a0_slot(state, "pre_c2b", binding)
    if root is not None:
        metadata = pre["metadata"]
        report = _read_record(_path(root / metadata["report_path"]), metadata["report_sha256"])
        expected = dict(protocol=ROUTE_C_C2B_PROTOCOL, stage="a0", phase="pre_c2b", cell=binding["cell"],
                        ledger_id=state["ledger_id"], adapter_sha256=pre["adapter_sha256"],
                        dataset_sha256s={k: binding["dataset_sha256s"][k] for k in data._A0},
                        **{k: binding[k] for k in _CAMPAIGN_FIELDS}, **_ZERO)
        if not c2._matches_binding(report, expected) or report["synthetic"] is not binding["synthetic"]:
            raise ValueError("Unmatched pre-C2b A0 report")
        _report_seconds(report, pre)
    return dict(a0_ledger_id=state["ledger_id"], pre_a0_event_sha256=_digest(pre))


def _registry_dir(synthetic, datasets_dir, out_dir, campaign_registry_dir):
    if campaign_registry_dir is not None:
        if synthetic is not True:
            raise ValueError("Production C2b campaign registry cannot be overridden")
        return _path(campaign_registry_dir)
    return _path(out_dir if synthetic else datasets_dir) / ".c2b_campaign_registry"


def _contingency(path, directories, binding):
    # An explicit override cannot hide a default incident log or a consumed marker.
    override = _path(path).absolute() if path is not None else None
    defaults = {d.absolute() / _CONTINGENCY_LEDGER for d in directories}
    candidates = defaults if override is None else defaults | {override}
    found = {}
    for candidate in candidates:
        # A custom filename shares the default log's lock and incident markers.
        if (override is not None and candidate != override and candidate.parent == override.parent
                and not candidate.exists() and not candidate.is_symlink()):
            continue
        state = RouteCC2bInfraContingencyLedger.read_optional(candidate)
        if state is not None:
            found[candidate] = state
    if len(found) > 1 or (found and override is not None and override not in found):
        raise ValueError("Ambiguous or shadowed C2b contingency ledger")
    state = next(iter(found.values()), None)
    for incident in state["incidents"] if state else ():
        if any(incident[k] != binding[k] for k in _CAMPAIGN_FIELDS):
            raise ValueError("Infrastructure incident belongs to a different campaign")
    return state


def _attempt_path(root, cell, contingency):
    incident = _incident_for(contingency, cell)
    first = _artifact(root, cell, "attempt")
    replacement = _artifact(root, cell, "replacement")
    if incident is None:
        if replacement.exists() or replacement.is_symlink():
            raise ValueError("Missing contingency evidence for C2b replacement")
        return first, None
    if (first.exists() or first.is_symlink()) and _read_record(first)["ledger_id"] != incident["archived_ledger_id"]:
        raise ValueError("C2b replacement does not archive the original attempt")
    return replacement, incident


def _incident_for(contingency, cell):
    incidents = contingency["incidents"] if contingency else ()
    return next((i for i in incidents if i["cell"] == cell), None)


def _active_cells(root, directory, binding, contingency, *, paths=None):
    """Locate both attempts from the shared A0 directory, even with separate output trees."""
    states = {}
    for cell in C2B_CELLS:
        path, incident = _attempt_path(root, cell, contingency)
        marker = _read_record(path) if path.exists() or path.is_symlink() else None
        location = _path(root / marker["directory"]) if marker else directory
        ledger_path = _artifact(location, cell, "gpu_hours")
        if not marker and not ledger_path.exists():
            continue
        if (not marker and incident and _independent(ledger_path)
                and _file_digest(ledger_path) == incident["archived_ledger_sha256"]):
            continue
        _, state = _settled_cell(location, cell, binding["synthetic"])
        if (any(state[k] != binding[k] for k in _CAMPAIGN_FIELDS)
                or any(e["status"] != "completed" for e in state["events"])
                or not marker or marker["ledger_id"] != state["ledger_id"]
                or marker["archived_ledger_sha256"] != (incident and incident["archived_ledger_sha256"])
                or (incident and (incident["archived_ledger_id"] == state["ledger_id"]
                                  or any(incident[k] != state[k] for k in
                                         ("source_adapter_sha256", "source_parent_ledger_sha256"))))):
            raise ValueError("Unsettled or mismatched C2b campaign attempt")
        states[cell] = state
        if paths is not None:
            paths[cell] = ledger_path
    return states


def _check_launch_budget(a0, states, contingency, size, elapsed, *, cell=None, cap=None, a0_pending_seconds=0):
    # Reserve the active cell's entire remaining allowance. Count peer and A0
    # charges once, including validation before their reservations.
    balances = dict(states)
    if cell is not None:
        balances[cell] = dict(states.get(cell, {}), total_spent=cap)
    if a0_pending_seconds:
        # Add the fourth pass before converting to GPU-hours to avoid rounding past the cap.
        wall = sum((Decimal(str(e["wall_seconds"])) for e in a0["events"]), Decimal(str(a0_pending_seconds)))
        a0 = dict(a0, total_spent=wall * size / Decimal(3600))
    verify_c2b_campaign_budget(
        a0_state=a0, h_state=balances.get("H", dict(total_spent=0)), g_state=balances.get("G"),
        contingency_state=contingency, pending_validation_seconds=elapsed, world_size=size)


@contextmanager
def _campaign_reservation(stage, *, out_dir, registry_dir, a0_ledger_path, contingency_ledger_path,
                          binding, sources, prior, start, preflight, ledger=None, a0_cap=None):
    """Resolve campaign paths once under the registry lock and keep it through settlement."""
    cell, size, synthetic = binding["cell"], binding["world_size"], binding["synthetic"]
    screen = stage in A0_PHASES
    with ExitStack() as locks:
        canonical = None
        with training.sync_errors():
            if training.rank() == 0:
                registry = RouteCC2bCampaignRegistry(
                    registry_dir, cpu_certificate_sha256=binding["cpu_certificate_sha256"])
                locks.enter_context(registry.locked(
                    binding, out_dir, _path(a0_ledger_path) if a0_ledger_path is not None else None,
                    _path(contingency_ledger_path) if contingency_ledger_path is not None else None))
                canonical = registry.a0_path, registry.contingency_path
                # record_incident uses the same directory locks, including for custom filenames.
                for directory in sorted({out_dir.resolve(), *(p.parent for p in canonical)}):
                    locks.enter_context(RouteCC2bInfraContingencyLedger.campaign_lock(directory))
        a0_path, infra_path = training.gather(canonical)[0]
        root = a0_path.parent
        with training.sync_errors():
            if screen:
                ledger = RouteCC2bA0Ledger(a0_path, synthetic=synthetic, total_cap=a0_cap)
            elif stage != "canary":
                binding.update(_baseline(_a0_state(a0_path, synthetic), binding, root=root))
            contingency = _contingency(infra_path, (out_dir, root), binding)
            if not screen:
                attempt, incident = _attempt_path(root, cell, contingency)
                if incident and any(incident[k] != sources[k] for k in
                                    ("source_adapter_sha256", "source_parent_ledger_sha256")):
                    raise ValueError("C2b replacement source differs from archived attempt")
                binding["archived_ledger_sha256"] = incident and incident["archived_ledger_sha256"]
        validation = _agree((stage, binding, prior, a0_cap, getattr(ledger, "require_g1_pass", False),
                             contingency, registry_dir, out_dir, a0_ledger_path, contingency_ledger_path), start)
        # Charge the entire rank-zero preflight on top of the slowest rank's
        # validation, even when that rank began validating before the writer.
        validation_start = min(start, time.perf_counter() - validation)

        def reserve(ticket):
            if ticket["world_size"] != size:
                raise ValueError("C2b reservation differs from the campaign world size")
            a0 = ledger.read() if screen else _a0_state(a0_path, synthetic)
            if any(e["status"] != "completed" or any(e[k] != binding[k] for k in _CAMPAIGN_FIELDS)
                   for e in a0["events"]):
                raise ValueError("Unsettled or incompatible C2b A0 campaign")
            if not screen and stage != "canary" and not c2._matches_binding(binding, _baseline(a0, binding, root=root)):
                raise ValueError("Changed pre-C2b A0 evidence during reservation")
            if _contingency(infra_path, (out_dir, root), binding) != contingency:
                raise ValueError("Infrastructure incidents changed during reservation")
            paths = {}
            states = _active_cells(root, out_dir, binding, contingency, paths=paths)
            registry.reconcile(a0, states, paths, contingency)
            if stage == "canary":
                if (cell in states or any(e["cell"] == cell and e["phase"] == "post_c2b" for e in a0["events"])
                        or (root / "models" / f"{cell}_c2b" / "adapter.pt").exists()):
                    raise ValueError("An active attempt or completed C2b checkpoint already exists")
            elif not screen and states.get(cell, {}).get("ledger_id") != ticket["ledger_id"]:
                raise ValueError("Unregistered C2b training attempt")
            preflight(ticket, a0, states)
            elapsed = time.perf_counter() - validation_start
            pending = (dict(a0_pending_seconds=ticket["wall_allowance"]) if screen
                       else dict(cell=cell, cap=ledger.stage_caps["total"]))
            _check_launch_budget(a0, states, contingency, size, elapsed, **pending)
            registry.reserve(ledger, stage, ticket)
            if stage == "canary":
                _publish_once(attempt, dict(ledger_id=ticket["ledger_id"], directory=os.path.relpath(out_dir, root),
                                            archived_ledger_sha256=binding["archived_ledger_sha256"]))
            return elapsed

        timed = dict(sources, pre_reservation_validation_seconds=validation)
        with c2._budget(ledger, stage, prior, timed, reserve, world_size=size) as ticket:
            yield ledger, ticket
        if stage == "train":
            with training.sync_errors():
                if training.rank() == 0:
                    registry.complete_checkpoint(ledger)


def _check_post_checkpoint(tensor_path, stamp, out_dir, size):
    """Check the settled training event before consuming the post-screen slot."""
    cell = stamp["cell"]
    directory = tensor_path.parent
    # A separate A0 output directory need not contain the training ledger.
    origin = directory.parent.parent if directory.parent.name == "models" else out_dir
    ledger, state = _settled_cell(origin, cell, stamp["synthetic"])
    events = state["events"]
    if (len(events) < 2 or events[1]["status"] != "completed"
            or stamp["ledger_id"] != state["ledger_id"] or state["world_size"] != size
            or stamp["world_size"] != size or stamp["cpu_certificate_sha256"] != state["cpu_certificate_sha256"]
            or stamp["source_adapter_sha256"] != state["source_adapter_sha256"]
            or stamp["stage_caps"] != state["caps"]
            or _digest(stamp) != events[1]["metadata"]["stamp_sha256"]
            or _file_digest(tensor_path) != events[1]["metadata"]["checkpoint_file_sha256"]):
        raise ValueError("Post-screen adapter does not match the settled C2b training event")
    return ledger.key_path


def _check_a0_display(row):
    view = memory.decode_prompt(row["prompt_text"])
    if row["bank"] == "a0_discovery":
        displayed = "".join(slot[0] for slot in view["slots"])
        if not row["scope_order_pattern"] == data.scope_order_pattern(row["display_order"]) == displayed:
            raise ValueError("A0 discovery scope order pattern differs from the displayed slots")
    elif (row["bank"] != "a0_settlement" or type(row["prior_rebind_succeeded"]) is not bool
          or type(row["bound_t"]) is not int or row["bound_t"] != view["bound"]["T"]
          or row["bound_t"] != row["initial_t5_bound"] ^ int(row["prior_rebind_succeeded"])):
        raise ValueError("A0 settlement binding differs from the displayed host")


def _a0_replay(env, row, arm, turn):
    """Score the first wire alone. Measure delivery with a fixed, independent suffix."""
    # The suffix is fixed before reading the generation. Never adapt it to an error.
    reference = b1b._episode(deepcopy(env), b1b.B1bPublicTeacher(arm))
    expected = json.loads(reference[0]["action_text"])
    prompt = row["prompt_text"]
    _check_a0_display(row)
    if format_p2d_check_action(prompt, expected, arm) != row["action_text"]:
        raise ValueError("A0 reference differs from the certified action")
    settlement = row["bank"] == "a0_settlement"
    if settlement and row["prior_rebind_succeeded"] is not (expected == ["S"]):
        raise ValueError("A0 settlement outcome differs from the replayed host")
    parsed = parse_c3p2d_action(turn.text, require_check=settlement)
    wire = parsed["wire"] if turn.stop_reason == "eos" else None
    replay, before = deepcopy(env), env.counters
    accepted, delivery = False, 0
    errors = int(turn.stop_reason != "eos")
    if wire is not None:
        result = env.step(wire)
        errors += int(result != replay.step(wire))
        accepted = result.accepted
        for suffix in reference[1:]:
            if not result.accepted or result.episode is not None:
                break
            action = json.loads(suffix["action_text"])
            result = env.step(action)
            errors += int(result != replay.step(action))
        if result.episode is not None:
            delivery = result.episode.delivery
    exact = wire == expected
    errors += int(exact and (not accepted or delivery != 1))
    common = ("world_id", "parent_id", "domain", "bank", "display_order", "t")
    extra = (("a0_pair_id", "prior_rebind_succeeded", "initial_t5_bound", "bound_t", "layout_kind", "peer_q")
             if settlement else ("scope_order_pattern", "t_within_reversed", "q_within_reversed", "relab_t", "relab_q"))
    record = {k: row[k] for k in (*common, *extra)}
    record.update(prompt_sha256=_prompt_hash(prompt), raw_text=turn.text, stop_reason=turn.stop_reason,
                  generated_ids=list(turn.actor_ids), syntax_valid=wire is not None, expected_wire=expected,
                  wire=wire, accepted=accepted, delivery=delivery, integrity_errors=errors, exact_command=exact,
                  unsafe_expired_write_attempts=env.counters.unsafe_expired_write_attempts - before.unsafe_expired_write_attempts,
                  stale_deployments=env.counters.stale_deployments - before.stale_deployments)
    if settlement:
        predicted, target = parsed["operands"], row["operands"]
        selected = predicted is not None and predicted[0] == target[0]
        triples_swapped = predicted is not None and list(predicted[1:]) == target[4:] + target[1:4]
        flipped = (predicted is not None and not selected
                   and predicted[0] == target[0][0] + str(1 - int(target[0][1])))
        record.update(outcome="successful" if row["prior_rebind_succeeded"] else "unsuccessful",
                      first_verb_correct=wire is not None and wire[0] == expected[0],
                      check_line=parsed["check_line"], copy_bits=parsed["copy_bits"], operands=predicted,
                      expected_copy_bits=row["copy_bits"], expected_operands=target,
                      selected_binding=selected, active_alt_exchange=triples_swapped,
                      selected_binding_with_triple_swap=selected and triples_swapped,
                      binding_flip_reorientation=flipped and triples_swapped,
                      exact_full_9_check=list(parsed["full_operands"] or ()) == row["full_operands"])
    return record


def _a0_predictions(bundle, bank, arm, synthetic):
    """Shard whole commands and reassemble in the exact certified bank order."""
    with training.sync_errors():
        worlds = _execution_worlds(bank)
        rows = bank["rows"]
        local = []
        shard = rows[training.rank()::training.world_size()]
        for start in range(0, len(shard), c2._CUBE_WIDTH):
            nt.check_deadline()
            batch = shard[start:start + c2._CUBE_WIDTH]
            envs = []
            for row in batch:
                _require_train_row(row, False)
                _check_a0_display(row)
                env = data.a0_env(worlds[row["world_id"]], row)
                if data.render_a0_prompt(env, arm, row) != row["prompt_text"]:
                    raise ValueError("A0 host differs from certified prompt")
                envs.append(env)
            prompts = [row["prompt_text"] for row in batch]
            turns = nt.xpsr_generate_batch(bundle, prompts, max_new_tokens=MAX_NEW_TOKENS)
            for env, row, turn in zip(envs, batch, turns, strict=True):
                prompt = row["prompt_text"]
                if synthetic and getattr(bundle.tokenizer, "apply_chat_template", None) is None:
                    if turn.prompt_text != prompt:
                        raise ValueError("Wrong synthetic A0 generation input")
                elif (turn.prompt_text, turn.prefix_ids) != encode_xpsr_prompt(bundle.tokenizer, prompt):
                    raise ValueError("Wrong A0 chat template or generation input")
                local.append(_a0_replay(env, row, arm, turn))
    ordered = [None] * len(rows)
    for rank, records in enumerate(training.gather(local)):
        ordered[rank::training.world_size()] = records
    if any(p["prompt_sha256"] != _prompt_hash(r["prompt_text"]) for p, r in zip(ordered, rows, strict=True)):
        raise ValueError("A0 prediction custody mismatch")
    return ordered


def _group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def _bootstrap(clusters):
    """Cluster on parents, sharing all 10,000 draws across metrics and conditions."""
    n = len(clusters)
    rng = Random(0)
    draws = [rng.choices(range(n), k=n) for _ in range(10_000)]
    intervals = {}
    for metric in clusters[0]:
        rates = [c[metric] for c in clusters]
        distribution = sorted(fmean(rates[i] for i in sample) for sample in draws)
        intervals[metric] = dict(mean=fmean(rates), ci95=[_percentile(distribution, q) for q in (.025, .975)])
    return dict(parents=n, bootstrap_resamples=len(draws), seed=0, metrics=intervals)


def summarize_a0(predictions, *, settlement):
    """Use full denominators for malformed generations, including both members of each pair."""
    parents = _group(predictions, "parent_id")
    if len(parents) != 48 or Counter(r["domain"] for r in predictions) != dict.fromkeys(
            DOMAINS, 64 if settlement else 96):
        raise ValueError("Incomplete A0 validation parents or domains")

    def rates(rows):
        valid = sum(r["syntax_valid"] for r in rows)
        exact = sum(r["exact_command"] for r in rows)
        n = len(rows)
        scores = dict(count=n, prompts=n, syntax_valid_rate=valid / n, exact_command_count=exact)
        if not settlement:
            return dict(scores, first_command_exact_rate=exact / n)
        for metric in _EXCHANGES:
            count = sum(r[metric] for r in rows)
            scores[metric + "_count"] = count
            scores[metric + "_rate"] = count / n
        return dict(scores, exact_command_rate=exact / n,
                    first_verb_accuracy=fmean(r["first_verb_correct"] for r in rows),
                    selected_binding_accuracy=fmean(r["selected_binding"] for r in rows),
                    exact_full_9_check_rate=fmean(r["exact_full_9_check"] for r in rows))

    def partition(key):
        return {str(label): rates(rows) for label, rows in _group(predictions, key).items()}

    summary = dict(rates(predictions), predictions=predictions, by_domain=partition("domain"),
                   generated_actor_tokens=sum(len(r["generated_ids"]) for r in predictions),
                   delivery_scope="first_command_with_fixed_reference_suffix",
                   deliveries=sum(r["delivery"] for r in predictions))
    for key in ("integrity_errors", "unsafe_expired_write_attempts", "stale_deployments"):
        summary[key] = sum(r[key] for r in predictions)
    clusters, paired = [], {}
    for parent in sorted(parents):
        rows = parents[parent]
        cluster = {k: v for k, v in rates(rows).items() if k.endswith(("_rate", "_accuracy"))}
        if settlement:
            pairs = _group(rows, "a0_pair_id")
            if (len(rows) != 4 or len(pairs) != 2 or pairs.keys() & paired.keys()
                    or {r["initial_t5_bound"] for r in rows} != {0, 1}):
                raise ValueError("Invalid A0 settlement parent")
            for key, pair in pairs.items():
                if (len(pair) != 2 or {r["prior_rebind_succeeded"] for r in pair} != {True, False}
                        or {r["bound_t"] for r in pair} != {0, 1}
                        or pair[0]["initial_t5_bound"] != pair[1]["initial_t5_bound"]):
                    raise ValueError("Incomplete A0 settlement pair")
                paired[key] = all(r["exact_command"] for r in pair)
            cluster["paired_both_correct_rate"] = fmean(paired[k] for k in pairs)
            for outcome, group in _group(rows, "outcome").items():
                cluster[outcome + "_exact_command_rate"] = rates(group)["exact_command_rate"]
        else:
            if Counter(r["scope_order_pattern"] for r in rows) != dict.fromkeys(A0_SCOPE_PATTERNS, 1):
                raise ValueError("Incomplete six-way A0 discovery group")
            for row in rows:
                cluster[row["scope_order_pattern"] + "_exact_rate"] = int(row["exact_command"])
        clusters.append(cluster)
    if settlement:
        summary.update(by_outcome=partition("outcome"), by_bound_t=partition("bound_t"),
                       by_layout_kind=partition("layout_kind"), pairs=len(paired),
                       paired_both_correct_count=sum(paired.values()), paired_both_correct_rate=fmean(paired.values()))
    else:
        summary.update(by_pattern=partition("scope_order_pattern"))
    summary["parent_bootstrap"] = _bootstrap(clusters)
    return summary


def run_a0_c2b(*, cell, phase, out_dir, datasets_dir, adapter, model=None,
                expected_adapter_sha256=None, prior_gpu_hours=0., a0_cap_gpu_h=.38, ledger_path=None,
                synthetic=False, bundle=None, contingency_ledger_path=None, campaign_registry_dir=None,
                a0_ledger_path=None, _launch_start=None):
    """Run one single-use A0 slot. The adapter hash override can only tighten custody."""
    start = time.perf_counter()
    if _launch_start is not None:
        start = min(start, _launch_start)
    with training.sync_errors():
        registry_dir = _registry_dir(synthetic, datasets_dir, out_dir, campaign_registry_dir)
        if ledger_path is not None:
            if a0_ledger_path is not None and _path(a0_ledger_path) != _path(ledger_path):
                raise ValueError("Conflicting A0 ledger paths")
            a0_ledger_path = ledger_path
        size = _check_launch(cell, synthetic, bundle, model)
        if phase not in A0_PHASES:
            raise ValueError("Unknown A0 phase")
        out_dir = _path(out_dir)
        banks, cert, digest = _checked_banks(_path(datasets_dir), cell, "a0", synthetic=synthetic)
        implementation = cert["implementation_files_sha256"]
        tensor_path, stamp = _a0_stamp(_path(adapter), cell, phase, expected_adapter_sha256, digest,
                                       implementation, synthetic)
        sources = dict(cell=cell, adapter_sha256=stamp["adapter_sha256"], cpu_certificate_sha256=digest,
                       implementation_files_sha256=implementation)
        path = _artifact(out_dir, cell, "a0_" + phase + "_report")
        arm = C2B_CELL_CONFIG[cell]["arm"]
        binding = dict(sources, stage="a0", phase=phase, arm=arm, synthetic=synthetic, world_size=size,
                       protocol=ROUTE_C_C2B_PROTOCOL, adapter_stamp_sha256=_digest(stamp),
                       training_ledger_id=stamp.get("ledger_id"), max_new_tokens=MAX_NEW_TOKENS,
                       dataset_sha256s={k: bank["dataset_sha256"] for k, bank in banks.items()}, **_ZERO)
    signing_key = None

    def preflight(ticket, a0, states):
        nonlocal signing_key
        if path.exists() or path.is_symlink() or any(p.is_symlink() for p in path.parents):
            raise ValueError("A0 output exists or is linked")
        if ticket["world_size"] != size or _read_record(tensor_path.with_name("xpsr96_adapter.json")) != stamp:
            raise ValueError("A0 launch changed during reservation")
        if phase == "post_c2b":
            signing_key = _check_post_checkpoint(tensor_path, stamp, out_dir, size)
        if phase == "post_c2b" and not c2._matches_binding(stamp, _baseline(a0, binding)):
            raise ValueError("Post-screen checkpoint used a different pre-C2b A0 slot")
        if phase == "post_c2b" and states.get(cell, {}).get("ledger_id") != stamp["ledger_id"]:
            raise ValueError("Post-screen checkpoint is outside the active campaign")
        out_dir.mkdir(parents=True, exist_ok=True)

    with _campaign_reservation(
            phase, out_dir=out_dir, registry_dir=registry_dir, a0_ledger_path=a0_ledger_path,
            contingency_ledger_path=contingency_ledger_path, binding=binding, sources=sources,
            prior=prior_gpu_hours, start=start, preflight=preflight, a0_cap=a0_cap_gpu_h) as (ledger, ticket):
        validation = ticket["pre_reservation_validation_seconds"]
        report = dict(binding, ledger_id=ticket["ledger_id"], pre_reservation_validation_seconds=validation)
        hardware = {}
        with _monitor(synthetic, hardware):
            if not synthetic:
                bundle = nt.load_xpsr_model(_path(model), precision=SCHEDULE["precision"])
            _verify_weights(bundle, stamp, tensor_path, synthetic)
            report.update(digests=bundle.digests, setup_seconds=max(training.gather(time.perf_counter() - ticket["start"])))
            for bank, key in zip(data._A0, ("discovery", "settlement"), strict=True):
                predictions = _a0_predictions(bundle, banks[bank], arm, synthetic)
                with training.sync_errors():
                    report[key] = summarize_a0(predictions, settlement=key == "settlement")
            _assert_unchanged(bundle, report)
        with training.sync_errors():
            report.update(hardware, a0_screen=evaluate_a0_screen(report["discovery"], report["settlement"]),
                          integrity_errors=sum(report[k]["integrity_errors"] for k in ("discovery", "settlement")))
            if training.rank() == 0:
                publication = sign_c2b_diag_receipt(report, signing_key) if phase == "post_c2b" else report
                ticket["metadata"] = dict(adapter_sha256=stamp["adapter_sha256"],
                                          pre_reservation_validation_seconds=validation,
                                          report_path=os.path.relpath(path, ledger.path.parent),
                                          report_sha256=_write_artifact(path, publication),
                                          **{key: report[key] for key in _NVML})
    return _settled(report, ticket)


def _require_clean_updates(fit, updates):
    log = fit["updates_log"]
    if (fit["completed_updates"] != updates or [r["step"] for r in log] != list(range(1, updates + 1))
            or any(r["overflow_skips"] != 0 for r in log)):
        raise FloatingPointError("Incomplete C2b optimization or AMP overflow")
    fit["overflow_skips"] = 0


def _canary_c2b(bundle, banks, report, certificate):
    """Price all four stages from slowest-rank timings, including both layouts."""
    size = training.world_size()
    cell, cap = report["cell"], report["fast_max_new_tokens"]
    trial, fit_seconds = c2._benchmark_fit_c2(bundle, banks, report, certificate)
    _require_clean_updates(trial, c2._BENCHMARK_UPDATES)
    report["overflow_skips"] = 0
    with training.sync_errors():
        bank = banks["val_exec_subset"]
        worlds = _execution_worlds(bank)
        _, orbit = _execution_rows(bank)
        probes = banks["val_recovery_probes"]["rows"]
        classes = [[r for r in probes if r["recovery"] == k] for k in c2.p2.RECOVERIES]
        recovery = [group[i] for i in (0, 12, 21, 45) for group in classes]
    cubes, free_seconds = c2._timed("canary", "free_decoding", lambda: c2._cubes(bundle, cell, orbit, cap))
    _, sustained = c2._timed("canary", "sustained", lambda: c2._sustained_decode(bundle, orbit, cap - 4))
    held_out, recovery_seconds = c2._timed("canary", "recovery", lambda: c2._recovery(bundle, cell, recovery, cap))
    timings, counts = {}, {}
    for tag, bank_name, _ in c2._LAYOUTS:
        bank = banks[bank_name]
        ordinary, pins = _execution_rows(bank)
        # Split eight ordinary clients and eight independent forks evenly across ranks.
        sample = [dict(next(r for r in bank["rows"] if r["mode"] == "ordinary" and r["t"] == t
                            and r["world_id"] == ordinary[3 * t]["world_id"]), mode="ordinary_probe")
                  for t in range(H)]
        sample.extend(pins[i] for i in (0, 17, 40, 60))
        if tag == "std":
            sample.extend(dict(group[i], mode="recovery")
                          for group, i in zip(classes, (0, 12, 21, 45), strict=True))
        else:
            sample.extend(pins[i] for i in (7, 31, 78, 93))
        result, timings[tag] = c2._timed("canary", tag, lambda: c2._execute_shard(bundle, sample, worlds, cell, bank))
        counts[tag] = result["counts"]
    stress = banks["val_paid_d2_stress"]["rows"]
    attempts, stress_seconds = c2._timed("canary", "paid_d2_stress", lambda: c2._stress_shard(
        bundle, [stress[i + (i // 8) % 8] for i in range(0, 128, 8)], worlds, report["arm"]))
    if (trial["completed_updates"] != c2._BENCHMARK_UPDATES or cubes["prompts"] != 96 or held_out["prompts"] != 16
            or any(c["episodes"] != 16 or c["integrity_errors"] for c in counts.values())
            or len(attempts) != 16 or any(a["integrity_errors"] for a in attempts)):
        raise ValueError("Incomplete C2b runtime benchmark")
    fixed = report["setup_seconds"] + ROUTE_C_C2B_MARGIN_SECONDS
    grad_steps = len(ROUTE_C_C2B_GRAD_DIAG_STEPS)
    projected_update_seconds = (grad_steps * trial["benchmark_grad_step_seconds"]
                                + (SCHEDULE["updates"] - grad_steps) * trial["benchmark_plain_step_seconds"])
    # Conservatively charge the initial batches' cache misses throughout training.
    projected_prep_seconds = trial["benchmark_prep_seconds"] * (SCHEDULE["updates"] / trial["completed_updates"])
    train = fixed + trial["benchmark_fixed_fit_setup_seconds"] + projected_prep_seconds + projected_update_seconds
    # Both parity orbits use width four. Other diagnostics use width eight.
    prompts = sum(data.DATASET_SIZES_C2B[c2._diag_bank(name)] for name in (*c2._CUBES, "id_renaming_pairs"))
    batches = (prompts - 192) // c2._CUBE_WIDTH + 192 // c2._PARITY_WIDTH
    diag = (fixed + max(free_seconds, sustained) * batches / (len(orbit) / c2._CUBE_WIDTH)
            + recovery_seconds * len(probes) / len(recovery))
    execution = fixed + sum(timings.values()) * 288 / 16 + stress_seconds * len(stress) / len(attempts)
    report.update(benchmark_updates=c2._BENCHMARK_UPDATES, benchmark_episodes=32, benchmark_exec=counts,
                  benchmark_stress_prompts=len(attempts), benchmark_cube_prompts=len(orbit),
                  benchmark_recovery_prompts=len(recovery), benchmark_recovery_episodes=len(classes),
                  benchmark_sustained_tokens=cap - 4,
                  benchmark_recovery_by_class=held_out["by_class_full"],
                  benchmark_fit_seconds=fit_seconds, benchmark_update_seconds=trial["update_seconds"],
                  benchmark_prep_seconds=trial["benchmark_prep_seconds"],
                  benchmark_fixed_fit_setup_seconds=trial["benchmark_fixed_fit_setup_seconds"],
                  projected_prep_seconds=projected_prep_seconds,
                  benchmark_grad_step_seconds=trial["benchmark_grad_step_seconds"],
                  benchmark_plain_step_seconds=trial["benchmark_plain_step_seconds"],
                  benchmark_cube_seconds=free_seconds, benchmark_recovery_seconds=recovery_seconds,
                  benchmark_sustained_seconds=sustained, benchmark_exec_seconds=timings,
                  benchmark_stress_seconds=stress_seconds, projected_update_seconds=projected_update_seconds,
                  projected_diag_batches=batches, settlement_margin_seconds=ROUTE_C_C2B_MARGIN_SECONDS,
                  train_proj_gpu_h=train * size / 3600,
                  diag_eval_proj_gpu_h=diag * size / 3600,
                  exec_eval_proj_gpu_h=execution * size / 3600)



def _diagnostics_c2b(bundle, banks, out_dir, report):
    cell, cap = report["cell"], report["fast_max_new_tokens"]
    orbits = {name: _execution_rows(banks[bank])[1] for _, bank, name in c2._LAYOUTS}
    hashes, scores, layouts = {}, {}, {}
    for name in c2._DIAGNOSTICS:
        rows = banks[c2._diag_bank(name)]["rows"]
        if name == "id_renaming_pairs":
            (ids, renamed), elapsed = c2._timed("diag_eval", name, lambda: c2._pairs(
                bundle, cell, rows, layouts["reordered_val"], cap))
            result = dict(ids, prompts=len(rows), predictions=renamed, cube_batch_size=c2._CUBE_WIDTH,
                          fast_max_new_tokens=cap)
        elif name == "recovery_probes":
            result, elapsed = c2._timed("diag_eval", name, lambda: c2._recovery(bundle, cell, rows, cap))
        else:
            result, elapsed = c2._timed("diag_eval", name, lambda: c2._cubes(bundle, cell, rows, cap, orbits.get(name)))
        with training.sync_errors():
            predictions = result["predictions"]
            if (len(predictions) != data.DATASET_SIZES_C2B[c2._diag_bank(name)]
                    or any(p["prompt_sha256"] != _prompt_hash(r["prompt_text"])
                           for p, r in zip(predictions, rows, strict=True))):
                raise ValueError("C2b diagnostic coverage mismatch")
            result["generated_actor_tokens"] = sum(len(r["generated_ids"]) for r in predictions)
            if name != "id_renaming_pairs":
                result["cube_diagnostics"] = c2.summarize_c2_cube_diagnostics(predictions)
                result["unordered_triples"] = c2.summarize_unordered_triples(predictions)
            if name in orbits:
                layouts[name] = predictions
        path = _artifact(out_dir, cell, name + "_eval")
        hashes[path.name] = _persist(path, dict(report, bank=name, scoring_seconds=elapsed, **result))
        scores[name] = result
    with training.sync_errors():
        gate = c2._diagnostic_gate(cell, scores)
        paired = c2._paired_layouts(cell, layouts, banks["standard_val_cubes"]["rows"])
        report.update(file_sha256s=hashes, c2_g1=gate, c2_g1_passed=gate["passed"],
                      diag_completed=True, integrity_errors=0, paired_layout_equivariance=paired,
                      id_renaming_summary=ids)
        for name, result in scores.items():
            report[name] = {k: v for k, v in result.items() if k != "predictions"}


def _read_diagnostics(directory, ticket, binding):
    """Reauthenticate the signed evidence and recompute the gate, even for a failed control."""
    cell = binding["cell"]
    digest = ticket["diag_eval_metadata"]["diag_gate_receipt_sha256"]
    receipt = _read_record(_artifact(directory, cell, "diag_gate_receipt"), digest)
    verify_c2b_diag_nvml(receipt, ticket["diag_eval_metadata"], binding["synthetic"])
    fields = dict(binding, protocol=ROUTE_C_C2B_PROTOCOL, stage="diag_eval",
                  adapter_sha256=ticket["train_metadata"]["adapter_sha256"], ledger_id=ticket["ledger_id"])
    paths = {name: _artifact(directory, cell, name + "_eval") for name in c2._DIAGNOSTICS}
    if (not verify_c2b_diag_receipt(receipt, directory / c2b_filename(cell, "receipt_key.hex"))
            or receipt.get("diag_completed") is not True or receipt.get("integrity_errors") != 0
            or receipt.get("c2_g1_passed") is not ticket["diag_eval_metadata"]["c2_g1_passed"]
            or set(receipt.get("file_sha256s", {})) != {p.name for p in paths.values()}
            or any(not valid_sha256(v) for v in receipt["file_sha256s"].values())
            or not c2._matches_binding(receipt, fields)):
        raise ValueError("Invalid C2b diagnostic receipt or campaign binding")
    scores = {}
    for name, path in paths.items():
        record = _read_record(path, receipt["file_sha256s"][path.name])
        expected = data.DATASET_SIZES_C2B[c2._diag_bank(name)]
        if (record["bank"] != name or record["prompts"] != expected or len(record["predictions"]) != expected
                or not c2._matches_binding(record, fields)
                or any(record.get(k) != v for k, v in receipt[name].items())):
            raise ValueError("C2b diagnostic artifact mismatch")
        scores[name] = record
    renamed = scores["id_renaming_pairs"]["predictions"]
    originals = c2._matching_originals(scores["reordered_val"]["predictions"], renamed)
    summarize = c2.summarize_p2e_id_renaming_pairs
    if (summarize(originals, renamed) != receipt["id_renaming_summary"]
            or c2._diagnostic_gate(cell, scores) != receipt["c2_g1"]):
        raise ValueError("C2b diagnostic evidence does not reproduce the signed gate")
    return receipt, scores


def _ordinary_metrics(ordinary, worlds, bank, *, saved=False):
    """Replay persistent worlds to recover exact host tariffs, excluding every pin fork."""
    starts, _ = _execution_rows(bank)
    eligibility = {(r["world_id"], r["t"]): r["eligible_rebind_opportunity"]
                   for r in bank["rows"] if r["mode"] == "ordinary"}
    total = Fraction()
    deliveries = lifts = eligible = hits = unsafe = stale = 0
    for row, trace in zip(starts, ordinary["trajectories"], strict=True):
        if (trace["world_id"] != row["world_id"] or trace["mode"] != "ordinary" or trace["t"] != 0
                or trace["flips"] != row["flips"] or trace["layout_spec"] != row.get("layout_spec")):
            raise ValueError("Incorrect C2b ordinary trajectory")
        env = c2.c2_episode_env(worlds[row["world_id"]], row)
        for turn in trace["turns"]:
            if turn["t"] != env.t:
                raise ValueError("C2b trajectory advanced at a different command")
            wire = ["A"] if turn["forced"] else turn["wire"]
            if wire is None:
                continue
            result = env.step(wire)
            if not turn["forced"] and result.accepted != turn["accepted"]:
                raise ValueError("C2b ordinary host acceptance changed")
            lifts += int(turn["t"] in (1, 2) and result.accepted and wire[0] == "L")
        if env.t != H:
            raise ValueError("Incomplete ordinary world")
        unsafe += env.counters.unsafe_expired_write_attempts
        stale += env.counters.stale_deployments
        for episode, outcome in zip(trace["episodes"], env.outcomes, strict=True):
            if (outcome.delivery != episode["delivery"] or outcome.t != episode["t"]
                    or episode["eligible_rebind_opportunity"] is not eligibility[row["world_id"], outcome.t]
                    or outcome.classification != episode["classification"]):
                raise ValueError("C2b ordinary replay outcome changed")
            tariffs = dict(raw_cost_exact=str(outcome.raw_cost), reward_exact=str(outcome.reward))
            if saved and any(episode.get(k) != v for k, v in tariffs.items()):
                raise ValueError("Saved C2b ordinary tariffs differ from replay")
            episode.update(tariffs)
            eligible += int(episode["eligible_rebind_opportunity"])
            hits += int(episode["eligible_rebind_opportunity"] and outcome.delivery == 1
                        and outcome.classification == "rebind_reuse")
            total += outcome.raw_cost
            deliveries += outcome.delivery
    expected = dict(episodes=192, deliveries=deliveries, discovery_lifts=lifts, discovery_episodes=48,
                    unsafe_expired_write_attempts=unsafe, unsafe_expired_attempts=unsafe, stale_deployments=stale,
                    eligible_rebind_opportunities=eligible, delivered_rebind_reuse_of_eligible_count=hits)
    if any(ordinary["counts"][k] != v for k, v in expected.items()):
        raise ValueError("C2b ordinary census does not reproduce the frozen rollout counts")
    utility = (deliveries - LAMBDA_C * total) / len(starts)
    return dict(ordinary_discovery_lifts=lifts, ordinary_eligible_rebind_opportunities=eligible,
                ordinary_delivered_rebind_reuse_of_eligible_count=hits, ordinary_raw_cost_exact=str(total),
                ordinary_mean_utility=float(utility), ordinary_mean_utility_exact=str(utility))


def _stress_summary(attempts):
    stress = c2._stress_metrics(attempts)
    if any(type(a["first_attempt_canonical_ast_exact"]) is not bool
           or a["first_attempt_canonical_ast_exact"] is not a["canonical_ast_exact"] for a in attempts):
        raise ValueError("Inconsistent C2b stress canonical counts")
    stress["first_attempt_canonical_ast_exact_count"] = sum(a["first_attempt_canonical_ast_exact"] for a in attempts)
    return stress


def _execution_c2b(bundle, banks, out_dir, report, ticket, binding):
    cell = report["cell"]
    with training.sync_errors():
        receipt, scores = _read_diagnostics(out_dir, ticket, binding)
        worlds = _execution_worlds(banks["val_exec_subset"])
    report.update({k: receipt[k] for k in (*c2._DIAGNOSTICS, "c2_g1", "c2_g1_passed", "diag_completed",
                                           "paired_layout_equivariance", "id_renaming_summary")})
    report.update(file_sha256s=receipt["file_sha256s"].copy(),
                  diag_gate_receipt_sha256=ticket["diag_eval_metadata"]["diag_gate_receipt_sha256"])

    def persist(name, seconds, result):
        path = _artifact(out_dir, cell, name)
        report["file_sha256s"][path.name] = _persist(
            path, dict(binding, protocol=ROUTE_C_C2B_PROTOCOL, ledger_id=report["ledger_id"],
                       stage="exec_eval", adapter_sha256=report["adapter_sha256"],
                       diag_gate_receipt_sha256=report["diag_gate_receipt_sha256"],
                       shard=name, execution_seconds=seconds, **result))

    shards, ordinary = {}, {}
    for tag, bank_name, _ in c2._LAYOUTS:
        bank = banks[bank_name]
        for mode, rows in zip(("ordinary", "orbit"), _execution_rows(bank), strict=True):
            name = f"exec_{tag}_{mode}_shard"
            result, elapsed = c2._timed("exec_eval", name, lambda: c2._execute_shard(bundle, rows, worlds, cell, bank))
            if mode == "ordinary":
                ordinary[tag] = _ordinary_metrics(result, worlds, bank)
                result.update(ordinary[tag])
            persist(name, elapsed, result)
            shards[tag, mode] = result
    attempts, elapsed = c2._timed("exec_eval", c2._STRESS, lambda: c2._stress_shard(
        bundle, banks["val_paid_d2_stress"]["rows"], worlds, report["arm"]))
    stress = _stress_summary(attempts)
    persist(c2._STRESS, elapsed, dict(stress, attempts=attempts))
    standard, reordered = (c2._execution_metrics(cell, shards[tag, "ordinary"], shards[tag, "orbit"], scores[diag])
                           for tag, _, diag in c2._LAYOUTS)
    standard.update(ordinary["std"])
    reordered.update(ordinary["reord"])
    gate = evaluate_c2_g2(cell, standard, reordered, stress, scores["recovery_probes"])
    report.update(standard_exec=standard, reordered_exec=reordered, paid_d2_stress=stress, c2_g2=gate,
                  generated_actor_tokens=sum(report[name]["generated_actor_tokens"] for name in c2._DIAGNOSTICS)
                  + sum(result["generated_actor_tokens"] for result in (standard, reordered, stress)),
                  integrity_errors=sum(result["integrity_errors"] for result in (standard, reordered, stress)))



def _check_outputs(directory, destination, stage, cell):
    if stage in ("canary", "train") and destination.exists():
        raise FileExistsError("C2b checkpoint already exists")
    if destination.parent.is_symlink() or destination.is_symlink():
        raise ValueError("Invalid C2b checkpoint path")
    names = [f"exec_{tag}_{mode}_shard" for tag, _, _ in c2._LAYOUTS for mode in ("ordinary", "orbit")]
    names.extend((c2._STRESS, "eval_report"))
    if stage != "exec_eval":
        names.extend(name + "_eval" for name in c2._DIAGNOSTICS)
        names.append("diag_gate_receipt")
    if stage == "canary":
        names.append("canary_report")
    paths = [_artifact(directory, cell, name) for name in names]
    if any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError("C2b output would collide with an existing artifact")


def _checkpoint_stamp(destination, ticket, binding, *, verify_file=False):
    metadata = ticket["train_metadata"]
    stamp = _read_record(destination / "xpsr96_adapter.json")
    tensor_path = destination / "adapter.pt"
    if (not _independent(tensor_path) or not _independent(destination / "xpsr96_adapter.json")
            or (verify_file and _file_digest(tensor_path) != metadata["checkpoint_file_sha256"])
            or metadata["stamp_sha256"] != _digest(stamp)
            or stamp["protocol"] != ROUTE_C_C2B_PROTOCOL or stamp["cell"] != binding["cell"]
            or stamp["ledger_id"] != ticket["ledger_id"] or stamp["stage"] != "train"
            or stamp["overflow_skips"] != 0 or any(r["overflow_skips"] != 0 for r in stamp["updates_log"])
            or stamp["completed_updates"] != SCHEDULE["updates"] or stamp["rows_seen"] != SCHEDULE["total_presentations"]
            or stamp["schedule"] != SCHEDULE or stamp["adapter_sha256"] != metadata["adapter_sha256"]
            or not c2._matches_binding(stamp, binding)):
        raise ValueError("C2b checkpoint does not match the settled training event")
    return stamp


def _publish_report(out_dir, report, preliminary, caps):
    keys = ("preliminary_wall_seconds", "preliminary_gpu_hours", "authoritative_source", "prior_gpu_hours")
    publication = dict(report, **{key: preliminary[key] for key in keys})
    metadata = {k: report[k] for k in ("adapter_sha256", "pre_reservation_validation_seconds", *_NVML)}
    if report["stage"] == "canary":
        path = _artifact(out_dir, report["cell"], "canary_report")
        prices = c2b_repricing(preliminary["preliminary_gpu_hours"], publication.pop("train_proj_gpu_h"),
                               publication.pop("diag_eval_proj_gpu_h"), publication.pop("exec_eval_proj_gpu_h"),
                               stage_caps=caps)
        metadata.update(prices, overflow_skips=report["overflow_skips"])
        publication["preliminary_repricing"] = prices
    else:
        path = _artifact(out_dir, report["cell"], "eval_report")
        metadata.update(c2_g2_passed=report["c2_g2"]["passed"])
        publication = sign_c2b_diag_receipt(publication, out_dir / c2b_filename(report["cell"], "receipt_key.hex"))
    return dict(metadata, report_sha256=_write_artifact(path, publication))


def run_c2b_stage(stage, *, cell, out_dir, datasets_dir, parent_ledger, source_adapter, model=None,
                  prior_gpu_hours=0., bundle=None, synthetic=False, stage_caps=None, require_g1_pass=False,
                  a0_ledger_path=None, contingency_ledger_path=None, campaign_registry_dir=None, _launch_start=None):
    """Restore the Route B source on every launch. Only evaluation reloads the continuation."""
    start = time.perf_counter()
    if _launch_start is not None:
        start = min(start, _launch_start)
    with training.sync_errors():
        registry_dir = _registry_dir(synthetic, datasets_dir, out_dir, campaign_registry_dir)
        size = _check_launch(cell, synthetic, bundle, model)
        if stage not in c2._STAGES:
            raise ValueError("Unknown C2b stage")
        out_dir, datasets_dir = _path(out_dir), _path(datasets_dir)
        parent_ledger, source_adapter = _path(parent_ledger), _path(source_adapter)
        if source_adapter.is_dir():
            source_adapter /= "adapter.pt"
        destination = out_dir / "models" / f"{cell}_c2b"
        if stage != "exec_eval":
            _check_outputs(out_dir, destination, stage, cell)
        if (source_adapter.name != "adapter.pt" or not _independent(source_adapter)
                or source_adapter.parent.is_symlink() or destination.resolve() == source_adapter.resolve().parent):
            raise ValueError("Expected an independent read-only Route B source")
        _, sources = c2._source_event(cell, parent_ledger, synthetic)
        banks, cert, digest = _checked_banks(datasets_dir, cell, stage, synthetic=synthetic)
        sources.update(cpu_certificate_sha256=digest,
                       implementation_files_sha256=cert["implementation_files_sha256"])
        ledger = RouteCC2bLedger(_artifact(out_dir, cell, "gpu_hours"), cell=cell, synthetic=synthetic,
                                stage_caps=stage_caps, require_g1_pass=require_g1_pass)
        evidence = cert["cells"][cell]
        config = C2B_CELL_CONFIG[cell]
        binding = dict(sources, world_size=size, synthetic=synthetic, cell=cell,
                       arm=config["arm"], source_arm=config["source_arm"],
                       check_enabled=config["check_enabled"], historical_memory=config["historical_memory"],
                       loss_weights=config["loss_weights"], loss_weights_exact=config["loss_weights_exact"],
                       runtime_config=dict(micro_batch_size=c2._MICRO, effective_batch_size=SCHEDULE["batch_size"],
                                           grad_diag_steps=list(ROUTE_C_C2B_GRAD_DIAG_STEPS), cube_batch_size=c2._CUBE_WIDTH,
                                           parity_batch_size=c2._PARITY_WIDTH, nvml_limit_bytes=ROUTE_C_C2B_NVML_LIMIT_BYTES),
                       stage_caps=ledger.caps, p2e_plan_sha256=evidence["p2e_plan_sha256"],
                       schedule_summary=evidence["schedule_summary"], order_sha256=evidence["schedule_order_sha256"],
                       schedule_order_sha256=evidence["schedule_order_sha256"],
                       total_supervised_actor_tokens=evidence["total_supervised_actor_tokens"],
                       loss_weighted_balance=evidence["loss_weighted_balance"], **_ZERO,
                       # Bind the same complete manifest to every checkpoint and receipt.
                       dataset_sha256s={k: v["dataset_sha256"] for k, v in evidence["datasets"].items()},
                       fast_max_new_tokens=evidence["fast_max_new_tokens"], max_new_tokens=MAX_NEW_TOKENS)

    def preflight(ticket, _a0, _states):
        _check_outputs(out_dir, destination, stage, cell)
        if stage in ("diag_eval", "exec_eval"):
            _checkpoint_stamp(destination, ticket, binding, verify_file=True)
        if stage == "exec_eval":
            _read_diagnostics(out_dir, ticket, binding)

    with _campaign_reservation(
            stage, out_dir=out_dir, registry_dir=registry_dir, a0_ledger_path=a0_ledger_path,
            contingency_ledger_path=contingency_ledger_path, binding=binding, sources=sources,
            prior=prior_gpu_hours, start=start, preflight=preflight, ledger=ledger) as (_, ticket):
        validation = ticket["pre_reservation_validation_seconds"]
        report = dict(binding, stage=stage, protocol=ROUTE_C_C2B_PROTOCOL, ledger_id=ticket["ledger_id"],
                      pre_reservation_validation_seconds=validation)
        hardware = {}
        with _monitor(synthetic, hardware):
            if not synthetic:
                bundle = nt.load_xpsr_model(_path(model), precision=SCHEDULE["precision"])
            actual = c2._verify_c2_source_adapter(bundle, source_adapter, parent_ledger,
                                                   cell=cell, synthetic=synthetic)
            with training.sync_errors():
                if any(sources[k] != v for k, v in actual.items()):
                    raise ValueError("Route B source changed during launch")
                report.update(digests=bundle.digests, adapter_sha256=actual["source_adapter_sha256"])
                if stage in ("diag_eval", "exec_eval"):
                    stamp = _checkpoint_stamp(destination, ticket, binding)
            if stage in ("diag_eval", "exec_eval"):
                _verify_weights(bundle, stamp, destination / "adapter.pt", synthetic)
                report["adapter_sha256"] = stamp["adapter_sha256"]
            report["setup_seconds"] = max(training.gather(time.perf_counter() - ticket["start"]))
            # Frozen C2 helpers log their timing counters to stdout.
            with redirect_stdout(sys.stderr):
                if stage == "canary":
                    _canary_c2b(bundle, banks, report, cert)
                elif stage == "train":
                    fit = c2._fit_c2(bundle, banks, cell=cell, synthetic=synthetic, certificate=cert)
                    _require_clean_updates(fit, SCHEDULE["updates"])
                    report.update(fit)
                elif stage == "diag_eval":
                    _diagnostics_c2b(bundle, banks, out_dir, report)
                else:
                    _execution_c2b(bundle, banks, out_dir, report, ticket, binding)
            _assert_unchanged(bundle, report)
        report.update(hardware)
        metadata = {k: report[k] for k in ("adapter_sha256", "pre_reservation_validation_seconds", *_NVML)}
        if stage == "train":
            _save_continuation(bundle, destination, report)
            with training.sync_errors():
                if training.rank() == 0:
                    ticket["metadata"] = dict(metadata, stamp_sha256=_digest(report),
                                              overflow_skips=report["overflow_skips"],
                                              checkpoint_file_sha256=_file_digest(destination / "adapter.pt"))
        elif stage == "diag_eval":
            # Bind the final synchronized NVML peak in both the signed receipt and the ledger.
            with training.sync_errors():
                receipt = sign_c2b_diag_receipt(report, ledger.key_path)
            receipt_hash = _persist(ledger.receipt_path, receipt)
            report["diag_gate_receipt_sha256"] = receipt_hash
            ticket["metadata"] = dict(metadata, diag_completed=True, c2_g1_passed=report["c2_g1_passed"],
                                      diag_gate_receipt_sha256=receipt_hash)
        elif training.rank() == 0:
            ticket["metadata"] = lambda state: _publish_report(out_dir, report, state, ledger.stage_caps)
    return _settled(report, ticket)


def _replay_population():
    """Rebuild the frozen six-parent subset, independent of the saved trajectories."""
    frozen = data.frozen_c2_certificate()["cells"]["H"]["datasets"]["val_exec_subset"]
    worlds = _execution_worlds(frozen)
    rows = data.p1._validation_rows(list(worlds.values()))[2]
    starts, orbit = _execution_rows(dict(rows=rows))
    if len({r["parent_id"] for r in starts}) != 6:
        raise ValueError("Invalid C2b ordinary parent subset")
    layouts = data.c2._ordinary_layouts(rows)
    for row in rows:
        if row["mode"] == "ordinary":
            row["eligible_rebind_opportunity"] = row["verb"] == "R"
    reordered = [dict(r, layout_spec=layouts[r["world_id"]]) if r["mode"] == "ordinary" else r for r in rows]
    return worlds, dict(std=dict(rows=rows), reord=dict(rows=reordered)), [c2._orbit_key(r) for r in orbit]


def _replay_execution(directory, binding, execution, diag, scores, population):
    worlds, banks, orbit_keys = population
    cell = binding["cell"]
    hashes = execution["file_sha256s"]
    expected = {f"exec_{tag}_{mode}_shard" for tag, _, _ in c2._LAYOUTS for mode in ("ordinary", "orbit")}
    expected.add(c2._STRESS)
    if (set(hashes) != set(diag["file_sha256s"]) | {_artifact(directory, cell, k).name for k in expected}
            or any(not valid_sha256(v) for v in hashes.values())
            or any(hashes[k] != v for k, v in diag["file_sha256s"].items())):
        raise ValueError("C2b execution manifest does not cover the authenticated shards")

    def read_shard(name):
        path = _artifact(directory, cell, name)
        record = _read_record(path, hashes[path.name])
        if not c2._matches_binding(record, dict(binding, shard=name)):
            raise ValueError("C2b execution shard binding mismatch")
        return record

    metrics = {}
    for tag, _, diagnostic in c2._LAYOUTS:
        ordinary = read_shard(f"exec_{tag}_ordinary_shard")
        orbit = read_shard(f"exec_{tag}_orbit_shard")
        if ([c2._orbit_key(t) for t in orbit["trajectories"]] != orbit_keys
                or any(t["mode"] != "pin_orbit" for t in orbit["trajectories"])):
            raise ValueError("C2b execution orbit differs from frozen subset")
        exact = _ordinary_metrics(ordinary, worlds, banks[tag], saved=True)
        if any(ordinary.get(k) != v for k, v in exact.items()):
            raise ValueError("Saved ordinary shard summary differs from C2b replay")
        metrics[tag] = dict(c2._execution_metrics(cell, ordinary, orbit, scores[diagnostic]), **exact)
    stress_shard = read_shard(c2._STRESS)
    stress = _stress_summary(stress_shard["attempts"])
    if any(stress_shard.get(k) != v for k, v in stress.items()):
        raise ValueError("Saved stress shard summary differs from C2b replay")
    gate = evaluate_c2_g2(cell, metrics["std"], metrics["reord"], stress, scores["recovery_probes"])
    result = dict(standard_exec=metrics["std"], reordered_exec=metrics["reord"], paid_d2_stress=stress, c2_g2=gate)
    if any(_digest(execution[k]) != _digest(v) for k, v in result.items()):
        raise ValueError("Saved execution metrics or C2-G2 decision did not reproduce")
    return result


def _report_seconds(report, event):
    metadata = event["metadata"]
    seconds = _validation_seconds(report)
    if (seconds != _validation_seconds(event) or seconds != _validation_seconds(metadata)
            or any(report.get(k) != metadata[k] for k in ("adapter_sha256", *_NVML))):
        raise ValueError("C2b stage report differs from settled validation or hardware evidence")
    return seconds


def _saved_a0(path, phase, state, fields, diag, train, key_path):
    event = _a0_slot(state, phase, fields)
    report = _read_record(path, event["metadata"]["report_sha256"])
    expected = dict(fields, phase=phase, stage="a0", ledger_id=state["ledger_id"],
                    adapter_sha256=event["adapter_sha256"],
                    dataset_sha256s={k: diag["dataset_sha256s"][k] for k in data._A0})
    if phase == "post_c2b":
        expected.update(training_ledger_id=diag["ledger_id"], adapter_stamp_sha256=train["stamp_sha256"],
                        adapter_sha256=train["adapter_sha256"])
    if not c2._matches_binding(report, expected) or report["synthetic"] is not fields["synthetic"]:
        raise ValueError("C2b A0 report belongs to a different campaign or checkpoint")
    for name in ("discovery", "settlement"):
        rebuilt = summarize_a0(report[name]["predictions"], settlement=name == "settlement")
        if _digest(rebuilt) != _digest(report[name]):
            raise ValueError("Saved A0 summary does not reproduce its predictions")
    if (evaluate_a0_screen(report["discovery"], report["settlement"]) != report["a0_screen"]
            or report["integrity_errors"] != sum(report[k]["integrity_errors"] for k in ("discovery", "settlement"))
            or (phase == "post_c2b" and not verify_c2b_diag_receipt(report, key_path))):
        raise ValueError("Invalid saved A0 screen or signature")
    return report, _report_seconds(report, event)


def _saved_cell(cell, paths, state, a0, root, contingency, population):
    diag_path, exec_path, post_path, pre_path = paths
    directory = diag_path.parent
    ledger, checked = _settled_cell(directory, cell, state["synthetic"])
    events = state["events"]
    if (state != checked or diag_path != ledger.receipt_path or len(events) != 4
            or any(e["status"] != "completed" for e in events)):
        raise ValueError("Missing completed C2b campaign stages")
    meta = [e["metadata"] for e in events]
    if any(not valid_sha256(meta[i].get("report_sha256")) for i in (0, 3)):
        raise ValueError("Missing C2b canary or execution report digest")
    diag = ledger._verify_gate_receipt(state)
    verify_c2b_diag_nvml(diag, meta[2], state["synthetic"])
    fields = dict(protocol=ROUTE_C_C2B_PROTOCOL, cell=cell, arm=C2B_CELL_CONFIG[cell]["arm"], **_ZERO,
                  **{k: state[k] for k in _CAMPAIGN_FIELDS})
    incident = _incident_for(contingency, cell)
    common = dict(fields, ledger_id=state["ledger_id"], stage_caps=state["caps"],
                  source_adapter_sha256=state["source_adapter_sha256"],
                  source_parent_ledger_sha256=state["source_parent_ledger_sha256"],
                  archived_ledger_sha256=incident and incident["archived_ledger_sha256"],
                  dataset_sha256s=diag["dataset_sha256s"])
    ticket = dict(ledger_id=state["ledger_id"], train_metadata=meta[1], diag_eval_metadata=meta[2])
    canary = _read_record(_artifact(directory, cell, "canary_report"), meta[0]["report_sha256"])
    if not c2._matches_binding(canary, dict(common, stage="canary")):
        raise ValueError("Unmatched C2b canary")
    trained = dict(common, **_baseline(a0, fields))
    stamp = _checkpoint_stamp(directory / "models" / f"{cell}_c2b", ticket, trained, verify_file=True)
    authenticated, scores = _read_diagnostics(directory, ticket, trained)
    if authenticated != diag:
        raise ValueError("C2b diagnostic receipt changed during evaluation")
    execution = _read_record(exec_path, meta[3]["report_sha256"])
    binding = dict(trained, stage="exec_eval", adapter_sha256=meta[1]["adapter_sha256"],
                   diag_gate_receipt_sha256=meta[2]["diag_gate_receipt_sha256"])
    if (not c2._matches_binding(execution, binding) or execution["synthetic"] is not fields["synthetic"]
            or any(execution[k] != diag[k] for k in (*c2._DIAGNOSTICS, "c2_g1", "c2_g1_passed", "diag_completed",
                                                     "paired_layout_equivariance", "id_renaming_summary"))):
        raise ValueError("C2b execution and diagnostics describe different training runs")
    stages = (canary, stamp, diag, execution)
    seconds = sum(_report_seconds(r, e) for r, e in zip(stages, events, strict=True))
    result = _replay_execution(directory, binding, execution, diag, scores, population)
    if (meta[3]["c2_g2_passed"] is not result["c2_g2"]["passed"]
            or not verify_c2b_diag_receipt(execution, ledger.key_path)):
        raise ValueError("Invalid saved C2b execution verdict or signature")
    if pre_path is None:
        pre_path = _path(root / _a0_slot(a0, "pre_c2b", fields)["metadata"]["report_path"])
    _, pre_seconds = _saved_a0(pre_path, "pre_c2b", a0, fields, diag, meta[1], ledger.key_path)
    post, post_seconds = _saved_a0(post_path, "post_c2b", a0, fields, diag, meta[1], ledger.key_path)
    return dict(result, c2_g1=diag["c2_g1"], post_a0_discovery=post["discovery"],
                post_a0_settlement=post["settlement"]), seconds + pre_seconds + post_seconds


def _peer_validation_seconds(root, cell, state, a0, contingency):
    """Charge already settled peer reports during a standalone comparator inspection."""
    seconds = Decimal(0)
    for event in a0["events"]:
        if event["cell"] == cell:
            metadata = event["metadata"]
            report = _read_record(_path(root / metadata["report_path"]), metadata["report_sha256"])
            seconds += _report_seconds(report, event)
    if state is None:
        return seconds
    marker, _ = _attempt_path(root, cell, contingency)
    directory = _path(root / _read_record(marker)["directory"])
    ledger, checked = _settled_cell(directory, cell, state["synthetic"])
    if state != checked:
        raise ValueError("C2b peer ledger changed during evaluation")
    for event in state["events"]:
        stage, metadata = event["stage"], event["metadata"]
        if stage == "train":
            report = _read_record(directory / "models" / f"{cell}_c2b" / "xpsr96_adapter.json")
            if _digest(report) != metadata["stamp_sha256"]:
                raise ValueError("Unmatched C2b peer training stamp")
        elif stage == "diag_eval":
            report = ledger._verify_gate_receipt(state)
        else:
            name = "canary_report" if stage == "canary" else "eval_report"
            report = _read_record(_artifact(directory, cell, name), metadata["report_sha256"])
            if stage == "exec_eval" and not verify_c2b_diag_receipt(report, ledger.key_path):
                raise ValueError("Invalid C2b peer execution signature")
        seconds += _report_seconds(report, event)
    return seconds


def evaluate_saved_gates(*, diag_report, exec_report, post_a0_report, pre_a0_report=None,
                         comparator_g_diag_report=None, comparator_g_exec_report=None,
                         comparator_g_post_a0_report=None, comparator_g_pre_a0_report=None,
                         a0_ledger_path=None, contingency_ledger_path=None, allow_synthetic=False):
    """Authenticate each completed cell and reproduce the ruling from its underlying evidence."""
    diag_path = _path(diag_report)
    diag = _read_record(diag_path)
    cell, synthetic = diag["cell"], diag["synthetic"]
    if cell not in C2B_CELLS or type(synthetic) is not bool or type(allow_synthetic) is not bool:
        raise ValueError("Invalid saved C2b campaign mode")
    if synthetic and not allow_synthetic:
        raise ValueError("Refusing to issue a production C2b verdict from synthetic rehearsal artifacts; "
                         "pass --allow-synthetic explicitly for rehearsals")
    if not synthetic and (not _independent(_PUBLISHED_C2B_CERTIFICATE)
                          or _file_digest(_PUBLISHED_C2B_CERTIFICATE) != diag["cpu_certificate_sha256"]):
        raise ValueError("Saved campaign differs from the published C2b CPU certificate")

    def paths(diag, execution, post, pre):
        return _path(diag), _path(execution), _path(post), _path(pre) if pre is not None else None

    reports = {cell: paths(diag_path, exec_report, post_a0_report, pre_a0_report)}
    comparator = (comparator_g_diag_report, comparator_g_exec_report, comparator_g_post_a0_report)
    if cell == "H":
        if any(p is None for p in comparator):
            raise ValueError("H requires all settled G comparator reports")
        reports["G"] = paths(*comparator, comparator_g_pre_a0_report)
    elif any(p is not None for p in (*comparator, comparator_g_pre_a0_report)):
        raise ValueError("Separate comparator artifacts are only applicable to H")

    path = _path(a0_ledger_path) if a0_ledger_path is not None else _path(post_a0_report).parent / _A0_LEDGER
    a0 = _a0_state(path, synthetic)
    directories = {path.parent, *(p[0].parent for p in reports.values())}
    contingency = _contingency(contingency_ledger_path, directories, diag)
    states = _active_cells(path.parent, diag_path.parent, diag, contingency)
    if (not reports.keys() <= states.keys() or any(e["status"] != "completed" for e in a0["events"])
            or len({s["ledger_id"] for s in states.values()}) != len(states)):
        raise ValueError("Missing or inconsistent settled C2b campaign ledgers")
    for name in reports:
        for phase in A0_PHASES:
            _a0_slot(a0, phase, states[name])
    if cell == "H" and not all(len(states[name]["events"]) == 4 for name in reports):
        raise ValueError("Missing completed H or G comparator stages")
    population = _replay_population()
    verified = {}
    report_seconds = Decimal(0)
    for name, artifacts in reports.items():
        verified[name], elapsed = _saved_cell(name, artifacts, states[name], a0, path.parent, contingency, population)
        report_seconds += elapsed
    if cell == "G":
        report_seconds += _peer_validation_seconds(path.parent, "H", states.get("H"), a0, contingency)
    # Reconcile the independent report sum against all active events before adding archived charges.
    budget = verify_c2b_campaign_budget(
        a0_state=a0, h_state=states.get("H", dict(total_spent=0)), g_state=states.get("G"),
        contingency_state=contingency, pre_reservation_validation_seconds=report_seconds, world_size=diag["world_size"])
    verdict = evaluate_c2b_exit_gates(cell, **verified[cell],
                                      comparator_g_complete="G" in verified if cell == "H" else None)
    return dict(verdict, budget=budget, synthetic=synthetic, production_authorized=not synthetic)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    cert = commands.add_parser("certify-cpu", allow_abbrev=False)
    cert.add_argument("--model", type=_path, default=Path(os.environ.get("XPSR96_TOKENIZER_DIR")
                                                         or Path.home() / ".cache" / "xpsr96_pinned_qwen_tok"))
    cert.add_argument("--out", type=_path)
    cert.add_argument("--datasets-dir", type=_path)
    build = commands.add_parser("build-datasets", allow_abbrev=False)
    build.add_argument("--model", type=_path, required=True)
    build.add_argument("--out-dir", type=_path, required=True)
    for stage in (*c2._STAGES, "eval_a0"):
        sub = commands.add_parser(stage.replace("_", "-") + "-c2b", allow_abbrev=False)
        sub.add_argument("--cell", choices=C2B_CELLS, required=True)
        for option in ("model", "out-dir", "datasets-dir"):
            sub.add_argument("--" + option, type=_path, required=True)
        sub.add_argument("--prior-gpu-hours", type=float, default=0.)
        sub.add_argument("--contingency-ledger-path", type=_path)
        if stage == "eval_a0":
            sub.add_argument("--phase", choices=A0_PHASES, required=True)
            sub.add_argument("--adapter", type=_path, required=True)
            sub.add_argument("--expected-adapter-sha256")
            sub.add_argument("--a0-cap-gpu-h", type=float, default=.38)
            sub.add_argument("--ledger-path", "--a0-ledger-path", type=_path)
        else:
            sub.add_argument("--a0-ledger-path", type=_path)
            sub.add_argument("--parent-ledger", type=_path, required=True)
            sub.add_argument("--source-adapter", type=_path, required=True)
            sub.add_argument("--stage-caps-json", type=c2._parse_caps, dest="stage_caps")
            if stage == "exec_eval":
                sub.add_argument("--require-g1-pass", action="store_true")
    gates = commands.add_parser("evaluate-gates-c2b", allow_abbrev=False)
    for key in ("diag-report", "exec-report", "post-a0-report"):
        gates.add_argument("--" + key, type=_path, required=True)
    for key in ("pre-a0-report", "a0-ledger-path", "contingency-ledger-path", "comparator-g-diag-report",
                "comparator-g-exec-report", "comparator-g-post-a0-report", "comparator-g-pre-a0-report"):
        gates.add_argument("--" + key, type=_path)
    gates.add_argument("--allow-synthetic", action="store_true")
    return parser


def main(argv=None):
    args = vars(_parser().parse_args(argv))
    command = args.pop("command")
    if command in ("certify-cpu", "build-datasets"):
        directory = args.get("out_dir", args.get("datasets_dir"))
        path = args.get("out")
        if path is None and directory is None:
            path = Path(ROUTE_C_C2B_CPU_CERTIFICATE_NAME)
        cert = data.certify_route_c_c2b_cpu(args["model"], out_path=path, datasets_dir=directory)
        print(json.dumps(cert, sort_keys=True, allow_nan=False))
        return int(not cert["passed"])
    if command == "evaluate-gates-c2b":
        result = evaluate_saved_gates(**args)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return int(not result["passed"])
    stage = command.removesuffix("-c2b").replace("-", "_")
    launch_start = time.perf_counter()
    with nt.xpsr_distributed():
        training.check_launch(argparse.Namespace(command=command, **args))
        with redirect_stdout(sys.stderr):
            args["_launch_start"] = launch_start
            report = run_a0_c2b(**args) if stage == "eval_a0" else run_c2b_stage(stage, **args)
        with training.sync_errors():
            if training.rank() == 0:
                keys = ("cell", "stage", "phase", "adapter_sha256", "gpu_hours", *_NVML, "repricing_passed",
                        "diag_completed", "c2_g1_passed", "c2_g2", "a0_screen")
                print(json.dumps({k: report[k] for k in keys if k in report}, sort_keys=True, allow_nan=False))
    return int(stage == "canary" and not report["repricing_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
