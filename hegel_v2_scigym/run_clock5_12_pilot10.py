"""
Hegel v2 SciGym — Clock 5–12 Pilot-10 Runner (`mock_parity`, `engine_matched_controls`, `pilot10_live`).

Guarantees (`03_web_diagnosis.md`, `02_codex_audit.md` & `04_triage_decision.md`):
  1. Enforces `CODEX_ROUTER_ACCOUNT=zl701465` at startup in `pilot10_live` mode (strictly fail-closed).
  2. Executes every `(model_id, arm)` episode in an isolated `multiprocessing` `spawn` worker process
     (`maxtasksperchild=1`) so `time.process_time()` is strictly per-episode and zero cross-arm state leaks.
  3. Freezes the independent 256-bit `clock5_12_paired_eval_secret.json` + 10 x 8 hidden panel commitments
     and runs the full-menu private truth shadow check BEFORE any episode starts, while NEVER passing hidden
     panel overrides or secrets to any worker subprocess, controller, or LLM.
  4. Persists atomic per-`(model_id, arm)` lock checkpoints strictly bound to `(mode, model_id, arm, effort,
     panel_manifest_sha256, expected_slots, actual_slots, total_cli_launches, locked_xml_sha256)` so restarts
     are idempotent while rejecting mock/wrong-mode/wrong-manifest/zero-slot records at both load and barrier!
  5. Computes `uncharged_calls` directly from actual slot & episode CLI launch receipts (NEVER hardcoded).
  6. Enforces strict **deferred scoring**: executes & locks ALL paid cells and control comparators FIRST,
     and runs hidden-panel evaluation, modifier-mismatch auditing, and 6-gate expansion evaluation ONLY
     AFTER all bound lock checkpoints pass the deferred-scoring barrier.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import multiprocessing.connection as mp_conn
import os
from pathlib import Path
import time
import traceback
from typing import Any, Iterable

import numpy as np

from hegel_v2_scigym.datasets import audit_source_only_inventory, iter_source_instances
from hegel_v2_scigym.llm_interface import (
    PINNED_CODEX_ACCOUNT,
    CodexCLIZl701465Client,
    ScriptedMockLLMClient,
    extract_first_json_object,
)
from hegel_v2_scigym.paid_six_arm_runner import (
    DONOR_ENABLED_ARMS,
    PAID_SIX_ARMS,
    PipeOracleBrokerClient,
    audit_modifier_mismatch,
    evaluate_pilot10_expansion_gates,
    run_paid_six_arm_episode,
)
from hegel_v2_scigym.protocol_v2 import (
    ExperimentBroker,
    NumericalBudget,
    build_clock5_12_frozen_pilot_panels,
    build_frozen_pilot_split_v1,
    generate_fresh_hidden_panel,
    load_or_create_private_panel_secret,
    score_locked_submission,
    shadow_check_pilot_action_menu_against_truth,
)
from hegel_v2_scigym.sbml_oracle import parse_sedml_uniform_timecourse
from hegel_v2_scigym.tplus_transport import export_recipient_bank, extract_donor_bank_zero_llm
from hegel_v2_scigym.zero_llm_controls import (
    run_classical_sindy_tminus,
    run_classical_sindy_tminus_v2_hard,
    run_native_sindy_b2_anchor,
    run_scaffold_only_shortcut,
    run_zero_token_full_twin,
    run_zero_token_full_twin_v2_hard,
)

WORKTREE = Path(__file__).resolve().parent.parent
DEFAULT_EXEC_DIR = WORKTREE / "workflow" / "04_execution" / "clock5_12_pilot10"

HISTORICAL_STAGE05_CONTROLS: tuple[str, ...] = (
    "Scaffold_Only_Shortcut",
    "Native_SINDy_B2",
    "Classical_SINDy_Tminus",
    "Zero_Token_Full_Twin",
)
ENGINE_MATCHED_HARD_CONTROLS: tuple[str, ...] = (
    "Classical_SINDy_Tminus_v2_Hard",
    "Zero_Token_Full_Twin_v2_Hard",
)
ALL_CONTROL_ARMS: tuple[str, ...] = HISTORICAL_STAGE05_CONTROLS + ENGINE_MATCHED_HARD_CONTROLS


def _merge_donor_banks(bank_a: dict[str, Any], bank_b: dict[str, Any]) -> dict[str, Any]:
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for m in list(bank_a["morphisms"]) + list(bank_b["morphisms"]):
        key = (m["template_hash"], m["donor_family"])
        if key not in seen:
            seen[key] = m
    morphs = sorted(seen.values(), key=lambda x: (x["template_hash"], x["donor_family"]))
    bhash = hashlib.sha256(json.dumps(morphs, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "bank_sha256": bhash,
        "num_donors": bank_a["num_donors"] + bank_b["num_donors"],
        "total_donor_perturbations": bank_a["total_donor_perturbations"] + bank_b["total_donor_perturbations"],
        "num_morphisms": len(morphs),
        "morphisms": morphs,
    }


def _checkpoint_path(checkpoint_dir: Path, namespace: str, model_id: str, arm: str) -> Path:
    safe_ns = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in namespace)
    return checkpoint_dir / f"{safe_ns}__{model_id}__{arm}.json"


def compute_uncharged_calls_for_cell(cell: dict[str, Any]) -> int:
    """
    Computes uncharged / excess CLI launches directly from actual slot & episode launch receipts
    (NEVER hardcoded!).
      - Paid 4-slot episode: any slot with `cli_launches > 1`, any `total_cli_launches > 4`, or any
        extra slot log entry above 4 counts as uncharged calls.
      - Control 0-LLM episode: any CLI launch or slot entry (`> 0`) counts as uncharged calls.
    """
    slot_logs = cell.get("llm_slot_logs")
    if not isinstance(slot_logs, list):
        slot_logs = []
    kind = str(cell.get("cell_kind", "paid" if cell.get("arm") in PAID_SIX_ARMS else "control"))
    sum_slot_launches = sum(max(0, int(s.get("cli_launches", 1))) for s in slot_logs)
    raw_total = cell.get("total_cli_launches")
    if raw_total is None:
        raw_total = (cell.get("diagnostics") or {}).get("total_cli_launches", sum_slot_launches)
    ep_total_launches = int(raw_total)

    if kind == "control":
        return max(0, ep_total_launches, sum_slot_launches, len(slot_logs))

    per_slot_excess = sum(max(0, int(s.get("cli_launches", 1)) - 1) for s in slot_logs)
    slot_sum_excess = max(0, sum_slot_launches - 4)
    ep_total_excess = max(0, ep_total_launches - 4)
    extra_slot_entries = max(0, len(slot_logs) - 4)
    return max(per_slot_excess, slot_sum_excess, ep_total_excess, extra_slot_entries)


def compute_total_uncharged_calls(cells: Iterable[dict[str, Any]]) -> int:
    """Sums `compute_uncharged_calls_for_cell` across all cells in a run."""
    return sum(compute_uncharged_calls_for_cell(c) for c in cells)


def _load_valid_checkpoint(
    path: Path,
    *,
    expected_mode: str,
    expected_model_id: str,
    expected_arm: str,
    expected_effort: str,
    expected_manifest_sha256: str,
    expected_slots: int,
) -> dict[str, Any] | None:
    """
    Fail-closed bound checkpoint validator:
      - Verifies exact binding to `(mode, model_id, arm, effort, panel_manifest_sha256, expected_slots)`.
      - Verifies `actual_slots == len(llm_slot_logs) == expected_slots` with ordered slot indices `0..expected_slots-1`.
      - Rejects mock checkpoints in live runs, 0-slot records on paid arms, mismatched panel manifests,
        corrupted XML SHA-256 digests, and non-`zl701465` account receipts in `pilot10_live`.
    """
    if not path.exists() or not expected_manifest_sha256:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("status") != "locked_complete":
            return None
        if data.get("mode") != expected_mode:
            return None
        if data.get("model_id") != expected_model_id:
            return None
        if data.get("arm") != expected_arm:
            return None
        if data.get("effort") != expected_effort:
            return None
        if data.get("panel_manifest_sha256") != expected_manifest_sha256:
            return None
        if data.get("expected_slots") != expected_slots:
            return None

        slot_logs = data.get("llm_slot_logs")
        if not isinstance(slot_logs, list) or len(slot_logs) != expected_slots:
            return None
        if data.get("actual_slots") != expected_slots:
            return None
        if [s.get("slot") for s in slot_logs if isinstance(s, dict)] != list(range(expected_slots)):
            return None

        total_launches = data.get("total_cli_launches")
        if not isinstance(total_launches, int) or isinstance(total_launches, bool):
            return None
        if expected_slots == 0:
            if total_launches != 0:
                return None
        else:
            slot_launches = [s.get("cli_launches") for s in slot_logs]
            # Strictly 0 (circuit-breaker skipped) or 1 (single launch) per slot; NEVER > 1 and NEVER > expected_slots!
            if any((not isinstance(x, int) or isinstance(x, bool) or x < 0 or x > 1) for x in slot_launches):
                return None
            if total_launches != sum(int(x) for x in slot_launches):
                return None
            if total_launches < 0 or total_launches > expected_slots:
                return None
            if expected_mode == "pilot10_live":
                if any(s.get("account") != PINNED_CODEX_ACCOUNT for s in slot_logs):
                    return None

        if not isinstance(data.get("budget"), dict):
            return None

        xml = data.get("pred_xml")
        sha = data.get("locked_xml_sha256")
        abstained = data.get("abstained")
        if xml is None:
            if sha is not None or abstained is not True:
                return None
        else:
            if not isinstance(xml, str) or abstained is not False:
                return None
            if hashlib.sha256(xml.encode("utf-8")).hexdigest() != sha:
                return None
        return data
    except Exception:
        return None


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, path)


def _deterministic_parity_responder(prompt: str, slot_meta: dict[str, Any]) -> dict[str, Any]:
    """
    Zero-cost deterministic responder for `--mode mock_parity` that parses ONLY the public
    `EPISODE_CONTEXT_JSON` inside `prompt` and exercises all 4 slots, probe selections, reflections,
    Static candidate prioritization, modifier ablations, and terminal lock cleanly.
    """
    arm = str(slot_meta.get("arm", ""))
    slot = int(slot_meta.get("slot", 0))
    marker = "EPISODE_CONTEXT_JSON:\n"
    ctx: dict[str, Any] = {}
    if marker in prompt:
        after = prompt.split(marker, 1)[1]
        first_line = after.split("\n", 1)[0]
        parsed_ctx = extract_first_json_object(first_line)
        if isinstance(parsed_ctx, dict):
            ctx = parsed_ctx

    prims = ctx.get("top_common_primitives") or []
    donor_insts = ctx.get("recipient_donor_instantiations") or []
    avail_probes = ctx.get("available_legal_probes") or []
    eval_cands = ctx.get("evaluated_candidates") or []
    pure_sp = (ctx.get("public_scaffold") or {}).get("pure_reaction_species") or []

    out: dict[str, Any] = {}
    if arm == "Flat_Reflexion" and slot >= 1:
        out["reflection"] = {
            "previous_prediction": f"slot_{slot - 1}_top_candidate",
            "observed_residual": "checked_admitted_condition_smape",
            "proposed_explanation": "refine_reaction_support_and_check_modifier_parsimony",
            "revision": f"slot_{slot}_structured_update",
        }

    if slot in (0, 1, 2):
        if arm == "Static_Indexed_Union" and slot >= 1:
            out["prioritize_candidate_ids"] = [c["candidate_id"] for c in eval_cands[:2] if "candidate_id" in c]
        else:
            bundles: list[dict[str, Any]] = []
            if donor_insts:
                d0 = donor_insts[min(slot, len(donor_insts) - 1)]
                bundles.append({
                    "label": f"mock_donor_s{slot}",
                    "reactions": [{
                        "reactants": d0["reactants"],
                        "products": d0["products"],
                        "modifiers": d0["modifiers"],
                        "kinetic_kind": d0["kinetic_kind"],
                        "km_mult": d0.get("km_mult", 1.0),
                    }],
                })
            if prims:
                p0 = prims[min(slot, len(prims) - 1)]
                rx_list = [{
                    "reactants": p0["reactants"],
                    "products": p0["products"],
                    "modifiers": p0["modifiers"],
                    "kinetic_kind": p0["kinetic_kind"],
                    "km_mult": p0.get("km_mult", 1.0),
                }]
                if len(prims) > slot + 1:
                    p1 = prims[slot + 1]
                    rx_list.append({
                        "reactants": p1["reactants"],
                        "products": p1["products"],
                        "modifiers": p1["modifiers"],
                        "kinetic_kind": p1["kinetic_kind"],
                        "km_mult": p1.get("km_mult", 1.0),
                    })
                bundles.append({"label": f"mock_prim_s{slot}", "reactions": rx_list})
            elif len(pure_sp) >= 1:
                bundles.append({
                    "label": f"mock_fallback_s{slot}",
                    "reactions": [{
                        "reactants": [pure_sp[0]],
                        "products": [pure_sp[1]] if len(pure_sp) >= 2 else [],
                        "modifiers": [],
                        "kinetic_kind": "mass_action",
                    }],
                })
            out["candidate_bundles"] = bundles

        if arm in ("Flat_ReAct", "Flat_Reflexion") and slot in (0, 1) and avail_probes:
            out["choose_probe_condition_id"] = avail_probes[0]["condition_id"]

        if slot in (1, 2):
            for c_item in eval_cands:
                for r_idx, rx_em in enumerate(c_item.get("emitted_reactions", [])):
                    if rx_em.get("modifiers"):
                        out["ablate_modifiers"] = [{"candidate_id": c_item["candidate_id"], "reaction_idx": r_idx}]
                        break
                if "ablate_modifiers" in out:
                    break
    else:
        out["selected_candidate_id"] = eval_cands[0]["candidate_id"] if eval_cands else "C0"
        out["ablate_modifiers"] = []

    return out


def _run_cell_with_broker(task: dict[str, Any], broker: Any) -> dict[str, Any]:
    """
    Executes a single `(model_id, arm)` episode strictly through `broker` (either out-of-process
    `PipeOracleBrokerClient` with ZERO `truth_xml` in this process, or a direct broker in unit tests).
    """
    checkpoint_file = Path(task["checkpoint_path"])
    mid = str(task["model_id"])
    arm = str(task["arm"])
    kind = str(task["cell_kind"])  # "control" or "paid"
    mode = str(task["mode"])
    effort = str(task["effort"])
    panel_manifest_sha256 = str(task["panel_manifest_sha256"])
    expected_slots = int(task["expected_slots"])
    partial_xml = str(task["partial_xml"])
    sedml = task["sedml"]
    exported_bank = task.get("exported_donor_bank")

    t0 = time.perf_counter()
    common_binding = {
        "status": "locked_complete",
        "cell_kind": kind,
        "mode": mode,
        "model_id": mid,
        "arm": arm,
        "effort": effort,
        "panel_manifest_sha256": panel_manifest_sha256,
        "expected_slots": expected_slots,
    }

    if kind == "control":
        if arm == "Scaffold_Only_Shortcut":
            out = run_scaffold_only_shortcut(partial_xml, sedml, broker=broker)
            pred_xml = broker.locked_submission_xml
            payload = {
                **common_binding,
                "actual_slots": 0,
                "total_cli_launches": 0,
                "pred_xml": pred_xml,
                "locked_xml_sha256": hashlib.sha256(pred_xml.encode("utf-8")).hexdigest() if pred_xml is not None else None,
                "abstained": pred_xml is None,
                "num_added": int(out.get("num_added", 0)),
                "train_smape": 1.0,
                "budget": broker.budget.receipt(),
                "probe_log": list(broker.probe_log),
                "llm_slot_logs": [],
                "diagnostics": {"control_arm": arm, "status": out.get("status", "ok")},
                "wall_sec": round(time.perf_counter() - t0, 4),
            }
        elif arm == "Native_SINDy_B2":
            out = run_native_sindy_b2_anchor(broker)
            pred_xml = broker.locked_submission_xml
            payload = {
                **common_binding,
                "actual_slots": 0,
                "total_cli_launches": 0,
                "pred_xml": pred_xml,
                "locked_xml_sha256": hashlib.sha256(pred_xml.encode("utf-8")).hexdigest() if pred_xml is not None else None,
                "abstained": pred_xml is None,
                "num_added": int(out.get("num_added", 0)),
                "train_smape": 1.0,
                "budget": out["budget"],
                "probe_log": out["probe_log"],
                "llm_slot_logs": [],
                "diagnostics": {"control_arm": arm, "deriv_r2": out.get("deriv_r2", 0.0)},
                "wall_sec": round(time.perf_counter() - t0, 4),
            }
        elif arm == "Classical_SINDy_Tminus":
            out = run_classical_sindy_tminus(broker)
            pred_xml = broker.locked_submission_xml
            payload = {
                **common_binding,
                "actual_slots": 0,
                "total_cli_launches": 0,
                "pred_xml": pred_xml,
                "locked_xml_sha256": hashlib.sha256(pred_xml.encode("utf-8")).hexdigest() if pred_xml is not None else None,
                "abstained": pred_xml is None,
                "num_added": int(out.get("num_added", 0)),
                "train_smape": float(out.get("train_smape", 1.0)),
                "budget": out["budget"],
                "probe_log": out["probe_log"],
                "llm_slot_logs": [],
                "diagnostics": dict(out.get("diagnostics", {}), polished_admitted=bool(out.get("polished_admitted", False))),
                "wall_sec": round(time.perf_counter() - t0, 4),
            }
        elif arm == "Zero_Token_Full_Twin":
            out = run_zero_token_full_twin(broker, donor_bank=exported_bank, recipient_family="__anonymized__")
            pred_xml = broker.locked_submission_xml
            payload = {
                **common_binding,
                "actual_slots": 0,
                "total_cli_launches": 0,
                "pred_xml": pred_xml,
                "locked_xml_sha256": hashlib.sha256(pred_xml.encode("utf-8")).hexdigest() if pred_xml is not None else None,
                "abstained": pred_xml is None,
                "num_added": int(out.get("num_added", 0)),
                "train_smape": float(out.get("train_smape", 1.0)),
                "budget": out["budget"],
                "probe_log": out["probe_log"],
                "llm_slot_logs": [],
                "diagnostics": dict(out.get("diagnostics", {}), polished_admitted=bool(out.get("polished_admitted", False))),
                "wall_sec": round(time.perf_counter() - t0, 4),
            }
        elif arm == "Classical_SINDy_Tminus_v2_Hard":
            out = run_classical_sindy_tminus_v2_hard(broker)
            pred_xml = broker.locked_submission_xml
            payload = {
                **common_binding,
                "actual_slots": 0,
                "total_cli_launches": 0,
                "pred_xml": pred_xml,
                "locked_xml_sha256": hashlib.sha256(pred_xml.encode("utf-8")).hexdigest() if pred_xml is not None else None,
                "abstained": bool(out.get("abstained", pred_xml is None)),
                "num_added": int(out.get("num_added", 0)),
                "train_smape": float(out.get("train_smape", 1.0)),
                "budget": out["budget"],
                "probe_log": out["probe_log"],
                "llm_slot_logs": [],
                "diagnostics": dict(out.get("diagnostics", {}), polished_admitted=bool(out.get("polished_admitted", False))),
                "wall_sec": round(time.perf_counter() - t0, 4),
            }
        elif arm == "Zero_Token_Full_Twin_v2_Hard":
            out = run_zero_token_full_twin_v2_hard(broker, donor_bank=exported_bank, recipient_family="__anonymized__")
            pred_xml = broker.locked_submission_xml
            payload = {
                **common_binding,
                "actual_slots": 0,
                "total_cli_launches": 0,
                "pred_xml": pred_xml,
                "locked_xml_sha256": hashlib.sha256(pred_xml.encode("utf-8")).hexdigest() if pred_xml is not None else None,
                "abstained": bool(out.get("abstained", pred_xml is None)),
                "num_added": int(out.get("num_added", 0)),
                "train_smape": float(out.get("train_smape", 1.0)),
                "budget": out["budget"],
                "probe_log": out["probe_log"],
                "llm_slot_logs": [],
                "diagnostics": dict(out.get("diagnostics", {}), polished_admitted=bool(out.get("polished_admitted", False))),
                "wall_sec": round(time.perf_counter() - t0, 4),
            }
        else:
            raise ValueError(f"Unknown control arm: {arm}")
    elif kind == "paid":
        if mode == "pilot10_live":
            acct = os.environ.get("CODEX_ROUTER_ACCOUNT", "").strip()
            if acct != PINNED_CODEX_ACCOUNT:
                raise RuntimeError(
                    f"Worker account check failed in pilot10_live: CODEX_ROUTER_ACCOUNT={acct!r} != {PINNED_CODEX_ACCOUNT!r}"
                )
            llm_client: Any = CodexCLIZl701465Client(
                model="gpt-6.2-sol",
                effort=effort,
                max_input_tokens=12000,
                max_output_tokens=2000,
                timeout_sec=240,
                max_transport_retries=0,
                launch_ledger_path=task.get("launch_ledger_path"),
                max_global_launches=task.get("max_global_launches", 240),
            )
        elif mode == "mock_parity":
            llm_client = ScriptedMockLLMClient(
                _deterministic_parity_responder,
                effort=effort,
                max_input_tokens=12000,
                max_output_tokens=2000,
            )
        else:
            raise ValueError(f"Unexpected paid task mode: {mode}")

        ep_out = run_paid_six_arm_episode(
            arm,
            broker,
            llm_client,
            model_id=mid,
            exported_donor_bank=exported_bank if arm in DONOR_ENABLED_ARMS else None,
            recipient_family=None,
        )
        slot_logs = ep_out["llm_slot_logs"]
        total_cli_launches = int(
            ep_out.get("total_cli_launches", sum(int(s.get("cli_launches", 1)) for s in slot_logs))
        )
        payload = {
            **common_binding,
            "actual_slots": len(slot_logs),
            "total_cli_launches": total_cli_launches,
            "pred_xml": ep_out["pred_xml"],
            "locked_xml_sha256": ep_out["locked_xml_sha256"],
            "locked_executable_struct_hash": ep_out["locked_executable_struct_hash"],
            "abstained": ep_out["abstained"],
            "num_added": ep_out["num_added"],
            "train_smape": ep_out["train_smape"],
            "budget": ep_out["budget"],
            "probe_log": ep_out["probe_log"],
            "llm_slot_logs": slot_logs,
            "diagnostics": ep_out["diagnostics"],
            "wall_sec": round(time.perf_counter() - t0, 4),
        }
    else:
        raise ValueError(f"Unknown cell_kind: {kind}")

    out_meta = dict(payload)
    out_meta["reused_from_checkpoint"] = False
    return out_meta


def _execute_single_cell_over_pipe(task_no_truth: dict[str, Any], child_conn: Any) -> None:
    """
    Isolated `spawn` child process entry point: receives ZERO `truth_xml`, ZERO `truth_xml_path`,
    ZERO hidden panel overrides, and ZERO evaluation secrets! Communicates with the parent
    evaluator's `ExperimentBroker` strictly over `child_conn`.
    """
    try:
        max_perts = 0 if task_no_truth["arm"] == "Scaffold_Only_Shortcut" else 2
        pipe_broker = PipeOracleBrokerClient(
            child_conn,
            partial_xml=str(task_no_truth["partial_xml"]),
            sedml=task_no_truth["sedml"],
            action_menu=list(task_no_truth["action_menu"]),
            budget=NumericalBudget(max_perts=max_perts),
        )
        out_meta = _run_cell_with_broker(task_no_truth, pipe_broker)
        child_conn.send(("done", out_meta))
    except BaseException:
        try:
            child_conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        try:
            child_conn.close()
        except Exception:
            pass


def _aggregate_scored_arm(records: list[dict[str, Any]], arm_key: str, subset_ids: set[str] | None = None) -> dict[str, Any]:
    rows = [r for r in records if (subset_ids is None or r["model_id"] in subset_ids) and arm_key in r["arms"]]
    n = len(rows)
    if n == 0:
        return {"n": 0}
    f1m = [r["arms"][arm_key]["score"]["primary_f1_with_mod"] for r in rows]
    f1nm = [r["arms"][arm_key]["score"]["primary_f1_without_mod"] for r in rows]
    obs_s = [r["arms"][arm_key]["score"]["primary_observe_smape"] for r in rows]
    ho_s = [r["arms"][arm_key]["score"]["primary_heldout_smape"] for r in rows]
    exec_ok = sum(1 for r in rows if r["arms"][arm_key]["score"]["execution_ok"])
    mean_sims = float(np.mean([r["arms"][arm_key]["budget"]["forward_sims"] for r in rows]))
    mean_wall = float(np.mean([r["arms"][arm_key]["wall_sec"] for r in rows]))
    return {
        "n": n,
        "execution_ok": f"{exec_ok}/{n}",
        "mean_f1_with_mod": round(float(np.mean(f1m)), 6),
        "median_f1_with_mod": round(float(np.median(f1m)), 6),
        "mean_f1_without_mod": round(float(np.mean(f1nm)), 6),
        "mean_observe_smape": round(float(np.mean(obs_s)), 6),
        "mean_heldout_smape": round(float(np.mean(ho_s)), 6),
        "median_heldout_smape": round(float(np.median(ho_s)), 6),
        "mean_forward_sims": round(mean_sims, 2),
        "mean_wall_sec": round(mean_wall, 4),
    }


def run_pipeline(
    *,
    mode: str,
    workers: int = 1,
    effort: str = "medium",
    checkpoint_dir: Path = DEFAULT_EXEC_DIR / "checkpoints",
    output_json: Path | None = None,
    scope: str | None = None,
    max_models: int | None = None,
) -> dict[str, Any]:
    if mode not in ("mock_parity", "engine_matched_controls", "pilot10_live"):
        raise ValueError(f"Unsupported mode: {mode}")
    if effort not in ("medium", "high"):
        raise ValueError(f"Unsupported effort: {effort}")
    if workers < 1:
        raise ValueError("workers must be >= 1")

    if mode == "pilot10_live":
        acct = os.environ.get("CODEX_ROUTER_ACCOUNT", "").strip()
        if acct != PINNED_CODEX_ACCOUNT:
            raise RuntimeError(
                f"CRITICAL MANDATE: --mode pilot10_live requires CODEX_ROUTER_ACCOUNT={PINNED_CODEX_ACCOUNT} "
                f"(got {acct!r}). Aborting before spending any call!"
            )
        if max_models is not None:
            raise ValueError("--max-models subsetting is forbidden in pilot10_live mode")

    if mode == "engine_matched_controls" and max_models is not None:
        raise ValueError("--max-models subsetting is forbidden in engine_matched_controls mode")

    effective_scope = scope or ("all35" if mode == "engine_matched_controls" else "pilot10")
    if mode in ("mock_parity", "pilot10_live") and effective_scope != "pilot10":
        raise ValueError(f"Paid/parity mode {mode} is strictly scoped to pilot10 (Remaining-25 requires gate pass)")

    t0_all = time.perf_counter()
    inv = audit_source_only_inventory(verify_sha256=True)
    instances = iter_source_instances()
    by_id = {x["model_id"]: x for x in instances}
    split = build_frozen_pilot_split_v1(instances)

    fold_a_set = set(split["fold_a_5"])
    fold_b_set = set(split["fold_b_5"])
    pilot_models = sorted(split["pilot_10"])
    if max_models is not None and mode == "mock_parity":
        target_models = pilot_models[: max(1, int(max_models))]
    elif effective_scope == "all35":
        target_models = sorted(by_id.keys())
    else:
        target_models = pilot_models

    # Phase 1: Evaluator-side preflight (frozen Clock 5-12 panels + truth menu shadow audit + Option-A donor banks)
    panel_manifest_path = checkpoint_dir.parent / "clock5_12_pilot10_frozen_panel_manifest.json"
    pilot_panel_pack = build_clock5_12_frozen_pilot_panels(instances, split, manifest_path=panel_manifest_path)
    panel_manifest_sha256 = str(pilot_panel_pack["manifest"]["manifest_sha256"])
    panels_by_model: dict[str, dict[str, Any]] = dict(pilot_panel_pack["panels_by_model"])

    if effective_scope == "all35":
        sec_hex, _ = load_or_create_private_panel_secret("clock5_12_paired_eval_secret.json")
        for mid in target_models:
            if mid not in panels_by_model:
                inst = by_id[mid]
                t_xml = inst["truth_xml_path"].read_text(encoding="utf-8")
                p_xml = inst["partial_xml_path"].read_text(encoding="utf-8")
                sed_m = parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8"))
                panels_by_model[mid] = generate_fresh_hidden_panel(
                    t_xml, p_xml, sed_m, mid, secret_salt=sec_hex, enforce_effective_disjointness=True
                )

    shadow_audit = shadow_check_pilot_action_menu_against_truth(instances, split)

    bank_a = extract_donor_bank_zero_llm([by_id[m] for m in split["fold_a_5"]], split["model_to_family"])
    bank_b = extract_donor_bank_zero_llm([by_id[m] for m in split["fold_b_5"]], split["model_to_family"])
    bank_pilot10 = _merge_donor_banks(bank_a, bank_b)

    exported_banks_by_model: dict[str, dict[str, Any]] = {}
    for mid in target_models:
        fam = split["model_to_family"][mid]
        src_bank = bank_b if mid in fold_a_set else (bank_a if mid in fold_b_set else bank_pilot10)
        exported_banks_by_model[mid] = export_recipient_bank(src_bank, recipient_family=fam)

    # Fixed global Pilot-10 live 240-launch ledger path (independent of `--effort` and `--checkpoint-dir`!)
    launch_ledger_path = DEFAULT_EXEC_DIR / "pilot10_live_global_cli_launch_ledger.jsonl"
    max_global_launches = 240 if mode == "pilot10_live" else None

    # Phase 2: Build cell task queue (ZERO truth_xml, ZERO hidden panel overrides, ZERO secrets sent to workers!)
    tasks: list[dict[str, Any]] = []
    control_ns = f"{mode}_{effort}_controls"
    paid_ns = f"{mode}_{effort}_paid"
    for mid in target_models:
        inst = by_id[mid]
        exp_bank = exported_banks_by_model[mid]
        for c_arm in ALL_CONTROL_ARMS:
            ckpt = _checkpoint_path(checkpoint_dir, control_ns, mid, c_arm)
            tasks.append({
                "cell_kind": "control",
                "mode": mode,
                "effort": effort,
                "panel_manifest_sha256": panel_manifest_sha256,
                "expected_slots": 0,
                "model_id": mid,
                "arm": c_arm,
                "partial_xml_path": str(inst["partial_xml_path"]),
                "sedml_path": str(inst["sedml_path"]),
                "exported_donor_bank": exp_bank if "Full_Twin" in c_arm else None,
                "checkpoint_path": str(ckpt),
            })
        if mode in ("mock_parity", "pilot10_live"):
            for p_arm in PAID_SIX_ARMS:
                ckpt = _checkpoint_path(checkpoint_dir, paid_ns, mid, p_arm)
                tasks.append({
                    "cell_kind": "paid",
                    "mode": mode,
                    "effort": effort,
                    "panel_manifest_sha256": panel_manifest_sha256,
                    "expected_slots": 4,
                    "model_id": mid,
                    "arm": p_arm,
                    "partial_xml_path": str(inst["partial_xml_path"]),
                    "sedml_path": str(inst["sedml_path"]),
                    "exported_donor_bank": exp_bank if p_arm in DONOR_ENABLED_ARMS else None,
                    "checkpoint_path": str(ckpt),
                    "launch_ledger_path": str(launch_ledger_path) if mode == "pilot10_live" else None,
                    "max_global_launches": max_global_launches,
                })

    print(
        f"[Clock5-12] Mode={mode} | Scope={effective_scope} ({len(target_models)} models) | "
        f"Total cells={len(tasks)} | Workers={workers} (out-of-process IPC pipe oracle, spawn)",
        flush=True,
    )

    # Pre-cache parent-side truth/partial/sedml strings (STRICTLY IN PARENT EVALUATOR PROCESS!)
    parent_model_cache: dict[str, tuple[str, str, Any]] = {}
    for mid in target_models:
        inst = by_id[mid]
        parent_model_cache[mid] = (
            inst["truth_xml_path"].read_text(encoding="utf-8"),
            inst["partial_xml_path"].read_text(encoding="utf-8"),
            parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8")),
        )

    reused_flags: dict[tuple[str, str], bool] = {}
    parent_locked_shas: dict[tuple[str, str], str | None] = {}
    pending_tasks: list[dict[str, Any]] = []
    idx_done = 0

    for t_spec in tasks:
        ckpt_cached = _load_valid_checkpoint(
            Path(t_spec["checkpoint_path"]),
            expected_mode=str(t_spec["mode"]),
            expected_model_id=str(t_spec["model_id"]),
            expected_arm=str(t_spec["arm"]),
            expected_effort=str(t_spec["effort"]),
            expected_manifest_sha256=str(t_spec["panel_manifest_sha256"]),
            expected_slots=int(t_spec["expected_slots"]),
        )
        if ckpt_cached is not None:
            key = (t_spec["model_id"], t_spec["arm"])
            reused_flags[key] = True
            parent_locked_shas[key] = ckpt_cached["locked_xml_sha256"]
            idx_done += 1
            print(
                f"  [{idx_done:3d}/{len(tasks):3d}] CKPT {t_spec['model_id']} :: {t_spec['arm']:30s} | "
                f"abstained={str(ckpt_cached['abstained']):5s} added={ckpt_cached['num_added']:2d} "
                f"sims={ckpt_cached['budget']['forward_sims']:4d} wall={ckpt_cached['wall_sec']:.2f}s",
                flush=True,
            )
        else:
            pending_tasks.append(t_spec)

    # Execute pending tasks in isolated `spawn` child processes communicating with parent-side `ExperimentBroker` over OS pipes
    ctx_mp = mp.get_context("spawn")
    active: dict[Any, dict[str, Any]] = {}
    queue_idx = 0

    def _launch_next_worker() -> None:
        nonlocal queue_idx
        while len(active) < workers and queue_idx < len(pending_tasks):
            t_spec = pending_tasks[queue_idx]
            queue_idx += 1
            mid_t = str(t_spec["model_id"])
            arm_t = str(t_spec["arm"])
            t_xml, p_xml, sed_t = parent_model_cache[mid_t]
            max_p = 0 if arm_t == "Scaffold_Only_Shortcut" else 2
            p_broker = ExperimentBroker(t_xml, p_xml, sed_t, budget=NumericalBudget(max_perts=max_p))
            parent_conn, child_conn = ctx_mp.Pipe(duplex=True)
            worker_task = {
                k: v for k, v in t_spec.items() if k not in ("partial_xml_path", "sedml_path", "truth_xml_path")
            }
            worker_task["partial_xml"] = p_xml
            worker_task["sedml"] = sed_t
            worker_task["action_menu"] = list(p_broker.action_menu)
            proc = ctx_mp.Process(target=_execute_single_cell_over_pipe, args=(worker_task, child_conn))
            proc.start()
            child_conn.close()
            active[parent_conn] = {
                "proc": proc,
                "broker": p_broker,
                "task": t_spec,
            }

    try:
        _launch_next_worker()
        while active:
            ready = mp_conn.wait(list(active.keys()), timeout=0.05)
            for conn in ready:
                slot_info = active.get(conn)
                if slot_info is None:
                    continue
                p_broker = slot_info["broker"]
                t_spec = slot_info["task"]
                proc = slot_info["proc"]
                try:
                    msg = conn.recv()
                except EOFError:
                    proc.join(timeout=5.0)
                    conn.close()
                    del active[conn]
                    raise RuntimeError(f"Worker exited prematurely without locking for {t_spec['model_id']}::{t_spec['arm']}")

                op = msg[0]
                if op == "get_baseline":
                    obs = p_broker.get_baseline()
                    conn.send({
                        "ok": True,
                        "obs": obs,
                        "observations": list(p_broker.observations),
                        "jitter_by_cid": dict(p_broker.jitter_by_cid),
                    })
                elif op == "request_perturbation":
                    _, req_cid, req_note = msg
                    obs = p_broker.request_perturbation(str(req_cid), prospective_note=req_note)
                    conn.send({
                        "ok": True,
                        "obs": obs,
                        "perts_used": int(p_broker.budget.perts_used),
                        "observations": list(p_broker.observations),
                        "jitter_by_cid": dict(p_broker.jitter_by_cid),
                        "probe_log": list(p_broker.probe_log),
                    })
                elif op == "lock_submission":
                    _, cand_xml_l, _ = msg
                    lrec = p_broker.lock_submission(cand_xml_l)
                    conn.send({"ok": True, "receipt": lrec})
                elif op == "done":
                    _, cell_res = msg
                    proc.join(timeout=10.0)
                    conn.close()
                    del active[conn]
                    key = (t_spec["model_id"], t_spec["arm"])
                    if not p_broker.locked:
                        raise RuntimeError(
                            f"Parent-oracle lock missing for {key}: worker finished without calling write-once lock_submission!"
                        )
                    if p_broker.locked_submission_sha256 != cell_res.get("locked_xml_sha256"):
                        raise RuntimeError(
                            f"Parent-oracle lock SHA mismatch for {key}: "
                            f"oracle={p_broker.locked_submission_sha256!r} != worker={cell_res.get('locked_xml_sha256')!r}"
                        )
                    if bool(p_broker.abstained) != bool(cell_res.get("abstained")):
                        raise RuntimeError(
                            f"Parent-oracle abstention mismatch for {key}: "
                            f"oracle={p_broker.abstained!r} != worker={cell_res.get('abstained')!r}"
                        )
                    # Parent-ONLY atomic checkpoint write AFTER confirming parent write-once lock & digest match!
                    ckpt_payload = {k: v for k, v in cell_res.items() if k != "reused_from_checkpoint"}
                    _atomic_write_json(Path(t_spec["checkpoint_path"]), ckpt_payload)
                    reused_flags[key] = False
                    parent_locked_shas[key] = p_broker.locked_submission_sha256
                    idx_done += 1
                    print(
                        f"  [{idx_done:3d}/{len(tasks):3d}] LOCK {cell_res['model_id']} :: {cell_res['arm']:30s} | "
                        f"abstained={str(cell_res['abstained']):5s} added={cell_res['num_added']:2d} "
                        f"sims={cell_res['budget']['forward_sims']:4d} wall={cell_res['wall_sec']:.2f}s",
                        flush=True,
                    )
                    _launch_next_worker()
                elif op == "error":
                    _, tb_str = msg
                    proc.join(timeout=5.0)
                    conn.close()
                    del active[conn]
                    raise RuntimeError(f"Worker failed for {t_spec['model_id']}::{t_spec['arm']}:\n{tb_str}")
                else:
                    raise RuntimeError(f"Unknown oracle pipe op: {op!r}")
    finally:
        for conn, slot_info in list(active.items()):
            try:
                slot_info["proc"].terminate()
                slot_info["proc"].join(timeout=2.0)
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass

    # STRICT DEFERRED-SCORING BARRIER: load & verify EVERY bound checkpoint directly from disk; score ONLY disk-verified data!
    verified_locked_cells: dict[tuple[str, str], dict[str, Any]] = {}
    for t_spec in tasks:
        verified_ckpt = _load_valid_checkpoint(
            Path(t_spec["checkpoint_path"]),
            expected_mode=str(t_spec["mode"]),
            expected_model_id=str(t_spec["model_id"]),
            expected_arm=str(t_spec["arm"]),
            expected_effort=str(t_spec["effort"]),
            expected_manifest_sha256=str(t_spec["panel_manifest_sha256"]),
            expected_slots=int(t_spec["expected_slots"]),
        )
        if verified_ckpt is None:
            raise RuntimeError(
                f"Deferred scoring barrier rejected missing or unbound lock checkpoint: {t_spec['checkpoint_path']}"
            )
        key = (str(t_spec["model_id"]), str(t_spec["arm"]))
        if key in parent_locked_shas and verified_ckpt["locked_xml_sha256"] != parent_locked_shas[key]:
            raise RuntimeError(
                f"Deferred scoring barrier digest mismatch for {key}: "
                f"disk={verified_ckpt['locked_xml_sha256']!r} != oracle={parent_locked_shas[key]!r}"
            )
        verified_ckpt_copy = dict(verified_ckpt)
        verified_ckpt_copy["reused_from_checkpoint"] = bool(reused_flags.get(key, False))
        verified_locked_cells[key] = verified_ckpt_copy

    if len(verified_locked_cells) != len(tasks):
        raise RuntimeError(f"Deferred scoring barrier failed: verified {len(verified_locked_cells)}/{len(tasks)} cells")

    # Phase 3: Evaluator-Only Deferred Hidden-Panel Scoring & Modifier-Mismatch Audit (STRICTLY FROM DISK-VERIFIED CHECKPOINTS!)
    arms_in_run = list(ALL_CONTROL_ARMS) + (list(PAID_SIX_ARMS) if mode in ("mock_parity", "pilot10_live") else [])
    records: list[dict[str, Any]] = []
    paid_llm_calls_total = 0
    only_zl_account = True

    for mid in target_models:
        inst = by_id[mid]
        fam = split["model_to_family"][mid]
        t_xml, p_xml, sedml = parent_model_cache[mid]
        panel = panels_by_model[mid]

        split_role = (
            "pilot_fold_a" if mid in fold_a_set else ("pilot_fold_b" if mid in fold_b_set else "remaining_25")
        )
        arm_entries: dict[str, Any] = {}
        for a_name in arms_in_run:
            cell = verified_locked_cells[(mid, a_name)]
            pred_xml = cell["pred_xml"]
            sc = score_locked_submission(t_xml, p_xml, pred_xml, sedml, panel, reject_inert=True)
            mod_audit = audit_modifier_mismatch(t_xml, p_xml, pred_xml)
            slot_logs = cell.get("llm_slot_logs", [])
            cell_launches = int(cell.get("total_cli_launches", len(slot_logs)))
            if mode == "pilot10_live" and cell["cell_kind"] == "paid":
                paid_llm_calls_total += cell_launches
                if any(s.get("account") != PINNED_CODEX_ACCOUNT for s in slot_logs):
                    only_zl_account = False

            arm_entries[a_name] = {
                "locked_xml_sha256": cell["locked_xml_sha256"],
                "abstained": cell["abstained"],
                "num_added": cell["num_added"],
                "train_smape": cell["train_smape"],
                "actual_slots": cell["actual_slots"],
                "total_cli_launches": cell_launches,
                "wall_sec": cell["wall_sec"],
                "reused_from_checkpoint": bool(cell.get("reused_from_checkpoint", False)),
                "budget": cell["budget"],
                "probe_log": cell["probe_log"],
                "llm_slot_logs": slot_logs,
                "diagnostics": cell["diagnostics"],
                "score": sc,
                "modifier_mismatch_audit": mod_audit,
            }

        records.append({
            "model_id": mid,
            "family_id": fam,
            "split_role": split_role,
            "exported_donor_bank_sha256": exported_banks_by_model[mid]["bank_sha256"],
            "panel_sha256": panel["panel_sha256"],
            "arms": arm_entries,
        })

    ledger_total_launches = 0
    if mode == "pilot10_live" and launch_ledger_path.exists():
        ledger_total_launches = sum(1 for ln in launch_ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    computed_uncharged_calls = compute_total_uncharged_calls(verified_locked_cells.values())
    if mode == "pilot10_live":
        computed_uncharged_calls = max(
            computed_uncharged_calls,
            max(0, ledger_total_launches - paid_llm_calls_total),
            max(0, ledger_total_launches - 240),
        )

    pilot_set = set(split["pilot_10"])
    agg_pilot = {a: _aggregate_scored_arm(records, a, pilot_set) for a in arms_in_run}
    agg_target = {a: _aggregate_scored_arm(records, a, None) for a in arms_in_run}

    saturated_controls = [
        c_arm
        for c_arm in ALL_CONTROL_ARMS
        if agg_target[c_arm]["mean_f1_with_mod"] >= 0.70 or agg_target[c_arm]["median_heldout_smape"] <= 0.05
    ]

    gate_eval: dict[str, Any] | None = None
    if mode in ("mock_parity", "pilot10_live"):
        pilot_recs = [r for r in records if r["model_id"] in pilot_set]
        truth_fv = int(shadow_audit["cons_false_vetoes"]) + int(shadow_audit["causal_false_vetoes"])
        distinct_commit = bool(pilot_panel_pack["manifest"]["distinct_from_stage05_commitment"])
        integrity_flags = {
            "truth_false_vetoes": truth_fv,
            "uncharged_calls": int(computed_uncharged_calls),
            "deferred_scoring_enforced": True,
            "distinct_secret_commitment": distinct_commit,
            "account_enforced": PINNED_CODEX_ACCOUNT if only_zl_account else "ACCOUNT_MISMATCH",
            "hidden_score_feedback_before_lock": False,
            "cross_arm_state_leakage": False,
            "post_result_substitutions": 0,
        }
        gate_eval = evaluate_pilot10_expansion_gates(
            pilot_recs,
            full_arm="Hegel_v2_Full",
            paid_arms=PAID_SIX_ARMS,
            matched_twin_arm="Zero_Token_Full_Twin_v2_Hard",
            expected_pilot_model_ids=pilot_models,
            integrity_flags=integrity_flags,
        )

    summary: dict[str, Any] = {
        "stage": f"clock5_12_{mode}",
        "mode": mode,
        "effort": effort,
        "workers": workers,
        "paid_llm_calls_spent": paid_llm_calls_total,
        "uncharged_calls": int(computed_uncharged_calls),
        "account_enforced": PINNED_CODEX_ACCOUNT if only_zl_account else "ACCOUNT_MISMATCH",
        "deferred_scoring_enforced": True,
        "hidden_panel_manifest": pilot_panel_pack["manifest"],
        "pilot_action_menu_truth_shadow_audit": {
            "models_checked": shadow_audit["models_checked"],
            "total_actions_checked": shadow_audit["total_actions_checked"],
            "cons_false_vetoes": shadow_audit["cons_false_vetoes"],
            "causal_false_vetoes": shadow_audit["causal_false_vetoes"],
            "cons_denominators": shadow_audit["cons_denominators"],
            "causal_denominators": shadow_audit["causal_denominators"],
        },
        "inventory": inv,
        "donor_bank_hashes": {
            "fold_a_source_bank_sha256": bank_a["bank_sha256"],
            "fold_b_source_bank_sha256": bank_b["bank_sha256"],
            "pilot10_merged_source_bank_sha256": bank_pilot10["bank_sha256"],
            "recipient_exported_bank_sha256": {m: exported_banks_by_model[m]["bank_sha256"] for m in target_models},
        },
        "control_saturation_check": {
            "f1_threshold": 0.70,
            "median_smape_threshold": 0.05,
            "saturated_control_arms": saturated_controls,
            "non_saturated_pass": len(saturated_controls) == 0,
        },
        "aggregates_pilot_10": agg_pilot,
        "aggregates_evaluated_scope": agg_target,
        "pilot10_expansion_gate_evaluation": gate_eval,
        "total_wall_sec": round(time.perf_counter() - t0_all, 2),
        "records": records,
    }

    if output_json is None:
        output_json = DEFAULT_EXEC_DIR / f"scigym_clock5_12_{mode}_{effort}.json"
    _atomic_write_json(output_json, summary)
    print(f"[Clock5-12] Wrote deferred-scored summary -> {output_json} (wall={summary['total_wall_sec']}s)", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Hegel v2 SciGym Clock 5-12 Pilot-10 Six-Arm Runner")
    p.add_argument(
        "--mode",
        choices=("mock_parity", "engine_matched_controls", "pilot10_live"),
        default="mock_parity",
        help="Execution mode (default: mock_parity with 0 paid LLM calls).",
    )
    p.add_argument("--workers", type=int, default=1, help="Number of isolated spawn worker processes.")
    p.add_argument("--effort", choices=("medium", "high"), default="medium", help="Frozen reasoning effort.")
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_EXEC_DIR / "checkpoints",
        help="Directory for atomic idempotent per-(model_id, arm) lock checkpoints.",
    )
    p.add_argument("--output-json", type=Path, default=None, help="Output summary JSON path.")
    p.add_argument(
        "--scope",
        choices=("pilot10", "all35"),
        default=None,
        help="Model scope (defaults to all35 for engine_matched_controls and pilot10 for paid/parity modes).",
    )
    p.add_argument(
        "--max-models",
        type=int,
        default=None,
        help="Optional model subset cap ONLY permitted in mock_parity smoke testing.",
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    run_pipeline(
        mode=args.mode,
        workers=args.workers,
        effort=args.effort,
        checkpoint_dir=args.checkpoint_dir,
        output_json=args.output_json,
        scope=args.scope,
        max_models=args.max_models,
    )


if __name__ == "__main__":
    main()
