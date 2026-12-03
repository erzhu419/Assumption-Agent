#!/usr/bin/env python3
"""Run Stage U4 Stage 2 ablations paired with an immutable, contract-clean sealed Stage 1 directory.

Preserves bit-for-bit source_code_digest parity with run_u4_empowered_dialectical_benchmark.py
without modifying core benchmark or gate code. Requires cryptographic SHA256SUMS verification,
strict contract_integrity_gate=True, and exact 10-field protocol parity with Stage 1. When
Stage 1's investment screening gate is False (e.g. a single-world drop marginally above 0.05
despite a statistically significant quality+cost lead), an explicit non-empty
--allow-screening-override-reason is required and recorded verbatim in protocol & summary.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
_SRC_DIR = _SCRIPTS_DIR.parent / "src"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_u4_empowered_dialectical_benchmark as u4  # noqa: E402
import u4_transport  # noqa: E402
from hegel_machine.cognition.checkpoint_storage import read_json_checkpoint, write_json_checkpoint  # noqa: E402


def _stage1_source_code_digest() -> str:
    runner = Path(u4.__file__).resolve()
    return u4._json_sha256([
        u4.source_code_digest(),
        *(
            u4.sha256_bytes(runner.with_name(name))
            for name in (
                runner.name,
                "u4_benchmark_worlds.py",
                "u4_external_baselines.py",
                "u4_transport.py",
                "run_u3_bare_gpt_baseline.py",
            )
        ),
    ])


def _render_stage2_markdown(summary: dict[str, Any]) -> str:
    base = u4._render_u4_markdown(summary)
    lines = [base.rstrip(), "", "## Stage 2 Secondary Contrasts (Paired With Sealed Stage 1 `11_U4_FullHegel`)", ""]
    proto = summary["protocol"]
    lines.append(f"- **Stage 1 Directory**: `{proto.get('stage1_dir_name')}` (`stage1_seal={proto.get('stage1_seal')}`)")
    lines.append(f"- **Stage 1 Screening Gate Passed**: `{proto.get('stage1_screening_gate_passed')}`")
    if proto.get("stage1_screening_override_reason"):
        lines.append(f"- **Stage 1 Screening Override Audit Note**: {proto['stage1_screening_override_reason']}")
    sec = summary.get("secondary_contrasts") or {}
    if "11_U4_FullHegel_minus_Online_SelfRefine" in sec:
        sr = sec["11_U4_FullHegel_minus_Online_SelfRefine"]
        bs = sr.get("bootstrap") or {}
        lines.append(
            f"- **`11_U4_FullHegel - Online_SelfRefine`**: mean `{sr.get('mean')}` "
            f"(95% CI `[{bs.get('ci95_low')}, {bs.get('ci95_high')}]`, "
            f"Wilcoxon p=`{(sr.get('wilcoxon') or {}).get('p_value')}`)"
        )
    if "hegel_2x2_factorial" in sec:
        fac = sec["hegel_2x2_factorial"]
        lines.append("")
        lines.append("### 2x2 Factorial Mechanism Decomposition (`00 / 10 / 01 / 11`)")
        lines.append("")
        if fac.get("arm_means"):
            lines.append(f"- **Arm means**: `{fac['arm_means']}`")
        inter = fac.get("interaction")
        if isinstance(inter, dict):
            bs = inter.get("bootstrap") or {}
            lines.append(
                f"- **Interaction (`I_U = U_11 - U_10 - U_01 + U_00`)**: mean `{inter.get('mean')}` "
                f"(95% CI `[{bs.get('ci95_low')}, {bs.get('ci95_high')}]`, "
                f"Wilcoxon p=`{(inter.get('wilcoxon') or {}).get('p_value')}`, outcome=`{inter.get('decision_outcome')}`)"
            )
        for k, v in (fac.get("secondary") or {}).items():
            if isinstance(v, dict) and "mean" in v:
                bs = v.get("bootstrap") or {}
                lines.append(
                    f"- **`{k}`**: mean `{v.get('mean')}` "
                    f"(95% CI `[{bs.get('ci95_low')}, {bs.get('ci95_high')}]`, "
                    f"Wilcoxon p=`{(v.get('wilcoxon') or {}).get('p_value')}`)"
                )
    return "\n".join(lines) + "\n"


def run_stage2_paired(
    *,
    out_dir: Path,
    stage1_dir: Path,
    suite: str = "confirmation",
    mode: str = "live",
    lineage_indices: str | Sequence[int] | None = None,
    scale: str = "medium",
    model: str = "gpt-6.2-sol",
    reasoning_effort: str = "high",
    codex_accounts: str | Sequence[str] | None = None,
    allow_retired_accounts: bool = False,
    max_workers_per_account: int = 8,
    workers: int = 24,
    timeout_seconds: float = u4.DEFAULT_TIMEOUT_SECONDS,
    worker_stagger_sec: float | None = None,
    max_calls_per_lineage: int = u4.DEFAULT_MAX_CALLS_PER_LINEAGE,
    max_retries: int = 1,
    use_bwrap_isolation: bool = True,
    allow_screening_override_reason: str | None = None,
    resume: bool = False,
    seal: bool = False,
) -> dict[str, Any]:
    out_dir = Path(out_dir).resolve()
    stage1_dir = Path(stage1_dir).resolve()
    if out_dir.is_relative_to(stage1_dir):
        raise u4.U4ProtocolError("Output must be outside sealed Stage 1")
    if os.path.lexists(out_dir / "SHA256SUMS.txt") and not (out_dir / ".u4_benchmark.lock").exists():
        raise u4.U4ProtocolError("Output directory is already sealed")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / ".u4_benchmark.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise u4.U4ProtocolError("Concurrent benchmark run holds lock on output_dir") from exc

        timeout_seconds = u4._validate_timeout(timeout_seconds)
        if worker_stagger_sec is not None:
            worker_stagger_sec = u4_transport.resolve_u4_worker_stagger_seconds(mode, 0, worker_stagger_sec)
        if mode not in {"zero_token", "mock", "live"}:
            raise ValueError(f"Invalid mode={mode!r}")
        accounts = u4.parse_u4_codex_accounts(codex_accounts, allow_retired=allow_retired_accounts)
        per_acc_cap = u4.resolve_u4_max_workers_per_account(max_workers_per_account)
        if os.path.lexists(out_dir / "SHA256SUMS.txt"):
            raise u4.U4ProtocolError(f"{out_dir} is already sealed with SHA256SUMS.txt")
        u4._stream_account(accounts[0], mode, use_bwrap_isolation, {"allow_retired_accounts": allow_retired_accounts})

        stage = "stage2_ablations"
        specs = u4.build_u4_suite_specs(suite, lineage_indices=lineage_indices, scale=scale)
        arms = u4.U4_STAGE_ARMS[stage]
        if min(max_calls_per_lineage, max_retries) < 0:
            raise u4.U4ProtocolError("Negative call or retry budget")
        budget = {
            **u4.U4_BUDGET_DEFAULTS,
            "max_calls_per_lineage": int(max_calls_per_lineage),
            "max_retries": int(max_retries),
            "max_attempts_per_lineage": int(max_calls_per_lineage) * (1 + int(max_retries)),
        }
        manifest: dict[str, Any] = {
            "schema_version": "u4_benchmark_protocol_v1",
            "suite": suite,
            "scale": scale,
            "stage": stage,
            "arms": list(arms),
            "lineage_ids": [s.lineage_id for s in specs],
            "transport": mode,
            "transport_mode": mode,
            "model": model,
            "reasoning_effort": reasoning_effort,
            "codex_accounts": list(accounts),
            "max_workers_per_account": per_acc_cap,
            "timeout_seconds": float(timeout_seconds),
            "max_calls_per_lineage": int(max_calls_per_lineage),
            "max_retries": int(max_retries),
            "use_bwrap_isolation": bool(use_bwrap_isolation),
            "budget": budget,
            "max_attempts_per_lineage": budget["max_attempts_per_lineage"],
            "allow_retired_accounts": allow_retired_accounts,
            "source_code_digest": _stage1_source_code_digest(),
            "world_prefix_digest": u4._json_sha256([s.public_prefix_digest() for s in specs]),
            "scoring_truth_digest": u4._json_sha256([s.scoring_truth_digest() for s in specs]),
        }

        u4.verify_u4_sha256sums(stage1_dir)
        prior = read_json_checkpoint(stage1_dir / "u4_summary.json")
        match_keys = (
            "transport",
            "timeout_seconds",
            "model",
            "reasoning_effort",
            "lineage_ids",
            "source_code_digest",
            "world_prefix_digest",
            "scoring_truth_digest",
            "budget",
            "use_bwrap_isolation",
        )
        if mode == "live" and (
            prior["protocol"].get("suite") not in {"pilot", "confirmation"}
            or prior.get("n_lineages", 0) < 4
            or len(set(prior["protocol"]["lineage_ids"])) < 4
        ):
            raise u4.U4ProtocolError("Live Stage 2 requires at least four screened Stage 1 pilot or confirmation lineages")
        if (
            prior.get("status") != "completed"
            or prior["gates"]["contract_integrity_gate"]["passed"] is not True
            or prior["protocol"]["stage"] != "stage1_external"
        ):
            raise u4.U4ProtocolError("Stage 1 did not complete with contract_integrity_gate=True")
        mismatched = [k for k in match_keys if prior["protocol"].get(k) != manifest[k]]
        if mismatched:
            raise u4.U4ProtocolError(f"Stage 1 protocol mismatch on keys: {mismatched}")

        screening_gate = prior["gates"]["stage1_investment_screening_gate"]
        screening_passed = bool(screening_gate.get("passed") is True)
        if not screening_passed and not (allow_screening_override_reason and allow_screening_override_reason.strip()):
            raise u4.U4ProtocolError(
                "Stage 1 investment_screening_gate is False; pass explicit --allow-screening-override-reason to audit-authorize Stage 2."
            )

        inherited = {
            r["lineage_id"]: r["online_utility_mean_exact"]
            for r in prior["streams"]
            if r["arm"] == "11_U4_FullHegel" and r["status"] == "completed"
        }
        if set(inherited) != set(manifest["lineage_ids"]):
            raise u4.U4ProtocolError("Incomplete Stage 1 FullHegel coverage")

        manifest["stage1_seal"] = u4.sha256_bytes(stage1_dir / "SHA256SUMS.txt")
        manifest["stage1_dir_name"] = stage1_dir.name
        manifest["stage1_screening_gate_passed"] = screening_passed
        manifest["stage1_screening_override_reason"] = (
            allow_screening_override_reason.strip() if allow_screening_override_reason else None
        )

        proto_path = out_dir / "checkpoints" / "u4_protocol.json"
        if proto_path.exists():
            if not resume:
                raise u4.U4ProtocolError(f"{out_dir} already holds checkpoints; pass --resume")
            protocol = read_json_checkpoint(proto_path)
            for k in manifest.keys():
                if protocol.get(k) != manifest.get(k):
                    raise u4.U4ProtocolError(f"--resume protocol mismatch on {k!r}")
        else:
            protocol = {**manifest, "run_nonce": uuid4().hex}
            write_json_checkpoint(proto_path, protocol, base=proto_path, allow_nan=False)

        jobs = [(s, a, protocol, str(out_dir)) for s in specs for a in arms]
        paused = [
            r
            for s, a, _, _ in jobs
            if (r := u4._disk_pause(out_dir, s, a, None, mode, max_calls_per_lineage, budget["max_retries"]))
        ]
        if paused:
            held = {(r["lineage_id"], r["arm"]) for r in paused}
            paused.extend(
                r
                for s, a, _, _ in jobs
                if (s.lineage_id, a) not in held
                and (r := u4._disk_pause(out_dir, s, a, None, mode, max_calls_per_lineage, budget["max_retries"], hold=True))
            )
        if paused:
            rows, peak_per_account = paused, dict.fromkeys(accounts, 0)
            dispatch_runtime = dict(
                requested_workers=workers,
                effective_cap=0,
                live_smt_enabled=False,
                worker_stagger_sec=u4_transport.resolve_u4_worker_stagger_seconds(mode, 0, worker_stagger_sec),
            )
        else:
            rows, peak_per_account, *metadata = u4._dispatch_u4_jobs_bounded(
                jobs,
                workers=workers,
                accounts=accounts,
                max_workers_per_account=per_acc_cap,
                transport_mode=mode,
                worker_stagger_sec=worker_stagger_sec,
            )
            dispatch_runtime = metadata[0] if metadata else {}

        by_id = {s.lineage_id: s for s in specs}
        for row in rows:
            if row["status"] == "completed" and (
                unsafe := u4._disk_pause(
                    out_dir, by_id[row["lineage_id"]], row["arm"], row.get("assigned_account"), mode, max_calls_per_lineage, budget["max_retries"]
                )
            ):
                row.update({
                    k: unsafe[k]
                    for k in ("status", "unknown_usage_count", "online_utility_mean", "online_utility_mean_exact", "terminal_utility", "raw_call_receipts", "call_ledger")
                })

        all_receipts = [
            {**dict(c), "lineage_id": r["lineage_id"], "arm_label": r["arm"]}
            for r in rows
            for c in (r.get("raw_call_receipts") or ())
        ]
        stream_ledgers = [u4._format_ledger(r.get("raw_call_receipts") or ()) for r in rows]
        total_ledger = u4._format_ledger(all_receipts)
        by_arm_ledger = {a: u4._format_ledger(c for c in all_receipts if c["arm_label"] == a) for a in arms}
        conservation = u4.cost_policy.assert_hierarchical_ledger_conservation(
            reference_arm_ledger=total_ledger,
            named_partition_ledgers={"arms": by_arm_ledger.values(), "streams": stream_ledgers},
            context_label="U4 Stage 2 paired ablation partition",
        )
        disk = [
            dict(item.get("receipt", item), stream_key=p.parent.name)
            for p in (out_dir / "checkpoints/calls").glob("*/c*.json")
            for item in [read_json_checkpoint(p)]
        ]
        if (
            not len({r["call_uuid"] for r in disk}) == len(disk) == len(all_receipts)
            or {(r["stream_key"], u4._usage_vector(r)) for r in disk}
            != {(f"{r['lineage_id']}__{r['arm_label']}", u4._usage_vector(r)) for r in all_receipts}
            or u4._format_ledger(disk) != total_ledger
        ):
            conservation = {**conservation, "conserved": False, "reason": "disk_receipts_mismatch"}
        if sum(int(r.get("unknown_usage_count", 0) or 0) for r in rows) > 0:
            conservation = {**conservation, "conserved": False, "reason": "unknown_usage_detected"}

        arm_summaries, non_llm_by_arm, online_by_arm_lid = {}, {}, {a: {} for a in arms}
        for a in arms:
            sub = [r for r in rows if r["arm"] == a]
            on_vals = [float(r["online_utility_mean"]) for r in sub if r.get("online_utility_mean") is not None]
            tm_vals = [float(r["terminal_utility"]) for r in sub if r.get("terminal_utility") is not None]
            rt_vals = [float(r["historical_retention_mean"]) for r in sub if r.get("historical_retention_mean") is not None]
            fg_vals = [float(r["forgetting_max_drop"]) for r in sub if r.get("forgetting_max_drop") is not None]
            for r in sub:
                if r.get("status") == "completed" and r.get("online_utility_mean") is not None:
                    online_by_arm_lid[a][r["lineage_id"]] = r["online_utility_mean_exact"]
            arm_summaries[a] = {
                "is_online": True,
                "n_streams": len(sub),
                "online_utility_mean": round(float(np.mean(on_vals)), 6) if on_vals else None,
                "terminal_utility_mean": round(float(np.mean(tm_vals)), 6) if tm_vals else None,
                "historical_retention_mean": round(float(np.mean(rt_vals)), 6) if rt_vals else None,
                "max_forgetting_drop": round(max(fg_vals, default=0.0), 6),
            }
            vb = [float(r["non_llm_work"]["v_blanket_over_v_full"]) for r in sub if r["non_llm_work"].get("v_blanket_over_v_full") is not None]
            zc = [float(r.get("successful_zero_call_closure_rate", 0.0)) for r in sub]
            non_llm_by_arm[a] = {
                "fits": int(sum(int(r["non_llm_work"].get("fits", 0)) for r in sub)),
                "verifications": int(sum(int(r["non_llm_work"].get("verifications", 0)) for r in sub)),
                "cpu_ms": round(sum(float(r["non_llm_work"].get("cpu_ms", 0.0)) for r in sub), 3),
                "serialized_prefix_tokens_max": int(max((int(r["non_llm_work"].get("serialized_prefix_tokens", 0)) for r in sub), default=0)),
                "v_blanket_over_v_full_mean": round(float(np.mean(vb)), 6) if vb else None,
                "active_query_attempts": int(sum(int(r["non_llm_work"].get("active_query_attempts", 0)) for r in sub)),
                "active_query_rows_requested": int(sum(int(r["non_llm_work"].get("active_query_rows_requested", 0)) for r in sub)),
                "successful_zero_call_closure_rate_mean": round(float(np.mean(zc)), 6) if zc else 0.0,
            }

        online_by_arm_lid["11_U4_FullHegel"] = inherited
        secondary_contrasts: dict[str, Any] = {}
        if all(a in online_by_arm_lid for a in u4.U4_HEGEL_ARMS):
            secondary_contrasts["hegel_2x2_factorial"] = u4.compute_u4_factorial_contrasts({
                s.lineage_id: {a: online_by_arm_lid[a][s.lineage_id] for a in u4.U4_HEGEL_ARMS if s.lineage_id in online_by_arm_lid[a]}
                for s in specs
            })
        if "Online_SelfRefine" in online_by_arm_lid and (
            c_sr := [s.lineage_id for s in specs if s.lineage_id in inherited and s.lineage_id in online_by_arm_lid["Online_SelfRefine"]]
        ):
            secondary_contrasts["11_U4_FullHegel_minus_Online_SelfRefine"] = u4.compute_u4_paired_contrast(
                [inherited[l] for l in c_sr],
                [online_by_arm_lid["Online_SelfRefine"][l] for l in c_sr],
                estimand="11_U4_FullHegel - Online_SelfRefine",
            )

        gates = u4.evaluate_u4_gates(
            rows,
            conservation,
            {},
            {},
            expected_streams=len(specs) * len(arms),
            expected_episodes={(s.lineage_id, a): len(s.episodes) for s in specs for a in arms},
        )
        overall_status = (
            "paused_isolation_failure"
            if any(r["status"] == "paused_isolation_failure" for r in rows)
            else "paused_unknown_usage"
            if any(str(r.get("status", "")).startswith("paused_unknown_usage") for r in rows)
            else "paused"
            if any(str(r.get("status", "")).startswith("paused") for r in rows)
            else "engine_contract_error"
            if any(r.get("status") != "completed" for r in rows)
            else "completed"
            if conservation["conserved"]
            else "integrity_failure"
        )
        summary: dict[str, Any] = {
            "schema_version": "u4_empowered_dialectical_summary_v1",
            "n_lineages": len(specs),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": overall_status,
            "pilot_descriptive_only": bool(len(specs) < 16),
            "protocol": protocol,
            "stage1_reference": {
                "stage1_dir_name": stage1_dir.name,
                "stage1_seal": manifest["stage1_seal"],
                "stage1_full_hegel_arm_summary": prior["arm_summaries"]["11_U4_FullHegel"],
                "stage1_full_hegel_cost": prior["cost"]["by_arm"]["11_U4_FullHegel"],
                "stage1_screening_gate_verbatim": screening_gate,
            },
            "dispatch_runtime": dispatch_runtime,
            "peak_workers_per_account": peak_per_account,
            "arm_summaries": arm_summaries,
            "offline_terminal_reference": None,
            "primary_contrasts": {},
            "secondary_contrasts": secondary_contrasts,
            "scope1_v2_cost_ratios": {},
            "gates": gates,
            "cost": {"total": total_ledger, "by_arm": by_arm_ledger, "conservation": conservation},
            "non_llm_work_by_arm": non_llm_by_arm,
            "streams": [{k: v for k, v in r.items() if k != "raw_call_receipts"} for r in rows],
        }
        write_json_checkpoint(out_dir / "u4_summary.json", summary, base=out_dir / "u4_summary.json", indent=2, allow_nan=False)
        (out_dir / "u4_report.md").write_text(_render_stage2_markdown(summary), encoding="utf-8")
        (out_dir / "u4_call_receipts.jsonl").write_text(
            "".join(json.dumps(r, sort_keys=True, default=str) + "\n" for r in all_receipts), encoding="utf-8"
        )
        if seal and overall_status == "completed":
            u4._seal_directory_sha256(out_dir)
            u4.verify_u4_sha256sums(out_dir)
        return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Stage U4 Paired Stage 2 Ablation Runner (with transparent Stage 1 audit link)")
    ap.add_argument("--suite", choices=("pilot", "dev", "confirmation"), default="confirmation")
    ap.add_argument("--mode", choices=("zero_token", "mock", "live"), default="mock")
    ap.add_argument("--allow-paid-live", action="store_true")
    ap.add_argument("--model", type=str, default="gpt-6.2-sol")
    ap.add_argument("--reasoning-effort", type=str, default="high")
    ap.add_argument("--codex-accounts", type=str, default="erzhu419-gmail,zl701465")
    ap.add_argument("--max-workers-per-account", type=int, default=8)
    ap.add_argument("--timeout-seconds", type=u4._validate_timeout, default=u4.DEFAULT_TIMEOUT_SECONDS)
    ap.add_argument("--worker-stagger-sec", type=float, default=None)
    ap.add_argument("--stage1-dir", type=Path, required=True)
    ap.add_argument("--allow-retired-accounts", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lineage-indices", type=str, default=None)
    ap.add_argument("--allow-screening-override-reason", type=str, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seal", action="store_true")
    args = ap.parse_args(argv)
    if args.mode == "live" and not args.allow_paid_live:
        raise SystemExit("Refusing live paid execution without --allow-paid-live.")
    s = run_stage2_paired(
        out_dir=args.output_dir,
        stage1_dir=args.stage1_dir,
        suite=args.suite,
        mode=args.mode,
        lineage_indices=args.lineage_indices,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        codex_accounts=args.codex_accounts,
        allow_retired_accounts=args.allow_retired_accounts,
        max_workers_per_account=args.max_workers_per_account,
        workers=args.workers,
        timeout_seconds=args.timeout_seconds,
        worker_stagger_sec=args.worker_stagger_sec,
        allow_screening_override_reason=args.allow_screening_override_reason,
        resume=args.resume,
        seal=args.seal,
    )
    print(
        json.dumps(
            {
                "status": s["status"],
                "n_lineages": s["n_lineages"],
                "pilot_descriptive_only": s["pilot_descriptive_only"],
                "calls": s["cost"]["total"]["call_count"],
                "conserved": s["cost"]["conservation"]["conserved"],
                "integrity_gate": s["gates"]["contract_integrity_gate"]["passed"],
                "factorial_keys": sorted((s.get("secondary_contrasts") or {}).get("hegel_2x2_factorial", {}).keys()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
