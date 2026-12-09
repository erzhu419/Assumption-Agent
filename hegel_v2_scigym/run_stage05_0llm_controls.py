"""
Hegel v2 SciGym — Stage 0.5 Deterministic 0-LLM Closed-Loop Control & Admission Runner (35 Source BioModels).

Executes ZERO paid LLM calls and strictly touches ONLY the 35 verified Source BioModels (0 Dev/Sealed bytes!).
Implements ALL requirements from `6.2 Astra Pro` Max's `03_web_diagnosis.md`:
  1. Verifies Source-only inventory (SHA-256) & freezes family-disjoint `6/2/2` two-fold pilot split.
  2. Builds fresh private 8-intervention hidden admission panels using a 256-bit private CSPRNG secret
     stored outside Git (`workflow/00_private_oracle_secrets/`, excluding training-menu collisions) and
     verifies 35/35 truth self-score (`F1 = 1.0, SMAPE < 1e-6`) + `0/35` strict `require_jitter=True`
     truth false vetoes (with explicit eligible/tested/abstained/vacuous counts).
  3. Builds leak-free 0-LLM out-of-family T+ typed donor banks:
     - `Fold A` bank (5 donors, <= 10 donor probes) -> serves `Fold B` recipients,
     - `Fold B` bank (5 donors, <= 10 donor probes) -> serves `Fold A` recipients,
     - `Pilot-10` bank (union of Fold A + Fold B banks, zero extra probes!) -> serves `Remaining-25` recipients.
  4. Runs ALL 4 registered 0-LLM controls on ALL 35 Source BioModels under identical `B_pert = 2` & frozen
     `NumericalBudget(4096 / 128 / 2048 / 180s)`:
     - `Scaffold_Only_Shortcut` (+ consistent symbol-relabeling invariance verification!)
     - `Native_SINDy_B2` (open-loop anchor)
     - `Classical_SINDy_Tminus` (closed-loop certificate-guided classical solver)
     - `Zero_Token_Full_Twin` (exact executable Full pipeline with deterministic proposer)
  5. Evaluates the frozen saturation rule:
     STOP if ANY registered classical challenger crosses `mean RMS-with-mod F1 >= 0.70` OR `median held-out SMAPE <= 0.05`.
"""

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from hegel_v2_scigym.datasets import audit_source_only_inventory, iter_source_instances
from hegel_v2_scigym.protocol_v2 import (
    ExperimentBroker,
    NumericalBudget,
    build_frozen_pilot_split_v1,
    generate_fresh_hidden_panel,
    load_or_create_private_panel_secret,
    score_locked_submission,
    scrub_and_relabel_sbml,
)
from hegel_v2_scigym.sbml_oracle import parse_sedml_uniform_timecourse
from hegel_v2_scigym.tminus_certificates import (
    certify_perturbation_causal_cone_cliff,
    certify_stoichiometric_conservation_cliff,
)
from hegel_v2_scigym.tplus_transport import export_recipient_bank, extract_donor_bank_zero_llm
from hegel_v2_scigym.zero_llm_controls import (
    run_classical_sindy_tminus,
    run_native_sindy_b2_anchor,
    run_scaffold_only_shortcut,
    run_zero_token_full_twin,
)

WORKTREE = Path(__file__).resolve().parent.parent
OUT_PATH = (
    WORKTREE
    / "workflow"
    / "03_diagnosis"
    / "batch_002_stage05_0llm_controls"
    / "evidence"
    / "scigym_stage05_0llm_controls.json"
)


def _merge_donor_banks(bank_a: dict[str, Any], bank_b: dict[str, Any]) -> dict[str, Any]:
    """Combines Fold A and Fold B frozen donor banks cleanly for the 25 non-pilot Source recipients (0 extra probes!)."""
    import hashlib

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


def _aggregate_arm(records: list[dict[str, Any]], arm_key: str, subset_ids: set[str] | None = None) -> dict[str, Any]:
    rows = [r for r in records if subset_ids is None or r["model_id"] in subset_ids]
    n = len(rows)
    if n == 0:
        return {"n": 0}
    f1m = [r["arms"][arm_key]["score"]["primary_f1_with_mod"] for r in rows]
    f1nm = [r["arms"][arm_key]["score"]["primary_f1_without_mod"] for r in rows]
    obs_s = [r["arms"][arm_key]["score"]["primary_observe_smape"] for r in rows]
    ho_s = [r["arms"][arm_key]["score"]["primary_heldout_smape"] for r in rows]
    exec_ok = sum(1 for r in rows if r["arms"][arm_key]["score"]["execution_ok"])
    mean_sims = float(np.mean([r["arms"][arm_key]["budget"]["forward_sims"] for r in rows])) if "budget" in rows[0]["arms"][arm_key] else 0.0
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


def main() -> None:
    t0_all = time.perf_counter()
    print("=" * 108)
    print("HEGEL v2 SCIGYM — STAGE 0.5 DETERMINISTIC 0-LLM CLOSED-LOOP CONTROLS (35 SOURCE BIOMODELS, B_pert=2)")
    print("=" * 108)

    inv = audit_source_only_inventory(verify_sha256=True)
    panel_secret, secret_commitment_sha256 = load_or_create_private_panel_secret("stage05_admission_panel_secret.json")
    instances = iter_source_instances()
    by_id = {x["model_id"]: x for x in instances}
    split = build_frozen_pilot_split_v1(instances)
    pilot_set = set(split["pilot_10"])
    fold_a_set = set(split["fold_a_5"])
    fold_b_set = set(split["fold_b_5"])
    rem25_set = set(split["remaining_25"])

    print(f"Inventory OK: 35 Source BioModels SHA-256 verified (Dev=45, Sealed=57+213 0B on disk).")
    print(f"Frozen 6/2/2 Pilot Split SHA256: {split['assignment_sha256']}")
    print(f"  Fold A (5): {split['fold_a_5']} | strata={split['strata_counts_fold_a']}")
    print(f"  Fold B (5): {split['fold_b_5']} | strata={split['strata_counts_fold_b']}")

    # Step 1: Extract strictly leak-free 0-LLM T+ donor banks (Fold A -> B, Fold B -> A, Pilot-10 -> Rem-25)
    t0_bank = time.perf_counter()
    bank_a = extract_donor_bank_zero_llm([by_id[m] for m in split["fold_a_5"]], split["model_to_family"])
    bank_b = extract_donor_bank_zero_llm([by_id[m] for m in split["fold_b_5"]], split["model_to_family"])
    bank_pilot10 = _merge_donor_banks(bank_a, bank_b)
    bank_wall = round(time.perf_counter() - t0_bank, 3)
    print(
        f"Leak-Free T+ Donor Banks Built ({bank_wall}s, total_donor_perts={bank_pilot10['total_donor_perturbations']}): "
        f"FoldA={bank_a['num_morphisms']} morphs, FoldB={bank_b['num_morphisms']} morphs, Pilot10={bank_pilot10['num_morphisms']} morphs"
    )

    # Step 2: Run all 4 registered 0-LLM controls + truth soundness & relabeling invariance across ALL 35 models
    records: list[dict[str, Any]] = []
    truth_self_failures: list[str] = []
    truth_cons_fv = 0
    truth_causal_fv = 0
    relabel_invariance_max_diff = 0.0
    denom_cons = {"eligible": 0, "tested": 0, "abstained": 0, "vacuous": 0, "vetoed": 0}
    denom_causal = {"eligible": 0, "tested": 0, "abstained": 0, "vacuous": 0, "vetoed": 0}
    fold_a_donor_inst_models = 0
    fold_b_donor_inst_models = 0

    for idx, inst in enumerate(instances, 1):
        mid = inst["model_id"]
        fam = split["model_to_family"][mid]
        t_xml = inst["truth_xml_path"].read_text(encoding="utf-8")
        p_xml = inst["partial_xml_path"].read_text(encoding="utf-8")
        sedml = parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8"))

        # Fresh 8-intervention hidden admission panel derived from private 256-bit CSPRNG secret outside Git!
        panel = generate_fresh_hidden_panel(t_xml, p_xml, sedml, mid, secret_salt=panel_secret)

        # Verify truth self-score (`F1 = 1.0, SMAPE < 1e-6`, allowing upstream constant-zero treatment params on truth self-check)
        truth_sc = score_locked_submission(t_xml, p_xml, t_xml, sedml, panel, reject_inert=False)
        truth_has_upstream_inert = not score_locked_submission(t_xml, p_xml, t_xml, sedml, panel, reject_inert=True)["execution_ok"]
        if not (
            truth_sc["execution_ok"]
            and abs(truth_sc["primary_f1_with_mod"] - 1.0) < 1e-12
            and truth_sc["primary_observe_smape"] < 1e-6
            and truth_sc["primary_heldout_smape"] < 1e-6
        ):
            truth_self_failures.append(mid)

        # Verify strict `require_jitter=True` truth soundness + nonvacuous denominators
        b_truth = ExperimentBroker(t_xml, p_xml, sedml, budget=NumericalBudget(max_perts=2))
        base_t = b_truth.get_baseline()
        t_perts = []
        for act in b_truth.action_menu[:2]:
            ob = b_truth.request_perturbation(act["condition_id"])
            if ob is not None:
                t_perts.append((act["species"], act["condition_id"], ob))
        tc_cons = certify_stoichiometric_conservation_cliff(t_xml, b_truth.observations, require_jitter=True)
        tc_caus = certify_perturbation_causal_cone_cliff(
            t_xml,
            base_t,
            t_perts,
            species_numerical_jitter=b_truth.jitter_by_cid["baseline"],
            pert_numerical_jitters=b_truth.jitter_by_cid,
            require_jitter=True,
        )
        if tc_cons["refuted"]:
            truth_cons_fv += 1
        if tc_caus["refuted"]:
            truth_causal_fv += 1
        denom_cons["eligible"] += tc_cons["eligible_invariants"]
        denom_cons["tested"] += tc_cons["tested_invariants"]
        denom_cons["abstained"] += tc_cons["abstained_invariants"]
        denom_cons["vacuous"] += tc_cons["vacuous_invariants"]
        denom_cons["vetoed"] += tc_cons["vetoed_invariants"]
        denom_causal["eligible"] += tc_caus["eligible_pairs"]
        denom_causal["tested"] += tc_caus["tested_pairs"]
        denom_causal["abstained"] += tc_caus["abstained_pairs"]
        denom_causal["vacuous"] += tc_caus["vacuous_pairs"]
        denom_causal["vetoed"] += tc_caus["vetoed_pairs"]

        # Arm 1: Scaffold_Only_Shortcut (+ consistent symbol relabeling invariance check!)
        t0 = time.perf_counter()
        b1 = ExperimentBroker(t_xml, p_xml, sedml, budget=NumericalBudget(max_perts=0))
        out1 = run_scaffold_only_shortcut(p_xml, sedml, broker=b1)
        sc1 = score_locked_submission(t_xml, p_xml, b1.locked_submission_xml, sedml, panel, reject_inert=True)
        w1 = round(time.perf_counter() - t0, 4)

        # Relabeling invariance verification for Scaffold_Only_Shortcut
        p_relab, _ = scrub_and_relabel_sbml(p_xml, salt=f"relabel_{mid}")
        t_relab, _ = scrub_and_relabel_sbml(t_xml, salt=f"relabel_{mid}")
        out1_r = run_scaffold_only_shortcut(p_relab, sedml, broker=None)
        from hegel_v2_scigym.sbml_oracle import evaluate_reaction_recovery
        rms_r = evaluate_reaction_recovery(t_relab, p_relab, out1_r["pred_xml"])["rms_with_modifiers"]
        f1_r = (2.0 * rms_r["tp"] / (2 * rms_r["tp"] + rms_r["fp"] + rms_r["fn"])) if (2 * rms_r["tp"] + rms_r["fp"] + rms_r["fn"]) > 0 else 0.0
        relabel_diff = abs(sc1["primary_f1_with_mod"] - f1_r)
        if relabel_diff > relabel_invariance_max_diff:
            relabel_invariance_max_diff = relabel_diff

        # Arm 2: Native_SINDy_B2 (Open-loop anchor under exact B_pert = 2)
        t0 = time.perf_counter()
        b2 = ExperimentBroker(t_xml, p_xml, sedml, budget=NumericalBudget(max_perts=2))
        out2 = run_native_sindy_b2_anchor(b2)
        sc2 = score_locked_submission(t_xml, p_xml, b2.locked_submission_xml, sedml, panel, reject_inert=True)
        w2 = round(time.perf_counter() - t0, 4)

        # Arm 3: Classical_SINDy_Tminus (Closed-loop certificate-guided classical solver)
        t0 = time.perf_counter()
        b3 = ExperimentBroker(t_xml, p_xml, sedml, budget=NumericalBudget(max_perts=2))
        out3 = run_classical_sindy_tminus(b3)
        sc3 = score_locked_submission(t_xml, p_xml, b3.locked_submission_xml, sedml, panel, reject_inert=True)
        w3 = round(time.perf_counter() - t0, 4)

        # Arm 4: Zero_Token_Full_Twin (Exact executable Full pipeline with frozen directional out-of-family bank!)
        if mid in fold_a_set:
            elig_bank = bank_b
            split_role = "pilot_fold_a"
        elif mid in fold_b_set:
            elig_bank = bank_a
            split_role = "pilot_fold_b"
        else:
            elig_bank = bank_pilot10
            split_role = "remaining_25"

        t0 = time.perf_counter()
        b4 = ExperimentBroker(t_xml, p_xml, sedml, budget=NumericalBudget(max_perts=2))
        exported_bank = export_recipient_bank(elig_bank, recipient_family=fam)
        out4 = run_zero_token_full_twin(b4, donor_bank=exported_bank, recipient_family=fam)
        sc4 = score_locked_submission(t_xml, p_xml, b4.locked_submission_xml, sedml, panel, reject_inert=True)
        w4 = round(time.perf_counter() - t0, 4)

        if mid in fold_a_set and out4["diagnostics"].get("donor_instantiations_retained", 0) > 0:
            fold_a_donor_inst_models += 1
        if mid in fold_b_set and out4["diagnostics"].get("donor_instantiations_retained", 0) > 0:
            fold_b_donor_inst_models += 1

        rec = {
            "model_id": mid,
            "family_id": fam,
            "split_role": split_role,
            "panel_sha256": panel["panel_sha256"],
            "panel_draws_attempted": panel["draws_attempted"],
            "truth_has_upstream_zero_param_rxn": truth_has_upstream_inert,
            "truth_soundness": {
                "cons_false_veto": tc_cons["refuted"],
                "causal_false_veto": tc_caus["refuted"],
            },
            "relabel_invariance_f1_diff": round(relabel_diff, 8),
            "arms": {
                "Scaffold_Only_Shortcut": {
                    "num_added": out1["num_added"],
                    "wall_sec": w1,
                    "budget": b1.budget.receipt(),
                    "score": sc1,
                },
                "Native_SINDy_B2": {
                    "num_added": out2["num_added"],
                    "wall_sec": w2,
                    "budget": out2["budget"],
                    "score": sc2,
                },
                "Classical_SINDy_Tminus": {
                    "num_added": out3["num_added"],
                    "train_smape": out3.get("train_smape", 1.0),
                    "polished_admitted": out3.get("polished_admitted", False),
                    "wall_sec": w3,
                    "budget": out3["budget"],
                    "diagnostics": out3["diagnostics"],
                    "probe_log": out3["probe_log"],
                    "score": sc3,
                },
                "Zero_Token_Full_Twin": {
                    "num_added": out4["num_added"],
                    "train_smape": out4.get("train_smape", 1.0),
                    "polished_admitted": out4.get("polished_admitted", False),
                    "wall_sec": w4,
                    "budget": out4["budget"],
                    "diagnostics": out4["diagnostics"],
                    "probe_log": out4["probe_log"],
                    "score": sc4,
                },
            },
        }
        records.append(rec)
        print(
            f"  [{idx:2d}/35] {mid} ({split_role:12s}) | "
            f"Scaf(F1={sc1['primary_f1_with_mod']:.3f},S={sc1['primary_heldout_smape']:.3f}) | "
            f"NatB2(F1={sc2['primary_f1_with_mod']:.3f},S={sc2['primary_heldout_smape']:.3f}) | "
            f"ClsT-(F1={sc3['primary_f1_with_mod']:.3f},S={sc3['primary_heldout_smape']:.3f},pol={int(out3.get('polished_admitted',False))}) | "
            f"ZTwin(F1={sc4['primary_f1_with_mod']:.3f},S={sc4['primary_heldout_smape']:.3f},don={out4['diagnostics'].get('donor_instantiations_retained',0)})",
            flush=True,
        )

    arm_names = ["Scaffold_Only_Shortcut", "Native_SINDy_B2", "Classical_SINDy_Tminus", "Zero_Token_Full_Twin"]
    agg_all35 = {a: _aggregate_arm(records, a, None) for a in arm_names}
    agg_pilot10 = {a: _aggregate_arm(records, a, pilot_set) for a in arm_names}
    agg_rem25 = {a: _aggregate_arm(records, a, rem25_set) for a in arm_names}

    # Frozen Saturation Rule (`03_web_diagnosis.md` Section 2):
    # STOP if ANY registered classical challenger reaches mean F1_with_mod >= 0.70 OR median held-out SMAPE <= 0.05!
    saturated_arms = []
    for a in arm_names:
        if agg_all35[a]["mean_f1_with_mod"] >= 0.70 or agg_all35[a]["median_heldout_smape"] <= 0.05:
            saturated_arms.append(a)

    # Check Stage 0.5 admission gates
    if truth_cons_fv > 0 or truth_causal_fv > 0 or truth_self_failures:
        verdict = "FAIL_HARNESS_SOUNDNESS"
    elif saturated_arms:
        verdict = "STOP_NATIVE_SATURATION"
    elif fold_a_donor_inst_models == 0 or fold_b_donor_inst_models == 0:
        verdict = "FAIL_EMPTY_DONOR_INSTANTIATION"
    else:
        verdict = "PASS_STAGE05_ADMIT_CLOCK5_12_AFTER_WEB_CLEARANCE"

    summary = {
        "stage": "stage05_0llm_closed_loop_controls",
        "paid_llm_calls_spent": 0,
        "hidden_panel_secret_commitment_sha256": secret_commitment_sha256,
        "inventory": inv,
        "frozen_pilot_split": split,
        "donor_banks": {
            "fold_a_bank": {
                "bank_sha256": bank_a["bank_sha256"],
                "num_donors": bank_a["num_donors"],
                "total_donor_perturbations": bank_a["total_donor_perturbations"],
                "num_morphisms": bank_a["num_morphisms"],
                "exported_unique_templates": len({m["template_hash"] for m in bank_a["morphisms"]}),
            },
            "fold_b_bank": {
                "bank_sha256": bank_b["bank_sha256"],
                "num_donors": bank_b["num_donors"],
                "total_donor_perturbations": bank_b["total_donor_perturbations"],
                "num_morphisms": bank_b["num_morphisms"],
                "exported_unique_templates": len({m["template_hash"] for m in bank_b["morphisms"]}),
            },
            "pilot10_bank": {
                "bank_sha256": bank_pilot10["bank_sha256"],
                "num_donors": bank_pilot10["num_donors"],
                "total_donor_perturbations": bank_pilot10["total_donor_perturbations"],
                "num_morphisms": bank_pilot10["num_morphisms"],
                "exported_unique_templates": len({m["template_hash"] for m in bank_pilot10["morphisms"]}),
            },
            "donor_identities_stripped_before_transport": True,
            "fold_a_recipients_retaining_donor_edit": fold_a_donor_inst_models,
            "fold_b_recipients_retaining_donor_edit": fold_b_donor_inst_models,
            "bank_build_wall_sec": bank_wall,
        },
        "harness_admission_checks": {
            "truth_self_score_35_of_35_ok": len(truth_self_failures) == 0,
            "truth_self_failures": truth_self_failures,
            "models_with_upstream_zero_param_truth_rxn": [r["model_id"] for r in records if r["truth_has_upstream_zero_param_rxn"]],
            "strict_require_jitter_truth_cons_false_vetoes": truth_cons_fv,
            "strict_require_jitter_truth_causal_false_vetoes": truth_causal_fv,
            "truth_conservation_denominators": denom_cons,
            "truth_causal_cone_denominators": denom_causal,
            "scaffold_relabel_invariance_max_f1_diff": round(relabel_invariance_max_diff, 8),
        },
        "aggregates_all_35": agg_all35,
        "aggregates_pilot_10": agg_pilot10,
        "aggregates_remaining_25": agg_rem25,
        "mechanism_telemetry_all_35": {
            "classical_tminus_rescues_improved_models": sum(
                1 for r in records if r["arms"]["Classical_SINDy_Tminus"]["diagnostics"]["tminus_rescues_improved"] > 0
            ),
            "classical_tminus_polished_admitted_models": sum(
                1 for r in records if r["arms"]["Classical_SINDy_Tminus"]["polished_admitted"]
            ),
            "zero_token_twin_rescues_improved_models": sum(
                1 for r in records if r["arms"]["Zero_Token_Full_Twin"]["diagnostics"]["tminus_rescues_improved"] > 0
            ),
            "zero_token_twin_donor_retained_models": sum(
                1 for r in records if r["arms"]["Zero_Token_Full_Twin"]["diagnostics"]["donor_instantiations_retained"] > 0
            ),
            "zero_token_twin_polished_admitted_models": sum(
                1 for r in records if r["arms"]["Zero_Token_Full_Twin"]["polished_admitted"]
            ),
            "zero_token_twin_robust_active_probes_used": sum(
                sum(1 for p in r["arms"]["Zero_Token_Full_Twin"]["probe_log"] if p.get("prospective", {}).get("policy") == "robust_lower_quantile_disagreement")
                for r in records
            ),
        },
        "saturation_check": {
            "f1_threshold": 0.70,
            "median_smape_threshold": 0.05,
            "saturated_arms": saturated_arms,
        },
        "total_wall_sec": round(time.perf_counter() - t0_all, 2),
        "stage05_verdict": verdict,
        "records": records,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 108)
    print(f"STAGE 0.5 VERDICT: {verdict} (wall={summary['total_wall_sec']}s, paid_llm_calls=0)")
    print(f"  Truth Soundness (require_jitter=True): cons={truth_cons_fv}/35, causal={truth_causal_fv}/35 | truth_self_ok={len(truth_self_failures)==0}")
    print(f"  Scaffold Relabel Invariance max |dF1|: {relabel_invariance_max_diff:.8f}")
    print(f"  Pilot Donor Retentions: FoldA={fold_a_donor_inst_models}/5, FoldB={fold_b_donor_inst_models}/5")
    for a in arm_names:
        ag = agg_all35[a]
        p10 = agg_pilot10[a]
        print(
            f"  {a:24s} | ALL35: exec={ag['execution_ok']:5s} F1m={ag['mean_f1_with_mod']:.4f} F1nm={ag['mean_f1_without_mod']:.4f} "
            f"SMAPE={ag['mean_heldout_smape']:.4f} (med={ag['median_heldout_smape']:.4f}) sims={ag['mean_forward_sims']:6.1f} | "
            f"P10: F1m={p10['mean_f1_with_mod']:.4f} SMAPE={p10['mean_heldout_smape']:.4f}"
        )
    print("=" * 108, flush=True)


if __name__ == "__main__":
    main()
