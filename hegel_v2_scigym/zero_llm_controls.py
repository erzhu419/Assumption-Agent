"""
Hegel v2 SciGym — Four Registered 0-LLM Challengers Under Exact Paired `B_pert = 2` & Frozen Numerical Budget:
  1. `Scaffold_Only_Shortcut`: pure public-scaffold topology prior (0 trajectories, relabeling-invariant!).
  2. `Native_SINDy_B2`: open-loop classical SINDy anchor under exact `B_pert = 2` legal action menu.
  3. `Classical_SINDy_Tminus`: closed-loop certificate-guided classical solver (weak integral + derivative
     residuals, beam search, add/replace/prune + multi-edit T- conservation/subspace/2-edge causal rescues,
     adaptive `B_pert = 2` probe selection, and training-admitted ODE polishing!).
  4. `Zero_Token_Full_Twin`: exact executable pipeline of `Hegel_v2_Full` (same out-of-family T+ typed donor
     bank + live T- certificates & multi-edit rescue verifier + robust lower-quantile active distinguishing
     perturbation design across plausible parameter ensembles + training-admitted ODE polishing), with
     deterministic beam search replacing LLM decisions!
"""

from fractions import Fraction
import hashlib
import math
from typing import Any

import libsbml
import numpy as np
from scipy.optimize import least_squares, nnls

from hegel_v2_scigym.native_sindy_challenger import (
    _check_sbml_ok,
    run_classical_sindy_challenger,
)
from hegel_v2_scigym.protocol_v2 import (
    ExperimentBroker,
    canonical_structure_hash,
    validate_candidate_against_scaffold,
)
from hegel_v2_scigym.sbml_oracle import (
    SedmlSpec,
    build_windowed_sim_times,
    compute_trajectory_smape,
    parse_sbml_structure,
)
from hegel_v2_scigym.tminus_certificates import (
    certify_perturbation_causal_cone_cliff,
    certify_stoichiometric_conservation_cliff,
    check_edit_bundle_against_witnesses,
    classify_repair_minimality,
)
from hegel_v2_scigym.tplus_transport import (
    _build_donor_candidate_library,
    _fit_rxn_subset_joint,
    build_weak_integral_and_deriv_targets,
    compile_typed_reactions_to_sbml,
    instantiate_morphisms_for_recipient,
    reaction_to_joint_column,
)


# ---------------------------------------------------------------------------
# 1. Scaffold_Only_Shortcut (0 Trajectories, 100% Relabeling-Invariant!)
# ---------------------------------------------------------------------------

def run_scaffold_only_shortcut(
    partial_xml: str,
    sedml: SedmlSpec,
    broker: ExperimentBroker | None = None,
) -> dict[str, Any]:
    """
    Pure public-scaffold topology prior using ZERO trajectories, ZERO names/IDs/family frequencies!
    Uses ONLY public physical attributes `(comp_size, has_only_sub, init_conc)` to construct a
    100% symbol-relabeling-invariant canonical reaction draft with unit rate constants `k = 1.0`.
    """
    info = parse_sbml_structure(partial_xml)
    F = info["pure_reaction_species"]
    if not F:
        if broker is not None:
            broker.lock_submission(partial_xml)
        return {"pred_xml": partial_xml, "num_added": 0, "status": "no_pure_species"}

    doc = libsbml.readSBMLFromString(partial_xml)
    model = doc.getModel()
    comp_vols = info["comp_volumes"]
    sp_comp = info["species_comp"]
    sp_sub = info["species_has_only_sub"]

    # Compute physical-attribute equivalence classes (strictly invariant to symbol renaming!)
    attr_map: dict[str, tuple] = {}
    for sid in F:
        s = model.getSpecies(sid)
        ic = round(
            float(s.getInitialConcentration() if s.isSetInitialConcentration() else (s.getInitialAmount() if s.isSetInitialAmount() else 0.0)),
            8,
        )
        v = round(float(comp_vols.get(sp_comp.get(sid, ""), 1.0)), 8)
        attr_map[sid] = (ic, v, bool(sp_sub.get(sid, False)))

    # Group species by identical physical attributes so ties are handled 100% symmetrically!
    buckets_dict: dict[tuple, list[str]] = {}
    for sid in F:
        buckets_dict.setdefault(attr_map[sid], []).append(sid)
    # Sort buckets strictly by physical attribute key (higher initial concentration first -> sources -> intermediates -> sinks)
    ordered_keys = sorted(buckets_dict.keys(), reverse=True)
    ordered_buckets = [buckets_dict[k] for k in ordered_keys]

    rxns: list[dict[str, Any]] = []
    # Every floating species gets symmetric first-order decay `s ->`
    for b in ordered_buckets:
        for sp in b:
            rxns.append({"reactants": [sp], "products": [], "modifiers": [], "rate": 0.1, "kinetic_spec": {"kind": "mass_action"}})

    # Between consecutive distinct physical-attribute tiers, add conversions `src -> dst`
    # (if a tier has <= 2 tied species and next has <= 2, connect symmetrically; skip dense quadratic explosions)
    for idx in range(len(ordered_buckets) - 1):
        b_src = ordered_buckets[idx]
        b_dst = ordered_buckets[idx + 1]
        if len(b_src) * len(b_dst) <= 4:
            for s1 in b_src:
                for s2 in b_dst:
                    if s1 != s2:
                        rxns.append({"reactants": [s1], "products": [s2], "modifiers": [], "rate": 0.1, "kinetic_spec": {"kind": "mass_action"}})

    # Within small tied tiers (size 2 or 3), add symmetric pairwise exchanges `a -> b` (100% permutation-invariant!)
    for b in ordered_buckets:
        if 2 <= len(b) <= 3:
            for i in range(len(b)):
                for j in range(len(b)):
                    if i != j:
                        rxns.append({"reactants": [b[i]], "products": [b[j]], "modifiers": [], "rate": 0.1, "kinetic_spec": {"kind": "mass_action"}})

    # Zero-IC species also get basal synthesis `-> s` so the scaffold is dynamically active
    for k, b in zip(ordered_keys, ordered_buckets):
        if k[0] <= 1e-12:
            for sp in b:
                rxns.append({"reactants": [], "products": [sp], "modifiers": [], "rate": 0.1, "kinetic_spec": {"kind": "mass_action"}})

    # Enforce compact cap cleanly by keeping symmetric prefix groups
    pred_xml, _ = compile_typed_reactions_to_sbml(partial_xml, rxns)
    if broker is not None:
        if not broker.budget.charge_compile(canonical_structure_hash(pred_xml)):
            return {"pred_xml": None, "num_added": 0, "status": "budget_exhausted"}
        broker.lock_submission(pred_xml)
    return {"pred_xml": pred_xml, "num_added": len(rxns), "status": "ok"}


# ---------------------------------------------------------------------------
# 2. Native_SINDy_B2 (Open-Loop Anchor Under Exact Paired B_pert = 2!)
# ---------------------------------------------------------------------------

def _pick_precommitted_probes(action_menu: list[dict[str, Any]], k: int = 2) -> list[dict[str, Any]]:
    """Outcome-independent deterministic probe selection covering distinct species first."""
    chosen: list[dict[str, Any]] = []
    seen_sp: set[str] = set()
    for act in action_menu:
        if act["species"] not in seen_sp:
            chosen.append(act)
            seen_sp.add(act["species"])
            if len(chosen) == k:
                return chosen
    for act in action_menu:
        if act not in chosen:
            chosen.append(act)
            if len(chosen) == k:
                return chosen
    return chosen


def run_native_sindy_b2_anchor(broker: ExperimentBroker) -> dict[str, Any]:
    """Reruns the audited open-loop `run_classical_sindy_challenger` under exact paired `B_pert = 2` & strict budget."""
    broker.get_baseline()
    if broker.budget.exhausted():
        return {
            "pred_xml": None,
            "num_added": 0,
            "deriv_r2": 0.0,
            "budget": broker.budget.receipt(),
            "probe_log": list(broker.probe_log),
        }
    pre_acts = _pick_precommitted_probes(broker.action_menu, k=broker.budget.max_perts)
    pert_ovs: list[dict[str, float]] = []
    for act in pre_acts:
        obs = broker.request_perturbation(act["condition_id"], prospective_note={"policy": "precommitted_fixed"})
        if obs is not None:
            pert_ovs.append(act["overrides"])

    out = run_classical_sindy_challenger(
        broker.partial_xml,
        broker.sedml,
        broker.observations,
        max_new_rxns=8,
        pert_overrides=pert_ovs,
        polish_ode=False,
        budget=broker.budget,
        struct_hash_fn=canonical_structure_hash,
    )
    pred_xml = out.get("pred_xml")
    if pred_xml is None or out.get("budget_exhausted"):
        return {
            "pred_xml": None,
            "num_added": 0,
            "deriv_r2": 0.0,
            "budget": broker.budget.receipt(),
            "probe_log": list(broker.probe_log),
        }
    # If zero reactions were added, ensure compiling/verifying partial is strictly budgeted too
    if int(out.get("num_added", 0)) == 0:
        if broker.simulate_candidate(pred_xml, overrides=None, max_points=51) is None:
            return {
                "pred_xml": None,
                "num_added": 0,
                "deriv_r2": 0.0,
                "budget": broker.budget.receipt(),
                "probe_log": list(broker.probe_log),
            }
    broker.lock_submission(pred_xml)
    return {
        "pred_xml": pred_xml,
        "num_added": out["num_added"],
        "deriv_r2": out.get("deriv_r2", 0.0),
        "budget": broker.budget.receipt(),
        "probe_log": list(broker.probe_log),
    }


# ---------------------------------------------------------------------------
# Shared Helpers for Closed-Loop Classical_SINDy_Tminus & Zero_Token_Full_Twin
# ---------------------------------------------------------------------------

def _evaluate_candidate_on_admitted(
    broker: ExperimentBroker,
    rxns: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Compiles, validates, and scores a candidate reaction set strictly on broker's ADMITTED observations."""
    if broker.budget.exhausted():
        return None
    try:
        cand_xml, added_pids = compile_typed_reactions_to_sbml(broker.partial_xml, rxns)
    except Exception:
        return None
    ok_v, reason = validate_candidate_against_scaffold(broker.partial_xml, cand_xml)
    if not ok_v:
        return None

    smapes: list[float] = []
    for obs in broker.observations:
        n_pts = min(len(obs["time"]), 51)
        sim = broker.simulate_candidate(cand_xml, overrides=obs["overrides"] or None, max_points=n_pts)
        if sim is None:
            return None
        # Interpolate admitted observation onto candidate simulation grid for exact comparison
        t_sim = sim["time"]
        t_obs = obs["time"]
        obs_interp = {
            sid: np.interp(t_sim, t_obs, obs["conc"][sid])
            for sid in obs["floating_species"]
            if sid in obs["conc"]
        }
        smapes.append(compute_trajectory_smape(obs_interp, sim["conc"]))

    mean_train_smape = float(np.mean(smapes)) if smapes else 1.0
    struct_key = tuple(sorted(
        (tuple(sorted(set(r["reactants"]))), tuple(sorted(set(r["products"]))), tuple(sorted(set(r["modifiers"]))))
        for r in rxns
    ))
    return {
        "rxns": [dict(r) for r in rxns],
        "xml": cand_xml,
        "added_pids": added_pids,
        "struct_key": struct_key,
        "train_smape": mean_train_smape,
        "train_smapes": smapes,
        "score": mean_train_smape + 0.004 * len(rxns),
    }


def _certify_candidate_live(broker: ExperimentBroker, cand_xml: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Runs BOTH fail-closed hard T- certificates (`require_jitter=True`) against all broker observations."""
    base = broker.observations[0]
    perts = []
    for obs in broker.observations[1:]:
        ovs = obs["overrides"]
        if len(ovs) == 1:
            u = next(iter(ovs.keys()))
            perts.append((u, obs["condition_id"], obs))
    c_cons = certify_stoichiometric_conservation_cliff(
        cand_xml, broker.observations, require_jitter=True
    )
    c_caus = certify_perturbation_causal_cone_cliff(
        cand_xml,
        base,
        perts,
        species_numerical_jitter=broker.jitter_by_cid.get("baseline"),
        pert_numerical_jitters=broker.jitter_by_cid,
        require_jitter=True,
    )
    return c_cons, c_caus


def _polish_candidate_training_admitted(
    broker: ExperimentBroker,
    entry: dict[str, Any],
    max_nfev: int = 18,
) -> tuple[dict[str, Any], bool]:
    """
    Joint nonlinear ODE parameter polishing charging EVERY forward integration to `broker.budget`
    and ADMITTING the polished model ONLY IF it validates cleanly AND strictly reduces admitted
    training-trajectory mean SMAPE across ALL broker observations!
    """
    if not entry["added_pids"] or broker.budget.exhausted():
        return entry, False
    # Reserve at least 60 forward simulations headroom before attempting polish
    if broker.budget.forward_sims + 60 > broker.budget.max_forward_sims:
        return entry, False

    sbml_xml = entry["xml"]
    doc = libsbml.readSBMLFromString(sbml_xml)
    model = doc.getModel()
    k_ids = [pid for pid in entry["added_pids"] if model.getParameter(pid) is not None]
    if not k_ids:
        return entry, False
    k_init = [max(float(model.getParameter(pid).getValue()), 1e-8) for pid in k_ids]

    fids = broker.observations[0]["floating_species"]
    n_pts = min(broker.sedml.number_of_steps + 1, 41)
    target_t = np.linspace(broker.sedml.output_start_time, broker.sedml.output_end_time, n_pts, dtype=np.float64)
    has_events = model.getNumEvents() > 0
    needs_win = (broker.sedml.output_start_time > broker.sedml.initial_time) or has_events

    obs_vecs = []
    scales = []
    ovs_list = []
    for obs in broker.observations:
        mat = np.column_stack([np.interp(target_t, obs["time"], obs["conc"][s]) for s in fids])
        obs_vecs.append(mat)
        scales.append(np.maximum(np.max(np.abs(mat), axis=0), 1e-4))
        ovs_list.append(obs["overrides"])
    global_scale = np.maximum.reduce(scales)
    n_res_total = len(obs_vecs) * n_pts * len(fids)

    import roadrunner
    if not broker.budget.charge_compile(canonical_structure_hash(sbml_xml)):
        return entry, False
    rr = roadrunner.RoadRunner(sbml_xml)
    selections = ["time"] + [f"[{s}]" for s in fids]
    base_init_c = {s: float(rr.model[f"init([{s}])"]) for s in fids}

    def _residual(log_k: np.ndarray) -> np.ndarray:
        ks = np.exp(np.clip(log_k, -18.0, 12.0))
        chunks = []
        for mat_obs, ov in zip(obs_vecs, ovs_list):
            if not broker.budget.charge_forward_sim(1):
                return np.full(n_res_total, 10.0, dtype=np.float64)
            try:
                rr.resetToOrigin()
                rr.integrator.setValue("relative_tolerance", 1e-6)
                rr.integrator.setValue("absolute_tolerance", 1e-10)
                rr.integrator.setValue("maximum_num_steps", 20000)
                for s, v0 in base_init_c.items():
                    rr.model[f"init([{s}])"] = float(ov.get(s, v0))
                rr.reset()
                for pid, kv in zip(k_ids, ks):
                    rr.model[pid] = float(kv)
                win_grid = build_windowed_sim_times(sbml_xml, broker.sedml, n_pts, rr=rr) if needs_win else None
                if win_grid is not None:
                    full_times, out_indices = win_grid
                    sim = np.asarray(rr.simulate(times=full_times, selections=selections), dtype=np.float64)[out_indices, 1:]
                else:
                    sim = np.asarray(
                        rr.simulate(broker.sedml.output_start_time, broker.sedml.output_end_time, n_pts, selections=selections),
                        dtype=np.float64,
                    )[:, 1:]
                if sim.shape != mat_obs.shape or not np.all(np.isfinite(sim)):
                    return np.full(n_res_total, 10.0, dtype=np.float64)
                chunks.append(((sim - mat_obs) / global_scale[None, :]).ravel())
            except Exception:
                return np.full(n_res_total, 10.0, dtype=np.float64)
        return np.concatenate(chunks)

    x0 = np.log(np.asarray(k_init, dtype=np.float64))
    init_cost = float(np.sum(_residual(x0) ** 2))
    try:
        opt = least_squares(_residual, x0, bounds=(x0 - 5.0, x0 + 5.0), max_nfev=max_nfev, method="trf")
        if float(np.sum(opt.fun ** 2)) >= init_cost:
            return entry, False
        best_ks = np.exp(np.clip(opt.x, -18.0, 12.0))
        new_rxns = [dict(r) for r in entry["rxns"]]
        for pid, kv in zip(k_ids, best_ks):
            _check_sbml_ok(model.getParameter(pid).setValue(float(kv)), f"polish.setValue({pid})")
        for idx_r in range(min(len(new_rxns), len(best_ks))):
            new_rxns[idx_r]["rate"] = float(best_ks[idx_r])
        cand_xml = libsbml.writeSBMLToString(doc)
        ok_v, _ = validate_candidate_against_scaffold(broker.partial_xml, cand_xml)
        if not ok_v:
            return entry, False
        # Strictly evaluate on ALL admitted training observations before accepting!
        smapes = []
        for obs in broker.observations:
            n_p = min(len(obs["time"]), 51)
            sim = broker.simulate_candidate(cand_xml, overrides=obs["overrides"] or None, max_points=n_p)
            if sim is None:
                return entry, False
            obs_interp = {sid: np.interp(sim["time"], obs["time"], obs["conc"][sid]) for sid in obs["floating_species"]}
            smapes.append(compute_trajectory_smape(obs_interp, sim["conc"]))
        new_smape = float(np.mean(smapes))
        if new_smape + 1e-4 < entry["train_smape"]:
            updated = dict(entry)
            updated["xml"] = cand_xml
            updated["rxns"] = new_rxns
            updated["train_smape"] = new_smape
            updated["train_smapes"] = smapes
            updated["score"] = new_smape + 0.004 * len(new_rxns)
            return updated, True
    except Exception:
        pass
    return entry, False


def _scale_xml_rates(sbml_xml: str, param_ids: list[str], factor: float) -> str | None:
    try:
        doc = libsbml.readSBMLFromString(sbml_xml)
        m = doc.getModel()
        for pid in param_ids:
            p = m.getParameter(pid)
            if p is not None:
                _check_sbml_ok(p.setValue(max(float(p.getValue()) * factor, 1e-10)), f"scale.{pid}")
        return libsbml.writeSBMLToString(doc)
    except Exception:
        return None


def _select_active_probe(
    broker: ExperimentBroker,
    beam: list[dict[str, Any]],
    robust_quantile: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Selects the next legal unpurchased intervention from `broker.action_menu`:
      - If `robust_quantile=False` (`Classical_SINDy_Tminus`): maximizes mean normalized pairwise
        trajectory disagreement across up to 4 structurally distinct beam finalists.
      - If `robust_quantile=True` (`Zero_Token_Full_Twin` / `Hegel_v2_Full`): evaluates each finalist
        across plausible fitted parameter scales (`{0.85, 1.0, 1.15}`) and maximizes the **25th-percentile
        (lower quantile)** normalized separation across finalist parameter ensembles (`03_web_diagnosis.md`)!
      - Falls back to precommitted fixed action if `< 2` viable finalists or all separations lie inside
        the numerical allowance!
    """
    purchased = {o["condition_id"] for o in broker.observations}
    avail = [a for a in broker.action_menu if a["condition_id"] not in purchased]
    if not avail:
        return broker.action_menu[0], {"policy": "fallback_exhausted", "predicted_sep": 0.0}

    # Deduplicate structurally distinct finalists (up to 4)
    finalists: list[dict[str, Any]] = []
    seen_sk: set = set()
    for e in sorted(beam, key=lambda x: x["score"]):
        if e["struct_key"] not in seen_sk:
            seen_sk.add(e["struct_key"])
            finalists.append(e)
        if len(finalists) == 4:
            break

    pre_fallback = _pick_precommitted_probes(avail, k=1)[0]
    if len(finalists) < 2 or broker.budget.forward_sims + 40 > broker.budget.max_forward_sims:
        return pre_fallback, {"policy": "precommitted_lt2_finalists", "predicted_sep": 0.0, "n_finalists": len(finalists)}

    base = broker.observations[0]
    fids = base["floating_species"]
    sp_scales = {s: max(float(np.max(np.abs(base["conc"][s]))), 1e-4) for s in fids}
    # Numerical allowance floor from baseline jitter
    base_jit = broker.jitter_by_cid.get("baseline", {})
    jit_vals = [
        20.0 * float(base_jit.get(s, 0.0)) / sp_scales[s]
        for s in fids
        if np.isfinite(float(base_jit.get(s, 0.0)))
    ]
    num_floor = max(0.01, float(np.mean(jit_vals))) if jit_vals else 0.01

    # Cap evaluated menu actions to keep numerical work crisp on 10-12 species models
    cand_acts = avail[:10]
    factors = (0.85, 1.0, 1.15) if robust_quantile else (1.0,)

    # Pre-build parameter-ensemble XMLs per finalist
    ens_xmls: list[list[str]] = []
    for f_ent in finalists:
        f_list = []
        for fac in factors:
            if abs(fac - 1.0) < 1e-9:
                f_list.append(f_ent["xml"])
            else:
                sx = _scale_xml_rates(f_ent["xml"], f_ent["added_pids"], fac)
                if sx is not None:
                    f_list.append(sx)
        ens_xmls.append(f_list if f_list else [f_ent["xml"]])

    best_act = None
    best_sep = -1.0
    for act in cand_acts:
        if broker.budget.exhausted():
            break
        # Simulate each finalist's ensemble under `act`
        pred_mats: list[list[np.ndarray]] = []
        for f_list in ens_xmls:
            mats_f = []
            for xml_var in f_list:
                sim = broker.simulate_candidate(xml_var, overrides=act["overrides"], max_points=31)
                if sim is not None:
                    mat = np.column_stack([sim["conc"][s] / sp_scales[s] for s in fids])
                    mats_f.append(mat)
            if mats_f:
                pred_mats.append(mats_f)
        if len(pred_mats) < 2:
            continue

        pair_seps: list[float] = []
        for i in range(len(pred_mats)):
            for j in range(i + 1, len(pred_mats)):
                cross_dists = []
                for mi in pred_mats[i]:
                    for mj in pred_mats[j]:
                        if mi.shape == mj.shape:
                            cross_dists.append(float(np.mean(np.abs(mi - mj))))
                if cross_dists:
                    # Robust lower quantile (25th percentile) across plausible parameter fits!
                    pair_seps.append(float(np.quantile(cross_dists, 0.25)) if robust_quantile else float(np.mean(cross_dists)))
        if not pair_seps:
            continue
        score_act = float(np.max(pair_seps))
        if score_act > best_sep:
            best_sep = score_act
            best_act = act

    if best_act is None or best_sep <= num_floor:
        return pre_fallback, {
            "policy": "precommitted_below_allowance",
            "predicted_sep": round(max(0.0, best_sep), 6),
            "allowance": round(num_floor, 6),
            "n_finalists": len(finalists),
        }

    return best_act, {
        "policy": "robust_lower_quantile_disagreement" if robust_quantile else "point_disagreement",
        "predicted_sep": round(best_sep, 6),
        "allowance": round(num_floor, 6),
        "n_finalists": len(finalists),
    }


def _generate_closed_loop_beam_and_rescues(
    broker: ExperimentBroker,
    F_obs: list[str],
    has_only_sub: dict[str, bool],
    existing_rpm: set,
    prev_beam: list[dict[str, Any]],
    donor_instantiations: list[dict[str, Any]] | None = None,
    max_rxns: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Core closed-loop discovery + live T- certificate rescue engine shared by `Classical_SINDy_Tminus`
    (with `donor_instantiations=None`) and `Zero_Token_Full_Twin` (with out-of-family T+ donor bank)!
    """
    sp_to_idx = {s: i for i, s in enumerate(F_obs)}
    tpack = build_weak_integral_and_deriv_targets(broker.partial_xml, F_obs, has_only_sub, broker.observations)
    y_joint = tpack["y_joint"]
    y2 = float(np.dot(y_joint, y_joint))
    if y2 < 1e-12 or tpack["X_kin"].shape[0] < 3:
        return prev_beam, {"tminus_rescues_attempted": 0, "tminus_rescues_improved": 0, "live_witness_changed_proposal": False, "rescue_minimality_labels": [], "donor_tried": 0, "donor_retained": 0, "retained_template_hashes": []}

    # Build base classical library (+ merge out-of-family T+ donor instantiations if provided!)
    base_lib = _build_donor_candidate_library(F_obs, tpack["X_kin"], existing_rpm)
    full_lib: list[dict[str, Any]] = []
    seen_spec_key: set[tuple] = set()
    # Add donor instantiations FIRST (carrying explicit `transport_provenance`!) so they are tracked cleanly
    donor_tried_count = 0
    if donor_instantiations:
        for d_ed in donor_instantiations:
            ks = d_ed["kinetic_spec"]
            sk = (d_ed["rpm_key"], ks["kind"], round(float(ks.get("km_mult", 1.0)), 4))
            if sk not in seen_spec_key:
                seen_spec_key.add(sk)
                full_lib.append(d_ed)
                donor_tried_count += 1
    for cd in base_lib:
        ks = cd["kinetic_spec"]
        sk = (cd["rpm_key"], ks["kind"], round(float(ks.get("km_mult", 1.0)), 4))
        if sk not in seen_spec_key:
            seen_spec_key.add(sk)
            full_lib.append(cd)

    # Precompute joint columns charging `support_evals`
    valid_cands: list[dict[str, Any]] = []
    col_vecs: list[np.ndarray] = []
    col_norms: list[float] = []
    for cd in full_lib:
        if not broker.budget.charge_support_eval(1):
            break
        res = reaction_to_joint_column(cd, F_obs, sp_to_idx, tpack)
        if res is not None:
            valid_cands.append(cd)
            col_vecs.append(res[0])
            col_norms.append(res[1])
    # Preserve already-budgeted previous beam candidates if current round hits budget exhaustion!
    if not valid_cands:
        return prev_beam, {"tminus_rescues_attempted": 0, "tminus_rescues_improved": 0, "live_witness_changed_proposal": False, "rescue_minimality_labels": [], "donor_tried": donor_tried_count, "donor_retained": 0, "retained_template_hashes": []}

    A_joint = np.column_stack(col_vecs)
    n_deriv = tpack["R_deriv"].size

    def _omp_strategy(
        use_integral_only: bool = False,
        prefer_conservative: bool = False,
        prefer_donor: bool = False,
        limit_k: int = max_rxns,
    ) -> list[dict[str, Any]]:
        if use_integral_only and n_deriv < A_joint.shape[0]:
            A_use = A_joint[n_deriv:, :]
            y_use = y_joint[n_deriv:]
        else:
            A_use = A_joint
            y_use = y_joint
        y2_u = float(np.dot(y_use, y_use))
        if y2_u < 1e-12:
            return []
        sel: list[int] = []
        used_rpm: set = set()
        cur_res = y_use.copy()
        cur_err2 = y2_u
        for _ in range(limit_k):
            corrs = A_use.T @ cur_res
            for j, cd in enumerate(valid_cands):
                if j in sel or cd["rpm_key"] in used_rpm:
                    corrs[j] = -1.0
                    continue
                if prefer_conservative and len(cd["reactants"]) >= 1 and len(cd["products"]) >= 1:
                    corrs[j] *= 1.18
                if prefer_donor and ("transport_provenance" in cd):
                    corrs[j] *= 1.22
            bj = int(np.argmax(corrs))
            if corrs[bj] <= 1e-9:
                break
            trial = sel + [bj]
            w_t, rn = nnls(A_use[:, trial], y_use)
            ne2 = float(rn ** 2)
            if (cur_err2 - ne2) / max(y2_u, 1e-12) < 0.012:
                break
            sel = trial
            used_rpm.add(valid_cands[bj]["rpm_key"])
            cur_err2 = ne2
            cur_res = y_use - A_use[:, sel] @ w_t
        defs = [valid_cands[j] for j in sel]
        fitted, _ = _fit_rxn_subset_joint(defs, F_obs, sp_to_idx, tpack, budget=broker.budget)
        # Preserve `transport_provenance` cleanly on fitted reactions!
        prov_by_key = {(d["rpm_key"], d["kinetic_spec"]["kind"]): d.get("transport_provenance") for d in defs}
        for fr in fitted:
            pv = prov_by_key.get((fr["rpm_key"], fr["kinetic_spec"]["kind"]))
            if pv is not None:
                fr["transport_provenance"] = pv
        return fitted

    # Candidate pool: re-score previous beam with newly refitted rates + 4 diverse OMP proposals
    proposals: list[list[dict[str, Any]]] = []
    for pb in prev_beam:
        refit_pb, _ = _fit_rxn_subset_joint(pb["rxns"], F_obs, sp_to_idx, tpack, budget=broker.budget)
        if refit_pb:
            prov_map = {(d["rpm_key"], d["kinetic_spec"]["kind"]): d.get("transport_provenance") for d in pb["rxns"]}
            for fr in refit_pb:
                if prov_map.get((fr["rpm_key"], fr["kinetic_spec"]["kind"])) is not None:
                    fr["transport_provenance"] = prov_map[(fr["rpm_key"], fr["kinetic_spec"]["kind"])]
            proposals.append(refit_pb)

    proposals.append(_omp_strategy(use_integral_only=False, prefer_conservative=False, prefer_donor=False))
    proposals.append(_omp_strategy(use_integral_only=True, prefer_conservative=False, prefer_donor=False))
    proposals.append(_omp_strategy(use_integral_only=False, prefer_conservative=True, prefer_donor=False))
    if donor_instantiations:
        proposals.append(_omp_strategy(use_integral_only=False, prefer_conservative=False, prefer_donor=True))

    # Also test 1-reaction backward prune on proposal 0
    if len(proposals) > 0 and len(proposals[0]) >= 3:
        base_p0 = proposals[0]
        # Drop lowest-weight reaction as a parsimonious alternative
        min_i = int(np.argmin([r["rate"] for r in base_p0]))
        pruned_defs = [r for k, r in enumerate(base_p0) if k != min_i]
        refit_pr, _ = _fit_rxn_subset_joint(pruned_defs, F_obs, sp_to_idx, tpack, budget=broker.budget)
        if refit_pr:
            proposals.append(refit_pr)

    beam: list[dict[str, Any]] = []
    seen_sk: set = set()
    for prop in proposals:
        if not prop or broker.budget.exhausted():
            continue
        ent = _evaluate_candidate_on_admitted(broker, prop)
        if ent is not None and ent["struct_key"] not in seen_sk:
            seen_sk.add(ent["struct_key"])
            beam.append(ent)

    beam.sort(key=lambda x: x["score"])
    beam = beam[:4]
    if not beam and prev_beam:
        beam = list(prev_beam)

    # LIVE T- CERTIFICATE CLOSED-LOOP RESCUE ON TOP BEAM DRAFT!
    rescues_attempted = 0
    rescues_improved = 0
    rescue_minimality_labels: list[str] = []
    live_witness_changed_proposal = False

    if beam and not broker.budget.exhausted():
        top = beam[0]
        c_cons, c_caus = _certify_candidate_live(broker, top["xml"])
        if c_cons["refuted"] or c_caus["refuted"]:
            top_rpm = {r["rpm_key"] for r in top["rxns"]}
            # Compute current residual for ranking rescue edits
            top_cols = []
            for r in top["rxns"]:
                rc = reaction_to_joint_column(r, F_obs, sp_to_idx, tpack)
                if rc is not None:
                    top_cols.append(rc[0])
            if top_cols:
                A_top = np.column_stack(top_cols)
                w_top, _ = nnls(A_top, y_joint)
                cur_res = y_joint - A_top @ w_top
            else:
                cur_res = y_joint.copy()

            # Build targeted rescue bundles:
            # (a) Conservation breakers (coexisting alongside existing orthogonal reactions!)
            rescue_bundles: list[list[dict[str, Any]]] = []
            cons_breakers: list[tuple[float, dict[str, Any]]] = []
            if c_cons["refuted"]:
                for j, cd in enumerate(valid_cands):
                    if cd["rpm_key"] in top_rpm:
                        continue
                    # Check if `cd` breaks at least one violated conservation invariant
                    breaks_any = False
                    for v in c_cons["violated_invariants"]:
                        sup_w = dict(zip(v["support_species"], v["weights"]))
                        dot = sum(sup_w.get(sp, 0.0) for sp in cd["products"]) - sum(sup_w.get(sp, 0.0) for sp in cd["reactants"])
                        if abs(dot) > 1e-12:
                            breaks_any = True
                            break
                    if breaks_any:
                        corr = float(np.dot(col_vecs[j], cur_res))
                        cons_breakers.append((corr, cd))
                cons_breakers.sort(key=lambda x: -x[0])
                for _, cd in cons_breakers[:3]:
                    rescue_bundles.append([cd])
                # 2-edit conservation/subspace bundle for multi-invariant leaks
                if len(cons_breakers) >= 2:
                    b2 = [cons_breakers[0][1], cons_breakers[1][1]]
                    if b2[0]["rpm_key"] != b2[1]["rpm_key"]:
                        rescue_bundles.append(b2)

            # (b) Direct 1-edge AND 2-edge chained causal-cone rescues (`u -> w -> v`)!
            if c_caus["refuted"]:
                mp0 = c_caus["missing_causal_paths"][0]
                u_src, v_dst = mp0["perturbed_source"], mp0["affected_target"]
                direct_hits: list[tuple[float, dict[str, Any]]] = []
                out_from_u: list[tuple[float, dict[str, Any], set[str]]] = []
                in_to_v: list[tuple[float, dict[str, Any], set[str]]] = []
                for j, cd in enumerate(valid_cands):
                    if cd["rpm_key"] in top_rpm:
                        continue
                    r_in = set(cd["reactants"]) | set(cd["modifiers"])
                    r_out = set(cd["reactants"]) | set(cd["products"])
                    corr = float(np.dot(col_vecs[j], cur_res))
                    if u_src in r_in and v_dst in r_out:
                        direct_hits.append((corr, cd))
                    elif u_src in r_in and (r_out - {u_src}):
                        out_from_u.append((corr, cd, r_out - {u_src}))
                    elif v_dst in r_out and (r_in - {v_dst}):
                        in_to_v.append((corr, cd, r_in - {v_dst}))
                direct_hits.sort(key=lambda x: -x[0])
                for _, cd in direct_hits[:3]:
                    rescue_bundles.append([cd])
                # 2-edge chained rescue `u -> w` + `w -> v`!
                out_from_u.sort(key=lambda x: -x[0])
                in_to_v.sort(key=lambda x: -x[0])
                added_2edge = 0
                for _, cd1, mids1 in out_from_u[:4]:
                    for _, cd2, mids2 in in_to_v[:4]:
                        if cd1["rpm_key"] != cd2["rpm_key"] and (mids1 & mids2):
                            rescue_bundles.append([cd1, cd2])
                            added_2edge += 1
                            if added_2edge >= 2:
                                break
                    if added_2edge >= 2:
                        break
                # Joint conservation + causal rescue bundle if BOTH certificates fired!
                if cons_breakers and direct_hits:
                    for _, cb_cand in cons_breakers[:2]:
                        if cb_cand["rpm_key"] != direct_hits[0][1]["rpm_key"]:
                            rescue_bundles.append([cb_cand, direct_hits[0][1]])

            # Filter rescue bundles through `check_edit_bundle_against_witnesses` (joint subspace + union reachability!)
            for bundle in rescue_bundles[:6]:
                if broker.budget.exhausted():
                    break
                chk = check_edit_bundle_against_witnesses(
                    top["xml"], bundle, c_cons, c_caus, observed_trajs=broker.observations
                )
                # Admit bundle ONLY if it strictly reduces unsatisfied witnesses AND obeys the joint
                # nonnegative integrated-flux cone whenever conservation witnesses were refuted!
                prev_unsat = len(c_cons["violated_invariants"]) + len(c_caus["missing_causal_paths"])
                new_unsat = chk["unsatisfied_conservation_count"] + chk["unsatisfied_causal_count"]
                if new_unsat >= prev_unsat:
                    continue
                if c_cons["refuted"] and chk["subspace_status"] == "violated":
                    continue
                rescues_attempted += 1
                if chk["feasible"]:
                    lbl = classify_repair_minimality(top["xml"], bundle, c_cons, c_caus, observed_trajs=broker.observations)
                    rescue_minimality_labels.append(lbl)

                # Test BOTH adding bundle alongside existing reactions (preserving orthogonal reactions!)
                # AND replacing the lowest-rate reaction if already at `max_rxns`!
                combined_defs = list(top["rxns"]) + list(bundle)
                if len(combined_defs) > max_rxns and len(top["rxns"]) >= 2:
                    min_i = int(np.argmin([r["rate"] for r in top["rxns"]]))
                    combined_defs = [r for k, r in enumerate(top["rxns"]) if k != min_i] + list(bundle)

                refit_comb, _ = _fit_rxn_subset_joint(combined_defs, F_obs, sp_to_idx, tpack, budget=broker.budget)
                if not refit_comb:
                    continue
                prov_map = {(d["rpm_key"], d["kinetic_spec"]["kind"]): d.get("transport_provenance") for d in combined_defs}
                for fr in refit_comb:
                    if prov_map.get((fr["rpm_key"], fr["kinetic_spec"]["kind"])) is not None:
                        fr["transport_provenance"] = prov_map[(fr["rpm_key"], fr["kinetic_spec"]["kind"])]

                ent_r = _evaluate_candidate_on_admitted(broker, refit_comb)
                if ent_r is None:
                    continue
                # Score rescue favorably when it clears live hard T- violations without hurting train fit
                r_cons, r_caus = _certify_candidate_live(broker, ent_r["xml"])
                r_unsat = len(r_cons["violated_invariants"]) + len(r_caus["missing_causal_paths"])
                if r_unsat < prev_unsat or ent_r["train_smape"] < top["train_smape"]:
                    if ent_r["train_smape"] <= top["train_smape"] + 0.025:
                        live_witness_changed_proposal = True
                        if ent_r["train_smape"] < top["train_smape"] or r_unsat < prev_unsat:
                            rescues_improved += 1
                        if ent_r["struct_key"] not in seen_sk:
                            seen_sk.add(ent_r["struct_key"])
                            # Small structural bonus for passing hard T- witnesses cleanly
                            ent_r["score"] = ent_r["train_smape"] + 0.004 * len(ent_r["rxns"]) + 0.015 * r_unsat
                            beam.append(ent_r)

    # Re-sort beam with mild T- penalty on unresolved live violations
    for ent in beam:
        if "tminus_unsat" not in ent:
            ec, eg = _certify_candidate_live(broker, ent["xml"])
            ent["tminus_unsat"] = len(ec["violated_invariants"]) + len(eg["missing_causal_paths"])
            ent["score"] = ent["train_smape"] + 0.004 * len(ent["rxns"]) + 0.015 * ent["tminus_unsat"]
    beam.sort(key=lambda x: x["score"])
    beam = beam[:4]
    if not beam and prev_beam:
        beam = list(prev_beam)

    donor_retained = 0
    retained_templates: list[str] = []
    if beam:
        for rx in beam[0]["rxns"]:
            pv = rx.get("transport_provenance")
            if pv is not None:
                donor_retained += 1
                retained_templates.append(pv["template_hash"])

    return beam, {
        "tminus_rescues_attempted": rescues_attempted,
        "tminus_rescues_improved": rescues_improved,
        "live_witness_changed_proposal": live_witness_changed_proposal,
        "rescue_minimality_labels": rescue_minimality_labels,
        "donor_tried": donor_tried_count,
        "donor_retained": donor_retained,
        "retained_template_hashes": sorted(set(retained_templates)),
    }


# ---------------------------------------------------------------------------
# 3. Classical_SINDy_Tminus (Closed-Loop Certificate-Guided Classical Solver)
# ---------------------------------------------------------------------------

def run_classical_sindy_tminus(broker: ExperimentBroker) -> dict[str, Any]:
    """
    Closed-loop classical repair search under exact frozen `B_pert = 2` & `NumericalBudget`:
      - Weak/integral + derivative targets, multi-strategy beam search, live fail-closed T-
        conservation + joint subspace + 1/2-edge causal-cone rescues, adaptive disagreement probes,
        and strictly training-admitted nonlinear ODE polishing!
    """
    base = broker.get_baseline()
    if broker.budget.exhausted():
        return {
            "pred_xml": None,
            "num_added": 0,
            "train_smape": 1.0,
            "polished_admitted": False,
            "budget": broker.budget.receipt(),
            "probe_log": list(broker.probe_log),
            "diagnostics": {
                "tminus_rescues_attempted": 0,
                "tminus_rescues_improved": 0,
                "live_witness_changed_proposal": False,
            },
        }
    info = parse_sbml_structure(broker.partial_xml)
    F_obs = [s for s in info["pure_reaction_species"] if s in base["amount"] and s in base["conc"]]
    if not F_obs:
        broker.lock_submission(broker.partial_xml)
        return {"pred_xml": broker.partial_xml, "num_added": 0, "train_smape": 1.0, "polished_admitted": False, "budget": broker.budget.receipt(), "probe_log": list(broker.probe_log), "diagnostics": {}}

    beam: list[dict[str, Any]] = []
    tot_resc_att, tot_resc_imp = 0, 0
    any_witness_change = False

    # Slot 0 (baseline) -> propose beam + choose Probe 1 -> Slot 1 -> choose Probe 2 -> Slot 2 -> polish & lock!
    for round_i in range(broker.budget.max_perts + 1):
        beam, diag = _generate_closed_loop_beam_and_rescues(
            broker, F_obs, info["species_has_only_sub"], info["rpm_set"], beam, donor_instantiations=None
        )
        tot_resc_att += diag["tminus_rescues_attempted"]
        tot_resc_imp += diag["tminus_rescues_improved"]
        any_witness_change = any_witness_change or diag["live_witness_changed_proposal"]

        if round_i < broker.budget.max_perts:
            act, note = _select_active_probe(broker, beam, robust_quantile=False)
            broker.request_perturbation(act["condition_id"], prospective_note=note)

    # Training-admitted ODE polishing on top 2 finalists
    polished_any = False
    if beam:
        new_beam = []
        for idx_b, ent in enumerate(beam):
            if idx_b < 2:
                pol_ent, improved = _polish_candidate_training_admitted(broker, ent, max_nfev=16)
                polished_any = polished_any or improved
                new_beam.append(pol_ent)
            else:
                new_beam.append(ent)
        new_beam.sort(key=lambda x: x["score"])
        beam = new_beam

    if not beam and broker.budget.exhausted():
        return {
            "pred_xml": None,
            "num_added": 0,
            "train_smape": 1.0,
            "polished_admitted": False,
            "budget": broker.budget.receipt(),
            "probe_log": list(broker.probe_log),
            "diagnostics": {
                "tminus_rescues_attempted": tot_resc_att,
                "tminus_rescues_improved": tot_resc_imp,
                "live_witness_changed_proposal": any_witness_change,
            },
        }
    final_xml = beam[0]["xml"] if beam else broker.partial_xml
    final_added = len(beam[0]["rxns"]) if beam else 0
    broker.lock_submission(final_xml)
    return {
        "pred_xml": final_xml,
        "num_added": final_added,
        "train_smape": round(beam[0]["train_smape"], 6) if beam else 1.0,
        "polished_admitted": polished_any,
        "budget": broker.budget.receipt(),
        "probe_log": list(broker.probe_log),
        "diagnostics": {
            "tminus_rescues_attempted": tot_resc_att,
            "tminus_rescues_improved": tot_resc_imp,
            "live_witness_changed_proposal": any_witness_change,
        },
    }


# ---------------------------------------------------------------------------
# 4. Zero_Token_Full_Twin (Full Hegel v2 Executable Pipeline, Deterministic Proposer)
# ---------------------------------------------------------------------------

def run_zero_token_full_twin(
    broker: ExperimentBroker,
    donor_bank: dict[str, Any],
    recipient_family: str,
) -> dict[str, Any]:
    """
    Exact executable twin of `Hegel_v2_Full` replacing LLM proposal/ranking calls with deterministic
    beam selection:
      - Out-of-family T+ typed donor bank instantiation (`donor_family != recipient_family`) with fresh
        recipient-fitted parameters and explicit provenance logging!
      - Live fail-closed T- hard certificates + joint subspace/union-reachability rescues!
      - Robust lower-quantile (25th-pct across plausible parameter fits) active distinguishing probes!
      - Training-admitted nonlinear ODE polishing!
    """
    base = broker.get_baseline()
    if broker.budget.exhausted():
        return {
            "pred_xml": None,
            "num_added": 0,
            "train_smape": 1.0,
            "polished_admitted": False,
            "budget": broker.budget.receipt(),
            "probe_log": list(broker.probe_log),
            "diagnostics": {
                "donor_bank_sha256": donor_bank["bank_sha256"],
                "same_family_excluded": True,
                "donor_instantiations_tried": 0,
                "donor_instantiations_retained": 0,
                "retained_template_hashes": [],
                "tminus_rescues_attempted": 0,
                "tminus_rescues_improved": 0,
                "live_witness_changed_proposal": False,
            },
        }
    info = parse_sbml_structure(broker.partial_xml)
    F_obs = [s for s in info["pure_reaction_species"] if s in base["amount"] and s in base["conc"]]
    if not F_obs:
        broker.lock_submission(broker.partial_xml)
        return {"pred_xml": broker.partial_xml, "num_added": 0, "train_smape": 1.0, "polished_admitted": False, "budget": broker.budget.receipt(), "probe_log": list(broker.probe_log), "diagnostics": {"donor_bank_sha256": donor_bank["bank_sha256"], "same_family_excluded": True}}

    beam: list[dict[str, Any]] = []
    tot_resc_att, tot_resc_imp = 0, 0
    any_witness_change = False
    last_donor_tried = 0
    last_donor_retained = 0
    last_templates: list[str] = []

    for round_i in range(broker.budget.max_perts + 1):
        tpack_tmp = build_weak_integral_and_deriv_targets(broker.partial_xml, F_obs, info["species_has_only_sub"], broker.observations)
        donor_insts = instantiate_morphisms_for_recipient(
            donor_bank,
            recipient_family=recipient_family,
            recipient_info=info,
            F_obs=F_obs,
            X_kin=tpack_tmp["X_kin"],
            existing_rpm=info["rpm_set"],
            max_instantiations=160,
        )
        beam, diag = _generate_closed_loop_beam_and_rescues(
            broker, F_obs, info["species_has_only_sub"], info["rpm_set"], beam, donor_instantiations=donor_insts
        )
        tot_resc_att += diag["tminus_rescues_attempted"]
        tot_resc_imp += diag["tminus_rescues_improved"]
        any_witness_change = any_witness_change or diag["live_witness_changed_proposal"]
        last_donor_tried = max(last_donor_tried, diag["donor_tried"])
        last_donor_retained = diag["donor_retained"]
        last_templates = diag["retained_template_hashes"]

        if round_i < broker.budget.max_perts:
            act, note = _select_active_probe(broker, beam, robust_quantile=True)
            broker.request_perturbation(act["condition_id"], prospective_note=note)

    # Training-admitted ODE polishing on top 2 finalists
    polished_any = False
    if beam:
        new_beam = []
        for idx_b, ent in enumerate(beam):
            if idx_b < 2:
                pol_ent, improved = _polish_candidate_training_admitted(broker, ent, max_nfev=16)
                polished_any = polished_any or improved
                new_beam.append(pol_ent)
            else:
                new_beam.append(ent)
        new_beam.sort(key=lambda x: x["score"])
        beam = new_beam
        last_donor_retained = sum(1 for rx in beam[0]["rxns"] if rx.get("transport_provenance") is not None)
        last_templates = sorted({rx["transport_provenance"]["template_hash"] for rx in beam[0]["rxns"] if rx.get("transport_provenance") is not None})

    if not beam and broker.budget.exhausted():
        return {
            "pred_xml": None,
            "num_added": 0,
            "train_smape": 1.0,
            "polished_admitted": False,
            "budget": broker.budget.receipt(),
            "probe_log": list(broker.probe_log),
            "diagnostics": {
                "donor_bank_sha256": donor_bank["bank_sha256"],
                "same_family_excluded": True,
                "donor_instantiations_tried": last_donor_tried,
                "donor_instantiations_retained": 0,
                "retained_template_hashes": [],
                "tminus_rescues_attempted": tot_resc_att,
                "tminus_rescues_improved": tot_resc_imp,
                "live_witness_changed_proposal": any_witness_change,
            },
        }
    final_xml = beam[0]["xml"] if beam else broker.partial_xml
    final_added = len(beam[0]["rxns"]) if beam else 0
    broker.lock_submission(final_xml)
    return {
        "pred_xml": final_xml,
        "num_added": final_added,
        "train_smape": round(beam[0]["train_smape"], 6) if beam else 1.0,
        "polished_admitted": polished_any,
        "budget": broker.budget.receipt(),
        "probe_log": list(broker.probe_log),
        "diagnostics": {
            "donor_bank_sha256": donor_bank["bank_sha256"],
            "same_family_excluded": True,
            "donor_instantiations_tried": last_donor_tried,
            "donor_instantiations_retained": last_donor_retained,
            "retained_template_hashes": last_templates,
            "tminus_rescues_attempted": tot_resc_att,
            "tminus_rescues_improved": tot_resc_imp,
            "live_witness_changed_proposal": any_witness_change,
        },
    }


# ---------------------------------------------------------------------------
# 5. Clock 5-12 Shared Hard-T- Helpers & Engine-Matched `v2_hard` Comparators
# ---------------------------------------------------------------------------

def certify_candidate_hard_live(broker: ExperimentBroker, cand_xml: str) -> dict[str, Any]:
    """
    Fail-closed (`require_jitter=True`) live hard T- eligibility verifier across ALL currently
    purchased broker conditions (`StoichiometricConservationCliff` + `PerturbationCausalConeCliff`).
    Shared identically between `Hegel_v2_Full`, `Hegel_v2_NoTplus_NoActive`, and `*_v2_hard` controls.
    """
    if not broker.observations:
        broker.get_baseline()
    try:
        c_cons, c_caus = _certify_candidate_live(broker, cand_xml)
    except Exception as exc:
        return {
            "eligible": False,
            "cons_cert": {"refuted": True, "violated_invariants": [], "error": str(exc)[:120]},
            "causal_cert": {"refuted": False, "missing_causal_paths": []},
            "unresolved_cons": 1,
            "unresolved_causal": 0,
            "total_unresolved": 1,
        }
    unresolved_cons = int(len(c_cons.get("violated_invariants", [])))
    unresolved_causal = int(len(c_caus.get("missing_causal_paths", [])))
    eligible = (not bool(c_cons.get("refuted", False))) and (not bool(c_caus.get("refuted", False)))
    return {
        "eligible": eligible,
        "cons_cert": c_cons,
        "causal_cert": c_caus,
        "unresolved_cons": unresolved_cons,
        "unresolved_causal": unresolved_causal,
        "total_unresolved": unresolved_cons + unresolved_causal,
    }


def _infer_added_param_ids(partial_xml: str, cand_xml: str) -> list[str]:
    try:
        p_doc = libsbml.readSBMLFromString(partial_xml)
        c_doc = libsbml.readSBMLFromString(cand_xml)
        pm = p_doc.getModel() if p_doc is not None else None
        cm = c_doc.getModel() if c_doc is not None else None
        if pm is None or cm is None:
            return []
        p_ids = {pm.getParameter(i).getId() for i in range(pm.getNumParameters())}
        return [
            cm.getParameter(i).getId()
            for i in range(cm.getNumParameters())
            if cm.getParameter(i).getId() not in p_ids
        ]
    except Exception:
        return []


def select_active_probe_prospective(
    broker: ExperimentBroker,
    finalists: list[dict[str, Any]],
    robust_quantile: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Frozen active distinguishing perturbation selector shared across `Hegel_v2_Full`,
    `Hegel_v2_NoTminus`, `Static_Indexed_Union`, and `*_v2_hard` controls:
      - Keeps executable kinetic alternatives with identical RMS signatures distinguishable
        via `canonical_structure_hash(xml)`.
      - Prospects up to 4 structurally distinct finalists across the first 10 available legal actions
        and `{0.85, 1.0, 1.15}` rate-scale ensembles (`robust_quantile=True` -> 25th percentile).
      - Logs `implicated_pair`, `implicated_pair_predictions`, `predicted_sep`, `allowance`,
        `n_finalists`, `above_allowance`, and `policy` BEFORE purchase!
    """
    if not broker.observations:
        broker.get_baseline()
    purchased = {o["condition_id"] for o in broker.observations}
    avail = [a for a in broker.action_menu if a["condition_id"] not in purchased]
    if not avail:
        return broker.action_menu[0], {
            "policy": "fallback_exhausted",
            "implicated_pair": None,
            "predicted_sep": 0.0,
            "allowance": 0.01,
            "n_finalists": 0,
            "above_allowance": False,
        }

    base = broker.observations[0]
    fids = base["floating_species"]
    sp_scales = {s: max(float(np.max(np.abs(base["conc"][s]))), 1e-4) for s in fids}
    base_jit = broker.jitter_by_cid.get("baseline", {})
    jit_vals = [
        20.0 * float(base_jit.get(s, 0.0)) / sp_scales[s]
        for s in fids
        if np.isfinite(float(base_jit.get(s, 0.0)))
    ]
    num_floor = max(0.01, float(np.mean(jit_vals))) if jit_vals else 0.01

    def _entry_rank_score(e: dict[str, Any]) -> float:
        if "score" in e and e["score"] is not None:
            return float(e["score"])
        return float(e.get("train_smape", 0.0))

    dedup_finalists: list[dict[str, Any]] = []
    finalist_keys: list[str] = []
    seen_exec_hash: set[str] = set()
    for e in sorted(finalists, key=_entry_rank_score):
        xml = e.get("xml") or e.get("cand_xml") or e.get("sbml_xml")
        if not isinstance(xml, str) or not xml:
            continue
        exec_h = str(e.get("exec_struct_hash") or canonical_structure_hash(xml))
        if exec_h in seen_exec_hash:
            continue
        seen_exec_hash.add(exec_h)
        fkey = str(e.get("candidate_id") or e.get("finalist_id") or exec_h)
        pids = e.get("added_pids") if e.get("added_pids") is not None else e.get("param_ids")
        if pids is None:
            pids = _infer_added_param_ids(broker.partial_xml, xml)
        dedup_finalists.append({"xml": xml, "added_pids": list(pids), "exec_struct_hash": exec_h})
        finalist_keys.append(fkey)
        if len(dedup_finalists) == 4:
            break

    pre_fallback = _pick_precommitted_probes(avail, k=1)[0]
    if len(dedup_finalists) < 2 or broker.budget.forward_sims + 40 > broker.budget.max_forward_sims:
        return pre_fallback, {
            "policy": "precommitted_lt2_finalists",
            "implicated_pair": None,
            "predicted_sep": 0.0,
            "allowance": round(num_floor, 6),
            "n_finalists": len(dedup_finalists),
            "above_allowance": False,
        }

    cand_acts = avail[:10]
    factors = (0.85, 1.0, 1.15) if robust_quantile else (1.0,)

    ens_xmls: list[list[str]] = []
    for f_ent in dedup_finalists:
        f_list: list[str] = []
        for fac in factors:
            if abs(fac - 1.0) < 1e-9:
                f_list.append(f_ent["xml"])
            else:
                sx = _scale_xml_rates(f_ent["xml"], f_ent["added_pids"], fac)
                if sx is not None:
                    f_list.append(sx)
        ens_xmls.append(f_list if f_list else [f_ent["xml"]])

    best_act: dict[str, Any] | None = None
    best_sep = -1.0
    best_pair_keys: list[str] | None = None
    best_pair_preds: dict[str, Any] | None = None

    for act in cand_acts:
        if broker.budget.exhausted():
            break
        pred_records: list[tuple[int, list[np.ndarray], dict[str, np.ndarray]]] = []
        for f_idx, f_list in enumerate(ens_xmls):
            mats_f: list[np.ndarray] = []
            nominal_conc: dict[str, np.ndarray] | None = None
            for v_idx, xml_var in enumerate(f_list):
                sim = broker.simulate_candidate(xml_var, overrides=act["overrides"], max_points=31)
                if sim is not None:
                    mat = np.column_stack([sim["conc"][s] / sp_scales[s] for s in fids])
                    mats_f.append(mat)
                    if nominal_conc is None or (robust_quantile and v_idx == 1):
                        nominal_conc = sim["conc"]
            if mats_f and nominal_conc is not None:
                pred_records.append((f_idx, mats_f, nominal_conc))
        if len(pred_records) < 2:
            continue

        act_best_sep = -1.0
        act_best_pair: tuple[int, int] | None = None
        act_best_concs: tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None = None
        for idx_a in range(len(pred_records)):
            fi, mats_i, conc_i = pred_records[idx_a]
            for idx_b in range(idx_a + 1, len(pred_records)):
                fj, mats_j, conc_j = pred_records[idx_b]
                cross_dists = [
                    float(np.mean(np.abs(mi - mj)))
                    for mi in mats_i
                    for mj in mats_j
                    if mi.shape == mj.shape
                ]
                if not cross_dists:
                    continue
                sep_ij = float(np.quantile(cross_dists, 0.25)) if robust_quantile else float(np.mean(cross_dists))
                if sep_ij > act_best_sep:
                    act_best_sep = sep_ij
                    act_best_pair = (fi, fj)
                    act_best_concs = (conc_i, conc_j)

        if act_best_pair is not None and act_best_sep > best_sep:
            best_sep = act_best_sep
            best_act = act
            fi_b, fj_b = act_best_pair
            best_pair_keys = [finalist_keys[fi_b], finalist_keys[fj_b]]
            if act_best_concs is not None:
                ca, cb = act_best_concs
                best_pair_preds = {
                    "condition_id": act["condition_id"],
                    "finalist_a_mean_conc": {s: round(float(np.mean(ca[s])), 6) for s in fids if s in ca},
                    "finalist_b_mean_conc": {s: round(float(np.mean(cb[s])), 6) for s in fids if s in cb},
                    "finalist_a_end_conc": {s: round(float(ca[s][-1]), 6) for s in fids if s in ca},
                    "finalist_b_end_conc": {s: round(float(cb[s][-1]), 6) for s in fids if s in cb},
                }

    if best_act is None or best_sep <= num_floor:
        return pre_fallback, {
            "policy": "precommitted_below_allowance",
            "implicated_pair": None,
            "predicted_sep": round(max(0.0, best_sep), 6),
            "allowance": round(num_floor, 6),
            "n_finalists": len(dedup_finalists),
            "above_allowance": False,
        }

    return best_act, {
        "policy": "robust_lower_quantile_disagreement" if robust_quantile else "point_disagreement",
        "implicated_pair": best_pair_keys,
        "implicated_pair_predictions": best_pair_preds,
        "predicted_sep": round(best_sep, 6),
        "allowance": round(num_floor, 6),
        "n_finalists": len(dedup_finalists),
        "above_allowance": True,
    }


def _polish_candidate_hard_admitted(
    broker: ExperimentBroker,
    entry: dict[str, Any],
    max_nfev: int = 16,
) -> tuple[dict[str, Any], bool]:
    """
    Training-admitted nonlinear ODE parameter polishing WITH mandatory post-polish scaffold
    re-validation AND live hard-T- re-certification against ALL purchased broker conditions!
    If polishing introduces ANY hard T- violation or validator failure, the polish is REJECTED.
    """
    pol_ent, improved = _polish_candidate_training_admitted(broker, entry, max_nfev=max_nfev)
    if not improved:
        return entry, False
    ok_v, _ = validate_candidate_against_scaffold(broker.partial_xml, pol_ent["xml"])
    if not ok_v:
        return entry, False
    post_cert = certify_candidate_hard_live(broker, pol_ent["xml"])
    if not post_cert["eligible"]:
        return entry, False
    out_ent = dict(pol_ent)
    out_ent["score"] = float(out_ent["train_smape"]) + 0.004 * len(out_ent.get("rxns", []))
    out_ent["hard_cert"] = post_cert
    out_ent["eligible"] = True
    out_ent["exec_struct_hash"] = canonical_structure_hash(out_ent["xml"])
    return out_ent, True


def polish_and_select_hard_eligible_winner(
    broker: ExperimentBroker,
    candidates: list[dict[str, Any]],
    max_polish: int = 2,
    max_nfev: int = 16,
    polish_refuted_too: bool = False,
) -> dict[str, Any]:
    """
    Post-fit, post-polish hard-T- terminal selection gate:
      - Ranks strictly by `train_smape + 0.004 * len(rxns)` (ZERO finite `0.015 * tminus_unsat` penalty!).
      - Re-validates and re-certifies EVERY candidate (both pre- and post-polish) against ALL purchased
        broker conditions via `certify_candidate_hard_live`.
      - Even if a refuted candidate fits better before AND after polishing, it is strictly excluded from
        `eligible_finalists` and CANNOT win or lock!
    """
    if not broker.observations:
        broker.get_baseline()

    eligible_pre: list[dict[str, Any]] = []
    refuted_pre: list[dict[str, Any]] = []
    for raw_c in candidates:
        xml = raw_c.get("xml")
        if not isinstance(xml, str) or not xml:
            continue
        ok_v, _ = validate_candidate_against_scaffold(broker.partial_xml, xml)
        if not ok_v:
            continue
        cert = certify_candidate_hard_live(broker, xml)
        c_copy = dict(raw_c)
        rxns = c_copy.get("rxns", [])
        if "added_pids" not in c_copy:
            c_copy["added_pids"] = _infer_added_param_ids(broker.partial_xml, xml)
        if "train_smape" not in c_copy:
            smapes = []
            sim_ok = True
            for obs in broker.observations:
                n_p = min(len(obs["time"]), 51)
                sim = broker.simulate_candidate(xml, overrides=obs["overrides"] or None, max_points=n_p)
                if sim is None:
                    sim_ok = False
                    break
                obs_interp = {sid: np.interp(sim["time"], obs["time"], obs["conc"][sid]) for sid in obs["floating_species"]}
                smapes.append(compute_trajectory_smape(obs_interp, sim["conc"]))
            if not sim_ok:
                continue
            c_copy["train_smape"] = float(np.mean(smapes)) if smapes else 1.0
            c_copy["train_smapes"] = smapes
        c_copy["score"] = float(c_copy["train_smape"]) + 0.004 * len(rxns)
        c_copy["hard_cert"] = cert
        c_copy["eligible"] = cert["eligible"]
        c_copy["exec_struct_hash"] = canonical_structure_hash(xml)
        if cert["eligible"]:
            eligible_pre.append(c_copy)
        else:
            refuted_pre.append(c_copy)

    eligible_pre.sort(key=lambda x: x["score"])
    refuted_pre.sort(key=lambda x: x["score"])

    polished_any = False
    eligible_post: list[dict[str, Any]] = []
    for idx_e, ent in enumerate(eligible_pre):
        if idx_e < max_polish:
            pol_ent, imp = _polish_candidate_hard_admitted(broker, ent, max_nfev=max_nfev)
            polished_any = polished_any or imp
            # Final post-polish re-certification guard before admitting to terminal pool
            re_ok, _ = validate_candidate_against_scaffold(broker.partial_xml, pol_ent["xml"])
            re_cert = certify_candidate_hard_live(broker, pol_ent["xml"]) if re_ok else {"eligible": False}
            if re_ok and re_cert["eligible"]:
                pol_ent["hard_cert"] = re_cert
                pol_ent["eligible"] = True
                eligible_post.append(pol_ent)
            elif ent["eligible"]:
                eligible_post.append(ent)
        else:
            eligible_post.append(ent)

    refuted_post: list[dict[str, Any]] = []
    for idx_r, r_ent in enumerate(refuted_pre):
        if polish_refuted_too and idx_r < max_polish:
            pol_r, _ = _polish_candidate_training_admitted(broker, r_ent, max_nfev=max_nfev)
            pol_r = dict(pol_r)
            pol_r["score"] = float(pol_r["train_smape"]) + 0.004 * len(pol_r.get("rxns", []))
            r_ok, _ = validate_candidate_against_scaffold(broker.partial_xml, pol_r["xml"])
            r_cert = certify_candidate_hard_live(broker, pol_r["xml"]) if r_ok else {"eligible": False}
            pol_r["hard_cert"] = r_cert
            pol_r["eligible"] = bool(r_ok and r_cert["eligible"])
            pol_r["exec_struct_hash"] = canonical_structure_hash(pol_r["xml"])
            if pol_r["eligible"]:
                eligible_post.append(pol_r)
            else:
                refuted_post.append(pol_r)
        else:
            refuted_post.append(r_ent)

    eligible_post.sort(key=lambda x: x["score"])
    refuted_post.sort(key=lambda x: x["score"])
    winner = eligible_post[0] if eligible_post else None
    return {
        "winner": winner,
        "eligible_finalists": eligible_post,
        "refuted_candidates": refuted_post,
        "polished_admitted": polished_any,
    }


def _rxn_dictionary_spec_key(cd: dict[str, Any]) -> tuple:
    ks = cd.get("kinetic_spec") or {"kind": "mass_action"}
    return (
        cd["rpm_key"],
        str(ks.get("kind", "mass_action")),
        round(float(ks.get("km_mult", 1.0)), 4),
        tuple(ks.get("num_vars", [])),
        str(ks.get("denom_var", "")),
        str(ks.get("var", "")),
        str(ks.get("r0", "")),
        str(ks.get("mod_var", "")),
    )


def _generate_closed_loop_hard_round(
    broker: ExperimentBroker,
    F_obs: list[str],
    has_only_sub: dict[str, bool],
    existing_rpm: set,
    prev_eligible: list[dict[str, Any]],
    prev_repair_queue: list[dict[str, Any]],
    donor_instantiations: list[dict[str, Any]] | None = None,
    max_rxns: int = 10,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """
    Hard-T- closed-loop round engine for `*_v2_hard` comparators:
      - ZERO finite `0.015 * tminus_unsat` witness penalty in candidate ranking!
      - Separates `repair_queue` (refuted drafts kept as repair parents) from `eligible_finalists`
        (strictly `certify_candidate_hard_live(...)["eligible"] == True`).
      - Uses exact rational weights when testing conservation-breaking rescue candidates.
      - Tracks `also_in_native_dictionary` on donor edits and counterfactual `donor_boost_changed_selection`
        (whether dropping the `1.22` donor correlation boost changes top eligible choice on fixed round observations).
    """
    sp_to_idx = {s: i for i, s in enumerate(F_obs)}
    tpack = build_weak_integral_and_deriv_targets(broker.partial_xml, F_obs, has_only_sub, broker.observations)
    y_joint = tpack["y_joint"]
    y2 = float(np.dot(y_joint, y_joint))
    if y2 < 1e-12 or tpack["X_kin"].shape[0] < 3:
        # Re-certify previous pools on current observations if targets are degenerate
        still_elig = []
        still_rep = []
        for pe in prev_eligible + prev_repair_queue:
            c_res = certify_candidate_hard_live(broker, pe["xml"])
            pe_c = dict(pe, hard_cert=c_res, eligible=c_res["eligible"])
            if c_res["eligible"]:
                still_elig.append(pe_c)
            else:
                still_rep.append(pe_c)
        return still_elig[:4], (still_rep[:2] + still_elig[:2])[:4], {
            "tminus_rescues_attempted": 0,
            "tminus_rescues_improved": 0,
            "live_witness_changed_proposal": False,
            "nonempty_multi_cons_or_missing_path_repair": False,
            "rescue_minimality_labels": [],
            "donor_tried": 0,
            "donor_boost_changed_round": False,
        }

    base_lib = _build_donor_candidate_library(F_obs, tpack["X_kin"], existing_rpm)
    native_spec_keys = {_rxn_dictionary_spec_key(cd) for cd in base_lib}

    full_lib: list[dict[str, Any]] = []
    seen_spec_key: set[tuple] = set()
    donor_tried_count = 0
    if donor_instantiations:
        for d_ed in donor_instantiations:
            sk = _rxn_dictionary_spec_key(d_ed)
            if sk not in seen_spec_key:
                seen_spec_key.add(sk)
                d_copy = dict(d_ed)
                if "transport_provenance" in d_copy and d_copy["transport_provenance"] is not None:
                    pv_copy = dict(d_copy["transport_provenance"])
                    pv_copy["also_in_native_dictionary"] = bool(sk in native_spec_keys)
                    d_copy["transport_provenance"] = pv_copy
                full_lib.append(d_copy)
                donor_tried_count += 1
    for cd in base_lib:
        sk = _rxn_dictionary_spec_key(cd)
        if sk not in seen_spec_key:
            seen_spec_key.add(sk)
            full_lib.append(cd)

    valid_cands: list[dict[str, Any]] = []
    col_vecs: list[np.ndarray] = []
    for cd in full_lib:
        if not broker.budget.charge_support_eval(1):
            break
        res = reaction_to_joint_column(cd, F_obs, sp_to_idx, tpack)
        if res is not None:
            valid_cands.append(cd)
            col_vecs.append(res[0])

    if not valid_cands:
        still_elig = []
        still_rep = []
        seen_h: set[str] = set()
        for pe in prev_eligible + prev_repair_queue:
            eh = pe.get("exec_struct_hash") or canonical_structure_hash(pe["xml"])
            if eh in seen_h:
                continue
            seen_h.add(eh)
            c_res = certify_candidate_hard_live(broker, pe["xml"])
            pe_c = dict(pe, hard_cert=c_res, eligible=c_res["eligible"], exec_struct_hash=eh)
            if c_res["eligible"]:
                still_elig.append(pe_c)
            else:
                still_rep.append(pe_c)
        still_elig.sort(key=lambda x: x["score"])
        still_rep.sort(key=lambda x: x["score"])
        return still_elig[:4], (still_rep[:2] + still_elig[:2])[:4], {
            "tminus_rescues_attempted": 0,
            "tminus_rescues_improved": 0,
            "live_witness_changed_proposal": False,
            "nonempty_multi_cons_or_missing_path_repair": False,
            "rescue_minimality_labels": [],
            "donor_tried": donor_tried_count,
            "donor_boost_changed_round": False,
        }

    A_joint = np.column_stack(col_vecs)
    n_deriv = tpack["R_deriv"].size

    def _fit_and_preserve_prov(defs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        fitted, _ = _fit_rxn_subset_joint(defs, F_obs, sp_to_idx, tpack, budget=broker.budget)
        prov_by_key = {_rxn_dictionary_spec_key(d): d.get("transport_provenance") for d in defs}
        for fr in fitted:
            pv = prov_by_key.get(_rxn_dictionary_spec_key(fr))
            if pv is None:
                # Fallback lookup by `(rpm_key, kinetic_kind)`
                for d in defs:
                    if (d["rpm_key"], d["kinetic_spec"]["kind"]) == (fr["rpm_key"], fr["kinetic_spec"]["kind"]):
                        pv = d.get("transport_provenance")
                        break
            if pv is not None:
                fr["transport_provenance"] = dict(pv)
        return fitted

    def _omp_strategy(
        use_integral_only: bool = False,
        prefer_conservative: bool = False,
        prefer_donor: bool = False,
        limit_k: int = max_rxns,
    ) -> list[dict[str, Any]]:
        if use_integral_only and n_deriv < A_joint.shape[0]:
            A_use = A_joint[n_deriv:, :]
            y_use = y_joint[n_deriv:]
        else:
            A_use = A_joint
            y_use = y_joint
        y2_u = float(np.dot(y_use, y_use))
        if y2_u < 1e-12:
            return []
        sel: list[int] = []
        used_rpm: set = set()
        cur_res = y_use.copy()
        cur_err2 = y2_u
        for _ in range(limit_k):
            corrs = A_use.T @ cur_res
            for j, cd in enumerate(valid_cands):
                if j in sel or cd["rpm_key"] in used_rpm:
                    corrs[j] = -1.0
                    continue
                if prefer_conservative and len(cd["reactants"]) >= 1 and len(cd["products"]) >= 1:
                    corrs[j] *= 1.18
                if prefer_donor and ("transport_provenance" in cd):
                    corrs[j] *= 1.22
            bj = int(np.argmax(corrs))
            if corrs[bj] <= 1e-9:
                break
            trial = sel + [bj]
            w_t, rn = nnls(A_use[:, trial], y_use)
            ne2 = float(rn ** 2)
            if (cur_err2 - ne2) / max(y2_u, 1e-12) < 0.012:
                break
            sel = trial
            used_rpm.add(valid_cands[bj]["rpm_key"])
            cur_err2 = ne2
            cur_res = y_use - A_use[:, sel] @ w_t
        return _fit_and_preserve_prov([valid_cands[j] for j in sel])

    # Tagged proposals: `(rxn_list, boost_only_flag)`
    tagged_proposals: list[tuple[list[dict[str, Any]], bool]] = []
    seen_parent_hashes: set[str] = set()
    for prev_ent in list(prev_eligible) + list(prev_repair_queue):
        eh = prev_ent.get("exec_struct_hash") or canonical_structure_hash(prev_ent["xml"])
        if eh in seen_parent_hashes:
            continue
        seen_parent_hashes.add(eh)
        refit_pb = _fit_and_preserve_prov(prev_ent["rxns"])
        if refit_pb:
            tagged_proposals.append((refit_pb, bool(prev_ent.get("boost_only", False))))

    p_joint = _omp_strategy(use_integral_only=False, prefer_conservative=False, prefer_donor=False)
    p_int = _omp_strategy(use_integral_only=True, prefer_conservative=False, prefer_donor=False)
    p_cons = _omp_strategy(use_integral_only=False, prefer_conservative=True, prefer_donor=False)
    tagged_proposals.append((p_joint, False))
    tagged_proposals.append((p_int, False))
    tagged_proposals.append((p_cons, False))
    if len(p_joint) >= 3:
        min_i = int(np.argmin([r["rate"] for r in p_joint]))
        pruned_defs = [r for k, r in enumerate(p_joint) if k != min_i]
        refit_pr = _fit_and_preserve_prov(pruned_defs)
        if refit_pr:
            tagged_proposals.append((refit_pr, False))
    if donor_instantiations:
        p_donor = _omp_strategy(use_integral_only=False, prefer_conservative=False, prefer_donor=True)
        tagged_proposals.append((p_donor, True))

    eligible_by_hash: dict[str, dict[str, Any]] = {}
    refuted_by_hash: dict[str, dict[str, Any]] = {}

    def _register_evaluated(ent: dict[str, Any], is_boost_only: bool) -> dict[str, Any]:
        # Pure fit + complexity score (ZERO soft witness penalty!)
        ent["score"] = float(ent["train_smape"]) + 0.004 * len(ent["rxns"])
        cert = certify_candidate_hard_live(broker, ent["xml"])
        ent["hard_cert"] = cert
        ent["eligible"] = cert["eligible"]
        eh = canonical_structure_hash(ent["xml"])
        ent["exec_struct_hash"] = eh
        ent["boost_only"] = bool(is_boost_only)
        target_map = eligible_by_hash if cert["eligible"] else refuted_by_hash
        if eh in target_map:
            existing = target_map[eh]
            merged_boost_only = bool(existing["boost_only"] and is_boost_only)
            if ent["score"] < existing["score"]:
                ent["boost_only"] = merged_boost_only
                target_map[eh] = ent
            else:
                existing["boost_only"] = merged_boost_only
            return target_map[eh]
        target_map[eh] = ent
        return ent

    for prop, b_only in tagged_proposals:
        if not prop or broker.budget.exhausted():
            continue
        ent = _evaluate_candidate_on_admitted(broker, prop)
        if ent is not None:
            _register_evaluated(ent, b_only)

    # Witness-guided repair on top refuted drafts in `repair_queue`!
    rescues_attempted = 0
    rescues_improved = 0
    rescue_minimality_labels: list[str] = []
    live_witness_changed_proposal = False
    nonempty_multi_or_path_repair = False

    refuted_parents = sorted(refuted_by_hash.values(), key=lambda x: x["score"])[:2]
    best_pre_rescue_elig_score = min((e["score"] for e in eligible_by_hash.values()), default=float("inf"))

    for parent_ent in refuted_parents:
        if broker.budget.exhausted():
            break
        c_cons = parent_ent["hard_cert"]["cons_cert"]
        c_caus = parent_ent["hard_cert"]["causal_cert"]
        if not (c_cons.get("refuted") or c_caus.get("refuted")):
            continue
        top_rpm = {r["rpm_key"] for r in parent_ent["rxns"]}
        top_cols = []
        for r in parent_ent["rxns"]:
            rc = reaction_to_joint_column(r, F_obs, sp_to_idx, tpack)
            if rc is not None:
                top_cols.append(rc[0])
        if top_cols:
            A_top = np.column_stack(top_cols)
            w_top, _ = nnls(A_top, y_joint)
            cur_res = y_joint - A_top @ w_top
        else:
            cur_res = y_joint.copy()

        rescue_bundles: list[list[dict[str, Any]]] = []
        cons_breakers: list[tuple[float, dict[str, Any]]] = []
        if c_cons.get("refuted"):
            for j, cd in enumerate(valid_cands):
                if cd["rpm_key"] in top_rpm:
                    continue
                breaks_any = False
                for v in c_cons.get("violated_invariants", []):
                    raw_rw = v.get("rational_weights")
                    if raw_rw is not None and len(raw_rw) == len(v["support_species"]):
                        sup_q = {sp: Fraction(str(rw)) for sp, rw in zip(v["support_species"], raw_rw)}
                    else:
                        sup_q = {
                            sp: Fraction(float(fw)).limit_denominator(10**6)
                            for sp, fw in zip(v["support_species"], v.get("weights", []))
                        }
                    dot_q = sum((sup_q.get(sp, Fraction(0)) for sp in cd["products"]), Fraction(0)) - sum(
                        (sup_q.get(sp, Fraction(0)) for sp in cd["reactants"]), Fraction(0)
                    )
                    if dot_q != 0:
                        breaks_any = True
                        break
                if breaks_any:
                    corr = float(np.dot(col_vecs[j], cur_res))
                    cons_breakers.append((corr, cd))
            cons_breakers.sort(key=lambda x: -x[0])
            for _, cd in cons_breakers[:3]:
                rescue_bundles.append([cd])
            if len(cons_breakers) >= 2:
                b2 = [cons_breakers[0][1], cons_breakers[1][1]]
                if b2[0]["rpm_key"] != b2[1]["rpm_key"]:
                    rescue_bundles.append(b2)

        if c_caus.get("refuted"):
            mp0 = c_caus["missing_causal_paths"][0]
            u_src, v_dst = mp0["perturbed_source"], mp0["affected_target"]
            direct_hits: list[tuple[float, dict[str, Any]]] = []
            out_from_u: list[tuple[float, dict[str, Any], set[str]]] = []
            in_to_v: list[tuple[float, dict[str, Any], set[str]]] = []
            for j, cd in enumerate(valid_cands):
                if cd["rpm_key"] in top_rpm:
                    continue
                r_in = set(cd["reactants"]) | set(cd["modifiers"])
                r_out = set(cd["reactants"]) | set(cd["products"])
                corr = float(np.dot(col_vecs[j], cur_res))
                if u_src in r_in and v_dst in r_out:
                    direct_hits.append((corr, cd))
                elif u_src in r_in and (r_out - {u_src}):
                    out_from_u.append((corr, cd, r_out - {u_src}))
                elif v_dst in r_out and (r_in - {v_dst}):
                    in_to_v.append((corr, cd, r_in - {v_dst}))
            direct_hits.sort(key=lambda x: -x[0])
            for _, cd in direct_hits[:3]:
                rescue_bundles.append([cd])
            out_from_u.sort(key=lambda x: -x[0])
            in_to_v.sort(key=lambda x: -x[0])
            added_2edge = 0
            for _, cd1, mids1 in out_from_u[:4]:
                for _, cd2, mids2 in in_to_v[:4]:
                    if cd1["rpm_key"] != cd2["rpm_key"] and (mids1 & mids2):
                        rescue_bundles.append([cd1, cd2])
                        added_2edge += 1
                        if added_2edge >= 2:
                            break
                if added_2edge >= 2:
                    break
            if cons_breakers and direct_hits:
                for _, cb_cand in cons_breakers[:2]:
                    if cb_cand["rpm_key"] != direct_hits[0][1]["rpm_key"]:
                        rescue_bundles.append([cb_cand, direct_hits[0][1]])

        prev_unsat = int(parent_ent["hard_cert"]["total_unresolved"])
        for bundle in rescue_bundles[:6]:
            if broker.budget.exhausted():
                break
            chk = check_edit_bundle_against_witnesses(
                parent_ent["xml"], bundle, c_cons, c_caus, observed_trajs=broker.observations
            )
            new_unsat = chk["unsatisfied_conservation_count"] + chk["unsatisfied_causal_count"]
            if new_unsat >= prev_unsat:
                continue
            if c_cons.get("refuted") and chk["subspace_status"] == "violated":
                continue
            rescues_attempted += 1
            if chk["feasible"]:
                lbl = classify_repair_minimality(
                    parent_ent["xml"], bundle, c_cons, c_caus, observed_trajs=broker.observations
                )
                rescue_minimality_labels.append(lbl)

            combined_defs = list(parent_ent["rxns"]) + list(bundle)
            if len(combined_defs) > max_rxns and len(parent_ent["rxns"]) >= 2:
                min_i = int(np.argmin([r["rate"] for r in parent_ent["rxns"]]))
                combined_defs = [r for k, r in enumerate(parent_ent["rxns"]) if k != min_i] + list(bundle)

            refit_comb = _fit_and_preserve_prov(combined_defs)
            if not refit_comb:
                continue
            ent_r = _evaluate_candidate_on_admitted(broker, refit_comb)
            if ent_r is None:
                continue
            reg_ent = _register_evaluated(ent_r, bool(parent_ent.get("boost_only", False)))
            r_unsat = int(reg_ent["hard_cert"]["total_unresolved"])
            if reg_ent["eligible"] or r_unsat < prev_unsat:
                rescues_improved += 1
                if reg_ent["eligible"] and reg_ent["score"] <= best_pre_rescue_elig_score:
                    live_witness_changed_proposal = True
                    best_pre_rescue_elig_score = reg_ent["score"]
                    if len(parent_ent["rxns"]) > 0 and (
                        int(c_cons.get("num_multi_species_violations", 0)) > 0
                        or int(c_caus.get("num_missing_causal_paths", 0)) > 0
                    ):
                        nonempty_multi_or_path_repair = True

    all_elig_sorted = sorted(eligible_by_hash.values(), key=lambda x: x["score"])
    eligible_finalists = all_elig_sorted[:4]
    unboosted_elig = [e for e in all_elig_sorted if not e.get("boost_only", False)]
    donor_boost_changed_round = bool(eligible_finalists) and (
        (not unboosted_elig)
        or (eligible_finalists[0]["exec_struct_hash"] != unboosted_elig[0]["exec_struct_hash"])
    )

    refuted_sorted = sorted(refuted_by_hash.values(), key=lambda x: x["score"])
    repair_queue: list[dict[str, Any]] = []
    seen_rq: set[str] = set()
    for cand_rq in refuted_sorted[:2] + eligible_finalists[:2] + refuted_sorted[2:4]:
        eh = cand_rq["exec_struct_hash"]
        if eh not in seen_rq:
            seen_rq.add(eh)
            repair_queue.append(cand_rq)
        if len(repair_queue) == 4:
            break

    return eligible_finalists, repair_queue, {
        "tminus_rescues_attempted": rescues_attempted,
        "tminus_rescues_improved": rescues_improved,
        "live_witness_changed_proposal": live_witness_changed_proposal,
        "nonempty_multi_cons_or_missing_path_repair": nonempty_multi_or_path_repair,
        "rescue_minimality_labels": rescue_minimality_labels,
        "donor_tried": donor_tried_count,
        "donor_boost_changed_round": donor_boost_changed_round,
    }


def run_classical_sindy_tminus_v2_hard(broker: ExperimentBroker) -> dict[str, Any]:
    """
    Engine-matched hard-T- classical closed-loop comparator (`Classical_SINDy_Tminus_v2_hard`):
      - ZERO soft `0.015 * tminus_unsat` penalty in ranking.
      - Explicit separation of `repair_queue` (refuted repair parents) vs `eligible_finalists`.
      - Post-fit, post-polish re-certification against ALL purchased conditions before lock.
      - Explicit write-once abstention (`broker.lock_submission(None)`) if no eligible finalist exists
        (NEVER locks a refuted candidate or falls back to uncertified `partial.xml`!).
    """
    base = broker.get_baseline()
    if broker.budget.exhausted():
        lock_rec = broker.lock_submission(None)
        return {
            "pred_xml": None,
            "abstained": True,
            "abstain_reason": "budget_exhausted",
            "num_added": 0,
            "train_smape": 1.0,
            "polished_admitted": False,
            "lock_receipt": lock_rec,
            "budget": broker.budget.receipt(),
            "probe_log": list(broker.probe_log),
            "diagnostics": {
                "hard_tminus_enforced": True,
                "tminus_rescues_attempted": 0,
                "tminus_rescues_improved": 0,
                "live_witness_changed_proposal": False,
                "nonempty_multi_cons_or_missing_path_repair": False,
                "final_eligible_count": 0,
                "final_repair_queue_count": 0,
            },
        }

    info = parse_sbml_structure(broker.partial_xml)
    F_obs = [s for s in info["pure_reaction_species"] if s in base["amount"] and s in base["conc"]]
    if not F_obs:
        sim_p = broker.simulate_candidate(broker.partial_xml, overrides=None, max_points=51)
        ok_v, _ = validate_candidate_against_scaffold(broker.partial_xml, broker.partial_xml)
        cert_p = certify_candidate_hard_live(broker, broker.partial_xml) if (sim_p is not None and ok_v) else {"eligible": False}
        if sim_p is not None and ok_v and cert_p["eligible"]:
            lock_rec = broker.lock_submission(broker.partial_xml)
            return {
                "pred_xml": broker.partial_xml,
                "abstained": False,
                "num_added": 0,
                "train_smape": 0.0,
                "polished_admitted": False,
                "lock_receipt": lock_rec,
                "budget": broker.budget.receipt(),
                "probe_log": list(broker.probe_log),
                "diagnostics": {"hard_tminus_enforced": True, "final_eligible_count": 1},
            }
        lock_rec = broker.lock_submission(None)
        return {
            "pred_xml": None,
            "abstained": True,
            "abstain_reason": "no_hard_tminus_eligible_finalist",
            "num_added": 0,
            "train_smape": 1.0,
            "polished_admitted": False,
            "lock_receipt": lock_rec,
            "budget": broker.budget.receipt(),
            "probe_log": list(broker.probe_log),
            "diagnostics": {"hard_tminus_enforced": True, "final_eligible_count": 0},
        }

    eligible_finalists: list[dict[str, Any]] = []
    repair_queue: list[dict[str, Any]] = []
    tot_resc_att, tot_resc_imp = 0, 0
    any_witness_change = False
    any_multi_or_path_repair = False
    pending_probe_idx: int | None = None
    prev_top_hash: str | None = None

    for round_i in range(broker.budget.max_perts + 1):
        eligible_finalists, repair_queue, diag = _generate_closed_loop_hard_round(
            broker,
            F_obs,
            info["species_has_only_sub"],
            info["rpm_set"],
            eligible_finalists,
            repair_queue,
            donor_instantiations=None,
        )
        tot_resc_att += diag["tminus_rescues_attempted"]
        tot_resc_imp += diag["tminus_rescues_improved"]
        any_witness_change = any_witness_change or diag["live_witness_changed_proposal"]
        any_multi_or_path_repair = any_multi_or_path_repair or diag["nonempty_multi_cons_or_missing_path_repair"]

        cur_top_hash = eligible_finalists[0]["exec_struct_hash"] if eligible_finalists else None
        if pending_probe_idx is not None and pending_probe_idx < len(broker.probe_log):
            broker.probe_log[pending_probe_idx]["realized_update"] = {
                "prev_top_eligible_hash": prev_top_hash,
                "new_top_eligible_hash": cur_top_hash,
                "top_eligible_changed": prev_top_hash != cur_top_hash,
                "n_eligible_after_probe": len(eligible_finalists),
            }
            pending_probe_idx = None

        if round_i < broker.budget.max_perts:
            prev_top_hash = cur_top_hash
            act, note = select_active_probe_prospective(broker, eligible_finalists, robust_quantile=False)
            broker.request_perturbation(act["condition_id"], prospective_note=note)
            pending_probe_idx = len(broker.probe_log) - 1

    sel = polish_and_select_hard_eligible_winner(broker, eligible_finalists, max_polish=2, max_nfev=16)
    winner = sel["winner"]
    if winner is None:
        lock_rec = broker.lock_submission(None)
        return {
            "pred_xml": None,
            "abstained": True,
            "abstain_reason": "no_hard_tminus_eligible_finalist",
            "num_added": 0,
            "train_smape": 1.0,
            "polished_admitted": False,
            "lock_receipt": lock_rec,
            "budget": broker.budget.receipt(),
            "probe_log": list(broker.probe_log),
            "diagnostics": {
                "hard_tminus_enforced": True,
                "tminus_rescues_attempted": tot_resc_att,
                "tminus_rescues_improved": tot_resc_imp,
                "live_witness_changed_proposal": any_witness_change,
                "nonempty_multi_cons_or_missing_path_repair": any_multi_or_path_repair,
                "final_eligible_count": 0,
                "final_repair_queue_count": len(repair_queue),
            },
        }

    lock_rec = broker.lock_submission(winner["xml"])
    return {
        "pred_xml": winner["xml"],
        "abstained": False,
        "num_added": len(winner["rxns"]),
        "train_smape": round(float(winner["train_smape"]), 6),
        "polished_admitted": sel["polished_admitted"],
        "lock_receipt": lock_rec,
        "budget": broker.budget.receipt(),
        "probe_log": list(broker.probe_log),
        "diagnostics": {
            "hard_tminus_enforced": True,
            "tminus_rescues_attempted": tot_resc_att,
            "tminus_rescues_improved": tot_resc_imp,
            "live_witness_changed_proposal": any_witness_change,
            "nonempty_multi_cons_or_missing_path_repair": any_multi_or_path_repair,
            "final_eligible_count": len(sel["eligible_finalists"]),
            "final_repair_queue_count": len(repair_queue),
        },
    }


def _build_sharpened_transport_receipts(
    partial_xml: str,
    winner_rxns: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Builds per-edit sharpened transport receipts (`also_in_native_dictionary`, `role_mapping`, `fitted_executable_hash`)."""
    receipts: list[dict[str, Any]] = []
    for rx in winner_rxns:
        pv = rx.get("transport_provenance")
        if pv is None:
            continue
        try:
            single_xml, _ = compile_typed_reactions_to_sbml(partial_xml, [rx])
            exec_hash = hashlib.sha256(single_xml.encode("utf-8")).hexdigest()[:16]
        except Exception:
            exec_hash = hashlib.sha256(repr(rx).encode("utf-8")).hexdigest()[:16]
        receipts.append({
            "template_hash": str(pv.get("template_hash", "")),
            "kinetic_kind": str(pv.get("kinetic_kind", rx.get("kinetic_spec", {}).get("kind", "mass_action"))),
            "role_mapping": dict(pv.get("role_mapping", {})),
            "also_in_native_dictionary": bool(pv.get("also_in_native_dictionary", False)),
            "fitted_executable_hash": exec_hash,
            "rpm_key": [list(rx["rpm_key"][0]), list(rx["rpm_key"][1]), list(rx["rpm_key"][2])],
            "fitted_rate": round(float(rx["rate"]), 10),
        })
    return receipts


def run_zero_token_full_twin_v2_hard(
    broker: ExperimentBroker,
    donor_bank: dict[str, Any],
    recipient_family: str,
) -> dict[str, Any]:
    """
    Engine-matched hard-T- zero-token twin of `Hegel_v2_Full` (`Zero_Token_Full_Twin_v2_hard`):
      - Out-of-family Option-A donor bank with sharpened transport receipts (`also_in_native_dictionary`,
        `role_mapping`, `fitted_executable_hash`, `donor_boost_changed_selection`).
      - ZERO finite `0.015 * tminus_unsat` ranking penalty; explicit `repair_queue` vs `eligible_finalists`.
      - Prospective finalist-pair active probe logging (`select_active_probe_prospective`, `robust_quantile=True`)
        with realized post-purchase update tracking.
      - Post-fit, post-polish re-certification against ALL purchased conditions before write-once lock;
        explicit abstention (`broker.lock_submission(None)`) if no eligible finalist exists!
    """
    base = broker.get_baseline()
    if broker.budget.exhausted():
        lock_rec = broker.lock_submission(None)
        return {
            "pred_xml": None,
            "abstained": True,
            "abstain_reason": "budget_exhausted",
            "num_added": 0,
            "train_smape": 1.0,
            "polished_admitted": False,
            "lock_receipt": lock_rec,
            "budget": broker.budget.receipt(),
            "probe_log": list(broker.probe_log),
            "diagnostics": {
                "hard_tminus_enforced": True,
                "donor_bank_sha256": donor_bank["bank_sha256"],
                "same_family_excluded": True,
                "donor_instantiations_tried": 0,
                "donor_instantiations_retained": 0,
                "retained_template_hashes": [],
                "retained_donor_receipts": [],
                "donor_boost_changed_selection": False,
                "tminus_rescues_attempted": 0,
                "tminus_rescues_improved": 0,
                "live_witness_changed_proposal": False,
                "nonempty_multi_cons_or_missing_path_repair": False,
                "final_eligible_count": 0,
                "final_repair_queue_count": 0,
            },
        }

    info = parse_sbml_structure(broker.partial_xml)
    F_obs = [s for s in info["pure_reaction_species"] if s in base["amount"] and s in base["conc"]]
    if not F_obs:
        sim_p = broker.simulate_candidate(broker.partial_xml, overrides=None, max_points=51)
        ok_v, _ = validate_candidate_against_scaffold(broker.partial_xml, broker.partial_xml)
        cert_p = certify_candidate_hard_live(broker, broker.partial_xml) if (sim_p is not None and ok_v) else {"eligible": False}
        if sim_p is not None and ok_v and cert_p["eligible"]:
            lock_rec = broker.lock_submission(broker.partial_xml)
            return {
                "pred_xml": broker.partial_xml,
                "abstained": False,
                "num_added": 0,
                "train_smape": 0.0,
                "polished_admitted": False,
                "lock_receipt": lock_rec,
                "budget": broker.budget.receipt(),
                "probe_log": list(broker.probe_log),
                "diagnostics": {
                    "hard_tminus_enforced": True,
                    "donor_bank_sha256": donor_bank["bank_sha256"],
                    "same_family_excluded": True,
                    "donor_instantiations_tried": 0,
                    "donor_instantiations_retained": 0,
                    "retained_template_hashes": [],
                    "retained_donor_receipts": [],
                    "donor_boost_changed_selection": False,
                    "final_eligible_count": 1,
                },
            }
        lock_rec = broker.lock_submission(None)
        return {
            "pred_xml": None,
            "abstained": True,
            "abstain_reason": "no_hard_tminus_eligible_finalist",
            "num_added": 0,
            "train_smape": 1.0,
            "polished_admitted": False,
            "lock_receipt": lock_rec,
            "budget": broker.budget.receipt(),
            "probe_log": list(broker.probe_log),
            "diagnostics": {
                "hard_tminus_enforced": True,
                "donor_bank_sha256": donor_bank["bank_sha256"],
                "same_family_excluded": True,
                "donor_instantiations_tried": 0,
                "donor_instantiations_retained": 0,
                "retained_template_hashes": [],
                "retained_donor_receipts": [],
                "donor_boost_changed_selection": False,
                "final_eligible_count": 0,
            },
        }

    eligible_finalists: list[dict[str, Any]] = []
    repair_queue: list[dict[str, Any]] = []
    tot_resc_att, tot_resc_imp = 0, 0
    any_witness_change = False
    any_multi_or_path_repair = False
    last_donor_tried = 0
    last_round_boost_changed = False
    any_round_boost_changed = False
    pending_probe_idx: int | None = None
    prev_top_hash: str | None = None

    for round_i in range(broker.budget.max_perts + 1):
        tpack_tmp = build_weak_integral_and_deriv_targets(
            broker.partial_xml, F_obs, info["species_has_only_sub"], broker.observations
        )
        donor_insts = instantiate_morphisms_for_recipient(
            donor_bank,
            recipient_family=recipient_family,
            recipient_info=info,
            F_obs=F_obs,
            X_kin=tpack_tmp["X_kin"],
            existing_rpm=info["rpm_set"],
            max_instantiations=160,
        )
        eligible_finalists, repair_queue, diag = _generate_closed_loop_hard_round(
            broker,
            F_obs,
            info["species_has_only_sub"],
            info["rpm_set"],
            eligible_finalists,
            repair_queue,
            donor_instantiations=donor_insts,
        )
        tot_resc_att += diag["tminus_rescues_attempted"]
        tot_resc_imp += diag["tminus_rescues_improved"]
        any_witness_change = any_witness_change or diag["live_witness_changed_proposal"]
        any_multi_or_path_repair = any_multi_or_path_repair or diag["nonempty_multi_cons_or_missing_path_repair"]
        last_donor_tried = max(last_donor_tried, diag["donor_tried"])
        last_round_boost_changed = bool(diag["donor_boost_changed_round"])
        any_round_boost_changed = any_round_boost_changed or last_round_boost_changed

        cur_top_hash = eligible_finalists[0]["exec_struct_hash"] if eligible_finalists else None
        if pending_probe_idx is not None and pending_probe_idx < len(broker.probe_log):
            broker.probe_log[pending_probe_idx]["realized_update"] = {
                "prev_top_eligible_hash": prev_top_hash,
                "new_top_eligible_hash": cur_top_hash,
                "top_eligible_changed": prev_top_hash != cur_top_hash,
                "n_eligible_after_probe": len(eligible_finalists),
            }
            pending_probe_idx = None

        if round_i < broker.budget.max_perts:
            prev_top_hash = cur_top_hash
            act, note = select_active_probe_prospective(broker, eligible_finalists, robust_quantile=True)
            broker.request_perturbation(act["condition_id"], prospective_note=note)
            pending_probe_idx = len(broker.probe_log) - 1

    sel = polish_and_select_hard_eligible_winner(broker, eligible_finalists, max_polish=2, max_nfev=16)
    winner = sel["winner"]
    if winner is None:
        lock_rec = broker.lock_submission(None)
        return {
            "pred_xml": None,
            "abstained": True,
            "abstain_reason": "no_hard_tminus_eligible_finalist",
            "num_added": 0,
            "train_smape": 1.0,
            "polished_admitted": False,
            "lock_receipt": lock_rec,
            "budget": broker.budget.receipt(),
            "probe_log": list(broker.probe_log),
            "diagnostics": {
                "hard_tminus_enforced": True,
                "donor_bank_sha256": donor_bank["bank_sha256"],
                "same_family_excluded": True,
                "donor_instantiations_tried": last_donor_tried,
                "donor_instantiations_retained": 0,
                "retained_template_hashes": [],
                "retained_donor_receipts": [],
                "donor_boost_changed_selection": False,
                "donor_boost_changed_any_round": any_round_boost_changed,
                "tminus_rescues_attempted": tot_resc_att,
                "tminus_rescues_improved": tot_resc_imp,
                "live_witness_changed_proposal": any_witness_change,
                "nonempty_multi_cons_or_missing_path_repair": any_multi_or_path_repair,
                "final_eligible_count": 0,
                "final_repair_queue_count": len(repair_queue),
            },
        }

    lock_rec = broker.lock_submission(winner["xml"])
    donor_receipts = _build_sharpened_transport_receipts(broker.partial_xml, winner["rxns"])
    retained_templates = sorted({r["template_hash"] for r in donor_receipts})
    donor_boost_changed_final = bool(last_round_boost_changed or winner.get("boost_only", False))

    return {
        "pred_xml": winner["xml"],
        "abstained": False,
        "num_added": len(winner["rxns"]),
        "train_smape": round(float(winner["train_smape"]), 6),
        "polished_admitted": sel["polished_admitted"],
        "lock_receipt": lock_rec,
        "budget": broker.budget.receipt(),
        "probe_log": list(broker.probe_log),
        "diagnostics": {
            "hard_tminus_enforced": True,
            "donor_bank_sha256": donor_bank["bank_sha256"],
            "same_family_excluded": True,
            "donor_instantiations_tried": last_donor_tried,
            "donor_instantiations_retained": len(donor_receipts),
            "retained_template_hashes": retained_templates,
            "retained_donor_receipts": donor_receipts,
            "donor_boost_changed_selection": donor_boost_changed_final,
            "donor_boost_changed_any_round": any_round_boost_changed,
            "winner_exclusively_from_donor_boost": bool(winner.get("boost_only", False)),
            "tminus_rescues_attempted": tot_resc_att,
            "tminus_rescues_improved": tot_resc_imp,
            "live_witness_changed_proposal": any_witness_change,
            "nonempty_multi_cons_or_missing_path_repair": any_multi_or_path_repair,
            "final_eligible_count": len(sel["eligible_finalists"]),
            "final_repair_queue_count": len(repair_queue),
        },
    }
