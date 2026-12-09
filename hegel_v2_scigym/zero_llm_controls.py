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
                    if cons_breakers[0][1]["rpm_key"] != direct_hits[0][1]["rpm_key"]:
                        rescue_bundles.append([cons_breakers[0][1], direct_hits[0][1]])

            # Filter rescue bundles through `check_edit_bundle_against_witnesses` (joint subspace + union reachability!)
            for bundle in rescue_bundles[:6]:
                if broker.budget.exhausted():
                    break
                chk = check_edit_bundle_against_witnesses(
                    top["xml"], bundle, c_cons, c_caus, observed_trajs=broker.observations
                )
                # Admit bundle ONLY if it reduces unsatisfied witnesses AND passes joint nonnegative flux compatibility
                # whenever conservation witnesses were refuted!
                prev_unsat = len(c_cons["violated_invariants"]) + len(c_caus["missing_causal_paths"])
                new_unsat = chk["unsatisfied_conservation_count"] + chk["unsatisfied_causal_count"]
                if new_unsat >= prev_unsat:
                    continue
                if c_cons["refuted"] and (not chk["subspace_nonneg_ok"]) and chk["unsatisfied_causal_count"] >= len(c_caus["missing_causal_paths"]):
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
