"""
Hegel v2.1 SciGym — Narrow Connected Two-Reaction T+ Donor Bank & Recipient Instantiator.

Implements `03_web_diagnosis.md` Q2.4 & Q3 Admission Criterion #2:
  1. Cuts the v2.0 single-reaction native donor dump completely: EVERY bank entry is a validated
     `ConnectedTwoReactionMotif` (`len(reactions) == 2`, connected via at least one shared anonymous
     role `R_shared` OR a shared parameter group `shared_param_group`).
  2. Expresses anonymous typed roles (`R0, R1, R2, ...` typed as `pure_floating` vs `boundary`),
     stoichiometric multiplicities (`1` or `2`), decoupled v2.1 `kinetic_spec` templates across all
     8 `V21_SUPPORTED_KINETIC_KINDS`, explicit `declared_modifier_roles`, optional `shared_param_group`,
     and a purely qualitative/normalized donor pre-edit `trigger_residual_signature` computed strictly
     BEFORE the edit on donor `(baseline, probe_1)`.
  3. Strict Prospective Donor Admission Gate (`extract_and_admit_v21_motifs_from_donor`):
     - Consumes ONLY donor `(baseline, probe_1, probe_2)` observations and public `partial_xml`
       (ZERO `truth_xml`, ZERO reference reaction signatures, ZERO hidden scores!).
     - Fits candidate connected 2-reaction edits, ALL proper subbundles (`empty`, `rx0_only`, `rx1_only`),
       AND a size-matched greedy 2-reaction native rival strictly on `(baseline, probe_1)` BEFORE
       evaluating on held-back `probe_2`.
     - Admits a motif ONLY IF it compiles cleanly, passes scaffold validation & hard T- on
       `(baseline, probe_1)`, AND improves held-back `probe_2` SMAPE by `>= margin_tol`
       (`DEFAULT_MOTIF_ADMISSION_MARGIN = 0.02`) over EVERY refitted proper subbundle AND over the
       size-matched native rival.
  4. Anonymization & Out-of-Family Export (`export_v21_recipient_motif_bank`):
     - Enforces strict `donor_family != recipient_family`, strips all donor/family/origin IDs,
       fitted values, and admission scores (`donor_identities_stripped=True`), and emits a
       deterministic `bank_sha256` shared identically by `Hegel_v2_Full`, `Hegel_v2_NoTminus`,
       and `Static_Indexed_Union`.
  5. Recipient Retrieval, Shuffled-Bank Control & Counterfactual Subedit/Native Verification:
     - `retrieve_v21_recipient_motifs` returns at most `max_motifs=1` (or `2`) relevant connected
       2-reaction challenger instantiations with all parameters freshly fitted on recipient evidence.
     - `build_shuffled_bank_control` & `evaluate_motif_vs_subedits_and_native` verify genuine
       architectural leverage over proper subedits and matched-budget native rivals.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import itertools
import json
import math
import re
import secrets
from typing import Any, Callable, Sequence

import libsbml
import networkx as nx
import numpy as np
from scipy.optimize import nnls

from hegel_v2_scigym.native_sindy_challenger import (
    _eval_partial_rates_at_states,
    _extract_observed_kinetic_states_and_derivs,
)
from hegel_v2_scigym.protocol_v2 import (
    ExperimentBroker,
    NumericalBudget,
    build_frozen_pilot_split_v1,
    build_public_family_groups,
    canonical_structure_hash,
    validate_candidate_against_scaffold,
)
from hegel_v2_scigym.sbml_oracle import (
    SedmlSpec,
    _validate_sbml_doc,
    compute_trajectory_smape,
    parse_sbml_structure,
    parse_sedml_uniform_timecourse,
    simulate_sbml,
)
from hegel_v2_scigym.tminus_certificates import (
    certify_perturbation_causal_cone_cliff,
    certify_stoichiometric_conservation_cliff,
    check_edit_bundle_against_witnesses,
)
from hegel_v2_scigym.v21_compiler import (
    V21_SUPPORTED_KINETIC_KINDS,
    build_v21_weak_integral_and_deriv_targets,
    compile_v21_reactions_to_sbml,
    eval_v21_kinetic_terms,
    fit_v21_reaction_bundle,
    make_v21_bundle_exec_key,
    make_v21_reaction_exec_key,
    normalize_v21_reaction_spec,
    v21_bundle_exec_hash,
)


DEFAULT_MOTIF_ADMISSION_MARGIN: float = 0.02
V21_MOTIF_BANK_SCHEMA_VERSION: str = "hegel_v21_connected_two_reaction_bank_v1"

VALID_ROLE_TYPES: frozenset[str] = frozenset({"pure_floating", "boundary"})
VALID_RESIDUAL_PATTERNS: tuple[str, ...] = (
    "coupled_two_species_residual",
    "unexplained_intermediate_relay",
    "conservation_preserving_exchange",
    "mutual_inhibition_residual",
    "autocatalytic_self_limitation",
)
_ROLE_ID_RE = re.compile(r"^R\d+$")
_BANK_DONOR_FAM_COMMIT_SALT: str = "hegel_v21_bank_donor_family_commit_v1"
_FORBIDDEN_EXPORT_KEYS: frozenset[str] = frozenset({
    "donor_id",
    "donor_model_id",
    "model_id",
    "donor_family",
    "donor_origin",
    "rate",
    "rate_rev",
    "km",
    "km2",
    "probe2_smape_whole",
    "probe2_smape_best_subbundle",
    "probe2_smape_native_rival",
    "margin_vs_subbundle",
    "margin_vs_native",
    "train_smape",
})


# ---------------------------------------------------------------------------
# 1. Public Boundary-Concentration & Fit-Result Normalization Helpers
# ---------------------------------------------------------------------------

def extract_public_species_context(
    partial_xml: str,
    observations: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """
    Extracts strictly public species lists (`pure_species`, `boundary_species`, `allowed_species`),
    constant boundary concentrations from `partial_xml`, interior kinetic state matrix `X_all`,
    and positive species median scales `sp_meds`.
    """
    info = parse_sbml_structure(partial_xml)
    doc = libsbml.readSBMLFromString(partial_xml)
    _validate_sbml_doc(doc)
    model = doc.getModel()

    comp_sizes: dict[str, float] = {}
    for i in range(model.getNumCompartments()):
        c = model.getCompartment(i)
        sz = float(c.getSize()) if c.isSetSize() else 1.0
        comp_sizes[c.getId()] = sz if (math.isfinite(sz) and sz > 0.0) else 1.0

    boundary_concs: dict[str, float] = {}
    for i in range(model.getNumSpecies()):
        s = model.getSpecies(i)
        sid = s.getId()
        if s.getBoundaryCondition():
            if s.isSetInitialConcentration():
                val = float(s.getInitialConcentration())
            elif s.isSetInitialAmount():
                vol = comp_sizes.get(s.getCompartment(), 1.0)
                val = float(s.getInitialAmount()) if s.getHasOnlySubstanceUnits() else float(s.getInitialAmount()) / vol
            else:
                val = 1.0
            boundary_concs[sid] = max(val if math.isfinite(val) else 1.0, 0.0)

    obs_list = [o for o in observations if isinstance(o, dict) and "conc" in o]
    F_obs = [
        sp for sp in info["pure_reaction_species"]
        if all(sp in o.get("conc", {}) for o in obs_list)
    ]
    boundary_species = list(info["boundary_species"])
    allowed_species = list(F_obs) + [b for b in boundary_species if b not in F_obs]

    has_only_sub = info.get("species_has_only_sub", {})
    if F_obs and obs_list:
        X_pure, D_true = _extract_observed_kinetic_states_and_derivs(F_obs, has_only_sub, list(obs_list))
    else:
        X_pure = np.zeros((0, len(F_obs)), dtype=np.float64)
        D_true = np.zeros((0, len(F_obs)), dtype=np.float64)

    n_rows = X_pure.shape[0]
    cols_all: list[np.ndarray] = []
    for idx_f in range(len(F_obs)):
        cols_all.append(X_pure[:, idx_f] if n_rows > 0 else np.zeros(0, dtype=np.float64))
    for b_sp in allowed_species[len(F_obs):]:
        b_val = boundary_concs.get(b_sp, 1.0)
        cols_all.append(np.full(n_rows, b_val, dtype=np.float64))
    X_all = np.column_stack(cols_all) if (cols_all and n_rows > 0) else np.zeros((0, len(allowed_species)), dtype=np.float64)

    sp_meds: dict[str, float] = {}
    for i, sp in enumerate(F_obs):
        if n_rows > 0:
            med = float(np.median(np.maximum(X_pure[:, i], 0.0)))
            if med <= 1e-6:
                med = float(np.max(np.maximum(X_pure[:, i], 0.0))) * 0.5
            sp_meds[sp] = max(med, 1e-3)
        else:
            sp_meds[sp] = 1.0
    for b_sp in boundary_species:
        sp_meds[b_sp] = max(float(boundary_concs.get(b_sp, 1.0)), 1e-3)

    return {
        "info": info,
        "F_obs": F_obs,
        "pure_species": F_obs,
        "boundary_species": boundary_species,
        "boundary_concs": boundary_concs,
        "allowed_species": allowed_species,
        "has_only_sub": has_only_sub,
        "X_pure": X_pure,
        "X_all": X_all,
        "D_true": D_true,
        "sp_meds": sp_meds,
        "existing_rpm": set(info["rpm_set"]),
    }


def _unpack_v21_fit(fit_res: dict[str, Any] | None, partial_xml: str) -> dict[str, Any]:
    """Normalizes the dict returned by `fit_v21_reaction_bundle` into canonical keys."""
    if not isinstance(fit_res, dict):
        return {
            "valid": False,
            "reactions": [],
            "sbml_xml": partial_xml,
            "train_smape": 1.0,
            "exec_key": (),
            "exec_hash": v21_bundle_exec_hash([]),
            "per_species_residuals": {},
            "hard_tminus_ok": False,
            "reason": "null_fit_result",
        }
    raw_rxns = fit_res.get("rxns")
    if raw_rxns is None:
        raw_rxns = fit_res.get("reactions")
    if raw_rxns is None:
        raw_rxns = fit_res.get("fitted_reactions", [])
    rxns = list(raw_rxns)
    sbml_xml = str(fit_res.get("xml") or fit_res.get("sbml_xml") or partial_xml)
    valid = bool(fit_res.get("valid", fit_res.get("ok", False)))
    smape_raw = fit_res.get("train_smape", fit_res.get("score", 1.0))
    train_smape = float(smape_raw) if (smape_raw is not None and math.isfinite(float(smape_raw))) else 1.0
    ek = fit_res.get("exec_key")
    if ek is None:
        ek = make_v21_bundle_exec_key(rxns)
    eh = fit_res.get("exec_hash")
    if not eh:
        eh = v21_bundle_exec_hash(rxns)
    ht_block = fit_res.get("hard_tminus")
    if isinstance(ht_block, dict):
        hard_ok = bool(ht_block.get("eligible", not ht_block.get("refuted", False)))
    else:
        hard_ok = bool(fit_res.get("hard_tminus_ok", not fit_res.get("hard_refuted", False)))
    return {
        "valid": valid,
        "reactions": rxns,
        "sbml_xml": sbml_xml,
        "train_smape": train_smape,
        "exec_key": ek,
        "exec_hash": str(eh),
        "per_species_residuals": dict(fit_res.get("per_species_residuals") or {}),
        "hard_tminus_ok": hard_ok,
        "reason": str(fit_res.get("reason", "ok" if valid else "fit_failed")),
    }


def _unpack_stoich_list(items: Sequence[Any]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for it in items:
        if isinstance(it, (tuple, list)) and len(it) >= 2:
            out.append((str(it[0]), int(round(float(it[1])))))
        elif isinstance(it, dict):
            out.append((str(it["species"]), int(round(float(it.get("stoich", it.get("stoichiometry", 1)))))))
        else:
            out.append((str(it), 1))
    return out


def _collect_kinetic_spec_species(kspec: dict[str, Any]) -> list[str]:
    """Returns deterministic ordered list of species/roles referenced inside a `kinetic_spec` dict."""
    ordered: list[str] = []

    def _add(sym: Any) -> None:
        if isinstance(sym, str) and sym and sym not in ordered:
            ordered.append(sym)

    for list_key in (
        "kinetic_terms",
        "fwd_terms",
        "rev_terms",
        "num_terms",
        "base_terms",
        "kinetic_role_terms",
        "fwd_role_terms",
        "rev_role_terms",
        "num_role_terms",
        "base_role_terms",
    ):
        for entry in kspec.get(list_key) or []:
            if isinstance(entry, (tuple, list)) and len(entry) >= 1:
                _add(entry[0])
            else:
                _add(entry)

    for vec_key in ("num_vars", "num_roles"):
        for entry in kspec.get(vec_key) or []:
            _add(entry)

    for scalar_key in ("denom_var", "var", "r0", "mod_var", "denom_role", "var_role", "r0_role", "mod_role"):
        if scalar_key in kspec:
            _add(kspec[scalar_key])

    return ordered


# ---------------------------------------------------------------------------
# 2. ConnectedTwoReactionMotif Dataclass & Strict Structural Validator
# ---------------------------------------------------------------------------

def _roles_in_abstract_reaction(arx: dict[str, Any]) -> set[str]:
    roles: set[str] = set()
    for r_id, _ in _unpack_stoich_list(arx.get("reactants", [])):
        roles.add(r_id)
    for r_id, _ in _unpack_stoich_list(arx.get("products", [])):
        roles.add(r_id)
    for r_id in _collect_kinetic_spec_species(arx.get("abstract_kinetic_spec") or {}):
        roles.add(r_id)
    for r_id in arx.get("declared_modifier_roles") or []:
        roles.add(str(r_id))
    return roles


@dataclass(frozen=True)
class ConnectedTwoReactionMotif:
    """
    Anonymized, leak-free connected two-reaction T+ motif (`03_web_diagnosis.md` Q2.4).
    Invariants enforced at construction:
      - `len(reactions) == 2` (single-reaction dumps are strictly banned!).
      - Connected: `len(shared_roles) >= 1` OR shared non-null `shared_param_group` across both reactions.
      - Every role is an anonymous `R0..Rk` identifier typed in `{"pure_floating", "boundary"}`.
      - Zero donor IDs, species names, fitted parameter values (`rate`, `km`, `km2`), trajectories, or scores.
    """

    motif_id: str
    roles: tuple[str, ...]
    role_types: dict[str, str]
    role_has_only_sub: dict[str, bool]
    same_comp_pairs: tuple[tuple[str, str], ...]
    shared_roles: tuple[str, ...]
    has_shared_param_group: bool
    reactions: tuple[dict[str, Any], dict[str, Any]]
    trigger_residual_signature: dict[str, Any]

    def __post_init__(self) -> None:
        if len(self.reactions) != 2:
            raise ValueError(f"ConnectedTwoReactionMotif requires len(reactions) == 2, got {len(self.reactions)}")
        if not self.roles:
            raise ValueError("ConnectedTwoReactionMotif requires at least 1 anonymous role")
        for r in self.roles:
            if not _ROLE_ID_RE.match(r):
                raise ValueError(f"Non-anonymous role identifier forbidden in ConnectedTwoReactionMotif: {r!r}")
            rtype = self.role_types.get(r)
            if rtype not in VALID_ROLE_TYPES:
                raise ValueError(f"Invalid role_type for {r}: {rtype!r}")

        if not any(self.role_types[r] == "pure_floating" for r in self.roles):
            raise ValueError("ConnectedTwoReactionMotif must include at least one pure_floating role")

        roles_set = set(self.roles)
        r0_roles = _roles_in_abstract_reaction(self.reactions[0])
        r1_roles = _roles_in_abstract_reaction(self.reactions[1])
        if not (r0_roles <= roles_set and r1_roles <= roles_set):
            raise ValueError("Reaction template references undeclared role")

        actual_shared = tuple(sorted(r0_roles & r1_roles))
        g0 = self.reactions[0].get("shared_param_group")
        g1 = self.reactions[1].get("shared_param_group")
        shared_group = bool(g0 is not None and g0 == g1)
        if len(actual_shared) == 0 and not shared_group:
            raise ValueError("Two-reaction motif is disconnected (neither shared role nor shared_param_group)")

        for rx_idx, arx in enumerate(self.reactions):
            kspec = arx.get("abstract_kinetic_spec") or {}
            kind = kspec.get("kind")
            if kind not in V21_SUPPORTED_KINETIC_KINDS:
                raise ValueError(f"Unsupported kinetic kind in motif reaction {rx_idx}: {kind!r}")
            for bad_k in ("rate", "rate_rev", "km", "km2", "donor_id", "donor_family"):
                if bad_k in arx or bad_k in kspec:
                    raise ValueError(f"Forbidden non-anonymized key {bad_k!r} in ConnectedTwoReactionMotif")

        sig = self.trigger_residual_signature
        for req_key in (
            "dominant_pattern",
            "min_active_species",
            "has_conservation_violation",
            "has_causal_violation",
        ):
            if req_key not in sig:
                raise ValueError(f"Missing required trigger_residual_signature key: {req_key}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "motif_id": self.motif_id,
            "roles": list(self.roles),
            "role_types": dict(self.role_types),
            "role_has_only_sub": dict(self.role_has_only_sub),
            "same_comp_pairs": [list(p) for p in self.same_comp_pairs],
            "shared_roles": list(self.shared_roles),
            "has_shared_param_group": bool(self.has_shared_param_group),
            "reactions": [json.loads(json.dumps(self.reactions[0])), json.loads(json.dumps(self.reactions[1]))],
            "trigger_residual_signature": json.loads(json.dumps(self.trigger_residual_signature)),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConnectedTwoReactionMotif:
        rx_list = data.get("reactions") or []
        if len(rx_list) != 2:
            raise ValueError(f"Expected 2 reactions in motif dict, got {len(rx_list)}")
        return cls(
            motif_id=str(data["motif_id"]),
            roles=tuple(str(r) for r in data["roles"]),
            role_types={str(k): str(v) for k, v in data["role_types"].items()},
            role_has_only_sub={str(k): bool(v) for k, v in data["role_has_only_sub"].items()},
            same_comp_pairs=tuple((str(p[0]), str(p[1])) for p in data.get("same_comp_pairs", [])),
            shared_roles=tuple(str(r) for r in data.get("shared_roles", [])),
            has_shared_param_group=bool(data.get("has_shared_param_group", False)),
            reactions=(dict(rx_list[0]), dict(rx_list[1])),
            trigger_residual_signature=dict(data["trigger_residual_signature"]),
        )


# ---------------------------------------------------------------------------
# 3. Pre-Edit Residual Signature Computation (Strictly Qualitative/Normalized)
# ---------------------------------------------------------------------------

def _build_base_xml_for_residual(
    partial_xml: str,
    base_reactions: Sequence[dict[str, Any]] | None,
) -> str:
    if not base_reactions:
        return partial_xml
    try:
        xml_out, _ = compile_v21_reactions_to_sbml(partial_xml, list(base_reactions))
        return xml_out
    except Exception:
        return partial_xml


def compute_pre_edit_residual_signature(
    partial_xml: str,
    observations: Sequence[dict[str, Any]],
    *,
    cons_cert: dict[str, Any] | None = None,
    causal_cert: dict[str, Any] | None = None,
    base_reactions: Sequence[dict[str, Any]] | None = None,
    edit_pair_for_structural_tags: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Computes a leak-free, scale-normalized, qualitative pre-edit residual profile strictly BEFORE
    applying an edit on `(baseline, probe_1)` (or current recipient observations):
      - ZERO species names, ZERO donor IDs, ZERO raw trajectory/parameter floats!
      - Captures coupled multi-species residuals, transient intermediate relay behavior,
        conservation-preserving exchange, opposing/inhibitory residual shifts, autocatalytic/saturating
        self-limitation, `min_active_species`, and hard T- violation flags.
    """
    ref_xml = _build_base_xml_for_residual(partial_xml, base_reactions)
    ctx = extract_public_species_context(ref_xml, observations)
    F_obs = ctx["F_obs"]
    obs_list = [o for o in observations if isinstance(o, dict) and "conc" in o]

    if cons_cert is None and obs_list:
        cons_cert = certify_stoichiometric_conservation_cliff(ref_xml, obs_list)
    if causal_cert is None and len(obs_list) >= 2:
        base_obs = obs_list[0]
        perts = []
        for po in obs_list[1:]:
            ovs = po.get("overrides") or {}
            if len(ovs) == 1:
                u_sp = next(iter(ovs.keys()))
                perts.append((u_sp, str(po.get("condition_id", u_sp)), po))
        if perts:
            causal_cert = certify_perturbation_causal_cone_cliff(ref_xml, base_obs, perts)

    has_cons_viol = bool((cons_cert or {}).get("refuted", False))
    has_causal_viol = bool((causal_cert or {}).get("refuted", False))

    if not F_obs or ctx["D_true"].shape[0] == 0:
        return {
            "dominant_pattern": "coupled_two_species_residual",
            "coupled_two_species_residual": False,
            "unexplained_intermediate_relay": False,
            "conservation_preserving_exchange": False,
            "mutual_inhibition_residual": False,
            "autocatalytic_self_limitation": False,
            "min_active_species": 1,
            "has_conservation_violation": has_cons_viol,
            "has_causal_violation": has_causal_viol,
            "breaks_conservation": has_cons_viol,
            "adds_directed_relay": has_causal_viol,
        }

    D_true = ctx["D_true"]
    info = ctx["info"]
    if info["num_reactions"] > 0:
        D_part = _eval_partial_rates_at_states(ref_xml, F_obs, obs_list)
    else:
        D_part = np.zeros_like(D_true)
    R_deriv = D_true - D_part  # [M_pts, |F_obs|]

    sp_scale = np.sqrt(np.mean(D_true ** 2, axis=0)) + 1e-6
    rel_res_rms = np.sqrt(np.mean((R_deriv / sp_scale[None, :]) ** 2, axis=0))
    abs_res_rms = np.sqrt(np.mean(R_deriv ** 2, axis=0))
    max_abs = float(np.max(abs_res_rms)) if abs_res_rms.size > 0 else 0.0

    active_mask = (rel_res_rms >= 0.12) & (abs_res_rms >= 0.05 * max(max_abs, 1e-5))
    active_indices = [int(i) for i in np.where(active_mask)[0]]
    n_active = len(active_indices)

    # Check net amount sum cancellation vs total absolute change across observations
    net_dn_sum = 0.0
    abs_dn_sum = 0.0
    has_nonmonotonic_intermediate = False
    has_accelerating_or_saturating = False

    for tr in obs_list:
        conc = tr.get("conc", {})
        amt = tr.get("amount", {})
        use_map = amt if all(s in amt for s in F_obs) else conc
        if not all(s in use_map for s in F_obs):
            continue
        mat = np.column_stack([np.asarray(use_map[s], dtype=np.float64) for s in F_obs])
        if mat.shape[0] < 6:
            continue
        dn = mat[-1] - mat[0]
        net_dn_sum += abs(float(np.sum(dn)))
        abs_dn_sum += float(np.sum(np.abs(dn))) + 1e-9

        for idx_s in active_indices:
            y_s = mat[:, idx_s]
            ptp = float(np.ptp(y_s))
            end_delta = abs(float(y_s[-1] - y_s[0]))
            if ptp > 1e-3 and end_delta < 0.65 * ptp:
                has_nonmonotonic_intermediate = True
            dy = np.diff(y_s)
            if dy.size >= 4:
                early = float(np.mean(np.abs(dy[: dy.size // 3])))
                mid = float(np.mean(np.abs(dy[dy.size // 3 : 2 * dy.size // 3])))
                if mid > 1.25 * early + 1e-4:
                    has_accelerating_or_saturating = True

    conservation_preserving = bool(n_active >= 2 and abs_dn_sum > 1e-5 and (net_dn_sum / abs_dn_sum) < 0.28)
    coupled_two_sp = bool(n_active >= 2)
    intermediate_relay = bool((n_active >= 3 and has_nonmonotonic_intermediate) or (n_active >= 2 and has_causal_viol))

    # Opposing correlation across top-2 active residual columns -> mutual inhibition / push-pull signature
    mutual_inhib = False
    if len(active_indices) >= 2:
        top2 = sorted(active_indices, key=lambda i: -float(abs_res_rms[i]))[:2]
        r_a = R_deriv[:, top2[0]]
        r_b = R_deriv[:, top2[1]]
        denom = float(np.linalg.norm(r_a) * np.linalg.norm(r_b))
        if denom > 1e-9:
            corr = float(np.dot(r_a, r_b) / denom)
            if corr < -0.25:
                mutual_inhib = True

    autocat_self_lim = bool(has_accelerating_or_saturating)

    breaks_cons = not conservation_preserving
    adds_relay = intermediate_relay
    if edit_pair_for_structural_tags and len(edit_pair_for_structural_tags) == 2:
        # Refine structural capability tags from the anonymous edit pair topology (zero species names!)
        net_stoich: dict[str, int] = {}
        g_edit = nx.DiGraph()
        for rx in edit_pair_for_structural_tags:
            r_list = _unpack_stoich_list(rx.get("reactants", []))
            p_list = _unpack_stoich_list(rx.get("products", []))
            k_sps = _collect_kinetic_spec_species(rx.get("kinetic_spec") or rx.get("abstract_kinetic_spec") or {})
            for sp, mult in r_list:
                net_stoich[sp] = net_stoich.get(sp, 0) - mult
            for sp, mult in p_list:
                net_stoich[sp] = net_stoich.get(sp, 0) + mult
            srcs = {sp for sp, _ in r_list} | set(k_sps)
            dsts = {sp for sp, _ in r_list} | {sp for sp, _ in p_list}
            for u in srcs:
                for v in dsts:
                    if u != v:
                        g_edit.add_edge(u, v)
        breaks_cons = bool(sum(net_stoich.values()) != 0)
        adds_relay = bool(any(len(nx.descendants(g_edit, n)) >= 2 for n in g_edit.nodes))

    if intermediate_relay and conservation_preserving:
        dom = "conservation_preserving_exchange"
    elif intermediate_relay:
        dom = "unexplained_intermediate_relay"
    elif mutual_inhib and not breaks_cons:
        dom = "mutual_inhibition_residual"
    elif autocat_self_lim:
        dom = "autocatalytic_self_limitation"
    else:
        dom = "coupled_two_species_residual"

    return {
        "dominant_pattern": dom,
        "coupled_two_species_residual": coupled_two_sp,
        "unexplained_intermediate_relay": intermediate_relay,
        "conservation_preserving_exchange": conservation_preserving,
        "mutual_inhibition_residual": mutual_inhib,
        "autocatalytic_self_limitation": autocat_self_lim,
        "min_active_species": int(max(1, min(n_active, 4))),
        "has_conservation_violation": has_cons_viol,
        "has_causal_violation": has_causal_viol,
        "breaks_conservation": bool(breaks_cons),
        "adds_directed_relay": bool(adds_relay),
    }


def compute_per_species_residual_scores(
    partial_xml: str,
    observations: Sequence[dict[str, Any]],
    *,
    base_reactions: Sequence[dict[str, Any]] | None = None,
) -> dict[str, float]:
    """Computes scale-normalized per-species derivative + integral residual magnitude for role prioritization."""
    ref_xml = _build_base_xml_for_residual(partial_xml, base_reactions)
    ctx = extract_public_species_context(ref_xml, observations)
    F_obs = ctx["F_obs"]
    obs_list = [o for o in observations if isinstance(o, dict) and "conc" in o]
    if not F_obs or ctx["D_true"].shape[0] == 0:
        return {sp: 0.0 for sp in F_obs}
    D_true = ctx["D_true"]
    D_part = _eval_partial_rates_at_states(ref_xml, F_obs, obs_list) if ctx["info"]["num_reactions"] > 0 else np.zeros_like(D_true)
    R_deriv = D_true - D_part
    sp_scale = np.maximum(
        np.sqrt(np.mean(D_true ** 2, axis=0)),
        np.sqrt(np.mean(D_part ** 2, axis=0)),
    ) + 1e-4
    scores = np.sqrt(np.mean((R_deriv / sp_scale[None, :]) ** 2, axis=0)) + 0.25 * np.sqrt(np.mean(R_deriv ** 2, axis=0))
    return {F_obs[i]: float(scores[i]) for i in range(len(F_obs))}


# ---------------------------------------------------------------------------
# 4. Single-Reaction v2.1 Candidate Dictionary & Fast Joint 2-Column Screener
# ---------------------------------------------------------------------------

def build_v21_single_reaction_library(
    allowed_species: Sequence[str],
    pure_species: Sequence[str],
    boundary_species: Sequence[str],
    sp_meds: dict[str, float],
    existing_rpm: set[Any],
    *,
    max_species_for_3way: int = 5,
    include_reversible: bool = True,
    exporter_policy: str = "preserve",
) -> list[dict[str, Any]]:
    """
    Builds the shared v2.1 single-reaction biochemical dictionary across all 8 `V21_SUPPORTED_KINETIC_KINDS`
    (accepting both `pure_species` and publicly declared `boundary_species`).
    Used identically for the size-matched greedy 2-reaction native rival AND connected pair discovery.
    """
    pure_list = list(pure_species)
    bnd_list = [b for b in boundary_species if b in allowed_species and b not in pure_list]
    cands: list[dict[str, Any]] = []
    seen_ek: set[Any] = set()

    def _try_add(
        reactants: list[tuple[str, int]],
        products: list[tuple[str, int]],
        kspec: dict[str, Any],
        extra_mods: list[str] | None = None,
    ) -> None:
        r_sps = {sp for sp, _ in reactants}
        p_sps = {sp for sp, _ in products}
        k_sps = _collect_kinetic_spec_species(kspec)
        ext_mods = [s for s in k_sps if s not in (r_sps | p_sps)]
        for em in extra_mods or []:
            if em not in ext_mods:
                ext_mods.append(em)
        raw = {
            "reactants": reactants,
            "products": products,
            "declared_modifiers": ext_mods,
            "modifiers": ext_mods,
            "kinetic_spec": kspec,
        }
        norm_rx, status = normalize_v21_reaction_spec(
            raw,
            allowed_species=list(allowed_species),
            pure_species=pure_list,
            boundary_species=bnd_list,
            sp_meds=sp_meds,
            existing_rpm=existing_rpm,
            exporter_policy=exporter_policy,
        )
        if norm_rx is None or status != "ok":
            return
        ek = make_v21_reaction_exec_key(norm_rx)
        if ek in seen_ek:
            return
        seen_ek.add(ek)
        cands.append(norm_rx)

    # 1-species birth, decay, MM decay, saturating autocatalysis, Hill self-activation
    for si in pure_list:
        km_i = sp_meds.get(si, 1.0)
        _try_add([], [(si, 1)], {"kind": "mass_action", "kinetic_terms": []})
        _try_add([(si, 1)], [], {"kind": "mass_action", "kinetic_terms": [(si, 1)]})
        _try_add(
            [(si, 1)],
            [],
            {"kind": "mm", "num_terms": [(si, 1)], "num_vars": [si], "denom_var": si, "km_mult": 1.0, "km": km_i},
        )
        _try_add(
            [],
            [(si, 1)],
            {"kind": "saturating_auto", "base_terms": [], "var": si, "km_mult": 1.0, "km": km_i},
            extra_mods=[si],
        )
        _try_add(
            [],
            [(si, 1)],
            {"kind": "hill_act", "base_terms": [], "var": si, "km_mult": 1.0, "km2": km_i ** 2},
            extra_mods=[si],
        )

    # Boundary-driven influx / conversion onto pure floating species
    for b_sp in bnd_list:
        for si in pure_list:
            _try_add([(b_sp, 1)], [(si, 1)], {"kind": "mass_action", "kinetic_terms": [(b_sp, 1)]})

    # 2-species conversions, reversible exchanges, regulated synthesis/degradation
    for idx_i, si in enumerate(pure_list):
        km_i = sp_meds.get(si, 1.0)
        for idx_j, sj in enumerate(pure_list):
            if idx_i == idx_j:
                continue
            km_j = sp_meds.get(sj, 1.0)
            _try_add([(si, 1)], [(sj, 1)], {"kind": "mass_action", "kinetic_terms": [(si, 1)]})
            _try_add(
                [(si, 1)],
                [(sj, 1)],
                {"kind": "mm", "num_terms": [(si, 1)], "num_vars": [si], "denom_var": si, "km_mult": 1.0, "km": km_i},
            )
            if include_reversible and idx_i < idx_j:
                _try_add(
                    [(si, 1)],
                    [(sj, 1)],
                    {"kind": "reversible_mass_action", "fwd_terms": [(si, 1)], "rev_terms": [(sj, 1)]},
                )
            # Regulated synthesis of sj by si
            _try_add([], [(sj, 1)], {"kind": "mass_action", "kinetic_terms": [(si, 1)]}, extra_mods=[si])
            _try_add(
                [],
                [(sj, 1)],
                {"kind": "hill_rep", "base_terms": [], "var": si, "km_mult": 1.0, "km2": km_i ** 2},
                extra_mods=[si],
            )
            _try_add(
                [],
                [(sj, 1)],
                {"kind": "hill_act", "base_terms": [], "var": si, "km_mult": 1.0, "km2": km_i ** 2},
                extra_mods=[si],
            )
            # Catalyzed / inhibited clearance of sj by si
            _try_add([(sj, 1)], [], {"kind": "mass_action", "kinetic_terms": [(sj, 1), (si, 1)]}, extra_mods=[si])
            _try_add(
                [(sj, 1)],
                [],
                {"kind": "inhib_conv", "base_terms": [(sj, 1)], "r0": sj, "mod_var": si, "km_mult": 1.0, "km": km_i},
                extra_mods=[si],
            )
            _try_add(
                [(sj, 1)],
                [],
                {
                    "kind": "hill_mod_conv",
                    "base_terms": [(sj, 1)],
                    "r0": sj,
                    "mod_var": si,
                    "km_mult": 1.0,
                    "km2": km_i ** 2,
                },
                extra_mods=[si],
            )
            # Self-inhibited or product-inhibited 2-species conversion si -> sj
            _try_add(
                [(si, 1)],
                [(sj, 1)],
                {"kind": "inhib_conv", "base_terms": [(si, 1)], "r0": si, "mod_var": sj, "km_mult": 1.0, "km": km_j},
                extra_mods=[sj],
            )

    # 3-species bimolecular complexation/cleavage & cross-regulated conversions
    sub_pure = pure_list[:max_species_for_3way]
    for idx_i, si in enumerate(sub_pure):
        for idx_j, sj in enumerate(sub_pure):
            if idx_j == idx_i:
                continue
            for idx_k, sk in enumerate(sub_pure):
                if idx_k == idx_i or idx_k == idx_j:
                    continue
                km_k = sp_meds.get(sk, 1.0)
                if idx_i < idx_j:
                    _try_add(
                        [(si, 1), (sj, 1)],
                        [(sk, 1)],
                        {"kind": "mass_action", "kinetic_terms": [(si, 1), (sj, 1)]},
                    )
                    _try_add(
                        [(sk, 1)],
                        [(si, 1), (sj, 1)],
                        {"kind": "mass_action", "kinetic_terms": [(sk, 1)]},
                    )
                _try_add(
                    [(si, 1)],
                    [(sj, 1)],
                    {"kind": "mass_action", "kinetic_terms": [(si, 1), (sk, 1)]},
                    extra_mods=[sk],
                )
                _try_add(
                    [(si, 1)],
                    [(sj, 1)],
                    {"kind": "inhib_conv", "base_terms": [(si, 1)], "r0": si, "mod_var": sk, "km_mult": 1.0, "km": km_k},
                    extra_mods=[sk],
                )
                _try_add(
                    [(si, 1)],
                    [(sj, 1)],
                    {
                        "kind": "hill_mod_conv",
                        "base_terms": [(si, 1)],
                        "r0": si,
                        "mod_var": sk,
                        "km_mult": 1.0,
                        "km2": km_k ** 2,
                    },
                    extra_mods=[sk],
                )

    return cands


def _build_v21_linear_screen_pack(
    partial_xml: str,
    ctx: dict[str, Any],
    observations: Sequence[dict[str, Any]],
    base_reactions: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Builds exact weak-integral + derivative linear screening targets matching `v21_compiler`."""
    ref_xml = _build_base_xml_for_residual(partial_xml, base_reactions)
    F_obs = ctx["F_obs"]
    obs_list = [o for o in observations if isinstance(o, dict) and "conc" in o]
    tpack = build_v21_weak_integral_and_deriv_targets(ref_xml, F_obs, ctx["boundary_species"], obs_list)
    win_specs = [{"t_seg": ws["t_seg"], "X_seg_all": ws["X_seg"]} for ws in tpack["win_specs"]]
    return {
        "F_obs": list(tpack["F_obs"]),
        "allowed_species": list(tpack["all_eval_species"]),
        "sp_to_idx_all": dict(tpack["sp_to_idx"]),
        "sp_to_idx_pure": dict(tpack["f_to_idx"]),
        "X_all": tpack["X_all"],
        "sp_scales_d": tpack["sp_scales_d"],
        "win_specs": win_specs,
        "sp_scales_i": tpack["sp_scales_i"],
        "y_joint": tpack["y_joint"],
    }


def _reaction_screen_columns(
    rx: dict[str, Any],
    screen_pack: dict[str, Any],
) -> list[np.ndarray] | None:
    """Computes 1 (irreversible) or 2 (reversible) unit-norm linear design columns for fast NNLS screening."""
    F_obs = screen_pack["F_obs"]
    sp_to_pure = screen_pack["sp_to_idx_pure"]
    sp_to_all = screen_pack["sp_to_idx_all"]
    X_all = screen_pack["X_all"]
    sp_scales_d = screen_pack["sp_scales_d"]
    win_specs = screen_pack["win_specs"]
    sp_scales_i = screen_pack["sp_scales_i"]

    stoich = np.zeros(len(F_obs), dtype=np.float64)
    for sp, mult in _unpack_stoich_list(rx.get("reactants", [])):
        if sp in sp_to_pure:
            stoich[sp_to_pure[sp]] -= float(mult)
    for sp, mult in _unpack_stoich_list(rx.get("products", [])):
        if sp in sp_to_pure:
            stoich[sp_to_pure[sp]] += float(mult)
    if np.all(stoich == 0.0):
        return None

    trap_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    def _build_col(is_rev_branch: bool) -> np.ndarray | None:
        st_vec = -stoich if is_rev_branch else stoich
        chunks: list[np.ndarray] = []
        if X_all.shape[0] > 0:
            v_f, v_r = eval_v21_kinetic_terms(rx, X_all, sp_to_all)
            v_use = v_r if is_rev_branch else v_f
            if v_use is None or not np.all(np.isfinite(v_use)):
                return None
            chunks.append(((v_use[:, None] * st_vec[None, :]) / sp_scales_d[None, :]).ravel())
        if win_specs:
            int_f = np.zeros(len(win_specs), dtype=np.float64)
            for w_i, ws in enumerate(win_specs):
                vf_s, vr_s = eval_v21_kinetic_terms(rx, ws["X_seg_all"], sp_to_all)
                vu_s = vr_s if is_rev_branch else vf_s
                if vu_s is None or not np.all(np.isfinite(vu_s)):
                    return None
                int_f[w_i] = float(trap_fn(vu_s, ws["t_seg"]))
            chunks.append(((int_f[:, None] * st_vec[None, :]) / sp_scales_i[None, :]).ravel())
        if not chunks:
            return None
        flat = np.concatenate(chunks)
        nrm = float(np.linalg.norm(flat))
        if not math.isfinite(nrm) or nrm < 1e-12:
            return None
        return flat / nrm

    c_fwd = _build_col(False)
    if c_fwd is None:
        return None
    kspec = rx.get("kinetic_spec") or {}
    if kspec.get("kind") == "reversible_mass_action" or rx.get("reversible", False):
        c_rev = _build_col(True)
        if c_rev is not None:
            return [c_fwd, c_rev]
    return [c_fwd]


# ---------------------------------------------------------------------------
# 5. Matched-Budget Joint-Pair + Singleton 2-Reaction Native Rival (P0-8)
# ---------------------------------------------------------------------------

def _make_budgeted_simulate_fn(
    sedml: SedmlSpec,
    budget: NumericalBudget | None,
) -> Callable[[str, dict[str, float] | None, int], dict[str, Any] | None] | None:
    """Wraps `simulate_sbml` so EVERY structural compile and forward integration charges `budget` fail-closed."""
    if budget is None:
        return None

    def _sim_fn(xml_str: str, ov: dict[str, float] | None, n_pts: int) -> dict[str, Any] | None:
        s_hash = canonical_structure_hash(xml_str)
        if not budget.charge_compile(s_hash):
            return None
        xml_hash = hashlib.sha256(xml_str.encode("utf-8")).hexdigest()[:16]
        ov_part = "|".join(f"{k}={float(v):.12g}" for k, v in sorted((ov or {}).items())) or "baseline"
        ckey = f"v21_tp|{xml_hash}|{ov_part}|{n_pts}"
        if ckey in budget._sim_cache:
            budget.cache_hits += 1
            return budget._sim_cache[ckey]
        if not budget.admit_and_charge_forward_sim(1):
            return None
        try:
            res = simulate_sbml(xml_str, sedml, initial_conc_overrides=ov, max_points=n_pts)
            budget._sim_cache[ckey] = res
            return res
        except Exception:
            return None

    return _sim_fn


def fit_matched_budget_native_2rxn_rival(
    broker_or_partial_xml: Any,
    observations: Sequence[dict[str, Any]],
    F_obs: Sequence[str],
    allowed_species: Sequence[str],
    boundary_species: Sequence[str],
    sp_meds: dict[str, float],
    existing_rpm: set[Any],
    *,
    sedml: SedmlSpec | None = None,
    base_rxns: Sequence[dict[str, Any]] | None = None,
    single_lib: Sequence[dict[str, Any]] | None = None,
    step_beam_k: int = 6,
    max_single_ode_fits: int = 4,
    search_mode: str = "joint_connected_pairs_plus_singletons",
    hard_tminus_check: bool = False,
    polish_all: bool | None = None,
    budget: NumericalBudget | None = None,
) -> dict[str, Any]:
    """
    Fair Matched-Budget 2-Reaction Native Rival (`03_web_diagnosis.md` Q2.4 & Codex P0-8):
      - Uses the FULL v2.1 reaction dictionary (`max_species_for_3way = max(5, len(F_obs))`).
      - Default `search_mode="joint_connected_pairs_plus_singletons"` (used on ALL Recipient counterfactuals):
        runs JOINT 2-reaction connected pair screening (`_discover_connected_2rxn_candidates_on_train`,
        NEVER handicapped to fixing a greedy singleton first!) alongside top single-reaction fits.
      - Optional `search_mode="sequential_1at_a_time"` (used ONLY on Donor extraction to verify that an
        admitted connected 2-reaction motif is non-decomposable into sequential 1-reaction additions):
        evaluates top `step_beam_k` singletons in step 1 (all polished), then top `step_beam_k` second
        reactions on top of the best step-1 reaction (all polished).
      - Polishes EVERY evaluated candidate identically (`polish=do_polish`) when polishing is enabled,
        charging EVERY support eval, compile, and forward simulation to `budget`.
    """
    is_broker = not isinstance(broker_or_partial_xml, str)
    partial_xml = broker_or_partial_xml.partial_xml if is_broker else str(broker_or_partial_xml)
    eff_budget = budget if budget is not None else (getattr(broker_or_partial_xml, "budget", None) if is_broker else None)
    eff_sed = sedml if sedml is not None else getattr(broker_or_partial_xml, "sedml", SedmlSpec(0.0, 0.0, 10.0, 100))
    sim_fn = None if is_broker else _make_budgeted_simulate_fn(eff_sed, eff_budget)
    sup_fn = (eff_budget.charge_support_eval if (eff_budget is not None and not is_broker) else None)
    do_polish = (not is_broker) if polish_all is None else bool(polish_all)

    base_list = list(base_rxns or [])
    ctx = extract_public_species_context(partial_xml, observations)

    if single_lib is None:
        single_lib = build_v21_single_reaction_library(
            allowed_species=allowed_species,
            pure_species=F_obs,
            boundary_species=boundary_species,
            sp_meds=sp_meds,
            existing_rpm=existing_rpm,
            max_species_for_3way=max(5, len(F_obs)),
        )

    base_fit_raw = fit_v21_reaction_bundle(
        broker_or_partial_xml,
        base_list,
        list(observations),
        list(F_obs),
        list(allowed_species),
        list(boundary_species),
        sp_meds,
        existing_rpm,
        sedml=eff_sed,
        simulate_fn=sim_fn,
        charge_support_fn=sup_fn,
        hard_tminus_check=hard_tminus_check,
        polish=do_polish if base_list else False,
    )
    best_overall = _unpack_v21_fit(base_fit_raw, partial_xml)
    if not best_overall["valid"]:
        return {
            **best_overall,
            "native_search_mode": search_mode,
            "pair_ode_fits_evaluated": 0,
            "single_ode_fits_evaluated": 0,
            "bundle_fits_evaluated": 0,
            "budget_exhausted": bool(eff_budget is not None and eff_budget.exhausted()),
        }

    screen_pack = _build_v21_linear_screen_pack(partial_xml, ctx, observations, base_reactions=base_list)
    y = screen_pack["y_joint"]
    y2 = float(np.dot(y, y))
    if y2 < 1e-12 or not single_lib:
        return {
            **best_overall,
            "native_search_mode": search_mode,
            "pair_ode_fits_evaluated": 0,
            "single_ode_fits_evaluated": 0,
            "bundle_fits_evaluated": 0,
            "budget_exhausted": False,
        }

    if eff_budget is not None and not eff_budget.charge_support_eval(min(len(single_lib), 64)):
        return {
            **best_overall,
            "valid": False,
            "reason": "support_budget_exhausted_in_native_screen",
            "native_search_mode": search_mode,
            "pair_ode_fits_evaluated": 0,
            "single_ode_fits_evaluated": 0,
            "bundle_fits_evaluated": 0,
            "budget_exhausted": True,
        }

    pair_fits = 0
    single_fits = 0
    budget_hit = False

    if search_mode == "sequential_1at_a_time":
        # Sequential 1-at-a-time 2-reaction search (every step-1 & step-2 candidate polished identically!)
        cand_s1: list[tuple[float, int]] = []
        for idx_c, rx in enumerate(single_lib):
            cols = _reaction_screen_columns(rx, screen_pack)
            if cols is None:
                continue
            if len(cols) == 1:
                proj = max(0.0, float(np.dot(cols[0], y)))
                r2_1 = (proj * proj) / y2
            else:
                _, rn = nnls(np.column_stack(cols), y)
                r2_1 = max(0.0, 1.0 - float(rn * rn) / y2)
            if r2_1 > 1e-6:
                cand_s1.append((r2_1, idx_c))
        cand_s1.sort(key=lambda t: (-t[0], t[1]))

        best_step1: dict[str, Any] | None = None
        best_step1_rx: dict[str, Any] | None = None
        for _, idx_c in cand_s1[:step_beam_k]:
            if eff_budget is not None and eff_budget.exhausted():
                budget_hit = True
                break
            rx1 = single_lib[idx_c]
            raw_1 = fit_v21_reaction_bundle(
                broker_or_partial_xml,
                base_list + [rx1],
                list(observations),
                list(F_obs),
                list(allowed_species),
                list(boundary_species),
                sp_meds,
                existing_rpm,
                sedml=eff_sed,
                simulate_fn=sim_fn,
                charge_support_fn=sup_fn,
                hard_tminus_check=hard_tminus_check,
                polish=do_polish,
            )
            fit_1 = _unpack_v21_fit(raw_1, partial_xml)
            if raw_1.get("reason") in ("budget_exhausted_before_fit", "support_budget_exhausted", "simulation_failed_or_budget_exhausted") and (eff_budget is not None and eff_budget.exhausted()):
                budget_hit = True
                break
            single_fits += 1
            if not fit_1["valid"] or (hard_tminus_check and not fit_1["hard_tminus_ok"]):
                continue
            if fit_1["train_smape"] < best_overall["train_smape"] - 1e-9:
                best_overall = fit_1
            if best_step1 is None or fit_1["train_smape"] < best_step1["train_smape"] - 1e-9:
                best_step1 = fit_1
                best_step1_rx = rx1

        if not budget_hit and best_step1 is not None and best_step1_rx is not None:
            step1_rxns = list(best_step1["reactions"]) if len(best_step1["reactions"]) == len(base_list) + 1 else (base_list + [best_step1_rx])
            spack2 = _build_v21_linear_screen_pack(partial_xml, ctx, observations, base_reactions=step1_rxns)
            y_2 = spack2["y_joint"]
            y2_2 = float(np.dot(y_2, y_2))
            if y2_2 >= 1e-12:
                used_keys = {make_v21_reaction_exec_key(r) for r in step1_rxns}
                cand_s2: list[tuple[float, int]] = []
                for idx_c, rx2 in enumerate(single_lib):
                    if make_v21_reaction_exec_key(rx2) in used_keys:
                        continue
                    cols2 = _reaction_screen_columns(rx2, spack2)
                    if cols2 is None:
                        continue
                    if len(cols2) == 1:
                        proj2 = max(0.0, float(np.dot(cols2[0], y_2)))
                        r2_2 = (proj2 * proj2) / y2_2
                    else:
                        _, rn2 = nnls(np.column_stack(cols2), y_2)
                        r2_2 = max(0.0, 1.0 - float(rn2 * rn2) / y2_2)
                    if r2_2 > 1e-6:
                        cand_s2.append((r2_2, idx_c))
                cand_s2.sort(key=lambda t: (-t[0], t[1]))

                for _, idx_c in cand_s2[:step_beam_k]:
                    if eff_budget is not None and eff_budget.exhausted():
                        budget_hit = True
                        break
                    raw_2 = fit_v21_reaction_bundle(
                        broker_or_partial_xml,
                        step1_rxns + [single_lib[idx_c]],
                        list(observations),
                        list(F_obs),
                        list(allowed_species),
                        list(boundary_species),
                        sp_meds,
                        existing_rpm,
                        sedml=eff_sed,
                        simulate_fn=sim_fn,
                        charge_support_fn=sup_fn,
                        hard_tminus_check=hard_tminus_check,
                        polish=do_polish,
                    )
                    fit_2 = _unpack_v21_fit(raw_2, partial_xml)
                    if raw_2.get("reason") in ("budget_exhausted_before_fit", "support_budget_exhausted", "simulation_failed_or_budget_exhausted") and (eff_budget is not None and eff_budget.exhausted()):
                        budget_hit = True
                        break
                    pair_fits += 1
                    if not fit_2["valid"] or (hard_tminus_check and not fit_2["hard_tminus_ok"]):
                        continue
                    if fit_2["train_smape"] < best_overall["train_smape"] - 1e-9:
                        best_overall = fit_2
    else:
        # 1. Joint 2-reaction connected pair screening (top `step_beam_k` pairs evaluated with full polishing!)
        joint_pairs = _discover_connected_2rxn_candidates_on_train(
            single_lib,
            screen_pack,
            max_candidates=max(1, int(step_beam_k)),
        )

        for rx_a, rx_b, _, _ in joint_pairs[:step_beam_k]:
            if eff_budget is not None and eff_budget.exhausted():
                budget_hit = True
                break
            raw_p = fit_v21_reaction_bundle(
                broker_or_partial_xml,
                base_list + [rx_a, rx_b],
                list(observations),
                list(F_obs),
                list(allowed_species),
                list(boundary_species),
                sp_meds,
                existing_rpm,
                sedml=eff_sed,
                simulate_fn=sim_fn,
                charge_support_fn=sup_fn,
                hard_tminus_check=hard_tminus_check,
                polish=do_polish,
            )
            fit_p = _unpack_v21_fit(raw_p, partial_xml)
            if raw_p.get("reason") in ("budget_exhausted_before_fit", "support_budget_exhausted", "simulation_failed_or_budget_exhausted") and (eff_budget is not None and eff_budget.exhausted()):
                budget_hit = True
                break
            pair_fits += 1
            if not fit_p["valid"]:
                continue
            if hard_tminus_check and not fit_p["hard_tminus_ok"]:
                continue
            if fit_p["train_smape"] < best_overall["train_smape"] - 1e-9:
                best_overall = fit_p

        # 2. Also evaluate top `max_single_ode_fits` singletons (with identical polishing) so 1-rxn solutions compete fairly
        if not budget_hit and max_single_ode_fits > 0:
            cand_1: list[tuple[float, int]] = []
            for idx_c, rx in enumerate(single_lib):
                cols = _reaction_screen_columns(rx, screen_pack)
                if cols is None:
                    continue
                if len(cols) == 1:
                    proj = max(0.0, float(np.dot(cols[0], y)))
                    r2_1 = (proj * proj) / y2
                else:
                    _, rn = nnls(np.column_stack(cols), y)
                    r2_1 = max(0.0, 1.0 - float(rn * rn) / y2)
                if r2_1 > 1e-6:
                    cand_1.append((r2_1, idx_c))
            cand_1.sort(key=lambda t: (-t[0], t[1]))
            for _, idx_c in cand_1[:max_single_ode_fits]:
                if eff_budget is not None and eff_budget.exhausted():
                    budget_hit = True
                    break
                raw_1 = fit_v21_reaction_bundle(
                    broker_or_partial_xml,
                    base_list + [single_lib[idx_c]],
                    list(observations),
                    list(F_obs),
                    list(allowed_species),
                    list(boundary_species),
                    sp_meds,
                    existing_rpm,
                    sedml=eff_sed,
                    simulate_fn=sim_fn,
                    charge_support_fn=sup_fn,
                    hard_tminus_check=hard_tminus_check,
                    polish=do_polish,
                )
                fit_1 = _unpack_v21_fit(raw_1, partial_xml)
                if raw_1.get("reason") in ("budget_exhausted_before_fit", "support_budget_exhausted", "simulation_failed_or_budget_exhausted") and (eff_budget is not None and eff_budget.exhausted()):
                    budget_hit = True
                    break
                single_fits += 1
                if not fit_1["valid"]:
                    continue
                if hard_tminus_check and not fit_1["hard_tminus_ok"]:
                    continue
                if fit_1["train_smape"] < best_overall["train_smape"] - 1e-9:
                    best_overall = fit_1

    return {
        **best_overall,
        "native_search_mode": search_mode,
        "pair_ode_fits_evaluated": pair_fits,
        "single_ode_fits_evaluated": single_fits,
        "bundle_fits_evaluated": pair_fits + single_fits,
        "budget_exhausted": budget_hit or bool(eff_budget is not None and eff_budget.exhausted()),
    }


def compute_normalized_derivative_residual_rms(
    partial_xml: str,
    observations: Sequence[dict[str, Any]],
    *,
    base_reactions: Sequence[dict[str, Any]] | None = None,
) -> dict[str, float]:
    """
    Computes scale-normalized derivative-residual RMS per pure floating species:
      `rms_i = sqrt(mean(((dX_obs/dt - dX_scaf/dt)_i / scale_i)^2))`
    where `scale_i = sqrt(mean((dX_obs/dt)_i^2)) + 1e-4`.
    """
    ref_xml = _build_base_xml_for_residual(partial_xml, base_reactions)
    ctx = extract_public_species_context(ref_xml, observations)
    F_obs = ctx["F_obs"]
    obs_list = [o for o in observations if isinstance(o, dict) and "conc" in o]
    if not F_obs or ctx["D_true"].shape[0] == 0:
        return {sp: 0.0 for sp in F_obs}
    D_true = ctx["D_true"]
    D_part = (
        _eval_partial_rates_at_states(ref_xml, F_obs, obs_list)
        if ctx["info"]["num_reactions"] > 0
        else np.zeros_like(D_true)
    )
    R_deriv = D_true - D_part
    sp_scale = np.maximum(
        np.sqrt(np.mean(D_true ** 2, axis=0)),
        np.sqrt(np.mean(D_part ** 2, axis=0)),
    ) + 1e-4
    rms = np.sqrt(np.mean((R_deriv / sp_scale[None, :]) ** 2, axis=0))
    return {F_obs[i]: float(rms[i]) for i in range(len(F_obs))}


def expand_v21_library_over_km_mults(
    base_lib: Sequence[dict[str, Any]],
    *,
    allowed_species: Sequence[str],
    pure_species: Sequence[str],
    boundary_species: Sequence[str],
    sp_meds: dict[str, float],
    existing_rpm: set[Any],
    km_mults: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
    exporter_policy: str = "preserve",
) -> list[dict[str, Any]]:
    """
    Expands saturating v2.1 reaction templates (`mm`, `hill_act`, `hill_rep`, `saturating_auto`,
    `inhib_conv`, `hill_mod_conv`) over `km_mult in km_mults` while keeping non-saturating laws
    deduplicated by `make_v21_reaction_exec_key`.
    """
    expanded: list[dict[str, Any]] = []
    seen_ek: set[Any] = set()
    allowed_l = list(allowed_species)
    pure_l = list(pure_species)
    bnd_l = list(boundary_species)

    for rx in base_lib:
        kspec = dict(rx.get("kinetic_spec") or {})
        kind = str(kspec.get("kind", "mass_action"))
        if kind in ("mass_action", "reversible_mass_action"):
            ek = make_v21_reaction_exec_key(rx)
            if ek not in seen_ek:
                seen_ek.add(ek)
                expanded.append(rx)
            continue

        for mult in km_mults:
            m_val = float(mult)
            ks_new = dict(kspec)
            ks_new["km_mult"] = m_val
            if kind == "mm":
                dv = str(ks_new["denom_var"])
                ks_new["km"] = sp_meds.get(dv, 1.0) * m_val
            elif kind in ("hill_act", "hill_rep"):
                vv = str(ks_new["var"])
                ks_new["km2"] = (sp_meds.get(vv, 1.0) * m_val) ** 2
            elif kind == "saturating_auto":
                vv = str(ks_new["var"])
                ks_new["km"] = sp_meds.get(vv, 1.0) * m_val
            elif kind == "inhib_conv":
                mv = str(ks_new["mod_var"])
                ks_new["km"] = sp_meds.get(mv, 1.0) * m_val
            elif kind == "hill_mod_conv":
                mv = str(ks_new["mod_var"])
                ks_new["km2"] = (sp_meds.get(mv, 1.0) * m_val) ** 2

            raw_new = {
                "reactants": rx.get("reactants", []),
                "products": rx.get("products", []),
                "declared_modifiers": rx.get("declared_modifiers", []),
                "modifiers": rx.get("modifiers", rx.get("declared_modifiers", [])),
                "kinetic_spec": ks_new,
                "reversible": bool(rx.get("reversible", False)),
                "shared_param_group": rx.get("shared_param_group"),
            }
            norm_rx, st = normalize_v21_reaction_spec(
                raw_new,
                allowed_species=allowed_l,
                pure_species=pure_l,
                boundary_species=bnd_l,
                sp_meds=sp_meds,
                existing_rpm=existing_rpm,
                exporter_policy=exporter_policy,
            )
            if norm_rx is not None and st == "ok":
                ek = make_v21_reaction_exec_key(norm_rx)
                if ek not in seen_ek:
                    seen_ek.add(ek)
                    expanded.append(norm_rx)
    return expanded


def run_residual_focused_joint_native_search(
    broker_or_partial_xml: Any,
    observations: Sequence[dict[str, Any]],
    F_obs: Sequence[str] | None = None,
    allowed_species: Sequence[str] | None = None,
    boundary_species: Sequence[str] | None = None,
    sp_meds: dict[str, float] | None = None,
    existing_rpm: set[Any] | None = None,
    *,
    sedml: SedmlSpec | None = None,
    base_rxns: Sequence[dict[str, Any]] | None = None,
    residual_rms_rel_threshold: float = 0.10,
    km_mults: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
    step_beam_k: int = 6,
    max_single_ode_fits: int = 4,
    hard_tminus_check: bool = True,
    polish_all: bool | None = None,
    budget: NumericalBudget | None = None,
    exporter_policy: str = "preserve",
) -> dict[str, Any]:
    """
    Residual-Focused Joint Multi-Reaction Native Synthesis (`v2.1` Dialectical Native Engine):
      1. Computes normalized derivative-residual RMS per species relative to `partial_xml` (+ `base_rxns`)
         and focuses candidate generation on active species with `rms >= residual_rms_rel_threshold * max_rms`
         (`0.10` by default, cleanly ignoring zero-residual downstream reporters).
      2. Expands surviving saturating laws over `km_mult in km_mults` (`{0.5, 1.0, 2.0, 4.0}`), charging
         every screened variant strictly to `NumericalBudget`.
      3. Evaluates top `step_beam_k` (`6`) joint connected 2-reaction pairs AND top `max_single_ode_fits`
         (`4`) singletons with symmetric polishing (`polish_all`) and optional `hard_tminus_check`.
      4. Returns the best fitted bundle plus `evaluated_candidates` (all valid evaluated pair & singleton fits).
    """
    is_broker = not isinstance(broker_or_partial_xml, str)
    partial_xml = broker_or_partial_xml.partial_xml if is_broker else str(broker_or_partial_xml)
    eff_budget = budget if budget is not None else (getattr(broker_or_partial_xml, "budget", None) if is_broker else None)
    eff_sed = sedml if sedml is not None else getattr(broker_or_partial_xml, "sedml", SedmlSpec(0.0, 0.0, 10.0, 100))
    sim_fn = None if is_broker else _make_budgeted_simulate_fn(eff_sed, eff_budget)
    sup_fn = (eff_budget.charge_support_eval if (eff_budget is not None and not is_broker) else None)
    do_polish = True if polish_all is None else bool(polish_all)

    base_list = list(base_rxns or [])
    ctx = extract_public_species_context(partial_xml, observations)
    eff_F = list(F_obs) if F_obs is not None else list(ctx["F_obs"])
    eff_bnd = list(boundary_species) if boundary_species is not None else list(ctx["boundary_species"])
    eff_allowed = list(allowed_species) if allowed_species is not None else list(ctx["allowed_species"])
    eff_meds = dict(sp_meds) if sp_meds is not None else dict(ctx["sp_meds"])
    eff_rpm = set(existing_rpm) if existing_rpm is not None else set(ctx["existing_rpm"])

    rms_by_sp = compute_normalized_derivative_residual_rms(
        partial_xml,
        observations,
        base_reactions=base_list,
    )
    max_rms = max((rms_by_sp.get(sp, 0.0) for sp in eff_F), default=0.0)
    if max_rms > 1e-10 and residual_rms_rel_threshold > 0.0:
        cutoff = float(residual_rms_rel_threshold) * max_rms
        active_pure = [
            sp for sp in sorted(eff_F, key=lambda s: (-rms_by_sp.get(s, 0.0), s))
            if rms_by_sp.get(sp, 0.0) >= cutoff
        ]
        if not active_pure:
            active_pure = list(eff_F)
    else:
        active_pure = list(eff_F)

    active_allowed = sorted(set(active_pure) | (set(eff_bnd) & set(eff_allowed)))
    base_single_lib = build_v21_single_reaction_library(
        allowed_species=active_allowed,
        pure_species=active_pure,
        boundary_species=eff_bnd,
        sp_meds=eff_meds,
        existing_rpm=eff_rpm,
        max_species_for_3way=max(5, len(active_pure)),
        exporter_policy=exporter_policy,
    )
    expanded_lib = expand_v21_library_over_km_mults(
        base_single_lib,
        allowed_species=active_allowed,
        pure_species=active_pure,
        boundary_species=eff_bnd,
        sp_meds=eff_meds,
        existing_rpm=eff_rpm,
        km_mults=km_mults,
        exporter_policy=exporter_policy,
    )

    base_fit_raw = fit_v21_reaction_bundle(
        broker_or_partial_xml,
        base_list,
        list(observations),
        eff_F,
        eff_allowed,
        eff_bnd,
        eff_meds,
        eff_rpm,
        sedml=eff_sed,
        simulate_fn=sim_fn,
        charge_support_fn=sup_fn,
        hard_tminus_check=hard_tminus_check,
        polish=(do_polish if base_list else False),
    )
    best_overall = _unpack_v21_fit(base_fit_raw, partial_xml)
    evaluated_candidates: list[dict[str, Any]] = []
    if best_overall["valid"] and (not hard_tminus_check or best_overall["hard_tminus_ok"]):
        evaluated_candidates.append(best_overall)

    screen_pack = _build_v21_linear_screen_pack(partial_xml, ctx, observations, base_reactions=base_list)
    y = screen_pack["y_joint"]
    y2 = float(np.dot(y, y))
    if y2 < 1e-12 or not expanded_lib:
        return {
            **best_overall,
            "active_residual_species": active_pure,
            "residual_rms_by_species": rms_by_sp,
            "library_size_screened": len(expanded_lib),
            "evaluated_candidates": evaluated_candidates,
            "native_search_mode": "residual_focused_joint_pairs_plus_singletons",
            "pair_ode_fits_evaluated": 0,
            "single_ode_fits_evaluated": 0,
            "bundle_fits_evaluated": 0,
            "budget_exhausted": bool(eff_budget is not None and eff_budget.exhausted()),
        }

    # Charge EVERY screened reaction variant in `expanded_lib` strictly to support budget!
    if eff_budget is not None and not eff_budget.charge_support_eval(max(1, len(expanded_lib))):
        return {
            **best_overall,
            "valid": False,
            "reason": "support_budget_exhausted_in_residual_focused_screen",
            "active_residual_species": active_pure,
            "residual_rms_by_species": rms_by_sp,
            "library_size_screened": len(expanded_lib),
            "evaluated_candidates": evaluated_candidates,
            "native_search_mode": "residual_focused_joint_pairs_plus_singletons",
            "pair_ode_fits_evaluated": 0,
            "single_ode_fits_evaluated": 0,
            "bundle_fits_evaluated": 0,
            "budget_exhausted": True,
        }

    joint_pairs = _discover_connected_2rxn_candidates_on_train(
        expanded_lib,
        screen_pack,
        max_candidates=max(1, int(step_beam_k)),
        diversify_by_topology=True,
    )

    pair_fits = 0
    single_fits = 0
    budget_hit = False
    best_eligible: dict[str, Any] | None = (
        best_overall if (best_overall["valid"] and (not hard_tminus_check or best_overall["hard_tminus_ok"])) else None
    )

    for rx_a, rx_b, _, _ in joint_pairs[:step_beam_k]:
        if eff_budget is not None and eff_budget.exhausted():
            budget_hit = True
            break
        raw_p = fit_v21_reaction_bundle(
            broker_or_partial_xml,
            base_list + [rx_a, rx_b],
            list(observations),
            eff_F,
            eff_allowed,
            eff_bnd,
            eff_meds,
            eff_rpm,
            sedml=eff_sed,
            simulate_fn=sim_fn,
            charge_support_fn=sup_fn,
            hard_tminus_check=hard_tminus_check,
            polish=do_polish,
        )
        fit_p = _unpack_v21_fit(raw_p, partial_xml)
        if raw_p.get("reason") in ("budget_exhausted_before_fit", "support_budget_exhausted", "simulation_failed_or_budget_exhausted") and (eff_budget is not None and eff_budget.exhausted()):
            budget_hit = True
            break
        pair_fits += 1
        if not fit_p["valid"]:
            continue
        if hard_tminus_check and not fit_p["hard_tminus_ok"]:
            continue
        evaluated_candidates.append(fit_p)
        if best_eligible is None or fit_p["train_smape"] < best_eligible["train_smape"] - 1e-9:
            best_eligible = fit_p

    if not budget_hit and max_single_ode_fits > 0:
        cand_1: list[tuple[float, int]] = []
        for idx_c, rx in enumerate(expanded_lib):
            cols = _reaction_screen_columns(rx, screen_pack)
            if cols is None:
                continue
            if len(cols) == 1:
                proj = max(0.0, float(np.dot(cols[0], y)))
                r2_1 = (proj * proj) / y2
            else:
                _, rn = nnls(np.column_stack(cols), y)
                r2_1 = max(0.0, 1.0 - float(rn * rn) / y2)
            if r2_1 > 1e-6:
                cand_1.append((r2_1, idx_c))
        cand_1.sort(key=lambda t: (-t[0], t[1]))

        for _, idx_c in cand_1[:max_single_ode_fits]:
            if eff_budget is not None and eff_budget.exhausted():
                budget_hit = True
                break
            raw_1 = fit_v21_reaction_bundle(
                broker_or_partial_xml,
                base_list + [expanded_lib[idx_c]],
                list(observations),
                eff_F,
                eff_allowed,
                eff_bnd,
                eff_meds,
                eff_rpm,
                sedml=eff_sed,
                simulate_fn=sim_fn,
                charge_support_fn=sup_fn,
                hard_tminus_check=hard_tminus_check,
                polish=do_polish,
            )
            fit_1 = _unpack_v21_fit(raw_1, partial_xml)
            if raw_1.get("reason") in ("budget_exhausted_before_fit", "support_budget_exhausted", "simulation_failed_or_budget_exhausted") and (eff_budget is not None and eff_budget.exhausted()):
                budget_hit = True
                break
            single_fits += 1
            if not fit_1["valid"]:
                continue
            if hard_tminus_check and not fit_1["hard_tminus_ok"]:
                continue
            evaluated_candidates.append(fit_1)
            if best_eligible is None or fit_1["train_smape"] < best_eligible["train_smape"] - 1e-9:
                best_eligible = fit_1

    winner = best_eligible if best_eligible is not None else best_overall
    return {
        **winner,
        "active_residual_species": active_pure,
        "residual_rms_by_species": rms_by_sp,
        "library_size_screened": len(expanded_lib),
        "evaluated_candidates": evaluated_candidates,
        "native_search_mode": "residual_focused_joint_pairs_plus_singletons",
        "pair_ode_fits_evaluated": pair_fits,
        "single_ode_fits_evaluated": single_fits,
        "bundle_fits_evaluated": pair_fits + single_fits,
        "budget_exhausted": budget_hit or bool(eff_budget is not None and eff_budget.exhausted()),
    }


# ---------------------------------------------------------------------------
# 6. Canonical Connected 2-Reaction Motif Lifting & Instantiation Materializer
# ---------------------------------------------------------------------------

def _reaction_all_species_ordered(rx: dict[str, Any]) -> list[str]:
    ordered: list[str] = []

    def _push(sp: str) -> None:
        if sp and sp not in ordered:
            ordered.append(sp)

    for sp, _ in _unpack_stoich_list(rx.get("reactants", [])):
        _push(sp)
    for sp, _ in _unpack_stoich_list(rx.get("products", [])):
        _push(sp)
    for sp in _collect_kinetic_spec_species(rx.get("kinetic_spec") or {}):
        _push(sp)
    for sp in rx.get("declared_modifiers") or rx.get("modifiers") or []:
        _push(str(sp))
    return ordered


def _abstract_one_reaction_with_role_map(
    rx: dict[str, Any],
    sp_to_role: dict[str, str],
    canonical_shared_group: str | None,
) -> dict[str, Any]:
    r_roles = [[sp_to_role[sp], int(mult)] for sp, mult in _unpack_stoich_list(rx.get("reactants", []))]
    p_roles = [[sp_to_role[sp], int(mult)] for sp, mult in _unpack_stoich_list(rx.get("products", []))]
    decl_mods = [sp_to_role[str(sp)] for sp in (rx.get("declared_modifiers") or rx.get("modifiers") or [])]

    kspec = rx.get("kinetic_spec") or {"kind": "mass_action", "kinetic_terms": []}
    kind = str(kspec["kind"])
    ak: dict[str, Any] = {"kind": kind}
    if "km_mult" in kspec and kind not in ("mass_action", "reversible_mass_action"):
        ak["km_mult"] = round(float(kspec["km_mult"]), 4)

    def _map_terms(raw_terms: Sequence[Any]) -> list[list[Any]]:
        mapped = []
        for item in raw_terms:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                mapped.append([sp_to_role[str(item[0])], int(round(float(item[1])))])
            else:
                mapped.append([sp_to_role[str(item)], 1])
        return mapped

    if kind == "mass_action":
        terms = kspec.get("kinetic_terms")
        if terms is None:
            terms = [(sp, mult) for sp, mult in _unpack_stoich_list(rx.get("reactants", []))]
        ak["kinetic_role_terms"] = _map_terms(terms)
    elif kind == "reversible_mass_action":
        ak["fwd_role_terms"] = _map_terms(kspec.get("fwd_terms", []))
        ak["rev_role_terms"] = _map_terms(kspec.get("rev_terms", []))
    elif kind == "mm":
        nterms = kspec.get("num_terms")
        if nterms is None:
            nterms = [(s, 1) for s in kspec.get("num_vars", [])]
        ak["num_role_terms"] = _map_terms(nterms)
        ak["denom_role"] = sp_to_role[str(kspec["denom_var"])]
    elif kind in ("hill_act", "hill_rep", "saturating_auto"):
        ak["base_role_terms"] = _map_terms(kspec.get("base_terms", []))
        ak["var_role"] = sp_to_role[str(kspec["var"])]
    elif kind in ("inhib_conv", "hill_mod_conv"):
        bterms = kspec.get("base_terms")
        if bterms is None and "r0" in kspec:
            bterms = [(str(kspec["r0"]), 1)]
        ak["base_role_terms"] = _map_terms(bterms or [])
        r0_sp = str(kspec.get("r0") or (bterms[0][0] if bterms else _unpack_stoich_list(rx["reactants"])[0][0]))
        ak["r0_role"] = sp_to_role[r0_sp]
        ak["mod_role"] = sp_to_role[str(kspec["mod_var"])]
    else:
        raise ValueError(f"Unsupported v2.1 kinetic kind during motif abstraction: {kind}")

    return {
        "reactants": r_roles,
        "products": p_roles,
        "declared_modifier_roles": decl_mods,
        "reversible": bool(kind == "reversible_mass_action" or rx.get("reversible", False)),
        "shared_param_group": canonical_shared_group,
        "abstract_kinetic_spec": ak,
    }


def lift_connected_pair_to_v21_motif(
    rx0: dict[str, Any],
    rx1: dict[str, Any],
    donor_info: dict[str, Any],
    trigger_residual_signature: dict[str, Any],
) -> ConnectedTwoReactionMotif:
    """
    Canonicalizes `(rx0, rx1)` across both reaction orderings `[(rx0, rx1), (rx1, rx0)]` so isomorphic
    connected 2-reaction edits yield the exact same `motif_id`, with ZERO donor identifiers or values.
    """
    bnd_set = set(donor_info.get("boundary_species", []))
    sp_comp = donor_info.get("species_comp", {})
    sp_sub = donor_info.get("species_has_only_sub", {})

    g0 = rx0.get("shared_param_group")
    g1 = rx1.get("shared_param_group")
    has_shared_grp = bool(g0 is not None and g0 == g1)
    canon_grp = "G0" if has_shared_grp else None

    candidates_repr: list[tuple[str, dict[str, Any]]] = []
    for pair in ((rx0, rx1), (rx1, rx0)):
        ordered_sp: list[str] = []
        for rx in pair:
            for sp in _reaction_all_species_ordered(rx):
                if sp not in ordered_sp:
                    ordered_sp.append(sp)
        sp_to_role = {sp: f"R{i}" for i, sp in enumerate(ordered_sp)}
        roles = tuple(f"R{i}" for i in range(len(ordered_sp)))
        role_types = {
            f"R{i}": ("boundary" if sp in bnd_set else "pure_floating")
            for i, sp in enumerate(ordered_sp)
        }
        role_sub = {f"R{i}": bool(sp_sub.get(sp, False)) for i, sp in enumerate(ordered_sp)}
        same_comp: list[tuple[str, str]] = []
        for i in range(len(ordered_sp)):
            for j in range(i + 1, len(ordered_sp)):
                if sp_comp.get(ordered_sp[i]) == sp_comp.get(ordered_sp[j]):
                    same_comp.append((f"R{i}", f"R{j}"))

        arx0 = _abstract_one_reaction_with_role_map(pair[0], sp_to_role, canon_grp)
        arx1 = _abstract_one_reaction_with_role_map(pair[1], sp_to_role, canon_grp)
        shared = tuple(sorted(_roles_in_abstract_reaction(arx0) & _roles_in_abstract_reaction(arx1)))

        struct_payload = {
            "roles": list(roles),
            "role_types": role_types,
            "role_has_only_sub": role_sub,
            "same_comp_pairs": [list(p) for p in same_comp],
            "shared_roles": list(shared),
            "has_shared_param_group": has_shared_grp,
            "reactions": [arx0, arx1],
        }
        ser = json.dumps(struct_payload, sort_keys=True)
        candidates_repr.append((ser, struct_payload))

    candidates_repr.sort(key=lambda item: item[0])
    best_ser, best_payload = candidates_repr[0]

    # Recompute structural tags strictly on the anonymized reactions so zero donor specifics enter!
    clean_sig = dict(trigger_residual_signature)
    motif_hash = hashlib.sha256(
        json.dumps({"structure": json.loads(best_ser), "trigger": clean_sig}, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    return ConnectedTwoReactionMotif(
        motif_id=f"motif_{motif_hash}",
        roles=tuple(best_payload["roles"]),
        role_types=best_payload["role_types"],
        role_has_only_sub=best_payload["role_has_only_sub"],
        same_comp_pairs=tuple((p[0], p[1]) for p in best_payload["same_comp_pairs"]),
        shared_roles=tuple(best_payload["shared_roles"]),
        has_shared_param_group=best_payload["has_shared_param_group"],
        reactions=(best_payload["reactions"][0], best_payload["reactions"][1]),
        trigger_residual_signature=clean_sig,
    )


def materialize_motif_for_role_binding(
    motif: ConnectedTwoReactionMotif | dict[str, Any],
    role_map: dict[str, str],
    *,
    allowed_species: Sequence[str],
    pure_species: Sequence[str],
    boundary_species: Sequence[str],
    sp_meds: dict[str, float],
    existing_rpm: set[Any],
    exporter_policy: str = "preserve",
) -> list[dict[str, Any]] | None:
    """
    Instantiates a `ConnectedTwoReactionMotif` onto concrete recipient species using FRESH recipient
    `sp_meds` scales (NEVER donor parameters!). Returns `[norm_rx0, norm_rx1]` or `None` if invalid.
    """
    m_obj = motif if isinstance(motif, ConnectedTwoReactionMotif) else ConnectedTwoReactionMotif.from_dict(motif)
    out_rxns: list[dict[str, Any]] = []
    clean_mid_tok = re.sub(r"[^A-Za-z0-9_]", "", m_obj.motif_id)[-12:] or "m0"
    grp_tag = f"grp_{clean_mid_tok}" if m_obj.has_shared_param_group else None

    for arx in m_obj.reactions:
        reactants = [(role_map[str(r)], int(mult)) for r, mult in arx["reactants"]]
        products = [(role_map[str(r)], int(mult)) for r, mult in arx["products"]]
        decl_mods = [role_map[str(r)] for r in arx.get("declared_modifier_roles", [])]

        ak = arx["abstract_kinetic_spec"]
        kind = str(ak["kind"])
        mult = float(ak.get("km_mult", 1.0))

        def _bind_terms(r_terms: Sequence[Any]) -> list[tuple[str, int]]:
            return [(role_map[str(it[0])], int(it[1])) for it in r_terms]

        if kind == "mass_action":
            kspec: dict[str, Any] = {
                "kind": "mass_action",
                "kinetic_terms": _bind_terms(ak.get("kinetic_role_terms", [])),
            }
        elif kind == "reversible_mass_action":
            kspec = {
                "kind": "reversible_mass_action",
                "fwd_terms": _bind_terms(ak.get("fwd_role_terms", [])),
                "rev_terms": _bind_terms(ak.get("rev_role_terms", [])),
            }
        elif kind == "mm":
            dv = role_map[str(ak["denom_role"])]
            nt = _bind_terms(ak.get("num_role_terms", []))
            kspec = {
                "kind": "mm",
                "num_terms": nt,
                "num_vars": [sp for sp, _ in nt],
                "denom_var": dv,
                "km_mult": mult,
                "km": sp_meds[dv] * mult,
            }
        elif kind in ("hill_act", "hill_rep"):
            vv = role_map[str(ak["var_role"])]
            kspec = {
                "kind": kind,
                "base_terms": _bind_terms(ak.get("base_role_terms", [])),
                "var": vv,
                "km_mult": mult,
                "km2": (sp_meds[vv] * mult) ** 2,
            }
        elif kind == "saturating_auto":
            vv = role_map[str(ak["var_role"])]
            kspec = {
                "kind": "saturating_auto",
                "base_terms": _bind_terms(ak.get("base_role_terms", [])),
                "var": vv,
                "km_mult": mult,
                "km": sp_meds[vv] * mult,
            }
        elif kind == "inhib_conv":
            r0_v = role_map[str(ak["r0_role"])]
            mod_v = role_map[str(ak["mod_role"])]
            kspec = {
                "kind": "inhib_conv",
                "base_terms": _bind_terms(ak.get("base_role_terms", [[ak["r0_role"], 1]])),
                "r0": r0_v,
                "mod_var": mod_v,
                "km_mult": mult,
                "km": sp_meds[mod_v] * mult,
            }
        elif kind == "hill_mod_conv":
            r0_v = role_map[str(ak["r0_role"])]
            mod_v = role_map[str(ak["mod_role"])]
            kspec = {
                "kind": "hill_mod_conv",
                "base_terms": _bind_terms(ak.get("base_role_terms", [[ak["r0_role"], 1]])),
                "r0": r0_v,
                "mod_var": mod_v,
                "km_mult": mult,
                "km2": (sp_meds[mod_v] * mult) ** 2,
            }
        else:
            return None

        raw_rx = {
            "reactants": reactants,
            "products": products,
            "declared_modifiers": decl_mods,
            "modifiers": decl_mods,
            "kinetic_spec": kspec,
            "shared_param_group": grp_tag,
            "reversible": bool(arx.get("reversible", False)),
        }
        norm_rx, status = normalize_v21_reaction_spec(
            raw_rx,
            allowed_species=list(allowed_species),
            pure_species=list(pure_species),
            boundary_species=list(boundary_species),
            sp_meds=sp_meds,
            existing_rpm=existing_rpm,
            exporter_policy=exporter_policy,
        )
        if norm_rx is None or status != "ok":
            return None
        out_rxns.append(norm_rx)

    if len(out_rxns) != 2:
        return None
    if make_v21_reaction_exec_key(out_rxns[0]) == make_v21_reaction_exec_key(out_rxns[1]):
        return None
    return out_rxns


# ---------------------------------------------------------------------------
# 7. Strict Prospective Donor Admission Gate (`extract_and_admit_v21_motifs_from_donor`)
# ---------------------------------------------------------------------------

def _discover_connected_2rxn_candidates_on_train(
    single_lib: Sequence[dict[str, Any]],
    screen_pack: dict[str, Any],
    max_candidates: int = 14,
    *,
    diversify_by_topology: bool = False,
) -> list[tuple[dict[str, Any], dict[str, Any], float, float]]:
    """
    Fast vectorized/analytic 2-reaction joint NNLS synergy screener strictly on donor `(baseline, probe_1)`.
    Finds connected 2-reaction pairs `(rx_a, rx_b)` whose joint 2-reaction fit produces substantial
    non-additive synergy over BOTH single reactions (`joint_r2 - max(r2_a, r2_b) >= 0.015`), including
    optional `shared_param_group` coupled pairs.
    """
    y = screen_pack["y_joint"]
    y2 = float(np.dot(y, y))
    if y2 < 1e-12 or len(single_lib) < 2:
        return []

    items: list[tuple[int, dict[str, Any], list[np.ndarray], set[str], float]] = []
    for idx, rx in enumerate(single_lib):
        cols = _reaction_screen_columns(rx, screen_pack)
        if cols is None:
            continue
        sps = set(_reaction_all_species_ordered(rx))
        if not sps:
            continue
        if len(cols) == 1:
            c1 = max(0.0, float(np.dot(cols[0], y)))
            r2_1 = (c1 * c1) / y2
        else:
            _, rn = nnls(np.column_stack(cols), y)
            r2_1 = max(0.0, 1.0 - float(rn * rn) / y2)
        items.append((idx, rx, cols, sps, r2_1))

    scored_pairs: list[tuple[float, float, float, dict[str, Any], dict[str, Any]]] = []
    n_it = len(items)
    for a_i in range(n_it):
        _, rx_a, cols_a, sps_a, r2_a = items[a_i]
        rp_a = (
            tuple(sorted(sp for sp, _ in _unpack_stoich_list(rx_a.get("reactants", [])))),
            tuple(sorted(sp for sp, _ in _unpack_stoich_list(rx_a.get("products", [])))),
        )
        for b_i in range(a_i + 1, n_it):
            _, rx_b, cols_b, sps_b, r2_b = items[b_i]
            # Require connectedness via shared species participant/regulator!
            if not (sps_a & sps_b):
                continue
            rp_b = (
                tuple(sorted(sp for sp, _ in _unpack_stoich_list(rx_b.get("reactants", [])))),
                tuple(sorted(sp for sp, _ in _unpack_stoich_list(rx_b.get("products", [])))),
            )
            # Avoid trivial duplicate reactant-product pairs with different kinetic laws
            if rp_a == rp_b:
                continue

            if len(cols_a) == 1 and len(cols_b) == 1:
                u, v = cols_a[0], cols_b[0]
                rho = float(np.dot(u, v))
                det = 1.0 - rho * rho
                if det <= 1e-7:
                    continue
                cu = float(np.dot(u, y))
                cv = float(np.dot(v, y))
                wu = (cu - rho * cv) / det
                wv = (cv - rho * cu) / det
                if wu <= 1e-8 or wv <= 1e-8:
                    continue
                r2_joint = max(0.0, min(1.0, (wu * cu + wv * cv) / y2))
            else:
                A_ab = np.column_stack(cols_a + cols_b)
                w_ab, rn_ab = nnls(A_ab, y)
                if np.max(w_ab[: len(cols_a)]) <= 1e-8 or np.max(w_ab[len(cols_a) :]) <= 1e-8:
                    continue
                r2_joint = max(0.0, 1.0 - float(rn_ab * rn_ab) / y2)

            synergy = r2_joint - max(r2_a, r2_b)
            if synergy < 0.015 or r2_joint < 0.20:
                continue
            rank_score = r2_joint + 0.65 * synergy
            scored_pairs.append((rank_score, r2_joint, synergy, rx_a, rx_b))

    scored_pairs.sort(key=lambda t: -t[0])
    out: list[tuple[dict[str, Any], dict[str, Any], float, float]] = []
    seen_bkeys: set[Any] = set()

    def _topo_key(ra: dict[str, Any], rb: dict[str, Any]) -> frozenset[Any]:
        def _one_t(r: dict[str, Any]) -> tuple[Any, ...]:
            return (
                tuple(sorted(_unpack_stoich_list(r.get("reactants", [])))),
                tuple(sorted(_unpack_stoich_list(r.get("products", [])))),
                tuple(sorted(str(m) for m in (r.get("declared_modifiers") or []))),
                str((r.get("kinetic_spec") or {}).get("kind", "")),
            )
        return frozenset((_one_t(ra), _one_t(rb)))

    seen_topos: set[frozenset[Any]] = set()
    deferred_same_topo: list[tuple[dict[str, Any], dict[str, Any], float, float]] = []
    for _, r2_j, syn, rx_a, rx_b in scored_pairs:
        bkey = make_v21_bundle_exec_key([rx_a, rx_b])
        if bkey in seen_bkeys:
            continue
        seen_bkeys.add(bkey)
        if diversify_by_topology:
            tk = _topo_key(rx_a, rx_b)
            if tk in seen_topos:
                deferred_same_topo.append((rx_a, rx_b, r2_j, syn))
                continue
            seen_topos.add(tk)
        out.append((rx_a, rx_b, r2_j, syn))
        if len(out) >= max_candidates:
            break
    for item_d in deferred_same_topo:
        if len(out) >= max_candidates:
            break
        out.append(item_d)
    return out


def extract_and_admit_v21_motifs_from_donor(
    partial_xml: str,
    baseline_obs: dict[str, Any],
    probe1_obs: dict[str, Any],
    probe2_obs: Callable[[], dict[str, Any] | None] | dict[str, Any] | None,
    sedml: SedmlSpec,
    *,
    donor_family: str = "unknown_family",
    donor_origin: str = "pilot_10a",
    margin_tol: float = DEFAULT_MOTIF_ADMISSION_MARGIN,
    max_connected_candidates: int = 6,
    native_step_beam_k: int = 6,
    budget: NumericalBudget | None = None,
) -> dict[str, Any]:
    """
    Strict Two-Phase Prospective Donor Admission Gate (`03_web_diagnosis.md` Q2.4 & Codex P0-6):
      1. Phase 1 (BEFORE `probe2_obs` is purchased/acquired):
         - Fits candidate connected 2-reaction edits, ALL proper subbundles (`empty`, `rx0_only`, `rx1_only`),
           AND a fair matched-budget joint-pair native rival strictly on `(baseline_obs, probe1_obs)`.
         - Charges `budget` on EVERY compile, support eval, and forward simulation.
         - Commits immutable `commit_package_sha256` binding `whole_xml_sha256`, all 3 `subbundle_xml_sha256s`
           (`empty`, `rx0_only`, `rx1_only`), and `native_rival_xml_sha256`.
      2. Phase 2 (AFTER commit):
         - Invokes `probe2_obs()` callable ONLY AFTER `commit_package_sha256` is frozen!
         - Fails CLOSED (`admitted = False`, `rejection_reason = "comparator_failed:..."`) if ANY proper
           subbundle OR the native rival failed to fit, ran out of budget, or raised/failed on `probe_2`
           (NEVER substitutes `1.0` or skips a comparator!).
    """
    train_obs = [baseline_obs, probe1_obs]
    ctx = extract_public_species_context(partial_xml, train_obs)
    F_obs = ctx["F_obs"]
    allowed_species = ctx["allowed_species"]
    boundary_species = ctx["boundary_species"]
    sp_meds = ctx["sp_meds"]
    existing_rpm = ctx["existing_rpm"]
    info = ctx["info"]

    if not F_obs:
        return {
            "status": "no_pure_floating_species",
            "donor_family": donor_family,
            "donor_origin": donor_origin,
            "admitted_motifs": [],
            "admission_receipts": [],
        }

    sim_fn = _make_budgeted_simulate_fn(sedml, budget)
    sup_fn = (budget.charge_support_eval if budget is not None else None)

    # Pre-edit hard T- certificates & pre-edit residual signature strictly on `(baseline_obs, probe1_obs)`!
    cons_pre = certify_stoichiometric_conservation_cliff(partial_xml, train_obs)
    perts_train = []
    if len(probe1_obs.get("overrides") or {}) == 1:
        u1 = next(iter(probe1_obs["overrides"].keys()))
        perts_train.append((u1, str(probe1_obs.get("condition_id", u1)), probe1_obs))
    causal_pre = certify_perturbation_causal_cone_cliff(partial_xml, baseline_obs, perts_train) if perts_train else None

    base_trigger_sig = compute_pre_edit_residual_signature(
        partial_xml,
        train_obs,
        cons_cert=cons_pre,
        causal_cert=causal_pre,
    )

    single_lib = build_v21_single_reaction_library(
        allowed_species=allowed_species,
        pure_species=F_obs,
        boundary_species=boundary_species,
        sp_meds=sp_meds,
        existing_rpm=existing_rpm,
        max_species_for_3way=max(5, len(F_obs)),
    )
    screen_pack = _build_v21_linear_screen_pack(partial_xml, ctx, train_obs)

    # 0. Verify 0-reaction empty baseline subbundle on `(baseline_obs, probe1_obs)` under `budget`
    empty_raw = fit_v21_reaction_bundle(
        partial_xml,
        [],
        train_obs,
        F_obs,
        allowed_species,
        boundary_species,
        sp_meds,
        existing_rpm,
        sedml=sedml,
        simulate_fn=sim_fn,
        charge_support_fn=sup_fn,
    )
    empty_fit = _unpack_v21_fit(empty_raw, partial_xml)
    empty_xml_sha = hashlib.sha256(partial_xml.encode("utf-8")).hexdigest()

    # 1. Fit size-matched sequential 1-at-a-time 2-reaction native rival strictly on `(baseline_obs, probe1_obs)`
    #    (with symmetric `polish_all=True` under `budget`) to test Donor non-decomposability!
    native_rival_fit = fit_matched_budget_native_2rxn_rival(
        partial_xml,
        train_obs,
        F_obs,
        allowed_species,
        boundary_species,
        sp_meds,
        existing_rpm,
        sedml=sedml,
        single_lib=single_lib,
        step_beam_k=native_step_beam_k,
        search_mode="sequential_1at_a_time",
        hard_tminus_check=False,
        polish_all=True,
        budget=budget,
    )
    native_train_ok = bool(
        empty_fit["valid"]
        and native_rival_fit["valid"]
        and (not native_rival_fit.get("budget_exhausted", False))
    )
    native_rival_xml = native_rival_fit["sbml_xml"]
    native_rival_sha = hashlib.sha256(native_rival_xml.encode("utf-8")).hexdigest()

    # 2. Discover & fit connected 2-reaction candidates + ALL proper subbundles strictly on `(baseline, probe_1)`!
    pair_candidates = _discover_connected_2rxn_candidates_on_train(
        single_lib,
        screen_pack,
        max_candidates=max_connected_candidates,
    )

    def _check_subbundle_fit_ok(sub_raw: dict[str, Any], sub_u: dict[str, Any]) -> tuple[bool, str, str]:
        """Returns `(ok, xml_to_commit, failure_reason)`; zero-weight collapse commits `partial_xml` cleanly."""
        if sub_u["valid"]:
            return True, sub_u["sbml_xml"], "ok"
        reason = str(sub_raw.get("reason", "subbundle_failed"))
        if reason == "all_reactions_zero_weight" and (budget is None or not budget.exhausted()):
            return True, partial_xml, "ok_zero_weight_collapse"
        return False, partial_xml, f"subbundle_fit_failed:{reason}"

    committed_bundles: list[dict[str, Any]] = []
    for rx0_def, rx1_def, r2_screen, syn_screen in pair_candidates:
        if budget is not None and budget.exhausted():
            break
        raw_whole = fit_v21_reaction_bundle(
            partial_xml,
            [rx0_def, rx1_def],
            train_obs,
            F_obs,
            allowed_species,
            boundary_species,
            sp_meds,
            existing_rpm,
            sedml=sedml,
            simulate_fn=sim_fn,
            charge_support_fn=sup_fn,
            hard_tminus_check=True,
        )
        whole_fit = _unpack_v21_fit(raw_whole, partial_xml)
        if not whole_fit["valid"] or len(whole_fit["reactions"]) != 2:
            continue

        scaf_ok, _ = validate_candidate_against_scaffold(partial_xml, whole_fit["sbml_xml"])
        hard_tminus_ok = bool(whole_fit["hard_tminus_ok"])

        do_polish = bool(scaf_ok and hard_tminus_ok)
        if do_polish:
            pol_whole_raw = fit_v21_reaction_bundle(
                partial_xml,
                whole_fit["reactions"],
                train_obs,
                F_obs,
                allowed_species,
                boundary_species,
                sp_meds,
                existing_rpm,
                sedml=sedml,
                simulate_fn=sim_fn,
                charge_support_fn=sup_fn,
                hard_tminus_check=True,
                polish=True,
            )
            pol_whole = _unpack_v21_fit(pol_whole_raw, partial_xml)
            if pol_whole["valid"] and len(pol_whole["reactions"]) == 2 and pol_whole["hard_tminus_ok"]:
                whole_fit = pol_whole
            elif budget is not None and budget.exhausted():
                break

        # Refit BOTH non-empty proper subbundles `{rx0}` and `{rx1}` independently on `(baseline, probe_1)`!
        sub0_raw = fit_v21_reaction_bundle(
            partial_xml,
            [rx0_def],
            train_obs,
            F_obs,
            allowed_species,
            boundary_species,
            sp_meds,
            existing_rpm,
            sedml=sedml,
            simulate_fn=sim_fn,
            charge_support_fn=sup_fn,
            polish=do_polish,
        )
        sub1_raw = fit_v21_reaction_bundle(
            partial_xml,
            [rx1_def],
            train_obs,
            F_obs,
            allowed_species,
            boundary_species,
            sp_meds,
            existing_rpm,
            sedml=sedml,
            simulate_fn=sim_fn,
            charge_support_fn=sup_fn,
            polish=do_polish,
        )
        sub0_fit = _unpack_v21_fit(sub0_raw, partial_xml)
        sub1_fit = _unpack_v21_fit(sub1_raw, partial_xml)
        sub0_ok, sub0_xml, sub0_reason = _check_subbundle_fit_ok(sub0_raw, sub0_fit)
        sub1_ok, sub1_xml, sub1_reason = _check_subbundle_fit_ok(sub1_raw, sub1_fit)

        sub_shas = {
            "empty": empty_xml_sha,
            "rx0_only": hashlib.sha256(sub0_xml.encode("utf-8")).hexdigest(),
            "rx1_only": hashlib.sha256(sub1_xml.encode("utf-8")).hexdigest(),
        }
        whole_sha = hashlib.sha256(whole_fit["sbml_xml"].encode("utf-8")).hexdigest()

        committed_bundles.append({
            "rx0_def": rx0_def,
            "rx1_def": rx1_def,
            "whole_fit": whole_fit,
            "whole_xml_sha256": whole_sha,
            "sub0_ok": sub0_ok,
            "sub0_xml": sub0_xml,
            "sub0_reason": sub0_reason,
            "sub1_ok": sub1_ok,
            "sub1_xml": sub1_xml,
            "sub1_reason": sub1_reason,
            "subbundle_xml_sha256s": sub_shas,
            "train_comparators_ok": bool(native_train_ok and sub0_ok and sub1_ok),
            "scaf_ok": scaf_ok,
            "hard_tminus_ok": hard_tminus_ok,
            "r2_screen": round(float(r2_screen), 6),
            "synergy_screen": round(float(syn_screen), 6),
        })

    # === PROSPECTIVE CRYPTOGRAPHIC COMMIT BARRIER ===
    # Freeze all whole, subbundle, and native-rival XML SHA-256 digests BEFORE acquiring `probe2_obs`!
    commit_manifest = {
        "native_rival_xml_sha256": native_rival_sha,
        "native_train_ok": native_train_ok,
        "empty_xml_sha256": empty_xml_sha,
        "candidates": [
            {
                "whole_xml_sha256": b["whole_xml_sha256"],
                "subbundle_xml_sha256s": b["subbundle_xml_sha256s"],
                "train_comparators_ok": b["train_comparators_ok"],
            }
            for b in committed_bundles
        ],
    }
    commit_package_sha256 = hashlib.sha256(
        json.dumps(commit_manifest, sort_keys=True).encode("utf-8")
    ).hexdigest()

    probe2_lazy_after_commit = callable(probe2_obs)
    if not probe2_lazy_after_commit:
        # FAIL CLOSED (Codex Pass 2 P0-6): NEVER admit a motif from an already-purchased `probe_2` dict!
        rejected_receipts = [
            {
                "motif_id": None,
                "committed_before_probe2": False,
                "commit_package_sha256": commit_package_sha256,
                "whole_xml_sha256": b["whole_xml_sha256"],
                "subbundle_xml_sha256s": dict(b["subbundle_xml_sha256s"]),
                "native_rival_xml_sha256": native_rival_sha,
                "compile_and_scaffold_ok": bool(b["scaf_ok"]),
                "hard_tminus_ok": bool(b["hard_tminus_ok"]),
                "all_comparators_succeeded": False,
                "rejection_reason": "probe2_not_lazy_post_commit_callable",
                "admitted": False,
            }
            for b in committed_bundles
        ]
        return {
            "status": "rejected_non_lazy_probe2",
            "donor_family": donor_family,
            "donor_origin": donor_origin,
            "commit_package_sha256": commit_package_sha256,
            "committed_before_probe2": False,
            "pre_edit_trigger_signature": base_trigger_sig,
            "num_candidates_tested": len(rejected_receipts),
            "num_admitted": 0,
            "admitted_motifs": [],
            "admission_receipts": rejected_receipts,
        }

    actual_probe2 = probe2_obs()
    if not isinstance(actual_probe2, dict) or "conc" not in actual_probe2 or "time" not in actual_probe2:
        return {
            "status": "missing_or_failed_probe2",
            "donor_family": donor_family,
            "donor_origin": donor_origin,
            "commit_package_sha256": commit_package_sha256,
            "committed_before_probe2": True,
            "admitted_motifs": [],
            "admission_receipts": [],
        }

    p2_overrides = actual_probe2.get("overrides")
    p2_npts = len(actual_probe2["time"])

    def _eval_probe2_smape_strict(xml_str: str) -> tuple[float | None, str]:
        """Strictly evaluates `xml_str` on `actual_probe2`; returns `(None, err)` on ANY failure (NEVER `1.0`!)."""
        if budget is not None:
            if not budget.charge_compile(canonical_structure_hash(xml_str)):
                return None, "probe2_compile_budget_exhausted"
            if not budget.admit_and_charge_forward_sim(1):
                return None, "probe2_sim_budget_exhausted"
        try:
            sim = simulate_sbml(xml_str, sedml, initial_conc_overrides=p2_overrides, max_points=p2_npts)
            conc_pred = sim.get("conc", {})
            if not conc_pred or any(sp not in conc_pred or not np.all(np.isfinite(conc_pred[sp])) for sp in actual_probe2["conc"]):
                return None, "probe2_nonfinite_or_missing_species"
            val = float(compute_trajectory_smape(actual_probe2["conc"], conc_pred))
            if not math.isfinite(val):
                return None, "probe2_nonfinite_smape"
            return val, "ok"
        except Exception as exc:
            return None, f"probe2_sim_error:{type(exc).__name__}"

    probe2_smape_empty, err_empty = _eval_probe2_smape_strict(partial_xml)
    probe2_smape_native, err_native = (
        _eval_probe2_smape_strict(native_rival_xml) if native_train_ok else (None, "native_rival_train_failed")
    )

    def _donor_pair_stoich_backbone_key(rx_a: dict[str, Any], rx_b: dict[str, Any]) -> frozenset[Any]:
        def _one_stoich(rx: dict[str, Any]) -> tuple[Any, Any]:
            r_t = tuple(sorted((sp, int(m)) for sp, m in _unpack_stoich_list(rx.get("reactants", []))))
            p_t = tuple(sorted((sp, int(m)) for sp, m in _unpack_stoich_list(rx.get("products", []))))
            return (r_t, p_t)

        return frozenset((_one_stoich(rx_a), _one_stoich(rx_b)))

    evaluated_candidates: list[dict[str, Any]] = []
    best_by_backbone: dict[frozenset[Any], tuple[float, float, str, int]] = {}

    for item in committed_bundles:
        whole_fit = item["whole_fit"]
        f_rx0, f_rx1 = whole_fit["reactions"][0], whole_fit["reactions"][1]
        trig_sig = compute_pre_edit_residual_signature(
            partial_xml,
            train_obs,
            cons_cert=cons_pre,
            causal_cert=causal_pre,
            edit_pair_for_structural_tags=[f_rx0, f_rx1],
        )
        try:
            motif = lift_connected_pair_to_v21_motif(f_rx0, f_rx1, info, trig_sig)
        except ValueError:
            continue

        p2_whole, err_whole = _eval_probe2_smape_strict(whole_fit["sbml_xml"])
        p2_sub0, err_sub0 = (
            _eval_probe2_smape_strict(item["sub0_xml"]) if item["sub0_ok"] else (None, item["sub0_reason"])
        )
        p2_sub1, err_sub1 = (
            _eval_probe2_smape_strict(item["sub1_xml"]) if item["sub1_ok"] else (None, item["sub1_reason"])
        )

        all_comp_ok = bool(
            item["train_comparators_ok"]
            and (probe2_smape_empty is not None)
            and (probe2_smape_native is not None)
            and (p2_sub0 is not None)
            and (p2_sub1 is not None)
        )

        if all_comp_ok and p2_whole is not None:
            p2_best_sub: float | None = float(min(probe2_smape_empty, p2_sub0, p2_sub1))  # type: ignore[arg-type]
            margin_sub: float | None = float(p2_best_sub - p2_whole)
            margin_nat: float | None = float(probe2_smape_native - p2_whole)  # type: ignore[operator]
        else:
            p2_best_sub = None
            margin_sub = None
            margin_nat = None

        rejection_reason: str | None = None
        if not item["scaf_ok"]:
            rejection_reason = "scaffold_validation_failed"
        elif not item["hard_tminus_ok"]:
            rejection_reason = "hard_tminus_refuted_on_train"
        elif not all_comp_ok:
            comp_errs = [
                e for e in (
                    None if native_train_ok else "native_train",
                    None if item["sub0_ok"] else item["sub0_reason"],
                    None if item["sub1_ok"] else item["sub1_reason"],
                    None if err_empty == "ok" else f"empty:{err_empty}",
                    None if err_native == "ok" else f"native:{err_native}",
                    None if err_sub0 == "ok" else f"rx0:{err_sub0}",
                    None if err_sub1 == "ok" else f"rx1:{err_sub1}",
                )
                if e is not None
            ]
            rejection_reason = f"comparator_failed:{','.join(comp_errs)}"
        elif p2_whole is None:
            rejection_reason = f"whole_probe2_failed:{err_whole}"
        elif margin_sub is None or margin_sub < margin_tol:
            rejection_reason = "insufficient_margin_vs_proper_subbundle"
        elif margin_nat is None or margin_nat < margin_tol:
            rejection_reason = "insufficient_margin_vs_native_rival"

        qualifies = bool(
            rejection_reason is None
            and item["scaf_ok"]
            and item["hard_tminus_ok"]
            and all_comp_ok
            and (p2_whole is not None)
            and (margin_sub is not None and margin_sub >= margin_tol)
            and (margin_nat is not None and margin_nat >= margin_tol)
        )
        bb_key = _donor_pair_stoich_backbone_key(f_rx0, f_rx1)
        idx_ev = len(evaluated_candidates)
        if qualifies and p2_whole is not None:
            rank_t = (float(p2_whole), float(whole_fit["train_smape"]), motif.motif_id, idx_ev)
            prev_best = best_by_backbone.get(bb_key)
            if prev_best is None or rank_t < prev_best:
                best_by_backbone[bb_key] = rank_t

        evaluated_candidates.append({
            "idx": idx_ev,
            "bb_key": bb_key,
            "motif": motif,
            "qualifies": qualifies,
            "rejection_reason": rejection_reason,
            "margin_sub": margin_sub,
            "margin_nat": margin_nat,
            "receipt": {
                "motif_id": motif.motif_id,
                "committed_before_probe2": bool(probe2_lazy_after_commit),
                "commit_package_sha256": commit_package_sha256,
                "whole_xml_sha256": item["whole_xml_sha256"],
                "subbundle_xml_sha256s": dict(item["subbundle_xml_sha256s"]),
                "native_rival_xml_sha256": native_rival_sha,
                "compile_and_scaffold_ok": bool(item["scaf_ok"]),
                "hard_tminus_ok": bool(item["hard_tminus_ok"]),
                "all_comparators_succeeded": all_comp_ok,
                "train_smape_whole": round(float(whole_fit["train_smape"]), 6),
                "train_smape_native_rival": round(float(native_rival_fit["train_smape"]), 6),
                "probe2_smape_whole": round(p2_whole, 6) if p2_whole is not None else None,
                "probe2_smape_subbundles": {
                    "empty": round(probe2_smape_empty, 6) if probe2_smape_empty is not None else None,
                    "rx0_only": round(p2_sub0, 6) if p2_sub0 is not None else None,
                    "rx1_only": round(p2_sub1, 6) if p2_sub1 is not None else None,
                },
                "probe2_smape_best_subbundle": round(p2_best_sub, 6) if p2_best_sub is not None else None,
                "probe2_smape_native_rival": round(probe2_smape_native, 6) if probe2_smape_native is not None else None,
                "margin_tol": float(margin_tol),
                "margin_vs_subbundle": round(margin_sub, 6) if margin_sub is not None else None,
                "margin_vs_native": round(margin_nat, 6) if margin_nat is not None else None,
                "rejection_reason": rejection_reason,
                "admitted": False,
            },
        })

    admitted_motifs: list[dict[str, Any]] = []
    seen_motif_ids: set[str] = set()
    admission_receipts: list[dict[str, Any]] = []

    for ev in evaluated_candidates:
        receipt = ev["receipt"]
        admitted = False
        if ev["qualifies"]:
            win_tuple = best_by_backbone.get(ev["bb_key"])
            if win_tuple is not None and win_tuple[3] == ev["idx"]:
                admitted = True
            else:
                receipt["rejection_reason"] = "dominated_on_donor_probe2_by_same_backbone_winner"
        receipt["admitted"] = admitted
        admission_receipts.append(receipt)

        motif = ev["motif"]
        if admitted and motif.motif_id not in seen_motif_ids:
            seen_motif_ids.add(motif.motif_id)
            admitted_motifs.append({
                "motif": motif.to_dict(),
                "pre_export_donor_family": donor_family,
                "pre_export_donor_origin": donor_origin,
                "pre_export_admission_margin_subbundle": round(float(ev["margin_sub"]), 6),
                "pre_export_admission_margin_native": round(float(ev["margin_nat"]), 6),
            })

    admitted_motifs.sort(key=lambda e: e["motif"]["motif_id"])
    return {
        "status": "ok",
        "donor_family": donor_family,
        "donor_origin": donor_origin,
        "commit_package_sha256": commit_package_sha256,
        "committed_before_probe2": bool(probe2_lazy_after_commit),
        "pre_edit_trigger_signature": base_trigger_sig,
        "probe2_smape_empty": round(probe2_smape_empty, 6) if probe2_smape_empty is not None else None,
        "probe2_smape_native_rival": round(probe2_smape_native, 6) if probe2_smape_native is not None else None,
        "num_candidates_tested": len(admission_receipts),
        "num_admitted": len(admitted_motifs),
        "admitted_motifs": admitted_motifs,
        "admission_receipts": admission_receipts,
    }


# ---------------------------------------------------------------------------
# 8. Anonymization, Out-of-Family Export & Zero-Leak Auditor (P0-7)
# ---------------------------------------------------------------------------

_PROCESS_BANK_COMMIT_HMAC_KEY: bytes = secrets.token_bytes(32)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _donor_family_commitment(bank_sha256: str, family_id: str) -> str:
    return hmac.new(
        _PROCESS_BANK_COMMIT_HMAC_KEY,
        f"fam|{_BANK_DONOR_FAM_COMMIT_SALT}|{bank_sha256}|{family_id}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _donor_commit_list_auth_tag(bank_sha256: str, commits_sorted: Sequence[str]) -> str:
    return hmac.new(
        _PROCESS_BANK_COMMIT_HMAC_KEY,
        f"list|{_BANK_DONOR_FAM_COMMIT_SALT}|{bank_sha256}|{','.join(commits_sorted)}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def audit_motif_bank_zero_leak(
    anon_bank: dict[str, Any],
    forbidden_tokens: Sequence[str] = (),
    *,
    require_same_family_excluded: bool = False,
) -> dict[str, Any]:
    """
    Verifies that an exported recipient motif bank contains:
      - ZERO single-reaction entries (`len(reactions) == 2` and connected for every entry),
      - ZERO donor IDs (`BIOMD...`), family IDs (`fam_...`), origin tags, fitted values (`rate`, `km`, `km2`),
        or admission scores,
      - ZERO occurrences of any caller-supplied `forbidden_tokens` (e.g. donor species/compartment IDs).
    """
    violations: list[str] = []
    if not anon_bank.get("donor_identities_stripped"):
        violations.append("donor_identities_stripped_flag_false")
    if (require_same_family_excluded or anon_bank.get("exported_for_recipient_family_sha256") is not None) and (
        not anon_bank.get("same_family_excluded")
    ):
        violations.append("same_family_excluded_flag_false")

    motifs = anon_bank.get("motifs", [])

    def _scan_keys(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k) in _FORBIDDEN_EXPORT_KEYS or str(k).startswith("pre_export_"):
                    violations.append(f"forbidden_key:{path}.{k}")
                _scan_keys(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                _scan_keys(v, f"{path}[{idx}]")

    for idx_m, m_dict in enumerate(motifs):
        _scan_keys(m_dict, f"motifs[{idx_m}]")
        try:
            ConnectedTwoReactionMotif.from_dict(m_dict)
        except Exception as exc:
            violations.append(f"invalid_connected_2rxn_motif[{idx_m}]:{exc}")

    serialized = json.dumps(anon_bank, sort_keys=True)
    if "BIOMD" in serialized.upper():
        violations.append("biomd_accession_leak_in_serialized_bank")
    if "fam_" in serialized:
        violations.append("family_id_leak_in_serialized_bank")
    for tok in forbidden_tokens:
        if tok and len(tok) >= 3 and tok in serialized:
            violations.append(f"forbidden_token_leak:{tok}")

    return {
        "zero_leak_ok": len(violations) == 0,
        "num_motifs_checked": len(motifs),
        "single_reaction_entries_count": sum(1 for m in motifs if len(m.get("reactions", [])) != 2),
        "violations": violations,
    }


def export_v21_recipient_motif_bank(
    raw_bank: dict[str, Any],
    recipient_family: str | None = None,
) -> dict[str, Any]:
    """
    Anonymization & Strict Out-of-Family Curation Boundary (`03_web_diagnosis.md` Q2.4 & Codex P0-7):
      - Raw bank -> filters `pre_export_donor_family != recipient_family`, strips all donor/family/origin
        metadata, and records bank-level non-invertible donor-family SHA-256 commitments (NEVER per-motif!).
      - Already-stripped bank -> NEVER blindly stamps `same_family_excluded=True`! When `recipient_family`
        is supplied, requires EITHER matching `exported_for_recipient_family_sha256` OR a valid
        `bank_level_donor_family_commitments` list proving `recipient_family` contributed ZERO motifs to
        the bank; otherwise raises `ValueError` fail-closed!
    """
    if raw_bank.get("donor_identities_stripped") and "motifs" in raw_bank and "entries" not in raw_bank:
        raw_motifs_in = raw_bank.get("motifs", [])
        raw_commits = raw_bank.get("bank_level_donor_family_commitments")
        if raw_commits is not None and (
            not isinstance(raw_commits, list)
            or any(not isinstance(c, str) or _HEX64_RE.fullmatch(c) is None for c in raw_commits)
        ):
            raise ValueError(
                "Malformed commitment entry in bank_level_donor_family_commitments (exclude_family_id): expected 64-hex SHA-256"
            )
        commits_list = sorted(set(raw_commits)) if isinstance(raw_commits, list) else None
        has_legacy_scoped_fam = (
            recipient_family is not None
            and raw_bank.get("same_family_excluded") is True
            and raw_bank.get("exported_for_recipient_family") == recipient_family
        )

        if (
            recipient_family is not None
            and not has_legacy_scoped_fam
            and raw_bank.get("exported_for_recipient_family_sha256") is None
            and (commits_list is None or (len(raw_motifs_in) > 0 and len(commits_list) == 0))
        ):
            raise ValueError(
                "Cannot certify out-of-family exclusion (exclude_family_id) on globally stripped bank without donor family metadata"
            )

        dedup_already: dict[str, dict[str, Any]] = {}
        for m in raw_motifs_in:
            m_obj = ConnectedTwoReactionMotif.from_dict(m)
            dedup_already[m_obj.motif_id] = m_obj.to_dict()
        ordered_m = [dedup_already[mid] for mid in sorted(dedup_already.keys())]
        sha = hashlib.sha256(json.dumps(ordered_m, sort_keys=True).encode("utf-8")).hexdigest()

        commits_auth_ok = False
        if commits_list is not None:
            prov_hmac = raw_bank.get("bank_level_donor_family_commitments_hmac")
            exp_hmac = _donor_commit_list_auth_tag(sha, commits_list)
            if isinstance(prov_hmac, str) and _HEX64_RE.fullmatch(prov_hmac) is not None and hmac.compare_digest(prov_hmac, exp_hmac):
                commits_auth_ok = True

        if recipient_family is None:
            rec_sha_in = raw_bank.get("exported_for_recipient_family_sha256")
            same_excl = bool(
                raw_bank.get("same_family_excluded", False)
                and (
                    (isinstance(rec_sha_in, str) and _HEX64_RE.fullmatch(rec_sha_in) is not None)
                    or "exported_for_recipient_family" in raw_bank
                )
            )
            rec_sha: str | None = (
                str(rec_sha_in)
                if (same_excl and isinstance(rec_sha_in, str) and _HEX64_RE.fullmatch(rec_sha_in) is not None)
                else None
            )
        else:
            req_commit = _donor_family_commitment(sha, recipient_family)
            rec_sha_in = raw_bank.get("exported_for_recipient_family_sha256")
            already_scoped = bool(
                has_legacy_scoped_fam
                or (
                    raw_bank.get("same_family_excluded") is True
                    and isinstance(rec_sha_in, str)
                    and _HEX64_RE.fullmatch(rec_sha_in) is not None
                    and hmac.compare_digest(rec_sha_in, req_commit)
                )
            )
            if already_scoped:
                same_excl = True
                rec_sha = req_commit
            else:
                if commits_list is None or (len(ordered_m) > 0 and len(commits_list) == 0) or not commits_auth_ok:
                    raise ValueError(
                        "Cannot certify out-of-family exclusion (exclude_family_id) on stripped bank: missing or unauthenticated donor family commitments"
                    )
                if any(hmac.compare_digest(c, req_commit) for c in commits_list):
                    raise ValueError(
                        f"Cannot certify out-of-family exclusion (exclude_family_id) on stripped bank: recipient_family {recipient_family!r} "
                        "contributed to this bank and cannot be filtered post-anonymization"
                    )
                same_excl = True
                rec_sha = req_commit

        out: dict[str, Any] = {
            "schema_version": V21_MOTIF_BANK_SCHEMA_VERSION,
            "bank_sha256": sha,
            "num_motifs": len(ordered_m),
            "same_family_excluded": same_excl,
            "exported_for_recipient_family_sha256": rec_sha,
            "donor_identities_stripped": True,
            "single_reaction_entries_count": 0,
            "control_type": str(raw_bank.get("control_type", "genuine_bank")),
            "motifs": ordered_m,
        }
        if same_excl:
            out["exported_for_recipient_family"] = None
        if commits_list is not None and commits_auth_ok:
            out["bank_level_donor_family_commitments"] = commits_list
            out["bank_level_donor_family_commitments_hmac"] = _donor_commit_list_auth_tag(sha, commits_list)
        chk = audit_motif_bank_zero_leak(out, require_same_family_excluded=(recipient_family is not None))
        if not chk["zero_leak_ok"]:
            raise RuntimeError(f"Motif bank zero-leak audit failed: {chk['violations']}")
        return out

    entries = raw_bank.get("entries", [])
    source_donor_fams: set[str] = {str(f) for f in (raw_bank.get("all_donor_families") or []) if f}
    dedup: dict[str, dict[str, Any]] = {}
    included_donor_fams: set[str] = set()
    for ent in entries:
        d_fam = ent.get("pre_export_donor_family")
        if d_fam:
            source_donor_fams.add(str(d_fam))
        if recipient_family is not None and d_fam == recipient_family:
            continue
        if d_fam:
            included_donor_fams.add(str(d_fam))
        m_obj = ConnectedTwoReactionMotif.from_dict(ent["motif"])
        if m_obj.motif_id not in dedup:
            dedup[m_obj.motif_id] = m_obj.to_dict()

    exported = [dedup[mid] for mid in sorted(dedup.keys())]
    bank_sha = hashlib.sha256(json.dumps(exported, sort_keys=True).encode("utf-8")).hexdigest()
    eff_fams = included_donor_fams if included_donor_fams else (
        source_donor_fams - ({recipient_family} if recipient_family is not None else set())
    )
    fam_commits = sorted({_donor_family_commitment(bank_sha, f) for f in eff_fams})
    fam_commits_hmac = _donor_commit_list_auth_tag(bank_sha, fam_commits)
    rec_commit = _donor_family_commitment(bank_sha, recipient_family) if recipient_family is not None else None

    exported_bank: dict[str, Any] = {
        "schema_version": V21_MOTIF_BANK_SCHEMA_VERSION,
        "bank_sha256": bank_sha,
        "num_motifs": len(exported),
        "same_family_excluded": bool(recipient_family is not None),
        "exported_for_recipient_family_sha256": rec_commit,
        "bank_level_donor_family_commitments": fam_commits,
        "bank_level_donor_family_commitments_hmac": fam_commits_hmac,
        "donor_identities_stripped": True,
        "single_reaction_entries_count": 0,
        "control_type": "genuine_bank",
        "motifs": exported,
    }
    if recipient_family is not None:
        exported_bank["exported_for_recipient_family"] = None
    audit = audit_motif_bank_zero_leak(exported_bank, require_same_family_excluded=(recipient_family is not None))
    if not audit["zero_leak_ok"]:
        raise RuntimeError(f"Motif bank export failed zero-leak audit: {audit['violations']}")
    return exported_bank


# ---------------------------------------------------------------------------
# 9. Kinetics-Preserving Shuffled-Bank Control, Retrieval & Counterfactuals (P1-3)
# ---------------------------------------------------------------------------

def build_shuffled_bank_control(
    anon_bank: dict[str, Any],
    seed: int = 20261210,
) -> dict[str, Any]:
    """
    Constructs a matched-size, 100% KINETICS-PRESERVING shuffled-bank control (`03_web_diagnosis.md` Q2.4 & Codex P1-3):
      - Preserves EVERY reaction's exact `abstract_kinetic_spec["kind"]` (`mm`, `hill_act`, `hill_rep`,
        `inhib_conv`, `hill_mod_conv`, `saturating_auto`, `reversible_mass_action`, `mass_action`),
        exact `km_mult`, exact exponents, stoichiometric multiplicities, and `reversible` flag!
      - Permutes ONLY the inter-reaction role wiring (stoichiometric vs regulator role mapping) and
        cross-motif `trigger_residual_signature` under `seed`.
    """
    clean_bank = (
        anon_bank
        if (anon_bank.get("donor_identities_stripped") and "entries" not in anon_bank)
        else export_v21_recipient_motif_bank(anon_bank, recipient_family=None)
    )
    src_motifs = [ConnectedTwoReactionMotif.from_dict(m) for m in clean_bank["motifs"]]
    if not src_motifs:
        return {**clean_bank, "control_type": "shuffled_bank"}

    rng = np.random.default_rng(seed)
    n_m = len(src_motifs)
    sig_perm = rng.permutation(n_m).tolist()
    shuffled_dicts: dict[str, dict[str, Any]] = {}

    def _remap_abstract_kspec_preserving_kind(
        ak_old: dict[str, Any],
        stoich_perm: dict[str, str],
        reg_perm: dict[str, str],
    ) -> dict[str, Any]:
        kind = str(ak_old["kind"])
        ak_new: dict[str, Any] = {"kind": kind}
        if "km_mult" in ak_old:
            ak_new["km_mult"] = float(ak_old["km_mult"])

        def _map_t(items: Sequence[Any], pmap: dict[str, str]) -> list[list[Any]]:
            return [[pmap[str(it[0])], int(it[1])] for it in items]

        if kind == "mass_action":
            ak_new["kinetic_role_terms"] = _map_t(ak_old.get("kinetic_role_terms", []), reg_perm)
        elif kind == "reversible_mass_action":
            ft = _map_t(ak_old.get("fwd_role_terms", []), stoich_perm)
            rt = _map_t(ak_old.get("rev_role_terms", []), reg_perm)
            if ft == rt and ak_old.get("rev_role_terms"):
                rt = _map_t(ak_old.get("rev_role_terms", []), stoich_perm)
            ak_new["fwd_role_terms"] = ft
            ak_new["rev_role_terms"] = rt
        elif kind == "mm":
            ak_new["num_role_terms"] = _map_t(ak_old.get("num_role_terms", []), stoich_perm)
            ak_new["denom_role"] = reg_perm[str(ak_old["denom_role"])]
        elif kind in ("hill_act", "hill_rep", "saturating_auto"):
            ak_new["base_role_terms"] = _map_t(ak_old.get("base_role_terms", []), stoich_perm)
            ak_new["var_role"] = reg_perm[str(ak_old["var_role"])]
        elif kind in ("inhib_conv", "hill_mod_conv"):
            bt = _map_t(ak_old.get("base_role_terms", [[ak_old["r0_role"], 1]]), stoich_perm)
            ak_new["base_role_terms"] = bt
            ak_new["r0_role"] = stoich_perm[str(ak_old["r0_role"])]
            ak_new["mod_role"] = reg_perm[str(ak_old["mod_role"])]
        return ak_new

    for idx, m_obj in enumerate(src_motifs):
        roles = list(m_obj.roles)
        pure_roles = [r for r in roles if m_obj.role_types[r] == "pure_floating"]
        if len(pure_roles) >= 2:
            shifted_1 = pure_roles[1:] + pure_roles[:1]
            shifted_2 = pure_roles[-1:] + pure_roles[:-1]
            s_perm = {old_r: new_r for old_r, new_r in zip(pure_roles, shifted_1)}
            k_perm = {old_r: new_r for old_r, new_r in zip(pure_roles, shifted_2)}
        else:
            s_perm = {}
            k_perm = {}
        for r in roles:
            s_perm.setdefault(r, r)
            k_perm.setdefault(r, r)

        def _remap_arx(arx: dict[str, Any], swap_dir: bool) -> dict[str, Any]:
            new_r = [[s_perm[str(r)], int(mult)] for r, mult in arx["reactants"]]
            new_p = [[s_perm[str(r)], int(mult)] for r, mult in arx["products"]]
            if swap_dir and new_r and new_p:
                new_r, new_p = new_p, new_r
            ak_new = _remap_abstract_kspec_preserving_kind(
                arx["abstract_kinetic_spec"],
                stoich_perm=s_perm,
                reg_perm=k_perm,
            )
            r_set = {x[0] for x in new_r}
            p_set = {x[0] for x in new_p}
            kin_roles = _collect_kinetic_spec_species(ak_new)
            ext_mods = [rk for rk in kin_roles if rk not in (r_set | p_set)]
            prev_decl = [k_perm[str(r)] for r in arx.get("declared_modifier_roles", [])]
            d_mods = sorted(set(ext_mods) | {rk for rk in prev_decl if rk in kin_roles})
            return {
                "reactants": new_r,
                "products": new_p,
                "declared_modifier_roles": d_mods,
                "reversible": bool(arx.get("reversible", False)),
                "shared_param_group": arx.get("shared_param_group"),
                "abstract_kinetic_spec": ak_new,
            }

        srx0 = _remap_arx(m_obj.reactions[0], swap_dir=False)
        srx1 = _remap_arx(m_obj.reactions[1], swap_dir=True)
        shared_r = tuple(sorted(_roles_in_abstract_reaction(srx0) & _roles_in_abstract_reaction(srx1)))
        if not shared_r and not m_obj.has_shared_param_group:
            # Ensure connectedness while still preserving exact kinetic law kinds
            srx1 = _remap_arx(m_obj.reactions[1], swap_dir=False)
            shared_r = tuple(sorted(_roles_in_abstract_reaction(srx0) & _roles_in_abstract_reaction(srx1)))

        perm_sig = dict(src_motifs[sig_perm[(idx + 1) % n_m]].trigger_residual_signature)
        raw_payload = {
            "roles": list(m_obj.roles),
            "role_types": dict(m_obj.role_types),
            "role_has_only_sub": dict(m_obj.role_has_only_sub),
            "same_comp_pairs": [list(p) for p in m_obj.same_comp_pairs],
            "shared_roles": list(shared_r),
            "has_shared_param_group": m_obj.has_shared_param_group,
            "reactions": [srx0, srx1],
            "trigger_residual_signature": perm_sig,
        }
        sh_id = "motif_shuf_" + hashlib.sha256(json.dumps(raw_payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        raw_payload["motif_id"] = sh_id
        s_obj = ConnectedTwoReactionMotif.from_dict(raw_payload)
        shuffled_dicts[s_obj.motif_id] = s_obj.to_dict()

    ordered = [shuffled_dicts[k] for k in sorted(shuffled_dicts.keys())]
    sha = hashlib.sha256(json.dumps(ordered, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "schema_version": V21_MOTIF_BANK_SCHEMA_VERSION,
        "bank_sha256": sha,
        "num_motifs": len(ordered),
        "same_family_excluded": bool(clean_bank.get("same_family_excluded", False)),
        "donor_identities_stripped": True,
        "single_reaction_entries_count": 0,
        "control_type": "shuffled_bank",
        "motifs": ordered,
    }


def _score_trigger_signature_compatibility(
    rec_sig: dict[str, Any],
    motif_sig: dict[str, Any],
) -> float:
    """Computes qualitative residual-signature compatibility score in `[0.0, 4.0]`."""
    score = 0.0
    if rec_sig.get("dominant_pattern") == motif_sig.get("dominant_pattern"):
        score += 1.25
    if bool(rec_sig.get("conservation_preserving_exchange")) == bool(motif_sig.get("conservation_preserving_exchange")):
        score += 0.85
    if bool(rec_sig.get("breaks_conservation")) == bool(motif_sig.get("breaks_conservation")):
        score += 0.65
    for flag in (
        "coupled_two_species_residual",
        "unexplained_intermediate_relay",
        "mutual_inhibition_residual",
        "autocatalytic_self_limitation",
    ):
        if rec_sig.get(flag) and motif_sig.get(flag):
            score += 0.35
    if rec_sig.get("has_causal_violation") and motif_sig.get("adds_directed_relay"):
        score += 0.40
    return round(score, 4)


def retrieve_v21_recipient_motifs(
    anon_bank: dict[str, Any],
    partial_xml: str,
    observations: Sequence[dict[str, Any]],
    *,
    recipient_family: str | None = None,
    cons_cert: dict[str, Any] | None = None,
    causal_cert: dict[str, Any] | None = None,
    incumbent_rxns: Sequence[dict[str, Any]] | None = None,
    sedml: SedmlSpec | None = None,
    broker: Any | None = None,
    max_motifs: int = 1,
    max_role_bindings_per_motif: int = 24,
    max_ode_fits_per_motif: int = 3,
    require_hard_tminus: bool = True,
    exporter_policy: str = "preserve",
    polish: bool | None = None,
) -> list[dict[str, Any]]:
    """
    Matches the recipient's current pre-edit residual signature + active hard T- witnesses against
    anonymized `ConnectedTwoReactionMotif` templates, binds roles onto highest-residual / witness-implicated
    recipient species, fits ALL parameters freshly on `observations`, and returns **at most `max_motifs`
    (`1` by default, or `2`)** connected 2-reaction challenger instantiations.
    """
    if max_motifs <= 0:
        return []

    if (
        recipient_family is not None
        or not anon_bank.get("donor_identities_stripped")
        or "entries" in anon_bank
    ):
        bank = export_v21_recipient_motif_bank(anon_bank, recipient_family=recipient_family)
    else:
        bank = anon_bank
    motifs_raw = bank.get("motifs", [])
    if not motifs_raw:
        return []

    inc_list = list(incumbent_rxns or [])
    ctx = extract_public_species_context(partial_xml, observations)
    F_obs = ctx["F_obs"]
    boundary_species = ctx["boundary_species"]
    allowed_species = ctx["allowed_species"]
    sp_meds = ctx["sp_meds"]
    existing_rpm = set(ctx["existing_rpm"])
    info = ctx["info"]

    if not F_obs:
        return []

    ref_xml = _build_base_xml_for_residual(partial_xml, inc_list)
    obs_list = [o for o in observations if isinstance(o, dict) and "conc" in o]
    if cons_cert is None and obs_list:
        cons_cert = certify_stoichiometric_conservation_cliff(ref_xml, obs_list)
    if causal_cert is None and len(obs_list) >= 2:
        perts = []
        for po in obs_list[1:]:
            ovs = po.get("overrides") or {}
            if len(ovs) == 1:
                u_sp = next(iter(ovs.keys()))
                perts.append((u_sp, str(po.get("condition_id", u_sp)), po))
        if perts:
            causal_cert = certify_perturbation_causal_cone_cliff(ref_xml, obs_list[0], perts)

    rec_sig = compute_pre_edit_residual_signature(
        partial_xml,
        obs_list,
        cons_cert=cons_cert,
        causal_cert=causal_cert,
        base_reactions=inc_list,
    )
    res_scores = compute_per_species_residual_scores(partial_xml, obs_list, base_reactions=inc_list)

    witness_species: set[str] = set()
    for viol in (cons_cert or {}).get("violated_invariants", []):
        witness_species.update(viol.get("support_species", []))
    for mp in (causal_cert or {}).get("missing_causal_paths", []):
        if "perturbed_source" in mp:
            witness_species.add(mp["perturbed_source"])
        if "affected_target" in mp:
            witness_species.add(mp["affected_target"])

    # Prioritize highest-residual + witness-implicated recipient species (capped at top 6 for bounded enumeration)
    sp_priority = {
        sp: float(res_scores.get(sp, 0.0)) + (0.25 if sp in witness_species else 0.0)
        for sp in F_obs
    }
    ranked_pure = sorted(
        F_obs,
        key=lambda sp: (-sp_priority[sp], sp),
    )[:6]
    ranked_bnd = sorted(boundary_species)

    sp_comp = info.get("species_comp", {})
    sp_sub = info.get("species_has_only_sub", {})
    screen_pack = _build_v21_linear_screen_pack(partial_xml, ctx, obs_list, base_reactions=inc_list)
    y = screen_pack["y_joint"]
    y2 = float(np.dot(y, y))
    scaf_screen_pack = (
        _build_v21_linear_screen_pack(partial_xml, ctx, obs_list, base_reactions=None)
        if inc_list
        else None
    )

    fit_target = broker if broker is not None else partial_xml
    eff_sed = sedml if sedml is not None else getattr(broker, "sedml", None)

    ranked_motifs: list[tuple[float, ConnectedTwoReactionMotif]] = []
    for m_dict in motifs_raw:
        m_obj = ConnectedTwoReactionMotif.from_dict(m_dict)
        n_pure_req = sum(1 for r in m_obj.roles if m_obj.role_types[r] == "pure_floating")
        n_bnd_req = sum(1 for r in m_obj.roles if m_obj.role_types[r] == "boundary")
        if n_pure_req > len(ranked_pure) or n_bnd_req > len(ranked_bnd):
            continue
        sig_compat = _score_trigger_signature_compatibility(rec_sig, m_obj.trigger_residual_signature)
        ranked_motifs.append((sig_compat, m_obj))

    ranked_motifs.sort(key=lambda item: (-item[0], item[1].motif_id))

    instantiated_results: list[dict[str, Any]] = []
    seen_bundle_keys: set[Any] = set()

    for sig_compat, m_obj in ranked_motifs:
        roles = list(m_obj.roles)
        raw_bindings: list[tuple[float, tuple[str, ...], dict[str, str]]] = []

        def _enum_roles(idx_r: int, cur: dict[str, str], used: set[str]) -> None:
            if len(raw_bindings) >= 512:
                return
            if idx_r == len(roles):
                for ra, rb in m_obj.same_comp_pairs:
                    if sp_comp.get(cur[ra]) != sp_comp.get(cur[rb]):
                        return
                tot_prio = sum(sp_priority.get(cur[r], 0.0) for r in roles if m_obj.role_types[r] == "pure_floating")
                tie_key = tuple(cur[r] for r in roles)
                raw_bindings.append((tot_prio, tie_key, dict(cur)))
                return
            r_id = roles[idx_r]
            pool = ranked_bnd if m_obj.role_types[r_id] == "boundary" else ranked_pure
            req_sub = m_obj.role_has_only_sub.get(r_id, False)
            for sp in pool:
                if sp in used:
                    continue
                if bool(sp_sub.get(sp, False)) != req_sub:
                    continue
                cur[r_id] = sp
                used.add(sp)
                _enum_roles(idx_r + 1, cur, used)
                used.remove(sp)
                del cur[r_id]

        _enum_roles(0, {}, set())
        if not raw_bindings:
            continue
        raw_bindings.sort(key=lambda item: (-item[0], item[1]))
        bindings = [item[2] for item in raw_bindings[:max_role_bindings_per_motif]]

        # Fast 2-column linear NNLS prescreen across all enumerated role bindings (0 ODE sims!)
        screened_bindings: list[tuple[float, bool, dict[str, str], list[dict[str, Any]]]] = []
        for b_map in bindings:
            mat_pair = materialize_motif_for_role_binding(
                m_obj,
                b_map,
                allowed_species=allowed_species,
                pure_species=F_obs,
                boundary_species=boundary_species,
                sp_meds=sp_meds,
                existing_rpm=existing_rpm,
                exporter_policy=exporter_policy,
            )
            if mat_pair is None:
                continue
            if require_hard_tminus and ((cons_cert or {}).get("refuted") or (causal_cert or {}).get("refuted")):
                w_chk = check_edit_bundle_against_witnesses(
                    ref_xml,
                    mat_pair,
                    cons_cert=cons_cert,
                    causal_cert=causal_cert,
                    observed_trajs=obs_list,
                )
                if not w_chk["hard_feasible"]:
                    continue

            best_r2_mode: tuple[float, bool] | None = None
            modes_to_check = [(screen_pack, True)]
            if scaf_screen_pack is not None:
                modes_to_check.append((scaf_screen_pack, False))

            budget_halted = False
            for spk_mode, use_inc_mode in modes_to_check:
                ym = spk_mode["y_joint"]
                y2m = float(np.dot(ym, ym))
                if y2m > 1e-12:
                    if broker is not None and hasattr(broker, "budget") and not broker.budget.charge_support_eval(2):
                        budget_halted = True
                        break
                    c0 = _reaction_screen_columns(mat_pair[0], spk_mode)
                    c1 = _reaction_screen_columns(mat_pair[1], spk_mode)
                    if c0 is None or c1 is None:
                        continue
                    A_b = np.column_stack(c0 + c1)
                    w_b, rn_b = nnls(A_b, ym)
                    if np.max(w_b[: len(c0)]) <= 1e-9 or np.max(w_b[len(c0) :]) <= 1e-9:
                        continue
                    r2_m = max(0.0, 1.0 - float(rn_b * rn_b) / y2m)
                else:
                    if not use_inc_mode:
                        continue
                    r2_m = 0.0
                if best_r2_mode is None or r2_m > best_r2_mode[0]:
                    best_r2_mode = (r2_m, use_inc_mode)

            if budget_halted:
                break
            if best_r2_mode is not None:
                screened_bindings.append((best_r2_mode[0], best_r2_mode[1], b_map, mat_pair))

        screened_bindings.sort(key=lambda t: -t[0])

        # Fit top `max_ode_fits_per_motif` role bindings via full `fit_v21_reaction_bundle` + ODE forward sim
        best_for_motif: dict[str, Any] | None = None
        for _, prefer_inc_mode, b_map, mat_pair in screened_bindings[:max_ode_fits_per_motif]:
            target_keys = {make_v21_reaction_exec_key(mat_pair[0]), make_v21_reaction_exec_key(mat_pair[1])}
            bundle_trials = [inc_list + mat_pair, mat_pair] if (inc_list and prefer_inc_mode) else ([mat_pair, inc_list + mat_pair] if inc_list else [mat_pair])
            fit_u: dict[str, Any] | None = None
            surviving_motif_rxns: list[dict[str, Any]] = []
            for trial_rxns in bundle_trials:
                raw_fit = fit_v21_reaction_bundle(
                    fit_target,
                    trial_rxns,
                    obs_list,
                    F_obs,
                    allowed_species,
                    boundary_species,
                    sp_meds,
                    existing_rpm,
                    sedml=eff_sed,
                    hard_tminus_check=require_hard_tminus,
                    polish=((broker is None) if polish is None else bool(polish)),
                )
                cand_u = _unpack_v21_fit(raw_fit, partial_xml)
                if not cand_u["valid"]:
                    continue
                if require_hard_tminus and not cand_u["hard_tminus_ok"]:
                    continue
                surv_cand = [
                    rx for rx in cand_u["reactions"]
                    if make_v21_reaction_exec_key(rx) in target_keys
                ]
                if len(surv_cand) == 2:
                    if fit_u is None or cand_u["train_smape"] < fit_u["train_smape"] - 1e-9:
                        fit_u = cand_u
                        surviving_motif_rxns = surv_cand

            if fit_u is None or len(surviving_motif_rxns) != 2:
                continue
            if fit_u["exec_key"] in seen_bundle_keys:
                continue

            prov = {
                "source": "v21_connected_two_reaction_tplus",
                "motif_id": m_obj.motif_id,
                "bank_sha256": bank["bank_sha256"],
                "role_binding": dict(b_map),
                "shared_roles": list(m_obj.shared_roles),
                "has_shared_param_group": m_obj.has_shared_param_group,
                "donor_identities_stripped": True,
                "same_family_excluded": True,
                "control_type": str(bank.get("control_type", "genuine_bank")),
            }
            tagged_motif_rxns = []
            for mrx in surviving_motif_rxns:
                mrx_copy = dict(mrx)
                mrx_copy["transport_provenance"] = dict(prov)
                tagged_motif_rxns.append(mrx_copy)

            tagged_full_rxns = []
            for frx in fit_u["reactions"]:
                frx_copy = dict(frx)
                if make_v21_reaction_exec_key(frx) in target_keys:
                    frx_copy["transport_provenance"] = dict(prov)
                tagged_full_rxns.append(frx_copy)

            entry = {
                "motif_id": m_obj.motif_id,
                "bank_sha256": bank["bank_sha256"],
                "role_binding": dict(b_map),
                "motif_reactions": tagged_motif_rxns,
                "full_reactions": tagged_full_rxns,
                "exec_key": fit_u["exec_key"],
                "exec_hash": fit_u["exec_hash"],
                "sbml_xml": fit_u["sbml_xml"],
                "train_smape": float(fit_u["train_smape"]),
                "per_species_residuals": fit_u["per_species_residuals"],
                "signature_match_score": float(sig_compat),
                "recipient_residual_signature": rec_sig,
                "motif_card_for_prompt": {
                    "motif_id": m_obj.motif_id,
                    "role_binding": dict(b_map),
                    "shared_roles": list(m_obj.shared_roles),
                    "has_shared_param_group": m_obj.has_shared_param_group,
                    "trigger_pattern": m_obj.trigger_residual_signature["dominant_pattern"],
                    "kinetic_kinds": [
                        r["abstract_kinetic_spec"]["kind"] for r in m_obj.reactions
                    ],
                    "train_smape": round(float(fit_u["train_smape"]), 6),
                },
                "transport_provenance": prov,
            }
            if best_for_motif is None or entry["train_smape"] < best_for_motif["train_smape"] - 1e-9:
                best_for_motif = entry

        if best_for_motif is not None:
            seen_bundle_keys.add(best_for_motif["exec_key"])
            instantiated_results.append(best_for_motif)

    # Rank final retrieved motif challengers by `(train_smape - 0.015 * signature_match_score)`
    instantiated_results.sort(
        key=lambda e: (e["train_smape"] - 0.015 * e["signature_match_score"], e["motif_id"])
    )
    return instantiated_results[:max_motifs]


def evaluate_motif_vs_subedits_and_native(
    partial_xml: str,
    motif_reactions: Sequence[dict[str, Any]],
    admitted_observations: Sequence[dict[str, Any]],
    sedml: SedmlSpec,
    *,
    withheld_observations: Sequence[dict[str, Any]] | None = None,
    base_rxns: Sequence[dict[str, Any]] | None = None,
    native_step_beam_k: int = 6,
    margin_tol: float = DEFAULT_MOTIF_ADMISSION_MARGIN,
    hard_tminus_check: bool = True,
    locked_whole_xml: str | None = None,
    native_budget: NumericalBudget | None = None,
) -> dict[str, Any]:
    """
    Counterfactually verifies a transferred connected 2-reaction motif `[rx0, rx1]` against:
      1. ALL refitted proper subedits (`base_only`, `base + [rx0]`, `base + [rx1]`), AND
      2. A fair matched-budget JOINT-PAIR 2-reaction native rival (under `native_budget`),
    all fitted strictly on the EXACT SAME `admitted_observations` with symmetric polishing, and
    evaluated both on `admitted_observations` and prospectively withheld `withheld_observations`
    (scoring the exact `locked_whole_xml` when supplied!).
    """
    if len(motif_reactions) != 2:
        raise ValueError(f"evaluate_motif_vs_subedits_and_native expects 2 motif reactions, got {len(motif_reactions)}")

    base_list = list(base_rxns or [])
    obs_list = list(admitted_observations)
    ctx = extract_public_species_context(partial_xml, obs_list)
    F_obs = ctx["F_obs"]
    allowed_species = ctx["allowed_species"]
    boundary_species = ctx["boundary_species"]
    sp_meds = ctx["sp_meds"]
    existing_rpm = ctx["existing_rpm"]

    def _fit_subset(rx_sub: list[dict[str, Any]]) -> dict[str, Any]:
        raw = fit_v21_reaction_bundle(
            partial_xml,
            rx_sub,
            obs_list,
            F_obs,
            allowed_species,
            boundary_species,
            sp_meds,
            existing_rpm,
            sedml=sedml,
            hard_tminus_check=hard_tminus_check if rx_sub else False,
            polish=bool(rx_sub),
        )
        return _unpack_v21_fit(raw, partial_xml)

    rx0, rx1 = dict(motif_reactions[0]), dict(motif_reactions[1])
    fit_whole = _fit_subset(base_list + [rx0, rx1])
    whole_eval_xml = locked_whole_xml if locked_whole_xml is not None else fit_whole["sbml_xml"]
    fit_base = _fit_subset(base_list)
    fit_sub0 = _fit_subset(base_list + [rx0])
    fit_sub1 = _fit_subset(base_list + [rx1])
    fit_native = fit_matched_budget_native_2rxn_rival(
        partial_xml,
        obs_list,
        F_obs,
        allowed_species,
        boundary_species,
        sp_meds,
        existing_rpm,
        sedml=sedml,
        base_rxns=base_list,
        step_beam_k=native_step_beam_k,
        hard_tminus_check=hard_tminus_check,
        polish_all=True,
        budget=native_budget,
    )

    def _eval_on_set_strict(xml_str: str, eval_obs: Sequence[dict[str, Any]]) -> float | None:
        vals = []
        for eo in eval_obs:
            try:
                sim = simulate_sbml(xml_str, sedml, initial_conc_overrides=eo.get("overrides"), max_points=len(eo["time"]))
                v = float(compute_trajectory_smape(eo["conc"], sim["conc"]))
                if not math.isfinite(v):
                    return None
                vals.append(v)
            except Exception:
                return None
        return float(np.mean(vals)) if vals else None

    train_whole_sm = _eval_on_set_strict(whole_eval_xml, obs_list) if locked_whole_xml is not None else fit_whole["train_smape"]
    if train_whole_sm is None:
        train_whole_sm = 1.0

    train_best_sub = float(min(
        fit_base["train_smape"],
        fit_sub0["train_smape"] if fit_sub0["valid"] else fit_base["train_smape"],
        fit_sub1["train_smape"] if fit_sub1["valid"] else fit_base["train_smape"],
    ))

    result: dict[str, Any] = {
        "whole_valid_2rxn": bool(fit_whole["valid"] and len(fit_whole["reactions"]) >= len(base_list) + 2),
        "whole_sbml_xml": whole_eval_xml,
        "whole_xml_sha256": hashlib.sha256(whole_eval_xml.encode("utf-8")).hexdigest(),
        "whole_exec_hash": fit_whole["exec_hash"],
        "native_rival_sbml_xml": fit_native["sbml_xml"],
        "native_rival_exec_hash": fit_native["exec_hash"],
        "native_search_mode": fit_native.get("native_search_mode"),
        "native_pair_ode_fits_evaluated": fit_native.get("pair_ode_fits_evaluated", 0),
        "native_single_ode_fits_evaluated": fit_native.get("single_ode_fits_evaluated", 0),
        "train_smape_whole": round(float(train_whole_sm), 6),
        "train_smape_subedits": {
            "base_only": round(float(fit_base["train_smape"]), 6),
            "rx0_only": round(float(fit_sub0["train_smape"]), 6) if fit_sub0["valid"] else None,
            "rx1_only": round(float(fit_sub1["train_smape"]), 6) if fit_sub1["valid"] else None,
        },
        "train_smape_best_subedit": round(train_best_sub, 6),
        "train_smape_native_rival": round(float(fit_native["train_smape"]), 6),
    }

    if withheld_observations:
        w_whole = _eval_on_set_strict(whole_eval_xml, withheld_observations) if fit_whole["valid"] else None
        w_base = _eval_on_set_strict(fit_base["sbml_xml"], withheld_observations)
        w_sub0 = _eval_on_set_strict(fit_sub0["sbml_xml"], withheld_observations) if fit_sub0["valid"] else w_base
        w_sub1 = _eval_on_set_strict(fit_sub1["sbml_xml"], withheld_observations) if fit_sub1["valid"] else w_base
        w_native = _eval_on_set_strict(fit_native["sbml_xml"], withheld_observations) if fit_native["valid"] else None

        comps_ok = bool(
            w_whole is not None
            and w_base is not None
            and w_sub0 is not None
            and w_sub1 is not None
            and w_native is not None
            and not fit_native.get("budget_exhausted", False)
        )
        if comps_ok:
            w_best_sub = float(min(w_base, w_sub0, w_sub1))  # type: ignore[arg-type]
            m_sub = float(w_best_sub - w_whole)  # type: ignore[operator]
            m_nat = float(w_native - w_whole)  # type: ignore[operator]
        else:
            w_best_sub = 0.0
            m_sub = -1.0
            m_nat = -1.0

        result.update({
            "all_comparators_succeeded": comps_ok,
            "withheld_smape_whole": round(float(w_whole), 6) if w_whole is not None else None,
            "withheld_smape_subedits": {
                "base_only": round(float(w_base), 6) if w_base is not None else None,
                "rx0_only": round(float(w_sub0), 6) if w_sub0 is not None else None,
                "rx1_only": round(float(w_sub1), 6) if w_sub1 is not None else None,
            },
            "withheld_smape_best_subedit": round(w_best_sub, 6) if comps_ok else None,
            "withheld_smape_native_rival": round(float(w_native), 6) if w_native is not None else None,
            "margin_vs_best_subedit": round(m_sub, 6) if comps_ok else None,
            "margin_vs_native_rival": round(m_nat, 6) if comps_ok else None,
            "beats_all_subedits": bool(comps_ok and result["whole_valid_2rxn"] and m_sub >= margin_tol),
            "beats_native_rival": bool(comps_ok and result["whole_valid_2rxn"] and m_nat >= margin_tol),
        })

    return result


# ---------------------------------------------------------------------------
# 10. Incumbent-Challenger Replacement Rule & Decision-Relevant Active Probing
# ---------------------------------------------------------------------------

def should_challenger_displace_incumbent(
    incumbent_fit: dict[str, Any],
    challenger_fit: dict[str, Any],
    *,
    min_smape_improvement: float = 0.01,
    complexity_penalty_per_extra_rxn: float = 0.0025,
) -> dict[str, Any]:
    """
    Implements `03_web_diagnosis.md` Q2.1 ("Make the incumbent earn its replacement"):
      - Retains the incumbent whenever the challenger is invalid, hard-T- refuted, structurally
        identical (`exec_key` unchanged after zero-weight dropping), or fails to improve current
        admitted-condition SMAPE beyond `min_smape_improvement + complexity_penalty * max(0, delta_rxns)`.
    """
    inc_valid = bool(incumbent_fit.get("valid", True))
    chal_valid = bool(challenger_fit.get("valid", False))
    if not chal_valid or not challenger_fit.get("hard_tminus_ok", True):
        return {
            "challenger_displaced_incumbent": False,
            "reason": "challenger_invalid_or_hard_refuted",
            "incumbent_smape": float(incumbent_fit.get("train_smape", 1.0)),
            "challenger_smape": float(challenger_fit.get("train_smape", 1.0)),
            "required_improvement": float(min_smape_improvement),
            "realized_improvement": 0.0,
        }
    if not inc_valid or not incumbent_fit.get("hard_tminus_ok", True):
        return {
            "challenger_displaced_incumbent": True,
            "reason": "incumbent_invalid_or_hard_refuted",
            "incumbent_smape": float(incumbent_fit.get("train_smape", 1.0)),
            "challenger_smape": float(challenger_fit.get("train_smape", 1.0)),
            "required_improvement": 0.0,
            "realized_improvement": float(incumbent_fit.get("train_smape", 1.0) - challenger_fit.get("train_smape", 1.0)),
        }

    if incumbent_fit.get("exec_key") == challenger_fit.get("exec_key"):
        return {
            "challenger_displaced_incumbent": False,
            "reason": "collapsed_to_identical_exec_key",
            "incumbent_smape": float(incumbent_fit["train_smape"]),
            "challenger_smape": float(challenger_fit["train_smape"]),
            "required_improvement": float(min_smape_improvement),
            "realized_improvement": 0.0,
        }

    n_inc = len(incumbent_fit.get("reactions", []))
    n_chal = len(challenger_fit.get("reactions", []))
    extra_rxns = max(0, n_chal - n_inc)
    req_gain = float(min_smape_improvement + complexity_penalty_per_extra_rxn * extra_rxns)
    inc_sm = float(incumbent_fit["train_smape"])
    chal_sm = float(challenger_fit["train_smape"])
    gain = float(inc_sm - chal_sm)
    displaced = bool(gain >= req_gain)
    return {
        "challenger_displaced_incumbent": displaced,
        "reason": "challenger_earned_replacement" if displaced else "insufficient_improvement_retain_incumbent",
        "incumbent_smape": round(inc_sm, 6),
        "challenger_smape": round(chal_sm, 6),
        "required_improvement": round(req_gain, 6),
        "realized_improvement": round(gain, 6),
    }


def build_species_balanced_action_shortlist(
    avail_actions: Sequence[dict[str, Any]],
    max_actions: int = 12,
) -> list[dict[str, Any]]:
    """Deterministically builds a round-robin species-balanced shortlist of up to `max_actions` legal probes."""
    if len(avail_actions) <= max_actions:
        return list(avail_actions)
    by_sp: dict[str, list[dict[str, Any]]] = {}
    for act in sorted(avail_actions, key=lambda a: (str(a.get("species", "")), float(a.get("dose", 0.0)), str(a["condition_id"]))):
        by_sp.setdefault(str(act.get("species", "")), []).append(act)
    sp_keys = sorted(by_sp.keys())
    shortlist: list[dict[str, Any]] = []
    round_idx = 0
    while len(shortlist) < max_actions:
        added_any = False
        for sp in sp_keys:
            if round_idx < len(by_sp[sp]):
                shortlist.append(by_sp[sp][round_idx])
                added_any = True
                if len(shortlist) >= max_actions:
                    break
        if not added_any:
            break
        round_idx += 1
    return shortlist


def _build_independent_rate_perturbation_xmls(
    partial_xml: str,
    cand_xml: str,
    rate_pert_factors: Sequence[float] = (0.85, 1.0, 1.15),
) -> list[str]:
    """
    Constructs independent per-rate-parameter uncertainty ensemble XMLs (Codex P0-12):
      - Index `0` is ALWAYS the exact nominal `cand_xml` (`1.0` on all added parameters).
      - Perturbs each newly added reaction rate `<parameter>` INDEPENDENTLY (Cartesian product
        across `{low, 1.0, high}` when `n_added <= 2`, and single-parameter axis perturbations
        plus all-low / all-high / alternating corners when `n_added > 2`).
    """
    p_doc = libsbml.readSBMLFromString(partial_xml)
    c_doc = libsbml.readSBMLFromString(cand_xml)
    if p_doc is None or c_doc is None or p_doc.getModel() is None or c_doc.getModel() is None:
        return [cand_xml]
    pm = p_doc.getModel()
    cm = c_doc.getModel()
    orig_pids = {pm.getParameter(i).getId() for i in range(pm.getNumParameters())}
    added_pids = [
        cm.getParameter(i).getId()
        for i in range(cm.getNumParameters())
        if cm.getParameter(i).getId() not in orig_pids
        and cm.getParameter(i).isSetValue()
        and "km" not in cm.getParameter(i).getId().lower()
    ]
    if not added_pids:
        return [cand_xml]

    non_unit = [float(f) for f in rate_pert_factors if abs(float(f) - 1.0) > 1e-12]
    if not non_unit:
        return [cand_xml]
    f_low, f_high = min(non_unit), max(non_unit)
    k_n = len(added_pids)

    scale_vectors: list[tuple[float, ...]] = [tuple(1.0 for _ in range(k_n))]
    seen_vecs: set[tuple[float, ...]] = {scale_vectors[0]}

    def _add_vec(v: tuple[float, ...]) -> None:
        rv = tuple(round(x, 6) for x in v)
        if rv not in seen_vecs:
            seen_vecs.add(rv)
            scale_vectors.append(v)

    for idx_p in range(k_n):
        for fv in (f_low, f_high):
            vec = [1.0] * k_n
            vec[idx_p] = fv
            _add_vec(tuple(vec))
    if k_n <= 4:
        for prod_v in itertools.product((f_low, f_high), repeat=k_n):
            _add_vec(tuple(float(x) for x in prod_v))
    else:
        _add_vec(tuple(f_low for _ in range(k_n)))
        _add_vec(tuple(f_high for _ in range(k_n)))
        _add_vec(tuple(f_low if (i % 2 == 0) else f_high for i in range(k_n)))
        _add_vec(tuple(f_high if (i % 2 == 0) else f_low for i in range(k_n)))

    out_xmls: list[str] = [cand_xml]
    for s_vec in scale_vectors[1:]:
        d_copy = c_doc.clone()
        m_copy = d_copy.getModel()
        for pid, mult in zip(added_pids, s_vec):
            par = m_copy.getParameter(pid)
            if par is not None and par.isSetValue():
                par.setValue(float(par.getValue()) * float(mult))
        out_xmls.append(libsbml.writeSBMLToString(d_copy))
    return out_xmls


def select_v21_incumbent_challenger_probe(
    partial_xml: str,
    sedml: SedmlSpec,
    observations: Sequence[dict[str, Any]],
    action_menu: Sequence[dict[str, Any]],
    incumbent_fit: dict[str, Any],
    challenger_fit: dict[str, Any],
    *,
    broker: Any | None = None,
    rate_pert_factors: Sequence[float] = (0.85, 1.0, 1.15),
    abs_fit_tol: float = 0.03,
    rel_fit_tol: float = 0.35,
    abs_err_floor: float = 1e-3,
    rel_err_floor: float = 1e-2,
    max_shortlist: int = 12,
) -> dict[str, Any]:
    """
    Decision-Relevant Incumbent-vs-Challenger Active Probe Selector (`03_web_diagnosis.md` Q2.5):
      - Anchors contest strictly on current incumbent vs structurally different, competitively fitting
        challenger (`challenger_smape <= incumbent_smape + 0.03 + 0.35 * incumbent_smape`).
      - Ranks legal actions (species-balanced shortlist of <= 12) by separation surviving BOTH
        within-hypothesis `{0.85, 1.0, 1.15}` rate-perturbation envelopes AND numerical error floor.
      - Triggers predeclared ordinary fallback (`active_probe_status="indistinguishable_fallback"`)
        whenever NO legal intervention separates the hypotheses (e.g. observationally equivalent
        participant-modifier declarations or constant boundary-species rate confounding!).
    """
    purchased = {str(o.get("condition_id", "")) for o in observations if isinstance(o, dict)}
    avail = [a for a in action_menu if str(a["condition_id"]) not in purchased]
    if not avail:
        fallback_act = action_menu[0]
        return {
            "selected_action": fallback_act,
            "active_probe_status": "exhausted_menu_fallback",
            "separation_above_allowance": False,
            "surviving_separation_score": 0.0,
            "commitment": None,
        }

    shortlist = build_species_balanced_action_shortlist(avail, max_actions=max_shortlist)
    fallback_act = shortlist[0]

    inc_sm = float(incumbent_fit.get("train_smape", 1.0))
    chal_sm = float(challenger_fit.get("train_smape", 1.0))
    competitive_cap = inc_sm + abs_fit_tol + rel_fit_tol * inc_sm

    if incumbent_fit.get("exec_key") == challenger_fit.get("exec_key"):
        return {
            "selected_action": fallback_act,
            "active_probe_status": "indistinguishable_fallback",
            "fallback_reason": "identical_exec_key",
            "separation_above_allowance": False,
            "surviving_separation_score": 0.0,
            "commitment": None,
        }

    if chal_sm > competitive_cap:
        return {
            "selected_action": fallback_act,
            "active_probe_status": "uncompetitive_challenger_fallback",
            "fallback_reason": f"challenger_smape_{chal_sm:.4f}_exceeds_{competitive_cap:.4f}",
            "separation_above_allowance": False,
            "surviving_separation_score": 0.0,
            "commitment": None,
        }

    base_obs = observations[0]
    fids = list(base_obs["floating_species"])
    base_jit = base_obs.get("numerical_jitter") or {}
    base_scales = {sp: max(float(np.max(np.abs(base_obs["conc"][sp]))), 1e-4) for sp in fids}

    inc_xmls = _build_independent_rate_perturbation_xmls(partial_xml, incumbent_fit["sbml_xml"], rate_pert_factors)
    chal_xmls = _build_independent_rate_perturbation_xmls(partial_xml, challenger_fit["sbml_xml"], rate_pert_factors)
    nom_idx = 0

    def _sim_cand(xml_s: str, ov: dict[str, float]) -> dict[str, Any] | None:
        if broker is not None and hasattr(broker, "simulate_candidate"):
            return broker.simulate_candidate(xml_s, overrides=ov, max_points=51)
        try:
            return simulate_sbml(xml_s, sedml, initial_conc_overrides=ov, max_points=51)
        except Exception:
            return None

    best_score = 0.0
    best_choice: dict[str, Any] | None = None

    for act in shortlist:
        ov = act["overrides"]
        inc_sims = [_sim_cand(x_s, ov) for x_s in inc_xmls]
        chal_sims = [_sim_cand(x_s, ov) for x_s in chal_xmls]
        if any(s is None for s in inc_sims) or any(s is None for s in chal_sims):
            continue

        t_vec = inc_sims[nom_idx]["time"]
        T = len(t_vec)
        if T < 6:
            continue
        t1, t2 = T // 3, (2 * T) // 3
        windows = [
            ("early", 0, max(2, t1)),
            ("mid", t1, max(t1 + 2, t2)),
            ("late", t2, T),
            ("full", 0, T),
        ]

        for sp in fids:
            inc_stack = np.vstack([np.asarray(s["conc"][sp], dtype=np.float64) for s in inc_sims])
            chal_stack = np.vstack([np.asarray(s["conc"][sp], dtype=np.float64) for s in chal_sims])
            inc_low, inc_high = np.min(inc_stack, axis=0), np.max(inc_stack, axis=0)
            chal_low, chal_high = np.min(chal_stack, axis=0), np.max(chal_stack, axis=0)

            band_gap = np.maximum(0.0, np.maximum(inc_low - chal_high, chal_low - inc_high))
            sp_scale = max(
                base_scales[sp],
                float(np.max(np.abs(inc_stack[nom_idx]))),
                float(np.max(np.abs(chal_stack[nom_idx]))),
                1e-4,
            )
            jit_v = float(base_jit.get(sp, 0.0))
            if not math.isfinite(jit_v) or jit_v < 0.0:
                jit_v = 0.0
            err_floor = float(abs_err_floor + rel_err_floor * sp_scale + 20.0 * jit_v)

            for w_name, a_i, b_i in windows:
                seg_gap = band_gap[a_i:b_i]
                mean_gap = float(np.mean(seg_gap))
                q75_gap = float(np.quantile(seg_gap, 0.75))
                if mean_gap > err_floor and q75_gap > err_floor:
                    norm_sep = (mean_gap - err_floor) / sp_scale
                    if norm_sep > best_score:
                        best_score = norm_sep
                        best_choice = {
                            "action": act,
                            "target_observable": sp,
                            "time_window": {
                                "label": w_name,
                                "t_start": round(float(t_vec[a_i]), 4),
                                "t_end": round(float(t_vec[b_i - 1]), 4),
                            },
                            "incumbent_pred_window_mean": round(float(np.mean(inc_stack[nom_idx, a_i:b_i])), 6),
                            "challenger_pred_window_mean": round(float(np.mean(chal_stack[nom_idx, a_i:b_i])), 6),
                            "mean_band_gap": round(mean_gap, 6),
                            "error_floor": round(err_floor, 6),
                        }

    if best_choice is None or best_score <= 0.0:
        return {
            "selected_action": fallback_act,
            "active_probe_status": "indistinguishable_fallback",
            "fallback_reason": "zero_separation_surviving_uncertainty_and_error_floor",
            "separation_above_allowance": False,
            "surviving_separation_score": 0.0,
            "shortlist_size": len(shortlist),
            "commitment": None,
        }

    disputed_dep = f"incumbent({incumbent_fit.get('exec_hash', 'inc')[:10]})_vs_challenger({challenger_fit.get('exec_hash', 'chal')[:10]})"
    return {
        "selected_action": best_choice["action"],
        "active_probe_status": "active_discriminating_probe",
        "separation_above_allowance": True,
        "surviving_separation_score": round(float(best_score), 6),
        "shortlist_size": len(shortlist),
        "commitment": {
            "condition_id": best_choice["action"]["condition_id"],
            "disputed_dependency": disputed_dep,
            "target_observable": best_choice["target_observable"],
            "time_window": best_choice["time_window"],
            "incumbent_pred": best_choice["incumbent_pred_window_mean"],
            "challenger_pred": best_choice["challenger_pred_window_mean"],
            "mean_band_gap": best_choice["mean_band_gap"],
            "error_floor": best_choice["error_floor"],
        },
    }


# ---------------------------------------------------------------------------
# 11. Frozen Source (Pilot-10A) + Independent Synthetic Donor Bank Builder
# ---------------------------------------------------------------------------

def _prepare_public_donor_probe1_and_lazy_probe2(
    broker: ExperimentBroker,
) -> tuple[dict[str, Any] | None, Callable[[], dict[str, Any] | None] | None]:
    """
    Purchases ONLY `probe_1` upfront and returns a lazy `purchase_probe2_fn` closure so `probe_2`
    literally does not exist in memory until AFTER Phase-1 fitting & SHA-256 commit (`P0-6`)!
    """
    chosen: list[dict[str, Any]] = []
    seen_sp: set[str] = set()
    for act in broker.action_menu:
        if act["species"] not in seen_sp:
            chosen.append(act)
            seen_sp.add(act["species"])
            if len(chosen) == 2:
                break
    for act in broker.action_menu:
        if len(chosen) >= 2:
            break
        if act not in chosen:
            chosen.append(act)
    if len(chosen) < 2:
        return None, None
    p1 = broker.request_perturbation(chosen[0]["condition_id"])
    p2_cid = chosen[1]["condition_id"]
    return p1, (lambda: broker.request_perturbation(p2_cid))


def build_frozen_v21_motif_bank(
    donor_trajectory_bundles: Sequence[dict[str, Any]] | None = None,
    *,
    donor_instances: Sequence[dict[str, Any]] | None = None,
    model_to_family: dict[str, str] | None = None,
    synthetic_donor_bundles: Sequence[dict[str, Any]] | None = None,
    include_default_synthetic_donors: bool = True,
    margin_tol: float = DEFAULT_MOTIF_ADMISSION_MARGIN,
) -> dict[str, Any]:
    """
    Builds the frozen v2.1 connected 2-reaction donor bank strictly from:
      1. Out-of-family Pilot-10A trajectories (`baseline, probe_1` upfront + lazy `purchase_probe2_fn`
         invoked strictly AFTER Phase-1 commit — ZERO `truth_xml` passed into admission, ZERO reference
         signatures, ZERO hidden scores!),
      2. Independent synthetic donor fixtures (`donor_origin="synthetic_fixture"`, stripped on export!).
    """
    bundles: list[dict[str, Any]] = list(donor_trajectory_bundles or [])

    if donor_instances is not None:
        if model_to_family is None:
            fg = build_public_family_groups(list(donor_instances))
            model_to_family = fg["model_to_family"]
        pilot_split = build_frozen_pilot_split_v1(list(donor_instances)) if len(donor_instances) == 35 else None
        allowed_10a = set(pilot_split["pilot_10"]) if pilot_split is not None else {d["model_id"] for d in donor_instances}

        for inst in sorted(donor_instances, key=lambda x: x["model_id"]):
            mid = inst["model_id"]
            if mid not in allowed_10a:
                continue
            fam = model_to_family[mid]
            t_xml = inst["truth_xml_path"].read_text(encoding="utf-8")
            p_xml = inst["partial_xml_path"].read_text(encoding="utf-8")
            sed_spec = parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8"))
            broker = ExperimentBroker(t_xml, p_xml, sed_spec, budget=NumericalBudget(max_perts=2))
            base = broker.get_baseline()
            p1, lazy_p2 = _prepare_public_donor_probe1_and_lazy_probe2(broker)
            if p1 is not None and lazy_p2 is not None:
                bundles.append({
                    "partial_xml": p_xml,
                    "baseline_obs": base,
                    "probe1_obs": p1,
                    "purchase_probe2_fn": lazy_p2,
                    "sedml": sed_spec,
                    "donor_family": fam,
                    "donor_origin": "pilot_10a",
                })

    if synthetic_donor_bundles is not None:
        bundles.extend(synthetic_donor_bundles)
    elif include_default_synthetic_donors:
        from hegel_v2_scigym.v21_synthetic_admission import build_synthetic_donor_trajectory_bundles
        bundles.extend(build_synthetic_donor_trajectory_bundles())

    all_entries: list[dict[str, Any]] = []
    all_donor_families: set[str] = set()
    donor_reports: list[dict[str, Any]] = []
    for bnd in bundles:
        d_fam = str(bnd.get("donor_family", "unknown_family"))
        all_donor_families.add(d_fam)
        p2_arg = bnd["purchase_probe2_fn"] if "purchase_probe2_fn" in bnd else bnd["probe2_obs"]
        adm = extract_and_admit_v21_motifs_from_donor(
            partial_xml=bnd["partial_xml"],
            baseline_obs=bnd["baseline_obs"],
            probe1_obs=bnd["probe1_obs"],
            probe2_obs=p2_arg,
            sedml=bnd["sedml"],
            donor_family=d_fam,
            donor_origin=str(bnd.get("donor_origin", "pilot_10a")),
            margin_tol=margin_tol,
        )
        all_entries.extend(adm["admitted_motifs"])
        donor_reports.append({
            "donor_family": adm["donor_family"],
            "donor_origin": adm["donor_origin"],
            "status": adm["status"],
            "committed_before_probe2": adm.get("committed_before_probe2", False),
            "commit_package_sha256": adm.get("commit_package_sha256"),
            "num_candidates_tested": adm.get("num_candidates_tested", 0),
            "num_admitted": adm.get("num_admitted", 0),
            "admission_receipts": adm.get("admission_receipts", []),
        })

    all_entries.sort(key=lambda e: (e["motif"]["motif_id"], e["pre_export_donor_family"]))
    raw_payload = {
        "entries": all_entries,
        "all_donor_families": sorted(all_donor_families),
    }
    global_export = export_v21_recipient_motif_bank(raw_payload, recipient_family=None)
    return {
        "schema_version": V21_MOTIF_BANK_SCHEMA_VERSION,
        "margin_tol": float(margin_tol),
        "num_donor_bundles": len(bundles),
        "num_raw_admitted_entries": len(all_entries),
        "num_unique_motifs": global_export["num_motifs"],
        "global_anonymized_bank_sha256": global_export["bank_sha256"],
        "single_reaction_entries_count": 0,
        "all_donor_families": sorted(all_donor_families),
        "entries": all_entries,
        "donor_reports": donor_reports,
    }
