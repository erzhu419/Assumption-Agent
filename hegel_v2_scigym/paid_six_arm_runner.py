"""
Hegel v2 SciGym — Six-Arm Paid Experiment Runner, Shared Numerical Adapter, Modifier-Ablation Tool,
Post-Lock Modifier-Mismatch Auditor, and Pilot-10 -> Remaining-25 Expansion Gate Evaluator.

Implements the exact specification of `03_web_diagnosis.md` (Sections 2, 3, 4, 5) & `04_triage_decision.md`:
  - Exact 4 LLM slots per model (`Call 0` .. `Call 3`), `B_pert = 2`, shared frozen
    `NumericalBudget(4096 / 128 / 2048 / 180s)`, zero extra repair calls on malformed JSON.
  - Verbatim modifier-parsimony instruction present identically in ALL 6 arms' system prompts.
  - Uniform shared numerical adapter (`normalize_typed_reaction_spec`, `_fit_rxn_subset_joint`,
    `compile_typed_reactions_to_sbml`, `validate_candidate_against_scaffold(..., reject_inert=True)`,
    `_polish_candidate_training_admitted`) returning actual fitted & emitted support (including dropped
    zero-weight terms) while keeping kinetic alternatives distinguishable by `(rpm_key, kind, km_mult)`.
  - Shared optional budgeted modifier-ablation tool (`compare_modifier_ablation`) refitting the entire
    candidate with the lawful modifier-free alternative (or returning `"not_comparable"` when none exists,
    such as zero-reactant modifier-driven production).
  - Exact 6 paid arms:
      1. `Flat_ReAct`
      2. `Flat_Reflexion`
      3. `Static_Indexed_Union`
      4. `Hegel_v2_NoTminus`
      5. `Hegel_v2_NoTplus_NoActive`
      6. `Hegel_v2_Full`
  - Post-lock `audit_modifier_mismatch(truth_xml, partial_xml, pred_xml)`.
  - Full 6-gate `evaluate_pilot10_expansion_gates(...)` with family-equal & leave-one-family-out diagnostics.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Sequence

import libsbml
import numpy as np

from hegel_v2_scigym.llm_interface import LLMClient, PINNED_CODEX_ACCOUNT
from hegel_v2_scigym.protocol_v2 import (
    ExperimentBroker,
    NumericalBudget,
    canonical_structure_hash,
    make_condition_id,
    validate_candidate_against_scaffold,
)
from hegel_v2_scigym.sbml_oracle import (
    SedmlSpec,
    compute_trajectory_smape,
    parse_sbml_structure,
    simulate_sbml,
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
    export_recipient_bank,
    instantiate_morphisms_for_recipient,
    reaction_to_joint_column,
)
from hegel_v2_scigym.zero_llm_controls import (
    _pick_precommitted_probes,
    _polish_candidate_training_admitted,
    _scale_xml_rates,
)

# Verbatim across ALL 6 paid arms (`03_web_diagnosis.md` Section 3):
MODIFIER_PARSIMONY_INSTRUCTION = (
    "Prefer the simpler executable reaction when admitted observations give the alternatives comparable support. "
    "For a proposed modifier, compare a lawful modifier-free alternative with the same reactants and products where available. "
    "Identify the observation that favors the added dependence. "
    "A downstream response supports a causal path and may leave the local reaction role unresolved."
)

PAID_SIX_ARMS: tuple[str, ...] = (
    "Flat_ReAct",
    "Flat_Reflexion",
    "Static_Indexed_Union",
    "Hegel_v2_NoTminus",
    "Hegel_v2_NoTplus_NoActive",
    "Hegel_v2_Full",
)

SUPPORTED_KINETIC_KINDS: tuple[str, ...] = (
    "mass_action",
    "mm",
    "hill_act",
    "hill_rep",
    "inhib_conv",
    "hill_mod_conv",
    "saturating_auto",
)

DONOR_ENABLED_ARMS = frozenset({"Static_Indexed_Union", "Hegel_v2_NoTminus", "Hegel_v2_Full"})
HARD_TMINUS_ARMS = frozenset({"Hegel_v2_NoTplus_NoActive", "Hegel_v2_Full"})
ROBUST_ACTIVE_ARMS = frozenset({"Static_Indexed_Union", "Hegel_v2_NoTminus", "Hegel_v2_Full"})
LLM_PROBE_CHOICE_ARMS = frozenset({"Flat_ReAct", "Flat_Reflexion"})

EXPECTED_PILOT10_MODEL_IDS: tuple[str, ...] = (
    "BIOMD0000000076",
    "BIOMD0000000459",
    "BIOMD0000000461",
    "BIOMD0000000462",
    "BIOMD0000000728",
    "BIOMD0000000793",
    "BIOMD0000000892",
    "BIOMD0000000894",
    "BIOMD0000000899",
    "BIOMD0000000966",
)

REQUIRED_PILOT10_COMPARATORS: tuple[str, ...] = (
    "Flat_ReAct",
    "Flat_Reflexion",
    "Static_Indexed_Union",
    "Hegel_v2_NoTminus",
    "Hegel_v2_NoTplus_NoActive",
    "Scaffold_Only_Shortcut",
    "Native_SINDy_B2",
    "Classical_SINDy_Tminus",
    "Zero_Token_Full_Twin",
    "Classical_SINDy_Tminus_v2_Hard",
    "Zero_Token_Full_Twin_v2_Hard",
)

REQUIRED_INTEGRITY_RECEIPT_KEYS: tuple[str, ...] = (
    "truth_false_vetoes",
    "uncharged_calls",
    "deferred_scoring_enforced",
    "distinct_secret_commitment",
    "account_enforced",
)


# ---------------------------------------------------------------------------
# 1. Information-Boundary Broker Proxy (Hides `_truth_xml` + Write-Once Lock)
# ---------------------------------------------------------------------------

class PipeOracleBrokerClient:
    """
    Out-of-process OS-pipe oracle client: the controller subprocess NEVER receives `truth_xml`,
    `truth_xml_path`, private evaluation secrets, or any `ExperimentBroker` object (not even in
    Python closures!). Only `get_baseline`, `request_perturbation`, and `lock_submission` cross
    the IPC pipe to the parent evaluator process; candidate-side ODE simulations run locally
    strictly on `cand_xml` under the episode's `NumericalBudget`.
    """

    def __init__(
        self,
        conn: Any,
        *,
        partial_xml: str,
        sedml: SedmlSpec,
        action_menu: list[dict[str, Any]],
        budget: NumericalBudget,
    ) -> None:
        self._conn = conn
        self.partial_xml = partial_xml
        self.sedml = sedml
        self.action_menu = list(action_menu)
        self.budget = budget
        self.observations: list[dict[str, Any]] = []
        self.jitter_by_cid: dict[str, dict[str, float]] = {}
        self.probe_log: list[dict[str, Any]] = []
        self.locked_submission_xml: str | None = None
        self.locked_submission_sha256: str | None = None
        self.locked_budget_receipt: dict[str, Any] | None = None
        self.locked: bool = False
        self.abstained: bool = False
        self._baseline_cached: dict[str, Any] | None = None

    def get_baseline(self) -> dict[str, Any]:
        if self._baseline_cached is not None:
            return self._baseline_cached
        self._conn.send(("get_baseline",))
        reply = self._conn.recv()
        if not isinstance(reply, dict) or not reply.get("ok"):
            raise RuntimeError(f"Oracle pipe get_baseline failed: {reply}")
        obs = reply["obs"]
        self._baseline_cached = obs
        self.observations = list(reply["observations"])
        self.jitter_by_cid = dict(reply["jitter_by_cid"])
        return obs

    def request_perturbation(
        self,
        condition_id: str,
        prospective_note: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        self._conn.send(("request_perturbation", str(condition_id), prospective_note))
        reply = self._conn.recv()
        if not isinstance(reply, dict) or not reply.get("ok"):
            raise RuntimeError(f"Oracle pipe request_perturbation failed: {reply}")
        self.budget.perts_used = int(reply["perts_used"])
        self.observations = list(reply["observations"])
        self.jitter_by_cid = dict(reply["jitter_by_cid"])
        synced_log = list(reply["probe_log"])
        # The parent records purchases. Only the worker observes the post-refit tournament.
        for old_row, synced_row in zip(self.probe_log, synced_log):
            if (old_row["slot"], old_row["condition_id"]) == (synced_row["slot"], synced_row["condition_id"]):
                for field in ("realized_update", "post_probe_winner_exec_key", "current_condition_digest"):
                    if field in old_row:
                        synced_row[field] = old_row[field]
        self.probe_log = synced_log
        return reply["obs"]

    def simulate_candidate(
        self,
        cand_xml: str,
        overrides: dict[str, float] | None = None,
        max_points: int = 51,
        rtol: float = 1e-6,
        atol: float = 1e-10,
    ) -> dict[str, Any] | None:
        struct_hash = canonical_structure_hash(cand_xml)
        if not self.budget.charge_compile(struct_hash):
            return None
        xml_hash = hashlib.sha256(cand_xml.encode("utf-8")).hexdigest()[:16]
        cid = make_condition_id(overrides)
        cache_key = f"{xml_hash}|{cid}|{max_points}|{rtol}|{atol}"
        if cache_key in self.budget._sim_cache:
            self.budget.cache_hits += 1
            return self.budget._sim_cache[cache_key]
        if not self.budget.admit_and_charge_forward_sim(1):
            return None

        def _pre_attempt(attempt_num: int) -> bool:
            if attempt_num == 1:
                return True
            return self.budget.admit_and_charge_forward_sim(1)

        try:
            sim = simulate_sbml(
                cand_xml,
                self.sedml,
                initial_conc_overrides=overrides,
                max_points=max_points,
                rtol=rtol,
                atol=atol,
                allow_stiff_fallback=True,
                pre_attempt_cb=_pre_attempt,
            )
            self.budget._sim_cache[cache_key] = sim
            return sim
        except Exception:
            return None

    def lock_submission(self, cand_xml: str | None) -> dict[str, Any]:
        if self.locked:
            raise RuntimeError("Submission already locked")
        self.locked = True
        self.abstained = cand_xml is None
        self.locked_submission_xml = cand_xml
        self.locked_submission_sha256 = (
            hashlib.sha256(cand_xml.encode("utf-8")).hexdigest() if cand_xml is not None else None
        )
        self.locked_budget_receipt = self.budget.receipt()
        self._conn.send(("lock_submission", cand_xml, self.locked_budget_receipt))
        reply = self._conn.recv()
        if not isinstance(reply, dict) or not reply.get("ok"):
            raise RuntimeError(f"Oracle pipe lock_submission failed: {reply}")
        return dict(reply["receipt"])


class ControllerSafeBrokerProxy:
    """
    Encapsulates `ExperimentBroker` inside a private closure so controller / arm code has ZERO
    attribute path to `_truth_xml`, and strictly enforces write-once submission locking
    (supporting explicit abstention `lock_submission(None)`).
    """

    def __init__(self, broker: ExperimentBroker) -> None:
        def _get_partial_xml() -> str:
            return broker.partial_xml

        def _get_sedml() -> SedmlSpec:
            return broker.sedml

        def _get_budget() -> NumericalBudget:
            return broker.budget

        def _get_action_menu() -> list[dict[str, Any]]:
            return list(broker.action_menu)

        def _get_observations() -> list[dict[str, Any]]:
            return broker.observations

        def _get_jitter_by_cid() -> dict[str, dict[str, float]]:
            return broker.jitter_by_cid

        def _get_probe_log() -> list[dict[str, Any]]:
            return broker.probe_log

        def _get_locked_xml() -> str | None:
            return broker.locked_submission_xml

        state = {"locked_once": False}

        def _lock_once(cand_xml: str | None) -> dict[str, Any]:
            if state["locked_once"]:
                raise RuntimeError("Submission already locked")
            state["locked_once"] = True
            res = broker.lock_submission(cand_xml)
            return res if isinstance(res, dict) else {"locked": True, "abstained": cand_xml is None}

        def _get_baseline() -> dict[str, Any]:
            return broker.get_baseline()

        def _request_perturbation(
            condition_id: str,
            prospective_note: dict[str, Any] | None = None,
        ) -> dict[str, Any] | None:
            return broker.request_perturbation(condition_id, prospective_note=prospective_note)

        def _simulate_candidate(
            cand_xml: str,
            overrides: dict[str, float] | None = None,
            max_points: int = 51,
            rtol: float = 1e-6,
            atol: float = 1e-10,
        ) -> dict[str, Any] | None:
            return broker.simulate_candidate(
                cand_xml,
                overrides=overrides,
                max_points=max_points,
                rtol=rtol,
                atol=atol,
            )

        def _get_locked_sha() -> str | None:
            return getattr(broker, "locked_submission_sha256", None)

        def _get_abstained() -> bool:
            return bool(getattr(broker, "abstained", broker.locked_submission_xml is None and state["locked_once"]))

        def _is_locked() -> bool:
            return bool(state["locked_once"] or getattr(broker, "locked", False))

        self._get_partial_xml = _get_partial_xml
        self._get_sedml = _get_sedml
        self._get_budget = _get_budget
        self._get_action_menu = _get_action_menu
        self._get_observations = _get_observations
        self._get_jitter_by_cid = _get_jitter_by_cid
        self._get_probe_log = _get_probe_log
        self._get_locked_xml = _get_locked_xml
        self._get_locked_sha = _get_locked_sha
        self._get_abstained = _get_abstained
        self._is_locked = _is_locked
        self.get_baseline = _get_baseline
        self.request_perturbation = _request_perturbation
        self.simulate_candidate = _simulate_candidate
        self.lock_submission = _lock_once

    @property
    def partial_xml(self) -> str:
        return self._get_partial_xml()

    @property
    def sedml(self) -> SedmlSpec:
        return self._get_sedml()

    @property
    def budget(self) -> NumericalBudget:
        return self._get_budget()

    @property
    def action_menu(self) -> list[dict[str, Any]]:
        return self._get_action_menu()

    @property
    def observations(self) -> list[dict[str, Any]]:
        return self._get_observations()

    @property
    def jitter_by_cid(self) -> dict[str, dict[str, float]]:
        return self._get_jitter_by_cid()

    @property
    def probe_log(self) -> list[dict[str, Any]]:
        return self._get_probe_log()

    @property
    def locked_submission_xml(self) -> str | None:
        return self._get_locked_xml()

    @property
    def is_locked(self) -> bool:
        return self._is_locked()

    @property
    def locked(self) -> bool:
        return self._is_locked()

    @property
    def abstained(self) -> bool:
        return self._get_abstained()

    @property
    def locked_submission_sha256(self) -> str | None:
        return self._get_locked_sha()


# ---------------------------------------------------------------------------
# 2. Uniform Shared Typed Reaction Schema & Numerical Adapter
# ---------------------------------------------------------------------------

def make_reaction_distinguishable_key(rx: dict[str, Any]) -> tuple[Any, str, float]:
    """Distinguishes executable kinetic alternatives sharing the same `rpm_key` by `(rpm_key, kind, km_mult)`."""
    rpm_key = (
        tuple(sorted(set(rx["reactants"]))),
        tuple(sorted(set(rx["products"]))),
        tuple(sorted(set(rx["modifiers"]))),
    )
    kspec = rx.get("kinetic_spec") or {"kind": rx.get("kinetic_kind", "mass_action")}
    kind = str(kspec.get("kind", "mass_action"))
    mult = 1.0 if kind == "mass_action" else round(float(kspec.get("km_mult", 1.0)), 4)
    return (rpm_key, kind, mult)


def make_bundle_exec_key(rxns: Sequence[dict[str, Any]]) -> tuple[tuple[Any, str, float], ...]:
    """Canonical executable structure key keeping kinetic alternatives distinguishable during selection."""
    return tuple(sorted(make_reaction_distinguishable_key(r) for r in rxns))


def compute_species_medians(F_obs: Sequence[str], X_kin: np.ndarray) -> dict[str, float]:
    if X_kin.ndim != 2 or X_kin.shape[0] == 0 or X_kin.shape[1] != len(F_obs):
        return {s: 1.0 for s in F_obs}
    return {
        F_obs[i]: max(float(np.median(np.maximum(X_kin[:, i], 0.0))), 1e-3)
        for i in range(len(F_obs))
    }


def normalize_typed_reaction_spec(
    raw_rx: dict[str, Any],
    F_obs: Sequence[str],
    sp_meds: dict[str, float],
    existing_rpm: set[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
    donor_prov_lookup: dict[tuple[Any, str, float], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """
    Validates & normalizes an LLM-proposed or library typed reaction dict into the concrete format
    expected by `_fit_rxn_subset_joint` and `compile_typed_reactions_to_sbml`.
    Returns `(normalized_rx, "ok")` or `(None, rejection_reason)`.
    """
    if not isinstance(raw_rx, dict):
        return None, "reaction_not_dict"

    f_set = set(F_obs)
    raw_r = raw_rx.get("reactants", [])
    raw_p = raw_rx.get("products", [])
    raw_m = raw_rx.get("modifiers", [])
    if not (isinstance(raw_r, (list, tuple)) and isinstance(raw_p, (list, tuple)) and isinstance(raw_m, (list, tuple))):
        return None, "participants_must_be_lists"

    reactants = sorted({str(s) for s in raw_r})
    products = sorted({str(s) for s in raw_p})
    modifiers = sorted({str(s) for s in raw_m})

    if any(s not in f_set for s in reactants + products + modifiers):
        return None, "unknown_or_non_pure_species"
    if len(reactants) > 2 or len(products) > 2 or len(modifiers) > 2:
        return None, "arity_exceeds_grammar_cap"
    if reactants == products:
        return None, "zero_net_stoichiometry"

    rpm_key = (tuple(reactants), tuple(products), tuple(modifiers))
    if rpm_key in existing_rpm:
        return None, "already_in_partial_scaffold"

    in_kspec = raw_rx.get("kinetic_spec") if isinstance(raw_rx.get("kinetic_spec"), dict) else {}
    kind = str(raw_rx.get("kinetic_kind") or in_kspec.get("kind") or raw_rx.get("kind") or "mass_action").strip()
    if kind not in SUPPORTED_KINETIC_KINDS:
        return None, f"unsupported_kinetic_kind:{kind}"

    raw_mult = raw_rx.get("km_mult", in_kspec.get("km_mult", 1.0))
    try:
        km_mult = float(raw_mult)
    except Exception:
        return None, "non_numeric_km_mult"
    if not math.isfinite(km_mult) or km_mult <= 0.0:
        return None, "non_positive_km_mult"
    km_mult = float(min(max(km_mult, 0.05), 20.0))

    if kind == "mass_action":
        kspec: dict[str, Any] = {"kind": "mass_action"}
    elif kind == "mm":
        if len(reactants) < 1:
            return None, "mm_requires_at_least_one_reactant"
        cand_denom = str(raw_rx.get("km_var") or in_kspec.get("denom_var") or reactants[0])
        allowed_vars = reactants + modifiers
        denom_var = cand_denom if cand_denom in allowed_vars else reactants[0]
        num_vars = list(dict.fromkeys(list(reactants) + list(modifiers)))
        kspec = {
            "kind": "mm",
            "num_vars": num_vars,
            "denom_var": denom_var,
            "km_mult": km_mult,
            "km": sp_meds[denom_var] * km_mult,
        }
    elif kind in ("hill_act", "hill_rep", "saturating_auto"):
        if len(modifiers) > 1:
            return None, f"{kind}_supports_at_most_one_modifier"
        if len(modifiers) == 1:
            var = modifiers[0]
        elif len(reactants) == 1:
            var = reactants[0]
        else:
            return None, f"{kind}_requires_single_modifier_or_single_reactant"
        if kind == "saturating_auto":
            kspec = {
                "kind": "saturating_auto",
                "var": var,
                "km_mult": km_mult,
                "km": sp_meds[var] * km_mult,
            }
        else:
            kspec = {
                "kind": kind,
                "var": var,
                "km_mult": km_mult,
                "km2": (sp_meds[var] * km_mult) ** 2,
            }
    elif kind in ("inhib_conv", "hill_mod_conv"):
        if len(reactants) != 1 or len(modifiers) != 1:
            return None, f"{kind}_requires_one_reactant_and_one_modifier"
        r0 = reactants[0]
        mod_var = modifiers[0]
        if kind == "inhib_conv":
            kspec = {
                "kind": "inhib_conv",
                "r0": r0,
                "mod_var": mod_var,
                "km_mult": km_mult,
                "km": sp_meds[mod_var] * km_mult,
            }
        else:
            kspec = {
                "kind": "hill_mod_conv",
                "r0": r0,
                "mod_var": mod_var,
                "km_mult": km_mult,
                "km2": (sp_meds[mod_var] * km_mult) ** 2,
            }
    else:
        return None, f"unhandled_kinetic_kind:{kind}"

    norm_rx: dict[str, Any] = {
        "reactants": reactants,
        "products": products,
        "modifiers": modifiers,
        "rpm_key": rpm_key,
        "kinetic_spec": kspec,
    }
    dkey = make_reaction_distinguishable_key(norm_rx)
    if donor_prov_lookup is not None and dkey in donor_prov_lookup:
        norm_rx["transport_provenance"] = dict(donor_prov_lookup[dkey])
    return norm_rx, "ok"


def serialize_reaction_for_prompt(rx: dict[str, Any]) -> dict[str, Any]:
    kspec = rx.get("kinetic_spec") or {"kind": "mass_action"}
    kind = str(kspec.get("kind", "mass_action"))
    out: dict[str, Any] = {
        "reactants": list(rx["reactants"]),
        "products": list(rx["products"]),
        "modifiers": list(rx["modifiers"]),
        "kinetic_kind": kind,
    }
    if kind != "mass_action":
        out["km_mult"] = round(float(kspec.get("km_mult", 1.0)), 4)
    if "rate" in rx:
        out["fitted_rate"] = float(f"{float(rx['rate']):.6g}")
    if "transport_provenance" in rx and rx["transport_provenance"] is not None:
        pv = rx["transport_provenance"]
        out["donor_template_hash"] = pv.get("template_hash")
        out["also_in_native_dictionary"] = bool(pv.get("also_in_native_dictionary", False))
    return out


def certify_hard_tminus_on_broker(
    broker: ControllerSafeBrokerProxy | ExperimentBroker,
    cand_xml: str,
) -> dict[str, Any]:
    """
    Executes BOTH fail-closed hard T- certificates (`require_jitter=True`) against all currently
    purchased broker conditions. Used ONLY in hard-T- arms (`Hegel_v2_NoTplus_NoActive`, `Hegel_v2_Full`).
    """
    base = broker.observations[0]
    perts = []
    for obs in broker.observations[1:]:
        ovs = obs["overrides"]
        if len(ovs) == 1:
            u = next(iter(ovs.keys()))
            perts.append((u, obs["condition_id"], obs))
    c_cons = certify_stoichiometric_conservation_cliff(
        cand_xml,
        broker.observations,
        require_jitter=True,
    )
    c_caus = certify_perturbation_causal_cone_cliff(
        cand_xml,
        base,
        perts,
        species_numerical_jitter=broker.jitter_by_cid.get("baseline"),
        pert_numerical_jitters=broker.jitter_by_cid,
        require_jitter=True,
    )
    refuted = bool(c_cons.get("refuted", False) or c_caus.get("refuted", False))
    return {
        "refuted": refuted,
        "eligible": not refuted,
        "cons_cert": c_cons,
        "causal_cert": c_caus,
        "num_violated_invariants": int(len(c_cons.get("violated_invariants", []))),
        "num_zero_row_violations": int(c_cons.get("num_zero_row_violations", 0)),
        "num_multi_species_violations": int(c_cons.get("num_multi_species_violations", 0)),
        "num_missing_causal_paths": int(len(c_caus.get("missing_causal_paths", []))),
    }


def fit_and_evaluate_candidate_bundle(
    broker: ControllerSafeBrokerProxy | ExperimentBroker,
    raw_reactions: Sequence[dict[str, Any]],
    *,
    F_obs: Sequence[str],
    sp_to_idx: dict[str, int],
    tpack: dict[str, Any],
    sp_meds: dict[str, float],
    existing_rpm: set[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
    arm: str,
    candidate_id: str,
    source_tag: str,
    donor_prov_lookup: dict[tuple[Any, str, float], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Uniform Shared Numerical Adapter applied identically across ALL 6 paid arms:
      1. Normalizes & validates schema; derives `rpm_key` and recipient-scale `km`/`km2`.
      2. Deduplicates duplicate `rpm_key` entries inside the same bundle before fitting.
      3. Fits nonnegative rates via `_fit_rxn_subset_joint(..., budget=broker.budget)`.
      4. Explicitly records any zero-weight dropped reactions vs actual emitted support.
      5. Compiles via `compile_typed_reactions_to_sbml` & validates via `validate_candidate_against_scaffold(..., reject_inert=True)`.
      6. Simulates on all admitted observations (charging `broker.budget`), computing per-condition & per-species SMAPE.
      7. For hard-T- arms ONLY, runs live fail-closed hard T- certification (`require_jitter=True`) with ZERO soft witness rank penalty!
    """
    rejected_schema: list[dict[str, Any]] = []
    dropped_dup_rpm: list[dict[str, Any]] = []
    unique_defs: list[dict[str, Any]] = []
    seen_bundle_rpm: set[tuple] = set()

    for idx_r, raw_rx in enumerate(raw_reactions):
        norm_rx, status = normalize_typed_reaction_spec(
            raw_rx,
            F_obs=F_obs,
            sp_meds=sp_meds,
            existing_rpm=existing_rpm,
            donor_prov_lookup=donor_prov_lookup,
        )
        if norm_rx is None:
            rejected_schema.append({"reaction_idx": idx_r, "reason": status, "raw": raw_rx})
            continue
        if norm_rx["rpm_key"] in seen_bundle_rpm:
            dropped_dup_rpm.append({"reaction_idx": idx_r, "reason": "duplicate_rpm_in_bundle", "reaction": serialize_reaction_for_prompt(norm_rx)})
            continue
        seen_bundle_rpm.add(norm_rx["rpm_key"])
        unique_defs.append(norm_rx)

    if not unique_defs:
        return {
            "candidate_id": candidate_id,
            "valid": False,
            "reason": "no_lawful_reactions_in_bundle",
            "source_tag": source_tag,
            "rejected_schema_reactions": rejected_schema,
            "dropped_duplicate_rpm_in_bundle": dropped_dup_rpm,
            "dropped_zero_weight_reactions": [],
            "rxns": [],
        }

    if broker.budget.exhausted():
        return {
            "candidate_id": candidate_id,
            "valid": False,
            "reason": "budget_exhausted_before_fit",
            "source_tag": source_tag,
            "rejected_schema_reactions": rejected_schema,
            "dropped_duplicate_rpm_in_bundle": dropped_dup_rpm,
            "dropped_zero_weight_reactions": [],
            "rxns": [],
        }

    fitted, joint_r2 = _fit_rxn_subset_joint(unique_defs, list(F_obs), sp_to_idx, tpack, budget=broker.budget)
    prov_by_dkey = {make_reaction_distinguishable_key(d): d.get("transport_provenance") for d in unique_defs}
    surviving_rpms = {fr["rpm_key"] for fr in fitted}
    for fr in fitted:
        pv = prov_by_dkey.get(make_reaction_distinguishable_key(fr))
        if pv is not None:
            fr["transport_provenance"] = dict(pv)

    dropped_zero = [
        serialize_reaction_for_prompt(d)
        for d in unique_defs
        if d["rpm_key"] not in surviving_rpms
    ]

    if not fitted:
        return {
            "candidate_id": candidate_id,
            "valid": False,
            "reason": "all_reactions_zero_weight_or_budget_exhausted",
            "source_tag": source_tag,
            "rejected_schema_reactions": rejected_schema,
            "dropped_duplicate_rpm_in_bundle": dropped_dup_rpm,
            "dropped_zero_weight_reactions": dropped_zero,
            "rxns": [],
        }

    try:
        cand_xml, added_pids = compile_typed_reactions_to_sbml(broker.partial_xml, fitted)
    except Exception as exc:
        return {
            "candidate_id": candidate_id,
            "valid": False,
            "reason": f"compile_error:{type(exc).__name__}",
            "source_tag": source_tag,
            "rejected_schema_reactions": rejected_schema,
            "dropped_duplicate_rpm_in_bundle": dropped_dup_rpm,
            "dropped_zero_weight_reactions": dropped_zero,
            "rxns": [],
        }

    ok_val, val_reason = validate_candidate_against_scaffold(broker.partial_xml, cand_xml, reject_inert=True)
    if not ok_val:
        return {
            "candidate_id": candidate_id,
            "valid": False,
            "reason": f"validator_rejected:{val_reason}",
            "source_tag": source_tag,
            "rejected_schema_reactions": rejected_schema,
            "dropped_duplicate_rpm_in_bundle": dropped_dup_rpm,
            "dropped_zero_weight_reactions": dropped_zero,
            "rxns": [],
        }

    cond_smapes: dict[str, float] = {}
    smapes_list: list[float] = []
    per_species_acc: dict[str, list[float]] = {s: [] for s in broker.observations[0]["floating_species"]}

    for obs in broker.observations:
        n_pts = min(len(obs["time"]), 51)
        sim = broker.simulate_candidate(cand_xml, overrides=obs["overrides"] or None, max_points=n_pts)
        if sim is None:
            return {
                "candidate_id": candidate_id,
                "valid": False,
                "reason": "simulation_failed_or_budget_exhausted",
                "source_tag": source_tag,
                "rejected_schema_reactions": rejected_schema,
                "dropped_duplicate_rpm_in_bundle": dropped_dup_rpm,
                "dropped_zero_weight_reactions": dropped_zero,
                "rxns": [],
            }
        t_sim = sim["time"]
        t_obs = obs["time"]
        obs_interp = {
            sid: np.interp(t_sim, t_obs, obs["conc"][sid])
            for sid in obs["floating_species"]
            if sid in obs["conc"]
        }
        c_sm = float(compute_trajectory_smape(obs_interp, sim["conc"]))
        cond_smapes[obs["condition_id"]] = c_sm
        smapes_list.append(c_sm)
        for sid, y_true in obs_interp.items():
            if sid in sim["conc"]:
                sp_sm = float(compute_trajectory_smape({sid: y_true}, {sid: sim["conc"][sid]}))
                per_species_acc.setdefault(sid, []).append(sp_sm)

    mean_smape = float(np.mean(smapes_list)) if smapes_list else 1.0
    species_smapes = {s: round(float(np.mean(vals)), 6) for s, vals in per_species_acc.items() if vals}
    exec_key = make_bundle_exec_key(fitted)
    rpm_struct_key = tuple(sorted(r["rpm_key"] for r in fitted))
    xml_sha256 = hashlib.sha256(cand_xml.encode("utf-8")).hexdigest()
    total_modifiers = sum(len(r["modifiers"]) for r in fitted)

    # Scientific ranking score has ZERO soft witness penalty (`03_web_diagnosis.md` Section 5)!
    sci_score = mean_smape + 0.004 * len(fitted)

    entry: dict[str, Any] = {
        "candidate_id": candidate_id,
        "valid": True,
        "reason": "ok",
        "source_tag": source_tag,
        "rxns": [dict(r) for r in fitted],
        "emitted_support": [serialize_reaction_for_prompt(r) for r in fitted],
        "rejected_schema_reactions": rejected_schema,
        "dropped_duplicate_rpm_in_bundle": dropped_dup_rpm,
        "dropped_zero_weight_reactions": dropped_zero,
        "xml": cand_xml,
        "xml_sha256": xml_sha256,
        "canonical_struct_hash": canonical_structure_hash(cand_xml),
        "added_pids": added_pids,
        "exec_key": exec_key,
        "struct_key": exec_key,  # Keeps kinetic alternatives with same `rpm_key` distinguishable!
        "rpm_struct_key": rpm_struct_key,
        "joint_fit_r2": round(float(joint_r2), 6),
        "train_smape": mean_smape,
        "train_smapes": smapes_list,
        "per_condition_smape": cond_smapes,
        "per_species_smape": species_smapes,
        "num_reactions": len(fitted),
        "num_modifiers_total": total_modifiers,
        "score": sci_score,
        "polished": False,
        "evaluated_num_conditions": len(broker.observations),
    }

    if arm in HARD_TMINUS_ARMS:
        entry["hard_tminus"] = certify_hard_tminus_on_broker(broker, cand_xml)

    return entry


# ---------------------------------------------------------------------------
# 3. Shared Optional Budgeted Modifier-Ablation Tool (`03_web_diagnosis.md` §3)
# ---------------------------------------------------------------------------

def build_lawful_modifier_free_reaction(
    rx: dict[str, Any],
    sp_meds: dict[str, float],
    existing_rpm: set[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
) -> tuple[dict[str, Any] | None, str]:
    """
    Constructs the lawful simpler modifier-free kinetic law with the SAME reactants & products.
    Returns `(None, reason)` (`"not_comparable"`) whenever no lawful species-dependent modifier-free
    alternative exists in the grammar (e.g. zero-reactant modifier-driven production, or reaction has
    no modifier, or modifier-free backbone is already retained in `partial.xml`).
    """
    modifiers = list(rx.get("modifiers", []))
    if not modifiers:
        return None, "reaction_has_no_modifiers"
    reactants = sorted(set(rx.get("reactants", [])))
    products = sorted(set(rx.get("products", [])))
    if len(reactants) == 0:
        return None, "zero_reactants_modifier_driven_production"
    if reactants == products:
        return None, "zero_net_stoichiometry"
    free_rpm = (tuple(reactants), tuple(products), ())
    if free_rpm in existing_rpm:
        return None, "modifier_free_backbone_already_in_scaffold"

    kspec = rx.get("kinetic_spec") or {"kind": "mass_action"}
    orig_kind = str(kspec.get("kind", "mass_action"))
    mult = float(kspec.get("km_mult", 1.0))

    if orig_kind == "mm" and kspec.get("denom_var") in reactants:
        denom_var = str(kspec["denom_var"])
        new_kspec: dict[str, Any] = {
            "kind": "mm",
            "num_vars": list(reactants),
            "denom_var": denom_var,
            "km_mult": mult,
            "km": sp_meds[denom_var] * mult,
        }
    else:
        new_kspec = {"kind": "mass_action"}

    return {
        "reactants": reactants,
        "products": products,
        "modifiers": [],
        "rpm_key": free_rpm,
        "kinetic_spec": new_kspec,
    }, "ok"


def compare_modifier_ablation(
    broker: ControllerSafeBrokerProxy | ExperimentBroker,
    candidate_entry: dict[str, Any],
    reaction_idx: int,
    *,
    F_obs: Sequence[str],
    sp_to_idx: dict[str, int],
    tpack: dict[str, Any],
    sp_meds: dict[str, float],
    existing_rpm: set[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
    arm: str,
    ablated_candidate_id: str,
    before_next_probe: bool,
    allowed_static_exec_keys: set[tuple] | None = None,
) -> dict[str, Any]:
    """
    Shared optional budgeted modifier-ablation comparison tool:
      - Rebuilds the lawful simpler modifier-free kinetic law with the SAME reactants and products
        (returning `status="not_comparable"` if none exists in the grammar).
      - Refits the ENTIRE candidate on the same currently admitted conditions (`broker.observations`),
        charging `broker.budget` for both support evaluations and forward simulations.
      - Returns per-condition SMAPE difference, total complexity difference, comparison mode
        (`"pre_probe_frozen_for_prospective"` vs `"in_sample"`), and the refitted modifier-free entry.
    """
    rxns = candidate_entry.get("rxns", [])
    cid = candidate_entry.get("candidate_id", "unknown")
    if not candidate_entry.get("valid") or not rxns:
        return {
            "status": "not_comparable",
            "reason": "invalid_or_empty_candidate",
            "candidate_id": cid,
            "reaction_idx": reaction_idx,
        }
    if reaction_idx < 0 or reaction_idx >= len(rxns):
        return {
            "status": "not_comparable",
            "reason": "reaction_idx_out_of_range",
            "candidate_id": cid,
            "reaction_idx": reaction_idx,
        }

    target_rx = rxns[reaction_idx]
    free_rx, free_status = build_lawful_modifier_free_reaction(target_rx, sp_meds, existing_rpm)
    if free_rx is None:
        return {
            "status": "not_comparable",
            "reason": free_status,
            "candidate_id": cid,
            "reaction_idx": reaction_idx,
            "target_reaction": serialize_reaction_for_prompt(target_rx),
        }

    # Build modified full candidate reaction list and refit ENTIRE candidate on the same admitted conditions!
    rebuilt_raw: list[dict[str, Any]] = []
    for idx_r, r in enumerate(rxns):
        if idx_r == reaction_idx:
            rebuilt_raw.append(free_rx)
        else:
            rebuilt_raw.append(dict(r))

    # For Static_Indexed_Union after Probe 1, check frozen index membership before expanding universe
    if allowed_static_exec_keys is not None:
        tentative_rpms = set()
        dedup_preview = []
        for r in rebuilt_raw:
            rk = (tuple(sorted(set(r["reactants"]))), tuple(sorted(set(r["products"]))), tuple(sorted(set(r["modifiers"]))))
            if rk not in tentative_rpms:
                tentative_rpms.add(rk)
                dedup_preview.append(r)
        if make_bundle_exec_key(dedup_preview) not in allowed_static_exec_keys:
            return {
                "status": "not_comparable",
                "reason": "modifier_free_variant_outside_frozen_static_index",
                "candidate_id": cid,
                "reaction_idx": reaction_idx,
            }

    # Ensure parent candidate is evaluated on the exact current observation count (refit if observations grew!)
    orig_eval = candidate_entry
    if int(candidate_entry.get("evaluated_num_conditions", 0)) != len(broker.observations):
        orig_eval = fit_and_evaluate_candidate_bundle(
            broker,
            rxns,
            F_obs=F_obs,
            sp_to_idx=sp_to_idx,
            tpack=tpack,
            sp_meds=sp_meds,
            existing_rpm=existing_rpm,
            arm=arm,
            candidate_id=f"{cid}_refit",
            source_tag="ablation_parent_refit",
        )
        if not orig_eval.get("valid"):
            return {
                "status": "budget_or_parent_refit_failed",
                "reason": orig_eval.get("reason", "parent_refit_failed"),
                "candidate_id": cid,
                "reaction_idx": reaction_idx,
            }

    abl_eval = fit_and_evaluate_candidate_bundle(
        broker,
        rebuilt_raw,
        F_obs=F_obs,
        sp_to_idx=sp_to_idx,
        tpack=tpack,
        sp_meds=sp_meds,
        existing_rpm=existing_rpm,
        arm=arm,
        candidate_id=ablated_candidate_id,
        source_tag=f"modifier_ablation_of_{cid}_rxn{reaction_idx}",
    )

    if not abl_eval.get("valid"):
        # If the entire candidate collapsed to 0 fitted reactions (`partial.xml`), still compute exact scaffold SMAPE if budget permits!
        if abl_eval.get("reason") == "all_reactions_zero_weight_or_budget_exhausted" and not broker.budget.exhausted():
            cond_sm_free: dict[str, float] = {}
            for obs in broker.observations:
                sim_p = broker.simulate_candidate(broker.partial_xml, overrides=obs["overrides"] or None, max_points=min(len(obs["time"]), 51))
                if sim_p is None:
                    return {"status": "budget_exhausted", "candidate_id": cid, "reaction_idx": reaction_idx}
                obs_interp = {sid: np.interp(sim_p["time"], obs["time"], obs["conc"][sid]) for sid in obs["floating_species"]}
                cond_sm_free[obs["condition_id"]] = float(compute_trajectory_smape(obs_interp, sim_p["conc"]))
            per_cond_diff = {
                k: round(cond_sm_free[k] - orig_eval["per_condition_smape"][k], 6)
                for k in orig_eval["per_condition_smape"]
                if k in cond_sm_free
            }
            orig_comp = orig_eval["num_reactions"] + orig_eval["num_modifiers_total"]
            return {
                "status": "ok_collapsed_to_scaffold",
                "comparison_mode": "in_sample_pre_probe" if before_next_probe else "in_sample",
                "candidate_id": cid,
                "reaction_idx": reaction_idx,
                "ablated_reaction_before": serialize_reaction_for_prompt(target_rx),
                "ablated_reaction_after": serialize_reaction_for_prompt(free_rx),
                "per_condition_smape_with_modifier": {k: round(v, 6) for k, v in orig_eval["per_condition_smape"].items()},
                "per_condition_smape_modifier_free": {k: round(v, 6) for k, v in cond_sm_free.items()},
                "per_condition_smape_diff_free_minus_with_mod": per_cond_diff,
                "mean_smape_diff_free_minus_with_mod": round(float(np.mean(list(per_cond_diff.values()))), 6) if per_cond_diff else 0.0,
                "complexity_with_modifier": {"num_reactions": orig_eval["num_reactions"], "num_modifiers": orig_eval["num_modifiers_total"]},
                "complexity_modifier_free": {"num_reactions": 0, "num_modifiers": 0},
                "total_complexity_diff": -orig_comp,
                "ablated_entry": None,
            }
        return {
            "status": "ablation_fit_failed",
            "reason": abl_eval.get("reason", "unknown"),
            "candidate_id": cid,
            "reaction_idx": reaction_idx,
        }

    per_cond_diff = {
        k: round(abl_eval["per_condition_smape"][k] - orig_eval["per_condition_smape"][k], 6)
        for k in orig_eval["per_condition_smape"]
        if k in abl_eval["per_condition_smape"]
    }
    orig_comp = int(orig_eval["num_reactions"]) + int(orig_eval["num_modifiers_total"])
    free_comp = int(abl_eval["num_reactions"]) + int(abl_eval["num_modifiers_total"])

    return {
        "status": "ok",
        "comparison_mode": "pre_probe_frozen_for_prospective" if before_next_probe else "in_sample",
        "candidate_id": cid,
        "ablated_candidate_id": ablated_candidate_id,
        "reaction_idx": reaction_idx,
        "ablated_reaction_before": serialize_reaction_for_prompt(target_rx),
        "ablated_reaction_after": serialize_reaction_for_prompt(free_rx),
        "per_condition_smape_with_modifier": {k: round(v, 6) for k, v in orig_eval["per_condition_smape"].items()},
        "per_condition_smape_modifier_free": {k: round(v, 6) for k, v in abl_eval["per_condition_smape"].items()},
        "per_condition_smape_diff_free_minus_with_mod": per_cond_diff,
        "mean_smape_diff_free_minus_with_mod": round(float(abl_eval["train_smape"] - orig_eval["train_smape"]), 6),
        "complexity_with_modifier": {
            "num_reactions": orig_eval["num_reactions"],
            "num_modifiers": orig_eval["num_modifiers_total"],
        },
        "complexity_modifier_free": {
            "num_reactions": abl_eval["num_reactions"],
            "num_modifiers": abl_eval["num_modifiers_total"],
        },
        "total_complexity_diff": free_comp - orig_comp,
        "modifier_count_diff": int(abl_eval["num_modifiers_total"]) - int(orig_eval["num_modifiers_total"]),
        "frozen_with_mod_xml": orig_eval["xml"] if before_next_probe else None,
        "frozen_mod_free_xml": abl_eval["xml"] if before_next_probe else None,
        "ablated_entry": abl_eval,
    }


def evaluate_prospective_ablation_on_new_probe(
    broker: ControllerSafeBrokerProxy | ExperimentBroker,
    ablation_rec: dict[str, Any],
    new_obs: dict[str, Any],
) -> dict[str, Any] | None:
    """Evaluates pre-probe frozen `(with_mod_xml, mod_free_xml)` predictions prospectively on a newly purchased probe."""
    xml_with = ablation_rec.get("frozen_with_mod_xml")
    xml_free = ablation_rec.get("frozen_mod_free_xml")
    if not xml_with or not xml_free or broker.budget.exhausted():
        return None
    n_pts = min(len(new_obs["time"]), 51)
    sim_w = broker.simulate_candidate(xml_with, overrides=new_obs["overrides"] or None, max_points=n_pts)
    sim_f = broker.simulate_candidate(xml_free, overrides=new_obs["overrides"] or None, max_points=n_pts)
    if sim_w is None or sim_f is None:
        return None
    obs_w = {sid: np.interp(sim_w["time"], new_obs["time"], new_obs["conc"][sid]) for sid in new_obs["floating_species"]}
    obs_f = {sid: np.interp(sim_f["time"], new_obs["time"], new_obs["conc"][sid]) for sid in new_obs["floating_species"]}
    sm_w = float(compute_trajectory_smape(obs_w, sim_w["conc"]))
    sm_f = float(compute_trajectory_smape(obs_f, sim_f["conc"]))
    return {
        "comparison_mode": "prospective",
        "probe_condition_id": new_obs["condition_id"],
        "candidate_id": ablation_rec["candidate_id"],
        "ablated_candidate_id": ablation_rec.get("ablated_candidate_id"),
        "reaction_idx": ablation_rec["reaction_idx"],
        "prospective_smape_with_modifier": round(sm_w, 6),
        "prospective_smape_modifier_free": round(sm_f, 6),
        "prospective_smape_diff_free_minus_with_mod": round(sm_f - sm_w, 6),
    }


# ---------------------------------------------------------------------------
# 4. Robust Lower-Quantile Active Probe Selector with Prospective + Realized Logs
# ---------------------------------------------------------------------------

def select_robust_active_probe_for_finalists(
    broker: ControllerSafeBrokerProxy | ExperimentBroker,
    candidates: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """
    Exact pinned robust active probe selector (`03_web_diagnosis.md` Section 2 & Section 5):
      - Examines up to 4 distinguishable finalists (`exec_key`) and the first 10 available legal actions.
      - Scales amplitudes together by `{0.85, 1.0, 1.15}`, computes 25th-percentile normalized trajectory
        disagreement within each finalist pair, and takes the maximum across pairs.
      - Records the implicated finalist pair, frozen pre-purchase predictions, and numerical allowance
        BEFORE `broker.request_perturbation(...)` is called!
    """
    purchased = {o["condition_id"] for o in broker.observations}
    avail = [a for a in broker.action_menu if a["condition_id"] not in purchased]
    if not avail:
        return broker.action_menu[0], {"policy": "fallback_exhausted", "predicted_sep": 0.0, "separation_above_allowance": False}, None

    finalists: list[dict[str, Any]] = []
    seen_ek: set[tuple] = set()
    for ent in sorted(candidates, key=lambda x: x["score"]):
        if not ent.get("valid"):
            continue
        if ent["exec_key"] not in seen_ek:
            seen_ek.add(ent["exec_key"])
            finalists.append(ent)
        if len(finalists) == 4:
            break

    pre_fallback = _pick_precommitted_probes(avail, k=1)[0]
    if len(finalists) < 2 or broker.budget.forward_sims + 40 > broker.budget.max_forward_sims:
        return (
            pre_fallback,
            {
                "policy": "precommitted_lt2_finalists",
                "predicted_sep": 0.0,
                "separation_above_allowance": False,
                "n_finalists": len(finalists),
            },
            None,
        )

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

    cand_acts = avail[:10]
    factors = (0.85, 1.0, 1.15)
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
    best_pair_indices: tuple[int, int] | None = None
    best_nominal_sims: tuple[dict[str, Any], dict[str, Any]] | None = None

    for act in cand_acts:
        if broker.budget.exhausted():
            break
        pred_mats: list[tuple[int, list[np.ndarray], dict[str, Any] | None]] = []
        for f_idx, f_list in enumerate(ens_xmls):
            mats_f: list[np.ndarray] = []
            nom_sim: dict[str, Any] | None = None
            for v_idx, xml_var in enumerate(f_list):
                sim = broker.simulate_candidate(xml_var, overrides=act["overrides"], max_points=31)
                if sim is not None:
                    mat = np.column_stack([sim["conc"][s] / sp_scales[s] for s in fids])
                    mats_f.append(mat)
                    if v_idx == 1 or nom_sim is None:
                        nom_sim = sim
            if mats_f:
                pred_mats.append((f_idx, mats_f, nom_sim))
        if len(pred_mats) < 2:
            continue

        act_best_sep = -1.0
        act_best_pair: tuple[int, int] | None = None
        act_best_sims: tuple[dict[str, Any], dict[str, Any]] | None = None
        for i in range(len(pred_mats)):
            for j in range(i + 1, len(pred_mats)):
                fi, mats_i, sim_i = pred_mats[i]
                fj, mats_j, sim_j = pred_mats[j]
                cross_dists = [
                    float(np.mean(np.abs(mi - mj)))
                    for mi in mats_i
                    for mj in mats_j
                    if mi.shape == mj.shape
                ]
                if cross_dists:
                    q25 = float(np.quantile(cross_dists, 0.25))
                    if q25 > act_best_sep:
                        act_best_sep = q25
                        act_best_pair = (fi, fj)
                        if sim_i is not None and sim_j is not None:
                            act_best_sims = (sim_i, sim_j)
        if act_best_sep > best_sep:
            best_sep = act_best_sep
            best_act = act
            best_pair_indices = act_best_pair
            best_nominal_sims = act_best_sims

    if best_act is None or best_pair_indices is None or best_sep <= num_floor:
        return (
            pre_fallback,
            {
                "policy": "precommitted_below_allowance",
                "predicted_sep": round(max(0.0, best_sep), 6),
                "allowance": round(num_floor, 6),
                "separation_above_allowance": False,
                "n_finalists": len(finalists),
            },
            None,
        )

    fa = finalists[best_pair_indices[0]]
    fb = finalists[best_pair_indices[1]]
    frozen_pred_summary: dict[str, Any] = {}
    if best_nominal_sims is not None:
        sim_a, sim_b = best_nominal_sims
        for s in fids[:6]:
            ca = sim_a["conc"][s]
            cb = sim_b["conc"][s]
            frozen_pred_summary[s] = {
                fa["candidate_id"]: [round(float(ca[0]), 5), round(float(ca[len(ca) // 2]), 5), round(float(ca[-1]), 5)],
                fb["candidate_id"]: [round(float(cb[0]), 5), round(float(cb[len(cb) // 2]), 5), round(float(cb[-1]), 5)],
            }

    prospective_note = {
        "policy": "robust_lower_quantile_disagreement",
        "predicted_sep": round(best_sep, 6),
        "allowance": round(num_floor, 6),
        "separation_above_allowance": True,
        "n_finalists": len(finalists),
        "implicated_pair_ids": [fa["candidate_id"], fb["candidate_id"]],
        "implicated_pair_xml_sha256": [fa["xml_sha256"], fb["xml_sha256"]],
        "pre_purchase_leader_id": fa["candidate_id"] if fa["score"] <= fb["score"] else fb["candidate_id"],
        "frozen_pair_predictions": frozen_pred_summary,
    }
    pair_ctx = {"cand_a": fa, "cand_b": fb, "nominal_sims": best_nominal_sims}
    return best_act, prospective_note, pair_ctx


def compute_realized_probe_update(
    obs: dict[str, Any] | None,
    prospective_note: dict[str, Any],
    pair_ctx: dict[str, Any] | None,
) -> dict[str, Any]:
    """Logs what the newly purchased active probe actually changed on the prospectively implicated finalist pair."""
    if obs is None or pair_ctx is None or not prospective_note.get("separation_above_allowance"):
        return {"applicable": False}
    fa = pair_ctx["cand_a"]
    fb = pair_ctx["cand_b"]
    sims = pair_ctx.get("nominal_sims")
    if sims is None:
        return {"applicable": False}
    sim_a, sim_b = sims
    obs_a = {sid: np.interp(sim_a["time"], obs["time"], obs["conc"][sid]) for sid in obs["floating_species"]}
    obs_b = {sid: np.interp(sim_b["time"], obs["time"], obs["conc"][sid]) for sid in obs["floating_species"]}
    sm_a = float(compute_trajectory_smape(obs_a, sim_a["conc"]))
    sm_b = float(compute_trajectory_smape(obs_b, sim_b["conc"]))
    probe_winner = fa["candidate_id"] if sm_a <= sm_b else fb["candidate_id"]
    pre_leader = prospective_note.get("pre_purchase_leader_id")
    return {
        "applicable": True,
        "condition_id": obs["condition_id"],
        "implicated_pair_ids": [fa["candidate_id"], fb["candidate_id"]],
        "realized_probe_smape": {
            fa["candidate_id"]: round(sm_a, 6),
            fb["candidate_id"]: round(sm_b, 6),
        },
        "probe_favored_candidate_id": probe_winner,
        "flipped_pre_purchase_pair_order": (pre_leader is not None and probe_winner != pre_leader),
    }


# ---------------------------------------------------------------------------
# 5. Shared Budgeted Starting Hypotheses, Donor Setup & Witness Repair Helpers
# ---------------------------------------------------------------------------

def _prepare_round_primitives_and_seeds(
    broker: ControllerSafeBrokerProxy | ExperimentBroker,
    *,
    info: dict[str, Any],
    F_obs: list[str],
    sp_to_idx: dict[str, int],
    tpack: dict[str, Any],
    sp_meds: dict[str, float],
    arm: str,
    exported_donor_bank: dict[str, Any] | None,
    allow_new_structures: bool,
) -> dict[str, Any]:
    """
    Computes budgeted primitive residual correlations, donor instantiations (with `also_in_native_dictionary`),
    and compact starting seed bundles charged to the SAME `broker.budget` across arms.
    """
    existing_rpm = info["rpm_set"]
    X_kin = tpack["X_kin"]
    y_joint = tpack["y_joint"]
    y2 = float(np.dot(y_joint, y_joint))

    native_lib = _build_donor_candidate_library(F_obs, X_kin, existing_rpm) if X_kin.shape[0] >= 2 else []
    native_dkeys = {make_reaction_distinguishable_key(cd) for cd in native_lib}

    donor_insts: list[dict[str, Any]] = []
    donor_prov_lookup: dict[tuple[Any, str, float], dict[str, Any]] = {}
    if arm in DONOR_ENABLED_ARMS and exported_donor_bank is not None and X_kin.shape[0] >= 2:
        raw_insts = instantiate_morphisms_for_recipient(
            exported_donor_bank,
            recipient_family="__anonymized__",
            recipient_info=info,
            F_obs=F_obs,
            X_kin=X_kin,
            existing_rpm=existing_rpm,
            max_instantiations=160,
        )
        for d_ed in raw_insts:
            dk = make_reaction_distinguishable_key(d_ed)
            pv = dict(d_ed.get("transport_provenance") or {})
            pv["also_in_native_dictionary"] = bool(dk in native_dkeys)
            d_ed["transport_provenance"] = pv
            donor_insts.append(d_ed)
            donor_prov_lookup[dk] = pv

    # Merge library (`donor_insts` + `native_lib` for donor arms; `native_lib` only for non-donor arms)
    merged_lib: list[dict[str, Any]] = []
    seen_dk: set[tuple] = set()
    for item in (donor_insts + native_lib):
        dk = make_reaction_distinguishable_key(item)
        if dk not in seen_dk:
            seen_dk.add(dk)
            merged_lib.append(item)

    valid_prims: list[dict[str, Any]] = []
    col_vecs: list[np.ndarray] = []
    if allow_new_structures and y2 >= 1e-12 and X_kin.shape[0] >= 3:
        for cd in merged_lib:
            if not broker.budget.charge_support_eval(1):
                break
            res = reaction_to_joint_column(cd, F_obs, sp_to_idx, tpack)
            if res is not None:
                valid_prims.append(cd)
                col_vecs.append(res[0])

    top_primitives_summary: list[dict[str, Any]] = []
    seed_bundles: list[tuple[str, list[dict[str, Any]]]] = []
    counterfactual_donor_differs = False

    if valid_prims and col_vecs and y2 >= 1e-12:
        A_mat = np.column_stack(col_vecs)
        corrs0 = A_mat.T @ y_joint
        top_idxs = [int(i) for i in np.argsort(-corrs0)[:12] if corrs0[int(i)] > 1e-9]
        for idx_p in top_idxs:
            p_ser = serialize_reaction_for_prompt(valid_prims[idx_p])
            p_ser["residual_corr"] = round(float(corrs0[idx_p]), 4)
            top_primitives_summary.append(p_ser)

        def _greedy_omp(filter_native_only: bool = False, prefer_conservative: bool = False, limit_k: int = 6) -> list[dict[str, Any]]:
            from scipy.optimize import nnls as _nnls

            sel: list[int] = []
            used_rpm: set[tuple] = set()
            cur_res = y_joint.copy()
            cur_err2 = y2
            for _ in range(limit_k):
                cs = A_mat.T @ cur_res
                for j, cd in enumerate(valid_prims):
                    if j in sel or cd["rpm_key"] in used_rpm:
                        cs[j] = -1.0
                        continue
                    if filter_native_only and (make_reaction_distinguishable_key(cd) not in native_dkeys):
                        cs[j] = -1.0
                        continue
                    if prefer_conservative and len(cd["reactants"]) >= 1 and len(cd["products"]) >= 1:
                        cs[j] *= 1.15
                bj = int(np.argmax(cs))
                if cs[bj] <= 1e-9:
                    break
                trial = sel + [bj]
                w_t, rn = _nnls(A_mat[:, trial], y_joint)
                ne2 = float(rn ** 2)
                if (cur_err2 - ne2) / max(y2, 1e-12) < 0.015:
                    break
                sel = trial
                used_rpm.add(valid_prims[bj]["rpm_key"])
                cur_err2 = ne2
                cur_res = y_joint - A_mat[:, sel] @ w_t
            return [dict(valid_prims[j]) for j in sel]

        b_joint = _greedy_omp(filter_native_only=False, prefer_conservative=False, limit_k=8)
        b_cons = _greedy_omp(filter_native_only=False, prefer_conservative=True, limit_k=8)
        if b_joint:
            seed_bundles.append(("generic_omp_joint", b_joint))
        if b_cons and make_bundle_exec_key(b_cons) != make_bundle_exec_key(b_joint):
            seed_bundles.append(("generic_omp_conservative", b_cons))

        if arm in DONOR_ENABLED_ARMS and donor_insts:
            b_native_only = _greedy_omp(filter_native_only=True, prefer_conservative=False, limit_k=8)
            # Also build a donor-seeded bundle starting from top residual-correlated donor instantiation
            donor_idxs = [
                j for j, cd in enumerate(valid_prims)
                if "transport_provenance" in cd and corrs0[j] > 1e-9
            ]
            if donor_idxs:
                best_dj = max(donor_idxs, key=lambda j: float(corrs0[j]))
                d_bundle = [dict(valid_prims[best_dj])]
                for r in b_joint:
                    if r["rpm_key"] != d_bundle[0]["rpm_key"] and len(d_bundle) < 8:
                        d_bundle.append(dict(r))
                seed_bundles.append(("donor_morphism_seeded", d_bundle))
                if make_bundle_exec_key(d_bundle) != make_bundle_exec_key(b_native_only):
                    counterfactual_donor_differs = True

    return {
        "native_dkeys": native_dkeys,
        "donor_insts": donor_insts,
        "donor_prov_lookup": donor_prov_lookup,
        "valid_prims": valid_prims,
        "col_vecs": col_vecs,
        "top_primitives_summary": top_primitives_summary,
        "seed_bundles": seed_bundles,
        "counterfactual_donor_differs": counterfactual_donor_differs,
    }


def _generate_witness_repair_suggestions(
    broker: ControllerSafeBrokerProxy | ExperimentBroker,
    parent_entry: dict[str, Any],
    valid_prims: Sequence[dict[str, Any]],
    col_vecs: Sequence[np.ndarray],
    y_joint: np.ndarray,
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """
    For hard-T- arms ONLY (`Hegel_v2_NoTplus_NoActive`, `Hegel_v2_Full`), inspects a refuted draft's
    live hard conservation / causal-cone witnesses and extracts explicit repair clauses + up to 2
    verified witness-satisfying rescue reaction sets.
    """
    ht = parent_entry.get("hard_tminus") or {}
    if not ht.get("refuted"):
        return [], []
    c_cons = ht["cons_cert"]
    c_caus = ht["causal_cert"]

    clauses: list[dict[str, Any]] = []
    for v in c_cons.get("violated_invariants", []):
        clauses.append({
            "witness_type": v["kind"],
            "support_species": v["support_species"],
            "rational_weights": v.get("rational_weights", []),
            "condition_id": v.get("witness_condition_id", ""),
            "signed_delta": round(float(v.get("signed_delta", 0.0)), 6),
            "repair_requirement": v.get("vetoed_family_rule", ""),
        })
    for mp in c_caus.get("missing_causal_paths", []):
        clauses.append({
            "witness_type": "missing_causal_path",
            "perturbed_source": mp["perturbed_source"],
            "affected_target": mp["affected_target"],
            "condition_id": mp.get("condition_id", ""),
            "max_abs_shift": round(float(mp.get("max_abs_shift", 0.0)), 6),
            "repair_requirement": mp.get("vetoed_family_rule", ""),
        })

    if not valid_prims or not col_vecs:
        return clauses, []

    parent_rpms = {r["rpm_key"] for r in parent_entry["rxns"]}
    cand_edits: list[list[dict[str, Any]]] = []

    cons_breakers: list[tuple[float, dict[str, Any]]] = []
    if c_cons.get("refuted"):
        from fractions import Fraction

        for j, cd in enumerate(valid_prims):
            if cd["rpm_key"] in parent_rpms:
                continue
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
                    cons_breakers.append((float(np.dot(col_vecs[j], y_joint)), cd))
                    break
        cons_breakers.sort(key=lambda x: -x[0])
        for _, cd in cons_breakers[:3]:
            cand_edits.append([cd])
        if len(cons_breakers) >= 2 and cons_breakers[0][1]["rpm_key"] != cons_breakers[1][1]["rpm_key"]:
            cand_edits.append([cons_breakers[0][1], cons_breakers[1][1]])

    if c_caus.get("refuted") and c_caus.get("missing_causal_paths"):
        mp0 = c_caus["missing_causal_paths"][0]
        u_src, v_dst = mp0["perturbed_source"], mp0["affected_target"]
        direct_hits: list[tuple[float, dict[str, Any]]] = []
        out_u: list[tuple[float, dict[str, Any], set[str]]] = []
        in_v: list[tuple[float, dict[str, Any], set[str]]] = []
        for j, cd in enumerate(valid_prims):
            if cd["rpm_key"] in parent_rpms:
                continue
            r_in = set(cd["reactants"]) | set(cd["modifiers"])
            r_out = set(cd["reactants"]) | set(cd["products"])
            corr = float(np.dot(col_vecs[j], y_joint))
            if u_src in r_in and v_dst in r_out:
                direct_hits.append((corr, cd))
            elif u_src in r_in and (r_out - {u_src}):
                out_u.append((corr, cd, r_out - {u_src}))
            elif v_dst in r_out and (r_in - {v_dst}):
                in_v.append((corr, cd, r_in - {v_dst}))
        direct_hits.sort(key=lambda x: -x[0])
        for _, cd in direct_hits[:2]:
            cand_edits.append([cd])
        out_u.sort(key=lambda x: -x[0])
        in_v.sort(key=lambda x: -x[0])
        for _, c1, m1 in out_u[:3]:
            for _, c2, m2 in in_v[:3]:
                if c1["rpm_key"] != c2["rpm_key"] and (m1 & m2):
                    cand_edits.append([c1, c2])
                    break
            if len(cand_edits) >= 6:
                break

    verified_rescues: list[list[dict[str, Any]]] = []
    prev_unsat = int(ht["num_violated_invariants"]) + int(ht["num_missing_causal_paths"])
    for ed_bundle in cand_edits[:6]:
        chk = check_edit_bundle_against_witnesses(
            parent_entry["xml"],
            ed_bundle,
            c_cons,
            c_caus,
            observed_trajs=broker.observations,
        )
        new_unsat = int(chk["unsatisfied_conservation_count"]) + int(chk["unsatisfied_causal_count"])
        if new_unsat >= prev_unsat:
            continue
        # Use numerical NNLS cone check as a search filter (`subspace_status != "violated"` when present, or `subspace_nonneg_ok`)
        sub_status = chk.get("subspace_status")
        if c_cons.get("refuted"):
            if sub_status is not None and sub_status == "violated":
                continue
            if sub_status is None and not chk.get("subspace_nonneg_ok", True):
                continue
        lbl = classify_repair_minimality(
            parent_entry["xml"],
            ed_bundle,
            c_cons,
            c_caus,
            observed_trajs=broker.observations,
        )
        clauses.append({
            "witness_type": "verified_feasible_repair_suggestion",
            "parent_candidate_id": parent_entry["candidate_id"],
            "minimality_label": lbl,
            "suggested_added_reactions": [serialize_reaction_for_prompt(r) for r in ed_bundle],
        })
        combined = list(parent_entry["rxns"]) + [dict(r) for r in ed_bundle]
        verified_rescues.append(combined[:10])
        if len(verified_rescues) >= 2:
            break

    return clauses, verified_rescues


# ---------------------------------------------------------------------------
# 6. Prompt Builder (Strict Per-Arm Isolation + Verbatim Modifier Parsimony)
# ---------------------------------------------------------------------------

def _summarize_observations_for_prompt(observations: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for obs in observations:
        t = obs["time"]
        mid_i = len(t) // 2
        sp_stats = {}
        for sid in obs["floating_species"]:
            c_arr = obs["conc"][sid]
            st: dict[str, Any] = {
                "conc_start_mid_end": [round(float(c_arr[0]), 5), round(float(c_arr[mid_i]), 5), round(float(c_arr[-1]), 5)],
                "conc_min_max": [round(float(np.min(c_arr)), 5), round(float(np.max(c_arr)), 5)],
            }
            if sid in obs["amount"]:
                a_arr = obs["amount"][sid]
                st["amount_net_delta"] = round(float(a_arr[-1] - a_arr[0]), 5)
            sp_stats[sid] = st
        out.append({
            "condition_id": obs["condition_id"],
            "overrides": obs["overrides"],
            "time_span": [round(float(t[0]), 4), round(float(t[-1]), 4)],
            "num_points": int(len(t)),
            "abstained_amount_species": list(obs.get("abstained_amount_species", [])),
            "species_trajectories": sp_stats,
        })
    return out


def _summarize_candidate_for_prompt(ent: dict[str, Any], arm: str) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "candidate_id": ent["candidate_id"],
        "source_tag": ent["source_tag"],
        "emitted_reactions": ent["emitted_support"],
        "dropped_zero_weight_reactions": ent["dropped_zero_weight_reactions"],
        "train_smape": round(float(ent["train_smape"]), 6),
        "per_condition_smape": {k: round(float(v), 6) for k, v in ent["per_condition_smape"].items()},
        "per_species_smape": ent["per_species_smape"],
        "score": round(float(ent["score"]), 6),
        "polished": bool(ent.get("polished", False)),
    }
    if arm in HARD_TMINUS_ARMS and "hard_tminus" in ent:
        ht = ent["hard_tminus"]
        rec["hard_tminus_status"] = {
            "eligible_to_lock": bool(ht["eligible"]),
            "refuted": bool(ht["refuted"]),
            "num_violated_invariants": ht["num_violated_invariants"],
            "num_multi_species_violations": ht["num_multi_species_violations"],
            "num_missing_causal_paths": ht["num_missing_causal_paths"],
        }
    return rec


def build_arm_slot_prompt(
    *,
    arm: str,
    slot: int,
    model_id: str,
    scaffold_summary: dict[str, Any],
    observations: Sequence[dict[str, Any]],
    action_menu: Sequence[dict[str, Any]],
    budget_receipt: dict[str, Any],
    candidates: Sequence[dict[str, Any]],
    top_primitives: Sequence[dict[str, Any]],
    ablation_history: Sequence[dict[str, Any]],
    prospective_ablation_updates: Sequence[dict[str, Any]],
    call_feedback_history: Sequence[dict[str, Any]],
    reflection_ledger: Sequence[dict[str, Any]] | None = None,
    donor_cards: Sequence[dict[str, Any]] | None = None,
    donor_instantiations_preview: Sequence[dict[str, Any]] | None = None,
    static_index_meta: dict[str, Any] | None = None,
    prioritized_candidate_ids: Sequence[str] | None = None,
    witness_repair_clauses: Sequence[dict[str, Any]] | None = None,
    max_output_tokens_hint: int = 2000,
) -> str:
    """
    Constructs the exact slot prompt for `(arm, slot)` with strict information-boundary enforcement:
      - ALL 6 arms include `MODIFIER_PARSIMONY_INSTRUCTION` word-for-word.
      - ZERO witness/certificate fields ever appear in `Flat_ReAct`, `Flat_Reflexion`, or `Hegel_v2_NoTminus`
        (and `Static_Indexed_Union` sees ONLY its pre-Probe-1 frozen scaffold static metadata).
      - ZERO donor cards ever appear in `Flat_ReAct`, `Flat_Reflexion`, or `Hegel_v2_NoTplus_NoActive`.
    """
    purchased_cids = {o["condition_id"] for o in observations}
    avail_actions = [
        {"condition_id": a["condition_id"], "species": a["species"], "dose": a["dose"]}
        for a in action_menu
        if a["condition_id"] not in purchased_cids
    ]

    valid_cands = [c for c in candidates if c.get("valid")]
    prio_rank = {cid: idx for idx, cid in enumerate(prioritized_candidate_ids or [])}
    sorted_cands = sorted(
        valid_cands,
        key=lambda x: (0, prio_rank[x["candidate_id"]], x["score"])
        if x["candidate_id"] in prio_rank
        else (1, 0, x["score"]),
    )
    if arm in HARD_TMINUS_ARMS:
        elig_summaries = [_summarize_candidate_for_prompt(c, arm) for c in sorted_cands if c.get("hard_tminus", {}).get("eligible")][:8]
        repair_summaries = [_summarize_candidate_for_prompt(c, arm) for c in sorted_cands if c.get("hard_tminus", {}).get("refuted")][:6]
    else:
        elig_summaries = [_summarize_candidate_for_prompt(c, arm) for c in sorted_cands][:10]
        repair_summaries = []

    arm_context: dict[str, Any] = {
        "arm": arm,
        "slot": slot,
        "total_slots": 4,
        "budget_receipt": budget_receipt,
        "public_scaffold": scaffold_summary,
        "admitted_observations": _summarize_observations_for_prompt(observations),
        "available_legal_probes": avail_actions,
        "supported_kinetic_kinds": list(SUPPORTED_KINETIC_KINDS),
        "top_common_primitives": list(top_primitives[:12]),
        "evaluated_candidates": elig_summaries,
        "modifier_ablation_results": list(ablation_history[-6:]),
        "prospective_modifier_ablation_probe_checks": list(prospective_ablation_updates[-6:]),
        "prior_call_history": list(call_feedback_history[-3:]),
    }

    if arm == "Flat_Reflexion" and slot >= 1:
        arm_context["structured_reflection_ledger"] = list(reflection_ledger or [])

    if arm in DONOR_ENABLED_ARMS and donor_cards is not None:
        arm_context["anonymized_eligible_donor_cards"] = list(donor_cards[:16])
        if donor_instantiations_preview is not None:
            arm_context["recipient_donor_instantiations"] = list(donor_instantiations_preview[:16])

    if arm == "Static_Indexed_Union" and static_index_meta is not None:
        arm_context["static_frozen_index"] = static_index_meta

    if arm in HARD_TMINUS_ARMS:
        arm_context["refuted_repair_queue"] = repair_summaries
        arm_context["live_witness_repair_clauses"] = list((witness_repair_clauses or [])[:12])

    # Slot-specific JSON response contract
    schema_fields: dict[str, Any] = {}
    if arm == "Flat_Reflexion" and slot >= 1:
        schema_fields["reflection"] = {
            "previous_prediction": "brief summary of prior candidate expectation",
            "observed_residual": "where new trajectory deviated",
            "proposed_explanation": "mechanistic hypothesis for residual",
            "revision": "concrete structural change this slot",
        }

    if slot in (0, 1, 2):
        if arm == "Static_Indexed_Union" and slot >= 1:
            schema_fields["prioritize_candidate_ids"] = ["C0", "C1"]
        else:
            schema_fields["candidate_bundles"] = [
                {
                    "label": "hypothesis_1",
                    "reactions": [
                        {
                            "reactants": ["S1"],
                            "products": ["S2"],
                            "modifiers": [],
                            "kinetic_kind": "mass_action",
                            "km_mult": 1.0,
                        }
                    ],
                }
            ]
        if arm in LLM_PROBE_CHOICE_ARMS and slot in (0, 1):
            schema_fields["choose_probe_condition_id"] = "one available condition_id from available_legal_probes"
        schema_fields["ablate_modifiers"] = [{"candidate_id": "C0", "reaction_idx": 0}]
    else:
        schema_fields["selected_candidate_id"] = "ID of one evaluated candidate to lock (must be eligible_to_lock if in a hard-T- arm)"
        if arm != "Static_Indexed_Union":
            schema_fields["final_edit_reactions"] = "optional single reaction list for final deterministic fit+polish before lock, or []"
        schema_fields["ablate_modifiers"] = "optional [{'candidate_id': '...', 'reaction_idx': 0}] before final choice, or []"

    header = (
        f"You are scientific discovery controller `{arm}` on SBML ODE completion task `{model_id}` "
        f"(Call {slot} of 4; keep output concise within ~{max_output_tokens_hint} tokens and respond with ONE valid JSON object ONLY).\n"
        f"Do NOT invoke any shell, filesystem, or external tools; reason strictly from EPISODE_CONTEXT_JSON and return ONLY one valid JSON object.\n\n"
        f"MANDATORY SCIENTIFIC & PARSIMONY PRINCIPLE:\n"
        f"{MODIFIER_PARSIMONY_INSTRUCTION}\n\n"
        f"SHARED NUMERICAL ADAPTER RULES:\n"
        f"- Propose reactions using ONLY `pure_reaction_species` from `public_scaffold` and `kinetic_kind` in {list(SUPPORTED_KINETIC_KINDS)}.\n"
        f"- The server fits nonnegative amplitudes jointly on weak-integral + derivative targets, drops zero-weight terms, "
        f"validates scaffold preservation and active modifier sensitivity, simulates on all admitted trajectories, and charges `NumericalBudget`.\n"
        f"- Optional tool `ablate_modifiers`: specify `[{{'candidate_id': 'C...', 'reaction_idx': k}}]` to refit the entire candidate "
        f"with the lawful modifier-free kinetic law on the same reactants and products.\n"
    )
    if arm == "Static_Indexed_Union" and slot >= 1:
        header += (
            "- STATIC INDEX RULE: Your candidate universe was frozen before Probe 1 (`static_index_sha256`). "
            "Do NOT propose new structures outside the frozen index; re-rank/select within evaluated frozen candidates.\n"
        )
    if arm in HARD_TMINUS_ARMS:
        header += (
            "- HARD T- ELIGIBILITY RULE: Candidates in `refuted_repair_queue` violated a sound universal conservation or "
            "perturbation causal-cone certificate (`require_jitter=True`). Use them as repair parents via `live_witness_repair_clauses`, "
            "because ONLY a non-refuted candidate (`eligible_to_lock=true`) can be locked at Call 3!\n"
        )

    body_json = json.dumps(arm_context, indent=None, separators=(",", ":"), sort_keys=True)
    footer = (
        f"\n\nRETURN ONLY ONE JSON OBJECT MATCHING THIS SLOT-{slot} SCHEMA (no markdown prose needed):\n"
        f"{json.dumps(schema_fields, indent=2)}"
    )
    return header + "\nEPISODE_CONTEXT_JSON:\n" + body_json + footer


# ---------------------------------------------------------------------------
# 7. Main Six-Arm Paid Episode Runner (`run_paid_six_arm_episode`)
# ---------------------------------------------------------------------------

def run_paid_six_arm_episode(
    arm: str,
    broker: ExperimentBroker | ControllerSafeBrokerProxy | PipeOracleBrokerClient,
    llm_client: LLMClient,
    *,
    model_id: str,
    exported_donor_bank: dict[str, Any] | None = None,
    recipient_family: str | None = None,
    max_output_tokens_hint: int = 2000,
) -> dict[str, Any]:
    """
    Runs ONE `(model_id, arm)` episode through the exact 4-slot protocol (`Call 0 .. Call 3`),
    `B_pert = 2`, shared `NumericalBudget`, arm-specific information boundaries, and write-once lock.
    """
    if arm not in PAID_SIX_ARMS:
        raise ValueError(f"Unknown paid arm {arm!r}; expected one of {PAID_SIX_ARMS}")

    safe_broker: Any = (
        broker
        if isinstance(broker, (ControllerSafeBrokerProxy, PipeOracleBrokerClient))
        else ControllerSafeBrokerProxy(broker)
    )

    # Enforce strict donor-bank anonymization boundary if a raw bank was passed
    anon_bank: dict[str, Any] | None = None
    if arm in DONOR_ENABLED_ARMS and exported_donor_bank is not None:
        if exported_donor_bank.get("donor_identities_stripped"):
            anon_bank = exported_donor_bank
        else:
            if not recipient_family:
                raise ValueError("recipient_family is required when passing an un-exported donor bank")
            anon_bank = export_recipient_bank(exported_donor_bank, recipient_family=recipient_family)

    base_obs = safe_broker.get_baseline()
    info = parse_sbml_structure(safe_broker.partial_xml)
    F_obs = [s for s in info["pure_reaction_species"] if s in base_obs["amount"] and s in base_obs["conc"]]
    sp_to_idx = {s: i for i, s in enumerate(F_obs)}

    doc_p = libsbml.readSBMLFromString(safe_broker.partial_xml)
    model_p = doc_p.getModel()
    species_ics = {
        model_p.getSpecies(i).getId(): float(
            model_p.getSpecies(i).getInitialConcentration()
            if model_p.getSpecies(i).isSetInitialConcentration()
            else (model_p.getSpecies(i).getInitialAmount() if model_p.getSpecies(i).isSetInitialAmount() else 0.0)
        )
        for i in range(model_p.getNumSpecies())
    }
    scaffold_summary = {
        "floating_species": info["floating_species"],
        "pure_reaction_species": F_obs,
        "boundary_species": info["boundary_species"],
        "constant_species": info["constant_species"],
        "species_comp": info["species_comp"],
        "species_has_only_sub": info["species_has_only_sub"],
        "comp_volumes": info["comp_volumes"],
        "initial_values": species_ics,
        "num_retained_reactions": info["num_reactions"],
        "retained_reactions": [
            {
                "id": r["id"],
                "reactants": [sp for sp, _ in r["reactants"]],
                "products": [sp for sp, _ in r["products"]],
                "modifiers": list(r["modifiers"]),
            }
            for r in info["reactions"]
        ],
        "num_rules": info["num_rules"],
        "num_events": info["num_events"],
    }

    precommitted_probes = _pick_precommitted_probes(safe_broker.action_menu, k=safe_broker.budget.max_perts)

    # Episode mutable state
    cand_counter = 0
    candidates_by_id: dict[str, dict[str, Any]] = {}
    exec_key_to_cid: dict[tuple, str] = {}

    def _next_cid() -> str:
        nonlocal cand_counter
        cid = f"C{cand_counter}"
        cand_counter += 1
        return cid

    # Static_Indexed_Union frozen state (built & hashed strictly BEFORE Probe 1!)
    static_index_frozen = False
    static_index_sha256: str | None = None
    static_index_perts_at_freeze: int | None = None
    static_index_specs: dict[tuple, list[dict[str, Any]]] = {}
    static_prioritized_cids: list[str] = []
    static_refit_out_of_index_discards = 0
    static_initial_scaffold_diag: dict[str, Any] | None = None
    if arm == "Static_Indexed_Union":
        init_cons = certify_stoichiometric_conservation_cliff(
            safe_broker.partial_xml,
            [base_obs],
            require_jitter=True,
        )
        static_initial_scaffold_diag = {
            "baseline_scaffold_violated_invariants": [
                {
                    "kind": v["kind"],
                    "support_species": v["support_species"],
                    "rational_weights": v.get("rational_weights", []),
                }
                for v in init_cons.get("violated_invariants", [])
            ]
        }

    llm_slot_logs: list[dict[str, Any]] = []
    call_feedback_history: list[dict[str, Any]] = []
    reflection_ledger: list[dict[str, Any]] = []
    ablation_history: list[dict[str, Any]] = []
    pending_prospective_ablations: list[dict[str, Any]] = []
    prospective_ablation_updates: list[dict[str, Any]] = []
    active_probe_receipts: list[dict[str, Any]] = []
    witness_repair_receipts: list[dict[str, Any]] = []
    counterfactual_donor_any = False
    donor_instantiations_tried = 0

    def _register_or_update_candidate(entry: dict[str, Any]) -> dict[str, Any]:
        if not entry.get("valid"):
            return entry
        ek = entry["exec_key"]
        if ek in exec_key_to_cid:
            existing_cid = exec_key_to_cid[ek]
            entry["candidate_id"] = existing_cid
            candidates_by_id[existing_cid] = entry
            return entry
        cid = entry["candidate_id"]
        exec_key_to_cid[ek] = cid
        candidates_by_id[cid] = entry
        return entry

    def _refit_pool_on_current_observations(
        tpack_cur: dict[str, Any],
        sp_meds_cur: dict[str, float],
        donor_lookup_cur: dict[tuple, dict[str, Any]] | None,
        max_to_refit: int = 10,
    ) -> None:
        if not F_obs or safe_broker.budget.exhausted():
            return
        cur_cands = sorted(candidates_by_id.values(), key=lambda x: x["score"])[:max_to_refit]
        for old_ent in cur_cands:
            if safe_broker.budget.exhausted():
                break
            if int(old_ent.get("evaluated_num_conditions", 0)) == len(safe_broker.observations):
                continue
            refitted = fit_and_evaluate_candidate_bundle(
                safe_broker,
                old_ent["rxns"],
                F_obs=F_obs,
                sp_to_idx=sp_to_idx,
                tpack=tpack_cur,
                sp_meds=sp_meds_cur,
                existing_rpm=info["rpm_set"],
                arm=arm,
                candidate_id=old_ent["candidate_id"],
                source_tag=old_ent["source_tag"],
                donor_prov_lookup=donor_lookup_cur,
            )
            if refitted.get("valid"):
                if arm == "Static_Indexed_Union" and static_index_frozen:
                    new_ek = refitted["exec_key"]
                    if new_ek not in static_index_specs:
                        # Zero-weight dropping altered `exec_key` outside the frozen pre-Probe-1 index -> DISCARD!
                        nonlocal static_refit_out_of_index_discards
                        static_refit_out_of_index_discards += 1
                        exec_key_to_cid.pop(old_ent["exec_key"], None)
                        candidates_by_id.pop(old_ent["candidate_id"], None)
                        continue
                    if new_ek != old_ent["exec_key"]:
                        exec_key_to_cid.pop(old_ent["exec_key"], None)
                        candidates_by_id.pop(old_ent["candidate_id"], None)
                        existing_target_cid = exec_key_to_cid.get(new_ek)
                        if existing_target_cid is not None:
                            refitted["candidate_id"] = existing_target_cid
                            candidates_by_id[existing_target_cid] = refitted
                        else:
                            exec_key_to_cid[new_ek] = old_ent["candidate_id"]
                            candidates_by_id[old_ent["candidate_id"]] = refitted
                        continue
                candidates_by_id[old_ent["candidate_id"]] = refitted
                exec_key_to_cid[refitted["exec_key"]] = old_ent["candidate_id"]
            else:
                # Candidate dropped or failed on new condition; remove stale single-condition entry so scores aren't mixed!
                exec_key_to_cid.pop(old_ent["exec_key"], None)
                candidates_by_id.pop(old_ent["candidate_id"], None)
        if arm == "Static_Indexed_Union" and static_prioritized_cids:
            static_prioritized_cids[:] = [cid for cid in static_prioritized_cids if cid in candidates_by_id]

    donor_cards_for_prompt: list[dict[str, Any]] | None = None
    if arm in DONOR_ENABLED_ARMS and anon_bank is not None:
        donor_cards_for_prompt = [
            {
                "template_hash": m["template_hash"],
                "reactant_roles": m["reactant_roles"],
                "product_roles": m["product_roles"],
                "modifier_roles": m["modifier_roles"],
                "abstract_kinetic_spec": m["abstract_kinetic_spec"],
            }
            for m in anon_bank.get("morphisms", [])
        ]

    # -----------------------------------------------------------------------
    # Execute Exact 4 Slots (`slot = 0, 1, 2, 3`)
    # -----------------------------------------------------------------------
    for slot in range(4):
        tpack = (
            build_weak_integral_and_deriv_targets(
                safe_broker.partial_xml,
                F_obs,
                info["species_has_only_sub"],
                safe_broker.observations,
            )
            if F_obs
            else {"X_kin": np.zeros((0, 0)), "y_joint": np.zeros(0)}
        )
        sp_meds = compute_species_medians(F_obs, tpack["X_kin"]) if F_obs else {}
        allow_new = not (arm == "Static_Indexed_Union" and static_index_frozen)

        prep = _prepare_round_primitives_and_seeds(
            safe_broker,
            info=info,
            F_obs=F_obs,
            sp_to_idx=sp_to_idx,
            tpack=tpack,
            sp_meds=sp_meds,
            arm=arm,
            exported_donor_bank=anon_bank,
            allow_new_structures=allow_new,
        )
        counterfactual_donor_any = counterfactual_donor_any or prep["counterfactual_donor_differs"]
        donor_instantiations_tried = max(donor_instantiations_tried, len(prep["donor_insts"]))
        donor_lookup = prep["donor_prov_lookup"] if arm in DONOR_ENABLED_ARMS else None

        # Evaluate budgeted starting seed bundles on slots 0..2 when new structures are permitted
        if slot in (0, 1, 2) and allow_new and F_obs:
            for s_tag, s_rxns in prep["seed_bundles"]:
                if safe_broker.budget.exhausted():
                    break
                if make_bundle_exec_key(s_rxns) in exec_key_to_cid:
                    continue
                s_ent = fit_and_evaluate_candidate_bundle(
                    safe_broker,
                    s_rxns,
                    F_obs=F_obs,
                    sp_to_idx=sp_to_idx,
                    tpack=tpack,
                    sp_meds=sp_meds,
                    existing_rpm=info["rpm_set"],
                    arm=arm,
                    candidate_id=_next_cid(),
                    source_tag=s_tag,
                    donor_prov_lookup=donor_lookup,
                )
                _register_or_update_candidate(s_ent)

        # For Hard-T- arms ONLY: compute witness repair clauses & budgeted witness rescues on top refuted draft
        witness_clauses: list[dict[str, Any]] = []
        refuted_parents_before_call: list[dict[str, Any]] = []
        if arm in HARD_TMINUS_ARMS and F_obs:
            refuted_parents_before_call = sorted(
                [c for c in candidates_by_id.values() if c.get("valid") and c.get("hard_tminus", {}).get("refuted")],
                key=lambda x: x["score"],
            )
            if refuted_parents_before_call:
                top_ref = refuted_parents_before_call[0]
                witness_clauses, verified_rescues = _generate_witness_repair_suggestions(
                    safe_broker,
                    top_ref,
                    prep["valid_prims"],
                    prep["col_vecs"],
                    tpack["y_joint"],
                )
                if slot in (0, 1, 2):
                    parent_ht = top_ref["hard_tminus"]
                    parent_unsat = int(parent_ht["num_violated_invariants"]) + int(parent_ht["num_missing_causal_paths"])
                    for r_idx, r_rxns in enumerate(verified_rescues):
                        if safe_broker.budget.exhausted():
                            break
                        r_ent = fit_and_evaluate_candidate_bundle(
                            safe_broker,
                            r_rxns,
                            F_obs=F_obs,
                            sp_to_idx=sp_to_idx,
                            tpack=tpack,
                            sp_meds=sp_meds,
                            existing_rpm=info["rpm_set"],
                            arm=arm,
                            candidate_id=_next_cid(),
                            source_tag=f"witness_guided_rescue_of_{top_ref['candidate_id']}",
                            donor_prov_lookup=donor_lookup,
                        )
                        if r_ent.get("valid"):
                            reg = _register_or_update_candidate(r_ent)
                            new_ht = reg["hard_tminus"]
                            new_unsat = int(new_ht["num_violated_invariants"]) + int(new_ht["num_missing_causal_paths"])
                            if new_unsat < parent_unsat:
                                witness_repair_receipts.append({
                                    "slot": slot,
                                    "origin": "witness_rescue_engine",
                                    "parent_candidate_id": top_ref["candidate_id"],
                                    "parent_num_added_rxns": len(top_ref["rxns"]),
                                    "repaired_candidate_id": reg["candidate_id"],
                                    "parent_unsat": parent_unsat,
                                    "repaired_unsat": new_unsat,
                                    "addressed_multi_species_or_causal_on_nonempty_draft": bool(
                                        len(top_ref["rxns"]) >= 1
                                        and (
                                            int(new_ht["num_multi_species_violations"]) < int(parent_ht["num_multi_species_violations"])
                                            or int(new_ht["num_missing_causal_paths"]) < int(parent_ht["num_missing_causal_paths"])
                                        )
                                    ),
                                })

        # Before Call 3, polish top 2 finalists so Call 3 sees polished evaluations!
        if slot == 3 and candidates_by_id and not safe_broker.budget.exhausted():
            sorted_for_polish = sorted(candidates_by_id.values(), key=lambda x: x["score"])
            if arm in HARD_TMINUS_ARMS:
                # Prioritize eligible finalists for polishing, plus top overall draft
                elig_first = [c for c in sorted_for_polish if c.get("hard_tminus", {}).get("eligible")]
                other_c = [c for c in sorted_for_polish if not c.get("hard_tminus", {}).get("eligible")]
                polish_targets = (elig_first + other_c)[:2]
            elif arm == "Static_Indexed_Union" and static_prioritized_cids:
                prio_set = set(static_prioritized_cids)
                prio_cands = [candidates_by_id[cid] for cid in static_prioritized_cids if cid in candidates_by_id]
                rest_cands = [c for c in sorted_for_polish if c["candidate_id"] not in prio_set]
                polish_targets = (prio_cands + rest_cands)[:2]
            else:
                polish_targets = sorted_for_polish[:2]
            for pt in polish_targets:
                if pt.get("polished") or safe_broker.budget.exhausted():
                    continue
                pol_ent, improved = _polish_candidate_training_admitted(safe_broker, pt, max_nfev=16)  # type: ignore[arg-type]
                pol_ent["polished"] = True
                pol_ent["polished_improved"] = bool(improved)
                pol_ent["xml_sha256"] = hashlib.sha256(pol_ent["xml"].encode("utf-8")).hexdigest()
                if arm in HARD_TMINUS_ARMS:
                    pol_ent["hard_tminus"] = certify_hard_tminus_on_broker(safe_broker, pol_ent["xml"])
                candidates_by_id[pt["candidate_id"]] = pol_ent

        static_meta_prompt: dict[str, Any] | None = None
        if arm == "Static_Indexed_Union":
            static_meta_prompt = {
                "frozen": static_index_frozen,
                "static_index_sha256": static_index_sha256,
                "indexed_candidate_count": len(static_index_specs),
                "prioritized_candidate_ids": list(static_prioritized_cids),
                "initial_scaffold_diagnostics": static_initial_scaffold_diag,
            }

        donor_preview = (
            [serialize_reaction_for_prompt(d) for d in prep["donor_insts"][:16]]
            if arm in DONOR_ENABLED_ARMS
            else None
        )

        prompt = build_arm_slot_prompt(
            arm=arm,
            slot=slot,
            model_id=model_id,
            scaffold_summary=scaffold_summary,
            observations=safe_broker.observations,
            action_menu=safe_broker.action_menu,
            budget_receipt=safe_broker.budget.receipt(),
            candidates=list(candidates_by_id.values()),
            top_primitives=prep["top_primitives_summary"],
            ablation_history=ablation_history,
            prospective_ablation_updates=prospective_ablation_updates,
            call_feedback_history=call_feedback_history,
            reflection_ledger=reflection_ledger if arm == "Flat_Reflexion" else None,
            donor_cards=donor_cards_for_prompt if arm in DONOR_ENABLED_ARMS else None,
            donor_instantiations_preview=donor_preview,
            static_index_meta=static_meta_prompt,
            prioritized_candidate_ids=static_prioritized_cids if arm == "Static_Indexed_Union" else None,
            witness_repair_clauses=witness_clauses if arm in HARD_TMINUS_ARMS else None,
            max_output_tokens_hint=max_output_tokens_hint,
        )

        llm_res = llm_client.call(
            prompt,
            slot_meta={"model_id": model_id, "arm": arm, "slot": slot},
        )
        parsed = llm_res.get("parsed_json") if llm_res.get("parse_ok") else None
        llm_slot_logs.append({
            "slot": slot,
            "parse_ok": bool(llm_res.get("parse_ok")),
            "cli_launches": int(llm_res.get("cli_launches", 1)),
            "input_chars": int(llm_res.get("input_chars", 0)),
            "output_chars": int(llm_res.get("output_chars", 0)),
            "estimated_input_tokens": int(llm_res.get("estimated_input_tokens", 0)),
            "estimated_output_tokens": int(llm_res.get("estimated_output_tokens", 0)),
            "output_within_2000_tokens": bool(llm_res.get("output_within_2000_tokens", True)),
            "wall_sec": float(llm_res.get("wall_sec", 0.0)),
            "model": llm_res.get("model"),
            "effort": llm_res.get("effort"),
            "account": llm_res.get("account"),
            "error": llm_res.get("error"),
        })

        slot_feedback: dict[str, Any] = {
            "slot": slot,
            "parse_ok": parsed is not None,
            "evaluated_bundles": [],
            "rejected_bundles": [],
        }

        # Record reflection ledger inside the SAME 4 calls for Flat_Reflexion
        if arm == "Flat_Reflexion":
            top_now = min(candidates_by_id.values(), key=lambda x: x["score"]) if candidates_by_id else None
            refl_obj = parsed.get("reflection") if (isinstance(parsed, dict) and isinstance(parsed.get("reflection"), dict)) else {}
            reflection_ledger.append({
                "slot": slot,
                "best_candidate_before_next_step": top_now["candidate_id"] if top_now else None,
                "best_train_smape": round(float(top_now["train_smape"]), 6) if top_now else None,
                "previous_prediction": str(refl_obj.get("previous_prediction", ""))[:240],
                "observed_residual": str(refl_obj.get("observed_residual", ""))[:240],
                "proposed_explanation": str(refl_obj.get("proposed_explanation", ""))[:240],
                "revision": str(refl_obj.get("revision", ""))[:240],
            })

        # Handle Static_Indexed_Union `prioritize_candidate_ids` on Slots 1..2
        if arm == "Static_Indexed_Union" and slot in (1, 2) and isinstance(parsed, dict):
            raw_prio = parsed.get("prioritize_candidate_ids")
            if isinstance(raw_prio, list):
                valid_prio: list[str] = []
                for item_id in raw_prio:
                    if isinstance(item_id, str):
                        cid_clean = item_id.strip()
                        if cid_clean in candidates_by_id and cid_clean not in valid_prio:
                            valid_prio.append(cid_clean)
                static_prioritized_cids = valid_prio
                slot_feedback["prioritized_candidate_ids"] = list(static_prioritized_cids)

        # Handle LLM candidate bundle nominations on Slots 0, 1, 2
        if slot in (0, 1, 2) and isinstance(parsed, dict) and F_obs:
            raw_bundles = parsed.get("candidate_bundles", [])
            if isinstance(raw_bundles, list):
                for b_idx, b_item in enumerate(raw_bundles[:4]):
                    if isinstance(b_item, dict):
                        rx_list = b_item.get("reactions", [])
                        b_label = str(b_item.get("label", f"llm_s{slot}_b{b_idx}"))[:48]
                    elif isinstance(b_item, list):
                        rx_list = b_item
                        b_label = f"llm_s{slot}_b{b_idx}"
                    else:
                        continue
                    if not isinstance(rx_list, list) or not rx_list:
                            continue

                    if arm == "Static_Indexed_Union" and static_index_frozen:
                        # Enforce strict frozen universe after Probe 1!
                        norm_preview = []
                        ok_all = True
                        for r_raw in rx_list:
                            nr, _ = normalize_typed_reaction_spec(r_raw, F_obs, sp_meds, info["rpm_set"], donor_lookup)
                            if nr is None:
                                ok_all = False
                                break
                            norm_preview.append(nr)
                        if not ok_all or make_bundle_exec_key(norm_preview) not in static_index_specs:
                            slot_feedback["rejected_bundles"].append({
                                "label": b_label,
                                "reason": "rejected_outside_frozen_static_index",
                            })
                            continue

                    ent = fit_and_evaluate_candidate_bundle(
                        safe_broker,
                        rx_list,
                        F_obs=F_obs,
                        sp_to_idx=sp_to_idx,
                        tpack=tpack,
                        sp_meds=sp_meds,
                        existing_rpm=info["rpm_set"],
                        arm=arm,
                        candidate_id=_next_cid(),
                        source_tag=f"llm_slot{slot}:{b_label}",
                        donor_prov_lookup=donor_lookup,
                    )
                    if ent.get("valid"):
                        reg = _register_or_update_candidate(ent)
                        slot_feedback["evaluated_bundles"].append({
                            "candidate_id": reg["candidate_id"],
                            "train_smape": round(float(reg["train_smape"]), 6),
                            "dropped_zero_weight_count": len(reg["dropped_zero_weight_reactions"]),
                        })
                        # Check if this LLM proposal resolved/reduced a live hard witness from a refuted parent draft!
                        if arm in HARD_TMINUS_ARMS and refuted_parents_before_call:
                            p_top = refuted_parents_before_call[0]
                            p_ht = p_top["hard_tminus"]
                            p_unsat = int(p_ht["num_violated_invariants"]) + int(p_ht["num_missing_causal_paths"])
                            n_ht = reg["hard_tminus"]
                            n_unsat = int(n_ht["num_violated_invariants"]) + int(n_ht["num_missing_causal_paths"])
                            if n_unsat < p_unsat:
                                witness_repair_receipts.append({
                                    "slot": slot,
                                    "origin": "llm_proposal",
                                    "parent_candidate_id": p_top["candidate_id"],
                                    "parent_num_added_rxns": len(p_top["rxns"]),
                                    "repaired_candidate_id": reg["candidate_id"],
                                    "parent_unsat": p_unsat,
                                    "repaired_unsat": n_unsat,
                                    "addressed_multi_species_or_causal_on_nonempty_draft": bool(
                                        len(p_top["rxns"]) >= 1
                                        and (
                                            int(n_ht["num_multi_species_violations"]) < int(p_ht["num_multi_species_violations"])
                                            or int(n_ht["num_missing_causal_paths"]) < int(p_ht["num_missing_causal_paths"])
                                        )
                                    ),
                                })
                    else:
                        slot_feedback["rejected_bundles"].append({
                            "label": b_label,
                            "reason": ent.get("reason", "invalid"),
                        })

        # Handle optional budgeted `ablate_modifiers` requests on Slots 0..3
        if isinstance(parsed, dict) and isinstance(parsed.get("ablate_modifiers"), list) and F_obs:
            before_probe = slot in (0, 1)
            allowed_static = set(static_index_specs.keys()) if (arm == "Static_Indexed_Union" and static_index_frozen) else None
            for abl_req in parsed["ablate_modifiers"][:3]:
                if not isinstance(abl_req, dict) or safe_broker.budget.exhausted():
                    continue
                req_cid = str(abl_req.get("candidate_id", ""))
                try:
                    req_ridx = int(abl_req.get("reaction_idx", -1))
                except Exception:
                    continue
                if req_cid not in candidates_by_id:
                    ablation_history.append({
                        "status": "not_comparable",
                        "reason": "unknown_candidate_id",
                        "candidate_id": req_cid,
                        "reaction_idx": req_ridx,
                    })
                    continue
                abl_res = compare_modifier_ablation(
                    safe_broker,
                    candidates_by_id[req_cid],
                    req_ridx,
                    F_obs=F_obs,
                    sp_to_idx=sp_to_idx,
                    tpack=tpack,
                    sp_meds=sp_meds,
                    existing_rpm=info["rpm_set"],
                    arm=arm,
                    ablated_candidate_id=_next_cid(),
                    before_next_probe=before_probe,
                    allowed_static_exec_keys=allowed_static,
                )
                abl_entry = abl_res.pop("ablated_entry", None)
                if abl_entry is not None and abl_entry.get("valid"):
                    reg_abl = _register_or_update_candidate(abl_entry)
                    abl_res["ablated_candidate_id"] = reg_abl["candidate_id"]
                if before_probe and abl_res.get("status") == "ok":
                    pending_prospective_ablations.append(dict(abl_res))
                # Strip bulky XML strings from prompt-facing history
                clean_hist = {k: v for k, v in abl_res.items() if not k.startswith("frozen_")}
                ablation_history.append(clean_hist)

        # Static_Indexed_Union: FREEZE & HASH candidate universe strictly BEFORE Probe 1!
        if arm == "Static_Indexed_Union" and slot == 0 and not static_index_frozen:
            # Also pre-index lawful single-modifier-free variants of Call 0 candidates before Probe 1 so
            # post-probe parsimony evaluation can refit within the frozen index without ever expanding it!
            for base_ent in list(candidates_by_id.values()):
                if not base_ent.get("valid"):
                    continue
                static_index_specs[base_ent["exec_key"]] = [dict(r) for r in base_ent["rxns"]]
                for idx_r, rx in enumerate(base_ent["rxns"]):
                    free_rx, _ = build_lawful_modifier_free_reaction(rx, sp_meds, info["rpm_set"])
                    if free_rx is not None and not safe_broker.budget.exhausted():
                        var_raw = [free_rx if k == idx_r else dict(r) for k, r in enumerate(base_ent["rxns"])]
                        var_ent = fit_and_evaluate_candidate_bundle(
                            safe_broker,
                            var_raw,
                            F_obs=F_obs,
                            sp_to_idx=sp_to_idx,
                            tpack=tpack,
                            sp_meds=sp_meds,
                            existing_rpm=info["rpm_set"],
                            arm=arm,
                            candidate_id=_next_cid(),
                            source_tag=f"static_index_modfree_{base_ent['candidate_id']}_r{idx_r}",
                            donor_prov_lookup=donor_lookup,
                        )
                        if var_ent.get("valid"):
                            reg_v = _register_or_update_candidate(var_ent)
                            static_index_specs[reg_v["exec_key"]] = [dict(r) for r in reg_v["rxns"]]

            canonical_index_list = [
                [
                    {
                        "rpm": [list(ek_item[0][0]), list(ek_item[0][1]), list(ek_item[0][2])],
                        "kind": ek_item[1],
                        "km_mult": ek_item[2],
                    }
                    for ek_item in ek
                ]
                for ek in sorted(static_index_specs.keys())
            ]
            static_index_sha256 = hashlib.sha256(
                json.dumps(canonical_index_list, sort_keys=True).encode("utf-8")
            ).hexdigest()
            static_index_perts_at_freeze = int(safe_broker.budget.perts_used)
            static_index_frozen = True

        # Purchase Probe 1 (after Slot 0) and Probe 2 (after Slot 1)
        if slot in (0, 1) and safe_broker.budget.perts_used < safe_broker.budget.max_perts:
            new_obs: dict[str, Any] | None = None
            if arm in LLM_PROBE_CHOICE_ARMS:
                chosen_cid = ""
                if isinstance(parsed, dict) and isinstance(parsed.get("choose_probe_condition_id"), str):
                    chosen_cid = parsed["choose_probe_condition_id"].strip()
                new_obs = safe_broker.request_perturbation(
                    chosen_cid,
                    prospective_note={"policy": "llm_direct_menu_choice", "slot": slot, "requested_cid": chosen_cid},
                )
            elif arm == "Hegel_v2_NoTplus_NoActive":
                pre_cid = precommitted_probes[slot]["condition_id"] if slot < len(precommitted_probes) else ""
                new_obs = safe_broker.request_perturbation(
                    pre_cid,
                    prospective_note={"policy": "precommitted_model_specific_fixed", "slot": slot},
                )
            elif arm in ROBUST_ACTIVE_ARMS:
                pool_for_active = list(candidates_by_id.values())
                if arm in HARD_TMINUS_ARMS:
                    pool_for_active = [c for c in pool_for_active if c.get("hard_tminus", {}).get("eligible")]
                chosen_act, prosp_note, pair_ctx = select_robust_active_probe_for_finalists(safe_broker, pool_for_active)
                new_obs = safe_broker.request_perturbation(chosen_act["condition_id"], prospective_note=prosp_note)
                realized_upd = compute_realized_probe_update(new_obs, prosp_note, pair_ctx)
                # Attach realized update back onto the latest broker probe_log record & episode receipt
                if safe_broker.probe_log:
                    safe_broker.probe_log[-1]["realized_update"] = realized_upd
                active_probe_receipts.append({
                    "slot": slot,
                    "condition_id": chosen_act["condition_id"],
                    "prospective": prosp_note,
                    "realized_update": realized_upd,
                })

            # Evaluate any pre-probe frozen modifier-ablation pairs prospectively on `new_obs`!
            if new_obs is not None and pending_prospective_ablations:
                for pend in pending_prospective_ablations:
                    p_upd = evaluate_prospective_ablation_on_new_probe(safe_broker, pend, new_obs)
                    if p_upd is not None:
                        prospective_ablation_updates.append(p_upd)
            pending_prospective_ablations = []

            # Refit & re-evaluate candidate pool on updated observation set!
            if F_obs and not safe_broker.budget.exhausted():
                tpack_post = build_weak_integral_and_deriv_targets(
                    safe_broker.partial_xml,
                    F_obs,
                    info["species_has_only_sub"],
                    safe_broker.observations,
                )
                sp_meds_post = compute_species_medians(F_obs, tpack_post["X_kin"])
                _refit_pool_on_current_observations(
                    tpack_post,
                    sp_meds_post,
                    donor_lookup,
                    max_to_refit=len(candidates_by_id) if arm == "Static_Indexed_Union" else 10,
                )

        # Slot 3: Optional final single edit + Terminal Selection, Post-Polish Hard Re-Certification & Write-Once Lock!
        if slot == 3:
            preferred_cid: str | None = None
            if isinstance(parsed, dict):
                raw_sel = parsed.get("selected_candidate_id")
                if isinstance(raw_sel, str) and raw_sel.strip() in candidates_by_id:
                    preferred_cid = raw_sel.strip()

                raw_final_rxns = parsed.get("final_edit_reactions")
                if (
                    isinstance(raw_final_rxns, list)
                    and len(raw_final_rxns) > 0
                    and arm != "Static_Indexed_Union"
                    and F_obs
                    and not safe_broker.budget.exhausted()
                ):
                    f_ent = fit_and_evaluate_candidate_bundle(
                        safe_broker,
                        raw_final_rxns,
                        F_obs=F_obs,
                        sp_to_idx=sp_to_idx,
                        tpack=tpack,
                        sp_meds=sp_meds,
                        existing_rpm=info["rpm_set"],
                        arm=arm,
                        candidate_id=_next_cid(),
                        source_tag="llm_slot3:final_edit",
                        donor_prov_lookup=donor_lookup,
                    )
                    if f_ent.get("valid"):
                        reg_f = _register_or_update_candidate(f_ent)
                        preferred_cid = reg_f["candidate_id"]

            call_feedback_history.append(slot_feedback)

            # Build ordered terminal finalist queue (LLM's selected candidate first, then Static priority order, then scientific score rank)
            ranked_pool = sorted(
                [c for c in candidates_by_id.values() if c.get("valid")],
                key=lambda x: x["score"],
            )
            ordered_finalists: list[dict[str, Any]] = []
            seen_finalist_ids: set[str] = set()
            if preferred_cid is not None and preferred_cid in candidates_by_id:
                ordered_finalists.append(candidates_by_id[preferred_cid])
                seen_finalist_ids.add(preferred_cid)
            if arm == "Static_Indexed_Union" and static_prioritized_cids:
                for p_cid in static_prioritized_cids:
                    if p_cid in candidates_by_id and p_cid not in seen_finalist_ids:
                        ordered_finalists.append(candidates_by_id[p_cid])
                        seen_finalist_ids.add(p_cid)
            for c_item in ranked_pool:
                if c_item["candidate_id"] not in seen_finalist_ids:
                    ordered_finalists.append(c_item)
                    seen_finalist_ids.add(c_item["candidate_id"])

            winner: dict[str, Any] | None = None
            rejected_at_lock_by_hard_tminus: list[dict[str, Any]] = []

            for cand in ordered_finalists:
                if arm == "Static_Indexed_Union" and static_index_frozen and cand["exec_key"] not in static_index_specs:
                    continue
                cur_cand = cand
                if not cur_cand.get("polished") and not safe_broker.budget.exhausted():
                    pol_c, imp_c = _polish_candidate_training_admitted(safe_broker, cur_cand, max_nfev=16)  # type: ignore[arg-type]
                    pol_c["polished"] = True
                    pol_c["polished_improved"] = bool(imp_c)
                    pol_c["xml_sha256"] = hashlib.sha256(pol_c["xml"].encode("utf-8")).hexdigest()
                    cur_cand = pol_c
                    candidates_by_id[cur_cand["candidate_id"]] = cur_cand

                ok_v, _ = validate_candidate_against_scaffold(safe_broker.partial_xml, cur_cand["xml"], reject_inert=True)
                if not ok_v:
                    continue

                # Ensure baseline runnability is verified
                base_sim = safe_broker.simulate_candidate(cur_cand["xml"], overrides=None, max_points=51)
                if base_sim is None and "baseline" not in cur_cand.get("per_condition_smape", {}):
                    continue

                # MANDATORY POST-FIT, POST-POLISH HARD T- RE-CERTIFICATION FOR HARD-T- ARMS!
                if arm in HARD_TMINUS_ARMS:
                    post_cert = certify_hard_tminus_on_broker(safe_broker, cur_cand["xml"])
                    cur_cand["hard_tminus"] = post_cert
                    if post_cert["refuted"]:
                        rejected_at_lock_by_hard_tminus.append({
                            "candidate_id": cur_cand["candidate_id"],
                            "train_smape": round(float(cur_cand["train_smape"]), 6),
                            "polished": bool(cur_cand.get("polished", False)),
                            "num_violated_invariants": post_cert["num_violated_invariants"],
                            "num_missing_causal_paths": post_cert["num_missing_causal_paths"],
                        })
                        continue

                winner = cur_cand
                break

            # Special degenerate scaffold with 0 pure reaction species (nothing legal can be added)
            if winner is None and not F_obs and not safe_broker.budget.exhausted():
                ok_p, _ = validate_candidate_against_scaffold(safe_broker.partial_xml, safe_broker.partial_xml, reject_inert=True)
                if ok_p and (
                    arm not in HARD_TMINUS_ARMS
                    or not certify_hard_tminus_on_broker(safe_broker, safe_broker.partial_xml)["refuted"]
                ):
                    safe_broker.lock_submission(safe_broker.partial_xml)
                    locked_xml = safe_broker.partial_xml
                    abstained = False
                else:
                    safe_broker.lock_submission(None)
                    locked_xml = None
                    abstained = True
            elif winner is not None:
                safe_broker.lock_submission(winner["xml"])
                locked_xml = winner["xml"]
                abstained = False
            else:
                # Explicit abstention (`F1 = 0.0, SMAPE = 1.0`) — NEVER silently falls back to `partial.xml`!
                safe_broker.lock_submission(None)
                locked_xml = None
                abstained = True

            locked_sha256 = hashlib.sha256(locked_xml.encode("utf-8")).hexdigest() if locked_xml is not None else None
            locked_exec_hash = canonical_structure_hash(locked_xml) if locked_xml is not None else None

            # Sharpened transport receipts on locked submission (`03_web_diagnosis.md` Section 4)
            locked_donor_receipts: list[dict[str, Any]] = []
            if winner is not None and arm in DONOR_ENABLED_ARMS:
                for rx in winner["rxns"]:
                    pv = rx.get("transport_provenance")
                    if pv is not None:
                        locked_donor_receipts.append({
                            "template_hash": pv["template_hash"],
                            "role_mapping": dict(pv.get("role_mapping", {})),
                            "kinetic_kind": pv.get("kinetic_kind"),
                            "also_in_native_dictionary": bool(pv.get("also_in_native_dictionary", False)),
                            "fitted_rate": round(float(rx.get("rate", 0.0)), 8),
                            "fitted_executable_hash": locked_exec_hash,
                            "locked_xml_sha256": locked_sha256,
                            "counterfactual_without_donor_bank_differs": counterfactual_donor_any,
                        })

            prospective_sep_above_count = sum(
                1
                for r in active_probe_receipts
                if r["prospective"].get("separation_above_allowance") and r["realized_update"].get("applicable")
            )

            total_cli_launches = sum(int(s.get("cli_launches", 1)) for s in llm_slot_logs)

            diagnostics: dict[str, Any] = {
                "arm": arm,
                "llm_calls_used": len(llm_slot_logs),
                "total_cli_launches": total_cli_launches,
                "max_slot_estimated_input_tokens": max((int(s.get("estimated_input_tokens", 0)) for s in llm_slot_logs), default=0),
                "all_outputs_within_2000_tokens": all(bool(s.get("output_within_2000_tokens", True)) for s in llm_slot_logs),
                "malformed_json_slots": [s["slot"] for s in llm_slot_logs if not s["parse_ok"]],
                "abstained": abstained,
                "auto_scaffold_fallback": False,
                "selected_candidate_id": winner["candidate_id"] if winner is not None else None,
                "preferred_candidate_id_from_call3": preferred_cid,
                "polished_admitted": bool(winner.get("polished_improved", False)) if winner is not None else False,
                "modifier_ablations_run": len(ablation_history),
                "prospective_modifier_ablations_evaluated": len(prospective_ablation_updates),
            }

            if arm == "Static_Indexed_Union":
                diagnostics["static_index_frozen_before_probe1"] = static_index_frozen
                diagnostics["static_index_perts_used_at_freeze"] = static_index_perts_at_freeze
                diagnostics["static_index_sha256"] = static_index_sha256
                diagnostics["static_index_size"] = len(static_index_specs)
                diagnostics["static_prioritized_candidate_ids"] = list(static_prioritized_cids)
                diagnostics["static_refit_out_of_index_discards"] = static_refit_out_of_index_discards

            if arm in DONOR_ENABLED_ARMS:
                diagnostics["donor_bank_sha256"] = anon_bank["bank_sha256"] if anon_bank is not None else None
                diagnostics["same_family_excluded"] = True
                diagnostics["donor_identities_stripped"] = True
                diagnostics["donor_instantiations_tried"] = donor_instantiations_tried
                diagnostics["donor_instantiations_retained"] = len(locked_donor_receipts)
                diagnostics["locked_donor_receipts"] = locked_donor_receipts

            if arm in HARD_TMINUS_ARMS:
                diagnostics["live_witness_changed_proposal"] = len(witness_repair_receipts) > 0
                diagnostics["nontrivial_witness_repair_on_nonempty_draft"] = any(
                    r["addressed_multi_species_or_causal_on_nonempty_draft"] for r in witness_repair_receipts
                )
                diagnostics["witness_repair_receipts"] = witness_repair_receipts
                diagnostics["rejected_at_lock_by_hard_tminus"] = rejected_at_lock_by_hard_tminus

            if arm in ROBUST_ACTIVE_ARMS:
                diagnostics["active_probe_receipts"] = active_probe_receipts
                diagnostics["prospective_active_probes_above_allowance"] = prospective_sep_above_count

            return {
                "model_id": model_id,
                "arm": arm,
                "pred_xml": locked_xml,
                "locked_xml_sha256": locked_sha256,
                "locked_executable_struct_hash": locked_exec_hash,
                "abstained": abstained,
                "num_added": len(winner["rxns"]) if winner is not None else 0,
                "train_smape": round(float(winner["train_smape"]), 6) if winner is not None else 1.0,
                "total_cli_launches": total_cli_launches,
                "budget": safe_broker.budget.receipt(),
                "probe_log": list(safe_broker.probe_log),
                "llm_slot_logs": llm_slot_logs,
                "diagnostics": diagnostics,
            }

        call_feedback_history.append(slot_feedback)

    raise RuntimeError("Unreachable: 4-slot loop must terminate and lock on slot 3")


# ---------------------------------------------------------------------------
# 8. Post-Lock Modifier-Mismatch Breakdown Audit (`03_web_diagnosis.md` §3)
# ---------------------------------------------------------------------------

def audit_modifier_mismatch(
    truth_xml: str,
    partial_xml: str,
    pred_xml: str | None,
) -> dict[str, Any]:
    """
    Post-lock diagnostic decomposition of reaction recovery on missing reactions (`truth - partial` vs `pred - partial`):
      1. Groups missing truth reactions and predicted added reactions by `(reactants, products)` backbone.
      2. Matches exact modifier sets first (`exact_match`).
      3. Matches remaining same-backbone pairs deterministically by minimum symmetric modifier difference,
         classifying each pair into `extra_modifier_only`, `missing_modifier_only`, or `substituted_modifier`.
      4. Counts remaining unpaired predictions as `unmatched_pred` and unpaired truth reactions as `unmatched_truth`.
    """
    t_info = parse_sbml_structure(truth_xml)
    p_info = parse_sbml_structure(partial_xml)
    missing_rpm = sorted(t_info["rpm_set"] - p_info["rpm_set"])

    pred_new_rpm: list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []
    if pred_xml is not None:
        try:
            q_info = parse_sbml_structure(pred_xml)
            pred_new_rpm = sorted(q_info["rpm_set"] - p_info["rpm_set"])
        except Exception:
            pred_new_rpm = []

    truth_by_rp: dict[tuple[tuple[str, ...], tuple[str, ...]], list[tuple[str, ...]]] = {}
    for r_t, p_t, m_t in missing_rpm:
        truth_by_rp.setdefault((r_t, p_t), []).append(m_t)

    pred_by_rp: dict[tuple[tuple[str, ...], tuple[str, ...]], list[tuple[str, ...]]] = {}
    for r_t, p_t, m_t in pred_new_rpm:
        pred_by_rp.setdefault((r_t, p_t), []).append(m_t)

    counts = {
        "exact_match": 0,
        "extra_modifier_only": 0,
        "missing_modifier_only": 0,
        "substituted_modifier": 0,
        "unmatched_pred": 0,
        "unmatched_truth": 0,
    }
    backbone_details: list[dict[str, Any]] = []

    def _classify_mod_pair(t_mod: set[str], p_mod: set[str]) -> tuple[str, int]:
        if t_mod < p_mod:
            return "extra_modifier_only", 0
        if p_mod < t_mod:
            return "missing_modifier_only", 1
        return "substituted_modifier", 2

    all_backbones = sorted(set(truth_by_rp.keys()) | set(pred_by_rp.keys()))
    for rp in all_backbones:
        t_list = sorted(truth_by_rp.get(rp, []))
        p_list = sorted(pred_by_rp.get(rp, []))

        exact_set = set(t_list) & set(p_list)
        counts["exact_match"] += len(exact_set)
        for m_ex in sorted(exact_set):
            backbone_details.append({
                "reactants": list(rp[0]),
                "products": list(rp[1]),
                "category": "exact_match",
                "truth_modifiers": list(m_ex),
                "pred_modifiers": list(m_ex),
            })

        rem_t = [m for m in t_list if m not in exact_set]
        rem_p = [m for m in p_list if m not in exact_set]

        # Frozen deterministic minimum-symmetric-difference greedy matching on remaining same-backbone reactions
        pair_candidates: list[tuple[int, int, tuple[str, ...], tuple[str, ...], int, int, str]] = []
        for ti, tm in enumerate(rem_t):
            t_set = set(tm)
            for pi, pm in enumerate(rem_p):
                p_set = set(pm)
                cat, cat_rank = _classify_mod_pair(t_set, p_set)
                sym_diff = len(t_set ^ p_set)
                pair_candidates.append((sym_diff, cat_rank, tm, pm, ti, pi, cat))
        pair_candidates.sort()

        used_t: set[int] = set()
        used_p: set[int] = set()
        for _, _, tm, pm, ti, pi, cat in pair_candidates:
            if ti in used_t or pi in used_p:
                continue
            used_t.add(ti)
            used_p.add(pi)
            counts[cat] += 1
            backbone_details.append({
                "reactants": list(rp[0]),
                "products": list(rp[1]),
                "category": cat,
                "truth_modifiers": list(tm),
                "pred_modifiers": list(pm),
            })

        for ti, tm in enumerate(rem_t):
            if ti not in used_t:
                counts["unmatched_truth"] += 1
                backbone_details.append({
                    "reactants": list(rp[0]),
                    "products": list(rp[1]),
                    "category": "unmatched_truth",
                    "truth_modifiers": list(tm),
                    "pred_modifiers": None,
                })
        for pi, pm in enumerate(rem_p):
            if pi not in used_p:
                counts["unmatched_pred"] += 1
                backbone_details.append({
                    "reactants": list(rp[0]),
                    "products": list(rp[1]),
                    "category": "unmatched_pred",
                    "truth_modifiers": None,
                    "pred_modifiers": list(pm),
                })

    return {
        "num_missing_truth_rpm": len(missing_rpm),
        "num_predicted_added_rpm": len(pred_new_rpm),
        **counts,
        "details": backbone_details,
    }


# ---------------------------------------------------------------------------
# 9. Pilot-10 -> Remaining-25 (+600 Calls) Frozen Expansion Gate Evaluator
# ---------------------------------------------------------------------------

def evaluate_pilot10_expansion_gates(
    pilot_records: Sequence[dict[str, Any]],
    *,
    full_arm: str = "Hegel_v2_Full",
    paid_arms: Sequence[str] = PAID_SIX_ARMS,
    matched_twin_arm: str = "Zero_Token_Full_Twin_v2_Hard",
    all_comparators: Sequence[str] | None = None,
    expected_pilot_model_ids: Sequence[str] = EXPECTED_PILOT10_MODEL_IDS,
    required_comparators: Sequence[str] = REQUIRED_PILOT10_COMPARATORS,
    smape_tie_tol: float = 1e-4,
    f1_tie_tol: float = 1e-12,
    integrity_flags: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Evaluates ALL 6 frozen Pilot-10 -> Remaining-25 expansion gates from `03_web_diagnosis.md` Section 5,
    strictly failing closed (`HOLD_STOP_AT_PILOT10`) whenever:
      (a) distinct `model_id`s do not equal the exact 10 frozen Pilot-10 BioModels (rejects duplicates/subsets),
      (b) ANY of the 11 registered comparators (`REQUIRED_PILOT10_COMPARATORS`) or `full_arm` is missing on any model, or
      (c) ANY explicit required integrity receipt (`truth_false_vetoes == 0`, `uncharged_calls == 0`,
          `deferred_scoring_enforced is True`, `distinct_secret_commitment is True`, `account_enforced == "zl701465"`)
          is missing or failing.
    Failed submissions (`F1 = 0.0, SMAPE = 1.0`) remain in EVERY denominator!
    """
    n_records_input = len(pilot_records)
    if n_records_input == 0:
        raise ValueError("pilot_records cannot be empty")

    # Deduplicate by `model_id` (first occurrence kept) so duplicate records can NEVER inflate recipient counts!
    records_by_mid: dict[str, dict[str, Any]] = {}
    duplicate_model_ids: list[str] = []
    for rec in pilot_records:
        mid = str(rec.get("model_id", ""))
        if not mid:
            continue
        if mid in records_by_mid:
            duplicate_model_ids.append(mid)
        else:
            records_by_mid[mid] = rec

    unique_records = [records_by_mid[m] for m in sorted(records_by_mid.keys())]
    distinct_mids = set(records_by_mid.keys())
    expected_mids = set(str(m) for m in expected_pilot_model_ids)
    exact_pilot10_models_ok = (
        len(expected_mids) == 10
        and n_records_input == 10
        and len(distinct_mids) == 10
        and len(duplicate_model_ids) == 0
        and distinct_mids == expected_mids
    )
    missing_pilot_models = sorted(expected_mids - distinct_mids)
    unexpected_pilot_models = sorted(distinct_mids - expected_mids)

    n_denom = max(len(expected_mids), len(unique_records))

    # Build complete comparator set (ALWAYS includes all 11 required comparators!)
    discovered_comps: set[str] = set()
    for rec in unique_records:
        for arm_name in rec.get("arms", {}).keys():
            if arm_name != full_arm:
                discovered_comps.add(arm_name)
    req_comp_list = [c for c in required_comparators if c != full_arm]
    if all_comparators is None:
        comparators = sorted(set(req_comp_list) | discovered_comps)
    else:
        comparators = sorted((set(req_comp_list) | {c for c in all_comparators if c != full_arm}))

    if not comparators:
        raise ValueError("At least one comparator arm is required for gate evaluation")

    def _has_scored_arm(rec: dict[str, Any], arm_name: str) -> bool:
        cell = rec.get("arms", {}).get(arm_name)
        return isinstance(cell, dict) and isinstance(cell.get("score"), dict)

    full_arm_missing_models = sorted(
        m for m in expected_mids if (m not in records_by_mid or not _has_scored_arm(records_by_mid[m], full_arm))
    )
    full_arm_complete_ok = exact_pilot10_models_ok and (len(full_arm_missing_models) == 0)

    missing_by_required_comparator: dict[str, list[str]] = {}
    for req_c in req_comp_list:
        miss_m = sorted(
            m for m in expected_mids if (m not in records_by_mid or not _has_scored_arm(records_by_mid[m], req_c))
        )
        if miss_m:
            missing_by_required_comparator[req_c] = miss_m
    all_required_comparators_complete_ok = exact_pilot10_models_ok and (len(missing_by_required_comparator) == 0)

    def _get_f1(rec: dict[str, Any], arm_name: str) -> float:
        sc = rec.get("arms", {}).get(arm_name, {}).get("score", {})
        return float(sc.get("primary_f1_with_mod", 0.0))

    def _get_smape(rec: dict[str, Any], arm_name: str) -> float:
        sc = rec.get("arms", {}).get(arm_name, {}).get("score", {})
        return float(sc.get("primary_heldout_smape", 1.0))

    def _is_exec_ok(rec: dict[str, Any], arm_name: str) -> bool:
        cell = rec.get("arms", {}).get(arm_name, {})
        sc = cell.get("score", {})
        diag = cell.get("diagnostics", {})
        if diag.get("auto_scaffold_fallback", False):
            return False
        return bool(
            sc.get("locked", False)
            and sc.get("valid_scaffold", False)
            and sc.get("baseline_runnable", False)
            and sc.get("execution_ok", False)
        )

    # 1. Execution gate: >= 9/10 explicitly locked, validator-passing, baseline-executable per paid arm
    req_exec_count = math.ceil(0.9 * n_denom)
    exec_by_arm: dict[str, dict[str, Any]] = {}
    all_checked_arms = list(dict.fromkeys(list(paid_arms) + [full_arm] + comparators))
    for a_name in all_checked_arms:
        ok_cnt = sum(1 for r in unique_records if _is_exec_ok(r, a_name))
        item_statuses = {}
        for r in unique_records:
            sc_r = r.get("arms", {}).get(a_name, {}).get("score", {})
            item_statuses[r["model_id"]] = {
                "execution_ok": _is_exec_ok(r, a_name),
                "valid_hidden_items": int(sc_r.get("valid_hidden_items", 0)),
                "item_smapes": list(sc_r.get("item_smapes", [])),
                "hidden_item_statuses": list(sc_r.get("hidden_item_statuses", [])),
            }
        exec_by_arm[a_name] = {
            "executable_count": ok_cnt,
            "total_models": n_denom,
            "passes_9_of_10": exact_pilot10_models_ok and (ok_cnt >= req_exec_count),
            "per_model_hidden_items": item_statuses,
        }
    gate_execution_ok = (
        exact_pilot10_models_ok
        and full_arm_complete_ok
        and all(exec_by_arm[a]["executable_count"] >= req_exec_count for a in paid_arms)
    )

    # 2 & 3. Structural Lift (min_c Delta_F >= +0.05) & Predictive Lift (min_c Delta_S >= +0.03)
    delta_f_by_comp: dict[str, float] = {}
    median_delta_f_by_comp: dict[str, float] = {}
    delta_s_by_comp: dict[str, float] = {}
    median_delta_s_by_comp: dict[str, float] = {}

    for comp in comparators:
        comp_complete_here = all(_has_scored_arm(r, comp) and _has_scored_arm(r, full_arm) for r in unique_records)
        if not comp_complete_here or not unique_records:
            delta_f_by_comp[comp] = -1.0
            median_delta_f_by_comp[comp] = -1.0
            delta_s_by_comp[comp] = -1.0
            median_delta_s_by_comp[comp] = -1.0
            continue
        diffs_f = [_get_f1(r, full_arm) - _get_f1(r, comp) for r in unique_records]
        diffs_s = [_get_smape(r, comp) - _get_smape(r, full_arm) for r in unique_records]
        delta_f_by_comp[comp] = float(np.mean(diffs_f))
        median_delta_f_by_comp[comp] = float(np.median(diffs_f))
        delta_s_by_comp[comp] = float(np.mean(diffs_s))
        median_delta_s_by_comp[comp] = float(np.median(diffs_s))

    worst_f_comp = min(comparators, key=lambda c: delta_f_by_comp[c])
    min_delta_f = delta_f_by_comp[worst_f_comp]
    gate_structural_lift_ok = (
        exact_pilot10_models_ok
        and full_arm_complete_ok
        and all_required_comparators_complete_ok
        and (min_delta_f >= 0.05)
    )

    worst_s_comp = min(comparators, key=lambda c: delta_s_by_comp[c])
    min_delta_s = delta_s_by_comp[worst_s_comp]
    gate_predictive_lift_ok = (
        exact_pilot10_models_ok
        and full_arm_complete_ok
        and all_required_comparators_complete_ok
        and (min_delta_s >= 0.03)
    )

    # 4. Breadth vs engine-matched Zero-Token Full Twin (>= 6/10 strict wins on F1 AND >= 6/10 strict wins on SMAPE)
    req_strict_wins = math.ceil(0.6 * n_denom)
    twin_present = bool(unique_records) and all(_has_scored_arm(r, matched_twin_arm) for r in unique_records)
    strict_f1_win_models: list[str] = []
    strict_smape_win_models: list[str] = []
    f1_tie_models: list[str] = []
    smape_tie_models: list[str] = []
    if twin_present:
        for r in unique_records:
            df = _get_f1(r, full_arm) - _get_f1(r, matched_twin_arm)
            ds = _get_smape(r, matched_twin_arm) - _get_smape(r, full_arm)
            if df > f1_tie_tol:
                strict_f1_win_models.append(r["model_id"])
            elif abs(df) <= f1_tie_tol:
                f1_tie_models.append(r["model_id"])
            if ds > smape_tie_tol:
                strict_smape_win_models.append(r["model_id"])
            elif abs(ds) <= smape_tie_tol:
                smape_tie_models.append(r["model_id"])
    gate_breadth_ok = (
        exact_pilot10_models_ok
        and full_arm_complete_ok
        and twin_present
        and len(strict_f1_win_models) >= req_strict_wins
        and len(strict_smape_win_models) >= req_strict_wins
    )

    # 5. Mechanism Receipts on `Hegel_v2_Full` (>= 3 witness, >= 1 multi-species/causal on nonempty draft, >= 2 donor, >= 2 active)
    witness_recipients: list[str] = []
    nontrivial_witness_recipients: list[str] = []
    donor_locked_recipients: list[str] = []
    active_prospective_recipients: list[str] = []

    for r in unique_records:
        mid = r["model_id"]
        f_cell = r.get("arms", {}).get(full_arm, {})
        diag = f_cell.get("diagnostics", {})

        w_recs = diag.get("witness_repair_receipts", [])
        if diag.get("live_witness_changed_proposal") and len(w_recs) >= 1:
            witness_recipients.append(mid)
        if diag.get("nontrivial_witness_repair_on_nonempty_draft") or any(
            wr.get("addressed_multi_species_or_causal_on_nonempty_draft") for wr in w_recs
        ):
            nontrivial_witness_recipients.append(mid)

        d_recs = diag.get("locked_donor_receipts", [])
        if len(d_recs) >= 1 and all(
            ("also_in_native_dictionary" in dr and "role_mapping" in dr and dr.get("fitted_executable_hash"))
            for dr in d_recs
        ):
            donor_locked_recipients.append(mid)

        a_recs = diag.get("active_probe_receipts", [])
        if any(
            ar.get("prospective", {}).get("separation_above_allowance")
            and len(ar.get("prospective", {}).get("implicated_pair_ids", [])) == 2
            and ar.get("realized_update", {}).get("applicable")
            for ar in a_recs
        ):
            active_prospective_recipients.append(mid)

    gate_mechanism_ok = (
        exact_pilot10_models_ok
        and len(witness_recipients) >= 3
        and len(nontrivial_witness_recipients) >= 1
        and len(donor_locked_recipients) >= 2
        and len(active_prospective_recipients) >= 2
    )

    # 6. Integrity Gate (FAIL-CLOSED: all 5 explicit receipts MUST be present and passing!)
    flags = dict(integrity_flags) if isinstance(integrity_flags, dict) else {}
    missing_integrity_keys = [k for k in REQUIRED_INTEGRITY_RECEIPT_KEYS if k not in flags]
    explicit_integrity_receipts_ok = (
        len(missing_integrity_keys) == 0
        and type(flags.get("truth_false_vetoes")) is int
        and flags["truth_false_vetoes"] == 0
        and type(flags.get("uncharged_calls")) is int
        and flags["uncharged_calls"] == 0
        and flags.get("deferred_scoring_enforced") is True
        and flags.get("distinct_secret_commitment") is True
        and flags.get("account_enforced") == PINNED_CODEX_ACCOUNT
        and not bool(flags.get("hidden_score_feedback_before_lock", False))
        and not bool(flags.get("cross_arm_state_leakage", False))
        and int(flags.get("post_result_substitutions", 0)) == 0
    )

    gate_integrity_ok = (
        exact_pilot10_models_ok
        and full_arm_complete_ok
        and all_required_comparators_complete_ok
        and explicit_integrity_receipts_ok
    )

    # Family-Equal & Leave-One-Family-Out (LOFO) Diagnostics across the 7 Pilot-10 family groups
    families = sorted({str(r.get("family_id", r["model_id"])) for r in unique_records})
    family_equal_delta_f: dict[str, float] = {}
    family_equal_delta_s: dict[str, float] = {}
    for comp in comparators:
        if not all(_has_scored_arm(r, comp) and _has_scored_arm(r, full_arm) for r in unique_records):
            family_equal_delta_f[comp] = -1.0
            family_equal_delta_s[comp] = -1.0
            continue
        fam_means_f = []
        fam_means_s = []
        for fid in families:
            f_rows = [r for r in unique_records if str(r.get("family_id", r["model_id"])) == fid]
            fam_means_f.append(float(np.mean([_get_f1(r, full_arm) - _get_f1(r, comp) for r in f_rows])))
            fam_means_s.append(float(np.mean([_get_smape(r, comp) - _get_smape(r, full_arm) for r in f_rows])))
        family_equal_delta_f[comp] = round(float(np.mean(fam_means_f)), 6)
        family_equal_delta_s[comp] = round(float(np.mean(fam_means_s)), 6)

    leave_one_family_out: dict[str, dict[str, Any]] = {}
    for omitted_fid in families:
        kept = [r for r in unique_records if str(r.get("family_id", r["model_id"])) != omitted_fid]
        if not kept:
            continue
        lofo_df = {
            c: (
                float(np.mean([_get_f1(r, full_arm) - _get_f1(r, c) for r in kept]))
                if all(_has_scored_arm(r, c) and _has_scored_arm(r, full_arm) for r in kept)
                else -1.0
            )
            for c in comparators
        }
        lofo_ds = {
            c: (
                float(np.mean([_get_smape(r, c) - _get_smape(r, full_arm) for r in kept]))
                if all(_has_scored_arm(r, c) and _has_scored_arm(r, full_arm) for r in kept)
                else -1.0
            )
            for c in comparators
        }
        leave_one_family_out[omitted_fid] = {
            "n_remaining_models": len(kept),
            "min_delta_f1": round(min(lofo_df.values()), 6),
            "worst_f1_comparator": min(lofo_df, key=lambda c: lofo_df[c]),
            "min_delta_smape": round(min(lofo_ds.values()), 6),
            "worst_smape_comparator": min(lofo_ds, key=lambda c: lofo_ds[c]),
        }

    all_gates_pass = (
        gate_execution_ok
        and gate_structural_lift_ok
        and gate_predictive_lift_ok
        and gate_breadth_ok
        and gate_mechanism_ok
        and gate_integrity_ok
    )

    return {
        "n_models": len(unique_records),
        "n_records_input": n_records_input,
        "n_families": len(families),
        "full_arm": full_arm,
        "matched_twin_arm": matched_twin_arm,
        "comparators_evaluated": comparators,
        "frozen_smape_tie_tolerance": smape_tie_tol,
        "completeness_checks": {
            "exact_pilot10_models_ok": exact_pilot10_models_ok,
            "duplicate_model_ids": duplicate_model_ids,
            "missing_pilot_models": missing_pilot_models,
            "unexpected_pilot_models": unexpected_pilot_models,
            "full_arm_complete_ok": full_arm_complete_ok,
            "full_arm_missing_models": full_arm_missing_models,
            "all_11_required_comparators_complete_ok": all_required_comparators_complete_ok,
            "missing_by_required_comparator": missing_by_required_comparator,
        },
        "gates": {
            "execution": {
                "pass": gate_execution_ok,
                "required_per_arm": req_exec_count,
                "by_arm": exec_by_arm,
            },
            "structural_lift_f1": {
                "pass": gate_structural_lift_ok,
                "threshold": 0.05,
                "min_delta_f1": round(min_delta_f, 6),
                "worst_comparator": worst_f_comp,
                "mean_delta_f1_by_comparator": {k: round(v, 6) for k, v in delta_f_by_comp.items()},
                "median_paired_delta_f1_by_comparator": {k: round(v, 6) for k, v in median_delta_f_by_comp.items()},
            },
            "predictive_lift_smape": {
                "pass": gate_predictive_lift_ok,
                "threshold": 0.03,
                "min_delta_smape": round(min_delta_s, 6),
                "worst_comparator": worst_s_comp,
                "mean_delta_smape_by_comparator": {k: round(v, 6) for k, v in delta_s_by_comp.items()},
                "median_paired_delta_smape_by_comparator": {k: round(v, 6) for k, v in median_delta_s_by_comp.items()},
            },
            "breadth_vs_matched_twin": {
                "pass": gate_breadth_ok,
                "matched_twin_present": twin_present,
                "required_strict_wins": req_strict_wins,
                "strict_f1_wins": len(strict_f1_win_models),
                "strict_f1_win_models": strict_f1_win_models,
                "f1_tie_models": f1_tie_models,
                "strict_smape_wins": len(strict_smape_win_models),
                "strict_smape_win_models": strict_smape_win_models,
                "smape_tie_models": smape_tie_models,
            },
            "mechanism_receipts": {
                "pass": gate_mechanism_ok,
                "live_witness_changed_proposal_count": len(witness_recipients),
                "live_witness_changed_proposal_models": witness_recipients,
                "nontrivial_witness_repair_on_nonempty_count": len(nontrivial_witness_recipients),
                "nontrivial_witness_repair_on_nonempty_models": nontrivial_witness_recipients,
                "donor_retained_in_locked_count": len(donor_locked_recipients),
                "donor_retained_in_locked_models": donor_locked_recipients,
                "prospective_active_probe_above_allowance_count": len(active_prospective_recipients),
                "prospective_active_probe_above_allowance_models": active_prospective_recipients,
            },
            "integrity": {
                "pass": gate_integrity_ok,
                "explicit_integrity_receipts_ok": explicit_integrity_receipts_ok,
                "missing_required_integrity_keys": missing_integrity_keys,
                "flags_checked": flags,
            },
        },
        "robustness_diagnostics": {
            "family_equal_mean_delta_f1": family_equal_delta_f,
            "family_equal_mean_delta_smape": family_equal_delta_s,
            "leave_one_family_out": leave_one_family_out,
        },
        "release_additional_600_remaining25_calls": all_gates_pass,
        "verdict": "GO_REMAINING_25_600_CALLS" if all_gates_pass else "HOLD_STOP_AT_PILOT10",
    }
