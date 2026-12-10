"""
Hegel v2.1 SciGym — Decoupled 3-Layer SBML Reaction Compiler, Joint Weak-Integral/Derivative Fitter,
and Opaque Episode Relabeler with Automated Zero-Identifier-Leak Audit.

Decouples three orthogonal SBML layers (`03_web_diagnosis.md` Q2.4 & Q2.6):
  1. `reactants` & `products`: stoichiometric participant lists `list[tuple[str, int]]` supporting
     multiplicities in `{1, 2}` and BOTH `pure_reaction_species` AND publicly declared `boundary_species`
     (requiring nonzero net stoichiometry on at least one `pure_reaction_species`).
  2. `kinetic_spec`: canonical kinetic AST independent of `<listOfModifiers>` declarations, supporting
     all 8 `V21_SUPPORTED_KINETIC_KINDS` including `reversible_mass_action` (`reversible="true"` with
     two nonnegative parameters `rate`, `rate_rev`) and `shared_param_group` parameter tying.
  3. `declared_modifiers`: explicit `<listOfModifiers>` species list enforcing SBML §4.11.4 legality
     (every species in `kinetic_spec` outside `reactants U products` is always declared), preserving
     legal participant-modifier overlap, and guaranteeing exact rate & trajectory invariance across
     `exporter_policy in ("preserve", "minimal_external", "include_kinetic_participants")`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from typing import Any, Callable, Sequence, TypedDict

import libsbml
import numpy as np
import roadrunner
from scipy.optimize import least_squares, nnls

from hegel_v2_scigym.native_sindy_challenger import (
    _ast_name,
    _ast_num,
    _ast_pow2,
    _ast_prod,
    _check_sbml_ok,
    _collect_all_model_ids,
    _eval_partial_rates_at_states,
)
from hegel_v2_scigym.protocol_v2 import (
    canonical_structure_hash,
    make_condition_id,
    validate_candidate_against_scaffold,
)
from hegel_v2_scigym.sbml_oracle import (
    SedmlSpec,
    _validate_sbml_doc,
    build_windowed_sim_times,
    compute_trajectory_smape,
    parse_sbml_structure,
    simulate_sbml,
)


V21_SUPPORTED_KINETIC_KINDS: tuple[str, ...] = (
    "mass_action",
    "reversible_mass_action",
    "mm",
    "hill_act",
    "hill_rep",
    "inhib_conv",
    "hill_mod_conv",
    "saturating_auto",
)

V21_SUPPORTED_EXPORTER_POLICIES: tuple[str, ...] = (
    "preserve",
    "minimal_external",
    "include_kinetic_participants",
)

_SHARED_PARAM_GROUP_RE = re.compile(r"^[A-Za-z0-9_]{1,24}$")

_SBML_BASE_UNITS: frozenset[str] = frozenset({
    "ampere",
    "avogadro",
    "becquerel",
    "candela",
    "celsius",
    "coulomb",
    "dimensionless",
    "farad",
    "gram",
    "gray",
    "henry",
    "hertz",
    "item",
    "joule",
    "katal",
    "kelvin",
    "kilogram",
    "liter",
    "litre",
    "lumen",
    "lux",
    "meter",
    "metre",
    "mole",
    "newton",
    "ohm",
    "pascal",
    "radian",
    "second",
    "siemens",
    "sievert",
    "steradian",
    "tesla",
    "volt",
    "watt",
    "weber",
})


class V21ReactionDict(TypedDict, total=False):
    reactants: list[tuple[str, int]]
    products: list[tuple[str, int]]
    kinetic_spec: dict[str, Any]
    declared_modifiers: list[str]
    modifiers: list[str]
    reversible: bool
    shared_param_group: str | None
    rpm_key: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]
    rp_key: tuple[tuple[str, ...], tuple[str, ...]]
    rate: float
    rate_rev: float
    transport_provenance: dict[str, Any]


# ---------------------------------------------------------------------------
# 1. Stoichiometry, Term-List & Exporter-Policy Normalization Helpers
# ---------------------------------------------------------------------------

def _parse_sp_int_list(
    raw_items: Any,
    allowed_set: set[str],
    *,
    max_distinct: int = 2,
    allowed_ints: tuple[int, ...] = (1, 2),
    field_label: str = "participants",
) -> tuple[list[tuple[str, int]] | None, str]:
    """
    Parses flexible participant/term lists (`["S0"]`, `["S0", "S0"]`, `[("S0", 2)]`,
    `[{"species": "S0", "stoich": 2}]`, `[{"species": "S0", "exp": 2}]`) into canonical
    sorted `list[tuple[str, int]]`.
    """
    if not isinstance(raw_items, (list, tuple)):
        return None, f"{field_label}_must_be_list"
    acc: dict[str, int] = {}
    for item in raw_items:
        if isinstance(item, str):
            sp, mult = item.strip(), 1
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            sp_raw, mult_raw = item[0], item[1]
            if not isinstance(sp_raw, str):
                return None, f"invalid_species_in_{field_label}"
            sp = sp_raw.strip()
            if isinstance(mult_raw, bool):
                return None, f"invalid_multiplicity_in_{field_label}"
            try:
                f_val = float(mult_raw)
            except Exception:
                return None, f"non_numeric_multiplicity_in_{field_label}"
            if not math.isfinite(f_val) or abs(f_val - round(f_val)) > 1e-9:
                return None, f"non_integer_multiplicity_in_{field_label}"
            mult = int(round(f_val))
        elif isinstance(item, dict):
            sp_raw = item.get("species", item.get("var", item.get("id")))
            mult_raw = item.get("stoich", item.get("stoichiometry", item.get("exp", item.get("exponent", 1))))
            if not isinstance(sp_raw, str):
                return None, f"invalid_species_dict_in_{field_label}"
            sp = sp_raw.strip()
            if isinstance(mult_raw, bool):
                return None, f"invalid_multiplicity_in_{field_label}"
            try:
                f_val = float(mult_raw)
            except Exception:
                return None, f"non_numeric_multiplicity_in_{field_label}"
            if not math.isfinite(f_val) or abs(f_val - round(f_val)) > 1e-9:
                return None, f"non_integer_multiplicity_in_{field_label}"
            mult = int(round(f_val))
        else:
            return None, f"invalid_entry_in_{field_label}"

        if not sp or sp not in allowed_set:
            return None, f"unknown_or_disallowed_species:{sp}"
        if mult not in allowed_ints:
            return None, f"multiplicity_out_of_range:{sp}:{mult}"
        acc[sp] = acc.get(sp, 0) + mult
        if acc[sp] not in allowed_ints:
            return None, f"aggregated_multiplicity_out_of_range:{sp}:{acc[sp]}"

    if len(acc) > max_distinct:
        return None, f"{field_label}_arity_exceeds_cap:{len(acc)}>{max_distinct}"
    return sorted(acc.items(), key=lambda kv: kv[0]), "ok"


def _as_stoich_pairs(items: Sequence[Any]) -> list[tuple[str, int]]:
    """Coerces either `['S0']` or `[('S0', 2)]` into sorted `list[tuple[str, int]]`."""
    acc: dict[str, int] = {}
    for item in items:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            sp, st = str(item[0]), int(round(float(item[1])))
        elif isinstance(item, dict):
            sp = str(item.get("species", item.get("id", "")))
            st = int(round(float(item.get("stoich", item.get("stoichiometry", 1)))))
        else:
            sp, st = str(item), 1
        acc[sp] = acc.get(sp, 0) + st
    return sorted(acc.items(), key=lambda kv: kv[0])


def extract_v21_kinetic_species(kinetic_spec: dict[str, Any]) -> set[str]:
    """Returns the exact set of SBML species symbols referenced by `kinetic_spec`."""
    kind = str(kinetic_spec.get("kind", "mass_action"))
    used: set[str] = set()
    if kind == "mass_action":
        for sp, _ in kinetic_spec.get("kinetic_terms", []):
            used.add(str(sp))
    elif kind == "reversible_mass_action":
        for sp, _ in kinetic_spec.get("fwd_terms", []):
            used.add(str(sp))
        for sp, _ in kinetic_spec.get("rev_terms", []):
            used.add(str(sp))
    elif kind == "mm":
        for sp, _ in kinetic_spec.get("num_terms", []):
            used.add(str(sp))
        if kinetic_spec.get("denom_var"):
            used.add(str(kinetic_spec["denom_var"]))
    elif kind in ("hill_act", "hill_rep", "saturating_auto"):
        for sp, _ in kinetic_spec.get("base_terms", []):
            used.add(str(sp))
        if kinetic_spec.get("var"):
            used.add(str(kinetic_spec["var"]))
    elif kind in ("inhib_conv", "hill_mod_conv"):
        for sp, _ in kinetic_spec.get("base_terms", []):
            used.add(str(sp))
        if kinetic_spec.get("r0"):
            used.add(str(kinetic_spec["r0"]))
        if kinetic_spec.get("mod_var"):
            used.add(str(kinetic_spec["mod_var"]))
    return used


def _resolve_declared_modifiers(
    raw_declared: Sequence[str],
    reactants: Sequence[tuple[str, int]],
    products: Sequence[tuple[str, int]],
    kinetic_species: set[str],
    exporter_policy: str,
) -> tuple[list[str] | None, str]:
    if exporter_policy not in V21_SUPPORTED_EXPORTER_POLICIES:
        return None, f"unsupported_exporter_policy:{exporter_policy}"
    participant_sp = {sp for sp, _ in reactants} | {sp for sp, _ in products}
    external_kin_sp = kinetic_species - participant_sp

    # Anti-gaming check: every explicitly declared modifier MUST appear in kinetic_spec!
    cleaned_raw: set[str] = set()
    for m in raw_declared:
        if not isinstance(m, str) or not m.strip():
            return None, "invalid_modifier_entry"
        ms = m.strip()
        if ms not in kinetic_species:
            return None, f"unused_declared_modifier:{ms}"
        cleaned_raw.add(ms)

    if exporter_policy == "minimal_external":
        final_mods = sorted(external_kin_sp)
    elif exporter_policy == "include_kinetic_participants":
        final_mods = sorted(kinetic_species)
    else:  # "preserve"
        final_mods = sorted(cleaned_raw | external_kin_sp)
    return final_mods, "ok"


def apply_v21_exporter_policy(
    rx: dict[str, Any],
    exporter_policy: str = "preserve",
) -> dict[str, Any]:
    """
    Returns a declaration-updated shallow/deep copy of normalized `rx` under `exporter_policy`
    while leaving `reactants`, `products`, `kinetic_spec`, and fitted rates 100% invariant.
    """
    if exporter_policy not in V21_SUPPORTED_EXPORTER_POLICIES:
        raise ValueError(f"Unsupported exporter_policy: {exporter_policy}")
    out = copy.deepcopy(rx)
    reactants = _as_stoich_pairs(out.get("reactants", []))
    products = _as_stoich_pairs(out.get("products", []))
    kspec = out["kinetic_spec"]
    kin_sp = extract_v21_kinetic_species(kspec)
    cur_decl = out.get("declared_modifiers")
    if cur_decl is None:
        cur_decl = out.get("modifiers", [])
    # Filter cur_decl to kin_sp before applying policy
    valid_decl = [str(m) for m in cur_decl if str(m) in kin_sp]
    mods, status = _resolve_declared_modifiers(valid_decl, reactants, products, kin_sp, exporter_policy)
    if mods is None:
        raise ValueError(f"Failed to apply exporter_policy={exporter_policy}: {status}")
    out["reactants"] = reactants
    out["products"] = products
    out["declared_modifiers"] = mods
    out["modifiers"] = list(mods)
    r_tup = tuple(sp for sp, _ in reactants)
    p_tup = tuple(sp for sp, _ in products)
    out["rp_key"] = (r_tup, p_tup)
    out["rpm_key"] = (r_tup, p_tup, tuple(mods))
    return out


# ---------------------------------------------------------------------------
# 2. Normalization & Canonical Executable Keys
# ---------------------------------------------------------------------------

def normalize_v21_reaction_spec(
    raw_rx: dict[str, Any],
    allowed_species: Sequence[str] | set[str],
    pure_species: Sequence[str] | set[str],
    boundary_species: Sequence[str] | set[str],
    sp_meds: dict[str, float] | None,
    existing_rpm: set[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] | None,
    exporter_policy: str = "preserve",
) -> tuple[dict[str, Any] | None, str]:
    """
    Validates & normalizes a proposed or donor-instantiated reaction dict into a decoupled
    3-layer `V21ReactionDict`.
    """
    if not isinstance(raw_rx, dict):
        return None, "reaction_not_dict"
    if exporter_policy not in V21_SUPPORTED_EXPORTER_POLICIES:
        return None, f"unsupported_exporter_policy:{exporter_policy}"

    pure_set = {str(s) for s in pure_species}
    boundary_set = {str(s) for s in boundary_species}
    allowed_set = ({str(s) for s in allowed_species} | boundary_set) if allowed_species else (pure_set | boundary_set)
    # Every allowed species must belong to pure_set U boundary_set if pure/boundary provided
    if pure_set or boundary_set:
        allowed_set = allowed_set & (pure_set | boundary_set) if allowed_species else (pure_set | boundary_set)

    med_map = dict(sp_meds or {})

    def _med(sp: str) -> float:
        return max(float(med_map.get(sp, 1.0)), 1e-3)

    reactants, r_status = _parse_sp_int_list(
        raw_rx.get("reactants", []),
        allowed_set,
        max_distinct=2,
        allowed_ints=(1, 2),
        field_label="reactants",
    )
    if reactants is None:
        return None, r_status

    products, p_status = _parse_sp_int_list(
        raw_rx.get("products", []),
        allowed_set,
        max_distinct=2,
        allowed_ints=(1, 2),
        field_label="products",
    )
    if products is None:
        return None, p_status

    # Require nonzero net stoichiometry on at least ONE pure_reaction_species (rejects inert boundary-only reactions!)
    r_map = dict(reactants)
    p_map = dict(products)
    has_pure_net_change = any((p_map.get(sp, 0) - r_map.get(sp, 0)) != 0 for sp in pure_set)
    if not has_pure_net_change:
        return None, "zero_pure_net_stoichiometry"

    raw_decl_src = raw_rx["declared_modifiers"] if ("declared_modifiers" in raw_rx and raw_rx["declared_modifiers"] is not None) else raw_rx.get("modifiers", [])
    if not isinstance(raw_decl_src, (list, tuple)):
        return None, "declared_modifiers_must_be_list"
    raw_decl: list[str] = []
    for m in raw_decl_src:
        if not isinstance(m, str) or not m.strip():
            return None, "invalid_modifier_species"
        ms = m.strip()
        if ms not in allowed_set:
            return None, f"unknown_or_disallowed_species:{ms}"
        if ms not in raw_decl:
            raw_decl.append(ms)
    if len(raw_decl) > 4:
        return None, "modifier_arity_exceeds_cap"

    in_kspec = raw_rx.get("kinetic_spec") if isinstance(raw_rx.get("kinetic_spec"), dict) else {}
    kind = str(in_kspec.get("kind") or raw_rx.get("kinetic_kind") or raw_rx.get("kind") or "").strip()
    if not kind:
        kind = "reversible_mass_action" if bool(raw_rx.get("reversible", False)) else "mass_action"
    if kind not in V21_SUPPORTED_KINETIC_KINDS:
        return None, f"unsupported_kinetic_kind:{kind}"

    raw_mult = in_kspec.get("km_mult", raw_rx.get("km_mult", 1.0))
    try:
        km_mult = float(raw_mult)
    except Exception:
        return None, "non_numeric_km_mult"
    if not math.isfinite(km_mult) or km_mult <= 0.0:
        return None, "non_positive_km_mult"
    km_mult = float(min(max(km_mult, 0.05), 20.0))

    react_sp_set = {sp for sp, _ in reactants}
    prod_sp_set = {sp for sp, _ in products}
    participant_sp_set = react_sp_set | prod_sp_set
    ext_raw_mods = [m for m in raw_decl if m not in participant_sp_set]
    non_react_raw_mods = [m for m in raw_decl if m not in react_sp_set]

    kspec: dict[str, Any]
    if kind == "mass_action":
        if "kinetic_terms" in in_kspec or "kinetic_terms" in raw_rx:
            raw_kt = in_kspec["kinetic_terms"] if "kinetic_terms" in in_kspec else raw_rx["kinetic_terms"]
            kt, kt_st = _parse_sp_int_list(raw_kt, allowed_set, max_distinct=3, allowed_ints=(1, 2), field_label="kinetic_terms")
            if kt is None:
                return None, kt_st
        else:
            # Default mass-action kinetics: reactants w/ stoichiometric exponents + external non-reactant modifiers w/ exp 1.
            # Participant-modifier overlap on a reactant NEVER silently doubles its exponent!
            default_kt = list(reactants) + [(m, 1) for m in non_react_raw_mods]
            kt, kt_st = _parse_sp_int_list(default_kt, allowed_set, max_distinct=3, allowed_ints=(1, 2), field_label="kinetic_terms")
            if kt is None:
                return None, kt_st
        kspec = {"kind": "mass_action", "kinetic_terms": kt}

    elif kind == "reversible_mass_action":
        if "fwd_terms" in in_kspec or "fwd_terms" in raw_rx:
            raw_ft = in_kspec["fwd_terms"] if "fwd_terms" in in_kspec else raw_rx["fwd_terms"]
            ft, ft_st = _parse_sp_int_list(raw_ft, allowed_set, max_distinct=3, allowed_ints=(1, 2), field_label="fwd_terms")
            if ft is None:
                return None, ft_st
        else:
            ft = list(reactants)
        if "rev_terms" in in_kspec or "rev_terms" in raw_rx:
            raw_rt = in_kspec["rev_terms"] if "rev_terms" in in_kspec else raw_rx["rev_terms"]
            rt, rt_st = _parse_sp_int_list(raw_rt, allowed_set, max_distinct=3, allowed_ints=(1, 2), field_label="rev_terms")
            if rt is None:
                return None, rt_st
        else:
            rt = list(products)
        if ft == rt:
            return None, "collinear_reversible_terms"
        kspec = {
            "kind": "reversible_mass_action",
            "fwd_terms": ft,
            "rev_terms": rt,
        }

    elif kind == "mm":
        if "num_terms" in in_kspec or "num_terms" in raw_rx:
            raw_nt = in_kspec["num_terms"] if "num_terms" in in_kspec else raw_rx["num_terms"]
            nt, nt_st = _parse_sp_int_list(raw_nt, allowed_set, max_distinct=3, allowed_ints=(1, 2), field_label="num_terms")
            if nt is None:
                return None, nt_st
        elif "num_vars" in in_kspec or "num_vars" in raw_rx:
            raw_nv = in_kspec["num_vars"] if "num_vars" in in_kspec else raw_rx["num_vars"]
            nt, nt_st = _parse_sp_int_list(raw_nv, allowed_set, max_distinct=3, allowed_ints=(1, 2), field_label="num_terms")
            if nt is None:
                return None, nt_st
        else:
            default_nt = list(reactants) + [(m, 1) for m in non_react_raw_mods]
            if not default_nt:
                return None, "mm_requires_num_terms_or_reactant"
            nt, nt_st = _parse_sp_int_list(default_nt, allowed_set, max_distinct=3, allowed_ints=(1, 2), field_label="num_terms")
            if nt is None:
                return None, nt_st
        denom_raw = in_kspec.get("denom_var", raw_rx.get("denom_var", raw_rx.get("km_var")))
        if denom_raw is None:
            if nt:
                denom_var = nt[0][0]
            elif reactants:
                denom_var = reactants[0][0]
            else:
                return None, "mm_requires_denom_var"
        else:
            denom_var = str(denom_raw).strip()
        if denom_var not in allowed_set:
            return None, f"unknown_or_disallowed_species:{denom_var}"
        kspec = {
            "kind": "mm",
            "num_terms": nt,
            "denom_var": denom_var,
            "km_mult": km_mult,
            "km": _med(denom_var) * km_mult,
        }

    elif kind in ("hill_act", "hill_rep", "saturating_auto"):
        if "base_terms" in in_kspec or "base_terms" in raw_rx:
            raw_bt = in_kspec["base_terms"] if "base_terms" in in_kspec else raw_rx["base_terms"]
            bt, bt_st = _parse_sp_int_list(raw_bt, allowed_set, max_distinct=2, allowed_ints=(1, 2), field_label="base_terms")
            if bt is None:
                return None, bt_st
        else:
            bt = []
        var_raw = in_kspec.get("var", raw_rx.get("var"))
        if var_raw is None:
            if len(ext_raw_mods) == 1:
                var = ext_raw_mods[0]
            elif len(raw_decl) == 1:
                var = raw_decl[0]
            elif len(reactants) == 1:
                var = reactants[0][0]
            elif kind == "saturating_auto" and len(products) == 1 and len(reactants) == 0:
                var = products[0][0]
            else:
                return None, f"{kind}_requires_var"
        else:
            var = str(var_raw).strip()
        if var not in allowed_set:
            return None, f"unknown_or_disallowed_species:{var}"
        if kind == "saturating_auto":
            kspec = {
                "kind": "saturating_auto",
                "base_terms": bt,
                "var": var,
                "km_mult": km_mult,
                "km": _med(var) * km_mult,
            }
        else:
            kspec = {
                "kind": kind,
                "base_terms": bt,
                "var": var,
                "km_mult": km_mult,
                "km2": (_med(var) * km_mult) ** 2,
            }

    elif kind in ("inhib_conv", "hill_mod_conv"):
        if "base_terms" in in_kspec or "base_terms" in raw_rx:
            raw_bt = in_kspec["base_terms"] if "base_terms" in in_kspec else raw_rx["base_terms"]
            bt, bt_st = _parse_sp_int_list(raw_bt, allowed_set, max_distinct=2, allowed_ints=(1, 2), field_label="base_terms")
            if bt is None:
                return None, bt_st
        elif "r0" in in_kspec or "r0" in raw_rx:
            r0_val = str(in_kspec.get("r0", raw_rx.get("r0"))).strip()
            if r0_val not in allowed_set:
                return None, f"unknown_or_disallowed_species:{r0_val}"
            bt = [(r0_val, 1)]
        elif len(reactants) >= 1:
            bt = list(reactants)
        else:
            return None, f"{kind}_requires_base_terms_or_reactant"
        if not bt:
            return None, f"{kind}_requires_nonempty_base_terms"

        mod_raw = in_kspec.get("mod_var", raw_rx.get("mod_var"))
        if mod_raw is None:
            if len(ext_raw_mods) == 1:
                mod_var = ext_raw_mods[0]
            elif len(non_react_raw_mods) == 1:
                mod_var = non_react_raw_mods[0]
            elif len(raw_decl) == 1:
                mod_var = raw_decl[0]
            else:
                return None, f"{kind}_requires_mod_var"
        else:
            mod_var = str(mod_raw).strip()
        if mod_var not in allowed_set:
            return None, f"unknown_or_disallowed_species:{mod_var}"

        if kind == "inhib_conv":
            kspec = {
                "kind": "inhib_conv",
                "base_terms": bt,
                "mod_var": mod_var,
                "km_mult": km_mult,
                "km": _med(mod_var) * km_mult,
            }
        else:
            kspec = {
                "kind": "hill_mod_conv",
                "base_terms": bt,
                "mod_var": mod_var,
                "km_mult": km_mult,
                "km2": (_med(mod_var) * km_mult) ** 2,
            }
        if len(bt) == 1 and bt[0][1] == 1:
            kspec["r0"] = bt[0][0]
    else:
        return None, f"unhandled_kinetic_kind:{kind}"

    kin_species = extract_v21_kinetic_species(kspec)
    declared_mods, mod_status = _resolve_declared_modifiers(
        raw_decl,
        reactants,
        products,
        kin_species,
        exporter_policy,
    )
    if declared_mods is None:
        return None, mod_status
    if len(declared_mods) > 4:
        return None, "modifier_arity_exceeds_cap"

    r_tup = tuple(sp for sp, _ in reactants)
    p_tup = tuple(sp for sp, _ in products)
    rpm_key = (r_tup, p_tup, tuple(declared_mods))
    if existing_rpm and rpm_key in existing_rpm:
        return None, "already_in_partial_scaffold"

    raw_grp = raw_rx.get("shared_param_group")
    if raw_grp is None or (isinstance(raw_grp, str) and raw_grp.strip() == ""):
        shared_grp: str | None = None
    elif not isinstance(raw_grp, str):
        return None, "invalid_shared_param_group"
    else:
        grp_s = raw_grp.strip()
        if not _SHARED_PARAM_GROUP_RE.match(grp_s):
            return None, "invalid_shared_param_group"
        shared_grp = grp_s

    is_rev = (kind == "reversible_mass_action")
    norm_rx: dict[str, Any] = {
        "reactants": reactants,
        "products": products,
        "kinetic_spec": kspec,
        "declared_modifiers": declared_mods,
        "modifiers": list(declared_mods),
        "reversible": is_rev,
        "shared_param_group": shared_grp,
        "rp_key": (r_tup, p_tup),
        "rpm_key": rpm_key,
    }
    rate = raw_rx.get("rate", raw_rx.get("fitted_rate"))
    if rate is not None:
        try:
            rv = float(rate)
            if math.isfinite(rv) and rv >= 0.0:
                norm_rx["rate"] = rv
        except Exception:
            pass
    rate_rev = raw_rx.get("rate_rev", raw_rx.get("fitted_rate_rev"))
    if is_rev and rate_rev is not None:
        try:
            rrv = float(rate_rev)
            if math.isfinite(rrv) and rrv >= 0.0:
                norm_rx["rate_rev"] = rrv
        except Exception:
            pass
    if isinstance(raw_rx.get("transport_provenance"), dict):
        norm_rx["transport_provenance"] = copy.deepcopy(raw_rx["transport_provenance"])
    return norm_rx, "ok"


def _canonical_kinetic_key_tuple(kspec: dict[str, Any]) -> tuple:
    kind = str(kspec.get("kind", "mass_action"))
    if kind == "mass_action":
        terms = tuple((str(s), int(e)) for s, e in _as_stoich_pairs(kspec.get("kinetic_terms", [])))
        return ("mass_action", terms)
    if kind == "reversible_mass_action":
        ft = tuple((str(s), int(e)) for s, e in _as_stoich_pairs(kspec.get("fwd_terms", [])))
        rt = tuple((str(s), int(e)) for s, e in _as_stoich_pairs(kspec.get("rev_terms", [])))
        return ("reversible_mass_action", ft, rt)
    mult = round(float(kspec.get("km_mult", 1.0)), 4)
    if kind == "mm":
        nt = tuple((str(s), int(e)) for s, e in _as_stoich_pairs(kspec.get("num_terms", kspec.get("num_vars", []))))
        return ("mm", nt, str(kspec["denom_var"]), mult)
    if kind in ("hill_act", "hill_rep", "saturating_auto"):
        bt = tuple((str(s), int(e)) for s, e in _as_stoich_pairs(kspec.get("base_terms", [])))
        return (kind, bt, str(kspec["var"]), mult)
    if kind in ("inhib_conv", "hill_mod_conv"):
        raw_bt = kspec.get("base_terms")
        if raw_bt is None and kspec.get("r0"):
            raw_bt = [(str(kspec["r0"]), 1)]
        bt = tuple((str(s), int(e)) for s, e in _as_stoich_pairs(raw_bt or []))
        return (kind, bt, str(kspec["mod_var"]), mult)
    raise ValueError(f"Unsupported kinetic_spec kind in key builder: {kind}")


def make_v21_reaction_kinetic_key(rx: dict[str, Any]) -> tuple:
    """
    Declaration-independent executable ODE identity (stoichiometry w/ multiplicity + canonical
    kinetic expression + reversible flag + shared_param_group), excluding `<listOfModifiers>`.
    """
    r_stoich = tuple(_as_stoich_pairs(rx.get("reactants", [])))
    p_stoich = tuple(_as_stoich_pairs(rx.get("products", [])))
    kspec = rx.get("kinetic_spec") or {"kind": rx.get("kinetic_kind", "mass_action")}
    k_tup = _canonical_kinetic_key_tuple(kspec)
    is_rev = bool(rx.get("reversible", kspec.get("kind") == "reversible_mass_action"))
    grp = rx.get("shared_param_group")
    grp_tup = (True, str(grp)) if grp else (False, "")
    return (r_stoich, p_stoich, k_tup, is_rev, grp_tup)


def make_v21_reaction_exec_key(rx: dict[str, Any]) -> tuple:
    """
    Full canonical v2.1 reaction executable & declaration key:
    `(stoich_reactants, stoich_products, kinetic_ast_tuple, reversible, shared_param_group, declared_modifiers)`.
    """
    kin_key = make_v21_reaction_kinetic_key(rx)
    decl_src = rx.get("declared_modifiers")
    if decl_src is None:
        decl_src = rx.get("modifiers", [])
    decl_tup = tuple(sorted({str(m) for m in decl_src}))
    return (*kin_key, decl_tup)


def make_v21_bundle_exec_key(rxns: Sequence[dict[str, Any]]) -> tuple:
    """Order-independent canonical bundle executable key across a sequence of v2.1 reactions."""
    return tuple(sorted(make_v21_reaction_exec_key(r) for r in rxns))


def v21_bundle_exec_hash(rxns: Sequence[dict[str, Any]]) -> str:
    """Deterministic SHA-256 hex digest of `make_v21_bundle_exec_key(rxns)`."""
    bkey = make_v21_bundle_exec_key(rxns)
    return hashlib.sha256(json.dumps(bkey).encode("utf-8")).hexdigest()


def serialize_v21_reaction_for_prompt(rx: dict[str, Any]) -> dict[str, Any]:
    """Compact schema-clean JSON representation of a v2.1 reaction for prompts and receipts."""
    kspec = rx.get("kinetic_spec") or {"kind": "mass_action", "kinetic_terms": []}
    kind = str(kspec.get("kind", "mass_action"))
    decl = rx.get("declared_modifiers")
    if decl is None:
        decl = rx.get("modifiers", [])
    clean_kspec: dict[str, Any] = {"kind": kind}
    if kind == "mass_action":
        clean_kspec["kinetic_terms"] = [[s, int(e)] for s, e in _as_stoich_pairs(kspec.get("kinetic_terms", []))]
    elif kind == "reversible_mass_action":
        clean_kspec["fwd_terms"] = [[s, int(e)] for s, e in _as_stoich_pairs(kspec.get("fwd_terms", []))]
        clean_kspec["rev_terms"] = [[s, int(e)] for s, e in _as_stoich_pairs(kspec.get("rev_terms", []))]
    elif kind == "mm":
        clean_kspec["num_terms"] = [[s, int(e)] for s, e in _as_stoich_pairs(kspec.get("num_terms", []))]
        clean_kspec["denom_var"] = str(kspec["denom_var"])
        clean_kspec["km_mult"] = float(kspec.get("km_mult", 1.0))
    elif kind in ("hill_act", "hill_rep", "saturating_auto"):
        bt = _as_stoich_pairs(kspec.get("base_terms", []))
        if bt:
            clean_kspec["base_terms"] = [[s, int(e)] for s, e in bt]
        clean_kspec["var"] = str(kspec["var"])
        clean_kspec["km_mult"] = float(kspec.get("km_mult", 1.0))
    elif kind in ("inhib_conv", "hill_mod_conv"):
        clean_kspec["base_terms"] = [[s, int(e)] for s, e in _as_stoich_pairs(kspec.get("base_terms", []))]
        clean_kspec["mod_var"] = str(kspec["mod_var"])
        clean_kspec["km_mult"] = float(kspec.get("km_mult", 1.0))

    out: dict[str, Any] = {
        "reactants": [[s, int(st)] for s, st in _as_stoich_pairs(rx.get("reactants", []))],
        "products": [[s, int(st)] for s, st in _as_stoich_pairs(rx.get("products", []))],
        "kinetic_spec": clean_kspec,
        "declared_modifiers": sorted({str(m) for m in decl}),
        "reversible": bool(rx.get("reversible", kind == "reversible_mass_action")),
    }
    if rx.get("shared_param_group"):
        out["shared_param_group"] = str(rx["shared_param_group"])
    if "rate" in rx and rx["rate"] is not None:
        out["fitted_rate"] = float(rx["rate"])
    if out["reversible"] and "rate_rev" in rx and rx["rate_rev"] is not None:
        out["fitted_rate_rev"] = float(rx["rate_rev"])
    if isinstance(rx.get("transport_provenance"), dict):
        pv = rx["transport_provenance"]
        out["motif_hash"] = pv.get("motif_hash", pv.get("template_hash"))
    return out


# ---------------------------------------------------------------------------
# 3. Kinetic Evaluation & Direct AST_NAME SBML Compilation
# ---------------------------------------------------------------------------

def _eval_term_product(
    terms: Sequence[tuple[str, int]],
    X_all: np.ndarray,
    sp_to_idx: dict[str, int],
) -> np.ndarray:
    v = np.ones(X_all.shape[0], dtype=np.float64)
    for sp, exp in terms:
        x_col = np.maximum(X_all[:, sp_to_idx[sp]], 0.0)
        e_i = int(exp)
        if e_i == 1:
            v = v * x_col
        elif e_i == 2:
            v = v * (x_col * x_col)
        else:
            v = v * (x_col ** e_i)
    return v


def eval_v21_kinetic_terms(
    rx: dict[str, Any],
    X_all: np.ndarray,
    sp_to_idx: dict[str, int],
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Evaluates unit-rate kinetic basis vector(s) `(fwd_rate_vec, rev_rate_vec_or_None)` over `X_all`
    (shape `[M, N_species]`, where `sp_to_idx` indexes both floating AND boundary species).
    """
    kspec = rx.get("kinetic_spec") or {"kind": "mass_action", "kinetic_terms": _as_stoich_pairs(rx.get("reactants", []))}
    kind = str(kspec["kind"])
    if kind == "mass_action":
        kt = _as_stoich_pairs(kspec.get("kinetic_terms", rx.get("reactants", [])))
        return _eval_term_product(kt, X_all, sp_to_idx), None
    if kind == "reversible_mass_action":
        ft = _as_stoich_pairs(kspec.get("fwd_terms", rx.get("reactants", [])))
        rt = _as_stoich_pairs(kspec.get("rev_terms", rx.get("products", [])))
        return _eval_term_product(ft, X_all, sp_to_idx), _eval_term_product(rt, X_all, sp_to_idx)
    if kind == "mm":
        nt = _as_stoich_pairs(kspec.get("num_terms", kspec.get("num_vars", [])))
        num = _eval_term_product(nt, X_all, sp_to_idx)
        xd = np.maximum(X_all[:, sp_to_idx[kspec["denom_var"]]], 0.0)
        return num / (float(kspec["km"]) + xd), None
    if kind == "hill_act":
        bt = _as_stoich_pairs(kspec.get("base_terms", []))
        base = _eval_term_product(bt, X_all, sp_to_idx)
        xv = np.maximum(X_all[:, sp_to_idx[kspec["var"]]], 0.0)
        xv2 = xv * xv
        return (base * xv2) / (float(kspec["km2"]) + xv2), None
    if kind == "hill_rep":
        bt = _as_stoich_pairs(kspec.get("base_terms", []))
        base = _eval_term_product(bt, X_all, sp_to_idx)
        xv = np.maximum(X_all[:, sp_to_idx[kspec["var"]]], 0.0)
        xv2 = xv * xv
        return base / (float(kspec["km2"]) + xv2), None
    if kind == "inhib_conv":
        raw_bt = kspec.get("base_terms")
        if raw_bt is None and kspec.get("r0"):
            raw_bt = [(str(kspec["r0"]), 1)]
        bt = _as_stoich_pairs(raw_bt or [])
        base = _eval_term_product(bt, X_all, sp_to_idx)
        xm = np.maximum(X_all[:, sp_to_idx[kspec["mod_var"]]], 0.0)
        return base / (float(kspec["km"]) + xm), None
    if kind == "hill_mod_conv":
        raw_bt = kspec.get("base_terms")
        if raw_bt is None and kspec.get("r0"):
            raw_bt = [(str(kspec["r0"]), 1)]
        bt = _as_stoich_pairs(raw_bt or [])
        base = _eval_term_product(bt, X_all, sp_to_idx)
        xm = np.maximum(X_all[:, sp_to_idx[kspec["mod_var"]]], 0.0)
        xm2 = xm * xm
        return (base * xm2) / (float(kspec["km2"]) + xm2), None
    if kind == "saturating_auto":
        bt = _as_stoich_pairs(kspec.get("base_terms", []))
        base = _eval_term_product(bt, X_all, sp_to_idx)
        xv = np.maximum(X_all[:, sp_to_idx[kspec["var"]]], 0.0)
        return (base * xv) / (float(kspec["km"]) + xv), None
    raise ValueError(f"Unknown v2.1 kinetic_spec kind: {kind}")


def _ast_term_node(sp: str, exp: int) -> libsbml.ASTNode:
    e_i = int(exp)
    if e_i == 1:
        return _ast_name(sp)
    if e_i == 2:
        return _ast_pow2(sp)
    pw = libsbml.ASTNode(libsbml.AST_POWER)
    _check_sbml_ok(pw.addChild(_ast_name(sp)), "AST.pow.child0")
    ne = libsbml.ASTNode(libsbml.AST_INTEGER)
    _check_sbml_ok(ne.setValue(e_i), f"AST.int.setValue({e_i})")
    _check_sbml_ok(pw.addChild(ne), "AST.pow.child1")
    return pw


def _build_v21_kinetic_ast(
    pid_fwd: str,
    pid_rev: str | None,
    rx: dict[str, Any],
) -> libsbml.ASTNode:
    """Builds exact SBML MathML AST directly from `AST_NAME` nodes (never `parseL3Formula`)."""
    kspec = rx["kinetic_spec"]
    kind = str(kspec["kind"])

    if kind == "mass_action":
        kt = _as_stoich_pairs(kspec.get("kinetic_terms", []))
        nodes = [_ast_name(pid_fwd)] + [_ast_term_node(sp, exp) for sp, exp in kt]
        return _ast_prod(nodes)

    if kind == "reversible_mass_action":
        ft = _as_stoich_pairs(kspec.get("fwd_terms", []))
        rt = _as_stoich_pairs(kspec.get("rev_terms", []))
        fwd_node = _ast_prod([_ast_name(pid_fwd)] + [_ast_term_node(sp, exp) for sp, exp in ft])
        if pid_rev is None:
            return fwd_node
        rev_node = _ast_prod([_ast_name(pid_rev)] + [_ast_term_node(sp, exp) for sp, exp in rt])
        minus = libsbml.ASTNode(libsbml.AST_MINUS)
        _check_sbml_ok(minus.addChild(fwd_node), "AST.rev.minus0")
        _check_sbml_ok(minus.addChild(rev_node), "AST.rev.minus1")
        return minus

    if kind == "mm":
        nt = _as_stoich_pairs(kspec.get("num_terms", []))
        num = _ast_prod([_ast_name(pid_fwd)] + [_ast_term_node(sp, exp) for sp, exp in nt])
        den = libsbml.ASTNode(libsbml.AST_PLUS)
        _check_sbml_ok(den.addChild(_ast_num(float(kspec["km"]))), "AST.mm.den0")
        _check_sbml_ok(den.addChild(_ast_name(str(kspec["denom_var"]))), "AST.mm.den1")
        div = libsbml.ASTNode(libsbml.AST_DIVIDE)
        _check_sbml_ok(div.addChild(num), "AST.mm.div0")
        _check_sbml_ok(div.addChild(den), "AST.mm.div1")
        return div

    if kind == "hill_act":
        bt = _as_stoich_pairs(kspec.get("base_terms", []))
        num_nodes = [_ast_name(pid_fwd)] + [_ast_term_node(sp, exp) for sp, exp in bt] + [_ast_pow2(str(kspec["var"]))]
        num = _ast_prod(num_nodes)
        den = libsbml.ASTNode(libsbml.AST_PLUS)
        _check_sbml_ok(den.addChild(_ast_num(float(kspec["km2"]))), "AST.hact.den0")
        _check_sbml_ok(den.addChild(_ast_pow2(str(kspec["var"]))), "AST.hact.den1")
        div = libsbml.ASTNode(libsbml.AST_DIVIDE)
        _check_sbml_ok(div.addChild(num), "AST.hact.div0")
        _check_sbml_ok(div.addChild(den), "AST.hact.div1")
        return div

    if kind == "hill_rep":
        bt = _as_stoich_pairs(kspec.get("base_terms", []))
        num = _ast_prod([_ast_name(pid_fwd)] + [_ast_term_node(sp, exp) for sp, exp in bt])
        den = libsbml.ASTNode(libsbml.AST_PLUS)
        _check_sbml_ok(den.addChild(_ast_num(float(kspec["km2"]))), "AST.hrep.den0")
        _check_sbml_ok(den.addChild(_ast_pow2(str(kspec["var"]))), "AST.hrep.den1")
        div = libsbml.ASTNode(libsbml.AST_DIVIDE)
        _check_sbml_ok(div.addChild(num), "AST.hrep.div0")
        _check_sbml_ok(div.addChild(den), "AST.hrep.div1")
        return div

    if kind == "inhib_conv":
        raw_bt = kspec.get("base_terms")
        if raw_bt is None and kspec.get("r0"):
            raw_bt = [(str(kspec["r0"]), 1)]
        bt = _as_stoich_pairs(raw_bt or [])
        num = _ast_prod([_ast_name(pid_fwd)] + [_ast_term_node(sp, exp) for sp, exp in bt])
        den = libsbml.ASTNode(libsbml.AST_PLUS)
        _check_sbml_ok(den.addChild(_ast_num(float(kspec["km"]))), "AST.ic.den0")
        _check_sbml_ok(den.addChild(_ast_name(str(kspec["mod_var"]))), "AST.ic.den1")
        div = libsbml.ASTNode(libsbml.AST_DIVIDE)
        _check_sbml_ok(div.addChild(num), "AST.ic.div0")
        _check_sbml_ok(div.addChild(den), "AST.ic.div1")
        return div

    if kind == "hill_mod_conv":
        raw_bt = kspec.get("base_terms")
        if raw_bt is None and kspec.get("r0"):
            raw_bt = [(str(kspec["r0"]), 1)]
        bt = _as_stoich_pairs(raw_bt or [])
        num_nodes = [_ast_name(pid_fwd)] + [_ast_term_node(sp, exp) for sp, exp in bt] + [_ast_pow2(str(kspec["mod_var"]))]
        num = _ast_prod(num_nodes)
        den = libsbml.ASTNode(libsbml.AST_PLUS)
        _check_sbml_ok(den.addChild(_ast_num(float(kspec["km2"]))), "AST.hmc.den0")
        _check_sbml_ok(den.addChild(_ast_pow2(str(kspec["mod_var"]))), "AST.hmc.den1")
        div = libsbml.ASTNode(libsbml.AST_DIVIDE)
        _check_sbml_ok(div.addChild(num), "AST.hmc.div0")
        _check_sbml_ok(div.addChild(den), "AST.hmc.div1")
        return div

    if kind == "saturating_auto":
        bt = _as_stoich_pairs(kspec.get("base_terms", []))
        num_nodes = [_ast_name(pid_fwd)] + [_ast_term_node(sp, exp) for sp, exp in bt] + [_ast_name(str(kspec["var"]))]
        num = _ast_prod(num_nodes)
        den = libsbml.ASTNode(libsbml.AST_PLUS)
        _check_sbml_ok(den.addChild(_ast_num(float(kspec["km"]))), "AST.sa.den0")
        _check_sbml_ok(den.addChild(_ast_name(str(kspec["var"]))), "AST.sa.den1")
        div = libsbml.ASTNode(libsbml.AST_DIVIDE)
        _check_sbml_ok(div.addChild(num), "AST.sa.div0")
        _check_sbml_ok(div.addChild(den), "AST.sa.div1")
        return div

    raise ValueError(f"Unsupported kinetic kind in AST compiler: {kind}")


def compile_v21_reactions_to_sbml(
    partial_xml: str,
    reactions: Sequence[dict[str, Any]],
    exporter_policy: str | None = None,
) -> tuple[str, list[str]]:
    """
    Compiles decoupled v2.1 reaction specs onto `partial_xml`:
      - Direct `AST_NAME` MathML construction (zero formula-parser symbol mangling).
      - Sets `reversible="true"` for `reversible_mass_action` with two nonnegative parameters.
      - Shares global `<parameter>` when `shared_param_group` matches across coupled reactions.
      - Deduplicates by `make_v21_reaction_exec_key`.
      - Enforces SBML §4.11.4 external-modifier declarations while preserving legal participant-modifier
        overlap (or applying `exporter_policy` when specified).
      - Checks all libSBML return codes.
    """
    doc = libsbml.readSBMLFromString(partial_xml)
    _validate_sbml_doc(doc)
    model = doc.getModel()
    level = int(doc.getLevel())
    version = int(doc.getVersion())
    used_ids = _collect_all_model_ids(model)
    added_param_ids: list[str] = []
    shared_group_to_pid: dict[str, tuple[str, float]] = {}

    def _fresh_id(prefix: str, idx: int) -> str:
        cand = f"{prefix}_{idx}"
        while cand in used_ids:
            cand += "_x"
        used_ids.add(cand)
        return cand

    seen_kinetic_keys: set[tuple] = set()
    for idx, raw_rx in enumerate(reactions):
        rx = apply_v21_exporter_policy(raw_rx, exporter_policy) if exporter_policy is not None else copy.deepcopy(raw_rx)
        reactants = _as_stoich_pairs(rx.get("reactants", []))
        products = _as_stoich_pairs(rx.get("products", []))
        kspec = rx.get("kinetic_spec") or {"kind": "mass_action", "kinetic_terms": list(reactants)}
        rx["reactants"] = reactants
        rx["products"] = products
        rx["kinetic_spec"] = kspec

        kind = str(kspec.get("kind", "mass_action"))
        is_rev_kind = (kind == "reversible_mass_action")

        rate_fwd = float(rx.get("rate", 0.0))
        rate_rev = float(rx.get("rate_rev", 0.0)) if is_rev_kind else 0.0
        fwd_ok = math.isfinite(rate_fwd) and rate_fwd > 1e-12
        rev_ok = is_rev_kind and math.isfinite(rate_rev) and rate_rev > 1e-12

        if not fwd_ok and not rev_ok:
            continue

        # If a reversible_mass_action spec was passed directly with only one active positive rate,
        # emit the active direction cleanly without an inert 0 * term!
        if is_rev_kind and not (fwd_ok and rev_ok):
            if fwd_ok:
                rx = copy.deepcopy(rx)
                rx["kinetic_spec"] = {"kind": "mass_action", "kinetic_terms": _as_stoich_pairs(kspec.get("fwd_terms", reactants))}
                rx["reversible"] = False
                rx.pop("rate_rev", None)
            else:
                rx = copy.deepcopy(rx)
                rx["reactants"] = products
                rx["products"] = reactants
                rx["kinetic_spec"] = {"kind": "mass_action", "kinetic_terms": _as_stoich_pairs(kspec.get("rev_terms", products))}
                rx["reversible"] = False
                rx["rate"] = rate_rev
                rx.pop("rate_rev", None)
                rx["shared_param_group"] = None
            reactants = rx["reactants"]
            products = rx["products"]
            kspec = rx["kinetic_spec"]
            kind = "mass_action"
            is_rev_kind = False
            rate_fwd = float(rx["rate"])
            rate_rev = 0.0

        kin_sp = extract_v21_kinetic_species(kspec)
        cur_decl = rx.get("declared_modifiers")
        if cur_decl is None:
            cur_decl = rx.get("modifiers", [])
        pol = exporter_policy if exporter_policy is not None else "preserve"
        valid_decl = [str(m) for m in cur_decl if str(m) in kin_sp]
        mods, mod_st = _resolve_declared_modifiers(valid_decl, reactants, products, kin_sp, pol)
        if mods is None:
            raise ValueError(f"Invalid modifier declaration in reaction {idx}: {mod_st}")
        rx["declared_modifiers"] = mods
        rx["modifiers"] = list(mods)

        # Deduplicate strictly on declaration-independent canonical kinetic identity so rewriting
        # `<listOfModifiers>` under any `exporter_policy` NEVER alters the compiled ODE system!
        kkey = make_v21_reaction_kinetic_key(rx)
        if kkey in seen_kinetic_keys:
            continue
        seen_kinetic_keys.add(kkey)

        grp = str(rx["shared_param_group"]).strip() if rx.get("shared_param_group") else ""
        if grp:
            if grp in shared_group_to_pid:
                pid_fwd, prev_val = shared_group_to_pid[grp]
                if abs(rate_fwd - prev_val) > 1e-6 * max(1.0, abs(rate_fwd), abs(prev_val)):
                    raise ValueError(
                        f"Inconsistent shared_param_group={grp!r} rates across reactions: {prev_val} vs {rate_fwd}"
                    )
            else:
                safe_g = re.sub(r"[^A-Za-z0-9_]", "_", grp)[:16] or "grp"
                pid_fwd = _fresh_id(f"k_v21_{safe_g}", idx)
                p_fwd = model.createParameter()
                _check_sbml_ok(p_fwd.setId(pid_fwd), f"param.setId({pid_fwd})")
                _check_sbml_ok(p_fwd.setValue(rate_fwd), f"param.setValue({pid_fwd})")
                _check_sbml_ok(p_fwd.setConstant(True), f"param.setConstant({pid_fwd})")
                shared_group_to_pid[grp] = (pid_fwd, rate_fwd)
                added_param_ids.append(pid_fwd)
        else:
            pid_fwd = _fresh_id("k_v21_f", idx)
            p_fwd = model.createParameter()
            _check_sbml_ok(p_fwd.setId(pid_fwd), f"param.setId({pid_fwd})")
            _check_sbml_ok(p_fwd.setValue(rate_fwd), f"param.setValue({pid_fwd})")
            _check_sbml_ok(p_fwd.setConstant(True), f"param.setConstant({pid_fwd})")
            added_param_ids.append(pid_fwd)

        pid_rev: str | None = None
        if is_rev_kind:
            pid_rev = _fresh_id("k_v21_r", idx)
            p_rev = model.createParameter()
            _check_sbml_ok(p_rev.setId(pid_rev), f"param.setId({pid_rev})")
            _check_sbml_ok(p_rev.setValue(rate_rev), f"param.setValue({pid_rev})")
            _check_sbml_ok(p_rev.setConstant(True), f"param.setConstant({pid_rev})")
            added_param_ids.append(pid_rev)

        rid = _fresh_id("hv21_rxn", idx)
        r = model.createReaction()
        _check_sbml_ok(r.setId(rid), f"rxn.setId({rid})")
        _check_sbml_ok(r.setReversible(bool(is_rev_kind)), f"rxn.setReversible({rid})")
        if level == 3 and version == 1:
            _check_sbml_ok(r.setFast(False), f"rxn.setFast({rid})")

        for sp, stoich in reactants:
            sr = r.createReactant()
            _check_sbml_ok(sr.setSpecies(sp), f"reactant.setSpecies({sp})")
            _check_sbml_ok(sr.setStoichiometry(float(int(stoich))), f"reactant.setStoichiometry({sp})")
            if level >= 3:
                _check_sbml_ok(sr.setConstant(True), f"reactant.setConstant({sp})")

        for sp, stoich in products:
            pr = r.createProduct()
            _check_sbml_ok(pr.setSpecies(sp), f"product.setSpecies({sp})")
            _check_sbml_ok(pr.setStoichiometry(float(int(stoich))), f"product.setStoichiometry({sp})")
            if level >= 3:
                _check_sbml_ok(pr.setConstant(True), f"product.setConstant({sp})")

        for sp in mods:
            mr = r.createModifier()
            _check_sbml_ok(mr.setSpecies(sp), f"modifier.setSpecies({sp})")

        kl = r.createKineticLaw()
        ast = _build_v21_kinetic_ast(pid_fwd, pid_rev, rx)
        _check_sbml_ok(kl.setMath(ast), f"kl.setMath({rid})")

    compiled_xml = libsbml.writeSBMLToString(doc)
    _validate_sbml_doc(libsbml.readSBMLFromString(compiled_xml))
    return compiled_xml, added_param_ids


# ---------------------------------------------------------------------------
# 4. Joint Weak-Integral + Derivative NNLS Fitter (with Shared Groups & Reversible 2-Col)
# ---------------------------------------------------------------------------

def _evaluate_boundary_kinetic_values_from_scaffold(
    partial_xml: str,
    boundary_species: Sequence[str],
    floating_ids: Sequence[str],
    has_only_sub: dict[str, bool],
    times: np.ndarray,
    amt_map: dict[str, np.ndarray],
    rr: roadrunner.RoadRunner | None = None,
) -> np.ndarray:
    """
    Evaluates exact SBML `<ci>B_j</ci>` values for publicly declared `boundary_species` across `times`
    strictly from `partial_xml` (concentration `[B_j]` unless `hasOnlySubstanceUnits=True`, in which
    case amount `B_j`), handling both static constant boundary species and rule/IA boundary species.
    """
    b_list = list(boundary_species)
    T = len(times)
    if not b_list or T == 0:
        return np.zeros((T, 0), dtype=np.float64)
    rr_inst = rr if rr is not None else roadrunner.RoadRunner(partial_xml)
    rr_fids = set(rr_inst.model.getFloatingSpeciesIds())
    out = np.zeros((T, len(b_list)), dtype=np.float64)
    for ti in range(T):
        rr_inst.model.setTime(float(times[ti]))
        for sid in floating_ids:
            if sid in rr_fids and sid in amt_map:
                rr_inst.model[sid] = float(amt_map[sid][ti])
        for bi, b_sp in enumerate(b_list):
            val = float(rr_inst.model[b_sp]) if has_only_sub.get(b_sp, False) else float(rr_inst.model[f"[{b_sp}]"])
            out[ti, bi] = val
    return out


def compute_v21_species_medians(
    partial_xml: str,
    observations: Sequence[dict[str, Any]],
    F_obs: Sequence[str] | None = None,
    boundary_species: Sequence[str] | None = None,
) -> dict[str, float]:
    """Computes strictly-positive kinetic scale medians (`>= 1e-3`) for both floating and boundary species."""
    info = parse_sbml_structure(partial_xml)
    has_sub = info["species_has_only_sub"]
    f_list = list(F_obs) if F_obs is not None else list(info["pure_reaction_species"])
    b_list = list(boundary_species) if boundary_species is not None else list(info["boundary_species"])

    meds: dict[str, float] = {}
    for s in f_list:
        chunks = []
        for tr in observations:
            src = tr.get("amount", {}) if has_sub.get(s, False) else tr.get("conc", {})
            if isinstance(src, dict) and s in src:
                arr = np.asarray(src[s], dtype=np.float64)
                if arr.size > 0 and np.all(np.isfinite(arr)):
                    chunks.append(np.maximum(arr, 0.0))
        if chunks:
            meds[s] = max(float(np.median(np.concatenate(chunks))), 1e-3)
        else:
            meds[s] = 1.0

    if b_list:
        rr = roadrunner.RoadRunner(partial_xml)
        for b in b_list:
            try:
                bv = float(rr.model[b]) if has_sub.get(b, False) else float(rr.model[f"[{b}]"])
                meds[b] = max(abs(bv), 1e-3) if math.isfinite(bv) else 1.0
            except Exception:
                meds[b] = 1.0
    return meds


def build_v21_weak_integral_and_deriv_targets(
    partial_xml: str,
    F_obs: Sequence[str],
    boundary_species: Sequence[str],
    observed_trajs: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """
    Constructs joint `[derivative; weak-integral]` regression targets on `F_obs` alongside
    full species state matrices `X_all` covering `all_eval_species = list(F_obs) + boundary_only`.
    """
    info = parse_sbml_structure(partial_xml)
    has_only_sub = info["species_has_only_sub"]
    f_list = list(F_obs)
    b_only = [str(b) for b in boundary_species if str(b) not in set(f_list)]
    all_eval_species = f_list + b_only
    sp_to_idx = {s: i for i, s in enumerate(all_eval_species)}
    f_to_idx = {s: i for i, s in enumerate(f_list)}

    rr = roadrunner.RoadRunner(partial_xml)
    state_rows: list[np.ndarray] = []
    deriv_rows: list[list[float]] = []

    valid_trajs = [tr for tr in observed_trajs if isinstance(tr, dict) and "time" in tr]
    for tr in valid_trajs:
        t = np.asarray(tr["time"], dtype=np.float64)
        T = t.size
        if T < 5:
            continue
        amt = tr.get("amount", {})
        conc = tr.get("conc", {})
        if not all((s in amt and s in conc) for s in f_list):
            continue
        d_map = {sid: np.gradient(np.asarray(amt[sid], dtype=np.float64), t) for sid in f_list}
        idxs = np.linspace(2, T - 3, min(40, T - 4), dtype=int)
        t_sub = t[idxs]
        amt_sub = {sid: np.asarray(amt[sid], dtype=np.float64)[idxs] for sid in f_list}
        X_f_sub = np.column_stack([
            amt_sub[sid] if has_only_sub.get(sid, False) else np.asarray(conc[sid], dtype=np.float64)[idxs]
            for sid in f_list
        ]) if f_list else np.zeros((len(idxs), 0), dtype=np.float64)
        X_b_sub = _evaluate_boundary_kinetic_values_from_scaffold(
            partial_xml, b_only, f_list, has_only_sub, t_sub, amt_sub, rr=rr
        )
        X_sub = np.hstack([X_f_sub, X_b_sub])
        state_rows.append(X_sub)
        for k_local, ti in enumerate(idxs):
            deriv_rows.append([float(d_map[sid][ti]) for sid in f_list])

    if state_rows:
        X_all = np.vstack(state_rows)
        D_true = np.asarray(deriv_rows, dtype=np.float64)
    else:
        X_all = np.zeros((0, len(all_eval_species)), dtype=np.float64)
        D_true = np.zeros((0, len(f_list)), dtype=np.float64)

    if info["num_reactions"] > 0 and X_all.shape[0] > 0 and f_list:
        D_part = _eval_partial_rates_at_states(partial_xml, f_list, list(valid_trajs))
    else:
        D_part = np.zeros_like(D_true)
    R_deriv = D_true - D_part
    sp_scales_d = np.sqrt(np.mean(D_true ** 2, axis=0)) + 1e-6 if D_true.shape[0] > 0 else np.ones(len(f_list))

    # Build exact weak-integral windows + retained partial integral subtraction!
    win_specs: list[dict[str, Any]] = []
    win_targets: list[np.ndarray] = []
    rr_fids = set(rr.model.getFloatingSpeciesIds())

    for tr in valid_trajs:
        t = np.asarray(tr["time"], dtype=np.float64)
        T = t.size
        if T < 6 or not f_list:
            continue
        amt = tr.get("amount", {})
        conc = tr.get("conc", {})
        if not all((s in amt and s in conc) for s in f_list):
            continue
        amt_arrs = {s: np.asarray(amt[s], dtype=np.float64) for s in f_list}
        X_f_full = np.column_stack([
            amt_arrs[s] if has_only_sub.get(s, False) else np.asarray(conc[s], dtype=np.float64)
            for s in f_list
        ])
        X_b_full = _evaluate_boundary_kinetic_values_from_scaffold(
            partial_xml, b_only, f_list, has_only_sub, t, amt_arrs, rr=rr
        )
        X_full = np.hstack([X_f_full, X_b_full])
        N_full = np.column_stack([amt_arrs[s] for s in f_list])

        # Subtract retained partial reaction rates over integral windows so partial reactions aren't double-fit!
        if info["num_reactions"] > 0:
            P_rates = np.zeros((T, len(f_list)), dtype=np.float64)
            for ti in range(T):
                rr.model.setTime(float(t[ti]))
                for sid in f_list:
                    if sid in rr_fids:
                        rr.model[sid] = float(amt_arrs[sid][ti])
                for si, sid in enumerate(f_list):
                    P_rates[ti, si] = float(rr.model[f"{sid}'"]) if sid in rr_fids else 0.0
        else:
            P_rates = None

        q1, q2, q3 = T // 4, T // 2, (3 * T) // 4
        intervals = [(0, q1), (q1, q2), (q2, q3), (q3, T - 1), (0, q2), (q2, T - 1), (0, T - 1)]
        trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        for a_i, b_i in intervals:
            if b_i <= a_i + 1:
                continue
            dn = N_full[b_i] - N_full[a_i]
            if P_rates is not None:
                dn_part = np.asarray([
                    float(trapz_fn(P_rates[a_i : b_i + 1, si], t[a_i : b_i + 1]))
                    for si in range(len(f_list))
                ], dtype=np.float64)
                dn = dn - dn_part
            win_specs.append({"t_seg": t[a_i : b_i + 1], "X_seg": X_full[a_i : b_i + 1]})
            win_targets.append(dn)

    if win_targets:
        Y_int = np.vstack(win_targets)
        sp_scales_i = np.sqrt(np.mean(Y_int ** 2, axis=0)) + 1e-6
    else:
        Y_int = np.zeros((0, len(f_list)), dtype=np.float64)
        sp_scales_i = np.ones(len(f_list), dtype=np.float64)

    y_joint = (
        np.concatenate([
            (R_deriv / sp_scales_d[None, :]).ravel(),
            (Y_int / sp_scales_i[None, :]).ravel(),
        ])
        if (R_deriv.size > 0 or Y_int.size > 0)
        else np.zeros(0, dtype=np.float64)
    )

    return {
        "all_eval_species": all_eval_species,
        "sp_to_idx": sp_to_idx,
        "F_obs": f_list,
        "f_to_idx": f_to_idx,
        "X_all": X_all,
        "X_kin": X_all[:, : len(f_list)] if f_list else np.zeros((X_all.shape[0], 0), dtype=np.float64),
        "R_deriv": R_deriv,
        "sp_scales_d": sp_scales_d,
        "win_specs": win_specs,
        "Y_int": Y_int,
        "sp_scales_i": sp_scales_i,
        "y_joint": y_joint,
    }


def _build_unnormalized_design_columns_for_rx(
    rx: dict[str, Any],
    target_pack: dict[str, Any],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Builds unnormalized physical design column(s) `(col_fwd, col_rev_or_None)` in the scaled
    `[deriv; integral]` target space for a normalized v2.1 reaction `rx` at unit rate `k = 1.0`.
    """
    f_list = target_pack["F_obs"]
    f_to_idx = target_pack["f_to_idx"]
    sp_to_idx = target_pack["sp_to_idx"]
    X_all = target_pack["X_all"]
    sp_scales_d = target_pack["sp_scales_d"]
    win_specs = target_pack["win_specs"]
    sp_scales_i = target_pack["sp_scales_i"]

    stoich = np.zeros(len(f_list), dtype=np.float64)
    for sp, st in _as_stoich_pairs(rx.get("reactants", [])):
        if sp in f_to_idx:
            stoich[f_to_idx[sp]] -= float(st)
    for sp, st in _as_stoich_pairs(rx.get("products", [])):
        if sp in f_to_idx:
            stoich[f_to_idx[sp]] += float(st)
    if np.all(stoich == 0.0):
        return None, None

    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    def _vec_from_flux_fn(eval_dir: int, sign_mult: float) -> np.ndarray | None:
        s_vec = stoich * sign_mult
        if X_all.shape[0] > 0:
            v_f, v_r = eval_v21_kinetic_terms(rx, X_all, sp_to_idx)
            v_d = v_f if eval_dir == 0 else v_r
            if v_d is None or not np.all(np.isfinite(v_d)) or np.max(np.abs(v_d)) < 1e-14:
                return None
            flat_d = ((v_d[:, None] * s_vec[None, :]) / sp_scales_d[None, :]).ravel()
        else:
            flat_d = np.zeros(0, dtype=np.float64)

        if win_specs:
            W = len(win_specs)
            int_flux = np.zeros(W, dtype=np.float64)
            for w_i, ws in enumerate(win_specs):
                vf_s, vr_s = eval_v21_kinetic_terms(rx, ws["X_seg"], sp_to_idx)
                v_seg = vf_s if eval_dir == 0 else vr_s
                if v_seg is None or not np.all(np.isfinite(v_seg)):
                    return None
                int_flux[w_i] = float(trapz_fn(v_seg, ws["t_seg"]))
            flat_i = ((int_flux[:, None] * s_vec[None, :]) / sp_scales_i[None, :]).ravel()
        else:
            flat_i = np.zeros(0, dtype=np.float64)

        col = np.concatenate([flat_d, flat_i])
        if col.size == 0 or not np.all(np.isfinite(col)):
            return None
        return col

    col_fwd = _vec_from_flux_fn(0, +1.0)
    is_rev = bool(rx.get("reversible", rx.get("kinetic_spec", {}).get("kind") == "reversible_mass_action"))
    col_rev = _vec_from_flux_fn(1, -1.0) if is_rev else None
    return col_fwd, col_rev


def _fit_v21_nnls_joint(
    unique_defs: Sequence[dict[str, Any]],
    target_pack: dict[str, Any],
    *,
    allowed_species: set[str],
    pure_species: set[str],
    boundary_species: set[str],
    sp_meds: dict[str, float],
    existing_rpm: set[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
    exporter_policy: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """
    Fits nonnegative reaction rates jointly via NNLS:
      - Merges forward physical columns sharing the same `shared_param_group` BEFORE unit-norm scaling
        so coupled reactions solve for an exact tied physical rate `k_group >= 0`.
      - Allocates 2 independent nonnegative columns `[+stoich * fwd, -stoich * rev]` for
        `reversible_mass_action`, collapsing cleanly to one-way `mass_action` if one direction receives
        zero weight!
    Returns `(fitted_rxns, dropped_zero_reactions, joint_fit_r2)`.
    """
    y = target_pack["y_joint"]
    y2 = float(np.dot(y, y))
    if y.size == 0 or y2 < 1e-15:
        return [], [serialize_v21_reaction_for_prompt(d) for d in unique_defs], 0.0

    # Build unnormalized columns per reaction
    raw_fwd_cols: list[np.ndarray | None] = []
    raw_rev_cols: list[np.ndarray | None] = []
    for rd in unique_defs:
        cf, cr = _build_unnormalized_design_columns_for_rx(rd, target_pack)
        raw_fwd_cols.append(cf)
        raw_rev_cols.append(cr)

    # Map parameters into NNLS columns:
    # - Shared forward groups get one merged unnormalized column = sum(cf_i for i in group)
    # - Unshared forward reactions get their own column
    # - Reversible reactions get an additional reverse column
    group_unnorm: dict[str, np.ndarray] = {}
    group_members: dict[str, list[int]] = {}
    indiv_fwd_col_idx: dict[int, int] = {}
    group_col_idx: dict[str, int] = {}
    rev_col_idx: dict[int, int] = {}

    unit_cols: list[np.ndarray] = []
    col_norms: list[float] = []

    for idx, rd in enumerate(unique_defs):
        cf = raw_fwd_cols[idx]
        grp = str(rd["shared_param_group"]).strip() if rd.get("shared_param_group") else ""
        if grp:
            if cf is not None:
                if grp not in group_unnorm:
                    group_unnorm[grp] = cf.copy()
                    group_members[grp] = [idx]
                else:
                    group_unnorm[grp] = group_unnorm[grp] + cf
                    group_members[grp].append(idx)
        else:
            if cf is not None:
                nrm = float(np.linalg.norm(cf))
                if math.isfinite(nrm) and nrm >= 1e-12:
                    indiv_fwd_col_idx[idx] = len(unit_cols)
                    unit_cols.append(cf / nrm)
                    col_norms.append(nrm)

    for grp in sorted(group_unnorm.keys()):
        c_sum = group_unnorm[grp]
        nrm = float(np.linalg.norm(c_sum))
        if math.isfinite(nrm) and nrm >= 1e-12:
            group_col_idx[grp] = len(unit_cols)
            unit_cols.append(c_sum / nrm)
            col_norms.append(nrm)

    for idx, rd in enumerate(unique_defs):
        cr = raw_rev_cols[idx]
        if cr is not None:
            nrm = float(np.linalg.norm(cr))
            if math.isfinite(nrm) and nrm >= 1e-12:
                rev_col_idx[idx] = len(unit_cols)
                unit_cols.append(cr / nrm)
                col_norms.append(nrm)

    if not unit_cols:
        return [], [serialize_v21_reaction_for_prompt(d) for d in unique_defs], 0.0

    A = np.column_stack(unit_cols)
    w, _ = nnls(A, y)

    def _phys_rate(c_idx: int | None) -> tuple[float, float]:
        if c_idx is None:
            return 0.0, 0.0
        wv = float(w[c_idx])
        if wv <= 1e-9 or not math.isfinite(wv):
            return 0.0, 0.0
        phys = float(wv / col_norms[c_idx])
        if phys <= 1e-12 or not math.isfinite(phys):
            return 0.0, 0.0
        return phys, wv

    fitted_by_ekey: dict[tuple, dict[str, Any]] = {}
    dropped_zero: list[dict[str, Any]] = []
    kept_col_indices: set[int] = set()

    for idx, rd in enumerate(unique_defs):
        grp = str(rd["shared_param_group"]).strip() if rd.get("shared_param_group") else ""
        f_cidx = group_col_idx.get(grp) if grp else indiv_fwd_col_idx.get(idx)
        if grp and idx not in group_members.get(grp, []):
            f_cidx = None
        r_cidx = rev_col_idx.get(idx)

        k_fwd, w_fwd = _phys_rate(f_cidx)
        k_rev, w_rev = _phys_rate(r_cidx)
        is_rev = bool(rd.get("reversible", rd["kinetic_spec"]["kind"] == "reversible_mass_action"))

        if not is_rev:
            if k_fwd <= 0.0:
                dropped_zero.append(serialize_v21_reaction_for_prompt(rd))
                continue
            rx_fit = copy.deepcopy(rd)
            rx_fit["rate"] = k_fwd
            ek = make_v21_reaction_exec_key(rx_fit)
            if ek in fitted_by_ekey and not rx_fit.get("shared_param_group"):
                fitted_by_ekey[ek]["rate"] = float(fitted_by_ekey[ek]["rate"]) + k_fwd
            else:
                fitted_by_ekey[ek] = rx_fit
            if f_cidx is not None:
                kept_col_indices.add(f_cidx)
        else:
            # Drop numerical dust direction (< 1e-8 of dominant direction) so collapsed 1-way reactions get true post-drop key!
            if w_fwd > 0.0 and w_rev <= max(1e-9, 1e-8 * w_fwd):
                k_rev, w_rev = 0.0, 0.0
            elif w_rev > 0.0 and w_fwd <= max(1e-9, 1e-8 * w_rev):
                k_fwd, w_fwd = 0.0, 0.0

            if k_fwd > 0.0 and k_rev > 0.0:
                rx_fit = copy.deepcopy(rd)
                rx_fit["rate"] = k_fwd
                rx_fit["rate_rev"] = k_rev
                ek = make_v21_reaction_exec_key(rx_fit)
                fitted_by_ekey[ek] = rx_fit
                if f_cidx is not None:
                    kept_col_indices.add(f_cidx)
                if r_cidx is not None:
                    kept_col_indices.add(r_cidx)
            elif k_fwd > 0.0:
                collapsed_raw = {
                    "reactants": rd["reactants"],
                    "products": rd["products"],
                    "kinetic_spec": {"kind": "mass_action", "kinetic_terms": rd["kinetic_spec"]["fwd_terms"]},
                    "declared_modifiers": [m for m in rd["declared_modifiers"] if m in {s for s, _ in rd["kinetic_spec"]["fwd_terms"]}],
                    "shared_param_group": rd.get("shared_param_group"),
                    "rate": k_fwd,
                    "transport_provenance": rd.get("transport_provenance"),
                }
                norm_c, _ = normalize_v21_reaction_spec(
                    collapsed_raw, allowed_species, pure_species, boundary_species, sp_meds, existing_rpm, exporter_policy=exporter_policy
                )
                dropped_zero.append({**serialize_v21_reaction_for_prompt(rd), "dropped_direction": "reverse"})
                if norm_c is not None:
                    norm_c["rate"] = k_fwd
                    ek = make_v21_reaction_exec_key(norm_c)
                    if ek in fitted_by_ekey and not norm_c.get("shared_param_group"):
                        fitted_by_ekey[ek]["rate"] = float(fitted_by_ekey[ek]["rate"]) + k_fwd
                    else:
                        fitted_by_ekey[ek] = norm_c
                    if f_cidx is not None:
                        kept_col_indices.add(f_cidx)
            elif k_rev > 0.0:
                collapsed_raw = {
                    "reactants": rd["products"],
                    "products": rd["reactants"],
                    "kinetic_spec": {"kind": "mass_action", "kinetic_terms": rd["kinetic_spec"]["rev_terms"]},
                    "declared_modifiers": [m for m in rd["declared_modifiers"] if m in {s for s, _ in rd["kinetic_spec"]["rev_terms"]}],
                    "shared_param_group": None,
                    "rate": k_rev,
                    "transport_provenance": rd.get("transport_provenance"),
                }
                norm_c, _ = normalize_v21_reaction_spec(
                    collapsed_raw, allowed_species, pure_species, boundary_species, sp_meds, existing_rpm, exporter_policy=exporter_policy
                )
                dropped_zero.append({**serialize_v21_reaction_for_prompt(rd), "dropped_direction": "forward"})
                if norm_c is not None:
                    norm_c["rate"] = k_rev
                    ek = make_v21_reaction_exec_key(norm_c)
                    if ek in fitted_by_ekey:
                        fitted_by_ekey[ek]["rate"] = float(fitted_by_ekey[ek]["rate"]) + k_rev
                    else:
                        fitted_by_ekey[ek] = norm_c
                    if r_cidx is not None:
                        kept_col_indices.add(r_cidx)
            else:
                dropped_zero.append(serialize_v21_reaction_for_prompt(rd))

    fitted = [fitted_by_ekey[k] for k in sorted(fitted_by_ekey.keys())]
    if not fitted or not kept_col_indices:
        return [], dropped_zero, 0.0

    kept_sorted = sorted(kept_col_indices)
    rem = y - A[:, kept_sorted] @ w[kept_sorted]
    r2 = max(0.0, 1.0 - float(np.dot(rem, rem)) / max(y2, 1e-15))
    return fitted, dropped_zero, r2


def compute_admitted_condition_digest(observations: Sequence[dict[str, Any]]) -> str:
    """
    Deterministic SHA-256 digest of currently admitted condition IDs + observation trajectory hashes
    for strict current-condition archive keying (`03_web_diagnosis.md` P1-2).
    """
    items = []
    for obs in observations:
        cid = str(obs.get("condition_id", "unknown"))
        t_arr = np.asarray(obs.get("time", []), dtype=np.float64)
        conc = obs.get("conc", {})
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(np.round(t_arr, 12)).tobytes())
        for sid in sorted(conc.keys()):
            h.update(sid.encode("utf-8"))
            c_arr = np.asarray(conc[sid], dtype=np.float64)
            h.update(np.ascontiguousarray(np.round(c_arr, 12)).tobytes())
        items.append((cid, h.hexdigest()))
    items.sort(key=lambda x: x[0])
    return hashlib.sha256(json.dumps(items).encode("utf-8")).hexdigest()


def _infer_sedml_from_observations(observations: Sequence[dict[str, Any]]) -> SedmlSpec:
    if observations and "time" in observations[0]:
        t = np.asarray(observations[0]["time"], dtype=np.float64)
        if t.ndim == 1 and t.size >= 2:
            t0 = min(0.0, float(t[0]))
            ts = float(t[0])
            te = float(t[-1]) if float(t[-1]) > ts else ts + 10.0
            steps = max(10, min(int(t.size - 1), 2000))
            return SedmlSpec(t0, ts, te, steps)
    return SedmlSpec(0.0, 0.0, 10.0, 100)


def _polish_v21_rates_on_observations(
    partial_xml: str,
    fitted_rxns: list[dict[str, Any]],
    cand_xml: str,
    added_pids: list[str],
    observations: Sequence[dict[str, Any]],
    sedml: SedmlSpec,
    simulate_fn: Callable[[str, dict[str, float] | None, int], dict[str, Any] | None],
    exporter_policy: str,
    max_nfev: int = 16,
    max_sim_points: int = 51,
) -> tuple[str, list[dict[str, Any]], bool]:
    """
    Optional bounded nonlinear least-squares ODE rate polishing across `observations`.
    Strictly charges `simulate_fn` on every candidate integration and only accepts if
    scaffold validation passes and mean SMAPE strictly improves.
    """
    if not added_pids or not fitted_rxns or not observations:
        return cand_xml, fitted_rxns, False

    doc0 = libsbml.readSBMLFromString(cand_xml)
    m0 = doc0.getModel()
    k_ids = [pid for pid in added_pids if m0.getParameter(pid) is not None]
    if not k_ids:
        return cand_xml, fitted_rxns, False
    k_init = np.asarray([max(float(m0.getParameter(pid).getValue()), 1e-8) for pid in k_ids], dtype=np.float64)

    fids = list(observations[0]["floating_species"])
    n_pts = min(int(observations[0]["time"].shape[0]), max_sim_points, 41)
    target_t = np.linspace(sedml.output_start_time, sedml.output_end_time, n_pts, dtype=np.float64)

    obs_mats: list[np.ndarray] = []
    scales: list[np.ndarray] = []
    for obs in observations:
        mat = np.column_stack([np.interp(target_t, obs["time"], obs["conc"][s]) for s in fids])
        obs_mats.append(mat)
        scales.append(np.maximum(np.max(np.abs(mat), axis=0), 1e-4))
    global_scale = np.maximum.reduce(scales)
    n_res_total = len(obs_mats) * n_pts * len(fids)

    def _set_xml_params(ks: np.ndarray) -> str:
        d_tmp = libsbml.readSBMLFromString(cand_xml)
        m_tmp = d_tmp.getModel()
        for pid, kv in zip(k_ids, ks):
            p = m_tmp.getParameter(pid)
            if p is not None:
                p.setValue(float(kv))
        return libsbml.writeSBMLToString(d_tmp)

    aborted = False

    def _res_fn(log_k: np.ndarray) -> np.ndarray:
        nonlocal aborted
        if aborted:
            return np.full(n_res_total, 10.0, dtype=np.float64)
        ks = np.exp(np.clip(log_k, -18.0, 12.0))
        trial_xml = _set_xml_params(ks)
        chunks = []
        for mat_obs, obs in zip(obs_mats, observations):
            sim = simulate_fn(trial_xml, obs.get("overrides") or None, n_pts)
            if sim is None:
                aborted = True
                return np.full(n_res_total, 10.0, dtype=np.float64)
            sim_mat = np.column_stack([np.interp(target_t, sim["time"], sim["conc"][s]) for s in fids])
            if sim_mat.shape != mat_obs.shape or not np.all(np.isfinite(sim_mat)):
                return np.full(n_res_total, 10.0, dtype=np.float64)
            chunks.append(((sim_mat - mat_obs) / global_scale[None, :]).ravel())
        return np.concatenate(chunks)

    log_k0 = np.log(k_init)
    lb = np.maximum(log_k0 - math.log(20.0), -18.0)
    ub = np.minimum(log_k0 + math.log(20.0), 12.0)
    try:
        opt = least_squares(_res_fn, log_k0, bounds=(lb, ub), max_nfev=max_nfev, xtol=1e-3, ftol=1e-3)
    except Exception:
        return cand_xml, fitted_rxns, False
    if aborted:
        return cand_xml, fitted_rxns, False

    k_opt = np.exp(np.clip(opt.x, -18.0, 12.0))
    # Map optimized parameter values back onto fitted_rxns respecting shared_param_group and rate_rev
    pid_to_val = {pid: float(kv) for pid, kv in zip(k_ids, k_opt)}
    polished_xml = _set_xml_params(k_opt)
    ok_v, _ = validate_candidate_against_scaffold(partial_xml, polished_xml, reject_inert=True)
    if not ok_v:
        return cand_xml, fitted_rxns, False

    # Reconstruct updated reaction rates in order of added_param_ids allocation
    new_rxns = copy.deepcopy(fitted_rxns)
    p_cursor = 0
    seen_grps: dict[str, float] = {}
    for rx in new_rxns:
        grp = str(rx["shared_param_group"]).strip() if rx.get("shared_param_group") else ""
        if grp:
            if grp not in seen_grps and p_cursor < len(k_ids):
                seen_grps[grp] = pid_to_val[k_ids[p_cursor]]
                p_cursor += 1
            if grp in seen_grps:
                rx["rate"] = seen_grps[grp]
        else:
            if p_cursor < len(k_ids):
                rx["rate"] = pid_to_val[k_ids[p_cursor]]
                p_cursor += 1
        if bool(rx.get("reversible", False)) and p_cursor < len(k_ids):
            rx["rate_rev"] = pid_to_val[k_ids[p_cursor]]
            p_cursor += 1

    recompiled_xml, _ = compile_v21_reactions_to_sbml(partial_xml, new_rxns, exporter_policy=exporter_policy)
    ok_rc, _ = validate_candidate_against_scaffold(partial_xml, recompiled_xml, reject_inert=True)
    if not ok_rc:
        return cand_xml, fitted_rxns, False
    return recompiled_xml, new_rxns, True


def fit_v21_reaction_bundle(
    broker_or_partial_xml: Any,
    rxns: Sequence[dict[str, Any]],
    observations: list[dict[str, Any]] | None,
    F_obs: Sequence[str],
    allowed_species: Sequence[str] | set[str],
    boundary_species: Sequence[str] | set[str],
    sp_meds: dict[str, float] | None,
    existing_rpm: set[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] | None,
    *,
    sedml: SedmlSpec | None = None,
    simulate_fn: Callable[..., dict[str, Any] | None] | None = None,
    charge_support_fn: Callable[[int], bool] | None = None,
    hard_tminus_check: bool = False,
    polish: bool = False,
    exporter_policy: str = "preserve",
    target_pack: dict[str, Any] | None = None,
    candidate_id: str = "cand",
    source_tag: str = "v21",
    max_sim_points: int = 51,
) -> dict[str, Any]:
    """
    Unified v2.1 Decoupled Reaction Bundle Fitter, Validator, Simulator & Hard-T- Evaluator:
      1. Normalizes all reactions via `normalize_v21_reaction_spec` (supporting multiplicity 1-2,
         publicly declared boundary species, `reversible_mass_action`, `shared_param_group`, and
         `exporter_policy`).
      2. Fits nonnegative rates jointly via weak-integral + derivative NNLS (with exact physical-column
         merging for `shared_param_group` and 2-column `[fwd, rev]` for `reversible_mass_action`).
      3. Cleanly drops zero-rate terms and computes true post-drop `exec_key` & `exec_hash` (flagging
         `support_altered = (exec_key != pre_fit_exec_key)` for archive alias invalidation!).
      4. Compiles via `compile_v21_reactions_to_sbml`, validates scaffold preservation, simulates across
         ALL admitted `observations`, computes `train_smape` + per-condition + per-species residuals,
         and optionally runs hard `T-` certificates (including reversible signed flux cone `[S, -S_rev]`)!
    """
    is_broker = not isinstance(broker_or_partial_xml, str)
    partial_xml: str = broker_or_partial_xml.partial_xml if is_broker else str(broker_or_partial_xml)
    obs_list = list(observations) if observations is not None else (
        list(broker_or_partial_xml.observations) if (is_broker and hasattr(broker_or_partial_xml, "observations")) else []
    )
    cond_digest = compute_admitted_condition_digest(obs_list)

    sedml_eff = sedml
    if sedml_eff is None and is_broker and hasattr(broker_or_partial_xml, "sedml"):
        sedml_eff = broker_or_partial_xml.sedml
    if sedml_eff is None:
        sedml_eff = _infer_sedml_from_observations(obs_list)

    budget = getattr(broker_or_partial_xml, "budget", None) if is_broker else None
    if charge_support_fn is None and budget is not None and hasattr(budget, "charge_support_eval"):
        charge_support_fn = budget.charge_support_eval

    if simulate_fn is None:
        if is_broker and hasattr(broker_or_partial_xml, "simulate_candidate"):
            def _sim_broker(xml_str: str, ov: dict[str, float] | None, n_pts: int) -> dict[str, Any] | None:
                return broker_or_partial_xml.simulate_candidate(xml_str, overrides=ov, max_points=n_pts)
            eff_sim_fn = _sim_broker
        else:
            def _sim_direct(xml_str: str, ov: dict[str, float] | None, n_pts: int) -> dict[str, Any] | None:
                try:
                    return simulate_sbml(xml_str, sedml_eff, initial_conc_overrides=ov, max_points=n_pts)
                except Exception:
                    return None
            eff_sim_fn = _sim_direct
    else:
        def _sim_custom(xml_str: str, ov: dict[str, float] | None, n_pts: int) -> dict[str, Any] | None:
            try:
                return simulate_fn(xml_str, ov, n_pts)
            except TypeError:
                return simulate_fn(xml_str, overrides=ov, max_points=n_pts)
        eff_sim_fn = _sim_custom

    info = parse_sbml_structure(partial_xml)
    pure_set = set(info["pure_reaction_species"])
    b_set = {str(b) for b in (boundary_species if boundary_species is not None else info["boundary_species"])}
    allow_set = ({str(s) for s in allowed_species} | b_set) if allowed_species else (pure_set | b_set)
    ex_rpm = set(existing_rpm) if existing_rpm is not None else set(info["rpm_set"])
    f_list = list(F_obs) if F_obs else list(info["pure_reaction_species"])

    meds_full = compute_v21_species_medians(partial_xml, obs_list, F_obs=f_list, boundary_species=sorted(b_set))
    if sp_meds:
        for k_m, v_m in sp_meds.items():
            if math.isfinite(float(v_m)) and float(v_m) > 0.0:
                meds_full[str(k_m)] = max(float(v_m), 1e-3)

    is_explicit_empty_baseline = (len(rxns) == 0)

    rejected_schema: list[dict[str, Any]] = []
    dropped_dup: list[dict[str, Any]] = []
    unique_defs: list[dict[str, Any]] = []
    seen_pre_kkeys: set[tuple] = set()

    for idx_r, raw_rx in enumerate(rxns):
        norm_rx, st = normalize_v21_reaction_spec(
            raw_rx,
            allowed_species=allow_set,
            pure_species=pure_set,
            boundary_species=b_set,
            sp_meds=meds_full,
            existing_rpm=ex_rpm,
            exporter_policy=exporter_policy,
        )
        if norm_rx is None:
            rejected_schema.append({"reaction_idx": idx_r, "reason": st})
            continue
        kk = make_v21_reaction_kinetic_key(norm_rx)
        if kk in seen_pre_kkeys:
            dropped_dup.append({"reaction_idx": idx_r, "reason": "duplicate_kinetic_key_in_bundle", "reaction": serialize_v21_reaction_for_prompt(norm_rx)})
            continue
        seen_pre_kkeys.add(kk)
        unique_defs.append(norm_rx)

    pre_fit_exec_key = make_v21_bundle_exec_key(unique_defs)
    pre_fit_exec_hash = v21_bundle_exec_hash(unique_defs)

    if not is_explicit_empty_baseline and not unique_defs:
        return {
            "candidate_id": candidate_id,
            "valid": False,
            "reason": "no_lawful_reactions_in_bundle",
            "source_tag": source_tag,
            "admitted_condition_digest": cond_digest,
            "pre_fit_exec_key": pre_fit_exec_key,
            "pre_fit_exec_hash": pre_fit_exec_hash,
            "exec_key": (),
            "exec_hash": v21_bundle_exec_hash([]),
            "support_altered": False,
            "rejected_schema_reactions": rejected_schema,
            "dropped_duplicate_reactions": dropped_dup,
            "dropped_zero_weight_reactions": [],
            "rxns": [],
        }

    if is_explicit_empty_baseline:
        fitted: list[dict[str, Any]] = []
        dropped_zero: list[dict[str, Any]] = []
        joint_r2 = 0.0
        cand_xml = partial_xml
        added_pids: list[str] = []
    else:
        if budget is not None and hasattr(budget, "exhausted") and budget.exhausted():
            return {
                "candidate_id": candidate_id,
                "valid": False,
                "reason": "budget_exhausted_before_fit",
                "source_tag": source_tag,
                "admitted_condition_digest": cond_digest,
                "pre_fit_exec_key": pre_fit_exec_key,
                "pre_fit_exec_hash": pre_fit_exec_hash,
                "exec_key": (),
                "exec_hash": v21_bundle_exec_hash([]),
                "support_altered": True,
                "rejected_schema_reactions": rejected_schema,
                "dropped_duplicate_reactions": dropped_dup,
                "dropped_zero_weight_reactions": [],
                "rxns": [],
            }
        if charge_support_fn is not None and not charge_support_fn(len(unique_defs)):
            return {
                "candidate_id": candidate_id,
                "valid": False,
                "reason": "support_budget_exhausted",
                "source_tag": source_tag,
                "admitted_condition_digest": cond_digest,
                "pre_fit_exec_key": pre_fit_exec_key,
                "pre_fit_exec_hash": pre_fit_exec_hash,
                "exec_key": (),
                "exec_hash": v21_bundle_exec_hash([]),
                "support_altered": True,
                "rejected_schema_reactions": rejected_schema,
                "dropped_duplicate_reactions": dropped_dup,
                "dropped_zero_weight_reactions": [],
                "rxns": [],
            }

        tpack = target_pack if (target_pack is not None and "sp_to_idx" in target_pack and "X_all" in target_pack) else (
            build_v21_weak_integral_and_deriv_targets(partial_xml, f_list, sorted(b_set), obs_list)
        )
        fitted, dropped_zero, joint_r2 = _fit_v21_nnls_joint(
            unique_defs,
            tpack,
            allowed_species=allow_set,
            pure_species=pure_set,
            boundary_species=b_set,
            sp_meds=meds_full,
            existing_rpm=ex_rpm,
            exporter_policy=exporter_policy,
        )
        if not fitted:
            return {
                "candidate_id": candidate_id,
                "valid": False,
                "reason": "all_reactions_zero_weight",
                "source_tag": source_tag,
                "admitted_condition_digest": cond_digest,
                "pre_fit_exec_key": pre_fit_exec_key,
                "pre_fit_exec_hash": pre_fit_exec_hash,
                "exec_key": (),
                "exec_hash": v21_bundle_exec_hash([]),
                "support_altered": True,
                "rejected_schema_reactions": rejected_schema,
                "dropped_duplicate_reactions": dropped_dup,
                "dropped_zero_weight_reactions": dropped_zero,
                "rxns": [],
            }

        try:
            cand_xml, added_pids = compile_v21_reactions_to_sbml(partial_xml, fitted, exporter_policy=exporter_policy)
        except Exception as exc:
            return {
                "candidate_id": candidate_id,
                "valid": False,
                "reason": f"compile_error:{type(exc).__name__}:{str(exc)[:100]}",
                "source_tag": source_tag,
                "admitted_condition_digest": cond_digest,
                "pre_fit_exec_key": pre_fit_exec_key,
                "pre_fit_exec_hash": pre_fit_exec_hash,
                "exec_key": make_v21_bundle_exec_key(fitted),
                "exec_hash": v21_bundle_exec_hash(fitted),
                "support_altered": make_v21_bundle_exec_key(fitted) != pre_fit_exec_key,
                "rejected_schema_reactions": rejected_schema,
                "dropped_duplicate_reactions": dropped_dup,
                "dropped_zero_weight_reactions": dropped_zero,
                "rxns": [],
            }

    ok_val, val_reason = validate_candidate_against_scaffold(partial_xml, cand_xml, reject_inert=True)
    if not ok_val:
        return {
            "candidate_id": candidate_id,
            "valid": False,
            "reason": f"validator_rejected:{val_reason}",
            "source_tag": source_tag,
            "admitted_condition_digest": cond_digest,
            "pre_fit_exec_key": pre_fit_exec_key,
            "pre_fit_exec_hash": pre_fit_exec_hash,
            "exec_key": make_v21_bundle_exec_key(fitted),
            "exec_hash": v21_bundle_exec_hash(fitted),
            "support_altered": make_v21_bundle_exec_key(fitted) != pre_fit_exec_key,
            "rejected_schema_reactions": rejected_schema,
            "dropped_duplicate_reactions": dropped_dup,
            "dropped_zero_weight_reactions": dropped_zero,
            "rxns": [],
        }

    def _eval_xml_on_obs(xml_to_sim: str) -> tuple[bool, dict[str, float], list[float], dict[str, float], dict[str, dict[str, float]]]:
        c_smapes: dict[str, float] = {}
        s_list: list[float] = []
        obs_fids = list(obs_list[0]["floating_species"]) if obs_list else list(f_list)
        sp_sm_acc: dict[str, list[float]] = {s: [] for s in obs_fids}
        sp_rmse_acc: dict[str, list[float]] = {s: [] for s in obs_fids}
        sp_bias_acc: dict[str, list[float]] = {s: [] for s in obs_fids}
        sp_delta_acc: dict[str, list[float]] = {s: [] for s in obs_fids}

        for obs in obs_list:
            n_pts = min(len(obs["time"]), max_sim_points)
            sim = eff_sim_fn(xml_to_sim, obs.get("overrides") or None, n_pts)
            if sim is None:
                return False, {}, [], {}, {}
            t_sim = sim["time"]
            t_obs = obs["time"]
            obs_interp = {
                sid: np.interp(t_sim, t_obs, obs["conc"][sid])
                for sid in obs["floating_species"]
                if sid in obs["conc"]
            }
            c_sm = float(compute_trajectory_smape(obs_interp, sim["conc"]))
            c_smapes[str(obs["condition_id"])] = c_sm
            s_list.append(c_sm)
            for sid, y_true in obs_interp.items():
                if sid in sim["conc"]:
                    y_pred = sim["conc"][sid]
                    sp_sm = float(compute_trajectory_smape({sid: y_true}, {sid: y_pred}))
                    err = y_pred - y_true
                    sp_sm_acc.setdefault(sid, []).append(sp_sm)
                    sp_rmse_acc.setdefault(sid, []).append(float(np.sqrt(np.mean(err ** 2))))
                    sp_bias_acc.setdefault(sid, []).append(float(np.mean(err)))
                    sp_delta_acc.setdefault(sid, []).append(float((y_pred[-1] - y_pred[0]) - (y_true[-1] - y_true[0])))

        sp_smapes = {s: round(float(np.mean(vals)), 6) for s, vals in sp_sm_acc.items() if vals}
        sp_residuals = {
            s: {
                "smape": round(float(np.mean(sp_sm_acc[s])), 6),
                "rmse": round(float(np.mean(sp_rmse_acc[s])), 6),
                "signed_bias": round(float(np.mean(sp_bias_acc[s])), 6),
                "net_delta_err": round(float(np.mean(sp_delta_acc[s])), 6),
            }
            for s in sorted(sp_sm_acc.keys())
            if sp_sm_acc[s]
        }
        return True, c_smapes, s_list, sp_smapes, sp_residuals

    sim_ok, cond_smapes, smapes_list, species_smapes, species_residuals = _eval_xml_on_obs(cand_xml)
    if not sim_ok:
        return {
            "candidate_id": candidate_id,
            "valid": False,
            "reason": "simulation_failed_or_budget_exhausted",
            "source_tag": source_tag,
            "admitted_condition_digest": cond_digest,
            "pre_fit_exec_key": pre_fit_exec_key,
            "pre_fit_exec_hash": pre_fit_exec_hash,
            "exec_key": make_v21_bundle_exec_key(fitted),
            "exec_hash": v21_bundle_exec_hash(fitted),
            "support_altered": make_v21_bundle_exec_key(fitted) != pre_fit_exec_key,
            "rejected_schema_reactions": rejected_schema,
            "dropped_duplicate_reactions": dropped_dup,
            "dropped_zero_weight_reactions": dropped_zero,
            "rxns": [],
        }

    mean_smape = float(np.mean(smapes_list)) if smapes_list else 1.0
    was_polished = False

    if polish and added_pids:
        has_headroom = True
        if budget is not None and hasattr(budget, "forward_sims") and hasattr(budget, "max_forward_sims"):
            has_headroom = (budget.forward_sims + 60 <= budget.max_forward_sims) and (not budget.exhausted())
        if has_headroom:
            pol_xml, pol_rxns, pol_ran = _polish_v21_rates_on_observations(
                partial_xml,
                fitted,
                cand_xml,
                added_pids,
                obs_list,
                sedml_eff,
                eff_sim_fn,
                exporter_policy=exporter_policy,
                max_sim_points=max_sim_points,
            )
            if pol_ran:
                p_ok, p_cond, p_list, p_sp_sm, p_sp_res = _eval_xml_on_obs(pol_xml)
                p_mean = float(np.mean(p_list)) if p_list else 1.0
                if p_ok and p_mean + 1e-7 < mean_smape:
                    cand_xml = pol_xml
                    fitted = pol_rxns
                    cond_smapes = p_cond
                    smapes_list = p_list
                    species_smapes = p_sp_sm
                    species_residuals = p_sp_res
                    mean_smape = p_mean
                    was_polished = True

    post_exec_key = make_v21_bundle_exec_key(fitted)
    post_exec_hash = v21_bundle_exec_hash(fitted)
    rpm_struct_key = tuple(sorted(r["rpm_key"] for r in fitted))
    xml_sha256 = hashlib.sha256(cand_xml.encode("utf-8")).hexdigest()
    total_modifiers = sum(len(r["declared_modifiers"]) for r in fitted)
    sci_score = mean_smape + 0.004 * len(fitted)

    out: dict[str, Any] = {
        "candidate_id": candidate_id,
        "valid": True,
        "reason": "ok",
        "source_tag": source_tag,
        "admitted_condition_digest": cond_digest,
        "rxns": [copy.deepcopy(r) for r in fitted],
        "emitted_support": [serialize_v21_reaction_for_prompt(r) for r in fitted],
        "rejected_schema_reactions": rejected_schema,
        "dropped_duplicate_reactions": dropped_dup,
        "dropped_zero_weight_reactions": dropped_zero,
        "xml": cand_xml,
        "xml_sha256": xml_sha256,
        "canonical_struct_hash": canonical_structure_hash(cand_xml),
        "added_pids": added_pids,
        "pre_fit_exec_key": pre_fit_exec_key,
        "pre_fit_exec_hash": pre_fit_exec_hash,
        "exec_key": post_exec_key,
        "exec_hash": post_exec_hash,
        "struct_key": post_exec_key,
        "rpm_struct_key": rpm_struct_key,
        "support_altered": post_exec_key != pre_fit_exec_key,
        "joint_fit_r2": round(float(joint_r2), 6),
        "train_smape": mean_smape,
        "train_smapes": smapes_list,
        "per_condition_smape": cond_smapes,
        "per_species_smape": species_smapes,
        "per_species_residuals": species_residuals,
        "num_reactions": len(fitted),
        "num_modifiers_total": total_modifiers,
        "score": sci_score,
        "polished": was_polished,
        "evaluated_num_conditions": len(obs_list),
    }

    if hard_tminus_check and obs_list:
        from hegel_v2_scigym.tminus_certificates import (
            certify_perturbation_causal_cone_cliff,
            certify_stoichiometric_conservation_cliff,
            check_stoichiometric_subspace_feasibility,
        )

        req_jit = is_broker or all(isinstance(o.get("numerical_jitter"), dict) for o in obs_list)
        base_obs = obs_list[0]
        perts = []
        jit_by_cid: dict[str, dict[str, float]] = {}
        for o in obs_list:
            if isinstance(o.get("numerical_jitter"), dict):
                jit_by_cid[str(o["condition_id"])] = o["numerical_jitter"]
        for o in obs_list[1:]:
            ovs = o.get("overrides") or {}
            if len(ovs) == 1:
                u = next(iter(ovs.keys()))
                perts.append((u, str(o["condition_id"]), o))

        c_cons = certify_stoichiometric_conservation_cliff(cand_xml, obs_list, require_jitter=req_jit)
        c_caus = certify_perturbation_causal_cone_cliff(
            cand_xml,
            base_obs,
            perts,
            species_numerical_jitter=jit_by_cid.get("baseline"),
            pert_numerical_jitters=jit_by_cid if jit_by_cid else None,
            require_jitter=req_jit,
        )
        c_cone = check_stoichiometric_subspace_feasibility(cand_xml, obs_list)
        cone_refuted = bool(c_cone.get("refuted", False))
        refuted = bool(c_cons.get("refuted", False) or c_caus.get("refuted", False) or cone_refuted)
        out["hard_tminus"] = {
            "refuted": refuted,
            "eligible": not refuted,
            "cons_cert": c_cons,
            "causal_cert": c_caus,
            "flux_cone": c_cone,
            "flux_cone_refuted": cone_refuted,
            "num_violated_invariants": int(len(c_cons.get("violated_invariants", []))),
            "num_zero_row_violations": int(c_cons.get("num_zero_row_violations", 0)),
            "num_multi_species_violations": int(c_cons.get("num_multi_species_violations", 0)),
            "num_missing_causal_paths": int(len(c_caus.get("missing_causal_paths", []))),
        }

    return out


# ---------------------------------------------------------------------------
# 5. Bijective Opaque Episode Relabeler & Automated Zero-Identifier-Leak Auditor
# ---------------------------------------------------------------------------

def _opaque_natural_key(sym: str) -> tuple[str, int, str]:
    m = re.match(r"^([A-Za-z_]+)(\d+)$", sym)
    if m:
        return (m.group(1), int(m.group(2)), sym)
    return (sym, 0, sym)


_SYMBOL_BEARING_SBASE_TYPES: tuple[type, ...] = tuple(
    t
    for t in (
        getattr(libsbml, "Model", None),
        getattr(libsbml, "UnitDefinition", None),
        getattr(libsbml, "FunctionDefinition", None),
        getattr(libsbml, "CompartmentType", None),
        getattr(libsbml, "SpeciesType", None),
        getattr(libsbml, "Compartment", None),
        getattr(libsbml, "Species", None),
        getattr(libsbml, "Parameter", None),
        getattr(libsbml, "LocalParameter", None),
        getattr(libsbml, "Reaction", None),
        getattr(libsbml, "SimpleSpeciesReference", None),
        getattr(libsbml, "Event", None),
    )
    if t is not None
)

_RESERVED_SBML_XML_TOKENS: frozenset[str] = frozenset({
    "sbml", "model", "compartment", "species", "parameter", "reaction", "unit",
    "math", "apply", "times", "plus", "minus", "divide", "power", "lambda", "bvar",
    "ci", "cn", "sep", "true", "false", "constant", "reversible", "fast",
    "size", "value", "level", "version", "xmlns", "stoichiometry", "units",
    "kind", "exponent", "scale", "multiplier", "initialConcentration", "initialAmount",
    "boundaryCondition", "hasOnlySubstanceUnits", "spatialDimensions", "substanceUnits",
    "timeUnits", "volumeUnits", "areaUnits", "lengthUnits", "extentUnits", "conversionFactor",
    "kineticLaw", "trigger", "delay", "priority", "initialValue", "persistent",
    "useValuesFromTriggerTime", "variable", "symbol", "outside", "xml", "encoding",
})


def _strip_sbase_metadata(obj: Any) -> None:
    # libSBML Layout.unsetName() clears its required ID, even on an unnamed layout.
    if obj.isSetName():
        obj.setName("")
    for fn in ("unsetNotes", "unsetAnnotation", "unsetMetaId", "unsetSBOTerm", "unsetMessage"):
        if hasattr(obj, fn):
            try:
                getattr(obj, fn)()
            except Exception:
                pass


def _strip_all_doc_metadata(doc: libsbml.SBMLDocument) -> None:
    """
    Tree-wide metadata scrubber closing Pass 2 P0-1:
      - Iterates `doc`, `model`, and EVERY `SBase` in `doc.getListOfAllElements()` (including
        all `<listOf*>` containers, rules, initialAssignments, constraints, kineticLaws, units, etc.).
      - Unsets `name`, `notes`, `annotation`, `metaid`, `sboTerm`, `message`, and any optional L3V2
        `id` attributes on core non-symbol containers. Extensions own their ID requirements.
    """
    _strip_sbase_metadata(doc)
    m = doc.getModel()
    if m is not None:
        _strip_sbase_metadata(m)
    all_els = doc.getListOfAllElements()
    if all_els is not None:
        for idx in range(all_els.getSize()):
            el = all_els.get(idx)
            if el is None:
                continue
            _strip_sbase_metadata(el)
            if el.getPackageName() in ("", "core") and not isinstance(el, _SYMBOL_BEARING_SBASE_TYPES):
                if hasattr(el, "isSetIdAttribute") and el.isSetIdAttribute():
                    try:
                        el.unsetIdAttribute()
                    except Exception:
                        pass
                if hasattr(el, "isSetId") and el.isSetId():
                    try:
                        el.unsetId()
                    except Exception:
                        pass


def _rename_ast_symbols(
    node: libsbml.ASTNode | None,
    sym_map: dict[str, str],
    func_map: dict[str, str] | None = None,
    *,
    strip_ast_attrs: bool = False,
) -> None:
    if node is None:
        return
    if strip_ast_attrs:
        for fn in ("unsetId", "unsetClass", "unsetStyle"):
            if hasattr(node, fn):
                try:
                    getattr(node, fn)()
                except Exception:
                    pass
    t = node.getType()
    if t == libsbml.AST_NAME:
        nm = node.getName()
        if nm and nm in sym_map:
            _check_sbml_ok(node.setName(sym_map[nm]), f"AST.rename({nm})")
    elif t == libsbml.AST_FUNCTION and func_map:
        fn = node.getName()
        if fn and fn in func_map:
            _check_sbml_ok(node.setName(func_map[fn]), f"AST.renameFunc({fn})")
    for i in range(node.getNumChildren()):
        _rename_ast_symbols(node.getChild(i), sym_map, func_map, strip_ast_attrs=strip_ast_attrs)


class OpaqueEpisodeRelabeler:
    """
    Deterministic bijective SBML & observation de-identifier closing `03_web_diagnosis.md` P1-1:
      - Maps `model_id -> episode_handle` (e.g. `EPISODE_01`), `model.id -> M_opaque`,
        compartments `C0, C1, ...`, species `S0, S1, ...`, parameters `P0, P1, ...`,
        reactions `R0, R1, ...`, unitDefinitions `U0, U1, ...`, functionDefinitions `FD0, FD1, ...`,
        events `E0, E1, ...`, rules, initialAssignments, MathML `<ci>` & function nodes,
        action menu `condition_id`s (`S0=0.5`), and observation dicts.
      - Permutes & sorts species/actions by domain-hashed opaque keys so original XML/alphabetical
        identifier order NEVER leaks into tie-breaks!
      - Provides `unmap_sbml_xml` strictly for deferred scorer evaluation and
        `audit_zero_identifier_leak` verifying ZERO occurrences of `BIOMD`, `original_model_id`,
        or any original SBML identifier (`>= 3` chars) across prompts, action menus, and receipts!
    """

    def __init__(
        self,
        partial_xml: str,
        model_id: str,
        episode_index: int = 1,
        episode_handle: str | None = None,
        salt: str = "hegel_v2_scigym_v21_opaque_relabel_v1",
        action_menu: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        self._original_partial_xml = partial_xml
        self._original_model_id = str(model_id).strip()
        self._salt = str(salt)

        if episode_handle is not None:
            eh = str(episode_handle).strip()
            if "biomd" in eh.lower() or (self._original_model_id and self._original_model_id.lower() in eh.lower()):
                raise ValueError(f"episode_handle must not contain BIOMD or original model_id: {eh!r}")
            self.episode_handle = eh
        else:
            self.episode_handle = f"EPISODE_{int(episode_index):02d}"

        doc = libsbml.readSBMLFromString(partial_xml)
        _validate_sbml_doc(doc)
        m = doc.getModel()
        self._orig_sbml_model_id: str = m.getId() if m.isSetId() else ""

        def _order_by_hash(cat: str, orig_ids: list[str]) -> list[str]:
            return sorted(
                orig_ids,
                key=lambda oid: (
                    hashlib.sha256(f"{self._salt}|{self._original_model_id}|{cat}|{oid}".encode("utf-8")).hexdigest(),
                    oid,
                ),
            )

        orig_uds = [
            m.getUnitDefinition(i).getId()
            for i in range(m.getNumUnitDefinitions())
            if m.getUnitDefinition(i).getId() and m.getUnitDefinition(i).getId() not in _SBML_BASE_UNITS
        ]
        orig_fds = [m.getFunctionDefinition(i).getId() for i in range(m.getNumFunctionDefinitions()) if m.getFunctionDefinition(i).getId()]
        orig_cts = [m.getCompartmentType(i).getId() for i in range(m.getNumCompartmentTypes()) if m.getCompartmentType(i).getId()] if hasattr(m, "getNumCompartmentTypes") else []
        orig_sts = [m.getSpeciesType(i).getId() for i in range(m.getNumSpeciesTypes()) if m.getSpeciesType(i).getId()] if hasattr(m, "getNumSpeciesTypes") else []
        orig_comps = [m.getCompartment(i).getId() for i in range(m.getNumCompartments()) if m.getCompartment(i).getId()]
        orig_sps = [m.getSpecies(i).getId() for i in range(m.getNumSpecies()) if m.getSpecies(i).getId()]
        orig_params = [m.getParameter(i).getId() for i in range(m.getNumParameters()) if m.getParameter(i).getId()]
        orig_rxns = [m.getReaction(i).getId() for i in range(m.getNumReactions()) if m.getReaction(i).getId()]
        self._orig_retained_rxn_order: list[str] = list(orig_rxns)
        orig_evs = [m.getEvent(i).getId() for i in range(m.getNumEvents()) if m.getEvent(i).getId()]

        orig_srs: list[str] = []
        orig_mrs: list[str] = []
        for i in range(m.getNumReactions()):
            r = m.getReaction(i)
            for j in range(r.getNumReactants()):
                if r.getReactant(j).isSetId() and r.getReactant(j).getId():
                    orig_srs.append(r.getReactant(j).getId())
            for j in range(r.getNumProducts()):
                if r.getProduct(j).isSetId() and r.getProduct(j).getId():
                    orig_srs.append(r.getProduct(j).getId())
            for j in range(r.getNumModifiers()):
                if r.getModifier(j).isSetId() and r.getModifier(j).getId():
                    orig_mrs.append(r.getModifier(j).getId())

        self._ud_orig_to_rel = {oid: f"U{k}" for k, oid in enumerate(_order_by_hash("ud", orig_uds))}
        self._ud_rel_to_orig = {v: k for k, v in self._ud_orig_to_rel.items()}

        self._fd_orig_to_rel = {oid: f"FD{k}" for k, oid in enumerate(_order_by_hash("fd", orig_fds))}
        self._fd_rel_to_orig = {v: k for k, v in self._fd_orig_to_rel.items()}

        self._ct_orig_to_rel = {oid: f"CT{k}" for k, oid in enumerate(_order_by_hash("ct", orig_cts))}
        self._ct_rel_to_orig = {v: k for k, v in self._ct_orig_to_rel.items()}

        self._st_orig_to_rel = {oid: f"ST{k}" for k, oid in enumerate(_order_by_hash("st", orig_sts))}
        self._st_rel_to_orig = {v: k for k, v in self._st_orig_to_rel.items()}

        self._comp_orig_to_rel = {oid: f"C{k}" for k, oid in enumerate(_order_by_hash("comp", orig_comps))}
        self._comp_rel_to_orig = {v: k for k, v in self._comp_orig_to_rel.items()}

        self._species_orig_to_rel = {oid: f"S{k}" for k, oid in enumerate(_order_by_hash("sp", orig_sps))}
        self._species_rel_to_orig = {v: k for k, v in self._species_orig_to_rel.items()}

        self._param_orig_to_rel = {oid: f"P{k}" for k, oid in enumerate(_order_by_hash("param", orig_params))}
        self._param_rel_to_orig = {v: k for k, v in self._param_orig_to_rel.items()}

        self._rxn_orig_to_rel = {oid: f"R{k}" for k, oid in enumerate(_order_by_hash("rxn", orig_rxns))}
        self._rxn_rel_to_orig = {v: k for k, v in self._rxn_orig_to_rel.items()}

        self._ev_orig_to_rel = {oid: f"E{k}" for k, oid in enumerate(_order_by_hash("ev", orig_evs))}
        self._ev_rel_to_orig = {v: k for k, v in self._ev_orig_to_rel.items()}

        self._sr_orig_to_rel = {oid: f"SR{k}" for k, oid in enumerate(_order_by_hash("sr", orig_srs))}
        self._sr_rel_to_orig = {v: k for k, v in self._sr_orig_to_rel.items()}

        self._mr_orig_to_rel = {oid: f"MR{k}" for k, oid in enumerate(_order_by_hash("mr", orig_mrs))}
        self._mr_rel_to_orig = {v: k for k, v in self._mr_orig_to_rel.items()}

        # Unified global SId maps (SBML global SId namespace is disjoint across comp/sp/param/rxn/ev/sr/mr/ct/st)
        self._orig_to_rel: dict[str, str] = {}
        for mp in (
            self._ct_orig_to_rel,
            self._st_orig_to_rel,
            self._comp_orig_to_rel,
            self._species_orig_to_rel,
            self._param_orig_to_rel,
            self._rxn_orig_to_rel,
            self._ev_orig_to_rel,
            self._sr_orig_to_rel,
            self._mr_orig_to_rel,
        ):
            self._orig_to_rel.update(mp)
        self._rel_to_orig: dict[str, str] = {v: k for k, v in self._orig_to_rel.items()}

        # Per-FunctionDefinition local bound-variable maps & per-Reaction local-parameter maps
        self._fd_bvar_fwd: dict[str, dict[str, str]] = {}
        self._fd_bvar_inv: dict[str, dict[str, str]] = {}
        for i in range(m.getNumFunctionDefinitions()):
            fd = m.getFunctionDefinition(i)
            oid = fd.getId()
            rel_fd = self._fd_orig_to_rel.get(oid, oid)
            b_fwd: dict[str, str] = {}
            for k in range(fd.getNumArguments()):
                arg_nm = fd.getArgument(k).getName()
                if arg_nm:
                    b_fwd[arg_nm] = f"A{k}"
            self._fd_bvar_fwd[rel_fd] = b_fwd
            self._fd_bvar_inv[rel_fd] = {v: k for k, v in b_fwd.items()}

        self._rxn_lparam_fwd: dict[str, dict[str, str]] = {}
        self._rxn_lparam_inv: dict[str, dict[str, str]] = {}
        for i in range(m.getNumReactions()):
            r = m.getReaction(i)
            rel_rid = self._rxn_orig_to_rel.get(r.getId(), f"R{i}")
            lp_fwd: dict[str, str] = {}
            if r.isSetKineticLaw():
                kl = r.getKineticLaw()
                lp_names: list[str] = []
                for j in range(kl.getNumLocalParameters()):
                    lpid = kl.getLocalParameter(j).getId()
                    if lpid and lpid not in lp_names:
                        lp_names.append(lpid)
                for j in range(kl.getNumParameters()):
                    lpid = kl.getParameter(j).getId()
                    if lpid and lpid not in lp_names:
                        lp_names.append(lpid)
                for idx_lp, lpid in enumerate(lp_names):
                    lp_fwd[lpid] = f"LP{idx_lp}"
            self._rxn_lparam_fwd[rel_rid] = lp_fwd
            self._rxn_lparam_inv[rel_rid] = {v: k for k, v in lp_fwd.items()}

        # Collect all original tokens >= 3 chars for zero-identifier-leak auditing
        all_orig_tokens: set[str] = set()
        if len(self._orig_sbml_model_id) >= 3:
            all_orig_tokens.add(self._orig_sbml_model_id)
        for mp in (
            self._ud_orig_to_rel,
            self._fd_orig_to_rel,
            self._ct_orig_to_rel,
            self._st_orig_to_rel,
            self._comp_orig_to_rel,
            self._species_orig_to_rel,
            self._param_orig_to_rel,
            self._rxn_orig_to_rel,
            self._ev_orig_to_rel,
            self._sr_orig_to_rel,
            self._mr_orig_to_rel,
        ):
            for oid, rid in mp.items():
                if len(oid) >= 3 and oid != rid:
                    all_orig_tokens.add(oid)
        for bv_mp in self._fd_bvar_fwd.values():
            for oid, rid in bv_mp.items():
                if len(oid) >= 3 and oid != rid:
                    all_orig_tokens.add(oid)
        for lp_mp in self._rxn_lparam_fwd.values():
            for oid, rid in lp_mp.items():
                if len(oid) >= 3 and oid != rid:
                    all_orig_tokens.add(oid)
        all_els_init = doc.getListOfAllElements()
        if all_els_init is not None:
            for idx_el in range(all_els_init.getSize()):
                el_init = all_els_init.get(idx_el)
                if el_init is not None and not isinstance(el_init, _SYMBOL_BEARING_SBASE_TYPES):
                    if hasattr(el_init, "isSetIdAttribute") and el_init.isSetIdAttribute():
                        cid_attr = str(el_init.getIdAttribute()).strip()
                        if len(cid_attr) >= 3 and cid_attr not in _RESERVED_SBML_XML_TOKENS:
                            all_orig_tokens.add(cid_attr)
        self._forbidden_orig_ids: tuple[str, ...] = tuple(sorted(all_orig_tokens))

        self._cid_orig_to_rel: dict[str, str] = {"baseline": "baseline"}
        self._cid_rel_to_orig: dict[str, str] = {"baseline": "baseline"}
        self.relabeled_partial_xml: str = self.map_sbml_xml(partial_xml)
        low_rel_xml = self.relabeled_partial_xml.lower()
        for forbidden_tag in ("<notes", "<annotation", "<message", "<!--"):
            if forbidden_tag in low_rel_xml:
                raise RuntimeError(
                    f"OpaqueEpisodeRelabeler failed to strip {forbidden_tag!r} from relabeled_partial_xml"
                )
        non_tag_blob = re.sub(
            r"</?[A-Za-z_][A-Za-z0-9_:.-]*|\b[A-Za-z_][A-Za-z0-9_:.-]*\s*=",
            " ",
            self.relabeled_partial_xml,
        )
        self_aud = self.audit_zero_identifier_leak(non_tag_blob)
        if not self_aud["passed"]:
            raise RuntimeError(
                f"OpaqueEpisodeRelabeler self-audit failed on relabeled_partial_xml: {self_aud['leaks']}"
            )
        self.relabeled_action_menu: list[dict[str, Any]] | None = (
            self.map_action_menu(action_menu) if action_menu is not None else None
        )

    @property
    def species_to_opaque(self) -> dict[str, str]:
        return dict(self._species_orig_to_rel)

    @property
    def opaque_to_species(self) -> dict[str, str]:
        return dict(self._species_rel_to_orig)

    @property
    def orig_to_opaque(self) -> dict[str, str]:
        return dict(self._orig_to_rel)

    @property
    def opaque_to_orig(self) -> dict[str, str]:
        return dict(self._rel_to_orig)

    def _remap_unit_attr(self, obj: Any, getter: str, is_setter_check: str, setter: str, umap: dict[str, str]) -> None:
        if hasattr(obj, is_setter_check) and getattr(obj, is_setter_check)():
            u = getattr(obj, getter)()
            if u in umap:
                _check_sbml_ok(getattr(obj, setter)(umap[u]), f"{setter}({u})")

    def map_species_id(self, orig_sid: str) -> str:
        return self._species_orig_to_rel[orig_sid]

    def unmap_species_id(self, rel_sid: str) -> str:
        return self._species_rel_to_orig[rel_sid]

    def map_symbol(self, orig_id: str) -> str:
        return self._orig_to_rel.get(orig_id, orig_id)

    def unmap_symbol(self, rel_id: str) -> str:
        return self._rel_to_orig.get(rel_id, rel_id)

    def map_sbml_xml(self, orig_xml: str) -> str:
        """Relabels an SBML XML document into opaque identifiers and canonicalizes species/compartment order."""
        doc = libsbml.readSBMLFromString(orig_xml)
        _validate_sbml_doc(doc)
        _strip_all_doc_metadata(doc)
        m = doc.getModel()
        _strip_sbase_metadata(m)
        _check_sbml_ok(m.setId("M_opaque"), "model.setId(M_opaque)")

        for attr_base in ("SubstanceUnits", "TimeUnits", "VolumeUnits", "AreaUnits", "LengthUnits", "ExtentUnits"):
            self._remap_unit_attr(m, f"get{attr_base}", f"isSet{attr_base}", f"set{attr_base}", self._ud_orig_to_rel)
        if m.isSetConversionFactor() and m.getConversionFactor() in self._orig_to_rel:
            _check_sbml_ok(m.setConversionFactor(self._orig_to_rel[m.getConversionFactor()]), "model.setConversionFactor")

        for i in range(m.getNumUnitDefinitions()):
            ud = m.getUnitDefinition(i)
            _strip_sbase_metadata(ud)
            if ud.getId() in self._ud_orig_to_rel:
                _check_sbml_ok(ud.setId(self._ud_orig_to_rel[ud.getId()]), "ud.setId")
            for j in range(ud.getNumUnits()):
                _strip_sbase_metadata(ud.getUnit(j))

        for i in range(m.getNumFunctionDefinitions()):
            fd = m.getFunctionDefinition(i)
            _strip_sbase_metadata(fd)
            rel_fd = self._fd_orig_to_rel.get(fd.getId(), fd.getId())
            if fd.getId() in self._fd_orig_to_rel:
                _check_sbml_ok(fd.setId(rel_fd), "fd.setId")
            if fd.isSetMath():
                mc = fd.getMath().deepCopy()
                local_map = dict(self._orig_to_rel)
                local_map.update(self._fd_bvar_fwd.get(rel_fd, {}))
                _rename_ast_symbols(mc, local_map, self._fd_orig_to_rel, strip_ast_attrs=True)
                _check_sbml_ok(fd.setMath(mc), "fd.setMath")

        if hasattr(m, "getNumCompartmentTypes"):
            for i in range(m.getNumCompartmentTypes()):
                ct = m.getCompartmentType(i)
                _strip_sbase_metadata(ct)
                if ct.getId() in self._ct_orig_to_rel:
                    _check_sbml_ok(ct.setId(self._ct_orig_to_rel[ct.getId()]), "ct.setId")
        if hasattr(m, "getNumSpeciesTypes"):
            for i in range(m.getNumSpeciesTypes()):
                st_obj = m.getSpeciesType(i)
                _strip_sbase_metadata(st_obj)
                if st_obj.getId() in self._st_orig_to_rel:
                    _check_sbml_ok(st_obj.setId(self._st_orig_to_rel[st_obj.getId()]), "st.setId")

        # Relabel and reorder compartments by C0, C1, ...
        comp_clones = []
        for i in range(m.getNumCompartments()):
            c = m.getCompartment(i).clone()
            _strip_sbase_metadata(c)
            if c.getId() in self._comp_orig_to_rel:
                _check_sbml_ok(c.setId(self._comp_orig_to_rel[c.getId()]), "comp.setId")
            if c.isSetOutside() and c.getOutside() in self._comp_orig_to_rel:
                _check_sbml_ok(c.setOutside(self._comp_orig_to_rel[c.getOutside()]), "comp.setOutside")
            if hasattr(c, "isSetCompartmentType") and c.isSetCompartmentType() and c.getCompartmentType() in self._ct_orig_to_rel:
                _check_sbml_ok(c.setCompartmentType(self._ct_orig_to_rel[c.getCompartmentType()]), "comp.setCT")
            self._remap_unit_attr(c, "getUnits", "isSetUnits", "setUnits", self._ud_orig_to_rel)
            comp_clones.append(c)
        while m.getNumCompartments() > 0:
            m.removeCompartment(0)
        comp_clones.sort(key=lambda c_obj: _opaque_natural_key(c_obj.getId()))
        for c_obj in comp_clones:
            _check_sbml_ok(m.addCompartment(c_obj), "model.addCompartment")

        # Relabel and reorder species by S0, S1, ... so XML order never leaks original ID positions!
        sp_clones = []
        for i in range(m.getNumSpecies()):
            s = m.getSpecies(i).clone()
            _strip_sbase_metadata(s)
            if s.getId() in self._species_orig_to_rel:
                _check_sbml_ok(s.setId(self._species_orig_to_rel[s.getId()]), "species.setId")
            if s.getCompartment() in self._comp_orig_to_rel:
                _check_sbml_ok(s.setCompartment(self._comp_orig_to_rel[s.getCompartment()]), "species.setCompartment")
            if hasattr(s, "isSetSpeciesType") and s.isSetSpeciesType() and s.getSpeciesType() in self._st_orig_to_rel:
                _check_sbml_ok(s.setSpeciesType(self._st_orig_to_rel[s.getSpeciesType()]), "species.setST")
            if s.isSetConversionFactor() and s.getConversionFactor() in self._orig_to_rel:
                _check_sbml_ok(s.setConversionFactor(self._orig_to_rel[s.getConversionFactor()]), "species.setCF")
            self._remap_unit_attr(s, "getSubstanceUnits", "isSetSubstanceUnits", "setSubstanceUnits", self._ud_orig_to_rel)
            self._remap_unit_attr(s, "getSpatialSizeUnits", "isSetSpatialSizeUnits", "setSpatialSizeUnits", self._ud_orig_to_rel)
            sp_clones.append(s)
        while m.getNumSpecies() > 0:
            m.removeSpecies(0)
        sp_clones.sort(key=lambda s_obj: _opaque_natural_key(s_obj.getId()))
        for s_obj in sp_clones:
            _check_sbml_ok(m.addSpecies(s_obj), "model.addSpecies")

        # Relabel and reorder global parameters by P0, P1, ...
        param_clones = []
        for i in range(m.getNumParameters()):
            p = m.getParameter(i).clone()
            _strip_sbase_metadata(p)
            if p.getId() in self._param_orig_to_rel:
                _check_sbml_ok(p.setId(self._param_orig_to_rel[p.getId()]), "param.setId")
            self._remap_unit_attr(p, "getUnits", "isSetUnits", "setUnits", self._ud_orig_to_rel)
            param_clones.append(p)
        while m.getNumParameters() > 0:
            m.removeParameter(0)
        param_clones.sort(key=lambda p_obj: _opaque_natural_key(p_obj.getId()))
        for p_obj in param_clones:
            _check_sbml_ok(m.addParameter(p_obj), "model.addParameter")

        for i in range(m.getNumInitialAssignments()):
            ia = m.getInitialAssignment(i)
            _strip_sbase_metadata(ia)
            if ia.getSymbol() in self._orig_to_rel:
                _check_sbml_ok(ia.setSymbol(self._orig_to_rel[ia.getSymbol()]), "ia.setSymbol")
            if ia.isSetMath():
                mc = ia.getMath().deepCopy()
                _rename_ast_symbols(mc, self._orig_to_rel, self._fd_orig_to_rel, strip_ast_attrs=True)
                _check_sbml_ok(ia.setMath(mc), "ia.setMath")

        for i in range(m.getNumRules()):
            ru = m.getRule(i)
            _strip_sbase_metadata(ru)
            if not ru.isAlgebraic() and ru.getVariable() in self._orig_to_rel:
                _check_sbml_ok(ru.setVariable(self._orig_to_rel[ru.getVariable()]), "rule.setVariable")
            if ru.isSetMath():
                mc = ru.getMath().deepCopy()
                _rename_ast_symbols(mc, self._orig_to_rel, self._fd_orig_to_rel, strip_ast_attrs=True)
                _check_sbml_ok(ru.setMath(mc), "rule.setMath")

        for i in range(m.getNumConstraints()):
            con = m.getConstraint(i)
            _strip_sbase_metadata(con)
            if con.isSetMath():
                mc = con.getMath().deepCopy()
                _rename_ast_symbols(mc, self._orig_to_rel, self._fd_orig_to_rel, strip_ast_attrs=True)
                _check_sbml_ok(con.setMath(mc), "constraint.setMath")

        # Relabel and reorder retained reactions by R0, R1, ... so swapping retained reactions in XML
        # produces 100% identical opaque XML and prompt scaffold_summary order!
        rxn_clones = []
        for i in range(m.getNumReactions()):
            r = m.getReaction(i).clone()
            _strip_sbase_metadata(r)
            rel_rid = self._rxn_orig_to_rel.get(r.getId(), r.getId())
            if r.getId() in self._rxn_orig_to_rel:
                _check_sbml_ok(r.setId(rel_rid), "rxn.setId")
            for j in range(r.getNumReactants()):
                sr = r.getReactant(j)
                _strip_sbase_metadata(sr)
                if sr.isSetId() and sr.getId() in self._sr_orig_to_rel:
                    _check_sbml_ok(sr.setId(self._sr_orig_to_rel[sr.getId()]), "sr.setId")
                if sr.getSpecies() in self._species_orig_to_rel:
                    _check_sbml_ok(sr.setSpecies(self._species_orig_to_rel[sr.getSpecies()]), "sr.setSpecies")
                if sr.isSetStoichiometryMath() and sr.getStoichiometryMath().isSetMath():
                    _strip_sbase_metadata(sr.getStoichiometryMath())
                    smc = sr.getStoichiometryMath().getMath().deepCopy()
                    _rename_ast_symbols(smc, self._orig_to_rel, self._fd_orig_to_rel, strip_ast_attrs=True)
                    _check_sbml_ok(sr.getStoichiometryMath().setMath(smc), "sr.setStoichMath")
            for j in range(r.getNumProducts()):
                pr = r.getProduct(j)
                _strip_sbase_metadata(pr)
                if pr.isSetId() and pr.getId() in self._sr_orig_to_rel:
                    _check_sbml_ok(pr.setId(self._sr_orig_to_rel[pr.getId()]), "pr.setId")
                if pr.getSpecies() in self._species_orig_to_rel:
                    _check_sbml_ok(pr.setSpecies(self._species_orig_to_rel[pr.getSpecies()]), "pr.setSpecies")
                if pr.isSetStoichiometryMath() and pr.getStoichiometryMath().isSetMath():
                    _strip_sbase_metadata(pr.getStoichiometryMath())
                    smc = pr.getStoichiometryMath().getMath().deepCopy()
                    _rename_ast_symbols(smc, self._orig_to_rel, self._fd_orig_to_rel, strip_ast_attrs=True)
                    _check_sbml_ok(pr.getStoichiometryMath().setMath(smc), "pr.setStoichMath")
            for j in range(r.getNumModifiers()):
                mr = r.getModifier(j)
                _strip_sbase_metadata(mr)
                if mr.isSetId() and mr.getId() in self._mr_orig_to_rel:
                    _check_sbml_ok(mr.setId(self._mr_orig_to_rel[mr.getId()]), "mr.setId")
                if mr.getSpecies() in self._species_orig_to_rel:
                    _check_sbml_ok(mr.setSpecies(self._species_orig_to_rel[mr.getSpecies()]), "mr.setSpecies")
            if r.isSetKineticLaw():
                kl = r.getKineticLaw()
                _strip_sbase_metadata(kl)
                lp_map = self._rxn_lparam_fwd.get(rel_rid, {})
                for j in range(kl.getNumLocalParameters()):
                    lp = kl.getLocalParameter(j)
                    _strip_sbase_metadata(lp)
                    if lp.getId() in lp_map:
                        _check_sbml_ok(lp.setId(lp_map[lp.getId()]), "lparam.setId")
                    self._remap_unit_attr(lp, "getUnits", "isSetUnits", "setUnits", self._ud_orig_to_rel)
                for j in range(kl.getNumParameters()):
                    lp = kl.getParameter(j)
                    _strip_sbase_metadata(lp)
                    if lp.getId() in lp_map:
                        _check_sbml_ok(lp.setId(lp_map[lp.getId()]), "klparam.setId")
                    self._remap_unit_attr(lp, "getUnits", "isSetUnits", "setUnits", self._ud_orig_to_rel)
                if kl.isSetMath():
                    mc = kl.getMath().deepCopy()
                    rxn_sym_map = dict(self._orig_to_rel)
                    rxn_sym_map.update(lp_map)  # Local params shadow global symbols in SBML
                    _rename_ast_symbols(mc, rxn_sym_map, self._fd_orig_to_rel, strip_ast_attrs=True)
                    _check_sbml_ok(kl.setMath(mc), "kl.setMath")
            rxn_clones.append(r)
        while m.getNumReactions() > 0:
            m.removeReaction(0)
        rxn_clones.sort(key=lambda r_obj: _opaque_natural_key(r_obj.getId()))
        for r_obj in rxn_clones:
            _check_sbml_ok(m.addReaction(r_obj), "model.addReaction")

        for i in range(m.getNumEvents()):
            ev = m.getEvent(i)
            _strip_sbase_metadata(ev)
            if ev.getId() and ev.getId() in self._ev_orig_to_rel:
                _check_sbml_ok(ev.setId(self._ev_orig_to_rel[ev.getId()]), "ev.setId")
            if ev.isSetTrigger() and ev.getTrigger().isSetMath():
                _strip_sbase_metadata(ev.getTrigger())
                mc = ev.getTrigger().getMath().deepCopy()
                _rename_ast_symbols(mc, self._orig_to_rel, self._fd_orig_to_rel, strip_ast_attrs=True)
                _check_sbml_ok(ev.getTrigger().setMath(mc), "ev.trigger.setMath")
            if ev.isSetDelay() and ev.getDelay().isSetMath():
                _strip_sbase_metadata(ev.getDelay())
                mc = ev.getDelay().getMath().deepCopy()
                _rename_ast_symbols(mc, self._orig_to_rel, self._fd_orig_to_rel, strip_ast_attrs=True)
                _check_sbml_ok(ev.getDelay().setMath(mc), "ev.delay.setMath")
            if ev.isSetPriority() and ev.getPriority().isSetMath():
                _strip_sbase_metadata(ev.getPriority())
                mc = ev.getPriority().getMath().deepCopy()
                _rename_ast_symbols(mc, self._orig_to_rel, self._fd_orig_to_rel, strip_ast_attrs=True)
                _check_sbml_ok(ev.getPriority().setMath(mc), "ev.priority.setMath")
            for j in range(ev.getNumEventAssignments()):
                ea = ev.getEventAssignment(j)
                _strip_sbase_metadata(ea)
                if ea.getVariable() in self._orig_to_rel:
                    _check_sbml_ok(ea.setVariable(self._orig_to_rel[ea.getVariable()]), "ea.setVariable")
                if ea.isSetMath():
                    mc = ea.getMath().deepCopy()
                    _rename_ast_symbols(mc, self._orig_to_rel, self._fd_orig_to_rel, strip_ast_attrs=True)
                    _check_sbml_ok(ea.setMath(mc), "ea.setMath")

        _strip_all_doc_metadata(doc)
        out_xml = libsbml.writeSBMLToString(doc)
        if "<!--" in out_xml:
            out_xml = re.sub(r"<!--.*?-->", "", out_xml, flags=re.DOTALL)
        _validate_sbml_doc(libsbml.readSBMLFromString(out_xml))
        return out_xml

    def unmap_sbml_xml(self, relabeled_pred_xml: str) -> str:
        """
        Strictly evaluator/scorer-side inverse map: translates a locked relabeled prediction SBML XML
        back to the original SBML symbol namespace while avoiding any ID collision between newly added
        parameters/reactions and restored scaffold identifiers.
        """
        doc = libsbml.readSBMLFromString(relabeled_pred_xml)
        _validate_sbml_doc(doc)
        m = doc.getModel()
        if self._orig_sbml_model_id:
            _check_sbml_ok(m.setId(self._orig_sbml_model_id), "unmap.model.setId")
        else:
            m.unsetId()

        reserved_orig_ids = set(self._orig_to_rel.keys()) | set(self._fd_orig_to_rel.keys()) | set(self._ud_orig_to_rel.keys())
        if self._orig_sbml_model_id:
            reserved_orig_ids.add(self._orig_sbml_model_id)

        # Rename any newly added global parameter or reaction whose ID accidentally collides with a restored original ID
        added_collision_map: dict[str, str] = {}
        for i in range(m.getNumParameters()):
            pid = m.getParameter(i).getId()
            if pid not in self._param_rel_to_orig and pid in reserved_orig_ids:
                safe = f"hv21_p_{pid}"
                while safe in reserved_orig_ids or m.getParameter(safe) is not None:
                    safe += "_x"
                added_collision_map[pid] = safe
                reserved_orig_ids.add(safe)
                _check_sbml_ok(m.getParameter(i).setId(safe), "unmap.collision.param")

        for i in range(m.getNumReactions()):
            rid = m.getReaction(i).getId()
            if rid not in self._rxn_rel_to_orig and rid in reserved_orig_ids:
                safe = f"hv21_r_{rid}"
                while safe in reserved_orig_ids or m.getReaction(safe) is not None:
                    safe += "_x"
                added_collision_map[rid] = safe
                reserved_orig_ids.add(safe)
                _check_sbml_ok(m.getReaction(i).setId(safe), "unmap.collision.rxn")

        inv_sym_map = dict(added_collision_map)
        inv_sym_map.update(self._rel_to_orig)

        for attr_base in ("SubstanceUnits", "TimeUnits", "VolumeUnits", "AreaUnits", "LengthUnits", "ExtentUnits"):
            self._remap_unit_attr(m, f"get{attr_base}", f"isSet{attr_base}", f"set{attr_base}", self._ud_rel_to_orig)
        if m.isSetConversionFactor() and m.getConversionFactor() in inv_sym_map:
            _check_sbml_ok(m.setConversionFactor(inv_sym_map[m.getConversionFactor()]), "unmap.model.setCF")

        for i in range(m.getNumUnitDefinitions()):
            ud = m.getUnitDefinition(i)
            if ud.getId() in self._ud_rel_to_orig:
                _check_sbml_ok(ud.setId(self._ud_rel_to_orig[ud.getId()]), "unmap.ud.setId")

        for i in range(m.getNumFunctionDefinitions()):
            fd = m.getFunctionDefinition(i)
            rel_fd = fd.getId()
            if rel_fd in self._fd_rel_to_orig:
                _check_sbml_ok(fd.setId(self._fd_rel_to_orig[rel_fd]), "unmap.fd.setId")
            if fd.isSetMath():
                mc = fd.getMath().deepCopy()
                local_inv = dict(inv_sym_map)
                local_inv.update(self._fd_bvar_inv.get(rel_fd, {}))
                _rename_ast_symbols(mc, local_inv, self._fd_rel_to_orig)
                _check_sbml_ok(fd.setMath(mc), "unmap.fd.setMath")

        if hasattr(m, "getNumCompartmentTypes"):
            for i in range(m.getNumCompartmentTypes()):
                ct = m.getCompartmentType(i)
                if ct.getId() in self._ct_rel_to_orig:
                    _check_sbml_ok(ct.setId(self._ct_rel_to_orig[ct.getId()]), "unmap.ct.setId")
        if hasattr(m, "getNumSpeciesTypes"):
            for i in range(m.getNumSpeciesTypes()):
                st_obj = m.getSpeciesType(i)
                if st_obj.getId() in self._st_rel_to_orig:
                    _check_sbml_ok(st_obj.setId(self._st_rel_to_orig[st_obj.getId()]), "unmap.st.setId")

        for i in range(m.getNumCompartments()):
            c = m.getCompartment(i)
            if c.getId() in self._comp_rel_to_orig:
                _check_sbml_ok(c.setId(self._comp_rel_to_orig[c.getId()]), "unmap.comp.setId")
            if c.isSetOutside() and c.getOutside() in self._comp_rel_to_orig:
                _check_sbml_ok(c.setOutside(self._comp_rel_to_orig[c.getOutside()]), "unmap.comp.setOutside")
            if hasattr(c, "isSetCompartmentType") and c.isSetCompartmentType() and c.getCompartmentType() in self._ct_rel_to_orig:
                _check_sbml_ok(c.setCompartmentType(self._ct_rel_to_orig[c.getCompartmentType()]), "unmap.comp.setCT")
            self._remap_unit_attr(c, "getUnits", "isSetUnits", "setUnits", self._ud_rel_to_orig)

        for i in range(m.getNumSpecies()):
            s = m.getSpecies(i)
            if s.getId() in self._species_rel_to_orig:
                _check_sbml_ok(s.setId(self._species_rel_to_orig[s.getId()]), "unmap.species.setId")
            if s.getCompartment() in self._comp_rel_to_orig:
                _check_sbml_ok(s.setCompartment(self._comp_rel_to_orig[s.getCompartment()]), "unmap.species.setComp")
            if hasattr(s, "isSetSpeciesType") and s.isSetSpeciesType() and s.getSpeciesType() in self._st_rel_to_orig:
                _check_sbml_ok(s.setSpeciesType(self._st_rel_to_orig[s.getSpeciesType()]), "unmap.species.setST")
            if s.isSetConversionFactor() and s.getConversionFactor() in inv_sym_map:
                _check_sbml_ok(s.setConversionFactor(inv_sym_map[s.getConversionFactor()]), "unmap.species.setCF")
            self._remap_unit_attr(s, "getSubstanceUnits", "isSetSubstanceUnits", "setSubstanceUnits", self._ud_rel_to_orig)
            self._remap_unit_attr(s, "getSpatialSizeUnits", "isSetSpatialSizeUnits", "setSpatialSizeUnits", self._ud_rel_to_orig)

        for i in range(m.getNumParameters()):
            p = m.getParameter(i)
            if p.getId() in self._param_rel_to_orig:
                _check_sbml_ok(p.setId(self._param_rel_to_orig[p.getId()]), "unmap.param.setId")
            self._remap_unit_attr(p, "getUnits", "isSetUnits", "setUnits", self._ud_rel_to_orig)

        for i in range(m.getNumInitialAssignments()):
            ia = m.getInitialAssignment(i)
            if ia.getSymbol() in inv_sym_map:
                _check_sbml_ok(ia.setSymbol(inv_sym_map[ia.getSymbol()]), "unmap.ia.setSymbol")
            if ia.isSetMath():
                mc = ia.getMath().deepCopy()
                _rename_ast_symbols(mc, inv_sym_map, self._fd_rel_to_orig)
                _check_sbml_ok(ia.setMath(mc), "unmap.ia.setMath")

        for i in range(m.getNumRules()):
            ru = m.getRule(i)
            if not ru.isAlgebraic() and ru.getVariable() in inv_sym_map:
                _check_sbml_ok(ru.setVariable(inv_sym_map[ru.getVariable()]), "unmap.rule.setVariable")
            if ru.isSetMath():
                mc = ru.getMath().deepCopy()
                _rename_ast_symbols(mc, inv_sym_map, self._fd_rel_to_orig)
                _check_sbml_ok(ru.setMath(mc), "unmap.rule.setMath")

        for i in range(m.getNumReactions()):
            r = m.getReaction(i)
            rel_rid = r.getId()
            if rel_rid in self._rxn_rel_to_orig:
                _check_sbml_ok(r.setId(self._rxn_rel_to_orig[rel_rid]), "unmap.rxn.setId")
            for j in range(r.getNumReactants()):
                sr = r.getReactant(j)
                if sr.getId() and sr.getId() in self._sr_rel_to_orig:
                    _check_sbml_ok(sr.setId(self._sr_rel_to_orig[sr.getId()]), "unmap.sr.setId")
                if sr.getSpecies() in self._species_rel_to_orig:
                    _check_sbml_ok(sr.setSpecies(self._species_rel_to_orig[sr.getSpecies()]), "unmap.sr.setSpecies")
                if sr.isSetStoichiometryMath() and sr.getStoichiometryMath().isSetMath():
                    smc = sr.getStoichiometryMath().getMath().deepCopy()
                    _rename_ast_symbols(smc, inv_sym_map, self._fd_rel_to_orig)
                    _check_sbml_ok(sr.getStoichiometryMath().setMath(smc), "unmap.sr.setStoichMath")
            for j in range(r.getNumProducts()):
                pr = r.getProduct(j)
                if pr.getId() and pr.getId() in self._sr_rel_to_orig:
                    _check_sbml_ok(pr.setId(self._sr_rel_to_orig[pr.getId()]), "unmap.pr.setId")
                if pr.getSpecies() in self._species_rel_to_orig:
                    _check_sbml_ok(pr.setSpecies(self._species_rel_to_orig[pr.getSpecies()]), "unmap.pr.setSpecies")
                if pr.isSetStoichiometryMath() and pr.getStoichiometryMath().isSetMath():
                    smc = pr.getStoichiometryMath().getMath().deepCopy()
                    _rename_ast_symbols(smc, inv_sym_map, self._fd_rel_to_orig)
                    _check_sbml_ok(pr.getStoichiometryMath().setMath(smc), "unmap.pr.setStoichMath")
            for j in range(r.getNumModifiers()):
                mr = r.getModifier(j)
                if mr.isSetId() and mr.getId() in self._mr_rel_to_orig:
                    _check_sbml_ok(mr.setId(self._mr_rel_to_orig[mr.getId()]), "unmap.mr.setId")
                if mr.getSpecies() in self._species_rel_to_orig:
                    _check_sbml_ok(mr.setSpecies(self._species_rel_to_orig[mr.getSpecies()]), "unmap.mr.setSpecies")
            if r.isSetKineticLaw():
                kl = r.getKineticLaw()
                lp_inv = self._rxn_lparam_inv.get(rel_rid, {})
                for j in range(kl.getNumLocalParameters()):
                    lp = kl.getLocalParameter(j)
                    if lp.getId() in lp_inv:
                        _check_sbml_ok(lp.setId(lp_inv[lp.getId()]), "unmap.lparam.setId")
                    self._remap_unit_attr(lp, "getUnits", "isSetUnits", "setUnits", self._ud_rel_to_orig)
                for j in range(kl.getNumParameters()):
                    lp = kl.getParameter(j)
                    if lp.getId() in lp_inv:
                        _check_sbml_ok(lp.setId(lp_inv[lp.getId()]), "unmap.klparam.setId")
                    self._remap_unit_attr(lp, "getUnits", "isSetUnits", "setUnits", self._ud_rel_to_orig)
                if kl.isSetMath():
                    mc = kl.getMath().deepCopy()
                    rxn_inv = dict(inv_sym_map)
                    rxn_inv.update(lp_inv)
                    _rename_ast_symbols(mc, rxn_inv, self._fd_rel_to_orig)
                    _check_sbml_ok(kl.setMath(mc), "unmap.kl.setMath")

        # Restore original retained reaction order followed by newly added reactions
        if self._orig_retained_rxn_order and m.getNumReactions() > 1:
            orig_pos = {rid: idx for idx, rid in enumerate(self._orig_retained_rxn_order)}
            unmapped_clones = [(i, m.getReaction(i).clone()) for i in range(m.getNumReactions())]
            while m.getNumReactions() > 0:
                m.removeReaction(0)
            unmapped_clones.sort(
                key=lambda pair: (0, orig_pos[pair[1].getId()]) if pair[1].getId() in orig_pos else (1, pair[0])
            )
            for _, r_obj in unmapped_clones:
                _check_sbml_ok(m.addReaction(r_obj), "unmap.model.addReaction")

        for i in range(m.getNumEvents()):
            ev = m.getEvent(i)
            if ev.getId() and ev.getId() in self._ev_rel_to_orig:
                _check_sbml_ok(ev.setId(self._ev_rel_to_orig[ev.getId()]), "unmap.ev.setId")
            if ev.isSetTrigger() and ev.getTrigger().isSetMath():
                mc = ev.getTrigger().getMath().deepCopy()
                _rename_ast_symbols(mc, inv_sym_map, self._fd_rel_to_orig)
                _check_sbml_ok(ev.getTrigger().setMath(mc), "unmap.ev.trigger")
            if ev.isSetDelay() and ev.getDelay().isSetMath():
                mc = ev.getDelay().getMath().deepCopy()
                _rename_ast_symbols(mc, inv_sym_map, self._fd_rel_to_orig)
                _check_sbml_ok(ev.getDelay().setMath(mc), "unmap.ev.delay")
            if ev.isSetPriority() and ev.getPriority().isSetMath():
                mc = ev.getPriority().getMath().deepCopy()
                _rename_ast_symbols(mc, inv_sym_map, self._fd_rel_to_orig)
                _check_sbml_ok(ev.getPriority().setMath(mc), "unmap.ev.priority")
            for j in range(ev.getNumEventAssignments()):
                ea = ev.getEventAssignment(j)
                if ea.getVariable() in inv_sym_map:
                    _check_sbml_ok(ea.setVariable(inv_sym_map[ea.getVariable()]), "unmap.ea.setVar")
                if ea.isSetMath():
                    mc = ea.getMath().deepCopy()
                    _rename_ast_symbols(mc, inv_sym_map, self._fd_rel_to_orig)
                    _check_sbml_ok(ea.setMath(mc), "unmap.ea.setMath")

        out_xml = libsbml.writeSBMLToString(doc)
        _validate_sbml_doc(libsbml.readSBMLFromString(out_xml))
        return out_xml

    def map_overrides(self, overrides: dict[str, float] | None) -> dict[str, float]:
        if not overrides:
            return {}
        items = [(self._species_orig_to_rel[str(k)], float(v)) for k, v in overrides.items()]
        items.sort(key=lambda kv: _opaque_natural_key(kv[0]))
        return dict(items)

    def unmap_overrides(self, rel_overrides: dict[str, float] | None) -> dict[str, float]:
        if not rel_overrides:
            return {}
        items = [(self._species_rel_to_orig[str(k)], float(v)) for k, v in rel_overrides.items()]
        items.sort(key=lambda kv: kv[0])
        return dict(items)

    def map_condition_id(self, orig_cid: str) -> str:
        cid = str(orig_cid).strip()
        if cid in self._cid_orig_to_rel:
            return self._cid_orig_to_rel[cid]
        if not cid or cid == "baseline":
            return "baseline"
        ov: dict[str, float] = {}
        for part in cid.split("|"):
            if "=" not in part:
                raise ValueError(f"Unrecognized condition_id format: {orig_cid!r}")
            sp_raw, val_raw = part.split("=", 1)
            rel_sp = self._species_orig_to_rel[sp_raw.strip()]
            ov[rel_sp] = float(val_raw)
        ordered = sorted(ov.items(), key=lambda kv: _opaque_natural_key(kv[0]))
        rel_cid = "|".join(f"{k}={float(v):.12g}" for k, v in ordered)
        self._cid_orig_to_rel[cid] = rel_cid
        self._cid_rel_to_orig[rel_cid] = cid
        return rel_cid

    def unmap_condition_id(self, rel_cid: str) -> str:
        cid = str(rel_cid).strip()
        if cid in self._cid_rel_to_orig:
            return self._cid_rel_to_orig[cid]
        if not cid or cid == "baseline":
            return "baseline"
        orig_ov: dict[str, float] = {}
        for part in cid.split("|"):
            if "=" not in part:
                raise ValueError(f"Unrecognized relabeled condition_id format: {rel_cid!r}")
            sp_raw, val_raw = part.split("=", 1)
            orig_sp = self._species_rel_to_orig[sp_raw.strip()]
            orig_ov[orig_sp] = float(val_raw)
        orig_cid = make_condition_id(orig_ov)
        self._cid_rel_to_orig[cid] = orig_cid
        self._cid_orig_to_rel[orig_cid] = cid
        return orig_cid

    def map_action_menu(self, action_menu: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Relabels every action menu item and sorts deterministically by `(opaque_species_key, dose, condition_id)`
        so original species identifier order NEVER leaks into menu indices or fallback probe selection!
        """
        mapped: list[dict[str, Any]] = []
        for act in action_menu:
            orig_cid = str(act["condition_id"])
            rel_sp = self._species_orig_to_rel[str(act["species"])]
            dose = float(act["dose"])
            rel_ov = self.map_overrides(act.get("overrides") or {str(act["species"]): dose})
            rel_cid = self.map_condition_id(orig_cid)
            self._cid_orig_to_rel[orig_cid] = rel_cid
            self._cid_rel_to_orig[rel_cid] = orig_cid
            mapped.append({
                "condition_id": rel_cid,
                "species": rel_sp,
                "dose": dose,
                "overrides": rel_ov,
            })
        mapped.sort(key=lambda a: (_opaque_natural_key(a["species"]), float(a["dose"]), a["condition_id"]))
        return mapped

    def map_observation(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Relabels an observation dict completely into opaque species/condition keys sorted by opaque ID."""
        rel_cid = self.map_condition_id(str(obs.get("condition_id", "baseline")))
        rel_fids = sorted(
            (self._species_orig_to_rel[str(s)] for s in obs.get("floating_species", [])),
            key=_opaque_natural_key,
        )

        def _map_sp_dict(d: dict[str, Any] | None, copy_arr: bool = False) -> dict[str, Any]:
            if not isinstance(d, dict):
                return {}
            pairs = []
            for k, v in d.items():
                rk = self._species_orig_to_rel.get(str(k), self._orig_to_rel.get(str(k), str(k)))
                rv = np.asarray(v, dtype=np.float64).copy() if copy_arr else float(v)
                pairs.append((rk, rv))
            pairs.sort(key=lambda kv: _opaque_natural_key(kv[0]))
            return dict(pairs)

        out: dict[str, Any] = {
            "condition_id": rel_cid,
            "overrides": self.map_overrides(obs.get("overrides")),
            "time": np.asarray(obs["time"], dtype=np.float64).copy() if "time" in obs else np.zeros(0, dtype=np.float64),
            "floating_species": rel_fids,
            "conc": _map_sp_dict(obs.get("conc"), copy_arr=True),
            "amount": _map_sp_dict(obs.get("amount"), copy_arr=True),
            "abstained_amount_species": sorted(
                (self._species_orig_to_rel.get(str(s), str(s)) for s in obs.get("abstained_amount_species", [])),
                key=_opaque_natural_key,
            ),
            "realized_initial_conc": _map_sp_dict(obs.get("realized_initial_conc"), copy_arr=False),
            "numerical_jitter": _map_sp_dict(obs.get("numerical_jitter"), copy_arr=False),
            "used_stiff_fallback": bool(obs.get("used_stiff_fallback", False)),
        }
        if "initial_conc" in obs and isinstance(obs["initial_conc"], dict):
            out["initial_conc"] = _map_sp_dict(obs["initial_conc"], copy_arr=False)
        return out

    def wrap_broker(self, broker: Any) -> "OpaqueRelabeledBrokerProxy":
        return OpaqueRelabeledBrokerProxy(broker, self)

    def audit_zero_identifier_leak(
        self,
        rendered_prompts: Any,
        action_menu: Any = None,
        receipts: Any = None,
    ) -> dict[str, Any]:
        """
        Automated zero-identifier-leak auditor checking `rendered_prompts`, `action_menu`, and `receipts`
        for ZERO occurrences of:
          1. `BIOMD` (case-insensitive substring),
          2. `original_model_id` (case-insensitive substring),
          3. Any original SBML compartment/species/parameter/reaction/unit/function/event identifier (`>= 3` chars).
        """
        def _to_text(obj: Any) -> str:
            if obj is None:
                return ""
            if isinstance(obj, str):
                return obj
            try:
                return json.dumps(obj, default=str, ensure_ascii=False, sort_keys=True)
            except Exception:
                return str(obj)

        sections = (
            ("prompts", _to_text(rendered_prompts)),
            ("action_menu", _to_text(action_menu)),
            ("receipts", _to_text(receipts)),
        )
        leaks: list[dict[str, str]] = []
        has_biomd = False
        has_mid = False
        orig_mid = self._original_model_id

        for sec_name, text in sections:
            if not text:
                continue
            low = text.lower()
            if "biomd" in low:
                has_biomd = True
                leaks.append({"source": sec_name, "kind": "biomd_accession_substring", "token": "BIOMD"})
            if len(orig_mid) >= 3 and orig_mid.lower() != self.episode_handle.lower() and orig_mid.lower() in low:
                has_mid = True
                leaks.append({"source": sec_name, "kind": "original_model_id", "token": "<redacted_model_id>"})
            for orig_id in self._forbidden_orig_ids:
                pat = r"(?<![A-Za-z0-9_])" + re.escape(orig_id) + r"(?![A-Za-z0-9_])"
                if re.search(pat, text):
                    leaks.append({"source": sec_name, "kind": "original_sbml_identifier", "token": orig_id})

        passed = (len(leaks) == 0)
        return {
            "passed": passed,
            "ok": passed,
            "leak_free": passed,
            "zero_leaks": passed,
            "leak_count": len(leaks),
            "biomd_leak": has_biomd,
            "model_id_leak": has_mid,
            "checked_original_id_count": len(self._forbidden_orig_ids),
            "episode_handle": self.episode_handle,
            "leaks": leaks,
        }


class OpaqueRelabeledBrokerProxy:
    """
    Opaque-relabeled wrapper around `ExperimentBroker` / `ControllerSafeBrokerProxy` exposing ONLY
    `episode_handle`, `relabeled_partial_xml`, relabeled `action_menu`, and relabeled `observations`,
    while unmapping `request_perturbation` condition IDs and candidate simulation overrides seamlessly!
    """

    def __init__(self, inner_broker: Any, relabeler: OpaqueEpisodeRelabeler) -> None:
        self._inner = inner_broker
        self.relabeler = relabeler
        self.episode_handle = relabeler.episode_handle
        self._relabeled_menu = relabeler.map_action_menu(inner_broker.action_menu)
        self._locked_relabeled_xml: str | None = None

    @property
    def partial_xml(self) -> str:
        return self.relabeler.relabeled_partial_xml

    @property
    def sedml(self) -> SedmlSpec:
        return self._inner.sedml

    @property
    def budget(self) -> Any:
        return self._inner.budget

    @property
    def action_menu(self) -> list[dict[str, Any]]:
        return list(self._relabeled_menu)

    @property
    def observations(self) -> list[dict[str, Any]]:
        return [self.relabeler.map_observation(o) for o in self._inner.observations]

    @property
    def jitter_by_cid(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for orig_cid, jmap in self._inner.jitter_by_cid.items():
            rel_cid = self.relabeler.map_condition_id(orig_cid)
            pairs = [
                (self.relabeler.map_species_id(sp), float(val))
                for sp, val in jmap.items()
                if sp in self.relabeler._species_orig_to_rel
            ]
            pairs.sort(key=lambda kv: _opaque_natural_key(kv[0]))
            out[rel_cid] = dict(pairs)
        return out

    @property
    def probe_log(self) -> list[dict[str, Any]]:
        out = []
        for rec in self._inner.probe_log:
            rc = dict(rec)
            if "condition_id" in rc:
                try:
                    rc["condition_id"] = self.relabeler.map_condition_id(str(rc["condition_id"]))
                except Exception:
                    pass
            out.append(rc)
        return out

    @property
    def locked(self) -> bool:
        return bool(self._inner.locked)

    @property
    def is_locked(self) -> bool:
        return bool(self._inner.locked)

    @property
    def abstained(self) -> bool:
        return bool(self._inner.abstained)

    @property
    def locked_relabeled_xml(self) -> str | None:
        return self._locked_relabeled_xml

    @property
    def locked_submission_xml(self) -> str | None:
        return self._inner.locked_submission_xml

    @property
    def locked_submission_sha256(self) -> str | None:
        return self._inner.locked_submission_sha256

    def get_baseline(self) -> dict[str, Any]:
        obs = self._inner.get_baseline()
        return self.relabeler.map_observation(obs)

    def request_perturbation(
        self,
        rel_condition_id: str,
        prospective_note: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        try:
            orig_cid = self.relabeler.unmap_condition_id(rel_condition_id)
        except Exception:
            orig_cid = f"__illegal_relabeled_cid__:{rel_condition_id}"
        obs = self._inner.request_perturbation(orig_cid, prospective_note=prospective_note)
        return self.relabeler.map_observation(obs) if obs is not None else None

    def simulate_candidate(
        self,
        relabeled_cand_xml: str,
        overrides: dict[str, float] | None = None,
        max_points: int = 51,
        rtol: float = 1e-6,
        atol: float = 1e-10,
    ) -> dict[str, Any] | None:
        # Candidate XML is already in relabeled namespace; simulate directly in relabeled namespace!
        return self._inner.simulate_candidate(
            relabeled_cand_xml,
            overrides=overrides,
            max_points=max_points,
            rtol=rtol,
            atol=atol,
        )

    def lock_submission(self, relabeled_cand_xml: str | None) -> dict[str, Any]:
        if relabeled_cand_xml is None:
            self._locked_relabeled_xml = None
            return self._inner.lock_submission(None)
        self._locked_relabeled_xml = relabeled_cand_xml
        unmapped_xml = self.relabeler.unmap_sbml_xml(relabeled_cand_xml)
        return self._inner.lock_submission(unmapped_xml)
