#!/usr/bin/env python3
"""Stage U3 / U3.2.1 Runner — Multi-Generation Recursive Co-Evolution `S_0 -> S_1 -> ... -> S_G` (`run_u3_recursive_coevolution.py`).

One protocol, four modes (`--mode zero_token | mock_32cli | live_32cli | sensitivity_u32`), statistical unit = independent lineage.

* Lineages (strictly disjoint seed + ID namespaces): `u3z_00..03` (zero-token, G=3), `u3dev_00..11` (live pilot pool, G=4,
  with `u3dev_00..05` bit-identical to sealed U3.2 and `u3dev_06..11` disjoint via `--lineage-indices 6,7,8,9,10,11`),
  `u3conf_00..47` (live confirmation, G=4).
* Strict 4-way split per lineage (`P1-03` / `P1-05`):
  (1) explore stream (generations `0..G-1`, public observations + hierarchical active-query oracle),
  (2) `promotion[g]` (`promotion_H[g]`: frozen-knowledge promotion tranche per generation, no oracle/proposer),
  (3) `promotion_pi[g]` (disjoint decision-calibration tranche per generation WITH active-query oracle + bounded host
      structural search on write-isolated clones so `01` & `11` observe real query/allocation utility + cost differences),
  (4) sealed terminal holdout panel (evaluated post hoc on frozen checkpoints `S_0..S_G`, write-isolated clones, zero writeback).
* State continuity & isolation (`P0-01`, `P0-03`, `P1-03`, `P1-06`):
  - `panel_utility` and `decision_calibration_utility` evaluate on `theory.clone(purpose="isolated_evaluation")` + isolated
    policy copies and assert `full_checkpoint_digest()` invariance before/after every evaluation call (`P0-03`);
  - `collect_public_evidence_delta` retains ALL scheduled + active-query observations + failed query ledger costs across
    ALL 4 arms (`00/01` keep frozen initial structure + full accumulated evidence; `10/11` compare `H` promotion on the
    identical observed prefix and retain `incumbent_with_facts` on rejection; `P0-01`);
  - Full restorable `(H_g, pi_g)` generation checkpoints (`S_0..S_G`) are atomically persisted & chained per stream (`P1-03`);
  - `panel_utility` classifies scientific abstention, local stale-edge containment, and unexpected engine contract errors
    separately (`P1-06` — never masking internal exceptions as `abstained=True`).
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
from fractions import Fraction
import hashlib
import inspect
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterable, Iterator
from uuid import uuid4

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hegel_machine.cognition import cost_policy  # noqa: E402
from hegel_machine.cognition import m11_theory_state as _ts_mod  # noqa: E402
from hegel_machine.cognition import m12_revision_policy as _pol_mod  # noqa: E402
from hegel_machine.cognition.checkpoint_storage import (  # noqa: E402
    read_json_checkpoint,
    write_json_checkpoint,
)
from hegel_machine.cognition.experiment_runtime import run_process_trials  # noqa: E402
from hegel_machine.cognition.m11_benchmark_worlds import _SAFE_FEATURE_POOLS, _make_probe  # noqa: E402
from hegel_machine.cognition.m11_contracts import (  # noqa: E402
    EXECUTION_ERROR,
    EXTRAPOLATED_UNVERIFIED,
    NONFINITE,
    OUT_OF_SCOPE,
    UNEXPLAINED,
    VALID_IN_SCOPE,
    EvaluationProbe,
    TheoryPatch,
    WorldObservation,
)
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine  # noqa: E402
from hegel_machine.cognition.m11_live_llm_bridge import (  # noqa: E402
    InfraExecutionPausedError,
    IsolatedGPTTheoryProposer,
    ProposerCallReceipt,
    compute_prompt_schema_digest,
    normalize_raw_patch_portfolio,
)
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState  # noqa: E402
from hegel_machine.cognition.m12_revision_policy import (  # noqa: E402
    LearnedRevisionPolicy,
    PolicyGuidedRevisionEngine,
)
from hegel_machine.cognition.parallel_prediction import shutdown_prediction_workers  # noqa: E402

import run_u2_4_retrospective_dialectics as r24  # noqa: E402
import run_u2_wormhole_concept_validation as u2r  # noqa: E402
from run_u1_unified_kernel_validation import (  # noqa: E402
    exact_sign_test_two_sided,
    exact_wilcoxon_signed_rank,
    paired_bootstrap_ci,
    scaled_decimal_units,
    scaled_paired_bootstrap_ci,
    sha256_bytes,
    write_sha256sums,
)


# ============================================================================
# 0. Protocol constants
# ============================================================================

U3_ARMS: tuple[str, ...] = ("00_Frozen", "10_StructureEvolution", "01_PolicyEvolution", "11_UnifiedCoEvolution")
U3_ARM_FLAGS: dict[str, dict[str, bool]] = {
    "00_Frozen": {"structure_evolution": False, "policy_evolution": False},
    "10_StructureEvolution": {"structure_evolution": True, "policy_evolution": False},
    "01_PolicyEvolution": {"structure_evolution": False, "policy_evolution": True},
    "11_UnifiedCoEvolution": {"structure_evolution": True, "policy_evolution": True},
}
U3_SUITES: dict[str, dict[str, Any]] = {
    "zero_token": {"prefix": "u3z", "n_lineages": 4, "generations": 3, "base_seed": 20300100},
    "dev_pilot": {"prefix": "u3dev", "n_lineages": 12, "generations": 4, "base_seed": 20305100},
    "confirmation": {"prefix": "u3conf", "n_lineages": 48, "generations": 4, "base_seed": 20309100},
}
DEFAULT_U3_ZERO_TOKEN_DIR: Path = (
    _REPO_ROOT / "docs" / "evidence" / "u3_2_1_zero_token_closure_and_sensitivity_20261201"
).resolve()
SEALED_U3_2_PILOT_DIR: Path = (
    _REPO_ROOT / "docs" / "evidence" / "u3_2_live_pilot_gpt62_sol_high_20261201"
).resolve()
DEFAULT_U3_MOCK_DIR: Path = Path("/tmp/u3_mock_32cli").resolve()
PARAMETER_GAUGE_VERSION: str = "u3_ref_gauge_v1"
U3_TIMEOUT_SECONDS: float = 1200.0
U3_BUDGET_VECTOR: dict[str, Any] = {
    "max_active_queries_per_step": 1,
    "max_active_queries_per_generation": 2,
    "max_active_queries_per_lineage": 6,
    "active_query_points_per_call": 3,
    "max_logical_calls_per_generation_stream": u2r.U2_MAX_LOGICAL_CALLS_PER_EPISODE,
    "max_retries_per_call": u2r.U2_MAX_RETRIES,
    "soft_scope1_v2_cap_per_generation_stream": u2r.U2_SCOPE1_V2_CAP_PER_EPISODE,
    "scope1_v2_cap_per_generation_stream": u2r.U2_SCOPE1_V2_CAP_PER_EPISODE,
    "max_patches": u2r.U2_MAX_PATCHES,
    "promotion_pi_max_active_queries": 1,
}
PROMOTION_DELTA: float = 0.01
PROMOTION_EPS: float = 1e-9
CALIBRATION_STEP_BASE: int = 9000
PI_CALIBRATION_RNG_OFFSET: int = 1_000_003
U3_CANARY_FORBIDDEN_STRINGS: tuple[str, ...] = (
    *r24.U24_CANARY_FORBIDDEN_STRINGS,
    "u3fam_",
    "holdout",
    "promotion_tranche",
    "false_commonality_trap",
)
SEALED_EVIDENCE_PREFIXES: tuple[str, ...] = ("u1_", "u2_")
SEALED_EVIDENCE_EXACT_DIRS: tuple[str, ...] = (
    "u3_0_and_u3_1_zero_token_20261201",
    "u3_2_live_pilot_gpt62_sol_high_20261201",
    "u3_2_1_zero_token_closure_and_sensitivity_20261201",
)
CORE_SOURCE_FILES: tuple[str, ...] = (
    *(p.relative_to(_REPO_ROOT).as_posix() for p in sorted((_REPO_ROOT / "src/hegel_machine/cognition").rglob("*.py"))),
    "scripts/run_u1_unified_kernel_validation.py",
    "scripts/run_u2_wormhole_concept_validation.py",
    "scripts/run_u2_4_retrospective_dialectics.py",
    "scripts/run_u3_recursive_coevolution.py",
)


class U3TrackANotReadyError(RuntimeError):
    """Fail-closed: the Track A U3 core contract (G1-G6) is missing a required interface."""


class U3ProtocolError(RuntimeError):
    """Scientific protocol violation (sealed write, resume mismatch, holdout leakage, clone writeback, ...)."""


def resolve_budget_vector(protocol_or_override: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a full normalized `budget_vector` dict (merging any explicit overrides onto `U3_BUDGET_VECTOR`)."""
    merged = dict(U3_BUDGET_VECTOR)
    if isinstance(protocol_or_override, dict):
        src = protocol_or_override.get("budget_vector") if "budget_vector" in protocol_or_override else protocol_or_override
        if isinstance(src, dict):
            for k in U3_BUDGET_VECTOR:
                if k in src and src[k] is not None:
                    merged[k] = src[k]
            if "soft_scope1_v2_cap_per_generation_stream" not in src and "scope1_v2_cap_per_generation_stream" in src:
                merged["soft_scope1_v2_cap_per_generation_stream"] = src["scope1_v2_cap_per_generation_stream"]
            elif "scope1_v2_cap_per_generation_stream" not in src and "soft_scope1_v2_cap_per_generation_stream" in src:
                merged["scope1_v2_cap_per_generation_stream"] = src["soft_scope1_v2_cap_per_generation_stream"]
    return merged


# ============================================================================
# 1. Track A adapter (single binding point; fail-closed)
# ============================================================================


class TrackA:
    """Resolves the Track A U3.2.1 core interfaces. Every call fails closed with an explicit reason."""

    REQUIRED_STATE_METHODS: tuple[str, ...] = (
        "retain_with_new_evidence",
        "collect_public_evidence_delta",
        "full_checkpoint_digest",
        "fixed_denominator_epistemic_progress",
        "clone_without_concepts",
        "export_generation_checkpoint",
        "restore_generation_checkpoint",
    )
    REQUIRED_POLICY_FUNCS: tuple[str, ...] = ("update_policy_from_generation_trajectories",)
    REQUIRED_ENGINE_KWARGS: tuple[str, ...] = (
        *r24.U24_TRACK_A_ENGINE_KWARGS,
        "concept_instantiation_enabled",
        "max_active_queries_per_step",
        "max_active_queries_per_generation",
        "max_active_queries_per_lineage",
    )

    @classmethod
    def status(cls) -> dict[str, Any]:
        missing = [m for m in cls.REQUIRED_STATE_METHODS if not callable(getattr(GlobalTheoryState, m, None))]
        missing += [f for f in cls.REQUIRED_POLICY_FUNCS if not callable(getattr(_pol_mod, f, None))]
        params = inspect.signature(DialecticalRevisionEngine.__init__).parameters
        missing += [k for k in cls.REQUIRED_ENGINE_KWARGS if k not in params]
        clone_params = inspect.signature(GlobalTheoryState.clone).parameters
        if "purpose" not in clone_params:
            missing.append("GlobalTheoryState.clone(purpose=...)")
        return {"ready": not missing, "missing": missing}

    @classmethod
    def require(cls) -> None:
        st = cls.status()
        if not st["ready"]:
            raise U3TrackANotReadyError(f"Track A U3.2.1 contract not ready: missing {st['missing']}")

    # ---- state ------------------------------------------------------------------------------------------
    @staticmethod
    def new_state(lineage_id: str, generation_index: int = 0) -> GlobalTheoryState:
        th = GlobalTheoryState()
        if hasattr(th, "lineage_id"):
            th.lineage_id = lineage_id
        if hasattr(th, "generation_index"):
            th.generation_index = int(generation_index)
        return th

    @staticmethod
    def set_generation(th: GlobalTheoryState, generation_index: int) -> GlobalTheoryState:
        if hasattr(th, "generation_index"):
            th.generation_index = int(generation_index)
        return th

    @staticmethod
    def clone_policy(policy: LearnedRevisionPolicy) -> LearnedRevisionPolicy:
        return LearnedRevisionPolicy.from_dict(policy.to_dict())

    @staticmethod
    def full_checkpoint_digest(th: GlobalTheoryState, policy: LearnedRevisionPolicy | None = None) -> str:
        return str(th.full_checkpoint_digest(policy))

    @staticmethod
    def collect_public_evidence_delta(before_th: GlobalTheoryState, after_th: GlobalTheoryState) -> dict[str, Any]:
        fn = getattr(_ts_mod, "collect_public_evidence_delta", None)
        if callable(fn):
            return dict(fn(before_th, after_th))
        return dict(before_th.collect_public_evidence_delta(after_th))

    @staticmethod
    def retain_with_new_evidence(
        th: GlobalTheoryState,
        observations: list[WorldObservation] | tuple[WorldObservation, ...] = (),
        cost_records: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        *,
        failed_receipts: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        actual_delta: dict[str, Any] | None = None,
    ) -> GlobalTheoryState:
        out = th.retain_with_new_evidence(
            list(observations),
            failed_receipts=tuple(failed_receipts),
            cost_records=tuple(cost_records),
            actual_delta=actual_delta,
        )
        return out if isinstance(out, GlobalTheoryState) else th

    @staticmethod
    def retain_evidence_on_frozen_structure(
        frozen_template: GlobalTheoryState,
        source_with_evidence: GlobalTheoryState,
        *,
        failed_receipts: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        cost_records: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        actual_delta: dict[str, Any] | None = None,
    ) -> GlobalTheoryState:
        fn = getattr(_ts_mod, "retain_evidence_on_frozen_structure", None)
        if callable(fn):
            return fn(
                frozen_template,
                source_with_evidence,
                failed_receipts=tuple(failed_receipts),
                cost_records=tuple(cost_records),
                actual_delta=actual_delta,
            )
        out = frozen_template.clone(purpose="isolated_branch")
        delta = actual_delta if actual_delta is not None else TrackA.collect_public_evidence_delta(out, source_with_evidence)
        return TrackA.retain_with_new_evidence(
            out,
            cost_records=cost_records,
            failed_receipts=failed_receipts,
            actual_delta=delta,
        )

    @staticmethod
    def epistemic_progress(th: GlobalTheoryState, reference_evidence_ids: list[str]) -> dict[str, Any]:
        res = th.fixed_denominator_epistemic_progress(reference_evidence_ids=list(reference_evidence_ids))
        scalar = {
            k: (round(float(v), 6) if isinstance(v, float) else v)
            for k, v in dict(res).items()
            if not isinstance(v, (list, dict))
        }
        acquired_ids = sorted(set(th.obligations.keys()) - set(reference_evidence_ids))
        scalar["acquired_active_evidence_count"] = len(acquired_ids)
        return scalar

    @staticmethod
    def delta_r_retro(prior: GlobalTheoryState, nxt: GlobalTheoryState, evidence_ids: list[str]) -> float | None:
        fn = getattr(_ts_mod, "compute_delta_r_retro", None) or getattr(GlobalTheoryState, "compute_delta_r_retro", None)
        if not callable(fn):
            return None
        val = fn(prior, nxt, list(evidence_ids))
        if isinstance(val, dict):
            val = val.get("delta_r_retro", val.get("Delta_R_retro"))
        return round(float(val), 6) if isinstance(val, (int, float)) and math.isfinite(float(val)) else None

    @staticmethod
    def clone_without_concepts(th: GlobalTheoryState, concept_ids: list[str], *, allow_rediscovery: bool) -> GlobalTheoryState:
        return th.clone_without_concepts(list(concept_ids), allow_rediscovery=allow_rediscovery)

    @staticmethod
    def checkpoint_digest(
        th: GlobalTheoryState,
        policy: LearnedRevisionPolicy | None,
        *,
        evidence_ledger_cursor: int | None = None,
        cost_ledger_cursor: int = 0,
        decision_config_digest: str = "",
    ) -> str:
        ev_cur = len(th.obligations) if evidence_ledger_cursor is None else int(evidence_ledger_cursor)
        ckpt = th.export_generation_checkpoint(
            policy,
            evidence_ledger_cursor=ev_cur,
            cost_ledger_cursor=int(cost_ledger_cursor),
            decision_config_digest=str(decision_config_digest),
        )
        semantic = {
            k: ckpt[k]
            for k in (
                "checkpoint_schema",
                "lineage_id",
                "generation_index",
                "parent_checkpoint_digest",
                "theory_digest",
                "policy_digest",
                "policy_feature_schema_digest",
                "evidence_ledger_cursor",
                "cost_ledger_cursor",
                "parameter_gauge_version",
                "decision_config_digest",
            )
            if k in ckpt
        }
        return hashlib.sha256(json.dumps(semantic, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    @staticmethod
    def concept_introduced_generation(c_obj: Any) -> int:
        meta = getattr(c_obj, "metadata", None)
        meta = meta if isinstance(meta, dict) else {}
        for v in (meta.get("introduced_generation"), getattr(c_obj, "introduced_generation", None), getattr(c_obj, "origin_generation", None)):
            if isinstance(v, int) and not isinstance(v, bool):
                return v
        return 0

    # ---- policy -----------------------------------------------------------------------------------------
    @staticmethod
    def initial_policy() -> LearnedRevisionPolicy:
        """`pi_0`: zero-weight learned policy (all families tie -> static order), lifted into the U3 policy space via
        the public updater with an empty trajectory set; identical for every arm."""
        base = LearnedRevisionPolicy()
        n = len(base.feature_names)
        zero = {fam: [0.0] * (n + 1) for fam in base.operator_families}
        pi = LearnedRevisionPolicy(
            operator_families=base.operator_families,
            feature_names=base.feature_names,
            feature_mean=[0.0] * n,
            feature_std=[1.0] * n,
            pass_weights=deepcopy(zero),
            advantage_weights=deepcopy(zero),
            cost_weights=deepcopy(zero),
            training_seed_tag="u3_pi0_zero",
        )
        fn = getattr(_pol_mod, "update_policy_from_generation_trajectories", None)
        return fn(pi, []) if callable(fn) else pi

    @staticmethod
    def update_policy(prior: LearnedRevisionPolicy, trajectory_groups: list[dict[str, Any]]) -> LearnedRevisionPolicy:
        fn = getattr(_pol_mod, "update_policy_from_generation_trajectories")
        return fn(prior, trajectory_groups, delayed_reuse_weight=0.5)

    @staticmethod
    def policy_digest(policy: LearnedRevisionPolicy) -> str:
        if callable(getattr(policy, "policy_digest", None)):
            return str(policy.policy_digest())
        if hasattr(policy, "export_exact_weights_payload"):
            payload = policy.export_exact_weights_payload()
        else:
            payload = {k: getattr(policy, k) for k in ("operator_families", "feature_names", "pass_weights", "advantage_weights", "cost_weights")}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


# ============================================================================
# 2. Lineage world generator (continuous stationary multi-domain world)
# ============================================================================


@dataclass(frozen=True)
class PanelTask:
    task_id: str
    kind: str
    domain: str
    calibration: tuple[WorldObservation, ...]
    probes: tuple[EvaluationProbe, ...]


@dataclass
class LineageSpec:
    lineage_id: str
    suite: str
    seed: int
    generations: int
    explore: list[list[WorldObservation]]
    promotion: list[list[PanelTask]]
    holdout: list[PanelTask]
    oracle: "LineageOracle"
    promotion_pi: list[list[PanelTask]] = field(default_factory=list)
    promotion_pi_oracle: "LineageOracle | None" = None
    meta: dict[str, Any] = field(default_factory=dict)
    secondary_cross_grid_holdout: tuple[PanelTask, ...] = ()

    def explore_evidence_ids(self, upto_generation: int | None = None) -> list[str]:
        gens = self.explore if upto_generation is None else self.explore[:upto_generation]
        return [o.evidence_id for gen in gens for o in gen]


class LawBank:
    """Picklable latent law bank for one lineage (all laws are stationary over the whole lineage)."""

    def __init__(self, family: str, params: dict[str, float]) -> None:
        self.family = family
        self.p = dict(params)

    def g(self, u: np.ndarray) -> np.ndarray:
        p, u = self.p, np.asarray(u, dtype=float)
        if self.family == "inhibSmall":
            return p["a"] * u / (1.0 + p["b"] * u + p["c"] * u**2)
        if self.family == "satDrift":
            return p["a"] * u / (1.0 + p["b"] * u) - p["e"] * u
        if self.family == "dampedSatSmall":
            return p["a"] * (1.0 - np.exp(-p["k"] * u)) * np.exp(-p["d"] * u)
        if self.family == "riseDecay":
            return p["a"] * (np.exp(-p["k1"] * u) - np.exp(-p["k2"] * u))
        raise ValueError(self.family)

    def domain_value(self, kind: str, eta: dict[str, float], x: np.ndarray) -> np.ndarray:
        """Evaluate the latent law for a domain of a given structural kind on its public feature matrix."""
        x = np.asarray(x, dtype=float)
        u = eta["s"] * np.maximum(x[:, eta["drv"]], 0.0)
        base = eta["A"] * self.g(u)
        if kind == "first":
            return base + eta["c"]
        if kind == "second_mul":
            return base * (1.0 + eta["m"] * x[:, eta["mod"]]) + eta["c"]
        if kind == "second_div":
            return base / (1.0 + eta["m"] * x[:, eta["mod"]]) + eta["c"]
        if kind == "trap":
            return eta["A"] * np.sin(eta["w"] * x[:, eta["drv"]]) + eta["c"]
        raise ValueError(kind)


class LineageOracle:
    """Picklable active-query oracle confined strictly to its registered public domain dictionary."""

    def __init__(
        self,
        lineage_id: str,
        seed: int,
        bank: LawBank,
        domains: dict[str, tuple[str, dict[str, float], tuple[str, ...]]],
        *,
        scope_tag: str = "explore",
    ) -> None:
        self.lineage_id = lineage_id
        self.seed = seed
        self.bank = bank
        self.domains = domains
        self.scope_tag = str(scope_tag)
        self.replay_callback_id = f"u3_lineage_oracle:{scope_tag}:{lineage_id}:{seed}"
        self.replay_identity = self.replay_callback_id

    def protocol_digest(self) -> str:
        payload = {
            "lineage_id": self.lineage_id,
            "seed": int(self.seed),
            "scope_tag": self.scope_tag,
            "family": self.bank.family,
            "params": dict(sorted(self.bank.p.items())),
            "domains": {
                dom: [kind, dict(sorted(eta.items())), list(fnames)]
                for dom, (kind, eta, fnames) in sorted(self.domains.items())
            },
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def __call__(
        self,
        domain: str,
        feature_names: tuple[str, ...],
        rows: list[tuple[float, ...]],
        is_interventional: bool = False,
        intervened_var: str | None = None,
    ) -> list[float]:
        if domain not in self.domains:
            raise KeyError(f"Active query outside permitted {self.scope_tag} stream: {domain}")
        kind, eta, fnames = self.domains[domain]
        x = np.asarray(rows, dtype=float).reshape(len(rows), len(fnames))
        y = self.bank.domain_value(kind, eta, x)
        noise = [
            u2r._deterministic_box_muller_noise(self.seed, domain, i, tuple(r), is_interventional, intervened_var, 0.002)
            for i, r in enumerate(rows)
        ]
        return [round(float(v + n), 8) for v, n in zip(y, noise)]


def _family_params(family: str, rng: np.random.Generator) -> dict[str, float]:
    def U(lo: float, hi: float) -> float:
        return round(float(rng.uniform(lo, hi)), 4)

    if family == "inhibSmall":
        return {"a": U(4.6, 6.0), "b": U(1.1, 1.6), "c": U(0.025, 0.045)}
    if family == "satDrift":
        return {"a": U(4.2, 5.6), "b": U(1.1, 1.6), "e": U(0.12, 0.20)}
    if family == "dampedSatSmall":
        return {"a": U(2.8, 3.6), "k": U(1.1, 1.6), "d": U(0.025, 0.045)}
    if family == "riseDecay":
        return {"a": U(2.8, 3.6), "k1": U(0.18, 0.32), "k2": U(1.3, 1.8)}
    raise ValueError(family)


SUITE_FAMILIES: dict[str, tuple[str, ...]] = {
    "zero_token": ("inhibSmall", "satDrift"),
    "dev_pilot": ("dampedSatSmall", "riseDecay"),
    "confirmation": ("dampedSatSmall", "riseDecay"),
}


def build_lineage(suite: str, index: int, *, generations: int | None = None) -> LineageSpec:
    cfg = U3_SUITES[suite]
    if index < 0 or index >= int(cfg["n_lineages"]):
        raise ValueError(f"lineage index {index} out of range [0, {cfg['n_lineages'] - 1}] for suite {suite!r}")
    lid = f"{cfg['prefix']}_{index:02d}"
    seed = int(cfg["base_seed"]) + 97 * index
    G = int(cfg["generations"] if generations is None else generations)
    if G < 1:
        raise ValueError(f"generations must be >= 1, got {G}")
    rng = np.random.default_rng(seed)
    family = SUITE_FAMILIES[suite][index % len(SUITE_FAMILIES[suite])]
    bank = LawBank(family, _family_params(family, rng))
    pools = [_SAFE_FEATURE_POOLS[(seed + 5 * i) % len(_SAFE_FEATURE_POOLS)] for i in range(len(_SAFE_FEATURE_POOLS))]
    step = [0]
    oracle_domains: dict[str, tuple[str, dict[str, float], tuple[str, ...]]] = {}

    def eta(kind: str, n_feat: int, drv: int, mod: int | None = None, ref: bool = False, *, local_rng: np.random.Generator = rng) -> dict[str, float]:
        e = {
            "s": 1.0 if ref else round(float(local_rng.uniform(0.75, 1.35)), 4),
            "A": 1.0 if ref else round(float(local_rng.choice([-1.0, 1.0]) * local_rng.uniform(1.15, 1.6)), 4),
            "c": 0.0 if ref else round(float(local_rng.choice([0.0, -0.3, 0.3])), 4),
            "drv": drv,
        }
        if mod is not None:
            e["mod"] = mod
            e["m"] = round(float(local_rng.uniform(0.6, 1.1)), 4)
        if kind == "trap":
            e.update({"A": round(float(local_rng.uniform(1.8, 2.5)), 4), "w": round(float(local_rng.uniform(1.9, 2.6)), 4), "c": 0.0})
        return e

    def make_x(
        n_feat: int,
        drv: int,
        u: np.ndarray,
        mod: int | None = None,
        v: np.ndarray | None = None,
        *,
        local_rng: np.random.Generator = rng,
    ) -> np.ndarray:
        x = local_rng.uniform(-0.5, 0.5, size=(len(u), n_feat))
        x[:, drv] = u
        if mod is not None and v is not None:
            x[:, mod] = v
        return x

    def obs(domain_idx: int, fnames: tuple[str, ...], kind: str, e: dict[str, float], x: np.ndarray, tol: float, noise: float = 0.0015) -> WorldObservation:
        y = bank.domain_value(kind, e, x) + rng.normal(0.0, noise, size=len(x))
        o = u2r._make_neutral_obs(wid=lid, step_index=step[0], dom_idx=domain_idx, feature_names=fnames, x_arr=x, y_arr=y, tolerance=tol)
        step[0] += 1
        oracle_domains[o.domain] = (kind, e, fnames)
        return o

    # --- explore domains (dom_0..dom_7; RNG sequence 100% preserved so u3dev_00..05 stay bit-identical!) ---
    f = [tuple(pools[i][:2]) for i in range(8)]
    f3 = tuple(pools[8][:3])
    e0 = eta("first", 2, 0, ref=True)
    e1 = eta("first", 2, 1)
    e2 = eta("first", 2, 0)
    e3 = eta("first", 2, 1)
    e4 = eta("second_mul", 2, 0, mod=1)
    e5 = {**e4, "A": round(e4["A"] * float(rng.uniform(1.1, 1.4)), 4), "drv": 1, "mod": 2}
    e6 = eta("second_div", 2, 0, mod=1)
    e7 = eta("trap", 2, 0)
    gen_obs: list[list[WorldObservation]] = []
    # Gen 0: primitive 1st-order law on two domains (moderate driver range only).
    gen_obs.append([
        obs(0, f[0], "first", e0, make_x(2, 0, u2r._jitter_grid(rng, 0.05, 1.20, 24)), 0.060),
        obs(1, f[1], "first", e1, make_x(2, 1, u2r._jitter_grid(rng, 0.05, 1.10, 20)), 0.070),
    ])
    # Gen 1: cross-domain transfer (one dense, one sparse domain).
    gen_obs.append([
        obs(2, f[2], "first", e2, make_x(2, 0, u2r._jitter_grid(rng, 0.05, 1.20, 20)), 0.070),
        obs(3, f[3], "first", e3, make_x(2, 1, np.array([0.12, 0.38, 0.66, 0.92, 1.15])), 0.075),
    ])
    # Gen 2: higher-order composition + late large-driver batch on dom_0 (reveals the full stationary law).
    gen2 = [
        obs(4, f[4], "second_mul", e4, make_x(2, 0, u2r._jitter_grid(rng, 0.05, 1.20, 24), 1, rng.uniform(0.0, 2.0, 24)), 0.085),
        obs(5, f3, "second_mul", e5, make_x(3, 1, np.array([0.10, 0.35, 0.62, 0.88, 1.05, 1.18]), 2, np.array([0.3, 1.8, 0.6, 2.0, 1.1, 1.4])), 0.095),
        obs(0, f[0], "first", e0, make_x(2, 0, u2r._jitter_grid(rng, 2.50, 6.00, 16)), 0.060),
    ]
    if G >= 4:
        gen_obs.append(gen2)
        # Gen 3: novel variant composition (sparse) + false-commonality trap domain (strictly monotonic step_index).
        gen_obs.append([
            obs(6, f[6], "second_div", e6, make_x(2, 0, np.array([0.15, 0.45, 0.80, 1.10, 1.60, 2.40]), 1,
                                                   np.array([1.6, 0.3, 2.0, 0.7, 1.2, 0.5])), 0.085),
            obs(7, f[7], "trap", e7, make_x(2, 0, u2r._jitter_grid(rng, 0.02, 0.09, 5)), 0.060),
            obs(7, f[7], "trap", e7, make_x(2, 0, u2r._jitter_grid(rng, 0.65, 4.60, 24)), 0.065),
        ])
        for extra_g in range(4, G):
            extra_dom = 8 + (extra_g - 4)
            f_ext = tuple(pools[extra_dom % len(pools)][:2])
            e_ext = eta("second_mul", 2, extra_g % 2, mod=1 - (extra_g % 2))
            gen_obs.append([
                obs(extra_dom, f_ext, "second_mul", e_ext,
                    make_x(2, e_ext["drv"], u2r._jitter_grid(rng, 0.10, 3.80, 12), e_ext["mod"], rng.uniform(0.2, 1.8, 12)), 0.085)
            ])
    else:
        gen_obs.append([
            *gen2,
            obs(7, f[7], "trap", e7, make_x(2, 0, u2r._jitter_grid(rng, 0.02, 0.09, 5)), 0.060),
            obs(7, f[7], "trap", e7, make_x(2, 0, u2r._jitter_grid(rng, 0.65, 4.60, 24)), 0.065),
        ])
    gen_obs = gen_obs[:G]
    explore_domains = {o.domain for gen in gen_obs for o in gen}
    oracle = LineageOracle(
        lid, seed, bank, {d: v for d, v in oracle_domains.items() if d in explore_domains}, scope_tag="explore"
    )

    # --- panels (fresh domains; never in the explore stream, never reachable by the explore oracle) ---
    def panel_task(
        task_id: str,
        kind: str,
        dom_number: int,
        n_feat: int,
        cal_u: np.ndarray,
        q_u: np.ndarray,
        tol: float,
        k: int,
        *,
        local_rng: np.random.Generator = rng,
        oracle_sink: dict[str, tuple[str, dict[str, float], tuple[str, ...]]] | None = None,
    ) -> PanelTask:
        mod = 1 if kind in {"second_mul", "second_div"} else None
        e = eta(kind, n_feat, 0, mod=mod, local_rng=local_rng)
        fn = tuple(pools[(9 + k) % len(pools)][:n_feat])
        dom = f"dom_{dom_number}"
        cal_v = local_rng.uniform(0.2, 2.0, len(cal_u)) if mod is not None else None
        xc = make_x(n_feat, 0, cal_u, mod, cal_v, local_rng=local_rng)
        yc = bank.domain_value(kind, e, xc) + local_rng.normal(0.0, 0.0015, size=len(cal_u))
        cal = WorldObservation(
            evidence_id=f"{lid}_obs_{dom_number:03d}",
            step_index=CALIBRATION_STEP_BASE + dom_number,
            domain=dom,
            feature_names=fn,
            x_rows=tuple(tuple(round(float(v), 8) for v in row) for row in xc),
            y_values=tuple(round(float(v), 8) for v in yc),
            tolerance=tol,
        )
        if oracle_sink is not None:
            oracle_sink[dom] = (kind, e, fn)
        q_v = np.linspace(0.3, 2.0, len(q_u)) if mod is not None else None
        xq = make_x(n_feat, 0, q_u, mod, q_v, local_rng=local_rng)
        if mod is None:
            xq[:, 1:] = 0.0
        probe = _make_probe(
            probe_id=f"{lid}_{task_id}",
            probe_kind=kind,
            domain=dom,
            feature_names=fn,
            x_arr=xq,
            y_arr=bank.domain_value(kind, e, xq),
            tolerance=tol + 0.04,
            active_after_step=0,
        )
        return PanelTask(task_id=task_id, kind=kind, domain=dom, calibration=(cal,), probes=(probe,))

    sparse_u = np.array([0.15, 0.42, 0.70, 0.98, 1.18])
    promotion: list[list[PanelTask]] = []
    for g in range(G):
        base_no = 100 + 10 * g
        promotion.append([
            panel_task(f"pr{g}_a", "first", base_no + 0, 2, sparse_u, u2r._jitter_grid(rng, 0.30, 2.20, 16), 0.070, 3 * g),
            panel_task(f"pr{g}_b", "first", base_no + 1, 2, sparse_u, u2r._jitter_grid(rng, 2.60, 5.50, 16), 0.070, 3 * g + 1),
            panel_task(f"pr{g}_c", "second_mul", base_no + 2, 2, np.array([0.12, 0.40, 0.68, 0.95, 1.15, 1.20]),
                       u2r._jitter_grid(rng, 0.30, 4.50, 16), 0.090, 3 * g + 2),
        ])
    second_order_domains: dict[str, tuple[str, dict[str, float], tuple[str, ...]]] = {}
    holdout = [
        panel_task("ho_a", "first", 200, 2, sparse_u, u2r._jitter_grid(rng, 0.30, 2.20, 20), 0.070, 40),
        panel_task("ho_b", "first", 201, 2, sparse_u, u2r._jitter_grid(rng, 2.60, 5.80, 20), 0.070, 41),
        panel_task("ho_c", "second_mul", 202, 2, np.array([0.12, 0.40, 0.68, 0.95, 1.15, 1.20]), u2r._jitter_grid(rng, 0.30, 2.20, 20), 0.090, 42, oracle_sink=second_order_domains),
        panel_task("ho_d", "second_mul", 203, 2, np.array([0.12, 0.40, 0.68, 0.95, 1.15, 1.20]), u2r._jitter_grid(rng, 2.60, 5.50, 20), 0.090, 43, oracle_sink=second_order_domains),
        panel_task("ho_e", "second_div", 204, 2, np.array([0.15, 0.45, 0.80, 1.10, 1.60, 2.40]), u2r._jitter_grid(rng, 0.30, 4.50, 20), 0.090, 44, oracle_sink=second_order_domains),
        panel_task("ho_f", "trap", 205, 2, u2r._jitter_grid(rng, 0.20, 4.40, 24), u2r._jitter_grid(rng, 4.60, 6.20, 20), 0.065, 45),
    ]

    # --- disjoint `promotion_pi` decision calibration tranches (`P1-05`, derived child RNG AFTER holdout!) ---
    # Each task uses a 2-step `(cal_seed, cal_shift)` regime sequence on its own fresh domain so even on frozen `01`
    # (`nodes == {}`), step 2 faces an active seed node and genuine competition across `LocalRefit`, `Specialize`,
    # `LocalExpr`, `Generalize`, and `AcquireObservation` (`calibration_oracle`).
    pi_rng = np.random.default_rng(seed + PI_CALIBRATION_RNG_OFFSET)
    pi_oracle_domains: dict[str, tuple[str, dict[str, float], tuple[str, ...]]] = {}

    def pi_panel_task(
        task_id: str,
        kind: str,
        dom_number: int,
        n_feat: int,
        seed_u: np.ndarray,
        shift_u: np.ndarray,
        q_u: np.ndarray,
        tol: float,
        k: int,
    ) -> PanelTask:
        mod = 1 if kind in {"second_mul", "second_div"} else None
        e = eta(kind, n_feat, 0, mod=mod, local_rng=pi_rng)
        fn = tuple(pools[(9 + k) % len(pools)][:n_feat])
        dom = f"dom_{dom_number}"
        pi_oracle_domains[dom] = (kind, e, fn)
        cals: list[WorldObservation] = []
        for sub_idx, u_vec in enumerate((seed_u, shift_u)):
            cv = pi_rng.uniform(0.2, 2.0, len(u_vec)) if mod is not None else None
            xc = make_x(n_feat, 0, u_vec, mod, cv, local_rng=pi_rng)
            yc = bank.domain_value(kind, e, xc) + pi_rng.normal(0.0, 0.0015, size=len(u_vec))
            cals.append(
                WorldObservation(
                    evidence_id=f"{lid}_obs_{dom_number:03d}_s{sub_idx}",
                    step_index=CALIBRATION_STEP_BASE + 2 * dom_number + sub_idx,
                    domain=dom,
                    feature_names=fn,
                    x_rows=tuple(tuple(round(float(v), 8) for v in row) for row in xc),
                    y_values=tuple(round(float(v), 8) for v in yc),
                    tolerance=tol,
                )
            )
        q_v = np.linspace(0.3, 2.0, len(q_u)) if mod is not None else None
        xq = make_x(n_feat, 0, q_u, mod, q_v, local_rng=pi_rng)
        if mod is None:
            xq[:, 1:] = 0.0
        probe = _make_probe(
            probe_id=f"{lid}_{task_id}",
            probe_kind=kind,
            domain=dom,
            feature_names=fn,
            x_arr=xq,
            y_arr=bank.domain_value(kind, e, xq),
            tolerance=tol + 0.04,
            active_after_step=0,
        )
        return PanelTask(task_id=task_id, kind=kind, domain=dom, calibration=tuple(cals), probes=(probe,))

    promotion_pi: list[list[PanelTask]] = []
    seed_u_a = np.array([0.04, 0.10, 0.16, 0.22, 0.28, 0.34])
    shift_u_a = np.array([0.85, 1.15, 1.45, 1.75, 2.05, 2.35])
    seed_u_b = np.array([0.05, 0.12, 0.20, 0.28, 0.36, 0.44])
    shift_u_b = np.array([0.95, 1.35, 1.80, 2.30, 2.85, 3.45, 4.05, 4.65])
    for g in range(G):
        pi_base_no = 300 + 10 * g
        promotion_pi.append([
            pi_panel_task(
                f"pc{g}_a",
                "first",
                pi_base_no + 0,
                2,
                seed_u_a,
                shift_u_a,
                u2r._jitter_grid(pi_rng, 2.80, 5.60, 16),
                0.065,
                60 + 2 * g,
            ),
            pi_panel_task(
                f"pc{g}_b",
                "second_mul" if g >= 1 else "first",
                pi_base_no + 1,
                2,
                seed_u_b,
                shift_u_b,
                u2r._jitter_grid(pi_rng, 0.40, 4.20, 16),
                0.080,
                60 + 2 * g + 1,
            ),
        ])
    promotion_pi_oracle = LineageOracle(
        lid,
        seed + PI_CALIBRATION_RNG_OFFSET,
        bank,
        pi_oracle_domains,
        scope_tag="promotion_pi",
    )

    cross_rng = np.random.default_rng(seed + 190007)
    cross_grid = []
    for task in holdout:
        if task.domain not in second_order_domains:
            continue
        kind, e, fn = second_order_domains[task.domain]
        primary = task.probes[0]
        primary_x = np.asarray(primary.x_rows)
        u = primary_x[:, e["drv"]]
        v = primary_x[:, e["mod"]]
        x = make_x(len(fn), e["drv"], np.repeat(np.linspace(u.min(), u.max(), 4), 5),
                   e["mod"], np.tile(np.linspace(v.min(), v.max(), 5), 4), local_rng=cross_rng)
        x = cross_rng.permutation(x)
        probe = _make_probe(
            probe_id=f"{primary.probe_id}_cross_grid", probe_kind=kind, domain=task.domain,
            feature_names=fn, x_arr=x, y_arr=bank.domain_value(kind, e, x), tolerance=primary.tolerance,
        )
        cross_grid.append(replace(task, probes=(probe,)))

    spec = LineageSpec(
        lineage_id=lid,
        suite=suite,
        seed=seed,
        generations=G,
        explore=gen_obs,
        promotion=promotion,
        holdout=holdout,
        oracle=oracle,
        promotion_pi=promotion_pi,
        promotion_pi_oracle=promotion_pi_oracle,
        secondary_cross_grid_holdout=tuple(cross_grid),
        meta={
            "family": f"u3fam_{family}",
            "family_params": bank.p,
            "explore_domains": sorted(explore_domains),
            "promotion_pi_domains": sorted(pi_oracle_domains),
        },
    )
    assert_lineage_neutral_and_split(spec)
    return spec


def parse_lineage_indices(raw: str | list[int] | tuple[int, ...] | None) -> list[int] | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        indices = [int(x) for x in raw]
    else:
        txt = str(raw).strip()
        if not txt:
            return None
        indices = []
        for token in txt.split(","):
            part = token.strip()
            if not part:
                continue
            if "-" in part and not part.startswith("-"):
                lo_s, hi_s = part.split("-", 1)
                lo, hi = int(lo_s.strip()), int(hi_s.strip())
                if hi < lo:
                    raise ValueError(f"Invalid lineage index range {part!r}")
                indices.extend(range(lo, hi + 1))
            else:
                indices.append(int(part))
    if not indices:
        raise ValueError("Empty --lineage-indices specification")
    if len(set(indices)) != len(indices):
        raise ValueError(f"Duplicate indices in --lineage-indices: {indices}")
    if any(i < 0 for i in indices):
        raise ValueError(f"Negative lineage index in {indices}")
    return indices


def build_suite(
    suite: str,
    n_lineages: int | None = None,
    *,
    generations: int | None = None,
    lineage_indices: list[int] | tuple[int, ...] | None = None,
) -> list[LineageSpec]:
    max_n = int(U3_SUITES[suite]["n_lineages"])
    if lineage_indices is not None:
        parsed = parse_lineage_indices(lineage_indices)
        assert parsed is not None
        if n_lineages is not None and int(n_lineages) != len(parsed):
            raise ValueError(f"Conflicting n_lineages={n_lineages} vs lineage_indices={parsed} (len={len(parsed)})")
        if any(i >= max_n for i in parsed):
            raise ValueError(f"lineage_indices {parsed} exceed suite {suite!r} capacity ({max_n})")
        return [build_lineage(suite, i, generations=generations) for i in parsed]
    n = int(max_n if n_lineages is None else n_lineages)
    if n < 1 or n > max_n:
        raise ValueError(f"suite {suite} supports 1..{max_n} lineages, got {n}")
    return [build_lineage(suite, i, generations=generations) for i in range(n)]


def lineage_digests(spec: LineageSpec) -> dict[str, list[str]]:
    return {
        "explore": [o.observation_digest() for gen in spec.explore for o in gen],
        "promotion": [o.observation_digest() for tr in spec.promotion for t in tr for o in t.calibration],
        "promotion_pi": [o.observation_digest() for tr in spec.promotion_pi for t in tr for o in t.calibration],
        "holdout": [o.observation_digest() for t in spec.holdout for o in t.calibration],
    }


def panel_protocol_digest(specs: list[LineageSpec]) -> str:
    """Bind the inputs, oracle protocols, and complete panel assignment for each generation."""
    def _encode_panel_task(t: PanelTask) -> list[Any]:
        return [
            t.task_id, t.kind, t.domain, [o.observation_digest() for o in t.calibration],
            [
                [p.probe_id, p.domain, list(p.feature_names), list(map(list, p.x_rows)),
                 list(p.y_values), float(p.tolerance), bool(p.is_interventional), p.intervened_var]
                for p in t.probes
            ],
        ]

    payload = []
    for s in specs:
        explore_by_gen = [[o.observation_digest() for o in gen] for gen in s.explore]
        oracle_dig = s.oracle.protocol_digest()
        pi_oracle_dig = s.promotion_pi_oracle.protocol_digest() if s.promotion_pi_oracle is not None else ""
        payload.append(
            {
                "lineage_id": s.lineage_id,
                "seed": int(s.seed),
                "generations": int(s.generations),
                "explore_by_generation": explore_by_gen,
                "oracle_digest": oracle_dig,
                "promotion_pi_oracle_digest": pi_oracle_dig,
                "promotion_by_gen": [[_encode_panel_task(t) for t in tranche] for tranche in s.promotion],
                "promotion_pi_by_gen": [[_encode_panel_task(t) for t in tranche] for tranche in s.promotion_pi],
                "holdout_tasks": [_encode_panel_task(t) for t in s.holdout],
                "secondary_cross_grid_tasks": [_encode_panel_task(t) for t in s.secondary_cross_grid_holdout],
            }
        )
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def assert_lineage_neutral_and_split(spec: LineageSpec) -> None:
    """Neutral public IDs + strict monotonic step_index + strict 4-way split & oracle confinement."""
    explore = [o for gen in spec.explore for o in gen]
    steps = [int(o.step_index) for o in explore]
    if steps != list(range(len(steps))):
        raise U3ProtocolError(f"non-monotonic explore step_index in {spec.lineage_id}: {steps}")
    promo_h = [o for tr in spec.promotion for t in tr for o in t.calibration]
    promo_pi = [o for tr in spec.promotion_pi for t in tr for o in t.calibration]
    hold = [o for t in spec.holdout for o in t.calibration]
    for o in (*explore, *promo_h, *promo_pi, *hold):
        if not o.domain.startswith("dom_"):
            raise U3ProtocolError(f"non-neutral domain {o.domain}")
        blob = json.dumps(o.to_dict(), sort_keys=True)
        for tok in U3_CANARY_FORBIDDEN_STRINGS:
            if tok in blob:
                raise U3ProtocolError(f"canary token {tok!r} in public observation {o.evidence_id}")
    dom = lambda os_: {o.domain for o in os_}  # noqa: E731
    eids = lambda os_: {o.evidence_id for o in os_}  # noqa: E731
    digs = lambda os_: {o.observation_digest() for o in os_}  # noqa: E731
    splits = (("explore", explore), ("promotion_H", promo_h), ("promotion_pi", promo_pi), ("holdout", hold))
    for idx_a, (na, sa) in enumerate(splits):
        for nb, sb in splits[idx_a + 1 :]:
            if dom(sa) & dom(sb) or eids(sa) & eids(sb) or digs(sa) & digs(sb):
                raise U3ProtocolError(f"split overlap between {na} and {nb} in lineage {spec.lineage_id}")
    if any(d in spec.oracle.domains for d in dom(promo_h) | dom(promo_pi) | dom(hold)):
        raise U3ProtocolError("explore active-query oracle can reach a promotion or holdout domain")
    if spec.promotion_pi_oracle is not None:
        if any(d in spec.promotion_pi_oracle.domains for d in dom(explore) | dom(promo_h) | dom(hold)):
            raise U3ProtocolError("promotion_pi calibration oracle can reach explore, promotion_H, or holdout domain")


def mutate_holdout_labels(spec: LineageSpec, *, scale: float = 3.0) -> LineageSpec:
    """`G5-C` negative control: scramble sealed holdout labels (calibration y and probe truth)."""
    new_hold = []
    for t in spec.holdout:
        cal = tuple(replace(o, y_values=tuple(round(-scale * v + 1.0, 8) for v in o.y_values)) for o in t.calibration)
        probes = tuple(replace(p, y_values=tuple(round(-scale * v + 1.0, 8) for v in p.y_values)) for p in t.probes)
        new_hold.append(replace(t, calibration=cal, probes=probes))
    return replace(spec, holdout=new_hold)


# ============================================================================
# 3. Engines, isolated panel utility, decision calibration, & gates
# ============================================================================


def make_engine(
    policy: LearnedRevisionPolicy,
    *,
    oracle: Any,
    external_proposer: Any,
    concept_proposal_mode: str,
    max_active_queries: int,
    max_active_queries_per_step: int | None = None,
    max_active_queries_per_generation: int | None = None,
    max_active_queries_per_lineage: int | None = None,
    active_query_ledger_baseline_ids: tuple[str, ...] | frozenset[str] = (),
    active_query_points_per_call: int | None = None,
    concept_evolution_enabled: bool = True,
    concept_instantiation_enabled: bool | None = None,
    budget_vector: dict[str, Any] | None = None,
) -> PolicyGuidedRevisionEngine:
    bv = resolve_budget_vector(budget_vector)
    pts = int(bv["active_query_points_per_call"] if active_query_points_per_call is None else active_query_points_per_call)
    base = DialecticalRevisionEngine(
        arm="FullHegel",
        use_blanket=True,
        epistemic_scoring_mode=r24.UNIFIED_NLL_MDL,
        active_disambiguation_mode="predictive_underdetermination",
        max_active_queries=int(max_active_queries),
        max_active_queries_per_step=max_active_queries_per_step,
        max_active_queries_per_generation=max_active_queries_per_generation,
        max_active_queries_per_lineage=max_active_queries_per_lineage,
        active_query_ledger_baseline_ids=active_query_ledger_baseline_ids,
        active_query_points_per_call=pts,
        active_query_oracle=oracle,
        external_proposer=external_proposer,
        concept_proposal_mode=concept_proposal_mode,
        public_noise_scale_ratio=r24.U24_PUBLIC_NOISE_SCALE_RATIO,
        concept_evolution_enabled=bool(concept_evolution_enabled),
        concept_instantiation_enabled=concept_instantiation_enabled,
        concept_refutation_cascade_enabled=True,
        retrospective_relifting_enabled=bool(concept_evolution_enabled),
    )
    return PolicyGuidedRevisionEngine(base, mode="learned", learned_policy=policy)


def _receipt_count(th: GlobalTheoryState, kind: str) -> int:
    return int(th.verification_receipts.counts().get(kind, 0))


def _unvalidated_wormhole_ids(th: GlobalTheoryState) -> list[str]:
    return sorted(
        wid
        for wid, wh in th.wormholes.items()
        if not wh.has_certified_cross_domain_transport
    )


def _evaluate_probe_with_error_classification(
    th: GlobalTheoryState,
    pr: EvaluationProbe,
    *,
    task_id: str,
    contained_stale_wids: list[str],
    strict_engine_errors: bool,
) -> tuple[float, str, dict[str, Any] | None]:
    """Classify probe prediction outcome (`P0-05` + `P1-06`): NEVER mask `EXECUTION_ERROR` (even with empty path) as abstention."""
    try:
        pred = th.predict_rows_detailed(
            pr.domain,
            pr.feature_names,
            pr.x_rows,
            is_interventional=pr.is_interventional,
            intervened_var=pr.intervened_var,
            allow_extrapolation=True,
        )
        scored = u2r._score_probe_at_snapshot(th, pr)
    except (AssertionError, U3ProtocolError, KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:  # noqa: BLE001
        if strict_engine_errors:
            raise
        return (
            10.0,
            "prediction_execution_error",
            {
                "task_id": task_id,
                "domain": pr.domain,
                "probe_id": pr.probe_id,
                "stage": "probe_prediction",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            },
        )

    exec_status = str(pred.execution_status)
    if exec_status in {EXECUTION_ERROR, NONFINITE} or exec_status not in {
        VALID_IN_SCOPE,
        EXTRAPOLATED_UNVERIFIED,
        UNEXPLAINED,
        OUT_OF_SCOPE,
    }:
        return (
            10.0,
            "prediction_execution_error",
            {
                "task_id": task_id,
                "domain": pr.domain,
                "probe_id": pr.probe_id,
                "stage": "probe_prediction",
                "error_type": exec_status,
                "error_message": str(pred.failure_reason),
            },
        )
    if exec_status in {UNEXPLAINED, OUT_OF_SCOPE}:
        return 10.0, "scientific_abstention", None
    if not pred.explanation_path or scored["rmse"] is None:
        return (
            10.0,
            "prediction_execution_error",
            {
                "task_id": task_id,
                "domain": pr.domain,
                "probe_id": pr.probe_id,
                "stage": "probe_prediction",
                "error_type": exec_status,
                "error_message": str(pred.failure_reason or "Valid execution_status returned empty path or non-finite RMSE"),
            },
        )
    loss = float(scored["normalized_loss"])
    cls_label = "evaluated_with_local_stale_containment" if contained_stale_wids else "evaluated"
    return loss, cls_label, None


def panel_utility(
    theory: GlobalTheoryState,
    policy: LearnedRevisionPolicy,
    tasks: list[PanelTask],
    *,
    strict_engine_errors: bool = False,
    budget_vector: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Instance calibration on write-isolated clones (`P0-03`, `P0-05`, `P1-06`: zero writeback, explicit error classification)."""
    pre_digest = TrackA.full_checkpoint_digest(theory, policy)
    losses: list[float] = []
    per_task: dict[str, float] = {}
    task_classifications: dict[str, str] = {}
    calibration_errors: list[dict[str, Any]] = []
    scientific_abstention_count = 0
    local_stale_edge_count = 0
    engine_error_count = 0
    cost = 0

    try:
        for t in tasks:
            th = theory.clone(purpose="isolated_evaluation")
            pol = TrackA.clone_policy(policy)
            before = _receipt_count(th, "explain_obligation")
            eng = make_engine(
                pol,
                oracle=None,
                external_proposer=None,
                concept_proposal_mode="open_dialectical",
                max_active_queries=0,
                max_active_queries_per_step=0,
                max_active_queries_per_generation=0,
                max_active_queries_per_lineage=0,
                budget_vector=budget_vector,
            )
            step_error: dict[str, Any] | None = None
            for o in t.calibration:
                try:
                    eng.hegel_step(th, o)
                except (AssertionError, U3ProtocolError, KeyboardInterrupt, SystemExit):
                    raise
                except Exception as exc:  # noqa: BLE001 - P1-06: explicitly classify unexpected engine contract errors
                    if strict_engine_errors:
                        raise
                    step_error = {
                        "task_id": t.task_id,
                        "domain": t.domain,
                        "evidence_id": o.evidence_id,
                        "stage": "calibration_hegel_step",
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    }
                    calibration_errors.append(step_error)
                    break

            cost += _receipt_count(th, "explain_obligation") - before
            contained_stale_wids = _unvalidated_wormhole_ids(th)
            if contained_stale_wids and step_error is None:
                local_stale_edge_count += 1

            for pr in t.probes:
                if step_error is not None:
                    engine_error_count += 1
                    loss = 10.0
                    task_classifications[pr.probe_id] = "engine_contract_error"
                else:
                    loss, cls_label, err_rec = _evaluate_probe_with_error_classification(
                        th,
                        pr,
                        task_id=t.task_id,
                        contained_stale_wids=contained_stale_wids,
                        strict_engine_errors=strict_engine_errors,
                    )
                    task_classifications[pr.probe_id] = cls_label
                    if cls_label == "scientific_abstention":
                        scientific_abstention_count += 1
                    elif err_rec is not None:
                        engine_error_count += 1
                        calibration_errors.append(err_rec)
                losses.append(loss)
                per_task[pr.probe_id] = round(loss, 6)
    finally:
        post_digest = TrackA.full_checkpoint_digest(theory, policy)
        if post_digest != pre_digest:
            raise U3ProtocolError(
                f"P0-03 violation: panel_utility mutated parent full_checkpoint_digest ({pre_digest} -> {post_digest})"
            )

    y = 1.0 - (float(np.mean(losses)) / 10.0 if losses else 1.0)
    return {
        "status": "engine_contract_error" if engine_error_count > 0 else "ok",
        "utility": round(y, 6),
        "per_task_loss": per_task,
        "task_classifications": task_classifications,
        "verification_cost": int(cost),
        "scientific_abstention_count": int(scientific_abstention_count),
        "local_stale_edge_count": int(local_stale_edge_count),
        "engine_error_count": int(engine_error_count),
        "calibration_errors": calibration_errors,
    }


def decision_calibration_utility(
    theory: GlobalTheoryState,
    policy: LearnedRevisionPolicy,
    tasks: list[PanelTask],
    *,
    calibration_oracle: Any,
    strict_engine_errors: bool = False,
    budget_vector: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate `pi` on disjoint `promotion_pi` tasks WITH active-query oracle + bounded structural search (`P1-05`, `P0-05`).

    Both policies can instantiate accepted concepts during bounded search. Calibration disables concept evolution
    and external proposals and charges every reserved oracle row, including failed requests. Each task runs on an
    isolated clone, with the parent theory and policy checked by `full_checkpoint_digest`.
    """
    bv = resolve_budget_vector(budget_vector)
    q_per_task = int(bv.get("promotion_pi_max_active_queries", 1))
    pts_per_q = int(bv["active_query_points_per_call"])
    pre_digest = TrackA.full_checkpoint_digest(theory, policy)

    losses: list[float] = []
    task_costs: dict[str, dict[str, int]] = {}
    task_decisions: dict[str, list[dict[str, Any]]] = {}
    per_task: dict[str, float] = {}
    task_classifications: dict[str, str] = {}
    selected_meta_actions: list[str] = []
    chosen_actions: list[str] = []
    calibration_errors: list[dict[str, Any]] = []
    explain_cost = 0
    cand_eval_cost = 0
    scientific_abstention_count = 0
    engine_error_count = 0

    try:
        for t in tasks:
            th = theory.clone(purpose="isolated_evaluation")
            pol = TrackA.clone_policy(policy)
            before_exp = _receipt_count(th, "explain_obligation")
            before_cand = _receipt_count(th, "candidate_eval")
            prior_query_ids = set(th.active_query_ledger)
            task_decisions[t.task_id] = []
            eng = make_engine(
                pol,
                oracle=calibration_oracle,
                external_proposer=None,
                concept_proposal_mode="open_dialectical",
                concept_evolution_enabled=False,
                concept_instantiation_enabled=True,
                active_query_ledger_baseline_ids=frozenset(th.active_query_ledger),
                max_active_queries=q_per_task,
                max_active_queries_per_step=min(1, q_per_task),
                max_active_queries_per_generation=q_per_task,
                max_active_queries_per_lineage=max(q_per_task, len(tasks) * q_per_task),
                active_query_points_per_call=pts_per_q,
                budget_vector=bv,
            )
            step_error = False
            for o in t.calibration:
                try:
                    rep = eng.hegel_step(th, o)
                    chosen_actions.append(str(rep.chosen_action))
                    dts = getattr(rep, "decision_transitions", None) or ()
                    for dt in dts:
                        if isinstance(dt, dict):
                            selected_meta_actions.append(str(dt.get("selected_meta_action", "")))
                            task_decisions[t.task_id].append({key: dt.get(key) for key in (
                                "decision_id", "decision_phase", "presearch_intent", "post_disagreement_meta_action",
                                "normalized_pre_disagreement", "query_authorized", "query_attempted", "query_rejection_reason",
                            )})
                except (AssertionError, U3ProtocolError, KeyboardInterrupt, SystemExit):
                    raise
                except Exception as exc:  # noqa: BLE001
                    if strict_engine_errors:
                        raise
                    step_error = True
                    engine_error_count += 1
                    calibration_errors.append(
                        {
                            "task_id": t.task_id,
                            "domain": t.domain,
                            "evidence_id": o.evidence_id,
                            "stage": "promotion_pi_hegel_step",
                            "error_type": type(exc).__name__,
                            "error_message": str(exc),
                        }
                    )
                    break

            attempts = [th.active_query_ledger[q] for q in th.active_query_ledger.keys() - prior_query_ids]
            task_costs[t.task_id] = {
                "explain": _receipt_count(th, "explain_obligation") - before_exp,
                "candidate_eval": _receipt_count(th, "candidate_eval") - before_cand,
                "query_attempts": len(attempts),
                "query_successes": sum(q["status"] == "succeeded" for q in attempts),
                "query_rows_requested": sum(int(q["requested_rows"]) for q in attempts),
            }
            explain_cost += task_costs[t.task_id]["explain"]
            cand_eval_cost += task_costs[t.task_id]["candidate_eval"]
            contained_stale_wids = _unvalidated_wormhole_ids(th)
            for pr in t.probes:
                if step_error:
                    loss = 10.0
                    task_classifications[pr.probe_id] = "engine_contract_error"
                else:
                    loss, cls_label, err_rec = _evaluate_probe_with_error_classification(
                        th,
                        pr,
                        task_id=t.task_id,
                        contained_stale_wids=contained_stale_wids,
                        strict_engine_errors=strict_engine_errors,
                    )
                    task_classifications[pr.probe_id] = cls_label
                    if cls_label == "scientific_abstention":
                        scientific_abstention_count += 1
                    elif err_rec is not None:
                        engine_error_count += 1
                        calibration_errors.append(err_rec)
                losses.append(loss)
                per_task[pr.probe_id] = round(loss, 6)
    finally:
        post_digest = TrackA.full_checkpoint_digest(theory, policy)
        if post_digest != pre_digest:
            raise U3ProtocolError(
                f"P0-03 violation: decision_calibration_utility mutated parent full_checkpoint_digest ({pre_digest} -> {post_digest})"
            )

    y = 1.0 - (float(np.mean(losses)) / 10.0 if losses else 1.0)
    queries_attempted = sum(tc["query_attempts"] for tc in task_costs.values())
    queries_succeeded = sum(tc["query_successes"] for tc in task_costs.values())
    query_rows_requested = sum(tc["query_rows_requested"] for tc in task_costs.values())
    decision_cost = int(explain_cost + cand_eval_cost + query_rows_requested)
    return {
        "status": "engine_contract_error" if engine_error_count > 0 else "ok",
        "calibration_scope": "zero_token_active_query_bounded_search_and_verification_only",
        "external_llm_proposer_enabled": False,
        "utility": round(y, 6),
        "per_task_loss": per_task,
        "task_classifications": task_classifications,
        "verification_cost": int(explain_cost),
        "candidate_eval_cost": int(cand_eval_cost),
        "queries_attempted": queries_attempted,
        "queries_issued": queries_succeeded,
        "queries_failed": queries_attempted - queries_succeeded,
        "query_rows_requested": query_rows_requested,
        "decision_cost": decision_cost,
        "per_task_costs": task_costs,
        "per_task_decisions": task_decisions,
        "selected_meta_actions": selected_meta_actions,
        "chosen_actions": chosen_actions,
        "scientific_abstention_count": int(scientific_abstention_count),
        "engine_error_count": int(engine_error_count),
        "calibration_errors": calibration_errors,
    }


def theory_mdl(th: GlobalTheoryState) -> float:
    fn = getattr(th, "canonical_graph_mdl_bits", None)
    return float(fn()) if callable(fn) else float(th.total_mdl_bits())


def integrity_gate(th: GlobalTheoryState) -> dict[str, Any]:
    audit = r24.stale_dependency_audit(th)
    retained = all(
        str(obl.epistemic_status) in {"explained", "reinterpreted"} for obl in th.obligations.values() if obl.ever_validated
    )
    return {
        "passed": bool(audit["graph_integrity_ok"] and audit["stale_dependency_count"] == 0 and retained),
        "historical_retention_ok": retained,
        **audit,
    }


# ============================================================================
# 4. One Lineage x Arm stream (strictly sequential S_0 -> ... -> S_G)
# ============================================================================


@dataclass
class StreamContext:
    transport: str = "zero_token"  # zero_token | mock | live | sealed_replay
    protocol: dict[str, Any] | None = None
    out_dir: Path | None = None
    proposer_factory: Callable[[str, int], Any] | None = None


_QUERY_COUNTS = ("selected", "attempted", "failed", "succeeded", "discriminative", "winner_changed")
_REQUEST_COUNTS = ("physical_uuids", "logical_reuses", "post_query_reproposals", "soft_cap_overshoots")


def _sum_counts(rows: Iterable[dict[str, Any]], fields: tuple[str, ...]) -> dict[str, int]:
    counts = dict.fromkeys(fields, 0)
    for row in rows:
        for key in fields:
            counts[key] += int(row.get(key, 0))
    return counts


def _step_record(
    gen: int,
    obs: WorldObservation,
    rep: Any,
    pre_concepts: dict[str, int],
    th: GlobalTheoryState,
    *,
    verifier_calls: int = 0,
    candidate_eval_calls: int = 0,
    query_attempts: tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    """Build step trajectory record strictly from engine `decision_transitions` (`P1-05`: zero runner feature recomputation)."""
    final_rmse = float(rep.final_rmse) if math.isfinite(rep.final_rmse) else None
    dts = [deepcopy(d) for d in (getattr(rep, "decision_transitions", None) or ())]
    for dt_item in dts:
        if isinstance(dt_item, dict) and isinstance(dt_item.get("actual_action_cost"), dict):
            dt_item["actual_action_cost"].pop("elapsed_ms", None)
    dt0 = dts[0] if dts and isinstance(dts[0], dict) else {}

    dt_final = dts[-1] if dts and isinstance(dts[-1], dict) else {}
    executed_feats = [round(float(v), 6) for v in (dt0.get("executed_feature_vector") or ())]
    final_obl = th.obligations.get(obs.evidence_id)
    exec_concept_versions: dict[str, int] = {
        str(cid): int(ver)
        for cid, ver in dict(
            dt_final.get("executed_concept_versions")
            if isinstance(dt_final.get("executed_concept_versions"), dict)
            else (getattr(final_obl, "bound_concept_versions", None) or {})
        ).items()
    }
    post_concepts = {cid: int(c.version) for cid, c in th.active_concept_index().items()}
    minted_concept_versions: dict[str, int] = (
        {str(cid): int(ver) for cid, ver in dict(dt_final["minted_concept_versions"]).items()}
        if isinstance(dt_final.get("minted_concept_versions"), dict)
        else {
            cid: ver
            for cid, ver in sorted(post_concepts.items())
            if cid not in pre_concepts or ver > int(pre_concepts[cid])
        }
    )
    acquired_eids = [str(x) for x in (dt0.get("acquired_evidence_ids") or ())]
    query_selected = dt0.get(
        "post_disagreement_meta_action", dt0.get("policy_selected_meta_action", dt0.get("selected_meta_action"))
    ) == "AcquireObservation"
    queries_used = int(getattr(rep, "queries_used", 0) or 0)
    queries_attempted = int((dt0.get("actual_action_cost") or {}).get(
        "active_query_attempts", max(queries_used, len(query_attempts))
    ))
    succeeded = sum(q["status"] == "succeeded" for q in query_attempts)
    winner_changed = bool(getattr(rep, "winner_changed", False))
    discriminative = winner_changed or bool(getattr(rep, "incumbent_confirmed_alternative_refuted", False))
    rec: dict[str, Any] = {
        "generation_index": int(gen),
        "evidence_id": obs.evidence_id,
        "step_index": int(obs.step_index),
        "domain": obs.domain,
        "tolerance": float(obs.tolerance),
        "active_concept_count": len(pre_concepts),
        "verifier_calls": int(verifier_calls),
        "candidate_eval_calls": int(candidate_eval_calls),
        "chosen_action": rep.chosen_action,
        "selected_meta_action": str(dt0.get("selected_meta_action", "")),
        "eligible_actions": list(dt0.get("eligible_actions") or ()),
        "policy_digest": str(dt0.get("policy_digest", "")),
        "budget_before": deepcopy(dt0.get("budget_before") or {}),
        "requested_operation": getattr(rep, "requested_operation", None),
        "effective_operation": getattr(rep, "effective_operation", None) or rep.chosen_action,
        "candidate_scores": {k: round(float(v), 6) for k, v in dict(rep.candidate_scores).items()},
        "active_queries_issued": int(getattr(rep, "active_queries_issued", 0) or 0),
        "queries_used": queries_used,
        "queries_attempted": queries_attempted,
        "acquired_evidence_ids": acquired_eids,
        "acquired_evidence_digests": {
            eid: th.obligations[eid].observation_digest for eid in acquired_eids if eid in th.obligations
        },
        "query_telemetry": {
            "selected": int(query_selected or bool(query_attempts) or bool(acquired_eids)),
            "attempted": len(query_attempts),
            "failed": sum(str(q["status"]).startswith("failed") for q in query_attempts),
            "succeeded": succeeded,
            "discriminative": int(succeeded > 0 and discriminative),
            "winner_changed": int(succeeded > 0 and winner_changed),
        },
        "pre_disagreement": round(float(getattr(rep, "pre_disagreement", 0.0) or 0.0), 6),
        "normalized_pre_disagreement": round(
            float(dt0.get("normalized_pre_disagreement", (getattr(rep, "pre_disagreement", 0.0) or 0.0) / max(float(obs.tolerance), 1e-6))),
            6,
        ),
        "post_disagreement": round(float(getattr(rep, "post_disagreement", 0.0) or 0.0), 6),
        "contradiction_resolved": bool(rep.contradiction_resolved),
        "step_validated": bool(rep.contradiction_resolved and final_rmse is not None and final_rmse <= float(obs.tolerance) + 1e-9),
        "minted_concept_ids": sorted(minted_concept_versions.keys()),
        "minted_concept_versions": minted_concept_versions,
        "used_concept_ids": sorted(exec_concept_versions.keys()),
        "executed_concept_versions": exec_concept_versions,
        "accepted_structure_changes": bool(dt_final.get("accepted_structure_changes", rep.chosen_action not in {"Reuse", "NoChange"})),
        "pre_state_digest": str(dt0.get("pre_state_digest", "")),
        "post_state_digest": str(dt_final.get("post_state_digest", th.theory_sha256())),
        "epistemic_debt": json.loads(json.dumps(list(getattr(rep, "epistemic_debt", None) or []), default=str)),
        "initial_rmse": round(float(rep.initial_rmse), 6) if math.isfinite(rep.initial_rmse) else None,
        "final_rmse": round(final_rmse, 6) if final_rmse is not None else None,
        "decision_transitions": dts,
    }
    if executed_feats:
        rec["executed_feature_vector"] = executed_feats
        rec["u3_state_features"] = executed_feats
    return rec


def _trajectory_groups(lineage_id: str, arm: str, trajectory: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Single chronological public explore trajectory per lineage stream so cross-generational delayed reuse is credited."""
    if not trajectory:
        return []
    return [{"trajectory_id": f"{lineage_id}__{arm}", "split": "public", "steps": list(trajectory)}]


def _concepts_by_generation(th: GlobalTheoryState) -> dict[str, dict[str, Any]]:
    return {
        cid: {
            "version": int(c.version),
            "body_ir": c.body_ir,
            "introduced_generation": TrackA.concept_introduced_generation(c),
            "deps": dict(c.dependency_concept_versions),
        }
        for cid, c in sorted(th.active_concept_index().items())
    }


def _make_explore_proposer(ctx: StreamContext, lineage_id: str, arm: str, gen: int) -> Any:
    if ctx.proposer_factory is not None:
        return ctx.proposer_factory(f"{lineage_id}__{arm}", gen)
    if ctx.transport == "zero_token":
        return None
    key = f"{arm}__g{gen}" if arm.startswith("diag__") else f"{lineage_id}__{arm}__g{gen}"
    return U3JournaledProposer(ctx, key)


def _receipt_has_unknown_usage(rec: Any) -> bool:
    if isinstance(rec, dict):
        return (not bool(rec.get("usage_known", True))) or int(rec.get("usage_unknown_attempt_count", 0) or 0) > 0
    return (not bool(getattr(rec, "usage_known", True))) or int(getattr(rec, "usage_unknown_attempt_count", 0) or 0) > 0


def run_generation_explore(
    state: GlobalTheoryState,
    policy: LearnedRevisionPolicy,
    spec: LineageSpec,
    gen: int,
    ctx: StreamContext,
    arm: str,
    observations: list[WorldObservation] | None = None,
    *,
    max_active_queries_override: tuple[int, int, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    bv = resolve_budget_vector(ctx.protocol)
    proposer = _make_explore_proposer(ctx, spec.lineage_id, arm, gen)
    if max_active_queries_override is not None:
        q_step, q_gen, q_lin = max_active_queries_override
    else:
        q_step = int(bv["max_active_queries_per_step"])
        q_gen = int(bv["max_active_queries_per_generation"])
        q_lin = int(bv["max_active_queries_per_lineage"])
    eng = make_engine(
        policy,
        oracle=spec.oracle,
        external_proposer=proposer,
        concept_proposal_mode="deterministic_grammar" if ctx.transport == "zero_token" else "open_dialectical",
        max_active_queries=q_gen,
        max_active_queries_per_step=q_step,
        max_active_queries_per_generation=q_gen,
        max_active_queries_per_lineage=q_lin,
        active_query_points_per_call=int(bv["active_query_points_per_call"]),
        budget_vector=bv,
    )
    records: list[dict[str, Any]] = []
    before_exp = _receipt_count(state, "explain_obligation")
    before_cand = _receipt_count(state, "candidate_eval")
    status = "completed"
    pause_reason = None
    prior_receipts = list(getattr(proposer, "call_receipts", ()))
    accounted_query_ids = set(state.active_query_ledger)
    if not any(_receipt_has_unknown_usage(r) for r in prior_receipts):
        try:
            for obs in (spec.explore[gen] if observations is None else observations):
                pre_concepts = {cid: int(c.version) for cid, c in state.active_concept_index().items()}
                step_before_exp = _receipt_count(state, "explain_obligation")
                step_before_cand = _receipt_count(state, "candidate_eval")
                prior_query_ids = set(state.active_query_ledger)
                rep = eng.hegel_step(state, obs)
                step_query_ids = state.active_query_ledger.keys() - prior_query_ids
                records.append(
                    _step_record(
                        gen,
                        obs,
                        rep,
                        pre_concepts,
                        state,
                        verifier_calls=_receipt_count(state, "explain_obligation") - step_before_exp,
                        candidate_eval_calls=_receipt_count(state, "candidate_eval") - step_before_cand,
                        query_attempts=tuple(state.active_query_ledger[q] for q in step_query_ids),
                    )
                )
                accounted_query_ids.update(step_query_ids)
            if isinstance(proposer, U3JournaledProposer):
                proposer.raise_if_unresolved_failure()
        except InfraExecutionPausedError as exc:
            status = "paused_cli_failure"
            pause_reason = str(exc)
    raw_calls = [r.to_dict() if hasattr(r, "to_dict") else dict(r) for r in getattr(proposer, "call_receipts", ())]
    if any(_receipt_has_unknown_usage(c) for c in raw_calls):
        if proposer is not None:
            proposer.budget_exhaustion = "unknown_usage_unbounded"
        status = "paused_unknown_usage"
    ledger = u2r._u2_cost_ledger(raw_calls)
    soft_cap = float(bv["soft_scope1_v2_cap_per_generation_stream"])
    overshoot = max(0.0, round(float(ledger["scope1_v2_known"]) - soft_cap, 4))
    query_by_domain = {
        dom: _sum_counts((r["query_telemetry"] for r in records if r["domain"] == dom), _QUERY_COUNTS)
        for dom in sorted({r["domain"] for r in records})
    }
    # A post-query proposer pause can leave a durable oracle attempt without a finished step report.
    for q in state.active_query_ledger.keys() - accounted_query_ids:
        attempt = state.active_query_ledger[q]
        counts = query_by_domain.setdefault(attempt["domain"], dict.fromkeys(_QUERY_COUNTS, 0))
        counts["selected"] += 1
        counts["attempted"] += 1
        counts["failed"] += int(str(attempt["status"]).startswith("failed"))
        counts["succeeded"] += int(attempt["status"] == "succeeded")
    return records, {
        "status": status,
        **({"pause_reason": pause_reason} if pause_reason is not None else {}),
        "verification_cost": _receipt_count(state, "explain_obligation") - before_exp,
        "candidate_eval_cost": _receipt_count(state, "candidate_eval") - before_cand,
        "active_queries_issued": sum(int(r.get("active_queries_issued", 0)) for r in records),
        "query_telemetry_by_domain": query_by_domain,
        "query_telemetry": _sum_counts(query_by_domain.values(), _QUERY_COUNTS),
        "budget_exhaustion": getattr(proposer, "budget_exhaustion", None),
        "soft_scope1_v2_cap": soft_cap,
        "soft_scope1_v2_overshoot_units": overshoot,
        "soft_scope1_v2_overshoot": overshoot > 0.0,
        "proposer_request_audit": {
            "physical_uuids": len({c["call_uuid"] for c in raw_calls if c.get("call_uuid")}),
            "logical_reuses": int(getattr(proposer, "logical_cache_reuses", 0)),
            "post_query_reproposals": int(getattr(proposer, "post_query_reproposal_calls", 0)),
            "soft_cap_overshoots": int(overshoot > 0.0),
        },
        "call_ledger": ledger,
    }


def _stream_decision_config_digest(spec: LineageSpec, arm: str, ctx: StreamContext) -> str:
    bv = resolve_budget_vector(ctx.protocol)
    payload = {
        "lineage_id": spec.lineage_id,
        "arm": arm,
        "flags": U3_ARM_FLAGS[arm],
        "transport": ctx.transport,
        "budget_vector": bv,
        "parameter_gauge_version": PARAMETER_GAUGE_VERSION,
        "promotion_delta": PROMOTION_DELTA,
        "promotion_eps": PROMOTION_EPS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _generation_checkpoint_path(out_dir: Path, lineage_id: str, arm: str, gen_idx: int) -> Path:
    return Path(out_dir) / "checkpoints" / "generations" / f"{lineage_id}__{arm}__S{gen_idx}.json"


def _save_stream_generation_checkpoint(
    out_dir: Path | None,
    *,
    lineage_id: str,
    arm: str,
    gen_idx: int,
    parent_ckpt_sha256: str,
    decision_config_digest: str,
    theory: GlobalTheoryState,
    policy: LearnedRevisionPolicy,
    trajectory: list[dict[str, Any]],
    gates: list[dict[str, Any]],
    costs: list[dict[str, Any]],
) -> str:
    theory.lineage_id = lineage_id
    theory.generation_index = int(gen_idx)
    theory.parent_checkpoint_digest = str(parent_ckpt_sha256)
    atomic_ckpt = theory.export_generation_checkpoint(
        policy,
        evidence_ledger_cursor=len(theory.obligations),
        cost_ledger_cursor=len(costs),
        decision_config_digest=decision_config_digest,
    )
    if out_dir is not None:
        bundle: dict[str, Any] = {
            "bundle_schema": "u3_stream_generation_checkpoint_v1",
            "lineage_id": lineage_id,
            "arm": arm,
            "generation_index": int(gen_idx),
            "parent_checkpoint_sha256": str(parent_ckpt_sha256),
            "decision_config_digest": decision_config_digest,
            "atomic_checkpoint": atomic_ckpt,
            "trajectory_prefix": deepcopy(trajectory),
            "gates_prefix": deepcopy(gates),
            "costs_prefix": deepcopy(costs),
        }
        bundle["bundle_sha256"] = hashlib.sha256(
            json.dumps({k: v for k, v in bundle.items() if k != "bundle_sha256"}, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        path = _generation_checkpoint_path(out_dir, lineage_id, arm, gen_idx)
        write_json_checkpoint(path, bundle, base=path, allow_nan=True)
    return str(atomic_ckpt["checkpoint_sha256"])


def _load_and_verify_stream_generation_chain(
    out_dir: Path,
    *,
    spec: LineageSpec,
    arm: str,
    decision_config_digest: str,
) -> tuple[
    list[tuple[GlobalTheoryState, LearnedRevisionPolicy]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    str,
] | None:
    """Validate contiguous persisted `S_0..S_k` checkpoints on disk; fail closed on any tampering/swap (`P1-03`)."""
    s0_path = _generation_checkpoint_path(out_dir, spec.lineage_id, arm, 0)
    if not s0_path.exists():
        # Reject orphaned later checkpoints if S_0 is missing
        for g_orphan in range(1, spec.generations + 1):
            if _generation_checkpoint_path(out_dir, spec.lineage_id, arm, g_orphan).exists():
                raise U3ProtocolError(f"Corrupt checkpoint chain for {spec.lineage_id}__{arm}: S_{g_orphan} exists without S_0")
        return None

    states: list[tuple[GlobalTheoryState, LearnedRevisionPolicy]] = []
    trajectory: list[dict[str, Any]] = []
    gates: list[dict[str, Any]] = []
    costs: list[dict[str, Any]] = []
    expected_parent_sha = ""
    saw_gap = False

    for g_idx in range(spec.generations + 1):
        path = _generation_checkpoint_path(out_dir, spec.lineage_id, arm, g_idx)
        if not path.exists():
            saw_gap = True
            continue
        if saw_gap:
            raise U3ProtocolError(f"Non-contiguous generation checkpoint chain at {path}")
        try:
            bundle = read_json_checkpoint(path)
        except Exception as exc:  # noqa: BLE001
            raise U3ProtocolError(f"Unreadable generation checkpoint {path}: {exc}") from exc
        if not isinstance(bundle, dict) or bundle.get("bundle_schema") != "u3_stream_generation_checkpoint_v1":
            raise U3ProtocolError(f"Invalid generation checkpoint schema at {path}")
        expected_bundle_sha = str(bundle.get("bundle_sha256", ""))
        actual_bundle_sha = hashlib.sha256(
            json.dumps({k: v for k, v in bundle.items() if k != "bundle_sha256"}, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        if not expected_bundle_sha or actual_bundle_sha != expected_bundle_sha:
            raise U3ProtocolError(f"Generation checkpoint bundle SHA-256 mismatch at {path}")
        if bundle.get("lineage_id") != spec.lineage_id:
            raise U3ProtocolError(
                f"Swapped lineage checkpoint rejected at {path}: expected {spec.lineage_id!r}, got {bundle.get('lineage_id')!r}"
            )
        if bundle.get("arm") != arm:
            raise U3ProtocolError(
                f"Swapped arm checkpoint rejected at {path}: expected {arm!r}, got {bundle.get('arm')!r}"
            )
        if int(bundle.get("generation_index", -1)) != g_idx:
            raise U3ProtocolError(
                f"Swapped generation checkpoint rejected at {path}: expected S_{g_idx}, got S_{bundle.get('generation_index')}"
            )
        if bundle.get("decision_config_digest") != decision_config_digest:
            raise U3ProtocolError(f"Decision config digest mismatch on generation checkpoint {path}")
        if str(bundle.get("parent_checkpoint_sha256", "")) != expected_parent_sha:
            raise U3ProtocolError(f"Broken parent_checkpoint_sha256 chain at {path}")

        atomic_ckpt = bundle.get("atomic_checkpoint")
        if not isinstance(atomic_ckpt, dict):
            raise U3ProtocolError(f"Missing atomic_checkpoint payload at {path}")
        if atomic_ckpt.get("decision_config_digest") != decision_config_digest:
            raise U3ProtocolError(f"Atomic checkpoint decision_config_digest mismatch at {path}")
        try:
            th_restored, pi_restored = GlobalTheoryState.restore_generation_checkpoint(atomic_ckpt)
        except Exception as exc:  # noqa: BLE001
            raise U3ProtocolError(f"Atomic checkpoint restore failed at {path}: {exc}") from exc
        if pi_restored is None:
            raise U3ProtocolError(f"Restored checkpoint at {path} has null policy_state")
        if th_restored.lineage_id != spec.lineage_id or int(th_restored.generation_index) != g_idx:
            raise U3ProtocolError(f"Restored theory metadata mismatch at {path}")
        if str(th_restored.parent_checkpoint_digest) != expected_parent_sha:
            raise U3ProtocolError(f"Restored theory parent_checkpoint_digest mismatch at {path}")
        if int(atomic_ckpt.get("evidence_ledger_cursor", -1)) != len(th_restored.obligations):
            raise U3ProtocolError(f"Evidence cursor mismatch at {path}")
        costs_pref = list(bundle.get("costs_prefix") or ())
        if int(atomic_ckpt.get("cost_ledger_cursor", -1)) != len(costs_pref) or len(costs_pref) != g_idx:
            raise U3ProtocolError(f"Cost cursor mismatch at {path}")

        states.append((th_restored.clone(purpose="isolated_branch"), TrackA.clone_policy(pi_restored)))
        trajectory = deepcopy(list(bundle.get("trajectory_prefix") or ()))
        gates = deepcopy(list(bundle.get("gates_prefix") or ()))
        costs = deepcopy(costs_pref)
        expected_parent_sha = str(atomic_ckpt["checkpoint_sha256"])

    return states, trajectory, gates, costs, expected_parent_sha


def load_persisted_stream(out_dir: Path, spec: LineageSpec, arm: str, ctx: StreamContext) -> dict[str, Any] | None:
    """Restore a full completed `stream` dict (including `states = S_0..S_G`) from persisted generation checkpoints."""
    dec_dig = _stream_decision_config_digest(spec, arm, ctx)
    loaded = _load_and_verify_stream_generation_chain(out_dir, spec=spec, arm=arm, decision_config_digest=dec_dig)
    if loaded is None:
        return None
    states, trajectory, gates, costs, final_sha = loaded
    if len(states) != spec.generations + 1:
        return None
    traj_digest = hashlib.sha256(json.dumps([trajectory, gates], sort_keys=True, default=str).encode("utf-8")).hexdigest()
    return {
        "lineage_id": spec.lineage_id,
        "arm": arm,
        "status": "completed",
        "states": states,
        "final_checkpoint_sha256": final_sha,
        "trajectory": trajectory,
        "gates": gates,
        "costs": costs,
        "trajectory_digest": traj_digest,
    }


def run_arm_stream(spec: LineageSpec, arm: str, ctx: StreamContext | None = None) -> dict[str, Any]:
    """Execute ONE isolated `Lineage x Arm` stream (`P0-01`, `P0-03`, `P1-03`, `P1-05`, `P1-06`, `P1-08`)."""
    TrackA.require()
    ctx = ctx or StreamContext()
    bv = resolve_budget_vector(ctx.protocol)
    flags = U3_ARM_FLAGS[arm]
    dec_cfg_digest = _stream_decision_config_digest(spec, arm, ctx)

    resumed = (
        _load_and_verify_stream_generation_chain(ctx.out_dir, spec=spec, arm=arm, decision_config_digest=dec_cfg_digest)
        if ctx.out_dir is not None
        else None
    )
    if resumed is not None:
        states, trajectory, gates, costs, parent_ckpt_sha = resumed
        start_gen = len(states) - 1
        h_inc, pi_inc = states[-1][0].clone(purpose="isolated_branch"), TrackA.clone_policy(states[-1][1])
    else:
        h0 = TrackA.new_state(spec.lineage_id, 0)
        pi0 = TrackA.initial_policy()
        h_inc = h0.clone(purpose="isolated_branch")
        pi_inc = TrackA.clone_policy(pi0)
        trajectory = []
        gates = []
        costs = []
        start_gen = 0
        parent_ckpt_sha = _save_stream_generation_checkpoint(
            ctx.out_dir,
            lineage_id=spec.lineage_id,
            arm=arm,
            gen_idx=0,
            parent_ckpt_sha256="",
            decision_config_digest=dec_cfg_digest,
            theory=h_inc,
            policy=pi_inc,
            trajectory=trajectory,
            gates=gates,
            costs=costs,
        )
        states = [(h_inc.clone(purpose="isolated_branch"), TrackA.clone_policy(pi_inc))]

    status = "completed"
    for g in range(start_gen, spec.generations):
        h_before_explore = TrackA.set_generation(h_inc.clone(purpose="isolated_branch"), g)
        h_start = h_before_explore.clone(purpose="isolated_branch")
        records, cost = run_generation_explore(h_start, pi_inc, spec, g, ctx, arm)
        trajectory.extend(records)
        costs.append({"generation_index": g, **cost})
        if not cost["status"].startswith("completed"):
            status = cost["status"]
            break

        # --- Non-rollback actual public evidence delta (`P0-01`: scheduled + active-query rows + query ledger) ---
        actual_delta = TrackA.collect_public_evidence_delta(h_before_explore, h_start)
        gate: dict[str, Any] = {
            "generation_index": g,
            "evidence_delta": {
                "new_evidence_ids": list(actual_delta.get("new_evidence_ids") or ()),
                "active_query_attempts_delta": int((actual_delta.get("cost_summary") or {}).get("active_query_attempts_delta", 0)),
                "active_query_rows_delta": int((actual_delta.get("cost_summary") or {}).get("active_query_rows_delta", 0)),
            },
        }

        # --- H promotion (`promotion_H[g]`, common observed prefix comparison, `P0-01` + `P0-05` + `P1-06`) ---
        if flags["structure_evolution"]:
            incumbent_with_facts = TrackA.retain_with_new_evidence(
                h_before_explore.clone(purpose="isolated_branch"),
                cost_records=[cost],
                actual_delta=actual_delta,
            )
            integ = integrity_gate(h_start)
            u_c = panel_utility(h_start, pi_inc, spec.promotion[g], budget_vector=bv)
            u_i = panel_utility(incumbent_with_facts, pi_inc, spec.promotion[g], budget_vector=bv)
            consolidate = u_c["utility"] >= u_i["utility"] - PROMOTION_EPS and theory_mdl(h_start) < theory_mdl(incumbent_with_facts)
            promote_h = (
                integ["passed"]
                and u_c["status"] == "ok"
                and u_i["status"] == "ok"
                and u_c["engine_error_count"] == 0
                and u_i["engine_error_count"] == 0
                and (u_c["utility"] - u_i["utility"] > PROMOTION_DELTA or consolidate)
            )
            if promote_h:
                h_next = h_start
            else:
                h_next = TrackA.retain_with_new_evidence(
                    h_before_explore.clone(purpose="isolated_branch"),
                    failed_receipts=[
                        {
                            "generation_index": g,
                            "reason": "promotion_H_rejected",
                            "u_candidate": u_c["utility"],
                            "u_incumbent": u_i["utility"],
                            "integrity": integ["passed"],
                            "candidate_engine_errors": u_c["engine_error_count"],
                            "incumbent_engine_errors": u_i["engine_error_count"],
                        }
                    ],
                    cost_records=[cost],
                    actual_delta=actual_delta,
                )
            gate["H"] = {
                "promoted": bool(promote_h),
                "integrity": integ["passed"],
                "u_candidate": u_c["utility"],
                "u_incumbent": u_i["utility"],
                "consolidation": bool(consolidate),
                "candidate_engine_errors": u_c["engine_error_count"],
                "incumbent_engine_errors": u_i["engine_error_count"],
                "calibration_errors": u_c["calibration_errors"] + u_i["calibration_errors"],
            }
        else:
            # `00_Frozen` / `01_PolicyEvolution`: keep frozen initial structure + ALL accumulated arm evidence & costs!
            h_next = TrackA.retain_evidence_on_frozen_structure(
                h_before_explore,
                h_start,
                cost_records=[cost],
                actual_delta=actual_delta,
            )
            gate["H"] = {"promoted": False, "frozen": True, "retained_obligations": len(h_next.obligations)}

        # --- pi promotion (`promotion_pi[g]` decision calibration tranche WITH oracle + bounded search, `P1-05` + `P0-05`) ---
        if flags["policy_evolution"]:
            pi_cand = TrackA.update_policy(pi_inc, _trajectory_groups(spec.lineage_id, arm, trajectory))
            # Profiling belongs to the generation cost ledger; checkpointed policy state must be reproducible.
            costs[-1]["policy_fit_cpu_ms"] = round(pi_cand.fit_cpu_ms - pi_inc.fit_cpu_ms, 4)
            pi_cand.fit_cpu_ms = pi_inc.fit_cpu_ms
            assert spec.promotion_pi_oracle is not None
            p_c = decision_calibration_utility(
                h_next,
                pi_cand,
                spec.promotion_pi[g],
                calibration_oracle=spec.promotion_pi_oracle,
                budget_vector=bv,
            )
            p_i = decision_calibration_utility(
                h_next,
                pi_inc,
                spec.promotion_pi[g],
                calibration_oracle=spec.promotion_pi_oracle,
                budget_vector=bv,
            )
            cheaper = p_c["utility"] >= p_i["utility"] - PROMOTION_EPS and p_c["decision_cost"] < p_i["decision_cost"]
            promote_pi = (
                p_c["status"] == "ok"
                and p_i["status"] == "ok"
                and p_c["engine_error_count"] == 0
                and p_i["engine_error_count"] == 0
                and (p_c["utility"] - p_i["utility"] > PROMOTION_DELTA or cheaper)
            )
            pi_next = pi_cand if promote_pi else pi_inc
            gate["pi"] = {
                "promoted": bool(promote_pi),
                "u_candidate": p_c["utility"],
                "u_incumbent": p_i["utility"],
                "cost_candidate": p_c["decision_cost"],
                "cost_incumbent": p_i["decision_cost"],
                "verification_cost_candidate": p_c["verification_cost"],
                "verification_cost_incumbent": p_i["verification_cost"],
                "queries_candidate": p_c["queries_issued"],
                "queries_incumbent": p_i["queries_issued"],
                "queries_attempted_candidate": p_c["queries_attempted"],
                "queries_attempted_incumbent": p_i["queries_attempted"],
                "queries_failed_candidate": p_c["queries_failed"],
                "queries_failed_incumbent": p_i["queries_failed"],
                "query_rows_requested_candidate": p_c["query_rows_requested"],
                "query_rows_requested_incumbent": p_i["query_rows_requested"],
                "promotion_reason": (
                    "utility_gain" if promote_pi and p_c["utility"] - p_i["utility"] > PROMOTION_DELTA
                    else "equivalent_utility_lower_cost" if promote_pi else "rejected"
                ),
                "per_task_candidate": {
                    "loss": p_c["per_task_loss"], "classification": p_c["task_classifications"],
                    "costs": p_c.get("per_task_costs", {}),
                    "decisions": p_c["per_task_decisions"],
                },
                "per_task_incumbent": {
                    "loss": p_i["per_task_loss"], "classification": p_i["task_classifications"],
                    "costs": p_i.get("per_task_costs", {}),
                    "decisions": p_i["per_task_decisions"],
                },
                "candidate_digest": TrackA.policy_digest(pi_cand)[:16],
                "candidate_engine_errors": p_c["engine_error_count"],
                "incumbent_engine_errors": p_i["engine_error_count"],
                "calibration_errors": p_c["calibration_errors"] + p_i["calibration_errors"],
            }
        else:
            pi_next = pi_inc
            gate["pi"] = {"promoted": False, "frozen": True}

        h_inc = TrackA.set_generation(h_next, g + 1)
        h_inc.parent_checkpoint_digest = str(parent_ckpt_sha)
        pi_inc = TrackA.clone_policy(pi_next)
        gate["checkpoint_digest"] = TrackA.checkpoint_digest(
            h_inc,
            pi_inc,
            evidence_ledger_cursor=len(h_inc.obligations),
            cost_ledger_cursor=len(costs),
            decision_config_digest=dec_cfg_digest,
        )
        gates.append(gate)
        parent_ckpt_sha = _save_stream_generation_checkpoint(
            ctx.out_dir,
            lineage_id=spec.lineage_id,
            arm=arm,
            gen_idx=g + 1,
            parent_ckpt_sha256=parent_ckpt_sha,
            decision_config_digest=dec_cfg_digest,
            theory=h_inc,
            policy=pi_inc,
            trajectory=trajectory,
            gates=gates,
            costs=costs,
        )
        states.append((h_inc.clone(purpose="isolated_branch"), TrackA.clone_policy(pi_inc)))

    traj_digest = hashlib.sha256(json.dumps([trajectory, gates], sort_keys=True, default=str).encode("utf-8")).hexdigest()
    return {
        "lineage_id": spec.lineage_id,
        "arm": arm,
        "status": status,
        "states": states,
        "trajectory": trajectory,
        "gates": gates,
        "costs": costs,
        "trajectory_digest": traj_digest,
    }


def evaluate_stream(spec: LineageSpec, stream: dict[str, Any], *, budget_vector: dict[str, Any] | None = None) -> dict[str, Any]:
    """Post-hoc sealed holdout evaluation of every frozen checkpoint `S_0..S_G` + fixed-denominator progress."""
    ref_ids = spec.explore_evidence_ids()
    curve: list[float] = []
    progress: list[dict[str, Any]] = []
    eval_details: list[dict[str, Any]] = []
    for g, (th, pi) in enumerate(stream["states"]):
        pu = panel_utility(th, pi, spec.holdout, budget_vector=budget_vector)
        curve.append(pu["utility"])
        eval_details.append(pu)
        progress.append({"generation_index": g, **TrackA.epistemic_progress(th, ref_ids)})
    states = stream["states"]
    retro = [TrackA.delta_r_retro(states[g][0], states[g + 1][0], ref_ids) for g in range(len(states) - 1)]
    final_th, final_pi = states[-1]
    cross_grid = (
        panel_utility(final_th, final_pi, list(spec.secondary_cross_grid_holdout), budget_vector=budget_vector)
        if spec.secondary_cross_grid_holdout and len(states) == spec.generations + 1 else None
    )
    term_eval = eval_details[-1]
    return {
        "holdout_curve": curve,
        "Y_terminal": curve[-1],
        "secondary_cross_grid_utility": cross_grid["utility"] if cross_grid is not None else None,
        "secondary_cross_grid_details": cross_grid,
        "terminal_holdout_details": {
            "status": term_eval["status"],
            "per_task_loss": term_eval["per_task_loss"],
            "task_classifications": term_eval["task_classifications"],
            "scientific_abstention_count": term_eval["scientific_abstention_count"],
            "local_stale_edge_count": term_eval["local_stale_edge_count"],
            "engine_error_count": term_eval["engine_error_count"],
            "calibration_errors": term_eval["calibration_errors"],
            "verification_cost": term_eval["verification_cost"],
        },
        "epistemic_progress": progress,
        "delta_r_retro": retro,
        "final_concepts": _concepts_by_generation(final_th),
        "integrity_terminal": integrity_gate(final_th),
    }


# ============================================================================
# 5. Counterfactuals, Opportunity Funnel, & Bidirectional Interventions (`P1-05`, `P1-07`)
# ============================================================================


def one_shot_batch(
    spec: LineageSpec,
    actual_observations: list[WorldObservation] | None = None,
    *,
    ctx: StreamContext | None = None,
    batch_mode: str = "matched_accumulated_evidence",
    matched_active_query_cap: int | None = None,
) -> dict[str, Any]:
    """Single-generation batch learning on actual accumulated public evidence `D_batch` (`P1-07`: matched total lineage budget)."""
    TrackA.require()
    eff_ctx = ctx or StreamContext()
    bv = resolve_budget_vector(eff_ctx.protocol)
    th = TrackA.new_state(spec.lineage_id, 0)
    pi0 = TrackA.initial_policy()

    # Match One-Shot Batch's proposal ceiling to arm `11`'s total cumulative lineage proposal ceiling (`G * per_gen_budget`)
    n_gens = max(1, int(spec.generations))
    matched_max_calls = n_gens * int(bv["max_logical_calls_per_generation_stream"])
    matched_soft_cap = round(n_gens * float(bv["soft_scope1_v2_cap_per_generation_stream"]), 4)
    batch_bv = {
        **bv,
        "max_logical_calls_per_generation_stream": matched_max_calls,
        "soft_scope1_v2_cap_per_generation_stream": matched_soft_cap,
        "scope1_v2_cap_per_generation_stream": matched_soft_cap,
    }
    base_proto = dict(eff_ctx.protocol) if isinstance(eff_ctx.protocol, dict) else {}
    batch_ctx = StreamContext(
        transport=eff_ctx.transport,
        protocol={**base_proto, "budget_vector": batch_bv} if eff_ctx.protocol is not None else {"budget_vector": batch_bv},
        out_dir=eff_ctx.out_dir,
        proposer_factory=eff_ctx.proposer_factory,
    )

    if batch_mode == "matched_accumulated_evidence":
        if actual_observations is not None:
            # `actual_observations` already contains ALL public + active-query rows acquired by arm `11`;
            # NEVER allow extra active queries when arm `11` acquired none (unless an explicit non-zero cap override was supplied).
            obs_batch = list(actual_observations)
            extra_q = max(0, int(matched_active_query_cap)) if matched_active_query_cap is not None else 0
            q_override = (
                min(int(bv["max_active_queries_per_step"]), extra_q),
                extra_q,
                extra_q,
            )
        else:
            obs_batch = [o for gen in spec.explore for o in gen]
            cap_q = (
                max(0, int(matched_active_query_cap))
                if matched_active_query_cap is not None
                else int(bv["max_active_queries_per_lineage"])
            )
            q_override = (
                min(int(bv["max_active_queries_per_step"]), cap_q),
                cap_q,
                cap_q,
            )
    elif batch_mode == "same_budget_active_from_scratch":
        obs_batch = [o for gen in spec.explore for o in gen]
        cap_q = (
            max(0, int(matched_active_query_cap))
            if matched_active_query_cap is not None
            else int(bv["max_active_queries_per_lineage"])
        )
        q_override = (
            min(int(bv["max_active_queries_per_step"]), cap_q),
            cap_q,
            cap_q,
        )
    else:
        raise ValueError(f"Unsupported one_shot_batch batch_mode: {batch_mode!r}")

    arm_key = f"diag__{spec.lineage_id}__one_shot_batch"
    h_before = th.clone(purpose="isolated_branch")
    records, cost = run_generation_explore(
        th,
        pi0,
        spec,
        0,
        batch_ctx,
        arm_key,
        observations=obs_batch,
        max_active_queries_override=q_override,
    )
    if not cost["status"].startswith("completed"):
        return {
            "status": cost["status"],
            "batch_mode": batch_mode,
            "transport": eff_ctx.transport,
            "Y_terminal": None,
            "verification_cost": cost["verification_cost"],
            "queries_used": cost["active_queries_issued"],
            "matched_proposal_max_logical_calls": matched_max_calls,
            "matched_soft_scope1_v2_cap": matched_soft_cap,
            "additional_active_query_cap": int(q_override[1]),
            "call_ledger": cost["call_ledger"],
            "n_observations": len(obs_batch),
            "final_concepts": {},
        }

    delta = TrackA.collect_public_evidence_delta(h_before, th)
    inc_facts = TrackA.retain_with_new_evidence(h_before.clone(purpose="isolated_branch"), cost_records=[cost], actual_delta=delta)
    integ = integrity_gate(th)
    u_c = panel_utility(th, pi0, spec.promotion[-1], budget_vector=bv)
    u_i = panel_utility(inc_facts, pi0, spec.promotion[-1], budget_vector=bv)
    h_promoted = (
        integ["passed"]
        and u_c["status"] == "ok"
        and u_i["status"] == "ok"
        and u_c["engine_error_count"] == 0
        and u_i["engine_error_count"] == 0
        and (
            u_c["utility"] - u_i["utility"] > PROMOTION_DELTA
            or (u_c["utility"] >= u_i["utility"] - PROMOTION_EPS and theory_mdl(th) < theory_mdl(inc_facts))
        )
    )
    h_batch = th if h_promoted else inc_facts

    pi_cand = TrackA.update_policy(pi0, _trajectory_groups(spec.lineage_id, "one_shot_batch", records))
    assert spec.promotion_pi_oracle is not None
    p_c = decision_calibration_utility(h_batch, pi_cand, spec.promotion_pi[-1], calibration_oracle=spec.promotion_pi_oracle, budget_vector=bv)
    p_i = decision_calibration_utility(h_batch, pi0, spec.promotion_pi[-1], calibration_oracle=spec.promotion_pi_oracle, budget_vector=bv)
    pi_promoted = (
        p_c["status"] == "ok"
        and p_i["status"] == "ok"
        and p_c["engine_error_count"] == 0
        and p_i["engine_error_count"] == 0
        and (
            p_c["utility"] - p_i["utility"] > PROMOTION_DELTA
            or (p_c["utility"] >= p_i["utility"] - PROMOTION_EPS and p_c["decision_cost"] < p_i["decision_cost"])
        )
    )
    pi_batch = pi_cand if pi_promoted else pi0

    ho = panel_utility(h_batch, pi_batch, spec.holdout, budget_vector=bv)
    ho_ok = ho["status"] == "ok" and int(ho["engine_error_count"]) == 0
    return {
        "status": "completed" if ho_ok else "engine_contract_error",
        "batch_mode": batch_mode,
        "transport": eff_ctx.transport,
        "Y_terminal": ho["utility"] if ho_ok else None,
        "terminal_holdout_status": ho["status"],
        "engine_error_count": int(ho["engine_error_count"]),
        "verification_cost": int(cost["verification_cost"]),
        "queries_used": int(cost["active_queries_issued"]),
        "matched_proposal_max_logical_calls": matched_max_calls,
        "matched_soft_scope1_v2_cap": matched_soft_cap,
        "additional_active_query_cap": int(q_override[1]),
        "H_promoted": bool(h_promoted),
        "pi_promoted": bool(pi_promoted),
        "call_ledger": cost["call_ledger"],
        "n_observations": len(obs_batch),
        "final_concepts": _concepts_by_generation(h_batch),
    }


def concept_withdrawal(
    spec: LineageSpec,
    stream: dict[str, Any],
    *,
    ctx: StreamContext | None = None,
) -> dict[str, Any]:
    """Matched cross-generational concept withdrawal (`P1-07`: strictly prior `g_intro < G - 1`, unrelated wormholes preserved)."""
    TrackA.require()
    eff_ctx = ctx or StreamContext()
    bv = resolve_budget_vector(eff_ctx.protocol)
    states = stream["states"]
    h_final, pi_final = states[-1]
    h_prev, pi_prev = states[-2] if len(states) >= 2 else states[-1]
    fixed_pi_fields = {
        "rediscovery_policy_protocol": "fixed_pi_prev",
        "terminal_pi_changed": TrackA.policy_digest(pi_final) != TrackA.policy_digest(pi_prev),
        "Y_with_fixed_pi_prev": None,
        "delta_fair_rediscovery_fixed_pi_prev": None,
        "rediscovered_target_body_matched": None,
        "rediscovered_execution_witness_count": None,
    }

    prev_concepts = _concepts_by_generation(h_prev) if len(states) >= 2 else {}
    final_concepts = _concepts_by_generation(h_final)
    all_seen = {**prev_concepts, **final_concepts}
    if not all_seen:
        return {
            **fixed_pi_fields,
            "applicable": False,
            "status": "not_applicable",
            "reason": "no active concepts in prior or terminal checkpoint",
            "transport": eff_ctx.transport,
        }
    eligible_prior = (
        {
            cid: meta
            for cid, meta in prev_concepts.items()
            if int(meta["introduced_generation"]) < int(spec.generations) - 1
        }
        if (len(states) >= 2 and int(spec.generations) >= 2)
        else {}
    )
    if not eligible_prior:
        return {
            **fixed_pi_fields,
            "applicable": False,
            "status": "not_applicable",
            "reason": "terminal_generation_only_no_cross_gen_reuse",
            "transport": eff_ctx.transport,
            "terminal_only_concepts": sorted(all_seen.keys()),
        }
    target = min(eligible_prior, key=lambda c: (eligible_prior[c]["introduced_generation"], c))
    selected_from_prior = True

    # 1. Full prior & full terminal state scores (all domain nodes + wormholes intact)
    eval_prior = panel_utility(h_prev, pi_prev, spec.holdout, budget_vector=bv)
    eval_with_full = panel_utility(h_final, pi_final, spec.holdout, budget_vector=bv)
    eval_with_fixed_pi_prev = panel_utility(h_final, pi_prev, spec.holdout, budget_vector=bv)
    y_full_prior = eval_prior["utility"]
    y_with_full = eval_with_full["utility"]

    # 2. Matched starting projection at S_G preserving ALL unrelated wormholes & non-dependent domain nodes
    matched_proj = h_final.clone(purpose="isolated_branch")
    nid_map = matched_proj.concept_node_id_map()
    target_nid = nid_map.get(target, f"concept:{target}")
    unrelated_wids_before = {
        wid
        for wid, wh in matched_proj.wormholes.items()
        if wh.epistemic_status != "revoked" and wh.source_node_id != target_nid and wh.target_node_id != target_nid
    }
    eval_matched_proj = panel_utility(matched_proj, pi_final, spec.holdout, budget_vector=bv)
    y_matched_proj = eval_matched_proj["utility"]

    # 3. Mechanical withdrawal on the exact same starting state (unrelated wormholes preserved unless endpoint depended on target)
    mech = TrackA.clone_without_concepts(matched_proj, [target], allow_rediscovery=False)
    unrelated_wids_after = {
        wid
        for wid in unrelated_wids_before
        if wid in mech.wormholes and mech.wormholes[wid].epistemic_status != "revoked"
        and mech.nodes.get(mech.wormholes[wid].source_node_id) is not None
        and mech.nodes[mech.wormholes[wid].source_node_id].epistemic_status == "active"
        and mech.nodes.get(mech.wormholes[wid].target_node_id) is not None
        and mech.nodes[mech.wormholes[wid].target_node_id].epistemic_status == "active"
    }
    eval_mech = panel_utility(mech, pi_final, spec.holdout, budget_vector=bv)
    y_mech = eval_mech["utility"]

    # 4. Fair-budget re-discovery strictly from common prior S_{G-1} under `eff_ctx` (`zero_token` OR `mock`/`live` CLI)
    redisc_base = TrackA.clone_without_concepts(h_prev.clone(purpose="isolated_branch"), [target], allow_rediscovery=True)
    redisc_before = TrackA.set_generation(redisc_base.clone(purpose="isolated_branch"), spec.generations - 1)
    redisc_cand = redisc_before.clone(purpose="isolated_branch")
    arm_key = f"diag__{spec.lineage_id}__withdrawal_redisc"
    _records, cost = run_generation_explore(
        redisc_cand,
        TrackA.clone_policy(pi_prev),
        spec,
        spec.generations - 1,
        eff_ctx,
        arm_key,
    )
    if not cost["status"].startswith("completed"):
        return {
            **fixed_pi_fields,
            "applicable": True,
            "status": cost["status"],
            "transport": eff_ctx.transport,
            "withdrawn_concept": target,
            "selected_from_prior": selected_from_prior,
            "introduced_generation": eligible_prior[target]["introduced_generation"],
            "Y_full_prior": y_full_prior,
            "Y_matched_projection": y_matched_proj,
            "Y_mechanical_withdrawal": y_mech,
            "Y_fair_rediscovery": None,
            "Y_with": y_matched_proj,
            "Y_with_full_state": y_with_full,
            "Y_without_mechanical": y_mech,
            "Y_without_rediscovery": None,
            "call_ledger": cost["call_ledger"],
        }

    delta_r = TrackA.collect_public_evidence_delta(redisc_before, redisc_cand)
    redisc_inc = TrackA.retain_with_new_evidence(redisc_before.clone(purpose="isolated_branch"), cost_records=[cost], actual_delta=delta_r)
    integ_r = integrity_gate(redisc_cand)
    ur_c = panel_utility(redisc_cand, pi_prev, spec.promotion[-1], budget_vector=bv)
    ur_i = panel_utility(redisc_inc, pi_prev, spec.promotion[-1], budget_vector=bv)
    promote_r = (
        integ_r["passed"]
        and ur_c["status"] == "ok"
        and ur_i["status"] == "ok"
        and ur_c["engine_error_count"] == 0
        and ur_i["engine_error_count"] == 0
        and (
            ur_c["utility"] - ur_i["utility"] > PROMOTION_DELTA
            or (ur_c["utility"] >= ur_i["utility"] - PROMOTION_EPS and theory_mdl(redisc_cand) < theory_mdl(redisc_inc))
        )
    )
    redisc_final = redisc_cand if promote_r else redisc_inc
    eval_redisc = panel_utility(redisc_final, pi_prev, spec.holdout, budget_vector=bv)
    all_evals_ok = all(
        ev["status"] == "ok" and int(ev["engine_error_count"]) == 0
        for ev in (eval_prior, eval_with_full, eval_with_fixed_pi_prev, eval_matched_proj, eval_mech, eval_redisc)
    )
    y_redisc = eval_redisc["utility"] if all_evals_ok else None
    y_fixed = eval_with_fixed_pi_prev["utility"] if all_evals_ok else None
    target_body = "".join(eligible_prior[target]["body_ir"].split())
    matching_concepts = {
        cid for cid, c in redisc_final.active_concept_index().items() if "".join(c.body_ir.split()) == target_body
    }
    # Exercise the frozen domain routes so a minted body or stale stored binding alone cannot be a witness.
    witnesses = 0
    if matching_concepts:
        frozen = redisc_final.clone(purpose="isolated_evaluation")
        inputs: list[WorldObservation | EvaluationProbe] = [obl.observation for obl in frozen.obligations.values()]
        inputs.extend(pr for task in spec.holdout for pr in task.probes)
        for sample in inputs:
            prediction = frozen.predict_rows_detailed(
                sample.domain, sample.feature_names, sample.x_rows, sample.is_interventional, sample.intervened_var,
                allow_extrapolation=False,
            )
            if matching_concepts.intersection(prediction.executed_concept_versions):
                witnesses += 1

    return {
        **fixed_pi_fields,
        "Y_with_fixed_pi_prev": y_fixed,
        "delta_fair_rediscovery_fixed_pi_prev": (
            round(y_fixed - y_redisc, 6)
            if y_fixed is not None and y_redisc is not None and math.isfinite(y_fixed) and math.isfinite(y_redisc)
            else None
        ),
        "rediscovered_target_body_matched": bool(matching_concepts),
        "rediscovered_execution_witness_count": witnesses,
        "applicable": True,
        "status": "completed" if all_evals_ok else "engine_contract_error",
        "transport": eff_ctx.transport,
        "withdrawn_concept": target,
        "selected_from_prior": bool(selected_from_prior),
        "introduced_generation": eligible_prior[target]["introduced_generation"],
        "Y_full_prior": y_full_prior if all_evals_ok else None,
        "Y_matched_projection": y_matched_proj if all_evals_ok else None,
        "Y_mechanical_withdrawal": y_mech if all_evals_ok else None,
        "Y_fair_rediscovery": y_redisc,
        "Y_with": y_matched_proj if all_evals_ok else None,
        "Y_with_full_state": y_with_full if all_evals_ok else None,
        "Y_without_mechanical": y_mech if all_evals_ok else None,
        "Y_without_rediscovery": y_redisc,
        "unrelated_wormholes_preserved_count": len(unrelated_wids_after),
        "rediscovery_H_promoted": bool(promote_r),
        "rediscovery_verification_cost": int(cost["verification_cost"]),
        "rediscovered_concepts": sorted(_concepts_by_generation(redisc_final)),
        "call_ledger": cost["call_ledger"],
    }


def _stream_telemetry(stream: dict[str, Any], generations: int | None = None) -> dict[str, Any]:
    gates = stream.get("gates", ())
    if generations is None:
        generations = len(gates)
    promotions = [g["generation_index"] for g in gates if g.get("pi", {}).get("promoted")]
    costs = stream.get("costs", ())
    return {
        "pi_promotions_entering_next_gen": sum(g < generations - 1 for g in promotions),
        "terminal_pi_promotion": int(generations - 1 in promotions),
        "query_telemetry": _sum_counts((c.get("query_telemetry", {}) for c in costs), _QUERY_COUNTS),
        "proposer_request_audit": _sum_counts((c.get("proposer_request_audit", {}) for c in costs), _REQUEST_COUNTS),
    }


def _summary_telemetry(rows: list[dict[str, Any]]) -> dict[str, Any]:
    query_by_arm = {
        a: _sum_counts((r.get("query_telemetry", {}) for r in rows if r["arm"] == a), _QUERY_COUNTS)
        for a in U3_ARMS if U3_ARM_FLAGS[a]["policy_evolution"]
    }
    audit_by_arm = {
        a: _sum_counts((r.get("proposer_request_audit", {}) for r in rows if r["arm"] == a), _REQUEST_COUNTS)
        for a in U3_ARMS
    }
    return {
        "query_telemetry_by_arm": query_by_arm,
        "proposer_request_audit": {**_sum_counts(audit_by_arm.values(), _REQUEST_COUNTS), "by_arm": audit_by_arm},
    }


def compute_opportunity_funnel(
    stream_a: dict[str, Any],
    stream_b: dict[str, Any],
    *,
    matched_swap: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute `N1 -> N2 -> N3` policy opportunity funnel (`P1-05`).

    Distinguishes `unmatched_cross_arm_divergences` (comparing two full trajectories that may differ in intermediate
    state or live proposals) from causal `matched_state_policy_divergences` (from matched `do(pi_g) vs do(pi_0)` on
    identical `(H_g, Omega_g, budget)`).
    """
    pi0_dig = TrackA.policy_digest(TrackA.initial_policy())
    a = {(r["generation_index"], r["evidence_id"]): r for r in stream_a.get("trajectory", ()) if int(r["generation_index"]) >= 1}
    b = {(r["generation_index"], r["evidence_id"]): r for r in stream_b.get("trajectory", ()) if int(r["generation_index"]) >= 1}
    keys = sorted(set(a) & set(b))

    n1_opps = 0
    n1_actionable = 0
    n2_active_pol = 0
    n2_div = 0
    noise_div = 0
    n3_changes = 0
    cost_only = 0

    def opportunity(record: dict[str, Any]) -> tuple[bool, bool]:
        first = (record.get("decision_transitions") or [record])[0]
        elig = set(first.get("eligible_actions") or ())
        budget = first.get("budget_before") or {}
        remaining = int(budget.get("remaining_active_queries", 0))
        candidates = set(first.get("generated_candidate_ids", record.get("candidate_scores", ()))) - {""}
        conflicted = float(record.get("initial_rmse") or 0) > float(record.get("tolerance") or 0)
        competing = len(candidates) > 1 or float(first.get("pre_disagreement") or 0) > 0
        nominal = len(elig) > 1 or remaining > 0
        can_revise = len(elig) > 1 and int(budget.get("remaining_candidate_evals", 1)) > 0
        can_query = remaining > 0 and first.get("discriminating_query_available", competing)
        actionable = (can_revise and (competing or conflicted)) or can_query
        return nominal, actionable

    for k in keys:
        ra, rb = a[k], b[k]
        nominal_a, actionable_a = opportunity(ra)
        nominal_b, actionable_b = opportunity(rb)
        if not (nominal_a or nominal_b):
            continue
        n1_opps += 1
        n1_actionable += int(actionable_a or actionable_b)
        pol_diff = str(ra.get("policy_digest", "")) != str(rb.get("policy_digest", "")) or (
            bool(rb.get("policy_digest")) and str(rb.get("policy_digest")) != pi0_dig
        )
        if pol_diff:
            n2_active_pol += 1
        action_diff = (
            ra.get("selected_meta_action") != rb.get("selected_meta_action")
            or ra.get("chosen_action") != rb.get("chosen_action")
            or int(ra.get("queries_used", 0)) != int(rb.get("queries_used", 0))
        )
        cost_diff = any(int(ra.get(f, 0)) != int(rb.get(f, 0)) for f in ("verifier_calls", "candidate_eval_calls"))
        if action_diff or cost_diff:
            if pol_diff:
                n2_div += 1
            else:
                noise_div += 1
        pre_a, post_a = ra.get("pre_state_digest"), ra.get("post_state_digest")
        pre_b, post_b = rb.get("pre_state_digest"), rb.get("post_state_digest")
        # Absolute post-state differences can be inherited from an earlier step.
        structure_diff = False
        if pre_a and pre_b and post_a and post_b:
            changed_a, changed_b = pre_a != post_a, pre_b != post_b
            operation_a = ra.get("effective_operation") or ra.get("chosen_action")
            operation_b = rb.get("effective_operation") or rb.get("chosen_action")
            structure_diff = (
                changed_a != changed_b or (pre_a == pre_b and post_a != post_b)
                or (changed_a and changed_b and operation_a != operation_b)
            )
        downstream_diff = (
            list(ra.get("acquired_evidence_ids") or ()) != list(rb.get("acquired_evidence_ids") or ())
            or (ra.get("acquired_evidence_digests") or {}) != (rb.get("acquired_evidence_digests") or {})
            or list(ra.get("minted_concept_ids") or ()) != list(rb.get("minted_concept_ids") or ())
            or (ra.get("minted_concept_versions") or {}) != (rb.get("minted_concept_versions") or {})
            or structure_diff
        )
        cost_only += int(cost_diff and not action_diff and not downstream_diff)
        if pol_diff and downstream_diff:
            n3_changes += 1

    matched_div = (
        int(matched_swap["matched_state_policy_divergences"])
        if isinstance(matched_swap, dict) and matched_swap.get("matched_state_policy_divergences") is not None
        else None
    )
    return {
        "attribution_scope": "cross_arm_unmatched_trajectories_plus_optional_matched_do_pi",
        "N1_decision_opportunities": n1_opps,
        "N1_nominal_opportunities": n1_opps,
        "N1_actionable_opportunities": n1_actionable,
        "N2_active_policy_steps": n2_active_pol,
        "N2_policy_divergences": n2_div,
        "proposal_noise_divergences": noise_div,
        "unmatched_cross_arm_divergences": n2_div + noise_div,
        "unmatched_cross_arm_active_policy_divergences": n2_div,
        "unmatched_cross_arm_same_policy_divergences": noise_div,
        "matched_state_policy_divergences": matched_div,
        "matched_decision_opportunities": matched_swap.get("matched_decision_opportunities") if matched_swap else None,
        "post_divergence_branch_steps": matched_swap.get("post_divergence_branch_steps") if matched_swap else None,
        "N3_evidence_or_structure_changes": n3_changes,
        "cost_only_divergences": cost_only,
        **_stream_telemetry(stream_b),
    }


def policy_action_divergence(
    stream_a: dict[str, Any],
    stream_b: dict[str, Any],
    *,
    matched_swap: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """`G5-B` + `P1-05` opportunity funnel between paired baseline (`stream_a`) and policy-evolving (`stream_b`) streams."""
    a = {(r["generation_index"], r["evidence_id"]): r for r in stream_a.get("trajectory", ()) if r["generation_index"] >= 1}
    b = {(r["generation_index"], r["evidence_id"]): r for r in stream_b.get("trajectory", ()) if r["generation_index"] >= 1}
    keys = sorted(set(a) & set(b))
    act = sum(1 for k in keys if a[k]["chosen_action"] != b[k]["chosen_action"])
    meta_act = sum(1 for k in keys if a[k].get("selected_meta_action") != b[k].get("selected_meta_action"))
    qry = sum(1 for k in keys if a[k]["queries_used"] != b[k]["queries_used"])
    cost_a = sum(int(c.get("verification_cost", 0)) for c in stream_a.get("costs", ()) if int(c.get("generation_index", 0)) >= 1)
    cost_b = sum(int(c.get("verification_cost", 0)) for c in stream_b.get("costs", ()) if int(c.get("generation_index", 0)) >= 1)
    pi_promoted = sum(1 for gte in stream_b.get("gates", ()) if gte["pi"].get("promoted"))
    funnel = compute_opportunity_funnel(stream_a, stream_b, matched_swap=matched_swap)
    return {
        "n_steps": len(keys),
        "action_changes": act,
        "meta_action_changes": meta_act,
        "query_changes": qry,
        "verification_cost_delta": int(cost_b - cost_a),
        "pi_promotions": pi_promoted,
        "unmatched_cross_arm_divergences": funnel["unmatched_cross_arm_divergences"],
        "matched_state_policy_divergences": funnel["matched_state_policy_divergences"],
        "post_divergence_branch_steps": funnel["post_divergence_branch_steps"],
        "opportunity_funnel": funnel,
    }


def matched_policy_swap_diagnostic(
    spec: LineageSpec,
    base_theory: GlobalTheoryState,
    pi_evolved: LearnedRevisionPolicy,
    pi_baseline: LearnedRevisionPolicy | None = None,
    *,
    generation_index: int = 1,
    ctx: StreamContext | None = None,
) -> dict[str, Any]:
    """Bidirectional intervention `do(pi_g)` vs `do(pi_0)` on identical `(H_g, Omega_g, budget)` (`P1-05`)."""
    TrackA.require()
    eff_ctx = ctx or StreamContext()
    bv = resolve_budget_vector(eff_ctx.protocol)
    pi_base = TrackA.clone_policy(pi_baseline) if pi_baseline is not None else TrackA.initial_policy()
    pi_evo = TrackA.clone_policy(pi_evolved)

    pre_full = TrackA.full_checkpoint_digest(base_theory, pi_evo)
    th_evo = TrackA.set_generation(base_theory.clone(purpose="isolated_branch"), generation_index)
    th_base = TrackA.set_generation(base_theory.clone(purpose="isolated_branch"), generation_index)

    rec_evo, cost_evo = run_generation_explore(
        th_evo, pi_evo, spec, generation_index, eff_ctx, f"diag__{spec.lineage_id}__swap_pi_evo"
    )
    rec_base, cost_base = run_generation_explore(
        th_base, pi_base, spec, generation_index, eff_ctx, f"diag__{spec.lineage_id}__swap_pi_base"
    )
    if TrackA.full_checkpoint_digest(base_theory, pi_evo) != pre_full:
        raise U3ProtocolError("P0-03 violation in matched_policy_swap_diagnostic")

    actions_evo = [r["chosen_action"] for r in rec_evo]
    actions_base = [r["chosen_action"] for r in rec_base]
    def first_policy_choice(step: dict[str, Any]) -> str:
        decision = (step.get("decision_transitions") or (step,))[0]
        return str(decision.get("policy_selected_meta_action", decision.get("selected_meta_action", "")))

    meta_evo = [first_policy_choice(r) for r in rec_evo]
    meta_base = [first_policy_choice(r) for r in rec_base]
    q_evo = sum(int(r.get("queries_used", 0)) for r in rec_evo)
    q_base = sum(int(r.get("queries_used", 0)) for r in rec_base)
    attempts_evo = [int(r["queries_attempted"]) for r in rec_evo]
    attempts_base = [int(r["queries_attempted"]) for r in rec_base]
    acq_evo = [eid for r in rec_evo for eid in (r.get("acquired_evidence_ids") or ())]
    acq_base = [eid for r in rec_base for eid in (r.get("acquired_evidence_ids") or ())]
    matched_decision_opportunities = 0
    matched_step_divs = 0
    post_divergence_steps = 0
    # The engine records the post-intake theory digest and the exact inputs to each policy decision.
    pre_action_fields = (
        "pre_state_digest", "evidence_id", "step_index", "executed_feature_vector", "eligible_actions", "budget_before",
    )
    for evolved, baseline, tried_evo, tried_base in zip(rec_evo, rec_base, attempts_evo, attempts_base):
        evo_input = (evolved.get("decision_transitions") or (evolved,))[0]
        base_input = (baseline.get("decision_transitions") or (baseline,))[0]
        if (
            evo_input.get("decision_phase", "pre_query") != "pre_query"
            or base_input.get("decision_phase", "pre_query") != "pre_query"
            or not evo_input.get("pre_state_digest")
            or any(evo_input.get(key) != base_input.get(key) for key in pre_action_fields)
        ):
            post_divergence_steps += 1
            continue
        matched_decision_opportunities += 1
        if (
            evolved["chosen_action"] != baseline["chosen_action"]
            or evo_input.get("selected_meta_action") != base_input.get("selected_meta_action")
            or int(evolved.get("queries_used", 0)) != int(baseline.get("queries_used", 0))
            or tried_evo != tried_base
            or evo_input.get("policy_selected_meta_action") != base_input.get("policy_selected_meta_action")
        ):
            matched_step_divs += 1
    ev_evo = panel_utility(th_evo, pi_evo, spec.holdout, budget_vector=bv)
    ev_base = panel_utility(th_base, pi_base, spec.holdout, budget_vector=bv)
    y_evo = ev_evo["utility"]
    y_base = ev_base["utility"]
    cost_delta = int(cost_evo["verification_cost"]) - int(cost_base["verification_cost"]) + int(cost_evo["candidate_eval_cost"]) - int(cost_base["candidate_eval_cost"])

    struct_or_ev_diff = (th_evo.theory_sha256() != th_base.theory_sha256()) or (acq_evo != acq_base)
    action_diff = actions_evo != actions_base or meta_evo != meta_base or q_evo != q_base or attempts_evo != attempts_base
    if struct_or_ev_diff and abs(y_evo - y_base) > 1e-9:
        classification = "structure_or_evidence_and_utility_changed"
    elif struct_or_ev_diff:
        classification = "structure_or_evidence_changed"
    elif action_diff:
        classification = "action_changed_same_prediction"
    elif cost_delta != 0:
        classification = "cost_only_changed"
    else:
        classification = "no_change"

    both_completed = (
        cost_evo["status"].startswith("completed")
        and cost_base["status"].startswith("completed")
        and ev_evo["status"] == "ok"
        and ev_base["status"] == "ok"
        and int(ev_evo["engine_error_count"]) == 0
        and int(ev_base["engine_error_count"]) == 0
    )
    return {
        "status": "completed" if both_completed else "incomplete_diagnostics",
        "generation_index": int(generation_index),
        "pi_evolved_digest": TrackA.policy_digest(pi_evo)[:16],
        "pi_baseline_digest": TrackA.policy_digest(pi_base)[:16],
        "matched_decision_opportunities": matched_decision_opportunities,
        "matched_state_policy_divergences": int(matched_step_divs),
        "post_divergence_branch_steps": post_divergence_steps,
        "selected_meta_actions_evolved": meta_evo,
        "selected_meta_actions_baseline": meta_base,
        "chosen_actions_evolved": actions_evo,
        "chosen_actions_baseline": actions_base,
        "queries_evolved": q_evo,
        "queries_baseline": q_base,
        "queries_attempted_evolved": sum(attempts_evo),
        "queries_attempted_baseline": sum(attempts_base),
        "acquired_evidence_evolved": acq_evo,
        "acquired_evidence_baseline": acq_base,
        "verification_cost_evolved": int(cost_evo["verification_cost"]),
        "verification_cost_baseline": int(cost_base["verification_cost"]),
        "candidate_eval_cost_evolved": int(cost_evo["candidate_eval_cost"]),
        "candidate_eval_cost_baseline": int(cost_base["candidate_eval_cost"]),
        "post_theory_digest_evolved": th_evo.theory_sha256()[:16],
        "post_theory_digest_baseline": th_base.theory_sha256()[:16],
        "Y_holdout_evolved": y_evo,
        "Y_holdout_baseline": y_base,
        "Y_holdout_delta": round(y_evo - y_base, 6),
        "classification": classification,
    }


def matched_structure_withdrawal_diagnostic(
    spec: LineageSpec,
    prior_theory: GlobalTheoryState,
    prior_policy: LearnedRevisionPolicy,
    *,
    concept_id: str | None = None,
    generation_index: int = 1,
    prior_trajectory: list[dict[str, Any]] | None = None,
    ctx: StreamContext | None = None,
) -> dict[str, Any]:
    """Bidirectional intervention `do(H^+)` vs `do(H^-)` on identical `(pi_g, Omega_g, updater)` (`P1-05`)."""
    TrackA.require()
    eff_ctx = ctx or StreamContext()
    concepts = _concepts_by_generation(prior_theory)
    if not concepts:
        return {"applicable": False, "status": "not_applicable", "reason": "no active concepts in prior_theory"}
    target = concept_id if (concept_id and concept_id in concepts) else min(concepts, key=lambda c: (concepts[c]["introduced_generation"], c))

    pre_full = TrackA.full_checkpoint_digest(prior_theory, prior_policy)
    h_plus = TrackA.set_generation(prior_theory.clone(purpose="isolated_branch"), generation_index)
    h_minus = TrackA.set_generation(
        TrackA.clone_without_concepts(prior_theory.clone(purpose="isolated_branch"), [target], allow_rediscovery=True),
        generation_index,
    )
    pi_plus_in = TrackA.clone_policy(prior_policy)
    pi_minus_in = TrackA.clone_policy(prior_policy)

    rec_plus, cost_plus = run_generation_explore(h_plus, pi_plus_in, spec, generation_index, eff_ctx, f"diag__{spec.lineage_id}__h_plus")
    rec_minus, cost_minus = run_generation_explore(h_minus, pi_minus_in, spec, generation_index, eff_ctx, f"diag__{spec.lineage_id}__h_minus")
    if TrackA.full_checkpoint_digest(prior_theory, prior_policy) != pre_full:
        raise U3ProtocolError("P0-03 violation in matched_structure_withdrawal_diagnostic")

    prefix = list(prior_trajectory or ())
    pi_plus_next = TrackA.update_policy(pi_plus_in, _trajectory_groups(spec.lineage_id, "h_plus", [*prefix, *rec_plus]))
    pi_minus_next = TrackA.update_policy(pi_minus_in, _trajectory_groups(spec.lineage_id, "h_minus", [*prefix, *rec_minus]))

    feats_plus = [r.get("executed_feature_vector") for r in rec_plus]
    feats_minus = [r.get("executed_feature_vector") for r in rec_minus]
    feat_changed = feats_plus != feats_minus
    reuse_plus = sum(len(r.get("executed_concept_versions") or {}) for r in rec_plus if r.get("step_validated"))
    reuse_minus = sum(len(r.get("executed_concept_versions") or {}) for r in rec_minus if r.get("step_validated"))
    dig_plus = TrackA.policy_digest(pi_plus_next)
    dig_minus = TrackA.policy_digest(pi_minus_next)
    pol_changed = dig_plus != dig_minus

    if pol_changed and feat_changed:
        classification = "policy_and_features_changed"
    elif pol_changed:
        classification = "policy_changed"
    elif feat_changed:
        classification = "features_changed_same_policy"
    else:
        classification = "no_change"

    both_ok = cost_plus["status"].startswith("completed") and cost_minus["status"].startswith("completed")
    return {
        "applicable": True,
        "status": "completed" if both_ok else "incomplete_diagnostics",
        "withdrawn_concept": target,
        "generation_index": int(generation_index),
        "feature_vector_changed": bool(feat_changed),
        "executed_concept_reuse_plus": int(reuse_plus),
        "executed_concept_reuse_minus": int(reuse_minus),
        "executed_concept_reuse_delta": int(reuse_plus - reuse_minus),
        "next_policy_digest_plus": dig_plus[:16],
        "next_policy_digest_minus": dig_minus[:16],
        "policy_updated_differently": bool(pol_changed),
        "classification": classification,
    }


def _run_matched_interventions_on_stream(
    spec: LineageSpec,
    stream_11: dict[str, Any],
    *,
    protocol: dict[str, Any] | None = None,
    stream_01: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run zero-paid-call bidirectional `do(pi_g) vs do(pi_0)` and `do(H^+) vs do(H^-)` on persisted checkpoints (`P1-05`, `P1-07`)."""
    zero_ctx = StreamContext(transport="zero_token", protocol=protocol)
    pi0_dig = TrackA.policy_digest(TrackA.initial_policy())
    gen_swap = min(max(0, spec.generations - 1), 1)
    for g_try in range(1, spec.generations):
        if g_try < len(stream_11["states"]) and TrackA.policy_digest(stream_11["states"][g_try][1]) != pi0_dig:
            gen_swap = g_try
            break
    do_pi = matched_policy_swap_diagnostic(
        spec,
        stream_11["states"][gen_swap][0],
        stream_11["states"][gen_swap][1],
        generation_index=gen_swap,
        ctx=zero_ctx,
    )
    do_pi_01: dict[str, Any] | None = None
    if stream_01 is not None:
        gen_swap_01 = min(max(0, spec.generations - 1), 1)
        for g_try in range(1, spec.generations):
            if g_try < len(stream_01["states"]) and TrackA.policy_digest(stream_01["states"][g_try][1]) != pi0_dig:
                gen_swap_01 = g_try
                break
        do_pi_01 = matched_policy_swap_diagnostic(
            spec,
            stream_01["states"][gen_swap_01][0],
            stream_01["states"][gen_swap_01][1],
            generation_index=gen_swap_01,
            ctx=zero_ctx,
        )

    gen_h = max(0, spec.generations - 1)
    for g_try in range(1, spec.generations):
        if g_try < len(stream_11["states"]) and _concepts_by_generation(stream_11["states"][g_try][0]):
            gen_h = g_try
            break
    prior_traj = [r for r in stream_11["trajectory"] if int(r["generation_index"]) < gen_h]
    do_h = matched_structure_withdrawal_diagnostic(
        spec,
        stream_11["states"][gen_h][0],
        stream_11["states"][gen_h][1],
        generation_index=gen_h,
        prior_trajectory=prior_traj,
        ctx=zero_ctx,
    )
    ok_pi = do_pi.get("status") == "completed" and (do_pi_01 is None or do_pi_01.get("status") == "completed")
    ok_h = (not do_h.get("applicable")) or do_h.get("status") == "completed"
    out: dict[str, Any] = {
        "status": "completed" if (ok_pi and ok_h) else "incomplete_diagnostics",
        "paid_llm_calls": 0,
        "do_pi_swap": do_pi,
        "do_H_withdrawal": do_h,
    }
    if do_pi_01 is not None:
        out["do_pi_swap_01"] = do_pi_01
    return out


# ============================================================================
# 6. Statistics (`P1-09`: fixed denominator & explicit missing-lineage reporting)
# ============================================================================


def _paired(deltas: list[float], *, primary_interaction: bool = True) -> dict[str, Any]:
    units, scale = scaled_decimal_units(deltas)
    return _paired_units(units, scale, primary_interaction=primary_interaction, full_precision_ci=primary_interaction)


def _paired_units(
    units: list[int], scale: int, *, primary_interaction: bool, full_precision_ci: bool,
) -> dict[str, Any]:
    bootstrap, low, high = scaled_paired_bootstrap_ci(units, scale, full_precision_ci=full_precision_ci)
    result = {
        "n_lineages": len(units),
        "mean": bootstrap["mean_delta"] if units else None,
        "bootstrap": bootstrap if units else None,
        "sign_test": exact_sign_test_two_sided(units, eps=0) if units else None,
        "wilcoxon": exact_wilcoxon_signed_rank(units, eps=0) if units else None,
    }
    if primary_interaction:
        outcome = None
        if units:
            if low > 0:
                outcome = "positive_interaction"
            elif high < 0:
                outcome = "negative_interaction"
            else:
                outcome = "inconclusive_direction"
        result.update(
            primary_decision_rule="paired_bootstrap_95pct_ci",
            primary_decision_outcome=outcome,
            mcid_005_supported=bool(units) and low >= Fraction(1, 20),
            secondary_sensitivity_tests=["exact_sign_test", "exact_wilcoxon_signed_rank"],
        )
    return result


def _compute_complete_block_contrasts(
    y: dict[str, dict[str, float | Decimal]], lids: list[str], *, formal_primary: bool = True,
) -> dict[str, Any]:
    units, scale = scaled_decimal_units(y[lid][arm] for lid in lids for arm in U3_ARMS)
    columns = {arm: units[i::len(U3_ARMS)] for i, arm in enumerate(U3_ARMS)}
    y00, y10, y01, y11 = (columns[arm] for arm in U3_ARMS)
    inter = [a - b - c + d for a, b, c, d in zip(y11, y10, y01, y00)]
    sec = {
        "11_minus_00": [a - b for a, b in zip(y11, y00)],
        "11_minus_10": [a - b for a, b in zip(y11, y10)],
        "11_minus_01": [a - b for a, b in zip(y11, y01)],
        "10_minus_00": [a - b for a, b in zip(y10, y00)],
        "01_minus_00": [a - b for a, b in zip(y01, y00)],
    }
    return {
        "arm_means": {a: round(sum(col) / (len(lids) * scale), 6) if lids else None for a, col in columns.items()},
        "primary_interaction": {
            "estimand": "mean_l (Y11 - Y10 - Y01 + Y00) at S_G",
            "per_lineage": [round(v / scale, 6) for v in inter],
            **_paired_units(inter, scale, primary_interaction=formal_primary, full_precision_ci=True),
        },
        "secondary": {
            k: {
                "per_lineage": [round(v / scale, 6) for v in d],
                **_paired_units(d, scale, primary_interaction=False, full_precision_ci=False),
            }
            for k, d in sec.items()
        },
    }


def _collect_valid_factorial_cells(
    rows: list[dict[str, Any]],
    expected_lids: list[str],
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]]]:
    """Collect ONLY completed streams with zero terminal holdout engine errors (`P0-05` + `P1-09`)."""
    y: dict[str, dict[str, float]] = {lid: {} for lid in expected_lids}
    invalid_terminal_streams: list[dict[str, Any]] = []
    for r in rows:
        if r.get("status") != "completed":
            continue
        lid = str(r["lineage_id"])
        arm = str(r["arm"])
        term_det = r.get("terminal_holdout_details")
        err_cnt = term_det.get("engine_error_count") if isinstance(term_det, dict) else None
        term_status = term_det.get("status") if isinstance(term_det, dict) else None
        y_val = r.get("Y_terminal")
        if (
            type(err_cnt) is not int
            or err_cnt != 0
            or term_status != "ok"
            or type(y_val) not in (int, float)
            or not math.isfinite(float(y_val))
        ):
            invalid_terminal_streams.append(
                {
                    "lineage_id": lid,
                    "arm": arm,
                    "stream_status": r.get("status"),
                    "terminal_holdout_status": term_status,
                    "engine_error_count": err_cnt,
                }
            )
            continue
        if lid in y:
            y[lid][arm] = float(y_val)
    return y, invalid_terminal_streams


def factorial_inference(
    y: dict[str, dict[str, float | Decimal]],
    *,
    expected_lineages: list[str] | tuple[str, ...] | None = None,
    invalid_terminal_streams: list[dict[str, Any]] | None = None,
    cell_role: str | None = None,
) -> dict[str, Any]:
    """`y[lineage][arm]` -> primary interaction + secondary contrasts (`P0-05` + `P1-09`: NEVER silently drop incomplete/errored cells)."""
    expected = list(dict.fromkeys(expected_lineages)) if expected_lineages is not None else sorted(y.keys())
    inv_streams = list(invalid_terminal_streams or ())
    missing_arms_by_lineage: dict[str, list[str]] = {}
    for inv in inv_streams:
        lid_inv = str(inv["lineage_id"])
        arm_inv = str(inv["arm"])
        if lid_inv in y:
            y[lid_inv].pop(arm_inv, None)
    for lid in expected:
        row = y.get(lid) or {}
        missing_arms = [
            a
            for a in U3_ARMS
            if not isinstance(row.get(a), (int, float, Decimal))
            or isinstance(row[a], bool)
            or not Decimal(str(row[a])).is_finite()
        ]
        if missing_arms:
            missing_arms_by_lineage[lid] = missing_arms

    missing_lineages = sorted(missing_arms_by_lineage.keys())
    complete_lineages = [lid for lid in expected if lid not in missing_arms_by_lineage]
    blocks_valid = bool(expected) and not missing_lineages and not inv_streams
    formal_primary_eligible = cell_role != "secondary_descriptive"
    scope = {
        "cell_role": cell_role,
        "formal_primary_decision_applicable": formal_primary_eligible,
        "primary_inference_valid": blocks_valid and formal_primary_eligible,
    }
    descriptive_decision = {} if formal_primary_eligible else {
        "primary_decision_rule": "reserved_for_primary_confirmation_cell_5_sol_high_n48",
        "primary_decision_outcome": None,
        "mcid_005_supported": None,
    }

    if blocks_valid:
        contrasts = _compute_complete_block_contrasts(y, expected, formal_primary=formal_primary_eligible)
        contrasts["primary_interaction"].update(status="valid", **scope, **descriptive_decision)
        return {
            "expected_lineages": expected,
            "lineages": expected,
            "complete_lineages": complete_lineages,
            "missing_lineages": [],
            "missing_arms_by_lineage": {},
            "invalid_terminal_streams": [],
            "n_expected_lineages": len(expected),
            "n_complete_lineages": len(complete_lineages),
            **scope,
            **contrasts,
        }

    # Incomplete or terminal-error blocks present: refuse to emit a filtered complete-case mean as primary inference!
    diag_complete = _compute_complete_block_contrasts(y, complete_lineages, formal_primary=False) if complete_lineages else None
    low_inter: list[float] = []
    high_inter: list[float] = []
    for lid in expected:
        row = y.get(lid) or {}
        # Since Y in [0, 1], worst-case bounds impute missing + arms (11, 00) as 0/1 and - arms (10, 01) as 1/0
        v11_lo = float(row["11_UnifiedCoEvolution"]) if "11_UnifiedCoEvolution" not in missing_arms_by_lineage.get(lid, ()) else 0.0
        v11_hi = float(row["11_UnifiedCoEvolution"]) if "11_UnifiedCoEvolution" not in missing_arms_by_lineage.get(lid, ()) else 1.0
        v00_lo = float(row["00_Frozen"]) if "00_Frozen" not in missing_arms_by_lineage.get(lid, ()) else 0.0
        v00_hi = float(row["00_Frozen"]) if "00_Frozen" not in missing_arms_by_lineage.get(lid, ()) else 1.0
        v10_lo = float(row["10_StructureEvolution"]) if "10_StructureEvolution" not in missing_arms_by_lineage.get(lid, ()) else 1.0
        v10_hi = float(row["10_StructureEvolution"]) if "10_StructureEvolution" not in missing_arms_by_lineage.get(lid, ()) else 0.0
        v01_lo = float(row["01_PolicyEvolution"]) if "01_PolicyEvolution" not in missing_arms_by_lineage.get(lid, ()) else 1.0
        v01_hi = float(row["01_PolicyEvolution"]) if "01_PolicyEvolution" not in missing_arms_by_lineage.get(lid, ()) else 0.0
        low_inter.append(v11_lo - v10_lo - v01_lo + v00_lo)
        high_inter.append(v11_hi - v10_hi - v01_hi + v00_hi)

    invalid_reason = "invalid_terminal_engine_error" if inv_streams else "invalid_incomplete_blocks"
    return {
        "expected_lineages": expected,
        "lineages": expected,
        "complete_lineages": complete_lineages,
        "missing_lineages": missing_lineages,
        "missing_arms_by_lineage": missing_arms_by_lineage,
        "invalid_terminal_streams": inv_streams,
        "n_expected_lineages": len(expected),
        "n_complete_lineages": len(complete_lineages),
        **scope,
        "arm_means": {a: None for a in U3_ARMS},
        "primary_interaction": {
            "estimand": "mean_l (Y11 - Y10 - Y01 + Y00) at S_G",
            "status": invalid_reason,
            "n_expected_lineages": len(expected),
            "n_complete_lineages": len(complete_lineages),
            **_paired([], primary_interaction=formal_primary_eligible),
            **scope,
            **descriptive_decision,
            "n_lineages": len(expected),
            "per_lineage": None,
            "worst_case_missing_bounds": {
                "mean_lower_bound": round(float(np.mean(low_inter)), 6) if low_inter else None,
                "mean_upper_bound": round(float(np.mean(high_inter)), 6) if high_inter else None,
            },
        },
        "secondary": {
            k: {"status": invalid_reason, "per_lineage": None, "n_lineages": len(expected), "mean": None,
                "bootstrap": None, "sign_test": None, "wilcoxon": None}
            for k in ("11_minus_00", "11_minus_10", "11_minus_01", "10_minus_00", "01_minus_00")
        },
        "complete_case_diagnostic_only": diag_complete,
    }


# ============================================================================
# 7. Scheduler, manifest, zero-token driver
# ============================================================================


def balanced_arm_schedule(lineage_ids: list[str], arms: tuple[str, ...] = U3_ARMS) -> list[tuple[str, str]]:
    """Cyclic Latin-square order: lineage i runs arms rotated by i; consecutive slots interleave arms."""
    rot = {lid: [arms[(j + i) % len(arms)] for j in range(len(arms))] for i, lid in enumerate(lineage_ids)}
    return [(lid, rot[lid][j]) for j in range(len(arms)) for lid in lineage_ids]


def source_code_digest() -> str:
    h = hashlib.sha256()
    for rel in CORE_SOURCE_FILES:
        h.update(rel.encode("utf-8") + b"\0")
        h.update(hashlib.sha256((_REPO_ROOT / rel).read_bytes()).digest())
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_protocol_manifest(
    specs: list[LineageSpec],
    *,
    suite: str,
    transport: str,
    model: str,
    reasoning_effort: str,
    workers: int,
    budget_vector: dict[str, Any] | None = None,
    run_diagnostics_subset: bool = False,
) -> dict[str, Any]:
    bv = resolve_budget_vector(budget_vector)
    return {
        "design": "U3_recursive_coevolution_2x2",
        "suite": suite,
        "transport_mode": transport,
        "git_commit": git_commit(),
        "source_code_digest": source_code_digest(),
        "prompt_schema_digest": compute_prompt_schema_digest(
            allow_concept_invention=True,
            dialectical_context=True,
            generation_context=True,
            max_patches=int(bv["max_patches"]),
        ),
        "model": model,
        "reasoning_effort": reasoning_effort,
        "timeout_seconds": U3_TIMEOUT_SECONDS,
        "budget_vector": bv,
        "parameter_gauge_version": PARAMETER_GAUGE_VERSION,
        "scoring_protocol": {
            "cost_policy_version": cost_policy.COST_POLICY_VERSION,
            "epistemic_scoring_mode": r24.UNIFIED_NLL_MDL,
            "public_noise_scale_ratio": float(r24.U24_PUBLIC_NOISE_SCALE_RATIO),
            "promotion_delta": float(PROMOTION_DELTA),
            "promotion_eps": float(PROMOTION_EPS),
        },
        "panel_protocol_digest": panel_protocol_digest(specs),
        "lineage_ids": [s.lineage_id for s in specs],
        "generations": sorted({s.generations for s in specs}),
        "arms": list(U3_ARMS),
        "run_diagnostics_subset": bool(run_diagnostics_subset),
        "workers": int(workers),
    }


SCIENTIFIC_MANIFEST_KEYS: tuple[str, ...] = (
    "design",
    "suite",
    "transport_mode",
    "source_code_digest",
    "prompt_schema_digest",
    "model",
    "reasoning_effort",
    "timeout_seconds",
    "budget_vector",
    "parameter_gauge_version",
    "scoring_protocol",
    "panel_protocol_digest",
    "lineage_ids",
    "generations",
    "arms",
    "run_diagnostics_subset",
)


def _manifest_scientific_digest(protocol_or_manifest: dict[str, Any]) -> str:
    payload = {k: protocol_or_manifest.get(k) for k in SCIENTIFIC_MANIFEST_KEYS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _assert_unsealed_ancestors(out: Path) -> None:
    ev = (_REPO_ROOT / "docs" / "evidence").resolve()
    if out.is_relative_to(ev):
        parts = out.relative_to(ev).parts
        if parts and (parts[0].startswith(SEALED_EVIDENCE_PREFIXES) or any(p in SEALED_EVIDENCE_EXACT_DIRS for p in parts)):
            raise U3ProtocolError(f"Refusing to write into sealed evidence directory {out}")
    for parent in out.parents:
        parent_sums = parent / "SHA256SUMS.txt"
        if parent_sums.is_symlink() or parent_sums.exists():
            raise U3ProtocolError(f"Refusing to write beneath sealed evidence directory {parent} containing SHA256SUMS.txt")
    r24.assert_not_sealed_output_dir(out)


def assert_writable_output_dir(out_dir: Path, *, allow_cli_resume: bool = False) -> None:
    out = Path(out_dir).resolve()
    _assert_unsealed_ancestors(out)
    sums_path = out / "SHA256SUMS.txt"
    if sums_path.is_symlink():
        raise U3ProtocolError(f"Sealed SHA256SUMS.txt rejects symlink manifest {sums_path}")
    if sums_path.exists():
        if allow_cli_resume and not (out / "checkpoints" / "protocol.json").is_file():
            raise U3ProtocolError(f"Sealed directory {out} contains SHA256SUMS.txt without checkpoints/protocol.json")
        raise U3ProtocolError(f"Refusing to overwrite append-only directory {out} containing SHA256SUMS.txt")


def _verify_sealed_sha256_manifest(out: Path) -> dict[str, str]:
    """Fail-closed exact file-coverage and SHA-256 verification of a sealed `SHA256SUMS.txt` bundle (`P0-09`)."""
    sums_path = out / "SHA256SUMS.txt"
    if sums_path.is_symlink():
        raise U3ProtocolError(f"Sealed SHA256SUMS.txt rejects symlink manifest {sums_path}")
    if not sums_path.is_file():
        raise U3ProtocolError(f"Missing SHA256SUMS.txt in sealed directory {out}")
    expected: dict[str, str] = {}
    for lineno, raw_line in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise U3ProtocolError(f"Malformed SHA256SUMS.txt line {lineno} in {sums_path}")
        digest, raw_rel = parts[0].lower(), parts[1].lstrip("*").strip()
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise U3ProtocolError(f"Invalid SHA-256 hex on line {lineno} in {sums_path}")
        rel_path = Path(raw_rel)
        if rel_path.is_absolute() or ".." in rel_path.parts or not raw_rel:
            raise U3ProtocolError(f"Unsafe relative path {raw_rel!r} in {sums_path}")
        rel_norm = rel_path.as_posix()
        if rel_norm in expected:
            raise U3ProtocolError(f"Duplicate SHA256SUMS.txt entry {rel_norm!r} in {sums_path}")
        expected[rel_norm] = digest
    if not expected:
        raise U3ProtocolError(f"Empty SHA256SUMS.txt in {out}")
    actual_files: set[str] = set()
    for p in sorted(out.rglob("*")):
        if p == sums_path:
            continue
        if p.is_symlink():
            raise U3ProtocolError(f"Sealed SHA256SUMS.txt bundle rejects symlink {p.relative_to(out).as_posix()!r} in {out}")
        if p.is_file():
            actual_files.add(p.relative_to(out).as_posix())
    expected_files = set(expected.keys())
    uncovered = sorted(actual_files - expected_files)
    missing = sorted(expected_files - actual_files)
    if uncovered or missing:
        raise U3ProtocolError(
            f"Sealed SHA256SUMS.txt coverage mismatch in {out} (uncovered={uncovered[:5]}, missing={missing[:5]})"
        )
    for rel_norm in sorted(expected_files):
        actual_hex = sha256_bytes(out / rel_norm)
        if actual_hex != expected[rel_norm]:
            raise U3ProtocolError(
                f"Sealed SHA256SUMS.txt checksum mismatch for {rel_norm} in {out}: "
                f"expected {expected[rel_norm][:16]}, got {actual_hex[:16]}"
            )
    return expected


def _cli_resume_is_read_only(out: Path, resume: bool) -> bool:
    """A finished CLI run outside the evidence archive can be verified in place (strictly verifying SHA256SUMS.txt)."""
    sums_path = out / "SHA256SUMS.txt"
    if sums_path.is_symlink():
        raise U3ProtocolError(f"Sealed SHA256SUMS.txt rejects symlink manifest {sums_path}")
    if (
        resume
        and sums_path.is_file()
        and not out.is_relative_to((_REPO_ROOT / "docs" / "evidence").resolve())
        and (out / "checkpoints" / "protocol.json").is_file()
        and (out / "u3_cli_summary.json").is_file()
    ):
        _assert_unsealed_ancestors(out)
        _verify_sealed_sha256_manifest(out)
        return True
    assert_writable_output_dir(out, allow_cli_resume=resume)
    return False


def _summarize_stream(spec: LineageSpec, stream: dict[str, Any], ev: dict[str, Any]) -> dict[str, Any]:
    return {
        **_stream_telemetry(stream, spec.generations),
        "lineage_id": spec.lineage_id,
        "arm": stream["arm"],
        "status": stream["status"],
        "trajectory_digest": stream["trajectory_digest"],
        "holdout_curve": ev["holdout_curve"],
        "Y_terminal": ev["Y_terminal"],
        "terminal_holdout_details": ev["terminal_holdout_details"],
        "secondary_cross_grid_utility": ev["secondary_cross_grid_utility"],
        "secondary_cross_grid_details": ev["secondary_cross_grid_details"],
        "epistemic_progress": ev["epistemic_progress"],
        "delta_r_retro": ev["delta_r_retro"],
        "gates": stream["gates"],
        "costs": stream["costs"],
        "final_concepts": ev["final_concepts"],
        "integrity_terminal": {k: ev["integrity_terminal"][k] for k in ("passed", "historical_retention_ok", "stale_dependency_count")},
        "n_steps": len(stream["trajectory"]),
        "actions": [r["chosen_action"] for r in stream["trajectory"]],
    }


def _stream_actual_observations(stream: dict[str, Any]) -> list[WorldObservation]:
    final_th = stream["states"][-1][0]
    return [obl.observation for obl in final_th.obligations.values()]


def _zero_token_job(job: tuple[str, int, str, int | None, str | None]) -> dict[str, Any]:
    try:
        suite, idx, arm, generations, scratch_dir = job
        spec = build_lineage(suite, idx, generations=generations)
        save_stream = scratch_dir and U3_ARM_FLAGS[arm]["policy_evolution"]
        ctx = StreamContext(transport="zero_token", out_dir=Path(scratch_dir) if save_stream else None)
        stream = run_arm_stream(spec, arm, ctx)
        ev = evaluate_stream(spec, stream)
        row = _summarize_stream(spec, stream, ev)
        row["trajectory"] = stream["trajectory"]
        return row
    finally:
        shutdown_prediction_workers()


def _zero_token_one_shot_job(job: tuple[str, int, int | None, str]) -> dict[str, Any]:
    try:
        suite, idx, generations, scratch_dir = job
        spec = build_lineage(suite, idx, generations=generations)
        ctx = StreamContext(transport="zero_token", out_dir=Path(scratch_dir))
        s11 = load_persisted_stream(Path(scratch_dir), spec, "11_UnifiedCoEvolution", ctx)
        actual_obs = _stream_actual_observations(s11) if s11 is not None else None
        return {"lineage_id": spec.lineage_id, **one_shot_batch(spec, actual_observations=actual_obs)}
    finally:
        shutdown_prediction_workers()


def _zero_token_withdrawal_job(job: tuple[str, int, int | None, str]) -> dict[str, Any]:
    try:
        suite, idx, generations, scratch_dir = job
        spec = build_lineage(suite, idx, generations=generations)
        ctx = StreamContext(transport="zero_token", out_dir=Path(scratch_dir))
        s11 = load_persisted_stream(Path(scratch_dir), spec, "11_UnifiedCoEvolution", ctx)
        assert s11 is not None
        return {"lineage_id": spec.lineage_id, "withdrawal": concept_withdrawal(spec, s11)}
    finally:
        shutdown_prediction_workers()


def _zero_token_interventions_job(job: tuple[str, int, int | None, str]) -> dict[str, Any]:
    try:
        suite, idx, generations, scratch_dir = job
        spec = build_lineage(suite, idx, generations=generations)
        ctx = StreamContext(transport="zero_token", out_dir=Path(scratch_dir))
        s11 = load_persisted_stream(Path(scratch_dir), spec, "11_UnifiedCoEvolution", ctx)
        s01 = load_persisted_stream(Path(scratch_dir), spec, "01_PolicyEvolution", ctx)
        assert s11 is not None and s01 is not None
        return {"lineage_id": spec.lineage_id, **_run_matched_interventions_on_stream(spec, s11, stream_01=s01)}
    finally:
        shutdown_prediction_workers()


def _negative_control_job(job: tuple[str, int, str, int | None]) -> dict[str, Any]:
    """`G5-C`: the same stream with scrambled sealed holdout labels (compared to the main stream's digest)."""
    try:
        suite, idx, arm, generations = job
        mutated = mutate_holdout_labels(build_lineage(suite, idx, generations=generations))
        b = run_arm_stream(mutated, arm)
        yb = panel_utility(b["states"][-1][0], b["states"][-1][1], mutated.holdout)["utility"]
        return {
            "lineage_id": mutated.lineage_id,
            "arm": arm,
            "trajectory_digest_mutated": b["trajectory_digest"],
            "holdout_utility_mutated": yb,
        }
    finally:
        shutdown_prediction_workers()


def _zero_token_dispatch(job: tuple[Any, ...]) -> dict[str, Any]:
    kind, rest = job[0], job[1:]
    if kind == "stream":
        return {"kind": kind, **_zero_token_job(rest)}  # type: ignore[arg-type]
    if kind == "negative_control":
        return {"kind": kind, **_negative_control_job(rest)}  # type: ignore[arg-type]
    if kind == "one_shot":
        return {"kind": kind, **_zero_token_one_shot_job(rest)}  # type: ignore[arg-type]
    if kind == "withdrawal":
        return {"kind": kind, **_zero_token_withdrawal_job(rest)}  # type: ignore[arg-type]
    if kind == "interventions":
        return {"kind": kind, **_zero_token_interventions_job(rest)}  # type: ignore[arg-type]
    raise ValueError(kind)


def _primary_decision_markdown(interaction: dict[str, Any], *, cell_role: str | None = None) -> str:
    sign = interaction["sign_test"] or {}
    rank = interaction["wilcoxon"] or {}
    if (cell_role or interaction.get("cell_role")) == "secondary_descriptive":
        return (
            "- The formal primary decision and 0.05 MCID assessment are reserved for "
            "Cell 5 (`gpt-6.2-sol @ high, N=48`).\n"
            f"- Descriptive two-sided p-values are `{sign.get('p_value_two_sided')}` (sign test) "
            f"and `{rank.get('p_value_two_sided')}` (Wilcoxon signed-rank)."
        )
    if "primary_decision_rule" not in interaction:
        return (
            f"- The archived summary reports two-sided sign p `{sign.get('p_value_two_sided')}` "
            f"and Wilcoxon p `{rank.get('p_value_two_sided')}`."
        )
    sensitivity = ", ".join(f"`{name}`" for name in interaction["secondary_sensitivity_tests"])
    if interaction["primary_decision_outcome"] is None:
        return (
            f"- Incomplete data preclude a primary decision under `{interaction['primary_decision_rule']}` "
            f"and assessment of the 0.05 MCID.\n- Planned secondary sensitivity tests are {sensitivity}."
        )
    return (
        f"- Primary decision rule `{interaction['primary_decision_rule']}` gives "
        f"`{interaction['primary_decision_outcome']}` (MCID 0.05 supported = `{interaction['mcid_005_supported']}`).\n"
        f"- Secondary sensitivity tests {sensitivity} give two-sided p-values "
        f"`{sign.get('p_value_two_sided')}` and `{rank.get('p_value')}` (Wilcoxon method `{rank.get('method')}`)."
    )


def render_zero_token_markdown(summary: dict[str, Any]) -> str:
    fi = summary["factorial"]
    pi_ = fi["primary_interaction"]
    lines = [
        "# Stage U3.2.1 Zero-Token Recursive Co-Evolution Closure (2x2 factorial, unit = lineage)",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`; paid LLM calls: `0`",
        f"- **Lineages**: `{len(fi['lineages'])}` (`{', '.join(fi['lineages'])}`), `primary_inference_valid = {fi['primary_inference_valid']}`, generations `{summary['manifest']['generations']}`",
        f"- **Manifest**: commit `{summary['manifest']['git_commit'][:12]}`, source `{summary['manifest']['source_code_digest'][:16]}`, "
        f"prompt/schema `{summary['manifest']['prompt_schema_digest'][:16]}`, panels `{summary['manifest']['panel_protocol_digest'][:16]}`",
        "",
        "## Terminal holdout utility `Y` at `S_G` (arm means)",
        "",
        "| Arm | Mean Y | Holdout curve S_0..S_G (mean) |",
        "| --- | :---: | --- |",
    ]
    for a in U3_ARMS:
        lines.append(f"| `{a}` | `{fi['arm_means'][a]}` | `{summary['curves'][a]}` |")
    bs = pi_["bootstrap"] or {}
    lines += [
        "",
        f"## Primary estimand: interaction `I = Y11 - Y10 - Y01 + Y00` = **`{pi_['mean']}`** "
        f"(95% CI `[{bs.get('ci95_low')}, {bs.get('ci95_high')}]`, N = `{pi_['n_lineages']}`)",
        "",
        _primary_decision_markdown(pi_),
        "",
        "## Secondary contrasts",
        "",
    ]
    for k, v in fi["secondary"].items():
        b = v["bootstrap"] or {}
        lines.append(f"- `{k}`: mean `{v['mean']}` (95% CI `[{b.get('ci95_low')}, {b.get('ci95_high')}]`), per-lineage `{v['per_lineage']}`")
    lines += ["", "## Counterfactuals, Opportunity Funnel, & Causal Interventions", ""]
    lines.append(f"- **One-Shot Batch** (actual accumulated public data `D_batch`, batch H + pi): `{summary['one_shot']}`")
    lines.append(f"- **Cross-Gen Concept Withdrawal** (arm 11, unrelated wormholes preserved): `{summary['withdrawal']}`")
    lines.append(f"- **G5-B & Opportunity Funnel** (`01 vs 00` and `11 vs 10`): `{summary['g5b_policy_divergence']}`")
    lines.append(f"- **Bidirectional Matched Interventions** (`do(pi_g) vs do(pi_0)` & `do(H^+) vs do(H^-)`): `{summary['matched_interventions']}`")
    lines.append(f"- **G5-C** (holdout label mutation): `{summary['g5c_negative_control']}`")
    lines.append(f"- **Promotions**: `{summary['promotion_counts']}`")
    lines.append(f"- **Terminal integrity**: `{summary['integrity_terminal']}`")
    return "\n".join(lines) + "\n"


def run_zero_token(
    out_dir: Path,
    *,
    suite: str = "zero_token",
    n_lineages: int | None = None,
    lineage_indices: list[int] | tuple[int, ...] | None = None,
    generations: int | None = None,
    workers: int = 32,
) -> dict[str, Any]:
    TrackA.require()
    out_dir = Path(out_dir).resolve()
    assert_writable_output_dir(out_dir)
    specs = build_suite(suite, n_lineages, generations=generations, lineage_indices=lineage_indices)
    expected_lids = [s.lineage_id for s in specs]
    manifest = build_protocol_manifest(
        specs, suite=suite, transport="zero_token", model="none", reasoning_effort="none", workers=workers
    )
    all_suite_specs = build_suite(suite, generations=generations)
    idx = {s.lineage_id: i for i, s in enumerate(all_suite_specs)}
    schedule = balanced_arm_schedule(expected_lids)
    nc_arm = "11_UnifiedCoEvolution"
    with tempfile.TemporaryDirectory(prefix="u3_zt_ckpt_") as scratch:
        jobs: list[tuple[Any, ...]] = [("negative_control", suite, idx[specs[0].lineage_id], nc_arm, generations)]
        jobs += [("stream", suite, idx[lid], arm, generations, scratch) for lid, arm in schedule]
        shutdown_prediction_workers()
        out_rows = run_process_trials(_zero_token_dispatch, jobs, max(1, min(int(workers), len(jobs))))
        cf_jobs: list[tuple[Any, ...]] = []
        for s in specs:
            i_s = idx[s.lineage_id]
            cf_jobs.append(("one_shot", suite, i_s, generations, scratch))
            cf_jobs.append(("withdrawal", suite, i_s, generations, scratch))
            cf_jobs.append(("interventions", suite, i_s, generations, scratch))
        cf_rows = run_process_trials(_zero_token_dispatch, cf_jobs, max(1, min(int(workers), len(cf_jobs))))
        shutdown_prediction_workers()

    rows = [r for r in out_rows if r["kind"] == "stream"]
    os_rows = [r for r in cf_rows if r["kind"] == "one_shot"]
    wd_map = {r["lineage_id"]: r["withdrawal"] for r in cf_rows if r["kind"] == "withdrawal"}
    iv_map = {
        r["lineage_id"]: {k: r[k] for k in ("do_pi_swap", "do_pi_swap_01", "do_H_withdrawal")}
        for r in cf_rows
        if r["kind"] == "interventions"
    }
    for r in rows:
        if r["arm"] == "11_UnifiedCoEvolution":
            r["withdrawal"] = wd_map[r["lineage_id"]]
    neg_m = next(r for r in out_rows if r["kind"] == "negative_control")
    ref = next(r for r in rows if r["lineage_id"] == neg_m["lineage_id"] and r["arm"] == nc_arm)
    neg = {
        "lineage_id": neg_m["lineage_id"],
        "arm": nc_arm,
        "trajectory_digest_true": ref["trajectory_digest"],
        "trajectory_digest_mutated": neg_m["trajectory_digest_mutated"],
        "byte_identical": ref["trajectory_digest"] == neg_m["trajectory_digest_mutated"],
        "holdout_utility_true": ref["Y_terminal"],
        "holdout_utility_mutated": neg_m["holdout_utility_mutated"],
    }

    y, invalid_terminal_streams = _collect_valid_factorial_cells(rows, expected_lids)
    by = {(r["lineage_id"], r["arm"]): r for r in rows}
    g5b = {}
    for s in specs:
        matched_sw = (iv_map.get(s.lineage_id) or {}).get("do_pi_swap")
        d01 = policy_action_divergence(
            by[(s.lineage_id, "00_Frozen")], by[(s.lineage_id, "01_PolicyEvolution")],
            matched_swap=iv_map[s.lineage_id]["do_pi_swap_01"],
        )
        d11 = policy_action_divergence(
            by[(s.lineage_id, "10_StructureEvolution")],
            by[(s.lineage_id, "11_UnifiedCoEvolution")],
            matched_swap=matched_sw,
        )
        g5b[s.lineage_id] = {**d01, "01_vs_00": d01, "11_vs_10": d11}
    curves = {
        a: [
            round(float(np.mean([by[(s.lineage_id, a)]["holdout_curve"][g] for s in specs])), 6)
            for g in range(len(by[(specs[0].lineage_id, a)]["holdout_curve"]))
        ]
        for a in U3_ARMS
    }
    one_shot_map = {
        r["lineage_id"]: {
            "Y_one_shot": r["Y_terminal"],
            "Y_11_terminal": by[(r["lineage_id"], "11_UnifiedCoEvolution")]["Y_terminal"],
            "verification_cost": r["verification_cost"],
            "queries_used": r["queries_used"],
            "H_promoted": r["H_promoted"],
            "pi_promoted": r["pi_promoted"],
            "n_observations": r["n_observations"],
        }
        for r in os_rows
    }
    interventions_map = iv_map
    summary = {
        "schema_version": "u3_zero_token_recursive_coevolution_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "engine_contract_error" if invalid_terminal_streams else "completed",
        "live_llm_calls": 0,
        "manifest": manifest,
        "track_a_status": TrackA.status(),
        "factorial": factorial_inference(
            y,
            expected_lineages=expected_lids,
            invalid_terminal_streams=invalid_terminal_streams,
            cell_role=_cli_cell_role(manifest),
        ),
        "invalid_terminal_streams": invalid_terminal_streams,
        "curves": curves,
        "one_shot": one_shot_map,
        "withdrawal": {r["lineage_id"]: r["withdrawal"] for r in rows if r["arm"] == "11_UnifiedCoEvolution"},
        "g5b_policy_divergence": g5b,
        **_summary_telemetry(rows),
        "matched_interventions": interventions_map,
        "g5c_negative_control": neg,
        "promotion_counts": {
            a: {
                "H": sum(1 for r in rows if r["arm"] == a for gte in r["gates"] if gte["H"].get("promoted")),
                "pi": sum(1 for r in rows if r["arm"] == a for gte in r["gates"] if gte["pi"].get("promoted")),
            }
            for a in U3_ARMS
        },
        "integrity_terminal": {a: sum(1 for r in rows if r["arm"] == a and r["integrity_terminal"]["passed"]) for a in U3_ARMS},
        "streams": [
            {k: v for k, v in r.items() if k not in {"trajectory", "one_shot", "matched_policy_swap", "matched_structure_withdrawal"}}
            for r in sorted(rows, key=lambda r: (r["lineage_id"], r["arm"]))
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "u3_zero_token_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    (out_dir / "u3_zero_token_trajectories.jsonl").write_text(
        "".join(
            json.dumps({"lineage_id": r["lineage_id"], "arm": r["arm"], "trajectory": r["trajectory"]}, sort_keys=True, default=str) + "\n"
            for r in sorted(rows, key=lambda r: (r["lineage_id"], r["arm"]))
        ),
        encoding="utf-8",
    )
    (out_dir / "u3_zero_token_report.md").write_text(render_zero_token_markdown(summary), encoding="utf-8")
    write_sha256sums(out_dir)
    return summary


# ============================================================================
# 8. mock_32cli / live_32cli (journaled, resumable, manifest-budgeted, Scope-1 v2 conserved)
# ============================================================================


@contextmanager
def _generation_schema_for_recovery() -> Iterator[None]:
    """Crash recovery in `U2EpisodeJournal` validates saved responses against the U3 schema (with `compound_group_id`)."""
    original = u2r.build_patch_output_json_schema

    def _u3_schema(
        allowed_operations: Any,
        *,
        allow_concept_invention: bool = False,
        generation_context: bool = True,
    ) -> dict[str, Any]:
        return original(
            allowed_operations,
            allow_concept_invention=allow_concept_invention,
            generation_context=bool(generation_context),
        )

    u2r.build_patch_output_json_schema = _u3_schema
    try:
        yield
    finally:
        u2r.build_patch_output_json_schema = original


class U3EpisodeJournal(u2r.U2EpisodeJournal):
    """U3 episode journal enforcing pre-truncation `compound_group_id` atomicity & manifest `max_patches` on recovery."""

    def __init__(self, out_dir: Path, episode_key: str, *, max_patches: int = 4) -> None:
        super().__init__(out_dir, episode_key, max_patches=int(max_patches), generation_context=True)

    def _recover_call(
        self,
        intent: dict[str, Any],
        allowed_operations: tuple[str, ...],
        allow_concept_invention: bool,
    ) -> dict[str, Any]:
        return super()._recover_call(intent, allowed_operations, allow_concept_invention)

    _recover_in_flight_call = _recover_call


def make_u3_mock_response_fn() -> Callable[[Path, dict[str, Any]], dict[str, Any]]:
    """Public-context-only mock: the sealed U2 mock run on a legacy-schema copy, then `compound_group_id: null` added."""
    base = u2r.make_u2_public_only_mock_response_fn(True)

    def _mock(sandbox_dir: Path, public_context: dict[str, Any]) -> dict[str, Any]:
        tmp = Path(tempfile.mkdtemp(prefix="u3_mock_shadow_"))
        try:
            shutil.copy(sandbox_dir / "public_context.json", tmp / "public_context.json")
            schema = json.loads((sandbox_dir / "patch_schema.json").read_text(encoding="utf-8"))
            item = schema["properties"]["patches"]["items"]
            item["properties"].pop("compound_group_id", None)
            item["required"] = [k for k in item["required"] if k != "compound_group_id"]
            (tmp / "patch_schema.json").write_text(json.dumps(schema), encoding="utf-8")
            resp = base(tmp, public_context)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        for p in resp["patches"]:
            p["compound_group_id"] = None
        return resp

    return _mock


class U3JournaledProposer(u2r.U2JournaledProposer):
    """Manifest-budgeted journaled proposer (`P0-04` + `P1-08`: fail-closed unknown usage, hard call cap, soft Scope-1 v2 cap)."""

    def __init__(self, ctx: StreamContext, key: str) -> None:
        assert ctx.protocol is not None and ctx.out_dir is not None
        protocol = ctx.protocol
        bv = resolve_budget_vector(protocol)
        self.max_logical_calls = int(bv["max_logical_calls_per_generation_stream"])
        self.soft_scope1_v2_cap = float(bv["soft_scope1_v2_cap_per_generation_stream"])
        max_patches_cfg = int(bv["max_patches"])
        max_retries_cfg = int(bv["max_retries_per_call"])

        self.journal = U3EpisodeJournal(ctx.out_dir, key, max_patches=max_patches_cfg)
        self.budget_exhaustion: str | None = None
        self.soft_cap_overshoot_units: float = 0.0
        self._intent: dict[str, Any] | None = None
        is_mock = protocol["transport_mode"] == "mock"
        self._mock_delegate = make_u3_mock_response_fn() if is_mock else None
        ops = (*r24._LIVE_BASE_OPS, "InventOperator")
        with _generation_schema_for_recovery():
            prior = self.journal.saved_calls(ops, True)
        IsolatedGPTTheoryProposer.__init__(
            self,
            arm="FullHegel",
            allowed_operations=ops,
            allow_concept_invention=True,
            model=protocol["model"],
            reasoning_effort=protocol["reasoning_effort"],
            run_id=hashlib.sha256(f"{protocol['run_nonce']}:{key}".encode()).hexdigest()[:16],
            mode="mock" if is_mock else "live",
            timeout_seconds=float(protocol.get("timeout_seconds", U3_TIMEOUT_SECONDS)),
            use_bwrap_isolation=True,
            pause_on_infra_failure=True,
            max_patches=max_patches_cfg,
            max_retries=max_retries_cfg,
            mock_response_fn=self._dispatch_mock if is_mock else None,
            prior_call_receipts=prior,
            canary_forbidden_strings=U3_CANARY_FORBIDDEN_STRINGS,
            generation_context=True,
        )

        self._unresolved_calls: dict[tuple[str, str, int, str, str, str], ProposerCallReceipt] = {}
        for call in self.call_receipts:
            self._track_call_outcome(call)

    def _track_call_outcome(self, call: ProposerCallReceipt) -> None:
        key = (call.run_id, call.evidence_id, call.step_index, call.observation_digest,
               call.base_theory_sha256, call.request_sha256)
        same_config = call.request_cache_key == self._request_cache_key(call.request_sha256)
        if call.status == "ok" and not _receipt_has_unknown_usage(call):
            if same_config:
                self._unresolved_calls.pop(key, None)
            return
        if same_config:
            self._unresolved_calls[key] = call

        # Evict only the earlier success for this receipt's request and execution configuration.
        if call.request_sha256:
            cache = self._completed_calls_by_request
            replay_key = call.request_cache_key
        elif same_config:
            cache = self._completed_calls
            replay_key = (call.evidence_id, call.base_theory_sha256)
        else:
            return
        completed = cache.get(replay_key)
        if completed is not None and completed.call_seq < call.call_seq:
            del cache[replay_key]

    def raise_if_unresolved_failure(self) -> None:
        if self._unresolved_calls:
            call = next(iter(self._unresolved_calls.values()))
            raise InfraExecutionPausedError(
                f"Unresolved {call.status} for {call.evidence_id} at step {call.step_index}",
                call,
                call.attempt_receipts[-1] if call.attempt_receipts else None,
            )

    def __call__(self, public_state: Any, obs: WorldObservation, diagnosis: Any, blanket: Any = None) -> list[Any]:
        completed, bundle = self.find_completed_call(public_state, obs, diagnosis, blanket)
        if completed is not None:
            return IsolatedGPTTheoryProposer.__call__(
                self, public_state, obs, diagnosis, blanket, _prepared_request=(completed, bundle),
            )

        # Never treat unknown usage as 0 or silently suppress proposals while continuing to `completed` (`P0-04` + `P1-08`)
        bad_unknown = next(
            (r for r in self.call_receipts if (not r.usage_known) or int(r.usage_unknown_attempt_count) > 0),
            None,
        )
        if bad_unknown is not None:
            self.budget_exhaustion = "unknown_usage_unbounded"
            last_att = bad_unknown.attempt_receipts[-1] if bad_unknown.attempt_receipts else None
            raise InfraExecutionPausedError(
                "unknown_usage_unbounded: interrupted attempt has unaccounted usage",
                bad_unknown,
                last_att,
            )

        if len(self.call_receipts) >= self.max_logical_calls:
            self.budget_exhaustion = "logical_calls"
            self.raise_if_unresolved_failure()
            return []

        ledger = u2r._u2_cost_ledger([r.to_dict() for r in self.call_receipts])
        if int(ledger["scope1_v2_known_tenths"]) >= round(self.soft_scope1_v2_cap * 10.0):
            self.budget_exhaustion = "soft_scope1_v2_cap"
            self.raise_if_unresolved_failure()
            return []

        self._intent = {
            "intent_uuid": uuid4().hex,
            "run_id": self.run_id,
            "arm": self.arm,
            "mode": self.mode,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "evidence_id": obs.evidence_id,
            "domain": obs.domain,
            "step_index": int(obs.step_index),
            "observation_digest": obs.observation_digest(),
            "base_theory_sha256": bundle["public_context"]["base_theory_sha256"],
            "request_sha256": bundle["req_sha"],
            "call_seq": self._call_seq + 1,
            "in_flight": 0,
            "sandbox_dir": "",
        }
        finalized = False
        try:
            patches = IsolatedGPTTheoryProposer.__call__(
                self, public_state, obs, diagnosis, blanket, _prepared_request=(completed, bundle),
            )
            finalized = True
            return patches
        except InfraExecutionPausedError:
            finalized = True
            raise
        finally:
            try:
                if finalized and self.call_receipts:
                    rec = self.call_receipts[-1]
                    self.journal.save_call(rec.call_seq, rec.to_dict())
                    self._track_call_outcome(rec)
                    post_ledger = u2r._u2_cost_ledger([r.to_dict() for r in self.call_receipts])
                    if int(post_ledger["scope1_v2_known_tenths"]) > round(self.soft_scope1_v2_cap * 10.0):
                        self.soft_cap_overshoot_units = round(
                            float(post_ledger["scope1_v2_known"]) - self.soft_scope1_v2_cap, 4
                        )
            finally:
                self._intent = None


_CLI_POOL_EXECUTOR = ProcessPoolExecutor


def _load_verified_completed_stream_cache(
    ckpt: Path,
    *,
    out_dir: Path,
    spec: LineageSpec,
    arm: str,
    protocol: dict[str, Any],
) -> dict[str, Any] | None:
    """Verify cache identity and sealed holdout scores, then return the restored chain's result."""
    if not ckpt.exists():
        return None
    saved = read_json_checkpoint(ckpt)
    if not isinstance(saved, dict) or saved.get("status") != "completed":
        return None
    ctx = StreamContext(transport=str(protocol.get("transport_mode", "mock")), protocol=protocol, out_dir=out_dir)
    stream = load_persisted_stream(out_dir, spec, arm, ctx)
    if stream is None:
        raise U3ProtocolError(
            f"Completed-result cache {ckpt} has missing or incomplete S_0..S_{spec.generations} generation chain"
        )
    expected_manifest_dig = _manifest_scientific_digest(protocol)

    rd = saved.get("result_data")
    if not isinstance(rd, dict):
        raise U3ProtocolError(f"Malformed result_data in completed-result cache {ckpt}")
    if saved.get("lineage_id", rd.get("lineage_id")) != spec.lineage_id or rd.get("lineage_id") != spec.lineage_id:
        raise U3ProtocolError(
            f"Swapped lineage in completed-result cache {ckpt}: expected {spec.lineage_id!r}, got {rd.get('lineage_id')!r}"
        )
    if saved.get("arm", rd.get("arm")) != arm or rd.get("arm") != arm:
        raise U3ProtocolError(
            f"Swapped arm in completed-result cache {ckpt}: expected {arm!r}, got {rd.get('arm')!r}"
        )
    if saved.get("manifest_digest") != expected_manifest_dig:
        raise U3ProtocolError(f"Manifest digest mismatch in completed-result cache {ckpt}")
    if saved.get("final_checkpoint_sha256") != stream["final_checkpoint_sha256"]:
        raise U3ProtocolError(f"Final S_G checkpoint digest mismatch in completed-result cache {ckpt}")
    if rd.get("trajectory_digest") != stream["trajectory_digest"]:
        raise U3ProtocolError(f"Trajectory digest mismatch in completed-result cache {ckpt}")

    evaluation = evaluate_stream(spec, stream, budget_vector=protocol.get("budget_vector"))
    cached_y = rd.get("Y_terminal")
    y = evaluation["Y_terminal"]
    if type(cached_y) not in (int, float) or not (y - 1e-9 <= cached_y <= y + 1e-9):
        raise U3ProtocolError(f"Y_terminal mismatch in completed-result cache {ckpt}")
    for field in ("holdout_curve", "terminal_holdout_details"):
        # Compare the persisted JSON representation, including types (false is not a zero error count).
        if json.dumps(rd.get(field), sort_keys=True) != json.dumps(evaluation[field], sort_keys=True):
            raise U3ProtocolError(f"{field} mismatch in completed-result cache {ckpt}")
    return _summarize_stream(spec, stream, evaluation)


_StreamJob = tuple[str, int, str, dict[str, Any], str, int | None]
_DiagnosticJob = tuple[str, int, dict[str, Any], str, int | None]


@contextmanager
def _cli_worker_context(assigned_account: str | None) -> Iterator[None]:
    previous = os.environ.get("CODEX_ROUTER_ACCOUNT")
    try:
        if assigned_account is not None:
            os.environ["CODEX_ROUTER_ACCOUNT"] = assigned_account
        yield
    finally:
        if assigned_account is not None:
            if previous is None:
                os.environ.pop("CODEX_ROUTER_ACCOUNT", None)
            else:
                os.environ["CODEX_ROUTER_ACCOUNT"] = previous
        shutdown_prediction_workers()


def _cli_job(job: _StreamJob | tuple[str, int, str, dict[str, Any], str, int | None, str]) -> dict[str, Any]:
    suite, idx, arm, protocol, out_dir_str, generations, *account = job
    with _cli_worker_context(account[0] if account else None):
        out_dir = Path(out_dir_str)
        sums_path = out_dir / "SHA256SUMS.txt"
        if sums_path.is_symlink() or sums_path.is_file():
            _verify_sealed_sha256_manifest(out_dir)
        spec = build_lineage(suite, idx, generations=generations)
        ctx = StreamContext(transport=protocol["transport_mode"], protocol=protocol, out_dir=out_dir)
        key = f"{spec.lineage_id}__{arm}"
        ckpt = out_dir / "checkpoints" / f"{key}.json"
        cached_rd = _load_verified_completed_stream_cache(
            ckpt, out_dir=out_dir, spec=spec, arm=arm, protocol=protocol
        )
        if cached_rd is not None:
            return cached_rd
        assert_writable_output_dir(out_dir)
        stream = run_arm_stream(spec, arm, ctx)
        row: dict[str, Any] = {"lineage_id": spec.lineage_id, "arm": arm, "status": stream["status"], "costs": stream["costs"]}
        row.update(_stream_telemetry(stream, spec.generations))
        final_ckpt_sha = ""
        if stream["status"] == "completed":
            row.update(_summarize_stream(spec, stream, evaluate_stream(spec, stream, budget_vector=protocol.get("budget_vector"))))
            dec_dig = _stream_decision_config_digest(spec, arm, ctx)
            chain = _load_and_verify_stream_generation_chain(out_dir, spec=spec, arm=arm, decision_config_digest=dec_dig)
            if chain is not None:
                final_ckpt_sha = str(chain[4])
        write_json_checkpoint(
            ckpt,
            {
                "cache_schema": "u3_completed_stream_cache_v2",
                "status": row["status"],
                "lineage_id": spec.lineage_id,
                "arm": arm,
                "manifest_digest": _manifest_scientific_digest(protocol),
                "final_checkpoint_sha256": final_ckpt_sha,
                "trajectory_digest": row.get("trajectory_digest", ""),
                "result_data": row,
            },
            base=ckpt,
            allow_nan=False,
        )
        return row


def _cli_diagnostic_job(job: _DiagnosticJob | tuple[str, int, dict[str, Any], str, int | None, str]) -> dict[str, Any]:
    """Run live/mock `one_shot_batch` + `concept_withdrawal` + zero-paid-call matched interventions (`P1-05`, `P1-07`)."""
    suite, idx, protocol, out_dir_str, generations, *account = job
    with _cli_worker_context(account[0] if account else None):
        out_dir = Path(out_dir_str)
        sums_path = out_dir / "SHA256SUMS.txt"
        sealed_sums: dict[str, str] | None = None
        if sums_path.is_symlink() or sums_path.is_file():
            sealed_sums = _verify_sealed_sha256_manifest(out_dir)
        spec = build_lineage(suite, idx, generations=generations)
        ctx = StreamContext(transport=protocol["transport_mode"], protocol=protocol, out_dir=out_dir)
        stream_11 = load_persisted_stream(out_dir, spec, "11_UnifiedCoEvolution", ctx)
        stream_01 = load_persisted_stream(out_dir, spec, "01_PolicyEvolution", ctx)
        if stream_11 is None:
            return {"lineage_id": spec.lineage_id, "status": "incomplete_diagnostics", "reason": "missing_completed_11_stream"}
        expected_11_sha = stream_11["final_checkpoint_sha256"]
        expected_01_sha = stream_01["final_checkpoint_sha256"] if stream_01 is not None else None
        expected_manifest_dig = _manifest_scientific_digest(protocol)

        diag_ckpt = out_dir / "checkpoints" / "diagnostics" / f"{spec.lineage_id}__diagnostics.json"
        if sealed_sums is not None:
            rel_diag = diag_ckpt.relative_to(out_dir).as_posix()
            if not diag_ckpt.exists() or rel_diag not in sealed_sums:
                raise U3ProtocolError(f"Diagnostic cache {rel_diag!r} missing from sealed SHA256SUMS.txt in {out_dir}")
        rd: dict[str, Any] = {}
        bound_completed_cache = False
        if diag_ckpt.exists():
            saved = read_json_checkpoint(diag_ckpt)
            if (
                not isinstance(saved, dict)
                or saved.get("lineage_id") != spec.lineage_id
                or saved.get("manifest_digest") != expected_manifest_dig
                or saved.get("stream_11_final_checkpoint_sha256") != expected_11_sha
                or not isinstance(saved.get("result_data"), dict)
                or saved["result_data"].get("lineage_id") != spec.lineage_id
            ):
                raise U3ProtocolError(f"Swapped or mismatched diagnostic cache rejected at {diag_ckpt}")
            rd = saved["result_data"]
            saved_01_sha = saved.get("stream_01_final_checkpoint_sha256")
            if saved_01_sha and saved_01_sha != expected_01_sha:
                raise U3ProtocolError(f"Mismatched 01 diagnostic checkpoint digest at {diag_ckpt}")
            bound_completed_cache = (
                saved.get("status") == "completed"
                and expected_01_sha is not None
                and saved_01_sha == expected_01_sha
            )

        os_res = rd.get("one_shot") or {}
        wd_res = rd.get("withdrawal") or {}
        iv_res = rd.get("matched_interventions") or {}
        os_ok = os_res.get("status") == "completed"
        wd_ok = wd_res.get("applicable") is False or wd_res.get("status") in {"completed", "not_applicable"}
        if (
            bound_completed_cache and os_ok and wd_ok and iv_res.get("status") == "completed"
            and "do_pi_swap" in iv_res and "do_pi_swap_01" in iv_res
        ):
            return rd

        assert_writable_output_dir(out_dir)
        if not os_ok:
            os_res = one_shot_batch(spec, actual_observations=_stream_actual_observations(stream_11), ctx=ctx)
        if not wd_ok:
            wd_res = concept_withdrawal(spec, stream_11, ctx=ctx)
        iv_res = _run_matched_interventions_on_stream(spec, stream_11, protocol=protocol, stream_01=stream_01)

        os_st = str(os_res.get("status", ""))
        wd_st = str(wd_res.get("status", ""))
        wd_ok = wd_res.get("applicable") is False or wd_st in {"completed", "not_applicable"}
        iv_ok = iv_res.get("status") == "completed" and "do_pi_swap" in iv_res
        if stream_01 is None:
            status = "incomplete_diagnostics"
        elif os_st == "completed" and wd_ok and iv_ok and "do_pi_swap_01" in iv_res:
            status = "completed"
        elif os_st.startswith("paused_unknown_usage") or wd_st.startswith("paused_unknown_usage"):
            status = "paused_unknown_usage"
        elif os_st.startswith("paused") or wd_st.startswith("paused"):
            status = "paused"
        else:
            status = "incomplete_diagnostics"

        res = {
            "lineage_id": spec.lineage_id,
            "status": status,
            "one_shot": os_res,
            "withdrawal": wd_res,
            "matched_interventions": iv_res,
        }
        if stream_01 is None:
            res["reason"] = "missing_completed_01_stream"
        write_json_checkpoint(
            diag_ckpt,
            {
                "cache_schema": "u3_completed_diagnostics_cache_v3",
                "status": status,
                "lineage_id": spec.lineage_id,
                "manifest_digest": expected_manifest_dig,
                "stream_11_final_checkpoint_sha256": expected_11_sha,
                "stream_01_final_checkpoint_sha256": expected_01_sha,
                "result_data": res,
            },
            base=diag_ckpt,
            allow_nan=False,
        )
        return res


def _parse_codex_accounts(accounts: str | list[str] | tuple[str, ...] | None) -> tuple[str, ...] | None:
    if accounts is None:
        return None
    aliases = tuple(alias.strip() for alias in (accounts.split(",") if isinstance(accounts, str) else accounts))
    if not aliases or not all(aliases):
        raise ValueError("--codex-accounts requires non-empty account aliases")
    return aliases


def _worker_stagger_seconds(seconds: float | None, *, live: bool) -> float:
    if not live:
        return 0.0
    if seconds is None:
        return 1.5
    if not math.isfinite(seconds):
        raise ValueError("--worker-stagger-sec requires a finite delay")
    return max(0.0, seconds)


def _account_worker_limit(limit: int | None, accounts: tuple[str, ...] | None) -> int:
    if limit is None:
        return 8 if accounts else 0
    if limit < 0:
        raise ValueError("--max-workers-per-account must be non-negative")
    if limit == 0 and len(set(accounts or ())) > 1:
        raise ValueError("--max-workers-per-account must be positive with multiple accounts")
    return limit


def _run_u3_cli_jobs(
    jobs: list[_StreamJob] | list[_DiagnosticJob],
    run_job: Callable[..., dict[str, Any]],
    workers: int,
    worker_stagger_sec: float | None,
    codex_accounts: list[str] | tuple[str, ...] | None,
    max_workers_per_account: int | None = None,
) -> list[dict[str, Any]]:
    accounts = _parse_codex_accounts(codex_accounts)
    account_limit = _account_worker_limit(max_workers_per_account, accounts)
    if not jobs:
        return []
    active_counts = dict.fromkeys(accounts or (None,), 0)
    pool_size = max(1, min(int(workers), len(jobs)))
    if account_limit:
        pool_size = min(pool_size, account_limit * len(active_counts))
    if pool_size == 1:
        return [run_job((*job, accounts[pos % len(accounts)]) if accounts else job) for pos, job in enumerate(jobs)]
    shutdown_prediction_workers()
    results: list[dict[str, Any] | None] = [None] * len(jobs)
    with _CLI_POOL_EXECUTOR(
        max_workers=pool_size, mp_context=get_context("fork"), initializer=r24._u24_init_io_worker,
    ) as ex:
        pending = {}
        next_pos = 0
        while next_pos < len(jobs) or pending:
            while next_pos < len(jobs) and len(pending) < pool_size:
                job = jobs[next_pos]
                if 0 < next_pos < pool_size:
                    stagger = _worker_stagger_seconds(worker_stagger_sec, live=job[-3]["transport_mode"] == "live")
                    if stagger > 0:
                        time.sleep(stagger)
                # The bounded pool guarantees the least busy account has a free slot.
                # Reinsertion rotates ties, including when jobs complete simultaneously.
                account = min(active_counts, key=active_counts.__getitem__)
                active_counts[account] = active_counts.pop(account) + 1
                future = ex.submit(run_job, (*job, account) if account is not None else job)
                pending[future] = (next_pos, account)
                next_pos += 1
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                pos, account = pending.pop(future)
                try:
                    results[pos] = future.result()
                finally:
                    active_counts[account] -= 1
    return [r for r in results if r is not None]


def _run_u3_dynamic_cli_pool(
    jobs: list[_StreamJob],
    workers: int,
    worker_stagger_sec: float | None = None,
    codex_accounts: list[str] | tuple[str, ...] | None = None,
    max_workers_per_account: int | None = None,
) -> list[dict[str, Any]]:
    """Run up to `workers` (32) true concurrent CLI streams with dynamic work-stealing (NO 16-core cap)."""
    results: list[dict[str, Any] | None] = [None] * len(jobs)
    pending_indices: list[int] = []
    pending_jobs: list[_StreamJob] = []
    for pos, job in enumerate(jobs):
        suite, idx, arm, protocol, out_dir, gens = job
        spec = build_lineage(suite, idx, generations=gens)
        ckpt = Path(out_dir) / "checkpoints" / f"{spec.lineage_id}__{arm}.json"
        cached_rd = _load_verified_completed_stream_cache(
            ckpt, out_dir=Path(out_dir), spec=spec, arm=arm, protocol=protocol
        )
        if cached_rd is not None:
            results[pos] = cached_rd
            continue
        pending_indices.append(pos)
        pending_jobs.append(job)

    pending_results = _run_u3_cli_jobs(
        pending_jobs, _cli_job, workers, worker_stagger_sec, codex_accounts, max_workers_per_account,
    )
    for pos, row in zip(pending_indices, pending_results):
        results[pos] = row

    return [r for r in results if r is not None]


def _run_u3_diagnostics_pool(
    diag_jobs: list[_DiagnosticJob],
    workers: int,
    worker_stagger_sec: float | None = None,
    codex_accounts: list[str] | tuple[str, ...] | None = None,
    max_workers_per_account: int | None = None,
) -> list[dict[str, Any]]:
    return _run_u3_cli_jobs(
        diag_jobs, _cli_diagnostic_job, workers, worker_stagger_sec, codex_accounts, max_workers_per_account,
    )


def _cli_cell_role(protocol: dict[str, Any]) -> str:
    if protocol["suite"] != "confirmation":
        return protocol["suite"]
    if (
        protocol["model"] == "gpt-6.2-sol"
        and protocol["reasoning_effort"] == "high"
        and len(protocol["lineage_ids"]) == 48
    ):
        return "primary_confirmation"
    return "secondary_descriptive"


def render_cli_markdown(summary: dict[str, Any], *, cell_role: str | None = None) -> str:
    fi = summary["factorial"]
    pi_ = fi["primary_interaction"]
    cell_role = cell_role or fi.get("cell_role") or _cli_cell_role(summary["protocol"])
    descriptive = cell_role == "secondary_descriptive"
    primary_valid = False if descriptive else fi.get("primary_inference_valid", "unreported")
    interaction_heading = "Descriptive paired 95% CI for interaction" if descriptive else "Primary Interaction"
    cost = summary["cost"]
    tot = cost["total"]
    uni = cost["unified_uncached_total_prompt_plus_4O"]
    lit = cost["literal_uncached_plus_4O"]
    lines = [
        f"# Stage U3 Parallel CLI Recursive Co-Evolution (`mode = {summary['protocol']['transport_mode']}`, `workers = {summary['protocol']['workers']}`)",
        "",
        f"- **Status**: `{summary['status']}` (`{summary['n_streams']}` streams, `primary_inference_valid = {primary_valid}`, Call-UUID conservation = `{cost['conservation']['conserved']}`)",
        f"- **Cell role** `{cell_role}`",
        f"- **Model**: `{summary['protocol']['model']} @ {summary['protocol']['reasoning_effort']}`; suite `{summary['protocol']['suite']}`; lineages `{summary['protocol']['lineage_ids']}`; generations `{summary['protocol']['generations']}`",
        f"- **Main 4-Arm Calls / Scope-1 v2**: `{tot['call_count']}` calls, Scope-1 v2 = `{tot['scope1_v2_display']}` (soft-cap overshoots = `{cost.get('soft_cap_overshoot_stream_generations', 'unreported')}`)",
        f"- **Unified No-Cache `P_total + 4*O`**: `{uni['total']}`; **Literal Uncached `P_uncached + 4*O`**: `{lit['total']}`",
        "",
        "| Arm | Mean Y | Calls | Scope-1 v2 | Unified `P_total+4O` | Literal `P_uncached+4O` |",
        "| --- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in U3_ARMS:
        cl = cost["by_arm"][a]
        lines.append(
            f"| `{a}` | `{fi['arm_means'][a]}` | `{cl['call_count']}` | `{cl['scope1_v2_display']}` | "
            f"`{uni['by_arm'][a]}` | `{lit['by_arm'][a]}` |"
        )
    bs = pi_["bootstrap"] or {}
    lines += [
        "",
        f"## {interaction_heading} `I = Y11 - Y10 - Y01 + Y00` = **`{pi_['mean']}`** "
        f"(status = `{pi_.get('status')}`, 95% CI `[{bs.get('ci95_low')}, {bs.get('ci95_high')}]`, N = `{pi_['n_lineages']}`, missing = `{fi.get('missing_lineages', 'unreported')}`)",
        "",
        _primary_decision_markdown(pi_, cell_role=cell_role),
        "",
    ]
    if summary.get("diagnostics") is not None:
        dc = summary["diagnostics_cost"]["total"]
        lines += [
            "## Pre-Registered Counterfactual Diagnostics Subset (Separated Cost Ledger)",
            "",
            f"- **Diagnostics Status**: `{summary.get('diagnostics_status')}`; **Diagnostic Calls / Scope-1 v2**: `{dc['call_count']}` calls, Scope-1 v2 = `{dc['scope1_v2_display']}`",
            f"- **Diagnostics Summary**: `{summary['diagnostics']}`",
            "",
        ]
    return "\n".join(lines) + "\n"


def run_cli_suite(
    *,
    out_dir: Path,
    transport: str,
    suite: str,
    n_lineages: int | None = None,
    lineage_indices: list[int] | tuple[int, ...] | None = None,
    generations: int | None = None,
    workers: int,
    model: str,
    reasoning_effort: str,
    resume: bool,
    run_diagnostics_subset: bool = False,
    budget_vector: dict[str, Any] | None = None,
    worker_stagger_sec: float | None = None,
    codex_accounts: list[str] | tuple[str, ...] | None = None,
    max_workers_per_account: int | None = None,
) -> dict[str, Any]:
    TrackA.require()
    accounts = _parse_codex_accounts(codex_accounts)
    account_limit = _account_worker_limit(max_workers_per_account, accounts)
    stagger = _worker_stagger_seconds(worker_stagger_sec, live=transport == "live")
    out_dir = Path(out_dir).resolve()
    read_only = _cli_resume_is_read_only(out_dir, resume)
    if not read_only:
        out_dir.mkdir(parents=True, exist_ok=True)
    specs = build_suite(suite, n_lineages, generations=generations, lineage_indices=lineage_indices)
    expected_lids = [s.lineage_id for s in specs]
    manifest = build_protocol_manifest(
        specs,
        suite=suite,
        transport=transport,
        model=model,
        reasoning_effort=reasoning_effort,
        workers=workers,
        budget_vector=budget_vector,
        run_diagnostics_subset=bool(run_diagnostics_subset),
    )
    proto_path = out_dir / "checkpoints" / "protocol.json"
    if proto_path.exists():
        if not resume:
            raise U3ProtocolError(f"{out_dir} already holds a U3 run (append-only); pass --resume")
        protocol = read_json_checkpoint(proto_path)
        drift = sorted(k for k in SCIENTIFIC_MANIFEST_KEYS if protocol.get(k) != manifest[k])
        if drift:
            raise U3ProtocolError(f"--resume scientific protocol mismatch on {drift}")
    else:
        protocol = {**manifest, "run_nonce": uuid4().hex}
        write_json_checkpoint(proto_path, protocol, allow_nan=False)

    all_suite_specs = build_suite(suite, generations=generations)
    idx = {s.lineage_id: i for i, s in enumerate(all_suite_specs)}
    jobs = [(suite, idx[lid], arm, protocol, str(out_dir), generations) for lid, arm in balanced_arm_schedule(expected_lids)]
    rows = _run_u3_dynamic_cli_pool(
        jobs, max(1, int(workers)), worker_stagger_sec=stagger, codex_accounts=accounts,
        max_workers_per_account=account_limit,
    )

    bv = resolve_budget_vector(protocol)
    max_patches_cfg = int(bv["max_patches"])
    receipts: list[dict[str, Any]] = []
    ops = (*r24._LIVE_BASE_OPS, "InventOperator")

    def journal_calls(key: str) -> list[dict[str, Any]]:
        if read_only:
            calls_dir = out_dir / "checkpoints" / key
            calls = [read_json_checkpoint(path) for path in sorted(calls_dir.glob("c*.json"))]
            if any("in_flight" in call for call in calls):
                raise U3ProtocolError(f"Incomplete call journal in sealed CLI run: {calls_dir}")
            return calls
        journal = U3EpisodeJournal(out_dir, key, max_patches=max_patches_cfg)
        with _generation_schema_for_recovery():
            return journal.saved_calls(ops, True)

    for s in specs:
        for arm in U3_ARMS:
            for g in range(s.generations):
                calls = journal_calls(f"{s.lineage_id}__{arm}__g{g}")
                receipts.extend({**c, "lineage_id": s.lineage_id, "arm_label": arm, "generation_index": g} for c in calls)
    total = u2r._u2_cost_ledger(receipts)
    by_arm = {a: u2r._u2_cost_ledger(c for c in receipts if c["arm_label"] == a) for a in U3_ARMS}
    by_stream = [
        u2r._u2_cost_ledger(c for c in receipts if (c["lineage_id"], c["arm_label"]) == (r["lineage_id"], r["arm"]))
        for r in rows
    ]
    conservation = cost_policy.assert_hierarchical_ledger_conservation(
        reference_arm_ledger=total,
        context_label="U3 CLI main 4-arm partition",
        named_partition_ledgers={"arms": by_arm.values(), "streams": by_stream},
    )

    done = [r for r in rows if r.get("status") == "completed"]
    y, invalid_terminal_streams = _collect_valid_factorial_cells(rows, expected_lids)

    # Optional pre-registered live/mock counterfactual diagnostics subset (separated cost ledger, `P1-07`)
    diagnostics_summary: dict[str, Any] | None = None
    diagnostics_cost: dict[str, Any] | None = None
    diagnostics_status: str | None = None
    diag_receipts: list[dict[str, Any]] = []
    if run_diagnostics_subset:
        subset_specs = specs[:8]
        diag_jobs = [(suite, idx[s.lineage_id], protocol, str(out_dir), generations) for s in subset_specs]
        diag_rows = _run_u3_diagnostics_pool(
            diag_jobs, max(1, int(workers)), worker_stagger_sec=stagger, codex_accounts=accounts,
            max_workers_per_account=account_limit,
        )
        diagnostics_summary = {r["lineage_id"]: r for r in diag_rows}
        for s in subset_specs:
            for d_tag, d_gen in (("one_shot_batch", 0), ("withdrawal_redisc", s.generations - 1)):
                d_calls = journal_calls(f"diag__{s.lineage_id}__{d_tag}__g{d_gen}")
                diag_receipts.extend(
                    {**c, "lineage_id": s.lineage_id, "diagnostic_kind": d_tag, "generation_index": d_gen}
                    for c in d_calls
                )
        primary_uuids = {str(r.get("call_uuid") or "").strip() for r in receipts if str(r.get("call_uuid") or "").strip()}
        diagnostic_uuids = {
            str(r.get("call_uuid") or "").strip() for r in diag_receipts if str(r.get("call_uuid") or "").strip()
        }
        overlap_uuids = sorted(primary_uuids & diagnostic_uuids)
        if overlap_uuids:
            raise AssertionError(f"P0-06 violation: primary and diagnostic call_uuid sets overlap: {overlap_uuids}")
        conservation["primary_diagnostic_uuid_disjoint"] = True
        d_total = u2r._u2_cost_ledger(diag_receipts)
        d_by_kind = {
            k: u2r._u2_cost_ledger(c for c in diag_receipts if c["diagnostic_kind"] == k)
            for k in ("one_shot_batch", "withdrawal_redisc")
        }
        d_cons = cost_policy.assert_hierarchical_ledger_conservation(
            reference_arm_ledger=d_total,
            context_label="U3 CLI diagnostics partition",
            named_partition_ledgers={"diagnostic_kinds": d_by_kind.values()},
        )
        d_cons["primary_diagnostic_uuid_disjoint"] = True
        diagnostics_cost = {"total": d_total, "by_kind": d_by_kind, "conservation": d_cons}

        diag_vals = [diagnostics_summary.get(s.lineage_id) for s in subset_specs]
        if all(isinstance(dv, dict) and dv.get("status") == "completed" for dv in diag_vals):
            diagnostics_status = "completed"
        elif any(isinstance(dv, dict) and str(dv.get("status", "")).startswith("paused_unknown_usage") for dv in diag_vals):
            diagnostics_status = "paused_unknown_usage"
        elif any(isinstance(dv, dict) and str(dv.get("status", "")).startswith("paused") for dv in diag_vals):
            diagnostics_status = "paused"
        else:
            diagnostics_status = "incomplete_diagnostics"
    else:
        conservation["primary_diagnostic_uuid_disjoint"] = True

    # Compute paired opportunity funnel across completed lineages from persisted generation checkpoints
    g5b_cli: dict[str, Any] = {}
    ctx_restore = StreamContext(transport=transport, protocol=protocol, out_dir=out_dir)
    for s in specs:
        st_map = {arm: load_persisted_stream(out_dir, s, arm, ctx_restore) for arm in U3_ARMS}
        if all(st_map[a] is not None for a in U3_ARMS):
            iv_s = ((diagnostics_summary or {}).get(s.lineage_id) or {}).get("matched_interventions") or {}
            d01 = policy_action_divergence(
                st_map["00_Frozen"],  # type: ignore[arg-type]
                st_map["01_PolicyEvolution"],  # type: ignore[arg-type]
                matched_swap=iv_s.get("do_pi_swap_01"),
            )
            d11 = policy_action_divergence(
                st_map["10_StructureEvolution"],  # type: ignore[arg-type]
                st_map["11_UnifiedCoEvolution"],  # type: ignore[arg-type]
                matched_swap=iv_s.get("do_pi_swap"),
            )
            g5b_cli[s.lineage_id] = {"01_vs_00": d01, "11_vs_10": d11}

    overshoot_cnt = sum(
        1 for r in rows for c in (r.get("costs") or ()) if bool(c.get("soft_scope1_v2_overshoot"))
    )
    unified_uncached_by_arm = {
        a: int(by_arm[a]["prompt_tokens"]) + 4 * int(by_arm[a]["completion_tokens"]) for a in U3_ARMS
    }
    literal_uncached_by_arm = {
        a: int(by_arm[a]["uncached_prompt_tokens"]) + 4 * int(by_arm[a]["completion_tokens"]) for a in U3_ARMS
    }
    if any(str(r.get("status", "")).startswith("paused_unknown_usage") for r in rows):
        overall_status = "paused_unknown_usage"
    elif any(r.get("status") == "paused_cli_failure" for r in rows):
        overall_status = "paused_cli_failure"
    elif len(done) < len(rows):
        overall_status = "paused"
    elif invalid_terminal_streams:
        overall_status = "engine_contract_error"
    elif run_diagnostics_subset and diagnostics_status != "completed":
        overall_status = str(diagnostics_status or "incomplete_diagnostics")
    else:
        overall_status = "completed"

    summary: dict[str, Any] = {
        "schema_version": "u3_cli_recursive_coevolution_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": overall_status,
        "diagnostics_status": diagnostics_status,
        "protocol": protocol,
        "n_streams": len(rows),
        "factorial": factorial_inference(
            y,
            expected_lineages=expected_lids,
            invalid_terminal_streams=invalid_terminal_streams,
            cell_role=_cli_cell_role(protocol),
        ),
        "invalid_terminal_streams": invalid_terminal_streams,
        "g5b_policy_divergence": g5b_cli,
        **_summary_telemetry(rows),
        "cost": {
            "total": total,
            "by_arm": by_arm,
            "unified_uncached_total_prompt_plus_4O": {
                "total": int(total["prompt_tokens"]) + 4 * int(total["completion_tokens"]),
                "by_arm": unified_uncached_by_arm,
            },
            "literal_uncached_plus_4O": {
                "total": int(total["uncached_prompt_tokens"]) + 4 * int(total["completion_tokens"]),
                "by_arm": literal_uncached_by_arm,
            },
            "uncached_P_plus_4O_by_arm": literal_uncached_by_arm,
            "soft_cap_overshoot_stream_generations": overshoot_cnt,
            "conservation": conservation,
        },
        "diagnostics": diagnostics_summary,
        "diagnostics_cost": diagnostics_cost,
        "streams": rows,
    }
    sum_path = out_dir / "u3_cli_summary.json"
    if read_only:
        summary["generated_at_utc"] = read_json_checkpoint(sum_path)["generated_at_utc"]
        return summary
    md_path = out_dir / "u3_cli_report.md"
    write_json_checkpoint(sum_path, summary, base=sum_path, indent=2, allow_nan=False)
    md_path.write_text(render_cli_markdown(summary), encoding="utf-8")
    (out_dir / "u3_cli_call_receipts.jsonl").write_text("".join(u2r._json_line(r) for r in receipts), encoding="utf-8")
    extra_tracked: list[Path] = []
    if run_diagnostics_subset:
        diag_jsonl = out_dir / "u3_cli_diagnostic_call_receipts.jsonl"
        diag_jsonl.write_text("".join(u2r._json_line(r) for r in diag_receipts), encoding="utf-8")
        extra_tracked.append(diag_jsonl)
    # An interrupted CLI run still needs to write its next generation on resume.
    if overall_status.startswith("paused") or overall_status.startswith("incomplete"):
        return summary
    tracked = [
        sum_path,
        md_path,
        out_dir / "u3_cli_call_receipts.jsonl",
        *extra_tracked,
        *out_dir.joinpath("checkpoints").rglob("*.json"),
        *out_dir.joinpath("raw_events").rglob("*.jsonl"),
    ]
    (out_dir / "SHA256SUMS.txt").write_text(
        "".join(f"{sha256_bytes(p)}  {p.relative_to(out_dir).as_posix()}\n" for p in sorted(set(tracked)) if p.is_file()),
        encoding="utf-8",
    )
    return summary


# ============================================================================
# 9. Read-only 4-arm symmetric post-fix sensitivity of sealed `u3dev_00..05` (`sensitivity_u32`)
# ============================================================================


def _verify_sha256sums_manifest(bundle_dir: Path) -> int:
    sums_path = Path(bundle_dir) / "SHA256SUMS.txt"
    if sums_path.is_symlink():
        raise U3ProtocolError(f"Sealed SHA256SUMS.txt rejects symlink manifest {sums_path}")
    if not sums_path.is_file():
        raise U3ProtocolError(f"Missing SHA256SUMS.txt in {bundle_dir}")
    lines = [ln for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for line in lines:
        digest, rel = line.split("  ", 1)
        actual = sha256_bytes(Path(bundle_dir) / rel)
        if actual != digest:
            raise U3ProtocolError(f"SHA256 mismatch in {bundle_dir}/{rel}: expected {digest}, got {actual}")
    return len(lines)


class _SealedReceiptReplayProposer:
    """Strictly read-only replay proposer backed by sealed `u3_cli_call_receipts.jsonl` (`0` LLM calls)."""

    def __init__(
        self,
        calls_by_evidence: dict[str, dict[str, Any]],
        *,
        require_exact_base_sha: bool = False,
    ) -> None:
        self.calls_by_evidence = calls_by_evidence
        self.require_exact_base_sha = bool(require_exact_base_sha)
        self.call_receipts: list[dict[str, Any]] = []
        self.sha_mismatches: list[dict[str, Any]] = []
        self.missing_calls: list[str] = []
        self.replay_callback_id = "u3_sealed_receipt_readonly_replay"
        self.replay_identity = self.replay_callback_id

    def __call__(self, public_state: Any, obs: WorldObservation, diagnosis: Any, blanket: Any = None) -> list[TheoryPatch]:
        _ = (diagnosis, blanket)
        base_sha = str(public_state.theory_sha256())
        rec = self.calls_by_evidence.get(obs.evidence_id)
        if rec is None:
            self.missing_calls.append(obs.evidence_id)
            return []
        if str(rec.get("observation_digest", "")) != obs.observation_digest():
            raise U3ProtocolError(f"Observation digest mismatch on sealed receipt {obs.evidence_id}")
        sealed_sha = str(rec.get("base_theory_sha256", ""))
        if sealed_sha != base_sha:
            self.sha_mismatches.append(
                {"evidence_id": obs.evidence_id, "sealed_base_sha256": sealed_sha, "replay_base_sha256": base_sha}
            )
            if self.require_exact_base_sha:
                return []
        self.call_receipts.append(deepcopy(rec))
        patches: list[TheoryPatch] = []
        for raw_p in rec.get("proposed_patches") or ():
            p_dict = deepcopy(raw_p)
            p_dict["base_theory_sha256"] = base_sha
            patches.append(TheoryPatch.from_dict(p_dict))
        return patches


class _StrictReplayDivergedError(RuntimeError):
    """Internal sentinel halting strict U3.2.1 replay audit once `base_theory_sha256` diverges from sealed receipt."""


def _export_exact_sealed_u32_terminal_states(
    sealed_pilot_dir: Path,
    sealed_summary: dict[str, Any],
    *,
    workers: int = 8,
) -> dict[tuple[str, str], dict[str, Any]] | None:
    """Reconstruct exact 24 sealed `S_4` states via read-only `git archive` of execution commit (`0` LLM calls)."""
    import io
    import tarfile

    exec_commit = str((sealed_summary.get("protocol") or {}).get("git_commit", "c0b268444"))
    git_root = _REPO_ROOT.parent
    try:
        arc = subprocess.run(
            ["git", "archive", exec_commit, "Hegel Machine/src", "Hegel Machine/scripts"],
            cwd=git_root,
            capture_output=True,
            check=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    with tempfile.TemporaryDirectory(prefix="u32_sealed_anchor_") as tmp:
        with tarfile.open(fileobj=io.BytesIO(arc.stdout), mode="r:") as tf:
            tf.extractall(tmp)
        exporter = Path(tmp) / "export_u32_s4.py"
        exporter.write_text(
            """import json, sys
from copy import deepcopy
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

tmp_root, sealed_dir_s, out_path_s, workers_s = sys.argv[1:5]
hm = Path(tmp_root) / "Hegel Machine"
sealed_dir = Path(sealed_dir_s)
sys.path[:0] = [str(hm / "src"), str(hm / "scripts")]
import run_u3_recursive_coevolution as u3
from hegel_machine.cognition.m11_contracts import TheoryPatch
from hegel_machine.cognition.parallel_prediction import shutdown_prediction_workers

CALLS = {}
for line in (sealed_dir / "u3_cli_call_receipts.jsonl").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    CALLS.setdefault((r["lineage_id"], r["arm_label"]), {}).setdefault(int(r["generation_index"]), {})[r["evidence_id"]] = r

class ReplayProp:
    def __init__(self, m):
        self.m = m
        self.call_receipts = []
        self.mismatches = 0
    def __call__(self, pub, obs, diag, bl=None):
        r = self.m[obs.evidence_id]
        if r["base_theory_sha256"] != pub.theory_sha256():
            self.mismatches += 1
        return [TheoryPatch.from_dict(deepcopy(p)) for p in r["proposed_patches"]]

def _job(pair):
    try:
        idx, arm = pair
        spec = u3.build_lineage("dev_pilot", idx, generations=4)
        holders = []
        u3._make_explore_proposer = lambda ctx, lid, a, g: (holders.append(ReplayProp(CALLS[(lid, a)][g])) or holders[-1])
        st = u3.run_arm_stream(spec, arm, u3.StreamContext(transport="live"))
        th_f, pi_f = st["states"][-1]
        y_old = u3.panel_utility(th_f, pi_f, spec.holdout)["utility"]
        return {
            "lineage_id": spec.lineage_id,
            "arm": arm,
            "sha_mismatches": sum(h.mismatches for h in holders),
            "y_reproduced": y_old,
            "actions": [r["chosen_action"] for r in st["trajectory"]],
            "trajectory_digest": st["trajectory_digest"],
            "th_dict": th_f.to_dict(),
            "pi_dict": pi_f.to_dict(),
        }
    finally:
        shutdown_prediction_workers()

pairs = [(i, arm) for i in range(6) for arm in u3.U3_ARMS]
with ProcessPoolExecutor(max_workers=max(1, min(int(workers_s), len(pairs))), mp_context=get_context("fork")) as ex:
    rows = list(ex.map(_job, pairs))
Path(out_path_s).write_text(json.dumps(rows), encoding="utf-8")
""",
            encoding="utf-8",
        )
        out_json = Path(tmp) / "u32_s4_states.json"
        subprocess.run(
            ["/usr/bin/python3", str(exporter), tmp, str(sealed_pilot_dir), str(out_json), str(max(1, int(workers)))],
            check=True,
            timeout=240,
        )
        exported_rows = json.loads(out_json.read_text(encoding="utf-8"))
        return {(str(r["lineage_id"]), str(r["arm"])): r for r in exported_rows}


def _sensitivity_stream_job(
    job: tuple[int, str, dict[int, dict[str, dict[str, Any]]], dict[str, Any], dict[str, Any] | None],
) -> dict[str, Any]:
    """Score exact sealed `S_4` state symmetrically under U3.2.1 + run strict SHA-matched U3.2.1 replay audit."""
    try:
        idx, arm, gen_calls, sealed_row, exact_anchor = job
        spec = build_lineage("dev_pilot", idx, generations=4)
        flags = U3_ARM_FLAGS[arm]
        sealed_gates = list(sealed_row.get("gates") or ())
        sealed_actions = list(sealed_row.get("actions") or ())

        # --- Part A: Exact sealed terminal state S_4 symmetrically re-scored under fixed U3.2.1 evaluator ---
        if exact_anchor is not None:
            h_inc = GlobalTheoryState.from_dict(exact_anchor["th_dict"])
            pi_inc = LearnedRevisionPolicy.from_dict(exact_anchor["pi_dict"])
            replayed_actions = list(exact_anchor["actions"])
            sha_mismatch_cnt = int(exact_anchor["sha_mismatches"])
            y_anchor_repro: float | None = round(float(exact_anchor["y_reproduced"]), 6)
            fallback_used = False
            anchor_reproduced = (
                sha_mismatch_cnt == 0
                and replayed_actions == sealed_actions
                and abs(float(exact_anchor["y_reproduced"]) - float(sealed_row["Y_terminal"])) <= 1e-6
            )
        else:
            h0 = TrackA.new_state(spec.lineage_id, 0)
            pi0 = TrackA.initial_policy()
            h_inc = h0.clone(purpose="isolated_branch")
            pi_inc = TrackA.clone_policy(pi0)
            traj_sealed: list[dict[str, Any]] = []
            sealed_sha_mismatches: list[dict[str, Any]] = []
            for g in range(spec.generations):
                h_start = TrackA.set_generation(
                    h_inc.clone(purpose="isolated_branch") if flags["structure_evolution"] else h0.clone(purpose="isolated_branch"),
                    g,
                )
                prop = _SealedReceiptReplayProposer(gen_calls.get(g, {}), require_exact_base_sha=False)
                eng = make_engine(
                    pi_inc, oracle=spec.oracle, external_proposer=prop, concept_proposal_mode="open_dialectical", max_active_queries=1
                )
                for obs in spec.explore[g]:
                    pre_c = {cid: int(c.version) for cid, c in h_start.active_concept_index().items()}
                    b_exp = _receipt_count(h_start, "explain_obligation")
                    b_cand = _receipt_count(h_start, "candidate_eval")
                    rep = eng.hegel_step(h_start, obs)
                    traj_sealed.append(
                        _step_record(
                            g, obs, rep, pre_c, h_start,
                            verifier_calls=_receipt_count(h_start, "explain_obligation") - b_exp,
                            candidate_eval_calls=_receipt_count(h_start, "candidate_eval") - b_cand,
                        )
                    )
                sealed_sha_mismatches.extend(prop.sha_mismatches)
                g_sealed = sealed_gates[g]
                if flags["structure_evolution"]:
                    h_next = h_start if bool(g_sealed["H"].get("promoted")) else TrackA.retain_with_new_evidence(
                        h_inc.clone(purpose="isolated_branch"), spec.explore[g], []
                    )
                else:
                    h_next = h0.clone(purpose="isolated_branch")
                if flags["policy_evolution"]:
                    pi_cand = TrackA.update_policy(pi_inc, _trajectory_groups(spec.lineage_id, arm, traj_sealed))
                    pi_next = pi_cand if bool(g_sealed["pi"].get("promoted")) else pi_inc
                else:
                    pi_next = pi_inc
                h_inc = TrackA.set_generation(h_next, g + 1)
                pi_inc = TrackA.clone_policy(pi_next)
            replayed_actions = [r["chosen_action"] for r in traj_sealed]
            sha_mismatch_cnt = len(sealed_sha_mismatches)
            # Honest provenance (`P1-11`): NEVER populate `Y_sealed_anchor_reproduced` from stored score on non-exact fallback!
            y_anchor_repro = None
            fallback_used = True
            anchor_reproduced = False

        post_fix_eval = panel_utility(h_inc, pi_inc, spec.holdout)

        # --- Part B: Strict SHA-matched identification audit under full U3.2.1 transition rules (`P0-01` + `P0-02` + `P1-05`) ---
        strict_mismatches: list[dict[str, Any]] = []
        strict_missing: list[str] = []

        class _FailFastStrictProposer(_SealedReceiptReplayProposer):
            def __call__(self, public_state: Any, obs: WorldObservation, diagnosis: Any, blanket: Any = None) -> list[TheoryPatch]:
                out = super().__call__(public_state, obs, diagnosis, blanket)
                if self.sha_mismatches or self.missing_calls:
                    raise _StrictReplayDivergedError("strict_sha_diverged")
                return out

        strict_holders: list[_FailFastStrictProposer] = []

        def _strict_factory(_stream_key: str, gen_i: int) -> Any:
            p = _FailFastStrictProposer(gen_calls.get(gen_i, {}), require_exact_base_sha=True)
            strict_holders.append(p)
            return p

        u321_ctx = StreamContext(transport="sealed_replay", proposer_factory=_strict_factory)
        u321_stream: dict[str, Any] | None = None
        try:
            u321_stream = run_arm_stream(spec, arm, u321_ctx)
        except _StrictReplayDivergedError:
            u321_stream = None
        for p in strict_holders:
            strict_mismatches.extend(p.sha_mismatches)
            strict_missing.extend(p.missing_calls)
        strict_identified = u321_stream is not None and len(strict_mismatches) == 0 and len(strict_missing) == 0
        u321_y = (
            panel_utility(u321_stream["states"][-1][0], u321_stream["states"][-1][1], spec.holdout)["utility"]
            if (strict_identified and u321_stream is not None)
            else None
        )

        return {
            "lineage_id": spec.lineage_id,
            "arm": arm,
            "Y_sealed": round(float(sealed_row["Y_terminal"]), 6),
            "Y_sealed_anchor_reproduced": y_anchor_repro,
            "anchor_reproduced": bool(anchor_reproduced),
            "fallback_used": bool(fallback_used),
            "Y_postfix_symmetric_holdout": post_fix_eval["utility"],
            "Y_delta_postfix_minus_sealed": round(post_fix_eval["utility"] - float(sealed_row["Y_terminal"]), 6),
            "postfix_verification_cost": post_fix_eval["verification_cost"],
            "postfix_per_task_loss": post_fix_eval["per_task_loss"],
            "postfix_task_classifications": post_fix_eval["task_classifications"],
            "postfix_local_stale_edge_count": post_fix_eval["local_stale_edge_count"],
            "postfix_scientific_abstention_count": post_fix_eval["scientific_abstention_count"],
            "postfix_engine_error_count": post_fix_eval["engine_error_count"],
            "postfix_calibration_errors": post_fix_eval["calibration_errors"],
            "actions_matched_sealed": replayed_actions == sealed_actions,
            "reconstructed_explore_sha_mismatches": sha_mismatch_cnt,
            "full_u321_strict_sha_identified": strict_identified,
            "full_u321_first_divergence": strict_mismatches[0] if strict_mismatches else None,
            "Y_full_u321_if_strictly_identified": u321_y,
        }
    finally:
        shutdown_prediction_workers()


def render_u32_sensitivity_markdown(sens: dict[str, Any]) -> str:
    sf = sens["sealed_factorial"]
    pf = sens["postfix_symmetric_factorial"]
    lines = [
        "# Stage U3.2.1 Read-Only 4-Arm Symmetric Post-Fix Sensitivity (`u3dev_00..05`)",
        "",
        f"- **Generated (UTC)**: `{sens['generated_at_utc']}`; **Paid LLM calls**: `0`",
        f"- **Source Pilot Bundle (Read-Only)**: `{sens['sealed_pilot_dir']}` (`{sens['sealed_manifest_files_verified']}` files verified BEFORE and AFTER)",
        f"- **Sealed Primary Interaction**: `{sf['primary_interaction']['mean']}` (95% CI `[{(sf['primary_interaction']['bootstrap'] or {}).get('ci95_low')}, {(sf['primary_interaction']['bootstrap'] or {}).get('ci95_high')}]`)",
        _primary_decision_markdown(sf["primary_interaction"]),
        f"- **Post-Fix Symmetric 4-Arm Holdout Re-Scoring Interaction**: **`{pf['primary_interaction']['mean']}`** (95% CI `[{(pf['primary_interaction']['bootstrap'] or {}).get('ci95_low')}, {(pf['primary_interaction']['bootstrap'] or {}).get('ci95_high')}]`)",
        _primary_decision_markdown(pf["primary_interaction"]),
        "",
        "## Lineage-by-Lineage Sealed vs Post-Fix Symmetric Holdout `Y` (`S_4`)",
        "",
        "| Lineage | Sealed (`00 / 01 / 10 / 11`, `I`) | Post-Fix Symmetric (`00 / 01 / 10 / 11`, `I`) | Full U3.2.1 Replay Strictly Identified (`00/01/10/11`) |",
        "| --- | --- | --- | --- |",
    ]
    by_la = {(r["lineage_id"], r["arm"]): r for r in sens["streams"]}
    for i, lid in enumerate(pf["lineages"]):
        s_vals = "/".join(f"{by_la[(lid, a)]['Y_sealed']:.6f}" for a in ("00_Frozen", "01_PolicyEvolution", "10_StructureEvolution", "11_UnifiedCoEvolution"))
        p_vals = "/".join(f"{by_la[(lid, a)]['Y_postfix_symmetric_holdout']:.6f}" for a in ("00_Frozen", "01_PolicyEvolution", "10_StructureEvolution", "11_UnifiedCoEvolution"))
        id_flags = "/".join("Y" if by_la[(lid, a)]["full_u321_strict_sha_identified"] else "diverged" for a in ("00_Frozen", "01_PolicyEvolution", "10_StructureEvolution", "11_UnifiedCoEvolution"))
        lines.append(
            f"| `{lid}` | `{s_vals}` (`I={sf['primary_interaction']['per_lineage'][i]:+.6f}`) | "
            f"`{p_vals}` (`I={pf['primary_interaction']['per_lineage'][i]:+.6f}`) | `{id_flags}` |"
        )
    u01 = by_la.get(("u3dev_01", "11_UnifiedCoEvolution"))
    if u01 is not None:
        lines += [
            "",
            "## Key Counterexample Verification (`u3dev_01 / 11_UnifiedCoEvolution`)",
            "",
            f"- **Sealed `Y_terminal`**: `{u01['Y_sealed']}` -> **Post-fix local stale-edge containment `Y_terminal`**: **`{u01['Y_postfix_symmetric_holdout']}`** (`delta = {u01['Y_delta_postfix_minus_sealed']:+.6f}`)",
            f"- **Per-probe losses**: `{u01['postfix_per_task_loss']}`",
            f"- **Classifications**: `{u01['postfix_task_classifications']}` (`engine_error_count = {u01['postfix_engine_error_count']}`)",
        ]
    lines.append("")
    return "\n".join(lines)


def run_u32_readonly_sensitivity(
    out_dir: Path,
    *,
    sealed_pilot_dir: Path = SEALED_U3_2_PILOT_DIR,
    include_zero_token_closure: bool = True,
    workers: int = 8,
) -> dict[str, Any]:
    """Run strictly read-only 4-arm symmetric post-fix sensitivity on sealed `u3dev_00..05` + fresh zero-token closure."""
    TrackA.require()
    out_dir = Path(out_dir).resolve()
    sealed_pilot_dir = Path(sealed_pilot_dir).resolve()
    assert_writable_output_dir(out_dir)
    if out_dir == sealed_pilot_dir:
        raise U3ProtocolError("sensitivity_u32 output_dir cannot equal sealed_pilot_dir")

    verified_before = _verify_sha256sums_manifest(sealed_pilot_dir)
    sealed_summary = json.loads((sealed_pilot_dir / "u3_cli_summary.json").read_text(encoding="utf-8"))
    sealed_rows = {(r["lineage_id"], r["arm"]): r for r in sealed_summary["streams"]}

    calls_index: dict[tuple[str, str], dict[int, dict[str, dict[str, Any]]]] = {}
    for line in (sealed_pilot_dir / "u3_cli_call_receipts.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        la = (str(rec["lineage_id"]), str(rec["arm_label"]))
        gen_i = int(rec["generation_index"])
        calls_index.setdefault(la, {}).setdefault(gen_i, {})[str(rec["evidence_id"])] = rec

    lids = [f"u3dev_{i:02d}" for i in range(6)]
    exact_anchors = _export_exact_sealed_u32_terminal_states(sealed_pilot_dir, sealed_summary, workers=workers)
    jobs = [
        (
            i,
            arm,
            calls_index.get((f"u3dev_{i:02d}", arm), {}),
            sealed_rows[(f"u3dev_{i:02d}", arm)],
            exact_anchors.get((f"u3dev_{i:02d}", arm)) if exact_anchors is not None else None,
        )
        for i in range(6)
        for arm in U3_ARMS
    ]
    shutdown_prediction_workers()
    stream_sens = run_process_trials(_sensitivity_stream_job, jobs, max(1, min(int(workers), len(jobs))))
    shutdown_prediction_workers()

    y_sealed: dict[str, dict[str, float]] = {lid: {} for lid in lids}
    y_postfix: dict[str, dict[str, float]] = {lid: {} for lid in lids}
    invalid_postfix_streams: list[dict[str, Any]] = []
    for r in stream_sens:
        y_sealed[r["lineage_id"]][r["arm"]] = r["Y_sealed"]
        if int(r.get("postfix_engine_error_count", 0) or 0) > 0:
            invalid_postfix_streams.append(
                {
                    "lineage_id": r["lineage_id"],
                    "arm": r["arm"],
                    "stream_status": "completed",
                    "terminal_holdout_status": "engine_contract_error",
                    "engine_error_count": int(r["postfix_engine_error_count"]),
                }
            )
        else:
            y_postfix[r["lineage_id"]][r["arm"]] = r["Y_postfix_symmetric_holdout"]

    out_dir.mkdir(parents=True, exist_ok=True)
    zt_summary: dict[str, Any] | None = None
    if include_zero_token_closure:
        zt_summary = run_zero_token(out_dir, suite="zero_token", workers=workers)

    verified_after = _verify_sha256sums_manifest(sealed_pilot_dir)
    if verified_after != verified_before:
        raise U3ProtocolError("Sealed pilot manifest file count changed unexpectedly")

    sens_summary: dict[str, Any] = {
        "schema_version": "u3_2_1_readonly_symmetric_sensitivity_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "live_llm_calls": 0,
        "sealed_pilot_dir": str(sealed_pilot_dir),
        "sealed_manifest_files_verified": verified_after,
        "exact_anchor_export_succeeded": exact_anchors is not None,
        "any_fallback_used": any(bool(r.get("fallback_used")) for r in stream_sens),
        "manifest_source_code_digest": source_code_digest(),
        "sealed_factorial": factorial_inference(y_sealed, expected_lineages=lids),
        "postfix_symmetric_factorial": factorial_inference(
            y_postfix,
            expected_lineages=lids,
            invalid_terminal_streams=invalid_postfix_streams,
        ),
        "streams": sorted(stream_sens, key=lambda r: (r["lineage_id"], r["arm"])),
        "zero_token_closure_included": bool(include_zero_token_closure),
        "zero_token_arm_means": zt_summary["factorial"]["arm_means"] if zt_summary is not None else None,
        "zero_token_interaction": zt_summary["factorial"]["primary_interaction"]["mean"] if zt_summary is not None else None,
    }
    (out_dir / "u3_2_symmetric_sensitivity_summary.json").write_text(
        json.dumps(sens_summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    (out_dir / "u3_2_symmetric_sensitivity_report.md").write_text(
        render_u32_sensitivity_markdown(sens_summary), encoding="utf-8"
    )
    write_sha256sums(out_dir)
    return sens_summary


# ============================================================================
# 10. CLI
# ============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage U3 / U3.2.1 multi-generation recursive co-evolution runner.")
    ap.add_argument("--mode", choices=("zero_token", "mock_32cli", "live_32cli", "sensitivity_u32"), required=True)
    ap.add_argument("--suite", choices=tuple(U3_SUITES), default=None)
    ap.add_argument("--lineages", type=int, default=None)
    ap.add_argument("--lineage-indices", type=str, default=None, help="Explicit comma-separated lineage indices (e.g. 6,7,8,9,10,11).")
    ap.add_argument("--generations", type=int, default=None)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--worker-stagger-sec", type=float, help="Seconds between initial live worker launches (default: 1.5).")
    ap.add_argument("--codex-accounts", help="Comma-separated Codex router aliases sharing the pending jobs.")
    ap.add_argument("--max-workers-per-account", type=int,
                    help="Concurrent workers per account (default 8 with aliases; 0 is uncapped for one/default account).")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--sealed-pilot-dir", type=Path, default=SEALED_U3_2_PILOT_DIR)
    ap.add_argument("--skip-zero-token-in-sensitivity", action="store_true")
    ap.add_argument("--run-diagnostics-subset", action="store_true")
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-paid-live", action="store_true")
    args = ap.parse_args(argv)
    args.worker_stagger_sec = _worker_stagger_seconds(args.worker_stagger_sec, live=args.mode == "live_32cli")
    args.codex_accounts = _parse_codex_accounts(args.codex_accounts)
    args.max_workers_per_account = _account_worker_limit(args.max_workers_per_account, args.codex_accounts)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    explicit_indices = parse_lineage_indices(args.lineage_indices)
    if args.mode == "sensitivity_u32":
        out = (args.output_dir or DEFAULT_U3_ZERO_TOKEN_DIR).resolve()
        sens = run_u32_readonly_sensitivity(
            out,
            sealed_pilot_dir=Path(args.sealed_pilot_dir).resolve(),
            include_zero_token_closure=not bool(args.skip_zero_token_in_sensitivity),
            workers=max(1, int(args.workers)),
        )
        print(
            json.dumps(
                {
                    "mode": "sensitivity_u32",
                    "output_dir": str(out),
                    "sealed_arm_means": sens["sealed_factorial"]["arm_means"],
                    "postfix_symmetric_arm_means": sens["postfix_symmetric_factorial"]["arm_means"],
                    "sealed_interaction": sens["sealed_factorial"]["primary_interaction"]["mean"],
                    "postfix_symmetric_interaction": sens["postfix_symmetric_factorial"]["primary_interaction"]["mean"],
                    "zero_token_arm_means": sens["zero_token_arm_means"],
                },
                indent=2,
            )
        )
        return
    if args.mode == "zero_token":
        out = (args.output_dir or DEFAULT_U3_ZERO_TOKEN_DIR).resolve()
        s = run_zero_token(
            out,
            suite=args.suite or "zero_token",
            n_lineages=args.lineages,
            lineage_indices=explicit_indices,
            generations=args.generations,
            workers=args.workers,
        )
        print(
            json.dumps(
                {
                    "mode": "zero_token",
                    "output_dir": str(out),
                    "arm_means": s["factorial"]["arm_means"],
                    "interaction": s["factorial"]["primary_interaction"]["mean"],
                    "g5c_byte_identical": s["g5c_negative_control"]["byte_identical"],
                },
                indent=2,
            )
        )
        return
    transport = "mock" if args.mode == "mock_32cli" else "live"
    if transport == "live" and not args.allow_paid_live:
        raise SystemExit("live_32cli launches PAID LLM calls; re-run with --allow-paid-live once approved.")
    suite = args.suite or ("zero_token" if transport == "mock" else "dev_pilot")
    n = args.lineages if args.lineages is not None else ((2 if transport == "mock" else None) if explicit_indices is None else None)
    out = args.output_dir or (DEFAULT_U3_MOCK_DIR if transport == "mock" else None)
    if out is None:
        raise SystemExit("live_32cli requires --output-dir")
    out = Path(out).resolve()
    if not _cli_resume_is_read_only(out, bool(args.resume)):
        out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        s = run_cli_suite(
            out_dir=out,
            transport=transport,
            suite=suite,
            n_lineages=n,
            lineage_indices=explicit_indices,
            generations=args.generations,
            workers=max(1, args.workers),
            worker_stagger_sec=args.worker_stagger_sec,
            codex_accounts=args.codex_accounts,
            max_workers_per_account=args.max_workers_per_account,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            resume=bool(args.resume),
            run_diagnostics_subset=bool(args.run_diagnostics_subset),
        )
    finally:
        os.close(fd)
    print(
        json.dumps(
            {
                "mode": args.mode,
                "status": s["status"],
                "output_dir": str(out),
                "n_streams": s["n_streams"],
                "calls": s["cost"]["total"]["call_count"],
                "scope1_v2": s["cost"]["total"]["scope1_v2_display"],
                "conserved": s["cost"]["conservation"]["conserved"],
                "primary_inference_valid": s["factorial"]["primary_inference_valid"],
                "arm_means": s["factorial"]["arm_means"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
