#!/usr/bin/env python3
"""Stage U3 Runner — Multi-Generation Recursive Co-Evolution `S_0 -> S_1 -> ... -> S_G` (`run_u3_recursive_coevolution.py`).

One protocol, three modes (`--mode zero_token | mock_32cli | live_32cli`), statistical unit = independent lineage.

* Lineages (strictly disjoint seed + ID namespaces): `u3z_00..03` (zero-token, G=3), `u3dev_00..05` (live pilot, G=4),
  `u3conf_00..47` (live confirmation, G=4). Each lineage is ONE continuous stationary multi-domain world: a latent
  base law `C_1` (whose large-driver structure only becomes visible late), domain input/output transforms `eta_d`,
  higher-order compositions `C_2(C_1)` and a variant, and a false-commonality trap domain.
* Strict 3-way split per lineage: (1) explore stream (generations `0..G-1`, public observations + budgeted active-query
  oracle), (2) one fresh independent promotion tranche per generation (used ONLY by `G_utility`), (3) sealed terminal
  holdout panel (evaluated post hoc on frozen checkpoints `S_0..S_G`, write-isolated clones, zero writeback).
* Locked 2x2 factorial arms (identical `S_0`, isolated mutable state per arm per lineage):
  `00_Frozen`, `10_StructureEvolution`, `01_PolicyEvolution`, `11_UnifiedCoEvolution`. `H` and `pi` are promoted by
  SEPARATE gates and committed as ONE atomic `(H_{g+1}, pi_{g+1})` checkpoint; a rejected `H` candidate is replaced by
  `retain_with_new_evidence(...)` on the incumbent (observed evidence and refutations are never rolled back).
* Primary estimand: lineage mean interaction `I = Y11 - Y10 - Y01 + Y00` at `S_G` on terminal holdout utility
  `Y = 1 - mean_j min(10, RMSE_j / eps_j) / 10` (abstention / non-executable = 10).
* Counterfactuals: One-Shot Batch, Cross-Gen Concept Withdrawal (mechanical freeze + fair-budget re-discovery),
  `G5-B` (updated pi changes executed actions / queries), `G5-C` (sealed holdout label mutation leaves every
  proposal, query, debt record, pi update and promotion byte-identical).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import fcntl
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
from typing import Any, Callable, Iterator
from uuid import uuid4

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hegel_machine.cognition import cost_policy  # noqa: E402
from hegel_machine.cognition import m11_theory_state as _ts_mod  # noqa: E402
from hegel_machine.cognition import m12_revision_policy as _pol_mod  # noqa: E402
from hegel_machine.cognition.checkpoint_storage import read_json_checkpoint, write_json_checkpoint  # noqa: E402
from hegel_machine.cognition.experiment_runtime import run_process_trials  # noqa: E402
from hegel_machine.cognition.parallel_prediction import shutdown_prediction_workers  # noqa: E402
from hegel_machine.cognition.m11_benchmark_worlds import _SAFE_FEATURE_POOLS, _make_probe  # noqa: E402
from hegel_machine.cognition.m11_contracts import EvaluationProbe, WorldObservation  # noqa: E402
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine  # noqa: E402
from hegel_machine.cognition.m11_live_llm_bridge import (  # noqa: E402
    InfraExecutionPausedError,
    IsolatedGPTTheoryProposer,
    compute_prompt_schema_digest,
)
from hegel_machine.cognition.m11_revision_blanket import ContradictionEngine, DynamicRevisionBlanket  # noqa: E402
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState  # noqa: E402
from hegel_machine.cognition.m12_revision_policy import (  # noqa: E402
    LearnedRevisionPolicy,
    PolicyGuidedRevisionEngine,
    U3_POLICY_FEATURE_NAMES,
    extract_policy_state_features,
)

import run_u2_4_retrospective_dialectics as r24  # noqa: E402
import run_u2_wormhole_concept_validation as u2r  # noqa: E402
from run_u1_unified_kernel_validation import (  # noqa: E402
    exact_sign_test_two_sided,
    exact_wilcoxon_signed_rank,
    paired_bootstrap_ci,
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
    "dev_pilot": {"prefix": "u3dev", "n_lineages": 6, "generations": 4, "base_seed": 20305100},
    "confirmation": {"prefix": "u3conf", "n_lineages": 48, "generations": 4, "base_seed": 20309100},
}
DEFAULT_U3_ZERO_TOKEN_DIR: Path = (_REPO_ROOT / "docs" / "evidence" / "u3_0_and_u3_1_zero_token_20261201").resolve()
DEFAULT_U3_MOCK_DIR: Path = Path("/tmp/u3_mock_32cli").resolve()
PARAMETER_GAUGE_VERSION: str = "u3_ref_gauge_v1"
U3_TIMEOUT_SECONDS: float = 600.0
U3_BUDGET_VECTOR: dict[str, Any] = {
    "max_active_queries_per_step": 1,
    "active_query_points_per_call": 3,
    "max_logical_calls_per_generation_stream": u2r.U2_MAX_LOGICAL_CALLS_PER_EPISODE,
    "scope1_v2_cap_per_generation_stream": u2r.U2_SCOPE1_V2_CAP_PER_EPISODE,
    "max_patches": u2r.U2_MAX_PATCHES,
}
PROMOTION_DELTA: float = 0.01
PROMOTION_EPS: float = 1e-9
CALIBRATION_STEP_BASE: int = 9000
U3_CANARY_FORBIDDEN_STRINGS: tuple[str, ...] = (
    *r24.U24_CANARY_FORBIDDEN_STRINGS,
    "u3fam_",
    "holdout",
    "promotion_tranche",
    "false_commonality_trap",
)
SEALED_EVIDENCE_PREFIXES: tuple[str, ...] = ("u1_", "u2_")
CORE_SOURCE_FILES: tuple[str, ...] = (
    "src/hegel_machine/cognition/m11_contracts.py",
    "src/hegel_machine/cognition/m11_theory_state.py",
    "src/hegel_machine/cognition/m11_revision_blanket.py",
    "src/hegel_machine/cognition/m11_dialectical_engine.py",
    "src/hegel_machine/cognition/m12_replay_kernel.py",
    "src/hegel_machine/cognition/m12_revision_policy.py",
    "src/hegel_machine/cognition/m11_live_llm_bridge.py",
    "scripts/run_u3_recursive_coevolution.py",
)


class U3TrackANotReadyError(RuntimeError):
    """Fail-closed: the Track A U3 core contract (G1-G5) is missing a required interface."""


class U3ProtocolError(RuntimeError):
    """Scientific protocol violation (sealed write, resume mismatch, holdout leakage, ...)."""


# ============================================================================
# 1. Track A adapter (single binding point; fail-closed)
# ============================================================================


class TrackA:
    """Resolves the Track A U3 core interfaces. Every call fails closed with an explicit reason."""

    REQUIRED_STATE_METHODS: tuple[str, ...] = (
        "retain_with_new_evidence",
        "fixed_denominator_epistemic_progress",
        "clone_without_concepts",
        "export_generation_checkpoint",
    )
    REQUIRED_POLICY_FUNCS: tuple[str, ...] = ("update_policy_from_generation_trajectories",)

    @classmethod
    def status(cls) -> dict[str, Any]:
        missing = [m for m in cls.REQUIRED_STATE_METHODS if not callable(getattr(GlobalTheoryState, m, None))]
        missing += [f for f in cls.REQUIRED_POLICY_FUNCS if not callable(getattr(_pol_mod, f, None))]
        params = inspect.signature(DialecticalRevisionEngine.__init__).parameters
        missing += [k for k in r24.U24_TRACK_A_ENGINE_KWARGS if k not in params]
        return {"ready": not missing, "missing": missing}

    @classmethod
    def require(cls) -> None:
        st = cls.status()
        if not st["ready"]:
            raise U3TrackANotReadyError(f"Track A U3 contract not ready: missing {st['missing']}")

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
    def retain_with_new_evidence(th: GlobalTheoryState, observations: list[WorldObservation], cost_records: list[dict[str, Any]]) -> GlobalTheoryState:
        out = th.retain_with_new_evidence(list(observations), cost_records=tuple(cost_records))
        return out if isinstance(out, GlobalTheoryState) else th

    @staticmethod
    def epistemic_progress(th: GlobalTheoryState, reference_evidence_ids: list[str]) -> dict[str, Any]:
        res = th.fixed_denominator_epistemic_progress(reference_evidence_ids=list(reference_evidence_ids))
        return {k: (round(float(v), 6) if isinstance(v, float) else v) for k, v in dict(res).items() if not isinstance(v, (list, dict))}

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
    def checkpoint_digest(th: GlobalTheoryState, policy: LearnedRevisionPolicy | None) -> str:
        try:
            ckpt = th.export_generation_checkpoint(policy)
        except TypeError:
            ckpt = th.export_generation_checkpoint(policy=policy)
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
    meta: dict[str, Any] = field(default_factory=dict)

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
    """Picklable active-query oracle over the lineage's EXPLORE domains only (never panel domains)."""

    def __init__(self, lineage_id: str, seed: int, bank: LawBank, domains: dict[str, tuple[str, dict[str, float], tuple[str, ...]]]) -> None:
        self.lineage_id = lineage_id
        self.seed = seed
        self.bank = bank
        self.domains = domains
        self.replay_callback_id = f"u3_lineage_oracle:{lineage_id}:{seed}"
        self.replay_identity = self.replay_callback_id

    def __call__(self, domain: str, feature_names: tuple[str, ...], rows: list[tuple[float, ...]], is_interventional: bool = False,
                 intervened_var: str | None = None) -> list[float]:
        if domain not in self.domains:
            raise KeyError(f"Active query outside the explore stream: {domain}")
        kind, eta, fnames = self.domains[domain]
        x = np.asarray(rows, dtype=float).reshape(len(rows), len(fnames))
        y = self.bank.domain_value(kind, eta, x)
        noise = [u2r._deterministic_box_muller_noise(self.seed, domain, i, tuple(r), is_interventional, intervened_var, 0.002) for i, r in enumerate(rows)]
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

    def eta(kind: str, n_feat: int, drv: int, mod: int | None = None, ref: bool = False) -> dict[str, float]:
        e = {
            "s": 1.0 if ref else round(float(rng.uniform(0.75, 1.35)), 4),
            "A": 1.0 if ref else round(float(rng.choice([-1.0, 1.0]) * rng.uniform(1.15, 1.6)), 4),
            "c": 0.0 if ref else round(float(rng.choice([0.0, -0.3, 0.3])), 4),
            "drv": drv,
        }
        if mod is not None:
            e["mod"] = mod
            e["m"] = round(float(rng.uniform(0.6, 1.1)), 4)
        if kind == "trap":
            e.update({"A": round(float(rng.uniform(1.8, 2.5)), 4), "w": round(float(rng.uniform(1.9, 2.6)), 4), "c": 0.0})
        return e

    def make_x(n_feat: int, drv: int, u: np.ndarray, mod: int | None = None, v: np.ndarray | None = None) -> np.ndarray:
        x = rng.uniform(-0.5, 0.5, size=(len(u), n_feat))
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

    # --- explore domains (dom_0..dom_7) ---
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
    oracle = LineageOracle(lid, seed, bank, {d: v for d, v in oracle_domains.items() if d in explore_domains})

    # --- panels (fresh domains; never in the explore stream, never reachable by the oracle) ---
    def panel_task(task_id: str, kind: str, dom_number: int, n_feat: int, cal_u: np.ndarray, q_u: np.ndarray, tol: float,
                   k: int) -> PanelTask:
        mod = 1 if kind in {"second_mul", "second_div"} else None
        e = eta(kind, n_feat, 0, mod=mod)
        fn = tuple(pools[(9 + k) % len(pools)][:n_feat])
        dom = f"dom_{dom_number}"
        cal_v = rng.uniform(0.2, 2.0, len(cal_u)) if mod is not None else None
        xc = make_x(n_feat, 0, cal_u, mod, cal_v)
        yc = bank.domain_value(kind, e, xc) + rng.normal(0.0, 0.0015, size=len(cal_u))
        cal = WorldObservation(
            evidence_id=f"{lid}_obs_{dom_number:03d}",
            step_index=CALIBRATION_STEP_BASE + dom_number,
            domain=dom,
            feature_names=fn,
            x_rows=tuple(tuple(round(float(v), 8) for v in row) for row in xc),
            y_values=tuple(round(float(v), 8) for v in yc),
            tolerance=tol,
        )
        q_v = np.linspace(0.3, 2.0, len(q_u)) if mod is not None else None
        xq = make_x(n_feat, 0, q_u, mod, q_v)
        if mod is None:
            xq[:, 1:] = 0.0
        probe = _make_probe(probe_id=f"{lid}_{task_id}", probe_kind=kind, domain=dom, feature_names=fn, x_arr=xq,
                            y_arr=bank.domain_value(kind, e, xq), tolerance=tol + 0.04, active_after_step=0)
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
    holdout = [
        panel_task("ho_a", "first", 200, 2, sparse_u, u2r._jitter_grid(rng, 0.30, 2.20, 20), 0.070, 40),
        panel_task("ho_b", "first", 201, 2, sparse_u, u2r._jitter_grid(rng, 2.60, 5.80, 20), 0.070, 41),
        panel_task("ho_c", "second_mul", 202, 2, np.array([0.12, 0.40, 0.68, 0.95, 1.15, 1.20]), u2r._jitter_grid(rng, 0.30, 2.20, 20), 0.090, 42),
        panel_task("ho_d", "second_mul", 203, 2, np.array([0.12, 0.40, 0.68, 0.95, 1.15, 1.20]), u2r._jitter_grid(rng, 2.60, 5.50, 20), 0.090, 43),
        panel_task("ho_e", "second_div", 204, 2, np.array([0.15, 0.45, 0.80, 1.10, 1.60, 2.40]), u2r._jitter_grid(rng, 0.30, 4.50, 20), 0.090, 44),
        panel_task("ho_f", "trap", 205, 2, u2r._jitter_grid(rng, 0.20, 4.40, 24), u2r._jitter_grid(rng, 4.60, 6.20, 20), 0.065, 45),
    ]
    spec = LineageSpec(
        lineage_id=lid, suite=suite, seed=seed, generations=G, explore=gen_obs, promotion=promotion, holdout=holdout, oracle=oracle,
        meta={"family": f"u3fam_{family}", "family_params": bank.p, "explore_domains": sorted(explore_domains)},
    )
    assert_lineage_neutral_and_split(spec)
    return spec


def build_suite(suite: str, n_lineages: int | None = None, *, generations: int | None = None) -> list[LineageSpec]:
    n = int(U3_SUITES[suite]["n_lineages"] if n_lineages is None else n_lineages)
    if n > int(U3_SUITES[suite]["n_lineages"]):
        raise ValueError(f"suite {suite} has at most {U3_SUITES[suite]['n_lineages']} lineages")
    return [build_lineage(suite, i, generations=generations) for i in range(n)]


def lineage_digests(spec: LineageSpec) -> dict[str, list[str]]:
    return {
        "explore": [o.observation_digest() for gen in spec.explore for o in gen],
        "promotion": [o.observation_digest() for tr in spec.promotion for t in tr for o in t.calibration],
        "holdout": [o.observation_digest() for t in spec.holdout for o in t.calibration],
    }


def panel_protocol_digest(specs: list[LineageSpec]) -> str:
    payload = []
    for s in specs:
        d = lineage_digests(s)
        probes = [[p.probe_id, list(map(list, p.x_rows)), list(p.y_values), p.tolerance] for tr in (*s.promotion, s.holdout) for t in tr for p in t.probes]
        payload.append([s.lineage_id, d["promotion"], d["holdout"], hashlib.sha256(json.dumps(probes).encode()).hexdigest()])
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def assert_lineage_neutral_and_split(spec: LineageSpec) -> None:
    """Neutral public IDs + strict monotonic step_index + strict 3-way split disjointness."""
    explore = [o for gen in spec.explore for o in gen]
    steps = [int(o.step_index) for o in explore]
    if steps != list(range(len(steps))):
        raise U3ProtocolError(f"non-monotonic explore step_index in {spec.lineage_id}: {steps}")
    promo = [o for tr in spec.promotion for t in tr for o in t.calibration]
    hold = [o for t in spec.holdout for o in t.calibration]
    for o in (*explore, *promo, *hold):
        if not o.domain.startswith("dom_"):
            raise U3ProtocolError(f"non-neutral domain {o.domain}")
        blob = json.dumps(o.to_dict(), sort_keys=True)
        for tok in U3_CANARY_FORBIDDEN_STRINGS:
            if tok in blob:
                raise U3ProtocolError(f"canary token {tok!r} in public observation {o.evidence_id}")
    dom = lambda os_: {o.domain for o in os_}  # noqa: E731
    eids = lambda os_: {o.evidence_id for o in os_}  # noqa: E731
    digs = lambda os_: {o.observation_digest() for o in os_}  # noqa: E731
    for a, b in ((explore, promo), (explore, hold), (promo, hold)):
        if dom(a) & dom(b) or eids(a) & eids(b) or digs(a) & digs(b):
            raise U3ProtocolError(f"3-way split overlap in lineage {spec.lineage_id}")
    if any(d in spec.oracle.domains for d in dom(promo) | dom(hold)):
        raise U3ProtocolError("active-query oracle can reach a panel domain")


def mutate_holdout_labels(spec: LineageSpec, *, scale: float = 3.0) -> LineageSpec:
    """`G5-C` negative control: scramble sealed holdout labels (calibration y and probe truth)."""
    new_hold = []
    for t in spec.holdout:
        cal = tuple(replace(o, y_values=tuple(round(-scale * v + 1.0, 8) for v in o.y_values)) for o in t.calibration)
        probes = tuple(replace(p, y_values=tuple(round(-scale * v + 1.0, 8) for v in p.y_values)) for p in t.probes)
        new_hold.append(replace(t, calibration=cal, probes=probes))
    return replace(spec, holdout=new_hold)


# ============================================================================
# 3. Engines, panel utility, gates
# ============================================================================


def make_engine(policy: LearnedRevisionPolicy, *, oracle: Any, external_proposer: Any, concept_proposal_mode: str,
                max_active_queries: int) -> PolicyGuidedRevisionEngine:
    base = DialecticalRevisionEngine(
        arm="FullHegel",
        use_blanket=True,
        epistemic_scoring_mode=r24.UNIFIED_NLL_MDL,
        active_disambiguation_mode="predictive_underdetermination",
        max_active_queries=int(max_active_queries),
        active_query_points_per_call=int(U3_BUDGET_VECTOR["active_query_points_per_call"]),
        active_query_oracle=oracle,
        external_proposer=external_proposer,
        concept_proposal_mode=concept_proposal_mode,
        public_noise_scale_ratio=r24.U24_PUBLIC_NOISE_SCALE_RATIO,
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
        retrospective_relifting_enabled=True,
    )
    return PolicyGuidedRevisionEngine(base, mode="learned", learned_policy=policy)


def _receipt_count(th: GlobalTheoryState, kind: str) -> int:
    return int(th.verification_receipts.counts().get(kind, 0))


def panel_utility(theory: GlobalTheoryState, policy: LearnedRevisionPolicy, tasks: list[PanelTask]) -> dict[str, Any]:
    """Identical instance calibration on write-isolated clones (no proposer, no oracle, zero writeback)."""
    losses: list[float] = []
    per_task: dict[str, float] = {}
    cost = 0
    for t in tasks:
        th = theory.clone()
        before = _receipt_count(th, "explain_obligation")
        eng = make_engine(policy, oracle=None, external_proposer=None, concept_proposal_mode="open_dialectical", max_active_queries=0)
        abstained = False
        try:
            for o in t.calibration:
                eng.hegel_step(th, o)
        except Exception:  # noqa: BLE001 - abstention: any calibration failure scores the maximal loss
            abstained = True
        cost += _receipt_count(th, "explain_obligation") - before
        for pr in t.probes:
            loss = 10.0 if abstained else float(u2r._score_probe_at_snapshot(th, pr)["normalized_loss"])
            losses.append(loss)
            per_task[pr.probe_id] = round(loss, 6)
    y = 1.0 - (float(np.mean(losses)) / 10.0 if losses else 1.0)
    return {"utility": round(y, 6), "per_task_loss": per_task, "verification_cost": int(cost)}


def theory_mdl(th: GlobalTheoryState) -> float:
    fn = getattr(th, "canonical_graph_mdl_bits", None)
    return float(fn()) if callable(fn) else float(th.total_mdl_bits())


def integrity_gate(th: GlobalTheoryState) -> dict[str, Any]:
    audit = r24.stale_dependency_audit(th)
    retained = all(
        str(obl.epistemic_status) in {"explained", "reinterpreted"} for obl in th.obligations.values() if obl.ever_validated
    )
    return {"passed": bool(audit["graph_integrity_ok"] and audit["stale_dependency_count"] == 0 and retained),
            "historical_retention_ok": retained, **audit}


# ============================================================================
# 4. One Lineage x Arm stream (strictly sequential S_0 -> ... -> S_G)
# ============================================================================


@dataclass
class StreamContext:
    transport: str = "zero_token"  # zero_token | mock | live
    protocol: dict[str, Any] | None = None
    out_dir: Path | None = None


def _domain_concepts(th: GlobalTheoryState, domain: str) -> set[str]:
    return set(r24._domain_concept_versions(th, domain))


def _step_record(
    gen: int,
    obs: WorldObservation,
    rep: Any,
    pre_concepts: set[str],
    th: GlobalTheoryState,
    *,
    conflict_kind: str = "",
    u3_state_features: list[float] | None = None,
    verifier_calls: int = 0,
) -> dict[str, Any]:
    final_rmse = float(rep.final_rmse) if math.isfinite(rep.final_rmse) else None
    post_concepts = set(th.active_concept_index())
    rec: dict[str, Any] = {
        "generation_index": gen,
        "evidence_id": obs.evidence_id,
        "step_index": int(obs.step_index),
        "domain": obs.domain,
        "tolerance": float(obs.tolerance),
        "conflict_kind": str(conflict_kind),
        "active_concept_count": len(pre_concepts),
        "verifier_calls": int(verifier_calls),
        "chosen_action": rep.chosen_action,
        "requested_operation": getattr(rep, "requested_operation", None),
        "effective_operation": getattr(rep, "effective_operation", None) or rep.chosen_action,
        "candidate_scores": {k: round(float(v), 6) for k, v in dict(rep.candidate_scores).items()},
        "active_queries_issued": int(getattr(rep, "active_queries_issued", 0) or 0),
        "queries_used": int(getattr(rep, "queries_used", 0) or 0),
        "pre_disagreement": round(float(getattr(rep, "pre_disagreement", 0.0) or 0.0), 6),
        "post_disagreement": round(float(getattr(rep, "post_disagreement", 0.0) or 0.0), 6),
        "contradiction_resolved": bool(rep.contradiction_resolved),
        "step_validated": bool(rep.contradiction_resolved and final_rmse is not None and final_rmse <= float(obs.tolerance) + 1e-9),
        "minted_concept_ids": sorted(post_concepts - pre_concepts),
        "used_concept_ids": sorted(_domain_concepts(th, obs.domain)),
        "epistemic_debt": json.loads(json.dumps(list(getattr(rep, "epistemic_debt", None) or []), default=str)),
        "initial_rmse": round(float(rep.initial_rmse), 6) if math.isfinite(rep.initial_rmse) else None,
        "final_rmse": round(final_rmse, 6) if final_rmse is not None else None,
    }
    if u3_state_features is not None:
        rec["u3_state_features"] = list(u3_state_features)
    return rec


def _trajectory_groups(lineage_id: str, arm: str, trajectory: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Single chronological public explore trajectory per lineage stream so cross-generational delayed reuse is credited."""
    if not trajectory:
        return []
    return [{"trajectory_id": f"{lineage_id}__{arm}", "split": "public", "steps": list(trajectory)}]


def _concepts_by_generation(th: GlobalTheoryState) -> dict[str, dict[str, Any]]:
    return {
        cid: {"version": int(c.version), "body_ir": c.body_ir, "introduced_generation": TrackA.concept_introduced_generation(c),
              "deps": dict(c.dependency_concept_versions)}
        for cid, c in sorted(th.active_concept_index().items())
    }


def _make_explore_proposer(ctx: StreamContext, lineage_id: str, arm: str, gen: int) -> Any:
    if ctx.transport == "zero_token":
        return None
    return U3JournaledProposer(ctx, f"{lineage_id}__{arm}__g{gen}")


def run_generation_explore(state: GlobalTheoryState, policy: LearnedRevisionPolicy, spec: LineageSpec, gen: int,
                           ctx: StreamContext, arm: str, observations: list[WorldObservation] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    proposer = _make_explore_proposer(ctx, spec.lineage_id, arm, gen)
    eng = make_engine(
        policy,
        oracle=spec.oracle,
        external_proposer=proposer,
        concept_proposal_mode="deterministic_grammar" if ctx.transport == "zero_token" else "open_dialectical",
        max_active_queries=int(U3_BUDGET_VECTOR["max_active_queries_per_step"]),
    )
    records: list[dict[str, Any]] = []
    before = _receipt_count(state, "explain_obligation")
    status = "completed"
    for obs in (spec.explore[gen] if observations is None else observations):
        pre_concepts = set(state.active_concept_index())
        pred_pre = state.predict_observation_detailed(obs)
        diag_pre = ContradictionEngine.diagnose(state, obs, prediction=pred_pre)
        blanket_pre = DynamicRevisionBlanket.discover_blanket(
            state, obs, explanation_path=diag_pre.explanation_path, diagnosis=diag_pre,
        )
        u3_feats = [
            round(float(v), 6)
            for v in extract_policy_state_features(
                state, obs, diag_pre, blanket_pre, feature_names=U3_POLICY_FEATURE_NAMES,
            )
        ]
        step_before = _receipt_count(state, "explain_obligation")
        try:
            rep = eng.hegel_step(state, obs)
        except InfraExecutionPausedError as exc:
            status = f"paused:{exc}"
            break
        records.append(
            _step_record(
                gen,
                obs,
                rep,
                pre_concepts,
                state,
                conflict_kind=diag_pre.conflict_kind,
                u3_state_features=u3_feats,
                verifier_calls=_receipt_count(state, "explain_obligation") - step_before,
            )
        )
    ledger = u2r._u2_cost_ledger([r.to_dict() for r in proposer.call_receipts]) if proposer is not None else u2r._u2_cost_ledger([])
    return records, {"status": status, "verification_cost": _receipt_count(state, "explain_obligation") - before, "call_ledger": ledger}


def run_arm_stream(spec: LineageSpec, arm: str, ctx: StreamContext | None = None) -> dict[str, Any]:
    """Execute ONE isolated `Lineage x Arm` stream; returns checkpoints (in memory), trajectory, gates, costs."""
    TrackA.require()
    ctx = ctx or StreamContext()
    flags = U3_ARM_FLAGS[arm]
    h0 = TrackA.new_state(spec.lineage_id, 0)
    pi0 = TrackA.initial_policy()
    h_inc, pi_inc = h0.clone(), pi0
    states: list[tuple[GlobalTheoryState, LearnedRevisionPolicy]] = [(h_inc.clone(), pi_inc)]
    trajectory: list[dict[str, Any]] = []
    gates: list[dict[str, Any]] = []
    costs: list[dict[str, Any]] = []
    status = "completed"
    for g in range(spec.generations):
        h_start = TrackA.set_generation(h_inc.clone() if flags["structure_evolution"] else h0.clone(), g)
        records, cost = run_generation_explore(h_start, pi_inc, spec, g, ctx, arm)
        trajectory.extend(records)
        costs.append({"generation_index": g, **cost})
        if not cost["status"].startswith("completed"):
            status = cost["status"]
            break
        gate: dict[str, Any] = {"generation_index": g}
        # --- H promotion (separate gate) ---
        if flags["structure_evolution"]:
            integ = integrity_gate(h_start)
            u_c = panel_utility(h_start, pi_inc, spec.promotion[g])
            u_i = panel_utility(h_inc, pi_inc, spec.promotion[g])
            consolidate = u_c["utility"] >= u_i["utility"] - PROMOTION_EPS and theory_mdl(h_start) < theory_mdl(h_inc)
            promote_h = integ["passed"] and (u_c["utility"] - u_i["utility"] > PROMOTION_DELTA or consolidate)
            h_next = h_start if promote_h else TrackA.retain_with_new_evidence(h_inc, spec.explore[g], [cost])
            gate["H"] = {"promoted": bool(promote_h), "integrity": integ["passed"], "u_candidate": u_c["utility"],
                         "u_incumbent": u_i["utility"], "consolidation": bool(consolidate)}
        else:
            h_next = h0.clone()
            gate["H"] = {"promoted": False, "frozen": True}
        # --- pi promotion (separate gate, evaluated on the already-decided H_{g+1}) ---
        if flags["policy_evolution"]:
            pi_cand = TrackA.update_policy(pi_inc, _trajectory_groups(spec.lineage_id, arm, trajectory))
            p_c = panel_utility(h_next, pi_cand, spec.promotion[g])
            p_i = panel_utility(h_next, pi_inc, spec.promotion[g])
            cheaper = p_c["utility"] >= p_i["utility"] - PROMOTION_EPS and p_c["verification_cost"] < p_i["verification_cost"]
            promote_pi = p_c["utility"] - p_i["utility"] > PROMOTION_DELTA or cheaper
            pi_next = pi_cand if promote_pi else pi_inc
            gate["pi"] = {"promoted": bool(promote_pi), "u_candidate": p_c["utility"], "u_incumbent": p_i["utility"],
                          "cost_candidate": p_c["verification_cost"], "cost_incumbent": p_i["verification_cost"],
                          "candidate_digest": TrackA.policy_digest(pi_cand)[:16]}
        else:
            pi_next = pi_inc
            gate["pi"] = {"promoted": False, "frozen": True}
        h_inc, pi_inc = TrackA.set_generation(h_next, g + 1), pi_next
        gate["checkpoint_digest"] = TrackA.checkpoint_digest(h_inc, pi_inc)
        gates.append(gate)
        states.append((h_inc.clone(), pi_inc))
    traj_digest = hashlib.sha256(json.dumps([trajectory, gates], sort_keys=True, default=str).encode()).hexdigest()
    return {"lineage_id": spec.lineage_id, "arm": arm, "status": status, "states": states, "trajectory": trajectory,
            "gates": gates, "costs": costs, "trajectory_digest": traj_digest}


def evaluate_stream(spec: LineageSpec, stream: dict[str, Any]) -> dict[str, Any]:
    """Post-hoc sealed holdout evaluation of every frozen checkpoint `S_0..S_G` + fixed-denominator progress."""
    ref_ids = spec.explore_evidence_ids()
    curve, progress = [], []
    for g, (th, pi) in enumerate(stream["states"]):
        curve.append(panel_utility(th, pi, spec.holdout)["utility"])
        progress.append({"generation_index": g, **TrackA.epistemic_progress(th, ref_ids)})
    states = stream["states"]
    retro = [TrackA.delta_r_retro(states[g][0], states[g + 1][0], ref_ids) for g in range(len(states) - 1)]
    final_th = states[-1][0]
    return {
        "holdout_curve": curve,
        "Y_terminal": curve[-1],
        "epistemic_progress": progress,
        "delta_r_retro": retro,
        "final_concepts": _concepts_by_generation(final_th),
        "integrity_terminal": integrity_gate(final_th),
    }


# ============================================================================
# 5. Counterfactuals
# ============================================================================


def one_shot_batch(spec: LineageSpec) -> dict[str, Any]:
    """Identical accumulated public data in ONE generation from `S_0` (arm-11 engine, no promotions)."""
    th = TrackA.new_state(spec.lineage_id, 0)
    pi0 = TrackA.initial_policy()
    all_obs = [o for gen in spec.explore for o in gen]
    records, cost = run_generation_explore(th, pi0, spec, 0, StreamContext(), "one_shot", observations=all_obs)
    return {"Y_terminal": panel_utility(th, pi0, spec.holdout)["utility"], "verification_cost": cost["verification_cost"],
            "n_observations": len(all_obs), "final_concepts": _concepts_by_generation(th)}


def concept_withdrawal(spec: LineageSpec, stream: dict[str, Any]) -> dict[str, Any]:
    """Withdraw the earliest-introduced active concept from `S_G`: mechanical freeze AND fair-budget re-discovery."""
    states = stream["states"]
    h_final, pi_final = states[-1]
    concepts = _concepts_by_generation(h_final)
    if not concepts:
        return {"applicable": False, "reason": "no active concepts at S_G"}
    target = min(concepts, key=lambda c: (concepts[c]["introduced_generation"], c))
    y_with_full = panel_utility(h_final, pi_final, spec.holdout)["utility"]
    prior_final = h_final.export_generation_prior(promote_concepts=True, promote_wormholes=False)
    y_with = panel_utility(prior_final, pi_final, spec.holdout)["utility"]
    frozen = TrackA.clone_without_concepts(prior_final, [target], allow_rediscovery=False)
    y_frozen = panel_utility(frozen, pi_final, spec.holdout)["utility"]
    h_prev, pi_prev = states[-2]
    prior_prev = h_prev.export_generation_prior(promote_concepts=True, promote_wormholes=False)
    redisc = (
        TrackA.clone_without_concepts(prior_prev, [target], allow_rediscovery=True)
        if target in _concepts_by_generation(prior_prev)
        else prior_prev.clone()
    )
    records, cost = run_generation_explore(redisc, pi_prev, spec, spec.generations - 1, StreamContext(), "withdrawal")
    y_redisc = panel_utility(redisc, pi_prev, spec.holdout)["utility"]
    return {"applicable": True, "withdrawn_concept": target, "introduced_generation": concepts[target]["introduced_generation"],
            "Y_with": y_with, "Y_with_full_state": y_with_full, "Y_without_mechanical": y_frozen, "Y_without_rediscovery": y_redisc,
            "rediscovery_verification_cost": cost["verification_cost"],
            "rediscovered_concepts": sorted(_concepts_by_generation(redisc))}


def policy_action_divergence(stream_a: dict[str, Any], stream_b: dict[str, Any]) -> dict[str, Any]:
    """`G5-B`: steps (generation >= 1) where the evolved pi changed executed actions, queries, or verification cost."""
    a = {(r["generation_index"], r["evidence_id"]): r for r in stream_a.get("trajectory", ()) if r["generation_index"] >= 1}
    b = {(r["generation_index"], r["evidence_id"]): r for r in stream_b.get("trajectory", ()) if r["generation_index"] >= 1}
    keys = sorted(set(a) & set(b))
    act = sum(1 for k in keys if a[k]["chosen_action"] != b[k]["chosen_action"])
    qry = sum(1 for k in keys if a[k]["queries_used"] != b[k]["queries_used"])
    cost_a = sum(int(c.get("verification_cost", 0)) for c in stream_a.get("costs", ()) if int(c.get("generation_index", 0)) >= 1)
    cost_b = sum(int(c.get("verification_cost", 0)) for c in stream_b.get("costs", ()) if int(c.get("generation_index", 0)) >= 1)
    pi_promoted = sum(1 for gte in stream_b.get("gates", ()) if gte["pi"].get("promoted"))
    return {
        "n_steps": len(keys),
        "action_changes": act,
        "query_changes": qry,
        "verification_cost_delta": int(cost_b - cost_a),
        "pi_promotions": pi_promoted,
    }


# ============================================================================
# 6. Statistics
# ============================================================================


def _paired(deltas: list[float]) -> dict[str, Any]:
    return {
        "n_lineages": len(deltas),
        "mean": round(float(np.mean(deltas)), 6) if deltas else None,
        "bootstrap": paired_bootstrap_ci(deltas) if deltas else None,
        "sign_test": exact_sign_test_two_sided(deltas) if deltas else None,
        "wilcoxon": exact_wilcoxon_signed_rank(deltas) if deltas else None,
    }


def factorial_inference(y: dict[str, dict[str, float]]) -> dict[str, Any]:
    """`y[lineage][arm]` -> primary interaction + secondary paired contrasts (unit = lineage)."""
    lids = sorted(lid for lid, row in y.items() if all(a in row for a in U3_ARMS))

    def col(a: str) -> list[float]:
        return [y[lid][a] for lid in lids]

    y00, y10, y01, y11 = (col(a) for a in U3_ARMS)
    inter = [a - b - c + d for a, b, c, d in zip(y11, y10, y01, y00)]
    sec = {
        "11_minus_00": [a - b for a, b in zip(y11, y00)],
        "11_minus_10": [a - b for a, b in zip(y11, y10)],
        "11_minus_01": [a - b for a, b in zip(y11, y01)],
        "10_minus_00": [a - b for a, b in zip(y10, y00)],
        "01_minus_00": [a - b for a, b in zip(y01, y00)],
    }
    return {
        "lineages": lids,
        "arm_means": {a: round(float(np.mean(col(a))), 6) if lids else None for a in U3_ARMS},
        "primary_interaction": {"estimand": "mean_l (Y11 - Y10 - Y01 + Y00) at S_G", "per_lineage": [round(v, 6) for v in inter], **_paired(inter)},
        "secondary": {k: {"per_lineage": [round(v, 6) for v in d], **_paired(d)} for k, d in sec.items()},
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
        h.update(rel.encode())
        h.update((_REPO_ROOT / rel).read_bytes())
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_protocol_manifest(specs: list[LineageSpec], *, suite: str, transport: str, model: str, reasoning_effort: str,
                            workers: int) -> dict[str, Any]:
    return {
        "design": "U3_recursive_coevolution_2x2",
        "suite": suite,
        "transport_mode": transport,
        "git_commit": git_commit(),
        "source_code_digest": source_code_digest(),
        "prompt_schema_digest": compute_prompt_schema_digest(allow_concept_invention=True, dialectical_context=True, generation_context=True),
        "model": model,
        "reasoning_effort": reasoning_effort,
        "timeout_seconds": U3_TIMEOUT_SECONDS,
        "budget_vector": U3_BUDGET_VECTOR,
        "parameter_gauge_version": PARAMETER_GAUGE_VERSION,
        "panel_protocol_digest": panel_protocol_digest(specs),
        "lineage_ids": [s.lineage_id for s in specs],
        "generations": sorted({s.generations for s in specs}),
        "arms": list(U3_ARMS),
        "workers": int(workers),
    }


SCIENTIFIC_MANIFEST_KEYS: tuple[str, ...] = (
    "design", "suite", "transport_mode", "source_code_digest", "prompt_schema_digest", "model", "reasoning_effort",
    "timeout_seconds", "budget_vector", "parameter_gauge_version", "panel_protocol_digest", "lineage_ids", "generations", "arms",
)


def assert_writable_output_dir(out_dir: Path) -> None:
    out = Path(out_dir).resolve()
    ev = (_REPO_ROOT / "docs" / "evidence").resolve()
    try:
        rel = out.relative_to(ev)
    except ValueError:
        return
    if rel.parts and rel.parts[0].startswith(SEALED_EVIDENCE_PREFIXES):
        raise U3ProtocolError(f"Refusing to write into sealed evidence directory {out}")
    r24.assert_not_sealed_output_dir(out)


def _summarize_stream(spec: LineageSpec, stream: dict[str, Any], ev: dict[str, Any]) -> dict[str, Any]:
    return {
        "lineage_id": spec.lineage_id,
        "arm": stream["arm"],
        "status": stream["status"],
        "trajectory_digest": stream["trajectory_digest"],
        "holdout_curve": ev["holdout_curve"],
        "Y_terminal": ev["Y_terminal"],
        "epistemic_progress": ev["epistemic_progress"],
        "delta_r_retro": ev["delta_r_retro"],
        "gates": stream["gates"],
        "costs": stream["costs"],
        "final_concepts": ev["final_concepts"],
        "integrity_terminal": {k: ev["integrity_terminal"][k] for k in ("passed", "historical_retention_ok", "stale_dependency_count")},
        "n_steps": len(stream["trajectory"]),
        "actions": [r["chosen_action"] for r in stream["trajectory"]],
    }


def _zero_token_job(job: tuple[str, int, str, int | None]) -> dict[str, Any]:
    suite, idx, arm, generations = job
    spec = build_lineage(suite, idx, generations=generations)
    stream = run_arm_stream(spec, arm)
    ev = evaluate_stream(spec, stream)
    row = _summarize_stream(spec, stream, ev)
    row["trajectory"] = stream["trajectory"]
    if arm == "11_UnifiedCoEvolution":
        row["withdrawal"] = concept_withdrawal(spec, stream)
    return row


def _one_shot_job(job: tuple[str, int, int | None]) -> dict[str, Any]:
    suite, idx, generations = job
    spec = build_lineage(suite, idx, generations=generations)
    return {"lineage_id": spec.lineage_id, **one_shot_batch(spec)}


def _negative_control_job(job: tuple[str, int, str, int | None]) -> dict[str, Any]:
    """`G5-C`: the same stream with scrambled sealed holdout labels (compared to the main stream's digest)."""
    suite, idx, arm, generations = job
    mutated = mutate_holdout_labels(build_lineage(suite, idx, generations=generations))
    b = run_arm_stream(mutated, arm)
    yb = panel_utility(b["states"][-1][0], b["states"][-1][1], mutated.holdout)["utility"]
    return {"lineage_id": mutated.lineage_id, "arm": arm, "trajectory_digest_mutated": b["trajectory_digest"],
            "holdout_utility_mutated": yb}


def _zero_token_dispatch(job: tuple[str, ...]) -> dict[str, Any]:
    kind, rest = job[0], job[1:]
    if kind == "stream":
        return {"kind": kind, **_zero_token_job(rest)}  # type: ignore[arg-type]
    if kind == "one_shot":
        return {"kind": kind, **_one_shot_job(rest)}  # type: ignore[arg-type]
    if kind == "negative_control":
        return {"kind": kind, **_negative_control_job(rest)}  # type: ignore[arg-type]
    raise ValueError(kind)


def render_zero_token_markdown(summary: dict[str, Any]) -> str:
    fi = summary["factorial"]
    pi_ = fi["primary_interaction"]
    lines = [
        "# Stage U3.0-U3.1 Zero-Token Recursive Co-Evolution (2x2 factorial, unit = lineage)",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`; paid LLM calls: `0`",
        f"- **Lineages**: `{len(fi['lineages'])}` (`{', '.join(fi['lineages'])}`), generations `{summary['manifest']['generations']}`",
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
        f"(95% CI `[{bs.get('ci95_low')}, {bs.get('ci95_high')}]`, sign p `{(pi_['sign_test'] or {}).get('p_value_two_sided')}`, "
        f"Wilcoxon p `{(pi_['wilcoxon'] or {}).get('p_value_two_sided')}`, N = `{pi_['n_lineages']}`)",
        "",
        "## Secondary contrasts",
        "",
    ]
    for k, v in fi["secondary"].items():
        b = v["bootstrap"] or {}
        lines.append(f"- `{k}`: mean `{v['mean']}` (95% CI `[{b.get('ci95_low')}, {b.get('ci95_high')}]`), per-lineage `{v['per_lineage']}`")
    lines += ["", "## Counterfactuals & causal checks", ""]
    lines.append(f"- **One-Shot Batch** (same public data, single generation): `{summary['one_shot']}`")
    lines.append(f"- **Cross-Gen Concept Withdrawal** (arm 11): `{summary['withdrawal']}`")
    lines.append(f"- **G5-B** (pi changes executed actions/queries, 01 vs 00): `{summary['g5b_policy_divergence']}`")
    lines.append(f"- **G5-C** (holdout label mutation): `{summary['g5c_negative_control']}`")
    lines.append(f"- **Promotions**: `{summary['promotion_counts']}`")
    lines.append(f"- **Terminal integrity**: `{summary['integrity_terminal']}`")
    return "\n".join(lines) + "\n"


def run_zero_token(out_dir: Path, *, suite: str = "zero_token", n_lineages: int | None = None,
                   generations: int | None = None, workers: int = 32) -> dict[str, Any]:
    TrackA.require()
    assert_writable_output_dir(out_dir)
    specs = build_suite(suite, n_lineages, generations=generations)
    manifest = build_protocol_manifest(specs, suite=suite, transport="zero_token", model="none", reasoning_effort="none", workers=workers)
    idx = {s.lineage_id: i for i, s in enumerate(build_suite(suite, generations=generations))}
    schedule = balanced_arm_schedule([s.lineage_id for s in specs])
    nc_arm = "11_UnifiedCoEvolution"
    jobs: list[tuple[Any, ...]] = [("negative_control", suite, idx[specs[0].lineage_id], nc_arm, generations)]
    jobs += [("stream", suite, idx[lid], arm, generations) for lid, arm in schedule]
    jobs += [("one_shot", suite, idx[s.lineage_id], generations) for s in specs]
    out_rows = run_process_trials(_zero_token_dispatch, jobs, max(1, min(int(workers), len(jobs))))
    rows = [r for r in out_rows if r["kind"] == "stream"]
    one_shot = [r for r in out_rows if r["kind"] == "one_shot"]
    neg_m = next(r for r in out_rows if r["kind"] == "negative_control")
    ref = next(r for r in rows if r["lineage_id"] == neg_m["lineage_id"] and r["arm"] == nc_arm)
    neg = {"lineage_id": neg_m["lineage_id"], "arm": nc_arm, "trajectory_digest_true": ref["trajectory_digest"],
           "trajectory_digest_mutated": neg_m["trajectory_digest_mutated"],
           "byte_identical": ref["trajectory_digest"] == neg_m["trajectory_digest_mutated"],
           "holdout_utility_true": ref["Y_terminal"], "holdout_utility_mutated": neg_m["holdout_utility_mutated"]}

    y = {s.lineage_id: {} for s in specs}
    for r in rows:
        y[r["lineage_id"]][r["arm"]] = r["Y_terminal"]
    by = {(r["lineage_id"], r["arm"]): r for r in rows}
    g5b = {}
    for s in specs:
        d01 = policy_action_divergence(by[(s.lineage_id, "00_Frozen")], by[(s.lineage_id, "01_PolicyEvolution")])
        d11 = policy_action_divergence(by[(s.lineage_id, "10_StructureEvolution")], by[(s.lineage_id, "11_UnifiedCoEvolution")])
        g5b[s.lineage_id] = {**d01, "01_vs_00": d01, "11_vs_10": d11}
    curves = {a: [round(float(np.mean([by[(s.lineage_id, a)]["holdout_curve"][g] for s in specs])), 6)
                  for g in range(len(by[(specs[0].lineage_id, a)]["holdout_curve"]))] for a in U3_ARMS}
    summary = {
        "schema_version": "u3_zero_token_recursive_coevolution_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "live_llm_calls": 0,
        "manifest": manifest,
        "track_a_status": TrackA.status(),
        "factorial": factorial_inference(y),
        "curves": curves,
        "one_shot": {r["lineage_id"]: {"Y_one_shot": r["Y_terminal"], "Y_11_terminal": y[r["lineage_id"]]["11_UnifiedCoEvolution"],
                                       "verification_cost": r["verification_cost"]} for r in one_shot},
        "withdrawal": {r["lineage_id"]: r["withdrawal"] for r in rows if r["arm"] == "11_UnifiedCoEvolution"},
        "g5b_policy_divergence": g5b,
        "g5c_negative_control": neg,
        "promotion_counts": {a: {"H": sum(1 for r in rows if r["arm"] == a for gte in r["gates"] if gte["H"].get("promoted")),
                                 "pi": sum(1 for r in rows if r["arm"] == a for gte in r["gates"] if gte["pi"].get("promoted"))} for a in U3_ARMS},
        "integrity_terminal": {a: sum(1 for r in rows if r["arm"] == a and r["integrity_terminal"]["passed"]) for a in U3_ARMS},
        "streams": [{k: v for k, v in r.items() if k != "trajectory"} for r in sorted(rows, key=lambda r: (r["lineage_id"], r["arm"]))],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "u3_zero_token_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    (out_dir / "u3_zero_token_trajectories.jsonl").write_text(
        "".join(json.dumps({"lineage_id": r["lineage_id"], "arm": r["arm"], "trajectory": r["trajectory"]}, sort_keys=True, default=str) + "\n"
                for r in sorted(rows, key=lambda r: (r["lineage_id"], r["arm"]))), encoding="utf-8")
    (out_dir / "u3_zero_token_report.md").write_text(render_zero_token_markdown(summary), encoding="utf-8")
    write_sha256sums(out_dir)
    return summary


# ============================================================================
# 8. mock_32cli / live_32cli (journaled, resumable, Scope-1 v2 conserved)
# ============================================================================


@contextmanager
def _generation_schema_for_recovery() -> Iterator[None]:
    """Crash recovery in `U2EpisodeJournal` validates saved responses against the U3 schema (with `compound_group_id`)."""
    original = u2r.build_patch_output_json_schema

    def _u3_schema(allowed_operations: Any, *, allow_concept_invention: bool = False) -> dict[str, Any]:
        return original(allowed_operations, allow_concept_invention=allow_concept_invention, generation_context=True)

    u2r.build_patch_output_json_schema = _u3_schema
    try:
        yield
    finally:
        u2r.build_patch_output_json_schema = original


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
    """Journaled proposer for one `Lineage x Arm x Generation` explore stream with the U3 generation context."""

    def __init__(self, ctx: StreamContext, key: str) -> None:
        assert ctx.protocol is not None and ctx.out_dir is not None
        protocol = ctx.protocol
        self.journal = u2r.U2EpisodeJournal(ctx.out_dir, key)
        self.budget_exhaustion = None
        self._intent = None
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
            timeout_seconds=U3_TIMEOUT_SECONDS,
            use_bwrap_isolation=True,
            pause_on_infra_failure=True,
            max_patches=u2r.U2_MAX_PATCHES,
            max_retries=u2r.U2_MAX_RETRIES,
            mock_response_fn=self._dispatch_mock if is_mock else None,
            prior_call_receipts=prior,
            canary_forbidden_strings=U3_CANARY_FORBIDDEN_STRINGS,
            generation_context=True,
        )


_CLI_POOL_EXECUTOR = ProcessPoolExecutor


def _cli_job(job: tuple[str, int, str, dict[str, Any], str, int | None]) -> dict[str, Any]:
    try:
        suite, idx, arm, protocol, out_dir, generations = job
        spec = build_lineage(suite, idx, generations=generations)
        key = f"{spec.lineage_id}__{arm}"
        ckpt = Path(out_dir) / "checkpoints" / f"{key}.json"
        if ckpt.exists():
            saved = read_json_checkpoint(ckpt)
            if saved.get("status") == "completed":
                return saved["result_data"]
        ctx = StreamContext(transport=protocol["transport_mode"], protocol=protocol, out_dir=Path(out_dir))
        stream = run_arm_stream(spec, arm, ctx)
        row: dict[str, Any] = {"lineage_id": spec.lineage_id, "arm": arm, "status": stream["status"], "costs": stream["costs"]}
        if stream["status"] == "completed":
            row.update(_summarize_stream(spec, stream, evaluate_stream(spec, stream)))
        write_json_checkpoint(ckpt, {"status": row["status"], "result_data": row}, base=ckpt, allow_nan=False)
        return row
    finally:
        shutdown_prediction_workers()


def _run_u3_dynamic_cli_pool(
    jobs: list[tuple[str, int, str, dict[str, Any], str, int | None]],
    workers: int,
) -> list[dict[str, Any]]:
    """Run up to `workers` (32) true concurrent CLI streams with dynamic work-stealing (NO 16-core cap)."""
    results: list[dict[str, Any] | None] = [None] * len(jobs)
    pending_indices: list[int] = []
    pending_jobs: list[tuple[str, int, str, dict[str, Any], str, int | None]] = []
    for pos, job in enumerate(jobs):
        suite, idx, arm, _protocol, out_dir, _gens = job
        lid = f"{U3_SUITES[suite]['prefix']}_{idx:02d}"
        ckpt = Path(out_dir) / "checkpoints" / f"{lid}__{arm}.json"
        if ckpt.exists():
            saved = read_json_checkpoint(ckpt)
            if saved.get("status") == "completed":
                results[pos] = saved["result_data"]
                continue
        pending_indices.append(pos)
        pending_jobs.append(job)

    if pending_jobs:
        pool_size = max(1, min(int(workers), len(pending_jobs)))
        if pool_size == 1:
            for pos, job in zip(pending_indices, pending_jobs):
                results[pos] = _cli_job(job)
        else:
            shutdown_prediction_workers()
            mp_ctx = get_context("fork")
            with _CLI_POOL_EXECUTOR(
                max_workers=pool_size,
                mp_context=mp_ctx,
                initializer=r24._u24_init_io_worker,
            ) as ex:
                fut_map = {ex.submit(_cli_job, job): pos for pos, job in zip(pending_indices, pending_jobs)}
                for fut in as_completed(fut_map):
                    results[fut_map[fut]] = fut.result()

    return [r for r in results if r is not None]


def render_cli_markdown(summary: dict[str, Any]) -> str:
    fi = summary["factorial"]
    pi_ = fi["primary_interaction"]
    cost = summary["cost"]
    tot = cost["total"]
    uni = cost["unified_uncached_total_prompt_plus_4O"]
    lit = cost["literal_uncached_plus_4O"]
    lines = [
        f"# Stage U3 Parallel CLI Recursive Co-Evolution (`mode = {summary['protocol']['transport_mode']}`, `workers = {summary['protocol']['workers']}`)",
        "",
        f"- **Status**: `{summary['status']}` (`{summary['n_streams']}` streams, Call-UUID conservation = `{cost['conservation']['conserved']}`)",
        f"- **Model**: `{summary['protocol']['model']} @ {summary['protocol']['reasoning_effort']}`; suite `{summary['protocol']['suite']}`; generations `{summary['protocol']['generations']}`",
        f"- **Total Calls / Scope-1 v2**: `{tot['call_count']}` calls, Scope-1 v2 = `{tot['scope1_v2_display']}`",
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
        f"## Primary Interaction `I = Y11 - Y10 - Y01 + Y00` = **`{pi_['mean']}`** "
        f"(95% CI `[{bs.get('ci95_low')}, {bs.get('ci95_high')}]`, N = `{pi_['n_lineages']}`)",
        "",
    ]
    return "\n".join(lines) + "\n"


def run_cli_suite(*, out_dir: Path, transport: str, suite: str, n_lineages: int | None, generations: int | None = None,
                  workers: int, model: str, reasoning_effort: str, resume: bool) -> dict[str, Any]:
    TrackA.require()
    out_dir = Path(out_dir).resolve()
    assert_writable_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = build_suite(suite, n_lineages, generations=generations)
    manifest = build_protocol_manifest(specs, suite=suite, transport=transport, model=model, reasoning_effort=reasoning_effort, workers=workers)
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
    idx = {s.lineage_id: i for i, s in enumerate(build_suite(suite, generations=generations))}
    jobs = [(suite, idx[lid], arm, protocol, str(out_dir), generations) for lid, arm in balanced_arm_schedule([s.lineage_id for s in specs])]
    rows = _run_u3_dynamic_cli_pool(jobs, max(1, int(workers)))

    receipts: list[dict[str, Any]] = []
    ops = (*r24._LIVE_BASE_OPS, "InventOperator")
    for s in specs:
        for arm in U3_ARMS:
            for g in range(s.generations):
                journal = u2r.U2EpisodeJournal(out_dir, f"{s.lineage_id}__{arm}__g{g}")
                with _generation_schema_for_recovery():
                    calls = journal.saved_calls(ops, True)
                receipts.extend({**c, "lineage_id": s.lineage_id, "arm_label": arm, "generation_index": g} for c in calls)
    total = u2r._u2_cost_ledger(receipts)
    by_arm = {a: u2r._u2_cost_ledger(c for c in receipts if c["arm_label"] == a) for a in U3_ARMS}
    by_stream = [u2r._u2_cost_ledger(c for c in receipts if (c["lineage_id"], c["arm_label"]) == (r["lineage_id"], r["arm"])) for r in rows]
    conservation = cost_policy.assert_hierarchical_ledger_conservation(
        reference_arm_ledger=total, context_label="U3 CLI partition", named_partition_ledgers={"arms": by_arm.values(), "streams": by_stream},
    )
    done = [r for r in rows if r.get("status") == "completed"]
    y = {s.lineage_id: {} for s in specs}
    for r in done:
        y[r["lineage_id"]][r["arm"]] = r["Y_terminal"]
    unified_uncached_by_arm = {
        a: int(by_arm[a]["prompt_tokens"]) + 4 * int(by_arm[a]["completion_tokens"]) for a in U3_ARMS
    }
    literal_uncached_by_arm = {
        a: int(by_arm[a]["uncached_prompt_tokens"]) + 4 * int(by_arm[a]["completion_tokens"]) for a in U3_ARMS
    }
    summary = {
        "schema_version": "u3_cli_recursive_coevolution_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed" if len(done) == len(rows) else "paused",
        "protocol": protocol,
        "n_streams": len(rows),
        "factorial": factorial_inference(y),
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
            "conservation": conservation,
        },
        "streams": rows,
    }
    sum_path = out_dir / "u3_cli_summary.json"
    md_path = out_dir / "u3_cli_report.md"
    write_json_checkpoint(sum_path, summary, base=sum_path, indent=2, allow_nan=False)
    md_path.write_text(render_cli_markdown(summary), encoding="utf-8")
    (out_dir / "u3_cli_call_receipts.jsonl").write_text("".join(u2r._json_line(r) for r in receipts), encoding="utf-8")
    tracked = [sum_path, md_path, out_dir / "u3_cli_call_receipts.jsonl", *out_dir.joinpath("checkpoints").rglob("*.json"),
               *out_dir.joinpath("raw_events").rglob("*.jsonl")]
    (out_dir / "SHA256SUMS.txt").write_text(
        "".join(f"{sha256_bytes(p)}  {p.relative_to(out_dir).as_posix()}\n" for p in sorted(tracked) if p.is_file()), encoding="utf-8")
    return summary


# ============================================================================
# 9. CLI
# ============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage U3 multi-generation recursive co-evolution runner.")
    ap.add_argument("--mode", choices=("zero_token", "mock_32cli", "live_32cli"), required=True)
    ap.add_argument("--suite", choices=tuple(U3_SUITES), default=None)
    ap.add_argument("--lineages", type=int, default=None)
    ap.add_argument("--generations", type=int, default=None)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-paid-live", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode == "zero_token":
        out = (args.output_dir or DEFAULT_U3_ZERO_TOKEN_DIR).resolve()
        s = run_zero_token(out, suite=args.suite or "zero_token", n_lineages=args.lineages,
                           generations=args.generations, workers=args.workers)
        print(json.dumps({"mode": "zero_token", "output_dir": str(out), "arm_means": s["factorial"]["arm_means"],
                          "interaction": s["factorial"]["primary_interaction"]["mean"],
                          "g5c_byte_identical": s["g5c_negative_control"]["byte_identical"]}, indent=2))
        return
    transport = "mock" if args.mode == "mock_32cli" else "live"
    if transport == "live" and not args.allow_paid_live:
        raise SystemExit("live_32cli launches PAID LLM calls; re-run with --allow-paid-live once approved.")
    suite = args.suite or ("zero_token" if transport == "mock" else "dev_pilot")
    n = args.lineages if args.lineages is not None else (2 if transport == "mock" else None)
    out = (args.output_dir or (DEFAULT_U3_MOCK_DIR if transport == "mock" else None))
    if out is None:
        raise SystemExit("live_32cli requires --output-dir")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        s = run_cli_suite(out_dir=out, transport=transport, suite=suite, n_lineages=n, generations=args.generations,
                          workers=max(1, args.workers), model=args.model, reasoning_effort=args.reasoning_effort,
                          resume=bool(args.resume))
    finally:
        os.close(fd)
    print(json.dumps({"mode": args.mode, "status": s["status"], "output_dir": str(out), "n_streams": s["n_streams"],
                      "calls": s["cost"]["total"]["call_count"], "scope1_v2": s["cost"]["total"]["scope1_v2_display"],
                      "conserved": s["cost"]["conservation"]["conserved"], "arm_means": s["factorial"]["arm_means"]}, indent=2))


if __name__ == "__main__":
    main()
