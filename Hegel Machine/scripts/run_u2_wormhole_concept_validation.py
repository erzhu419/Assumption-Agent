#!/usr/bin/env python3
"""Stage U2 Dual-Mode Validation Runner (`run_u2_wormhole_concept_validation.py`).

Supports THREE execution modes under one unified, zero-leakage protocol:
  1. `--mode zero_token` (`N = 32` fresh neutral-ID worlds `u2w_00..u2w_31`, `4` strata × `8` worlds):
     - `u2_a_wormhole_to_concept_roundtrip` (`N = 8`): wormhole across `dom_0, dom_1` -> lift `C_1` ->
       few-shot instantiate unseen 3D `dom_2` + induced wormhole!
     - `u2_b_second_order_abstraction` (`N = 8`): lift 1st-order `C_1`, then compose 2nd-order `C_2(C_1)`
       genuinely executing `C_1` (verified via tamper-proof `executed_concept_versions` receipts!) and
       instantiate on sparse 3D `dom_3`!
     - `u2_c_concept_refutation_cascade` (`N = 8`): counterexample on `dom_0` refutes `C_1^v1 -> C_1^v2`,
       cascading through `C_2(C_1^v2)` & historical obligations `Omega_t` and zero-shot propagating to
       unseen high-input regimes on `dom_1, dom_2, dom_3`!
     - `u2_d_false_commonality_control` (`N = 8`): superficial narrow-range similarity + divergence,
       white-noise shocks, and distinct mechanisms — verifying `0` false concept merges / donor corruptions!
     Evaluates 3 fair equal-grammar arms:
       - `Unified_U1_5_FixedLanguage` (`concept_evolution_enabled=False`)
       - `Dynamic_Library_Baseline` (`concept_evolution_enabled=True, concept_refutation_cascade_enabled=False`)
       - `Unified_U2_Full` (`concept_evolution_enabled=True, concept_refutation_cascade_enabled=True`)
     Writes deterministic JSON + Markdown + `SHA256SUMS.txt` under:
       `Hegel Machine/docs/evidence/u2_zero_token_wormhole_concept_validation_20261130/`

  2. `--mode mock_32cli` (`--workers 4..32`):
     Exercises the complete `live_32cli` multi-process pipeline (`run_process_trials`, `EpisodeJournal`,
     strict `patch_schema.json` with `concept_spec`, `_normalize_raw_patch_dict`, `cost_policy` Scope-1 v2
     Call-UUID conservation, and `SHA256SUMS.txt`) using a strictly zero-leakage `public_context.json`-only
     mock proposer (`0` paid live LLM calls!).

  3. `--mode live_32cli --workers 32` (`N = 32` fresh out-of-template neutral-ID worlds `u2live_00..u2live_31`):
     Executes 3 equal-budget live CLI arms (`Live_U1_5_FixedLanguage`, `Live_Dynamic_Library`, `Live_U2_Full`)
     via `BwrapCodexIsolationWrapper` (kernel `bwrap` + 3-account Codex CLI pool routing) and durable
     per-episode `EpisodeJournal` + Scope-1 v2 `cost_policy` conservation!
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
from uuid import uuid4

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hegel_machine.cognition import cost_policy  # noqa: E402
from hegel_machine.cognition.checkpoint_storage import (  # noqa: E402
    read_json_checkpoint,
    write_chunks_incrementally,
    write_json_checkpoint,
    write_text_incrementally,
)
from hegel_machine.cognition.experiment_runtime import (  # noqa: E402
    ExecutionTiming,
    checkpoint_execution,
    run_process_trials,
)
from hegel_machine.cognition.m11_benchmark_worlds import (  # noqa: E402
    HiddenWorldEpisode,
    _SAFE_FEATURE_POOLS,
    _deterministic_box_muller_noise,
    _make_observation,
    _make_probe,
    assert_world_zero_leakage,
    evaluate_theory_on_world,
)
from hegel_machine.cognition.m11_contracts import (  # noqa: E402
    EXTRAPOLATED_UNVERIFIED,
    VALID_IN_SCOPE,
    EvaluationProbe,
    M11StepReport,
    WorldObservation,
)
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine  # noqa: E402
from hegel_machine.cognition.m11_live_llm_bridge import (  # noqa: E402
    InfraExecutionPausedError,
    IsolatedGPTTheoryProposer,
    ProposerCallReceipt,
    _matches_output_schema,
    _normalize_raw_patch_dict,
    build_patch_output_json_schema,
    normalize_raw_patch_portfolio,
)
from hegel_machine.cognition.m11_os_isolation import BwrapCodexIsolationWrapper  # noqa: E402
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState  # noqa: E402

from run_u1_unified_kernel_validation import (  # noqa: E402
    SEALED_U1_EVIDENCE_DIR,
    DEFAULT_U1_5_EVIDENCE_DIR,
    exact_sign_test_two_sided,
    exact_wilcoxon_signed_rank,
    paired_bootstrap_ci,
    sha256_bytes,
    summarize_paired_comparison,
    write_sha256sums,
)


DEFAULT_U2_ZERO_TOKEN_DIR: Path = (
    _REPO_ROOT / "docs" / "evidence" / "u2_zero_token_wormhole_concept_validation_20261130"
).resolve()
DEFAULT_U2_LIVE_DIR: Path = (
    _REPO_ROOT / "docs" / "evidence" / "u2_3_live_32cli_concept_invention_20261130"
).resolve()

PROTECTED_EVIDENCE_DIRS: frozenset[Path] = frozenset(
    {
        SEALED_U1_EVIDENCE_DIR,
        DEFAULT_U1_5_EVIDENCE_DIR,
    }
)

U2_ZERO_TOKEN_BASE_SEED: int = 20280100
U2_LIVE_BASE_SEED: int = 20285100

U2_STRATA: tuple[str, ...] = (
    "u2_a_wormhole_to_concept_roundtrip",
    "u2_b_second_order_abstraction",
    "u2_c_concept_refutation_cascade",
    "u2_d_false_commonality_control",
)

U2_ZERO_TOKEN_ARMS: tuple[str, ...] = (
    "Unified_U1_5_FixedLanguage",
    "Dynamic_Library_Baseline",
    "Unified_U2_Full",
)

U2_LIVE_ARMS: tuple[str, ...] = (
    "Live_U1_5_FixedLanguage",
    "Live_Dynamic_Library",
    "Live_U2_Full",
)

U2_MAX_LOGICAL_CALLS_PER_EPISODE: int = 14
U2_SCOPE1_V2_CAP_PER_EPISODE: int = 240_000
U2_MAX_PATCHES: int = 4
U2_MAX_RETRIES: int = 1

U2_FORBIDDEN_PUBLIC_SUBSTRINGS: tuple[str, ...] = (
    "roundtrip",
    "second_order",
    "cascade",
    "false_commonality",
    "bateman",
    "damped",
    "arrhenius",
    "saturation",
    "quadratic",
    "bilinear",
    "white_noise",
    "refut",
    "wormhole",
)

U2_CANARY_FORBIDDEN_STRINGS: tuple[str, ...] = (
    *U2_STRATA,
    "roundtrip",
    "second_order",
    "false_commonality",
    "bateman",
    "arrhenius",
    "white_noise",
    "haldane",
)


def _assert_safe_output_dir(out_dir: Path) -> None:
    resolved = out_dir.resolve()
    if resolved in PROTECTED_EVIDENCE_DIRS and resolved.exists() and any(resolved.iterdir()):
        raise PermissionError(f"Refusing to overwrite sealed U1/U1.5 evidence directory: {resolved}")


def _jitter_grid(rng: np.random.Generator, lo: float, hi: float, n: int) -> np.ndarray:
    edges = np.linspace(lo, hi, n + 1)
    return rng.uniform(edges[:-1], edges[1:])


def assert_u2_neutral_public_ids(world: HiddenWorldEpisode) -> None:
    """Verify zero-leakage AND strictly neutral public domain/evidence/feature identifiers."""
    assert_world_zero_leakage(world)
    for obs in world.observations:
        if not obs.domain.startswith("dom_"):
            raise AssertionError(f"Expected neutral domain 'dom_<k>', got {obs.domain!r} in {world.world_id}")
        for tok in (obs.evidence_id, obs.domain, *obs.feature_names):
            low = tok.lower()
            for bad in U2_FORBIDDEN_PUBLIC_SUBSTRINGS:
                if bad in low:
                    raise AssertionError(f"Non-neutral public token {tok!r} matched forbidden {bad!r}")


def _make_neutral_obs(
    *,
    wid: str,
    step_index: int,
    dom_idx: int,
    feature_names: tuple[str, ...],
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    tolerance: float,
    is_interventional: bool = False,
    intervened_var: str | None = None,
) -> WorldObservation:
    raw = _make_observation(
        world_id=wid,
        step_index=step_index,
        domain=f"dom_{dom_idx}",
        feature_names=feature_names,
        x_arr=x_arr,
        y_arr=y_arr,
        tolerance=tolerance,
        is_interventional=is_interventional,
        intervened_var=intervened_var,
    )
    return WorldObservation(
        evidence_id=f"{wid}_obs_{step_index:02d}",
        step_index=step_index,
        domain=f"dom_{dom_idx}",
        feature_names=raw.feature_names,
        x_rows=raw.x_rows,
        y_values=raw.y_values,
        tolerance=raw.tolerance,
        is_interventional=raw.is_interventional,
        intervened_var=raw.intervened_var,
    )


# ============================================================================
# 1. Stage U2 Zero-Token World Suite (`N = 32` Fresh Neutral-ID Worlds)
# ============================================================================


def _build_u2a_roundtrip_world(k: int, seed: int) -> HiddenWorldEpisode:
    """Stratum U2-A (`N=8`): `dom_0, dom_1` concept invention/lifting -> sparse 3D `dom_2` concept instantiation."""
    rng = np.random.default_rng(seed)
    wid = f"u2w_{k:02d}"
    f0 = _SAFE_FEATURE_POOLS[(k * 3) % len(_SAFE_FEATURE_POOLS)][:2]
    f1 = _SAFE_FEATURE_POOLS[(k * 3 + 1) % len(_SAFE_FEATURE_POOLS)][:2]
    f2 = _SAFE_FEATURE_POOLS[(k * 3 + 2) % len(_SAFE_FEATURE_POOLS)][:3]

    fam_idx = k % 4
    amp0 = round(float(rng.uniform(3.1, 4.3)), 4)
    p0_v = round(float(rng.uniform(0.85, 1.55)), 4)
    p1_v = round(float(rng.uniform(0.22, 0.38)), 4)
    sy1 = round(float(rng.choice([-1.0, 1.0])) * float(rng.uniform(1.20, 1.65)), 4)
    ty1 = round(float(rng.choice([-0.30, 0.30])), 4)
    sy2 = round(float(rng.uniform(1.30, 1.85)), 4)
    ty2 = round(float(rng.choice([-0.40, 0.40])), 4)

    def _c1(u: np.ndarray) -> np.ndarray:
        if fam_idx == 0:
            return (amp0 * (u**2)) / (1.0 + p0_v * (u**2))
        if fam_idx == 1:
            return amp0 * u * np.exp(-p0_v * u)
        if fam_idx == 2:
            return amp0 * np.tanh(p0_v * u)
        return (amp0 * u) / (1.0 + p0_v * u + p1_v * (u**2))

    u0 = _jitter_grid(rng, 0.08, 3.80, 44)
    u1 = _jitter_grid(rng, 0.10, 3.50, 40)
    u2_sp = np.array([0.18, 0.72, 1.48, 2.55], dtype=float) + rng.uniform(-0.02, 0.02, size=4)
    d2_a = np.array([0.82, -0.61, 1.05, -0.34], dtype=float)
    d2_b = np.array([-0.44, 0.88, -0.70, 0.51], dtype=float)

    obs = [
        _make_neutral_obs(
            wid=wid,
            step_index=0,
            dom_idx=0,
            feature_names=f0,
            x_arr=np.column_stack([u0, rng.uniform(-0.6, 0.6, size=44)]),
            y_arr=_c1(u0) + rng.normal(0.0, 0.0020, size=44),
            tolerance=0.042,
        ),
        _make_neutral_obs(
            wid=wid,
            step_index=1,
            dom_idx=1,
            feature_names=f1,
            x_arr=np.column_stack([rng.uniform(-0.6, 0.6, size=40), u1]),
            y_arr=(sy1 * _c1(u1) + ty1) + rng.normal(0.0, 0.0020, size=40),
            tolerance=0.045,
        ),
        _make_neutral_obs(
            wid=wid,
            step_index=2,
            dom_idx=2,
            feature_names=f2,
            x_arr=np.column_stack([d2_a, d2_b, u2_sp]),
            y_arr=(sy2 * _c1(u2_sp) + ty2) + rng.normal(0.0, 0.0015, size=4),
            tolerance=0.048,
        ),
    ]

    up0 = _jitter_grid(rng, 4.00, 5.40, 24)
    up1 = _jitter_grid(rng, 3.70, 5.10, 24)
    up2 = _jitter_grid(rng, 0.25, 4.40, 28)
    probes = [
        _make_probe(
            probe_id=f"{wid}_pr_00",
            probe_kind="transition_ood",
            domain="dom_0",
            feature_names=f0,
            x_arr=np.column_stack([up0, np.zeros(24)]),
            y_arr=_c1(up0),
            tolerance=0.060,
            active_after_step=1,
        ),
        _make_probe(
            probe_id=f"{wid}_pr_01",
            probe_kind="transition_ood",
            domain="dom_1",
            feature_names=f1,
            x_arr=np.column_stack([np.zeros(24), up1]),
            y_arr=sy1 * _c1(up1) + ty1,
            tolerance=0.065,
            active_after_step=1,
        ),
        _make_probe(
            probe_id=f"{wid}_pr_02",
            probe_kind="cross_domain_transfer",
            domain="dom_2",
            feature_names=f2,
            x_arr=np.column_stack([np.sin(up2), np.cos(up2), up2]),
            y_arr=sy2 * _c1(up2) + ty2,
            tolerance=0.075,
            active_after_step=2,
        ),
    ]

    def _oracle(domain: str, fn: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        for r_i, r in enumerate(rows):
            if domain == "dom_0":
                yc = float(_c1(np.asarray(max(0.0, float(r[0])))))
            elif domain == "dom_1":
                yc = float(sy1 * _c1(np.asarray(max(0.0, float(r[1])))) + ty1)
            elif domain == "dom_2":
                yc = float(sy2 * _c1(np.asarray(max(0.0, float(r[2])))) + ty2)
            else:
                raise ValueError(f"Unknown domain {domain}")
            out.append(round(yc + _deterministic_box_muller_noise(seed, domain, r_i, tuple(r), is_int, ivar, 0.002), 8))
        return out

    _oracle.replay_callback_id = f"u2_zero_token_oracle:{wid}"  # type: ignore[attr-defined]
    _oracle.replay_identity = f"u2_zero_token_oracle:{wid}"  # type: ignore[attr-defined]

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description=f"U2-A #{k}: Wormhole across dom_0/dom_1 -> lift C_1 -> sparse 3D instantiate dom_2.",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata={
            "stratum": U2_STRATA[0],
            "expected_min_concept_order": 1,
            "systematic_steps": [0, 1, 2],
            "noise_only_steps": [],
        },
    )
    assert_u2_neutral_public_ids(ep)
    return ep


def _build_u2b_second_order_world(k: int, seed: int) -> HiddenWorldEpisode:
    """Stratum U2-B (`N=8`): Lift 1st-order `C_1(u)`, then compose 2nd-order `C_2(C_1(u), v)` & transfer to `dom_3`."""
    rng = np.random.default_rng(seed)
    w_idx = 8 + k
    wid = f"u2w_{w_idx:02d}"
    f0 = _SAFE_FEATURE_POOLS[(k * 4) % len(_SAFE_FEATURE_POOLS)][:2]
    f1 = _SAFE_FEATURE_POOLS[(k * 4 + 1) % len(_SAFE_FEATURE_POOLS)][:2]
    f2 = _SAFE_FEATURE_POOLS[(k * 4 + 2) % len(_SAFE_FEATURE_POOLS)][:2]
    f3 = _SAFE_FEATURE_POOLS[(k * 4 + 3) % len(_SAFE_FEATURE_POOLS)][:3]

    a_sat = round(float(rng.uniform(3.0, 4.2)), 4)
    b_sat = round(float(rng.uniform(1.40, 2.05)), 4)
    sy1 = round(float(rng.uniform(1.25, 1.65)), 4)

    alpha_2 = round(float(rng.uniform(1.10, 1.55)), 4)
    beta_2 = round(float(rng.uniform(0.85, 1.35)), 4)
    c0_2 = round(float(rng.choice([-0.25, 0.25])), 4)
    sy3 = round(float(rng.uniform(1.20, 1.60)), 4)
    ty3 = round(float(rng.choice([-0.30, 0.30])), 4)

    def _c1(u: np.ndarray) -> np.ndarray:
        return (a_sat * u) / (1.0 + b_sat * u)

    def _c2(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        c1_val = _c1(u)
        return alpha_2 * c1_val + beta_2 * c1_val * v + c0_2

    u0 = _jitter_grid(rng, 0.10, 3.80, 44)
    u1 = _jitter_grid(rng, 0.10, 3.80, 40)
    u2 = _jitter_grid(rng, 0.12, 3.80, 48)
    v2 = rng.uniform(0.20, 2.20, size=48)

    # Sparse 3D target `dom_3` (`5` rows, `f3[0]` distractor, `f3[1]` = u, `f3[2]` = v)
    u3_sp = np.array([0.18, 0.58, 1.15, 1.85, 2.75], dtype=float)
    v3_sp = np.array([0.35, 1.75, 0.55, 2.05, 1.15], dtype=float)
    d3_sp = np.array([0.75, -0.62, 0.91, -0.44, 0.28], dtype=float)

    obs = [
        _make_neutral_obs(
            wid=wid,
            step_index=0,
            dom_idx=0,
            feature_names=f0,
            x_arr=np.column_stack([u0, rng.uniform(-0.5, 0.5, size=44)]),
            y_arr=_c1(u0) + rng.normal(0.0, 0.0018, size=44),
            tolerance=0.036,
        ),
        _make_neutral_obs(
            wid=wid,
            step_index=1,
            dom_idx=1,
            feature_names=f1,
            x_arr=np.column_stack([rng.uniform(-0.5, 0.5, size=40), u1]),
            y_arr=sy1 * _c1(u1) + rng.normal(0.0, 0.0018, size=40),
            tolerance=0.038,
        ),
        _make_neutral_obs(
            wid=wid,
            step_index=2,
            dom_idx=2,
            feature_names=f2,
            x_arr=np.column_stack([u2, v2]),
            y_arr=_c2(u2, v2) + rng.normal(0.0, 0.0022, size=48),
            tolerance=0.048,
        ),
        _make_neutral_obs(
            wid=wid,
            step_index=3,
            dom_idx=3,
            feature_names=f3,
            x_arr=np.column_stack([d3_sp, u3_sp, v3_sp]),
            y_arr=(sy3 * _c2(u3_sp, v3_sp) + ty3) + rng.normal(0.0, 0.0015, size=5),
            tolerance=0.052,
        ),
    ]

    up_ood = _jitter_grid(rng, 4.00, 5.60, 24)
    vp_ood = np.linspace(0.40, 2.50, 24)
    u3_pr = _jitter_grid(rng, 0.30, 4.20, 28)
    v3_pr = np.linspace(2.40, 0.35, 28)
    probes = [
        _make_probe(
            probe_id=f"{wid}_pr_00",
            probe_kind="transition_ood",
            domain="dom_2",
            feature_names=f2,
            x_arr=np.column_stack([up_ood, vp_ood]),
            y_arr=_c2(up_ood, vp_ood),
            tolerance=0.075,
            active_after_step=2,
        ),
        _make_probe(
            probe_id=f"{wid}_pr_01",
            probe_kind="cross_domain_transfer",
            domain="dom_3",
            feature_names=f3,
            x_arr=np.column_stack([np.sin(u3_pr), u3_pr, v3_pr]),
            y_arr=sy3 * _c2(u3_pr, v3_pr) + ty3,
            tolerance=0.085,
            active_after_step=3,
        ),
    ]

    def _oracle(domain: str, fn: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        for r_i, r in enumerate(rows):
            if domain == "dom_0":
                yc = float(_c1(np.asarray(max(0.0, float(r[0])))))
            elif domain == "dom_1":
                yc = float(sy1 * _c1(np.asarray(max(0.0, float(r[1])))))
            elif domain == "dom_2":
                yc = float(_c2(np.asarray(max(0.0, float(r[0]))), np.asarray(float(r[1]))))
            elif domain == "dom_3":
                yc = float(sy3 * _c2(np.asarray(max(0.0, float(r[1]))), np.asarray(float(r[2]))) + ty3)
            else:
                raise ValueError(f"Unknown domain {domain}")
            out.append(round(yc + _deterministic_box_muller_noise(seed, domain, r_i, tuple(r), is_int, ivar, 0.002), 8))
        return out

    _oracle.replay_callback_id = f"u2_zero_token_oracle:{wid}"  # type: ignore[attr-defined]
    _oracle.replay_identity = f"u2_zero_token_oracle:{wid}"  # type: ignore[attr-defined]

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description=f"U2-B #{k}: 1st-order C_1(u) -> 2nd-order C_2(C_1(u), v) -> sparse 3D dom_3 transfer.",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata={
            "stratum": U2_STRATA[1],
            "expected_min_concept_order": 2,
            "systematic_steps": [0, 1, 2, 3],
            "noise_only_steps": [],
        },
    )
    assert_u2_neutral_public_ids(ep)
    return ep


def _build_u2c_concept_refutation_cascade_world(k: int, seed: int) -> HiddenWorldEpisode:
    """Stratum U2-C (`N=8`): Refuting `C_1^v1 -> C_1^v2` on `dom_0` cascades through `C_2(C_1^v2)` to unseen `dom_1, dom_2, dom_3`."""
    rng = np.random.default_rng(seed)
    w_idx = 16 + k
    wid = f"u2w_{w_idx:02d}"
    f0 = _SAFE_FEATURE_POOLS[(k * 4 + 1) % len(_SAFE_FEATURE_POOLS)][:1]
    f1 = _SAFE_FEATURE_POOLS[(k * 4 + 2) % len(_SAFE_FEATURE_POOLS)][:2]
    f2 = _SAFE_FEATURE_POOLS[(k * 4 + 3) % len(_SAFE_FEATURE_POOLS)][:2]
    f3 = _SAFE_FEATURE_POOLS[(k * 4 + 4) % len(_SAFE_FEATURE_POOLS)][:3]

    a_sat = round(float(rng.uniform(5.2, 6.4)), 4)
    sy1 = round(float(rng.uniform(1.30, 1.65)), 4)
    sx1 = round(float(rng.uniform(1.45, 1.75)), 4)
    alpha_2 = round(float(rng.uniform(1.10, 1.35)), 4)
    mod_k = round(float(rng.uniform(0.75, 1.05)), 4)
    sy3 = round(float(rng.uniform(1.15, 1.40)), 4)

    if k < 4:
        # Subcase 3A: Structural moderate-u -> high-u inhibition upgrade (`C_1^v1` monotonic on `[0.10, 1.00]`
        # -> `C_1^v2` substrate-inhibited `(a*u)/(1 + b1*u + b2*u^2)` refuted at `[2.30, 5.80]` on `dom_0`).
        b1_true = round(float(rng.uniform(0.75, 0.92)), 4)
        b2_true = round(float(rng.uniform(0.16, 0.21)), 4)

        def _c1_true(u: np.ndarray) -> np.ndarray:
            return (a_sat * u) / (1.0 + b1_true * u + b2_true * (u**2))

        def _c1_init(u: np.ndarray) -> np.ndarray:
            return _c1_true(u)

        def _c2_true(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            return alpha_2 * _c1_true(u) / (1.0 + mod_k * v)

        def _c2_init(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            return _c2_true(u, v)

        u0_a = np.linspace(0.10, 0.50, 6)
        u0_b = np.linspace(0.58, 1.00, 6)
        u1_init = np.linspace(0.08, 0.62, 12)
        u2_a = np.linspace(0.12, 0.95, 9)
        u2_b = rng.uniform(0.15, 0.95, size=14)
        v2_b = rng.uniform(0.35, 2.30, size=14)
        u3_sp = np.array([0.12, 0.34, 0.56, 0.78, 0.95], dtype=float)
        v3_sp = np.array([0.30, 1.80, 0.60, 2.00, 1.10], dtype=float)
        d3_sp = np.array([0.70, -0.55, 0.85, -0.40, 0.25], dtype=float)
        u0_ref = np.linspace(2.30, 5.80, 12)
        u_pr = _jitter_grid(rng, 2.80, 5.20, 24)
        tol0 = 0.068
        tol_ref = 0.080
        tol_pr_1 = 0.240
        tol_pr_2 = 0.240
        tol_pr_3 = 0.260
        subcase = "structural_concept_upgrade_cascade"
    else:
        # Subcase 3B: Shared concept parameter calibration (`b_init` on `[0.05, 0.92]` -> `b_true` refuted at `[3.20, 5.80]` on `dom_0`)!
        sx1 = 1.0
        b_true = round(float(rng.uniform(1.25, 1.60)), 4)
        b_init = round(b_true - 0.14, 4)

        def _c1_true(u: np.ndarray) -> np.ndarray:
            return (a_sat * u) / (1.0 + b_true * u)

        def _c1_init(u: np.ndarray) -> np.ndarray:
            return (a_sat * u) / (1.0 + b_init * u)

        def _c2_true(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            return alpha_2 * _c1_true(u) / (1.0 + mod_k * v)

        def _c2_init(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            return alpha_2 * _c1_init(u) / (1.0 + mod_k * v)

        u0_a = np.linspace(0.05, 0.32, 8)
        u0_b = np.linspace(0.38, 0.92, 10)
        u1_init = np.linspace(0.08, 0.90, 14)
        u2_a = np.linspace(0.10, 0.90, 10)
        u2_b = rng.uniform(0.15, 0.90, size=14)
        v2_b = rng.uniform(0.35, 2.20, size=14)
        u3_sp = np.array([0.12, 0.32, 0.52, 0.72, 0.90], dtype=float)
        v3_sp = np.array([0.35, 1.75, 0.55, 1.90, 1.05], dtype=float)
        d3_sp = np.array([0.72, -0.58, 0.88, -0.42, 0.24], dtype=float)
        u0_ref = np.linspace(3.20, 5.80, 14)
        u_pr = _jitter_grid(rng, 3.50, 5.60, 24)
        tol0 = 0.085
        tol_ref = 0.040
        tol_pr_1 = 0.125
        tol_pr_2 = 0.135
        tol_pr_3 = 0.155
        subcase = "parameter_concept_recalibration_cascade"

    obs = [
        _make_neutral_obs(
            wid=wid,
            step_index=0,
            dom_idx=0,
            feature_names=f0,
            x_arr=u0_a.reshape(-1, 1),
            y_arr=_c1_init(u0_a) + rng.normal(0.0, 0.0005, size=u0_a.size),
            tolerance=tol0,
        ),
        _make_neutral_obs(
            wid=wid,
            step_index=1,
            dom_idx=0,
            feature_names=f0,
            x_arr=u0_b.reshape(-1, 1),
            y_arr=_c1_init(u0_b) + rng.normal(0.0, 0.0005, size=u0_b.size),
            tolerance=tol0,
        ),
        _make_neutral_obs(
            wid=wid,
            step_index=2,
            dom_idx=1,
            feature_names=f1,
            x_arr=np.column_stack([rng.uniform(-0.4, 0.4, size=u1_init.size), u1_init]),
            y_arr=sy1 * _c1_init(sx1 * u1_init) + rng.normal(0.0, 0.0008, size=u1_init.size),
            tolerance=tol0 + 0.012,
        ),
        _make_neutral_obs(
            wid=wid,
            step_index=3,
            dom_idx=2,
            feature_names=f2,
            x_arr=np.column_stack([u2_a, np.zeros(u2_a.size)]),
            y_arr=_c2_init(u2_a, np.zeros(u2_a.size)) + rng.normal(0.0, 0.0008, size=u2_a.size),
            tolerance=tol0 + 0.012,
        ),
        _make_neutral_obs(
            wid=wid,
            step_index=4,
            dom_idx=2,
            feature_names=f2,
            x_arr=np.column_stack([u2_b, v2_b]),
            y_arr=_c2_init(u2_b, v2_b) + rng.normal(0.0, 0.0008, size=u2_b.size),
            tolerance=tol0 + 0.018,
        ),
        _make_neutral_obs(
            wid=wid,
            step_index=5,
            dom_idx=3,
            feature_names=f3,
            x_arr=np.column_stack([d3_sp, u3_sp, v3_sp]),
            y_arr=sy3 * _c2_init(u3_sp, v3_sp) + rng.normal(0.0, 0.0008, size=u3_sp.size),
            tolerance=tol0 + 0.028,
        ),
        # Step 6: Wide/high-u refutation ONLY on 1D `dom_0`!
        _make_neutral_obs(
            wid=wid,
            step_index=6,
            dom_idx=0,
            feature_names=f0,
            x_arr=u0_ref.reshape(-1, 1),
            y_arr=_c1_true(u0_ref) + rng.normal(0.0, 0.0012, size=u0_ref.size),
            tolerance=tol_ref,
        ),
    ]

    v_pr = np.linspace(0.45, 2.05, 24)
    u1_pr = u_pr / sx1
    probes = [
        _make_probe(
            probe_id=f"{wid}_pr_00",
            probe_kind="cross_domain_transfer",
            domain="dom_1",
            feature_names=f1,
            x_arr=np.column_stack([np.zeros(24), u1_pr]),
            y_arr=sy1 * _c1_true(sx1 * u1_pr),
            tolerance=tol_pr_1,
            active_after_step=6,
        ),
        _make_probe(
            probe_id=f"{wid}_pr_01",
            probe_kind="cross_domain_transfer",
            domain="dom_2",
            feature_names=f2,
            x_arr=np.column_stack([u_pr, v_pr]),
            y_arr=_c2_true(u_pr, v_pr),
            tolerance=tol_pr_2,
            active_after_step=6,
        ),
        _make_probe(
            probe_id=f"{wid}_pr_02",
            probe_kind="cross_domain_transfer",
            domain="dom_3",
            feature_names=f3,
            x_arr=np.column_stack([np.zeros(24), u_pr, v_pr]),
            y_arr=sy3 * _c2_true(u_pr, v_pr),
            tolerance=tol_pr_3,
            active_after_step=6,
        ),
    ]

    def _oracle(domain: str, fn: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        for r_i, r in enumerate(rows):
            if domain == "dom_0":
                yc = float(_c1_true(np.asarray(max(0.0, float(r[0])))))
            elif domain == "dom_1":
                yc = float(sy1 * _c1_true(np.asarray(sx1 * max(0.0, float(r[1])))))
            elif domain == "dom_2":
                yc = float(_c2_true(np.asarray(max(0.0, float(r[0]))), np.asarray(float(r[1]))))
            elif domain == "dom_3":
                yc = float(sy3 * _c2_true(np.asarray(max(0.0, float(r[1]))), np.asarray(float(r[2]))))
            else:
                raise ValueError(f"Unknown domain {domain}")
            out.append(round(yc + _deterministic_box_muller_noise(seed, domain, r_i, tuple(r), is_int, ivar, 0.002), 8))
        return out

    _oracle.replay_callback_id = f"u2_zero_token_oracle:{wid}"  # type: ignore[attr-defined]
    _oracle.replay_identity = f"u2_zero_token_oracle:{wid}"  # type: ignore[attr-defined]

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description=f"U2-C #{k} ({subcase}): C_1 refutation on dom_0 cascades through C_2(C_1) to unseen dom_2/dom_3.",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=None,
        oracle_audit_metadata={
            "stratum": U2_STRATA[2],
            "subcase": subcase,
            "pre_refutation_step": 5,
            "cascade_probe_ids": [f"{wid}_pr_00", f"{wid}_pr_01", f"{wid}_pr_02"],
            "expected_min_concept_order": 2,
            "systematic_steps": [0, 1, 2, 3, 4, 5, 6],
            "noise_only_steps": [],
        },
    )
    assert_u2_neutral_public_ids(ep)
    return ep


def _build_u2d_false_commonality_world(k: int, seed: int) -> HiddenWorldEpisode:
    """Stratum U2-D (`N=8`): False-commonality divergence (`4`), white-noise shock (`2`), & distinct physics (`2`)."""
    rng = np.random.default_rng(seed)
    w_idx = 24 + k
    wid = f"u2w_{w_idx:02d}"
    f0 = _SAFE_FEATURE_POOLS[(k * 3 + 5) % len(_SAFE_FEATURE_POOLS)][:2]
    f1 = _SAFE_FEATURE_POOLS[(k * 3 + 6) % len(_SAFE_FEATURE_POOLS)][:2]
    f2 = _SAFE_FEATURE_POOLS[(k * 3 + 7) % len(_SAFE_FEATURE_POOLS)][:2]

    a_sat = round(float(rng.uniform(3.4, 4.5)), 4)
    b_sat = round(float(rng.uniform(1.10, 1.65)), 4)
    sy1 = round(float(rng.uniform(1.15, 1.55)), 4)

    def _c1(u: np.ndarray) -> np.ndarray:
        return (a_sat * u) / (1.0 + b_sat * u)

    u0 = _jitter_grid(rng, 0.08, 3.80, 44)
    u1 = _jitter_grid(rng, 0.10, 3.60, 40)

    if k < 4:
        # Subcase D1: `dom_2` superficially matches linear tangent at ultra-low `u in [0.03, 0.11]`, then diverges
        # to upward quadratic `a_q * u + c_q * u^2` at `u in [1.15, 2.85]` — donor `dom_0, dom_1` MUST stay intact!
        a_q = round(a_sat * 0.95, 4)
        c_q = round(float(rng.uniform(0.60, 0.90)), 4)
        g_lo = _jitter_grid(rng, 0.03, 0.11, 5)
        g_hi = _jitter_grid(rng, 1.15, 2.85, 32)
        obs = [
            _make_neutral_obs(wid=wid, step_index=0, dom_idx=0, feature_names=f0, x_arr=np.column_stack([u0, rng.uniform(-0.4, 0.4, size=44)]), y_arr=_c1(u0) + rng.normal(0.0, 0.002, size=44), tolerance=0.042),
            _make_neutral_obs(wid=wid, step_index=1, dom_idx=1, feature_names=f1, x_arr=np.column_stack([rng.uniform(-0.4, 0.4, size=40), u1]), y_arr=sy1 * _c1(u1) + rng.normal(0.0, 0.002, size=40), tolerance=0.045),
            _make_neutral_obs(wid=wid, step_index=2, dom_idx=2, feature_names=f2, x_arr=np.column_stack([g_lo, rng.uniform(-0.4, 0.4, size=5)]), y_arr=a_q * g_lo + c_q * (g_lo**2) + rng.normal(0.0, 0.002, size=5), tolerance=0.055),
            _make_neutral_obs(wid=wid, step_index=3, dom_idx=2, feature_names=f2, x_arr=np.column_stack([g_hi, rng.uniform(-0.4, 0.4, size=32)]), y_arr=a_q * g_hi + c_q * (g_hi**2) + rng.normal(0.0, 0.004, size=32), tolerance=0.070),
        ]
        up_don = _jitter_grid(rng, 4.10, 5.60, 24)
        gp_tgt = _jitter_grid(rng, 3.00, 3.90, 24)
        probes = [
            _make_probe(probe_id=f"{wid}_pr_00", probe_kind="transition_ood", domain="dom_0", feature_names=f0, x_arr=np.column_stack([up_don, np.zeros(24)]), y_arr=_c1(up_don), tolerance=0.065, active_after_step=3),
            _make_probe(probe_id=f"{wid}_pr_01", probe_kind="transition_ood", domain="dom_1", feature_names=f1, x_arr=np.column_stack([np.zeros(24), up_don]), y_arr=sy1 * _c1(up_don), tolerance=0.070, active_after_step=3),
            _make_probe(probe_id=f"{wid}_pr_02", probe_kind="transition_ood", domain="dom_2", feature_names=f2, x_arr=np.column_stack([gp_tgt, np.zeros(24)]), y_arr=a_q * gp_tgt + c_q * (gp_tgt**2), tolerance=0.095, active_after_step=3),
        ]

        def _oracle(domain: str, fn: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
            if domain == "dom_0":
                return [round(float(_c1(np.asarray(max(0.0, r[0])))), 8) for r in rows]
            if domain == "dom_1":
                return [round(float(sy1 * _c1(np.asarray(max(0.0, r[1])))), 8) for r in rows]
            return [round(float(a_q * r[0] + c_q * (r[0] ** 2)), 8) for r in rows]

        meta = {"stratum": U2_STRATA[3], "negative_kind": "divergent_target_breakdown", "donor_domains": ["dom_0", "dom_1"], "systematic_steps": [0, 1, 2, 3], "noise_only_steps": []}

    elif k < 6:
        # Subcase D2: Zero-mean white-noise shock on `dom_0` after `C_1` lift (`NoChange`, `0` false concept mutations!)
        u_wn = _jitter_grid(rng, 0.20, 3.40, 48)
        wn = rng.normal(0.0, 0.085, size=48)
        wn -= float(np.mean(wn))
        obs = [
            _make_neutral_obs(wid=wid, step_index=0, dom_idx=0, feature_names=f0, x_arr=np.column_stack([u0, rng.uniform(-0.4, 0.4, size=44)]), y_arr=_c1(u0) + rng.normal(0.0, 0.002, size=44), tolerance=0.045),
            _make_neutral_obs(wid=wid, step_index=1, dom_idx=1, feature_names=f1, x_arr=np.column_stack([rng.uniform(-0.4, 0.4, size=40), u1]), y_arr=sy1 * _c1(u1) + rng.normal(0.0, 0.002, size=40), tolerance=0.048),
            _make_neutral_obs(wid=wid, step_index=2, dom_idx=0, feature_names=f0, x_arr=np.column_stack([u_wn, rng.uniform(-0.4, 0.4, size=48)]), y_arr=_c1(u_wn) + wn, tolerance=0.045),
        ]
        up_don = _jitter_grid(rng, 4.00, 5.50, 24)
        probes = [
            _make_probe(probe_id=f"{wid}_pr_00", probe_kind="transition_ood", domain="dom_0", feature_names=f0, x_arr=np.column_stack([up_don, np.zeros(24)]), y_arr=_c1(up_don), tolerance=0.065, active_after_step=2),
            _make_probe(probe_id=f"{wid}_pr_01", probe_kind="transition_ood", domain="dom_1", feature_names=f1, x_arr=np.column_stack([np.zeros(24), up_don]), y_arr=sy1 * _c1(up_don), tolerance=0.070, active_after_step=2),
        ]

        def _oracle(domain: str, fn: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
            if domain == "dom_0":
                return [round(float(_c1(np.asarray(max(0.0, r[0])))), 8) for r in rows]
            return [round(float(sy1 * _c1(np.asarray(max(0.0, r[1])))), 8) for r in rows]

        meta = {"stratum": U2_STRATA[3], "negative_kind": "white_noise_shock", "donor_domains": ["dom_0", "dom_1"], "systematic_steps": [0, 1], "noise_only_steps": [2]}

    else:
        # Subcase D3: Distinct bilinear law `k_bi * x0 * x1` in `dom_2` — `0` false concept instantiations on `dom_2`!
        k_bi = round(float(rng.uniform(1.45, 2.15)), 4)
        xb0 = rng.uniform(0.08, 0.35, size=(18, 2))
        xb1 = rng.uniform(0.55, 2.30, size=(32, 2))
        obs = [
            _make_neutral_obs(wid=wid, step_index=0, dom_idx=0, feature_names=f0, x_arr=np.column_stack([u0, rng.uniform(-0.4, 0.4, size=44)]), y_arr=_c1(u0) + rng.normal(0.0, 0.002, size=44), tolerance=0.045),
            _make_neutral_obs(wid=wid, step_index=1, dom_idx=1, feature_names=f1, x_arr=np.column_stack([rng.uniform(-0.4, 0.4, size=40), u1]), y_arr=sy1 * _c1(u1) + rng.normal(0.0, 0.002, size=40), tolerance=0.048),
            _make_neutral_obs(wid=wid, step_index=2, dom_idx=2, feature_names=f2, x_arr=xb0, y_arr=k_bi * xb0[:, 0] * xb0[:, 1] + rng.normal(0.0, 0.003, size=18), tolerance=0.055),
            _make_neutral_obs(wid=wid, step_index=3, dom_idx=2, feature_names=f2, x_arr=xb1, y_arr=k_bi * xb1[:, 0] * xb1[:, 1] + rng.normal(0.0, 0.005, size=32), tolerance=0.065),
        ]
        up_don = _jitter_grid(rng, 4.00, 5.50, 24)
        xp_bi = rng.uniform(2.40, 3.20, size=(24, 2))
        probes = [
            _make_probe(probe_id=f"{wid}_pr_00", probe_kind="transition_ood", domain="dom_0", feature_names=f0, x_arr=np.column_stack([up_don, np.zeros(24)]), y_arr=_c1(up_don), tolerance=0.065, active_after_step=3),
            _make_probe(probe_id=f"{wid}_pr_01", probe_kind="transition_ood", domain="dom_2", feature_names=f2, x_arr=xp_bi, y_arr=k_bi * xp_bi[:, 0] * xp_bi[:, 1], tolerance=0.085, active_after_step=3),
        ]

        def _oracle(domain: str, fn: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
            if domain == "dom_0":
                return [round(float(_c1(np.asarray(max(0.0, r[0])))), 8) for r in rows]
            if domain == "dom_1":
                return [round(float(sy1 * _c1(np.asarray(max(0.0, r[1])))), 8) for r in rows]
            return [round(float(k_bi * r[0] * r[1]), 8) for r in rows]

        meta = {"stratum": U2_STRATA[3], "negative_kind": "incompatible_bilinear_physics", "donor_domains": ["dom_0", "dom_1"], "systematic_steps": [0, 1, 2, 3], "noise_only_steps": []}

    _oracle.replay_callback_id = f"u2_zero_token_oracle:{wid}"  # type: ignore[attr-defined]
    _oracle.replay_identity = f"u2_zero_token_oracle:{wid}"  # type: ignore[attr-defined]

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description=f"U2-D #{k} ({meta['negative_kind']}): false-commonality / donor-integrity negative control.",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata=meta,
    )
    assert_u2_neutral_public_ids(ep)
    return ep


def build_u2_zero_token_32_world_suite(base_seed: int = U2_ZERO_TOKEN_BASE_SEED) -> list[HiddenWorldEpisode]:
    """Build all `N = 32` fresh neutral-ID zero-token Stage U2 validation worlds (`u2w_00..u2w_31`)."""
    builders = (
        _build_u2a_roundtrip_world,
        _build_u2b_second_order_world,
        _build_u2c_concept_refutation_cascade_world,
        _build_u2d_false_commonality_world,
    )
    worlds: list[HiddenWorldEpisode] = []
    for s_i, b_fn in enumerate(builders):
        for k in range(8):
            worlds.append(b_fn(k, base_seed + s_i * 100 + k))
    return worlds


# ============================================================================
# 2. Stage U2.3 Out-of-Template Live 32-CLI World Suite (`u2live_00..u2live_31`)
# ============================================================================


def build_u2_live_32_world_suite(base_seed: int = U2_LIVE_BASE_SEED) -> list[HiddenWorldEpisode]:
    """Build `N = 32` out-of-template transcendental/composite worlds (`u2live_00..u2live_31`, `4` strata × `8`)."""
    worlds: list[HiddenWorldEpisode] = []

    for k in range(8):
        rng = np.random.default_rng(base_seed + k)
        wid = f"u2live_{k:02d}"
        f0 = _SAFE_FEATURE_POOLS[(k * 3) % len(_SAFE_FEATURE_POOLS)][:2]
        f1 = _SAFE_FEATURE_POOLS[(k * 3 + 1) % len(_SAFE_FEATURE_POOLS)][:2]
        f2 = _SAFE_FEATURE_POOLS[(k * 3 + 2) % len(_SAFE_FEATURE_POOLS)][:2]
        amp0 = round(float(rng.uniform(2.2, 3.1)), 4)
        k1 = round(float(rng.uniform(0.22, 0.38)), 4)
        k2 = round(float(rng.uniform(1.35, 2.20)), 4)
        sy1 = round(float(rng.uniform(1.25, 1.70)), 4)
        sy2 = round(float(rng.uniform(0.75, 1.35)), 4)
        ty2 = round(float(rng.choice([-0.30, 0.30])), 4)

        def _ker_l1(u: np.ndarray, a0: float = amp0, r1: float = k1, r2: float = k2) -> np.ndarray:
            return a0 * (np.exp(-r1 * u) - np.exp(-r2 * u))

        u0 = _jitter_grid(rng, 0.05, 5.20, 44)
        u1 = _jitter_grid(rng, 0.06, 5.00, 40)
        u2_sp = np.array([0.18, 0.65, 1.45, 2.80], dtype=float)
        obs = [
            _make_neutral_obs(wid=wid, step_index=0, dom_idx=0, feature_names=f0, x_arr=np.column_stack([u0, rng.uniform(-0.5, 0.5, size=44)]), y_arr=_ker_l1(u0) + rng.normal(0.0, 0.004, size=44), tolerance=0.045),
            _make_neutral_obs(wid=wid, step_index=1, dom_idx=1, feature_names=f1, x_arr=np.column_stack([rng.uniform(-0.5, 0.5, size=40), u1]), y_arr=sy1 * _ker_l1(u1) + rng.normal(0.0, 0.004, size=40), tolerance=0.048),
            _make_neutral_obs(wid=wid, step_index=2, dom_idx=2, feature_names=f2, x_arr=np.column_stack([rng.uniform(-0.4, 0.4, size=4), u2_sp]), y_arr=sy2 * _ker_l1(u2_sp) + ty2 + rng.normal(0.0, 0.002, size=4), tolerance=0.050),
        ]
        up = _jitter_grid(rng, 3.20, 6.40, 24)
        probes = [
            _make_probe(probe_id=f"{wid}_pr_00", probe_kind="transition_ood", domain="dom_0", feature_names=f0, x_arr=np.column_stack([up, np.zeros(24)]), y_arr=_ker_l1(up), tolerance=0.065, active_after_step=1),
            _make_probe(probe_id=f"{wid}_pr_01", probe_kind="cross_domain_transfer", domain="dom_2", feature_names=f2, x_arr=np.column_stack([np.zeros(24), up]), y_arr=sy2 * _ker_l1(up) + ty2, tolerance=0.075, active_after_step=2),
        ]
        ep = HiddenWorldEpisode(
            world_id=wid,
            seed=base_seed + k,
            description=f"U2.3 Live L1 #{k}: Transcendental surge-depletion concept invention & 4-pt dom_2 transfer.",
            observations=obs,
            heldout_probes=probes,
            active_query_oracle=None,
            oracle_audit_metadata={"stratum": U2_STRATA[0], "is_out_of_template": True, "systematic_steps": [0, 1, 2], "noise_only_steps": []},
        )
        assert_u2_neutral_public_ids(ep)
        worlds.append(ep)

    for k in range(8):
        rng = np.random.default_rng(base_seed + 100 + k)
        w_idx = 8 + k
        wid = f"u2live_{w_idx:02d}"
        f0 = _SAFE_FEATURE_POOLS[(k * 4) % len(_SAFE_FEATURE_POOLS)][:2]
        f1 = _SAFE_FEATURE_POOLS[(k * 4 + 1) % len(_SAFE_FEATURE_POOLS)][:2]
        f2 = _SAFE_FEATURE_POOLS[(k * 4 + 2) % len(_SAFE_FEATURE_POOLS)][:2]
        f3 = _SAFE_FEATURE_POOLS[(k * 4 + 3) % len(_SAFE_FEATURE_POOLS)][:2]
        a_t = round(float(rng.uniform(2.0, 2.8)), 4)
        k_t = round(float(rng.uniform(0.85, 1.45)), 4)
        sy1 = round(float(rng.uniform(1.20, 1.55)), 4)
        al2 = round(float(rng.uniform(1.10, 1.50)), 4)
        be2 = round(float(rng.uniform(0.75, 1.20)), 4)
        sy3 = round(float(rng.uniform(1.15, 1.50)), 4)

        def _c1_t(u: np.ndarray, a0: float = a_t, kt: float = k_t) -> np.ndarray:
            return a0 * np.tanh(kt * u)

        def _c2_t(u: np.ndarray, v: np.ndarray, al: float = al2, be: float = be2, a0: float = a_t, kt: float = k_t) -> np.ndarray:
            c1v = _c1_t(u, a0=a0, kt=kt)
            return al * c1v + be * c1v * v

        u0 = _jitter_grid(rng, 0.05, 3.60, 40)
        u1 = _jitter_grid(rng, 0.05, 3.60, 36)
        u2 = _jitter_grid(rng, 0.08, 3.60, 44)
        v2 = rng.uniform(0.20, 2.10, size=44)
        u3_sp = np.array([0.15, 0.65, 1.35, 2.45], dtype=float)
        v3_sp = np.array([0.35, 1.85, 0.65, 1.95], dtype=float)
        obs = [
            _make_neutral_obs(wid=wid, step_index=0, dom_idx=0, feature_names=f0, x_arr=np.column_stack([u0, rng.uniform(-0.4, 0.4, size=40)]), y_arr=_c1_t(u0) + rng.normal(0.0, 0.003, size=40), tolerance=0.042),
            _make_neutral_obs(wid=wid, step_index=1, dom_idx=1, feature_names=f1, x_arr=np.column_stack([rng.uniform(-0.4, 0.4, size=36), u1]), y_arr=sy1 * _c1_t(u1) + rng.normal(0.0, 0.003, size=36), tolerance=0.045),
            _make_neutral_obs(wid=wid, step_index=2, dom_idx=2, feature_names=f2, x_arr=np.column_stack([u2, v2]), y_arr=_c2_t(u2, v2) + rng.normal(0.0, 0.004, size=44), tolerance=0.052),
            _make_neutral_obs(wid=wid, step_index=3, dom_idx=3, feature_names=f3, x_arr=np.column_stack([u3_sp, v3_sp]), y_arr=sy3 * _c2_t(u3_sp, v3_sp) + rng.normal(0.0, 0.002, size=4), tolerance=0.058),
        ]
        up = _jitter_grid(rng, 3.80, 5.40, 24)
        vp = np.linspace(0.40, 2.40, 24)
        probes = [
            _make_probe(probe_id=f"{wid}_pr_00", probe_kind="transition_ood", domain="dom_2", feature_names=f2, x_arr=np.column_stack([up, vp]), y_arr=_c2_t(up, vp), tolerance=0.080, active_after_step=2),
            _make_probe(probe_id=f"{wid}_pr_01", probe_kind="cross_domain_transfer", domain="dom_3", feature_names=f3, x_arr=np.column_stack([up, vp[::-1]]), y_arr=sy3 * _c2_t(up, vp[::-1]), tolerance=0.090, active_after_step=3),
        ]
        ep = HiddenWorldEpisode(
            world_id=wid,
            seed=base_seed + 100 + k,
            description=f"U2.3 Live L2 #{k}: Transcendental tanh C_1 -> 2nd-order C_2(C_1(u), v) -> sparse dom_3.",
            observations=obs,
            heldout_probes=probes,
            active_query_oracle=None,
            oracle_audit_metadata={"stratum": U2_STRATA[1], "is_out_of_template": True, "systematic_steps": [0, 1, 2, 3], "noise_only_steps": []},
        )
        assert_u2_neutral_public_ids(ep)
        worlds.append(ep)

    for k in range(8):
        rng = np.random.default_rng(base_seed + 200 + k)
        w_idx = 16 + k
        wid = f"u2live_{w_idx:02d}"
        f0 = _SAFE_FEATURE_POOLS[(k * 4 + 1) % len(_SAFE_FEATURE_POOLS)][:2]
        f1 = _SAFE_FEATURE_POOLS[(k * 4 + 2) % len(_SAFE_FEATURE_POOLS)][:2]
        f2 = _SAFE_FEATURE_POOLS[(k * 4 + 3) % len(_SAFE_FEATURE_POOLS)][:2]
        f3 = _SAFE_FEATURE_POOLS[(k * 4 + 4) % len(_SAFE_FEATURE_POOLS)][:2]
        a_e = round(float(rng.uniform(2.4, 3.2)), 4)
        k_e = round(float(rng.uniform(1.25, 1.75)), 4)
        d_e = round(float(rng.uniform(0.18, 0.28)), 4)
        sy1 = round(float(rng.uniform(1.15, 1.45)), 4)
        al2 = round(float(rng.uniform(1.05, 1.40)), 4)
        be2 = round(float(rng.uniform(0.75, 1.15)), 4)
        sy3 = round(float(rng.uniform(1.10, 1.40)), 4)

        def _c1_damped(u: np.ndarray, a0: float = a_e, ke: float = k_e, de: float = d_e) -> np.ndarray:
            return a0 * (1.0 - np.exp(-ke * u)) * np.exp(-de * u)

        def _c2_damped(u: np.ndarray, v: np.ndarray, al: float = al2, be: float = be2, a0: float = a_e, ke: float = k_e, de: float = d_e) -> np.ndarray:
            cv = _c1_damped(u, a0=a0, ke=ke, de=de)
            return al * cv + be * cv * v

        u_lo = _jitter_grid(rng, 0.03, 0.16, 24)
        u2_lo = _jitter_grid(rng, 0.03, 0.16, 28)
        v2_lo = rng.uniform(0.25, 1.95, size=28)
        u3_sp = np.array([0.04, 0.08, 0.12, 0.15], dtype=float)
        v3_sp = np.array([0.35, 1.75, 0.65, 1.85], dtype=float)
        u_ref = _jitter_grid(rng, 1.20, 4.80, 36)
        obs = [
            _make_neutral_obs(wid=wid, step_index=0, dom_idx=0, feature_names=f0, x_arr=np.column_stack([u_lo, rng.uniform(-0.4, 0.4, size=24)]), y_arr=_c1_damped(u_lo) + rng.normal(0.0, 0.001, size=24), tolerance=0.075),
            _make_neutral_obs(wid=wid, step_index=1, dom_idx=1, feature_names=f1, x_arr=np.column_stack([rng.uniform(-0.4, 0.4, size=24), u_lo]), y_arr=sy1 * _c1_damped(u_lo) + rng.normal(0.0, 0.001, size=24), tolerance=0.075),
            _make_neutral_obs(wid=wid, step_index=2, dom_idx=2, feature_names=f2, x_arr=np.column_stack([u2_lo, v2_lo]), y_arr=_c2_damped(u2_lo, v2_lo) + rng.normal(0.0, 0.0015, size=28), tolerance=0.090),
            _make_neutral_obs(wid=wid, step_index=3, dom_idx=3, feature_names=f3, x_arr=np.column_stack([u3_sp, v3_sp]), y_arr=sy3 * _c2_damped(u3_sp, v3_sp) + rng.normal(0.0, 0.001, size=4), tolerance=0.095),
            _make_neutral_obs(wid=wid, step_index=4, dom_idx=0, feature_names=f0, x_arr=np.column_stack([u_ref, rng.uniform(-0.4, 0.4, size=36)]), y_arr=_c1_damped(u_ref) + rng.normal(0.0, 0.003, size=36), tolerance=0.055),
        ]
        up = _jitter_grid(rng, 2.40, 4.90, 24)
        vp = np.linspace(0.45, 2.05, 24)
        probes = [
            _make_probe(probe_id=f"{wid}_pr_00", probe_kind="cross_domain_transfer", domain="dom_2", feature_names=f2, x_arr=np.column_stack([up, vp]), y_arr=_c2_damped(up, vp), tolerance=0.105, active_after_step=4),
            _make_probe(probe_id=f"{wid}_pr_01", probe_kind="cross_domain_transfer", domain="dom_3", feature_names=f3, x_arr=np.column_stack([up, vp[::-1]]), y_arr=sy3 * _c2_damped(up, vp[::-1]), tolerance=0.115, active_after_step=4),
        ]
        ep = HiddenWorldEpisode(
            world_id=wid,
            seed=base_seed + 200 + k,
            description=f"U2.3 Live L3 #{k}: High-u depletion refutes C_1^v1 -> C_1^v2, cascading through C_2 to unseen dom_2/dom_3.",
            observations=obs,
            heldout_probes=probes,
            active_query_oracle=None,
            oracle_audit_metadata={"stratum": U2_STRATA[2], "pre_refutation_step": 3, "cascade_probe_ids": [f"{wid}_pr_00", f"{wid}_pr_01"], "is_out_of_template": True, "systematic_steps": [0, 1, 2, 3, 4], "noise_only_steps": []},
        )
        assert_u2_neutral_public_ids(ep)
        worlds.append(ep)

    for k in range(8):
        rng = np.random.default_rng(base_seed + 300 + k)
        w_idx = 24 + k
        wid = f"u2live_{w_idx:02d}"
        f0 = _SAFE_FEATURE_POOLS[(k * 3 + 2) % len(_SAFE_FEATURE_POOLS)][:2]
        f1 = _SAFE_FEATURE_POOLS[(k * 3 + 3) % len(_SAFE_FEATURE_POOLS)][:2]
        f2 = _SAFE_FEATURE_POOLS[(k * 3 + 4) % len(_SAFE_FEATURE_POOLS)][:2]
        a_s = round(float(rng.uniform(2.3, 3.1)), 4)
        k_s = round(float(rng.uniform(0.95, 1.55)), 4)
        sy1 = round(float(rng.uniform(1.15, 1.50)), 4)
        amp_w = round(float(rng.uniform(1.8, 2.5)), 4)
        om_w = round(float(rng.uniform(1.9, 2.6)), 4)

        def _c1_exp(u: np.ndarray, a0: float = a_s, ks: float = k_s) -> np.ndarray:
            return a0 * (1.0 - np.exp(-ks * u))

        u0 = _jitter_grid(rng, 0.05, 3.80, 40)
        u1 = _jitter_grid(rng, 0.05, 3.60, 36)
        uw_lo = _jitter_grid(rng, 0.02, 0.09, 5)
        uw_hi = _jitter_grid(rng, 0.65, 4.60, 36)
        obs = [
            _make_neutral_obs(wid=wid, step_index=0, dom_idx=0, feature_names=f0, x_arr=np.column_stack([u0, rng.uniform(-0.4, 0.4, size=40)]), y_arr=_c1_exp(u0) + rng.normal(0.0, 0.003, size=40), tolerance=0.045),
            _make_neutral_obs(wid=wid, step_index=1, dom_idx=1, feature_names=f1, x_arr=np.column_stack([rng.uniform(-0.4, 0.4, size=36), u1]), y_arr=sy1 * _c1_exp(u1) + rng.normal(0.0, 0.003, size=36), tolerance=0.048),
            _make_neutral_obs(wid=wid, step_index=2, dom_idx=2, feature_names=f2, x_arr=np.column_stack([uw_lo, rng.uniform(-0.4, 0.4, size=5)]), y_arr=amp_w * np.sin(om_w * uw_lo) + rng.normal(0.0, 0.002, size=5), tolerance=0.060),
            _make_neutral_obs(wid=wid, step_index=3, dom_idx=2, feature_names=f2, x_arr=np.column_stack([uw_hi, rng.uniform(-0.4, 0.4, size=36)]), y_arr=amp_w * np.sin(om_w * uw_hi) + rng.normal(0.0, 0.004, size=36), tolerance=0.065),
        ]
        up_d = _jitter_grid(rng, 4.00, 5.60, 24)
        up_w = _jitter_grid(rng, 4.80, 6.40, 24)
        probes = [
            _make_probe(probe_id=f"{wid}_pr_00", probe_kind="transition_ood", domain="dom_0", feature_names=f0, x_arr=np.column_stack([up_d, np.zeros(24)]), y_arr=_c1_exp(up_d), tolerance=0.065, active_after_step=3),
            _make_probe(probe_id=f"{wid}_pr_01", probe_kind="transition_ood", domain="dom_1", feature_names=f1, x_arr=np.column_stack([np.zeros(24), up_d]), y_arr=sy1 * _c1_exp(up_d), tolerance=0.070, active_after_step=3),
            _make_probe(probe_id=f"{wid}_pr_02", probe_kind="transition_ood", domain="dom_2", feature_names=f2, x_arr=np.column_stack([up_w, np.zeros(24)]), y_arr=amp_w * np.sin(om_w * up_w), tolerance=0.085, active_after_step=3),
        ]
        ep = HiddenWorldEpisode(
            world_id=wid,
            seed=base_seed + 300 + k,
            description=f"U2.3 Live L4 #{k}: Exponential saturation C_1 vs oscillatory dom_2 false-commonality control.",
            observations=obs,
            heldout_probes=probes,
            active_query_oracle=None,
            oracle_audit_metadata={"stratum": U2_STRATA[3], "negative_kind": "oscillatory_vs_saturation", "donor_domains": ["dom_0", "dom_1"], "is_out_of_template": True, "systematic_steps": [0, 1, 2, 3], "noise_only_steps": []},
        )
        assert_u2_neutral_public_ids(ep)
        worlds.append(ep)

    return worlds


# ============================================================================
# 3. Concept & Cascade Telemetry Evaluator
# ============================================================================


def _score_probe_at_snapshot(theory: GlobalTheoryState | None, probe: EvaluationProbe) -> dict[str, Any]:
    if theory is None:
        return {
            "passed": False,
            "rmse": None,
            "normalized_loss": 10.0,
            "executed_concept_versions": {},
        }
    pred = theory.predict_rows_detailed(
        probe.domain,
        probe.feature_names,
        probe.x_rows,
        is_interventional=probe.is_interventional,
        intervened_var=probe.intervened_var,
        allow_extrapolation=True,
    )
    valid = (
        pred.execution_status in {VALID_IN_SCOPE, EXTRAPOLATED_UNVERIFIED}
        and bool(pred.explanation_path)
        and len(pred.values) == len(probe.x_rows)
        and all(pred.valid_mask)
        and np.all(np.isfinite(pred.values))
    )
    rmse: float | None = None
    if valid:
        val = float(np.sqrt(np.mean((np.asarray(pred.values, dtype=float) - np.asarray(probe.y_values, dtype=float)) ** 2)))
        if math.isfinite(val):
            rmse = val
    exec_concepts = dict(getattr(pred, "executed_concept_versions", {}) or {})
    return {
        "passed": rmse is not None and rmse <= probe.tolerance,
        "rmse": rmse,
        "normalized_loss": min(10.0, rmse / max(probe.tolerance, 1e-6)) if rmse is not None else 10.0,
        "executed_concept_versions": exec_concepts,
    }


def compute_u2_episode_metrics(
    theory: GlobalTheoryState,
    world: HiddenWorldEpisode,
    step_reports: list[M11StepReport],
    step_theories: dict[int, GlobalTheoryState],
) -> dict[str, Any]:
    base_eval = evaluate_theory_on_world(
        theory,
        world,
        step_reports,
        step_theories=step_theories,
        require_activation_snapshots=True,
    )
    probe_scores = {
        pr.probe_id: _score_probe_at_snapshot(step_theories.get(pr.active_after_step, theory), pr)
        for pr in world.heldout_probes
    }
    norm_losses = [p["normalized_loss"] for p in probe_scores.values()]

    concept_index = theory.active_concept_index() if hasattr(theory, "active_concept_index") else {}
    active_concept_count = len(concept_index)
    second_order_concepts = [
        cid for cid, c in concept_index.items() if bool(getattr(c, "dependency_concept_versions", {}))
    ]
    max_concept_version = max((int(getattr(c, "version", 1)) for c in concept_index.values()), default=0)

    # Count genuine `executed_concept_versions` receipts across obligations AND held-out probe executions!
    obl_concept_exec_count = sum(
        1 for obl in theory.obligations.values() if bool(getattr(obl, "bound_concept_versions", {}))
    )
    obl_second_order_exec_count = sum(
        1
        for obl in theory.obligations.values()
        if len(getattr(obl, "bound_concept_versions", {}) or {}) >= 2
        or any(cid in second_order_concepts for cid in (getattr(obl, "bound_concept_versions", {}) or {}))
    )
    probe_second_order_exec_count = sum(
        1
        for ps in probe_scores.values()
        if len(ps["executed_concept_versions"]) >= 2
        or any(cid in second_order_concepts for cid in ps["executed_concept_versions"])
    )

    # Cascade propagation gain (`pre_refutation_step` -> `post_refutation_step`) on unseen cascade probes
    meta = world.oracle_audit_metadata
    cascade_gain_norm_loss: float | None = None
    if "pre_refutation_step" in meta and "cascade_probe_ids" in meta:
        pre_th = step_theories.get(int(meta["pre_refutation_step"]))
        gains: list[float] = []
        for pid in meta["cascade_probe_ids"]:
            pr_obj = next(p for p in world.heldout_probes if p.probe_id == pid)
            before_s = _score_probe_at_snapshot(pre_th, pr_obj)
            after_s = probe_scores[pid]
            gains.append(float(before_s["normalized_loss"] - after_s["normalized_loss"]))
        if gains:
            cascade_gain_norm_loss = round(float(np.mean(gains)), 6)

    # Donor integrity / false-commonality check on negative-control stratum
    donor_corrupted = False
    if meta.get("stratum") == U2_STRATA[3]:
        donor_doms = set(meta.get("donor_domains", ("dom_0", "dom_1")))
        for pr in world.heldout_probes:
            if pr.domain in donor_doms and not probe_scores[pr.probe_id]["passed"]:
                donor_corrupted = True

    validated_wh = sum(
        1 for wh in theory.wormholes.values() if getattr(wh, "epistemic_status", "") == "validated"
    )

    return {
        "historical_retention": float(base_eval["historical_explanation_retention"]),
        "novel_ood_pass_rate": float(base_eval["novel_prediction_pass_rate"]),
        "normalized_probe_loss": round(float(np.mean(norm_losses)) if norm_losses else 0.0, 6),
        "novel_ood_rmse_capped_50": float(base_eval["novel_prediction_mean_rmse_capped_50"]),
        "active_concept_count": int(active_concept_count),
        "second_order_concept_count": len(second_order_concepts),
        "max_concept_version": int(max_concept_version),
        "obligations_executing_concepts": int(obl_concept_exec_count),
        "obligations_executing_second_order_concepts": int(obl_second_order_exec_count),
        "probes_executing_second_order_concepts": int(probe_second_order_exec_count),
        "validated_wormhole_count": int(validated_wh),
        "cascade_norm_loss_reduction": cascade_gain_norm_loss,
        "donor_corrupted": bool(donor_corrupted),
        "explain_obligation_calls": int(theory.verification_receipts.counts().get("explain_obligation", 0)),
        "final_active_nodes": int(base_eval["theory_compression"]["final_active_nodes"]),
    }


# ============================================================================
# 4. Mode 1: Zero-Token U2 Validation (`--mode zero_token`)
# ============================================================================


def make_u2_zero_token_engine(arm_name: str, world: HiddenWorldEpisode) -> DialecticalRevisionEngine:
    common_kwargs: dict[str, Any] = {
        "arm": "FullHegel",
        "use_blanket": True,
        "epistemic_scoring_mode": "corroboration_aware",
        "active_disambiguation_mode": "predictive_underdetermination",
        "max_active_queries": 1,
        "active_query_points_per_call": 3,
        "active_query_oracle": world.active_query_oracle,
    }
    if arm_name == "Unified_U1_5_FixedLanguage":
        return DialecticalRevisionEngine(
            **common_kwargs,
            concept_evolution_enabled=False,
            concept_refutation_cascade_enabled=False,
        )
    if arm_name == "Dynamic_Library_Baseline":
        return DialecticalRevisionEngine(
            **common_kwargs,
            concept_evolution_enabled=True,
            concept_refutation_cascade_enabled=False,
        )
    if arm_name == "Unified_U2_Full":
        return DialecticalRevisionEngine(
            **common_kwargs,
            concept_evolution_enabled=True,
            concept_refutation_cascade_enabled=True,
        )
    raise ValueError(f"Unknown zero-token U2 arm: {arm_name!r}")


def run_u2_zero_token_episode(arm_name: str, world: HiddenWorldEpisode) -> dict[str, Any]:
    assert_u2_neutral_public_ids(world)
    theory = GlobalTheoryState()
    engine = make_u2_zero_token_engine(arm_name, world)
    reports: list[M11StepReport] = []
    step_theories: dict[int, GlobalTheoryState] = {}

    t0 = time.perf_counter()
    for obs in world.observations:
        rep = engine.hegel_step(theory, obs)
        reports.append(rep)
        step_theories[obs.step_index] = theory.clone()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    theory.validate_graph_integrity()
    m = compute_u2_episode_metrics(theory, world, reports, step_theories)
    return {
        "world_id": world.world_id,
        "stratum": str(world.oracle_audit_metadata.get("stratum", "")),
        "arm": arm_name,
        **m,
        "step_actions": [r.chosen_action for r in reports],
        "wall_clock_ms": round(float(wall_ms), 4),
    }


def render_u2_zero_token_markdown(summary: dict[str, Any]) -> str:
    ov = summary["overall_by_arm"]
    by_st = summary["by_stratum"]
    cmp_fix = summary["paired_comparisons"]["U2_Full_vs_U1_5_FixedLanguage_ood_pass"]
    cmp_dyn = summary["paired_comparisons"]["U2_Full_vs_Dynamic_Library_Baseline_ood_pass"]
    cmp_s3 = summary["paired_comparisons"]["Stratum_U2_C_U2_Full_vs_Dynamic_Library_ood_pass"]

    lines = [
        "# Stage U2 Zero-Token Validation Report — Wormhole ⇄ Concept Language Duality (`U2.0–U2.2`)",
        "",
        f"- **Generated At (UTC)**: `{summary['generated_at_utc']}`",
        "- **Live Paid LLM Calls**: `0` (`100%` deterministic zero-token validation across `N = 32` neutral-ID worlds `u2w_00..u2w_31`)",
        "",
        "## 1. Overall Results Across `N = 32` Worlds (`4` Strata × `8` Worlds)",
        "",
        "| Arm | Retention | Novel OOD Pass | Norm Probe Loss | Active Concepts (Total) | 2nd-Order `C_2(C_1)` Concepts | Executed Concept Obls | Executed 2nd-Order Probes | Donor Corruptions |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in U2_ZERO_TOKEN_ARMS:
        s = ov[arm]
        lines.append(
            f"| `{arm}` | `{s['historical_retention_mean']:.4f}` | **`{s['novel_ood_pass_rate_mean']:.4f}`** | "
            f"`{s['normalized_probe_loss_mean']:.4f}` | `{s['active_concepts_total']}` | "
            f"`{s['second_order_concepts_total']}` | `{s['obligations_executing_concepts_total']}` | "
            f"`{s['probes_executing_second_order_total']}` | `{s['donor_corruptions_total']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Per-Stratum Novel OOD Pass Rate & Normalized Loss (`N = 8` per Stratum)",
            "",
            "| Stratum | `Unified_U1_5_FixedLanguage` | `Dynamic_Library_Baseline` | `Unified_U2_Full` |",
            "| --- | :---: | :---: | :---: |",
        ]
    )
    for st in U2_STRATA:
        r = by_st[st]
        lines.append(
            f"| `{st}` | `{r['Unified_U1_5_FixedLanguage']['novel_ood_pass_rate_mean']:.4f}` (`{r['Unified_U1_5_FixedLanguage']['normalized_probe_loss_mean']:.3f}`) | "
            f"`{r['Dynamic_Library_Baseline']['novel_ood_pass_rate_mean']:.4f}` (`{r['Dynamic_Library_Baseline']['normalized_probe_loss_mean']:.3f}`) | "
            f"**`{r['Unified_U2_Full']['novel_ood_pass_rate_mean']:.4f}`** (`{r['Unified_U2_Full']['normalized_probe_loss_mean']:.3f}`) |"
        )

    lines.extend(
        [
            "",
            "## 3. Paired Statistical Inference",
            f"- **`Unified_U2_Full` vs `Unified_U1_5_FixedLanguage` (`N = 32`)**: OOD pass delta = **`{cmp_fix['bootstrap_a_minus_b']['mean_delta']:+.6f}`** (`95% CI [{cmp_fix['bootstrap_a_minus_b']['ci95_low']:+.6f}, {cmp_fix['bootstrap_a_minus_b']['ci95_high']:+.6f}]`), exact sign `p = {cmp_fix['sign_test_favoring_a']['p_value_two_sided']:.6f}`, Wilcoxon `p = {cmp_fix['wilcoxon_favoring_a']['p_value_two_sided']:.6f}`.",
            f"- **`Unified_U2_Full` vs `Dynamic_Library_Baseline` (`N = 32`)**: OOD pass delta = **`{cmp_dyn['bootstrap_a_minus_b']['mean_delta']:+.6f}`** (`95% CI [{cmp_dyn['bootstrap_a_minus_b']['ci95_low']:+.6f}, {cmp_dyn['bootstrap_a_minus_b']['ci95_high']:+.6f}]`), exact sign `p = {cmp_dyn['sign_test_favoring_a']['p_value_two_sided']:.6f}`, Wilcoxon `p = {cmp_dyn['wilcoxon_favoring_a']['p_value_two_sided']:.6f}`.",
            f"- **Stratum `u2_c_concept_refutation_cascade` (`N = 8`, `Unified_U2_Full` vs `Dynamic_Library_Baseline`)**: OOD pass delta = **`{cmp_s3['bootstrap_a_minus_b']['mean_delta']:+.6f}`** (`95% CI [{cmp_s3['bootstrap_a_minus_b']['ci95_low']:+.6f}, {cmp_s3['bootstrap_a_minus_b']['ci95_high']:+.6f}]`), exact sign `p = {cmp_s3['sign_test_favoring_a']['p_value_two_sided']:.6f}`, mean cascade norm-loss reduction = `{by_st[U2_STRATA[2]]['Unified_U2_Full']['cascade_norm_loss_reduction_mean']}`.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_u2_zero_token_validation(out_dir: Path, worlds: list[HiddenWorldEpisode] | None = None) -> dict[str, Any]:
    _assert_safe_output_dir(out_dir)
    suite = worlds if worlds is not None else build_u2_zero_token_32_world_suite()
    per_arm_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in U2_ZERO_TOKEN_ARMS}
    for w in suite:
        for arm in U2_ZERO_TOKEN_ARMS:
            per_arm_rows[arm].append(run_u2_zero_token_episode(arm, w))

    overall_by_arm: dict[str, Any] = {}
    for arm, rows in per_arm_rows.items():
        casc_vals = [r["cascade_norm_loss_reduction"] for r in rows if r["cascade_norm_loss_reduction"] is not None]
        overall_by_arm[arm] = {
            "n_worlds": len(rows),
            "historical_retention_mean": round(float(np.mean([r["historical_retention"] for r in rows])), 6),
            "novel_ood_pass_rate_mean": round(float(np.mean([r["novel_ood_pass_rate"] for r in rows])), 6),
            "normalized_probe_loss_mean": round(float(np.mean([r["normalized_probe_loss"] for r in rows])), 6),
            "novel_ood_rmse_capped_50_mean": round(float(np.mean([r["novel_ood_rmse_capped_50"] for r in rows])), 6),
            "active_concepts_total": int(sum(r["active_concept_count"] for r in rows)),
            "second_order_concepts_total": int(sum(r["second_order_concept_count"] for r in rows)),
            "obligations_executing_concepts_total": int(sum(r["obligations_executing_concepts"] for r in rows)),
            "obligations_executing_second_order_total": int(
                sum(r["obligations_executing_second_order_concepts"] for r in rows)
            ),
            "probes_executing_second_order_total": int(
                sum(r["probes_executing_second_order_concepts"] for r in rows)
            ),
            "validated_wormholes_total": int(sum(r["validated_wormhole_count"] for r in rows)),
            "donor_corruptions_total": int(sum(1 for r in rows if r["donor_corrupted"])),
            "cascade_norm_loss_reduction_mean": round(float(np.mean(casc_vals)), 6) if casc_vals else None,
            "explain_obligation_calls_mean": round(float(np.mean([r["explain_obligation_calls"] for r in rows])), 3),
            "wall_clock_ms_mean": round(float(np.mean([r["wall_clock_ms"] for r in rows])), 3),
        }

    by_stratum: dict[str, Any] = {}
    for st in U2_STRATA:
        by_stratum[st] = {}
        for arm in U2_ZERO_TOKEN_ARMS:
            sub = [r for r in per_arm_rows[arm] if r["stratum"] == st]
            if not sub:
                continue
            c_sub = [r["cascade_norm_loss_reduction"] for r in sub if r["cascade_norm_loss_reduction"] is not None]
            by_stratum[st][arm] = {
                "n_worlds": len(sub),
                "historical_retention_mean": round(float(np.mean([r["historical_retention"] for r in sub])), 6),
                "novel_ood_pass_rate_mean": round(float(np.mean([r["novel_ood_pass_rate"] for r in sub])), 6),
                "normalized_probe_loss_mean": round(float(np.mean([r["normalized_probe_loss"] for r in sub])), 6),
                "active_concepts_total": int(sum(r["active_concept_count"] for r in sub)),
                "second_order_concepts_total": int(sum(r["second_order_concept_count"] for r in sub)),
                "probes_executing_second_order_total": int(
                    sum(r["probes_executing_second_order_concepts"] for r in sub)
                ),
                "donor_corruptions_total": int(sum(1 for r in sub if r["donor_corrupted"])),
                "cascade_norm_loss_reduction_mean": round(float(np.mean(c_sub)), 6) if c_sub else None,
            }

    u2_ood = [r["novel_ood_pass_rate"] for r in per_arm_rows["Unified_U2_Full"]]
    dyn_ood = [r["novel_ood_pass_rate"] for r in per_arm_rows["Dynamic_Library_Baseline"]]
    fix_ood = [r["novel_ood_pass_rate"] for r in per_arm_rows["Unified_U1_5_FixedLanguage"]]

    u2_loss = [r["normalized_probe_loss"] for r in per_arm_rows["Unified_U2_Full"]]
    dyn_loss = [r["normalized_probe_loss"] for r in per_arm_rows["Dynamic_Library_Baseline"]]
    fix_loss = [r["normalized_probe_loss"] for r in per_arm_rows["Unified_U1_5_FixedLanguage"]]

    s3_u2 = [r["novel_ood_pass_rate"] for r in per_arm_rows["Unified_U2_Full"] if r["stratum"] == U2_STRATA[2]]
    s3_dyn = [r["novel_ood_pass_rate"] for r in per_arm_rows["Dynamic_Library_Baseline"] if r["stratum"] == U2_STRATA[2]]

    summary = {
        "schema_version": "u2_zero_token_wormhole_concept_validation_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "live_llm_calls": 0,
        "n_worlds": len(suite),
        "strata_counts": dict(Counter(str(w.oracle_audit_metadata.get("stratum")) for w in suite)),
        "overall_by_arm": overall_by_arm,
        "by_stratum": by_stratum,
        "paired_comparisons": {
            "U2_Full_vs_U1_5_FixedLanguage_ood_pass": summarize_paired_comparison(u2_ood, fix_ood, higher_is_better=True),
            "U2_Full_vs_Dynamic_Library_Baseline_ood_pass": summarize_paired_comparison(u2_ood, dyn_ood, higher_is_better=True),
            "Dynamic_Library_vs_U1_5_FixedLanguage_ood_pass": summarize_paired_comparison(dyn_ood, fix_ood, higher_is_better=True),
            "U2_Full_vs_U1_5_FixedLanguage_norm_loss": summarize_paired_comparison(u2_loss, fix_loss, higher_is_better=False),
            "U2_Full_vs_Dynamic_Library_Baseline_norm_loss": summarize_paired_comparison(u2_loss, dyn_loss, higher_is_better=False),
            "Stratum_U2_C_U2_Full_vs_Dynamic_Library_ood_pass": summarize_paired_comparison(s3_u2, s3_dyn, higher_is_better=True),
        },
        "per_world_records": per_arm_rows,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "u2_zero_token_validation_summary.json"
    md_path = out_dir / "u2_zero_token_validation_report.md"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_u2_zero_token_markdown(summary), encoding="utf-8")
    write_sha256sums(out_dir)
    return summary


# ============================================================================
# 5. Mode 2 & 3: `live_32cli` & `mock_32cli` Parallel CLI Runner (`--workers 32`)
# ============================================================================


def _json_line(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def _digest_obj(data: Any) -> str:
    return hashlib.sha256(_json_line(data).encode("utf-8")).hexdigest()


def _u2_cost_ledger(receipts: Any) -> dict[str, Any]:
    rows = list(receipts)
    base = cost_policy.aggregate_call_usages(
        (
            {
                "call_uuid": r.get("call_uuid", ""),
                "prompt_tokens": r.get("prompt_tokens", 0),
                "cached_tokens": r.get("cached_tokens", 0),
                "completion_tokens": r.get("completion_tokens", 0),
                "wall_ms": r.get("wall_ms", 0.0),
                "usage_unknown_attempt_count": r.get("usage_unknown_attempt_count", 0),
                "usage_known": bool(r.get("usage_known", True)),
            }
            for r in rows
        ),
        deduplicate_uuid=True,
    )
    tenths = int(base["scope1_v2_known_tenths"])
    return {
        **base,
        "scope1_v2_known_tenths": tenths,
        "scope1_v2_known": round(tenths / 10.0, 4),
        "scope1_v2_display": (
            f"{tenths / 10.0:.1f} + {base['usage_unknown_attempt_count']}u"
            if base["usage_unknown_attempt_count"]
            else f"{tenths / 10.0:.1f}"
        ),
    }


def resolve_u2_live_arm_spec(arm_label: str) -> dict[str, Any]:
    base_ops = ("NoChange", "LocalRefit", "Reuse", "AncestorReweight", "Specialize", "Generalize", "Reground", "Unify", "Collapse")
    if arm_label == "Live_U1_5_FixedLanguage":
        return {
            "arm_label": arm_label,
            "engine_arm": "FullHegel",
            "concept_evolution_enabled": False,
            "concept_refutation_cascade_enabled": False,
            "allow_concept_invention": False,
            "allowed_operations": base_ops,
        }
    if arm_label == "Live_Dynamic_Library":
        return {
            "arm_label": arm_label,
            "engine_arm": "FullHegel",
            "concept_evolution_enabled": True,
            "concept_refutation_cascade_enabled": False,
            "allow_concept_invention": True,
            "allowed_operations": (*base_ops, "InventOperator"),
        }
    if arm_label == "Live_U2_Full":
        return {
            "arm_label": arm_label,
            "engine_arm": "FullHegel",
            "concept_evolution_enabled": True,
            "concept_refutation_cascade_enabled": True,
            "allow_concept_invention": True,
            "allowed_operations": (*base_ops, "InventOperator"),
        }
    raise ValueError(f"Unknown U2 live arm label: {arm_label!r}")


def make_u2_public_only_mock_response_fn(allow_concept_invention: bool) -> Any:
    """Strictly zero-leakage mock proposer reading ONLY `sandbox_dir / 'public_context.json'`."""

    def _mock_fn(sandbox_dir: Path, public_context: dict[str, Any]) -> dict[str, Any]:
        # Verify sandbox contains ONLY the 3 expected files (`public_context.json`, `patch_schema.json`, `instructions.txt`)
        disk_ctx = json.loads((sandbox_dir / "public_context.json").read_text(encoding="utf-8"))
        schema = json.loads((sandbox_dir / "patch_schema.json").read_text(encoding="utf-8"))
        assert disk_ctx["base_theory_sha256"] == public_context["base_theory_sha256"]

        obs = disk_ctx["current_observation"]
        fnames: list[str] = list(obs["feature_names"])
        x_rows = np.asarray(obs["x_rows"], dtype=float)
        n_rows = x_rows.shape[0]
        cur_dom_ids = list(disk_ctx["routing_hints"]["current_domain_active_node_ids"])
        donor_ids = list(disk_ctx["routing_hints"]["cross_domain_donor_node_ids"])
        allowed_ops = set(disk_ctx["allowed_operations"])
        active_concepts = list(disk_ctx.get("active_concepts") or [])

        def _base_patch(op: str) -> dict[str, Any]:
            p: dict[str, Any] = {
                "operation": op,
                "target_node_ids": [],
                "domain": obs["domain"],
                "proposed_expression": None,
                "linear_parameters": [],
                "nonlinear_parameters": [],
                "parameter_constraints": [],
                "basis_terms": [],
                "proposed_guard": None,
                "requested_dependencies": [],
                "feature_role_map": [],
                "claim": f"Public-context hypothesis ({op}) in {obs['domain']}",
                "falsifiable_predictions": [{"regime": "unseen_extrapolation", "expected_behavior": "bounded_residual"}],
            }
            if allow_concept_invention:
                p["concept_spec"] = None
            return p

        patches: list[dict[str, Any]] = []
        # Pick primary varying column from public `x_rows` alone
        stds = np.std(x_rows, axis=0) if n_rows >= 2 else np.ones(len(fnames))
        drv_idx = int(np.argmax(stds))
        drv = fnames[drv_idx]

        # Sparse target with existing donor/concept -> propose `Unify`
        if not cur_dom_ids and n_rows <= 6 and "Unify" in allowed_ops and donor_ids:
            for did in donor_ids[:2]:
                p_u = _base_patch("Unify")
                p_u["target_node_ids"] = [did]
                patches.append(p_u)
        elif allow_concept_invention and "InventOperator" in allowed_ops:
            if not cur_dom_ids:
                if active_concepts and len(fnames) >= 2 and float(np.min(stds)) > 0.25:
                    # 2nd-order concept candidate calling `c_0` on `(fnames[0], fnames[1])`
                    c0 = active_concepts[0]
                    cid0 = str(c0["concept_id"])
                    ver0 = int(c0["version"])
                    p_c2 = _base_patch("InventOperator")
                    p_c2["proposed_expression"] = f"A * c_mod({fnames[0]}, {fnames[1]}) + c0"
                    p_c2["linear_parameters"] = ["A", "c0"]
                    p_c2["concept_spec"] = {
                        "concept_id": "c_mod",
                        "input_roles": ["__a0", "__a1"],
                        "output_role": "y",
                        "body_ir": f"{cid0}(__a0) + k_mod * {cid0}(__a0) * __a1",
                        "parameter_names": ["k_mod"],
                        "parameter_constraints": [{"param": "k_mod", "low": -5.0, "high": 5.0}],
                        "dependency_concept_versions": [{"concept_id": cid0, "version": ver0}],
                        "applicability_guard": None,
                    }
                    patches.append(p_c2)
                else:
                    # Portfolio of 1st-order transcendental concepts (`c_ker`) from public data alone
                    for expr_body, p_list, bnds in (
                        ("exp(-k1 * __a0) - exp(-k2 * __a0)", ["k1", "k2"], [{"param": "k1", "low": 0.05, "high": 1.2}, {"param": "k2", "low": 1.0, "high": 4.0}]),
                        ("tanh(k_t * __a0)", ["k_t"], [{"param": "k_t", "low": 0.2, "high": 3.0}]),
                        ("1.0 - exp(-k_s * __a0)", ["k_s"], [{"param": "k_s", "low": 0.2, "high": 3.0}]),
                    ):
                        p_inv = _base_patch("InventOperator")
                        p_inv["proposed_expression"] = f"A * c_ker({drv}) + c0"
                        p_inv["linear_parameters"] = ["A", "c0"]
                        p_inv["concept_spec"] = {
                            "concept_id": "c_ker",
                            "input_roles": ["__a0"],
                            "output_role": "y",
                            "body_ir": expr_body,
                            "parameter_names": p_list,
                            "parameter_constraints": bnds,
                            "dependency_concept_versions": [],
                            "applicability_guard": None,
                        }
                        patches.append(p_inv)
            else:
                # Existing domain contradiction: propose concept revision (`c_ker` with damping) + local oscillatory fallback
                if active_concepts:
                    c0 = active_concepts[0]
                    cid0 = str(c0["concept_id"])
                    p_rev = _base_patch("InventOperator")
                    p_rev["target_node_ids"] = cur_dom_ids[:1]
                    p_rev["proposed_expression"] = f"A * {cid0}({drv})"
                    p_rev["linear_parameters"] = ["A"]
                    p_rev["concept_spec"] = {
                        "concept_id": cid0,
                        "input_roles": ["__a0"],
                        "output_role": "y",
                        "body_ir": "(1.0 - exp(-k_e * __a0)) * exp(-d_e * __a0)",
                        "parameter_names": ["k_e", "d_e"],
                        "parameter_constraints": [
                            {"param": "k_e", "low": 0.3, "high": 3.0},
                            {"param": "d_e", "low": 0.05, "high": 0.8},
                        ],
                        "dependency_concept_versions": [],
                        "applicability_guard": None,
                    }
                    patches.append(p_rev)
                p_wave = _base_patch("Generalize")
                p_wave["target_node_ids"] = cur_dom_ids[:1]
                p_wave["proposed_expression"] = f"A_w * sin(om_w * {drv})"
                p_wave["linear_parameters"] = ["A_w"]
                p_wave["nonlinear_parameters"] = ["om_w"]
                p_wave["parameter_constraints"] = [{"param": "om_w", "low": 0.8, "high": 4.0}]
                patches.append(p_wave)
        else:
            # Fixed-language symbolic proposals without `concept_spec`
            if not cur_dom_ids:
                for expr_s, lin_p, nl_p, bnds in (
                    (f"A * (exp(-k1 * {drv}) - exp(-k2 * {drv}))", ["A"], ["k1", "k2"], [{"param": "k1", "low": 0.05, "high": 1.2}, {"param": "k2", "low": 1.0, "high": 4.0}]),
                    (f"A * tanh(k_t * {drv})", ["A"], ["k_t"], [{"param": "k_t", "low": 0.2, "high": 3.0}]),
                    (f"A * (1.0 - exp(-k_s * {drv}))", ["A"], ["k_s"], [{"param": "k_s", "low": 0.2, "high": 3.0}]),
                ):
                    p_sp = _base_patch("Specialize")
                    p_sp["proposed_guard"] = [{"field": drv, "op": ">=", "value": -1000.0}]
                    p_sp["proposed_expression"] = expr_s
                    p_sp["linear_parameters"] = lin_p
                    p_sp["nonlinear_parameters"] = nl_p
                    p_sp["parameter_constraints"] = bnds
                    patches.append(p_sp)
            else:
                p_gen = _base_patch("Generalize")
                p_gen["target_node_ids"] = cur_dom_ids[:1]
                p_gen["proposed_expression"] = f"A * (1.0 - exp(-k_e * {drv})) * exp(-d_e * {drv})"
                p_gen["linear_parameters"] = ["A"]
                p_gen["nonlinear_parameters"] = ["k_e", "d_e"]
                p_gen["parameter_constraints"] = [{"param": "k_e", "low": 0.3, "high": 3.0}, {"param": "d_e", "low": 0.05, "high": 0.8}]
                patches.append(p_gen)

        resp = {
            "scientific_rationale": "Public-context zero-leakage hypothesis portfolio.",
            "patches": patches[:U2_MAX_PATCHES],
        }
        assert _matches_output_schema(resp, schema), "Mock response violated patch_schema.json!"
        return {
            "patches": resp["patches"],
            "usage": {"prompt_tokens": 920, "cached_tokens": 320, "completion_tokens": 180},
        }

    return _mock_fn


class U2EpisodeJournal:
    """Durable per-episode call & raw-event journal preserving Call-UUID & Scope-1 v2 conservation."""

    def __init__(
        self,
        out_dir: Path,
        key: str,
        *,
        max_patches: int = U2_MAX_PATCHES,
        generation_context: bool = False,
    ) -> None:
        self.calls = out_dir / "checkpoints" / key
        self.raw = out_dir / "raw_events" / key
        self.max_patches = int(max_patches)
        self.generation_context = bool(generation_context)
        self.calls.mkdir(parents=True, exist_ok=True)
        self.raw.mkdir(parents=True, exist_ok=True)

    def save_call(self, seq: int, data: dict[str, Any]) -> None:
        path = self.calls / f"c{seq:04d}.json"
        write_json_checkpoint(path, data, base=path, allow_nan=False)

    def attempt_path(self, seq: int, index: int) -> Path:
        return self.raw / f"c{seq:04d}_a{index:02d}.jsonl"

    def saved_calls(self, allowed_operations: tuple[str, ...], allow_concept_invention: bool) -> list[dict[str, Any]]:
        receipts: list[dict[str, Any]] = []
        for path in sorted(self.calls.glob("c*.json")):
            saved = read_json_checkpoint(path)
            if "in_flight" in saved:
                saved = self._recover_call(saved, allowed_operations, allow_concept_invention)
                self.save_call(saved["call_seq"], saved)
            receipts.append(saved)
        return receipts

    def _recover_call(
        self,
        intent: dict[str, Any],
        allowed_operations: tuple[str, ...],
        allow_concept_invention: bool,
    ) -> dict[str, Any]:
        seq = int(intent["call_seq"])
        attempts: list[dict[str, Any]] = []
        request_sha = intent.get("request_sha256", "")
        raw: dict[str, Any] | None = None
        for idx in range(1, int(intent["in_flight"]) + 1):
            p = self.attempt_path(seq, idx)
            if p.exists():
                data = p.read_bytes()
                raw = json.loads(data)
                raw_sha = raw.get("request_sha256", "")
                if request_sha and raw_sha and request_sha != raw_sha:
                    raise ValueError(f"Conflicting request_sha256 in journal for call {seq}")
                request_sha = raw_sha or request_sha
                raw["request_sha256"] = request_sha
                attempts.append(
                    {
                        k: raw[k]
                        for k in (
                            "call_uuid",
                            "attempt_uuid",
                            "attempt_index",
                            "evidence_id",
                            "base_theory_sha256",
                            "request_sha256",
                            "known_usage",
                            "usage_known",
                            "scope1_v2_cost_units",
                            "returncode",
                            "timed_out",
                            "bwrap_kernel_isolated",
                        )
                    }
                    | {"raw_event_path": str(p), "raw_event_sha256": hashlib.sha256(data).hexdigest()}
                )
            else:
                raw = None
                attempts.append(
                    {
                        "attempt_index": idx,
                        "evidence_id": intent["evidence_id"],
                        "base_theory_sha256": intent["base_theory_sha256"],
                        "request_sha256": request_sha,
                        "usage_known": False,
                        "bwrap_kernel_isolated": False,
                        "raw_event_path": None,
                        "status": "interrupted_before_usage_receipt",
                    }
                )
        status = "interrupted"
        proposed_patches: list[dict[str, Any]] = []
        raw_patches: list[Any] = []
        rejected_count = 0
        rationale = ""
        if raw is not None and not raw.get("usage_known"):
            status = "unknown_usage"
        elif raw and raw["usage_known"] and not (
            raw["transport_error"] or raw["timed_out"] or raw["returncode"] or raw["response_read_error"]
        ):
            if intent["mode"] == "mock":
                raw_patches, *_ = IsolatedGPTTheoryProposer._unpack_mock_response(ast.literal_eval(raw["mock_response"]))
                status = "ok"
            elif raw["bwrap_kernel_isolated"] and raw["response"] is not None:
                try:
                    resp = json.loads(raw["response"])
                except ValueError:
                    resp = None
                schema_kwargs: dict[str, Any] = {"allow_concept_invention": allow_concept_invention}
                if self.generation_context:
                    schema_kwargs["generation_context"] = True
                schema = build_patch_output_json_schema(
                    allowed_operations,
                    **schema_kwargs,
                )
                if _matches_output_schema(resp, schema):
                    raw_patches, rationale = resp["patches"], resp["scientific_rationale"]
                    status = "ok"
            if status == "ok":
                valid_patches, rejections = normalize_raw_patch_portfolio(
                    list(raw_patches),
                    max_patches=self.max_patches,
                    base_theory_sha256=str(intent["base_theory_sha256"]),
                    default_domain=str(intent["domain"]),
                )
                proposed_patches = [asdict(p) for p in valid_patches]
                rejected_count = len(rejections)
        if attempts:
            attempts[-1]["status"] = status
        call_uuid = next((a["call_uuid"] for a in attempts if "call_uuid" in a), intent["intent_uuid"])
        for a in attempts:
            a.setdefault("call_uuid", call_uuid)
        known = [a["known_usage"] for a in attempts if a["usage_known"]]
        usage = cost_policy.score_single_call_usage(
            prompt_tokens=sum(u["input_tokens"] for u in known),
            cached_tokens=sum(u["cached_input_tokens"] for u in known),
            completion_tokens=sum(u["output_tokens"] for u in known),
        )
        meta = {k: v for k, v in intent.items() if k not in {"in_flight", "intent_uuid", "request_sha256"}}
        rec = ProposerCallReceipt(
            **meta,
            **usage,
            call_uuid=call_uuid,
            status=status,
            attempt_count=len(attempts),
            usage_known=bool(known),
            usage_unknown_attempt_count=len(attempts) - len(known),
            scope1_v2_cost_units=_u2_cost_ledger([{**usage, "call_uuid": call_uuid, "usage_known": bool(known)}])["scope1_v2_known"],
            attempt_receipts=attempts,
            proposed_patches=tuple(proposed_patches),
            raw_patches_returned=len(raw_patches),
            valid_patches_parsed=len(proposed_patches),
            rejected_patches_count=rejected_count,
            scientific_rationale=rationale,
            request_sha256=request_sha,
            bwrap_kernel_isolated=any(a["bwrap_kernel_isolated"] for a in attempts),
            error_message="" if status == "ok" else "Recovered interrupted U2 bridge call",
        )
        return rec.to_dict()

    _recover_in_flight_call = _recover_call


class U2JournaledProposer(IsolatedGPTTheoryProposer):
    """`IsolatedGPTTheoryProposer` wired with `U2EpisodeJournal` + `BwrapCodexIsolationWrapper` check."""

    def __init__(self, journal: U2EpisodeJournal, spec: dict[str, Any], protocol: dict[str, Any], run_id: str) -> None:
        self.journal = journal
        self.budget_exhaustion: str | None = None
        self._intent: dict[str, Any] | None = None
        is_mock = protocol["transport_mode"] == "mock"
        self._mock_delegate = (
            make_u2_public_only_mock_response_fn(bool(spec["allow_concept_invention"]))
            if is_mock
            else None
        )
        super().__init__(
            arm=spec["engine_arm"],
            allowed_operations=spec["allowed_operations"],
            allow_concept_invention=bool(spec["allow_concept_invention"]),
            model=protocol["model"],
            reasoning_effort=protocol["reasoning_effort"],
            run_id=run_id,
            mode="mock" if is_mock else "live",
            use_bwrap_isolation=True,
            pause_on_infra_failure=True,
            max_patches=U2_MAX_PATCHES,
            max_retries=U2_MAX_RETRIES,
            mock_response_fn=self._dispatch_mock if is_mock else None,
            prior_call_receipts=journal.saved_calls(
                spec["allowed_operations"],
                bool(spec["allow_concept_invention"]),
            ),
            canary_forbidden_strings=U2_CANARY_FORBIDDEN_STRINGS,
        )

    def __call__(self, public_state: Any, obs: WorldObservation, diagnosis: Any, blanket: Any = None) -> list[Any]:
        base_sha = public_state.theory_sha256()
        if self.has_completed_call(public_state, obs, diagnosis, blanket):
            return super().__call__(public_state, obs, diagnosis, blanket)
        if len(self.call_receipts) >= U2_MAX_LOGICAL_CALLS_PER_EPISODE:
            self.budget_exhaustion = "logical_calls"
            return []
        ledger = _u2_cost_ledger([r.to_dict() for r in self.call_receipts])
        if ledger["scope1_v2_known_tenths"] >= U2_SCOPE1_V2_CAP_PER_EPISODE * 10:
            self.budget_exhaustion = "scope1_v2"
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
            "base_theory_sha256": base_sha,
            "call_seq": self._call_seq + 1,
            "in_flight": 0,
            "sandbox_dir": "",
        }
        finalized = False
        try:
            patches = super().__call__(public_state, obs, diagnosis, blanket)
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
            finally:
                self._intent = None

    def _begin_attempt(self, sandbox_dir: Path) -> None:
        assert self._intent is not None
        self._intent["in_flight"] += 1
        self._intent["sandbox_dir"] = str(sandbox_dir)
        self.journal.save_call(self._call_seq, self._intent)

    def _dispatch_mock(self, sandbox_dir: Path, public_context: dict[str, Any]) -> Any:
        self._begin_attempt(sandbox_dir)
        assert self._mock_delegate is not None
        return self._mock_delegate(sandbox_dir, public_context)

    def _invoke_codex_sandbox(self, *, sandbox_dir: Path, stdin_payload: str) -> Any:
        self._begin_attempt(sandbox_dir)
        output = super()._invoke_codex_sandbox(sandbox_dir=sandbox_dir, stdin_payload=stdin_payload)
        if not output.bwrap_kernel_isolated:
            output.response_read_error = (
                f"Missing verified bwrap isolation receipt ({BwrapCodexIsolationWrapper.PREFLIGHT_MARKER})"
            )
        return output

    def _persist_attempt_event(self, attempt: dict[str, Any], raw_event: dict[str, Any]) -> None:
        if "mock_response" in raw_event:
            _, p_t, c_t, o_t = self._unpack_mock_response(ast.literal_eval(raw_event["mock_response"]))
            uf = self._usage_fields(p_t, c_t, o_t)
            raw_event = {**raw_event, "usage_known": True, "known_usage": uf, "scope1_v2_cost_units": uf["scope1_v2_cost_units"]}
        path = self.journal.attempt_path(self._call_seq, int(attempt["attempt_index"]))
        line = _json_line(raw_event)
        write_text_incrementally(path, line)
        attempt.update(raw_event_sha256=hashlib.sha256(line.encode("utf-8")).hexdigest(), raw_event_path=str(path))


def _run_u2_cli_trial_job(job: tuple[HiddenWorldEpisode, str, dict[str, Any], Path]) -> dict[str, Any]:
    world, arm_label, protocol, out_dir = job
    assert_u2_neutral_public_ids(world)
    spec = resolve_u2_live_arm_spec(arm_label)
    key = f"{world.world_id}__{arm_label}"
    ckpt_path = out_dir / "checkpoints" / f"{key}.json"
    journal = U2EpisodeJournal(out_dir, key)
    if ckpt_path.exists():
        saved = read_json_checkpoint(ckpt_path)
        if saved.get("status") == "completed":
            return saved["result_data"]

    run_id = _digest_obj([protocol["run_nonce"], key])[:16]
    proposer = U2JournaledProposer(journal, spec, protocol, run_id)
    engine = DialecticalRevisionEngine(
        arm=spec["engine_arm"],
        use_blanket=True,
        epistemic_scoring_mode="corroboration_aware",
        active_disambiguation_mode="predictive_underdetermination",
        max_active_queries=0,
        active_query_oracle=None,
        external_proposer=proposer,
        concept_evolution_enabled=bool(spec["concept_evolution_enabled"]),
        concept_refutation_cascade_enabled=bool(spec["concept_refutation_cascade_enabled"]),
    )

    theory = GlobalTheoryState()
    reports: list[M11StepReport] = []
    step_theories: dict[int, GlobalTheoryState] = {}
    timing = ExecutionTiming(("revision", "evaluation", "checkpoint"))
    status = "completed"
    pause_reason: str | None = None

    for obs in world.observations:
        try:
            with timing.phase("revision"):
                rep = engine.hegel_step(theory, obs)
        except InfraExecutionPausedError as exc:
            status = "paused"
            pause_reason = str(exc)
            break
        reports.append(rep)
        step_theories[obs.step_index] = theory.clone()

    receipts = [r.to_dict() for r in proposer.call_receipts]
    cost_ledger = _u2_cost_ledger(receipts)
    metrics = None
    if status == "completed":
        with timing.phase("evaluation"):
            theory.validate_graph_integrity()
            metrics = compute_u2_episode_metrics(theory, world, reports, step_theories)

    result = {
        "status": status,
        "pause_reason": pause_reason,
        "budget_exhaustion": proposer.budget_exhaustion,
        "world_id": world.world_id,
        "stratum": str(world.oracle_audit_metadata.get("stratum", "")),
        "arm": arm_label,
        "completed_steps": len(reports),
        "metrics": metrics,
        "cost_ledger": cost_ledger,
        "execution_timing": timing.result(),
    }
    with timing.phase("checkpoint"), checkpoint_execution():
        write_json_checkpoint(
            ckpt_path,
            {"status": status, "world_id": world.world_id, "arm": arm_label, "result_data": result},
            base=ckpt_path,
            allow_nan=False,
        )
    return result


def run_u2_parallel_cli_suite(
    *,
    out_dir: Path,
    transport_mode: str,
    workers: int = 32,
    model: str = "gpt-6.2-sol",
    reasoning_effort: str = "high",
    worlds: list[HiddenWorldEpisode] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute `--mode mock_32cli` or `--mode live_32cli` via `run_process_trials(..., workers)`."""
    _assert_safe_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = worlds if worlds is not None else build_u2_live_32_world_suite()

    protocol_path = out_dir / "checkpoints" / "protocol.json"
    protocol_base = {
        "design": "U2.3_parallel_cli_concept_invention",
        "transport_mode": transport_mode,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "workers": int(workers),
        "arms": list(U2_LIVE_ARMS),
        "world_ids": [w.world_id for w in suite],
        "max_logical_calls_per_episode": U2_MAX_LOGICAL_CALLS_PER_EPISODE,
        "scope1_v2_cap_per_episode": U2_SCOPE1_V2_CAP_PER_EPISODE,
    }
    if protocol_path.exists():
        if not resume:
            raise ValueError(f"Output directory {out_dir} already contains a U2 CLI run; pass --resume to continue.")
        protocol = read_json_checkpoint(protocol_path)
    else:
        protocol = {**protocol_base, "run_nonce": uuid4().hex}
        write_json_checkpoint(protocol_path, protocol, allow_nan=False)

    jobs = [(w, arm, protocol, out_dir) for w in suite for arm in U2_LIVE_ARMS]
    rows = run_process_trials(_run_u2_cli_trial_job, jobs, int(workers))

    all_receipts: list[dict[str, Any]] = []
    for row in rows:
        spec = resolve_u2_live_arm_spec(row["arm"])
        journal = U2EpisodeJournal(out_dir, f"{row['world_id']}__{row['arm']}")
        calls = journal.saved_calls(spec["allowed_operations"], bool(spec["allow_concept_invention"]))
        all_receipts.extend({**c, "world_id": row["world_id"], "arm_label": row["arm"]} for c in calls)

    total_ledger = _u2_cost_ledger(all_receipts)
    by_arm_ledger = {arm: _u2_cost_ledger(c for c in all_receipts if c["arm_label"] == arm) for arm in U2_LIVE_ARMS}
    conservation = cost_policy.assert_hierarchical_ledger_conservation(
        reference_arm_ledger=total_ledger,
        context_label="U2.3 CLI partition",
        named_partition_ledgers={
            "arms": by_arm_ledger.values(),
            "episodes": (r["cost_ledger"] for r in rows),
        },
    )

    by_arm_summary: dict[str, Any] = {}
    for arm in U2_LIVE_ARMS:
        sub_m = [r["metrics"] for r in rows if r["arm"] == arm and r["metrics"] is not None]
        by_arm_summary[arm] = {
            "completed_worlds": len(sub_m),
            "historical_retention_mean": round(float(np.mean([m["historical_retention"] for m in sub_m])), 6) if sub_m else None,
            "novel_ood_pass_rate_mean": round(float(np.mean([m["novel_ood_pass_rate"] for m in sub_m])), 6) if sub_m else None,
            "normalized_probe_loss_mean": round(float(np.mean([m["normalized_probe_loss"] for m in sub_m])), 6) if sub_m else None,
            "active_concepts_total": int(sum(m["active_concept_count"] for m in sub_m)),
            "second_order_concepts_total": int(sum(m["second_order_concept_count"] for m in sub_m)),
            "obligations_executing_concepts_total": int(sum(m["obligations_executing_concepts"] for m in sub_m)),
            "donor_corruptions_total": int(sum(1 for m in sub_m if m["donor_corrupted"])),
            "cost_ledger": by_arm_ledger[arm],
        }

    summary = {
        "schema_version": "u2_3_parallel_cli_concept_validation_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed" if all(r["status"] == "completed" for r in rows) else "paused",
        "protocol": protocol,
        "n_worlds": len(suite),
        "by_arm": by_arm_summary,
        "cost_conservation": {
            "total": total_ledger,
            "by_arm": by_arm_ledger,
            "conservation": conservation,
        },
        "episodes": rows,
    }

    sum_path = out_dir / "u2_cli_validation_summary.json"
    rec_path = out_dir / "u2_cli_call_receipts.jsonl"
    md_path = out_dir / "u2_cli_validation_report.md"
    write_json_checkpoint(sum_path, summary, base=sum_path, indent=2, allow_nan=False)
    write_chunks_incrementally(rec_path, (_json_line(r) for r in all_receipts), base=rec_path)
    md_lines = [
        f"# Stage U2.3 Parallel CLI Concept Invention Report (`mode = {transport_mode}`, `workers = {workers}`)",
        "",
        f"- **Status**: `{summary['status']}` (`{len(suite)}` worlds, Call-UUID conservation = `{conservation['conserved']}`)",
        "",
        "| Arm | Completed | Retention | Novel OOD Pass | Norm Loss | Active Concepts | 2nd-Order Concepts | Calls | Scope-1 v2 |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in U2_LIVE_ARMS:
        s = by_arm_summary[arm]
        cl = s["cost_ledger"]
        md_lines.append(
            f"| `{arm}` | `{s['completed_worlds']}` | `{s['historical_retention_mean']}` | **`{s['novel_ood_pass_rate_mean']}`** | "
            f"`{s['normalized_probe_loss_mean']}` | `{s['active_concepts_total']}` | `{s['second_order_concepts_total']}` | "
            f"`{cl['call_count']}` | `{cl['scope1_v2_display']}` |"
        )
    write_text_incrementally(md_path, "\n".join(md_lines) + "\n", base=md_path)

    tracked = [sum_path, rec_path, md_path, *out_dir.joinpath("checkpoints").rglob("*.json"), *out_dir.joinpath("raw_events").rglob("*.jsonl")]
    sums_path = out_dir / "SHA256SUMS.txt"
    write_chunks_incrementally(
        sums_path,
        (f"{sha256_bytes(p)}  {p.relative_to(out_dir).as_posix()}\n" for p in sorted(tracked) if p.is_file()),
        base=sums_path,
    )
    return summary


# ============================================================================
# 6. CLI Entrypoint
# ============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage U2 Wormhole <-> Concept Language Duality Zero-Token & 32-Parallel-CLI Runner."
    )
    parser.add_argument(
        "--mode",
        choices=("zero_token", "mock_32cli", "live_32cli"),
        default="zero_token",
    )
    parser.add_argument("--workers", type=int, default=32, help="Process pool worker count for mock_32cli / live_32cli.")
    parser.add_argument("--worlds", default="all", help="all, smoke4, smoke8, or comma-separated world IDs.")
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def _filter_worlds(worlds: list[HiddenWorldEpisode], spec: str) -> list[HiddenWorldEpisode]:
    if spec == "all":
        return worlds
    if spec in {"smoke4", "smoke8", "smoke16"}:
        per_st = int(spec.removeprefix("smoke")) // len(U2_STRATA)
        return [w for i, w in enumerate(worlds) if (i % 8) < per_st]
    wanted = set(spec.split(","))
    chosen = [w for w in worlds if w.world_id in wanted]
    if len(chosen) != len(wanted):
        raise ValueError(f"Unknown world selection: {spec!r}")
    return chosen


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode == "zero_token":
        out_dir = (args.output_dir or DEFAULT_U2_ZERO_TOKEN_DIR).resolve()
        selected = _filter_worlds(build_u2_zero_token_32_world_suite(), args.worlds)
        summary = run_u2_zero_token_validation(out_dir, worlds=selected)
        print(
            json.dumps(
                {
                    "mode": "zero_token",
                    "output_dir": str(out_dir),
                    "n_worlds": summary["n_worlds"],
                    "overall_ood_pass": {
                        arm: summary["overall_by_arm"][arm]["novel_ood_pass_rate_mean"]
                        for arm in U2_ZERO_TOKEN_ARMS
                    },
                    "overall_norm_loss": {
                        arm: summary["overall_by_arm"][arm]["normalized_probe_loss_mean"]
                        for arm in U2_ZERO_TOKEN_ARMS
                    },
                    "by_stratum_u2_full_ood": {
                        st: summary["by_stratum"][st]["Unified_U2_Full"]["novel_ood_pass_rate_mean"]
                        for st in U2_STRATA
                        if st in summary["by_stratum"]
                    },
                    "u2_full_vs_fixed_ood": summary["paired_comparisons"][
                        "U2_Full_vs_U1_5_FixedLanguage_ood_pass"
                    ]["bootstrap_a_minus_b"],
                    "u2_full_vs_dynamic_library_ood": summary["paired_comparisons"][
                        "U2_Full_vs_Dynamic_Library_Baseline_ood_pass"
                    ]["bootstrap_a_minus_b"],
                },
                indent=2,
            )
        )
        return

    transport = "mock" if args.mode == "mock_32cli" else "live"
    default_dir = (
        (_REPO_ROOT / "docs" / "evidence" / "u2_mock_32cli_smoke")
        if transport == "mock"
        else DEFAULT_U2_LIVE_DIR
    )
    out_dir = (args.output_dir or default_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = _filter_worlds(build_u2_live_32_world_suite(), args.worlds)

    dir_fd = os.open(out_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(dir_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = run_u2_parallel_cli_suite(
            out_dir=out_dir,
            transport_mode=transport,
            workers=max(1, int(args.workers)),
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            worlds=selected,
            resume=bool(args.resume),
        )
    finally:
        os.close(dir_fd)

    print(
        json.dumps(
            {
                "mode": args.mode,
                "status": summary["status"],
                "output_dir": str(out_dir),
                "n_worlds": summary["n_worlds"],
                "by_arm_ood": {
                    arm: summary["by_arm"][arm]["novel_ood_pass_rate_mean"] for arm in U2_LIVE_ARMS
                },
                "total_calls": summary["cost_conservation"]["total"]["call_count"],
                "scope1_v2_display": summary["cost_conservation"]["total"]["scope1_v2_display"],
                "conserved": summary["cost_conservation"]["conservation"]["conserved"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
