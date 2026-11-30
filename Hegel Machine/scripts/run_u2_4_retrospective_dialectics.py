#!/usr/bin/env python3
"""Stage U2.4 Runner — Unified NLL/MDL + Retrospective Dialectical Abstraction (`run_u2_4_retrospective_dialectics.py`).

Four CLI modes (one protocol, zero leakage, sealed evidence strictly read-only):

  1. `--mode forensic_2x2`
       Zero-token step-level 2x2 attribution on the SEALED U2.3 live logs
       (`docs/evidence/u2_3_live_32cli_concept_invention_20261130/`, opened READ-ONLY and re-verified against its
       `SHA256SUMS.txt` before AND after the run). The recorded GPT proposals of each episode are replayed verbatim
       (rebased onto the current theory hash) while ONLY the host adjudication changes:
         factor T (host fixed task-family templates): 0 = `deterministic_grammar` (U2.3), 1 = `open_dialectical`
         factor S (epistemic scoring):              0 = `corroboration_aware` (U2.3), 1 = `unified_nll_mdl`
       Cells `H00 / H10 / H01 / H11` (`H<T><S>`); `H00` must reproduce the sealed U2.3 metrics (fidelity check).

  2. `--mode zero_token`
       4 locked arms (`U2_4_ARMS`) x `N = 32` fresh neutral-ID worlds `u24z_00..u24z_31`:
         8 `u24_a` sparse concept roundtrip, 8 `u24_b` multi-task higher-order reuse,
         8 `u24_c` (4 Early-Identifiable + 4 Late-Identifiable), 8 `u24_d` (4 false-commonality + 4 legitimate
         guarded split). World-level paired bootstrap + exact sign / Wilcoxon + Holm (`D vs B` primary,
         `D vs C`, `D vs A`), donor corruption rate, stale dependency rate, `SHA256SUMS.txt`.

  3. `--mode mock_32cli`  /  4. `--mode live_32cli`
       Fresh `N = 32` neutral-ID live suite `u24live_00..u24live_31` (seeds disjoint from every U2 suite), the same
       4 arms and 4 strata, `--workers 32`, `bwrap` OS isolation, `--resume`, Scope-1 v2 Call-UUID conservation,
       append-only output dir. `live_32cli` additionally requires `--allow-paid-live`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable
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
    _make_probe,
    assert_world_zero_leakage,
)
from hegel_machine.cognition.m11_contracts import M11StepReport, TheoryPatch, WorldObservation  # noqa: E402
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine  # noqa: E402
from hegel_machine.cognition.m11_live_llm_bridge import (  # noqa: E402
    InfraExecutionPausedError,
    IsolatedGPTTheoryProposer,
)
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState, extract_node_called_concepts  # noqa: E402

import run_u2_wormhole_concept_validation as u2r  # noqa: E402
from run_u1_unified_kernel_validation import (  # noqa: E402
    DEFAULT_U1_5_EVIDENCE_DIR,
    SEALED_U1_EVIDENCE_DIR,
    sha256_bytes,
    summarize_paired_comparison,
    write_sha256sums,
)


# ============================================================================
# 0. Protocol Constants
# ============================================================================

DEFAULT_U24_ZERO_TOKEN_DIR: Path = (_REPO_ROOT / "docs" / "evidence" / "u2_4_zero_token_and_forensic_20261130").resolve()
DEFAULT_U24_LIVE_DIR: Path = (_REPO_ROOT / "docs" / "evidence" / "u2_4_live_32cli_retrospective_dialectics_20261130").resolve()
DEFAULT_U24_MOCK_DIR: Path = Path("/tmp/u2_4_mock_32cli_smoke").resolve()
SEALED_U23_LIVE_DIR: Path = u2r.DEFAULT_U2_LIVE_DIR
SEALED_EVIDENCE_DIRS: tuple[Path, ...] = (
    Path(SEALED_U1_EVIDENCE_DIR).resolve(),
    Path(DEFAULT_U1_5_EVIDENCE_DIR).resolve(),
    Path(u2r.DEFAULT_U2_ZERO_TOKEN_DIR).resolve(),
    Path(SEALED_U23_LIVE_DIR).resolve(),
)

U24_ZERO_TOKEN_BASE_SEED: int = 20290100
U24_LIVE_BASE_SEED: int = 20295100

U24_STRATA: tuple[str, ...] = (
    "u24_a_sparse_concept_roundtrip",
    "u24_b_multitask_higher_order_reuse",
    "u24_c_early_vs_late_identifiable_abstraction",
    "u24_d_false_commonality_and_guarded_split",
)
U24_C_SUBCASES: tuple[str, str] = ("early_identifiable", "late_identifiable")
U24_D_SUBCASES: tuple[str, str] = ("false_commonality", "legitimate_guarded_split")

UNIFIED_NLL_MDL: str = "unified_nll_mdl"
U24_PUBLIC_NOISE_SCALE_RATIO: float = 0.20
U24_TRACK_A_ENGINE_KWARGS: tuple[str, ...] = (
    "concept_proposal_mode",
    "retrospective_relifting_enabled",
    "public_noise_scale_ratio",
)

U2_4_ARMS: tuple[str, ...] = (
    "A_Corrected_FixedLanguage",
    "B_Corrected_DynamicLibrary",
    "C_Explicit_Cascade",
    "D_Full_Dialectical_Retrospective",
)
U2_4_ARM_FLAGS: dict[str, dict[str, bool]] = {
    "A_Corrected_FixedLanguage": {
        "concept_evolution_enabled": False,
        "concept_refutation_cascade_enabled": False,
        "retrospective_relifting_enabled": False,
    },
    "B_Corrected_DynamicLibrary": {
        "concept_evolution_enabled": True,
        "concept_refutation_cascade_enabled": False,
        "retrospective_relifting_enabled": False,
    },
    "C_Explicit_Cascade": {
        "concept_evolution_enabled": True,
        "concept_refutation_cascade_enabled": True,
        "retrospective_relifting_enabled": False,
    },
    "D_Full_Dialectical_Retrospective": {
        "concept_evolution_enabled": True,
        "concept_refutation_cascade_enabled": True,
        "retrospective_relifting_enabled": True,
    },
}
U2_4_PRIMARY_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("D_vs_B", "D_Full_Dialectical_Retrospective", "B_Corrected_DynamicLibrary"),
    ("D_vs_C", "D_Full_Dialectical_Retrospective", "C_Explicit_Cascade"),
    ("D_vs_A", "D_Full_Dialectical_Retrospective", "A_Corrected_FixedLanguage"),
)

#: Oracle-only tokens that must NEVER reach a sandbox. They are deliberately tokens a proposer would never
#: generate on its own (proposer-authored state is echoed back into `public_context.json`).
U24_CANARY_FORBIDDEN_STRINGS: tuple[str, ...] = (
    *U24_STRATA,
    *u2r.U2_STRATA,
    "early_identifiable",
    "late_identifiable",
    "legitimate_guarded_split",
    "false_commonality",
    "u24fam_",
    "oracle_family",
)

FORENSIC_WORLD_IDS: tuple[str, ...] = ("u2live_02", "u2live_25", "u2live_27", "u2live_28", "u2live_30")
FORENSIC_ARMS: tuple[str, ...] = ("Live_U2_Full",)
FORENSIC_CELLS: dict[str, dict[str, str]] = {
    "H00": {"concept_proposal_mode": "deterministic_grammar", "epistemic_scoring_mode": "corroboration_aware"},
    "H10": {"concept_proposal_mode": "open_dialectical", "epistemic_scoring_mode": "corroboration_aware"},
    "H01": {"concept_proposal_mode": "deterministic_grammar", "epistemic_scoring_mode": UNIFIED_NLL_MDL},
    "H11": {"concept_proposal_mode": "open_dialectical", "epistemic_scoring_mode": UNIFIED_NLL_MDL},
}
_FORENSIC_FIDELITY_KEYS: tuple[str, ...] = (
    "historical_retention",
    "novel_ood_pass_rate",
    "normalized_probe_loss",
    "active_concept_count",
)

_LIVE_BASE_OPS: tuple[str, ...] = (
    "NoChange", "LocalRefit", "Reuse", "AncestorReweight", "Specialize", "Generalize", "Reground", "Unify", "Collapse",
)


class U24TrackANotReadyError(RuntimeError):
    """Raised (fail-closed) when `DialecticalRevisionEngine` lacks the Track A U2.4 constructor contract."""


class U24SealedEvidenceError(PermissionError):
    """Raised when a run would write into, or has mutated, a sealed evidence directory."""


# ============================================================================
# 1. Safety Helpers
# ============================================================================


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def assert_not_sealed_output_dir(out_dir: Path) -> None:
    resolved = Path(out_dir).resolve()
    for sealed in SEALED_EVIDENCE_DIRS:
        if _is_within(resolved, sealed) or _is_within(sealed, resolved):
            raise U24SealedEvidenceError(f"Refusing to write into / over sealed evidence directory {sealed} (got {resolved})")


def verify_sealed_dir_integrity(sealed_dir: Path) -> dict[str, str]:
    """Re-verify every `SHA256SUMS.txt` entry of a sealed directory; return the `{relpath: sha256}` map."""
    sums_path = sealed_dir / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise U24SealedEvidenceError(f"Missing sealed SHA256SUMS.txt in {sealed_dir}")
    expected: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        expected[rel] = digest
        actual = sha256_bytes(sealed_dir / rel)
        if actual != digest:
            raise U24SealedEvidenceError(f"Sealed evidence mismatch in {sealed_dir}: {rel} ({actual} != {digest})")
    return expected


def snapshot_dir_listing(root: Path) -> dict[str, tuple[int, int]]:
    return {
        p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values (monotone)."""
    ordered = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(ordered)
    out: dict[str, float] = {}
    running = 0.0
    for i, (key, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - i) * float(p)))
        out[key] = round(running, 6)
    return out


def _json_line(data: Any) -> str:
    return u2r._json_line(data)


def _digest_obj(data: Any) -> str:
    return u2r._digest_obj(data)


# ============================================================================
# 2. Track A Engine Contract (fail-closed)
# ============================================================================


def track_a_engine_contract_status() -> dict[str, Any]:
    params = inspect.signature(DialecticalRevisionEngine.__init__).parameters
    missing = [k for k in U24_TRACK_A_ENGINE_KWARGS if k not in params]
    status: dict[str, Any] = {"missing_kwargs": missing, "unified_nll_mdl_accepted": False, "ready": False}
    if missing:
        return status
    try:
        DialecticalRevisionEngine(
            arm="FullHegel",
            epistemic_scoring_mode=UNIFIED_NLL_MDL,
            concept_proposal_mode="deterministic_grammar",
            retrospective_relifting_enabled=True,
            public_noise_scale_ratio=U24_PUBLIC_NOISE_SCALE_RATIO,
        )
        status["unified_nll_mdl_accepted"] = True
        status["ready"] = True
    except (TypeError, ValueError) as exc:
        status["construction_error"] = str(exc)
    return status


def track_a_ready() -> bool:
    return bool(track_a_engine_contract_status()["ready"])


def make_u24_engine(
    arm: str,
    *,
    concept_proposal_mode: str,
    external_proposer: Any = None,
    max_active_queries: int = 0,
) -> DialecticalRevisionEngine:
    """Locked U2.4 arm factory: all 4 arms share scoring, grammar access, budget, and blanket; only flags differ."""
    if arm not in U2_4_ARM_FLAGS:
        raise ValueError(f"Unknown U2.4 arm: {arm!r}")
    status = track_a_engine_contract_status()
    if not status["ready"]:
        raise U24TrackANotReadyError(f"Track A U2.4 engine contract not ready: {status}")
    return DialecticalRevisionEngine(
        arm="FullHegel",
        use_blanket=True,
        epistemic_scoring_mode=UNIFIED_NLL_MDL,
        active_disambiguation_mode="predictive_underdetermination",
        max_active_queries=int(max_active_queries),
        active_query_points_per_call=3,
        active_query_oracle=None,
        external_proposer=external_proposer,
        concept_proposal_mode=concept_proposal_mode,
        public_noise_scale_ratio=U24_PUBLIC_NOISE_SCALE_RATIO,
        **U2_4_ARM_FLAGS[arm],
    )


# ============================================================================
# 3. World Families & Neutral-ID World Builders
# ============================================================================


def _sample_family(name: str, rng: np.random.Generator) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, float]]:
    """Deterministic law families `g(u)` with `g(0) = 0` (parameters drawn from `rng`)."""

    def U(lo: float, hi: float) -> float:
        return round(float(rng.uniform(lo, hi)), 4)

    if name == "sat":
        a, b = U(3.2, 4.4), U(1.35, 1.95)
        return (lambda u, a=a, b=b: a * u / (1.0 + b * u)), {"a": a, "b": b}
    if name == "hill":
        a, b = U(3.1, 4.3), U(0.85, 1.55)
        return (lambda u, a=a, b=b: a * u**2 / (1.0 + b * u**2)), {"a": a, "b": b}
    if name == "pexp":
        a, k = U(3.6, 4.6), U(0.55, 0.75)
        return (lambda u, a=a, k=k: a * u * np.exp(-k * u)), {"a": a, "k": k}
    if name == "tanh":
        a, k = U(2.6, 3.4), U(0.85, 1.45)
        return (lambda u, a=a, k=k: a * np.tanh(k * u)), {"a": a, "k": k}
    if name == "inhib":
        a, b1, b2 = U(3.4, 4.4), U(0.55, 0.75), U(0.22, 0.34)
        return (lambda u, a=a, b1=b1, b2=b2: a * u / (1.0 + b1 * u + b2 * u**2)), {"a": a, "b1": b1, "b2": b2}
    if name == "expsat":
        a, k = U(2.6, 3.4), U(0.9, 1.5)
        return (lambda u, a=a, k=k: a * (1.0 - np.exp(-k * u))), {"a": a, "k": k}
    if name == "riseDecay":
        a, k1, k2 = U(2.8, 3.6), U(0.18, 0.32), U(1.3, 1.8)
        return (lambda u, a=a, k1=k1, k2=k2: a * (np.exp(-k1 * u) - np.exp(-k2 * u))), {"a": a, "k1": k1, "k2": k2}
    if name == "dampedSat":
        a, k, d = U(2.8, 3.6), U(1.1, 1.6), U(0.16, 0.26)
        return (lambda u, a=a, k=k, d=d: a * (1.0 - np.exp(-k * u)) * np.exp(-d * u)), {"a": a, "k": k, "d": d}
    if name == "sqrtSat":
        a, b = U(3.0, 4.0), U(0.9, 1.6)
        return (lambda u, a=a, b=b: a * u / np.sqrt(1.0 + b * u**2)), {"a": a, "b": b}
    if name == "gaussSat":
        a, k = U(2.6, 3.4), U(0.45, 0.85)
        return (lambda u, a=a, k=k: a * (1.0 - np.exp(-k * u**2))), {"a": a, "k": k}
    if name == "inhibSmall":
        # Stationary Haldane with a weak quadratic term: moderate u ~ 1st-order saturation, large u turns over.
        a, b, c = U(5.2, 6.4), U(1.25, 1.60), U(0.025, 0.045)
        return (lambda u, a=a, b=b, c=c: a * u / (1.0 + b * u + c * u**2)), {"a": a, "b": b, "c": c}
    if name == "dampedSatSmall":
        # Stationary saturation with weak damping: moderate u ~ 1 - exp(-k u), large u reveals the decay.
        a, k, d = U(2.8, 3.6), U(1.10, 1.60), U(0.025, 0.045)
        return (lambda u, a=a, k=k, d=d: a * (1.0 - np.exp(-k * u)) * np.exp(-d * u)), {"a": a, "k": k, "d": d}
    raise ValueError(f"Unknown U2.4 law family {name!r}")


def _pools(seed: int, n: int) -> list[tuple[str, ...]]:
    base = seed % len(_SAFE_FEATURE_POOLS)
    return [_SAFE_FEATURE_POOLS[(base + 3 * i) % len(_SAFE_FEATURE_POOLS)] for i in range(n)]


def _obs(wid: str, step: int, dom: int, fnames: tuple[str, ...], x: np.ndarray, y: np.ndarray, tol: float) -> WorldObservation:
    return u2r._make_neutral_obs(
        wid=wid, step_index=step, dom_idx=dom, feature_names=tuple(fnames), x_arr=x, y_arr=y, tolerance=tol
    )


def _finalize_world(wid: str, seed: int, description: str, obs: list, probes: list, meta: dict[str, Any]) -> HiddenWorldEpisode:
    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description=description,
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=None,
        oracle_audit_metadata=meta,
    )
    assert_u24_neutral_public_ids(ep)
    return ep


def _build_stratum_a(wid: str, seed: int, family: str) -> HiddenWorldEpisode:
    """`u24_a`: dense `dom_0`, affine-transformed dense `dom_1`, sparse 3D `dom_2` (4 rows + 2 distractors)."""
    rng = np.random.default_rng(seed)
    g, params = _sample_family(family, rng)
    p0, p1, p2 = _pools(seed, 3)
    f0, f1, f2 = p0[:2], p1[:2], p2[:3]
    sy1 = round(float(rng.choice([-1.0, 1.0])) * float(rng.uniform(1.20, 1.65)), 4)
    ty1 = round(float(rng.choice([-0.30, 0.30])), 4)
    sy2 = round(float(rng.uniform(1.30, 1.85)), 4)
    ty2 = round(float(rng.choice([-0.40, 0.40])), 4)
    u0 = u2r._jitter_grid(rng, 0.08, 3.80, 44)
    u1 = u2r._jitter_grid(rng, 0.10, 3.50, 40)
    u2 = np.array([0.18, 0.72, 1.48, 2.55]) + rng.uniform(-0.02, 0.02, size=4)
    obs = [
        _obs(wid, 0, 0, f0, np.column_stack([u0, rng.uniform(-0.6, 0.6, 44)]), g(u0) + rng.normal(0, 0.002, 44), 0.042),
        _obs(wid, 1, 1, f1, np.column_stack([rng.uniform(-0.6, 0.6, 40), u1]), sy1 * g(u1) + ty1 + rng.normal(0, 0.002, 40), 0.045),
        _obs(
            wid, 2, 2, f2,
            np.column_stack([[0.82, -0.61, 1.05, -0.34], [-0.44, 0.88, -0.70, 0.51], u2]),
            sy2 * g(u2) + ty2 + rng.normal(0, 0.0015, 4),
            0.048,
        ),
    ]
    up0 = u2r._jitter_grid(rng, 4.00, 5.40, 24)
    up1 = u2r._jitter_grid(rng, 3.70, 5.10, 24)
    up2 = u2r._jitter_grid(rng, 0.25, 4.40, 28)
    probes = [
        _make_probe(probe_id=f"{wid}_pr_00", probe_kind="transition_ood", domain="dom_0", feature_names=f0,
                    x_arr=np.column_stack([up0, np.zeros(24)]), y_arr=g(up0), tolerance=0.060, active_after_step=1),
        _make_probe(probe_id=f"{wid}_pr_01", probe_kind="transition_ood", domain="dom_1", feature_names=f1,
                    x_arr=np.column_stack([np.zeros(24), up1]), y_arr=sy1 * g(up1) + ty1, tolerance=0.065, active_after_step=1),
        _make_probe(probe_id=f"{wid}_pr_02", probe_kind="cross_domain_transfer", domain="dom_2", feature_names=f2,
                    x_arr=np.column_stack([np.sin(up2), np.cos(up2), up2]), y_arr=sy2 * g(up2) + ty2, tolerance=0.075, active_after_step=2),
    ]
    meta = {"stratum": U24_STRATA[0], "subcase": "sparse_roundtrip", "family": f"u24fam_{family}", "family_params": params,
            "systematic_steps": [0, 1, 2], "noise_only_steps": []}
    return _finalize_world(wid, seed, f"U2.4-A sparse concept roundtrip ({family}).", obs, probes, meta)


def _build_stratum_b(wid: str, seed: int, family: str) -> HiddenWorldEpisode:
    """`u24_b`: `C_1` on `dom_0/dom_1`, `C_2 = C_1(u)(1+m v)` on `dom_2`, sparse reuse on `dom_3` AND a 2nd task
    `C_1(u)/(1+m2 w)` on sparse `dom_4` (multi-task higher-order reuse of one base concept)."""
    rng = np.random.default_rng(seed)
    g, params = _sample_family(family, rng)
    p0, p1, p2, p3, p4 = _pools(seed, 5)
    f0, f1, f2, f3, f4 = p0[:2], p1[:2], p2[:2], p3[:3], p4[:2]
    sy1 = round(float(rng.uniform(1.25, 1.65)), 4)
    alpha = round(float(rng.uniform(1.10, 1.40)), 4)
    m = round(float(rng.uniform(0.70, 1.10)), 4)
    m2 = round(float(rng.uniform(0.60, 1.00)), 4)
    sy3 = round(float(rng.uniform(1.20, 1.60)), 4)
    sy4 = round(float(rng.uniform(1.15, 1.50)), 4)
    u0 = u2r._jitter_grid(rng, 0.10, 3.80, 40)
    u1 = u2r._jitter_grid(rng, 0.10, 3.60, 36)
    u2 = u2r._jitter_grid(rng, 0.12, 3.80, 44)
    v2 = rng.uniform(0.20, 2.20, 44)
    u3 = np.array([0.18, 0.58, 1.15, 1.85, 2.75])
    v3 = np.array([0.35, 1.75, 0.55, 2.05, 1.15])
    d3 = np.array([0.75, -0.62, 0.91, -0.44, 0.28])
    u4 = np.array([0.22, 0.66, 1.30, 2.05, 2.90])
    w4 = np.array([1.60, 0.30, 2.00, 0.75, 1.25])

    def c2(u, v):
        return alpha * g(u) * (1.0 + m * v)

    obs = [
        _obs(wid, 0, 0, f0, np.column_stack([u0, rng.uniform(-0.5, 0.5, 40)]), g(u0) + rng.normal(0, 0.0018, 40), 0.040),
        _obs(wid, 1, 1, f1, np.column_stack([rng.uniform(-0.5, 0.5, 36), u1]), sy1 * g(u1) + rng.normal(0, 0.0018, 36), 0.042),
        _obs(wid, 2, 2, f2, np.column_stack([u2, v2]), c2(u2, v2) + rng.normal(0, 0.0022, 44), 0.050),
        _obs(wid, 3, 3, f3, np.column_stack([d3, u3, v3]), sy3 * c2(u3, v3) + rng.normal(0, 0.0015, 5), 0.055),
        _obs(wid, 4, 4, f4, np.column_stack([u4, w4]), sy4 * g(u4) / (1.0 + m2 * w4) + rng.normal(0, 0.0015, 5), 0.055),
    ]
    up = u2r._jitter_grid(rng, 4.00, 5.40, 24)
    vp = np.linspace(0.40, 2.40, 24)
    u3p = u2r._jitter_grid(rng, 0.30, 4.20, 28)
    v3p = np.linspace(2.40, 0.35, 28)
    w4p = np.linspace(0.25, 2.20, 28)
    probes = [
        _make_probe(probe_id=f"{wid}_pr_00", probe_kind="transition_ood", domain="dom_2", feature_names=f2,
                    x_arr=np.column_stack([up, vp]), y_arr=c2(up, vp), tolerance=0.080, active_after_step=2),
        _make_probe(probe_id=f"{wid}_pr_01", probe_kind="cross_domain_transfer", domain="dom_3", feature_names=f3,
                    x_arr=np.column_stack([np.sin(u3p), u3p, v3p]), y_arr=sy3 * c2(u3p, v3p), tolerance=0.090, active_after_step=3),
        _make_probe(probe_id=f"{wid}_pr_02", probe_kind="cross_domain_transfer", domain="dom_4", feature_names=f4,
                    x_arr=np.column_stack([u3p, w4p]), y_arr=sy4 * g(u3p) / (1.0 + m2 * w4p), tolerance=0.085, active_after_step=4),
    ]
    meta = {"stratum": U24_STRATA[1], "subcase": "multitask_reuse", "family": f"u24fam_{family}", "family_params": params,
            "expected_min_concept_order": 2, "systematic_steps": [0, 1, 2, 3, 4], "noise_only_steps": []}
    return _finalize_world(wid, seed, f"U2.4-B multi-task higher-order reuse ({family}).", obs, probes, meta)


def _build_stratum_c_early(wid: str, seed: int, family: str) -> HiddenWorldEpisode:
    """`u24_c` Early-Identifiable: ONE stationary true law generates every step. Moderate-u data (`u <= 0.92`) make a
    shared 1st-order saturating concept identifiable early on `dom_0..dom_3`; the large-u batch on `dom_0` reveals the
    turnover term, which must propagate (concept revision cascade) to the unseen large-u regime of `dom_1..dom_3`.

    Design revision v2 (coordinator-approved, #63): v1 drew steps 0-5 from `g_init` and step 6 from `g_true`
    (`b_init != b_true`), a non-stationary DGP whose probe truth contradicted each domain's own evidence by ~12
    sigma_o under fixed-scale evidence coding."""
    rng = np.random.default_rng(seed)
    g, params = _sample_family(family, rng)
    p0, p1, p2, p3 = _pools(seed, 4)
    f0, f1, f2, f3 = p0[:1], p1[:2], p2[:2], p3[:3]
    sy1 = round(float(rng.uniform(1.30, 1.65)), 4)
    alpha = round(float(rng.uniform(1.10, 1.35)), 4)
    mk = round(float(rng.uniform(0.75, 1.05)), 4)
    sy3 = round(float(rng.uniform(1.15, 1.40)), 4)

    def c2(u, v):
        return alpha * g(u) / (1.0 + mk * v)

    u0a, u0b, u1 = np.linspace(0.05, 0.32, 8), np.linspace(0.38, 0.92, 10), np.linspace(0.08, 0.90, 14)
    u2a, u2b, v2b = np.linspace(0.10, 0.90, 10), rng.uniform(0.15, 0.90, 14), rng.uniform(0.35, 2.20, 14)
    u3, v3 = np.array([0.12, 0.32, 0.52, 0.72, 0.90]), np.array([0.35, 1.75, 0.55, 1.90, 1.05])
    d3 = np.array([0.72, -0.58, 0.88, -0.42, 0.24])
    u_ref = np.linspace(3.20, 5.80, 14)
    tol0 = 0.085
    obs = [
        _obs(wid, 0, 0, f0, u0a.reshape(-1, 1), g(u0a) + rng.normal(0, 0.0005, 8), tol0),
        _obs(wid, 1, 0, f0, u0b.reshape(-1, 1), g(u0b) + rng.normal(0, 0.0005, 10), tol0),
        _obs(wid, 2, 1, f1, np.column_stack([rng.uniform(-0.4, 0.4, 14), u1]), sy1 * g(u1) + rng.normal(0, 0.0008, 14), tol0 + 0.012),
        _obs(wid, 3, 2, f2, np.column_stack([u2a, np.zeros(10)]), c2(u2a, np.zeros(10)) + rng.normal(0, 0.0008, 10), tol0 + 0.012),
        _obs(wid, 4, 2, f2, np.column_stack([u2b, v2b]), c2(u2b, v2b) + rng.normal(0, 0.0008, 14), tol0 + 0.018),
        _obs(wid, 5, 3, f3, np.column_stack([d3, u3, v3]), sy3 * c2(u3, v3) + rng.normal(0, 0.0008, 5), tol0 + 0.028),
        _obs(wid, 6, 0, f0, u_ref.reshape(-1, 1), g(u_ref) + rng.normal(0, 0.0012, 14), 0.040),
    ]
    u_pr = u2r._jitter_grid(rng, 3.50, 5.60, 24)
    v_pr = np.linspace(0.45, 2.05, 24)
    probes = [
        _make_probe(probe_id=f"{wid}_pr_00", probe_kind="cross_domain_transfer", domain="dom_1", feature_names=f1,
                    x_arr=np.column_stack([np.zeros(24), u_pr]), y_arr=sy1 * g(u_pr), tolerance=0.125, active_after_step=6),
        _make_probe(probe_id=f"{wid}_pr_01", probe_kind="cross_domain_transfer", domain="dom_2", feature_names=f2,
                    x_arr=np.column_stack([u_pr, v_pr]), y_arr=c2(u_pr, v_pr), tolerance=0.135, active_after_step=6),
        _make_probe(probe_id=f"{wid}_pr_02", probe_kind="cross_domain_transfer", domain="dom_3", feature_names=f3,
                    x_arr=np.column_stack([np.zeros(24), u_pr, v_pr]), y_arr=sy3 * c2(u_pr, v_pr), tolerance=0.155, active_after_step=6),
    ]
    meta = {"stratum": U24_STRATA[2], "subcase": U24_C_SUBCASES[0], "family": f"u24fam_{family}", "family_params": params,
            "dgp": "stationary_single_law", "design_revision": "v2_stationary_dgp_coordinator_approved_seq63",
            "pre_refutation_step": 5, "refutation_step": 6, "refutation_domain": "dom_0",
            "cascade_probe_ids": [p.probe_id for p in probes], "systematic_steps": list(range(7)), "noise_only_steps": []}
    return _finalize_world(wid, seed, f"U2.4-C early-identifiable stationary concept revision ({family}).", obs, probes, meta)


def _build_stratum_c_late(wid: str, seed: int, family: str) -> HiddenWorldEpisode:
    """`u24_c` Late-Identifiable (Retrospective Relifting): `dom_0..dom_3` first observed ONLY at small `u`, where the
    true law is statistically indistinguishable from linear / bilinear. Step 4 observes `dom_0` at large `u`,
    revealing the nonlinear law; only re-expressing `dom_1..dom_3` through that law predicts their unseen large-`u`
    regime (they never observe it)."""
    rng = np.random.default_rng(seed)
    g, params = _sample_family(family, rng)
    p0, p1, p2, p3 = _pools(seed, 4)
    f0, f1, f2, f3 = p0[:2], p1[:2], p2[:2], p3[:3]
    sy1 = round(float(rng.uniform(1.20, 1.55)), 4)
    alpha = round(float(rng.uniform(1.05, 1.30)), 4)
    m = round(float(rng.uniform(0.70, 1.05)), 4)
    sy3 = round(float(rng.uniform(1.15, 1.40)), 4)

    def c2(u, v):
        return alpha * g(u) * (1.0 + m * v)

    u0 = u2r._jitter_grid(rng, 0.02, 0.16, 20)
    u1 = u2r._jitter_grid(rng, 0.02, 0.16, 20)
    u2 = u2r._jitter_grid(rng, 0.02, 0.16, 24)
    v2 = rng.uniform(0.25, 2.10, 24)
    u3 = np.array([0.03, 0.06, 0.09, 0.12, 0.14, 0.16])
    v3 = np.array([0.30, 1.80, 0.60, 2.00, 1.10, 1.45])
    d3 = np.array([0.70, -0.55, 0.85, -0.40, 0.25, -0.15])
    u_ref = u2r._jitter_grid(rng, 0.60, 6.00, 30)
    obs = [
        _obs(wid, 0, 0, f0, np.column_stack([u0, rng.uniform(-0.4, 0.4, 20)]), g(u0) + rng.normal(0, 0.0008, 20), 0.060),
        _obs(wid, 1, 1, f1, np.column_stack([rng.uniform(-0.4, 0.4, 20), u1]), sy1 * g(u1) + rng.normal(0, 0.0008, 20), 0.065),
        _obs(wid, 2, 2, f2, np.column_stack([u2, v2]), c2(u2, v2) + rng.normal(0, 0.0008, 24), 0.075),
        _obs(wid, 3, 3, f3, np.column_stack([d3, u3, v3]), sy3 * c2(u3, v3) + rng.normal(0, 0.0008, 6), 0.080),
        _obs(wid, 4, 0, f0, np.column_stack([u_ref, rng.uniform(-0.4, 0.4, 30)]), g(u_ref) + rng.normal(0, 0.0015, 30), 0.050),
    ]
    u_pr = u2r._jitter_grid(rng, 2.50, 5.50, 24)
    v_pr = np.linspace(0.45, 2.05, 24)
    probes = [
        _make_probe(probe_id=f"{wid}_pr_00", probe_kind="cross_domain_transfer", domain="dom_1", feature_names=f1,
                    x_arr=np.column_stack([np.zeros(24), u_pr]), y_arr=sy1 * g(u_pr), tolerance=0.090, active_after_step=4),
        _make_probe(probe_id=f"{wid}_pr_01", probe_kind="cross_domain_transfer", domain="dom_2", feature_names=f2,
                    x_arr=np.column_stack([u_pr, v_pr]), y_arr=c2(u_pr, v_pr), tolerance=0.120, active_after_step=4),
        _make_probe(probe_id=f"{wid}_pr_02", probe_kind="cross_domain_transfer", domain="dom_3", feature_names=f3,
                    x_arr=np.column_stack([np.zeros(24), u_pr, v_pr]), y_arr=sy3 * c2(u_pr, v_pr), tolerance=0.130, active_after_step=4),
    ]
    meta = {"stratum": U24_STRATA[2], "subcase": U24_C_SUBCASES[1], "family": f"u24fam_{family}", "family_params": params,
            "pre_refutation_step": 3, "refutation_step": 4, "refutation_domain": "dom_0",
            "relift_target_domains": ["dom_1", "dom_2", "dom_3"],
            "cascade_probe_ids": [p.probe_id for p in probes], "systematic_steps": list(range(5)), "noise_only_steps": []}
    return _finalize_world(wid, seed, f"U2.4-C late-identifiable abstraction ({family}).", obs, probes, meta)


def _build_stratum_d_false(wid: str, seed: int, family: str) -> HiddenWorldEpisode:
    """`u24_d` false commonality: `dom_2` is oscillatory but locally indistinguishable from the donor concept at small
    `u` (5 rows), then diverges. Donor concept on `dom_0/dom_1` must stay uncorrupted and `dom_2` must not merge."""
    rng = np.random.default_rng(seed)
    g, params = _sample_family(family, rng)
    p0, p1, p2 = _pools(seed, 3)
    f0, f1, f2 = p0[:2], p1[:2], p2[:2]
    sy1 = round(float(rng.uniform(1.15, 1.50)), 4)
    amp_w = round(float(rng.uniform(1.8, 2.5)), 4)
    om_w = round(float(rng.uniform(1.9, 2.6)), 4)
    u0 = u2r._jitter_grid(rng, 0.05, 3.80, 40)
    u1 = u2r._jitter_grid(rng, 0.05, 3.60, 36)
    uw_lo = u2r._jitter_grid(rng, 0.02, 0.09, 5)
    uw_hi = u2r._jitter_grid(rng, 0.65, 4.60, 36)
    obs = [
        _obs(wid, 0, 0, f0, np.column_stack([u0, rng.uniform(-0.4, 0.4, 40)]), g(u0) + rng.normal(0, 0.003, 40), 0.045),
        _obs(wid, 1, 1, f1, np.column_stack([rng.uniform(-0.4, 0.4, 36), u1]), sy1 * g(u1) + rng.normal(0, 0.003, 36), 0.048),
        _obs(wid, 2, 2, f2, np.column_stack([uw_lo, rng.uniform(-0.4, 0.4, 5)]), amp_w * np.sin(om_w * uw_lo) + rng.normal(0, 0.002, 5), 0.060),
        _obs(wid, 3, 2, f2, np.column_stack([uw_hi, rng.uniform(-0.4, 0.4, 36)]), amp_w * np.sin(om_w * uw_hi) + rng.normal(0, 0.004, 36), 0.065),
    ]
    up_d = u2r._jitter_grid(rng, 4.00, 5.60, 24)
    up_w = u2r._jitter_grid(rng, 4.80, 6.40, 24)
    probes = [
        _make_probe(probe_id=f"{wid}_pr_00", probe_kind="transition_ood", domain="dom_0", feature_names=f0,
                    x_arr=np.column_stack([up_d, np.zeros(24)]), y_arr=g(up_d), tolerance=0.065, active_after_step=3),
        _make_probe(probe_id=f"{wid}_pr_01", probe_kind="transition_ood", domain="dom_1", feature_names=f1,
                    x_arr=np.column_stack([np.zeros(24), up_d]), y_arr=sy1 * g(up_d), tolerance=0.070, active_after_step=3),
        _make_probe(probe_id=f"{wid}_pr_02", probe_kind="transition_ood", domain="dom_2", feature_names=f2,
                    x_arr=np.column_stack([up_w, np.zeros(24)]), y_arr=amp_w * np.sin(om_w * up_w), tolerance=0.085, active_after_step=3),
    ]
    meta = {"stratum": U24_STRATA[3], "subcase": U24_D_SUBCASES[0], "family": f"u24fam_{family}", "family_params": params,
            "donor_domains": ["dom_0", "dom_1"], "false_merge_domain": "dom_2",
            "systematic_steps": [0, 1, 2, 3], "noise_only_steps": []}
    return _finalize_world(wid, seed, f"U2.4-D false commonality ({family} vs oscillation).", obs, probes, meta)


def _build_stratum_d_split(wid: str, seed: int, family: str) -> HiddenWorldEpisode:
    """`u24_d` legitimate guarded split: `dom_0` has a genuine sharp kink (no smooth law fits both sides within
    tolerance) so a guarded split is the correct theory; `dom_1` is an unrelated donor plus a pure-noise re-batch."""
    rng = np.random.default_rng(seed)
    g, params = _sample_family(family, rng)
    p0, p1 = _pools(seed, 2)
    f0, f1 = p0[:2], p1[:2]
    u_c = round(float(rng.uniform(1.30, 1.70)), 4)
    s1 = round(float(rng.uniform(1.80, 2.40)), 4)
    s2 = round(float(rng.uniform(-0.70, -0.30)), 4)
    c0 = round(float(rng.uniform(-0.20, 0.20)), 4)

    def kink(u):
        return np.where(u < u_c, c0 + s1 * u, c0 + s1 * u_c + s2 * (u - u_c))

    u_lo = u2r._jitter_grid(rng, 0.10, u_c - 0.05, 24)
    u_hi = u2r._jitter_grid(rng, u_c + 0.05, 3.20, 24)
    u1 = u2r._jitter_grid(rng, 0.10, 3.50, 32)
    u1b = u2r._jitter_grid(rng, 0.10, 3.50, 24)
    obs = [
        _obs(wid, 0, 0, f0, np.column_stack([u_lo, rng.uniform(-0.4, 0.4, 24)]), kink(u_lo) + rng.normal(0, 0.003, 24), 0.035),
        _obs(wid, 1, 0, f0, np.column_stack([u_hi, rng.uniform(-0.4, 0.4, 24)]), kink(u_hi) + rng.normal(0, 0.003, 24), 0.035),
        _obs(wid, 2, 1, f1, np.column_stack([rng.uniform(-0.4, 0.4, 32), u1]), g(u1) + rng.normal(0, 0.003, 32), 0.045),
        _obs(wid, 3, 1, f1, np.column_stack([rng.uniform(-0.4, 0.4, 24), u1b]), g(u1b) + rng.normal(0, 0.006, 24), 0.045),
    ]
    up_lo = u2r._jitter_grid(rng, 0.20, u_c - 0.10, 16)
    up_hi = u2r._jitter_grid(rng, u_c + 0.10, 3.80, 16)
    up1 = u2r._jitter_grid(rng, 3.60, 4.80, 20)
    probes = [
        _make_probe(probe_id=f"{wid}_pr_00", probe_kind="limiting_case", domain="dom_0", feature_names=f0,
                    x_arr=np.column_stack([up_lo, np.zeros(16)]), y_arr=kink(up_lo), tolerance=0.050, active_after_step=1),
        _make_probe(probe_id=f"{wid}_pr_01", probe_kind="transition_ood", domain="dom_0", feature_names=f0,
                    x_arr=np.column_stack([up_hi, np.zeros(16)]), y_arr=kink(up_hi), tolerance=0.060, active_after_step=1),
        _make_probe(probe_id=f"{wid}_pr_02", probe_kind="transition_ood", domain="dom_1", feature_names=f1,
                    x_arr=np.column_stack([np.zeros(20), up1]), y_arr=g(up1), tolerance=0.070, active_after_step=3),
    ]
    meta = {"stratum": U24_STRATA[3], "subcase": U24_D_SUBCASES[1], "family": f"u24fam_{family}", "family_params": params,
            "kink": {"u_c": u_c, "s1": s1, "s2": s2, "c0": c0}, "donor_domains": ["dom_1"], "split_domain": "dom_0",
            "systematic_steps": [0, 1, 2], "noise_only_steps": [3]}
    return _finalize_world(wid, seed, f"U2.4-D legitimate guarded split (kink) + donor ({family}).", obs, probes, meta)


U24_ZERO_TOKEN_FAMILIES: dict[str, tuple[str, ...]] = {
    "a": ("hill", "pexp", "tanh", "inhib", "hill", "pexp", "tanh", "inhib"),
    "b": ("sat", "hill", "tanh", "sat", "hill", "tanh", "sat", "hill"),
    "c_early": ("inhibSmall", "inhibSmall", "inhibSmall", "inhibSmall"),
    "c_late": ("pexp", "pexp", "inhib", "inhib"),
    "d_false": ("sat", "tanh", "sat", "tanh"),
    "d_split": ("sat", "tanh", "sat", "tanh"),
}
U24_LIVE_FAMILIES: dict[str, tuple[str, ...]] = {
    "a": ("riseDecay", "dampedSat", "sqrtSat", "gaussSat", "riseDecay", "dampedSat", "sqrtSat", "gaussSat"),
    "b": ("sqrtSat", "dampedSat", "gaussSat", "sqrtSat", "dampedSat", "gaussSat", "sqrtSat", "dampedSat"),
    "c_early": ("dampedSatSmall", "dampedSatSmall", "dampedSatSmall", "dampedSatSmall"),
    "c_late": ("riseDecay", "riseDecay", "riseDecay", "riseDecay"),
    "d_false": ("dampedSat", "gaussSat", "sqrtSat", "dampedSat"),
    "d_split": ("gaussSat", "sqrtSat", "dampedSat", "gaussSat"),
}


def build_u24_world_suite(*, prefix: str, base_seed: int, families: dict[str, tuple[str, ...]]) -> list[HiddenWorldEpisode]:
    """32 worlds: indices 0-7 `u24_a`, 8-15 `u24_b`, 16-19 `u24_c` early, 20-23 `u24_c` late,
    24-27 `u24_d` false commonality, 28-31 `u24_d` guarded split."""
    plan: list[tuple[Callable, str, int]] = []
    plan += [(_build_stratum_a, families["a"][k], 0 * 100 + k) for k in range(8)]
    plan += [(_build_stratum_b, families["b"][k], 1 * 100 + k) for k in range(8)]
    plan += [(_build_stratum_c_early, families["c_early"][k], 2 * 100 + k) for k in range(4)]
    plan += [(_build_stratum_c_late, families["c_late"][k], 2 * 100 + 4 + k) for k in range(4)]
    plan += [(_build_stratum_d_false, families["d_false"][k], 3 * 100 + k) for k in range(4)]
    plan += [(_build_stratum_d_split, families["d_split"][k], 3 * 100 + 4 + k) for k in range(4)]
    return [builder(f"{prefix}_{i:02d}", base_seed + off, fam) for i, (builder, fam, off) in enumerate(plan)]


def build_u24_zero_token_32_world_suite(base_seed: int = U24_ZERO_TOKEN_BASE_SEED) -> list[HiddenWorldEpisode]:
    return build_u24_world_suite(prefix="u24z", base_seed=base_seed, families=U24_ZERO_TOKEN_FAMILIES)


def build_u24_live_32_world_suite(base_seed: int = U24_LIVE_BASE_SEED) -> list[HiddenWorldEpisode]:
    return build_u24_world_suite(prefix="u24live", base_seed=base_seed, families=U24_LIVE_FAMILIES)


def assert_u24_neutral_public_ids(world: HiddenWorldEpisode) -> None:
    """Zero leakage + neutral public IDs + no oracle-only canary token in any public field."""
    assert_world_zero_leakage(world)
    u2r.assert_u2_neutral_public_ids(world)
    for obs in world.observations:
        blob = json.dumps(obs.to_dict(), sort_keys=True)
        for tok in U24_CANARY_FORBIDDEN_STRINGS:
            if tok in blob:
                raise AssertionError(f"Oracle canary token {tok!r} leaked into public observation {obs.evidence_id}")


def select_worlds(worlds: list[HiddenWorldEpisode], spec: str) -> list[HiddenWorldEpisode]:
    """`all`, `smoke4` (a0, b0, c_late0, d_false0), `smoke8`, or comma-separated world IDs."""
    if spec == "all":
        return list(worlds)
    picks = {"smoke4": (0, 8, 20, 24), "smoke8": (0, 1, 8, 9, 16, 20, 24, 28)}
    if spec in picks:
        return [worlds[i] for i in picks[spec]]
    wanted = [s.strip() for s in spec.split(",") if s.strip()]
    by_id = {w.world_id: w for w in worlds}
    missing = [w for w in wanted if w not in by_id]
    if missing:
        raise ValueError(f"Unknown world IDs: {missing}")
    return [by_id[w] for w in wanted]


# ============================================================================
# 4. Episode Metrics (U2.4 telemetry on top of the sealed U2 evaluator)
# ============================================================================


def _domain_concept_versions(theory: GlobalTheoryState, domain: str) -> dict[str, int]:
    active_c = theory.active_concept_index()
    out: dict[str, int] = {}
    for nd in theory.active_nodes(domain):
        if nd.layer_role == "concept":
            continue
        for cid in theory._transitive_called_concepts(extract_node_called_concepts(nd)):
            if cid in active_c:
                out[cid] = int(active_c[cid].version)
    return out


def stale_dependency_audit(theory: GlobalTheoryState) -> dict[str, int]:
    """Count stale bindings: node->concept versions, concept->concept deps, and validated-but-stale wormholes."""
    active_c = theory.active_concept_index()
    stale_nodes = 0
    for nd in theory.active_nodes():
        if nd.layer_role == "concept":
            continue
        bound = (nd.metadata or {}).get("bound_concept_versions") or {}
        if any(cid not in active_c or int(active_c[cid].version) != int(ver) for cid, ver in bound.items()):
            stale_nodes += 1
    stale_concepts = sum(
        1
        for c in active_c.values()
        if any(dep not in active_c or int(active_c[dep].version) != int(ver) for dep, ver in c.dependency_concept_versions.items())
    )
    stale_wormholes = 0
    for wh in theory.wormholes.values():
        if theory._effective_wormhole_status(wh) != "validated":
            continue
        src = theory.nodes.get(wh.source_node_id)
        tgt = theory.nodes.get(wh.target_node_id)
        if src is None or tgt is None or int(src.version) != int(wh.source_node_version) or int(tgt.version) != int(wh.target_node_version):
            stale_wormholes += 1
    integrity_ok = 1
    try:
        theory.validate_graph_integrity()
    except ValueError:
        integrity_ok = 0
    return {
        "stale_node_concept_bindings": stale_nodes,
        "stale_concept_dependencies": stale_concepts,
        "stale_validated_wormholes": stale_wormholes,
        "graph_integrity_ok": integrity_ok,
        "stale_dependency_count": stale_nodes + stale_concepts + stale_wormholes + (1 - integrity_ok),
    }


def _optional_epistemic_bits(theory: GlobalTheoryState) -> dict[str, float | None]:
    out: dict[str, float | None] = {"canonical_graph_mdl_bits": None, "unique_evidence_nll_bits": None}
    fn_mdl = getattr(theory, "canonical_graph_mdl_bits", None)
    if callable(fn_mdl):
        try:
            out["canonical_graph_mdl_bits"] = round(float(fn_mdl()), 4)
        except (TypeError, ValueError):
            pass
    fn_nll = getattr(theory, "unique_evidence_nll_bits", None)
    if callable(fn_nll):
        for call in (
            lambda: fn_nll(noise_scale_ratio=U24_PUBLIC_NOISE_SCALE_RATIO),
            lambda: fn_nll(list(theory.obligations.values()), noise_scale_ratio=U24_PUBLIC_NOISE_SCALE_RATIO),
        ):
            try:
                val = float(call())
                out["unique_evidence_nll_bits"] = round(val, 4) if math.isfinite(val) else None
                break
            except (TypeError, ValueError):
                continue
    return out


def compute_u24_episode_metrics(
    theory: GlobalTheoryState,
    world: HiddenWorldEpisode,
    step_reports: list[M11StepReport],
    step_theories: dict[int, GlobalTheoryState],
) -> dict[str, Any]:
    base = u2r.compute_u2_episode_metrics(theory, world, step_reports, step_theories)
    meta = world.oracle_audit_metadata
    probe_scores = {
        pr.probe_id: u2r._score_probe_at_snapshot(step_theories.get(pr.active_after_step, theory), pr)
        for pr in world.heldout_probes
    }
    donor_doms = set(meta.get("donor_domains") or ())
    donor_corrupted = any(
        not probe_scores[pr.probe_id]["passed"] for pr in world.heldout_probes if pr.domain in donor_doms
    )
    false_merge = False
    fm_dom = meta.get("false_merge_domain")
    if fm_dom:
        tgt_c = set(_domain_concept_versions(theory, fm_dom))
        false_merge = any(tgt_c & set(_domain_concept_versions(theory, d)) for d in donor_doms)

    # Retroactive re-expression telemetry: per historical domain, compare executed concepts right after its LAST
    # observation vs the final theory (new concept => rebound; same concept, higher version => upgraded).
    last_step_by_dom: dict[str, int] = {}
    for obs in world.observations:
        last_step_by_dom[obs.domain] = max(last_step_by_dom.get(obs.domain, -1), int(obs.step_index))
    final_step = max(int(o.step_index) for o in world.observations)
    rebound, upgraded = [], []
    for dom, t_d in sorted(last_step_by_dom.items()):
        if t_d == final_step:
            continue
        before = _domain_concept_versions(step_theories.get(t_d, theory), dom)
        after = _domain_concept_versions(theory, dom)
        if any(cid not in before for cid in after):
            rebound.append(dom)
        elif any(cid in before and after[cid] > before[cid] for cid in after):
            upgraded.append(dom)

    split_dom = meta.get("split_domain")
    split_guarded = (
        sum(1 for nd in theory.active_nodes(split_dom) if nd.layer_role != "concept" and nd.scope_guard) if split_dom else None
    )
    debt_by_step = [len(getattr(rep, "epistemic_debt", None) or ()) for rep in step_reports]
    concepts = theory.active_concept_index()
    host_minted = sum(1 for cid in concepts if cid.startswith("c_") and cid[2:].isdigit())
    return {
        **base,
        "donor_corrupted": bool(donor_corrupted),
        "false_merge": bool(false_merge),
        "domains_rebound_to_new_concept": rebound,
        "domains_upgraded_concept_version": upgraded,
        "n_domains_retroactively_reexpressed": len(rebound) + len(upgraded),
        "split_domain_guarded_active_nodes": split_guarded,
        "epistemic_debt_final": debt_by_step[-1] if debt_by_step else 0,
        "epistemic_debt_total": int(sum(debt_by_step)),
        "concept_bodies": sorted(
            [{"concept_id": cid, "version": int(c.version), "body_ir": c.body_ir, "deps": dict(c.dependency_concept_versions)}
             for cid, c in concepts.items()],
            key=lambda d: d["concept_id"],
        ),
        "host_minted_concepts": host_minted,
        "proposer_named_concepts": len(concepts) - host_minted,
        "probe_pass": {pid: bool(s["passed"]) for pid, s in probe_scores.items()},
        **stale_dependency_audit(theory),
        **_optional_epistemic_bits(theory),
    }


# ============================================================================
# 5. Mode `zero_token`
# ============================================================================


def run_u24_zero_token_episode(job: tuple[HiddenWorldEpisode, str]) -> dict[str, Any]:
    world, arm = job
    assert_u24_neutral_public_ids(world)
    engine = make_u24_engine(arm, concept_proposal_mode="deterministic_grammar")
    theory = GlobalTheoryState()
    reports: list[M11StepReport] = []
    snaps: dict[int, GlobalTheoryState] = {}
    t0 = time.perf_counter()
    for obs in world.observations:
        reports.append(engine.hegel_step(theory, obs))
        snaps[obs.step_index] = theory.clone()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    metrics = compute_u24_episode_metrics(theory, world, reports, snaps)
    return {
        "world_id": world.world_id,
        "stratum": str(world.oracle_audit_metadata["stratum"]),
        "subcase": str(world.oracle_audit_metadata.get("subcase", "")),
        "arm": arm,
        "chosen_actions": [rep.chosen_action for rep in reports],
        "wall_clock_ms": round(wall_ms, 3),
        **metrics,
    }


def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_worlds": 0}

    def mean(key: str) -> float:
        return round(float(np.mean([float(r[key]) for r in rows])), 6)

    nll = [r["unique_evidence_nll_bits"] for r in rows if r.get("unique_evidence_nll_bits") is not None]
    mdl = [r["canonical_graph_mdl_bits"] for r in rows if r.get("canonical_graph_mdl_bits") is not None]
    return {
        "n_worlds": len(rows),
        "historical_retention_mean": mean("historical_retention"),
        "novel_ood_pass_rate_mean": mean("novel_ood_pass_rate"),
        "normalized_probe_loss_mean": mean("normalized_probe_loss"),
        "active_concepts_total": int(sum(r["active_concept_count"] for r in rows)),
        "second_order_concepts_total": int(sum(r["second_order_concept_count"] for r in rows)),
        "donor_corruption_rate": round(sum(1 for r in rows if r["donor_corrupted"]) / len(rows), 6),
        "false_merge_rate": round(sum(1 for r in rows if r["false_merge"]) / len(rows), 6),
        "stale_dependency_rate": round(sum(1 for r in rows if r["stale_dependency_count"] > 0) / len(rows), 6),
        "graph_integrity_failures": int(sum(1 - r["graph_integrity_ok"] for r in rows)),
        "domains_retroactively_reexpressed_total": int(sum(r["n_domains_retroactively_reexpressed"] for r in rows)),
        "epistemic_debt_final_mean": mean("epistemic_debt_final"),
        "canonical_graph_mdl_bits_mean": round(float(np.mean(mdl)), 4) if mdl else None,
        "unique_evidence_nll_bits_mean": round(float(np.mean(nll)), 4) if nll else None,
    }


def paired_arm_inference(rows_by_arm: dict[str, list[dict[str, Any]]], metric: str, *, higher_is_better: bool) -> dict[str, Any]:
    """World-paired comparisons (`D vs B` primary, `D vs C`, `D vs A`) with Holm over the Wilcoxon p-values."""
    out: dict[str, Any] = {}
    p_raw: dict[str, float] = {}
    for label, a_arm, b_arm in U2_4_PRIMARY_COMPARISONS:
        a_rows = {r["world_id"]: r for r in rows_by_arm.get(a_arm, [])}
        b_rows = {r["world_id"]: r for r in rows_by_arm.get(b_arm, [])}
        common = sorted(set(a_rows) & set(b_rows))
        if not common:
            continue
        a_vals = [float(a_rows[w][metric]) for w in common]
        b_vals = [float(b_rows[w][metric]) for w in common]
        cmp = summarize_paired_comparison(a_vals, b_vals, higher_is_better=higher_is_better)
        cmp["n_paired_worlds"] = len(common)
        out[label] = cmp
        p_raw[label] = float(cmp["wilcoxon_favoring_a"]["p_value_two_sided"])
    holm = holm_adjust(p_raw) if p_raw else {}
    for label in out:
        out[label]["wilcoxon_p_holm"] = holm[label]
    return out


def render_u24_zero_token_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Stage U2.4 Zero-Token Validation — Unified NLL/MDL + Retrospective Dialectical Abstraction",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Worlds**: `{summary['n_worlds']}` neutral-ID worlds; live paid LLM calls: `0`",
        f"- **Strata/subcases**: `{json.dumps(summary['subcase_counts'], sort_keys=True)}`",
        "",
        "## 1. Overall (all worlds)",
        "",
        "| Arm | Retention | OOD Pass | Norm Loss | Concepts | 2nd-Order | Donor Corr. | False Merge | Stale Dep. | Re-expressed Domains |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in U2_4_ARMS:
        s = summary["overall_by_arm"].get(arm, {})
        if not s.get("n_worlds"):
            continue
        lines.append(
            f"| `{arm}` | `{s['historical_retention_mean']:.4f}` | **`{s['novel_ood_pass_rate_mean']:.4f}`** | "
            f"`{s['normalized_probe_loss_mean']:.4f}` | `{s['active_concepts_total']}` | `{s['second_order_concepts_total']}` | "
            f"`{s['donor_corruption_rate']:.3f}` | `{s['false_merge_rate']:.3f}` | `{s['stale_dependency_rate']:.3f}` | "
            f"`{s['domains_retroactively_reexpressed_total']}` |"
        )
    lines += ["", "## 2. By stratum / subcase (OOD pass, norm loss)", "",
              "| Subcase | " + " | ".join(f"`{a.split('_')[0]}`" for a in U2_4_ARMS) + " |",
              "| --- | " + " | ".join(":---:" for _ in U2_4_ARMS) + " |"]
    for key, by_arm in summary["by_subcase"].items():
        cells = []
        for arm in U2_4_ARMS:
            s = by_arm.get(arm, {})
            cells.append(f"`{s['novel_ood_pass_rate_mean']:.3f}` (`{s['normalized_probe_loss_mean']:.2f}`)" if s.get("n_worlds") else "-")
        lines.append(f"| `{key}` | " + " | ".join(cells) + " |")
    lines += ["", "## 3. World-paired inference (primary metric: novel OOD pass rate; Holm over 3 comparisons)", ""]
    for label, cmp in summary["paired_inference"]["novel_ood_pass_rate"].items():
        bs = cmp["bootstrap_a_minus_b"]
        lines.append(
            f"- **{label}** (`N = {cmp['n_paired_worlds']}`): delta `{bs['mean_delta']:+.4f}` "
            f"(95% CI `[{bs['ci95_low']:+.4f}, {bs['ci95_high']:+.4f}]`), sign p `{cmp['sign_test_favoring_a']['p_value_two_sided']:.6f}`, "
            f"Wilcoxon p `{cmp['wilcoxon_favoring_a']['p_value_two_sided']:.6f}`, Holm p `{cmp['wilcoxon_p_holm']:.6f}`"
        )
    late = summary["paired_inference"].get("late_identifiable_ood", {})
    if late:
        lines += ["", "### Late-Identifiable `u24_c` subset (retrospective re-expression)", ""]
        for label, cmp in late.items():
            bs = cmp["bootstrap_a_minus_b"]
            lines.append(f"- **{label}** (`N = {cmp['n_paired_worlds']}`): delta `{bs['mean_delta']:+.4f}`, "
                         f"Wilcoxon p `{cmp['wilcoxon_favoring_a']['p_value_two_sided']:.6f}`")
    lines += ["", f"- **Track A engine contract**: `{json.dumps(summary['track_a_contract'], sort_keys=True)}`"]
    if summary.get("design_revisions"):
        revs = sorted(set(summary["design_revisions"].values()))
        lines.append(
            f"- **World design revisions** (`{len(summary['design_revisions'])}` worlds, `{', '.join(revs)}`): `u24_c` "
            "Early-Identifiable worlds use ONE stationary true law for all steps; v1 drew pre- and post-refutation batches "
            "from different shape parameters (a ~12 sigma_o non-stationary DGP under fixed-scale evidence coding)."
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def run_u24_zero_token_validation(
    out_dir: Path,
    *,
    worlds: list[HiddenWorldEpisode] | None = None,
    arms: tuple[str, ...] = U2_4_ARMS,
    workers: int = 16,
) -> dict[str, Any]:
    assert_not_sealed_output_dir(out_dir)
    if not track_a_ready():
        raise U24TrackANotReadyError(f"Track A U2.4 engine contract not ready: {track_a_engine_contract_status()}")
    suite = worlds if worlds is not None else build_u24_zero_token_32_world_suite()
    jobs = [(w, arm) for w in suite for arm in arms]
    rows = run_process_trials(run_u24_zero_token_episode, jobs, max(1, min(int(workers), len(jobs))))
    rows_by_arm: dict[str, list[dict[str, Any]]] = {arm: [r for r in rows if r["arm"] == arm] for arm in arms}

    subcase_keys = sorted({f"{r['stratum']}::{r['subcase']}" for r in rows})
    late_rows = {arm: [r for r in rows_by_arm[arm] if r["subcase"] == U24_C_SUBCASES[1]] for arm in arms}
    summary = {
        "schema_version": "u2_4_zero_token_retrospective_dialectics_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "live_llm_calls": 0,
        "n_worlds": len(suite),
        "world_ids": [w.world_id for w in suite],
        "world_observation_digest": _digest_obj([[o.observation_digest() for o in w.observations] for w in suite]),
        "arms": list(arms),
        "arm_flags": {arm: U2_4_ARM_FLAGS[arm] for arm in arms},
        "engine_protocol": {
            "epistemic_scoring_mode": UNIFIED_NLL_MDL,
            "concept_proposal_mode": "deterministic_grammar",
            "public_noise_scale_ratio": U24_PUBLIC_NOISE_SCALE_RATIO,
            "max_active_queries": 0,
        },
        "track_a_contract": track_a_engine_contract_status(),
        "design_revisions": {
            w.world_id: w.oracle_audit_metadata["design_revision"] for w in suite if w.oracle_audit_metadata.get("design_revision")
        },
        "subcase_counts": dict(Counter(f"{w.oracle_audit_metadata['stratum']}::{w.oracle_audit_metadata.get('subcase', '')}" for w in suite)),
        "overall_by_arm": {arm: _agg(rows_by_arm[arm]) for arm in arms},
        "by_stratum": {st: {arm: _agg([r for r in rows_by_arm[arm] if r["stratum"] == st]) for arm in arms} for st in U24_STRATA},
        "by_subcase": {
            key: {arm: _agg([r for r in rows_by_arm[arm] if f"{r['stratum']}::{r['subcase']}" == key]) for arm in arms}
            for key in subcase_keys
        },
        "paired_inference": {
            "novel_ood_pass_rate": paired_arm_inference(rows_by_arm, "novel_ood_pass_rate", higher_is_better=True),
            "normalized_probe_loss": paired_arm_inference(rows_by_arm, "normalized_probe_loss", higher_is_better=False),
            "late_identifiable_ood": paired_arm_inference(late_rows, "novel_ood_pass_rate", higher_is_better=True),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "u2_4_zero_token_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "u2_4_zero_token_episodes.jsonl").write_text(
        "".join(_json_line(r) for r in sorted(rows, key=lambda r: (r["world_id"], r["arm"]))), encoding="utf-8"
    )
    (out_dir / "u2_4_zero_token_report.md").write_text(render_u24_zero_token_markdown(summary), encoding="utf-8")
    write_sha256sums(out_dir)
    return summary


# ============================================================================
# 6. Mode `forensic_2x2` (sealed U2.3 logs, strictly read-only)
# ============================================================================


class SealedReplayProposer:
    """Replays the recorded U2.3 GPT proposals of one episode verbatim, rebased onto the current theory hash."""

    def __init__(self, calls: list[dict[str, Any]], *, episode_key: str) -> None:
        self.by_eid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in sorted(calls, key=lambda c: int(c["call_seq"])):
            self.by_eid[str(c["evidence_id"])].append(c)
        digest = _digest_obj([[c["call_uuid"], c["request_sha256"]] for c in calls])[:16]
        self.replay_callback_id = f"u2_3_sealed_replay:{episode_key}:{digest}"
        self.replay_identity = self.replay_callback_id
        self.events: list[dict[str, Any]] = []

    def __call__(self, public_state: Any, obs: WorldObservation, diagnosis: Any, blanket: Any = None) -> list[TheoryPatch]:
        base = str(public_state.theory_sha256())
        cands = self.by_eid.get(obs.evidence_id, [])
        if not cands:
            self.events.append({"evidence_id": obs.evidence_id, "step_index": int(obs.step_index), "recorded_call": False})
            return []
        exact = [c for c in cands if c["base_theory_sha256"] == base]
        chosen = exact[0] if exact else cands[0]
        if chosen.get("observation_digest") and chosen["observation_digest"] != obs.observation_digest():
            raise ValueError(f"Sealed replay observation digest mismatch at {obs.evidence_id}")
        patches: list[TheoryPatch] = []
        for raw in chosen.get("proposed_patches") or []:
            data = deepcopy(raw)
            data["base_theory_sha256"] = base
            patches.append(TheoryPatch.from_dict(data))
        self.events.append(
            {
                "evidence_id": obs.evidence_id,
                "step_index": int(obs.step_index),
                "recorded_call": True,
                "call_seq": int(chosen["call_seq"]),
                "recorded_status": chosen.get("status"),
                "base_sha_exact_match": bool(exact),
                "n_replayed_patches": len(patches),
                "replayed_operations": [p.operation for p in patches],
            }
        )
        return patches


def load_sealed_u23_episode(sealed_dir: Path, world_id: str, arm: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    key = f"{world_id}__{arm}"
    ckpt = json.loads((sealed_dir / "checkpoints" / f"{key}.json").read_text(encoding="utf-8"))
    calls = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((sealed_dir / "checkpoints" / key).glob("c*.json"))]
    return ckpt["result_data"], calls


def _forensic_engine(cell: str, arm: str, proposer: Any) -> DialecticalRevisionEngine:
    spec = u2r.resolve_u2_live_arm_spec(arm)
    cfg = FORENSIC_CELLS[cell]
    kwargs: dict[str, Any] = {
        "arm": spec["engine_arm"],
        "use_blanket": True,
        "epistemic_scoring_mode": cfg["epistemic_scoring_mode"],
        "active_disambiguation_mode": "predictive_underdetermination",
        "max_active_queries": 0,
        "active_query_oracle": None,
        "external_proposer": proposer,
        "concept_evolution_enabled": bool(spec["concept_evolution_enabled"]),
        "concept_refutation_cascade_enabled": bool(spec["concept_refutation_cascade_enabled"]),
    }
    status = track_a_engine_contract_status()
    if status["ready"]:
        kwargs["concept_proposal_mode"] = cfg["concept_proposal_mode"]
        kwargs["retrospective_relifting_enabled"] = False
        if cfg["epistemic_scoring_mode"] == UNIFIED_NLL_MDL:
            kwargs["public_noise_scale_ratio"] = U24_PUBLIC_NOISE_SCALE_RATIO
    elif cell != "H00":
        raise U24TrackANotReadyError(f"Forensic cell {cell} requires the Track A U2.4 engine contract: {status}")
    return DialecticalRevisionEngine(**kwargs)


def run_forensic_episode(sealed_dir: Path, world: HiddenWorldEpisode, arm: str, cell: str) -> dict[str, Any]:
    sealed_result, calls = load_sealed_u23_episode(sealed_dir, world.world_id, arm)
    proposer = SealedReplayProposer(calls, episode_key=f"{world.world_id}__{arm}")
    engine = _forensic_engine(cell, arm, proposer)
    theory = GlobalTheoryState()
    reports: list[M11StepReport] = []
    snaps: dict[int, GlobalTheoryState] = {}
    steps: list[dict[str, Any]] = []
    for obs in world.observations:
        rep = engine.hegel_step(theory, obs)
        reports.append(rep)
        snaps[obs.step_index] = theory.clone()
        steps.append(
            {
                "step_index": int(obs.step_index),
                "domain": obs.domain,
                "chosen_action": rep.chosen_action,
                "candidate_scores": dict(rep.candidate_scores),
                "initial_rmse": round(float(rep.initial_rmse), 6) if math.isfinite(rep.initial_rmse) else None,
                "final_rmse": round(float(rep.final_rmse), 6) if math.isfinite(rep.final_rmse) else None,
                "active_concepts": sorted(
                    f"{cid}@v{c.version}:{c.body_ir}" for cid, c in theory.active_concept_index().items()
                ),
            }
        )
    metrics = compute_u24_episode_metrics(theory, world, reports, snaps)
    sealed_metrics = sealed_result.get("metrics") or {}
    fidelity = {
        k: {"sealed": sealed_metrics.get(k), "replayed": metrics.get(k),
            "match": sealed_metrics.get(k) is not None and abs(float(sealed_metrics[k]) - float(metrics[k])) <= 1e-6}
        for k in _FORENSIC_FIDELITY_KEYS
    }
    return {
        "world_id": world.world_id,
        "arm": arm,
        "cell": cell,
        "cell_config": FORENSIC_CELLS[cell],
        "sealed_stratum": sealed_result.get("stratum"),
        "replay_events": proposer.events,
        "all_proposals_base_sha_exact": all(e.get("base_sha_exact_match", True) for e in proposer.events if e.get("recorded_call")),
        "steps": steps,
        "metrics": {k: metrics[k] for k in (
            "historical_retention", "novel_ood_pass_rate", "normalized_probe_loss", "active_concept_count",
            "second_order_concept_count", "host_minted_concepts", "proposer_named_concepts", "donor_corrupted",
            "stale_dependency_count", "concept_bodies", "probe_pass",
        )},
        "sealed_metrics": {k: sealed_metrics.get(k) for k in _FORENSIC_FIDELITY_KEYS},
        "h00_fidelity": fidelity if cell == "H00" else None,
    }


def render_forensic_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Stage U2.4 Forensic 2x2 Attribution on Sealed U2.3 Live Logs (zero-token, read-only)",
        "",
        f"- **Sealed source**: `{summary['sealed_dir_name']}` (SHA256SUMS verified before & after: "
        f"`{summary['sealed_integrity_before_ok']}` / `{summary['sealed_integrity_after_ok']}`, listing unchanged: "
        f"`{summary['sealed_listing_unchanged']}`)",
        "- **Factors**: `T` host fixed templates (0 = deterministic_grammar, 1 = open_dialectical) x "
        "`S` scoring (0 = corroboration_aware, 1 = unified_nll_mdl); recorded GPT proposals held fixed.",
        "",
        "| World | Arm | Sealed OOD | H00 OOD (fidelity) | H10 OOD | H01 OOD | H11 OOD |",
        "| --- | --- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for w_key, cells in summary["per_episode"].items():
        world_id, arm = w_key.split("__")
        sealed = next(iter(cells.values()))["sealed_metrics"]["novel_ood_pass_rate"]
        row = [f"`{world_id}`", f"`{arm}`", f"`{sealed}`"]
        for cell in ("H00", "H10", "H01", "H11"):
            rec = cells.get(cell)
            if rec is None:
                row.append("-")
                continue
            ood = rec["metrics"]["novel_ood_pass_rate"]
            if cell == "H00":
                ok = all(v["match"] for v in rec["h00_fidelity"].values())
                row.append(f"`{ood:.3f}` ({'exact' if ok else 'DIVERGED'})")
            else:
                row.append(f"`{ood:.3f}`")
        lines.append("| " + " | ".join(row) + " |")
    eff = summary.get("effects")
    if eff:
        lines += ["", "## Mean effects across replayed episodes (OOD pass rate)", ""]
        for k, v in eff.items():
            lines.append(f"- **{k}**: `{v:+.4f}`" if isinstance(v, float) else f"- **{k}**: `{v}`")
    return "\n".join(lines) + "\n"


def run_u24_forensic_2x2(
    out_dir: Path,
    *,
    sealed_dir: Path = SEALED_U23_LIVE_DIR,
    world_ids: tuple[str, ...] = FORENSIC_WORLD_IDS,
    arms: tuple[str, ...] = FORENSIC_ARMS,
    cells: tuple[str, ...] = tuple(FORENSIC_CELLS),
) -> dict[str, Any]:
    sealed_dir = Path(sealed_dir).resolve()
    assert_not_sealed_output_dir(out_dir)
    if _is_within(Path(out_dir), sealed_dir):
        raise U24SealedEvidenceError("Forensic output must not be inside the sealed U2.3 directory")
    verify_sealed_dir_integrity(sealed_dir)
    listing_before = snapshot_dir_listing(sealed_dir)

    worlds_by_id = {w.world_id: w for w in u2r.build_u2_live_32_world_suite()}
    per_episode: dict[str, dict[str, Any]] = {}
    for wid in world_ids:
        for arm in arms:
            per_episode[f"{wid}__{arm}"] = {cell: run_forensic_episode(sealed_dir, worlds_by_id[wid], arm, cell) for cell in cells}

    verify_sealed_dir_integrity(sealed_dir)
    listing_after = snapshot_dir_listing(sealed_dir)
    if listing_after != listing_before:
        raise U24SealedEvidenceError("Sealed U2.3 directory listing changed during forensic replay")

    effects: dict[str, Any] = {}
    if all(c in cells for c in FORENSIC_CELLS):
        def mean_ood(cell: str) -> float:
            return float(np.mean([v[cell]["metrics"]["novel_ood_pass_rate"] for v in per_episode.values()]))

        h = {c: mean_ood(c) for c in FORENSIC_CELLS}
        effects = {
            "cell_means": {k: round(v, 6) for k, v in h.items()},
            "templates_main_effect": round(((h["H10"] - h["H00"]) + (h["H11"] - h["H01"])) / 2.0, 6),
            "scoring_main_effect": round(((h["H01"] - h["H00"]) + (h["H11"] - h["H10"])) / 2.0, 6),
            "interaction": round((h["H11"] - h["H01"]) - (h["H10"] - h["H00"]), 6),
        }
    h00_all_exact = all(
        all(f["match"] for f in v["H00"]["h00_fidelity"].values()) for v in per_episode.values() if "H00" in v
    )
    summary = {
        "schema_version": "u2_4_forensic_2x2_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "live_llm_calls": 0,
        "sealed_dir_name": sealed_dir.name,
        "sealed_integrity_before_ok": True,
        "sealed_integrity_after_ok": True,
        "sealed_listing_unchanged": True,
        "sealed_files_checked": len(listing_before),
        "world_ids": list(world_ids),
        "arms": list(arms),
        "cells": {c: FORENSIC_CELLS[c] for c in cells},
        "track_a_contract": track_a_engine_contract_status(),
        "h00_reproduces_sealed_all": h00_all_exact,
        "effects": effects,
        "per_episode": per_episode,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "u2_4_forensic_2x2_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "u2_4_forensic_2x2_report.md").write_text(render_forensic_markdown(summary), encoding="utf-8")
    write_sha256sums(out_dir)
    return summary


# ============================================================================
# 7. Modes `mock_32cli` / `live_32cli`
# ============================================================================


def resolve_u24_live_arm_spec(arm: str) -> dict[str, Any]:
    if arm not in U2_4_ARM_FLAGS:
        raise ValueError(f"Unknown U2.4 live arm: {arm!r}")
    invent = bool(U2_4_ARM_FLAGS[arm]["concept_evolution_enabled"])
    return {
        "arm_label": arm,
        "engine_arm": "FullHegel",
        **U2_4_ARM_FLAGS[arm],
        "allow_concept_invention": invent,
        "allowed_operations": (*_LIVE_BASE_OPS, "InventOperator") if invent else _LIVE_BASE_OPS,
    }


class U24JournaledProposer(u2r.U2JournaledProposer):
    """U2 journaled proposer (durable intents, crash recovery, budget caps) with the U2.4 dialectical context."""

    def __init__(self, journal: u2r.U2EpisodeJournal, spec: dict[str, Any], protocol: dict[str, Any], run_id: str) -> None:
        self.journal = journal
        self.budget_exhaustion = None
        self._intent = None
        is_mock = protocol["transport_mode"] == "mock"
        invent = bool(spec["allow_concept_invention"])
        self._mock_delegate = u2r.make_u2_public_only_mock_response_fn(invent) if is_mock else None
        IsolatedGPTTheoryProposer.__init__(
            self,
            arm=spec["engine_arm"],
            allowed_operations=spec["allowed_operations"],
            allow_concept_invention=invent,
            model=protocol["model"],
            reasoning_effort=protocol["reasoning_effort"],
            run_id=run_id,
            mode="mock" if is_mock else "live",
            use_bwrap_isolation=True,
            pause_on_infra_failure=True,
            max_patches=u2r.U2_MAX_PATCHES,
            max_retries=u2r.U2_MAX_RETRIES,
            mock_response_fn=self._dispatch_mock if is_mock else None,
            prior_call_receipts=journal.saved_calls(spec["allowed_operations"], invent),
            canary_forbidden_strings=U24_CANARY_FORBIDDEN_STRINGS,
            dialectical_context=True,
        )


def _run_u24_cli_trial_job(job: tuple[HiddenWorldEpisode, str, dict[str, Any], Path]) -> dict[str, Any]:
    world, arm, protocol, out_dir = job
    assert_u24_neutral_public_ids(world)
    spec = resolve_u24_live_arm_spec(arm)
    key = f"{world.world_id}__{arm}"
    ckpt_path = out_dir / "checkpoints" / f"{key}.json"
    journal = u2r.U2EpisodeJournal(out_dir, key)
    if ckpt_path.exists():
        saved = read_json_checkpoint(ckpt_path)
        if saved.get("status") == "completed":
            return saved["result_data"]

    run_id = _digest_obj([protocol["run_nonce"], key])[:16]
    proposer = U24JournaledProposer(journal, spec, protocol, run_id)
    engine = make_u24_engine(arm, concept_proposal_mode="open_dialectical", external_proposer=proposer)
    theory = GlobalTheoryState()
    reports: list[M11StepReport] = []
    snaps: dict[int, GlobalTheoryState] = {}
    timing = ExecutionTiming(("revision", "evaluation", "checkpoint"))
    status = "completed"
    pause_reason: str | None = None
    for obs in world.observations:
        try:
            with timing.phase("revision"):
                rep = engine.hegel_step(theory, obs)
        except InfraExecutionPausedError as exc:
            status, pause_reason = "paused", str(exc)
            break
        reports.append(rep)
        snaps[obs.step_index] = theory.clone()

    receipts = [r.to_dict() for r in proposer.call_receipts]
    metrics = None
    if status == "completed":
        with timing.phase("evaluation"):
            metrics = compute_u24_episode_metrics(theory, world, reports, snaps)
    result = {
        "status": status,
        "pause_reason": pause_reason,
        "budget_exhaustion": proposer.budget_exhaustion,
        "world_id": world.world_id,
        "stratum": str(world.oracle_audit_metadata.get("stratum", "")),
        "subcase": str(world.oracle_audit_metadata.get("subcase", "")),
        "arm": arm,
        "completed_steps": len(reports),
        "chosen_actions": [r.chosen_action for r in reports],
        "metrics": metrics,
        "cost_ledger": u2r._u2_cost_ledger(receipts),
        "execution_timing": timing.result(),
    }
    with timing.phase("checkpoint"), checkpoint_execution():
        write_json_checkpoint(ckpt_path, {"status": status, "world_id": world.world_id, "arm": arm, "result_data": result},
                              base=ckpt_path, allow_nan=False)
    return result



def _u24_init_io_worker() -> None:
    # Bound per-worker BLAS threads to 1 so 32 I/O-bound CLI workers never oversubscribe CPU.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1, user_api="blas")
    except Exception:
        pass


def _run_u24_dynamic_cli_pool(
    jobs: list[tuple[HiddenWorldEpisode, str, dict[str, Any], Path]],
    workers: int,
) -> list[dict[str, Any]]:
    # Run up to `workers` (32) true concurrent CLI processes with dynamic work-stealing,
    # bypassing physical-core 16-worker cap and skipping completed checkpoints upfront.
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    results: list[dict[str, Any] | None] = [None] * len(jobs)
    pending_indices: list[int] = []
    pending_jobs: list[tuple[HiddenWorldEpisode, str, dict[str, Any], Path]] = []
    for idx, job in enumerate(jobs):
        world, arm, _protocol, out_dir = job
        ckpt_path = out_dir / "checkpoints" / f"{world.world_id}__{arm}.json"
        if ckpt_path.exists():
            saved = read_json_checkpoint(ckpt_path)
            if saved.get("status") == "completed":
                results[idx] = saved["result_data"]
                continue
        pending_indices.append(idx)
        pending_jobs.append(job)

    if pending_jobs:
        pool_size = max(1, min(int(workers), len(pending_jobs)))
        if pool_size == 1:
            for idx, job in zip(pending_indices, pending_jobs):
                results[idx] = _run_u24_cli_trial_job(job)
        else:
            ctx = get_context("fork")
            with ProcessPoolExecutor(
                max_workers=pool_size,
                mp_context=ctx,
                initializer=_u24_init_io_worker,
            ) as ex:
                fut_map = {ex.submit(_run_u24_cli_trial_job, job): idx for idx, job in zip(pending_indices, pending_jobs)}
                for fut in as_completed(fut_map):
                    results[fut_map[fut]] = fut.result()

    return [r for r in results if r is not None]


def run_u24_parallel_cli_suite(
    *,
    out_dir: Path,
    transport_mode: str,
    workers: int = 32,
    model: str = "gpt-6.2-sol",
    reasoning_effort: str = "high",
    worlds: list[HiddenWorldEpisode] | None = None,
    arms: tuple[str, ...] = U2_4_ARMS,
    resume: bool = False,
) -> dict[str, Any]:
    if transport_mode not in {"mock", "live"}:
        raise ValueError(f"transport_mode must be 'mock' or 'live', got {transport_mode!r}")
    out_dir = Path(out_dir).resolve()
    assert_not_sealed_output_dir(out_dir)
    if not track_a_ready():
        raise U24TrackANotReadyError(f"Track A U2.4 engine contract not ready: {track_a_engine_contract_status()}")
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = worlds if worlds is not None else build_u24_live_32_world_suite()

    protocol_path = out_dir / "checkpoints" / "protocol.json"
    protocol_base = {
        "design": "U2.4_parallel_cli_retrospective_dialectics",
        "transport_mode": transport_mode,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "workers": int(workers),
        "arms": list(arms),
        "arm_flags": {a: U2_4_ARM_FLAGS[a] for a in arms},
        "world_ids": [w.world_id for w in suite],
        "world_observation_digest": _digest_obj([[o.observation_digest() for o in w.observations] for w in suite]),
        "engine_protocol": {
            "epistemic_scoring_mode": UNIFIED_NLL_MDL,
            "concept_proposal_mode": "open_dialectical",
            "public_noise_scale_ratio": U24_PUBLIC_NOISE_SCALE_RATIO,
            "max_active_queries": 0,
            "dialectical_context": True,
        },
        "max_logical_calls_per_episode": u2r.U2_MAX_LOGICAL_CALLS_PER_EPISODE,
        "scope1_v2_cap_per_episode": u2r.U2_SCOPE1_V2_CAP_PER_EPISODE,
    }
    if protocol_path.exists():
        if not resume:
            raise ValueError(f"{out_dir} already contains a U2.4 CLI run (append-only); pass --resume to continue it.")
        protocol = read_json_checkpoint(protocol_path)
        drift = {k for k in protocol_base if k != "workers" and protocol.get(k) != protocol_base[k]}
        if drift:
            raise ValueError(f"--resume protocol drift on {sorted(drift)}; refusing to mix protocols in one directory.")
    else:
        protocol = {**protocol_base, "run_nonce": uuid4().hex}
        write_json_checkpoint(protocol_path, protocol, allow_nan=False)

    jobs = [(w, arm, protocol, out_dir) for w in suite for arm in arms]
    rows = _run_u24_dynamic_cli_pool(jobs, max(1, int(workers)))

    all_receipts: list[dict[str, Any]] = []
    for row in rows:
        spec = resolve_u24_live_arm_spec(row["arm"])
        journal = u2r.U2EpisodeJournal(out_dir, f"{row['world_id']}__{row['arm']}")
        for c in journal.saved_calls(spec["allowed_operations"], bool(spec["allow_concept_invention"])):
            all_receipts.append({**c, "world_id": row["world_id"], "arm_label": row["arm"]})
    total_ledger = u2r._u2_cost_ledger(all_receipts)
    by_arm_ledger = {arm: u2r._u2_cost_ledger(c for c in all_receipts if c["arm_label"] == arm) for arm in arms}
    conservation = cost_policy.assert_hierarchical_ledger_conservation(
        reference_arm_ledger=total_ledger,
        context_label="U2.4 CLI partition",
        named_partition_ledgers={"arms": by_arm_ledger.values(), "episodes": (r["cost_ledger"] for r in rows)},
    )
    done_rows = [{**r["metrics"], "world_id": r["world_id"], "arm": r["arm"], "stratum": r["stratum"], "subcase": r["subcase"]}
                 for r in rows if r["status"] == "completed" and r["metrics"] is not None]
    rows_by_arm = {arm: [r for r in done_rows if r["arm"] == arm] for arm in arms}
    late_rows = {arm: [r for r in rows_by_arm[arm] if r["subcase"] == U24_C_SUBCASES[1]] for arm in arms}
    summary = {
        "schema_version": "u2_4_parallel_cli_retrospective_dialectics_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed" if all(r["status"] == "completed" for r in rows) else "paused",
        "protocol": protocol,
        "n_worlds": len(suite),
        "n_episodes": len(rows),
        "overall_by_arm": {arm: {**_agg(rows_by_arm[arm]), "cost_ledger": by_arm_ledger[arm]} for arm in arms},
        "by_stratum": {st: {arm: _agg([r for r in rows_by_arm[arm] if r["stratum"] == st]) for arm in arms} for st in U24_STRATA},
        "paired_inference": {
            "novel_ood_pass_rate": paired_arm_inference(rows_by_arm, "novel_ood_pass_rate", higher_is_better=True),
            "normalized_probe_loss": paired_arm_inference(rows_by_arm, "normalized_probe_loss", higher_is_better=False),
            "late_identifiable_ood": paired_arm_inference(late_rows, "novel_ood_pass_rate", higher_is_better=True),
        },
        "cost_conservation": {"total": total_ledger, "by_arm": by_arm_ledger, "conservation": conservation},
        "episodes": rows,
    }
    sum_path = out_dir / "u2_4_cli_validation_summary.json"
    rec_path = out_dir / "u2_4_cli_call_receipts.jsonl"
    md_path = out_dir / "u2_4_cli_validation_report.md"
    write_json_checkpoint(sum_path, summary, base=sum_path, indent=2, allow_nan=False)
    write_chunks_incrementally(rec_path, (_json_line(r) for r in all_receipts), base=rec_path)
    md = [
        f"# Stage U2.4 Parallel CLI Report (`mode = {transport_mode}`, `workers = {workers}`)",
        "",
        f"- **Status**: `{summary['status']}` (`{len(suite)}` worlds x `{len(arms)}` arms = `{len(rows)}` episodes, "
        f"Call-UUID conservation = `{conservation['conserved']}`)",
        "",
        "| Arm | Done | Retention | OOD Pass | Norm Loss | Concepts | Donor Corr. | Stale Dep. | Calls | Scope-1 v2 |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in arms:
        s = summary["overall_by_arm"][arm]
        cl = s["cost_ledger"]
        if s.get("n_worlds"):
            md.append(f"| `{arm}` | `{s['n_worlds']}` | `{s['historical_retention_mean']:.4f}` | **`{s['novel_ood_pass_rate_mean']:.4f}`** | "
                      f"`{s['normalized_probe_loss_mean']:.4f}` | `{s['active_concepts_total']}` | `{s['donor_corruption_rate']:.3f}` | "
                      f"`{s['stale_dependency_rate']:.3f}` | `{cl['call_count']}` | `{cl['scope1_v2_display']}` |")
        else:
            md.append(f"| `{arm}` | `0` | - | - | - | - | - | - | `{cl['call_count']}` | `{cl['scope1_v2_display']}` |")
    md += ["", "## World-paired inference (OOD pass; Holm over D vs B / C / A)", ""]
    for label, cmp in summary["paired_inference"]["novel_ood_pass_rate"].items():
        bs = cmp["bootstrap_a_minus_b"]
        md.append(f"- **{label}** (`N = {cmp['n_paired_worlds']}`): delta `{bs['mean_delta']:+.4f}` "
                  f"(95% CI `[{bs['ci95_low']:+.4f}, {bs['ci95_high']:+.4f}]`), Wilcoxon p `{cmp['wilcoxon_favoring_a']['p_value_two_sided']:.6f}`, "
                  f"Holm p `{cmp['wilcoxon_p_holm']:.6f}`")
    write_text_incrementally(md_path, "\n".join(md) + "\n", base=md_path)
    tracked = [sum_path, rec_path, md_path, *out_dir.joinpath("checkpoints").rglob("*.json"), *out_dir.joinpath("raw_events").rglob("*.jsonl")]
    sums_path = out_dir / "SHA256SUMS.txt"
    write_chunks_incrementally(
        sums_path,
        (f"{sha256_bytes(p)}  {p.relative_to(out_dir).as_posix()}\n" for p in sorted(tracked) if p.is_file()),
        base=sums_path,
    )
    return summary


# ============================================================================
# 8. CLI
# ============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage U2.4 Unified NLL/MDL + Retrospective Dialectical Abstraction runner.")
    parser.add_argument("--mode", choices=("forensic_2x2", "zero_token", "mock_32cli", "live_32cli"), required=True)
    parser.add_argument("--worlds", default="all", help="all | smoke4 | smoke8 | comma-separated world IDs")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cells", default="H00,H10,H01,H11", help="forensic_2x2 cells")
    parser.add_argument("--forensic-worlds", default=",".join(FORENSIC_WORLD_IDS))
    parser.add_argument("--forensic-arms", default=",".join(FORENSIC_ARMS))
    parser.add_argument("--allow-paid-live", action="store_true", help="Required to launch paid live_32cli calls.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode == "forensic_2x2":
        out_dir = (args.output_dir or DEFAULT_U24_ZERO_TOKEN_DIR).resolve()
        summary = run_u24_forensic_2x2(
            out_dir,
            world_ids=tuple(s for s in args.forensic_worlds.split(",") if s),
            arms=tuple(s for s in args.forensic_arms.split(",") if s),
            cells=tuple(s for s in args.cells.split(",") if s),
        )
        print(json.dumps({"mode": args.mode, "output_dir": str(out_dir), "h00_reproduces_sealed_all": summary["h00_reproduces_sealed_all"],
                          "effects": summary["effects"]}, indent=2))
        return
    if args.mode == "zero_token":
        out_dir = (args.output_dir or DEFAULT_U24_ZERO_TOKEN_DIR).resolve()
        worlds = select_worlds(build_u24_zero_token_32_world_suite(), args.worlds)
        summary = run_u24_zero_token_validation(out_dir, worlds=worlds, workers=args.workers)
        print(json.dumps({
            "mode": args.mode,
            "output_dir": str(out_dir),
            "n_worlds": summary["n_worlds"],
            "ood_pass": {a: summary["overall_by_arm"][a]["novel_ood_pass_rate_mean"] for a in U2_4_ARMS},
            "norm_loss": {a: summary["overall_by_arm"][a]["normalized_probe_loss_mean"] for a in U2_4_ARMS},
            "paired_ood": {k: {"mean_delta": v["bootstrap_a_minus_b"]["mean_delta"], "holm_p": v["wilcoxon_p_holm"]}
                           for k, v in summary["paired_inference"]["novel_ood_pass_rate"].items()},
        }, indent=2))
        return

    transport = "mock" if args.mode == "mock_32cli" else "live"
    if transport == "live" and not args.allow_paid_live:
        raise SystemExit("live_32cli launches PAID LLM calls; re-run with --allow-paid-live once approved.")
    out_dir = (args.output_dir or (DEFAULT_U24_MOCK_DIR if transport == "mock" else DEFAULT_U24_LIVE_DIR)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    worlds = select_worlds(build_u24_live_32_world_suite(), args.worlds)
    dir_fd = os.open(out_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(dir_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = run_u24_parallel_cli_suite(out_dir=out_dir, transport_mode=transport, workers=max(1, args.workers),
                                             model=args.model, reasoning_effort=args.reasoning_effort, worlds=worlds,
                                             resume=bool(args.resume))
    finally:
        os.close(dir_fd)
    print(json.dumps({
        "mode": args.mode,
        "status": summary["status"],
        "output_dir": str(out_dir),
        "n_episodes": summary["n_episodes"],
        "ood_pass": {a: summary["overall_by_arm"][a].get("novel_ood_pass_rate_mean") for a in U2_4_ARMS},
        "total_calls": summary["cost_conservation"]["total"]["call_count"],
        "scope1_v2_display": summary["cost_conservation"]["total"]["scope1_v2_display"],
        "conserved": summary["cost_conservation"]["conservation"]["conserved"],
    }, indent=2))


if __name__ == "__main__":
    main()
