#!/usr/bin/env python3
"""Stage U2.4 Errata + U3.0 Two-Trajectory Forensic Closure (`generate_u2_4_errata_and_u3_0_forensics.py`).

Strictly READ-ONLY over the sealed U2.4 evidence (zero paid LLM calls, zero writes into any existing
`docs/evidence/*` directory). Every sealed input directory is verified against its own `SHA256SUMS.txt` and its
file listing is snapshotted BEFORE and AFTER the run (abort on any mismatch).

Sealed inputs (7 live dirs = dev smoke4 + 6 model cells = 784 episodes, plus the zero-token/forensic bundle):
    docs/evidence/u2_4_live_32cli_*_20261130/
    docs/evidence/u2_4_zero_token_and_forensic_20261130/

Output (append-only, new directory):
    docs/evidence/u2_4_errata_and_u3_0_forensic_closure_20261201/
        u2_4_errata_report.md
        u2_4_errata_summary.json
        u3_0_two_trajectory_recovery.json
        SHA256SUMS.txt

Errata content (Batch 003 Neon ruling, rows "U2.4 784-ep Matrix"; GPT-6 Pro P1/P2; GPT-6.2 cross review):
    (1) N=28 smoke-excluded paired sensitivity next to the original N=32 numbers;
    (2) explicit Holm family disclosure (within-cell x3, cross-cell primary D-B x6, cross-cell all x18);
    (3) runtime commit / recovery map (per-episode commit = recorded value, else exactly "unknown_pre_binding");
    (4) `known + Nu` unknown-usage table;
    (5) uniform-uncached `P + 4O` cost sensitivity;
    (6) calibrated scoring terminology;
    (7) D-C attribution note;
    (8) `donor_corrupted` / `host_minted_concepts` breakdown with caveats.

U3.0 replay (`u3_0_two_trajectory_recovery.json`): zero-token replay of the two sealed U2.4 failure proposals through
the real `external_proposer -> hegel_step()` path, executed in isolated subprocesses against
  (a) the frozen anchor commit `6f172aedd` source tree (exported with `git archive`), and
  (b) the current working tree, ONLY when Track A `G1` (`GlobalTheoryState.execution_context`) is detected.
Per recorded candidate it reports compile/fit, gate, and win status. Nothing is inflated: post-divergence proposals
are verbatim replays conditioned on the sealed trajectory, and every failure reason is reported raw.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

# ----------------------------------------------------------------------------
# Code-root resolution. Worker subprocesses may point at an exported anchor tree.
# ----------------------------------------------------------------------------
_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]  # ".../Hegel Machine"
_CODE_ROOT = Path(os.environ.get("HEGEL_ERRATA_CODE_ROOT", str(_REPO_ROOT))).resolve()
if _CODE_ROOT != _REPO_ROOT:
    # Worker on an exported tree: purge this worktree's src/scripts (incl. the implicit script-dir sys.path[0]).
    _purge = {(_REPO_ROOT / "scripts").resolve(), (_REPO_ROOT / "src").resolve(), _REPO_ROOT}
    sys.path[:] = [p for p in sys.path if not p or Path(p).resolve() not in _purge]
for _p in (_CODE_ROOT / "scripts", _CODE_ROOT / "src"):
    while str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import run_u2_4_retrospective_dialectics as r24  # noqa: E402
from run_u1_unified_kernel_validation import sha256_bytes, write_sha256sums  # noqa: E402


# ============================================================================
# 0. Protocol constants
# ============================================================================

SCHEMA_VERSION = "u2_4_errata_and_u3_0_forensic_closure_v1"
EVIDENCE_ROOT: Path = (_REPO_ROOT / "docs" / "evidence").resolve()
DEFAULT_OUT_DIR: Path = EVIDENCE_ROOT / "u2_4_errata_and_u3_0_forensic_closure_20261201"
ZERO_TOKEN_DIR_NAME = "u2_4_zero_token_and_forensic_20261130"

DEV_CELL = "dev_smoke4_gpt62_sol_high"
CONFIRM_CELLS: tuple[str, ...] = (
    "gpt61_terra_high",
    "gpt62_astra_high",
    "gpt62_sol_high",
    "gpt62_sol_medium",
    "gpt6_astra_high",
    "gpt6_luna_high",
)
ALL_CELLS: tuple[str, ...] = (DEV_CELL, *CONFIRM_CELLS)


def cell_dir_name(cell: str) -> str:
    return f"u2_4_live_32cli_{cell}_20261130"


INPUT_DIR_NAMES: tuple[str, ...] = (*(cell_dir_name(c) for c in ALL_CELLS), ZERO_TOKEN_DIR_NAME)

ARMS: tuple[str, ...] = r24.U2_4_ARMS
ARM_SHORT: dict[str, str] = {a: a.split("_", 1)[0] for a in ARMS}
COMPARISONS: tuple[tuple[str, str, str], ...] = r24.U2_4_PRIMARY_COMPARISONS
METRICS: tuple[tuple[str, bool], ...] = (("novel_ood_pass_rate", True), ("normalized_probe_loss", False))
EXPECTED_SMOKE4: tuple[str, ...] = ("u24live_00", "u24live_08", "u24live_20", "u24live_24")

ANCHOR_COMMIT = "6f172aedd"
RUNTIME_COMMITS: tuple[str, ...] = ("e95014d19", "87eaabed1", "3606d97d1", "585bf7ef8", "6f172aedd")
UNKNOWN_PRE_BINDING = "unknown_pre_binding"
_COMMIT_KEY_RE = re.compile(r"(commit|git_sha|git_head|source_code_digest|source_tree|code_sha)", re.IGNORECASE)

#: Independent reference values quoted by the dual-GPT reviews (cross-check only; never used as inputs).
EXPECTED_UNKNOWN_BY_ARM: dict[str, tuple[int, int, int, int]] = {
    DEV_CELL: (3, 1, 1, 2),
    "gpt62_sol_high": (16, 17, 12, 21),
    "gpt62_astra_high": (6, 7, 8, 8),
    "gpt61_terra_high": (0, 0, 0, 0),
    "gpt62_sol_medium": (0, 0, 0, 0),
    "gpt6_astra_high": (0, 0, 0, 0),
    "gpt6_luna_high": (0, 0, 0, 0),
}
REF_02A_N28_D_VS_B_OOD: dict[str, dict[str, float]] = {
    "gpt61_terra_high": {"delta_pp": 15.476, "p_raw": 0.03125, "p_holm_within": 0.0625},
    "gpt62_astra_high": {"delta_pp": 5.952, "p_raw": 0.0625, "p_holm_within": 0.1875},
    "gpt62_sol_high": {"delta_pp": 10.714, "p_raw": 0.015625, "p_holm_within": 0.046875},
    "gpt62_sol_medium": {"delta_pp": 7.143, "p_raw": 0.03125, "p_holm_within": 0.09375},
    "gpt6_astra_high": {"delta_pp": 3.571, "p_raw": 0.25, "p_holm_within": 0.5},
    "gpt6_luna_high": {"delta_pp": 0.0, "p_raw": 1.0, "p_holm_within": 1.0},
}
REF_02A_D_VS_A_COST_PCT: dict[str, dict[str, float]] = {
    "gpt61_terra_high": {"known_v2": 0.55, "uniform_uncached": 7.52},
    "gpt62_astra_high": {"known_v2": -8.50, "uniform_uncached": 8.60},
    "gpt62_sol_high": {"known_v2": 1.53, "uniform_uncached": 9.94},
    "gpt62_sol_medium": {"known_v2": -3.06, "uniform_uncached": 8.82},
    "gpt6_astra_high": {"known_v2": 3.21, "uniform_uncached": 10.60},
    "gpt6_luna_high": {"known_v2": -6.06, "uniform_uncached": 4.72},
}

CALIBRATED_SCORING_TERM = (
    "fixed complexity surrogate + fixed-scale Gaussian residual score with unresolved abstention penalty"
)

#: U3.0 two-trajectory replay targets (sealed cells identified in 02a sections P0-01A / P0-01B / Q2.3).
REPLAY_TARGETS: tuple[dict[str, Any], ...] = (
    {
        "target_id": "T1_u24live_16_C_step6_same_id_c01_upgrade",
        "cell": "gpt62_sol_high",
        "world_id": "u24live_16",
        "arm": "C_Explicit_Cascade",
        "focus_steps": [6],
        "focus_description": "Step 6 (call c0008): same-ID InventOperator `c_01` upgrade "
                             "(body_ir p0*(1-exp(-p1*__a0))*exp(-p2*__a0)) plus three ordinary Generalize candidates.",
        "review_refs": ["02a P0-01B (sealed c0008.json)", "04 ruling G1 same-ID normalization"],
    },
    {
        "target_id": "T2_u24live_08_B_step2_3_c01_call_and_historical_dom2",
        "cell": "gpt6_astra_high",
        "world_id": "u24live_08",
        "arm": "B_Corrected_DynamicLibrary",
        "focus_steps": [2, 3],
        "focus_description": "Step 2 (call c0003): ordinary Specialize `(A + B*k_b) * c_01(k_a)` on dom_2; "
                             "Step 3 (call c0004): historical `domain=\"dom_2\"` InventOperator `c_modulated` + "
                             "dependent dom_3 Specialize `A * c_modulated(d_n, d_l)`.",
        "review_refs": ["02a P0-01A (sealed c0003.json)", "02a Q2.3 (sealed c0004.json)",
                        "04 ruling G1 registry wiring + historical domain revision"],
    },
)
_FIDELITY_KEYS: tuple[str, ...] = (
    "historical_retention", "novel_ood_pass_rate", "normalized_probe_loss", "active_concept_count", "max_concept_version",
)
_CORE_FILES: tuple[str, ...] = (
    "src/hegel_machine/cognition/m11_contracts.py",
    "src/hegel_machine/cognition/m11_theory_state.py",
    "src/hegel_machine/cognition/m11_revision_blanket.py",
    "src/hegel_machine/cognition/m11_dialectical_engine.py",
    "src/hegel_machine/cognition/m12_replay_kernel.py",
    "src/hegel_machine/cognition/m12_revision_policy.py",
    "src/hegel_machine/cognition/m11_live_llm_bridge.py",
)


class ErrataIntegrityError(RuntimeError):
    """Raised when a sealed input changed, or an output path would touch sealed evidence."""


# ============================================================================
# 1. Small utilities
# ============================================================================


def _r(x: Any, nd: int = 6) -> Any:
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return round(x, nd)


def _pct(new: float, old: float) -> float | None:
    if not old:
        return None
    return round(100.0 * (float(new) - float(old)) / float(old), 4)


def _git(*args: str) -> str:
    res = subprocess.run(["git", "-C", str(_REPO_ROOT), *args], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {res.stderr.strip()}")
    return res.stdout


def _parse_ts(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


# ============================================================================
# 2. Sealed-input integrity (before AND after)
# ============================================================================


def _full_listing(root: Path) -> dict[str, list[int]]:
    return {k: list(v) for k, v in r24.snapshot_dir_listing(root).items()}


def verify_inputs(input_dirs: dict[str, Path]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, d in input_dirs.items():
        if not d.is_dir():
            raise ErrataIntegrityError(f"Missing sealed input directory {d}")
        try:
            expected = r24.verify_sealed_dir_integrity(d)
        except r24.U24SealedEvidenceError as exc:
            raise ErrataIntegrityError(str(exc)) from exc
        listing = _full_listing(d)
        untracked = sorted(set(listing) - set(expected) - {"SHA256SUMS.txt"})
        missing = sorted(set(expected) - set(listing))
        if missing:
            raise ErrataIntegrityError(f"{name}: SHA256SUMS entries missing on disk: {missing[:5]}")
        out[name] = {
            "sha256sums_file_sha256": sha256_bytes(d / "SHA256SUMS.txt"),
            "n_sha256_entries": len(expected),
            "n_files_on_disk": len(listing),
            "untracked_files_not_in_sha256sums": untracked,
            "_listing": listing,
        }
    return out


def assert_inputs_unchanged(before: dict[str, dict[str, Any]], input_dirs: dict[str, Path]) -> dict[str, dict[str, Any]]:
    after = verify_inputs(input_dirs)
    for name in before:
        if before[name]["sha256sums_file_sha256"] != after[name]["sha256sums_file_sha256"]:
            raise ErrataIntegrityError(f"{name}: SHA256SUMS.txt changed during the run")
        if before[name]["_listing"] != after[name]["_listing"]:
            raise ErrataIntegrityError(f"{name}: file listing (size/mtime) changed during the run")
    return after


def assert_safe_out_dir(out_dir: Path, input_dirs: dict[str, Path], *, force: bool) -> None:
    out_dir = out_dir.resolve()
    for d in (*input_dirs.values(), *r24.SEALED_EVIDENCE_DIRS):
        d = Path(d).resolve()
        if out_dir == d or r24._is_within(out_dir, d) or r24._is_within(d, out_dir):
            raise ErrataIntegrityError(f"Refusing to write into / over sealed directory {d}")
    if r24._is_within(out_dir, EVIDENCE_ROOT) and out_dir.name != DEFAULT_OUT_DIR.name:
        raise ErrataIntegrityError(f"Inside docs/evidence only {DEFAULT_OUT_DIR.name} may be written (got {out_dir.name})")
    if out_dir.exists():
        own = {"u2_4_errata_report.md", "u2_4_errata_summary.json", "u3_0_two_trajectory_recovery.json", "SHA256SUMS.txt"}
        foreign = sorted(p.name for p in out_dir.iterdir() if p.name not in own)
        if foreign:
            raise ErrataIntegrityError(f"{out_dir} contains foreign files {foreign}; refusing to touch it")
        if not force:
            raise ErrataIntegrityError(f"{out_dir} already exists; pass --force to regenerate this script's own outputs")


# ============================================================================
# 3. Loading sealed cells
# ============================================================================


def load_cell(d: Path) -> dict[str, Any]:
    summary = json.loads((d / "u2_4_cli_validation_summary.json").read_text(encoding="utf-8"))
    receipts = [json.loads(line) for line in (d / "u2_4_cli_call_receipts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return {"summary": summary, "receipts": receipts}


def rows_by_arm(summary: dict[str, Any], exclude: set[str] = frozenset()) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS}
    for ep in summary["episodes"]:
        if ep["status"] != "completed" or ep.get("metrics") is None:
            raise ErrataIntegrityError(f"Non-completed sealed episode {ep['world_id']}__{ep['arm']}")
        if ep["world_id"] in exclude:
            continue
        out[ep["arm"]].append({**ep["metrics"], "world_id": ep["world_id"], "arm": ep["arm"],
                               "stratum": ep["stratum"], "subcase": ep["subcase"]})
    return out


# ============================================================================
# 4. Errata (1) + (2): N=28 sensitivity and Holm families
# ============================================================================


def _compact_cmp(cmp: dict[str, Any]) -> dict[str, Any]:
    bs = cmp["bootstrap_a_minus_b"]
    st = cmp["sign_test_favoring_a"]
    wx = cmp["wilcoxon_favoring_a"]
    return {
        "n_paired_worlds": int(cmp["n_paired_worlds"]),
        "mean_delta": _r(bs["mean_delta"]),
        "ci95": [_r(bs["ci95_low"]), _r(bs["ci95_high"])],
        "n_favoring_D": int(st["n_positive"]),
        "n_against_D": int(st["n_negative"]),
        "n_ties": int(st["n_ties"]),
        "sign_p_two_sided": _r(st["p_value_two_sided"]),
        "wilcoxon_p_two_sided": _r(wx["p_value_two_sided"]),
        "holm_within_cell_3": _r(cmp["wilcoxon_p_holm"]),
    }


def paired_block(cells: dict[str, dict[str, Any]], smoke: set[str]) -> dict[str, Any]:
    by_n: dict[str, Any] = {}
    recompute_checks: dict[str, Any] = {}
    for label, exclude in (("N32_original", set()), ("N28_smoke_excluded", smoke)):
        per_metric: dict[str, Any] = {}
        for metric, hib in METRICS:
            per_cell: dict[str, Any] = {}
            for cell in CONFIRM_CELLS:
                summ = cells[cell]["summary"]
                inf = r24.paired_arm_inference(rows_by_arm(summ, exclude), metric, higher_is_better=hib)
                per_cell[cell] = {lab: _compact_cmp(inf[lab]) for lab, _, _ in COMPARISONS}
                if not exclude:
                    sealed = summ["paired_inference"][metric]
                    ok = all(
                        abs(float(sealed[lab]["bootstrap_a_minus_b"]["mean_delta"]) - float(inf[lab]["bootstrap_a_minus_b"]["mean_delta"])) <= 1e-9
                        and abs(float(sealed[lab]["wilcoxon_favoring_a"]["p_value_two_sided"]) - float(inf[lab]["wilcoxon_favoring_a"]["p_value_two_sided"])) <= 1e-9
                        and abs(float(sealed[lab]["wilcoxon_p_holm"]) - float(inf[lab]["wilcoxon_p_holm"])) <= 1e-9
                        for lab, _, _ in COMPARISONS
                    )
                    recompute_checks[f"{cell}::{metric}"] = ok
            # Holm families (disclosure): primary D-B across cells (6) and all comparisons across cells (18).
            p_primary = {f"{c}::D_vs_B": per_cell[c]["D_vs_B"]["wilcoxon_p_two_sided"] for c in CONFIRM_CELLS}
            p_all = {f"{c}::{lab}": per_cell[c][lab]["wilcoxon_p_two_sided"] for c in CONFIRM_CELLS for lab, _, _ in COMPARISONS}
            h_primary = r24.holm_adjust(p_primary)
            h_all = r24.holm_adjust(p_all)
            for c in CONFIRM_CELLS:
                for lab, _, _ in COMPARISONS:
                    rec = per_cell[c][lab]
                    rec["holm_cross_cell_all_18"] = h_all[f"{c}::{lab}"]
                    rec["holm_cross_cell_primary_D_vs_B_6"] = h_primary.get(f"{c}::{lab}")
            n_sig = {
                "within_cell_3": sum(1 for c in CONFIRM_CELLS if per_cell[c]["D_vs_B"]["holm_within_cell_3"] < 0.05),
                "cross_cell_primary_D_vs_B_6": sum(1 for v in h_primary.values() if v < 0.05),
                "cross_cell_all_18_D_vs_B_only": sum(1 for c in CONFIRM_CELLS if h_all[f"{c}::D_vs_B"] < 0.05),
                "cross_cell_all_18_any": sum(1 for v in h_all.values() if v < 0.05),
            }
            per_metric[metric] = {"per_cell": per_cell, "n_D_vs_B_cells_holm_p_lt_0_05": n_sig}
        by_n[label] = per_metric
    # Cross-check the N=28 D-B OOD numbers against the independent 02a table.
    ref_check: dict[str, Any] = {}
    for c, ref in REF_02A_N28_D_VS_B_OOD.items():
        got = by_n["N28_smoke_excluded"]["novel_ood_pass_rate"]["per_cell"][c]["D_vs_B"]
        ref_check[c] = {
            "reference": ref,
            "recomputed": {"delta_pp": _r(100.0 * got["mean_delta"], 3), "p_raw": got["wilcoxon_p_two_sided"],
                           "p_holm_within": got["holm_within_cell_3"]},
            "match": abs(100.0 * got["mean_delta"] - ref["delta_pp"]) <= 0.01
            and abs(got["wilcoxon_p_two_sided"] - ref["p_raw"]) <= 1e-6
            and abs(got["holm_within_cell_3"] - ref["p_holm_within"]) <= 1e-6,
        }
    return {
        "unit_of_inference": "world (paired across arms within one model cell)",
        "test": "exact two-sided Wilcoxon signed-rank (Holm input, as in the sealed runner); sign test and "
                "seeded paired bootstrap CI reported alongside",
        "dev_cell_excluded_from_families": DEV_CELL,
        "results": by_n,
        "n32_recompute_matches_sealed_paired_inference": recompute_checks,
        "n32_recompute_all_match": all(recompute_checks.values()),
        "n28_cross_check_vs_02a_table": ref_check,
        "caveats": [
            "N=32 are the original pre-specified results and remain authoritative; N=28 is a post-hoc sensitivity.",
            "All six cells share the same 32 worlds (identical world_observation_digest); cells are NOT independent "
            "confirmations and their signs must not be treated as independent Bernoulli trials.",
            "5 model IDs / 6 model-effort cells (gpt-6.2-sol at high and medium).",
        ],
    }


def smoke_overlap_block(cells: dict[str, dict[str, Any]], smoke_ids: list[str]) -> dict[str, Any]:
    dev = cells[DEV_CELL]
    dev_worlds = list(dev["summary"]["protocol"]["world_ids"])
    dev_digests = sorted({str(r["observation_digest"]) for r in dev["receipts"] if r.get("observation_digest")})
    per_cell = {}
    for c in CONFIRM_CELLS:
        digs = {str(r["observation_digest"]) for r in cells[c]["receipts"] if r.get("observation_digest")}
        per_cell[c] = {
            "smoke_worlds_in_cell": sorted(set(dev_worlds) & set(cells[c]["summary"]["protocol"]["world_ids"])),
            "dev_observation_digests_present": sum(1 for d in dev_digests if d in digs),
            "world_observation_digest": cells[c]["summary"]["protocol"]["world_observation_digest"],
        }
    shared_digest = len({v["world_observation_digest"] for v in per_cell.values()}) == 1
    return {
        "smoke4_world_ids_from_select_worlds": smoke_ids,
        "dev_cell_world_ids": dev_worlds,
        "dev_distinct_observation_digests": len(dev_digests),
        "per_confirm_cell": per_cell,
        "all_confirm_cells_share_world_observation_digest": shared_digest,
        "episode_count": {"dev_smoke4": int(dev["summary"]["n_episodes"]),
                          "confirm": {c: int(cells[c]["summary"]["n_episodes"]) for c in CONFIRM_CELLS},
                          "total": int(dev["summary"]["n_episodes"]) + sum(int(cells[c]["summary"]["n_episodes"]) for c in CONFIRM_CELLS)},
    }


# ============================================================================
# 5. Errata (3): runtime commit / recovery map
# ============================================================================


def _find_commit_fields(obj: Any, path: str = "") -> list[tuple[str, Any]]:
    found: list[tuple[str, Any]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            if _COMMIT_KEY_RE.search(str(k)) and isinstance(v, (str, int)):
                found.append((p, v))
            found.extend(_find_commit_fields(v, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_find_commit_fields(v, f"{path}[{i}]"))
    return found


def commit_map_block(cells: dict[str, dict[str, Any]]) -> dict[str, Any]:
    commits: dict[str, Any] = {}
    for c in RUNTIME_COMMITS:
        try:
            line = _git("show", "-s", "--format=%H%x1f%cI%x1f%aI%x1f%s", c).strip()
            full, cdate, adate, subj = line.split("\x1f")
            commits[c] = {"full_sha": full, "committer_date": cdate, "author_date": adate, "subject": subj}
        except (RuntimeError, ValueError) as exc:
            commits[c] = {"error": str(exc)}

    per_cell: dict[str, Any] = {}
    per_episode: list[dict[str, Any]] = []
    n_recorded = 0
    for cell in ALL_CELLS:
        summ = cells[cell]["summary"]
        rec = cells[cell]["receipts"]
        proto_fields = _find_commit_fields(summ["protocol"], "protocol")
        starts, ends = [], []
        for ep in summ["episodes"]:
            et = ep.get("execution_timing") or {}
            s, e = _parse_ts(et.get("utc_start")), _parse_ts(et.get("utc_end"))
            starts += [s] if s else []
            ends += [e] if e else []
            fields = _find_commit_fields(ep, "episode")
            if fields:
                n_recorded += 1
                commit_val: Any = fields[0][1]
            else:
                commit_val = UNKNOWN_PRE_BINDING
            per_episode.append({
                "cell": cell, "world_id": ep["world_id"], "arm": ep["arm"], "runtime_commit": commit_val,
                "recorded_commit_fields": [f for f, _ in fields],
                "utc_start": et.get("utc_start"), "utc_end": et.get("utc_end"),
            })
        for r in rec:
            s, e = _parse_ts(r.get("started_at_utc")), _parse_ts(r.get("ended_at_utc"))
            starts += [s] if s else []
            ends += [e] if e else []
        w0, w1 = (min(starts) if starts else None), (max(ends) if ends else None)
        roots = sorted({
            str(a.get("raw_event_path", "")).split("/Hegel Machine/")[0]
            for r in rec for a in (r.get("attempt_receipts") or []) if a.get("raw_event_path")
        })
        try:
            seal = _git("log", "--diff-filter=A", "--format=%h%x1f%cI%x1f%s", "--",
                        f"docs/evidence/{cell_dir_name(cell)}/SHA256SUMS.txt").strip().splitlines()
            seal_info = dict(zip(("sha", "committer_date", "subject"), seal[-1].split("\x1f"))) if seal else None
        except RuntimeError:
            seal_info = None
        rel: dict[str, str] = {}
        for c, info in commits.items():
            ct = _parse_ts(info.get("committer_date"))
            if ct is None or w0 is None or w1 is None:
                rel[c] = "unknown"
            elif ct < w0:
                rel[c] = "committed_before_window"
            elif ct <= w1:
                rel[c] = "committed_during_window"
            else:
                rel[c] = "committed_after_window"
        retries = sum(1 for r in rec if int(r.get("attempt_count", 1)) > 1)
        non_ok = Counter(str(r.get("status")) for r in rec if r.get("status") != "ok")
        per_cell[cell] = {
            "execution_window_utc": [_iso(w0), _iso(w1)],
            "recorded_execution_worktree_roots": roots,
            "seal_commit": seal_info,
            "protocol_commit_fields": [f for f, _ in proto_fields],
            "runtime_commit": proto_fields[0][1] if proto_fields else UNKNOWN_PRE_BINDING,
            "commit_timing_relative_to_window": rel,
            "receipts_with_multiple_attempts": retries,
            "non_ok_receipt_status_counts": dict(sorted(non_ok.items())),
        }
    return {
        "policy": "Per-episode runtime commit = a recorded field if one exists; otherwise exactly "
                  f"'{UNKNOWN_PRE_BINDING}'. The final seal SHA is NEVER back-filled as the execution identity.",
        "commits": commits,
        "per_cell": per_cell,
        "episodes_with_recorded_commit": n_recorded,
        "episodes_total": len(per_episode),
        "per_episode": per_episode,
        "caveats": [
            "Commit timestamps are committer dates, not the moment a Python process imported the source; a commit "
            "'during_window' only shows the code MAY have changed for later-started or resumed workers.",
            "585bf7ef8 modifies cascade parameter-bound sanitation (optimizer behaviour, not only scheduling); no "
            "evidence asserts it contaminated any specific result, and no evidence proves it did not.",
            "Recorded raw_event_path roots show execution in the `u24-live-matrix-frozen` worktree, whose HEAD at "
            "each episode start was not bound into the protocol.",
        ],
    }


# ============================================================================
# 6. Errata (4) + (5): known + Nu and uniform-uncached P + 4O
# ============================================================================


def cost_block(cells: dict[str, dict[str, Any]]) -> dict[str, Any]:
    known_nu: dict[str, Any] = {}
    p4o: dict[str, Any] = {}
    for cell in ALL_CELLS:
        summ = cells[cell]["summary"]
        arms_k: dict[str, Any] = {}
        arms_p: dict[str, Any] = {}
        for i, arm in enumerate(ARMS):
            cl = summ["overall_by_arm"][arm]["cost_ledger"]
            ep_unknown = sum(int(ep["cost_ledger"]["usage_unknown_attempt_count"]) for ep in summ["episodes"] if ep["arm"] == arm)
            arms_k[arm] = {
                "scope1_v2_known": float(cl["scope1_v2_known"]),
                "unknown_usage_attempts": int(cl["usage_unknown_attempt_count"]),
                "unknown_usage_attempts_episode_sum": ep_unknown,
                "scope1_v2_display": cl["scope1_v2_display"],
                "call_count": int(cl["call_count"]),
                "expected_unknown_02a": EXPECTED_UNKNOWN_BY_ARM[cell][i],
                "matches_02a": int(cl["usage_unknown_attempt_count"]) == EXPECTED_UNKNOWN_BY_ARM[cell][i],
            }
            prompt, unc, cached, comp = (int(cl[k]) for k in ("prompt_tokens", "uncached_prompt_tokens", "cached_tokens", "completion_tokens"))
            arms_p[arm] = {
                "prompt_tokens": prompt, "uncached_prompt_tokens": unc, "cached_tokens": cached, "completion_tokens": comp,
                "cached_share_of_prompt": _r(cached / prompt if prompt else 0.0, 4),
                "known_v2_u_010c_4o": float(cl["scope1_v2_known"]),
                "uniform_uncached_P_plus_4O": prompt + 4 * comp,
                "uncached_only_plus_4O_literal": unc + 4 * comp,
            }
        tot = summ["cost_conservation"]["total"]
        a, d = arms_k[ARMS[0]], arms_k[ARMS[3]]
        dk = d["scope1_v2_known"] - a["scope1_v2_known"]
        ua, ud = a["unknown_usage_attempts"], d["unknown_usage_attempts"]
        if dk < 0 and ud == 0:
            bound = "D cheaper than A regardless of unknown-attempt cost (D has no unknown attempts)"
            b_max = None
        elif dk < 0:
            b_max = round(-dk / ud, 1)
            bound = (f"D guaranteed cheaper than A only if every unknown attempt costs < {b_max} units "
                     f"(worst case: D's {ud} unknown attempts at the bound B, A's {ua} at 0)")
        elif ua > 0:
            b_max = None
            bound = (f"D more expensive than A on known cost (+{round(dk, 1)}); D could only be cheaper if A's {ua} "
                     f"unknown attempts exceed D's {ud} by more than that amount")
        else:
            b_max = None
            bound = f"D more expensive than A on known cost (+{round(dk, 1)}) and A has no unknown attempts"
        known_nu[cell] = {
            "per_arm": arms_k,
            "cell_total": {"scope1_v2_known": float(tot["scope1_v2_known"]),
                           "unknown_usage_attempts": int(tot["usage_unknown_attempt_count"]),
                           "scope1_v2_display": tot["scope1_v2_display"]},
            "D_minus_A_known": round(dk, 1),
            "D_vs_A_formula": f"Delta C = {round(dk, 1)} + U_D({ud}) - U_A({ua})",
            "D_vs_A_upper_bound_condition": bound,
            "D_vs_A_break_even_per_unknown_attempt": b_max,
        }
        pa, pd = arms_p[ARMS[0]], arms_p[ARMS[3]]
        p4o[cell] = {
            "per_arm": arms_p,
            "D_vs_A_pct": {
                "known_v2_cached_0_1": _pct(pd["known_v2_u_010c_4o"], pa["known_v2_u_010c_4o"]),
                "uniform_uncached_P_plus_4O": _pct(pd["uniform_uncached_P_plus_4O"], pa["uniform_uncached_P_plus_4O"]),
                "uncached_only_plus_4O_literal": _pct(pd["uncached_only_plus_4O_literal"], pa["uncached_only_plus_4O_literal"]),
            },
            "reference_02a": REF_02A_D_VS_A_COST_PCT.get(cell),
        }
    expected_totals = {DEV_CELL: 7, "gpt62_sol_high": 66, "gpt62_astra_high": 29}
    totals_check = {
        c: {"expected": exp, "actual": known_nu[c]["cell_total"]["unknown_usage_attempts"],
            "match": exp == known_nu[c]["cell_total"]["unknown_usage_attempts"]}
        for c, exp in expected_totals.items()
    }
    confirm_unknown = sum(known_nu[c]["cell_total"]["unknown_usage_attempts"] for c in CONFIRM_CELLS)
    ref_match = {}
    for c in CONFIRM_CELLS:
        got = p4o[c]["D_vs_A_pct"]
        ref = REF_02A_D_VS_A_COST_PCT[c]
        ref_match[c] = {
            "known_v2_matches": abs(got["known_v2_cached_0_1"] - ref["known_v2"]) <= 0.01,
            "uniform_uncached_P_plus_4O_matches": abs(got["uniform_uncached_P_plus_4O"] - ref["uniform_uncached"]) <= 0.01,
            "uncached_only_literal_matches": abs(got["uncached_only_plus_4O_literal"] - ref["uniform_uncached"]) <= 0.01,
        }
    return {
        "known_plus_Nu": {
            "per_cell": known_nu,
            "expected_totals_check": totals_check,
            "confirm_matrix_unknown_attempts_total": confirm_unknown,
            "caveats": [
                "Unknown-usage attempts are NOT zero-cost; they are an upper-bound disclosure term (+Nu). No single "
                "per-attempt value is imputed.",
                "No unknown-usage proposal was observed to enter scientific state (successful calls carry known usage "
                "and isolated receipts): this is a cost-attribution / disclosure issue, not demonstrated state contamination.",
            ],
        },
        "uncached_sensitivity_P_plus_4O": {
            "definition": "uniform_uncached_P_plus_4O = prompt_tokens + 4*completion_tokens, i.e. cached prompt tokens "
                          "re-priced at the uncached rate (P = all prompt tokens). The literal variant "
                          "uncached_prompt_tokens + 4*completion_tokens (which DROPS cached tokens) is reported for "
                          "transparency only.",
            "known_v2_definition": "scope1_v2_known = uncached + 0.1*cached + 4*completion (per-call rounding).",
            "per_cell": p4o,
            "reference_02a_match": ref_match,
            "caveats": [
                "This does not deny real cache discounts; it shows cached-cost advantages cannot be read as the structural "
                "mechanism reducing model computation.",
                "Jobs were created world-major in fixed A/B/C/D order; cache differences may partly reflect ordering/time "
                "blocks (not asserted). U3 balances arm order, accounts and time blocks.",
            ],
        },
    }


# ============================================================================
# 7. Errata (6) + (7): terminology and D-C attribution
# ============================================================================


def terminology_block() -> dict[str, Any]:
    return {
        "calibrated_term": CALIBRATED_SCORING_TERM,
        "replaces": ["unified NLL/MDL", "MDL-optimal", "pure Gaussian NLL"],
        "explanation": [
            "`canonical_graph_mdl_bits` is a reproducible fixed-weight complexity surrogate (per-node / per-call weights, "
            "~1/4 log2 n integer charge); no code table, decoder, or Kraft condition is provided, so no strict MDL "
            "optimality or compression theorem follows from the function name.",
            "The data term is a Gaussian residual score at a FIXED public noise scale (public_noise_scale_ratio = "
            f"{r24.U24_PUBLIC_NOISE_SCALE_RATIO}); dropping the normalising constant is rank-preserving only while the "
            "evidence set and scale are fixed across candidates.",
            "For historical evidence that is still unresolved and that a candidate does not explain, a finite abstention "
            "penalty replaces the residual, so the objective is not one unconditional likelihood over all evidence.",
        ],
        "internal_identifier_note": "The internal mode string `unified_nll_mdl` is kept unchanged for replay identity; "
                                    "only its description is corrected (Neon ruling VETO #2: no Kraft coder, no rewrite "
                                    "of U2.4 internal scoring).",
    }


def dc_attribution_block() -> dict[str, Any]:
    engine_rel = "Hegel Machine/src/hegel_machine/cognition/m11_dialectical_engine.py"
    hits: list[dict[str, Any]] = []
    try:
        src = _git("show", f"{ANCHOR_COMMIT}:{engine_rel}")
        for i, line in enumerate(src.splitlines(), start=1):
            if "retrospective_relifting_enabled" in line and "isinstance" not in line and (
                "allow_linear" in line or "if " in line or "elif " in line or " and " in line
            ):
                hits.append({"line": i, "code": line.strip()[:200]})
    except RuntimeError as exc:
        hits.append({"error": str(exc)})
    return {
        "statement": "D vs C toggles the WHOLE retrospective package, not relifting alone. "
                     "`retrospective_relifting_enabled` also gates linear concept admission "
                     "(`allow_linear=bool(self.retrospective_relifting_enabled)`) and other retrospective branches, "
                     "so D-C must be described as the incremental effect of the retrospective feature package.",
        "arm_flags": {a: r24.U2_4_ARM_FLAGS[a] for a in ARMS},
        "gating_sites_at_anchor_commit": {"commit": ANCHOR_COMMIT, "file": engine_rel, "sites": hits},
    }


# ============================================================================
# 8. Errata (8): donor_corrupted / host_minted_concepts breakdown
# ============================================================================


_HOST_NAME_RE = re.compile(r"^c_\d+$")


def provenance_block(cells: dict[str, dict[str, Any]], worlds_meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cell in ALL_CELLS:
        summ = cells[cell]["summary"]
        proposed_ids: dict[tuple[str, str], set[str]] = defaultdict(set)
        for r in cells[cell]["receipts"]:
            for p in r.get("proposed_patches") or []:
                cs = p.get("concept_spec") or {}
                if cs.get("concept_id"):
                    proposed_ids[(r["world_id"], r["arm_label"])].add(str(cs["concept_id"]))
        donor_by_world_arm = {(ep["world_id"], ep["arm"]): bool(ep["metrics"]["donor_corrupted"]) for ep in summ["episodes"]}
        per_arm: dict[str, Any] = {}
        for arm in ARMS:
            eps = [ep for ep in summ["episodes"] if ep["arm"] == arm]
            donor_eps = [ep for ep in eps if worlds_meta[ep["world_id"]].get("donor_domains")]
            corrupted = [ep for ep in donor_eps if ep["metrics"]["donor_corrupted"]]
            shared_with_a = [ep for ep in corrupted if donor_by_world_arm.get((ep["world_id"], ARMS[0]))]
            by_sub = Counter(worlds_meta[ep["world_id"]].get("subcase", "") for ep in corrupted)
            host = sum(int(ep["metrics"]["host_minted_concepts"]) for ep in eps)
            named = sum(int(ep["metrics"]["proposer_named_concepts"]) for ep in eps)
            collide = 0
            c_nn_total = 0
            for ep in eps:
                ids = [b["concept_id"] for b in ep["metrics"].get("concept_bodies") or []]
                for cid in ids:
                    if _HOST_NAME_RE.match(cid):
                        c_nn_total += 1
                        if cid in proposed_ids[(ep["world_id"], arm)]:
                            collide += 1
            per_arm[arm] = {
                "episodes": len(eps),
                "episodes_with_donor_domains": len(donor_eps),
                "donor_corrupted_v1": len(corrupted),
                "donor_corrupted_v1_rate_over_all_episodes": _r(len(corrupted) / len(eps) if eps else 0.0, 4),
                "donor_corrupted_v1_rate_over_donor_episodes": _r(len(corrupted) / len(donor_eps) if donor_eps else 0.0, 4),
                "donor_corrupted_by_subcase": dict(sorted(by_sub.items())),
                "donor_corrupted_also_in_arm_A_same_world": len(shared_with_a) if arm != ARMS[0] else None,
                "false_merge": sum(1 for ep in eps if ep["metrics"]["false_merge"]),
                "host_minted_concepts_v1": host,
                "proposer_named_concepts_v1": named,
                "c_NN_named_final_concepts": c_nn_total,
                "c_NN_ids_also_proposed_by_LLM_same_episode": collide,
            }
        out[cell] = per_arm
    return {
        "per_cell": out,
        "caveats": [
            "v1 `donor_corrupted` = ANY held-out donor-domain probe fails at its scoring snapshot; it counts donors that "
            "were never learned (pre-existing failure) as well as revision-induced degradation. It is NOT a "
            "before/after damage measure (02a P2-01).",
            "`donor_corrupted_also_in_arm_A_same_world` is a heuristic: arm A has no concept evolution, so a shared "
            "failure suggests (does not prove) a pre-existing difficulty rather than concept-transfer damage.",
            "v1 `host_minted_concepts` counts final active concepts whose ID matches `c_NN` (name-prefix heuristic, "
            "02a P2-02). LLMs also propose `c_NN` IDs (e.g. sol-high u24live_16 C proposed `c_01`); "
            "`c_NN_ids_also_proposed_by_LLM_same_episode` counts such ambiguous collisions. True provenance requires "
            "candidate-source receipts (U3 G5 core).",
        ],
    }


# ============================================================================
# 9. U3.0 two-trajectory replay (worker side: runs inside an isolated subprocess)
# ============================================================================


def _classify_reason(msg: str) -> str:
    m = msg.lower()
    if "overwrite existing concept_id" in m or "cannot overwrite" in m:
        return "compile:same_id_invent_rejected"
    if "unknown concept" in m or "disallowed or unknown" in m:
        return "compile:concept_registry_or_unknown_concept"
    if "domain differs" in m:
        return "compile:historical_domain_rejected"
    if "capability" in m or "allowed" in m:
        return "compile:capability_or_authority"
    if "violates bounds" in m:
        return "compile:concept_parameter_value_violates_declared_bounds"
    if "fit" in m or "bound" in m or "converge" in m:
        return "fit:joint_or_symbolic_fit_failed"
    if "stale" in m:
        return "compile:stale_base"
    return "compile_or_fit:other"


def _proposal_view(p: Any) -> dict[str, Any]:
    extra = {k: getattr(p, k) for k in ("requested_operation", "effective_operation") if hasattr(p, k)}
    return {
        "action": p.action,
        "primary_node_id": p.primary_node_id,
        "gate_passed": bool(p.gate_passed),
        "gate_reason": str(p.gate_reason),
        "objective_score": _r(p.objective_score),
        "new_rmse": _r(p.new_rmse),
        "history_loss": _r(p.history_loss),
        **{k: (str(v) if v is not None else None) for k, v in extra.items()},
    }


def replay_one_target(target: dict[str, Any], evidence_root: Path) -> dict[str, Any]:
    from hegel_machine.cognition.m11_theory_state import GlobalTheoryState

    g1_detected = hasattr(GlobalTheoryState, "execution_context")
    cell_dir = evidence_root / cell_dir_name(target["cell"])
    key = f"{target['world_id']}__{target['arm']}"
    sealed_result = json.loads((cell_dir / "checkpoints" / f"{key}.json").read_text(encoding="utf-8"))["result_data"]
    calls_all = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((cell_dir / "checkpoints" / key).glob("c*.json"))]
    calls = [c for c in calls_all if c.get("status") == "ok"]
    dropped = [{"call_seq": int(c["call_seq"]), "evidence_id": c["evidence_id"], "status": c.get("status")}
               for c in calls_all if c.get("status") != "ok"]
    world = {w.world_id: w for w in r24.build_u24_live_32_world_suite()}[target["world_id"]]
    proposer = r24.SealedReplayProposer(calls, episode_key=key)
    engine = r24.make_u24_engine(target["arm"], concept_proposal_mode="open_dialectical", external_proposer=proposer)

    # ---- purely observational instance-level instrumentation (no behaviour change) ----
    state: dict[str, Any] = {"patch_log": [], "evaluated": [], "ext_ids": {}}
    orig_apply = engine._apply_external_patch
    orig_validate = engine._validate_external_delta
    orig_eval = engine.evaluate_candidate

    def apply_wrapper(theory, obs, diagnosis, patch, initial_rmse):  # noqa: ANN001
        idx = len(state["patch_log"])
        cs = patch.concept_spec
        cs_id = getattr(cs, "concept_id", None) if cs is not None and not isinstance(cs, dict) else (cs or {}).get("concept_id")
        entry: dict[str, Any] = {
            "patch_index": idx, "operation": patch.operation, "domain": patch.domain,
            "proposed_expression": patch.proposed_expression, "concept_id": cs_id,
            "target_node_ids": list(patch.target_node_ids),
            "compound_group_id": getattr(patch, "compound_group_id", None),
        }
        state["patch_log"].append(entry)
        try:
            res = orig_apply(theory, obs, diagnosis, patch, initial_rmse)
        except Exception as exc:  # noqa: BLE001 - re-raised unchanged
            entry.update({"compiled_and_fit": False, "error_type": type(exc).__name__, "error": str(exc)[:500],
                          "error_class_heuristic": _classify_reason(str(exc)), "candidates": []})
            raise
        res_list = list(res)
        entry.update({"compiled_and_fit": True, "n_candidates_built": len(res_list), "candidates": []})
        for p in res_list:
            state["ext_ids"][id(p)] = (idx, p)
        return res_list

    def validate_wrapper(theory, proposal, patch):  # noqa: ANN001
        hit = state["ext_ids"].get(id(proposal))
        try:
            out = orig_validate(theory, proposal, patch)
        except Exception as exc:  # noqa: BLE001
            if hit:
                state["patch_log"][hit[0]].setdefault("delta_validation_failures", []).append(
                    {"action": proposal.action, "error": str(exc)[:300], "error_class_heuristic": _classify_reason(str(exc))})
            raise
        if hit:
            state["patch_log"][hit[0]].setdefault("delta_validation_passed", 0)
            state["patch_log"][hit[0]]["delta_validation_passed"] += 1
        return out

    def eval_wrapper(theory, obs, proposal, **kw):  # noqa: ANN001
        out = orig_eval(theory, obs, proposal, **kw)
        state["evaluated"].append(out)
        return out

    engine._apply_external_patch = apply_wrapper
    engine._validate_external_delta = validate_wrapper
    engine.evaluate_candidate = eval_wrapper

    sealed_actions = list(sealed_result.get("chosen_actions") or [])
    theory = GlobalTheoryState()
    reports, snaps, steps = [], {}, []
    for obs in world.observations:
        state["patch_log"], state["evaluated"], state["ext_ids"] = [], [], {}
        n_rcpt0 = len(theory.verification_receipts._events)
        rep = engine.hegel_step(theory, obs)
        reports.append(rep)
        snaps[obs.step_index] = theory.clone()
        valid = [p for p in state["evaluated"] if p.gate_passed]
        winner = min(valid, key=engine._winner_key) if valid else None
        ext_by_obj = {id(p): idx for idx, p in state["ext_ids"].values()}
        for p in state["evaluated"]:
            if id(p) in ext_by_obj:
                view = _proposal_view(p)
                view["won"] = p is winner
                state["patch_log"][ext_by_obj[id(p)]]["candidates"].append(view)
        for entry in state["patch_log"]:
            cands = entry.get("candidates") or []
            entry["passed_gate"] = any(c["gate_passed"] for c in cands)
            entry["won_step"] = any(c["won"] for c in cands)
        new_rcpts = theory.verification_receipts._events[n_rcpt0:]
        op_rcpts = [
            {"kind": e["kind"], "details": {k: v for k, v in e["details"].items() if "operation" in k or k in ("stage", "reason")}}
            for e in new_rcpts
            if any("operation" in k for k in e["details"]) and e.get("evidence_id") == obs.evidence_id
        ]
        ev = next((e for e in reversed(proposer.events) if e["evidence_id"] == obs.evidence_id), {})
        steps.append({
            "step_index": int(obs.step_index),
            "domain": obs.domain,
            "is_focus_step": int(obs.step_index) in target["focus_steps"],
            "recorded_call_seq": ev.get("call_seq"),
            "recorded_base_sha_exact_match": ev.get("base_sha_exact_match"),
            "chosen_action": rep.chosen_action,
            "report_requested_operation": getattr(rep, "requested_operation", None),
            "report_effective_operation": getattr(rep, "effective_operation", None),
            "sealed_chosen_action": sealed_actions[int(obs.step_index)] if int(obs.step_index) < len(sealed_actions) else None,
            "winner_recomputed": None if winner is None else {"action": winner.action, "primary_node_id": winner.primary_node_id,
                                                              "external": id(winner) in ext_by_obj},
            "winner_recompute_consistent": (winner.action if winner else "NoChange") == rep.chosen_action,
            "final_rmse": _r(rep.final_rmse),
            "contradiction_resolved": bool(rep.contradiction_resolved),
            "recorded_patches": deepcopy(state["patch_log"]),
            "operation_receipts": op_rcpts,
            "active_concepts_after": sorted(f"{cid}@v{c.version}:{c.body_ir}" for cid, c in theory.active_concept_index().items()),
        })
    metrics = r24.compute_u24_episode_metrics(theory, world, reports, snaps)
    mint_v2: Any = None
    try:
        from hegel_machine.cognition import m11_contracts as _mc

        fn = getattr(_mc, "summarize_concept_mint_provenance", None)
        if callable(fn):
            mint_v2 = json.loads(json.dumps(fn(theory), sort_keys=True, default=str))
    except Exception as exc:  # noqa: BLE001 - provenance helper is optional (absent pre-G5)
        mint_v2 = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    sm = sealed_result.get("metrics") or {}
    fidelity = {k: {"sealed": sm.get(k), "replayed": metrics.get(k),
                    "match": sm.get(k) is not None and abs(float(sm[k]) - float(metrics[k])) <= 1e-6} for k in _FIDELITY_KEYS}
    focus = [s for s in steps if s["is_focus_step"]]
    return {
        **{k: target[k] for k in ("target_id", "cell", "world_id", "arm", "focus_steps", "focus_description", "review_refs")},
        "g1_detected_in_code_tree": g1_detected,
        "replay_callback_id": proposer.replay_callback_id,
        "non_ok_calls_dropped_from_replay": dropped,
        "pre_focus_trajectory_matches_sealed_actions": all(
            s["chosen_action"] == s["sealed_chosen_action"] for s in steps if s["step_index"] < min(target["focus_steps"])),
        "all_recorded_bases_exact_before_focus": all(
            s["recorded_base_sha_exact_match"] in (True, None) for s in steps if s["step_index"] < min(target["focus_steps"])),
        "steps": steps,
        "focus_summary": [
            {"step_index": s["step_index"], "chosen_action": s["chosen_action"], "sealed_chosen_action": s["sealed_chosen_action"],
             "patches": [{k: p.get(k) for k in ("patch_index", "operation", "domain", "concept_id", "compiled_and_fit",
                                                 "n_candidates_built", "error_class_heuristic", "error", "passed_gate",
                                                 "won_step")}
                         for p in s["recorded_patches"]]}
            for s in focus
        ],
        "episode_metrics_replayed": {k: metrics.get(k) for k in _FIDELITY_KEYS},
        "concept_mint_provenance_v2_replayed": mint_v2,
        "episode_metrics_sealed": {k: sm.get(k) for k in _FIDELITY_KEYS},
        "episode_fidelity_vs_sealed": fidelity,
        "sealed_chosen_actions": sealed_result.get("chosen_actions"),
        "replayed_chosen_actions": [s["chosen_action"] for s in steps],
    }


def _replay_worker_main(args_json: str) -> None:
    import hegel_machine.cognition.m11_dialectical_engine as _eng
    import hegel_machine.cognition.m11_theory_state as _ts

    payload = json.loads(args_json)
    loaded = {"run_u2_4_retrospective_dialectics": Path(r24.__file__).resolve(),
              "m11_dialectical_engine": Path(_eng.__file__).resolve(), "m11_theory_state": Path(_ts.__file__).resolve()}
    stray = {k: str(v) for k, v in loaded.items() if not r24._is_within(v, _CODE_ROOT)}
    if stray:
        raise ErrataIntegrityError(f"Replay worker imported modules outside its code root {_CODE_ROOT}: {stray}")
    evidence_root = Path(payload["evidence_root"])
    out = [replay_one_target(t, evidence_root) for t in payload["targets"]]
    for t in out:
        t["worker_modules_verified_within_code_root"] = sorted(loaded)
    sys.stdout.write("\n@@REPLAY_JSON@@\n" + json.dumps(out, sort_keys=True, allow_nan=False) + "\n")


def _core_tree_identity(code_root: Path) -> dict[str, Any]:
    digests = {}
    for rel in _CORE_FILES:
        p = code_root / rel
        digests[rel] = sha256_bytes(p) if p.is_file() else None
    combined = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    return {"core_file_sha256": digests, "core_tree_digest": combined}


def run_replay_subprocess(code_root: Path, label: str) -> dict[str, Any]:
    env = dict(os.environ)
    env["HEGEL_ERRATA_CODE_ROOT"] = str(code_root)
    env["PYTHONPATH"] = os.pathsep.join([str(code_root / "src"), str(code_root / "scripts"), str(code_root)])
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    payload = json.dumps({"evidence_root": str(EVIDENCE_ROOT), "targets": list(REPLAY_TARGETS)})
    res = subprocess.run([sys.executable, str(_THIS_FILE), "--_replay-worker", payload],
                         capture_output=True, text=True, env=env, cwd=str(code_root), check=False)
    if res.returncode != 0 or "@@REPLAY_JSON@@" not in res.stdout:
        return {"label": label, "status": "worker_failed", "returncode": res.returncode,
                "stderr_tail": res.stderr[-4000:]}
    data = json.loads(res.stdout.split("@@REPLAY_JSON@@", 1)[1].strip())
    return {"label": label, "status": "completed", "targets": data}


def replay_block(mode: str) -> dict[str, Any]:
    from hegel_machine.cognition.m11_theory_state import GlobalTheoryState

    g1_now = hasattr(GlobalTheoryState, "execution_context")
    head = _git("rev-parse", "HEAD").strip()
    dirty = [ln for ln in _git("status", "--porcelain", "--", "src", "scripts").splitlines() if ln.strip()]
    block: dict[str, Any] = {
        "schema_version": "u3_0_two_trajectory_recovery_v1",
        "live_llm_calls": 0,
        "entry_point": "SealedReplayProposer as DialecticalRevisionEngine.external_proposer -> hegel_step()",
        "engine_factory": "run_u2_4_retrospective_dialectics.make_u24_engine(arm, concept_proposal_mode='open_dialectical')",
        "replay_mode": mode,
        "targets": list(REPLAY_TARGETS),
        "instrumentation_note": "Instance-level observational wrappers on _apply_external_patch / _validate_external_delta / "
                                "evaluate_candidate; they re-raise unchanged and never alter return values. The step winner "
                                "is recomputed as min(gate-passed, key=engine._winner_key) and cross-checked against the "
                                "reported chosen_action (max_active_queries=0, so no query re-evaluation occurs).",
        "honesty_caveats": [
            "Replayed proposals are the verbatim sealed GPT patches rebased onto the replayed theory hash. Once the replayed "
            "trajectory diverges from the sealed one, later proposals were conditioned on a different (sealed) state; "
            "post-divergence episode metrics are NOT an estimate of live behaviour.",
            "`error_class_heuristic` is a regex over exception messages; the raw message is always reported.",
            "Non-ok sealed calls (e.g. 'interrupted', no patches) are dropped so the same recorded proposal that the live "
            "run consumed is replayed.",
        ],
        "current_tree": {"git_head": head, "dirty_src_or_scripts": dirty, "g1_detected": g1_now,
                         **_core_tree_identity(_REPO_ROOT)},
    }
    if mode == "skip":
        block["status"] = "skipped_by_flag"
        return block
    if mode == "require" and not g1_now:
        raise ErrataIntegrityError("--replay require: Track A G1 (GlobalTheoryState.execution_context) not detected")

    runs: dict[str, Any] = {}
    tmp = Path(tempfile.mkdtemp(prefix="u24_errata_anchor_"))
    try:
        top = Path(_git("rev-parse", "--show-toplevel").strip())
        rel = _REPO_ROOT.relative_to(top).as_posix()
        arch = subprocess.run(["git", "-C", str(top), "archive", ANCHOR_COMMIT, f"{rel}/src", f"{rel}/scripts"],
                              capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(tmp)], input=arch, check=True)
        anchor_root = tmp / rel
        anchor = run_replay_subprocess(anchor_root, f"anchor_{ANCHOR_COMMIT}_pre_G1")
        anchor["code_identity"] = {"git_commit": _git("rev-parse", ANCHOR_COMMIT).strip(), **_core_tree_identity(anchor_root)}
        runs["anchor_pre_G1"] = anchor
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if g1_now:
        cur = run_replay_subprocess(_REPO_ROOT, "current_tree_post_G1")
        cur["code_identity"] = {"git_head": head, "dirty_src_or_scripts": dirty, **_core_tree_identity(_REPO_ROOT)}
        runs["current_post_G1"] = cur
        block["status"] = "completed" if all(r["status"] == "completed" for r in runs.values()) else "worker_failed"
    else:
        runs["current_post_G1"] = {"status": "pending_track_a_G1",
                                   "reason": "GlobalTheoryState.execution_context not present in the current tree"}
        block["status"] = "partial_pending_track_a_G1" if runs["anchor_pre_G1"]["status"] == "completed" else "worker_failed"
    block["runs"] = runs
    block["verdict"] = _replay_verdict(runs)
    return block


def _replay_verdict(runs: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for run_key, run in runs.items():
        if run.get("status") != "completed":
            out[run_key] = run.get("status")
            continue
        per_t = {}
        for t in run["targets"]:
            per_step = {}
            for fs in t["focus_summary"]:
                per_step[str(fs["step_index"])] = {
                    "chosen_action": fs["chosen_action"],
                    "patches": [
                        f"#{p['patch_index']} {p['operation']}@{p['domain']}"
                        + (f"[{p['concept_id']}]" if p.get("concept_id") else "")
                        + f": compiled_and_fit={p['compiled_and_fit']}, gate={p['passed_gate']}, won={p['won_step']}"
                        + ("" if p["compiled_and_fit"] else f" ({p['error_class_heuristic']})")
                        for p in fs["patches"]
                    ],
                }
            per_t[t["target_id"]] = {
                "focus_steps": per_step,
                "episode_ood_replayed": t["episode_metrics_replayed"].get("novel_ood_pass_rate"),
                "episode_ood_sealed": t["episode_metrics_sealed"].get("novel_ood_pass_rate"),
                "pre_focus_trajectory_matches_sealed_actions": t["pre_focus_trajectory_matches_sealed_actions"],
                "full_trajectory_matches_sealed_actions": t["replayed_chosen_actions"] == t["sealed_chosen_actions"],
                "episode_fidelity_all_match": all(v["match"] for v in t["episode_fidelity_vs_sealed"].values()),
            }
        out[run_key] = per_t
    return out


# ============================================================================
# 10. Markdown report
# ============================================================================


def _f(x: Any, nd: int = 4) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def render_report(s: dict[str, Any], replay: dict[str, Any]) -> str:
    L: list[str] = []
    a = L.append
    a("# Stage U2.4 Errata & U3.0 Two-Trajectory Forensic Closure (read-only, zero-token)")
    a("")
    a(f"- **Anchor commit**: `{ANCHOR_COMMIT}`; schema `{SCHEMA_VERSION}`; live LLM calls: `0`.")
    a(f"- **Sealed inputs** ({len(s['inputs'])} dirs) verified against their own `SHA256SUMS.txt` before AND after; "
      f"file listings unchanged: `{s['inputs_unchanged']}`.")
    ov = s["smoke_overlap"]
    a(f"- **Episodes**: `{ov['episode_count']['total']}` = `{ov['episode_count']['dev_smoke4']}` dev smoke + "
      f"`6 x 32 x 4` confirmation. All six confirmation cells share one `world_observation_digest`: "
      f"`{ov['all_confirm_cells_share_world_observation_digest']}`.")
    a("- **Status**: the original N=32 results remain authoritative and untouched. Everything below is an append-only "
      "disclosure / post-hoc sensitivity, not a re-confirmation.")
    a("")
    a("## E1. Smoke-world overlap and N=28 sensitivity")
    a("")
    a(f"Dev smoke4 worlds `{', '.join(ov['smoke4_world_ids_from_select_worlds'])}` (runner `select_worlds('smoke4')`) all "
      f"re-entered every confirmation cell; dev distinct observation digests present per cell: "
      + ", ".join(f"`{c}` {v['dev_observation_digests_present']}/{ov['dev_distinct_observation_digests']}" for c, v in ov["per_confirm_cell"].items()) + ".")
    a("")
    pb = s["paired"]
    for metric, _ in METRICS:
        a(f"### `{metric}` (D minus comparator; exact Wilcoxon two-sided p; Holm families disclosed)")
        a("")
        a("| Cell | Cmp | N32 delta | N32 p | N32 Holm within(3) | N32 Holm cross(18) | N28 delta | N28 p | N28 Holm within(3) | N28 Holm cross(18) |")
        a("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for c in CONFIRM_CELLS:
            for lab, _, _ in COMPARISONS:
                x = pb["results"]["N32_original"][metric]["per_cell"][c][lab]
                y = pb["results"]["N28_smoke_excluded"][metric]["per_cell"][c][lab]
                a(f"| `{c}` | {lab} | {x['mean_delta']:+.4f} | {_f(x['wilcoxon_p_two_sided'], 6)} | {_f(x['holm_within_cell_3'], 6)} | "
                  f"{_f(x['holm_cross_cell_all_18'], 6)} | {y['mean_delta']:+.4f} | {_f(y['wilcoxon_p_two_sided'], 6)} | "
                  f"{_f(y['holm_within_cell_3'], 6)} | {_f(y['holm_cross_cell_all_18'], 6)} |")
        a("")
        a(f"#### E2. Holm family disclosure (`{metric}`) — cells with D vs B adjusted p < 0.05")
        a("")
        a("| Family | N32 | N28 |")
        a("| --- | :---: | :---: |")
        n32 = pb["results"]["N32_original"][metric]["n_D_vs_B_cells_holm_p_lt_0_05"]
        n28 = pb["results"]["N28_smoke_excluded"][metric]["n_D_vs_B_cells_holm_p_lt_0_05"]
        for k in n32:
            a(f"| {k} | {n32[k]} | {n28[k]} |")
        a("")
    a("Primary D vs B cross-cell (6) Holm p, OOD: " + "; ".join(
        f"`{c}` N32 {_f(pb['results']['N32_original']['novel_ood_pass_rate']['per_cell'][c]['D_vs_B']['holm_cross_cell_primary_D_vs_B_6'], 6)} / "
        f"N28 {_f(pb['results']['N28_smoke_excluded']['novel_ood_pass_rate']['per_cell'][c]['D_vs_B']['holm_cross_cell_primary_D_vs_B_6'], 6)}"
        for c in CONFIRM_CELLS) + ".")
    a("")
    a(f"- N=32 recomputation reproduces every sealed `paired_inference` block: `{pb['n32_recompute_all_match']}`.")
    a("- N=28 D vs B OOD cross-check vs the GPT-6 Pro table: " + ", ".join(
        f"`{c}` {'match' if v['match'] else 'MISMATCH'}" for c, v in pb["n28_cross_check_vs_02a_table"].items()) + ".")
    a("- The sealed runner's Holm family was **within cell (D-B, D-C, D-A)** only. Cells share worlds and related models, "
      "so six same-sign cells are not six independent confirmations.")
    a("")
    cm = s["commit_map"]
    a("## E3. Runtime commit / recovery map")
    a("")
    a(f"- Policy: {cm['policy']}")
    a(f"- Episodes with a recorded commit field: `{cm['episodes_with_recorded_commit']}` / `{cm['episodes_total']}` "
      f"(all others are `\"{UNKNOWN_PRE_BINDING}\"`).")
    a("")
    a("| Commit | Committer date | Subject |")
    a("| --- | --- | --- |")
    for c, info in cm["commits"].items():
        a(f"| `{c}` | {info.get('committer_date', '-')} | {info.get('subject', info.get('error', '-'))} |")
    a("")
    a("| Cell | Execution window (UTC) | Seal commit | " + " | ".join(f"`{c}`" for c in RUNTIME_COMMITS) + " |")
    a("| --- | --- | --- | " + " | ".join("---" for _ in RUNTIME_COMMITS) + " |")
    for cell, v in cm["per_cell"].items():
        w = v["execution_window_utc"]
        seal = (v["seal_commit"] or {}).get("sha", "-")
        rel = [v["commit_timing_relative_to_window"][c].replace("committed_", "").replace("_window", "") for c in RUNTIME_COMMITS]
        a(f"| `{cell}` | {w[0]} → {w[1]} | `{seal}` | " + " | ".join(rel) + " |")
    a("")
    for cav in cm["caveats"]:
        a(f"- {cav}")
    a("")
    cb = s["cost"]
    kn = cb["known_plus_Nu"]
    a("## E4. `known + Nu` cost disclosure (Scope-1 v2 known units + unknown-usage attempts)")
    a("")
    a("| Cell | A | B | C | D | Cell total | D-A known | D vs A condition |")
    a("| --- | --- | --- | --- | --- | --- | ---: | --- |")
    for cell, v in kn["per_cell"].items():
        a(f"| `{cell}` | " + " | ".join(f"`{v['per_arm'][arm]['scope1_v2_display']}`" for arm in ARMS)
          + f" | `{v['cell_total']['scope1_v2_display']}` | {v['D_minus_A_known']:+.1f} | {v['D_vs_A_upper_bound_condition']} |")
    a("")
    a("Unknown-attempt totals vs expected: " + ", ".join(
        f"`{c}` expected +{v['expected']}u / actual +{v['actual']}u ({'match' if v['match'] else 'MISMATCH'})"
        for c, v in kn["expected_totals_check"].items())
      + f"; confirmation matrix total = +{kn['confirm_matrix_unknown_attempts_total']}u.")
    a("")
    for cav in kn["caveats"]:
        a(f"- {cav}")
    a("")
    p4 = cb["uncached_sensitivity_P_plus_4O"]
    a("## E5. Uniform-uncached cost sensitivity `P + 4O`")
    a("")
    a(f"- {p4['definition']}")
    a("")
    a("| Cell | cached share A / D | D vs A known v2 | D vs A uniform-uncached P+4O | (literal uncached+4O) | 02a ref (v2 / P+4O) |")
    a("| --- | --- | ---: | ---: | ---: | --- |")
    for cell, v in p4["per_cell"].items():
        ref = v["reference_02a"]
        a(f"| `{cell}` | {v['per_arm'][ARMS[0]]['cached_share_of_prompt']:.3f} / {v['per_arm'][ARMS[3]]['cached_share_of_prompt']:.3f} | "
          f"{v['D_vs_A_pct']['known_v2_cached_0_1']:+.2f}% | {v['D_vs_A_pct']['uniform_uncached_P_plus_4O']:+.2f}% | "
          f"{v['D_vs_A_pct']['uncached_only_plus_4O_literal']:+.2f}% | "
          + (f"{ref['known_v2']:+.2f}% / {ref['uniform_uncached']:+.2f}%" if ref else "-") + " |")
    a("")
    for cav in p4["caveats"]:
        a(f"- {cav}")
    a("")
    t = s["terminology"]
    a("## E6. Calibrated scoring terminology")
    a("")
    a(f"U2.4 scoring is described as: **{t['calibrated_term']}**.")
    a("")
    for e in t["explanation"]:
        a(f"- {e}")
    a(f"- {t['internal_identifier_note']}")
    a("")
    dc = s["dc_attribution"]
    a("## E7. D vs C attribution")
    a("")
    a(dc["statement"])
    a("")
    for site in dc["gating_sites_at_anchor_commit"]["sites"][:12]:
        if "line" in site:
            a(f"- `m11_dialectical_engine.py:{site['line']}` @ `{ANCHOR_COMMIT}`: `{site['code']}`")
    a("")
    pv = s["provenance"]
    a("## E8. `donor_corrupted` / `host_minted_concepts` breakdown (v1 metrics, with caveats)")
    a("")
    a("| Cell | Arm | donor-domain eps | donor_corrupted v1 | also in A (same world) | false_merge | host_minted v1 | proposer_named v1 | c_NN also LLM-proposed |")
    a("| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for cell, arms in pv["per_cell"].items():
        for arm, v in arms.items():
            a(f"| `{cell}` | {ARM_SHORT[arm]} | {v['episodes_with_donor_domains']} | {v['donor_corrupted_v1']} | "
              f"{_f(v['donor_corrupted_also_in_arm_A_same_world'])} | {v['false_merge']} | {v['host_minted_concepts_v1']} | "
              f"{v['proposer_named_concepts_v1']} | {v['c_NN_ids_also_proposed_by_LLM_same_episode']} |")
    a("")
    for cav in pv["caveats"]:
        a(f"- {cav}")
    a("")
    a("## U3.0 Two-trajectory zero-token replay (see `u3_0_two_trajectory_recovery.json`)")
    a("")
    a(f"- Status: `{replay.get('status')}`; current tree G1 detected: `{replay['current_tree']['g1_detected']}`.")
    for run_key, v in (replay.get("verdict") or {}).items():
        if not isinstance(v, dict):
            a(f"- **{run_key}**: `{v}`")
            continue
        for tid, tv in v.items():
            a(f"- **{run_key} / {tid}**: episode OOD replayed `{tv['episode_ood_replayed']}` vs sealed `{tv['episode_ood_sealed']}`; "
              f"pre-focus trajectory matches sealed: `{tv['pre_focus_trajectory_matches_sealed_actions']}`; full action "
              f"trajectory matches sealed: `{tv['full_trajectory_matches_sealed_actions']}`; episode metrics match sealed: "
              f"`{tv['episode_fidelity_all_match']}`")
            for st, sv in tv["focus_steps"].items():
                a(f"  - step {st} (chosen `{sv['chosen_action']}`): " + "; ".join(sv["patches"]))
    if replay.get("runs", {}).get("current_post_G1", {}).get("status") == "pending_track_a_G1":
        a("- Post-G1 replay is **pending** Track A `G1`; the section is fail-closed (no result is claimed).")
    a("")
    for cav in replay.get("honesty_caveats", []):
        a(f"- {cav}")
    a("")
    return "\n".join(L) + "\n"


# ============================================================================
# 11. Main
# ============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--force", action="store_true", help="Regenerate this script's own outputs in an existing out dir.")
    ap.add_argument("--replay", choices=("auto", "skip", "require"), default="auto",
                    help="auto: anchor baseline always, post-G1 only if G1 is detected; require: abort without G1.")
    ap.add_argument("--_replay-worker", dest="replay_worker", default=None, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.replay_worker is not None:
        _replay_worker_main(args.replay_worker)
        return {}

    input_dirs = {name: EVIDENCE_ROOT / name for name in INPUT_DIR_NAMES}
    out_dir = Path(args.out_dir).resolve()
    assert_safe_out_dir(out_dir, input_dirs, force=args.force)
    before = verify_inputs(input_dirs)

    cells = {c: load_cell(input_dirs[cell_dir_name(c)]) for c in ALL_CELLS}
    suite = r24.build_u24_live_32_world_suite()
    smoke_ids = [w.world_id for w in r24.select_worlds(suite, "smoke4")]
    if tuple(smoke_ids) != EXPECTED_SMOKE4 or list(cells[DEV_CELL]["summary"]["protocol"]["world_ids"]) != smoke_ids:
        raise ErrataIntegrityError(f"smoke4 identity mismatch: {smoke_ids}")
    for c in CONFIRM_CELLS:
        if int(cells[c]["summary"]["n_episodes"]) != 128 or cells[c]["summary"]["status"] != "completed":
            raise ErrataIntegrityError(f"{c}: expected 128 completed episodes")
    worlds_meta = {w.world_id: dict(w.oracle_audit_metadata) for w in suite}

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "anchor_commit": ANCHOR_COMMIT,
        "live_llm_calls": 0,
        "generator": "Hegel Machine/scripts/generate_u2_4_errata_and_u3_0_forensics.py",
        "cells": {c: {"dir": cell_dir_name(c), "model": cells[c]["summary"]["protocol"]["model"],
                      "reasoning_effort": cells[c]["summary"]["protocol"]["reasoning_effort"],
                      "n_episodes": int(cells[c]["summary"]["n_episodes"]),
                      "role": "dev_smoke" if c == DEV_CELL else "confirmation"} for c in ALL_CELLS},
        "smoke_overlap": smoke_overlap_block(cells, smoke_ids),
        "paired": paired_block(cells, set(smoke_ids)),
        "commit_map": commit_map_block(cells),
        "cost": cost_block(cells),
        "terminology": terminology_block(),
        "dc_attribution": dc_attribution_block(),
        "provenance": provenance_block(cells, worlds_meta),
    }
    replay = replay_block(args.replay)

    after = assert_inputs_unchanged(before, input_dirs)
    summary["inputs"] = {k: {kk: vv for kk, vv in v.items() if kk != "_listing"} for k, v in after.items()}
    summary["inputs_unchanged"] = True
    summary["replay_status"] = replay.get("status")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "u2_4_errata_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (out_dir / "u3_0_two_trajectory_recovery.json").write_text(json.dumps(replay, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (out_dir / "u2_4_errata_report.md").write_text(render_report(summary, replay), encoding="utf-8")
    sums = write_sha256sums(out_dir)
    # Self-verify the output SHA256SUMS and re-verify sealed inputs once more.
    for line in sums.read_text(encoding="utf-8").splitlines():
        dig, name = line.split("  ", 1)
        if sha256_bytes(out_dir / name) != dig:
            raise ErrataIntegrityError(f"Output checksum self-verification failed for {name}")
    assert_inputs_unchanged(before, input_dirs)
    print(f"[u2.4-errata] wrote {out_dir}")
    print(sums.read_text(encoding="utf-8"), end="")
    return summary


if __name__ == "__main__":
    main()
