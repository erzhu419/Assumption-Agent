"""Run official Stage-0 K0-2 Arena B screening against pinned local Batteries v4.35.0."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

from .k0_admission import assign_outer_folds, screen_arena_b
from .k0_catalog import (
    AdmissionCode, AppendOnlyAdmissionLog, BATTERIES_REPO, select_arena_b,
)

DEFAULT_ARCHIVE = Path("workflow/stage0_k0/raw_cache/arena_b/batteries-v4.35.0.zip")
DEFAULT_LOG = Path("workflow/stage0_k0/admission_log.jsonl")
DEFAULT_OUT = Path("workflow/stage0_k0/k0_2_arena_b_screening.json")


def _verified_batteries_sha256(log_path: Path, archive: Path) -> str:
    url = f"https://github.com/{BATTERIES_REPO}/archive/refs/tags/v4.35.0.zip"
    actual = sha256(archive.read_bytes()).hexdigest()
    size = archive.stat().st_size
    for line in log_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if (row.get("code") == AdmissionCode.FETCH_OK and row.get("url") == url
                and row.get("sha256") == actual and row.get("bytes") == size):
            return actual
    raise ValueError("missing matching FETCH_OK record for batteries-v4.35.0.zip")


def run_k0_2_arena_b(
    *,
    archive: Path = DEFAULT_ARCHIVE,
    log_path: Path = DEFAULT_LOG,
    out_path: Path = DEFAULT_OUT,
) -> dict:
    expected_sha = _verified_batteries_sha256(log_path, archive)
    log = AppendOnlyAdmissionLog(log_path)
    summary = []

    def screener(candidate, claimed):
        if candidate.repository != BATTERIES_REPO:
            return AdmissionCode.REJ_UNAVAILABLE, ()
        res = screen_arena_b(candidate, archive, expected_sha256=expected_sha, log=log, claimed=claimed)
        summary.append({
            "class_rank": candidate.class_rank,
            "rank": candidate.rank,
            "module": candidate.module,
            "family_root": res.family.family_root if res.family else None,
            "code": str(res.code),
            "n_theorems": len(res.challenge_receipts),
            "bundles_hist": {
                k: sum(1 for _, s in res.bundles if s == k)
                for k in ("Cal", "D1", "D2", "Eval", "Regression")
            },
            "bundles": list(res.bundles),
            "challenge_receipts": list(res.challenge_receipts),
            "lineage": list(res.lineage),
            "data_imports": sorted(res.family.data_imports) if res.family else [],
            "module_imports": sorted(res.module_imports),
        })
        print(f"class={candidate.class_rank} rank={candidate.rank} {candidate.module} "
              f"{res.code.value} n={len(res.challenge_receipts)}", flush=True)
        return res

    roster = select_arena_b(screener)
    folds = list(assign_outer_folds(roster)) if roster.verified else []
    report = {
        "protocol_version": "v1.4",
        "status": roster.status,
        "code": str(roster.code),
        "verified": roster.verified,
        "archive_sha256": expected_sha,
        "selected": [c.module for c in roster.selected],
        "attempts": [[c.module, str(code)] for c, code in roster.attempts],
        "folds": folds,
        "total_theorems": sum(d["n_theorems"] for d in summary if d["code"] == str(AdmissionCode.ELIG_PASS)),
        "details": summary,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{roster.status} verified={roster.verified} selected={tuple(report['selected'])} "
          f"folds={tuple(folds)} total_theorems={report['total_theorems']} {out_path}", flush=True)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage-0 K0-2 Arena B official screening.")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--log-path", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--out-path", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    report = run_k0_2_arena_b(archive=args.archive, log_path=args.log_path, out_path=args.out_path)
    return 0 if report["status"] == "PASS" and report["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
