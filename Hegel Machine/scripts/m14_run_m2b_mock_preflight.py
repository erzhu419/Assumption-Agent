#!/usr/bin/env python3
"""Run the locked M2-B offline mock and publish a write-once evidence bundle."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
_HEGEL = Path(__file__).resolve().parents[1]
_ROOT = _HEGEL.parent
sys.path.insert(0, str(_HEGEL / "src"))

from hegel_machine.cognition import m14_lean_kernel as kernel, m14_m1_runner as archive
from hegel_machine.cognition.m14_journal import _mkdir, _persist, digest, dispatch_snapshot
from hegel_machine.cognition.m14_m1_lean_runner import assert_zero_live_dispatch
from hegel_machine.cognition.m14_m2b_families import M2B_FAMILY_IDS, family_inventory_record

_G1 = "a409568aece266e5b8f58d13a07cdfd0f5af0486"
_LOCK = "bcf9afe4803b70ba065bff8fea03617a51c47c0b"
_PRIOR_MOCK = "9e1a04896a8504220531595477bc367cdd54b39b"
_ARCH = _HEGEL / "docs/architecture"
_PREREG = _ARCH / "M14_M2B_PREREGISTRATION.md"
_INVENTORY = _ARCH / "M14_M2B_FAMILY_INVENTORY.json"
_PRIOR_DIR = _HEGEL / "docs/evidence/m14_m2b_mock"
DEFAULT_OUTPUT_DIR = _HEGEL / "docs/evidence/m14_m2b_mock_v1_1"
_METRICS = "m2b_mock_metrics.json"
_REPORT = "m2b_mock_summary_report.md"
_MANIFEST = "evidence_manifest.json"

# Wave 1 is pinned separately from the preregistration lock.
_COGNITION = "src/hegel_machine/cognition"
_WAVE1 = {
    f"{_COGNITION}/m14_m2b_families.py": "2c82e897054fa3bda4691fcd9761e432b5bf37f3245ee793cbd65438cbbeaf6e",
    f"{_COGNITION}/m14_m2b_repair.py": "efaed19b748cad22f9e77c14d65a2ea6fed2f39ff4aa078f3ac14c8aabdf310c",
    "tests/test_m14_m2b_families_and_semantics.py": "ae9a1e53ad737dd0117b5e9f124178748b4b19cbbb066fe742585de26c699bf5",
}
_WAVE2 = (
    f"{_COGNITION}/m14_m2b_engine.py", f"{_COGNITION}/m14_m2b_stats.py",
    "tests/test_m14_m2b_policy_mock_and_recovery.py", "scripts/m14_run_m2b_mock_preflight.py",
)


def _offline():
    assert_zero_live_dispatch()
    if (os.environ.get("M14_ALLOW_LIVE_LLM") != "0"
            or os.environ.get("PYTHONDONTWRITEBYTECODE") != "1" or not sys.dont_write_bytecode):
        raise RuntimeError("M2-B requires M14_ALLOW_LIVE_LLM=0 and PYTHONDONTWRITEBYTECODE=1")


def _verified_sha(path, commit):
    name = path.relative_to(_ROOT)
    expected = archive._git("cat-file", "blob", f"{commit}:{name}")
    if path.is_symlink() or not path.is_file() or path.read_bytes() != expected:
        raise RuntimeError(f"Changed locked input {name}")
    return sha256(expected).hexdigest()


def _preflight():
    _offline()
    modules = archive._verify_baseline()
    _, frozen, g0, _ = archive._baseline_paths()
    if len(frozen) != 66 or len(g0) != 20 or not frozen.isdisjoint(g0):
        raise RuntimeError("Incomplete frozen or G0 inventory")

    # Enumerate committed paths so that a missing local file cannot shrink the audit.
    names = archive._git("diff-tree", "-r", "--no-commit-id", "--name-only",
                         archive._G0, _G1, "--", _HEGEL.name).decode().splitlines()
    g1 = {str((_ROOT / n).relative_to(_HEGEL)): _verified_sha(_ROOT / n, _G1) for n in names}
    launcher = "scripts/m14_run_m1_benchmark.py"
    if len(g1) != 14 or launcher not in g1 or sum("m14_m1" in n.lower() for n in g1) != 13:
        raise RuntimeError("Expected 13 M1/G1 archive assets and the M1 launcher")
    locked = {p.name: _verified_sha(p, _LOCK) for p in (_PREREG, _INVENTORY)}
    prior_names = {_MANIFEST, _METRICS, _REPORT}
    if _PRIOR_DIR.is_symlink() or {p.name for p in _PRIOR_DIR.iterdir()} != prior_names:
        raise RuntimeError("Unexpected v1.0 evidence inventory")
    prior = {name: _verified_sha(_PRIOR_DIR / name, _PRIOR_MOCK) for name in sorted(prior_names)}
    sources = {str((_ROOT / name).relative_to(_HEGEL)) for name in g0}
    sources.update((*g1, *_WAVE1, *_WAVE2))
    hashes = {}
    for name in sorted(sources):
        if name.endswith((".py", ".lean")):
            path = _HEGEL / name
            if path.is_symlink() or not path.is_file():
                raise RuntimeError(f"Missing source {name}")
            hashes[name] = archive._sha(path)
    if any(hashes[n] != h for n, h in _WAVE1.items()):
        raise RuntimeError("Wave 1 input digest mismatch")

    inv = json.loads(_INVENTORY.read_bytes())
    host = kernel.host_preflight()
    if (inv["verified_host_pins"] != host or inv["base_g0_commit"] != archive._G0
            or inv["base_g1_commit"] != _G1 or inv["live_llm_calls_permitted"] != 0
            or inv["preregistration_doc"]["sha256"] != locked[_PREREG.name]
            or tuple(inv["families"]) != M2B_FAMILY_IDS):
        raise RuntimeError("M2-B inventory or runtime mismatch")
    _offline()
    return dict(base_g0_commit=archive._G0, base_g1_commit=_G1, preregistration_commit=_LOCK,
                frozen_66_assets_verified=True, g0_20_deliverables_verified=True,
                m1_g1_13_archive_verified=True, m1_launcher_verified=True,
                wave1_inputs_verified=True, m2b_preregistration_verified=True,
                prior_m2b_mock_v1_0_preserved=True, prior_m2b_mock_v1_0_sha256=prior,
                m2b_inventory_verified=True, host_pins=host,
                frozen_cognition_modules_sha256=modules, manifest_sha256=archive._sha(archive._MARCH),
                g0_evidence_manifest_sha256=archive._G0_EVIDENCE_SHA256,
                m1_g1_sha256=g1, source_sha256=hashes, sha256=locked)


def _require_fresh_output(output):
    if any((output / n).exists() or (output / n).is_symlink() for n in (_METRICS, _REPORT, _MANIFEST)):
        raise FileExistsError(f"Evidence is immutable. Use a fresh output directory outside {_ROOT}")


def run_m2b_mock_preflight(output_dir=DEFAULT_OUTPUT_DIR):
    """Run all families and recovery cases. Publish the manifest last, without replacement."""
    assert_zero_live_dispatch()
    os.environ.setdefault("M14_ALLOW_LIVE_LLM", "0")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    _offline()
    output = Path(output_dir).resolve()
    if output.is_relative_to(_ROOT) and output != DEFAULT_OUTPUT_DIR:
        raise ValueError("Only the M2-B mock evidence directory may be created in this worktree")
    _require_fresh_output(output)

    initial = _preflight()
    from hegel_machine.cognition.m14_m2b_engine import run_m2b_mock_campaign
    from hegel_machine.cognition.m14_m2b_stats import (
        render_m2b_mock_markdown_report, summarize_m2b_mock_campaign,
    )

    print("Verified baseline, M1 and M2-B v1.0 archives, M2-B lock and Lean pins. Running offline mock.",
          flush=True)
    try:
        campaign = run_m2b_mock_campaign()
        _offline()
        registered = json.loads(_INVENTORY.read_bytes())["families"]
        for family_id in M2B_FAMILY_IDS:
            if family_inventory_record(family_id) != registered[family_id]:
                raise RuntimeError(f"Reconstructed family differs from inventory for {family_id}")
        summary = summarize_m2b_mock_campaign(campaign)
        report = render_m2b_mock_markdown_report(summary)
    finally:
        if _preflight() != initial:
            raise RuntimeError("M2-B sources or pins changed during the run")

    passed = bool(summary["gates"]) and all(v is True for v in summary["gates"].values())
    status = ("HOLD_PENDING_LIVE_AUTHORIZATION" if passed
              else "HOLD_INCOMPLETE_OR_FAILED_OFFLINE_CHECKS")
    counters = (summary["experimental_dispatches"], campaign["experimental_dispatches"])
    if (summary["m2b_live_release_status"] != status or summary["offline_checks_pass"] is not passed
            or any(type(v) is not int or v != 0 for v in counters)):
        raise RuntimeError("Inconsistent live dispatch accounting or release status")
    metrics = archive._json(dict(campaign=campaign, summary=summary))
    _mkdir(output)
    with archive._exclusive(output):
        _offline()
        _require_fresh_output(output)
        for name, data in ((_METRICS, metrics), (_REPORT, report.encode("utf-8"))):
            _persist(output / name, data)
            initial["sha256"][name] = sha256(data).hexdigest()
            if archive._sha(output / name) != initial["sha256"][name]:
                raise RuntimeError(f"Evidence verification failed for {name}")
        manifest = dict(schema_version="m14_m2b_mock_evidence_v1_1", **initial,
                        M14_ALLOW_LIVE_LLM=os.environ["M14_ALLOW_LIVE_LLM"],
                        PYTHONDONTWRITEBYTECODE=os.environ["PYTHONDONTWRITEBYTECODE"],
                        experimental_dispatches=dispatch_snapshot()["experimental_dispatches"],
                        authorized_live_dispatches=0, pre_and_post_integrity_verified=True,
                        family_inventory_reproduced=True, gates=summary["gates"],
                        offline_checks_pass=summary["offline_checks_pass"],
                        m2b_live_release_status=status)
        manifest["run_id"] = digest(manifest)
        _offline()
        _persist(output / _MANIFEST, archive._json(manifest))
    _offline()
    return manifest


def main():
    assert_zero_live_dispatch()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    manifest = run_m2b_mock_preflight(args.output_dir)
    print(args.output_dir / _MANIFEST)
    print("M2-B", manifest["m2b_live_release_status"])
    return 0 if manifest["offline_checks_pass"] is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
