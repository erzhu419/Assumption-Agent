"""Blind G1 screen. Only the adapters' frozen symbolic seam is opened."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib import import_module
import json
import math
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cepr_drift import seal
from cepr_drift.preflight import ACTIVE_DOMAINS, PROTOCOL_NAME, strict_sha256, validate_closed_schema
from cepr_drift.preflight_game import solve_game, verify_certificate


METRICS = ("provenance_and_negative_controls", "joint_observation_and_withdrawal_witnesses",
           "adaptive_gap_witnesses")
MINIMA = {"controlled": (12, 6, 3), "conditional_canary": (3, 2, 1)}
SYMBOLIC_FIELDS = frozenset({
    "family_id", "domain", "registry_commitment", "provenance_complete", "ancestry_keys",
    "provenance_dossier", "consumers", "sources", "proofs", "models", "rules", "actions",
    "budgets", "withdrawal_spec", "negative_controls", "unit_sanity_only", "contract_sha256",
})


def _frozen_split(domain, phase):
    """Use the registry loaders' integrity checks independently of the adapter."""
    if domain == "release_preflight":
        from cepr_drift.family_registry import FrozenFamilyRegistry
        from cepr_drift.release_registry import LOCK_PATH

        registry = FrozenFamilyRegistry.load(LOCK_PATH)
        return getattr(registry, phase), registry.registry_commitment

    from cepr_drift import warehouse_roots

    manifest = warehouse_roots.load_registry()
    families = tuple(row["family_id"] for row in manifest["roots"] if row["phase"] == phase)
    return families, manifest["registry_commitment"]


def _check_roster(specs, domain):
    """Check the whole roster before examining even the first witness."""
    seal.assert_not_sealed_manifest({"specs": specs}, context="G1 roster")
    families, ancestry, commitments = set(), set(), set()
    for spec in specs:
        validate_closed_schema(spec, SYMBOLIC_FIELDS)
        family = spec["family_id"]
        seal.assert_ancestry_allowed((family,), context="G1 family")
        keys = spec["ancestry_keys"]
        seal.assert_ancestry_allowed(keys, context="G1 ancestry")
        if (not family or spec["domain"] != domain or family in families
                or not keys or ancestry.intersection(keys)):
            raise ValueError("invalid or overlapping assignments")
        families.add(family)
        ancestry.update(keys)
        commitments.add(spec["registry_commitment"])
    if len(commitments) > 1:
        raise ValueError("inconsistent roster commitments")
    return next(iter(commitments), None)


def screen_domain(domain, phase="controlled", *, timeout_sec=None, certificates=False):
    seal.assert_ancestry_allowed((domain, phase), context="G1 screen")
    if domain not in ACTIVE_DOMAINS or phase not in MINIMA:
        raise ValueError("unknown screen or phase")
    thresholds = dict(zip(METRICS, MINIMA[phase]))
    counts = dict.fromkeys(METRICS, 0)
    failures, unknown = [], []
    report = {"passed": False, "assigned_families": 0, "counts": counts,
              "thresholds": thresholds, "failures": failures, "unknown": unknown}
    if certificates:
        report["certificates"] = {}
    try:
        adapter = import_module(f"cepr_drift.suites.{domain}")
        specs = tuple(adapter.list_symbolic_game_specs(phase=phase))
        report["assigned_families"] = len(specs)
        report["registry_commitment"] = _check_roster(specs, domain)
        families, commitment = _frozen_split(domain, phase)
        for spec in specs:
            if spec.get("unit_sanity_only") or spec["provenance_dossier"].get("unit_sanity_only"):
                failures.append({"family_id": spec["family_id"], "error": "unit_sanity_only"})
    except Exception as exc:
        # In a partial integration one adapter may be absent. Still report
        # every other domain, without substituting a development game.
        failures.append({"stage": "roster", "error": type(exc).__name__})
        return report
    if len(specs) != MINIMA[phase][0]:
        failures.append({"stage": "roster", "error": "wrong_assignment_count"})
    if tuple(spec["family_id"] for spec in specs) != families:
        failures.append({"stage": "roster", "error": "frozen_split_mismatch"})
    if report["registry_commitment"] != commitment:
        failures.append({"stage": "roster", "error": "registry_commitment_mismatch"})
    if failures:
        return report

    tables = set()
    for spec in specs:
        family = spec["family_id"]
        try:
            cert = solve_game(spec, timeout_sec=timeout_sec)
            statuses = {"adaptive": cert.adaptive_status, "fixed": cert.fixed_status}
            if "UNKNOWN" in statuses.values():
                unknown.append({"family_id": family, **statuses})
            checked = verify_certificate(spec, cert)
            if certificates:
                report["certificates"][family] = {
                    **asdict(cert), "checker_status": "verified" if checked.valid else "invalid",
                }
            if not checked.valid:
                failures.append({"family_id": family, **statuses, "errors": checked.errors})
                continue
            if "models" in spec:
                # Index by the readings themselves. Permuting rows or model
                # identifiers cannot make a repeated compatibility table new.
                table = sorted((sorted(m["responses"].items()), sorted(m["admissible_rules"]))
                               for m in spec["models"] if m["public_contract"] == "informative_transfer_v1")
                tables.add(strict_sha256(table))
            earned = (
                checked.provenance_and_negative_controls,
                checked.observation_witness and checked.withdrawal_witness,
                checked.adaptive_gap and cert.adaptive_status == "WIN" and cert.fixed_status == "LOSE",
            )
            missing = []
            for metric, witnessed in zip(METRICS, earned):
                if witnessed:
                    counts[metric] += 1
                else:
                    missing.append(metric)
            if missing:
                failures.append({"family_id": family, **statuses, "missing": missing})
        except Exception as exc:
            # A failed family stays in the assigned denominator.
            failures.append({"family_id": family, "error": type(exc).__name__})

    report["distinct_informative_tables"] = len(tables)
    report["passed"] = all(counts[k] >= thresholds[k] for k in METRICS)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=(*ACTIVE_DOMAINS, "all"), default="all")
    parser.add_argument("--phase", choices=tuple(MINIMA), default="controlled")
    parser.add_argument("--timeout-sec", type=float, help="Solver time limit per family")
    parser.add_argument("--certificates", action="store_true", help="Include full proofs in JSON")
    parser.add_argument("--seed", type=int, action="append", default=[], help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    seal.assert_seeds_allowed(args.seed, context="G1 CLI")
    if args.seed:
        parser.error("the frozen roster does not permit seed selection")
    if args.timeout_sec is not None and (not math.isfinite(args.timeout_sec) or args.timeout_sec < 0):
        parser.error("invalid timeout")
    domains = ACTIVE_DOMAINS if args.domain == "all" else (args.domain,)
    results = {domain: screen_domain(domain, args.phase, timeout_sec=args.timeout_sec,
                                     certificates=args.certificates) for domain in domains}
    passed = all(result["passed"] for result in results.values())
    print(json.dumps({"protocol": PROTOCOL_NAME, "phase": args.phase, "domains": results,
                      "passed": passed}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except seal.SealedSeedError as exc:
        raise SystemExit(str(exc)) from exc
