"""Run the offline Phase 1 v2 development suite and write one reproducible report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

from .v2_boundaries import run_g1a_v2_audit
from .v2_comparators import run_battery_v2_audit, run_optical_v2_audit
from .v2_external_seal import write_external_seal_manifest
from .v2_protocol import decompose_v1_dev_report
from .v2_twin_campaigns import run_twin_v2_audit
from .v2_upstream_renewal import run_g1b_v2_audit

DEFAULT_OUTPUT = Path(
    "workflow/03_diagnosis/batch_003_phase1_v2_diagnostic_transfer/phase1_v2_dev_report.json"
)


def _renewal_report() -> dict:
    """Keep solver counts and proof checks. The raw audit retains machine timings."""
    audit = run_g1b_v2_audit()
    for family in ("v1", "randles_cpe", "pybamm_dfn"):
        for workload in audit[family]["workloads"].values():
            for metrics in workload["controllers"].values():
                for key in tuple(metrics):
                    if "_ms" in key or key == "speedup":
                        del metrics[key]
    return audit


def run_phase1_v2_dev_suite(output_path: str | Path | None = DEFAULT_OUTPUT) -> dict:
    """Return the JSON report. Pass None for an in-memory run without publishing it."""
    # The seal writer requires a fresh path. Embed the verified manifest in
    # the report so repeated runs never replace a previously published seal.
    with TemporaryDirectory() as directory:
        seal = write_external_seal_manifest(Path(directory) / "seal.json")

    with threadpool_limits(limits=1):
        v1 = decompose_v1_dev_report()
        theory = run_g1a_v2_audit()
        renewal = _renewal_report()
        optical = run_optical_v2_audit()
        battery = run_battery_v2_audit()
        twin = run_twin_v2_audit()
    structural = twin.pop("g1d_v2")
    gates = {
        "g1a_v2": theory["passed"],
        "g1b_v2": renewal["passed"],
        "g1c_v2": {
            "boundary_claim": twin["boundary_claim"],
            "strict_policy_claim": twin["strict_policy_claim"],
        },
        "g1d_v2": structural["g1d_v2_passed"],
        "phase2_llm_authorized": structural["phase2_llm_authorized"],
        "live_llm_calls_spent": 0,
    }
    report = {
        "split": "dev",
        "v1_exact_decomposition": v1,
        "g1a_v2": theory,
        "g1b_v2": renewal,
        "optical_v2": optical,
        "battery_v2": battery,
        "twin_v2": twin,
        "g1d_v2": structural,
        "external_seal": seal,
        "gates_summary": gates,
        "live_llm_calls_spent": 0,
    }
    # Reject nonfinite values before opening the output. Normalize tuples
    # and numeric keys so callers and readers of the file see the same data.
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")
    return json.loads(payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = run_phase1_v2_dev_suite(args.output)
    print(args.output)
    print(json.dumps(report["gates_summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
