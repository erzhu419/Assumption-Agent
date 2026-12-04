"""Fast (<15s) end-to-end smoke check for CAD-RSI Kill-Gate harness.

Exercises all 3 worlds x all 7 arms x Standard + Gate A/B/C and verifies:
- Zero runtime crashes
- Zero budget violations (strict equal-budget across all 7 arms)
- Zero provenance violations (THEORY_SIMULATION strictly isolated)
- GLOBAL_INTEGRITY_GATE == PASS
- All 5 artifacts emitted with valid SHA256 manifest
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Ensure src/ is on sys.path when invoked directly as `python3 scripts/run_kill_gate_smoke.py`
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cad_rsi.runner import run_experiment_matrix
from cad_rsi.types import ArmName, GateMode, PriorQuality
from cad_rsi.worlds import list_worlds


def main() -> int:
    t0 = time.perf_counter()
    out_dir = ROOT / "outputs" / "smoke_kill_gate"

    # Cover all 3 worlds x all 7 arms x all 4 GateModes (Standard + Gate A/B/C)
    # with representative prior qualities & HH condition for fast (<15s) verification.
    res = run_experiment_matrix(
        output_dir=out_dir,
        worlds=list_worlds(),
        arms=tuple(ArmName),
        gates=(
            GateMode.STANDARD,
            GateMode.GATE_A_FORMULA_STRIPPED,
            GateMode.GATE_B_COUNTERFACTUAL_HISTORY,
            GateMode.GATE_C_UNSEEN_COMPOSITION,
        ),
        priors=(PriorQuality.CORRECT_OUT_OF_SCOPE,),
        info_conditions=("HH",),
        q_id_levels=("full",),
        seeds=(0,),
        max_obs_budget=30,
        max_candidate_evals=72,
        max_verification_calls=12,
        b0_share=0.25,
        n_bootstrap=200,
    )
    elapsed = time.perf_counter() - t0
    verdict = res["verdict"]
    ig = verdict["gates"]["GLOBAL_INTEGRITY_GATE"]

    print(f"[SMOKE] Runs={res['n_results']} | WallTime={elapsed:.2f}s | Output={out_dir}")
    print(f"[SMOKE] Global Integrity: {ig['status']} (provenance_violations={ig['total_provenance_violations']})")
    print(f"[SMOKE] Overall Verdict (smoke sample): {verdict['overall_verdict']}")
    for gk, gv in verdict["gates"].items():
        if gk == "GLOBAL_INTEGRITY_GATE":
            continue
        print(f"  - {gk}: {gv['status']} (p_raw={gv['p_raw']}, p_holm={gv['p_holm']})")

    if ig["status"] != "PASS":
        print(f"[SMOKE] FAILED INTEGRITY GATE: {ig['errors']}", file=sys.stderr)
        return 1
    if ig["total_provenance_violations"] != 0:
        print("[SMOKE] FAILED: Non-zero provenance violations!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
