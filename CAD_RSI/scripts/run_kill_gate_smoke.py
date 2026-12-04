"""Fast (<15s) end-to-end smoke check for CAD-RSI Kill-Gate harness.

[SMOKE CHECK — NOT FULL KILL-GATE MATRIX]
Exercises all 3 worlds x all 7 arms x Standard + Gate A/B/C and verifies:
- Zero runtime crashes
- Zero budget violations (strict equal-budget across all 7 arms)
- Zero provenance violations (THEORY_SIMULATION strictly isolated)
- GLOBAL_INTEGRITY_GATE == PASS
- Prints full decisive KG3 & KG4 contrasts honestly (never claims full-matrix GO!)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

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
        max_obs_budget=26,
        max_candidate_evals=60,
        max_verification_calls=12,
        b0_share=0.25,
        n_bootstrap=200,
        is_smoke=True,
    )
    elapsed = time.perf_counter() - t0
    verdict = res["verdict"]
    gates = verdict["gates"]
    ig = gates["GLOBAL_INTEGRITY_GATE"]

    print("[SMOKE CHECK — NOT FULL KILL-GATE MATRIX]")
    print(f"[SMOKE] Runs={res['n_results']} | WallTime={elapsed:.2f}s | Output={out_dir}")
    print(f"[SMOKE] Global Integrity: {ig['status']} (provenance_violations={ig['total_provenance_violations']})")
    print(f"[SMOKE] Overall Verdict: {verdict['overall_verdict']}")
    for gk in (
        "KG1_bidirectional_vs_best_single",
        "KG2_bad_prior_rejection_and_recovery",
        "KG3_anti_memorization_grammar_gate_ac",
        "KG4_counterfactual_trajectory_gate_b",
    ):
        gv = gates[gk]
        print(f"  - {gk}: {gv['status']} (p_raw={gv['p_raw']:.4f}, p_holm={gv['p_holm']:.4f})")

    kg3 = gates["KG3_anti_memorization_grammar_gate_ac"]
    kg4 = gates["KG4_counterfactual_trajectory_gate_b"]
    print(
        f"  [KG3 contrasts] GateA(D-B)={kg3['D_vs_B_gate_a']['mean_diff']:.5f} | "
        f"GateA(D-A)={kg3['D_vs_A_gate_a']['mean_diff']:.5f} | "
        f"GateC(D-A)={kg3['D_vs_A_gate_c']['mean_diff']:.5f} | "
        f"GateC_F1(D-A)={kg3['D_vs_A_gate_c_prim_f1']['mean_diff']:.4f}"
    )
    print(
        f"  [KG4 contrasts] GateB(F-E)={kg4['F_vs_E_counterfactual_adapted']['mean_diff']:.4f} | "
        f"GateB(F-F_minus)={kg4['F_vs_F_minus_traj_counterfactual_adapted']['mean_diff']:.4f} | "
        f"E_replay={kg4['E_replayed_textbook_rate']} | F_replay={kg4['F_replayed_textbook_rate']} | "
        f"FalseRev(F-Fm)={kg4['F_vs_F_minus_traj_false_revision_valid']['mean_diff']}"
    )

    if ig["status"] != "PASS":
        print(f"[SMOKE] FAILED INTEGRITY GATE: {ig['errors']}", file=sys.stderr)
        return 1
    if ig["total_provenance_violations"] != 0:
        print("[SMOKE] FAILED: Non-zero provenance violations!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
