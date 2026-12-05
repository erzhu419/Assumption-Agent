# Round 11 Fast Codex Confirmation Audit — `590de60d3..9ee82420d` (`R9-P1-3` Input/Grid Validation & Boundary Tolerance)

Perform a fast, strictly READ-ONLY confirmation audit of ONLY `git diff 590de60d3..9ee82420d` in `/home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI` (two files: `src/cad_rsi/metrics_and_gates.py` and `tests/test_equal_budget_and_gates.py`).

Verify ONLY these 2 items (which were the sole remaining P1s from Round 10):
1. **Invalid-input rejection in `evaluate_phase26_confirmation_gate`**: aliased `N=48` in both slots, missing `"world_fit_call_count"`, deleted complete cell, or missing arm MUST fail (`all_5_strict_passed == False` and `criterion_5_integrity_and_cert["passed"] == False`).
2. **Boundary tolerance & shared bootstrap seed**: exact `+10%` D/C gain and exact `-0.05` Discovery CI lower bound MUST PASS without float ULP false rejection, and `F_vs_all_single` / `F_vs_charter_AE` share the same bootstrap seed (`seed + 501`).

Return a concise verdict (`PASS` | `PASS_WITH_P1` | `BLOCK`), `R9-P1-3` status (`RESOLVED`/`PARTIAL`), and Dual-Model Convergence Declaration.
