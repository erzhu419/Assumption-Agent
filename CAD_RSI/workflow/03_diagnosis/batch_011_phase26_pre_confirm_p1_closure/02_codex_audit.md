**Verdict — `BLOCK`** for `f8fa290d5..590de60d3`. The audit was read-only. The fresh-seed gate remains unlaunched.

| Issue | Status | Evidence |
|---|---|---|
| `R9-P1-1` | `RESOLVED` | Within-regime `(world_id, seed)` resampling reselects the best comparator in each draw. Directional IU includes `A_fair_coverage` before 40-regime Holm. The Round 9 fixture now returns `KILL`, with raw p = `0.7744140625` and Holm p = `1.0`. [metrics_and_gates.py:1242](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/metrics_and_gates.py:1242>) |
| `R9-P1-2` | `RESOLVED` | An injected fit mismatch raised before the next reset. Global integrity failed on a recorded mismatch, either zero B0 reservation, and unequal B0 reservation tuples. [runner.py:416](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/runner.py:416>) · [metrics_and_gates.py:1033](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/metrics_and_gates.py:1033>) |
| `R9-P1-3` | `PARTIAL` | All five decisions are implemented. The KG2 floors, residual CI, and FAR limits behaved as specified in targeted probes. The defects below can reverse the confirmation decision. |

**New findings — 0 P0, 2 P1**

- **P1 — Invalid inputs can pass confirmation.** `all_5_strict_passed=True` survived passing N=48 data into both slots, deleting a complete cell, omitting required arms, and removing fit-count evidence. [metrics_and_gates.py:1803](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/metrics_and_gates.py:1803>)
- **P1 — Numerical handling can reject valid endpoints.** Criterion 1 rejected an exact `+10%` D/C gain. Criterion 2 rejected an exact `−0.05` Discovery CI lower bound as `−0.050000000000000044`. Separate bootstrap draws also put identical all-single and charter contrasts on opposite sides of zero. [metrics_and_gates.py:1818](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/metrics_and_gates.py:1818>) · [metrics_and_gates.py:1908](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/metrics_and_gates.py:1908>)

**Zero drift and P2-1–4 verified.** `worlds.py` and `solver_bilevel.py` had zero changed lines. Across 72 matched development-seed cases covering all eight arms, selections, fitted parameters, and predictions were byte-identical to `cccea7ef9`. Probes confirmed zero prior construction during fair-coverage search, exact `nextafter` p = `0.5`, IEEE-754 parameter invariance under validation perturbation, and escaped Markdown pipes with the `All-Arm Summary` heading.

**Dual-model convergence** · `new_direction_proposed=no` · `disagreement_status=minor` · `goal_achieved=no` · `verdict=needs_targeted_fix`