**Round 4 remains open on P0-8’s live crossing requirement.** P0-4, P0-5, and P1-2 passed their specified probes. The composite-null validity check also passed on every live `omega_0` batch.

| Item | Verified result |
|---|---|
| P0-4 | All nine scope descriptions passed the formula scrub. Under Gate A, Arm B made zero corpus-builder and retriever calls. |
| P0-5 | The exact World A counterfactual scored `0.0` replay and `1.0` adaptation. The unattributed World C `B_0` winner scored `0.0` adaptation and `1.0` recovery. |
| P1-2 | Both separated-mode probes returned `log(2)` within `1e-6` at all three scales, with zero quadrature calls. |

**P0-8.** Each disjoint batch now uses one charged global ramp minimization. Stage-2 references use only past observations from the same scope. On World C `OUTDATED`, seed `0`, the largest integrated conditional-mean upper bound across the four valid batches was **0.439116 under LH** and **0.498587 under LL**, both below `1.0`. [Batch tracker](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/solver_bilevel.py:585>) · [Live regression](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/tests/test_bilevel_math.py:342>)

On the shipped LH trace, `omega_1` received two eligible observations, too few for a batch. `omega_2` received three and ended at log evidence **−1.1401**. Even three maximal scores could produce at most **2.9227**, below the **4.0943** rejection threshold. A separate positive control with stronger alternative parameters crossed after eight observations on each scope.

**Verification on WSL2**

- `python3 -m pytest tests/ -v` — **91 passed**.
- `python3 scripts/run_kill_gate_smoke.py` — **84 runs**, `GLOBAL_INTEGRITY_GATE: PASS`, `provenance_violations=0`, `INCOMPLETE_SMOKE`, **25.31 s**.
- The independent spy reconciled **2,612 of 2,612 learner fits**, including all 60 null-batch minimizations. It counted 42 separate evaluator fits.
- Perturbing certification data preserved queries, scheduler decisions, and diagnoses in all 24 paired configurations.
- `git diff --check` passed. The uncommitted diff against `649bbaf1cf44` contains exactly the seven whitelisted files.