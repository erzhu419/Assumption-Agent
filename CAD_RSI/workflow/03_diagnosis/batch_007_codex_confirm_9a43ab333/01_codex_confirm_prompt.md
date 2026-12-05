# Round 7 Confirmation Audit (Read-Only) — `fa529ff98..9a43ab333`

Verify strictly the 50-line source diff `git diff fa529ff98..9a43ab333 -- CAD_RSI/src/cad_rsi/` (and 89-line regression tests) at HEAD `9a43ab333afd6e154855a4042a37b41e8bd33e46` in `/home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI`.

Confirm closure of ALL 6 accepted Round 6 findings:
1. **P0-1 (`baselines.py:1886-1906`)**: Re-run the exact World A/F/LL, `CORRECT_IN_SCOPE`, `STANDARD`, seed `0`, `N=48`, `evals=60`, `b0=25%` probe and verify `main_final` NEVER bypasses retained active constraints (`max_excess <= 1e-6`).
2. **P0-2 (`metrics_and_gates.py:293-330`)**: Verify Arm E / unrevised winners with `revision_op=None` and `is_elevated=False` get `dialectical_revision_adaptation == 0.0` while retaining `counterfactual_model_adaptation == 1.0`.
3. **P1-A (`metrics_and_gates.py:192-218`)**: Verify `far_local` and `far_scope` evaluate strictly on `tested_scopes` (exact on tested `omega_0`, wrong on untested `omega_2` -> `far_local=0.0, far_scope=0.0, uncertifiable=1.0`).
4. **P1-B (`baselines.py:636-640`, `solver_bilevel.py:1374-1415`)**: Verify Student-t ($\nu=3$) predictive density integrates to 1.0, `S_both` uses strictly pre-query 50/50 mixture (no hindsight `max`), and alternating predictors never trigger `bidirectional` with `can_construct=False`.
5. **P1-C (`solver_bilevel.py:912-922`)**: Verify `[-10, 12]` in another scope fails the cross-scope constant bias check (`std <= 1.35 * sigma_eff`) and authorizes release.
6. **P1-D (`runner.py:352`)**: Verify `world.reset_fit_counter()` resets cumulative fit counts per arm in `run_experiment_matrix`.

Run `pytest tests/ -v` (with `-o cache_dir=/tmp/pytest_cache` or `-p no:cacheprovider`) and report concise factual `PASS` / `BLOCK` with any new P0/P1 findings (file:line).
