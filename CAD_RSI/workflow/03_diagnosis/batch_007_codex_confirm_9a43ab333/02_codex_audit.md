**BLOCK at `9a43ab333afd6e154855a4042a37b41e8bd33e46`.** Five findings closed. P1-A passed the specified example but failed the strict tested-scope requirement. The read-only audit covered 49 source insertions, 16 source deletions, and 89 test insertions.

| Finding | Verdict | Evidence |
|---|---|---|
| P0-1 | PASS | The exact World A/F/LL probe retained three active constraints. `main_final` had `max_excess=-0.25` on both training sets. The guard rejected the pooled refit, whose excess reached `+1.932086`. |
| P0-2 | PASS | Unrevised Arm E–style, grammar, and B0 winners each scored `0.0` dialectical revision adaptation and `1.0` counterfactual model adaptation. |
| P1-A | **BLOCK** | Exact on tested `omega_0` and wrong on untested `omega_2` yielded `(far_local, far_scope, uncertifiable) = (0.0, 0.0, 1.0)`. Two further probes exposed scope leaks. |
| P1-B | PASS | Student-t density integrated to `1.000000`. The frozen 50/50 mixture gave `S_both=-3.661989` for the alternating probe. A positive-score control also blocked `bidirectional` with `can_construct=False`. |
| P1-C | PASS | `[-10, 12]` gave `std=11.0` against a `0.301869` cutoff. The diagnosis was `true_refutation` and authorized release. |
| P1-D | PASS | Across two arms and two seeds, each arm entered with zero fits and recorded `16`, `15`, `16`, and `15` fits. |

**P1 findings**

- Both FAR denominators use variance from untested scopes. In World A, identical tested rows yielded NMSE `0.09075` using tested rows alone and `0.00527` with the all-scope variance floor. Both FAR flags flipped from `1.0` to `0.0`. [metrics_and_gates.py:197](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/metrics_and_gates.py:197>)
- A scope with one validation point enters `far_scope`, though scope certification requires two. Adding one point in `omega_2` left the certified scope set at `{omega_0}` and flipped `far_scope` from `0.0` to `1.0`. [metrics_and_gates.py:203](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/metrics_and_gates.py:203>)

**Tests.** `pytest tests/ -v -p no:cacheprovider --capture=no` returned **102 passed, 1 setup error**. The read-only sandbox prevented `tmp_path` creation. The artifact test passed separately with an in-memory path. The added P0-1 regression’s provenance assertion also passed on the old commit while the bypass reproduced. The direct constraint probe verified the fix. [test_equal_budget_and_gates.py:1005](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/tests/test_equal_budget_and_gates.py:1005>)