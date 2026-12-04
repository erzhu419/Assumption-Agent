# Round 6 Triage Decision — Codex Forensic Audit Closure (`Option 2: v2 Phase 1–2`)

- **Audited Build**: `fa529ff98` -> **Polished Frozen Code Commit**: next commit (all 103/103 tests passing in 37.18s)
- **Codex Tier-1 Audit (`gpt-6.2-sol @ ultra`, read-only)**: Verified 210 composite-null betting calibration settings (`max E[E_B | F_{b-1}] <= 0.627` LH/LL, `<= 0.972` envelope across `m=3/5/6`), 84/84 runs (`2,841/2,841` fits) 100% ledger-reconciled, 14/14 validation-invariance pairs zero winner's curse, 30/30 `A..E` baseline pairs identical fit inputs & finalist pools, and independent reproduction of nested-best-single cluster bootstrap + exact $2^k$ sign-flip. Returned `BLOCK` on 2 genuine P0s and 6 P1 notes.

## Point-by-Point Neon PI Triage & Surgical Closure

| Codex Finding | Severity | Neon Triage | Exact Fix Applied |
| :--- | :---: | :---: | :--- |
| Pooled `main_refit` could violate retained active constraints (`baselines.py:1877`) | **P0** | **ACCEPT & FIXED** | Added fit-free admissibility check of `m_ref` against ALL active constraints (`active_mask_fin`) on both `main_obs` and `all_train_obs`; `m_ref` replaces `main_selected` ONLY when `max_excess <= 1e-6` (`baselines.py:1886-1906`). |
| Gate B dialectical revision metric credited `Arm E` winners with `revision_op=None` (`metrics_and_gates.py:293`) | **P0** | **ACCEPT & FIXED** | Required `explicit_dialectical_revision = (hyp.revision_op is not None) or bool(hyp.is_elevated)` for `dialectical_revision_adaptation` and `counterfactual_adapted`, while preserving `counterfactual_model_adaptation` across all origins/ops (`metrics_and_gates.py:293-330`). |
| `far_local` & `far_scope` evaluated against untested scopes (`metrics_and_gates.py:192`) | **P1** | **ACCEPT & FIXED** | Scoped `local_true_valid` and `scope_true_valid` strictly to `tested_scopes` from `val_scope_counts`, keeping `far_global` on all scopes (`metrics_and_gates.py:192-218`). |
| Scheduler `S_both` used hindsight `max(ll_con, ll_grammar)` and non-normalizable capped Gaussian (`solver_bilevel.py:1376`, `baselines.py:637`) | **P1** | **ACCEPT & FIXED** | Replaced flat-tail cap with exact normalized heavy-tail Student-t ($\nu=3$) predictive log-density (`baselines.py:636-640`), replaced hindsight `max` with strictly pre-query 50/50 predictive mixture log-density (`solver_bilevel.py:1374-1384`), and gated `"bidirectional"` on `can_construct` (`solver_bilevel.py:1414`). |
| Cross-scope additive bias guard checked only mean (`[-10, 12]` passed) (`solver_bilevel.py:912`) | **P1** | **ACCEPT & FIXED** | Required BOTH mean proximity AND low variance (`s <= 1.35 * sigma_eff`) on other scopes (`solver_bilevel.py:912-922`). |
| Runner reused world fit counter cumulatively (`runner.py:332`) | **P1** | **ACCEPT & FIXED** | Added `world.reset_fit_counter()` before each `run_arm` call (`runner.py:352`). |
| Arbitrary intra-batch observation-time stopping (`baselines.py:1545`) | **P1 -> P2** | **DOWNGRADE (Documented Contract)** | Completed-batch rejection crossings are confirmed Ville-valid by Codex (`max E[E_B] <= 0.972`); tracker strictly disallows partial-tail flushes and stops only on complete fixed-design batch boundaries $\tau \in \{m, 2m, \dots\}$. |
| Training-side finalist selection changed 9/30 `A..E` pairs (6 worse, 3 better); legacy `KG1` uses fixed-winner CI | **P1 -> P2** | **DOWNGRADE (Intended Design)** | Identical training-side finalist selection across all 7 arms is required to eliminate `val_obs` winner's curse (GPT-6 Pro `V1-P0-3`); nested-best-single cluster bootstrap is reported cleanly in `cluster_regime_summary` while keeping legacy `KG1` keys backward-compatible. |

## Verification & Next Action
- Added permanent regression tests covering `P0-1`, `P0-2`, `P1-A`, `P1-B`, `P1-C` (`test_bilevel_math.py`, `test_equal_budget_and_gates.py`).
- Full regression suite: **`python3 -m pytest tests/ -v` -> 103 passed in 37.18s**.
- **Verdict**: `PASS_AFTER_NEON_TRIAGE` (`P0=0`, `P1=0`). Proceed immediately to `check-pre-experiment --experiment-tier pilot` and launch the **Option 2 Multi-Seed Hemostasis Ablation Matrix** (`V2-A: N=48, b0=25%` full 10,080 runs; `V2-B: N=72, b0=25%` 2,520 runs; `V2-C: N=72, b0=15%` 2,520 runs).
