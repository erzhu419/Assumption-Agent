# Gate G2a Phase B (`g2a_v2`) — Honest Closure & Stop-Loss Report (`NO_RUN_2_4`)

**Status**: Formally closed on `TRAIN_DIAG` under the pre-registered `NO_RUN_2_4` stop-loss rule.  
**Sealed Splits**: `DEV-128` (`0` runs), `G2a SEALED_CONFIRM` (`0` runs), `LOCKED_PILOT` (`0` runs), and unseen `D4` (`0` runs) remain **100% sealed**.  
**Budget Accounting (`node007`, 4× RTX 2080 Ti 11 GB FP16)**:
- Run 2.2 Production (`8377294f7`, `g2a_v2_r2`, `ast`): `30.8612 GPU-h`
- Run 2.3 Production (`6df9f41d3`, `g2a_v2_r3`, `ast`, stopped immediately on Stage 2 FAIL): `23.9021 GPU-h`
- **Cumulative Run 2 Production Spend**: **`54.7633 / 88.0000 GPU-h`** (**`33.2367 GPU-h` preserved** by halting immediately instead of running Stage 3 on a failed Stage 2 or launching a forbidden Run 2.4).
- Separately disclosed prior exploratory Run 2 / Run 2.2 single-arm Mastery Proofs: `45.2187 GPU-h`.

---

## 1. Run 2.2 Production Summary (`8377294f7`, `g2a_v2_r2`)

- **B0 v2.2 Requalification**: `PASS` (`14/14` checks, `scaled_8u`, `sft_epochs=2`, `nvml=6.450 GiB`, `selectable_p95=0.0142`).
- **Stage 2 (`TRAIN_DIAG`, 64 worlds / 512 episodes)**: **`PASS`** (`Official authorization eligible = True`, all 4 arms passed).
- **Stage 3 (`scaled_8u` balanced RLOO + verified 6-cell attribution)**:
  - `hegel_o2o`: `6.7570 -> 6.9748` (**`+0.2177` RL gain, #1 across all 4 arms, 95.2% of `7.3249` teacher ceiling**, `502/512` clean, `B2 PASS 7/7`, `reconvergent_shift +1.137`).
  - `graph_cache`: `6.8824 -> 6.9126` (`+0.0302`, `504/512` clean, arm PASS).
  - `flat_rl`: `6.7691 -> 6.6884` (`-0.0806`, `501/512` clean, arm PASS).
  - `r1_tool`: `5.9748 -> 6.0598` (`+0.0849`, `485/512` clean vs `487` floor, `-2` episodes -> arm FAIL).
  - `hegel_o2o` `B3`: passed `10/12` checks; missed only `or_preserved = 8/12 (keep_0=1/4, r0=4/4, r1=3/4)` and `global = 2/4 (second_shocks=6/8)`.
- **Smoking-Gun 6-Cell Attribution Finding (`Matched attribution matrix verified = True`)**:
  - `attr_native` (`M H`, `hegel_o2o`): `6.9748`
  - `attr_mask_current_w`: `6.9748` (`delta = 0.00000`)
  - `attr_mask_historical` / `attr_mask_both`: `6.9735` (`delta = -0.00125`)
  - `attr_content_only` (`M H`, `graph_cache` content): `6.9735` (`delta = -0.00125`)
  - `attr_header_only` (`M G`, `hegel_o2o` content): `6.8440` (`delta = -0.13078`, `-8` clean, `-2` lifts, `+2` patches)
  - **Scientific takeaway**: Because `hegel_o2o` and `graph_cache` share the identical `7.3249` teacher ceiling in `G2a v2`, historical witness/scope entries are decision-irrelevant; the trained model relies on shared graph-indexed structure and memory identity header cues (`M H` vs `M G`).

---

## 2. Run 2.3 Bounded Single Attempt (`6df9f41d3`, `g2a_v2_r3`) & Stop-Loss Trigger

- **B0 v2.3 Requalification**: `PASS` (`14/14` checks, `prior_gpu_hours=30.8612`, `projected_gpu_hours_scaled_8u=62.6944 <= 88.0`, `nvml=6.561 GiB`, `selectable_p95=0.0135`, `0` overflows/leaks).
- **Stage 2 (`TRAIN_DIAG`, 64 worlds / 512 episodes)**: **`FAIL`** (`Official authorization eligible = False`).
  - `hegel_o2o`: `6.5102` (`492/512` clean, `61/64` `t=0`, `B2 FAIL`, `d3_solvable = 0/2`, `or_preserved = 5/12 [keep_0=0, r0=4, r1=1]`, **`global = 3/4 (6.835)`, `second_shocks = 7/8 PASS!`**)
  - `graph_cache`: `6.8851` (`502/512` clean, `B2 PASS`, `or_preserved = 6/12 [keep_0=1, r0=4, r1=1]`, **`global = 4/4 (7.183)`**)
  - `flat_rl`: `6.7237` (`500/512` clean, `B2 PASS`, `or_preserved = 8/12`, `global = 2/4`)
  - `r1_tool`: `5.0533` (**`357/512` clean**, `154` write errors, `exec_valid = 80.41%` -> **`FAIL: clean, task_b, exec_valid, held_out`**)

---

## 3. Verified Lessons & Negative-Result Memory Carried Into `G2a v3` (Option 3)

1. **VALIDATED WIN (KEEP)**: The division-free adjacent-query global AST `f(X) = (z - y) * x + b` (verified `128/128` CPU parity, `-11.35%` length) solved global second shocks on SFT alone (`hegel_o2o global 2/4 -> 3/4 [6.835]`, `graph_cache global 0/4 -> 4/4 [7.183]`, `flat_rl global 0/4 -> 2/4`).
2. **FALSIFIED (DO NOT REPEAT)**: Inline `(14G)|(08Q)` OR clause tagging paired with cutting `keep_0` exposure (`128 -> 64`) degraded OR preservation on BOTH indexed arms (`hegel_o2o 8/12 -> 5/12 [keep_0=0/4]`, `graph_cache 7/12 -> 6/12`).
3. **FALSIFIED (DO NOT REPEAT)**: Over-packing Bank B with competing narrow-stratum quotas (`160` global + `160` reconvergent + `32` receipt patches inside fixed `4,096` rows) starved core write supervision on `r1_tool` (`478 -> 357/512`, `154` write errors) and triggered `d3_solvable` interference (`2/2 -> 0/2`) on `hegel_o2o`.
4. **ROOT ARCHITECTURAL PIVOT**: Per the pre-registered `NO_RUN_2_4` stop-loss rule, all further `G2a v2` tuning is halted. Remaining compute and design effort pivot cleanly to **Option 3 (`G2a v3`: Historical Scope-Reuse)**, where:
   - A **common neutral header (`M S`)** eliminates memory-identity shortcuts (`header_swap = 0.000` by construction);
   - Exact current-state aliasing `M_G(h^+) == M_G(h^-)` with `M_H(h^+) != M_H(h^-)` yields a CPU-proven **$\ge +0.50$ Task B separation** against the Bayes-optimal admissible current-state `Graph` policy;
   - An **equal-budget generic chronological history control (`graph_generic_hist`, 288 tokens, `M S`)** plus **expired-lineage negative controls** test both information advantage (H1) and structured representation / lineage-safety advantage (H2).
