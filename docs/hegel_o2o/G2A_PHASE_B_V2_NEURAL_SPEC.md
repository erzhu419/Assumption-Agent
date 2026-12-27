# Gate G2a Phase B Run 2 — Frozen Neural Protocol, Training & Evaluation Specification (`g2a_v2`)

- **Authorization**: Tier-W `6.3 Astra Pro` (max) ruling (`G2A_PHASE_B_RUN1 = HOLD_CONFIRM_PROTOCOL`, `G2A_V2_IMPLEMENTATION = GO`, `G2A_V2_TRAIN_DIAG = GO`, `G2A_V2_DEV128 = CONDITIONAL_ON_STAGE_3_PASS`, `B4_BOUNDED_THESIS = OPTION_2_PROSPECTIVE_AMENDMENT`, `HISTORICAL_SCOPE_REUSE = OPTION_3_SEPARATE_EXTENSION`, `GPU_HOUR_HARD_CAP = 48`) on pushed Run 1 baseline `08b68b526` (user-approved).
- **Custody Seals (Strict, Unchanged)**:
  - `LOCKED_PILOT` (`0` runs), `G2a SEALED_CONFIRM` (`0` runs), and unseen `D4` (`tests/hegel_o2o/test_d4_guard.py` 7/7 PASS) remain **100% sealed**.
  - Zero edits to protected G1 files (`g1_report.py`, `g1_env.py`, `_g1_option_a.py`, `train_sft.py`, `manifest.py`, `d4_custody_stub.py`, `test_d4_guard.py`, `Hegel Machine/`) and zero edits to certified Phase A CPU modules (`hegel_o2o/g2a/{types,env,generator,architectures,policies,benchmark}.py`).
  - Run 2 DEV-128 evaluation is explicitly labeled **iterative development certification** (since Run 1 DEV-128 informed `g2a_v2` remediation) and runs at most **once**, strictly after passing Stages 0–3 on `TRAIN_DIAG` (`block=8`).

---

## 1. Versioned Neutral Neural Protocol (`g2a_v2`)

### 1.1 Unchanged Neutral Environment & Tariffs
- Exact tariffs rendered dynamically from `hegel_o2o/g2a/types.py`: `I=4`, `O=8`, `X=8`, `P=20`, `L=48`, `R=2`, `S=10`, `A=8`, D3 release `=25`.
- Exact limits: max `1,152` prompt tokens, max `384` generated tokens (`DEFAULT_ROLLOUT_MAX_NEW_TOKENS = 96`), max `32` primitive environment calls, max `24` model decisions, `MAX_CONSECUTIVE_REPEATS = 3` (4th identical parsed command forces abstention).
- Identical four fair neural arms (`hegel_o2o` `M H`, witness-capable `graph_cache` `M G`, adaptive `flat_rl` `M F` `k<=16` up to `288` tokens, episodic `r1_tool` `M R`).

### 1.2 Two Neutral Protocol Fixes (Identical Across All 4 Arms)
1. **Bijective `(node_id, query)` Probe Addressing**:
   - Replace shuffled positional `["O", idx]` with **`["O", <node_id>, "<query>"]`** (canonical rational string `<query>`, matching `["E", <node_id>, "<query>"]`).
   - Public probe menu renders in original order as `Q <id>@<q>[*<cost_c>] ...` (e.g., `Q 27@124 27@125 31@124*25`).
   - Reject missing, non-canonical, or nonexistent `(node_id, query)` pairs; remove positional `["O", idx]` from `g2a_v2`.
2. **Neutral Tool-Error Feedback & Public Remaining Allowances**:
   - Public header displays exact remaining public limits:
     `t=<t+1>/8 x=<query> single=<0|1>[ clamp=<ell>] calls=<rem_calls> turns=<rem_turns> scalls=<submit_calls>`
     where `rem_calls = MAX_PRIMITIVE_CALLS - primitive_calls`, `rem_turns = MAX_MODEL_DECISIONS - model_decisions`, and `scalls = len(ep.obligations) + 1` (public primitive calls required by bare `["S"]`).
   - Any rejected nonterminal command appends a compact, deterministic neutral rejection marker to current-episode `E` (reset at every episode boundary), guaranteeing that **every rejected nonterminal command changes the next rendered prompt** under the pinned tokenizer:
     - `!probe` (unknown public probe `(node_id, query)`)
     - `!node` (unknown public node ID)
     - `!budget` (insufficient budget including terminal reserve)
     - `!dup` (duplicate node ID in `I`)
     - `!eval` (evaluation prerequisite / invalid eval)
     - `!write` (existing environment verifier rejection, keeping tariff charge)
     - `!rebind` (existing environment rebind rejection, keeping tariff charge)
     - `!syntax` / `!limit` (malformed or limit violation)
   - Rejected pre-step commands still consume 1 model decision, still record `exec_valid=False`, and still advance `consecutive_repeats` (4th identical parsed command still triggers forced abstention). Clean terminal completion, recovered terminal completion (episodes containing `>= 1` rejected command that still terminate cleanly), and forced abstention are tracked separately.

---

## 2. Supervision Curriculum (`8,192` Rows/Arm) & Neutral Repair Representations

All `512` TRAIN worlds (`block=0..7`, `432` parent clusters) remain unchanged; `TRAIN_DIAG` (`block=8`, `64` worlds) remains strictly disjoint.

### 2.1 Explicit `E`/`O` Value Comparisons (Current Query & Paid Witness, All 4 Arms)
- On every affordable current-query check (`["O", id, "<x>"]`), teachers across ALL 4 arms first execute the **zero-cost** current-query evaluation **`["E", id]`** before **`["O", id, "<x>"]`**, putting exact expected and observed values side-by-side in `E` (`E<id>@<x>=<pred>` vs `O<id>@<x>=<meas>`, eliminating zero-CoT mental `scale * x + offset` arithmetic on nominal nodes at `0.00` Task B cost on Hegel, Graph, and R1).
- On second-shock discrimination (`installed` lift contradicted at `x` with public witness `u != x`), teachers across ALL 4 arms execute **`["E", id, "<u>"]`** (evaluate installed program at witness `u`, costing `0.08`) alongside **`["O", id, "<u>"]`** (observe ground truth at `u`, costing `0.08`), turning mental linear extrapolation into exact value equality (`eval == obs` -> `["P", id, "<y>"]`, `eval != obs` -> `["L", id, ...]`).
- Verified `288/288` (`100%`) across all 64 TRAIN + 8 TRAIN_DIAG second-shock worlds × 4 arms (`max_calls = 26 <= 32`, worst episode cost `0.82 <= 0.86`, average Task B delta `-0.0025`).
- All Design-B preference pairs are recomputed from actual charged trajectories with zero ties.

### 2.2 Preregistered Repair Representation Screen (`affine` vs `ast`)
- `neural_data.py` supports `--repair-mode affine` (reduced rational `["L", id, "<a>", "<b>"]`) and `--repair-mode ast` (canonical actor-written polynomial expression inside `_G2aSyntaxMask`'s bounded canonical subset [`depth <= 4`, `<= 12`-digit rationals, covering 100% of all `2,124/2,124` teacher AST lifts up to `36` tokens before EOS, well within `DEFAULT_ROLLOUT_MAX_NEW_TOKENS = 96`] and verified by `NeutralPersistentEnv`, e.g., `["L", 27, ["+", ["*", ["/", ["-", "253", "5"], "124"], "x"], "5"]]` for 1-point affine with known offset `b`, and `["L", 27, ["+", z, ["*", ["/", ["-", y, z], l], ["-", "x", l]]]]` for 2-point clamped D3 lift).
- Both modes use identical tariffs, identical scalar patches `["P", id, "<val>"]`, zero host helpers, and zero extra scratchpads.
- Stage 1 (`128` SFT updates on `hegel_o2o` and `r1_tool`, frozen 16-world `TRAIN_DIAG` screen) selects ONE common mode for all 4 production arms.

### 2.3 Transition-Balanced `8,192`-Row SFT + Recovery Bank
| Supervision Bank | Rows / Arm | Composition |
|---|---:|---|
| A. Commissioning (`t=0`) + Stopping Reinforcement | `3,072` | Every `t=0` teacher decision across all 512 TRAIN worlds (including R1 legitimate pre-marker `["E", id]` before nominal commissioning patches) + stratified `t=0` stopping reinforcement (exhausted `free=0` / near-exhaustion budgets, completed frontiers, completed OR reads, marker writes, D3 abstention). |
| B. Later Episodes (`t=1..7`) | `4,096` | Transition-preserving stratified bank (`I:384, V:384, O:768, E:768, L:512, P:128, R:128, S:912, A:112`, preserving complete `EO[PL]S`, `EOVRR[PL]?S`, `EOEO[PL]S`, and `EOS` spans per Tier-W §4.1; deterministic scarcity transfer splits unused indexed `I/V` slots evenly across paired `E` and `O` before cycling). |
| C. Post-Error Recovery | `1,024` | Cloned verified TRAIN prefixes with one public corruption (`!budget`: 256, `!probe`: 256, `!node`: 128, `!rebind`: 128, `!write`: 128, redundant acquisition / exhausted frontier: 128) -> supervised strictly on the arm-observable teacher's valid recovery action from the **actual post-error state** (never supervising the corrupted call). |
| **Total** | **`8,192`** | `10%` (`819` rows) alternate-view anti-OOD exposure on `hegel_o2o` & `graph_cache`; `0` prefix conflicts; `128` verified unique Design-B preference pairs (`4×` reshuffled = `512` exposures, `2`/update across `256` updates). |

---

## 3. Training Upgrades (`neural_train.py`, `g2a_v2`)

1. **Stage 1 — SFT + G2a-Local Design-B (`256` updates, `eff_batch=32`, `lr=1e-4`, `warmup=16`, cosine, clip `1.0`)**:
   - **Per-decision mean CE**: Compute mean token NLL per decision first, then average over batch (preventing long AST lifts from drowning out short `["S"]`/`["A"]` decisions); log both decision-weighted and token-weighted CE.
   - **Fixed G2a-Local Design-B Preference Loss** (DO NOT touch protected G1 `train_sft.py`!):
     `D_i = (log pi(a^+|s) - log pi_ref(a^+|s)) - (log pi(a^-|s) - log pi_ref(a^-|s))`, `L_pref = -w_B * mean_i log sigmoid(0.1 * D_i)`, `2` pairs/update across all `256` updates; log CE loss, pref loss, and separate CE/pref grad norms. Following Tier-W §4.2's explicit gradient-contribution check (`21600` Stage 1 measured `mean_pref_gn = 1.62` vs `mean_ce_gn = 1.72`, `max_pref_gn = 8.95` on `r1_tool ast` at `w_B = 0.25`), production Run 2 calibrates `w_B = 0.06` (`--design-b-weight 0.06`, linearly ramped over warmup) uniformly across all 4 arms so `pref_grad_norm` remains ~15–22% of `ce_grad_norm` without swamping CE or causing late-step spikes.
   - **Exact Resumable Mid-SFT Checkpoint (`step_sft_128`)**: Publish resumable restart state (weights, optimizer, scaler, scheduler, RNG, cursor) at update `128` so Stage 1 screen winners resume cleanly from `128 -> 256` with bit-identical parity!
2. **Stage 2 — Stratified World-Aware RLOO (`16` updates if qualified within `48` GPU-h with `~10%` contingency; matched `8`-update fallback)**:
   - **Unbiased Continuous Cross-Episode KL Suffix**: Replace `_KLSuffix`'s sampled-mutation gate with an uninterrupted detached reverse-cumulative KL `K_i = stopgrad(sum_{j=i}^T (log pi(a_j|h_j) - log pi_SFT(a_j|h_j)))` across all sampled actor tokens in each autonomous trajectory (prefix groups restrict KL and actor gradient strictly to sampled actor decisions). Verified by a 2-action finite-enumeration gradient unit test!
   - **Stratified Full-World & Prefix Schedule** (shared parent worlds across arms, arm-native paid histories):
     - `16` full worlds: `2` reconvergent, `3` OR (one per assignment `rebind_1, rebind_0, keep_0`), `4` amortized lift (covering both `localized` and `global` second shocks), `2` complete twin pair, `4` both D3 pairs (`2` solvable + `2` unidentifiable), `1` stationary. (8u fallback takes a balanced half-stratum covering ALL 6 motifs: `1` reconvergent, `2` OR, `2` amortized lift [1 localized + 1 global], `1` twin, `1` D3, `1` stationary!)
     - `48` prefix groups (`8` per family across all 6 families, explicitly including **commissioning & stopping** prefixes!).
3. **B0 v2 Qualification & Reconciled FP16 Tolerance**:
   - Hard aggregate budget cap: **`48.0` GPU-hours** (pricing the complete Run 2 workload: `2` mode-specific B0 canaries, `40,960` SFT rows [`4 × 8,192` winning arms + `2 × 4,096` losing Stage 1 half-runs], `4`-arm `16u`/`8u` RLOO, `7,680` `TRAIN_DIAG` episodes [`512` Stage 1 + `4,096` Stage 2/3 + `3,072` attribution controls], and all `11,264` DEV-128 evaluation episodes; `full_16u` requires `projected * 1.10 <= 48.0`, `scaled_8u` fallback requires `projected <= 48.0`).
   - Reconciled FP16 replay tolerance: **`p95(|Δ log p|) <= 0.025`, `max(|Δ log p|) <= 0.50`** (plus separate reporting of pooled, selectable-token, and grammar-forced-token diffs, `p99`, and `max` per update).

---

## 4. Frozen Staged `TRAIN_DIAG` Gates & Amended Gate B4 (`B4_v2_BOUNDED_THESIS`)

- **Frozen 16-World Stage 1 Screen (`TRAIN_DIAG block=8` zero-based indices)**:
  `[0, 7, 14, 18, 12, 24, 26, 27, 25, 40, 41, 56, 57, 58, 59, 60]` (matched always-submit baseline = `3.0703125`).
- **Stage 1 (`128` SFT updates, `hegel_o2o` & `r1_tool` on 16 worlds)**: clean terminals `>= 103/128` (`80.5%`), `t=0` clean `>= 13/16`, syntax `>= 99%`, `>= 1` accepted genuine lift, `>= 1` accepted genuine post-commissioning patch, Task B `> 3.0703125`, `0` protocol errors. Select common `affine` vs `ast` mode maximizing the worse arm's semantic repair success (tie-break by Task B & cost).
- **Stage 2 (`256` SFT updates, all 4 arms on 64 `TRAIN_DIAG` worlds)**: clean terminals `>= 461/512` (`90.0%`), `t=0` clean `>= 58/64`, syntax `>= 99.5%`, exec-valid `>= 95%`, Task B `>= 5.50`, solvable held-out `>= 75%`, D3 unidentifiable `2/2`, demonstrated lifts/patches/selective rebinds, `0` protocol errors.
- **Stage 3 (Post-RLOO on 64 `TRAIN_DIAG` worlds)**: all 4 arms clean terminals `>= 487/512` (`95.1%`), Hegel passes full B2 & B3 competence (`Task B >= 6.60`, `Task A >= 6.40`, held-out/delivery `>= 90%`, stale `<= 0.02`, stationary `>= 7.00`, exec failures `<= 10/512`, reuse `>= 0.20`, twins `>= 7/8`, OR `>= 11/12` with `>= 3`/assignment, second shocks `>= 7/8` with `>= 3`/scope, D3 `2/2` & `2/2`, `0` unsupported off-clamp, `0` spurious stationary lifts) PLUS `TRAIN_DIAG` header-vs-content & 2×2 current-`W` vs historical-`W/X` attribution diagnostics.
- **Amended Gate B4 (`B4_v2_BOUNDED_THESIS`, alongside parallel legacy `B4_v1`)**:
  - `B1`, `B2`, `B3` remain **100% unchanged**.
  - `B4_v2_BOUNDED_THESIS` requires: `Hegel - Flat` positive on both blocks + pooled 95% LCB `> 0`; `Hegel - R1` positive on both blocks + pooled 95% LCB `> 0`; `Hegel - Graph` pooled 95% LCB `> -0.08`; `Hegel - episode_reset` (112 worlds) 95% LCB `> 0`; `Hegel - blanket_invalidation` (24 worlds) 95% LCB `> 0`; stationary cost/harm check PASS (`max excess <= 0.20`, `0` stale, `0` spurious lifts). **`scope_blind` is mandatory-evaluated and disclosed, but non-blocking for `B4_v2_BOUNDED_THESIS`.**
  - **`FULL_THESIS`** is tightened prospectively: requires all `B4_v2_BOUNDED_THESIS` criteria + `Hegel - Graph` 95% LCB `> 0` + preregistered header-controlled mechanism contrast 95% LCB `> 0` (and historical scope-retention claims require the separate Option 3 extension).
  - Official `g2a_neural_dev_report.json` exports full provenance: evaluated adapter & frozen-reference SHA-256 per cell, `repair_mode`, `protocol = "g2a_v2"`, `B4_v2` & `B4_v1` verdicts, clean vs recovered vs forced-abstention counts, and per-motif / per-episode-index telemetry.

---

## 5. Run 2.2 amendment — SFT mastery and balanced RLOO

The [Tier-W ruling](../../workflow/08_g2a_phase_b_run2_diag/gpt_web_run2_diag_ruling.md) authorizes the Hegel-only AST proof on TRAIN blocks 0–7 and evaluation on TRAIN_DIAG block 8. The proof retains `g2a_v2`, `g2a_v2_r1`, the N line, tariffs, limits and official gates. Its allocation is up to 9 additional GPU-hours within the cumulative 48-hour cap. Four-arm training requires fresh qualification. DEV-128, sealed confirmation, locked pilot and D4 remain on hold.

| Bank | Rows per epoch | Revised sampling |
|---|---:|---|
| A | 3,072 | Keep 2,853 native commissioning decisions (2,776 for R1). Add 96 solvable D3 release probes and 96 clamped lifts, then 27 stratified stops (104 for R1). |
| B | 4,096 | I 320, V 320, O 640, E 640, L 896, P 192, R 256, S 720, A 112. Split unavailable indexed I/V slots evenly between E/O. Cover all 64 `EOV(RE+){2}[PL]?S` rebinds, 32 `EOV[PL]?S` keep events (upsampling post-`V` `keep_0` repairs by +96 to match `rebind_0`/`rebind_1` 128:128:128) and 64 `EOEO[PL]S` second shocks before balancing repeated prompts. |
| C | 1,024 | Use the teacher after 192 rejected lifts, 64 rejected patches, 192 paid active-clause rebinds, 128 invalid rebinds, 128 budget errors, 128 unknown probes, 96 unknown nodes and 96 paid re-inspections. Replay every continuation through the final episode. |

Design-B uses 128 distinct triples with strictly positive charged suffix margins. Allocate 16 localized, 16 global, 16 rebind versus abstain, 16 rebind versus redundant rebind, 16 `keep_0` repair versus spurious rebind, 16 twins, 16 amortization, 8 unidentifiable D3 and 8 solvable D3 pairs.

Run SFT with `--repair-mode ast --epochs 2 --design-b-weight 0.06 --save-milestones 256 384 --diagnostic-proof` and the current `--prior-gpu-hours` ledger. Use batch 32, 16 warmup updates and one cosine schedule through update 512. The intermediate checkpoints preserve the optimizer and RNG. The prespecified endpoint is `step_0` at 512. Proof checkpoints are restricted to TRAIN_DIAG. B0 defaults to one epoch and 48 GPU-hours, with explicit `--sft-epochs` and `--gpu-hour-cap` for requalification. The two-epoch B0 projection prices 81,920 rows including both half-runs.

Use `python3 -m hegel_o2o.g2a.neural_eval --mastery-report <eval_dir> --out-dir <dir>` on the 64-world cell. The JSON and Markdown reports include B2/B3, motif summaries and lift construction and recovery rates. Mastery requires Task B ≥ 6.40, ≥ 475 clean episodes, ≥ 95% execution validity, ≥ 62 clean commissioning episodes, ≥ 85% solvable held-out, ≥ 10 preserved OR worlds, ≥ 6 correct twin pairs, ≥ 3 shocks of each scope, both D3 pairs fully correct, verified reuse ≥ 0.20, zero protocol errors and zero spurious stationary lifts.

Conditional RLOO uses the same parent worlds across all arms. Each 8-update schedule samples four prefixes per family, including two global and two localized shocks, two solvable and two unidentifiable D3 decisions, all three OR assignments and a post-rebind evaluation. The 16-update schedule doubles each family. SFT anchors rotate through lifts, rebinds, D3, second-shock patches and lifts, and recovery. After mastery (`21694`: Task B `6.9753`, `512/512` valid terminals, `501/512` clean, `B2 PASS 7/7`, `p_construct = 93.55% < 95%`), production Run 2.2 activates the pre-registered Tier-W §2.6 neutral `N`-line delimiter (`RENDERER_VERSION = "g2a_v2_r2"`, `N 04=(5/4,-7); 05=(3/4,-12)` symmetrically across all 4 arms) and runs under a fresh `88.0` GPU-hour ceiling with `--sft-epochs 2 --rloo-updates 8 --temperature 0.60 --sft-anchor-weight 0.10 --lr 3e-6 --kl-coef 0.01` (`scaled_8u`).

### 5.1 Run 2.3 (`g2a_v2_r3`) — one bounded attempt

**Run 2.2 failed Stage 3.** Hegel passed B2 (Task B 6.9748, 502/512 clean) but missed B3 on OR preservation (8/12, including 1/4 `keep_0`) and second shocks (6/8, including 2/4 global). R1 had 485/512 clean against the required 487. Graph and Flat passed. Hegel recorded `all_tied` in 28/32 RLOO groups. In the verified attribution controls, swapping Hegel’s header reduced Task B by 0.13078 and swapping its content reduced it by 0.00125.

Run 2.3 retains `g2a_v2`, the tariffs, verifier, 8,192 rows per arm, two SFT epochs and eight RLOO updates. The same four changes apply wherever the arm exposes the relevant evidence.

1. Graph and Hegel tag both OR operands using only visible `Q`/`G` lists, e.g. `(14G)|(08Q)`. Tags are reversible, fit the existing budget and are recomputed after masking.
2. For witnessed global replacements at adjacent queries, the actor writes `(z − y) × x + b`. First repairs and clamped D3 lifts retain their ASTs. Corrupted lifts must fail verification.
3. Bank B balances first post-`V` decisions at 64 each for `keep_0`, `rebind_0` and `rebind_1`, counting later rebinds separately. Allocate 160 global replacements, 160 reconvergent first lifts and 576 other first lifts. Preserve complete paid spans, late observed patches and at least two copies of each of the 16 receipt-derived patches. When a verb quota fills, repeat another native `keep_0` decision. With byte counting this gives Flat 51 patches and 13 lifts within its 64 keeps. Bank C includes a rejected neighboring write for each receipt patch.
4. The seven OR anchors follow the same assignment order in a 3/2/2 split. The combined schedule covers all three assignments, both shock scopes and both D3 regimes. Log return spread, distinct first actions and nonzero advantages without changing RLOO.

Carry **30.8612 GPU-h** forward within the **88.0 GPU-h** production cap (57.1388 remaining). Requalify before training. Only a pass through the unchanged TRAIN_DIAG gates permits one frozen 11-cell DEV-128 evaluation. Preserve all custody seals and stop v2 tuning regardless of outcome (`NO_RUN_2_4`).
