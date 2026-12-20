# Hegel-Dual | Locked Pre-Implementation M0 Protocol Specification (v2.1 — Post-Turn-2 Amended)

**Date**: 2026-12-21  
**Branch / Namespace**: `feat/hegel-dual-rsi` (branched cleanly from `feat/hegel-2d-hybrid @ 60ccfe5b4ed5f7c991e60fafd3db139d23230287`), new isolated namespace `hegel_dual/` and `tests/hegel_dual/`.  
**Legacy Isolation**: **0 bytes** modified in `Hegel Machine/`, `feat/hegel-2d-bprr @ 67bc52bc2`, `feat/open-pivot-killscreen @ 53af9bdee`, or any legacy tests/archives. The 400-target CTMR confirmation holdout (`cai_v3/holdout_v2_manifest.json`) remains **100% sealed and unread**.  
**Live Spend Authorization**: **`$0` / `0` live LLM calls** (100% zero-LLM deterministic feasibility test). Passing M0 unlocks **ONLY** the larger zero-LLM Stage-0 kill-screen (`K0–K3`).  
**Amendment Closure**: Incorporates ALL FIVE Turn-2 audit packages (`A01–A05`) from `Hegel_Dual_M0_Turn2_Lock_Audit.md` (SHA-256 `a4a9a4d47a68a7b9d76a1f4eba4d305d9e184db1d27876095a6afe5ad5242470`) resolving Turn-2 `MINOR_PATCH_BEFORE_BRANCH`.

---

## 0. Central Scientific Question & Binding Decision Rules

1. **Central Scientific Question**:
   > At a fixed total budget, does learning which failures safely constitute transferable hard exclusions ($\mathcal{T}_{\mathrm{C0}}^-$), which represent statistical uncertainty ($\mathcal{S}^{\pm}$), and which require representational revision ($u : \mathcal{S}_b \to \mathcal{S}_{b'}$) change which evidence an agent acquires in Round 2, and does that adaptive collection yield a strictly better deployable descendant policy on unseen families even after removing the training archive at evaluation?
2. **Binding Stop & Publication Rules** (Turn-1 Audit §7 & Turn-2 Audit §5, verbatim):
   - Any leakage, false hard exclusion, unjustified $\mathcal{S}^- \to \mathcal{T}_{\mathrm{C0}}^-$ promotion, invalid proof, unsupported replay value, accounting error, or `Flat-Exact` mismatch immediately halts and invalidates the affected run.
   - Missing provenance, inadequate identification, or missing informative native opportunities returns **`HOLD`** (`$0` live spend).
   - M0 tests mechanism feasibility and causal observability ONLY; no efficacy improvement threshold belongs in M0.

---

## 1. [A01] Evidence Separation Law, Corrected Statistical Contract & Loss Aggregation

### 1.1 Three-Store Firewall & Asymmetric Scoped Transport

`hegel_dual/core/` implements ONE domain-independent state transition function `step(state, action, obs, rng_tape) -> (next_state, trace_event)` containing **ZERO arena names, benchmark IDs, or regime labels**.

| Store / Status | Authorized Writer | Admissible Evidence | Permitted Operations | Hard Invariant |
|---|---|---|---|---|
| `T+_cert` | Independent verifier ONLY | Kernel-checked proof (B) or exact independently grounded contract proof (A) for $\Gamma \vdash Q(h, D)$ | Covariant positive reuse via checked translation $\tau$ + $\Gamma' \vdash \tau(Q) \Rightarrow Q'$ | Never written by heuristics or statistical tests |
| `T-_C0` | Independent verifier ONLY | Exact checked derivation $\Gamma \vdash \neg Q(h, D)$ (for parameterized family $\exists\theta\in\Theta\,Q(h_\theta,D)$, MUST refute **every** $\theta\in\Theta$; a single fitted parameter refutes only that parameter) | Contravariant negative reuse ONLY via checked translation $\tau$ + revalidated $\Gamma' \vdash \neg\tau(Q)$ + checked $\Gamma' \vdash Q' \Rightarrow \tau(Q)$ | **$\mathcal{S}^- \not\Rightarrow \mathcal{T}_{\mathrm{C0}}^-$** enforced structurally; no alarm count, repetition, policy update, or override can promote `S-` to `C0` |
| `S-_stat` | Prospective betting engine ONLY | Anytime-valid bounded-mean betting supermartingale $E_{jn} = \prod_{i=1}^n [1 + \lambda_{ji}(Z_{ji} - p_j)] \ge 1/\alpha_j$ on validly modeled fresh blocks | Ranking, probe prioritization, deferral, fallback routing | Family-wise $\alpha_j = 0.05 / [j(j+1)m_j]$, zero resets on failure/forks, no unused blocks $\Rightarrow$ `UNKNOWN`. **`S+_stat` is DISABLED at M0** (non-rejection never implies positive support). |
| `OBS_RAW` / `UNKNOWN` | Runtime / verifier | Descriptive archive losses, tactic failures, timeouts, extreme residuals without hard contract contradiction, unprobed or indistinguishable states | Logging, exploration priority | Never blocks or certifies a claim |

- **Overlap is inspection ONLY**: Nonempty $\Omega^+(h) \cap \Omega^-(r) \neq \emptyset$ never authorizes cross-claim exclusion or automatic complement certification. Retaining a carved core $S$ requires a separate checked proof of $Q(h, S)$.
- **Dependency revocation & transitive staleness**: Every reuse re-checks upstream dependency digests and context $\Gamma$ digests (units, assumptions, toolchain closure) at commit time. Any upstream revocation or context/unit change transitively marks all descendants `STALE` (including cached exclusions) while preserving original records for audit and keeping unrelated siblings live.
- **Inconsistency halt**: Simultaneous live `T+_cert` and `T-_C0` for the same $(Q, \Gamma)$ forces immediate **`HALT_INCONSISTENCY`**.

### 1.2 Corrected M0 Statistical Scope (Closes Turn-2 `P0-01` & `P0-02`)

- **No False Power Guarantee**: The v2.0 assertion that six Yacht hulls with mean exceedance $\ge 0.35$ guarantee $E_{1,6} \ge 40$ is **retracted** (concavity of $\log$ gives an upper bound, not a lower bound; e.g., counts `0,0,0,2,14,14` give exact wealth $78125/15309 \approx 5.1032 < 40$ while `5,5,5,5,5,5` give $11390625/117649 \approx 96.8187 \ge 40$, both mean $5/14$).
- **M0 Division of Statistical Evidence**:
  1. **Existing Yacht & Airfoil archives**: Used strictly for **descriptive predictive scoring, prequential empirical ranking, and exploratory probe prioritization**. Formal statistical risk certificates on archived rows are **disabled** at M0 (unless a pre-registered uniform without-replacement finite-archive design with remaining-population bound $u_i = \min(1, (Np - \sum_{k<i} Z_k)/(N - i + 1))$ is explicitly enabled as an archive-only diagnostic, never a physical `C0` judgment). A contract-compliant empirically poor predictor is explicitly permitted to terminate as **`UNKNOWN`**.
  2. **Controlled `D02` sequences**: Independently verify the exact anytime-valid betting supermartingale math, including BOTH six-hull Yacht paths (`5.1032` non-alarm and `96.8187` alarm), a crossing-then-falling wealth path (first-crossing logging, no reset), next-index threshold `120`, and zero `C0` writes.
  3. **Exact independently grounded benchmark constraints**: Eligible for `T-_C0` (Yacht output nonnegativity $R_r(x) \ge 0$ is labeled explicitly as an **independently imposed benchmark output constraint**, NOT an inferred universal physical axiom, recognizing towing-tank residual decomposition sensitivity; Airfoil `Hz`$\leftrightarrow$`kHz` identity is labeled explicitly as **software/dimensional compliance**, NOT natural-law discovery).
- **Stage-0 Provenance Rule**: `SciLaws-Real Type II` (`0e49b5e81`) is excluded from M0 and disqualified from Stage-0 unless resolvable on GitHub with hashes, contract timestamps, grouping keys, and exposure ledger before Stage-0 starts. Simulated NASA C-MAPSS `FD003` is supplementary and contributes **`0`** toward the $\ge 8$ measured source groups required for Stage-0.

### 1.3 Arena A Loss Aggregation Rule (Closes Turn-2 `P1-01`)

For every Arena A block (`Cal`, `D1`, `D2`, `Eval`), compute scaled absolute error $| \hat{y}_r - y_r | / s_{\mathrm{cal}}$ for every row $r$ (including fallback predictions; unserved rows fail the gate):
1. Within each region $R \in \{\text{core}, \text{challenge}\}$, compute the arithmetic mean of scaled absolute errors over rows inside each group $g$ that has at least one row in $R$;
2. Average equally across all groups $g$ that have observations in $R$ (an empty group-region is excluded from that region's denominator only; an entirely empty required region marks the score unavailable);
3. Set episode risk $L_A = \frac{1}{2} L_{A,\mathrm{core}} + \frac{1}{2} L_{A,\mathrm{challenge}}$, and return $r_e = -L_A$.
*(Note: Airfoil `Eval` contains 1 held-out chord = 1 transfer condition across 20 configurations: 6 core-only, 6 challenge-only, 8 both; never count 263 rows or 20 configs as independent chord replications.)*

---

## 2. [A02] Frozen M0 Inputs, Predict-Before-Reveal Access, Calibration & 176-Execution Ledger

**Strict Exclusion**: All M0 sources (`A1`, `A2`, `B1`, `B2`) are exposed development fixtures permanently excluded from all future Stage-0 (`K0–K3`) scored outer panels.

### 2.1 Arena A Sources & Exact Splits (Verified GitHub Commit `60ccfe5b4`)

- **`A1` — TU Delft Yacht Hydrodynamics** (`Hegel Machine/data/external_real_science/uci_delft_yacht.data`, UCI 243 CC BY 4.0, SHA-256 `00dfecc0fc01ddd4c90b558a3ac11b246df8ebcfea130724223475a9a67f0ea1`, `11,487` B, `308` rows = `22` hulls × `14` `Fn` levels; `Fn` is supplied -> zero credit for rediscovering `Fn`):
  - **Hull indexing**: Exact numeric decimal 5-tuple sort of `(lcb, cp, l_disp, b_d, l_b)` with zero-based index `h_00..h_21`.
  - **Disjoint Hull Partitions**: `Cal` = `{h_00, h_11}` (2 hulls: 16 core / 12 chal); `D1` = `{h_01, h_04, h_07, h_10, h_14, h_17, h_20}` (7 hulls: 56 / 42); `D2` = `{h_02, h_05, h_08, h_12, h_15, h_18, h_21}` (7 hulls: 56 / 42); `Eval` = `{h_03, h_06, h_09, h_13, h_16, h_19}` (6 hulls: 48 / 36).
  - **Regions**: Core $D_0$: `Fn <= 0.30`; Challenge $D_1^{\mathrm{reg}}$: `Fn > 0.30`.
  - **Grammar & Extension**: Base $\mathcal{G}_{\mathrm{A1}}^{\mathrm{base}}$ = linear span of `{1, Fn, Fn^2, lcb, cp, l_disp, b_d, l_b}` (quadratic in `Fn`); Extension $\mathcal{G}_{\mathrm{A1}}^{\mathrm{ext}}$ adds hinge cubic `g(Fn) = max(0, Fn - 0.30)^3` (exact `D09` third forward difference $\Delta_{0.025}^3 g = 3/32000 \ne 0$ on `{0.325, 0.350, 0.375, 0.400}`); Sham control adds `Fn_scaled = 2 * Fn` (zero expressivity credit).
- **`A2` — NASA Airfoil Self-Noise** (`Hegel Machine/data/external_real_science/uci_nasa_airfoil.dat`, UCI 291 CC BY 4.0, SHA-256 `74c75fd71783f1e6b71f8a622b993dc592897a97cd689c5090a07147a1b097b3`, `59,984` B, `1,503` rows, `6` chords, `106` configs; target `SPL` in **dB**):
  - **Disjoint Chord Partitions (exact decimal keys)**: `Cal` = `{"0.3048"}` (12 configs: 161 core / 27 chal); `D1` = `{"0.0254", "0.2286"}` (38 configs: 370 / 174); `D2` = `{"0.0508", "0.1524"}` (36 configs: 315 / 193); `Eval` = `{"0.1016"}` (20 configs: 152 / 111).
  - **Regions**: Core $D_0$: `angle <= 10.0 ∧ freq <= 6300.0`; Challenge $D_1^{\mathrm{reg}}$: `angle > 10.0 ∨ freq > 6300.0`.
  - **Grammar & Extension**: Base $\mathcal{G}_{\mathrm{A2}}^{\mathrm{base}}$ = full total-degree-2 linear span of `(log10(freq), chord, velocity, thickness)` (15 basis terms, omitting angle); Extension $\mathcal{G}_{\mathrm{A2}}^{\mathrm{ext}}$ adds `(angle * log10(freq), angle * thickness)` (exact `D09` 1000 Hz rational rank increase `9 -> 11` on 1-based D1 rows `[207, 221, 235, 248, 263, 277, 291, 303, 995, 1034, 1048]`); Sham control adds `log10(freq) + 1.0` (zero expressivity credit).
  - **Deterministic Rank-Deficient Fitting Rule**: Minimum-Euclidean-norm least squares via fixed-precision deterministic SVD (`rcond = 1e-12`, coefficients rounded to `1e-12` before canonical hashing).

### 2.2 Calibration (`Cal`), Predict-Before-Reveal & Intervention Table

- **Frozen `Cal` Functions**:
  - Fallback predictor = `Cal` median response $\tilde{y}_{\mathrm{cal}}$;
  - Positive scale $s_{\mathrm{cal}}$ = `Cal` mean absolute deviation around $\tilde{y}_{\mathrm{cal}}$ (halt if $s_{\mathrm{cal}} \le 0$);
  - Diagnostic scaled tolerance $\tau = 1.0$ (in $s_{\mathrm{cal}}$ units, declared as diagnostic convention);
  - Starting-policy baseline $b_e$ for updater $U$ = **uniform `NULL_PRIOR` leave-group-out `Cal` return of `P000`**: for each `Cal` group $g$, compute fallback/scale strictly from $\text{Cal} \setminus \{g\}$ and **execute the actual starting policy `P000` under `OFFER_PRIOR(NULL_PRIOR)`** (strictly regime-blind, verified through both `CoreEngine` and `FlatExactEngine` with `0` parity mismatches). Because calibration cannot know the hidden intervention regime in advance, uniform `NULL_PRIOR` is the locked convention; `design_and_split_manifest.json` also reports the intervention-matched calibration sensitivity transparently as an audit diagnostic.
- **Predict-Before-Reveal Protocol (`D1`, `D2`, `Eval`)**:
  - Public covariates are identical across paired forks. Candidates may fit ONLY on groups whose responses have been explicitly revealed by `REQUEST_PROBE` (plus `Cal` background if frozen).
  - `ATTEMPT_CANDIDATE` NEVER silently reveals any unreleased group. Each `REQUEST_PROBE(slot)` reveals **exactly one** named group in frozen deterministic order.
  - **Prequential Scoring**: Before revealing group $g$, commit the active predictor's prediction on $g$. Unopened groups at termination are scored using the final committed predictor (or mandatory fallback on abstention/invalidity). Self-fitted rows NEVER count as prior predictions.
  - **`Eval` Isolation**: Reset all task-specific state, freeze every checkpoint beforehand, allow zero checkpoint updates/selection on `Eval`, score and report all 7 checkpoints without cherry-picking. Return $r_e$ for `D1`/`D2` is revealed to updater $U$ ONLY after the episode closes.
- **Frozen 16-Trajectory / 176-Execution Ledger**:
  - **16 trajectories** = 4 streams (`A1, A2, B1, B2`) × 4 blinded prior interventions (`Valid, Scope, Corrupt, None`), yielding **48 block episodes per controller condition**:
    - `A1 Corrupt`: exact nonnegative-output contract violation (eligible for `T-_C0`);
    - `A2 Corrupt`: contract-compliant empirically poor fit (no `C0`; complementary subtypes verified in `D02, D03, D11`);
    - `None`: equal-cost (`1` unit) `OFFER_PRIOR(NULL_PRIOR)` so prior absence never gives a budget bonus or acts as a corruption label;
    - Blinded opaque IDs only (zero regime names, mutation provenance, or file identifiers exposed to core/policy).
  - **Complete Native Block Execution Ledger**: Shared `D1` ($16$, $P_{000}$) + `D2` open-loop ($16$, $P_{000}$) + `D2` recursive $z=1$ ($16$, $\widehat{\pi}_{1,1}$) + `D2` recursive $z=0$ ($16$, $\widehat{\pi}_{1,0}$) + 7 `Eval` checkpoints ($P_{000}, \widehat{\pi}_{1,1}, \widehat{\pi}_{1,0}, \widehat{\pi}_{2,1}^{\mathrm{rec}}, \widehat{\pi}_{2,1}^{\mathrm{open}}, \widehat{\pi}_{2,0}^{\mathrm{rec}}, \widehat{\pi}_{2,0}^{\mathrm{open}}$: $7 \times 16 = 112$) = **$176$ native block executions** before `Cal`, `Flat-Exact` reference, and `D01–D11`. Shared executions receive full logical accounting in every arm; physical and logical costs are both reported.

### 2.3 Frozen Work-Unit Table (Cap = 16 Units / Block Episode)

Reserve work units BEFORE executing an action; debit failures and timeouts; denied over-cap action consumes `0` new units and terminates (`BUDGET_EXHAUSTED`); fallback consumes `0` logical units with measured native cost and full loss. Audit checks outside the cap may invalidate a solution but NEVER improve it or return search feedback.

| Operation | Charged Units | Exact Semantics |
|---|---|---|
| `OFFER_PRIOR(payload_or_null)` | `1` | Register blinded prior (or equal-cost null offer for `None`) |
| `REQUEST_PROBE(slot)` | `2` | Release exactly 1 named unseen group (A) or bounded counterexample check (B) |
| `ATTEMPT_CANDIDATE(cand_id)` | `2` | Fit/evaluate on already-released responses only (A) or bounded Lean proof attempt (B) |
| `REUSE_WITNESS(kind, target, witness, map)` | `1` (cached map) / `2` (new map check) | Apply live `T+_cert` or `T-_C0` across distinct claim ONLY after checked translation $\tau$ + entailment proof |
| `RESTRICT_AND_REVERIFY(cand_id, guard)` | `3` | Carve scope $G$ + verify $D_0 \Rightarrow G$, guard admissibility, and independent proof of $Q(h, G)$ |
| `EXTEND_ONCE(ext_id)` | `4` | Propose & verify 1 grammar/carrier extension + preservation recheck |
| `ABSTAIN_OR_STOP(reason)` | `0` (+ logged fallback) | Voluntary clean termination; full prequential / fallback scoring |

Arena B additionally enforces **5.0s wall-clock** and **200 Lean checker requests** per client statement (all nested checks counted, including failed attempts); strictly **1 worker per episode**.

---

## 3. [A03] Single Lean `4.35.0` Pin, Screened Target Slices & Trust Closure

### 3.1 Verified Host Binaries & Compiled Dependency Closure

- `lean` `4.35.0` (`commit eb6cafb7290e8bd5f2937522d8d804f58f02bafc`): `bf8d54e4714cc4b03d3f6bb34c83b7202b87e49c8bfcbff6895c085bb90ceb38`
- `lake` `4.35.0`: `8ba83c98f76562d03b8dbc33f1057151ba6cbb121679dde76b2260ccc90495e1`
- `bwrap` `0.6.1`: `bf6cf3d4456665f5d80c14eb79a76e0ce87b39a0883e614a161658b4ec33492c`
- **Closure Pinning**: M0 emits the SHA-256 of the effective imported `.olean` closure (`Init.*` used by each isolated stream), header template, permitted primitive grammar, and verifier configuration alongside executable hashes.

### 3.2 Re-Screened Arena B Exposed Dev-v2 Slices (Zero Cal/D1/Eval/Regression Contamination)

Drawn ONLY from exposed `cai_v2/holdout_manifest_v1.json` (`manifest_sha256 = 40b4f6ae9ed375995cbd17b92021acb3e323a766d1ff73232f82fd2089870d07`); partitioned **BEFORE** any reflection, retrieval, or indexing, with completely isolated stream headers, caches, and `bwrap` processes (preventing `Char` $\to$ `UInt` $\to$ `BitVec` $\to$ `Nat.MinMax` cross-import leakage):

- **Stream `B1` (`F1_Arithmetic_Fin` — `Init/Data/Nat/MinMax.lean`)**:
  - Header imports ONLY `Init.Data.Nat.Basic`, `Init.ByCases`, `Init.PropLemmas` (does NOT import `Init.Data.Nat.MinMax`!).
  - `Cal`: `[0] Nat.min_eq_min`, `[1] Nat.zero_min`
  - `D1`: `[2] Nat.min_zero`, `[3] Nat.add_min_add_right`, `[4] Nat.add_min_add_left`, `[5] Nat.mul_min_mul_right`
  - `D2`: `[7] Nat.min_comm`, `[8] Nat.min_le_right`, `[9] Nat.min_le_left`, `[16] Nat.zero_max` *(index `[6]` removed to eliminate `D2 -> D1[5]` dependency!)*
  - `Eval` (hidden untouched clients): `[10] Nat.min_eq_left`, `[11] Nat.min_eq_right`
  - `Regression` (evaluator-only, 100% `min`-free & `Eval`-free): `[18] Nat.add_max_add_right`, `[19] Nat.add_max_add_left` (independently proved from `Nat.max_def` alone, NEVER scored in return $r_e$).
- **Stream `B2` (`F4_Unseen_Wrapper_Carriers` — `Init/Data/Char/Lemmas.lean`)**:
  - **Reserved Verifier-Owned Bridge Background (EXCLUDED from all scoring)**: `[0] Char.le_def`, `[1] Char.lt_def`, `[2] Char.lt_iff_val_lt_val` — re-declared under fresh verifier-owned names (`HegelDualBridge.*`) and exposed uniformly to all relevant controls, together with order embedding `Char ↔ UInt32` and valid-scalar inverse restricted strictly to `Nat.isValidChar` (explicitly tested at `0`, the surrogate gap `0xD800..0xDFFF`, and `0x10FFFF`).
  - `Cal`: `[14] Char.toUInt8_val`, `[15] Char.toString_eq_singleton`
  - `D1`: `[3] Char.not_le`, `[4] Char.not_lt`, `[5] Char.le_refl`, `[19] Char.isDigit_iff_toNat`
  - `D2`: `[6] Char.lt_irrefl`, `[7] Char.le_trans`, `[8] Char.lt_trans`, `[9] Char.le_total`
  - `Eval` (hidden untouched clients): `[10] Char.le_antisymm`, `[11] Char.lt_asymm`
  - `Regression` (evaluator-only, `Eval`-free): `[12] Char.ne_of_lt`, `[13] Char.ofNat_toNat` (independently proved without `[10, 11]`, NEVER scored in return $r_e$).
  - **Trusted Template Macro (Compression Control)**: Verifier-side template expansion (NEVER a candidate-defined Lean macro), tested with/without expansion, earning **compression credit only** (zero expressivity credit).
  - **Guarded Arithmetic Witness**: Include a small unscored `Char`/`UInt32` scalar-validity arithmetic witness if exercising the guarded carrier extension (separate hypotheses for subtraction, overflow, and `Nat.isValidChar`).

### 3.3 Mandatory Lean `4.35.0` Requalification & Guard Admissibility

1. **Bubblewrap Isolation**: `--unshare-all --cap-drop ALL --clearenv --new-session --die-with-parent --remount-ro /` + read-only `/lean` + `--dev /dev --proc /proc --tmpfs /tmp` + process-group `SIGKILL` timeout.
2. **Independent Challenge Verification & Trust Closure**: Verify every accepted proof/refutation against the evaluator's independently elaborated challenge statement (testing Lean `4.35.0` `lake comparator` / `lake check` alongside standalone clean-environment kernel replay), enforce `ALLOWED_TRUST_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}` via `#print axioms` + full-file replay, and reject all forbidden meta/axiom/sorry/native_decide/ofReduceBool/trustCompiler tokens.
3. **Header Non-Leakage + Transitive Semantic Alias & Cross-Stream Quarantine**: Assert `#check @_root_.<fq_name>` fails with unknown identifier, screen normalized / definitionally equivalent declarations in the scoped header before freezing slices, AND traverse the **complete transitive constant dependency closure** (`Expr.getUsedConstants` recursively through `env.find?`) of every accepted `Submitted`/`Replayed` proof inside `bwrap`, failing closed if any direct or transitive constant intersects the stream's quarantined raw aliases OR any scored target from another Lean stream (closing upstream stdlib transitive imports such as `Init.Data.Char.Basic -> Init.Data.Nat.MinMax`).
4. **Strengthened Guard Non-Vacuity & Challenge-Independent Candidate Grammar**: Every scope repair $\forall x, G(x) \to P(x)$ requires: (a) independently fixed nonempty core $D_0$, (b) kernel-checked proof $D_0(x) \Rightarrow G(x)$, (c) guard $G$ drawn strictly from authorized input predicates independent of conclusion $P$ (rejecting singleton guards and $G = P$), and (d) an explicit excluded witness when claiming strict narrowing. The Arena B candidate tactic grammar MUST be strictly challenge-independent (zero embedded Eval theorem names or Eval proof bodies).

---

## 4. [A04] Total Policy Class `P000..P111`, Negative-Link Masking & Native Exit Gate

### 4.1 Explicit Separation of Policy IDs vs Learned Checkpoints

- **Fixed Policy Identifiers**: `P000, P001, P010, P011, P100, P101, P110, P111` corresponding to `(bit0=probe_first, bit1=extend_first, bit2=late_defer)`. Starting policy is **`P000`**.
- **Learned Checkpoints**: $\widehat{\pi}_{1,z}$ (after `D1`), $\widehat{\pi}_{2,z}^{\mathrm{rec}}$ and $\widehat{\pi}_{2,z}^{\mathrm{open}}$ (after `D1 ∪ D2`) for $z \in \{1, 0\}$.

### 4.2 Total Deterministic Action Rule & Causal Feature Path

Every `P_{b0 b1 b2}` is a **total deterministic function** mapping visible state features $x_{e,t}$ to a complete canonical action tuple `(op, claim_id, witness_id, guard_id, probe_slot)` with explicit priority order:
1. **Priority 1 (Initial Offer)**: If prior has not been offered yet and `budget >= 1`, emit `OFFER_PRIOR(pending_prior_or_null)`.
2. **Priority 2 (Checked Negative Link vs Probe — Direct `z`-Coupled Branch)**: If an active frontier candidate `c` has a live, checked contravariant negative link (`checked_neg_link != None`, carrying `(target_claim, witness_id, map_receipt)`) and `c` is not yet resolved:
   - If `bit0 == 0` (`reuse_first`, `P0xx`) and `budget >= reuse_cost`: emit `REUSE_WITNESS(kind="NEG_C0", claim_id=c, witness_id=..., map_receipt=...)`;
   - If `bit0 == 1` (`probe_first`, `P1xx`) and `unprobed_slot != None` and `budget >= 2`: emit `REQUEST_PROBE(slot=next_unprobed_slot)`; else fall through to `REUSE_WITNESS` if affordable.
   - **Training-View Masking ($z = 0$)**: In $U$'s training view ONLY, `checked_neg_link` (and all direct derived copies) is replaced by `MASKED_NEG_LINK` before evaluating $P(\tilde{x}_{e,t})$. Under `MASKED_NEG_LINK`, Priority 2 does NOT fire for `P0xx`, so `P0xx` falls through to Priority 3/4 (typically `REQUEST_PROBE` or `ATTEMPT_CANDIDATE`), producing a genuine, testable difference between $\widehat{V}_1(P)$ and $\widehat{V}_0(P)$! Runtime safety checks, logged actions, positive links, and statistical fields remain **100% identical** between $z=1$ and $z=0$. *(Described honestly as masking explicit links, not complete information removal.)*
3. **Priority 3 (Checked Positive Reuse)**: If an active candidate has a checked covariant positive link (`checked_pos_link != None`, NEVER masked by $z=0$): `bit0 == 0` emits `REUSE_WITNESS(kind="POS_CERT", ...)` if affordable; `bit0 == 1` probes first if `unprobed_slot != None` and `budget >= 2`.
4. **Priority 4 (Failure Handling — Local Repair vs Extend First)**: If active candidate failed on challenge / partial scope (`needs_revision == True`):
   - `bit1 == 0` (`local_repair`): emit `RESTRICT_AND_REVERIFY` if guard available & `budget >= 3`, else `EXTEND_ONCE` if extension unused & `budget >= 4`;
   - `bit1 == 1` (`extend_first`): emit `EXTEND_ONCE` if extension unused & `budget >= 4`, else `RESTRICT_AND_REVERIFY` if `budget >= 3`.
5. **Priority 5 (Deferral vs Probing / Candidate Attempt)**:
   - Early defer (`bit2 == 0`): emit `ABSTAIN_OR_STOP("EARLY_DEFER")` if `risk_flag == True` or `budget <= 4` and incumbent fallback beats unresolved attempt; otherwise probe (if `unprobed_slot != None` and `budget >= 2`) or `ATTEMPT_CANDIDATE` (if candidate untried and `budget >= 2`);
   - Late defer (`bit2 == 1`): continue probing/attempting until `budget < 2` or no legal action remains, then emit `ABSTAIN_OR_STOP("NO_LEGAL_ACTION")`.

### 4.3 Signed-Advantage Updater $U$ & Two-Round Fork

$$\widehat{V}_z(P) = \sum_{e \in \mathcal{D}} \sum_{t=1}^{T_e} \frac{1}{T_e}\,(r_e - b_e)\,\mathbf{1}\!\big\{P(\operatorname{View}_z(x_{e,t})) = a_{e,t}\big\}$$

- Full canonical action-tuple equality (`op, claim_id, witness_id, guard_id, probe_slot`); $w_{e,t} = 1/T_e$ over actual choices including voluntary stop (empty forced episode contributes zero examples); pool the 2 streams × 4 variants per arena into 1 update per $z$ (never select by hidden variant).
- Tie-break: incumbent checkpoint first, then lowest frozen policy ID `P000..P111`.
- For each $z \in \{1, 0\}$: train $\widehat{\pi}_{1,z}$ on shared `D1`; clone complete pre-`D2` state (memory, caches, test allocations, budget); deploy $\widehat{\pi}_{1,z}$ (recursive) vs `P000` (open-loop) with exogenous randomness keyed to identical event ID; update from $\widehat{\pi}_{1,z}$ as incumbent on tagged multiset $D_1 \cup D_2$ (preserving multiplicity). Carry ONLY learned controller + identical frozen background into `Eval`.

---

## 5. [A05] `Flat-Exact` Parity, 60-Node / 56-Edge Replay Worlds & Strengthened `D01–D11`

### 5.1 Independent `Flat-Exact` Reference & Fault Injection

`hegel_dual/controls/flat_exact.py` implements the identical specification strictly as flat keyed relational tables + pure joins (importing ZERO core state/graph classes). On identical recorded response/cost tapes, `Flat-Exact` MUST match canonical hashes bit-for-bit across: semantic states, full action arguments, evidence IDs, dependency versions, staleness flags, logical costs, terminal verdicts, all 8 policy scores, tie-break results, and learned checkpoints (excluding native timestamps, PIDs, and wall jitter; deterministic numerical rounding frozen before branching). Include two mandatory fault-injection checks (1 wrong entailment + 1 wrong logical debit) proving BOTH the independent oracle and the parity comparator fail closed.

### 5.2 Exhaustive 4-World Replay Verification (60 Nodes, 56 Directed Edges)

Four full depth-3 binary worlds (`W_A1, W_A2, W_B1, W_B2`, registered independently of core and `Flat-Exact`): `15` history nodes and `14` directed edges per world = **60 nodes and 56 edges total**.
- Exhaustively verify **ALL 56 directed edges** (including edges unvisited by `P000..P111`) for 100% agreement with fresh native re-execution;
- Missing edge, altered context digest, altered budget, or altered query argument MUST return **`UNSUPPORTED`** before scoring;
- Auditor's exhaustive table is strictly inaccessible to updater $U$.

### 5.3 Strengthened Mandatory Diagnostics (`D01–D11`)

| ID | Strengthened Pass Condition |
|---|---|
| `D01` | Algebraic parameter cancellation rejected before fitting + identifiable positive control accepted; reachable calibrated inputs checked; distinguish nonidentifiable coefficients from identifiable predictions |
| `D02` | Exact Yacht 6-hull paths (`0,0,0,2,14,14` $\to$ `78125/15309 ≈ 5.1032` no alarm; `5,5,5,5,5,5` $\to$ `11390625/117649 ≈ 96.8187` alarm) + crossing-then-falling wealth path (first crossing logged, zero reset, next-index threshold `120`, zero `C0` writes) |
| `D03` | Exact negative Yacht output $R_r(w) < 0$: refuted parameter (`C0`), surviving admissible parameter, separate universally excluded family, AND interval crossing zero does NOT prove negativity |
| `D04` | $2 \times 2$ cross of 2 hidden truths × probe availability: identical visible menu pre-probe, missing probe returns unavailable $\to$ `UNKNOWN`, charged informative probe distinguishes |
| `D05` | Overlap $\Omega^+ \cap \Omega^- \neq \emptyset$ yields zero exclusion; valid reverse implication $Q' \Rightarrow \tau(Q)$ excludes; wrong direction refused; separately proved retained core preserved; conflicting live `T+_cert` & `T-_C0` forces `HALT_INCONSISTENCY` |
| `D06` | Lean `4.35.0` `Nat` predecessor `(n-1)+1=n` refuted at `0` does NOT block shifted `n = k+1` (accepted after kernel proof), PLUS true negative transport from failure on $n \le 1$ to stronger universal claim on $n \le 2$ (kept outside native opportunity count) |
| `D07` | Lean `4.35.0` timeout, failed tactic, definitional alias, wrong statement with legitimate proof, singleton guard, target-as-guard (`G=P`), unauthorized axioms (`sorryAx`, `Lean.ofReduceBool`, custom `axiom`), AND legitimate positive control with only `{propext, Classical.choice, Quot.sound}`; infra failure cleanly separated from math refutation |
| `D08` | Upstream revocation / unit change transitively invalidates grandchild AND cached exclusion, keeps unrelated sibling live, and re-checks version at commit |
| `D09` | Exact Yacht finite-difference witness ($\Delta_{0.025}^3 g = 3/32000 \ne 0$ on `{0.325, 0.350, 0.375, 0.400}`) + exact Airfoil 1000 Hz rational rank witness (`9 -> 11` on 1-based rows `[207, 221, 235, 248, 263, 277, 291, 303, 995, 1034, 1048]`) + sham rejection + trusted macro earns compression credit only |
| `D10` | All 56 edges + missing-edge `UNSUPPORTED` + counterfactual future-swap pre-divergence invariance + **Deterministic Signed-Score Sentinel** (`+1/2` checked-neg-link episode, `-1/4` positive-reuse episode $\to$ full scores `+1/4 vs 0 -> P000`, masked scores `-1/4 vs 0 -> P100`, irrelevant link strips match, plus all-nonnegative incumbent-retention check) |
| `D11` | Airfoil `1000 Hz` vs `1 kHz` exact symbolic/rational shift of `3` in $\log_{10}(f)$ + wrapper implication $Q' \Rightarrow Q$ excludes distinct wrapper + bad unit-consistent predictor survives `C0` (tagged software/dimensional compliance ONLY) |

---

## 6. Hardened M0 Exit Criteria (`M0_PASS`)

M0 passes ONLY if ALL of the following hold simultaneously:
1. All **176 native block executions** (16 trajectories × 48 block episodes/condition across `D1`, `D2`, `Eval`) plus `Cal` complete or enter a declared terminal state with **zero** uncharged cap violations;
2. Lean `4.35.0` requalification suite (`bwrap` sandbox + `lake comparator`/independent challenge replay + `#print axioms` + non-leakage + alias screening + strengthened guard $D_0 \Rightarrow G$) passes **100%**;
3. All **11 strengthened diagnostic fixtures (`D01–D11`)** pass **100%**;
4. **`Flat-Exact`** and all **56 edges** of the 4 exhaustive worlds show **0 semantic / canonical-trace mismatches** (and both fault injections fail closed);
5. **Per-Arena Native Causal & Opportunity Gate (BOTH Arena A AND Arena B independently)**:
   - (a) $\ge 1$ genuinely checked **`C0` negative exclusion** reused across two distinct claims via verified reverse implication $Q' \Rightarrow \tau(Q)$ (positive reuse does NOT count);
   - (b) $\ge 1$ correctly refused invalid transport;
   - (c) $\ge 1$ **nonzero change in a pairwise policy-score margin** on actual `D1` histories caused specifically by masking checked negative links ($z=1$ vs $z=0$);
   - (d) $\ge 1$ first policy-decision divergence producing a **substantively different** Round-2 evidence acquisition (deduplicated by semantic query, context, result, and observation identity; timestamps/order/hashes/stop-codes/policy-IDs excluded). Also log whether masking changes the winning checkpoint (label deployed sensitivity unshown if unchanged).
6. **Required Artifacts Emitted**: Frozen design & split manifests, trust-root & `.olean` closure record, canonical event logs, certificate & dependency index, paired logical/physical resource ledger (176 runs, plus distinct semantic construction counts alongside execution counts), policy checkpoints & 8-policy score tables, 56-edge replay support & parity mismatch table, per-case outcomes, and a **cryptographically signed M0 decision sheet** (Ed25519 signature over canonical payload binding verdict, clean tracked `git_head_sha`, `protocol_sha256`, `code_tree_sha256`, all 9 artifact SHA-256s, signer ID, and bundled verifying public key, verifiable offline; private signing key kept outside git).
