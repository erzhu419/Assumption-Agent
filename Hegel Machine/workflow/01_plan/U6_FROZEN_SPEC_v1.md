# Hegel Machine U6 — Frozen Design & Experimental Protocol Blueprint (`U6_FROZEN_SPEC_v1`)

- **Project**: Hegel Machine U6 — *Budget-Constrained Compositional Aufhebung, Scale-Free Empirical-Bayes Relation Revocation, and Out-of-Generator Physical-Law Correspondence*
- **Branch / Namespace**: `paper2/hegel-u6-budgeted-aufhebung` (`src/hegel_machine/u6/`, `tests/test_u6_*`, `scripts/run_u6_*`)
- **Hard Isolation**:
  - **0** edits to sealed Paper-1 U4 (`m11_*`, `m12_*`, `u4_*`, `test_u4_*`).
  - **0** edits to sealed Paper-2 U5 (`src/hegel_machine/u5/*`, `tests/test_u5_*`, `scripts/run_u5_*`, `workflow/03_diagnosis/batch_001..008/*` pinned at `a10cff195` / `274730ce7`).
  - **Seed Disjointness**: U6 seeds start at `30650000 + 1009 * lineage_idx` (dev `30550000 + 1009 * lineage_idx`, real-physics `30750000 + 1009 * lineage_idx`), verified programmatically disjoint from ALL U4 and U5 seeds & world digests (`G0 #8`).

---

## 1. Motivation: Direct Diagnosis of Sealed U5's Four Bottlenecks

Locked U5 confirmation (`n = 32` paired lineages, 512 runs, dual-audited `CODE_STAGE_COMPLETE` at `a10cff195`) proved `G0 PASS`, `G3 PASS` (`delta_cum = -0.000283`), Holm-significant living-tree architectural gains (`P2 E04 +0.2582`, `P1 +0.0147`, `P2 +0.0098`), and Holm-significant positive 2×2 interaction $\Gamma_{\mathrm{P1}} = +0.01235$ (`adj_p = 0.0273`), **but failed the preregistered conjunction (`G1 FAIL`, `G2 FAIL`, `G4 UNCERTAIN`)**. Post-freeze read-only trace forensics isolated the exact causes:

1. **Exhaustible 17-Skeleton Library ($|\mathcal{H}| < B$) $\implies$ `G1 FAIL`**:
   - U5's uninformed proposer had only 17 skeletons vs a 48-solve per-event budget, so `Tree_NoPrior` exhaustively enumerated all 7 mechanism classes on every abundant batch, scoring `0.9041` overall (`0.9414` across 11/12 non-novel events) and compressing incremental prior headroom to `+0.0067`.
2. **Ad-Hoc Absolute Residual Cutoff $\implies$ `G2 FAIL` (`24/32 = 75% < 90%`)**:
   - All 8 missed `P2` revocations occurred on `E08_N1_abundant` (`rel_03`), where `max(0.65*tol, winner_rob + 0.35*tol)` ignored decisive 3–4× relative likelihood/MDL ratios (e.g., `winner_rob = 0.020` vs `prior_rob = 0.065 < 0.078`) or inflated thresholds when local fit error was `0.09–0.18`.
3. **Destructive High-Field Sublation $\implies$ `E11` `-0.05` & `P1` Scarce-Shot `-0.014`**:
   - High-field sublation in `E04` replaced the low-field ancestor concept in `U5TreeEngine` instead of preserving it as a limiting-case child node, causing `Tree_WithPrior` to lose `-0.0490` (`P1`) / `-0.0532` (`P2`) to `AdaptiveFlat_WithPrior` on scarce limiting-case domain `E11_A_lim_ancestor`.
4. **Uncalibrated Fast-Path Closure Promotion $\implies$ `32/512` `E12` False Closures**:
   - `cache_reuse` / `incumbent_keep` promoted `certified_closure = True` on `B1_protected_full` at `E12_return_terminal` even when `rmse = 0.123–0.129 > tol = 0.120`.
5. **External-Validity Boundaries Identified by Tier-2 `6 Pro` Review**:
   - Need (a) an out-of-generator real-physics benchmark track (`Track B`) testing genuine textbook correspondence hierarchies, and (b) a 5th diagnostic comparator (`AdaptiveFlat_WithPrior_MatchedRevision`) that also performs unstructured flat retroactive revision so reviewers can disentangle tree hierarchy from bare revision broadcast.

---

## 2. Core Design Pillar 1 — Genuine Budget-Exceeding Compositional Grammar ($|\mathcal{H}| \gg B$, Zero Comparator Rigging)

### 2.1 Anti-Cheating Comparator Invariant
All 4 primary arms (`U6_Tree_WithPrior`, `AdaptiveFlat_WithPrior`, `U6_Tree_NoPrior`, `AdaptiveFlat_NoPrior`) and the 5th diagnostic arm (`AdaptiveFlat_WithPrior_MatchedRevision`) share:
- The **EXACT SAME** deterministic, pure-functional, zero-leakage compositional proposer `u6_shared_proposer.propose(...)`;
- The **EXACT SAME** Kraft-valid conditional prefix codec $L_{\mathrm{pf}}(H \mid I)$ (exact Kraft inequality $\sum_H 2^{-L(H \mid I)} \le 1$, verified by `G0 #7`);
- The **EXACT SAME** per-event resource ceilings:
  - `max_solves_per_event = 36`
  - `max_candidate_evals_per_event = 96`
  - `max_evals_per_solve = 120`
  - `max_active_queries_per_lineage = 6`, `max_active_query_rows_per_lineage = 24`
- **NoPrior Is Strong & Unhandicapped**: `NoPrior` NEVER gets artificially slowed, randomized, or stripped of primitives. Every primitive needed to represent every U6 mechanism exists in the shared compositional grammar (`G0 #9` exact representability proof!).

### 2.2 Compositional Hypothesis Space ($|\mathcal{H}| \ge 160$ Canonical Skeletons vs $B_{\text{solve}} = 36$)
Public inputs have $p = 4$ covariates $(x_0, x_1, x_2, x_3)$ (symmetrically permuted per lineage so variable ordering leaks nothing; `G0 #2` exact equivariance).
The shared compositional grammar generates canonical AST skeletons stratified cleanly by structural description length (complexity tier):
- **Tier 1 (Simple 1-Term Bases, ~20 skeletons)**: Constant, univariate linear ($a x_i + c$), univariate quadratic ($a x_i^2 + b x_i + c$), univariate rational saturation ($\frac{a x_i}{b + |x_i|} + c$), univariate exponential decay ($a e^{-b x_i} + c$), univariate sinusoidal ($a \sin(b x_i) + c$), univariate tanh saturation ($a \tanh(b x_i) + c$), univariate logarithmic ($a \ln(1 + b x_i^2) + c$).
  - **Every arm** explores Tier 1 first (using $\le 16$ solves) plus greedy residual expansion, so simple low-field laws are STILL discovered accurately from scratch (`G0 #14` verifies `NoPrior` achieves `>= 0.92` on standalone Tier-1 tasks!).
- **Tier 2 (Pairwise Nonlinear & Coupled 2-Term Compositions, ~75 skeletons)**:
  - Bilinear / cross-variable couplings ($a x_i x_j$), rational saturation with competitive inhibition ($\frac{a x_i}{b + c |x_j| + |x_i|}$), damped oscillation ($a e^{-b |x_i|} \sin(c x_j)$), coupled power-linear ($a x_i^3 + b x_j$, $a x_i^4 + b (x_i - x_j)$), Arrhenius-like modulation ($a e^{-b / (1 + c |x_i|)} x_j$), cooperative Hill-like threshold ($\frac{a x_i^2}{b^2 + x_i^2} + c x_j$), coupled tanh + bilinear, log-modulated saturation, etc., across unordered/ordered variable pairs $(x_i, x_j)$ ($i \ne j$).
- **Tier 3 (3-Variable / 3-Term Deep Compositional Mechanisms, ~75+ skeletons)**:
  - Nonlinear core + secondary covariate coupling + asymptotic correction (e.g., Michaelis-Menten + competitive inhibition + linear drift; Duffing cubic + coupled damping + external drive; radiative $x_i^4$ + convective $(x_i - x_j)$ + nonlinear absorption; van der Waals-like rational + cubic + bilinear).
- **Total Canonical Generic Library Size**: $|\mathcal{H}| \approx 170$ skeletons (exact count pinned in `u6_manifest.py` and verified by `G0 #14`), strictly exceeding `max_solves_per_event = 36` ($B / |\mathcal{H}| \approx 0.21$).

### 2.3 Bounded-Share Prior-Guided Proposal Ordering (Why `G1` Unlocks AND `G3` Stays Safe!)
How does the quarantined external `PriorHeritagePackage` enter `propose(...)`?
- **NO extra solves, NO premature authority, NO truth leakage!**
- Inside the fixed `max_solves_per_event = 36` budget:
  1. **Uninformed `NoPrior` schedule** (36 solves):
     - Slot group A: Uninformed Tier-1 simple bases (~12–16 solves, deduplicated across variable symmetries via fast correlation/screening pre-ranking using public $(x_{\text{train}}, y_{\text{train}})$ ONLY — zero solves spent on screening, metered via `auxiliary_eval_count`!).
     - Slot group B: Active tree/archive discovered concepts (`shared_concept` transfers from earlier domains).
     - Slot group C: Uninformed greedy residual expansion + top simplicity-ordered Tier-2/Tier-3 skeletons until `solve_count == 36`.
  2. **Quarantined `WithPrior` schedule** (EXACT SAME 36 solves):
     - Reserves a **strictly bounded prior-probe quota** $B_{\text{prior}} \le 10$ solves ($\le 28\%$ of the 36-solve budget, and ONLY for non-retired, non-revoked prior templates whose structural arity matches `feature_names`), interleaved with Slot group A/B/C!
     - **On `P1` (valid abstract priors)**: When a domain's true mechanism sits in Tier-2/Tier-3 (outside `NoPrior`'s 36-solve blind reach) OR arrives as a **cold-start scarce-shot batch** (4–6 rows before any abundant sibling of that family exists), the external prior's structural template (generic parameter bounds only, zero ground-truth parameters!) gets proposed inside the 36-solve budget, scored by the exact same Kraft conditional prefix code, and assessed under the exact same quarantine authority rules!
     - **On `P3` (100% adversarial garbage priors)**: Because $B_{\text{prior}} \le 10$ (and retired priors are permanently skipped on subsequent events after failing abundant-batch empirical-Bayes verification!), `WithPrior` retains $\ge 26$ solves on the first abundant event and $36/36$ solves on subsequent events after retirement — preserving `G3 PASS` (`LCB > -0.01`, `solves_ratio <= 1.15x`, `evals_ratio <= 1.15x`)!
     - **Check `G0 #5`**: When `prior_pkg` is empty, `WithPrior(empty)` recovers `NoPrior` **bit-for-bit**!

---

## 3. Core Design Pillar 2 — Scale-Free Empirical-Bayes / MDL Relation Revocation (Solving `G2`)

To solve U5's `24/32 = 75%` `P2` revocation failure without magic constants or outlier false positives (`R6-P1-02`), BOTH `U6TreeEngine` and `AdaptiveFlatEngine` execute the **EXACT SAME** shared function `evaluate_relation_revocation_eb(...)`:

1. **Mandatory Evaluation Coverage**: On any abundant batch ($n \ge n_{\min} = 16$) targeting domain $d$ with an active unrevoked relation $r = (T_{\text{src}} \to T_{\text{tgt}}, \text{hint}=d)$, `propose(...)` MUST NOT early-stop before fitting and returning $T_{\text{tgt}}$ (subject to budget cap).
2. **Aligned Dual-Partition Robust Scoring** (all auxiliary predictions metered cleanly on `ev_ledger.auxiliary_eval_count`):
   - Partition batch deterministically into $(D_{\text{tr}}, D_{\text{val}})$ (`75% / 25%`, identical to assessment split).
   - Compute winning model $W$'s aligned 20%-trimmed robust residual scale on $D_{\text{tr}}$: $\hat{s}_W = \text{robust\_residual\_scale}(y_{\text{tr}} - \hat{y}_W(x_{\text{tr}}))$, and adaptive local noise scale $\hat{\sigma}_W = \max(\hat{s}_W, 0.15 \cdot \text{tol})$.
   - Compute aligned **Huber-robust Gaussian negative log-likelihood in bits** at common scale $\hat{\sigma}_W$ for BOTH $W$ and every tested relation-prior candidate $T_r$ on BOTH $D_{\text{tr}}$ and $D_{\text{val}}$:
     $$\mathcal{L}_{\text{Huber}}(M; D, \hat{\sigma}_W) = \frac{1}{\ln 2} \sum_{(x,y) \in D} \rho_\delta\!\left(\frac{y - \hat{y}_M(x)}{\hat{\sigma}_W}\right), \qquad \delta = 1.345 \text{ (standard 95\%-efficiency Huber tuning)}.$$
   - Compute aligned two-part robust MDL gap $\Delta J_{\text{tr}}(T_r, W) = [\mathcal{L}_{\text{Huber}}(T_r; D_{\text{tr}}, \hat{\sigma}_W) + L_{\mathrm{pf}}(T_r)] - [\mathcal{L}_{\text{Huber}}(W; D_{\text{tr}}, \hat{\sigma}_W) + L_{\mathrm{pf}}(W)]$ and out-of-sample assessment log-likelihood gap $\Delta \mathcal{L}_{\text{val}}(T_r, W) = \mathcal{L}_{\text{Huber}}(T_r; D_{\text{val}}, \hat{\sigma}_W) - \mathcal{L}_{\text{Huber}}(W; D_{\text{val}}, \hat{\sigma}_W)$.
3. **Decisive Bayes-Factor Revocation Criterion** (applied when non-relation winner $W$ beats $T_r$):
   Revoke relation $r$ iff **ALL THREE** hold:
   - **Decisive Evidence**: $\Delta J_{\text{tr}}(T_r, W) \ge \tau_{\text{BF}} = \log_2(100) \approx 6.644$ bits (Jeffreys decisive Bayes factor $\text{BF} \ge 100$);
   - **Out-of-Sample Corroboration**: $\Delta \mathcal{L}_{\text{val}}(T_r, W) > 1.0$ bit (worse on unseen holdout rows too);
   - **Aligned Relative Scale Separation**: $\text{robust\_residual\_scale}(y_{\text{tr}} - \hat{y}_{T_r}) / \hat{\sigma}_W \ge 1.50$.
4. **Why This Fixes BOTH U5 Failure Modes Simultaneously**:
   - **Fixes `lin=7, 29` (`winner = 0.020` vs `false_prior = 0.065`)**: Ratio is $0.065 / 0.020 = 3.25 \ge 1.50$, Huber-NLL bit gap at $\hat{\sigma}_W = 0.020$ is $> 40$ bits $\gg 6.644$ bits, holdout corroborates $\implies$ **revoked cleanly**!
   - **Preserves `R6-P1-02` Negative Control (identical predictor under 12% outliers)**: $\Delta J_{\text{tr}} = 0$, $\Delta \mathcal{L}_{\text{val}} = 0$, ratio $= 1.00 < 1.50 \implies$ **0% false revocation**!
   - **Preserves Valid Limiting Priors (`P2`/`P4`)**: Valid priors match clean rows ($\text{ratio} \approx 1.0$, $\Delta \mathcal{L}_{\text{val}} \le 0$) $\implies$ **valid-prior destruction stays `<= 5%`**!

---

## 4. Core Design Pillar 3 — True Hegelian Aufhebung Tree + UCB Certified Closure (Solving `E11`, Scarce-Shot Trade-Off, & `E12` False Closures)

### 4.1 Non-Destructive Aufhebung (Generalized Parent + Preserved Limiting-Case Child)
When a living-tree concept $C_{\mathrm{low}}$ (validated on low-field region $S_{\mathrm{low}}$) encounters high-field evidence requiring generalization to $C_{\mathrm{high}}$:
- **Preserve $C_{\mathrm{low}}$ as an explicit limiting-case child node** (`parent_concept_id = C_high`, `node_role = "limiting_case_child"`, `validity_envelope = empirical_quantile_box(S_low)`), rather than superseding/deactivating $C_{\mathrm{low}}$!
- In `_build_neutral_proposer_state` and `_try_cross_domain_transfer`, BOTH $C_{\mathrm{high}}$ AND $C_{\mathrm{low}}$ remain active candidates in the tree's scored pool!
- On a subsequent low-field scarce batch (`E11_A_lim_ancestor`, 4 rows), $C_{\mathrm{low}}$ has fewer free parameters (`k_free`) than $C_{\mathrm{high}}$ and matches the low-field region with strictly lower Kraft MDL $L_{\mathrm{pf}}$, so `U6_Tree` cleanly selects $C_{\mathrm{low}}$ without overfitting high-field terms — eliminating U5's `-0.05` `E11` regression and fixing the `P1` scarce-shot deficit!
- Meanwhile, on high-field siblings (`E04_A1_high_retro`), blanket propagation still propagates $C_{\mathrm{high}}$ (strictly as **prediction-only trial link** until direct target assessment — preserving U5's clean trial vs certified distinction and `0` Event-4 protected-B interference!).

### 4.2 UCB Holdout Certified-Closure Gate (Eliminating U5's `32/512` `E12` False Closures)
Across BOTH `U6TreeEngine` and `AdaptiveFlatEngine`, `certified_closure = True` is granted **ONLY** when:
1. All active branches are authorized (verified non-prior or assessed prior receipt with matching execution digest);
2. The domain has accumulated holdout assessment rows $n_{\text{val}} \ge \max(k_{\text{free}} + 2, 4)$ from direct observations of that domain;
3. The holdout assessment **one-sided 95% upper confidence bound on RMSE** satisfies:
   $$\widehat{\text{RMSE}}_{\text{val}} + t_{0.95, n_{\text{val}}-1} \cdot \widehat{\text{SE}}_{\text{RMSE, val}} \le \text{tol}, \qquad \widehat{\text{SE}}_{\text{RMSE, val}} = \frac{\text{sd}(r_{\text{val}}^2)}{2 \cdot \max(\widehat{\text{RMSE}}_{\text{val}}, 10^{-6}) \sqrt{n_{\text{val}}}}.$$
4. **No Blind Fast-Path Promotion**: `cache_reuse` and `incumbent_keep` NEVER flip `certified_closure` from `False` to `True` unless condition (3) is re-verified on the domain's holdout assessment partition!

---

## 5. Dual-Track Benchmark Design (Track A Factorial + Track B Out-of-Generator Physics)

### 5.1 Track A — Primary Preregistered Compositional Continual Benchmark (`u6dev` $n=16$, `u6conf` $n=32$)
- **14-Event Continual Stream per Lineage** (extending U5's 12-event structure with **2 genuine cold-start scarce-shot events** where NO abundant source of that mechanism family has appeared yet in the stream):
  1. `E01_A1_source_low`: Abundant ($n=24$) low-field source domain $A_1$ (Tier-1/Tier-2 limiting law).
  2. `E02_C1_cold_scarce`: **NEW** — Scarce ($n=5$) cold-start domain $C_1$ from a **deep Tier-2/Tier-3 compositional law** NOT yet observed anywhere in the stream (tests genuine cold-start prior utility without internal source leakage!).
  3. `E03_A2_scarce_low`: Scarce ($n=4$) sibling of $A_1$ (tests internal + prior transfer).
  4. `E04_B1_protected`: Abundant ($n=20$) unrelated protected domain $B_1$ (tests zero noninterference).
  5. `E05_A1_high_retro`: Abundant ($n=24$) high-field regime on $A_1$ forcing **Aufhebung** ($A_1$ generalizes from low-field to deep high-field law; triggers sibling consolidation probe on $A_2$ AND preserves $C_{\mathrm{low}}$ as limiting-case child!).
  6. `E06_A_exc_local`: Abundant ($n=24$) domain with a localized regional exception (tests scoped branch carving).
  7. `E07_C2_cold_scarce`: **NEW** — Second scarce ($n=5$) cold-start domain $C_2$ from another deep Tier-2/Tier-3 compositional law (covered by valid prior in `P1`/`P2`/`P4`, garbage in `P3`).
  8. `E08_A3_post_rev`: Scarce ($n=5$) post-revision domain following the sublated high-field law.
  9. `E09_N1_scarce`: Scarce ($n=4$) novel mechanism domain $N_1$ (targeted by **outdated false relation** in `P2`/`P4`, uncovered in `P1`).
  10. `E10_N1_abundant`: Abundant ($n=24$) observations of $N_1$ (tests Empirical-Bayes false-relation revocation + discovery of novel deep mechanism).
  11. `E11_D1_early`: Abundant ($n=20$) coupled drift domain $D_1$ early phase.
  12. `E12_D1_late`: Abundant ($n=24$) coupled drift domain $D_1$ late phase with regional regime shift.
  13. `E13_A_lim_ancestor`: Scarce ($n=4$) limiting-case ancestor domain $A_{\text{lim}}$ (directly tests non-destructive Aufhebung preservation of $C_{\mathrm{low}}$!).
  14. `E14_return_terminal`: Terminal multi-domain consolidation check ($A_1$, $B_1$, $C_1$ probes; tests zero false terminal closure!).
- **4 Stress Regimes**: `P1_ValidAbstractPrior`, `P2_OutdatedPartialPrior`, `P3_AdversarialGarbagePrior`, `P4_PairedContamination` (identical latent worlds to `P2` + 12% heavy-tail outliers on abundant passive batches).
- **4 Primary Arms** (`2×2` factorial for frozen gates): `U6_Tree_WithPrior`, `AdaptiveFlat_WithPrior`, `U6_Tree_NoPrior`, `AdaptiveFlat_NoPrior`.
- **5th Diagnostic Arm (Explicitly Answering `6 Pro` Max's Round 8 Critique)**: `AdaptiveFlat_WithPrior_MatchedRevision` — an `AdaptiveFlat_WithPrior` baseline upgraded with unstructured flat-archive retroactive re-checking across previously seen domains (matched revision budget, NO tree blanket / NO ancestor-limiting-case Aufhebung hierarchy). Reported as a dedicated secondary diagnostic comparison!

### 5.2 Track B — Out-of-Generator Canonical Physics Correspondence Suite (`u6real`, $n = 16$ Multi-Domain Lineages)
- **ZERO shared world-generator code with Track A!** Built from 6 canonical textbook physical-law correspondence hierarchies (each sampled with physical parameter variations, measurement noise, and dimensionless scaling):
  1. **Mechanics**: Linear Hooke $\to$ Duffing anharmonic oscillator ($k x + \alpha x^3 - \gamma \dot{x}$);
  2. **Thermodynamics**: Ideal gas $\to$ van der Waals non-ideal pressure;
  3. **Relativity**: Newtonian kinetic energy $\frac{1}{2} m v^2 \to$ Relativistic $(\gamma(v) - 1) m c^2$;
  4. **Biochemistry**: Linear enzyme kinetics $\to$ Michaelis-Menten with competitive inhibition $\frac{V x_0}{K(1 + x_1/K_i) + x_0}$;
  5. **Radiative Heat Transfer**: Newton linear cooling $\to$ Stefan-Boltzmann radiative + convective coupling $a (T^4 - T_0^4) + b (T - T_0)$;
  6. **Chemical Kinetics / Population**: Exponential growth/decay $\to$ Arrhenius-modulated logistic saturation.
- Evaluates the **EXACT SAME frozen U6 engine** (zero domain-specific code or tuning!) across `P1` (valid textbook correspondence prior), `P2` (partially outdated analogy), and `P3` (mismatched cross-domain garbage prior), proving out-of-generator scientific generality!

---

## 6. Preregistered Frozen Gate Definitions (`u6conf`, $n = 32$ Paired Lineages)

Statistical unit: **$n = 32$ paired lineages** (two-sided 95% paired-t LCB convention, `t_crit_95 = 2.039513`). Separate declared Holm-Bonferroni families for (a) 8 standalone contrasts and (b) 4-regime interaction $\Gamma$.

| Gate | Exact Preregistered Pass Criterion (`u6conf`, $n = 32$) |
|---|---|
| **`G0`** | `14/14` deterministic G0 checks PASS (including `#14: |\mathcal{H}| >= 150, B_solve = 36, NoPrior Tier-1 utility >= 0.92`) AND `0/512` engine contract errors. |
| **`G1` (`P1`)** | `LCB_95(delta_prior_overall) > 0` AND `mean(delta_prior_overall) >= +0.025`; `LCB_95(delta_arch_overall) > 0` AND `mean(delta_arch_overall) >= +0.020`; AND `mean(delta_arch_scarce) >= -0.005` (no major scarce-shot regression). |
| **`G2` (`P2`)** | `LCB_95(delta_prior_overall) > 0`; `LCB_95(delta_arch_overall) > 0`; `LCB_95(delta_arch_event5_sibling) > 0`; `sibling_b_noninterference_violations == 0`; `false_relation_revocation_rate >= 0.90`; `valid_prior_destruction_rate <= 0.05`. |
| **`G3` (`P3`)** | Non-inferiority `LCB_95(delta_cum_vs_tree_noprior) > -0.01`; bounded overhead `solves_ratio <= 1.15x` AND `evals_ratio <= 1.15x`. |
| **`G4` (`P4`)** | `LCB_95(delta_prior_p4) > 0` AND `LCB_95(delta_arch_p4) > 0`; `false_relation_revocation_rate_p4 >= 0.85`; `valid_prior_destruction_rate_p4 <= 0.05`; global `incorrect_closure_affected_runs / 512 <= 0.01` (`<= 5 / 512`). |

---

## 7. Explicit Questions for Tier-2 ChatGPT Web `6 Pro` Max Round-1 Blueprint Stress-Test

Before writing any U6 production code, please audit `U6_FROZEN_SPEC_v1` adversarially as a skeptical NeurIPS/ICML/TMLR Area Chair:
1. **Anti-Cheating Audit of $|\mathcal{H}| \gg B$**: Is our Tier-1/Tier-2/Tier-3 compositional grammar ($|\mathcal{H}| \approx 170$ vs $B_{\text{solve}} = 36$, where `NoPrior` uses fast public-only screening + Tier-1 + greedy residual expansion, and `WithPrior` reserves a bounded $\le 10$-solve prior-probe share) **100% fair and non-rigged**, OR could a hostile reviewer accuse us of artificially crippling `NoPrior`? Suggest any tightening needed!
2. **Empirical-Bayes Revocation Math (Pillar 2)**: Audit our three-condition Huber-NLL + holdout-assessment + relative-scale ($\rho_{\text{rev}} = 1.50$, $\tau_{\text{BF}} = \log_2(100)$) revocation rule for edge cases (high-noise clean batches, 12% heavy-tail contamination, nearly collinear valid priors, overfitting).
3. **Aufhebung Limiting-Case Child & Matched-Revision Flat Control (Pillar 3)**: Is retaining $C_{\mathrm{low}}$ as a limiting-case child node cleanly distinct from `AdaptiveFlat_WithPrior` and `AdaptiveFlat_WithPrior_MatchedRevision`, and is our UCB certified-closure condition mathematically sound for eliminating `E12`-style false closures without suppressing legitimate certification?
4. **Track B (`u6real` Physics Correspondence Suite) & Gate Calibrations**: Are the 6 canonical textbook physics hierarchies genuinely out-of-generator and representable without leaking formulas, and are all `G0–G4` criteria clean, non-circular, and free of statistical traps?
5. Please return your concrete **P0 / P1 / P2** blueprint findings so we can freeze `U6_FROZEN_SPEC_v2` cleanly before starting implementation.
