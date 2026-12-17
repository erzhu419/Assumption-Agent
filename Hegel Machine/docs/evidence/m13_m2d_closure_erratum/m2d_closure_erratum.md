# M2d Final Code-Stage Closure Erratum & Reporting Reconciliation (`Z1–Z3`)

**Purpose**: Reporting-only closure erratum issued after independent external audit (`reviews/20261217_m13_m2d_final_closure_gpt63_astra_pro_review.md`) and full local read-only private-archive verification (`archive_check.py`). All frozen code at experimental revision `9dd4abbd915fa5982e4fbc2d527686329323bbd0`, the immutable Track A archive (`ee481ba7289d51e548ae103a0466f01567b0ffac`), and the original Track A / Track B reports are preserved byte-for-byte unchanged.

---

## 1. Machine-Readable Final Gate Disposition

The M2d runner leaves `passed: null` for Gates 2 and 3 when integrity checks pass and no statistical pass thresholds are supplied. This erratum explicitly separates **execution integrity** from **scientific qualification** (canonical machine-readable record in `final_gate_disposition.yaml` / `final_gate_disposition.json`):

```yaml
implementation_frozen: true
experimental_revision: 9dd4abbd915fa5982e4fbc2d527686329323bbd0
predecessor_track_a_git_head: ee481ba7289d51e548ae103a0466f01567b0ffac
predecessor_track_a_receipts_sha256: 47904cdf3854b3093cbb29b88659b9c1e60970e05ce389170581c9df28474e52
predecessor_track_a_summary_sha256: e9f9fdf8be91e88ac1c2904ab83764ab62775abda78b8e9b54d2f06643586718

gate_1_engineering: PASS
gate_2_integrity: PASS
gate_2_scientific: NOT_MET
gate_3_integrity: PASS
gate_3_flagship_scaling: NOT_MET

live_scaling_108: NO_GO
additional_live_calls: 0

z1_immutable_inventory: PASS
z2_archive_regression: PASS
z3_closure_erratum: PASS

code_stage_complete: true
paper_writing_relay: GO
```

---

## 2. `Z1` & `Z2` Verification Results (Zero Live Calls)

### 2.1 `Z1` — Immutable Archive & Redacted Public Inventory
- **Immutable v2 Track A archive** (`docs/evidence/m13_m2d_live_qualification/`): `295` files intact (`3.2 MB`); ordered receipt digest (`47904cdf3854b3093cbb29b88659b9c1e60970e05ce389170581c9df28474e52`) and pinned Track A summary digest (`e9f9fdf8be91e88ac1c2904ab83764ab62775abda78b8e9b54d2f06643586718`) independently re-verified against disk.
- **Completed v2 Track B archive** (`docs/evidence/m13_m2d_live_qualification_v2_track_b/`): `614` files (`305` `.reserved` + `305` `.json` receipts + `manifest.json` + report/summary/timing) hashed in `SHA256_INVENTORY.json` & `SHA256_INVENTORY.txt`.
- **Account-redacted public audit bundle**: `m2d_final_audit_bundle_redacted.json` replaces provider account identifiers with deterministic pseudonyms (`acct_01..acct_03`) without altering any scientific field, and passes `verify.py` with exit code `0`. Private originals remain untouched on disk.
- **Cumulative live call accounting**: `449 / 528` active v2 qualification CLI reservations (`144` Track A + `288` Track B initial + `17` Track B revisions; `425` completed turns, `37` transport retries, `24` incomplete-usage records, `0` extra turns) + `218` archived historical pre-v2 development reservations (`2 + 72 + 144`) = **`667` cumulative historical reservations** (`$0` additional calls after freeze).

### 2.2 `Z2` — Complete Local Private-Archive Regression (`archive_check.py`)
Executed unmodified `archive_check.py` (using a transient copy of the audit bundle with only the derived helper key `forced_acceptance_count` stripped after asserting `== 164`) directly against the private Track A archive, full 4,080-row sealed replay summary, and private Track B journal (`archive_check_output.txt`, exit code `0`, `49 s`):

| Audit Check | Track A (Private Archive) | Track B (Private Journal) | Verdict |
|---|---:|---:|---|
| Reconciled ledger rows (all non-timing fields within `1e-10`) | `4,080 / 4,080` | `480 / 480` | **PASS** |
| Forced-acceptance interventions reconciled | `164 / 164` | — | **PASS** |
| Receipt `.reserved`/`.json` + SHA-256 prompt verification (incl. all 17 revision prompts) | `144 / 144` (`144` first-pass valid) | `305 / 305` (`280` first-pass valid) | **PASS** |
| `successful_installation == bool(valid_installations)` discrepancies | **`0`** | **`0`** | **PASS** |
| Certified deployments (`invalid` / `in-interval` / `blocked_current`) | `58,550` (`0 / 0 / 0`) | `7,544` (`0 / 0 / 0`) | **PASS** |
| `gain_outside` / `true_gain_disagreement` (all strictly outside CI) | `2,834` / `524` | `334` / `54` | **PASS** |
| **`P1-MATH-01` Near-tie planner screen (incl. hypothetical offers)** | **`{}` (0 flagged)** | **`{}` (0 flagged)** | **PASS** |
| **`P1-MATH-02` Exact-reversal diagnostic false-credit exposure** | — | **`0 / 17` had `exact_reversal_installed=True`** | **PASS** |

This confirms that neither of the two synthetic mathematical edge cases (`P1-MATH-01` $10^{-12}$ numerical certification tolerance vs ideal polynomial planner partition; `P1-MATH-02` midpoint reversal test missing an isolated winning tangency) affected any archived live contract or credited any false reversal in the frozen experimental dataset. Both remain documented as theoretical/implementation edge cases for future versions.

---

## 3. Mandatory Reporting Corrections (Superseding Working-Dossier Phrasing)

All manuscript drafting (`paper-writing-relay`) MUST apply these exact corrections and definitions:

1. **Astra Track B Timeout Interpretation (No Causal Outage Claim)**:
   - Keep all `24` roots as the headline Track B Astra contrast (`ΔG = -0.29444/root`, 95% CI `[-0.82341, +0.23452]`, `W/T/L = 9/3/12`).
   - Among the `7` equal-failure-count roots, `2` (`root_05`, `root_12`) failed on *different* families; restricting to **identical failed-family masks** yields `n = 5` (`ΔG = +0.04533/root`, 95% CI `[-0.37149, +0.46216]`), and `both_0_timeouts` yields `n = 4` (`ΔG = +0.05667/root`, 95% CI `[-0.55838, +0.67171]`).
   - Because initial jobs were dispatched in fixed owner order rather than randomized across arms, differential provider availability (`9` failures on `G_11` vs `15` on `LAP`) leaves the failure-free Astra treatment effect **unidentified**. Retain `safe_default`'s read-cost savings purely as a descriptive mechanism.
2. **Track B Recovery Lag (`L_12` Common-Horizon Sensitivity)**:
   - Conditional recovery lag (`2.875 vs 4.000` rounds on Sol; `3.286 vs 4.500` on Astra) is conditioned on successful recovery, where `G_11` recovered on fewer hidden roots (`8/18 vs 9/18` Sol; `7/18 vs 10/18` Astra).
   - Across common successful roots (`8` Sol, `7` Astra), mean lag difference is `-0.250` (Sol) and `+0.286` (Astra). Under the common 12-round follow-up metric $L_{12} = \frac{1}{18}\sum_{i=1}^{18}\min(\tau_i, 12)$ (unrecovered $= 12$), Sol is nearly tied (`7.944 vs 8.000`) and Astra favors LAP (`8.611 vs 7.833`).
   - Report recovery probability, conditional lag, and $L_{12}$ together; **do NOT claim faster recovery**.
3. **Track B Sol Utility Noninferiority & Root 07**:
   - Sol's paired cost reduction is credible: `ΔC = -0.16167/root`, 95% CI `[-0.30434, -0.01900]`, with `ΔG = +0.03319/root`, 95% CI `[-0.39407, +0.46046]`, `W/T/L = 16/5/3`.
   - Although point estimate `ΔU/T = -0.00357` exceeds `-0.005`, the paired 95% CI extends to `-0.01651` (`[-0.59419, +0.33725]/root`), so **statistical noninferiority is NOT established**.
   - Negative `ΔU` on Sol occurred on roots `06, 07, 10, 14` (`07` and `10` dominate). On `root_07`, LAP's revision suffix utility tied the incumbent at `5.25`; drop the unsupported "accidental REFIT rescue" explanation.
4. **Track B Revision Utility vs Structural Reversal**:
   - All `17/17` paid revisions were admitted and installed with positive remaining exposure: **`11` strictly improved recorded suffix utility, `6` tied the incumbent, `0` reduced suffix utility (`+10.05` aggregate suffix utility gain)**, while `0/17` (including `0/5` labeled `INVERT_MAP`) passed `exact_reversal_installed`. Treat `INVERT_MAP`/`REFIT` strictly as typed proposal labels, not certified semantic transformations.
5. **Track A EVSI Intervention Concentration & Ridge Break-Even Tariff**:
   - All `164` prefix-matched single-diagnostic interventions had `ΔU_forced = 0`, `ΔC_forced = +0.06`, `ΔG_forced = -0.06` across `15` distinct roots. However, `120/164` (`30/37` primary) had **no remaining direct visit**, and only `4` primary events (all on `root_21`, `t = 29, 30` across both backbones) had remaining fault-affected exposure.
   - `F_01_inc_margin_scope_veto` captures `84.2%` (Sol) and `77.8%` (Astra) of `G_11 - F_01_inc_margin`, while EVSI avoids `3` (Sol) and `4` (Astra) additional diagnostic pairs (`+0.180` / `+0.240`, `ΔU = 0`). Do not sum individual intervention effects as a joint policy estimate.
   - Fixed-trajectory repricing vs zero-model-cost `PublicRidge_G11` gives $G_{\mathrm{Astra}}(p) - G_{\mathrm{Ridge}} = 9.2633 - 72p$ (break-even tariff **`p* ≈ 0.12866`**) and $G_{\mathrm{Sol}}(p) - G_{\mathrm{Ridge}} = -3.2333 - 72p$ (Ridge leads at all $p \ge 0$).
6. **Theorem C (M2c) Comparator Sensitivity, Degeneracy & Runtime**:
   - Report the independent post-hoc flat controls alongside coarse invalidation across the 12 intermediate-budget cells (`b ∈ {8,12,16,24}`): graph margin beats coarse `12/12`, whereas flat FIFO with the same unsigned margin bound leads on mean payoff in `8/12` (1 tie) and flat FIFO with exact signed quadratic updates leads in `12/12` on that quadratic benchmark. Therefore foreground **margin-based decision renewal** ($m_{aj}(\theta) > \rho_{aj} + B'_{aj}$, single-update break-even $p > c_s/c_r = 0.25$) rather than graph-vs-flat storage superiority.
   - State `46.7%` fewer charged verification ops (`53.3%` of coarse) together with `4.61×` CPU / `4.51×` wall time, note `59,902` avoided rebuilds aggregates all 21 budget–size cells, disclose `I_HV_inc` degeneracy (`H_10_dep == F_00_inc_dep`), and disclose the `965` posterior-sign-correct query instances with `|g| <= 2B` lacking strict uncertainty-robust margins.
7. **M2c Clean Generalization & M2b External Validation**:
   - Report both M2c 300-root clean development cohorts: archived `0/300` (one-sided 95% upper `0.994%`) and independent-seed audit `1/300` for EVSI (`0/300` for M4) -> low observed incidence, not absolute immunity.
   - Report M2b B1-3A primarily via matched-blend selective routing vs always-fallback (`0.9713 vs 1.0399` mean NRMSE, `46 vs 56` composites, `3.6506 vs 3.5931` CVaR90, `8.4357 vs 8.3729` worst NRMSE).
   - Call M2b B1-3B a *prospective acquisition protocol evaluated on retrospective data* (`ΔG = +0.00453`, 95% CI `[-0.02320, +0.03226]` vs Fixed-1 at tariff `0.030`; `3` paths at `0.030`, `25` paths at `0.005`; `13`-engine disjoint subset ties Fixed-1; `F_01_inc == G_11`).
8. **Standardized Manuscript Terminology**:
   - Replace `stale_regret_U` -> **announcement utility gap**.
   - Replace `Oracle_NoModel_Numerical` -> **model-informed numerical reference**.
   - Replace `unaffected_retention` -> **nominal unaffected-binding retention**.
   - Replace "zero clean false alarms" -> **zero recorded clean repairs** (disclosing `22` Sol / `23` Astra diagnostic pairs across 24 clean forks: `6` primary + `18` replay shadows).
   - Replace "zero model mismatches" -> **zero observed model-binding discrepancies** (`cli_model_bound=True` on all `449` receipts; `returned_model=null`).
   - Note that Track B EVSI already subtracts the conditional proxy $0.20\,\pi_{\text{decision change}}$ when persistent evidence and an unused revision slot exist (still heuristic since proxy $\neq$ eventual useful admissible revision probability).
   - Explicitly distinguish the `4,560` trajectory rows (`3,600` Track A shared-proposal + `480` Track A numerical controls + `480` Track B independent/shadow rows) as sharing `24` world roots, not `4,560` independent live experiments.

---

## 4. Pinned Paper Blueprint & Claims-Evidence Matrix (Handoff to `paper-writing-relay`)

- **Recommended Title**: *Hegel Machine 2D: Maintaining Decision Validity Under Revisable Evidence and Bounded Verification*
- **Central Thesis**: Formulate adaptive reasoning as maintaining linked observation, decoding, and decision contracts under revisable evidence and bounded verification — characterizing five sharp theoretical and empirical boundaries: (1) measurement transport ($3r^2$ & misspecification $b_X^2$), (2) decision renewal ($m_{aj} > \rho_{aj} + B'_{aj}$ & $p > c_s/c_r$), (3) proactive maintenance (simultaneous overlapping vs single-query demand), (4) value-guided diagnostic acquisition (remaining exposure & horizon), and (5) LLM contract synthesis (proposal tariff break-even $p^* \approx 0.129$).
- **Pinned Claims (`C1–C6`)**:
  - **C1 (Foundation)**: Extended formalism admits a V1-compatible passive specialization ($\Pi(T_{2D}(s,o)) = T_1(\Pi(s),o)$) with tested execution parity.
  - **C2 (Main Theorem — Theorem B)**: Equal-budget crossed calibration achieves exact variance ratio $3r^2$ ($r = s_T/s_X < 1/\sqrt{3}$) and MSE condition $b_X^2 < \sigma^2/s_T^2 - 3\sigma^2/s_X^2$.
  - **C3 (Central Contribution — Theorem C)**: Margin-based renewal preserves valid decisions and cuts reconstructions under overlapping dependencies and bounded verification (strictly against coarse rebuilding; comparator-sensitive vs unsigned/signed flat FIFO).
  - **C4 (Main Empirical Contribution)**: Targeted repair and value-guided diagnostics reduce unnecessary interventions and preserve nominal unaffected bindings, with explicit detection/recovery tradeoffs.
  - **C5 (Live Qualification)**: Typed contracts and guarded live revisions (`17/17` installed, `11` positive suffix utility, `0` degradation, `0` recorded in-interval disagreements across `66,094` certified deployments) are executable with live LLMs under audited resource constraints, with inconclusive comparative efficacy and a quantified Ridge break-even boundary.
  - **C6 (External Validation)**: Real-science M2b experiments characterize selective routing vs matched fallback and prospective sensor acquisition boundaries under documented overlap and estimator assumptions.
- **Main-Paper Figures & Tables**: `Figure 1` (Contract/Revision Architecture), `Table 1` (Assumptions/Rights/Tariffs/Criteria), `Figure 2` (Theorem B $3r^2$ & misspecification), `Figure 3` (Theorem C frontier incl. coarse, unsigned flat, signed flat, graph renewal), `Table 2` (Theorem C utility, rebuilds, charged ops, CPU/wall time), `Figure 4` (Hidden-fault recovery, missed recovery, clean repairs, diagnostic abstention), `Table 3` (Track A mechanism controls incl. scope veto, flat EVSI, current-only, public Ridge), `Table 4` (Track B all-root paired inference, $L_{12}$, revision outcomes, timeout sensitivity), `Table 5` (M2b matched fallback & FD003 prospective boundaries).
- **Forbidden-Claims Guardrails (12 Mandatory Rules)**: Follow Section 11 of `reviews/20261217_m13_m2d_final_closure_gpt63_astra_pro_review.md` verbatim — zero claims of universal graph superiority, universal Theorem C Pareto dominance, independent $I_{HV}$ synergy proof, general EVSI optimality, universal rational missed detection, exact mechanism recovery by live revisions, faster recovery on Track B, zero clean false alarms, proven provider-outage causation for Astra, unconditional accuracy from zero in-interval errors, runtime acceleration from op savings, or broad real-world superiority from M2b.
