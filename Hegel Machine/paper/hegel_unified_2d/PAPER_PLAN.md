# Unified Paper Plan: The Hegel Machine (Two-Axis arXiv Monograph / JMLR–JAIR Flagship)

**Title**: *The Hegel Machine: Epistemic Recursive Self-Improvement Where the History of Assumptions Is the Theory Itself*  
**Authors**: Yifan Zhang$^{1}$, Liang Zheng$^{1}$, Haoming Li$^{2}$, Qifan Zhang$^{3}$  
**Affiliations**: $^{1}$Central South University · $^{2}$Shanghai Jiao Tong University · $^{3}$Monash University Malaysia  
**Manuscript Directory**: `Hegel Machine/paper/hegel_unified_2d/` *(Frozen V1 `paper/hegel_u4_arxiv/` remains at 0 bytes diff!)*  
**Target Length**: ~24–28 pages main text + structured Appendices (~26–30 pages), inheriting V1's clean single-column arXiv/JMLR editorial typography.

---

## 1. One-Sentence Contribution Test (Falsifiable Unified Spine)

> Extending a living, versioned theory graph ($\mathcal{H}_t$) with executable observation, decoding, and decision contracts ($\mathcal{H}_t^{2\mathrm{D}}$) unites horizontal *Aufhebung* of scientific laws with vertical decision preservation under revisable evidence and bounded verification—delivering verified continual discovery gains on passive regimes, closing real-science extrapolation blowups on the same frozen lineages, and characterizing five exact theoretical and economic boundaries where structured maintenance outperforms or matches simpler incremental and numerical alternatives.

---

## 2. Unified Claims–Evidence Matrix (100% Grounded in Frozen Ledgers; Zero Drift)

### Part I — Horizontal Axis Claims (Frozen V1 `hegel_u4_arxiv` Ledgers: 474 Live Runs + 256-Ep Scale Test)
| ID | Claim | Exact Frozen Ledger Source | Key Verified Numbers |
| :-: | :--- | :--- | :--- |
| **H1** | **Frontier Continual Discovery & Call Amortization** | `u4_conf_stage1_gpt62_astra_ultra_n16_20261203_v2`, `u4_conf_stage2_gpt62_sol_high_n24_20261203` | `GPT-6.2-Sol` ($N=24$): `0.8526` vs. Flat Archive `0.8168` ($+3.58$ pp, $p=0.00390$, `-43.0%` calls), Self-Refine `0.8160` ($+3.66$ pp, $p=9.63\times 10^{-4}$), Bare Prefix `0.6845` ($+16.81$ pp). `GPT-6.2-Astra` ($N=16$): `0.8671` vs. Flat Archive `0.8512` ($+1.59$ pp, $p=0.0833$, `-45.0%` calls, `54.2%` 0-call closure). |
| **H2** | **Paired $2\times 2$ Mechanism Ablation ($\mathcal{H}_t$ vs. $\pi_t$)** | `u4_conf_stage2_gpt62_sol_high_n24_20261203` | Living graph $\mathcal{H}_t$: `+24.16` pp over Local+Policy (`0.8526` vs. `0.6110`, $24/24$ wins, $p=1.19\times 10^{-7}$). Outer policy $\pi_t$: `+1.44` pp ($p=0.169$, n.s.); $I_U = +0.0082$ ($p=0.178$, n.s.). |
| **H3** | **Blanket Isolation, Retroactive Relift, Few-Shot Transfer & Sublinear Scaling** | `u4_conf_*`, `u4_zero_token_scale_and_causal_20261203` | Family B forgetting `4.3×` lower (`0.0076` vs. `0.0326` Archive); retro-relift `0.1222` vs. `0.0000`; 4-shot transfer `11.9×`–`80.6×` higher (`+13.5` to `+26.9` pp); bad-prior recovery `0.970`–`0.982` at $n=16$; blanket reverification fraction $0.236$–$0.276$ live ($0.640$ at 256 episodes). |
| **H4** | **Four-Tier Scaling Crossover & Passive Real-World Discovery (with Exposed Extrapolation Tail)** | `u4_conf_stage1_*`, `u5_external_real_science_*`, `u5_stage_f4_*` | Universal bare-prefix rescue (`+10.5` to `+19.5` pp) & Archive token savings (`0.72×`–`0.97×`); capability crossover on weaker models (`Luna -5.77` pp, `Terra -2.19` pp). On 90 passive real-world runs: `3.3×` lower unseen Yacht wave-drag error & lowest aggregate token cost (`65%` smaller peak prompts), while exposing severe high-regime extrapolation tails (`CVaR90 = 47.73`, `R² = -150 / -1625`). |

### Part II — Vertical Axis Claims (Frozen `9dd4abbd9` / `21613ce22` Ledgers: M2b + M2c + M2d)
| ID | Claim (Tightened per `6.3 Astra Pro` Closure Audit) | Exact Frozen Ledger Source | Key Verified Numbers & Mandatory Scope Qualification |
| :-: | :--- | :--- | :--- |
| **V1** | **Exact Passive V1 Compatibility (Invariant 1A)** | `tests/test_m13_stage0_falsification.py`, `tests/test_m13_m2d_qualification.py` | $\Pi(T_{2\mathrm{D}}(s,o)) = T_1(\Pi(s), o)$ verified across `12/12` deterministic falsification controls + `191/191` frozen V1 tests (`0` regressions). Distinct evaluation harnesses from Part I kept strictly separated. |
| **V2** | **Crossed Calibration Precision & Bias Boundary (Theorem 1 / B)** | `docs/evidence/m13_m2a_zero_llm_sweeps/m2a_zero_llm_sweep_summary.json` | Exact equal-budget variance ratio $3r^2$ ($r = s_T/s_X$; strict precision gain for $r < 1/\sqrt{3} \approx 0.577$) and misspecification MSE boundary $b_X^2 < \sigma^2/s_T^2 - 3\sigma^2/s_X^2$. Verified across 5 span ratios (`36` streams/ratio; exact GLS ratios `3.000, 1.6875, 1.0092, 0.750, 0.1875`; online $\Delta J_{\mathrm{net}}/T > 0$ at `5/5` ratios vs. Local Flat, all 95% CIs include `0`; `36/36` wins vs. Passive Flat/Horizontal). |
| **V3** | **Margin-Based Decision Preservation Under Bounded Verification (Theorem 2 / C — Central Vertical Mechanism)** | `docs/evidence/m13_m2a_zero_llm_sweeps/m2a_zero_llm_sweep_summary.json` + independent post-hoc flat replay | Sufficient renewal condition $m_{aj}(\theta) > \rho_{aj} + B'_{aj}$ and single-update break-even $\eta_{\mathrm{ren}} > c_{\mathrm{chk}}/c_{\mathrm{reb}} = 0.25$. Across `12` intermediate-budget cells (`M ∈ {16,32,64}`, `b ∈ {8,12,16,24}`): `12/12` wins vs. Coarse Flat (`59,902` fewer rebuilds across all 21 cells, `46.7%` fewer charged ops, `0` certified sign errors vs. `21,220` flips / `894.07` loss for unchecked stale control). **Disclosed sensitivities**: `4.61×` CPU / `4.51×` wall time; post-hoc Flat FIFO + unsigned margin leads `8/12` (1 tie) and exact signed quadratic Flat FIFO leads `12/12`; `I_HV` degenerates (`H_10 == F_00`); `965` posterior-sign-correct instances have $|g| \le 2B$. |
| **V4** | **Selective Targeted Repair & Value-Guided Diagnostic Abstention** | `docs/evidence/m13_m2a_unannounced_faults/m2a_unannounced_fault_summary.json`, `m13_m2d_closure_erratum/` | Coupled hidden faults: EVSI selective repair reaches `1953.44` vs. Unmonitored `1822.35` & Full-Reset `1921.58` (`100%` nominal unaffected-binding retention vs. `0%` Full-Reset; low clean false installs: `0/300` archived [95% upper `0.994%`] + `1/300` independent audit cohort). Shared-proposal qualification: `164/164` prefix-matched forced-acceptance single-diagnostic interventions increased cost (`+0.06`) with `0` utility gain (`120/164` had no remaining direct visit; Horizon-Vetoed Flat recovers `84.2%` / `77.8%` of margin gain while EVSI avoids `3` / `4` additional pairs). |
| **V5** | **End-to-End Live LLM Contract Qualification & Break-Even Boundary** | `docs/evidence/m13_m2d_closure_erratum/m2d_final_audit_bundle_redacted.json` + `archive_check_output.txt` | `449/528` active reservations (`144` shared + `305` independent; `667` cumulative historical), `0` leaks, `0` observed model-binding discrepancies, `0` invalid deployments, `0` in-interval disagreements across `66,094` certified deployments (`93–94%` empirical gain coverage; `5–8` true-gain disagreements outside CI per primary arm), `0` `P1-MATH-01` near-tie flags. All `17/17` live revisions installed (`11` improved suffix utility, `6` tied, `0` degraded, `+10.05` total; `0/17` exact structural reversals). Shared replay: `Hegel 2D == Matched Flat-EVSI == Current-Query-Only` (`40.5–40.6%` fewer ops for current-only); Astra beats matched-tariff Ridge (`+9.26`) with break-even LLM tariff $\lambda_{\mathrm{LLM}}^* \approx 0.12866$ vs. zero-tariff Ridge (Sol trails at all $\lambda_{\mathrm{LLM}} \ge 0$). Independent E2E: clean `Sol` `16/5/3` (`ΔK = -0.162/root` [95% CI `-0.304, -0.019`], `ΔJ_net = +0.033/root` [CI `-0.394, +0.460`], `0/24` clean repairs, `L_12 = 7.944 vs. 8.000`); `Astra` confounded by `24/144` provider capacity failures (`ΔJ_net = -0.294` all-24; `+0.045` on `n=5` identical-mask roots; `L_12 = 8.611 vs. 7.833`). |
| **V6** | **External Real-Science Extrapolation Guard & Prospective Sensing Boundary** | `docs/evidence/m13_m2b_real_science_guard/m2b_real_science_guard_summary.json` | Directly closes V1's 8-lineage tail failure (`418` probes): Matched-Blend Selective Guard cuts composites `63 -> 46` (`56` Always-Fallback) and mean NRMSE `5.41 -> 0.9713` (`1.0399` Always-Fallback), cutting `CVaR90` from `47.73 -> 3.6506` (`3.5931` Always-Fallback; `G1` `2.7626`), explicitly showing fallback provides most extreme-tail protection while selective routing improves mean error and composite incidence. On FD003 (prospective protocol evaluated on retrospective 50 engines, `29–37/50` historical overlap + `21`/`13` unseen subsets): ties/edges Fixed-1 at tariff `0.030` (`+0.00453`, 95% CI `[-0.02320, +0.03226]`, `3` paths; `25` paths at `0.005`), trails Fixed-1/2 at `0.005/0.015/0.060`, zero graph-vs-flat gap. |

---

## 3. Unified Section Blueprint (~26 Pages Main Text + Structured Appendices)

- **Page 1**: Title (`The Hegel Machine: Epistemic Recursive Self-Improvement Across Living Theory Graphs and Certified Decision Contracts`), 4 Verified Authors, Punchy Unified Abstract (200–240 words, 3–4 headline anchors across BOTH axes, zero clutter) + **Figure 1 (Unified Two-Axis Hero Diagram)** right below!
- **§1 Introduction and Intellectual Genesis (~3.0p)**: Newtonian sublation hook → *"remembering a law is not knowing where it remains valid"* → Five First-Principles Pillars (enriched with Vertical contract maintenance) → **Table 1 (Expanded Paradigm Comparison: Horizontal + Vertical axes)** → 4 crisp unified contribution bullets.
- **§2 Cognitive Motivation (~1.3p)**: Concise Griffiths et al. (2024) computational-level bridge + operational gaps beyond fixed-grammar Bayes (both horizontal archival limits/blanket screening and vertical active calibration/bounded revalidation).
- **§3 Unified Formal Framework: The Two-Axis Hegel Machine (~6.5p)**:
  - §3.1 Horizontal Living Theory Graph $\mathcal{H}_t$, MAP Pooling, and Generalized Wormholes (V1 Def. 1 + Eq. 1–4)
  - §3.2 Horizontal Revision: Branch vs. Reweight, Bit-Calibrated MDL, Schur Screening (**Proposition 1**), and Dynamic Revision Blanket (**Proposition 2**)
  - §3.3 Vertical Extension $\mathcal{H}_t^{2\mathrm{D}}$: Observation, Decoder, and Policy Contracts & Exact Passive Reduction (**Proposition 3 / Invariant 1A**)
  - §3.4 Crossed Calibration Transport (**Theorem 1 / B**: $3r^2$ & misspecification bias $b_X^2$) and Margin-Certified Decision Renewal (**Theorem 2 / C**: $m_{aj} > \rho_{aj} + B'_{aj}$ & break-even $\eta_{\mathrm{ren}} > c_{\mathrm{chk}}/c_{\mathrm{reb}}$)
  - §3.5 Value-Guided Diagnostics, Selective Repair, Extrapolation Guard, and Closed-Loop Two-Axis Algorithm (Algorithm 1 + concise worked trace)
- **§4 Evaluation Protocol and Equal-Power Controls (~2.5p)**: Clean delineation of **Evaluation Suite I (Horizontal Continual Discovery — 474 live runs + 256-ep scale test)** and **Evaluation Suite II (Vertical Contract Maintenance — Real-Science Guard, Calibration/Verification Frontier, Coupled Hidden Faults, and Live LLM Qualification)** with **Table 2 (Unified Comparator Rights, Tariffs & Correctness Criteria)**.
- **§5 Empirical Results Part I — Horizontal Theory Sublation (~5.0p)**:
  - §5.1 Frontier Continual Performance, Call Amortization & $2\times 2$ Ablation (V1 Figs 5, 7 + concise combined Table 3)
  - §5.2 Blanket Isolation, Retroactive Relift, Few-Shot Transfer & Four-Tier Scaling Crossover (V1 Figs 6, 8, 9)
  - §5.3 Passive Real-World Discovery and the High-Regime Extrapolation Bottleneck (V1 Figs 11–12; motivates Part II directly!)
- **§6 Empirical Results Part II — Vertical Contract Maintenance and Five Boundaries (~6.5p)**:
  - §6.1 Closing V1's Real-Science Extrapolation Tails and Prospective Sensing Limits (M2b: **Figure 10** + **Table 4** — matched fallback vs. selective routing on V1's exact 8 lineages + FD003 tariff curve)
  - §6.2 Crossed Calibration Phase Boundary and Bounded-Verification Renewal Frontier (M2c Theorems B & C: **Figure 11** + **Figure 12** + **Table 5** — including unsigned/signed flat FIFO controls and runtime overhead!)
  - §6.3 Unannounced Faults, Selective Repair, and Value-Guided Abstention (M2c + M2d shared-proposal controls: **Figure 13** + **Table 6** — scope veto, matched flat-EVSI, current-query-only, public Ridge break-even $\lambda_{\mathrm{LLM}}^* \approx 0.129$)
  - §6.4 End-to-End Live LLM Contract Qualification (**Table 7** — Sol clean `16/5/3` & cost savings, Astra all-root + timeout sensitivity, common-horizon $L_{12}$, `17/17` live revision suffix utility, 3-tier certification soundness)
- **§7 Synthesis: Five Boundaries of Structured Epistemic Maintenance, Related Work & Limitations (~2.5p)**:
  - Unified synthesis of the 5 theoretical/economic boundaries + cognitive-science mapping + thematic Related Work (Horizontal + Vertical 2024–2026 literature) + crisp, honest Limitations (including synthetic edge cases `P1-MATH-01/02` framed cleanly).
- **§8 Conclusion (~0.5p)**: Resonant echo unifying Horizontal sublation and Vertical decision validity.
- **Structured Appendices (A–F)**:
  - **App. A**: Complete Proofs of Propositions 1–3 and Theorems 1–2 (Horizontal + Vertical).
  - **App. B**: Extended Horizontal Robustness, Multi-Effort Calibration & Worked Live Anatomy (from V1 App. B + §5.6).
  - **App. C**: Complete Vertical Theorem B/C Tables, Post-Hoc Flat FIFO Controls & Clean Generalization Cohorts (`0/300` + `1/300`).
  - **App. D**: Complete Live Qualification Ledgers, 164 Forced-Acceptance Breakdown, Three-Tier Certificate Coverage & Cumulative Spend Disclosure (`449` active / `667` cumulative).
  - **App. E**: Complete Real-Science Guard Per-Suite Tables & FD003 Unseen Subset Audits (`n=21`, `n=13`).
  - **App. F**: Benchmark Mechanics, Verification Invariants & Reproducibility Summary (clean academic prose, zero OOD scars).

---

## 4. Pure-Vector Figure Plan (Reuse Proven V1 SVGs/PDFs + 5 Crisp New Data/Concept Vector Figures)

| Figure | Source / Channel | Content |
| :--- | :--- | :--- |
| **Fig. 1** *(New Unified Hero)* | Channel B (Custom Vector SVG→PDF) | **Two-Axis Hegel Machine Overview**: Horizontal Axis (Living Theory Graph $\mathcal{H}_t$: Concept Contracts, Wormholes, Limiting Cases, Blanket) $\perp$ Vertical Axis (Observation/Decoder/Policy Contracts, Margin Renewal, EVSI Diagnostics, Extrapolation Guard) + key amortization callout. |
| **Figs. 2–4** *(Reuse V1 Polished SVGs)* | Channel B (V1 `fig2`–`fig4`, light label sync if needed) | Branch-vs-Reweight Phase Plane, Dynamic Revision Blanket & Wormholes, Operational *Aufhebung* Loop. |
| **Figs. 5–9** *(Reuse V1 Verified Data PDFs)* | Channel A (V1 `fig5`–`fig9`, `fig11`–`fig12` condensed cleanly) | Horizontal CPDB trajectories, blanket isolation/few-shot transfer, $2\times 2$ ablation, 4-tier scaling crossover, 256-ep blanket scaling, passive real-world discovery. |
| **Fig. 10** *(New — M2b)* | Channel A (Python script reading `m2b_real_science_guard_summary.json` via relative path) | **(a)** V1 8-lineage tail rescue: Unguarded (`G0`) vs. Matched Always-Fallback vs. Matched Selective Guard (Mean NRMSE, CVaR90, Composites); **(b)** FD003 net payoff vs. sensor tariff ($0.005$–$0.060$) comparing Passive, AcquireAll, Fixed-1/2, and Adaptive. |
| **Fig. 11** *(New — Theorem 1 / B)* | Channel A (Python script reading `m2a_zero_llm_sweep_summary.json` via relative path) | **(a)** Analytical variance ratio $3r^2$ & empirical Crossed vs. Local MSE crossing at $r = 1/\sqrt{3} \approx 0.577$; **(b)** Misspecification phase boundary $b_X^2 < \sigma^2/s_T^2 - 3\sigma^2/s_X^2$. |
| **Fig. 12** *(New — Theorem 2 / C)* | Channel A (Python script reading `m2a_zero_llm_sweep_summary.json` + post-hoc flat replay via relative path) | Bounded-verification payoff & rebuild frontier across $b \in \{4..32,\infty\}$ for $M \in \{16,32,64\}$: Coarse Flat vs. No-Renewal Graph vs. Margin-Certified Hegel 2D vs. Unsigned/Signed Flat FIFO sensitivities + inset showing break-even $\eta_{\mathrm{ren}} > 0.25$ and charged-ops vs. wall-time trade-off. |
| **Fig. 13** *(New — M2c/M2d Mechanism & Ridge Boundary)* | Channel A (Python script reading `m2a_unannounced_fault_summary.json` + `m2d_final_audit_bundle_redacted.json` + `m2d_sealed_track_a_replay_summary.json` via relative path) | **(a)** Shared-proposal mechanism ladder (`Passive` → `Local Flat` → `Full-Reset` → `Crossed Flat` → `Margin Flat` → `Scope-Veto Flat` → `Hegel 2D == Matched Flat-EVSI == Current-Only`); **(b)** Fixed-trajectory LLM proposal tariff break-even curve ($\lambda_{\mathrm{LLM}}^* \approx 0.129$ vs. zero-cost Ridge) + 17 live Track B revision suffix-utility bar chart (`11` positive, `6` tied, `0` negative). |

---

## 5. Forbidden-Claims Checklist (12 Mandatory Referee Guardrails)
Every guardrail from `docs/evidence/m13_m2d_closure_erratum/m2d_closure_erratum.md` §4 is enforced verbatim across prose, captions, tables, and abstract.
