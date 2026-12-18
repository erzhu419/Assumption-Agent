# Community Distribution Profile — TMLR (`hegel_dq_tmlr`)

## 1. Anchor Set (2 Expert + 6 Offline Data Across 4 Fine-Grained Sub-Categories)

| Role | Sub-Category | Paper | Venue / Year |
|---|---|---|---|
| **Expert 1** | Cost-Sensitive AFA Evaluation | von Kleist, Zamanian, Shpitser, & Ahmidi — *Evaluation of Active Feature Acquisition Methods for Time-varying Feature Settings* | JMLR 2025 |
| **Expert 2** | Selective Prediction & Deferral Under Shift | Fang & Nalisnick — *Learning to Defer with an Uncertain Rejector via Conformal Prediction* | TMLR 2026 |
| **Offline 1** | Cost-Sensitive Deferral & Workloads | Alves et al. — *Cost-Sensitive Learning to Defer to Multiple Experts with Workload Constraints* | TMLR 2024 |
| **Offline 2** | Optimal Selective Classification Under Shift | Heng & Soh — *Know When to Abstain: Optimal Selective Classification with Likelihood Ratios* | TMLR 2026 |
| **Offline 3** | Non-Myopic / Decision-Focused AFA | Li & Oliva (2024) / Huang, Dinh, & Oliva (2025) — *Distribution Guided AFA* & *Information Templates*; Javdani et al. (ICML 2014); Gadgil, Covert, & Lee (ICLR 2024) | ICLR 2024 / arXiv 2024–2025 |
| **Offline 4** | Physical Testbeds & Preregistered Audits | Gamella, Peters, & Bühlmann — *Causal chambers as a real-world physical testbed for AI methodology* | Nature MI 2025 |
| **Offline 5** | Preregistered Negative-Result Audits on Physical Chambers | Bai — *Forecasting Associations, Not Interventions: A Preregistered Causal Audit of Covariate-Aware Time Series Foundation Models* | arXiv 2026 |
| **Offline 6** | Certified A Posteriori Bounds for Nonlinear Battery/PDE Models | O'Kane et al. (PCCP 2022); Zhang et al. (Nature Comms 2020); Certified Reduced-Basis / Trust-Region A Posteriori Error Literature (2024–2025) | PCCP / Nat. Comms / SIAM |

## 2. Canonical TMLR Community Backbone
- **Length & Rhythm**: Clean ~14–16 pages main body (respecting TMLR's soft ~12–16p sweet spot for crisp readability; full proofs, complete 24-cell tariff table, full comparator tables, and provenance diagnostics in self-contained Appendices).
- **Section Progression**:
  1. **Introduction** (1.5–2p): Immediate concrete finding up front (distinguishing explanation improvement, decision-loss reduction, and cost-adjusted net value; stating the preregistered primary failure right away alongside the focal secondary pass); 3–4 crisp falsifiable contributions.
  2. **Related Work** (1–1.5p): Thematic synthesis across (a) active feature acquisition & value of information, (b) selective prediction & cost-sensitive deferral, (c) physical testbeds & preregistered evaluation, and (d) certified reuse for nonlinear physical models.
  3. **Problem Formulation & Analytical Boundaries** (2.5–3p): Decision contract, common loss with deferral, expiry/scope, Proposition 1 (shared-reference amortization boundary $\rho < S$ vs. myopic $\rho < M$), Proposition 2 (fixed-horizon consequential diagnostic value $B(Z)$ after an initially correct action), Proposition 3 (static-comparison accounting identity $\Gamma = \min\{\mathbb{E}[A(D-c)], \mathbb{E}[(1-A)(c-D)]\}$), and certified curvature-bounded reuse (Proposition 4).
  4. **Controlled Validation, Verification-Cost Barrier & Computational Reuse** (3p): Exact DP/boundary checks (`3,060` + `54` + `36`), physical `PyBaMM` witness pairs, 10-arm controlled benchmark (honestly preserving equal-information joint-Bayes parity and Twin scoreboard), structural proposal verification-cost barrier ($q^*=1.1043$, $NB_{\rm free,perfect}=-0.04728$), upstream nonlinear solve avoidance (`4,124` forced shadows, dense vs. sparse lazy crossover, indexed-clone parity), and chronological battery/optical development studies.
  5. **Preregistered Blinded External Confirmation** (3.5–4p): Protocol discipline (pre-access freeze, outcome-blind format-only correction, zero post-hoc tuning); **Primary Wind-Tunnel Replay (W)** presented FIRST with full failure decomposition and session-reuse challengers; **Key Secondary Light-Tunnel Replay (L2 focal pass + complete 24-cell map + L1 insufficient support)**; **Cambridge EIS (C) unsupported archive disposition**; **Computational Portability & Native Scope Replay (S)**; **Ancillary Expiry Guards**.
  6. **Discussion, Limitations & Broader Impact** (1–1.5p): Explicit boundaries of stipulated fees, commanded labels, bounded replay vs. session reuse, finite-archive sessions (`4` W, `1` L), and path to prospective randomized hardware experiments.
- **Allowed In-Distribution Innovation**: Presenting a preregistered *mixed/negative primary confirmation* alongside an exact post-confirmation accounting derivation and a verified secondary crossover is directly welcomed by TMLR's acceptance criteria (scientific rigor, convincing evidence, and findings of genuine interest to the ML community).

## 3. Common-Support Gap Checklist
- Clear problem formulation & notation table: **COVERED** (`TERMINOLOGY_AND_SYMBOLS.md`).
- Strong equal-information & domain-specific baselines (joint Bayes, matched numerical selector, session reuse, direct discriminative, guarded calibration, lazy evaluation, matched indexed clone): **COVERED**.
- Exact negative-result and failure-mode dissection: **COVERED**.
- Complete proofs of all propositions: **COVERED** (Appendix A).
- Reproducibility statement & anonymous code/data availability note: **COVERED** (zero hardcoded paths, relative ledger scripts).
- Population confidence intervals across many independent physical sessions: **HONESTLY ABSENT** (`4` primary W sessions, `1` L session `< 20` clusters -> explicitly withheld per preregistration, restricted to finite-archive claims).

## 4. Out-of-Distribution (OOD) Forbidden Zone (Strictly Banned in Main Text & Appendices)
- **NO internal repo jargon**: Never write `batch_004`, `Option 3A`, `Phase 1 v1/v2`, `G0/G1a/G1b/G1c/G1d`, `fc1`, `Turn 3/Turn 4`, `Tier-L/Tier-W`, `Neon`, `Codex`, `6.3 Astra Pro`, `Hegel-2D`, `Paper 1`, or git commit SHAs / `.py` filenames / 64-char SHA-256 hashes inside main-body narrative! (Move concise, anonymized registration/reproducibility notes cleanly into a brief Reproducibility Statement / Appendix B without local paths, GitHub usernames, or personal emails during double-blind review!)
- **NO double-blind identity leaks**: Zero mentions of author names, Central South University, `erzhu419`, `Assumption-Agent`, local `/home/erzhu419/...` paths, or `Paper 1` identity links. Cite any prior work strictly in the third person (or omit self-identifying unpublished manuscripts).
- **NO defensive AI audit-report tone**: Replace "we honestly disclose to avoid overclaiming" with direct, crisp scientific prose ("We restrict inference to these recorded sessions because...").
- **NO wall-to-wall four-decimal inline prose**: Keep prose intuitive (2–3 anchor numbers in Abstract; exact 6-decimal numbers in compact tables).

## 5. Canonical Terminology Standards
- Use **active diagnostic acquisition** / **cost-sensitive information acquisition** (aligning with AFA literature).
- Use **selective deferral** / **abstention** (standard TMLR terminology).
- Use **Hegel-DQ** strictly as the method/system identifier in Methods & Experiments (never "autonomous scientific discovery" or "recursive self-improvement").
- Use **shared-setting / shared-reference acquisition** (never "wormhole" in this paper!).
- Use **certified validity envelope / dependency-scoped renewal** (never internal class names like `LiveDepBlanket` in prose — use clean descriptive names: *dependency-scoped renewal*, *matched indexed renewal*, *lazy on-demand recomputation*, *full recomputation*).
