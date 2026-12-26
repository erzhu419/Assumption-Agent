# Distribution Profile (`TMLR`)

## Target Venue
- **Venue**: *Transactions on Machine Learning Research* (TMLR) — `tier_s` empirical/theoretical boundary study.
- **Acceptance Standard**: Technical correctness, rigorous empirical/theoretical evidence, clear claims calibrated to evidence, and genuine interest to the ML research community. Benchmark SOTA superiority is explicitly *not* required.
- **Format**: Anonymous OpenReview double-blind submission (`\usepackage{tmlr}`), `natbib` citations (`\citep`, `\citet`), flexible length with self-contained proofs and compact reproducible tables.

## Anchor Set (3 Sub-Categories, 6 Anchors)

### Sub-Category 1: TMLR Diagnostic, Boundary, and Reproducibility Studies
1. **Expert — TMLR Acceptance Criteria & Negative/Boundary Framing** (`jmlr.org/tmlr/acceptance-criteria.html`): Emphasizes crisp claim-to-evidence calibration, exact scope boundaries, and honest reporting of unfavorable controls rather than leaderboard chasing.
2. **Offline — Diagnostic / Inferential Reproducibility Literature**: Treats implementation nondeterminism, matched-baseline parity, and exact statistical units (problem-clustered paired bootstrap intervals) as first-class experimental results.

### Sub-Category 2: Causal / Bicausal Optimal Transport
3. **Expert — Backhoff-Veraguas, Beiglböck, Lin, and Zalashko (2017)**, *Causal transport in discrete time and applications*, SIAM J. Optim. 27(4):2528–2562 (`arXiv:1606.04062`): Establishes the discrete-time dynamic programming principle (Bellman recursion) for bicausal optimal transport. We credit the Bellman recursion explicitly and claim originality only for the sharp binary-reward separation constants and the incomparability witness with prefix-order arithmetic lattices.

### Sub-Category 3: Autoregressive Arithmetic Sampling & QMC Decoding
4. **Offline — Vilnis et al. (2023)**, *Arithmetic Sampling: Parallel Diverse Decoding for Large Language Models*, ICML 2023 (PMLR 202) & T5X reference implementation: Introduces parallel arithmetic sampling and already applies shared per-timestep random vocabulary permutations in the released T5X implementation.
5. **Offline — Parashar et al. (2025)**, *Quasi-random Multi-Sample Inference for Large Language Models* (`arXiv:2411.06251`): Evaluates quasi-random multi-sample LLM decoding and documents random vocabulary ordering.
6. **Offline — Li et al. (2026)**, *QuasiMoTTo: Quasi-Monte Carlo Test-Time Scaling* (`arXiv:2607.01179`): Formulates QMC test-time scaling via arithmetic coding, including independently jittered equal strata (which guarantee at least i.i.d. pass@$k$ in expectation under exact arithmetic).
7. **Offline — Sato (2026)**, *Improving the Diversity of LLM Outputs without a Trade-off* (`arXiv:2609.33038`, DAST/TokenTour): Orders semantically related tokens adjacently for arithmetic/QMC decoding.
8. **Offline — Basu & Owen (2015/2017)**, *Scrambled geometric net integration over general product spaces* (`arXiv:1503.02737`) & **Owen (1995)**: Classical nested uniform scrambling; equal-mass prefix-keyed random permutations coincide with Owen scrambling in distribution.

## 1. Canonical Community Backbone
- **Section 1 (Introduction)**: Lead with the concrete question (*When can failure information prevent generation cost?*), sharpen the three-layer separation (information access, coupling class, finite-arithmetic realizability), state 3–4 calibrated, falsifiable contributions, and summarize headline findings concisely.
- **Section 2 (Related Work)**: Synthesize by thematic family (bicausal OT, arithmetic/QMC decoding & scrambling, verifier-guided search/negative caching, negative-result/boundary studies) and end each paragraph with the exact delta of this work.
- **Section 3 (Coupling Classes and Sharp Separation Bounds)**: Formal definitions of unrestricted, bicausal, and shared prefix-order shifted-lattice couplings; Bellman recursion (credited to Backhoff-Veraguas et al., 2017); sharp $T=2$ constant ($3 - 2\sqrt{2}$); refined $T=3$ lower bound ($(\sqrt{2}-1)/2$); asymptotic $25\text{ pp}$ limit; three-class incomparability witness; exact touch-certificate headroom bound.
- **Section 4 (Finite-Precision Realizability and Asynchronous Joint Fidelity)**: Single-seed support collapse, conditional-intersection redraw, asynchronous delayed-lane 80-bit precision exhaustion, early-EOS done-lane decoupling, and exact rational / masked remedies.
- **Section 5 (Information Access Boundaries and Real-Solver Experiments)**: Four-tuple $(\mathcal{I}, \mathcal{T}, \mathcal{A}, \mathcal{C})$ framework, prospective 3-regime external-solver validation (with matched-access controls), crossed access-by-cost ablation (`Y02b`), and the 95-route empirical archive condensed cleanly by boundary mechanism.
- **Section 6 (Controlled LLM Decoding Evaluation & Limitations)**: Real 4B-LLM experiments on coding (`HumanEval+MBPP`) and non-saturated competition math (`MATH-500` Levels 4–5) with mandatory controls (i.i.d., descending arithmetic, mirror reflection, random-prefix orientation, shared per-timestep random permutation, jittered equal strata), plus honest limitations.
- **Appendix**: Full proofs, complete 95-route taxonomy summary table, replay parity table, record-recovery benchmark, and reproducibility protocol.

## 2. Common-Support Gap Checklist
| Expected Component | Status | Action / Slot |
| :--- | :--- | :--- |
| Clear problem formulation distinguishing 3 coupling classes | covered | Section 3 (Turn-5 verified) |
| Exact proofs of separation bounds and counterexamples | covered | Section 3 + Appendix A |
| Finite-precision joint-law falsifier & exact fix | in progress | `<!-- DATA_NEEDED: CHECK_A_DELAYED_LANE -->` |
| Prospective real-solver validation + access-only ablation | partial | `Y02` covered; `<!-- DATA_NEEDED: CHECK_B_Y02B -->` |
| Archive reconciliation & record-recovery transparency | covered | `Z03` + `R08` temp replay (Appendix B) |
| Controlled real-LLM evaluation incl. T5X perm & jittered strata | running | `<!-- DATA_NEEDED: NODE007_DEV64 -->`, `<!-- DATA_NEEDED: JTL110GPU2_MATH500_6ARM -->` |
| Overview Figure 1 (3-layer boundary diagram) | pending | Stage 2 vector TikZ/SVG |
| Reproducibility checklist & anonymous artifact description | pending | Stage 5 pre-submission |

## 3. Out-of-Distribution (OOD) Forbidden Zone
Strictly **banned** from main-body prose, captions, and tables:
- Internal tournament nicknames (`R01--R25`, `W01--W20`, `F01--F16`, `P01--P06`, `N01--N12`, `X01--X10`, `Y01--Y06`, `Z01--Z04`, `Wave 1--9`, `Turn 3--5`, `Option C`, `Arm B/C/D/E/F`). Map all methods to descriptive academic names inside `TERMINOLOGY_AND_SYMBOLS.md` (with optional internal ID cross-reference confined strictly to Appendix archive metadata if needed for artifact lookup).
- Local script filenames (`.py`, `.sh`), git branches, commit SHAs, local paths, or SHA-256 hash dumps in body prose.
- Defensive audit-report phrasing ("we strictly audited under frozen ledger", "honestly disclose", "no cheating occurred"). State assumptions, controls, and empirical tradeoffs plainly.
- Code-walkthrough prose narrating tensor helper functions or CLI flags.

## 4. Canonical Vocabulary
Use consistent terms defined in `TERMINOLOGY_AND_SYMBOLS.md` throughout the paper (e.g., *unrestricted whole-path coupling*, *bicausal online coupling*, *prefix-order shifted arithmetic lattice*, *conditional-intersection redraw*, *matched-access control*, *service-local filter*, *asynchronous delayed-lane precision exhaustion*).
