# Paper Acceptance Contract (TMLR Action-Editor Checklist)

All 12 binary gates must be satisfied (`YES`) before submission freeze:

1. [ ] **Coupling-Class Scope Fidelity**: Does the manuscript explicitly separate unrestricted ($\mathcal{U}$), bicausal ($\mathcal{B}$), and shared prefix-order shifted-lattice ($\mathcal{L}$) couplings and prove both directions of separation without conflating what implemented samplers can realize?
2. [ ] **Bicausal Bellman Attribution**: Is the bicausal dynamic programming recursion explicitly credited to Backhoff-Veraguas et al. (2017), restricting our novelty claim strictly to the sharp binary-reward constants and incomparability witnesses?
3. [ ] **Refined $T=3$ Bound Accuracy**: Is the finite-depth family $G_T = (2^{1-1/T}-1)^T$ described as an *attained lower bound* (not optimal), citing the tighter $T=3$ asymmetric-reveal bound $G_3^\star \ge (\sqrt{2}-1)/2 \approx 20.711\text{ pp}$ and rational witness $119/576$?
4. [ ] **Prior-Art Accuracy for Decoding Variants**: Are Google T5X's shared per-timestep random vocabulary permutation (`arXiv:2411.06251` / Vilnis et al., 2023), Owen nested uniform scrambling (`arXiv:1503.02737`), DAST/TokenTour (`arXiv:2609.33038`), and QuasiMoTTo's jittered equal strata (`arXiv:2607.01179`) accurately credited?
5. [ ] **Mandatory Decoding Controls Present**: Are real-LLM `MATH-500` results evaluated against BOTH shared per-timestep random permutation and independently jittered equal strata before making any sampler-advantage claim?
6. [x] **Finite-Precision Joint-Law Falsifier Completed**: Are Check A's delayed-lane 80-bit falsifier, done-lane decoupling diagnostics, and exact rational/masked fix reported accurately?
7. [x] **Access-Only Predictor Ablation Reported**: Is `Y02`'s zero incremental difference vs. the two-field access-only rule disclosed transparently alongside `Y02b`'s fresh crossed `(access x cost)` ablation?
8. [ ] **Preregistration & Timestamp Honesty**: Do local SHA-256 hashes claim only local byte-binding (explicitly noting the absence of an external third-party timestamp)?
9. [ ] **Historical Archive Transparency**: Are both the 95-route unblinded editorial taxonomy note and the two original failed attempts behind the reconciled `R08` entry preserved transparently?
10. [ ] **Zero Fabricated Numbers / Clean Placeholders**: Are all pending `<!-- DATA_NEEDED -->` slots replaced exclusively from verified raw JSON/CSV artifacts (zero hand-guessed stats)?
11. [ ] **OOD & Anonymization Hygiene**: Zero internal wave/route nicknames in main-body prose, zero local paths/emails/usernames/repo handles in blind PDF, and zero modified bytes in frozen sibling directories.
12. [ ] **Clean TMLR Compilation & Visual Audit**: `latexmk -pdf` exits `0` with zero undefined references/citations, Figure 1 included, and chunked rendered-PDF visual scan clean.
