# Distribution Gap & Systemic Defect Audit (Pass 1 — Read-Only Diagnostic on Round-0 `main.tex`)

> **Audit-First Rule**: Pure read-only diagnosis of `main_round0.pdf` / `main.tex` against `DISTRIBUTION_PROFILE.md` and `ORIGIN_GENESIS.md`, completed BEFORE applying any manuscript edits.

---

## P0 — Critical Defects & Severe OOD Scars (Must Eliminate in Round 1)

1. **[P0-1] Internal Unit-Test Count Contradiction (`L406` vs. `L701`)**:
   - `main.tex:406` states `"145 strict unit tests"`, whereas `main.tex:701` states `"148-test pytest suite"` (actual sealed test suite is 148 passing tests). Even better: remove raw pytest counts from main prose and state invariant verification cleanly in Appendix.
2. **[P0-2] Leaked Internal Meta-Instruction Appendix (`Appendix C`, `L737–746`)**:
   - `Section C: Guide to 9-Page Conference Distillation (ICML / NeurIPS / ICLR)` is an author-planning memo embedded inside a scholarly paper. Zero Tier-S papers include meta-instructions telling readers how to cut the paper down for a conference. **Action: Remove completely from `main.tex`.**
3. **[P0-3] Pervasive Code-Agent / Snake-Case Leakage Across Entire Manuscript & Figures**:
   - Abstract (`L110–113`), Section 1–5, Tables 1–7, Algorithm 1, and Figures 5–9 are saturated with raw repository identifiers: `Stage U4`, `Stage U3`, `Cell Z1`, `Z01`–`Z12`, `Scope-1 v2`, `11_U4_FullHegel`, `10_U4_StructureFixed`, `01_U4_LocalPolicy`, `00_U4_LocalFixed`, `Strong_Online_MemoryArchive`, `Online_SelfRefine`, `Online_PrefixFullHistory`, `Offline_FullHistoryBatch`, `u4conf_00`–`u4conf_23`, `d_00`–`d_19`, `fam_a`, `fam_b`, `fam_a_exc`, `fam_a_superseded`, `novel_wave`, `novel_surge`, `temporal_drift`, `sparse_bad_prior`, `fit_symbolic_regularized`, `fit_joint_shared_mechanism`, `max_abs_diff=0.0`, `ctx_t`, `bwrap`, `fractions.Fraction`, `quality_lead_path`, `contract_integrity_gate=True`, `state_digest_unchanged=1.0`, `source_code_digest`, `SHA256SUMS.txt` (12+ occurrences), `Table 7` raw directory paths & 16-hex hashes.
   - **Action**: Replace every single identifier cleanly using `TERMINOLOGY_AND_SYMBOLS.md` across prose, math, tables, Algorithm 1, AND all 9 figure scripts (`build_theory_svgs.py` + `build_empirical_figures.py`), keeping exact ledger traceability in `PAPER_PLAN.md`.
4. **[P0-4] Unused `\newtheorem{proposition}` & Unproved Theoretical Properties**:
   - `main.tex:92` defines `\newtheorem{proposition}{Proposition}` but never states a single proposition! Meanwhile §3.2–§3.3 make crisp mathematical claims about Dynamic Revision Blanket equivalence (Lipschitz stopping) and Schur-complement identifiability non-leakage.
   - **Action**: Formalize **Proposition 1 (Blanket Verification Soundness & Exact Equivalence)** and **Proposition 2 (Schur-Complement Identifiability & Gauge Non-Leakage)** cleanly in §3, with concise, self-contained proofs in Appendix A!

---

## P1 — Captivating Appeal, Story Craft, Citations & Visual Intuition Upgrades

5. **[P1-1] Opening Hook & Abstract Punch (Make It Unforgettable & Eye-Catching)**:
   - Round-0 Abstract opens with generic boilerplate (*"Current large language model (LLM) agents treat continual scientific discovery..."*) and reads like an engineering audit summary.
   - **Upgrade**: Open directly with the arresting cognitive/scientific paradox (why science does not delete Newton when Einstein arrives, whereas modern continual LLM agents either drown in growing prompt history or lose causal genealogy in flat archives), deliver the unforgettable one-line Hegel dictum, present the architecture cleanly, and close with crisp headline results (*architectural scaling beats model scaling*, *54.2% zero-call closure*, *4.3× less collateral forgetting*, *11.9×–80.6× 4-shot zero-call transfer*, *43–45% fewer LLM calls*).
6. **[P1-2] Missing Paradigm Comparison Table (Table 1) & Worked Dialectical Trace**:
   - Readers scanning §1 immediately benefit from a crisp **Table 1** contrasting five continual-discovery paradigms (*Stateless Prefix*, *Flat Structured Archive*, *Iterative Self-Refine*, *Offline Program Library*, and *The Hegel Machine*) across representation, falsification response, limiting-case preservation, retroactive ancestor relifting, local blanket verification, and zero-call closure.
   - Adding a short, vivid **Worked Lineage Trace** (in §3 or §5) showing an actual episode sequence—low-regime discovery → Family B false-sharing trap → sentinel counterexample triggering `v1→v2` sublation → retroactive Family A relifting with Family B untouched → zero-call superseded re-emergence—makes the abstract machinery click viscerally!
7. **[P1-3] Mathematical Calibration of the Le Chatelier ↔ Lenz Analogy (`L150`)**:
   - `L150` currently writes *"both instantiate dissipative negative feedback whose linearized equilibrium dynamics share negative-real-part Jacobian spectra ($\operatorname{Re}(\lambda)<0$)"*. Per our own earliest rigor audit (`md/Claude.md`), Le Chatelier's principle arises from convexity of a thermodynamic potential (Gibbs free energy) whereas Lenz's law arises from a linear electromagnetic ODE—their exact kinship is at the level of **dissipative negative-feedback response / perturbation-opposing control diagrams** (whose linearized relaxation dynamics around stable equilibria share negative-real-part restoration modes). Tightening this single sentence makes us bulletproof against a hostile physicist/Area Chair!
8. **[P1-4] Defensive Audit Tone & Prose Rhythm (De-AI Polish)**:
   - Eliminate defensive audit phrasing (*"In the interest of strict transparency..."*, *"our conservative automated Stage 1 screening flag returned False solely because..."*, *"each verified against cryptographically sealed (SHA256SUMS.txt) experimental ledgers"* repeated in author footnote, §1, §1.2, §4.3, §5, Table 2, Table 4, Table 5, §8, Table 6, Table 7!).
   - Replace repetitive `"Moreover,"`, `"Crucially,"`, `"Strikingly,"`, `"Remarkably,"` openers with varied, natural scholarly prose and bold one-line takeaway headers.
9. **[P1-5] Related Work Gaps & Venue Metadata Upgrades (`references.bib`)**:
   - Add 4 verified 2025–2026 top-venue milestones across our 4 sub-categories: *Darwin Gödel Machine* (Zhang et al., arXiv:2505.22954 / ICLR 2026), *POPPER* (Huang et al., ICML 2025, arXiv:2502.09858), *LLM-SRBench* (Shojaee et al., ICML 2025 Oral, arXiv:2504.10415), and *HippoRAG 2* (Gutiérrez et al., ICML 2025, arXiv:2502.14802) — strictly **WITHOUT** citing or mentioning `Dream-RSI`, `The Trinity`, or `DiscoveryRSI`.
   - Upgrade stale arXiv entries in `references.bib` where canonical published venues exist (verified via DBLP/CrossRef in Track B: e.g., `gutierrez2024hipporag` NeurIPS 2024, `wang2023voyager` TMLR 2024, `grunwald2019mdl` Int. J. Math. Industry 2019), and run full 3-layer Codex verification on ALL entries including 2026 papers (`gottweis2026coscientist`, `ghareeb2026robin`, `iacob2026redqueen`, `yu2026advent`, `xiong2026hypothesis`).
10. **[P1-6] Visual Intuition & Eye-Catching Polish Across All 9 Figures**:
    - Send our 4 theoretical logic figures (`fig1`–`fig4`) directly to **Gemini Web `Neon` Max** for a dedicated visual-intuition, hierarchy, whitespace, and eye-catching critique (per user request: *"可以单独发图给网页端审"*).
    - Scrub ALL snake_case code jargon from Figures 1–9 (`11_U4_FullHegel`, `Strong_Online_MemoryArchive`, `Online_PrefixFullHistory`, `Stage U4`, `Cell Z1`, `Scope-1 v2`, `sparse_bad_prior`, `ConceptContract v1→v2` → clean readable labels!), harmonize typography & editorial polish with our style anchors (`DiscoveryRSI`/`Dream-RSI`/`The Trinity`), and inspect rendered pages cleanly!

---

## P2 — Typographic & Layout Polish

11. **[P2-1] Editorial Polish Inspired by Top arXiv Monographs**:
    - Consider a crisp, compact **Table of Contents** (or sleek clean section divider rule + refined Page-1 layout) and `Figure X | Bold Title.` caption styling (already partially adopted via `\DeclareCaptionLabelSeparator{bar}` — refine spacing and make captions self-contained 2–3 sentence takeaways).
    - Keep `0` LaTeX warnings, `0` Overfull `\hbox`, `0` BibTeX warnings, and balanced float placement (zero orphan headings or giant half-empty trailing pages).
