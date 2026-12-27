# Paper Plan: Option A (Narrowed TMLR Focus — Coupling Separation & Finite-Precision Realizability)

## Working Title
*Sharp Separation and Finite-Precision Realizability of Marginal-Preserving Parallel Couplings*

*(Adopted per user approval of Round-1 blind `6.3 Astra Pro` strategic recommendation: focus main body Sections 1–5 on admissible coupling classes, finite-precision realizability, and controlled real-LLM decoding evaluation; move the orthogonal solver-access and 95-route empirical archive cleanly into Companion Appendix C.)*

## One-Sentence Contribution Test
We characterize when negative failure information and coupled sampling can actually reduce generation cost by separating three orthogonal boundaries—**information access and release timing**, **admissible coupling classes**, and **finite-precision realizability**—backed by sharp binary-reward separation theorems, exact joint-law falsifiers, prospective real-solver validations, a 95-route empirical boundary archive, and controlled 4B-LLM decoding benchmarks.

## Section Outline & Page Budget
1. **Introduction** (~1.5 pp): Motivation, central paradox (why failure-guided search and coupled decoding often tie or lose under matched controls), three-layer framework overview, bulleted contributions, preview of headline results.
2. **Related Work** (~1.5 pp): Bicausal optimal transport; arithmetic/QMC decoding and nested scrambling; verifier-guided search and negative caching; negative-result and failure-boundary studies.
3. **Admissible Coupling Classes and Separation Bounds** (~3.5 pp):
   - Formal definitions of unrestricted whole-path ($\mathcal{U}$), bicausal online ($\mathcal{B}$), and shared prefix-order shifted-lattice ($\mathcal{L}$) couplings.
   - Bicausal Bellman recursion (credited to Backhoff-Veraguas et al., 2017).
   - Theorem 1: Sharp two-step separation $\Delta_2^\star = 3 - 2\sqrt{2} \approx 17.157\text{ pp}$ + rational witness ($5/6$ vs. $1$).
   - Theorem 2: Finite-depth lower bounds incl. refined asymmetric-reveal bound $G_3^\star \ge (\sqrt{2}-1)/2 \approx 20.711\text{ pp}$ (rational witness $119/576 > G_3 \approx 20.268\text{ pp}$) and universal asymptotic limit $25\text{ pp}$.
   - Proposition 3: Three-class incomparability witness—root $(1/2, 1/4, 1/4)$ with fair final success bit gives $100\%$ for $\mathcal{U}$ and $\mathcal{B}$, versus exactly $75\%$ for all $48$ shared prefix-order shifted-lattice tables.
   - Proposition 4: Exact touch-certificate upper bound $\Delta_{\mathrm{alt-base}} \le \min\{\mathbb{E}A, \mathbb{E}B\}$ (exhaustively verified on $1{,}332$ admissible triples / $2{,}664$ inequalities).
   - Empirical random-tree sweep (`Y01`: $3{,}000$ trees across depths $2, 3, 4$) contrasting descending arithmetic, local success, leaf mass, and global reward-grouped oracle against online-optimal bicausal DP.
4. **Finite-Precision Realizability and Ordering Counterexamples** (~2.5 pp):
   - Fixed-table support collapse under single-seed arithmetic decoding vs. unconditional TV under fresh permutations (`Z02`).
   - Exact conditional-intersection redraw (preserving ideal joint law while preventing fair-binary support collapse).
   - Asynchronous delayed-lane 80-bit falsifier and done-lane decoupling (`<!-- DATA_NEEDED: CHECK_A_DELAYED_LANE -->`).
   - Two-step $k=2$ ordering counterexamples comparing descending, mirror reflection, random-prefix orientation, i.i.d., and jittered equal strata (showing mirror's 50-pp reversal and random-prefix losing to i.i.d. while beating descending).
5. **Information Access Boundaries and Real-Solver Evidence** (~3 pp):
   - Four-tuple $(\mathcal{I}, \mathcal{T}, \mathcal{A}, \mathcal{C})$ access/release framework.
   - Prospective three-regime external-solver validation across PySAT, SQLite, SciPy HiGHS, and SymPy (`Y02`: $27/30 = 90.0\%$, $10/10$ asymmetric raw wins closed by matched-access control and service-local Hall filter).
   - Crossed access-by-cost ablation (`<!-- DATA_NEEDED: CHECK_B_Y02B -->`) isolating the incremental predictive value of cost modeling beyond a two-field access-only rule.
   - Condensed synthesis of the 95-route empirical archive across four primary failure boundaries (subsumption: $44$, prior art: $17$, budget: $20$, empirical tie: $14$).
6. **Controlled LLM Decoding Subsection, Discussion, and Limitations** (~2.5 pp):
   - Real `Qwen3-4B-Instruct` saturated coding screen (`<!-- DATA_NEEDED: NODE007_DEV64 -->`).
   - Real `Qwen3-4B-Instruct` non-saturated `MATH-500` Levels 4–5 six-arm controlled evaluation comparing i.i.d., descending arithmetic, mirror reflection, random-prefix orientation, shared per-timestep random permutation, and jittered equal strata (`<!-- DATA_NEEDED: JTL110GPU2_MATH500_6ARM -->`).
   - Explicit negative-result framing, external-timestamp caveat for local freeze hashes, unblinded editorial taxonomy note, and standalone-sampler promotion gate.
7. **Appendices**: Full proofs (Appendix A), 95-route taxonomy, replay parity, transparent historical record of the failed-attempt archive entry, and record-recovery benchmark (Appendix B), reproducibility details (Appendix C).

## Claims--Evidence Matrix
| Claim | Section | Primary Evidence Source | Verification Status |
| :--- | :--- | :--- | :--- |
| Sharp $T=2$ separation $3-2\sqrt{2} = 17.157\text{ pp}$ | Sec. 3 | `Hegel_Turn5_Coupling_Checks.py` + `Z03/tmlr_tables.md` | **Verified** |
| Refined $T=3$ bound $G_3^\star \ge (\sqrt{2}-1)/2 = 20.711\text{ pp}$ & $G_T \to 25\text{ pp}$ | Sec. 3 | `Hegel_Turn5_Coupling_Checks.py` + `Z03/tmlr_tables.md` | **Verified** |
| 3-class incomparability ($100\%$ vs. $75\%$ on all 48 prefix tables) | Sec. 3 | `Hegel_Turn5_Coupling_Checks.py` | **Verified** |
| Touch-certificate bound ($1{,}332$ triples / $2{,}664$ inequalities) | Sec. 3 | `Hegel_Turn4_OO_QMC_Checks.py` + `Z03/tmlr_tables.md` | **Verified** |
| $3{,}000$-tree sweep vs. bicausal DP | Sec. 3 | `Y01` / `Z03/tmlr_tables.md` | **Verified** |
| Two-step $k=2$ ordering counterexamples | Sec. 4 | `Hegel_Turn5_Coupling_Checks.py` | **Verified** |
| Long-horizon single-seed collapse vs. redraw | Sec. 4 | `Z02` | **Verified (check exact slot in Check A/raw JSON)** |
| 80-bit delayed-lane exhaustion & done-lane decoupling | Sec. 4 | Check A (`results.json`, `summary.md`) | **Verified** |
| Prospective 3-regime external-solver test ($27/30$, matched-access parity) | Sec. 5 | `Y02` / `Z03/tmlr_tables.md` | **Verified** |
| Access-only ablation + fresh crossed `Y02b` | Sec. 5 | Check B (`results.json`, `summary.md`) | **Verified** |
| 95-route archive (44/17/20/14), 14/14 normalized parity, record recovery | Sec. 5 / App. B | `Z03` + `r08_reconcile.json` | **Verified** |
| Real `Qwen3-4B` `HumanEval+MBPP` (`dev_64`) | Sec. 6 | `node007_dev64_aggregate.json` (4 shards done, 51/64 saturated) | **Verified** |
| Real `Qwen3-4B` `MATH-500` L3–4 (6 arms: E/C/M/R/S/J) | Sec. 6 | `math500_6arm_aggregate.json` (2 shards done, `4.95M` tok, `10/10` CSV ok) | **Verified** |

## Planned Figures
- **Figure 1** (Vector TikZ/PDF, Stage 2): Three-layer conceptual diagram separating Information Access ($\mathcal{I}, \mathcal{T}, \mathcal{A}, \mathcal{C}$), Admissible Coupling Classes ($\mathcal{U}, \mathcal{B}, \mathcal{L}$), and Finite-Precision Realizability.
- **Figure 2** (Python script from raw JSON, Stage 2): Separation gap vs. depth $T$ (sharp $T=2$, refined $T=3$, family $G_T$, ceiling $25\text{ pp}$) alongside the $3{,}000$-tree empirical advantage/loss distribution.
- **Figure 3** (Python script from raw JSON, Stage 2): Delayed-lane bit-match & precision exhaustion vs. lag $T_{\mathrm{lag}}$ (`Check A`).
- **Figure 4** (Python script from raw JSON, Stage 2): 95-route primary boundary distribution by wave (`Z03`).
