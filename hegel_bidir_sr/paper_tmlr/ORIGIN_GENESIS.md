# Origin Genesis: From Bidirectional Hypothesis Trees to Formal Coupling Boundaries

## Purpose
This document preserves the intellectual lineage of this manuscript and cleanly separates **guiding conceptual sparks** from **empirically verified claims** backed by executable experiments and exact mathematical checks.

## 1. Guiding Conceptual Sparks (Intuition and Evolution)

1. **Bidirectional narrowing and scientific priors (`local_doc: workflow/ROADMAP.md`)**:
   The project began with an ambitious hypothesis: rather than growing positive hypothesis trees purely from scratch, pair a positive search tree ($T^+$) with a negative failure-cliff tree ($T^-$) distilled from infeasible candidates—analogous to stalactite--stalagmite search-space narrowing—while aligning early branches with domain-general scientific principles ($K_{\mathrm{human}}$).

2. **Cost-accounting discipline from constrained optimization (`antigravity_chat: KG_op sibling line`)**:
   Prior experience in MILP pruning showed that search-space narrowing yields speedups when offline curation is treated as sunk cost and only online runtime is counted, yet frequently loses under strict end-to-end cost accounting, verifier error propagation, and short amortization horizons. This prompted an equal-budget, false-prune-free falsification discipline across every candidate mechanism.

3. **Systematic exhaustion and taxonomy discovery (`local_doc: workflow/01_brainstorm/wave1..wave8`)**:
   Rather than repeatedly patching a single failed heuristic, we ran 95 distinct mechanism probes across seven waves—spanning symbolic equation discovery, constraint satisfaction, SQL query reduction, formal verification, proof-carrying caches, low-precision model replicas, and autoregressive QMC decoding—recording every outcome under matched baselines ($E$: matched-access/i.i.d. control; $C$: classical prior/descending-order control).

4. **The sharp theoretical pivot (`chatgpt_web: hegel-quotient-code-gpt Turns 3--5`)**:
   The surviving empirical pattern pointed to a deeper structural distinction: apparent gains from "failure reuse" and "coupled diverse generation" collapse unless we separate **three distinct layers**:
   - **Information access & release timing** ($\mathcal{I}, \mathcal{T}, \mathcal{A}, \mathcal{C}$): When a negative certificate is disclosed before a comparator observes it, gains are information-access advantages rather than algorithmic dominance.
   - **Admissible coupling class** (unrestricted whole-path vs. bicausal online vs. shared prefix-order shifted arithmetic lattice): Under binary rewards, these three classes are strictly separated and *incomparable*—each admits concrete finite-tree witnesses where it beats or loses to the others.
   - **Finite-precision realizability & practical decoding controls**: Even mathematically valid couplings can silently suffer support collapse, asynchronous delayed-lane precision exhaustion, or early-termination decoupling in finite precision, while ordering tweaks must be judged against strong existing baselines (shared per-timestep random permutations and independently jittered strata).

## 2. Boundary Between Intuition and Verified Claims

- **Intuition (not claimed as universal proof)**: The metaphor of "thinking by avoiding shared failure classes" motivates why practitioners expect bidirectional failure reuse and coupled generation to outperform independent sampling.
- **Verified claims (strictly supported by exact checks and archived experiments)**:
  1. Exact separation constants and incomparability witnesses among unrestricted, bicausal, and prefix-order shifted-lattice couplings for binary pass@2 rewards.
  2. Exact touch-certificate upper bounds constraining how much any alternative coupling can gain over a baseline on untouched lanes.
  3. Prospective three-regime external-solver validation showing matched-access parity closes the early-certificate win, plus crossed access-by-cost ablation (`Y02b`, pending final verification).
  4. Finite-arithmetic realizability failures (single-seed support collapse, asynchronous delayed-lane precision exhaustion, and done-lane decoupling) and exact rational/masked remedies (`Check A`, pending final verification).
  5. A 95-route tamper-evident archive documenting four recurring failure boundaries (subsumption, prior-art overlap, budget failure, empirical tie), supplemented by real 4B-LLM evaluations on coding and competition mathematics (`node007` and `jtl110gpu2`, pending completion).
