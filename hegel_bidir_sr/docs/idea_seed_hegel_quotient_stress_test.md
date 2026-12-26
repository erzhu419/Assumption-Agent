# IDEA_SEED Pre-Implementation Stress-Test Dossier: `Hegel-Quotient` — Dual-Quotient (`OE × Microsecond EMC`) Bidirectional Program Synthesis

**Date:** 2026-12-26  
**Repository:** `https://github.com/erzhu419/Assumption-Agent`  
**Active Branch / Worktree:** `feat/hegel-bidir-align-sr` (branched from `feat/hegel-2d-hybrid @ 60ccfe5b4ed5f7c991e60fafd3db139d23230287`; pre-commit base `HEAD`: `020c1c7ae14859e50ca77cc4f5f3e49e973299f2`)  
**Stage:** `IDEA_SEED` Pre-Implementation Stress-Test (**ZERO solver code written yet** — intentionally seeking a ruthless pre-coding `GO / PIVOT / NO-GO` ruling before spending any engineering or API budget)  
**Sibling Isolation Guarantee:** **0 modified bytes** in `Hegel Machine/` (`feat/hegel-2d-hybrid @ 60ccfe5b4`, 61-page monograph), `exp/exit2-audit-toolkit @ 0f5d4a92b` (accepted Cycle-42 Exit-2 audit paper), or the parallel flagship branch `feat/hegel-o2o-universal @ a96a1ff46` (`Qwen3-4B` RLVR weight training + ATMS belief revision + Schema Lifting under silent shift — 100% disjoint from zero-training symbolic dual-quotient synthesis).

---

## 1. Original User Conception & Full Evolution Arc (Why We Are Here)

### 1.1 Enduring First-Principles Intuition
The user's guiding scientific goal beyond `Hegel-2D-Hybrid` is a **general, principled bidirectional discovery mechanism** inspired by human reasoning under severe information scarcity:
- When information is scarce, a solver must still search/enumerate, **but NOT blindly item-by-item**;
- Instead, replace item-by-item enumeration with **class-by-class enumeration (`逐类穷举`)**:
  1. **Positive Construction Head (`T+`)**: Construct candidate partial solutions class-by-class (collapsing behaviorally identical sub-solutions into equivalence classes), warm-started by prior knowledge (`K_human` / LLM structural priors);
  2. **Negative Failure-Abstraction Head (`T-`)**: Summarize shared failure commonalities across failed partial constructions so that **entire equivalence classes of failing designs are excluded permanently** (not patched one by one);
  3. **Bidirectional Convergence (`T+ ↔ T-`)**: Couple forward construction from inputs/primitives with backward constraint contraction from the goal specification ("stalactite meets stalagmite").

### 1.2 Honest Archive of Five Prior Falsified / Closed Routes (DO NOT REPEAT)
To enforce strict anti-illusion discipline, we have already falsified or cleanly stopped five prior instantiations and archived every negative finding:
1. **`M-CFG` SAT/CNF (`feat/hegel-dual-rsi @ d0c3b34c1`)**: Hard formal LRAT proof verification tax per negative rule exceeded online savings, and 8-instance amortization lost to fixed solvers / same-pool refits.
2. **`20×15` JSSP (`exp/vnext-jssp-ceiling-pilot @ b93da9be3`)**: Lost to an unlearned `shared_incumbent_portfolio`.
3. **Passive 16-Problem Symbolic Regression (`hegel_bidir_sr @ c824f7886`, 840 live `gpt-6.3-astra @ low` calls)**: `arm4_bidir_prior` beat positive-only `arm0_base_pos` (`25%` vs `12.5%` OOD solve, `9W/3T/4L`), **but failed to beat unstructured verbal reflection `arm1_raw_reflect` (`ReEvo`-style)** (`25%` vs `25%`, `7W/3T/6L`, `p=0.65`, worse median OOD `0.501` vs `0.316`); heuristic `CLIFF_1/2` falsely flagged exact ground-truth equations, and empty-comparator withdrawal self-destructed `40%` of priors.
4. **Zero-LLM-Call Path B Active Hypothesis Discrimination (`hegel_bidir_sr/active_dev @ 4a2c3ed68`, 56 banks)**: Active 4-query buying crushed `passive_val`, **but `hegel_bidir_active` tied `Flat-QBC` (`2/12/2`, `1/14/1`, `0/24/0`), tied `Sham`, and lost to zero-intelligence geometric `space_filling`**, which nearly hit the oracle ceiling.
5. **Pre-Implementation `Hegel-Cert` on `DynaCertBench` (`hegel_bidir_sr/docs/idea_seed_hegel_cert_stress_test.md @ 020c1c7ae`)**: Cleanly closed `NO-GO` **before writing a line of code** after `6.3 Astra Pro` audited `FormalCert-AI/llm2cert/calls.csv` and proved 6/24 zero-token timeouts were LLM API timeouts and 5 flagship 3D–10D targets admitted a single elementary quadratic barrier $B(x)=\frac{9}{50}-\|x\|_2^2$.

### 1.3 What Those Five Failures Taught Us (Three Non-Negotiable Litmus Tests)
Any viable bidirectional dual-quotient architecture MUST satisfy ALL three hard structural conditions:
1. **True Long-Horizon Combinatorial Scale ($10^4$–$10^7$ candidates)**: Flat LLM reflection (`Raw-Reflect`) overflows context and raw LLM sampling solves `< 15%`.
2. **Mathematically Sound Equivalence Classes (Zero False Pruning)**: Both the positive quotient (`T+`) and negative failure quotient (`T-`) must be **100% sound** (never heuristic cliff guesses that prune true solutions).
3. **Microsecond Amortized Overhead (Wall-Clock Dominance over Fast Flat/Static Baselines)**: Checking and learning conflict classes must run in **O(1) microseconds** (NOT `~10 ms` Z3 SMT calls per AST!) so **equal-wall-clock tasks solved** — not vanity "nodes pruned" — beats BOTH the 2026 positive-only SOTA AND a strong **static abstract reachability filter (`Arm E`)** AND classical PL solvers (`Duet`, `Neo`, `CVC5`).

---

## 2. Pre-Flight Empirical Reconnaissance (100% Verbatim-Verified From 2024–2026 Papers & Public Repos)

Before designing any code, we directly inspected the public repositories `https://github.com/shraddhabarke/hysynth`, `https://github.com/shraddhabarke/Probe`, `https://github.com/michaelhodel/arc-dsl`, and the full arXiv HTML tables of **`Narcissus`** (`https://arxiv.org/abs/2608.25657`, Aug 2026), **`HySynth`** (`https://arxiv.org/abs/2405.15880`, NeurIPS 2024), **`ARGA`** (`https://arxiv.org/abs/2210.09880`, AAAI 2023), **`Duet`** (Lee, POPL 2021), and **`ReaComp`** (`https://arxiv.org/abs/2605.05485`, May 2026).

### 2.1 Critical Traps Already Caught by Pre-Flight Reconnaissance (Honest Reality Check!)

1. **Trap 1 CONFIRMED — `ARGA` (`160` Object-ARC) Has a Severe DSL Inexpressivity Ceiling**:
   - In `ARGA` (`arXiv:2210.09880`, Table 4 & Section 4), the authors explicitly report solving `57/160` (`35.6%`) (Kaggle 1st place: `64/160` on its own DSL) and explicitly state: *"This is likely due to the solution space spanned by our DSL not being expressive enough, as it was developed using only a subset of the 160 tasks."*
   - In `HySynth` (`arXiv:2405.15880`), `HySynth` reproduced `51/160` for `ARGA` (10 min timeout) and solved `58/160` with `GPT-4o` PCFG guidance (`shraddhabarke/hysynth/arga-res/solutions_zero_{aug,color,move}.csv` union = `50` tasks; solved tasks explore up to `143,390` nodes and `454.3s`).
   - **Implication**: Targeting `ARGA`'s ~100 unsolved tasks directly is **confounded by unknown DSL inexpressivity**! We should NOT use `ARGA` as our primary headroom benchmark.

2. **Trap 2 CONFIRMED — `Tensor` (`TFCoder`) AND Classical `SyGuS String/BitVec` Have Saturation / Strong Classical-Solver Risks**:
   - **`Tensor` (`TFCoder`, 69 tasks)**: `HySynth` (`GPT-4o`) already solves **`96%`** — completely saturated (EXCLUDED).
   - **Classical `SyGuS` (`String / BitVec / Circuit`)**:
     - Direct inspection of `shraddhabarke/Probe/results/cvc4.csv` shows `CVC4` already solved `75/82` (`91.5%`, `7` timeouts; though several hard string tasks took `81s–495s` with massive bloated `ite` ASTs, e.g., `36462127.sl` `494.8s`, `43606446.sl` `241.1s`, `38871714.sl` `221.5s`), while `Euphony` solved only `23/82`.
     - More importantly, **`Duet` (Lee, POPL 2021)** — which already combines bottom-up `OE` enumeration + exact top-down witness propagation (`TDP`) — solved **`1,443 / 1,536` (`93.9%`)** across SyGuS `String + BitVec + Circuit` at `< 30s` average (vs `EUSolver` `1,258`, `CVC4` `987`)!
     - **Implication**: Any paper evaluating ONLY on `SyGuS String/BitVec` against `HySynth`/`Narcissus` while ignoring **`Duet`** and **`CVC5`** would face an immediate fatal rejection!

3. **Trap 3 CONFIRMED — `Herb-AI/Narcissus` Repo Is Currently 404 (Not Yet Public)**:
   - `https://github.com/Herb-AI/Narcissus` (listed in `arXiv:2608.25657`, Aug 2026) currently returns HTTP 404.
   - However, **`shraddhabarke/hysynth`** (with `70` SyGuS `larger-string` frozen `GPT-4o` completions in `sygus/larger-string-completions.gpt-4o-2024-05-13.json` + `160` ARC `GPT-4o` `n=100` generations in `dsl/v0_3/generations/gens_20241011_gpt-4o_n100/`), **`shraddhabarke/Probe`** (`string`, `larger-grammar`, `bitvec`, `circuit`, `hackers-delight`), **`SyGuS-Org/benchmarks`**, and **`michaelhodel/arc-dsl`** (400 verified reference solvers in `solvers.py`) are ALL live and public, and `Narcissus`'s 3-signal heuristic $H(r, p) = w_{\text{prefix}} H_{\text{prefix}}(r, p) + w_{\text{reuse}} H_{\text{reuse}}(r) + w_{\text{reg}} H_{\text{reg}}(r, p)$ is fully specified in `arXiv:2608.25657` and trivial to implement cleanly.

---

### 2.2 Audited Performance Table From `Narcissus` (Aug 2026 SOTA, `arXiv:2608.25657`, Budget = $10^6$ Programs or `300s`)

Every number below is extracted verbatim from Tables 1–12 and Section 4 of `https://arxiv.org/html/2608.25657`:

| Domain | Tasks ($N$) | 100% Grammar Expressible? | Raw LLM Valid (`all`) | Unguided `BFS` | `HySynth` (NeurIPS 2024, Static+BUS) | `Narcissus + BUS` (Aug 2026) | `Narcissus + Genetic` (Aug 2026) | **Unsolved Headroom vs 2026 SOTA** | Classical `Duet` / `Neo` Risk? |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---|
| **`DeepCoder (DC)`** (List DSL, `DeepSeek` / `Haiku`) | `100` | **YES (100%)** | `3–4%` (`7%`) | `10.0` | `20.0–22.0` | `26.0–28.0` | `30.6–32.6` | **`67.4–74.0%` UNSOLVED!** | **HIGH AUDIT PRIORITY**: `Duet` witness funcs explode on `FILTER`/`MAP`/`SCANL1`, **but `Neo` (PLDI 2018) evaluated on DeepCoder!** Need brutal check: does pure `Neo` already solve `>85%` of this exact DC suite? |
| **`Full ARC`** (`michaelhodel/arc-dsl`, `DeepSeek-Reasoner`) | `100` (from 400 train) | **YES (100% proven by `solvers.py`)** | `13%` (`15%`) | `<10%` | `12.0` (`10.0` gen) | `~40.0` | `40.0` | **`60.0%` UNSOLVED!** | `Duet` & `Neo` cannot easily run (`~160` non-invertible visual ops); **Risk**: writing sound abstract transfer functions for `160` ops is heavy engineering. |
| **`SyGuS SLIA`** (`GPT-4o`, HySynth subset) | `70` | **YES (100%)** | `17%` (`31%`) | `9.0` (enh) | `48.0` (AUC `36.9%`) | `49.0` (AUC `47.3%`) | `51.4` (AUC `49.6%`) | `18.6–22.0` (`27–31%`) | **HIGH RISK**: `Duet` (POPL 2021) + `CVC5` are extremely strong on standard SLIA (`CVC4` already `75/82` on Probe string, albeit slow/bloated). |
| **`SyGuS SLIA`** (`DeepSeek`, broader) | `100` | **YES (100%)** | `11%` (`20%` on 205) | `22.0` / `28.0` | `38.0` | `40.0` | `41.8` | `58.2%` | Same **`Duet` / `CVC5` mandatory baseline risk**! |
| **`PBE_BV_Track_2018`** (Bit-Vectors, **Regular** monolithic) | `587` | **YES (100%)** | `1%` (`11/753`) | `27.0` (`4.6%`) | `18.0` (`3.1%`) | `26.0` (`4.4%`) | `32.8` (`5.6%`) | **`94.4%` UNSOLVED** | **HIGH RISK**: `Duet` (POPL 2021) + divide-and-conquer / `ite` solvers dominate BV (`Duet` `1,443/1,536` combined). |
| **`PBE_BV_Track_2018`** (Bit-Vectors, **Divide-and-Conquer**) | `587` | **YES (100%)** | `1%` | `300.0` (`51.1%`) | `102.0` (`17.4%`) | `350.0` (`59.6%`) | `349.4` (`59.5%`) | **`237 / 587` (`40.4%`)** | Same **`Duet` / `CVC5` mandatory baseline risk**! |
| **`ARGA`** (Object-ARC, `dsl/v0_3`) | `160` | **NO (confounded!)** | `4%` (DS) / `11%` (4o) | — | `58` (4o, 10m) | beats HySynth | — | Confounded by DSL ceiling (`ARGA` admits!) | **Do NOT use as primary benchmark.** |

---

## 3. Complete Competitor & Baseline Contrast (Zero Bare Name-Drops)

1. **`Neo`** — Yu Feng, Ruben Martins, Osbert Bastani, and Işıl Dillig, *"Program Synthesis using Conflict-Driven Learning"*, **PLDI 2018**, `https://doi.org/10.1145/3192366.3192382` (early draft `arXiv:1711.08029` withdrawn).  
   - **Mechanism:** Top-down CDCL synthesizer using SMT-based deduction over abstract component specifications to identify minimal conflict cores and compute **Equivalence Modulo Conflict (`EMC`)**, learning conflict lemmas that prune all components failing for the same reason on R data wrangling (`Morpheus` tasks) and `DeepCoder` list manipulation.  
   - **Limitation / Contrast:** Purely top-down with heavy per-conflict SMT queries (`ms`-scale per check), **no bottom-up `OE` subprogram quotient table**, and **no LLM structural prior**.

2. **`Probe`** — Shraddha Barke, Hila Peleg, and Nadia Polikarpova, *"Just-in-Time Learning for Bottom-Up Enumerative Synthesis"*, **OOPSLA 2020**, `https://arxiv.org/abs/2010.08663`, `https://github.com/shraddhabarke/Probe`.  
   - **Mechanism:** Cost-guided bottom-up enumerative search with Observational Equivalence (`OE`) that updates a PCFG online whenever partial subprograms match a subset of I/O examples.  
   - **Limitation / Contrast:** Strictly unidirectional (bottom-up) and **positive-only**; never analyzes failures, never learns negative conflict classes, and has no backward goal propagation.

3. **`Duet`** — Woosuk Lee, *"Combining the Top-Down Propagation and Bottom-Up Enumeration for Inductive Program Synthesis"*, **POPL 2021** (PACMPL).  
   - **Mechanism:** Interleaves bottom-up `OE` enumeration of small expressions with top-down specification propagation (`TDP`) via operator inverse witness functions on SyGuS `String`, `BitVec`, and `Circuit` benchmarks (`1,443/1,536` solved, `<30s` avg).  
   - **Limitation / Contrast:** Strongest classical bidirectional baseline on invertible SyGuS tracks, **but** uses no LLM prior, performs no dynamic `EMC` conflict-class learning, and breaks down when DSL operators lack tractable exact inverse witness functions (e.g., higher-order `DeepCoder` `FILTER`/`MAP`/`SCANL1` or visual `arc-dsl` transforms).

4. **`Alford et al. (2021)`** — Simon Alford et al., *"Neural-Guided, Bidirectional Program Search for Abstraction and Reasoning"*, **Complex Networks 2021**.  
   - **Mechanism:** Combines `DreamCoder` library learning with neural-guided bidirectional search using explicit function inverse semantics on ARC / 24-Game / arithmetic puzzles.  
   - **Limitation / Contrast:** Requires hand-specified exact inverse semantics (infeasible for irreversible primitives) and performs no `EMC` conflict-driven failure-class pruning.

5. **`ARGA`** — Yudong Xu, Elias B. Khalil, and Scott Sanner, *"Graphs, Constraints, and Search for the Abstraction and Reasoning Corpus"*, **AAAI 2023**, `https://arxiv.org/abs/2210.09880`, `https://github.com/khalil-research/ARGA-AAAI23`.  
   - **Mechanism:** Object-centric graph abstraction + constraint acquisition + hashing + Tabu search over 160 Object-ARC tasks (`57/160` solved).  
   - **Limitation / Contrast:** Domain-specific graph DSL whose own authors acknowledge incomplete expressivity over the 160 tasks; no LLM prior and no general `OE × EMC` quotient coupling.

6. **`Bee Search` (JAIR 2023) & `Lifted Interpretation` (POPL 2024)** — Ameen & Lelis (JAIR 2023); Li et al., *"Efficient Bottom-Up Synthesis for Programs with Local Variables"*, **POPL 2024**, `https://arxiv.org/abs/2311.03705`.  
   - **Mechanism:** Advance bottom-up `OE` search via exact cost-space best-first enumeration (`Bee`) and simultaneous context lifting for lambdas/local variables (`Lifted Interpretation`).  
   - **Limitation / Contrast:** Strictly unidirectional bottom-up and positive-only; zero negative conflict-class exclusion and zero top-down goal contraction.

7. **`Guiding Enumerative Program Synthesis with LLMs`** — Li, Parsert, and Polgreen, **CAV 2024**, `https://arxiv.org/abs/2403.03997`.  
   - **Mechanism:** Injects LLM completions as weighted configurations into SyGuS enumerative solvers.  
   - **Limitation / Contrast:** Positive weighting only; zero negative conflict-class pruning or bidirectional meet-in-the-middle.

8. **`HySynth`** — Shraddha Barke, Emmanuel Anaya Gonzalez, Saketh Ram Kasibatla, Taylor Berg-Kirkpatrick, and Nadia Polikarpova, *"HYSYNTH: Context-Free LLM Approximation for Guiding Program Synthesis"*, **NeurIPS 2024**, `https://arxiv.org/abs/2405.15880`, `https://github.com/shraddhabarke/hysynth`.  
   - **Mechanism:** Induces a task-specific PCFG from LLM completions to guide bottom-up `OE` search across 299 PBE tasks (`160` ARGA, `70` SyGuS String, `69` Tensor where it reaches `96%`).  
   - **Limitation / Contrast:** Context-free PCFG drops syntactic context, strictly bottom-up and positive-only (`OE`), zero negative conflict learning (`EMC`), zero backward propagation.

9. **`Double-Ended Synthesis Planning`** — Yu et al. (MIT), **NeurIPS 2024**, `https://arxiv.org/abs/2407.06334`.  
   - **Mechanism:** Interleaves top-down goal search and bottom-up starting-material search via a learned goal-conditioned meet-in-the-middle distance in chemical retrosynthesis.  
   - **Limitation / Contrast:** Continuous neural planning distance without formal `OE`/`EMC` semantic equivalence classes or exact program execution soundness.

10. **`SOAR` (ICML 2025), `BES` (`arXiv:2507.14172`), `ProbeGen` (`arXiv:2502.18473`), `PIPS` (Oct 2025), `CRPS` (Apr 2026)** — Evolutionary LLM refinement/hindsight fine-tuning (`SOAR`), heuristic LLM forward/backward decomposition (`BES`), LLM counterexample clustering (`ProbeGen`), and heuristic anti-pattern/contrastive reflection (`PIPS`/`CRPS`).  
    - **Limitation / Contrast:** Require expensive test-time LLM calls or weight training and rely on heuristic natural-language feedback rather than sound microsecond algebraic equivalence classes (`OE × EMC`).

11. **`ReaComp`** — Naik et al., *"ReaComp: Compiling LLM Reasoning into Symbolic Solvers for Efficient Program Synthesis"*, **May 2026**, `https://arxiv.org/abs/2605.05485`.  
    - **Mechanism:** Uses coding agents offline to compile reasoning traces into domain-specific reusable symbolic solvers (`91.3%` PBEBench-Lite, `84.7%` PBEBench-Hard at zero test-time LLM cost).  
    - **Limitation / Contrast:** Compiles ad-hoc domain solver code via agentic engineering rather than providing a unified, sound dual-quotient (`OE × EMC`) bidirectional search algorithm.

12. **`Narcissus`** — Tilman Hinnerichs, Sebastijan Dumančić, and Neil Yorke-Smith, *"Narcissus: Program Synthesis Using Context-Aware LLM Approximations"*, **August 2026**, `https://arxiv.org/abs/2608.25657`.  
    - **Mechanism:** Keeps LLM proposals as syntax trees and scores top-down (genetic) or bottom-up (`BUS` beam) expansions via prefix alignment + fragment reuse + reachability regularization, beating `HySynth` across `SLIA`, `BV`, `DeepCoder`, `ARC`, and `ARGA` with zero search-time LLM calls.  
    - **Limitation / Contrast:** **100% positive-only heuristic ordering** — zero sound negative conflict-class exclusion (`EMC`), zero backward abstract goal propagation, and zero bidirectional meet-in-the-middle (`67–74%` unsolved on `DeepCoder`, `60%` unsolved on `ARC`, `40.4%` unsolved on `BV` D&C).

---

## 4. Proposed Core Mechanism Under Stress-Test: `Hegel-Quotient` (Bounded-`OE` Emptiness-Driven Microsecond `EMC` + Bidirectional Meet-in-the-Middle)

### 4.1 Why Naive "Bottom-Up + `EMC`" Is Unsound (Trap We Already Caught!)
In pure bottom-up `OE` search (`HySynth` / `Narcissus`), you generate complete sub-terms `p` from inputs `I` **without knowing the enclosing context `C[·]`**. Pruning a bottom-up term `p` simply because `p(I)` mismatches `O` (e.g., `len(p(I)) < len(O)`) is **UNSOUND** whenever an outer operator in `C[·]` can later increase length or add elements!

### 4.2 How `Hegel-Quotient` Couples the Two Quotients Soundly (Stalactite `T-` ↔ Stalagmite `T+`)
1. **Bottom-Up Stalagmite (`T+`: Bounded `OE` Quotient + Microsecond Abstract Signature Index)**:
   - Enumerate concrete subprograms from inputs `I` up to cost/depth bound $C_{\text{BU}}$, strictly deduplicated by exact I/O **Observational Equivalence (`OE`)**.
   - Index every surviving `OE` equivalence class representative ONCE by its **O(1) sound abstract signature** $\sigma(p) \in \mathcal{A}$ (computed in microseconds: e.g., for `DeepCoder`: per-example `(len, min, max, sign_mask, parity_mask, sorted_flag, elem_bloom/hash)`; for `SLIA`: `(len, char_alphabet_64bit_mask, prefix/suffix_hash)`; for `BV`: `(known_0_mask, known_1_mask, popcount_bounds)`), producing the exact bounded reachable signature set $\Sigma_{\text{BU}}(C_{\text{BU}})$.
2. **Top-Down Stalactite (`T-`: Context-Aware LLM Tree Prior + Backward Abstract Obligations)**:
   - Grow partial program skeletons $S[\square_1, \dots, \square_k]$ top-down from the goal $(I \to O)$ prioritized by the frozen context-aware LLM tree heuristic (`Narcissus`-style — notably, `Narcissus` itself observes that **top-down search naturally carries the exact syntactic context** that bottom-up search loses!).
   - Propagate sound backward abstract obligations $\mathcal{A}_{\text{req}}(\square_i)$ from $O$ down through operator abstract transfer functions (`K_human`: microsecond interval/bitmask/set-algebra pre-images — NO Z3 SMT calls in the inner loop!).
3. **Dual-Quotient Meet-in-the-Middle & Bounded-`OE` Emptiness-Driven `EMC` (The Key Algorithmic Novelty!)**:
   - **Case 1 (Static Abstract Impossibility — Budget-Independent Lemma)**: If $\mathcal{A}_{\text{req}}(\square_i) = \emptyset$ under static abstract reachability (`K_human`), extract the minimal abstract conflict core (e.g., applying a length-non-increasing operator when required length already exceeds input max length) and generalize via **microsecond `EMC`** to ban ALL DSL operators in the same static abstract conflict class at that slot/context.
   - **Case 2 (Bounded-`OE` Emptiness Trigger — Budget-Tagged Dynamic `EMC` Lemma!)**: Whenever a hole $\square_i$ has residual allowed cost budget $b_i \le C_{\text{BU}}$, query the Bottom-Up `OE` Abstract Signature Index $\Sigma_{\text{BU}}(b_i)$ in $O(1)$ bitmask operations:
     - **If $\mathcal{A}_{\text{req}}(\square_i) \cap \Sigma_{\text{BU}}(b_i) \neq \emptyset$**: **MEET IN THE MIDDLE!** Retrieve ONLY matching `OE` equivalence classes to fill $\square_i$ (zero re-enumeration of redundant syntax!).
     - **If $\mathcal{A}_{\text{req}}(\square_i) \cap \Sigma_{\text{BU}}(b_i) = \emptyset$**: The **exact emptiness of the bounded `OE` quotient** proves (with **100% soundness up to budget $b_i$**!) that NO program of cost $\le b_i$ can satisfy $\mathcal{A}_{\text{req}}(\square_i)$! Extract the minimal violating abstract constraint from $\mathcal{A}_{\text{req}}(\square_i)$ and store a **budget-tagged `EMC` lemma** $(\text{conflict\_req}, b_i)$ that immediately prunes ANY future top-down skeleton / sibling operator inducing an equal or tighter abstract obligation at budget $\le b_i$! *(If iterative deepening later raises $C_{\text{BU}}$, only lemmas with $b_i < C_{\text{BU}}^{\text{new}}$ are relaxed/re-checked; static lemmas remain permanent.)*

---

## 5. Pre-Registered 6-Arm Anti-Illusion Ablation Ladder (Zero Extra LLM Calls)

All guided arms (`C`, `D`, `E`, `F`) consume the **exact same frozen LLM proposals** (`0` LLM calls during search; identical timeout, hardware, and DSL interpreter):
- **Arm A (`Raw-LLM` / `Raw-Reflect`)**: Direct LLM proposals (`pass@K`) + iterative textual reflection under equal budget.
- **Arm B (`Unguided BU-OE`)**: Plain bottom-up `OE` enumeration.
- **Arm C (`HySynth`, NeurIPS 2024)**: Static context-free PCFG + bottom-up `OE`.
- **Arm D (`Narcissus`, Aug 2026 SOTA)**: Context-aware syntax-tree LLM prior + reachability regularization (`BUS` and `Top-Down` backends) — **100% positive-only**. *(Plus classical **`Neo`** on `DeepCoder` and **`Duet` / `CVC5`** on `SLIA`/`BV` as mandatory external references!)*
- **Arm E (`Arm D + Static Abstract Filter` — Killer Ablation)**: Adds fixed O(1) static `K_human` abstract pruning WITHOUT dynamic `EMC` conflict-class memoization and WITHOUT bounded-`OE` meet-in-the-middle emptiness feedback.
- **Arm F (`Hegel-Quotient`)**: Full Dual-Quotient (`T+` bounded `OE` signature index × `T-` context-aware top-down skeletons + microsecond static & budget-tagged `EMC` + meet-in-the-middle).

**Strict Go / Promotion Bar**: `Arm F` must achieve **strict wall-clock dominance** (higher solved count AND higher time-axis AUC under identical `1s–300s` wall-clock budget) over **BOTH `Arm D` (`Narcissus`) AND `Arm E` (static abstract filter)**, AND remain competitive/complementary against classical **`Neo`** (on `DeepCoder`) / **`Duet`** (on `SLIA`/`BV`), with **0% false pruning** verified exhaustively against ground-truth reference solutions!

---

## 6. Six Ruthless Stress-Test Questions for `6.3 Astra Pro` (Reply in English)

Please act as a brutal, zero-mercy **PLDI / NeurIPS / ICML senior reviewer** trying to **KILL** this idea **before** we write a single line of code (exactly as you successfully killed `Hegel-Cert` on `DynaCertBench` before implementation!). Please answer all six questions concretely and end with a clear **`GO` / `CONDITIONAL GO (Narrowed)` / `PIVOT` / `NO-GO`** verdict:

1. **Classical-Solver Strawman Check (`Neo` PLDI 2018 on `DeepCoder`, `Duet` POPL 2021 & `CVC5` on `SLIA`/`BV`)**:
   - `Narcissus` (Aug 2026) solves only `30.6–32.6 / 100` on `DeepCoder (DC)` and `350 / 587` on `PBE_BV_Track_2018` (`49–51 / 70` on `SLIA`).
   - **Hard Question**: Does classical **`Neo` (PLDI 2018)** ALREADY solve `85–95%` of `DeepCoder` in a few seconds, and does **`Duet` (POPL 2021)** ALREADY solve `90–95%` of `SLIA` and `BV`? If YES, would beating `HySynth` and `Narcissus` on `DeepCoder` / `SLIA` / `BV` be a **strawman victory** unless we directly beat `Neo` and `Duet` too? Which exact benchmark(s) (`DeepCoder` depth 4–6 / extended grammar, `SLIA` larger-grammar, `arc-dsl` core, or another 100%-expressible DSL) genuinely resist **BOTH** `Narcissus` (2026 LLM-prior positive-only SOTA) **AND** classical `Neo` / `Duet` / `CVC5`?

2. **Soundness & Expressiveness Attack on Bounded-`OE` Emptiness-Driven Microsecond `EMC`**:
   - Stress-test the exact mathematical mechanism in Section 4.2:
     - When propagating backward abstract obligations $\mathcal{A}_{\text{req}}(\square)$ through non-invertible higher-order operators (`MAP`, `FILTER`, `ZIPWITH`, `SCANL1` in `DeepCoder`, or `substr`/`replace`/`indexof` in `SLIA`, or `arc-dsl` transforms), are the sound over-approximate backward pre-images tight enough to fire often, **OR** do they quickly widen to $\top$ ("anything goes") after 1–2 layers so $\mathcal{A}_{\text{req}} \cap \Sigma_{\text{BU}}$ is almost never empty?
     - Is there ANY subtle **unsoundness trap** in generalizing a budget-tagged bounded-`OE` emptiness conflict via `EMC` (e.g., interactions between multi-hole argument dependencies, shared variables across sibling holes, or `ite` branches)?

3. **Killer Ablation Check (`Arm F` Dynamic `EMC` + Meet-in-the-Middle vs. `Arm E` Static Abstract Filter)**:
   - Even if sound abstract constraints prune heavily, will **dynamic `EMC` conflict-class memoization** (`Arm F`) actually deliver a meaningful **wall-clock** margin over **`Arm E`** (just checking static abstract bounds + direct `OE` lookup without learning conflict lemmas), OR will `Arm E` already capture 95% of the gain while `Arm F`'s lemma-index bookkeeping adds wall-clock overhead?

4. **Benchmarks & Scope Check (`DeepCoder` + `SLIA-Hard` vs. `michaelhodel/arc-dsl`)**:
   - Should `michaelhodel/arc-dsl` (`~160` primitives, `400` proven-expressible ARC-1 train tasks, `60%` unsolved by `Narcissus`) be **included** (and if so, how do we avoid cherry-picking hand-written abstract transfer functions for 160 primitives?) or **excluded** in favor of compact formal DSLs (`DeepCoder` + `SyGuS` + R/Table data wrangling)?

5. **Minimal Zero-Cost Falsification Pilot Design (1-Week Kill Switch)**:
   - If you judge **`GO`** or **`CONDITIONAL GO`**, specify the **exact smallest, cheapest, most falsifiable 1-week pilot** (exact domain, task count `N = 20–50`, exact abstract domain $\mathcal{A}$, exact baselines including `Arm D`, `Arm E`, and classical `Neo`/`Duet`, exact pass/kill numeric thresholds on **wall-clock** time and solved count) so we can kill the idea in 3–5 days if it fails!

6. **Two Concrete Alternative Directions (If Section 4.2 Fails Your Stress-Test)**:
   - If you judge **`PIVOT`** or **`NO-GO`** on `Hegel-Quotient` (Section 4.2), propose **≥2 concrete alternative formulations** (either a sharper mechanism inside quotient-class bidirectional synthesis OR an honest verdict that we should close this branch and focus on the already-accepted `Exit-2` paper / sibling `Hegel-O2O`).
