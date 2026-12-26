# 61-Route Three-Wave Empirical Meta-Audit & 2026 Frontier Literature Synthesis

**Respond strictly in English.**

## 1. Verbatim Provenance & Frozen Isolation Anchors
- **Repository URL:** `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch:** `feat/hegel-bidir-align-sr`
- **Base Pushed Commit:** `605854f3adae82d8ce5b693b41425a5bdf8b67c7` (this dossier is committed & pushed directly on top)
- **Frozen Sibling Lines (`0` modified bytes strictly enforced):**
  - `Hegel Machine/` (`feat/hegel-2d-hybrid @ 60ccfe5b4ed5f7c991e60fafd3db139d23230287`, 61-page unified 2D Hegel monograph)
  - `exp/exit2-audit-toolkit @ 0f5d4a92b5fa841634e368e0d61e01cf410664e7` (Cycle 42 Exit-2 Pre-Experiment Audit Artifact, accepted Turn 24)
  - `feat/hegel-o2o-universal` (parallel flagship: `Qwen3-4B` RLVR weight training + ATMS belief revision + Schema Lifting under silent distribution shift; D4 strictly sealed)
- **Thread Reuse Note:** Continuing canonical `hegel-quotient-code-gpt` (`6.3 Astra Pro` max, Turn 3) so prior rulings on Track 6 (`Hegel-Quotient` `PIVOT`) and Track 7 (`Hegel-RelSQL` `NO-GO`) remain in active context.
- **Account & Model Integrity:** All 61 local empirical probes were executed independently by **`Codex gpt-6.3-astra @ ultra`** across authorized accounts (`erzhu419-gmail` + `zl701465`, strictly `0` calls on `erzhu419-me`), with **`0` failures**, **`0` false pruning violations**, and **`git status` clean** (all tournament artifacts live in gitignored `workflow/01_brainstorm/{route20_tournament,wave2_escape_tournament,wave3_frontier_breakthrough}/`).

---

## 2. Original Conception & Closed Pre-Tournament Tracks (Tracks 1–7)
The user's original thesis beyond `Hegel-2D-Hybrid`:
> Under information scarcity and expensive verification, replace item-by-item enumeration with **class-by-class construction (`T+`)** coupled to **shared-failure-class exclusion (`T-`)** — summarizing common failure patterns across failed candidates so entire doomed families are skipped — anchored by **human scientific/mathematical principles (`K_human`)**, while remaining general enough to compare against modern RSI / discovery systems (*Dream-RSI*, *The Trinity*, categorical self-revising systems).

Seven tracks were closed *before* this 61-route tournament (do not re-propose them under a new name):
1. `M-CFG` SAT/CNF (`d0c3b34c1`): LRAT proof tax exceeded online savings; lost to fixed solvers.
2. `20×15` JSSP (`b93da9be3`): lost to unlearned `shared_incumbent_portfolio`.
3. Cheap `1 ms` symbolic regression (`c824f7886`): `arm4_bidir_prior` tied `ReEvo Raw-Reflect`; heuristic `CLIFF` false positives.
4. Low-dim Path B active hypothesis discrimination (`4a2c3ed68`): lost to geometric `space_filling`.
5. `Hegel-Cert` / `DynaCertBench` (`020c1c7ae`): API timeouts + trivial quadratic barrier.
6. `Hegel-Quotient` (`DeepCoder` / `SyGuS` / `Object-ARC`, `20bfb68f2`, Turn 1 `PIVOT`): `Simba` PLDI 2023 overlap; same-point `Arm F` vs `E1/E2` zero-extra-rejection theorem; `DryadSynth` POPL 2024 `753/753` BV saturation; `Probe` `6/70` missing-var unrealizable SLIA files; `arc-dsl` DAG/higher-order structure.
7. `Hegel-RelSQL` (`OutSystems/CUBES` positive-witness SQL, `605854f3a`, Turn 2 `NO-GO`): SIGMOD 2014 (`Shen et al.`) / SIGMOD 2018 (`FastQRE`) / VLDB 2018 (`REGAL+`) prior-art collision; SQLite soundness counterexamples (`P0-A` quotient substitutability; `P0-B` bag multiplicity non-monotonicity); `30`-row median tables.

---

## 3. Complete 3-Wave `61/61` Quantitative Empirical Ledger

Every route built a **self-contained, deterministic, real-evaluator Python probe** (`numpy`/`scipy`/`sympy`/`networkx`/`ortools`/`pysat`/`torch`/`sklearn`/`sqlite3`/`pandas`; NO `time.sleep`, NO fake coin-flips, NO crippled baselines) and ran an adversarial self-audit checking: (1) prior-art collision, (2) escape from same-point `Arm E`, (3) soundness (`false_pruning_violations == 0`), (4) Amdahl cost break-even (`r > W/H`), and (5) public benchmark headroom.

### Wave-Level Summary Table

| Wave | Routes | Verdict Breakdown | Escaped `Arm E` | Core Lesson (Why It Passed or Failed) |
|---|---:|---|---:|---|
| **Wave 1** (`R01`–`R25`, incl. 5 synthetic `Hegel-O2O` routes `R21`–`R25`) | `25` | `25` `KILL_DOMINATED_BY_E` (scores `3.33–4.33`) | **`0/25 (0%)`** | Small enumerable white-box spaces + deterministic hard deletion over facts reachable by a direct same-point indexed `Arm E` -> **`unique_rejections_beyond_e = 0` everywhere**. Even `R12` (bidirectional e-graph showing `F/E=0.08` vs unidirectional `E`) collapsed to `wall ratio = 1.0038` (CI spans 1.0) once `E` got matched bidirectional scheduling. |
| **Wave 2** (`W01`–`W20`, 4 Anti-`E` Escape Families) | `20` | `15` `KILL_DOMINATED_BY_E` · `4` `KILL_PRIOR_ART` · `1` `KILL_CHEAP_ORACLE` (scores `3.50–5.83`) | **`5/20 (25%)`** | **Family A** (`W01`–`W05`, conformal demotion with deferred queue, `0` permanent false prunes) still tied/lost to a fair positive/neighbor ranker `Arm E` even with `0%` exact cache hits. **Families B/C/D** (`W07`, `W12`, `W14`, `W17`, `W18`) broke `Arm E` cleanly (`7×–36×` speedups!), exposing the **Exact-Index vs. Classical-Reduction Pinch**. |
| **Wave 3** (`F01`–`F16`, **5-arm protocol** adding explicit Classical Prior Art **`Arm C`**!) | `16` | `1` `KILL_DOMINATED_BY_E` · **`15` `KILL_PRIOR_ART`** (scores `4.50–5.83`) | **`15/16 (94%)`** | Almost every route broke `Arm E` AND many beat classical `Arm C` on oracle calls/modeled speed with `0` false prunes — yet self-audit caught classical mathematical equivalences (strided/concrete posting joins, interval/matrix Lipschitz cylinders, moment recovery, length-limited prefix coding, static/rejection-sampling filters). |

### Key Empirical Highlights — Top Mechanisms Across Waves 2–3

| ID | Route & Mechanism | Score | Verdict | Key Exact Quantitative Metrics (All `FP = 0`) | Exact Kill Critique (Why Not `SURVIVE_*` Yet) |
|---|---|---:|---|---|---|
| **`F13`** | `grammar_compiled_failclass_mask_o2o` (`T-` compiled into live autoregressive token mask $\mathcal{G}_{t+1}=\mathcal{G}_t\setminus\mathcal{L}(C_t)$) | `5.83` | `KILL_PRIOR_ART` | `24` inst / `96` trials: **`689` unique skips vs `E`**, **`F/E = 0.0809` calls (`41.45×` modeled speedup!)**; vs rejection-sampling `C`: **`20.77×` modeled speedup** under per-token LLM generation cost! (`F/C = 1.0493` calls, local `0.323×`) | Toy cached finite-state generator allowed `C` to reuse candidate rows for free (`0` gen cost); real autoregressive neural token-cost (`torch` GPU/CPU forward passes) was NOT yet measured! Also needs comparison vs `gproj` (`arXiv:2607.18357`) and `GAD`. |
| **`F12`** | `factorized_hybrid_conflict_cylinders` (`2^k` discrete core × low-dim continuous cylinder) | `5.83` | `KILL_PRIOR_ART` | `18/18` solved: **`179` calls vs `E=345 / C=400 / D=462 / B=2,669`** (`F/C=0.4475`, `F/E=0.5188`, `1.98×` / `1.75×` modeled; `135` unique skips vs per-mode `C`) | Interval propagation + guarded bound disjunction (MCSAT / Cylindrical Algebraic Coverings family) subsumes polynomial cases; non-polynomial black-box ODE/control not tested. |
| **`F07`** | `multi_outcome_syndrome_probes` (exact linear/rational conservation residual probes) | `5.67` | `KILL_PRIOR_ART` | `216` inst: exact circuits **`484` calls vs `E=20,029 / C=2,006 / D=2,030`**; overall `F/C=0.8345`, `F/E=0.0836`, **`9.86×` local / `11.92×` modeled vs `E`**, `1.10× / 1.20×` vs `C` | Classical moment recovery / compressed sensing explains exact-circuit gains; distorted/noisy strata favored binary Hwang `C` (`123/216` instances). |
| **`F06`** | `correlated_block_group_test_o2o` (shared-root DAG subtree pooling) | `5.67` | `KILL_PRIOR_ART` | `72` inst: **`12,105` calls vs `C=13,642 / D=13,269 / E=43,008`** (`F/C=0.8873`, `F/E=0.2815`; `0` FP over `215,040` labels) | Disjoint blocks recovered all but `2` of `2,422` calls saved over `C`; community pooling prior art; `C` won `34/36` scattered/count-shift cases. |
| **`F08`** | `budget_constrained_decision_group_test` (pool strictly across rival repair-decision classes) | `5.50` | `KILL_PRIOR_ART` | Tight budget `240` inst: **`240/240` certified vs `D=233 / C=109 / E=3 / B=0`** (`0` FP over `225,020` checks) | Single-label exact problem reduces to classical length-limited prefix coding; mixed-repair fault sets break the one-label guarantee. |
| **`F01`** | `lossy_quotient_mitm_o2o_lift` (abstract/interval backward cone MITM for `clip/mod/abs` ops) | `5.50` | `KILL_PRIOR_ART` | `16` inst: **`F/E=0.0364` (`12.91×` wall / `22.56×` mod vs `E`, `3,484` unique skips)** | Concrete posting-list intersection (`C`: `17,562`) beat strided-hull abstraction (`F`: `27,090`, `1,563` conflict refinements). |
| **`W12`** | `bidir_mitm_o2o_schema_composition` (Wave 2 plain bidirectional schema-lift join) | `5.83` | `KILL_PRIOR_ART` | `16` tasks: **`F/E=0.028` calls (`23.60×` wall / `35.69×` mod vs `E`, `9,066` unique skips)** | Plain classical midpoint join reproduced all `9,066` rejections faster (`0.0267 s` vs `0.0384 s`). |
| **`W17`** | `adaptive_group_testing_o2o_probes` (Wave 2 exact-`k` pooling) | `5.50` | `KILL_PRIOR_ART` | `768` cases: **`F/E=0.045` (`6.82×` wall / `21.90×` mod vs `E`)** | Classical Hwang (1972) binary splitting tied `F` (`45,866` vs `45,835`, 95% CI spans 0). |

*(All other routes — Wave 1 `R01–R25`, Wave 2 `W01–W11,W13–W16,W18–W20`, Wave 3 `F02–F05,F09–F11,F14–F16` — produced complete `probe.py`, `probe_results.json`, `verdict.json`, and `report.md` confirming the exact same pinch. Zero routes fabricated wins.)*

---

## 4. Live 2024–2026 Web-Verified Literature Contrast (No Bare Name-Drops)

1. **`gproj` — Zhang, Zhao et al., *Decode-Time Grammars: Constrained LLM Generation over a Refinement Order of Grammar Fragments* (`https://arxiv.org/abs/2607.18357`, July 2026):**
   - *Mechanism:* Replaces static precompiled grammars with dynamic runtime-environment-bound grammar fragments $\Gamma$, instantiating reference slots on the fly so LLMs cannot emit undeclared "ghost references" (variables, SQL columns, buffers) across TileLang, SQL, and P4.
   - *Gap vs. `F13` (`CE-Compiled Subtractive Constrained Decoding`):* `gproj` is **single-pass environment binding** (positive admissibility from $\Gamma$); it does **NOT** compile iterative cross-attempt **semantic verifier counterexamples** into minimal negative failure-class DFAs subtracted from the active grammar ($\mathcal{G}_{t+1} = \mathcal{G}_t \setminus \mathcal{L}(C_t)$), nor does it analyze GAD distribution distortion under repeated subtraction.
2. **Grammar-Aligned Decoding (`GAD`, 2024–2026, OpenReview / arXiv):**
   - *Mechanism:* Corrects probability-distribution distortion introduced by hard token masking during static grammar-constrained decoding (GCD) by estimating expected-future mass / adaptive sampling so outputs match the unconstrained LLM distribution conditioned on grammar validity.
   - *Gap vs. `CE-GAD` (`F13` extension):* Addresses a **fixed static grammar $\mathcal{G}_0$**; does not handle **online iterative counterexample subtraction** $\mathcal{G}_0 \to \mathcal{G}_1 \to \dots \to \mathcal{G}_t$ or prove zero false exclusion + distribution-preserving reweighting across repair turns.
3. **`GLRMask` & `Dgrammar` (2026, `glrmask.com` / ACL Anthology / OpenReview):**
   - *Mechanism:* `GLRMask` precompiles parser dependencies into Deterministic Weighted Automata for sub-microsecond mask generation; `Dgrammar` uses incremental prefix checking and tail repair for diffusion LLMs (`~5.8×` faster structured JSON).
   - *Gap:* Both accelerate **static syntactic constraint enforcement**, not semantic failure-class learning or cross-turn exclusion.
4. **Cho, Lee & Lee, *Distance-Guided Search in Program Synthesis with Imperfect LLM Solutions* (ICSE 2026):**
   - *Mechanism:* Builds on `Trio` bidirectional functional program synthesis using an anti-unification distance metric from an imperfect LLM output to prioritize top-down candidates and nearby bottom-up subexpressions.
   - *Gap:* Uses the LLM output strictly as a **positive proximity target**, with no negative shared-failure-class compilation or subtractive decoding mask.
5. **MCSAT / Cylindrical Algebraic Coverings / `VIRAS` (`cvc5`, `Yices2`, 2024–2026):**
   - *Mechanism:* Conflict-driven geometric cylinders/sections/sectors generalize polynomial real/mixed-integer infeasibility into conflict clauses (`F12` overlap on polynomial/interval fragments).
   - *Gap:* Assumes white-box algebraic/polynomial constraints; does **not** directly handle transcendental black-box ODE rollouts or expensive neural proposals.
6. **Classical Baselines (`Dorfman 1943`, `Hwang 1972`, `Kuffner & LaValle 2000`, `Holte et al. MM 2016`, `Chen et al. NBS 2017`):**
   - Account for `W17` (exact-`k` binary splitting), `W14/F15` (bidirectional search / `A*`), `W12` (concrete midpoint join), and `F08` (single-label prefix coding).

---

## 5. Specific Strategic Decisions & Clean-Slate Design Requested from `6.3 Astra Pro` (Max)

We are actively running a 6-probe **Wave 4A** batch right now in parallel (`P01`: real PyTorch autoregressive `CE-mask` vs `gproj`-style static GCD; `P02`: `CE-GAD` distortion reweighting; `P03`: real `sqlite3` + PyTorch subtractive SQL mask; `P04`: non-polynomial transcendental hybrid variational cylinders; `P05`: noisy/mixed-label decision group testing; `P06`: formal phase-diagram verification of the *Exact-Index Subsumption vs. Pre-Generation Subtraction* boundary).

Please give a sharp, brutally honest, actionable ruling answering **all 4 questions**:

1. **Verdict on `F13` → `CE-Compiled Subtractive Constrained Decoding + GAD Alignment` (`CE-GAD`)**:
   - Once tested on **real autoregressive LLMs** (where $H_{\text{gen}} \sim 1\text{–}10\text{ s}$/rollout makes post-hoc `Arm C` rejection sampling genuinely expensive!), does iterative $\mathcal{G}_{t+1} = \mathcal{G}_t \setminus \mathcal{L}(C_t)$ + GAD-style distribution alignment clear a **real NeurIPS / ICML / PLDI 2026 novelty bar** beyond `gproj` (`arXiv:2607.18357`), `GAD`, `GLRMask`, `CEDAR`, and `CEGIS` prompt retries?
   - Name the **exact killer baseline** (e.g., `gproj` + prompt-listed banned patterns vs. logit-level DFA subtraction) and **exact mathematical failure mode** (e.g., DFA state blowup, semantic generalization unsoundness, probability collapse under repeated subtraction) that could still kill `CE-GAD`.
2. **Triage of `F12`, `F08`, `F07`, `F06`, `W12`**:
   - Are ANY of these worth pursuing as standalone papers (under non-polynomial / noisy / mixed-label extensions), or should all 5 be strictly demoted to engineering accelerators inside `feat/hegel-o2o-universal`?
3. **Clean-Slate ("另起炉灶") Breakthrough Brainstorm — 3 to 5 Genuinely Fresh 2026 Mechanisms**:
   - Given the **61-Route Empirical Pinch** (Wave 1 proved deterministic `T-` collapses to `Arm E`; Wave 3 proved pure symbolic escapes collapse to 1972 classical prior art), propose **3–5 radically distinct, non-colliding candidate paradigms** that preserve the user's core spirit (*bidirectional `T+ ↔ T-`, class-by-class enumeration, shared-failure-class exclusion, and/or human-axiom alignment `K_human`*) while escaping **BOTH `Arm E` AND classical 1972 solvers**.
   - For each proposed paradigm, specify: (a) formal `T+/T-/K_human` coupling, (b) exact escape from `Arm E` and nearest 2024–2026 prior art, (c) real public unsaturated benchmark, (d) concrete 1-week executable falsification probe, and (e) the #1 kill risk.
4. **Publication Positioning Verdict**:
   - Rank: (A) positive neural-symbolic paper (`CE-GAD` on real LLM constrained synthesis/repair), (B) one of your fresh clean-slate paradigms from Q3, (C) a rigorous *Theory + 61-Probe Empirical Boundary* paper (*When Does Bidirectional Failure-Class Pruning Beat Exact Indexing?*), or (D) fold top accelerators into `feat/hegel-o2o-universal` and sunset this side branch. Be merciless about venue competitiveness and compute ROI.
