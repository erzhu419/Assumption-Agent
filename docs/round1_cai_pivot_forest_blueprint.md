# Round-1 Research Blueprint & Post-Step-B2 Audit Package
# Control-as-Inference Bidirectional Pivot Forest (`CAI-Pivot-Forest`) for Leak-Free Continual Theorem Proving in Lean 4.35.0

**Branch**: `feat/open-pivot-killscreen` (isolated worktree; Paper 1 `DPDT-v2` and closed `ALDD-v2` are permanently frozen with 0 bytes touched)  
**Target Artifact Scope**: Round-1 Pre-Scaling / Pre-Holdout External Audit (Local Forensic Audit + Strategic/Theoretical Kill-Argument Review)

---

## 1. Executive Summary & Origin Story (Honest Failure-to-Breakthrough Lineage)

Earlier symbolic continual-learning attempts (strictly collapsed Hegel-style summary trees, `M1`) failed because **low-variance forward generalization collapsed candidate hypotheses prematurely**, leaving downstream constraints nothing to intersect. Conversely, **high-variance flat memory retrieval (`M2` / K7d)** avoided premature collapse but suffered severe premise bloat and verifier timeouts.

Following a **Day-1 Physical Kill-Screen (Gate B-0)**:
- **Arena A (`SyGuS-Comp 2019 Inv_Track` + Z3 5.5.0, `N = 53`)** was **KILLED immediately**: Z3 single-call median latency (`4.93 ms`) was dwarfed by Python maintenance (`2,141 ms/task`, an upside-down `9.7×` tax), and pivot lifting tied flat K7d (`24.5%` vs `24.5%`). Evidence: `b0_killscreen/b0_arena_a_sygus_inv_report.json`.
- **Arena B (`Lean 4.35.0` leak-free continual stdlib theorem proving, `N = 125` across 5 modules)** passed **4/4 Kill-Screen gates**: strict `0/0` leakage (using each stdlib file's own exact `module`/`prelude`/`import` header + `#check` verification even against `Init.Grind` and `Init.Omega`), high verifier latency (`130–250 ms/call` vs `< 10 ms/thm` Python overhead = `>250×` positive economic leverage), and a `76.8%` causal compounding ceiling (`74.0%` on `HARD-4` non-Sublist). Evidence: `b0_killscreen/b0_arena_b_clean_verify.json`.

**Key Algorithmic Reformulation (Control-as-Inference Forward-Backward Intersection)**:  
Inspired by Levine (2018, *Reinforcement Learning and Control as Probabilistic Inference*, `arXiv:1805.00909v3`, CS 285 Lec-19 Slide 18), we replace rigid forward tree compression with a **high-variance forward hypothesis forest ($\alpha$)** intersected with **verifier-grounded backward hard/soft constraints ($\beta_{\text{hard}} \cdot \beta_{\text{soft}}$)** and **live error-driven frontier carving**, topped by a **3-level AST anti-unified macro tree (`GeneralProofMacroTree`)**:

$$\log \tilde{p}(a \mid s) = \log \alpha(s, a) + \log \beta_{\text{hard}}(s, a) + \frac{1}{\tau} Q_{\text{var}}(f_{\text{tac}}(a), p(a)) + \text{clip}\!\left(\frac{1}{\tau} Q_{\text{macro}}(s, m(a))\right) + \Delta\Phi(s \to s')$$

> **Honest Theoretical Boundary (No Decorative Math)**: Individual Lean kernel steps are deterministic (`rc == 0` or error). The **variational expected backup** (Levine Eq. 15/19, contrasting with optimistic max-backup Eq. 7) models **cross-theorem distributional uncertainty** in a continual stream where a lemma $p$ (e.g., `splitInTwo_fst`) may close one theorem quickly under `simp`/`forward` yet trigger 2.5s timeouts inside `grind` on subsequent theorems. Rather than claiming an exact continuous-control ELBO derivation, we treat Control-as-Inference as an **operational probabilistic-inference design principle** whose 4 concrete mechanisms are each causally ablated below.

---

## 2. Implemented System Architecture (4 Orthogonal Mechanisms)

All code lives in `cai_pivot_forest/`:
- `lean_env.py`: Leak-free Lean 4.35.0 runner, `#check` zero-leakage gate, multi-branch goal parser (`parse_lean_goals`), `#print` inductive constructor reflection, and verified signature caching (`verified_sig_as_cached_decl`).
- `cai_engine.py`:
  1. **`ForwardHypothesisForest` ($\alpha$)**: High-variance per-theorem multi-granularity store (keeps all proved theorems indexed by head/LHS/kind, lifts algebraic `refl`/`symm`/`trans` pivots, unary forward-chaining elimination rules `h : Prem → Conc`, and up to 6 diverse tactic schemas — contrasted against `M1_OldHegel` which collapses to 1 summary rule per `(primary_head, kind)`).
  2. **Fault-Isolated 1-Step Forward Fact Saturation**: Expands the *left* side of `⊢` via `first | (have _f := P_0 h; simp_all [...]) | ...` (plus 2-hop symmetry chains `P (symm h)`), isolating type mismatches per clause.
  3. **Backward Hard Filter ($\beta_{\text{hard}}$) + Tactic-Conditioned Variational Soft-Q ($\beta_{\text{soft}}$)**: Ranks pivots *separately* per tactic family (`simp`, `grind`, `rw_apply`, `forward`). Suppresses timeout-bloating pivots **only inside `grind`** (`timeouts >= 2` and `Q < -0.15`), never globally banning useful pivots.
- `upstream_index.py`: **Strictly Acyclic Upstream Premise Index** (parses ONLY files strictly in the transitive `import` DAG of the target module — `2,958` to `5,221` upstream theorems indexed in `< 200 ms`, `0%` target leakage). **Anti-Mirage Fairness Rule**: `UpstreamPremiseIndex` is given **EQUALLY** to `B0_Strong` and `M2_NoCarve_K7d` so no gain comes from giving our method extra library visibility.
- `unified_prover.py`:
  4. **Single Unified Best-First Potential Frontier + `RealErrorCarver` (Live Unconnected-Branch Carving)**: Every candidate family (base closers, relational graph docking, intersected pivots, forward saturation, higher-order implication docking, upstream bridge, double-induction split, and decomposition probes) lives in ONE priority queue. After every micro-batch of 4 parallel Lean calls, exact Lean 4.35.0 failure diagnostics (`Tactic \`constructor\` failed`, `Tactic \`cases\`/\`induction\` failed`, `Did not find an occurrence of the pattern`, `simp_all made no progress`, `No usable constraints found`, `grind` timeout) **live-carve untried dead branches** out of the remaining frontier before the next Lean batch. Progressing probes (`unsolved goals`) expand residual branches back into the same frontier weighted by structural residual potential $\Delta\Phi(s)$.
  5. **`GeneralProofMacroTree` (3-Level Hierarchical AST Anti-Unified Macro Tree — Tree RSI)**: Anti-unifies *every* winning tactic/proof tree across *any* module into canonical parameterized macro keys (`M_SIMP_PIVOTS`, `M_UNFOLD_DEF`, `M_CASE_UPSTREAM`, `M_CONSTR_FWD_SAT`, `M_FWD_SAT_SIMP`, `M_DOUBLE_IND_SPLIT`, etc.). Maintains online Variational Soft-Q at **Level 1** (`fine_shape = data_type|primary_head|iff|hyp|d2|ho`) and **Level 2** (`parent_concepts = DT+hyp, HEAD+iff, STRUCT`), blending `0.70 * Q_L1 + 0.30 * Q_L2`. Crucially, **1-step closers** receive bounded boost `[-0.35, +1.65]` (able to jump straight to Batch #1), while **2-step decomposition probes** (`is_probe=True`) receive tighter boost `[-0.25, +0.55]` capped below 1-step closers (`<= 4.35`) so probes compete among themselves and **never cause negative transfer by displacing 1-step closers**.

---

## 3. Complete Empirical Results (7-Arm Controlled Ablation, Equal Budget `MAX_CALLS = 20`)

Source ledger: `cai_pivot_forest/step_b2_ablation_report.json` (`N = 125` contiguous valid theorems across 5 Lean 4.35.0 stdlib modules; all `leak = 0/0`).

### Table 1: Overall (`N = 125`) and `HARD-4` (`N = 100`, excluding `List_Sublist`)

| Arm | Upstream Index? | OVERALL Solve (`N=125`) | HARD-4 Solve (`N=100`) | Calls / Thm (OVERALL) | Calls / Thm (HARD-4) | Lean ms / Thm (OVERALL) | Py Maint ms (`%`) | Carved Untried (`carv`) | Macro Guided Wins (`macW`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0_Strong`** (From-scratch + `#print` + per-branch) | **YES** | 41.6% (`52/125`) | 48.0% (`48/100`) | 13.41 | 13.25 | 2,090 ms | 8.85 ms (`0.42%`) | 0 | 0 |
| **`M1_OldHegel`** (Strict collapsed forward tree) | No | 40.8% (`51/125`) | 45.0% (`45/100`) | 13.90 | 14.13 | 3,118 ms | 0.54 ms (`0.02%`) | 0 | 0 |
| **`M2_NoCarve_K7d`** (High-var flat BM25, no $\beta$) | **YES** | 48.8% (`61/125`) | 56.0% (`56/100`) | 14.27 | 13.56 | 3,776 ms | 10.20 ms (`0.27%`) | 0 | 0 |
| **`M4_StepA`** ($\alpha$ + fwd sat + $\beta_{\text{hard}}$ + $\beta_{\text{soft}}$) | No | 61.6% (`77/125`) | 57.0% (`57/100`) | 11.93 | 12.99 | 3,394 ms | 0.72 ms (`0.02%`) | 0 | 0 |
| **`M5a_NoCarve`** (Unified Frontier + Depth-3 + Up, Carver OFF, Macro OFF) | **YES** | 63.2% (`79/125`) | 59.0% (`59/100`) | 10.98 | 11.89 | 2,882 ms | 10.23 ms (`0.35%`) | 0 | 0 |
| **`M5b_Carve`** (+ **`RealErrorCarver` ON**, Macro OFF) | **YES** | **65.6%** (`82/125`) | **62.0%** (`62/100`) | 10.86 | 11.75 | 2,618 ms | 9.87 ms (`0.38%`) | **177** (5/5) | 0 |
| **`M6_TreeRSI`** (+ **`RealErrorCarver` + `GeneralProofMacroTree` ON**) | **YES** | **67.2%** (`84/125`) | **64.0%** (`64/100`) | **9.97** | **10.95** | **2,371 ms** | **9.40 ms (`0.40%`)** | **170** (5/5) | **27** (5/5) |

**Strict Monotonic Causal Decomposition (`M6_TreeRSI` vs baselines)**:
- vs `B0_Strong (+Upstream)`: **`+25.6 pp` OVERALL / `+16.0 pp` HARD-4**, calls `-25.7%` (`13.41 -> 9.97`).
- vs `M1_OldHegel`: **`+26.4 pp` OVERALL / `+19.0 pp` HARD-4** (empirically confirms strict forward collapse fails!).
- vs `M2_NoCarve_K7d (+Upstream)`: **`+18.4 pp` OVERALL / `+8.0 pp` HARD-4**, calls **`-30.2%`** (`14.27 -> 9.97`), Lean wall-clock **`1.59×` faster** (`3,776 ms -> 2,371 ms`)!
- Isolated **`RealErrorCarver`** (`M5b` vs `M5a`): **`+2.4 pp` OVERALL / `+3.0 pp` HARD-4**, Lean wall-clock **`-264 ms/thm` (`-9.2%`)** (`-360 ms/thm` on HARD-4), carving `177` untried branches across all 5/5 modules!
- Isolated **`GeneralProofMacroTree`** (`M6` vs `M5b`): **`+1.6 pp` OVERALL / `+2.0 pp` HARD-4**, calls **`-0.90c/thm` (`-8.3%`)**, Lean wall-clock **`-247 ms/thm` (`-9.4%`)**, firing `27` guided wins across all 5/5 modules!

### Table 2: Per-Module Breakdown (Zero Negative Transfer on 5/5 Modules!)

| Module (`N=25` each, `leak=0/0`) | `B0` | `M1` | `M2` | `M4_A` | `M5a_NoCarve` | `M5b_Carve` | `M6_TreeRSI` | `M6` Calls (`M5a->M5b->M6`) | `M6` Lean ms (`M5a->M5b->M6`) | `M6` `carv` / `macW` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Init/Data/List/Sublist.lean` | 16.0% | 24.0% | 20.0% | 80.0% | 80.0% | 80.0% | **80.0%** | `7.4 -> 7.3 -> 6.0` | `1519 -> 1640 -> 1207` | `9` / `9` |
| `Init/Data/Array/Lemmas.lean` | 80.0% | 60.0% | 84.0% | 60.0% | 64.0% | **76.0%** | **84.0%** | `10.9 -> 10.8 -> 8.5` | `2493 -> 1939 -> 1633` | `26` / `7` |
| `Init/Data/List/Perm.lean` | 28.0% | 32.0% | 44.0% | 68.0% | 68.0% | 68.0% | **68.0%** | `10.8 -> 10.7 -> 10.6` | `2122 -> 2001 -> 1778` | `31` / `3` |
| `Init/Data/List/Sort/Lemmas.lean` | 32.0% | 36.0% | 44.0% | 44.0% | 48.0% | 48.0% | **48.0%** | `12.4 -> 12.2 -> 11.4` | `2641 -> 2627 -> 2463` | `42` / `5` |
| `Init/Data/List/Pairwise.lean` | 52.0% | 52.0% | 52.0% | 56.0% | 56.0% | 56.0% | **56.0%** | `13.5 -> 13.3 -> 13.2` | `5633 -> 4882 -> 4771` | `62` / `3` |

*(Candid Note on `Array_Lemmas`: `M2` with `UpstreamPremiseIndex` also reaches `84.0%` (`10.20c`, `2,369 ms`), whereas `M6_TreeRSI` matches `84.0%` at `8.48c` (`-16.9%`) and `1,633 ms` (`-31.0%`), and demonstrates a clean staircase `M5a 64% -> M5b 76% -> M6 84%` inside the unified solver. On the other 4 modules, `M6` beats `M2` on solve rate by `+60 pp`, `+24 pp`, `+4 pp`, and `+4 pp` respectively.)*

---

## 4. Known Weaknesses & Self-Identified Potential Kill-Arguments (100% Transparent Disclosure)

Before scaling to a large Holdout benchmark, we explicitly flag **6 potential reviewer attacks** we already spotted in our own codebase:

1. **Signature Caching via `axiom` (`lean_env.py:verified_sig_as_cached_decl`)**:
   - Currently, AFTER a theorem is kernel-verified (`rc == 0` with `0 sorry`), we append its verified signature as `axiom _b1_<name> ...` to avoid re-running earlier tactic proofs on every subprocess call (equivalent to opaque `.olean` imports).
   - **Planned Hardening**: Add a mandatory **End-to-End Zero-Axiom Full-File Replay Certifier** that writes all proved theorems with their actual `:= by <proof>` bodies into one clean `.lean` file and verifies `rc == 0`, `0 sorry`, `0 axiom` with `lean`! (Also verify `M1` didn't receive `UpstreamPremiseIndex` — should we also run `M1 + UpstreamIndex` so EVERY baseline has identical library visibility?)
2. **Residual Domain-Specific Conveniences (Generalization Risk on Unseen Holdout)**:
   - `run_step_b_ablation.py` passes per-module `ind_rels` (`("List.Perm",)` etc.) to `discover_inductive_constructors`. **Fix**: Auto-discover inductive types dynamically from initial goal/hypothesis head symbols via `#print` so ZERO per-module manual metadata is passed!
   - `unified_prover.py` / `step_b_modules.py` contains `prefer_ns="List"` and `simp only [List.mem_toArray] at h` in `M_CASE_UPSTREAM`, and `M_DOUBLE_IND_SPLIT` is a fixed 2-variable induction+split skeleton (`induction $D0 generalizing $D1; · simp_all; · induction $D1; ...`). **Question for Reviewers**: How aggressively must we generalize these (e.g., auto-discovering wrapper-to-carrier bridges via `#print` structure fields + learning multi-step macro bodies genuinely via AST extraction rather than fixed candidate templates) so unseen Holdout modules (`Nat`, `Int`, `Option`, `BitVec`, `ByteArray`, `Std.Data.*`) cannot be attacked as "handcrafted List/Array heuristics"?
3. **Budget & Tactic-Atom Fairness**:
   - Our multi-branch scripts and `first | ... | ...` compound tactics pack multiple alternatives into 1 Lean subprocess call (`MAX_CALLS = 20`). Although `B0` and `M2` ALSO use `first | ...` per-branch closers and `UpstreamPremiseIndex`, a harsh reviewer might ask: *"Is `M6` just packing more tactics into each `first | ...` call than `B0`/`M2`, or does `M6` ALSO win under **EQUAL WALL-CLOCK TIME BUDGET** (e.g., `1.5s / 2.5s / 5.0s` per theorem) and **EQUAL ATOMIC TACTIC COUNT**?"*
   - Note that `M6` ALREADY runs faster in total Lean wall-clock (`2,371 ms`) than `M1` (`3,118 ms`), `M2` (`3,776 ms`), `M4` (`3,394 ms`), `M5a` (`2,882 ms`), and `M5b` (`2,618 ms`), and is within `13%` of `B0` (`2,090 ms`) while solving `+25.6 pp` more theorems! Still, plotting **Solve Rate vs Equal Wall-Clock Time** and **Solve Rate vs Atomic Sub-Tactic Evaluations** will completely kill the "`first |` packing" critique.
4. **Dev-Only Sample Size (`N = 125`, 5 Modules) & Order Sensitivity**:
   - All 5 current modules were inspected during Step A / Step B development — they MUST now be frozen strictly as **Dev**.
   - **Planned Confirmation Benchmark**: Freeze all hyperparameters/templates on Dev, then evaluate blind (zero edits) on **`N = 300–500` unseen Lean 4.35.0 stdlib theorems** across 12–20 unseen modules (spanning `List.*`, `Array.*`, `Option`, `Nat`/`Int`, `BitVec`, `Std.Data.*`), PLUS test **reversed / shuffled / curriculum-perturbed theorem orderings** to measure continual compounding robustness!
5. **Symbolic-Only vs Hybrid Neural-Symbolic Positioning (Top-Venue Bar)**:
   - Right now our prover is 100% deterministic symbolic + online Control-as-Inference learning (runs fast on CPU, `0` GPU required, `0` LLM API cost, `0%` pretraining contamination!).
   - **Critical Strategic Question for Reviewers**: For a top venue (NeurIPS / ICML / ICLR / AAAI / IJCAI / CAV / ITP), is a **pure verifier-grounded symbolic CAI continual prover** (paired with stronger symbolic baselines like Lean `grind`/`omega`/`aesop` if available + DreamCoder-style flat macro baseline + ReProver/BM25 retrieval baseline) strong enough as a standalone paper, OR should we **ALSO** add an experiment where `CAI-Pivot-Forest` wraps a **local open-weights neural tactic generator** (we have a local RTX 4060 8GB GPU capable of running 1.5B–7B quantized Lean provers, or ReProver/DeepSeek-Prover-V1.5-7B-4bit) as the high-variance $\alpha$ generator while our backward carving $\beta$ + `RealErrorCarver` + `GeneralProofMacroTree` act as the continual inference-time library/search controller?
6. **Persistent Lean Server vs Subprocess Spawning**:
   - Currently each Lean call spawns a fresh `lean` subprocess (`~130–250 ms`). Using a persistent Lean REPL / Pantograph / Lean-server worker could cut per-call startup overhead — though note this affects ALL arms equally, and we should check whether subprocess isolation is actually cleaner for timeout/leakage safety.

---

## 5. Specific Questions Requested From External Reviewers

Please act as a **hostile, top-tier area chair / reviewer** and evaluate BOTH our **current code/results (`Step B-2`)** AND our **Round-1 -> Holdout Scaling Plan**:

1. **Kill-Argument Audit (Fatal Flaws First)**: What are the top 3–5 kill-arguments that would cause a NeurIPS/ICML/ICLR reviewer to reject this paper even if Holdout (`N = 400`) matches our Dev numbers (`+15–25 pp` vs `B0`, `+8–18 pp` vs `M2`, monotonic `M5a -> M5b -> M6`)?
2. **Code & Experimental Integrity Check**:
   - Are there ANY hidden leakage channels, unfair baseline handicaps (e.g., `M1` lacking `UpstreamPremiseIndex`, `first |` tactic packing asymmetry, `axiom` caching edge cases), or over-engineered templates (`List.mem_toArray`, `M_DOUBLE_IND_SPLIT`, `prefer_ns="List"`) that we MUST eliminate BEFORE running the frozen Holdout?
3. **Theoretical Framing Verdict**: Should we keep the **Control-as-Inference ($\alpha \cdot \beta_{\text{hard}} \cdot \beta_{\text{soft}}$ + `RealErrorCarver` + `GeneralProofMacroTree`)** framing as our central unifying contribution (with an explicit deterministic-kernel / cross-task stochasticity disclaimer), OR tighten/reframe the mathematical theory (and if so, what exact theorem/proposition or formalization is genuinely non-decorative and provable)?
4. **Pure Symbolic vs Hybrid Neural-Symbolic ($\alpha = \text{LLM/Prover}$ + $\beta = \text{CAI Carver/MacroTree}$)**: Given our local compute (`WSL CPU + RTX 4060 8GB` + access to Lean 4.35.0 stdlib), which path gives the highest acceptance probability and cleanest scientific claim for Paper 2?
5. **Exact Round-1 Acceptance Contract**: Give us a crisp, concrete checklist of **P0 Must-Fixes before Holdout** and **Holdout Confirmation Criteria** (number of unseen modules/theorems, required baselines, equal-wall-clock & equal-atomic-tactic plots, zero-`axiom` replay certifier, ordering ablations).
