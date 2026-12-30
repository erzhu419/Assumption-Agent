# Phase-1 Blueprint: Violation-Guided Routing vs. Certified Pruning in Finite-Budget Physical Co-Design

**Date**: 2026-12-31  
- **Status**: `GO_BUILD` (Updated post-`6.3 Astra Pro` review `workflow/07_phase1_blueprint/06_gpt_phase1_blueprint_review.md` & triage `04_triage_decision.md`; verified by `phase1_cut_checks.py`)  
**Target**: A rigorous, unconfounded mechanism paper resolving *why* and *when* certified resource-floor cuts (`Proposition A`) and top-down optimistic bound-sorting fail to beat pure violation-guided routing (`A2_cert_routing`) under finite-budget physical co-design—and testing whether conjunctive multi-pocket cut-sets recover positive marginal value when topology scale and support combinatorics grow.

---

## 1. Repository Provenance & Frozen Isolation (Anchor 1)

- **GitHub Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/bound-and-lift-phase1` (branched from frozen Phase-0 `HEAD`)
- **Frozen Phase-0 Base Commit**: `723d2d1bd51ab079c1a8edb45978a43dd520aa83` (`feat/bound-and-lift-phase0`, `SCHEMA_VERSION = 6`, `307/307` tests passing locally and on HPC `node002` with `-W error`)
- **Worktree**: `/home/erzhu419/mine_code/Asumption Agent/.worktrees/bound-and-lift`
- **Reusable Existing Code Inventory**:
  - `bound_and_lift/core/{types.py, engine.py, stats.py, interval.py}` — equal-CPU-budget engine, disjoint ledger, exact interval & conic dual verification, paired max-`t` bootstrap.
  - `bound_and_lift/arenas/{arena1a_rijke.py, arena2_opamp.py, arena3_grid.py}` — three verified physical arenas with `refine()`, `extract_violation_cert()`, `prove_resource_rows()`, `support_bound()`, `run_static_rival()`.
  - `bound_and_lift/runner.py` — spawn-isolated sweep harness with config/record SHA-256 integrity checks and `--resume`.
- **Zero-Touch Frozen Isolation (`0` bytes diff enforced)**:
  - `feat/bound-and-lift-phase0 @ 723d2d1bd` and raw archive `/home/erzhu419/bound_and_lift_results/eval_v1_s6/` (`2,112/2,112` runs, `0` false-cut flags) — permanently frozen and never overwritten or re-tuned.
  - `Hegel Machine/` (`60ccfe5b4`), `.worktrees/hegel-2d-v2` (`f97ed70d2`, *When Faults Cancel*, already `APPROVE_CODE_STAGE_COMPLETE`), and archived `bound_and_lift/arenas/arena1b_wing.py` (`6ca3b08fa`) — untouched.
  - Phase-0 `bound_and_lift/arenas/arena3_grid.py` physics remains untouched (only adding `run_static_routed_rival`).
- **Compute Environment (Pre-checked)**:
  - Remote HPC `zhengliang-hpc` (`node001..node006`, 96 physical cores/node, Slurm via `scheduler.py`), Python `/home/zhengliang01/scheduleurm_work/venvs/bound-and-lift-py310/bin/python` with `numpy 2.2.6`, `scipy 1.15.2`, `highspy 1.15.1`, `networkx 3.4.2`, `pandas 2.3.3` already installed. Zero heavy local compute; local WSL used strictly for fast `pytest -W error`.

---

## 2. Evolution from Phase-0 Discovery & Two Identification Confounds (Anchor 2)

### 2.1 Phase-0 Verbatim Empirical Anchor (`eval_v1_s6`, `n = 24 × 2 seeds × 11 arms = 2,112` runs, `0` false-cut flags)

Original conception stemmed from `https://share.google/aimode/hsPOkCwhDfI33tiul` (Saturn V relaxation-first upper bounds + lifting vs. Tokamak stability-first interior optimization), evolved through Phase-0 (`docs/bound_and_lift_phase0_blueprint.md`, `workflow/06_heldout_confirmation/06_gpt_eval_v1_ruling.md`). On held-out `eval_v1_s6`:
- **Coupled `Bound-and-Lift` was cleanly refuted**: factorial interactions `I = M_full - A1 - A2 + B2` were strictly negative across all 3 arenas (`3_cold: -8,120.7 [-13,539.5, -2,701.9]`; `2: -27.97 [-44.16, -11.77]`; `1A: -2.41 [-4.49, -0.33]`), and Proposition A incremental feedback `M_full - M_no_res_fb` was null everywhere (`3_cold: +3.07 USD/h, p=0.892`, sharing all 26 successful runs despite `161,064` unaudited support cuts).
- **Strong positive discovery (`A2_cert_routing`)**: bottom-up violation-guided routing + 2-level non-starving scheduler (no bound-sorting optimism bias) won 3/4 configs outright:
  - `3_cold` (`90 s`): **`64.6%`** feasibility vs `M_full` `54.2%` (`5–0` discordant runs across 4 instances, exact sign `p = 0.125`), `D_static` `27.1%` (`+37.50 pp`, `12–0–12`, sign `p = 0.000488`, score max-`t p = 0.0011`), `A1` `16.7%`, `D` `10.4%`, `P` `12.5%`, `B2` `8.3%`.
  - `3_warm` (`90 s`): `#1` (`-20,861.3 USD/h`, `+79.88` vs `M_full` and `+89.45` vs `D_static` on jointly feasible pairs).
  - `2` Op-Amp (`30 s`): `#1` (`292.17 MHz`, `+22.26` vs keyed `D_static` `269.91 MHz`, max-`t p = 0.0432`, sign `p = 2.98e-6`).
  - `1A` Rijke (`30 s`): saturated (`A2 = 980.03`, `M_full = 980.30`, `D/D_static = 982.19 W/kg`).

### 2.2 Exact Confounds Phase 1 Eliminates (Per `06_gpt_eval_v1_ruling.md`)

1. **Shared `self.order_rng` Cross-Class Permutation Confound (`core/engine.py:260-280, 825-855`)**:
   - In Phase 0, `search_classes()` shuffled `classes` using `self.order_rng`, sorted `classes` by `group.upper` iff `self.policy.bounds`, and then `_ClassState.next_pair(self.order_rng)` drew every class's support permutation from that *same* shared `self.order_rng`. Changing class order (`bounds=0` vs `bounds=1`) silently altered every class's within-class support permutation, and support pruning altered remaining list lengths before shuffling.
   - **Phase-1 Fix — Independent Per-Class & Class-Roster Canonical CRN Permutations**:
     - Add `_class_order_rng(instance_id, seed, class_id, pass_idx)` and `_class_roster_rng(instance_id, seed)` (SHA-256 keyed, independent of global `self.order_rng`).
     - In `search_classes()`, sort `groups` keys deterministically, shuffle the **complete class roster** using `_class_roster_rng(instance_id, seed)`, filter to live classes, and stable-sort by `group.upper` iff `self.policy.bounds`.
     - On each new pass of class `class_id`, shuffle the **canonical immutable full support list** `[(b, s) for b in self.boxes for s in b.spec.supports]` using `_class_order_rng(instance_id, seed, class_id, pass_idx)`, then filter to currently live `(not b.closed and s in b.supports)` pairs. **Purge stale supports before advancing the ranked/random alternation (`self.ranked_turn`).**
     - **Result**: Neither `bounds` class reordering (`B=0` vs `B=1`) nor `feedback` support pruning (`C=0` vs `C=1`) ever perturbs the relative draw order of surviving supports within any class.

2. **Missing Matched Controls & Incomplete `2×2×2` Causal Cube**:
   - Phase 0 lacked `A0_scheduler_only` (`B2_flat_joint` used a flat shuffle, not the 2-level scheduler + null-first warmup), so $I_{\text{matched}} = M_{\text{no\_res\_fb}} - A1 - A2 + A0$ equals $p_{A0} - 27.08\%$ on Phase-0 cold-grid rates—meaning the missing control could literally flip the interaction's sign!
   - Phase 0 also lacked `A0_cuts_only` and `A2_routing_cuts` (coupling `feedback` exclusively to `bounds=1, routing=1`), and lacked a fair routed static rival **`D_static_routed`**.
   - **Phase-1 Fix — Complete Unconfounded `2×2×2` Cube (`B × R × C`) + Fair `D_static_routed` (`PHASE1_ARM_NAMES`, 11 arms)**:

| Arm | `B` (Bounds & Sort) | `R` (Violation Routing) | `C` (Prop. A Cuts) | Role |
|:---|:---:|:---:|:---:|:---|
| `A0_scheduler_only` | `0` | `0` | `0` | Matched 2-level scheduler + null-first + keyed CRN + SQP control |
| `A1_bound_only` | `1` | `0` | `0` | Isolates top-down bounds & class sorting without routing/cuts |
| `A0_cuts_only` | `0` | `0` | `1` | Isolates Prop. A support cuts without routing or bound sorting |
| `A1_bound_cuts` | `1` | `0` | `1` | Top-down bounds + Prop. A cuts without routing |
| `A2_cert_routing` | `0` | `1` | `0` | Pure violation-guided routing (Phase-0 winner) |
| `A2_routing_cuts` | `0` | `1` | `1` | Tests marginal value of Prop. A cuts **on top of** pure routing |
| `M_no_res_fb` | `1` | `1` | `0` | Tests optimism trap (`B=1` on top of `A2`, zero Prop. A cuts) |
| `M_full` | `1` | `1` | `1` | Full coupled `Bound-and-Lift` |
| `B2_flat_joint` | `0` | `0` | `0` | Flat-shuffle baseline (isolates 2-level scheduler: `A0 - B2`) |
| `D_static` | `1` | `0` | `1` | Failure-independent static preprocessing rival |
| `D_static_routed` | `1` | `1` | `1` | **Fair rival**: identical static cuts + live violation-guided ranking billed to `cert_sec` |

   - **Strict `(B, R, C)` Decoupling in `core/engine.py`**:
     - `route_endpoint()` runs whenever `self.policy.routing or self.policy.feedback`.
     - When `routing=False, feedback=True` (`A0_cuts_only`, `A1_bound_cuts`): **BOTH** score-writing paths (`route_endpoint()` AND `feedback()`'s post-proof `route_certificate()` call) are guarded by `if self.policy.routing`. `box.scores` is **NEVER** written or read; minimal `cert` is extracted solely to trigger `prove_resource_rows()` (billed to `cert_sec` and `proof_sec`), scope checks are enforced, and verified exclusions are logged to `support_cuts`.
     - Inside `feedback()`: `solve_bound(box); compare(box)` executes **ONLY** when `self.policy.bounds` (`relaxation_sec == 0` guaranteed for `A0_cuts_only` and `A2_routing_cuts`).
   - **Exact Unconfounded Contrasts (`stats.py:factorial_2x2x2`)**:
     - **Conditional effects**: $R_{\mid B=0,C=0} = A2 - A0$, $B_{\mid R=0,C=0} = A1 - A0$, $C_{\mid B=0,R=0} = A0_{\text{cuts}} - A0$, $C_{\mid B=0,R=1} = A2_{\text{routing\_cuts}} - A2$, bundled bound-policy effect $B_{\mid R=1,C=0} = M_{\text{no\_res\_fb}} - A2$ (initial class sort + post-feasibility bonus), scheduler isolation $S_{\text{main}} = A0 - B2$.
     - **True factorial main effects** (averaged over the other two factors): $\bar{R}$, $\bar{B}$, $\bar{C}$.
     - Pairwise & 3-way interactions: $I_{BR} = M_{\text{no\_res\_fb}} - A1 - A2 + A0$, $I_{RC} = A2_{\text{routing\_cuts}} - A2 - A0_{\text{cuts}} + A0$, $I_{BC} = A1_{\text{bound\_cuts}} - A1 - A0_{\text{cuts}} + A0$, $I_{BRC} = (M_{\text{full}} - M_{\text{no\_res\_fb}} - A2_{\text{routing\_cuts}} + A2) - (A1_{\text{bound\_cuts}} - A1 - A0_{\text{cuts}} + A0)$.
     - Fair static-vs-online routing: $A2 - D_{\text{static\_routed}}$ and $D_{\text{static\_routed}} - D_{\text{static}}$ (`D_static_routed` matches `D_static` identically in eager proofs, restarts/exchanges, SQP, and CPU accounting, changing **only** ranking via `extract_violation_cert`).

---

## 3. Theoretical Thesis: The Rank-Overlap Substitution vs. Conjunctive-Synergy Law (Anchor 3)

### 3.1 Observable Mechanism Diagnostic: Pre-Dispatch Avoidable Visits & CPU (Plus $\rho_{\text{trap}}$)

Because a treatment-dependent cut set (`A2_routing_cuts`) confounds exposure with whether a proof fired early, our **primary mechanism diagnostic** evaluates **independently precomputed, box-scoped cut masks** $\mathcal{S}_{\text{cut}}^{\text{oracle}}(\text{box})$ offline in `summarize` (never visible to search!) on both `A0_scheduler_only` and `A2_cert_routing`:
- **Avoidable CPU before first feasible solution**: CPU seconds spent evaluating/refining supports inside $\mathcal{S}_{\text{cut}}^{\text{oracle}}$ prior to `first_feasible_cpu_sec` (or deadline if infeasible).
- **Avoidable visit fraction (overall & before first feasible)**: fraction of unique visited supports falling in $\mathcal{S}_{\text{cut}}^{\text{oracle}}$ (plus secondary observed $\rho_{\text{trap}}$ using `A2_routing_cuts` exclusions).
- **Exact Feasibility Ceiling Note**: Because $I_{RC} \le 1 - p_{10} - p_{01} + p_{00}$ for feasibility probabilities, high overlap alone does *not* guarantee $I_{RC} > 0$ (especially if cuts alone nearly saturate feasibility). Therefore, we test the **cross-regime difference** $\Delta I_{RC} = I_{RC}(\text{two-pocket}) - I_{RC}(\text{single-pocket})$ on matched `case30` instances and explicitly allow an inconclusive statistical outcome.

### 3.2 Falsifiable Two-Regime Prediction

- **Regime 1 — Single-Bottleneck Substitution** (`grid14_spatial`, `grid30_1line`, `arena2_opamp`):
  - Local additive violation scores already concentrate effort on the true binding line/compensation port, avoiding almost all cut supports without paying proof CPU ($\rho_{\text{trap}}$ small).
  - **Prediction**: $C_{\text{no } R} = A0_{\text{cuts}} - A0 \ge 0$ (cuts help unguided search), yet $C_{\text{with } R} = A2_{\text{routing\_cuts}} - A2 \approx 0$ (or negative due to proof overhead), and $I_{RC} < 0$ (**substitution**).
- **Regime 2 — Conjunctive Multi-Pocket Regime Transition** (`grid30_2line`):
  - Two distinct stressed areas require **simultaneously** reinforcing both bottlenecks (`max_lines = 2`, `562` line supports per dispatch class). Even with fair multi-outage score aggregation, additive local scores rank pairs involving *twice* the single worst-case area or one hot line + one irrelevant line near the top—potentially spending early SQP quanta on provably under-covered pairs ($\rho_{\text{trap}}$ large).
  - **Prediction**: Connected-component N-1 cut-set rows enforce **conjunctive** multi-pocket coverage (a support survives only if it covers *every* positive-deficit component simultaneously). We test whether $C_{\text{with } R} = A2_{\text{routing\_cuts}} - A2 > 0$ and $I_{RC} > 0$ (or whether multi-outage additive routing still substitutes for cuts—both outcomes are sharply publishable!).

### 3.3 Exact Verified Prior-Work Contrasts (Zero Bare Name-Drops)

1. **`SCBO`** — Eriksson & Poloczek (*AISTATS 2021*, `https://proceedings.mlr.press/v130/eriksson21a.html`): Trust-region Thompson sampling with independent GP surrogates for objective and constraints. Fixed design space and surrogate-driven sampling; provides neither verified combinatorial exclusions nor violation-certificate ranking across discrete hardware topologies.
2. **`BE-CBO`** — Tian et al. (*ICML 2024*, `https://proceedings.mlr.press/v235/tian24g.html`): Boundary exploration for constrained Bayesian optimization via neural classifiers mapping feasible boundaries. Targets continuous boundary geometry inside a fixed domain rather than comparing certified pruning vs. violation-guided routing across discrete support families.
3. **`2-OPT-C`** — (*NeurIPS 2021*, `https://proceedings.neurips.cc/paper_files/paper/2021/hash/685217557383cd194b4f10ae4b39eebf-Abstract.html`): Lookahead acquisition for constrained BO over fixed coordinates. Does not isolate certified resource-cut overhead from violation-driven discrete ranking under equal single-core CPU budgets.
4. **Logic-Based Benders / Branch-and-Check** — Hooker & Ottosson / Thorsteinsson (*arXiv:1910.11944*, `https://arxiv.org/abs/1910.11944`): Decomposes master discrete choices from subproblems by returning exact nogood/resource cuts. Our work specifically tests when valid exact N-1/contour resource cuts lose finite-budget marginal value to bottom-up violation-guided ranking inside nonconvex AC-OPF + CPF + DAE damping loops.
5. **Predict-and-Search / `ConPaS` / Conformal Safe Stopping**: Han et al. (*ICLR 2023*, Predict-and-Search) and Huang et al. (*ICML 2024*, ConPaS) prune MILP search spaces using learned predictions (risking exponential tree blowup on tiny errors, Cheng et al. *ICML 2026*), whereas Clarke & Stellato (*ICML 2026*) leave the feasible set untouched and use conformal guarantees for early stopping. Our study isolates the exact finite-budget optimization tradeoff between **zero-error physical pruning** and **non-destructive violation-guided ranking**.
6. **MATPOWER Standard Test Cases**: `case14` and `case30` (Alsac & Stott, *IEEE TPAS 1974*, pp. 745–751; Ferrero, Shahidehpour & Ramesh, *IEEE TPWS 1997*, pp. 1340–1347; official source `https://github.com/MATPOWER/matpower/blob/master/data/case30.m`).

---

## 4. Generalized Multi-Topology Physics & Exact Polynomial-Time Integer $s$-$t$ Min-Cut Theorem (Anchor 4)

### 4.1 Four Non-Saturated Phase-1 Benchmarks (`phase1_dev` / `phase1_eval` with distinct RNG salts)

| Runner Key | Arena Module / Mode | Network / Domain | Support Space (per class) | Key Purpose |
|:---|:---|:---|:---|:---|
| `3_14s` | `arena3_multitopology.py` (`ieee14_spatial`) | MATPOWER `case14` (`14` buses, `16` lines, `4` xfmrs, `5` gens), heterogeneous regional pocket load shifts (`Pd=0` kept at `{1,7,8}`) | `max_lines=1` + cap + PSS (`1,224` supports) | Breaks Phase-0 1D scalar-load monotony (`line7-9`/`1-5` always binding) |
| `3_30_1` | `arena3_multitopology.py` (`ieee30_1p_2line`) | Official MATPOWER `case30` (`30` buses, `41` branches, `6` gens `{1,2,13,22,23,27}`, `33` eligible lines, `Gs=0`, exact `rateA` & `gencost`), **single-pocket** stress matched in total & area demand | **`max_lines=2`** (`562` line supports/class; identical fixed PSS & shunt availability as `3_30_2`) | **Matched single-pocket control** for `3_30_2` (`65/562` surviving in anchor fixture) |
| `3_30_2` | `arena3_multitopology.py` (`ieee30_2p_2line`) | Official MATPOWER `case30` under **two-pocket** spatial stress across Areas 1 & 3, **identical total & area-level demand** as `3_30_1` | **`max_lines=2`** (`562` line supports/class; identical fixed PSS & shunt availability as `3_30_1`) | **Conjunctive regime test** (`4/562` surviving in anchor fixture; Δ $I_{RC}$ vs `3_30_1`) |
| `2` | `arena2_opamp.py` (`phase0-mna-v1`) | Exact small-signal CMOS MNA (`1/2/3`-stage, `C_L ∈ {1,2,5}` pF, `30 s`) | Up to 2 RC edges + optional `If` | Independent non-grid physical domain |

*(Note: Nominal `case30` bus 8 demands `30 + j30 = 42.43 MVA > 32 MVA` on a single incident line even though active-only `30 < 32`. `3_30_1` and `3_30_2` MUST use identical shunt/capacitor availability, identical `562`-support library, and identical `120 s` deadline; `phase1_dev` will verify real AC/CPF/DAE feasibility witnesses before locking `phase1_eval`. Memory guard: use immutable branch stamps + bounded lazy `@lru_cache(maxsize=256)` instead of prewarming `20,197` dense admittance templates!)*

*(Note: Verified `case30.m` facts from official MATPOWER repository: `41` branches, `r >= 0` everywhere, `parallel_dup = []`, `zero_rateA = []`, `Gs_nonzero = 0`, `3` bridges `(9,11), (12,13), (25,26)` [0-based `12, 15, 33`], `7` zero-resistance/xfmr branches [0-based `10, 11, 12, 13, 14, 15, 35`], leaving **`33` non-bridge non-transformer lines**; base `Pd = 189.20 MW`, `Qd = 107.20 MVAr`, `sum Pmax = 335.0 MW`; Areas `1:[1..9,11,28]`, `2:[12..20,23]`, `3:[10,21,22,24..27,29,30]`; `18` PQ load buses; shunts `(5, 0.19)` and `(24, 0.04)` MVAr.)*

### 4.2 Exact Polynomial-Time Integer $s$-$t$ Min-Cut Theorem (Replacing $2^N$ Enumeration)

For an $N$-bus network $G_0 = (V, E_0)$ with nonnegative branch series resistances ($r_\ell \ge 0$), zero shunt conductances ($G_s = 0$), and thermal limits $c_\ell = \text{rateA}_\ell > 0$:
Let $w_i := P_{d,i} - \overline{P}_{g,i} \in \mathbb{Q}$ be the exact net deficit upper bound at bus $i$ (demand minus maximum dispatchable generation capacity at bus $i$ inside the class box). Scale every $w_i$ and $c_\ell$ to exact Python integers using $D_{\text{lcm}} = \operatorname{lcm}_i \operatorname{denom}(w_i)$ (zero floating-point truncation; arbitrary precision Python `int`).

**Theorem (Exact Maximum-Deficit Cut via $s$-$t$ Min-Cut)**:
For any outage $e \in E_0 \cup \{\text{base}\}$, construct the directed flow graph $H_e = (V \cup \{s, t\}, A_e)$ with exact integer capacities:
- For each $i \in V$: if $w_i > 0$, add edge $(s, i)$ of capacity $w_i$; if $w_i < 0$, add edge $(i, t)$ of capacity $-w_i$.
- For each original edge $\ell = (u, v) \in E_0 \setminus \{e\}$: add bidirectional edges $(u, v)$ and $(v, u)$ each of capacity $c_\ell$.

Then for any subset $R \subseteq V$ (putting $S_{\text{cut}} = \{s\} \cup R$, $T_{\text{cut}} = \{t\} \cup (V \setminus R)$):
$$\operatorname{cap}(S_{\text{cut}}, T_{\text{cut}}) = \sum_{i \notin R:\, w_i > 0} w_i + \sum_{i \in R:\, w_i < 0} (-w_i) + \sum_{\ell \in \delta_0(R) \setminus \{e\}} c_\ell = D_+ - \Delta_e(R),$$
where $D_+ := \sum_{i:\, w_i > 0} w_i$ is constant and $\Delta_e(R) := \sum_{i \in R} w_i - \sum_{\ell \in \delta_0(R) \setminus \{e\}} c_\ell$.
Hence:
$$\max_{R \subseteq V} \Delta_e(R) = D_+ - \min_{(S_{\text{cut}}, T_{\text{cut}})} \operatorname{cap}(S_{\text{cut}}, T_{\text{cut}}).$$
We compute the exact minimum cut via `networkx.minimum_cut(..., flow_func=nx.algorithms.flow.preflow_push)` on exact Python `int` capacities, and **independently recompute** the exact integer deficit $\Delta_e(R)$ over the returned bus set $R$ to self-verify every single cut!

*(Subtle edge case — trivial empty/full set*: Since $s \in S_{\text{cut}}$ and $t \in T_{\text{cut}}$, $R = \varnothing$ gives $\Delta_e(\varnothing) = 0$ and $R = V$ gives $\Delta_e(V) = \sum_{i \in V} w_i$; any strictly positive $\Delta_e(R) > 0$ certifies that no feasible flow exists in $G_0 \setminus \{e\}$.)

### 4.3 Connected-Component Decomposition (Retain Union AND Component Rows)

Suppose the optimal bus subset $R$ returned by min-cut decomposes into $m \ge 1$ connected components $R = C_1 \sqcup \dots \sqcup C_m$ in the surviving graph $G_0 \setminus \{e\}$.
- Because no edge in $E_0 \setminus \{e\}$ links $C_j$ to $C_{j'}$ ($j \neq j'$), $\delta_0(R) \setminus \{e\} = \bigsqcup_{j=1}^m (\delta_0(C_j) \setminus \{e\})$ and $\Delta_e(R) = \sum_{j=1}^m \Delta_e(C_j)$.
- **CRITICAL**: Always emit the **merged union row `R`** (when $\Delta_e(R) > 0$) **AND** each connected-component row `C_j` (when $m \ge 2$ and $\Delta_e(C_j) > 0$). Counterexample (verified in `phase1_cut_checks.py`): `w={1:1, 2:1, 3:-2}`, internal edge `(1,2)` cap `2`; a surviving copy of `(1,2)` satisfies both individual component cuts (`1<=2`) while importing nothing into `{1,2}`, where the union cut (`Delta=2`) properly rejects it!
- **Exact Disjoint-Pocket Identity**: For disjoint $R, P$, $\Delta_e(R \cup P) = \Delta_e(R) + \Delta_e(P) + 2c_e(R, P)$, so a maximizing $R$ cannot omit a disjoint positive-deficit $P$ under the *same* outage (though nested/overlapping cuts and *other* outages naturally yield distinct regional pockets).
- Scale denominators of **both** deficits and capacities with `lcm`, **add** parallel edge capacities explicitly in the flow graph (never overwrite), and subtract a conservative numerical tolerance envelope (`tol_mw`) so PF residuals (`2e-11`) / slack (`1e-9`) can never induce a false exclusion.

### 4.4 Exact `|S| <= 2` Copied-Line Outage Linear Cardinality Rule

**CRITICAL BUG GUARD**: In Phase 0 (`max_lines = 1`), tripping the copied circuit left precisely $E_0$, so $\Delta_{\text{base}}(R) > 0$ gave `coeffs = {}`. **That rule is FALSE for `max_lines = 2`!**

When $S$ installs up to `2` distinct line copies (`|S| <= 2`), let $u_k := \bar{S}_k \mathbb{1}_{k \in \delta(R)}$. For $\Delta_{\text{base}}(R) > 0$, tripping each installed copy individually requires $\sum_{k \in S} u_k \ge \Delta_{\text{base}}(R)$ AND $\sum_{k \in S \setminus \{a\}} u_k \ge \Delta_{\text{base}}(R)$ for all $a \in S$. By exact enumeration (verified in `phase1_cut_checks.py`), for `|S| <= 2` this is **identically equivalent to the exact binary linear cardinality inequality**:
$$\sum_{k:\, u_k \ge \Delta_{\text{base}}(R)} y_k \ge 2.$$
Use binary coefficients `coeffs = {COPY[k]: 1 for k in OUTAGES if u_k >= delta_base}` and `rhs = 2` (`excluded_supports` computed with the exact same `Fraction` comparison). This automatically excludes `|S|=0`, `|S|=1`, and any `|S|=2` failing `min(u_a, u_b) >= delta_base`, with **zero disagreement** between linear consumers and `excluded_supports`.

### 4.5 Fair Multi-Outage Violation Routing & Complete Loading Vectors (Anti-Strawman for `A2`)

Store complete **per-outage line-loading vectors** in `ev.extra` (not just `worst_outage`). `extract_violation_cert` aggregates normalized thermal/margin stresses **across ALL violated contingencies** in `ev.extra["cases"]` (summing $\max(0, \text{loading}_\ell - 0.9)$ per line across violated outages plus `+1.0` for each violated outaged line itself). In addition, support an optional `--coverage-ranking` sensitivity flag ($\sum_e \max_{k \in S} q_{ek}$) on `3_30_1`/`3_30_2` to fairly test coverage-aware ranking against pure additive ranking.

---

## 5. Splits, Falsification Criteria & Verification Contract (Anchor 5)

- **Fresh Non-Overlapping Splits (`SCHEMA_VERSION = 7`)**:
  - `phase1_dev` (`_split_salt = "phase1_dev_v1"`): `n = 8` instances × `2` seeds × `11` arms (`176` runs/benchmark) for timing, feasibility-regime calibration, and Tier-W pre-confirmation check.
  - `phase1_eval` (`_split_salt = "phase1_eval_v1"`): `n = 24` instances × `2` seeds × `11` arms (`528` runs/benchmark, `2,112` total runs) locked by preregistration before unlocking.
  - Phase-0 `dev`/`eval` (`eval_v1_s6`) remain untouched forever.
- **Explicit Falsification Criteria**:
  1. **Routing Main Effect**: Supported if `A2_cert_routing > A0_scheduler_only` (positive simultaneous max-`t` CI on primary metric / feasibility rate across ≥2 arenas); refuted otherwise.
  2. **Substitution vs. Conjunctive-Synergy Law**:
     - *Substitution* supported on unimodal regimes (`3_14s`, `3_30_1`, `2`) if `I_RC <= 0` and `A2_routing_cuts <= A2` (while `A0_cuts_only >= A0`) alongside low $\rho_{\text{trap}}$.
     - *Conjunctive Regime Transition* supported on `3_30_2` if `I_RC > 0` and `A2_routing_cuts > A2` alongside elevated $\rho_{\text{trap}}$; **refuted** (proving substitution survives even at 30-bus 2-line scale!) if `A2_routing_cuts <= A2` and `I_RC <= 0`.
  3. **Optimism-Trap Hypothesis**: Supported if `M_no_res_fb < A2_cert_routing` under matched per-class CRN permutations; refuted (revealing it was a Phase-0 RNG artifact!) if `M_no_res_fb >= A2_cert_routing`.
  4. **Fair Static-vs-Online Routing**: Directly measured by `A2_cert_routing - D_static_routed` and `D_static_routed - D_static`.
  5. **Soundness Gate**: **`0` false-cut flags** across all DEV and confirmation runs; exact `networkx.minimum_cut` deficit equals brute-force `2^14` `arena3_grid._cut_matrices` deficit across 10 random spatial IEEE-14 load profiles × 16 outages with `0` discrepancies; explicit test verifying a valid 2-line support surviving copied-circuit outage is never excluded.

---

## 6. Five Sharp Questions for `6.3 Astra Pro` (Pre-Build Stress-Test)

Please answer concisely and rigorously in **English**:

1. **Mathematical Soundness of Generalized Min-Cut, Connected-Component Decomposition & `|S|<=2` Copy-Outage Rule**:
   - Check Section 4.2–4.4 for ANY subtle edge case or soundness hole (e.g., `e` bridging components `C_1` and `C_2`, base-case `min(u_a, u_b) >= Delta_base` interaction with linear `ResourceCutRow.coeffs`, transformer/bridge exclusions in `case30`, `Gs=0` & `r>=0` verification, `lcm` integer overflow or rounding in `_down(rhs)`).
2. **Causal Identifiability of the `2×2×2` Cube + `_class_order_rng` + `D_static_routed`**:
   - Does canonical full-list shuffling via `_class_order_rng(instance_id, seed, class_id, pass_idx)` followed by live-support filtering completely eliminate the Phase-0 ordering confound? Does `A0_cuts_only` cleanly pay `cert_sec + proof_sec` without leaking `box.scores`? Are there any hidden asymmetries in `D_static_routed`?
3. **Is `3_30_2` (`case30`, `max_lines=2`, fixed stock PSS) Well-Posed for Testing Conjunctive Synergy vs. Substitution?**
   - Comment on whether a single-line base-case deficit or two-pocket Area 1/2/3 stress creates a genuine non-strawman test of `A2_routing_cuts` vs. `A2_cert_routing`, and check whether our `extract_violation_cert` multi-outage aggregation is fair (neither strawmanning `A2` nor leaking proof information).
4. **Compute & Deadline Feasibility**:
   - Estimate per-eval CPU cost of 30-bus AC-PF + 33-outage CPF + 6-gen DAE eigensolve on Xeon CPUs (`node001..node006`). Flag if any setting (e.g. `max_lines=1` PSS/cap/line combinations on `case30`, or 2-line `562` supports) risks exceeding `120 s` / run or blowing up JSON cut-log sizes.
5. **Blueprint Verdict & Sharpest Pre-Build Adjustment**:
   - Give `GO_BUILD` or `REVISE_BEFORE_BUILD` with at most 3 high-impact concrete adjustments before we dispatch Codex Wave 5A+5B.
