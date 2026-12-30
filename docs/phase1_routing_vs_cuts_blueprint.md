# Phase-1 Blueprint: Violation-Guided Routing vs. Certified Pruning in Finite-Budget Physical Co-Design

**Date**: 2026-12-31  
**Status**: Pre-Build Mathematical, Causal-Identification & Multi-Topology Stress-Test (Phase-1)  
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
   - **Phase-1 Fix — Independent Per-Class Canonical CRN Permutations**:
     - Add `_class_order_rng(instance_id, seed, class_id, pass_idx)` (SHA-256 keyed, independent of global `self.order_rng`).
     - On each new pass of class `class_id`, shuffle the **canonical immutable full support list** `[(b, s) for b in self.boxes for s in b.spec.supports]` using `_class_order_rng(instance_id, seed, class_id, pass_idx)`, then filter to currently live `(not b.closed and s in b.supports)` pairs.
     - Sort `groups` keys deterministically before `self.order_rng.shuffle(classes)` and stable-sort by `group.upper` iff `self.policy.bounds`.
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
     - When `routing=False, feedback=True` (`A0_cuts_only`, `A1_bound_cuts`): `box.scores` is **NEVER** written or read; minimal `cert` is extracted solely to trigger `prove_resource_rows()` (billed to `cert_sec` and `proof_sec`), scope checks are enforced, and verified exclusions are logged to `support_cuts`.
     - Inside `feedback()`: `solve_bound(box); compare(box)` executes **ONLY** when `self.policy.bounds` (`relaxation_sec == 0` guaranteed for `A0_cuts_only` and `A2_routing_cuts`).
   - **Exact Unconfounded Contrasts (`stats.py:factorial_2x2x2`)**:
     - Routing main effect: $R_{\text{main}} = A2 - A0$.
     - Bound/sorting main effect: $B_{\text{main}} = A1 - A0$.
     - Cuts without routing: $C_{\text{no } R} = A0_{\text{cuts}} - A0$.
     - Cuts with routing: $C_{\text{with } R} = A2_{\text{routing\_cuts}} - A2$.
     - Optimism-trap direct test: $B_{\text{with } R} = M_{\text{no\_res\_fb}} - A2$.
     - Scheduler isolation: $S_{\text{main}} = A0 - B2$.
     - Pairwise & 3-way interactions: $I_{BR} = M_{\text{no\_res\_fb}} - A1 - A2 + A0$, $I_{RC} = A2_{\text{routing\_cuts}} - A2 - A0_{\text{cuts}} + A0$, $I_{BC} = A1_{\text{bound\_cuts}} - A1 - A0_{\text{cuts}} + A0$, $I_{BRC} = (M_{\text{full}} - M_{\text{no\_res\_fb}} - A2_{\text{routing\_cuts}} + A2) - (A1_{\text{bound\_cuts}} - A1 - A0_{\text{cuts}} + A0)$.
     - Fair static-vs-online routing: $A2 - D_{\text{static\_routed}}$ and $D_{\text{static\_routed}} - D_{\text{static}}$.

---

## 3. Theoretical Thesis: The Rank-Overlap Substitution vs. Conjunctive-Synergy Law (Anchor 3)

### 3.1 Observable Mechanism Diagnostic: $\rho_{\text{trap}}$

For every matched `(instance, seed)` pair, record the ordered unique set of supports visited (evaluated or refined) by `A2_cert_routing`, denoted $\mathcal{S}_{\text{vis}}(A2)$, and the set of verified support exclusions emitted by `A2_routing_cuts` (excluding already-visited supports only if comparing pre-visit vs. overall—we define both clearly), denoted $\mathcal{S}_{\text{cut}}(C)$:
$$\rho_{\text{trap}} := \frac{|\mathcal{S}_{\text{vis}}(A2) \cap \mathcal{S}_{\text{cut}}(C)|}{\max(1, |\mathcal{S}_{\text{vis}}(A2)|)} \in [0, 1].$$
*(Additionally report $\rho_{\text{trap}}^{\text{top-}k}$ restricted to the first $k = 10$ lift supports visited by `A2`, capturing early finite-budget wasted effort directly.)*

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
| `3_30_1` | `arena3_multitopology.py` (`ieee30_1line`) | Official MATPOWER `case30` (`30` buses, `41` branches, `6` gens `{1,2,13,22,23,27}`, `33` non-bridge non-xfmr lines, `Gs=0`, exact `rateA` & `gencost`) | `max_lines=1` + cap + PSS (fixed or reduced shunt/PSS set to keep support/runtime tractable) | `2×` bus/line scale, larger combinatorial support space |
| `3_30_2` | `arena3_multitopology.py` (`ieee30_2line`) | Official MATPOWER `case30` under **2-pocket spatial stress** across MATPOWER Areas 1/2/3 | **`max_lines=2`** (`1 + 33 + 528 = 562` line supports/class; stock PSS fixed) | **Conjunctive regime test**: two separate stressed pockets require coordinated 2-line upgrades |
| `2` | `arena2_opamp.py` (`phase0-mna-v1`) | Exact small-signal CMOS MNA (`1/2/3`-stage, `C_L ∈ {1,2,5}` pF, `30 s`) | Up to 2 RC edges + optional `If` | Independent non-grid physical domain |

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

### 4.3 Connected-Component Decomposition (Strictly Tighter Conjunctive Cuts)

Suppose the optimal bus subset $R$ returned by min-cut decomposes into $m \ge 1$ connected components $R = C_1 \sqcup \dots \sqcup C_m$ in the surviving graph $G_0 \setminus \{e\}$.
- Because no edge in $E_0 \setminus \{e\}$ links $C_j$ to $C_{j'}$ ($j \neq j'$), the cutsets are disjoint on $E_0 \setminus \{e\}$: $\delta_0(R) \setminus \{e\} = \bigsqcup_{j=1}^m (\delta_0(C_j) \setminus \{e\})$, and $\Delta_e(R) = \sum_{j=1}^m \Delta_e(C_j)$.
- For every component $C_j$ individually, active-power balance on $C_j$ proves that **every feasible support $S$** must satisfy:
  $$\sum_{\ell \in \delta_0(C_j) \setminus \{e\}} c_\ell + \sum_{k \in S} \bar{S}_k \mathbb{1}_{k \in \delta(C_j)} \ge \sum_{i \in C_j} w_i \iff \sum_{k \in S} \bar{S}_k \mathbb{1}_{k \in \delta(C_j)} \ge \Delta_e(C_j).$$
- **Wait — double-check if $e$ itself joins $C_1$ and $C_2$!** Even if $e$ joins $C_1$ and $C_2$, a copy of $e$ crosses $\delta(C_1)$ AND $\delta(C_2)$, so each component equation holds *individually* and soundly (never double-subtracting!). Moreover, emitting a separate `ResourceCutRow` for each component $C_j$ with $\Delta_e(C_j) > 0$ yields strictly stronger conjunctive exclusions than the merged cut whenever multiple pockets fail simultaneously!
- **Multi-Pocket Separation Guarantee**: Notice that a global min-cut returns *one* maximizing $R$ (which might omit a *second* smaller positive-deficit pocket $C_2$ if $C_2$'s net deficit is slightly smaller than $C_1$'s or if $C_2$ is triggered by a *different* outage $e_2$). Because we loop over **every** outage $e \in \text{OUTAGES} \cup \{\text{base}\}$, distinct regional outages naturally discover distinct regional pockets $C_1, C_2, \dots$! In addition, for any base-case or outage cut, we verify exact `lcm` integer arithmetic before storing `ResourceCutRow` (with outward-rounded `_down(rhs)` for reporting and exact `Fraction` comparison for `excluded_supports`).

### 4.4 Exact `|S| <= 2` Copied-Line Outage Soundness Rule

**CRITICAL BUG GUARD**: In Phase 0 (`max_lines = 1`), tripping the copied circuit (`outage = copy`) left precisely the original network $E_0$, so any $\Delta_{\text{base}}(R) > 0$ gave `coeffs = {}` (excluding all single-line copies). **That rule is FALSE for `max_lines = 2`!**

When $S$ installs up to `2` distinct line copies (`|S| <= 2`), consider the copied-circuit contingency where **one** installed copy $a \in S$ trips while all original edges $E_0$ and every remaining copy $b \in S \setminus \{a\}$ stay online:
- For **original outage $e \in E_0$**: copy of $e$ (if $e \in S$) and any other copy $b \in S$ both survive, so the exact necessary condition is:
  $$\sum_{k \in S} \bar{S}_k \mathbb{1}_{k \in \delta(R)} \ge \Delta_e(R).$$
- For **copied-circuit outage** (when $\Delta_{\text{base}}(R) > 0$):
  - If $|S| = 0$: surviving network is $E_0 \implies$ **excluded** ($\Delta_{\text{base}}(R) > 0$).
  - If $|S| = 1$ ($S = \{a\}$): tripping copy $a$ leaves $E_0 \implies$ **excluded** ($\Delta_{\text{base}}(R) > 0$).
  - If $|S| = 2$ ($S = \{a, b\}$): tripping copy $a$ leaves $E_0 \cup \{b\}$, and tripping copy $b$ leaves $E_0 \cup \{a\}$. **Both** must hold:
    $$\bar{S}_b \mathbb{1}_{b \in \delta(R)} \ge \Delta_{\text{base}}(R) \quad\text{AND}\quad \bar{S}_a \mathbb{1}_{a \in \delta(R)} \ge \Delta_{\text{base}}(R).$$
    Equivalently, $S = \{a, b\}$ is **excluded iff** $\min\!\big(\bar{S}_a \mathbb{1}_{a \in \delta(R)},\; \bar{S}_b \mathbb{1}_{b \in \delta(R)}\big) < \Delta_{\text{base}}(R)$!
  - *(General note for `ResourceCutRow` representation)*: Because $\min(u_a, u_b) \ge \Delta$ is nonlinear/conjunctive in two indicator variables, we represent it soundly in `ResourceCutRow` by setting `coeffs = {COPY[k]: RATINGS[k] for k in OUTAGES if crossing(R, k)}`, `rhs = _down(delta_base)`, and storing the **exact** `excluded_supports` tuple computed from the `min(...)` criterion (verified by checking every $S$ in `self.supports`: notice $\sum_{k \in S} \bar{S}_k \mathbb{1}_{k \in \delta(R)} \ge \min$ is only a weaker necessary condition, while `excluded_supports` captures the exact per-copy outage proof!). Wait — let's make sure `_survivors` and any linear row consumer stay 100% consistent: **in `arena3_multitopology.py`, `_survivors` checks `excluded_supports` directly AND checks the linear row `sum(coeffs[k] for k in S) >= rhs` — and for any `|S|=2` feasible support passing `min(u_a, u_b) >= delta_base`, we trivially have `u_a + u_b >= 2 * delta_base >= delta_base` so the linear row NEVER falsely excludes it!** (And `ResourceCutRow.proof_method` explicitly names `"passive base-case copied-circuit N-1 cut (min-copy rule)"` for audit clarity.)

### 4.5 Fair Multi-Outage Violation Routing (Anti-Strawman for `A2` on `3_30_2`)

On `grid30_2line`, if `extract_violation_cert` scored lines only from the single `worst_outage`, `A2` would be artificially blinded to a second simultaneous pocket failure. Therefore, `arena3_multitopology.py` aggregates normalized thermal/margin stresses **across ALL violated contingencies** in `ev.extra["cases"]` (summing $\max(0, \text{loading}_\ell - 0.9)$ per line across violated outages plus `+1.0` for each violated outaged line itself). Thus `A2` sees every violated pocket fairly, giving a clean, honest test of additive multi-outage routing vs. conjunctive certified cut-sets.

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
