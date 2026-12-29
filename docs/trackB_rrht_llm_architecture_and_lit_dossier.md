# Track B Architecture & Literature Dossier: Numerical RRHT Controller + Stateless LLM Proposer (`hegel_rrht_llm`)

- **Status**: Pre-implementation architectural & novelty stress-test dossier (NO Track B live LLM spend yet)
- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/hegel-rrht-geist` (branched from `feat/hegel-2d-hybrid @ 60ccfe5b4ed5f7c991e60fafd3db139d23230287`)
- **Response Language**: Please respond in **English** only.

---

## Anchor 1: Repository, Branch, Isolation & Planned Code Inventory

- **GitHub Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Branch**: `feat/hegel-rrht-geist` (pushed to `origin/feat/hegel-rrht-geist` alongside Track A initial prototype `hegel_rrht/`)
- **Frozen Sibling Lines (`0` bytes modified strictly enforced)**:
  - `Hegel Machine/` (`feat/hegel-2d-hybrid @ 60ccfe5b4`, unified 2D Hegel monograph)
  - `.worktrees/hegel-bidir-llm/` (`feat/hegel-bidir-llm @ b10928cb5`, completed `FROZEN_NEGATIVE` empirical study prepared for TMLR / NeurIPS Evaluations & Datasets)
  - `.worktrees/hegel-o2o-universal/` (`feat/hegel-o2o-universal @ 7c27a5261`, ATMS + `Qwen3-4B` RLVR weight internalization on `node007`)
  - `.worktrees/hegel-bidir-align-sr/` (`feat/hegel-bidir-align-sr @ a112d21da`, paused 99-route archive)
- **Reusable Existing Components**:
  - From Track A (`hegel_rrht/` on this branch): `geist_update` (KL + Entropy + Kalman-decaying prior simplex updater), branch-intrinsic reverse feasibility extraction `F_m`, Huberized branch log-evidence, MDL + structural-KL refactoring acceptance gate.
  - Planned Track B package (`hegel_rrht_llm/` — NOT yet implemented): `controller.py` (numerical RRHT engine), `acquisition.py` (GBOED / expected information gain experiment picker), `proposer.py` (stateless LLM proposer returning typed executable AST/Python hypotheses or split predicates), `adapters/discoverphysics_adapter.py`, `adapters/boxinggym_adapter.py`.

---

## Anchor 2: Original Conception, Failure Autopsy & Evolution Arc

This pivot grows directly out of the project's genesis (`Hegel Machine/paper/hegel_unified_2d/ORIGIN_GENESIS.md`, `Hegel Machine/paper/hegel_u4_arxiv/ORIGIN_GENESIS.md`) and two completed empirical post-mortems:

1. **Lessons from paused `feat/hegel-bidir-align-sr` (99-route archive)**:
   - Requiring `FP == 0` hard pruning traps methods inside exact white-box logic where classical solvers dominate.
   - Short-horizon (`6–10` turn), cheap-verification sandboxes prevent structural abstraction from amortizing.
2. **Lessons from frozen `feat/hegel-bidir-llm @ b10928cb5` (`FROZEN_NEGATIVE`)**:
   - **Route A** (exploratory scientific equation discovery, `2,304` calls, `16` equations × `3` orders × `8` arms × `6` turns): hard cross-task `T-` vetoes caused **`3/5` (`3/8` total) Turn-1 Late false skips** on genuinely certifiable equations (fixed-trajectory shadow insertion lifted utility `0.2887 -> 0.2974`, `pass@k` unchanged at `33/48`). Meanwhile `K_human` alone (`arm3`) led utility (`0.3236`) and bounded OOD (`0.5381`), and `arm4_warn` led certification (`35/48`), with near-zero `T- × K_human` synergy (`+0.0005`).
   - **Route B** (locked Experiment B on strict-FP32 hybrid Triton GPU kernels, `24` blocks × `14` donor + `14` never-scored recipient `[9 L2 + 5 L3]` × `3` arms × `5` turns = `6,720` calls + `797/797` blind `fast@1.10` remeasurements): cross-task failure memory `C` achieved `260/336 (77.38%)`, reset `R` achieved `262/336 (77.98%)`, and zero-memory matched stall cue `D` achieved **`275/336 (81.85%)`** (`C−R = -0.60 pp`, `7W/8L/9T`, exact sign `p = 1.000`, 95% CI `[-4.76, +3.27] pp`; `fast@1.10`: `C 127`, `R 120`, `D 145`). While `C` led Turn 1 (`130` vs `118`/`113`, largely on 8 always-`24/24` L2 tasks), dumping `391,584` chars of pitfall text into prompts did **not** act as mathematical regularization — it coincided with degraded multi-turn recovery concentrated in L3 (`D 72/120` vs `R 61/120` vs `C 58/120`).
3. **Why We Are Redesigning From First Principles (4 New Pillars)**:
   - **Pillar 1 — True Mathematical Regularization (Geist KL + Entropy + Adaptive Prior Decay)**: Stop simulating regularization with prompt pitfalls. Maintain an explicit numerical belief simplex `pi_t` over executable hypotheses updated via Geist's Legendre-Fenchel closed form (`KL` anchoring to `pi_t` to average out zero-mean noise + entropy floor `tau * H(pi)` to preserve exploration + Kalman-decaying human prior `lambda_prior(t, contradiction) -> 0` to eliminate permanent bias when textbook priors fail).
   - **Pillar 2 — Branch-Intrinsic Reverse Feasibility**: Eliminate disconnected global `T-` blacklists. Every reverse exclusion region `F_m` is extracted directly from hypothesis branch `m`'s own executable law/parameters (e.g., physical conservation or behavioral support), so exclusions are strictly scoped to their parent premise.
   - **Pillar 3 — Verifiable Hard Constraints vs. Soft Structural/Outside-Option Priors**: Only verifiable mathematical/physical/safety boundaries execute hard exclusions at the root. All empirical heuristics and "common-sense rationality" priors (e.g., standard Newtonian gravity or incentive/outside-option assumptions) act strictly as **soft decaying priors** — never hard zeros.
   - **Pillar 4 — Periodic Retrospective Counterfactual Tree Refactoring (Wake-Sleep Re-Branching)**: Fix the "early greedy split locked forever" failure of prior Hegel trees. Every `K` rounds (or on open-world surprise alarms), replay the full recency-weighted empirical archive to test ancestor split swaps and residual open-world hypothesis synthesis, accepting a refactored tree `T'` only when MDL improvement exceeds a structural-KL migration penalty.

---

## Anchor 3: Target External Interactive Benchmarks (Verbatim URLs & Counts)

Unlike static 5-turn code generation, RRHT requires **multi-step active experimentation (`T >= 20–50` turns)**, **real structural laws/invariants**, and **cases where textbook priors are intentionally misspecified or incomplete**:

1. **Primary Benchmark — `DiscoverPhysics`** (`https://arxiv.org/abs/2605.26087`):
   - **22 interactive simulated N-body worlds** whose physics intentionally deviate from standard Earth priors (e.g., fractional-power gravity, hidden multi-species particles, time-varying couplings).
   - Why ideal: directly rewards soft decaying textbook priors (helpful early when close to Newtonian dynamics, recoverable when laws deviate), active experimental design, branch-intrinsic kinematic/conservation checks, and open-world refactoring when an unmodeled hidden particle or force appears.
2. **Secondary Benchmark — `BoxingGym`** (`https://arxiv.org/abs/2501.01540`, `https://github.com/kanishkg/boxing-gym`):
   - **10 interactive probabilistic experimental-design & model-discovery domains** (psychology, ecology, economics, etc.), evaluated by **Expected Information Gain (EIG)** and explanation-based predictive accuracy.
   - Why ideal: cleanly decouples active data-collection quality from hypothesis-revision quality; supports exact likelihood-based Geist belief updates inside the numerical RRHT controller.
3. **Optional Phase-2 Stretch — `DiscoveryWorld`** (`https://arxiv.org/abs/2406.06769`, `https://github.com/allenai/discoveryworld`):
   - **120 full-cycle scientific discovery tasks across 8 topics** (radioisotope dating, rocketry, proteomics, etc.). Higher engineering/action-space complexity; reserve strictly until Track B proves a clean win on `DiscoverPhysics` / `BoxingGym`.

---

## Anchor 4: Prior-Work & Killer-Baseline Contrasts (Verified URLs Only)

- **Geist, Scherrer & Pietquin — *A Theory of Regularized MDPs*** (ICML 2019, `https://arxiv.org/abs/1901.11275`): Unified convex-conjugate formulation of entropy- and KL-regularized dynamic programming (Type 1 vs Type 2 Bellman evaluation and error bounds). Explains both corner-jumping instability without regularization and asymptotic bias under fixed static reference anchors (`q_*^tau != q_*`).
- **Vieillard et al. — *Leverage the Average*** (NeurIPS 2020, `https://arxiv.org/abs/2003.14089`): Proves KL regularization implicitly averages past Q-estimates via Dual Averaging, replacing error *accumulation* with error *averaging* and improving horizon dependence from quadratic to linear. Directly motivates our numerical KL-regularized hypothesis belief update `pi_t`.
- **Vieillard, Pietquin & Geist — *Munchausen RL*** (NeurIPS 2020, `https://arxiv.org/abs/2007.14430`): Practical reparameterization adding scaled `log pi(a|s)` to immediate rewards to achieve implicit KL regularization. Candidate future extension for Route C RLVR internalization, NOT part of the initial stateless-LLM Track B loop.
- **Barlas, Sloman & Kaski — *GBOED: Robust Experimental Design via Generalised Bayesian Inference*** (`https://arxiv.org/abs/2511.07671`): Replaces standard Bayes updates and EIG with Gibbs/generalized Bayesian inference for robustness to outliers and misspecified likelihoods. Our closest non-LLM statistical rival — we adopt Huberized/generalized likelihoods inside RRHT AND include **`GBOED-FixedLibrary`** as a mandatory killer baseline so RRHT must prove real gain specifically from **open-world refactoring + adaptive prior decay**, not just robust likelihoods!
- **Ellis et al. — *DreamCoder*** (`https://arxiv.org/abs/2006.08381`): Alternates wake-phase program synthesis with sleep-phase Bayesian library compression (DSL abstraction + neural recognition). Shares our wake-sleep intuition, but targets cross-task program libraries rather than online single-world regularized hypothesis-tree refactoring under misspecified priors and active experimental design.
- **Automated Statistical Model Discovery with LMs (Box's Loop)** (`https://arxiv.org/abs/2402.17879`): Iterates LLM-driven model generation, fitting, criticism, and modification. Lacks Geist KL+entropy belief regularization across competing hypotheses, decaying prior anchors, and MDL+KL counterfactual ancestor re-branching. Directly represented by our **`Raw-LLM-BoxLoop`** baseline.
- **HypoGeniC** (`https://arxiv.org/abs/2404.04326`) & **HypoBench** (`https://arxiv.org/abs/2504.11524`): Bandit/UCB-guided iterative textual hypothesis generation and evaluation over static datasets. Operates primarily in natural-language rules over passive datasets rather than active experimental design with executable likelihoods, intrinsic reverse feasibility sets, and retrospective tree refactoring.
- **Frozen Sibling `hegel-bidir-llm` (`b10928cb5`)**: Proved that prompt-carried failure memory fails to beat neutral reflection at `pass@5` in 5-turn GPU kernel synthesis. Track B explicitly strips memory/pruning authority away from the LLM prompt to test whether numerical control fixes the root cause.

---

## Anchor 5: Proposed `hegel_rrht_llm` Architecture & Pre-Spend Falsification Protocol

### Strict Authority Separation (The Core Architectural Change)

| Component | Owner | Exact Responsibility | Forbidden |
|---|---|---|---|
| **Belief Simplex & Regularizer** | **Numerical RRHT Engine** | Maintains `pi_t` over executable hypotheses `m`; executes exact Geist KL + Entropy + Kalman-decaying prior update with Huberized/generalized log-likelihoods | Never delegates belief weights or pruning decisions to LLM prose |
| **Reverse Feasibility `F_m`** | **Numerical RRHT Engine** | Derives branch-intrinsic high-probability/conservation support directly from executable model `m`; applies hard exclusions **only** for verifiable domain bounds/unit constraints | Never keeps a global un-scoped blacklist `T-` |
| **Active Experiment Selector** | **Numerical RRHT Engine** | Picks next experiment `x_t` via mixture-weighted Gibbs/Expected Information Gain (or posterior disagreement) over surviving branches `m` | Never lets an LLM guess uninformative experiments directly from raw logs |
| **Periodic Tree Refactoring** | **Numerical RRHT Engine** | Every `K` experiments (or on joint-surprise alarm), evaluates ancestor split swaps and new residual hypotheses on the full empirical archive using `MDL_loo(T) - MDL_loo(T') > kappa_mig * D_struct(T' || T)` | Never rewrites the tree purely from recent noise or without out-of-fold validation |
| **Symbolic Proposer** | **Stateless LLM (`gpt-6.3-astra @ low` or similar)** | Invoked **ONLY** in two structured JSON slots: (a) initial textbook-prior library seeding at `t=0`, (b) proposing `M` candidate latent laws / split predicates / hidden variables when given compact residual-error summaries during a surprise alarm or scheduled refactor | **Zero conversational memory dump**, zero veto power, zero access to held-out eval worlds |

### Equal-Budget Matched Baseline Matrix (Planned for `DiscoverPhysics` / `BoxingGym` Dev Subset First)
1. **`Raw-LLM-BoxLoop`**: Standard iterative LLM hypothesis generation + criticism + experiment proposal (same total LLM calls & experiment evaluations).
2. **`GBOED-FixedLibrary`**: Robust generalized Bayesian optimal experimental design over the exact same `t=0` seeded hypothesis library (no refactoring / no new LLM proposals during search — isolates whether open-world refactoring adds real value over `GBOED`!).
3. **`LLM-Tree-NoReg`**: Identical tree + LLM proposer + refactoring, but greedy/unregularized Bayes updates (`lambda_kl = 0, tau -> 0`, no prior decay — isolates Geist regularization).
4. **`LLM-Tree-FixedPrior`**: Identical to full system, except static textbook prior weight (no contradiction/time decay — isolates Geist slide-45 bias elimination).
5. **`LLM-Tree-NoRefactor`**: Identical regularized engine with periodic refactoring & surprise-triggered LLM proposals disabled (isolates retrospective refactoring).
6. **`RRHT-LLM-Full`**: Complete numerical RRHT controller + stateless LLM proposer.

### Concrete Go/No-Go Falsification Criteria (Zero Live Spend Until Approved)
- **Primary metrics**: Held-out predictive log-likelihood / NRMSE on unseen experimental regimes (not just in-sample fit!), exact law/structure recovery score (where ground truth exists in `DiscoverPhysics`), and cumulative information-gain efficiency per environment query (`T=20..40`).
- **Dominance gate on dev subset** (`4–6` worlds across both prior-aligned and prior-violating/hidden-variable worlds): `RRHT-LLM-Full` must show clear net improvement over **both** `Raw-LLM-BoxLoop` AND `GBOED-FixedLibrary` AND `LLM-Tree-NoRefactor` under strictly equal LLM call counts and environment query counts before launching full 22-world or 10-domain sweeps.
- **Hard Stop-Loss**: If `GBOED-FixedLibrary` matches `RRHT-LLM-Full` on held-out prediction, or if the LLM proposer fails to synthesize valid executable open-world laws on surprise alarms (`> 50%` syntax/unidentifiability rate), abort scaling and pivot either to Track A's pure mathematical theory track or to Route C (`hegel-o2o-universal` RLVR weight internalization).

---

## Analytical Stress-Test Questions for `6.3 Astra Pro` (Max Effort)

Please act as a ruthless, zero-sycophancy Senior Area Chair / Research Architect and answer concisely:

1. **Novelty & Positioning Check**: How cleanly does **numerical Geist-regularized refactorable hypothesis trees + stateless LLM proposer** differentiate from the combination of **`GBOED`** (`2511.07671`) + **`DreamCoder`** (`2006.08381`) + **`Box's Loop`** (`2402.17879`)? What single theorem or empirical phenomenon would make top-venue reviewers (`NeurIPS/ICML/ICLR/TMLR`) treat this as a genuinely novel contribution rather than "GBOED wrapped in an LLM"?
2. **Top 3 Architectural Kill-Shots**: Where is this Track B design most likely to fail catastrophically on **`DiscoverPhysics`** or **`BoxingGym`** (e.g., parameter-fitting cost/identifiability of LLM-proposed ODE/force laws, generalized likelihood tempering `eta` vs `lambda_kl`, non-stationarity vs stationary physical laws, MDL calibration when continuous parameters differ across branches, EIG over non-nested hypotheses)?
3. **≥2 Concrete Design Upgrades / Minimal Pilot Design**: Before writing a single line of `hegel_rrht_llm/` code, recommend **≥2 concrete architectural refinements** AND the sharpest minimal `4–6` world pilot (which specific benchmark and exact equal-budget metric/baseline tweak) to falsify or validate Track B cheaply.
