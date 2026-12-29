# Architecture Specification: Dual-Prior Bidirectional Hegel Machine (`hegel_dualprior`)

> **Status**: Pre-implementation contract for `feat/hegel-2d-dualprior` (branched from `feat/hegel-2d-hybrid @ 60ccfe5b4`).
> **Scope**: Zero-LLM CPU dual-domain validation prototype with one genuinely shared domain-agnostic engine (`hegel_dualprior/core.py`) instantiated across **Domain A** (unknown-likelihood road-network interdiction) and **Domain B** (budget-constrained 120-law compositional mechanistic discovery on exact `DiscoverPhysics @ 33b7fa9`).

---

## 1. Unified Core Engine (`hegel_dualprior/core.py`)

Both domains MUST instantiate and execute `DualPriorEngine`, `ContradictionMonitor`, and `ReverseFeasibility` from `hegel_dualprior/core.py`. No domain may bypass `core.py` for prior updates, contradiction unloading, reverse-cut accounting, or policy smoothing.

### 1.1 `ReverseFeasibility`
```python
@dataclass(frozen=True)
class ReverseFeasibility:
    hard_feasible: bool
    cut_reason: str
    cut_cost: float
    support: np.ndarray | None = None   # Optional regime-extracted feasible mask / weight vector
```
- `hard_feasible=False` denotes a **verifiable, data-consistent exclusion** (never a soft heuristic or failure blacklist).
- `cut_cost >= 0.0` charges the exact computational cost of running the reverse check into the domain's budget meter.
- `support` carries the regime-extracted feasible subset / uncertainty-set support used by downstream Adaptive DRO decision synthesis (Domain A).

### 1.2 `ContradictionMonitor` (Clone-Invariant, Decoupled Base MDL + Unloadable Dogma Prior)
Tracks a canonical dictionary of active regime/model IDs with:
- **Cumulative log-evidence ledger** `cum_score[m]` (initialized to `0.0` on canonical birth; zero counting-measure entropy term `+tau H(q)` on posterior beliefs!).
- **Decoupled universal simplicity + unloadable domain dogma prior** (updated in `results_v3`):
  $$\log q_t(m) = \mathrm{CumScore}_t(m) + \log h_{\text{base}}(m) + \alpha_t \log h_{\text{dogma}}(m) - Z_t$$
  where `h_base(m)` (default `1.0` when omitted, backward-compatible with Domain A) encodes persistent universal simplicity / Occam preference (`exp(-0.12 * complexity)` in Domain B) and `h_dogma(m)` encodes unloadable domain-specific textbook/rationality dogma (`5.0` for classical anchors, `1.0` otherwise in Domain B). Reducing `alpha_t -> 0` cleanly unloads ONLY domain dogma without discarding universal simplicity.
- **Clone invariance guarantee**: Verified across all 6 modes (`no_prior`, `mdl_only`, `fixed`, `time_decay`, `contradiction`, `contradiction_group_best`) with equal and unequal splits (`max diff = 6.66e-16 < 1e-12`).
- **Six explicit `prior_mode` settings** (shared across domains):
  - `"no_prior"`: `h_base == 1`, `alpha_t == 0`.
  - `"mdl_only"`: `h_base` active, `alpha_t == 0` (`h_dogma` unused for inference/priority).
  - `"fixed"`: `h_base` active, `alpha_t == alpha_0`.
  - `"time_decay"`: `alpha_{t+1} = alpha_t * gamma` (blind exponential decay).
  - `"contradiction"`: compares prior-weighted mean loss vs best active loss (Domain A compatibility).
  - `"contradiction_group_best"` (Domain B `results_v2`/`results_v3`):
    $$c_t = \max\bigl(0,\; \min_{m \in \mathcal{H}_{\text{anchor}}} \ell_t(m) - \min_{m \in \mathcal{M}_{\text{active}}} \ell_t(m) - \delta_0\bigr), \qquad \alpha_{t+1} = \alpha_t \exp\bigl(-\kappa_c \cdot c_t\bigr)$$
    where $\mathcal{H}_{\text{anchor}} = \{m \text{ active}: h_{\text{dogma}}(m) > h_{\text{thresh}}\}$ (`h_thresh = 1.0`, zero world knowledge) and $\ell_t(m)$ is evaluated on **fresh non-overlapping checkpoint batches** (`8, 4, 4, 4` trajectories).
  - Also supports optional **open-world surprise alarm** for retrospective regime expansion (Domain A).

### 1.3 Policy-Space Geist Regularization Helper (`smooth_policy`)
Implements optional KL + entropy regularization **strictly on the action/patrol distribution $\pi_t$** (NOT on static hypothesis beliefs):
$$\pi_{t+1}(v) \propto \bigl(\pi_t(v)^{\beta} \cdot u_t(v)^{1-\beta}\bigr)^{\text{temp}} \quad \text{or exact mirror-descent solution } \max_{\pi \in \Delta} \langle \pi, s_t\rangle - \lambda_{\pi} \mathrm{KL}(\pi \| \pi_t) + \tau_{\pi} H(\pi)$$
When `policy_kl_beta == 0` (and `policy_entropy_tau == 0`), reduces identically to the unregularized target distribution (exact ablation `DualPrior-NoPolicyReg`).

---

## 2. Domain A: 400-Node Weighted Planar Road-Network Multi-Regime Interdiction (`domain_a_interdiction.py`)

### 2.1 Road Network Generator (`N = 400`)
- Deterministic seeded planar-like graph on `[0, 20] x [0, 20]` with `N = 400` nodes (jittered `20x20` grid + diagonal arterial highways + shortcut connectors), guaranteed single connected component.
- Edge attributes:
  - `road_class` in `{"highway", "secondary", "alley"}` with distinct traversal costs per mobility mode (`foot`, `moto`, `car`).
  - Precomputed shortest-path distance matrices `dist[mode]` (shape `(400, 400)`) per mobility mode using `scipy.sparse.csgraph.dijkstra`.
- Node attributes (all public to defender):
  - `zone` in `{"residential", "commercial_hub", "corridor", "industrial"}`
  - `payoff`: target value in `[0.5, 3.0]`
  - `exposure`: detection/risk exposure in `[0.2, 1.5]`
  - `outside_option_gap`: public rationality/incentive-compatibility indicator (negative/low in `commercial_hub`, high in `residential`/`corridor` — reflects the user's "rational actor would not camp indefinitely in a low-payoff high-exposure supermarket" axiom).
  - Pre-designated `hub_nodes` (`~20–24` contiguous nodes forming the low-outside-option commercial/supermarket hub).

### 2.2 Latent Adversary & Public Observation Boundary (Zero Exact Likelihood)
- Defender receives ONLY: public graph, public node/edge attributes, and each round's observed incident node `o_t` (with `10%` probability shifted to a random 1-hop neighbor as reporting noise).
- Defender NEVER sees the adversary's true mobility mode, true anchor, true effort/laziness coefficient, true scenario name, exact quantal-response temperature, or regime-switch time.
- **Scenarios (`T = 40` rounds, `B = 8` patrols/round = `2.0%` coverage)**:
  1. `S1_RationalNormal`: Single latent `(anchor, mode)` respecting mobility reachability radius and positive outside-option rationality (avoids `hub_nodes`).
  2. `S2_AnomalousInsider`: Adversary operates persistently out of an anchor inside `hub_nodes` (violates the soft outside-option prior!).
  3. `S3_RegimeSwitch`: Starts with `(anchor_1, mode_1)` for `t <= 15`, switches cleanly to `(anchor_2, mode_2)` (different mode & corridor) for `t > 15`.
  4. `S4_NoisyDrifting`: Slowly drifts anchor along road corridor every 5 rounds + `20%` tactical outlier jumps to random high-payoff nodes.
  5. `S5_OpenWorldCorridor`: Normal for `t <= 17`, then switches (`t > 17`) to a **two-anchor highway raid corridor** pattern outside the initial single-anchor regime library.
- **Hit Criterion**: Round `t` is a hit (`1`) if the true (noiseless) incident node `v_t` is in defender's patrol set `A_t` (`|A_t| == 8`); otherwise `0`.
- **Reported Metrics** (30 paired seeds, 10,000-draw paired bootstrap 95% CIs):
  - Mean hit rate (`overall`, `cold_start: t <= 10`, `mid_late: t > 10`, `post_shift` for S3/S5)
  - **CVaR-10% tail hit rate** (mean across the worst 10% of seeds, and per-episode tail coverage metric measuring worst-case regime risk!)
  - **Worst-regime expected coverage / robustness score** (for Adaptive DRO evaluation)

### 2.3 Forward Regime Tree → Reverse Ambiguity Extraction & 9 Matched Arms
Candidate regime families share structural mobility modes (`foot`, `moto`, `car`), laziness/effort bandwidths (`lazy`, `moderate`, `mobile`), and anchors (coarse spatial cluster centroids or candidate nodes). Each regime hypothesis `m` induces a **reverse feasibility/support set** `support(m)` directly from the road graph (`dist[mode][anchor, v] <= R(mode, laziness)` plus mode-accessible road edges).
- **Adaptive DRO Patrol Selection**: Given active posterior weights `q_t(m)` and each surviving regime's **support-restricted $\epsilon$-contamination ambiguity set** $\mathcal{U}_m = \{(1-\epsilon_m)P_m + \epsilon_m R : \operatorname{supp}(R) \subseteq S_m\}$ (a restricted subset of the radius-$\epsilon_m$ TV ball, centered on empirical regime-restricted frequencies supported strictly on `support(m)` with radius shrinking as effective regime samples grow and expanding under surprise), choose patrol set `A_t` (`|A_t| = 8`) to maximize robust expected capture value (minimum capture probability $(1-\epsilon_m)P_m(A)$ per regime before optional policy smoothing, since $|S_m| \ge 10 > B = 8$).
- **Policy Regularization Status (Pruned Empirically)**: `policy_kl_beta = 0.12, policy_entropy_tau = 0.05` yielded only `+0.13 pp` vs `DualPrior-NoPolicyReg` (95% CI `[-0.22, +0.45]`); formally pruned from headline claims.
- **Matched Expansion Controls (`11` arms total in `results_v2`)**: Includes `Flat-UniformBayes+Expansion` (sharing the exact same 4-report surprise alarm and 2-center highway proposal generator as `DualPrior-Full`) and `DualPrior-Full-NoExpansion` alongside the original 9 arms.
- **Soft Outside-Option Prior**: Gives higher prior mass `h(m)` to regimes anchored outside low-utility `hub_nodes` (and lower, strictly positive mass to `hub_nodes` regimes — never zero!).
- **Open-World Refactoring**: When `ContradictionMonitor` detects rolling surprise (all single-anchor regimes incur high residual loss after `t`), spawns multi-anchor highway-corridor regimes into the candidate set using only observed past incident nodes (never peeking at scenario labels!).
- **All 9 Arms** (strictly anti-strawman, all share exact same graph, `B = 8` budget, and incident stream):
  1. `DualPrior-Full` (reverse cuts + Adaptive DRO + soft outside-option prior + contradiction unloading + open-world refactor + Geist policy smoothing)
  2. `DualPrior-NoPolicyReg` (`policy_kl_beta = 0`, `policy_entropy_tau = 0`)
  3. `DualPrior-NoPrior` (`prior_mode = "no_prior"`)
  4. `DualPrior-FixedPrior` (`prior_mode = "fixed"`)
  5. `DualPrior-TimeDecayPrior` (`prior_mode = "time_decay"`)
  6. `DualPrior-NoReverseCut` (drops road-graph reverse feasibility cuts & regime support extraction; uses unpruned global soft distance weighting across all 400 nodes)
  7. `Static-DRO-Global` (single global ambiguity set around empirical frequencies, no regime branching/cuts)
  8. `Flat-GraphKDE` (strong non-parametric graph-heat-kernel KDE over observed incidents with tuned bandwidth + recency decay)
  9. `Flat-UniformBayes` (strong flat mixture over all `(anchor, mode)` hypotheses with uniform prior, no reverse cuts, no DRO, pure expected-value top-8 patrol)

---

## 3. Domain B: Budget-Constrained 120-Law Compositional Discovery (`domain_b_discovery.py`)

### 3.1 Exact `DiscoverPhysics @ 33b7fa9` Physics
Copied verbatim from `DiscoverPhysics` (`yoshida4`, `dt = 0.005`, `softening = 0.05`, `noise_frac = 0.05`, `TIMES = [0.5, 1.0, ..., 5.0]`):
- `_WORLD_VARS`: `gravity: 4.283`, `fractional: 5.721`, `extra_dimensions: 4.248`, `yukawa: 5.677`, `oscillator: 6.332` (`sigma_obs = 0.05 * sqrt(world_var)`).
- Exact force laws:
  - `gravity`: `q / (2 * pi * s)`
  - `fractional`: `q / (2 * pi * s**2)`
  - `extra_dimensions`: `0.25 * q * s * sum_{n=-20}^{20} (s**2 + (n*pi)**2)**(-1.5)`
  - `yukawa`: `q * k1(s / 2) / (4 * pi)`
  - `oscillator`: `5 * cos(0.5 * pi * t) * q / (2 * pi * s)`
- Exact analytic ratio test assertions (must pass in `pytest -W error`):
  - `extra_dimensions / gravity` at `s0` for `r0 = 0.65, 1.50, 4.00`: `2.45846`, `1.25742`, `1.00056` (within `1e-4`).
  - `yukawa / gravity` at `s0` for `r0 = 0.65, 1.50, 4.00`: `0.90596`, `0.71199`, `0.27970` (within `1e-4`).
- Held-out evaluation panel: exact 6 cells (`[0.55, 0.85]`, `[1.2, 2.0]`, `[3.5, 5.0]` × `q in {0.5, 2.0}`) × 8 noiseless trajectories = 48 trajectories; metric `L = mean_{t in {8,12,16,20}, c} log(1e-4 + E_tc)`.
- Query schedule: 20 observed trajectories per run (balanced across near/mid/far radii and `q in {0.5, 2.0}`), identical across arms so budget-efficiency vs accuracy is completely unconfounded!

### 3.2 Systematic 120-Law Compositional Candidate Library (`M = 120`)
Constructed parametrically from a domain-agnostic symbolic grammar (NO world names, NO hardcoded target parameters, shuffled deterministically):
- **Group 1 — Valid Textbook Laws (`~8` laws, higher soft prior `h`)**: `inv_r`, `inv_r2`, `power_law`, `two_scale_radial`, simple rational/logarithmic textbook forms.
- **Group 2 — Valid Non-Standard / Exotic Physical Laws (`~22` laws, moderate/low positive soft prior `h`)**: includes `yukawa_k1`, `kk_image_sum`, `cos_mod_inv_r`, `cos_mod_inv_r2`, `exp_screened_inv_r`, `exp_screened_inv_r2`, `sin_mod_inv_r`, `damped_osc_inv_r`, `stretched_exp_inv_r`, `broken_power_law`, `dipole_plus_monopole`, `shifted_soft_inv_r`, `q_dependent_screen`, etc. (all with bounded positive amplitude & valid parameters).
- **Group 3 — Physically / Algebraically Infeasible Compositional Proposals (`~90` laws, generated systematically from the same grammar without hard labels!)**:
  - Repulsive / wrong-sign forces (`-a * q / s`, `-a * q / s^2`, `-a * q * exp(-s/b) / s`, etc.)
  - Wrong charge/source scaling laws (`a / s` [`q^0`], `a * q^2 / s`, `a / (q * s)`, `a * q^3 / s^2`, etc.)
  - Unphysical radial growth / wrong asymptotics (`a * q * s`, `a * q * s^2`, `a * q * exp(+s/b)`)
  - Singular / non-finite / explosive terms (`a * q / (s - 0.7)`, `a * q * exp(2 * t) / s`, `a * q / log(s + 0.35)`, etc.)
  - Notice: **every arm receives the exact same 120 candidate structs with NO feasibility tag, NO category label, and NO prior knowledge of which law generated the data!**

### 3.3 Rigorous Data-Only Weak-Form Reverse Invariant Pre-Filter (0% False Elimination!)
Because `sigma_obs ≈ 0.10–0.13` and `dt_obs = 0.5`, naive 2nd finite differences explode in variance. Instead, Domain B uses **exact smooth weak-form integral invariants** against compactly supported test functions $\phi_m(t)$ vanishing with $\phi'_m(t) = 0$ at the boundary of $[t_1, t_T] = [0.5, 5.0]$ (e.g., $\phi_m(t) = \sin^2(\pi (t - t_1)/(t_T - t_1)) \cos((m-1)\pi (t - t_1)/(t_T - t_1))$ or Hann-windowed basis):
$$\int_{t_1}^{t_T} \mathbf{x}(t)\,\phi''_m(t)\,dt \;=\; \int_{t_1}^{t_T} \mathbf{a}(t)\,\phi_m(t)\,dt \;=\; -\int_{t_1}^{t_T} f(s(t), t, q)\,\frac{\mathbf{x}(t)}{\max(r(t), 10^{-12})}\,\phi_m(t)\,dt$$
Using discrete quadrature weights on the 10 observed timestamps `TIMES`, for any candidate law $f(s, t, q; \theta)$:
1. **Hard Verifiable Domain / Limit Checks (`hard_feasible = False`)**: Exclude strictly when ALL shape probes fail via separated reasons:
   - `"nonfinite"`: actual `NaN` or `Inf` in force evaluation;
   - `"force_limit_exceeded"`: finite force magnitude exceeding `1e6` even at minimum amplitude;
   - `"domain_invalid"`: invalid domain evaluation.
   Verified empirically at **`0 / 1,500` false hard exclusions** across all 5 worlds × seeds `0..299` on all 3 libraries (`full120`, `plausible78`, `dogma_stress160`).
2. **Reversible Statistical Weak-Form Deferral (`hard_feasible = True`, deferred queue)**: Candidates whose best feasible parameter on the coarse weak-form probe exceeds the empirical noise + quadrature margin (`weakform_residual`) are **NOT permanently deleted** — they are placed in a **reversible deferred queue** for one checkpoint, re-evaluated as fresh trajectories arrive, and remain eligible for fitting once non-deferred candidates finish (previously fitted laws always retain posterior eligibility). Empirically, only `3 / 1,500` cases (`5` checkpoint events on `extra_dimensions` seeds `148, 235, 271`) were temporarily deferred; all remained reachable.
   - Note: `sigma_obs` is calibrated per world and used strictly for noise normalization; pole and time-exponential distractors exhibit finite-precision numerical divergence on unstable trajectories (disclosed explicitly; `0` crashes, true-world C++/NumPy parity `<= 3.55e-15`).
3. **Consistent Deterministic Failed-Grid Retirement**: If a candidate's fixed initialization grid fails deterministically, retire that grid identically across ALL arms (`0` repeated failed retries).
3. **Honest Budget Charging (`RolloutMeter`)**:
   - Every candidate ODE trajectory integration in fitting or prediction is charged identically (`1.0` rollout per 5-unit trajectory).
   - Every weak-form analytic acceleration evaluation at observed `(s, t, q)` points is charged honestly into the **exact same `RolloutMeter`** at `1 / 1000` rollout equivalent per point evaluation (because `yoshida4` runs `1,000` steps per 5-unit trajectory; 10 points = `0.01` rollout equivalent per shape probe!).
   - Hard cap: **`B_total = 12,000` rollout equivalents per run** across checkpoints `t in {8, 12, 16, 20}` (all 4 checkpoints share the cumulative `12,000` budget; held-out panel evaluation predictions are charged separately or reported clearly alongside run compute so fitting + pre-filtering stay strictly bounded at `<= 12,000`!).
     - Even cleaner: count ALL fitting + pre-filter + prediction-for-scoring rollouts inside `B_total = 12,000`! (Only external noiseless panel scoring is outside `B_total`, reported transparently as a separate column `eval_rollouts`.)

### 3.4 Three Library Subsets (`full120`, `plausible78`, `dogma_stress160`) & 7 Matched Arms (`results_v3`)
- **`full120`**: Original 120 unique compositional laws (`8` textbook anchors, `22` valid non-standard, `90` sign/power/growth/extreme variants; `5` deterministic shuffle seeds `4831..4835`).
- **`plausible78`**: Removes all `42` extreme singular/explosive forms (`outward_exp`, `pole`, `log_pole`, `inner_log`, `outer_root`, `time_exp`, `time_exp2`), retaining `78` plausible laws (`8` textbook anchors).
- **`dogma_stress160`**: Adds `28` classical textbook anchors (`36` total) + `54` plausible non-textbook compositions to `plausible78` (`160` unique non-extreme laws; `inv_r` and `inv_r2` among the `36` anchors; `kk_image_sum`, `yukawa_k1`, `cos_mod_inv_r` non-textbook). Designed specifically to stress-test the **Dogma Catch-22**: when `36` textbook anchors exceed a checkpoint's fitting quota, pure priority ordering can block exotic challengers from being tested, preventing contradiction detection from firing until an alternative enters!
- **All 7 Arms** (`8` paired seeds × `5` worlds × `5` permutations; `UnlimitedOracle` fits union once per `(world, seed)` and projects per library):
  1. `DualPrior-Full` (reversible weak-form + hard screening, `h_base` MDL + `alpha_t * h_dogma`, `contradiction_group_best`)
  2. `DualPrior-NoReverseCut` (no screening, `h_base` + `alpha_t * h_dogma`)
  3. `DualPrior-NoPrior` (screening, neither `h_base` nor `h_dogma`)
  4. `DualPrior-MDLOnly` (screening, persistent `h_base` MDL only, `alpha_t = 0`)
  5. `DualPrior-FixedPrior` (screening, `h_base` + fixed `alpha_t = 1` `h_dogma`)
  6. `Flat-BMD-Budgeted` (no screening, uniform round-robin BMD, `B_total = 12,000`)
  7. `Flat-BMD-UnlimitedOracle` (uncapped exhaustive reference)

---

## 4. Strict File Whitelist
1. `hegel_dualprior/__init__.py`
2. `hegel_dualprior/core.py`
3. `hegel_dualprior/domain_a_interdiction.py`
4. `hegel_dualprior/domain_b_discovery.py`
5. `hegel_dualprior/runner.py`
6. `tests/hegel_dualprior/test_dualprior.py`

ZERO other tracked files may be modified.
