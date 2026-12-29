# Track A Prototype & 60-Seed Ablation Dossier: Regularized Refactorable Hypothesis Trees (`hegel_rrht`)

- **Status**: Completed, Tier-L audited (2 passes, `53/53 pytest -W error`, `234,000` independently replayed steps, `0` gate reversals, `0` NaNs/obstacle violations) — submitted **separately** from Track B for independent `6.3 Astra Pro` evaluation.
- **Response Language**: Please respond in **English** only.

---

## Anchor 1: Repository, Branch, Pushed Code & Isolation

- **GitHub Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/hegel-rrht-geist` (branched from `feat/hegel-2d-hybrid @ 60ccfe5b4ed5f7c991e60fafd3db139d23230287`; this commit pushes the Tier-L-repaired `hegel_rrht/` prototype + this dossier on top of `7202fc775`).
- **Frozen Sibling Lines (`0` bytes modified)**:
  - `Hegel Machine/` (`feat/hegel-2d-hybrid @ 60ccfe5b4`, unified 2D Hegel monograph)
  - `.worktrees/hegel-bidir-llm/` (`feat/hegel-bidir-llm @ b10928cb5`, frozen `FROZEN_NEGATIVE` empirical study prepared for TMLR / NeurIPS Evaluations & Datasets)
  - `.worktrees/hegel-o2o-universal/` (`7c27a5261`, ATMS + RLVR weight internalization on `node007`)
- **Code Inventory (`hegel_rrht/`)**:
  - `hegel_rrht/env.py` — `20×20` multi-regime sequential active stakeout sandbox (`GridSpec`, `PublicObservation`, 5 stress-test scenarios, uniform in-bounds boundary jitter)
  - `hegel_rrht/rrht.py` — representation-invariant relative-entropy Geist update (`geist_update`, plus legacy `geist_update_counting_legacy`), branch-intrinsic reverse feasibility `F_m`, adaptive prior decay, 3-fold alternating-block CV structural search, exact deployed-state acceptance gate, mass-conserving migration (`max error = 4.44e-16`, newborn cap `0.25`)
  - `hegel_rrht/baselines.py` — 13 matched comparators including complete `2×2` factorial (`FrozenTopo/Refactor` × `ClosedLib/OpenKDE`), `OrdinaryBayes_FullTree`, `RRHT_NoKL_MatchedTemp`, `ClosedBayes_IMM`, `OnlineKDE_NonParam`, and `OnlineKDE_Strong`
  - `hegel_rrht/runner.py` & `tests/hegel_rrht/test_rrht.py` (`53 passed, 0 warnings, 0 skipped`, `3.25s`; `60`-seed sweep `3,900` episodes in `26.960s`)

---

## Anchor 2: Original Conception, Failure Autopsy & Evolution Arc

This Track A mathematical prototype tests the 4 new pillars proposed on 2026-12-29 after inspecting the project genesis (`Hegel Machine/paper/hegel_unified_2d/ORIGIN_GENESIS.md`, `Hegel Machine/paper/hegel_u4_arxiv/ORIGIN_GENESIS.md`) and closing frozen sibling `feat/hegel-bidir-llm @ b10928cb5`:
- In `hegel-bidir-llm`, Experiment B (`6,720` calls + `797/797` blind remeasurements) proved that prompt-carried failure memory failed at `pass@5` (`C 260/336` vs `R 262/336` vs `D 275/336`, `C−R = -0.60 pp`, `p = 1.000`, CI `[-4.76, +3.27] pp`), and Route A (`2,304` calls) showed hard cross-task vetoes caused `3/5` Turn-1 Late false skips.
- **The 4 new mathematical pillars isolated here (zero LLM variance)**:
  1. **Representation-invariant Geist KL + relative-entropy + adaptive prior update** over the hypothesis simplex (replacing counting-measure entropy to eliminate clone inflation!).
  2. **Branch-intrinsic reverse feasibility `F_m`** extracted from each hypothesis's own law (`>= 90%` probability support inside `F_hard`), replacing global disconnected `T-` blacklists.
  3. **Verifiable hard obstacles (`F_hard`) vs. soft decaying rationality/outside-option priors** (e.g., supermarket zone `Z_mkt` receives `2%` soft mass, never hard zero).
  4. **Periodic retrospective counterfactual tree refactoring** (3-fold alternating-block CV, outlier-capped 9-nat loss, exact deployed-state acceptance check, mass-conserving migration).

---

## Anchor 3: Sandbox Specification & Stress-Test Scenarios (Zero Oracle Access)

- **Map**: `20×20` discrete grid (`400` cells), ~10% impassable hard obstacles `O_hard`, arterial cross (`x=10` or `y=10`), anchors `A_res=(4,5)` & `A_res2=(15,15)`, commercial/supermarket zone `Z_mkt` (`13<=x<=17, 2<=y<=6`).
- **Budget & Protocol**: `T = 60` rounds, `B = 25` distinct cells/round (`6.25%` of grid), public context `z_t = (day_type, hour_bin, cue_spurious, zone_signal) in {0,1}^4` revealed before acting, public feedback `(t, z_t, o_t, hit_t)` only. `60` paired seeds per scenario (`3,900` episodes, `234,000` decisions).
- **External Benchmark Anchors for Next Stage**:
  - `DiscoverPhysics` (`https://arxiv.org/abs/2605.26087`, `https://github.com/SampsonML/DiscoverPhysics`) — 22 interactive N-body worlds (11 public)
  - `BoxingGym` (`https://arxiv.org/abs/2501.01540`, `https://github.com/kanishkg/boxing-gym`) — 10 probabilistic experimental-design domains
  - `DiscoveryWorld` (`https://arxiv.org/abs/2406.06769`, `https://github.com/allenai/discoveryworld`) — 120 tasks across 8 topics
- **5 Stress-Test Scenarios**:
  1. `S1_PriorAligned`: Random latent regime from `{FootLazy, MotoArterial, CarHighway}`, `0` mass in `Z_mkt`, `2%` outlier corruption.
  2. `S2_NoisyOutliers`: Same closed library as `S1`, **`20%` uniform outlier reports**.
  3. `S3_WrongEarlySplit`: True law splits on `day_type` (`0`: `MotoArterial`, `1`: unmodeled `A_res2`); for `t < 12`, `cue_spurious == day_type` w.p. `0.90`, decoupling to `0.50` for `t >= 12`.
  4. `S4_PriorViolated_Supermarket`: Insider operates inside `Z_mkt` (`97.5%` market mass, `2.5%` arterial spill), directly violating the `2%` soft outside-option prior.
  5. `S5_OpenWorldShift`: `FootLazy` for `t < 25`, abrupt shift at `t = 25` to unmodeled diagonal/anti-diagonal corridors conditioned on `hour_bin`.

---

## Anchor 4: Prior-Work & Anti-Strawman Baseline Contrasts (Verified URLs)

- **Geist, Scherrer & Pietquin (ICML 2019, `https://arxiv.org/abs/1901.11275`)**: Unified convex-conjugate regularized DP; warns fixed static anchors produce permanent bias (`q_*^tau != q_*`). Tested directly by `FixedPriorTree` and `RRHT_NoKL_MatchedTemp`.
- **Vieillard et al. (*Leverage the Average*, NeurIPS 2020, `https://arxiv.org/abs/2003.14089`)**: Shows KL anchoring averages noise in approximate value iteration. Our `OrdinaryBayes_FullTree` tests whether regularized belief smoothing beats true unit-weight cumulative Bayes (`lambda_kl = eta = 1, tau = beta_t = 0`).
- **Vieillard, Pietquin & Geist (*Munchausen RL*, NeurIPS 2020, `https://arxiv.org/abs/2007.14430`)**: Log-policy implicit KL regularization (future Route C relevance).
- **Barlas, Sloman & Kaski (*GBOED*, `https://arxiv.org/abs/2511.07671`)**: Robust generalized Bayesian inference for outliers/misspecification; reflected in `ClosedBayes_IMM` (clutter likelihood) and our bounded log-scores.
- **Yuh, Park, Choi et al. (*BMD*, `https://arxiv.org/abs/2610.25747`)** & **Kevin Murphy (*MDA*, `https://arxiv.org/abs/2608.09696`)**: Recent LLM + Bayesian hypothesis expansion/refitting baselines motivating strict comparison against strong non-parametric / flat open pools (`OnlineKDE_NonParam`, `OnlineKDE_Strong`).
- **Chipman et al. (*Bayesian CART*, `https://proceedings.mlr.press/r1/chipman97a.html`)** & **Taddy et al. (*Dynamic Trees*, `https://arxiv.org/abs/0912.1586`)**: Tree split-swap precedents.
- **Frozen `hegel-bidir-llm @ b10928cb5`**: Empirical proof that prompt-carried pitfalls fail to beat neutral reflection at `pass@5`; motivated moving belief control strictly into math.

---

## Anchor 5: Verified Track A v2 Results (`60` Paired Seeds, `3,900` Episodes)

### 5A. Mathematical Fixes Verified Before Running v2
Our first Tier-L audit (`7202fc775`) caught the exact **clone-inflation bug** under counting-measure entropy: splitting a hypothesis with `0.50` mass into `k=4` identical copies inflated its aggregate mass to **`0.528002`** (converging to **`0.80`** under repeated equal scores). Replacing counting-measure entropy with **relative entropy against a conserved reference base measure `mu`** (`log pi' = (q + lambda_kl*log(pi) + lambda_prior*log(h) + tau*log(mu)) / Z`) reduced clone error for `k=2,4,10` to **`3.33e-16`**. We also fixed: `2×2` factorial un-confounding (`A02`), 3-fold alternating-block CV (`A04`), exact deployed-state gate checking (`0/1,510` reversals, `A05`), mass-conserving migration (`max error 4.44e-16`, `A06`), temperature-matched `NoKL` + `OrdinaryBayes_FullTree` (`A07`), identical EM init (`A08`), 9-nat loss cap (`A09`), and uniform boundary jitter (`A10`).

### 5B. Disclosed Residual P2 Items (From Tier-L Recheck)
1. `A01` (reproducibility seed derivation): `runner.py` derives `120` distinct `env_seed`/`agent_seed` values from `SeedSequence(trial_idx)` (zero RNG coupling; no shipped agent accesses `env_seed`, though an adversary knowing the master formula could theoretically recover private seeds).
2. `A06` (float64 rounding): 8 deployed newborn masses hit `0.25000000000000006` (1 ULP above `0.25`, max transport error `4.44e-16`).
3. `A09` (single-outlier sensitivity during refitting): in `S2` seed 20 step 23, removing corrupted report 16 flips CV gain from `+5.242` to `-2.257` because only the most recent saturated observation is filtered during refitting. Still, `S2` false splits dropped from `43/60` (v1) to **`3/60`** (v2, retained **`2/60`**).

### 5C. Headline Macro Table (`18,000` Decisions / Agent)

| Agent | Overall Hit | Hit 1–15 | Hit 16–30 | Hit 31–60 | Mean Log | Late Log | Refactors |
|---|---:|---:|---:|---:|---:|---:|---:|
| `OnlineKDE_Strong` (`σ=2.0, γ=.97, T=.4`) | **`57.12%`** | `47.5%` | `59.1%` | `60.91%` | `-4.624` | `-4.519` | `0.00` |
| `OnlineKDE_NonParam` (`σ=1.6, γ=.92`) | `57.06%` | **`47.8%`** | `58.0%` | `61.23%` | **`-4.594`** | **`-4.448`** | `0.00` |
| `RRHT_NoPrior` | `56.86%` | `39.3%` | **`61.9%`** | **`63.11%`** | `-4.960` | `-4.565` | `0.79` |
| **`RRHT_Full`** | **`56.67%`** | `39.2%` | `61.7%` | **`62.91%`** | `-4.909` | `-4.506` | `0.78` |
| `OrdinaryBayes_FullTree` | `55.25%` | `36.5%` | `60.0%` | `62.27%` | `-5.061` | `-4.650` | `0.82` |
| `RRHT_FrozenTopo_OpenKDE` | `51.62%` | `39.0%` | `56.9%` | `55.29%` | `-5.033` | `-4.654` | `0.65` |
| `RRHT_NoKL_MatchedTemp` | `51.45%` | `36.9%` | `56.4%` | `56.24%` | `-5.099` | `-4.714` | `0.81` |
| `FixedPriorTree` | `47.65%` | `37.8%` | `51.5%` | `50.62%` | `-5.129` | `-4.815` | `0.78` |
| `RRHT_Refactor_ClosedLib` | `35.47%` | `37.5%` | `37.6%` | `33.41%` | `-6.700` | `-7.058` | `0.38` |
| `RRHT_FrozenTopo_ClosedLib` | `35.21%` | `37.4%` | `37.3%` | `33.03%` | `-6.807` | `-7.248` | `0.02` |
| `GreedyNoReg` | `34.27%` | `31.8%` | `33.0%` | `36.14%` | `-9.806` | `-10.304` | `0.00` |
| `ClosedBayes_IMM` | `34.06%` | `37.4%` | `36.7%` | `31.07%` | `-6.694` | `-7.040` | `0.00` |
| `HardReversePrune` | `9.73%` | `17.2%` | `7.2%` | `7.27%` | `-5.838` | `-5.886` | `0.00` |

### 5D. Complete `2×2` Factorial (Un-Confounded Isolation of Topology Revision)

| Topology | Closed Library | Open KDE |
|---|---:|---:|
| Frozen after `t=10` | `35.21%` | `51.62%` |
| Revisable | `35.47%` | **`56.67%`** |
| **Revision Lift** | **`+0.26 pp`** | **`+5.06 pp`** (`[+4.66, +5.42]`, `60W/0L/0T`) |

- Structural recovery diagnostics: `S2` irrelevant split accepted `3/60` (retained `2/60`); `S3` correct final `day_type` root **`60/60`**; `S5` correct final `hour_bin` root **`55/60`**.

### 5E. Per-Scenario `RRHT_Full` Hit Rates & Paired Contrasts (`pp`, `10,000`-Draw Bootstrap)

| Metric / Comparator | `S1` | `S2` (20% out.) | `S3` (bad split) | `S4` (supermkt) | `S5` (shift) | Macro Δ [95% CI] | W/L/T (`p`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`RRHT_Full` abs hit** | **`52.67%`** | **`52.61%`** | **`44.42%`** | **`72.11%`** | **`61.56%`** | **`56.67%`** | — |
| vs `OnlineKDE_Strong` | `+5.36` | `+6.53` | `-1.56` | **`-16.08`** | `+3.53` | `-0.44 [-1.03, +0.14]` | `27/32/1 (0.60)` |
| vs `OnlineKDE_NonParam` | `+6.11` | `+7.56` | `+0.61` | **`-15.44`** | `-0.78` | `-0.39 [-1.05, +0.23]` | `28/29/3 (1.00)` |
| vs `RRHT_NoPrior` | `-0.50` | `-0.25` | `+0.03` | `0.00` | `-0.19` | `-0.18 [-0.33, -0.04]` | `12/28/20 (0.017)` |
| vs `OrdinaryBayes_FullTree` | `-0.42` | **`+6.86`** | `+1.06` | `-0.08` | `-0.31` | **`+1.42 [+0.73, +2.23]`** | `35/15/10 (0.0066)` |
| vs `RRHT_FrozenTopo_OpenKDE` | `0.00` | `-0.03` | **`+17.94`** | `0.00` | **`+7.36`** | **`+5.06 [+4.66, +5.42]`** | `60/0/0 (1.7e-18)` |
| vs `RRHT_NoKL_MatchedTemp` | `+3.89` | **`+8.25`** | `+3.17` | `+3.83` | **`+6.97`** | **`+5.22 [+4.64, +5.80]`** | `59/1/0 (1.1e-16)` |
| vs `FixedPriorTree` | `+0.61` | `+1.58` | `+3.28` | **`+31.31`** | **`+8.33`** | **`+9.02 [+8.37, +9.67]`** | `60/0/0 (1.7e-18)` |
| vs `ClosedBayes_IMM` | `-0.28` | `+1.83` | **`+26.33`** | **`+70.58`** | **`+14.58`** | **`+22.61 [+22.03, +23.16]`** | `60/0/0 (1.7e-18)` |
| vs `HardReversePrune` | `+41.19` | `+43.58` | `+38.11` | `+64.72` | `+47.08` | **`+46.94 [+44.66, +49.26]`** | `60/0/0 (1.7e-18)` |

- **Notable Late-Window (`31–60`) Split vs `OnlineKDE_Strong`**: `RRHT_Full` wins Late hit macro by **`+2.00 pp`** (`[+1.07, +2.98]`, `37W/16L/7T`, `p=0.0055`), while losing Early `1–15` by `-8.36 pp` (almost entirely because **`S4` refuses to open a supermarket KDE leaf until `t=10`**, yielding `9.2%` vs `OnlineKDE_Strong`'s `75.1%` in `1–15`!). On `S4` Late (`31–60`), `RRHT_Full` slightly edges `OnlineKDE_Strong` (`94.1%` vs `93.8%`, `Log 31–60: +0.2158`, `60W/0L`).
- **Honest Negative/Mixed Signals**:
  1. `RRHT_Full` does **NOT** beat `OnlineKDE_Strong` or `OnlineKDE_NonParam` on overall macro hit (`-0.44 pp` / `-0.39 pp`) or overall macro log-score (`-4.909` vs `-4.624` / `-4.594`).
  2. `RRHT_Full` does **NOT** beat `RRHT_NoPrior` on overall hit (`-0.18 pp`, though `RRHT_Full` wins macro log-score **`+0.0514`**, `59W/1L`, `p=1.1e-16` — because the human prior only penalized `Z_mkt` while keeping templates uniform `1/3`!).
  3. On `S1` (stationary aligned), `OrdinaryBayes_FullTree` matches/edges `RRHT_Full` (`-0.42 pp`, Late `-1.00 pp`) — **Geist regularization's entire edge over true ordinary Bayes comes from `S2` (20% noisy outliers: `+6.86 pp`, `Log +0.4985`)**, where Huberization/tempering prevents single outliers from hijacking cumulative odds!

---

## Questions for Independent `6.3 Astra Pro` Evaluation (Max Effort)

1. **Brutal Mechanism Verdict**: Which of the 4 pillars **actually earned its keep** in Track A v2, and which failed or remains confounded? (Specifically judge: conserved-reference Geist vs `OrdinaryBayes_FullTree`, adaptive prior decay vs `RRHT_NoPrior`, and retrospective topology revision `+5.06 pp` vs `OnlineKDE_Strong`'s `-0.44 pp` macro tie!)
2. **Is the `S4` Early Lag (`9.2%` vs `75.1%`) & `S2` Single-Outlier Refit (`A09`) Fixable Cleanly, or Is This Sandbox Hitting a Fundamental Non-Parametric Ceiling?** Notice why a simple `OnlineKDE` scored `57.12%`: in a low-dimensional `20×20` 2D grid with `4` binary covariates and `T=60`, nonparametric KDE learns the exact density almost immediately. Where does a **refactorable hypothesis tree** genuinely beat nonparametric KDE by a large margin (not just `+2 pp` late)?
3. **Strategic Recommendation (Pick One Path)**: Should we (a) refine Track A into a **true high-dimensional / compositional structural discovery benchmark** where `OnlineKDE` cannot simply memorize a 400-cell map (and unify it directly with the Track B `DiscoverPhysics` zero-LLM controller test you just designed!), OR (b) turn Track A's conserved-reference-measure Geist + `2×2` refactor proof into a focused theory/methods paper, OR (c) stop Track A here?
