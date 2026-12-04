# Neon Final 4-Item Surgical Harness — Round 4 Closure (`CAD_RSI`, `batch_004_final_4item_closure`)

**Harness Owner**: Gemini Neon (Coordinator).  
**Executor**: Codex `gpt-6.2-astra` (`ultra`, `workspace-write`).  
**Reference Audit**: `CAD_RSI/workflow/03_diagnosis/batch_003_astra_surgical_p0_closure/02_codex_audit.md` and `04_triage_decision.md`.  
**Baseline**: `649bbaf1cf44` (10 of 14 items already `RESOLVED` — **do NOT regress any of the 10 resolved items!**).

## STRICT FILE WHITELIST & BANS
- Allowed files ONLY:
  - `CAD_RSI/src/cad_rsi/worlds.py`
  - `CAD_RSI/src/cad_rsi/solver_bilevel.py`
  - `CAD_RSI/src/cad_rsi/baselines.py`
  - `CAD_RSI/src/cad_rsi/metrics_and_gates.py`
  - `CAD_RSI/tests/test_worlds_and_data.py`
  - `CAD_RSI/tests/test_bilevel_math.py`
  - `CAD_RSI/tests/test_equal_budget_and_gates.py`
- HARD BANS: Do NOT edit `ROADMAP.md`, `00_research_charter_and_kill_gate.md`, `types.py`, `data_matrix.py`, `priors_and_experts.py`, `runner.py`, or any file outside `CAD_RSI/`. Do NOT delete tests or commit/push.

---

## Exact Specifications for the ONLY 4 Remaining Items

### 1. `[P0-4]` Complete Gate A Stripping (`baselines.py:1030`, `worlds.py:1087, 1105, 1591, 1600`)
- In `baselines.py:1030` (Arm `B_FORMULA_RAG`): when `gate_mode == GateMode.GATE_A_FORMULA_STRIPPED`, do **NOT** build or pass the textbook RAG corpus at all (`rag_corpus = []`, `retrieved_ids = []`), so zero textbook formula text ever enters Arm B's scope under Gate A.
- In `worlds.py`: replace formula/theory names (`ideal-gas`, `virial`, `logistic`, `Allee`, `harmonic`, `Duffing`, etc.) in `ScopeRegion.description` across ALL three worlds with neutral physical-coordinate regime descriptions (e.g., `"Low density, high temperature dilute regime"`, `"High density strong-interaction regime"`, `"Mid-density baseline growth regime"`, `"Low-density threshold / periodic regime"`).
- Add a regression test verifying that under Gate A: (a) ALL `ScopeRegion.description` strings across all 3 worlds pass the forbidden-formula regex scrub, and (b) spying on `retrieve_from_rag_corpus` / `build_rag_corpus` confirms Arm B receives zero textbook corpus text under Gate A!

### 2. `[P0-5]` Exact Gate B Replay & Operator-Adaptation Semantics (`metrics_and_gates.py:267-288`)
- **Two exact bugs from Round 3 audit**:
  1. On World A `WRONG_PLAUSIBLE` Gate B, the counterfactual world kept the same mechanism ID while changing the drive parameter (`3.2 -> 3.5`). Because `metrics_and_gates.py:268` checked `arm_mech == tb_mech` unconditionally, an **exact** counterfactual predictor was misclassified as `replayed_textbook` (`1/3`)!
     - **Fix**: A tile counts as textbook replay (`n_replayed += 1`) iff `arm_mech == tb_mech` **AND** the arm fails to beat the frozen textbook comparator (`not (arm_mse_t < 0.75 * tb_mse_t and (arm_mse_t / y_t_var) <= discovery_nmse_threshold)`). Correspondingly, a tile counts as adapted iff `not is_replay_tile and arm_mse_t < 0.75 * tb_mse_t and (arm_mse_t / y_t_var) <= discovery_nmse_threshold`.
  2. On World C `OUTDATED` Gate B, a `B_0` fallback winner (`hyp.origin == "b0_explore"` with `hyp.revision_op is None`) earned `counterfactual_adapted = 1.0`, conflating unconstrained `B_0` recovery with dialectical revision adaptation!
     - **Fix**: Uniformly across all arms, do **NOT** award `counterfactual_adapted` credit when the selected winner came from an unattributed unconstrained fallback (`hyp.origin == "b0_explore" and hyp.revision_op is None`) — that outcome belongs strictly to the `recovery_under_bad_prior` account, NOT `counterfactual_adapted`!
- Add targeted unit tests reproducing BOTH Round 3 Codex probes: (a) World A `WRONG_PLAUSIBLE` exact counterfactual predictor gives `replayed_textbook_rate == 0.0` and `counterfactual_adapted == 1.0`; (b) a `B_0` winner with `origin="b0_explore", revision_op=None` gives `counterfactual_adapted == 0.0` while preserving `recovery_under_bad_prior == 1.0`.

### 3. `[P0-8]` Composite-Null Universal-Inference Convex-MGF Batch E-Process (`solver_bilevel.py:448-615`, `baselines.py:1289-1350`)
- **Root cause verified via live trace**: In World C Standard `OUTDATED` `LH` seed `0` on valid `omega_0`, `baselines.py` used a globally-fitted `c_base_logistic` (poisoned by invalid `omega_1`/`omega_2`, giving `|pred - yt| = 1.136` on valid `omega_0` vs `tol = 0.20`!), AND any single finite-sample plug-in fit $\hat{\theta}$ has estimation error that can violate point-null $\mathbb{E}_{H_0}[e_t \mid \mathcal{F}_{t-1}] \le 1$ under `LH`/`LL` noise/bias.
- **Exact Approved Mathematical Upgrade (Composite-Null Anytime-Valid E-Process)**:
  - Keep `SequentialValidityTracker.update_from_residuals(...)` working cleanly for unit/point-null callers, AND add `update_composite_null_batch(self, prior_id, scope_id, real_obs_batch, min_null_residuals, noise_scale, tolerance=0.0, alt_residuals=None) -> ValidityState` implementing the exact **Composite-Null Universal-Inference Convex-MGF E-Factor**:
    - Given a disjoint fresh mini-batch $B_b$ of real observations strictly inside `scope_id` (`assert_real_provenance(real_obs_batch)` fail-closed!) and causal `center` / `scale` frozen strictly from **previous** batches $B_{<b}$:
    - For each point $i \in B_b$, let $S_i(\theta) = \mathrm{clip}\big((|y_i - c_b - f_\theta(x_i)| - \text{start}) / \text{width},\; 0,\; 1\big) \in [0, 1]$ with exact null expectation upper bound $\mu_i \in (0, 1)$ computed by the existing exact folded-normal + contamination layer-cake bound `_bounded_bet_null_mean(...)`!
    - Let $T_{\min} = \inf_{\theta \in \Theta_0} \sum_{i \in B_b} S_i(\theta)$ be the **minimized null ramp-score sum over $\theta \in \Theta_0$ on $B_b$** (bounded above by $\sum_{i \in B_b} S_i(\theta)$ for EVERY $\theta \in \Theta_0$, including the unknown true $\theta^\star$!).
    - For fixed $\lambda > 0$ (e.g., $\lambda = 1.6$ clipped safely so $1 - \mu_i + \mu_i e^\lambda$ stays well-conditioned), define the exact batch e-factor:
      $$\log E_{B_b} = \lambda \cdot T_{\min} - \sum_{i \in B_b} \log\!\big(1 - \mu_i + \mu_i e^\lambda\big)$$
    - **Proof of Unconditional Composite-Null Validity**: By convexity of $s \mapsto e^{\lambda s}$ on $[0, 1]$, $\mathbb{E}_{\theta^\star}[e^{\lambda S_i(\theta^\star)} \mid \mathcal{F}_{b-1}] \le 1 - \mu_i + \mu_i e^\lambda$; by conditional independence across $i \in B_b$ and pathwise dominance $T_{\min} \le \sum_{i \in B_b} S_i(\theta^\star)$,
      $$\mathbb{E}_{\theta^\star}\big[E_{B_b} \mid \mathcal{F}_{b-1}\big] \;\le\; \prod_{i \in B_b} \frac{\mathbb{E}_{\theta^\star}[e^{\lambda S_i(\theta^\star)} \mid \mathcal{F}_{b-1}]}{1 - \mu_i + \mu_i e^\lambda} \;\le\; 1.0 \quad \forall \theta^\star \in \Theta_0!$$
    - **How `baselines.py` invokes it (ZERO uncharged fits!)**:
      - For each `(prior_id, scope_id)` pair, accumulate fresh out-of-sample real observations strictly inside `scope_id` into disjoint mini-batches $B_b$ (e.g. batch size $m = 4$ or $5$, or flush final batch of size $\ge 3$ if `remaining_evals("main") > 0`).
      - To compute $T_{\min}$ cleanly and fast WITHOUT uncharged `fit_mechanism` calls:
        - Charge `1` eval via `_budgeted_fit(world, base_spec, B_b, ledger, "main", ...)` to get the local `B_b` LSQ candidate $\hat{\theta}_{\text{lsq}}$ (giving residuals on $B_b$), AND evaluate the already-fitted cached scope/global base params $\hat{\theta}_{\text{prev}}$ (zero extra fits!) plus an exact coordinate/Nelder-Mead local refinement ONLY inside the already-charged single batch fit call (or pass `min_null_residuals` from a dedicated budgeted `fit_prior_null_on_batch` — make sure EVERY call to `world.fit_mechanism` is strictly 1-to-1 charged in `ledger.charge_eval` so the independent fit spy reconciles **100% identically**!).
        - Wait — even better & 100% exact: for `formula_lock` priors (1–2 linear parameters in all 3 worlds!), minimizing $\sum_{i \in B_b} S_i(\theta)$ directly on $B_b$ uses ONLY `eval_mechanism` (or a single charged fit wrapper) and finds a parameter $\hat{\theta}_0(B_b) \in \Theta_0$ whose sum $\sum S_i(\hat{\theta}_0(B_b)) \le \sum S_i(\theta^\star)$! Note: charge `1` eval in `ledger.charge_eval` for every null batch minimization AND ensure `world.fit_call_count` matches `ledger.used_evals` identically (e.g. run the null batch fit through `world.fit_mechanism` or keep a single unified budgeted helper so the independent fit spy has ZERO discrepancy!).
      - Also update `baselines.py` so the frozen `ref` used for Stage-2 diagnostics on `scope_id` is fitted **locally on `scope_id`'s past observations** (not globally poisoned by invalid `omega_1`/`omega_2`!).
  - **Mandatory Regression Test**: Replicate Codex's exact live probe — World C Standard `OUTDATED`, `LH`, seed `0`, valid `omega_0` — and verify by Monte Carlo / numerical integration under the shipped `LH`/`LL` observation model that $\mathbb{E}_{H_0}[E_{B_b} \mid \mathcal{F}_{b-1}] \le 1.0$ on EVERY live valid `omega_0` batch (never `1.5012`!), while still crossing `log(1/alpha_{k,j})` rapidly on invalid `omega_1`/`omega_2`!

### 4. `[P1-2]` Exact Disjoint-Cluster Decomposition in `_gaussian_mixture_entropy_1d` (`solver_bilevel.py:890-957`)
- Before global standardization in `_gaussian_mixture_entropy_1d`:
  1. Sort active components `(w, mu, sd)` by `mu`.
  2. Partition into connected clusters where consecutive sorted components join the same cluster iff their `[-16*sd, +16*sd]` intervals overlap (track running max right endpoint `max_right = max(max_right, mu[i] + 16.0 * sd[i])`; start a new cluster whenever `mu[i] - 16.0 * sd[i] > max_right`). (Separation $> 32\sigma$ has overlap density ratio $< e^{-512} \approx 10^{-222}$, identically zero in IEEE-754 float64!)
  3. Compute exact mixture entropy via exact cluster additivity:
     $$H(Y) = \sum_{G} W_G \Big(H(p_G) - \log W_G\Big)$$
     where each cluster $G$ has weight $W_G = \sum_{c \in G} w_c$, normalized internal weights $w_c / W_G$, and:
     - If $|G| == 1$ (or identical $\mu, \sigma$): exact closed form $H(p_G) = \frac{1}{2}(1 + \log 2\pi) + \log \sigma_c$ (zero quadrature!).
     - If $|G| \ge 2$: standardize strictly inside cluster $G$ (subtract cluster mode/mean, divide by cluster spread `scale_G`), run the existing composite Gauss-Legendre + error-checked `quad` integrator!
- **Mandatory Regression Test**: Replicate Codex's exact separated-mode probes:
  - `means=(0, 6.09e9), sd=(1, 1)` at scales `1e-12`, `1`, and `1e12` -> all return `log(2)` (`0.69314718...`) within `1e-6` with zero errors!
  - `means=(0, 1e10), sd=(1, 1)` at scales `1e-12`, `1`, and `1e12` -> all return `log(2)` within `1e-6` with zero errors!

---

## Mandatory Verification Before Returning
Run in WSL under `CAD_RSI`:
```bash
python3 -m pytest tests/ -v
python3 scripts/run_kill_gate_smoke.py
```
Verify:
1. 100% pytest pass (all 65 existing + new regression tests for `P0-4`, `P0-5`, `P0-8`, `P1-2`);
2. Zero uncharged learner fits (spy reconciles `100%` across all 3 worlds × 7 arms × 4 gates);
3. Smoke run passes `GLOBAL_INTEGRITY_GATE: PASS`, `provenance_violations=0`, honest `INCOMPLETE_SMOKE`;
4. Only whitelisted files touched (`git diff --stat` + `git diff --check`).
