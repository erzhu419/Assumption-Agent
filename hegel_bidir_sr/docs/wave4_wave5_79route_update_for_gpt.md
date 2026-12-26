# Wave 4A & Wave 5 Delta (79/79 Falsified Probes) + `OO-QMC` Escape Hypothesis

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Branch**: `feat/hegel-bidir-align-sr`
- **Parent Commit (Turn-3 reviewed doc)**: `ee894f81f02dc902af6d341900bc94bf3ffbca98`
- **Frozen Sibling Lines (`0` modified bytes by this line)**: `Hegel Machine/` (`feat/hegel-2d-hybrid @ 60ccfe5b4`), `exp/exit2-audit-toolkit @ 0f5d4a92b`, and active parallel flagship `.worktrees/hegel-o2o-universal` (`D4` sealed; untouched by us).
- **Thread Policy**: Concise delta update continuing canonical Turn-3 ruling `Hegel_Turn3_Research_Ruling.md`.

---

## 1. Wave 4A (`P01–P06`, Real PyTorch / SQLite / SciPy / Phase Diagram)

Every single Turn-3 prediction was independently confirmed in real code (`6/6 KILL_PRIOR_ART`, `0` false prunes, `0` failures):

| ID | Slug | Verdict | Score | Key Measured Outcome |
|---|---|---|---:|---|
| `P01` | `real_neural_ce_grammar_mask` | `KILL_PRIOR_ART` | 6.17 | `180/180` solved (`C`/`E` `115/180`), `8.04x` faster than static GCD `C` and `8.48x` faster than `E`, yet `F` (`0.9836 s`) took **27.2% longer** than trace-matched direct filter (`0.7733 s`) and direct filter without lookahead (`0.6981 s`). |
| `P02` | `ce_gad_distortion_reweight` | `KILL_PRIOR_ART` | 5.67 | Mean TV `1.70e-16` vs `C`'s `0.7624`, yet `F` delivered `351.14` vs `C`'s `394.96` solves/s (`0.8891x` vs `C`, `1.5010x` vs `E`); `0` FP in `1.25B` checks. |
| `P03` | `ce_subtractive_mask_real_sqlite` | `KILL_PRIOR_ART` | 5.00 | One-scan classical SQLite control solved `67/75` (`0.3232 s`, `400` calls) vs `F` `52/75` (`0.8451 s`, `864` calls); under equal combined neural+SQLite cap, classical kept `67` while `F` fell to `32`. |
| `P04` | `nonpoly_blackbox_variational_cylinder` | `KILL_PRIOR_ART` | 4.67 | `D` solved `16/16` (`0.0756 s`, `39` rollouts) vs `F` `13/16` (`0.8737 s`, `319` rollouts); all cross-mode transfers used unchanged causal prefixes. |
| `P05` | `noisy_hetero_mixed_decision_gt` | `KILL_PRIOR_ART` | 5.50 | `288/288` certified (`0` FP), yet `D` paid `968,894` vs `F`'s `970,386` (`+0.154%`) and `C` finished in `0.2757 s` vs `F`'s `0.8257 s` (`2.995x` slower). |
| `P06` | `61route_pinch_formal_verifier` | `KILL_PRIOR_ART` | 4.83 | `512` phase cells (`81,920` candidate checks, `5,242,880` joint checks): `C` `396.84 ms` vs `F` `442.69 ms` (`0.8964x`); **`F` won `0/512` cells**; strict-`F` phase empty once `E` shares prefix monitor. |

Disposition: **`CE-GAD` (`F13` line) is formally closed as a standalone proposal.**

---

## 2. Wave 5 (`N01–N12`, Clean-Slate `B1/B2/B3` + `Option C` Archive)

All 12 CPU probes completed with `0` failures, `0` false prunes (`6 KILL_PRIOR_ART`, `4 KILL_DOMINATED_BY_E`, `2 KILL_LOW_HEADROOM`):

| ID | Track | Verdict | Score | Headline Result (Exact Observed / Paired 95% CI) |
|---|---|---|---:|---|
| `N01` | `B1` | `KILL_PRIOR_ART` | 5.17 | `320 x 4` pairs: `B` `93.36%`, `C` `94.92%`, `D` `93.83%`, `E` `91.80%`, `F` `93.83%` (`TV <= 7.37e-13`). **`F` beat `E` by `+2.03 pp [+0.55, +3.59]`**, tied `D`, trailed `C` (exact `F-C = -1.30 pp [-1.85, -0.78]`). **LP dual proved ALL online 2-step fresh-noise couplings `<= 93.665%`, whereas stateful full-horizon `C` hit `94.398%`.** |
| `N02` | `B1` | `KILL_PRIOR_ART` | 4.83 | `256` multisets (`k=4, 8`): `F` `66.02% / 80.21%` vs `E` `63.28% / 76.77%` (`+2.74/+3.44 pp`) and `C` `67.50% / 81.63%` (`-1.48/-1.42 pp`, both CIs `< 0`). `F` delivered `0.379x` `C`'s solves/s. |
| `N03` | `B1` | `KILL_PRIOR_ART` | 4.67 | `80 x 320` pairs: `F` matched `C`'s exact gain (`0.011651`) at `0.928x [0.924, 0.933]` solves/s; first-`K` operators or shuffled labels matched `F`. |
| `N04` | `B1` | `KILL_PRIOR_ART` | 4.33 | `96 x 128` pairs: `B` `82.62%`, `C` `100%`, `D` `86.27%`, `E` `84.15%`, `F` `86.27%` (`TV <= 2.69e-14`); greedy path had mass `0.55–0.64 > 0.5`, guaranteeing `100%` for descending-logit `C`. Built reusable HF-ready `b1_harness.py`. |
| `N05` | `B2` | `KILL_DOMINATED_BY_E` | 3.50 | `30` problems / `180` worlds: joint exact `F` `87/180` vs `C/D/E` `92/180` (`-2.78 pp [-5.00, -0.56]`); lost `19` originals solved by `E`. |
| `N06` | `B2` | `KILL_LOW_HEADROOM` | 4.67 | `56` problems / `672` targets: `F` and `C` tied at `35.225%` (`2` bits, `66` wins / `540` ties / `66` losses). |
| `N07` | `B3` | `KILL_PRIOR_ART` | 4.83 | `>= 1.05x` speedup at 4 draws: `F` `108/144` vs `C` `109/144` (`-0.69 pp [-6.25, +4.86]`). |
| `N08` | `B3` | `KILL_LOW_HEADROOM` | 4.17 | `4` calls: `F/C/B` `562/576`, `D` `564/576`, `E` `561/576` (`F-C = 0.00 [-0.87, +0.87]`). |
| `N09` | Fresh | `KILL_DOMINATED_BY_E` | 4.50 | Failure-class contrastive RLVR: `F` `57.10%` vs `E` `84.89%` (`-27.79 pp [-29.24, -26.41]`), `16x` calls. |
| `N10` | Fresh | `KILL_PRIOR_ART` | 5.00 | Early KV prefix abort: `F` `228.24` solves/s (`3.01x` vs `C`, `2.73x` vs `E`) vs direct mask `M` `230.25` (`0.991x [0.988, 0.995]`, identical outputs/FLOPs). |
| `N11` | Fresh | `KILL_DOMINATED_BY_E` | 4.00 | Witness basis co-evolution: `F` `370,521` calls (`276.0 ms`) vs `C` `76,084` (`60.4 ms`, `0.219x`) and `E` `225,094` (`92.7 ms`, `0.336x`). |
| `N12` | Opt C | `KILL_DOMINATED_BY_E` | 3.50 | Verified 67-route archive (details in §3); raw JSON ledger matched accuracy cheaply without replaying, as expected. |

**Clean falsifications**: `B2` (`N05–N06`), `B3` (`N07–N08`), `N09`, `N10`, and `N11` are closed cleanly on CPU.

---

## 3. `N12` Forensic Archive & Anomaly Reconciliation (67 Prior Routes)

- **Content-Addressed Snapshot**: `268` files across `67` routes (Waves 1–4A), all digests verified unchanged before and after replay.
  - Root SHA-256: `735e1976ee006c7117c555afd71f73239c4cd27b8a108ff39788200e81b74e86`
- **Independent Replay**: `14/14` routes (`12` balanced core + `F07`, `F08` supplements) exited `0` with `0` FP; **`14/14` fixed-policy parity**, **`13/14` strict count parity** (`P06` differed by `<= 1.87e-9` float loss causing median-timing tie switches in `47/512` cells; `F/C = 0.9607 -> 0.9594`, `256/256` shared-index cells still tie).
- **Reconciled Turn-3 Anomalies**:
  - **`F13`**: `96` trial records (`24` tasks × `4` streams). Verifier invocations: `C = 973`, `F = 1,021` (`F/C = 1.0493 [0.9631, 1.1375]`). Generated tokens: `C = 174,671`, `F = 7,147`. Measured online: `C = 0.0949 s`, `F = 0.2942 s` (`0.323x`). At `1 ms/token + 1 ms/invocation`: `175.74 / 8.46 =` **`20.77x`**. Charging reusable proposal rows (`4,347` vs `5,395`) instead of tokens reverses it to **`0.807x`**. (Scoreboard's `41.45x` used `E` as rival.)
  - **`F06`**: `72` cases (`4` strata × `18`). Clustered (`+1,122`) + join-shift (`+1,300`) = **`+2,422`** (disjoint blocks saved `2,420`). Matched scatter (`-298`) + count shift (`-587`) = `-885`. Net all-case saving: `13,642 - 12,105 =` **`1,537` [971, 2,164]**.
  - **`W12`**: `9,066` intersection of `9,078` `E`-expanded keys and `9,688` failed `F` midpoints; plain MITM rejects all `9,066`. Calls: `F = 19,536` vs `E = 697,705` vs plain MITM `19,701`.
  - **`F08`**: `240` maps; sample certifications `B/C/D/E/F = 0/109/233/3/240`; guaranteed maps `0/36/169/0/240`.
- **Independent 67-Route Primary Taxonomy**: `{proof_of_subsumption: 39, prior_art_overlap: 16, budget_failure: 8, empirical_tie: 4}`.

---

## 4. Key Discovery from `N01` + `N04`: Why Stateless `B1` Lost to `QuasiMoTTo` & the `OO-QMC` Hypothesis

In `N01`, the offline LP dual revealed a sharp structural barrier:
- **Every online fresh-noise 2-step coupling** (even with an oracle transport matrix) is upper-bounded at **`93.665%`**.
- Yet **stateful full-horizon descending-logit arithmetic QMC (`Arm C`, `QuasiMoTTo`-style)** achieved **`94.398%` exact (`94.922%` observed)** because carrying the rescaled arithmetic residual across *all* steps couples the full sequence (`0` predictor overhead).
- In `N04`, every task had a correct greedy path with mass `0.55–0.64 > 0.5`, which mathematically forces descending-logit `C` (`u, u+0.5 mod 1`) to hit `100%`.

### Proposed Escape: Outcome-Ordered Stateful Arithmetic QMC (`OO-QMC`)
Keep `C`'s **full-horizon stateful arithmetic residual** (exact `TV = 0` individual sequence marginals for *any* prefix-measurable permutation $\pi_h$ of the next-token vocabulary!), and replace descending-probability order with a **$T^-$-predicted outcome/failure-class circular ordering** at high-entropy fork positions only:
- **4-Token Counterexample** (`k=2`, shift `0.5`): Suppose a fork has tokens `(c1=0.25 PASS, a1=0.25 FAIL, c2=0.25 PASS, b1=0.25 FAIL)` with tie-breaking or slight mass perturbations `0.26, 0.255, 0.245, 0.24`. Descending-logit `QuasiMoTTo` places `[c1, a1, c2, b1]` adjacent in probability mass, causing `(u, u+0.5)` to pair `c1` with `c2` and `a1` with `b1` — giving **`pass@2 = 0.50`** (strictly *worse* than i.i.d. `0.75`!). By circularly grouping `PASS`-like tokens together `[c1, c2, a1, b1]`, `OO-QMC` pairs every `PASS` token with a `FAIL` token, hitting **`pass@2 = 1.00 = min(1, k*p)`** (the global Fréchet optimum!).
- More generally, with failure classes `F_1, ..., F_r` and predicted success scores, grouping semantically similar failure modes contiguously places points spaced by `1/k` in *different* outcome/failure regions without changing a single marginal probability or losing stateful full-horizon residual coupling.

---

## 5. In-Flight Wave 6 Plan (Running in Parallel Now)

1. **Track 6A — Remote `node007` (4× RTX 2080 Ti 11 GB, FP16) Real `Qwen3-4B-Instruct` Live Screen** (zero local laptop GPU usage):
   - Following Turn-3's Day 1–2 gate on `Qwen3-4B-Instruct-2507-unsloth-bnb-4bit` over `64` coding dev tasks (`4` shards × `16` via cluster scheduler): measure prospective paired-fork `V_t` variance ceiling across cuts `[0, 32, 96, 256, max_tokens]`, `pass@1`, and real `QuasiMoTTo` (`C`) vs i.i.d. (`E`) `pass@2/pass@4` + failure-class collision matrix.
2. **Track 6B — 10-Route Clean-Slate Tournament (`X01–X10`)**:
   - `X01`: `OO-QMC` on non-greedy-saturated multi-modal tasks (`pass@1 ∈ [0.15, 0.45]`).
   - `X02`: `OO-QMC` rollout coupling inside equal-budget PyTorch GRPO/RLOO (zero gradient bias, zero-grad group reduction).
   - `X03`: Cross-task failure-class sequential budget allocation ($k_i \in \{1,2,4,8\}$).
   - `X04`: Offline amortized `T-` failure-class negative curriculum synthesis (`0` online overhead).
   - `X05`: `K_human` + bidirectional invariant bridge on strictly *non-invertible* operators.
   - `X06`: Real `LLM-SR` + `ODE-Strogatz` (`12` frozen physics datasets) pre-BFGS asymptotic/symmetry cliff quotienting.
   - `X07`: Misspecified causal intervention bandit vs BALD/QBC.
   - `X08`: Compact `<= 256`-byte `T-` failure-class blackboard across parallel agents.
   - `X09`: `Option C` pre-registered prospective external real-solver boundary suite (`sqlite3`, `scipy.optimize`, `sympy`, SAT).
   - `X10`: Read-only `Option D` O2O dev bottleneck profiling (`0` bytes modified in O2O).

---

## 6. Three Specific Questions for Turn 4 (`6.3 Astra Pro` Max, Respond in English)

1. **Stress-test `OO-QMC` (circular rearrangement inside stateful arithmetic QMC)**:
   - Beyond `QuasiMoTTo` (`arXiv:2607.01179`), `Arithmetic Sampling` (ICML 2023), and `Learning Stratified Policies` (`arXiv:2611.23154`), does any 2025–2026 paper already propose outcome-ordered or class-grouped permutations inside stateful arithmetic/QMC decoding?
   - What hidden theoretical or empirical failure mode could kill `OO-QMC` on real `Qwen3-4B-Instruct` (e.g., high-entropy lexical tokens where outcome labels are uninformative, interval fragmentation over 512–1,024 steps, or descending-logit already avoiding the adversarial interleaving)?
   - Should `X02` (`OO-QMC` inside GRPO/RLOO) be prioritized ahead of pure test-time `pass@2` if `Qwen3-4B` has modest `V_t` headroom?
2. **Audit `Option C` publication readiness (`N12` + `X09`)**:
   - Given the verified `N12` archive (`268` files, SHA-256 root `735e1976...`, `14/14` replays, reconciled `F13/F06/W12/F08`, independent 4-category taxonomy of `67` routes + `12` Wave-5 routes = `79` total), once `X09` runs a prospective external real-solver boundary suite, what exact theorem statement, control, or empirical evidence is still missing for **TMLR**, **ICML**, or **PLDI**?
3. **Next-generation clean-slate bets for Wave 7 (assuming `B2`, `B3`, `N09–N11` stay dead)**:
   - If `OO-QMC` shows weak headroom on real `Qwen3-4B-Instruct`, propose **2–3 genuinely distinct, high-leverage research bets** that exploit our **idle 4×11 GB `node007` `Qwen3-4B-Instruct` cluster** and/or **reusable `K_human` axiom alignment** — explicitly stating the strongest prior-art collision and Day 1–2 falsifier for each.
