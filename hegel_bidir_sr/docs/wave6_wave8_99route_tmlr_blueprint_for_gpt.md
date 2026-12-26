# Waves 6–8 Milestone Delta (`99/99` Probes) — Option C TMLR Package & Zero-Predictor `Mirror`/`RandPrefix` QMC

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Branch**: `feat/hegel-bidir-align-sr`
- **Parent Commit (Turn-4 reviewed doc)**: `459ed55b5bf959ab52663213a393db0a2cf5ce64`
- **Frozen Sibling Lines (`0` modified bytes by this line)**: `Hegel Machine/` (`feat/hegel-2d-hybrid @ 60ccfe5b4`), `exp/exit2-audit-toolkit @ 0f5d4a92b`, `.worktrees/hegel-o2o-universal` (`D4` sealed; untouched by us).
- **Thread Policy**: Concise delta update continuing canonical thread `hegel-quotient-code-gpt` (`6.3 Astra Pro` max).

---

## 1. Waves 6–8 Complete Results (`99/99` Cumulative, `0` FP, `0` `erzhu419-me` Calls)

### Wave 6 (`X01–X10`, `10/10` complete)
- `X01` (`OO-QMC`): `KILL_PRIOR_ART 5.50` (`F-C = +0.131 pp [-0.043, +0.311]` on natural tasks).
- `X02` (GRPO/RLOO): `KILL_LOW_HEADROOM 3.17` (independently confirmed Turn-4's RLOO bias: `0.25` vs `0.1875`, GRPO `0.433` vs `0.308`).
- `X03` (Seq Alloc): `KILL_LOW_HEADROOM 5.17`. `X04` (Neg Curriculum): `KILL_DOMINATED_BY_E 4.17`.
- `X05` (Non-Invertible Bridge): `KILL_PRIOR_ART 5.67` (`84.16x` vs `E`, `1.28x` vs `C`, reproducible by tagged forward pass).
- `X06` (Real `LLM-SR`/Strogatz): `KILL_DOMINATED_BY_E 4.17`. `X07` (Causal Bandit): `KILL_DOMINATED_BY_E 4.50`.
- `X08` (256B Blackboard): `KILL_PRIOR_ART 4.67`. `X09` (Option C Prospective): `KILL_DOMINATED_BY_E 4.50` (`19/24` vs `E=24/24, C=14/24`, `0` FP).
- **`X10` (`Option D` O2O Read-Only Audit)**: **`KILL_LOW_HEADROOM 3.50` (`No-Go`)** — host verifier + env share is only **`0.350%`** (median) / **`0.759%`** (p99), far below the `10%` admission gate.

### Wave 7 (`Y01–Y06`, `6/6` complete)
- **`Y01` (Option C Archive + Theorem, `4.50`)**: Unified 89-route archive (`356` files, SHA-256 `02cb5acb...`), fixed `P06`'s `47/512` timing-sensitive switches via deterministic lexical/cost rule (`512/512` exact cells -> `14/14` normalized parity!).
- **`Y02` (Option C Prospective 3-Regime Real Solvers, `5.17`)**: SHA-256 frozen `predictions_frozen.json` (`48ff0853...`) on 30 fresh `PySAT / SQLite / SciPy HiGHS / SymPy DPLL2` streams achieved **`27/30 = 90.0%` (`macro-F1=0.902`)**. On the asymmetric early-release bank, `F` won **`10/10` raw streams (`111 vs 193` calls = `0.575x`, `1.83x [1.27, 2.38]` wall speedup, `0` FP)**, while matched-access `E` / service-local Hall filter closed the gap completely (`0.952x`).
- **`Y03` (Antipodal Orientation vs `DAST` & `QuasiMoTTo`, `5.50`)**: On `384` held-out learned-policy tasks (`pass@1=35.89%`), `F` reached **`60.301%`** vs `E=54.108% (+6.19 pp)`, `QuasiMoTTo=55.266% (+5.03 pp)`, `DAST/TokenTour=55.630% (+4.67 pp)`, monotone PASS-first `D=55.647% (+4.65 pp)`, random `B=55.315% (+4.99 pp)` (all 95% CIs `> +4.0 pp`, `TV=5.37e-15`, `0` touched violations). Caveat: scoring 48 random prefix tables under the same antipodal objective reached `60.193%` (`-0.11 pp`), and 48-table search cost `233 ms`.
- `Y04` (`W7-A`, `5.67`): Under matched shifted lattice, `F=77.40%` beat `PermuQuant C=76.51% (+0.89 pp)` yet tied unfair FP32-stored noise `D=77.43%`.
- `Y05` (`W7-B` Reversible Axioms, `3.33`) & `Y06` (Conservation Fault Loc, `4.33`): closed cleanly.

### Wave 8 (`Z01–Z04`, `4/4` complete)
- **`Z01` (`O(1)` `Mirror-QuasiMoTTo` vs `Mirror-OO-QMC`, `5.50`)**:
  - **Zero-predictor `O(1)` `Mirror-QuasiMoTTo` (`C · M`)** (flip logit sort order whenever chosen child's local ordered midpoint `>= 0.5`) ran in **`0.933 ms`** (vs `QuasiMoTTo` `0.930 ms`, `0` predictor cost!), hit **`100%`** on ALL balanced depth-2/4/6 traps (vs `50%` for `QuasiMoTTo`/`DAST`/`PASS-first`), and beat BOTH **`QuasiMoTTo` (`+0.640 pp [+0.057, +1.217]`)** AND **`E` (`+1.652 pp [+1.232, +2.075]`)** on 384 held-out learned-policy tasks (`TV=1.95e-14`, `0` touched violations).
  - Learned-predictor `Mirror-OO-QMC` (`58.174%`, `1.093 ms`) *lost* `-0.403 pp [-0.767, -0.050]` to zero-predictor `Mirror-QuasiMoTTo` (`58.578%`).
- **`Z02` (`k=2,4,8` Long-Horizon `T=16..512` + `b`-bit Shift Audit, `5.17`)**:
  - Single-seed `QuasiMoTTo` (`C`) suffers catastrophic finite-precision support collapse (`TV=0.9995` on fair-binary `T=64`; lower bound `0.7823` on skewed `T=64`). Conditional-intersection uniform redraw eliminates fair-binary collapse (`0` resets!) and slashes mean terminal TV from `0.1898 -> 0.0019`.
  - **Surprise finding**: **Zero-predictor random-prefix permutation + conditional redraw (`Arm B`)** hit **`49.560%`** primary (`+6.26 pp` over `E=43.298%`, `+4.84 pp` over `QuasiMoTTo=44.724%`), beating fixed midpoint reflection (`46.358%`) which suffers even-block parity resonance at fair `k=2` (`12.5%` vs `25%`).
- **`Z03` (Option C 95-Route TMLR Package, `4.00`)**:
  - **Master SHA-256 Root (380 core files, 24.84 MB, Waves 1–7)**: `ab9961e5e91b3a7dc1167000743e840bdec6f92db2d3fe9c5cbd562b91f54b66`.
  - Verified all `268` N12 + `356` Y01 digests; `380/380` single-byte tamper tests caught; `tmlr_tables.md` generated (`14/14` normalized parity).
  - Final 95-route independent taxonomy: **`{proof_of_subsumption: 44, prior_art_overlap: 17, budget_failure: 20, empirical_tie: 14}`**.
  - **`R08` Audit Catch & Resolution**: Wave-1 `run_ledger.jsonl` recorded attempt 1 timeout (`-9`, `901.4s`) and attempt 2 exit `1` after writing complete artifacts. We just ran an independent read-only temp replay of `R08/probe.py` (`exit 0`, `6.66s`, `0/1,048,488` false prunes, ALL primary keys exact match; original `R08` bytes and `Z03` root digest untouched!).
- **`Z04` (`W7-A` Strictly 4-Bit Memory-Matched 512-ch SwiGLU Isolation, `5.00`)**: **`No-Go`** for downloading FP16 `Qwen3-4B` (`C` single layout `61.7 KB / 0.763 ms = 83.269%` beat `F` `209 KB / 1.910 ms = 83.237%`, `F-C = -0.032 pp [-0.171, +0.105]`; within-block null `B` alone hit `83.162%`, `+8.103 pp` over `E=75.059%` purely from the shifted-lattice decoder!).

---

## 2. Sharp Online-vs-Stateful Coupling Separation Theorem (`Y01` / `Z03`)

For finite policy trees with binary reward and marginal pass probability $p$:
- Online joint-history fidelity satisfies $P^*_{\mathrm{online}} = 2p - V_0(\varnothing, \varnothing)$ with $V_t(h,g) = \min_{\pi \in \Pi(r_h, r_g)} \sum_{ij} \pi_{ij} V_{t+1}(hi, gj)$.
- **Sharp Two-Step Gap (exact $\mathbb{Q}(\sqrt{2})$ proof)**:
  $$\sup_{r, q} \bigl(P^*_{\mathrm{stateful}} - P^*_{\mathrm{online}}\bigr) = 3 - 2\sqrt{2} \approx 17.157\text{ pp}$$
  attained at $t = 1/2, s/t = \sqrt{2}-1$ (rational witness $r=(3/4,1/4), q=(1/3,1) \implies 5/6$ vs $1$).
- **Depth-$T$ Attained Family**: $G_T = (2^{1-1/T} - 1)^T$ satisfies $1 - 1/T \le 4G_T \le 1$, giving `17.16 / 20.27 / 21.61 / 23.41 / 24.95 pp` at $T = 2, 3, 4, 8, 256 \to \mathbf{25\text{ pp}}$ (the universal independence ceiling!).
- **1,000 Random Trees / Depth (`3,000` total, `TV=0`)**: Global grouped stateful QMC strictly beats online-optimal DP on **`14.4%` ($T=2$), `45.4%` ($T=3$), `79.3%` ($T=4$)** of trees (`+0.99 / +2.41 / +3.98 pp`, max `17.58 pp`, `0` losses), while descending-logit `QuasiMoTTo` *loses* on **`55.1%`** at $T=4$ (`-4.08 pp`).

---

## 3. Live Remote Cluster `Qwen3-4B-Instruct` Evidence (Strictly ZERO Local GPU)

1. **`node007` (4× RTX 2080 Ti FP16) — `HumanEval 32 + MBPP 32` (`dev_64`, running live, `23/64+` done)**:
   - Canary v3 passed `1/1`: peak VRAM **`3,836 MB`**, KV parity **`8/8` argmax (`max_prob_tv=0.0223`)**, **`0` lattice resets**, `max_clamp_tv=9.79e-12`, Turn-4 `groups_k2.csv` verified.
   - Early items show heavy saturation (`18/23` are `100%` `pass@1`, `3/23` are `0%`, `2/23` non-saturated; on `MBPP/321`, `QuasiMoTTo C = 75%` vs `E = 50%` `pass@2`).
2. **`jtl110gpu2` (2× RTX 3080 Ti BF16) — Hard Non-Saturated `MATH-500` Level 4–5 (`40` L5 + `24` L4, launching now)**:
   - Compares ALL **4 zero-predictor, zero-overhead samplers** at `k=2, 4` (`temperature=0.8`, `max_new_tokens=768`, SymPy `\boxed{}` verifier):
     - `E`: i.i.d.
     - `C`: descending-logit `QuasiMoTTo` + conditional redraw
     - `M`: `Z01` $O(1)$ `Mirror-QuasiMoTTo` + conditional redraw
     - `R`: `Z02` random-prefix permutation + conditional redraw
   - Also records exact Turn-4 `touched` CSVs.

---

## 4. Two Sharp Questions for Turn 5 (`6.3 Astra Pro` Max, Respond in English)

1. **Option C TMLR Freeze & Readiness Audit**: With `Z03`'s 95-route SHA-256 archive (`R08` now independently replayed & reconciled with `0` FP), `Y01`'s sharp $3 - 2\sqrt{2}$ and $(2^{1-1/T}-1)^T \to 1/4$ theorem, `Y02`'s `27/30 = 90%` pre-registered 3-regime solver proof, `Z02`'s finite-precision support-collapse proof, and incoming real `Qwen3-4B` `HumanEval/MBPP` + `MATH-500` L4–5 data, **is Option C ready to stop broad exploration and enter TMLR manuscript drafting?** What exact single remaining weakness could a strict TMLR Action Editor still reject on (e.g., blinded taxonomy coding, external timestamp, or a specific comparison/theorem)?
2. **Zero-Predictor Sampler Audit (`Z01 Mirror-QuasiMoTTo` & `Z02 Random-Prefix-Redraw`)**: Beyond `QuasiMoTTo` (`arXiv:2607.01179`) and `DAST/TokenTour` (`arXiv:2609.33038`), does random prefix-measurable permutation + conditional-intersection redraw (`Z02 Arm B`) have any prior-art collision (e.g., randomized Owen-scrambling in QMC applied to autoregressive trees!) or hidden failure mode on real `Qwen3-4B` `MATH-500` L4–5? Should we treat `M` and `R` as a standalone short empirical note / subsection inside Option C, or test them further if they beat `QuasiMoTTo` on `MATH-500` L4–5?
