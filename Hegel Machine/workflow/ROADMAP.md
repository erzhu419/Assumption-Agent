# Research Roadmap — Hegel Machine U6 (Budget-Constrained Compositional Aufhebung & Empirical-Bayes Sublation)

> **Hard Isolation Guarantee**:
> - **Paper-1 Sealed U4** (`m11_*`, `m12_*`, `u4_*`, `test_u4_*`) is **100% SEALED** (`0` edits ever).
> - **Paper-2 Sealed U5** (`src/hegel_machine/u5/*`, `tests/test_u5_*`, `scripts/run_u5_*`, `workflow/03_diagnosis/batch_001..008/*` pinned at `a10cff195` / `274730ce7` on branch `paper2/hegel-u5-tree-duality`) is **100% SEALED** (`0` edits ever).
> - **U6** is a prospectively registered, independent follow-up study on branch `paper2/hegel-u6-budgeted-aufhebung` in its own namespace (`src/hegel_machine/u6/`, `tests/test_u6_*`, `scripts/run_u6_*`, `workflow_u6/` / isolated U6 worktree) with provably disjoint seeds (`30650000+`).

---

## 1. Scientific Origin & What Sealed U5 Established vs Exposed

In sealed **U5** (`512` locked confirmation runs, $n = 32$ paired lineages, dual-audited `CODE_STAGE_COMPLETE` at `a10cff195`), moving bidirectional external-prior docking from the raw bottom layer up to the living-tree layer established:
- **`G0 PASS` & `G3 PASS`**: Adversarial garbage priors caused only `-0.000283` utility shift (`95% LCB = -0.000860 > -0.01`, `solves 1.051×`, `evals 1.061× <= 1.15×`).
- **Holm-Significant Living-Tree Architectural Advantage & `P1` 2×2 Interaction**: `P2` Event-4 retrospective sibling prediction `+0.25817` (`adj_p = 1.30e-7`), `P1` overall `+0.01471` (`adj_p = 0.01492`), `P2` overall `+0.00979` (`adj_p = 0.01613`), and positive 2×2 additive interaction $\Gamma_{\mathrm{P1}} = +0.01235$ (`adj_p = 0.02731`), with `0/512` Event-4 protected-B violations and `1/96 = 1.04% <= 5%` `P2` valid-prior destruction.

**Yet sealed U5 honestly FAILED the preregistered conjunction (`G1 FAIL`, `G2 FAIL`, `G4 UNCERTAIN`) due to four concrete structural/algorithmic causes diagnosed from U5 traces**:
1. **Small-Library Ceiling (`G1 FAIL`)**: U5's generic grammar had only **17 skeletons** vs a **48-solve** budget ($|\mathcal{H}| < B$), letting uninformed `Tree_NoPrior` exhaust the entire mechanism library from scratch and reach `0.9041` (`0.9414` on 11/12 events), compressing incremental prior lift to `+0.0067`.
2. **Hard-Threshold Revocation Failure (`G2 FAIL`, `24/32 = 75% < 90%`)**: All 8 missed `P2` revocations occurred on `E08_N1_abundant` (`rel_03`), where U5's fixed absolute cutoff `max(0.65*tol, winner_rob + 0.35*tol)` ignored massive 3–4× relative likelihood/MDL evidence ratios when `winner_rob ≈ 0.02` vs `prior_rob ≈ 0.065`.
3. **Destructive Sublation Overwriting Limiting Cases (`E11` `-0.049/-0.053` & `P1` Scarce-Shot `-0.014`)**: High-field sublation in `E04` replaced rather than preserved the valid low-field ancestor concept, causing `Tree_WithPrior` to lose `-0.05` to `Flat_WithPrior` on limiting-case domain `E11`.
4. **Uncalibrated Closure Promotion (`32/512` `E12` Terminal False Closures)**: `cache_reuse` / `incumbent_keep` promoted `certified_closure = True` on `B1_protected_full` despite RMSE `0.123–0.129 > tol = 0.120`.
5. **External-Validity Gap Noted by `6 Pro` Max**: U5 tested only one synthetic generator and lacked a matched-revision flat ablation and an out-of-generator real-physics benchmark.

---

## 2. U6 Core Scientific Thesis & North Star

> **Thesis**: Under genuine **budget-constrained compositional hypothesis spaces** ($|\mathcal{H}| \gg B$, where blind exhaustive enumeration is impossible without handicapping `NoPrior`), combining **(i) true Hegelian Aufhebung living-tree hierarchy** (preserving valid low-field limiting-case child nodes under generalized high-field parents), **(ii) quarantined Kraft-prefix prior guidance** (bounded probe share so adversarial priors cannot starve uninformed search), **(iii) scale-free Empirical-Bayes / MDL evidence-ratio relation revocation**, and **(iv) UCB-verified closure certification** achieves **simultaneous prior superiority (`G1 PASS`), high-reliability outdated-relation revocation (`G2 PASS`, `>= 90%`), bounded garbage-prior non-inferiority (`G3 PASS`), contamination robustness (`G4 PASS`), near-zero false closures, AND out-of-generator generalization to classic textbook physical-law hierarchies (Track B `u6real`)**.

---

## 3. Authoritative Specification & Experimental Protocol

- **Authoritative Spec**: `workflow/01_plan/U6_FROZEN_SPEC_v1.md` (to be stress-tested & frozen with ChatGPT Web `6 Pro` Max before any implementation).
- **2×2 Primary Factorial + 5th Diagnostic Control**:
  - Primary arms (frozen gates): `U6_Tree_WithPrior`, `AdaptiveFlat_WithPrior`, `U6_Tree_NoPrior`, `AdaptiveFlat_NoPrior`.
  - 5th diagnostic arm (answering `6 Pro` Max's revision-matched flat critique): `AdaptiveFlat_WithPrior_MatchedRevision`.
- **Two Independent Evaluation Tracks**:
  - **Track A (`u6dev` $n=16$ diagnostic; `u6conf` $n=32$ locked confirmation, 512 primary runs)**: Compositional physics grammar ($|\mathcal{H}| \ge 160$ canonical equivariant skeletons vs $B_{\text{solve}} = 36$), 14-event continual streams including genuine cold-start scarce-shot events (`E02_cold_scarce`, `E07_novel_scarce`, `E11_limiting_ancestor_scarce`).
  - **Track B (`u6real`, $n=16$ out-of-generator physics lineages)**: Canonical textbook physical-law correspondence hierarchies (Hooke $\to$ Duffing/pendulum, Ideal Gas $\to$ van der Waals, Newtonian $\to$ Relativistic kinetic energy, Linear kinetics $\to$ Michaelis-Menten with inhibition, Linear cooling $\to$ Stefan-Boltzmann radiative-convective, Simple exponential $\to$ Arrhenius-logistic).
- **Strict Workflow Governance (`research-relay-workflow`)**:
  - Round 1: Blueprint stress-test with ChatGPT Web `6 Pro` Max (`hegel-next-gen-gpt`).
  - Freeze `U6_FROZEN_SPEC_v2` -> Build `src/hegel_machine/u6/` + `14/14` G0 checks -> Tier-1 Codex `read-only` audit + Tier-2 `6 Pro` audit -> `u6dev` diagnostic -> Exact-pin freeze (`0 P0, 0 P1`) + `GO_U6CONF` -> Single locked `u6conf` + `u6real` confirmation -> Honest final sign-off -> `paper-writing-relay`.
