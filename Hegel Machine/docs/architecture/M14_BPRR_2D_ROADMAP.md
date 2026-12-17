# Hegel-2D-Formal (`BPRR-2D`) — Master Research Roadmap v2.0 (`feat/hegel-2d-bprr`)

**Canonical Versioned Pair (Committed Jointly on Git — `A01`)**:
- Blueprint: `Hegel Machine/docs/architecture/M14_BPRR_2D_HYBRID_BLUEPRINT.md` (v2.0)
- Roadmap: `Hegel Machine/docs/architecture/M14_BPRR_2D_ROADMAP.md` (v2.0, mirrored verbatim to `workflow/ROADMAP.md` and jointly SHA-256 bound in `Hegel Machine/docs/architecture/M14_MARCH_MANIFEST.json`)

**Frozen Provenance (DO NOT MODIFY — `0` Bytes Diff Enforced)**:
- Parent Framework: `feat/hegel-2d-hybrid @ 21613ce2294f970935871f7c01635fc03a67e299` (experimental freeze `9dd4abbd915fa5982e4fbc2d527686329323bbd0`, `code_stage_complete: true`, `Z1–Z3` erratum authoritative)
- Historical Pilot: `feat/bprr-hegel-v1 @ 6c080c9cdf0d48017009ae45392e3b4ac2365520` (exploratory context only; raw JSON receipt loss of 2026-12-14 permanently disclosed)
- Sibling Branches: `exp/hegel-u4-perf-t2400` (`b65fbfdc6`), `feat/hegel-rht-2d` (`bba0193a9`), `feat/hegel-rht-2d-v3-c1` (`ffcf74e79`)

**Pinned Toolchain & Runtime**:
- Lean `leanprover/lean4:v4.15.0` (`11651562caae`, `bin/lean` SHA-256 `eacf754d25ae86ea076882a34b9444f2485659d9df4266b821443b28ca95a215`), Lake `5.0.0-1165156` (`bin/lake` SHA-256 `cbc8c15c933308a931dd3cdde188fd705130f4b4db9ef838e70e9d2e28e8a1b1`), Mathlib `v4.15.0` (`9837ca9d65d9de6fad1ef4381750ca688774e608`), `bubblewrap 0.6.1` (`bf6cf3d4456665f5d80c14eb79a76e0ce87b39a0883e614a161658b4ec33492c`), Python `3.10.12`, pytest `9.0.3`. (Explicitly overrides host default `elan` `v4.37.0`.)

**Permanent Blind Holdout Protection (`0` Bytes Accessed)**:
- `ProofNet-v2 test` (`N = 186`), `PutnamBench-lean4 test` (`N = 130`), `Hegel-2D-Hybrid` sealed seeds `201–208` & `301–308`, and future `M3` sealed coupled-theory families.

**Execution Protocol & Model Floor**:
- **Scheme A ONLY**: Neon Harness + `Codex gpt-6.3-astra @ ultra` CLI for implementation & read-only audits; `6.3 Astra Pro` (Web max) on canonical thread `hegel-2d-bprr-code-gpt` for architecture & milestone rulings. ZERO `/swarm` workers of any model; ZERO `gpt-6.2-astra` / `6.2 Astra` anywhere.
- **Hard Zero-Dispatch Switch**: `M14_ALLOW_LIVE_LLM=0` default; raises `LiveDispatchDisabledError` on any live client construction or outbound experiment request during M0 or M1.

---

## 1. Option II Flagship Thesis & Primary Estimand (`A02`)
> **Fleshing out the `Hegel-2D-Hybrid` two-dimensional epistemic skeleton in formal reasoning (Lean 4 / Mathlib `v4.15.0`), `Hegel-2D-Formal (BPRR-2D)` studies budgeted maintenance of evolving formal theories through bidirectional verification, dependency-blanket recertification, and semantically protected specification repair aligned with authoritative formal libraries.**

- **Primary Research Question**: Can information about downstream mathematical demand over shared dependencies improve the allocation of limited verification and repair resources while preserving independently specified mathematical obligations?
- **Primary Estimand**: Total delivered external value $U$ of **original, frozen downstream obligations** restored on time within a fixed budget (each `query_id` paid at most once; internal lemmas, repairs, and abstentions earn $0$; a replacement theorem NEVER counts as a proof of its refuted predecessor), reporting $\Delta U$, $\Delta G = \Delta(U - C)$, costs (`C`, `C_tok`, end-to-end wall-clock), and safety against a matched **demand-blind 5th control (`G_11_demand_blind`)** and a **zero-LLM deterministic guard enumerator (`NoLLM_Enum`)**.
- **Scope Discipline**: **Option II** (`M0 + M1 + M2-B` main study -> future `M3` coupled confirmation). Single-theorem `ProofNet-v2` (`M2-A`, `|E| = 0`) is **deferred and unlinked** from the main confirmation path.

---

## 2. Milestones & Locked Convergence Gates (`A01–A10`)

### Milestone M-Arch — Blueprint & Roadmap Revision Lock-In (CURRENT — Docs Only)
- **Deliverables**:
  - `Hegel Machine/docs/architecture/M14_BPRR_2D_HYBRID_BLUEPRINT.md` (v2.0, closing `A01–A10`)
  - `Hegel Machine/docs/architecture/M14_BPRR_2D_ROADMAP.md` (v2.0, synced verbatim to `workflow/ROADMAP.md`)
  - `Hegel Machine/docs/architecture/M14_MARCH_MANIFEST.json` (immutable joint SHA-256 manifest)
- **Locked Gate (`M-Arch`)**:
  - Hold all production implementation until `A01–A10` are reconciled in the versioned pair and an explicit Tier-2 `6.3 Astra Pro` (max) Delta review releases that pair for **M0 only**.

### Milestone M0 — Core `m14_*` + `BprrV2.lean` & 10-Family Adversarial G0 Suite (`0` LLM Calls)
- **Allowed New Code Paths**: `Hegel Machine/src/hegel_machine/cognition/lean/BprrV2.lean`, `Hegel Machine/src/hegel_machine/cognition/m14_*.py` (`m14_lean_kernel.py`, `m14_formal_blanket.py`, `m14_demand_store.py`, `m14_index_adapter.py`, `m14_tx_manager.py`, `m14_privacy_ledger.py`, `m14_admission.py`, `m14_spec_revision.py`, `m14_evsi_policy.py`, `m14_oracle.py`, `m14_journal.py`), and `Hegel Machine/tests/test_m14_*.py`. (`0` bytes modified in frozen `m11_*`/`m12_*`/`m13_*`/`docs/evidence/m13_m2d_*`.)
- **Key Architectural Commitments**:
  - Separate K (Kernel Artifact Validity), S (Source Reproducibility), and B (Build Product Validity); **NO** unconditional `delta_theta = 0` proof-body renewal; mandatory `And.rec` Version A/B real-Lean `4.15.0` test.
  - Separate `CertifiedArtifact`, `CandidateStatement`, `ClientRoute`, and `RefutationRecord`; clean-environment `bwrap` checked replay rejecting `unsafe`/`partial`/`native_decide`/foreign axioms; three-way premise status (`VACUOUS_CERT` / `INHABITED_CERT` / `UNKNOWN`, with `PREMISE_VACUOUS` audit-only); manifest-frozen pre-unfold `ConclTag` boundary.
  - Hardened L1–L5 semantic acceptance contract ($\forall x, H'(x) \leftrightarrow D(x)$ or preregistered envelope, typed guard vocabulary, `INHABITED_CERT` + family coverage, one-shot private evaluation, frozen mandatory clients & restricted adapter holes).
  - Explicit `m14_*` adapters decoupling immutable demand from `M13DependencyBlanket`, reconstructing `IncrementalRecertificationIndex` safely without `deepcopy` or scalar-boolean returns, public allowlist privacy, worst-case bounded admission reservation, single-writer `fsync` crash-safe journal + same-host worktree-loss mirror (`~/.cache/ha_hegel_b2_bprr_2d_archive/<run_id>/`), and independent clean-base `m14_oracle.py`.
- **Locked Gate (`G0`)**:
  - Require all **10 adversarial test families** (`Blueprint §6.1`) passing with real Lean `4.15.0` checks in the pinned `bwrap` sandbox, independent `m14_oracle.py` fault-injection sensitivity, frozen SHA-256 & regression integrity (`211` M2c+M2d `-W error`, `411` all-M13 `-W error`, `191` public V1 `-W error` with `1` reconciled archival deselection), zero experimental model dispatches (`M14_ALLOW_LIVE_LLM=0`), and zero unresolved Tier-1 Codex `P0` findings. **Unlocks offline M1 ONLY.**

### Milestone M1 — Authentic Multi-Theorem Recertification Benchmark (`0` LLM Calls)
- **Deliverables**:
  - Three strictly separated Mathlib `v4.15.0` (`9837ca9d...`) benchmark populations: **Historical** (verified real `v4.15.0` parent→child commits incl. PR `#20242` mixed-edit fallback test), **Interventional** (controlled mutations of real extracted Mathlib declarations preserving module boundaries & ambient closures), and **Constructed** controls.
  - Corrected grid: `12 independent streams × 3 active-query scales (M ∈ {16,32,64}) × 5 budgets (b ∈ {2,4,8,16,∞}) = 180` cells/arm (`144` finite + `36` unlimited; zero-demand streams separate).
  - Full comparator suite: `M0_unchecked_stale`, `M3_full_wipe`, **`Lake_cold` & `Lake_warm`** (real pinned Lake), `F_01_inc_coarse`, **`Flat-CAS`** (matched content-addressed cache), `F_01_inc_decl_fifo`, `F_01_inc_decl_priority`, **`Lazy_demand_only`**, **`Exact_small_DAG_ref`**, and **`G_11_formal`**.
  - End-to-end op, wall-clock (warm/cold median & p95), CPU, RAM, and preprocessing amortization accounting; source-stream-clustered uncertainty.
- **Locked Gate (`G1`)**:
  - Require `0` unsafe publications ($A_b \subseteq R_K$), bounded containment, `36/36` unlimited-budget manifest parity ($A_\infty = R_K$) on a matched pool, complete cost/wall-clock accounting, and a prespecified paired primary contrast against the strongest equal-service controls (`Flat-CAS`, `Lake_warm`, `Lazy_demand_only`).
  - **Null/Tie Rule**: A tie or null outcome keeps ALL live M2-B work on **HOLD** pending an explicit documented scope ruling (no automatic live spend and no post-hoc comparator swap).
  - Unlocking M2-B additionally requires Tier-1 Codex (`P0 = 0`) + Tier-2 `6.3 Astra Pro` (max) dual sign-off, scale-safety tri-audit (`check-scale-safety -> record-scale-audit -> check-pre-experiment`), offline mock preflight confirming 3-call repair feasibility, single pinned account, and explicit user budget approval.

### Milestone M2-B — Live Coupled-Theory Dev Pilot (`<= 120` Physical Dispatches, `gpt-6.3-astra @ ultra` ONLY)
- **Deliverables**:
  - `8` disjoint extracted Mathlib `v4.15.0` source families (`4` subject areas × `2` independent families, `4–6` focal declarations each, clean twin + missing-premise mutation + mandatory competing-demand fork where downstream demand reverses ranking under tight budget; proposer sandbox rebuilt cleanly from predecessor cut with zero leakage of original theorem / `.olean` / answer-bearing proof bodies).
  - Zero-fit transparent controller ($S_a = p_a \Delta U_a^+ + (1-p_a)\Delta U_a^- - \mathbb{E}[C_a]$, $p_a = 0.5$ with sensitivity `0.25/0.75`, mandatory safety outside economic discretion).
  - `NoLLM_Enum` (`0` LLM calls) + `5` live arms (`F_00`, `H_10`, `F_01`, **`G_11_demand_blind`**, `G_11_formal`) × `8` families × `<= 3` dispatches = `<= 120` physical dispatches (deterministic adapters; zero retry headroom disclosed transparently).
- **Locked Gate (`G2`)**:
  - Report feasibility, safety, all 7 attempt statuses, `NoLLM_Enum` comparison, 4-world attribution, and `G_11_formal` vs `G_11_demand_blind` across `8` independent families (explicitly disclosing `31.23%` exact one-sided 95% upper bound on `0/8` failures). Zero tolerance for confirmed invalid certificates, unauthorized edits, preventable unvalidated spending, secret exposure, or lost accounting (recording valid paid mathematical rejections separately). Freeze a new preregistered protocol before any confirmation study.

### Milestone M3 — Sealed Confirmation (PERMANENT `HOLD`)
- **Locked Gate (`M3`)**: `HOLD`. Zero sealed data access under this ruling. Any future coupled-theory confirmation requires its own locked preregistered protocol (effect size, independent family count/power, paired statistic, CI convention, multiplicity, ties, timeouts, stopping rule), dual Tier-1/Tier-2 sign-off, and explicit user budget & unsealing approval. Any separate future isolated `ProofNet-v2` study (`M2-A`) requires an independent decision and explicit eligible-denominator Clopper–Pearson specification (`K <= 3/186` two-sided 95% CP `4.641%`, `>= 173` eligible trials for 3 losses; one-sided allows `4/186 = 4.853%`).

---

## 3. Inherited Falsified-Route Memory & Hard Exclusions (DO NOT REPEAT)
1. **No unconditional `Prop` proof-body zero-check renewal** (refuted by Lean `v4.15.0` `has_value()` / delta reduction / `And.rec` / `isRflTheorem`).
2. **No witness-only or client-only L4/L5 acceptance** (refuted by `Nat.not_prime_of_dvd_of_ne` `n ≠ 0` counterexample losing `29.17%` of valid pairs).
3. **No conjunctive strengthening on `PREMISE_VACUOUS`** ($H \land g$ remains inconsistent when $H$ is inconsistent; vacuity is audit-only).
4. **No `M1` lexical cross-task memory, `Human-Static` verbal doctrine trees, `R` public Mathlib identifier repair (`0` net wins), or PutnamBench local `have` refutation (`0/3`)**.
5. **No single-query graph superiority claims, no uncalibrated EVSI overfitting on eval streams, no `gpt-6.2-astra` / `6.2 Astra`, no `/swarm` workers, and no unmirrored worktree-only live receipts**.
