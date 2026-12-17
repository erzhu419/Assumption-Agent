# Hegel-2D-Formal (`BPRR-2D`): Bidirectional Formal Verification, Dependency-Blanket Recertification, and Atomic Specification Revision on Top of `Hegel-2D-Hybrid`

**Status**: Pre-Implementation Architecture & Experimental Design Blueprint (For Tier-2 `6.3 Astra Pro` Max Review BEFORE Writing Production Code)  
**Target Branch / Worktree**: `feat/hegel-2d-bprr` (cleanly branched from frozen `feat/hegel-2d-hybrid @ 21613ce2294f970935871f7c01635fc03a67e299`)  
**Frozen Parent Framework (DO NOT MODIFY)**: `feat/hegel-2d-hybrid @ 21613ce22` (experimental freeze `9dd4abbd9`, `code_stage_complete: true`, `211/211` M2d+M2c `-W error` tests + `191/191` frozen V1 contract tests)  
**Frozen Historical Pilot Reference (DO NOT MODIFY)**: `feat/bprr-hegel-v1 @ 6c080c9cdf0d48017009ae45392e3b4ac2365520`  
**Permanent Blind Holdout Seals (0 Bytes Accessed)**: `ProofNet-v2 test` (`N = 186`), `PutnamBench-lean4 test` (`N = 130`), and `Hegel-2D-Hybrid` sealed seeds `201–208` & `301–308`  
**Mandatory Model Floor Policy**: `gpt-6.3-astra` (CLI) and `6.3 Astra Pro` (Web max effort) ONLY — ZERO `gpt-6.2-astra` / `6.2 Astra` usage anywhere; Scheme A execution ONLY (Neon Harness + `Codex gpt-6.3-astra @ ultra` CLI; ZERO `/swarm` workers).

---

## 1. Strategic Motivation & Unifying Flagship Thesis

### 1.1 Why Rebuild `BPRR` Directly on `Hegel-2D-Hybrid`?
Two independent empirical lines converged to reveal an unusually strong structural synergy:

1. **What `Hegel-2D-Hybrid` (`feat/hegel-2d-hybrid @ 21613ce22 / 9dd4abbd9`) proved — and its two honest domain boundaries**:
   - `Hegel-2D-Hybrid` established a battle-tested two-dimensional epistemic engine: **Horizontal Axis** (`m11_*` + `M13DependencyBlanket` + `IncrementalRecertificationIndex` / `DecisionMarginCertificate` + transactional commit/rollback via `Hegel2DHybridEngine.apply_proposal_transaction`) coupled to a **Vertical Axis** (`ObservationContract / DecoderContract / PolicyContract`, `IndependentTrialLedger`, `M13CreditLedger`, `InvestigationObligation`, EVSI-guided acquisition, and pre-dispatch `reserve_admission` + `remaining_use > 0` revision guards).
   - It achieved `12/12` bounded Pareto wins on overlapping multi-query recertification (Theorem C: `59,902` fewer rebuilds, `0` certified sign errors), `164/164` (`100%`) causally profitable EVSI abstentions, `17/17` (`100%`) first-pass valid live revisions with `0` paid discards, and `0` hard safety violations across `66,094` certified deployments.
   - However, its numerical/control domain exhibited **two honest structural limits** that were documented transparently in its closure dossier (`M13_M2D_FINAL_QUALIFICATION_CLOSURE_DOSSIER.md`):
     - **Boundary A (Numerical Shortcut vs LLM Tariff)**: On 1D polynomial control benchmarks, zero-tariff numerical regression (`PublicRidge_G11`, `N_LLM = 0`) outperformed paid LLM contract synthesis (`G = 523.29 vs 518.15`).
     - **Boundary B (Wall-Clock Overhead vs Cheap Scalar Ops)**: In M2c Theorem C, Python heap/certificate bookkeeping was `4.61×` slower in CPU wall-clock time than coarse Python recomputation because each scalar verification op took microseconds; graph advantage appeared strictly in verification-op budgets on overlapping multi-query workloads (and vanished on single-query M2d Track A once symmetric current-query-first scheduling was enforced: `G_11 == F_01_inc_evsi == G_11_current_only`).

2. **What our standalone `BPRR-v1` pilot (`feat/bprr-hegel-v1 @ 6c080c9cd`) proved — and its two architectural ceilings**:
   - On `ProofNet-v2 validation` (Stage A, `32` problems × `4` arms, audited Tier-1 `P0 = 0`, `168/168` receipt hashes verified before a 2026-12-14 host disk incident deleted gitignored raw JSON files—disclosed transparently in `01_gate1_incident_and_partial_closure.md`), Arm `11` decided `30/32` declarations (`29/31` pure-`Prop`: `20` proved + `9` kernel-refuted `¬P` + `1` data `def` `exercise_2_8_12` flagged `PREMISE_VACUOUS`). Across `01 ∪ 11`, `10` distinct false formalizations (`17` certificates) were kernel-refuted with standard axioms only; across all `11` mathematically false theorems (`11 vs 00`), whole-theorem refutation reduced LLM calls by `-54.5%` (`44 → 20`) and tokens by `-60.5%` (`525,257 → 207,254`), with `0` proved-theorem losses.
   - Honest negative ablations cleanly pruned two unproductive directions: local Mathlib identifier repair (`R`: `0` net proved wins `10 vs 00`) and Putnam subgoal refutation (`Stage B-1`: `00 = 10/12`, `01 = 10/12`, `0/3` expansion gate).
   - However, `BPRR-v1` had **two deep architectural ceilings** plus **three concrete mechanistic flaws** identified by Tier-1 Codex and Tier-2 `6.3 Astra Pro` (`BPRR_R6_Ruling.md`):
     - **Ceiling 1 (Isolated Static Theorems Only)**: `BPRR-v1` treated every theorem in isolation (`|E| = 0`); when a theorem was kernel-refuted, it merely halted and discarded the counterexample instead of revising the flawed premise/lemma and selectively re-verifying dependent theorems.
     - **Ceiling 2 (Ad-Hoc Fixed Loop vs Metered 2D Control)**: `BPRR-v1` lacked EVSI-guided stopping, dual structural/economic ledgers, dependency-blanket invalidation, and transactional commit/rollback.
     - **Three Concrete `BPRR-v1` Bugs to Fix Permanently**: (i) `BprrScope.lean` `vacuity` walked into consequent implications `P → False` (falsely flagging `exercise_6_4_3`), (ii) positive proofs lacked inline transitive `collectAxioms + #print axioms` enforcement, and (iii) `runner.py:46-48` dropped failed `lean-refute` tactics/errors (`empty tactic proof`), causing 18 blind retries across 6 trajectories and creating an asymmetric baseline comparison.

3. **Why Lean 4 Formal Verification Is the Ideal Flagship Domain for `Hegel-2D-Hybrid`**:
   - **Zero Numerical Shortcut**: No `PublicRidge` or closed-form regressor can prove, refute, or repair Lean 4 theorems — LLMs + the Lean kernel are structurally indispensable.
   - **Inverted Cost Regime (`10^4×` Wall-Clock Alignment for Formal Theorem C)**: A single sandboxed Lean 4.15 kernel verification takes `1,000–15,000 ms`, whereas `M13DependencyBlanket` + `IncrementalRecertificationIndex` takes `< 0.5 ms`. Thus, selective invalidation and kernel-sound proof-irrelevance renewal yield **both verification-op AND real wall-clock Pareto dominance** over module-level rebuild (`lake build` / `F_01_inc_coarse`) and full wipe (`M3`).
   - **Native Bidirectional Formal Semantics**: Every formal declaration admits kernel-certified positive proofs (`RESOLVED`), kernel-certified whole-theorem refutations (`REFUTED`), kernel-certified premise-vacuity audits (`PREMISE_VACUOUS`), and counterexample-driven specification revisions (`REVISE_SPEC`) whose downstream effects propagate cleanly through Lean Meta's exact declaration dependency DAG (`collectConsts` + `collectAxioms`).

### 1.2 Flagship Thesis
> **Formal mathematical theories are living dependency graphs whose definitions, lemmas, and theorems are jointly subject to falsification, vacuity, and specification drift. `Hegel-2D-Formal (BPRR-2D)` instantiates the two-dimensional Hegel architecture in Lean 4: along the *Vertical Axis*, an EVSI-guided active-verification controller orchestrates kernel-certified proof (`PROVE`), whole-theorem refutation (`REFUTE`), premise-vacuity auditing (`AUDIT_V`), and counterexample-driven specification repair (`REVISE_SPEC`) under explicit LLM and kernel tariffs; along the *Horizontal Axis*, Lean Meta exact declaration-level dependency extraction binds axioms, definitions, lemmas, and downstream theorems into `M13DependencyBlanket` and `IncrementalRecertificationIndex` for kernel-sound `Prop` proof-irrelevance renewal, selective invalidation, bounded-op priority recertification (Formal Theorem C), and atomic transactional theory revision (`Hegel2DHybridEngine.apply_proposal_transaction`).**

---

## 2. Exact Architecture & Strict Additive Composition on `m11_*` + `m13_*`

### 2.1 Zero-Regression & Zero-Frozen-Edits Contract
All new formal-verification code lives strictly under a new namespace **`m14_*`** (`Hegel Machine/src/hegel_machine/cognition/m14_*.py`, `Hegel Machine/src/hegel_machine/cognition/lean/BprrV2.lean`, `Hegel Machine/scripts/m14_*.py`, `Hegel Machine/tests/test_m14_*.py`).
- **0 bytes modified** in frozen `m11_*`, `m12_*`, `m13_*`, `test_m11_*`, `test_m13_*`, or `Hegel Machine/docs/evidence/m13_m2d_*`.
- **Direct reuse by composition** (verified against live `21613ce22` signatures):

| Frozen `Hegel-2D-Hybrid` Component (`21613ce22`) | Exact Reuse Role in `Hegel-2D-Formal (m14_*)` | Zero-Edit Compatibility Check |
|---|---|---|
| `M13DependencyBlanket` (`m13_transport.py:452-572`) | Stores Lean Meta declaration DAG (`add_dependency`, `add_obligation`, `add_route`), revokes refuted/drifted lemmas (`quarantine`), computes strict transitive impact (`compute_impacted_set`, `live_dependents`), runs selective re-verification (`reverify`), and audits exact full-reverify parity (`verify_blanket_parity_with_full_reverify`). | Accepts arbitrary versioned string IDs (e.g., `decl/<name>`). Zero edits needed. |
| `IncrementalRecertificationIndex` & `DecisionMarginCertificate` (`m13_calibration_graph.py:99-310`) | Tracks each certified theorem as a `DecisionMarginCertificate` with `dependencies = transitive_decl_deps`, `posterior_ids = {dep: dep_state_digest}`, `guarantee="robust_bounded"`, `margin=1.0`, `uncertainty_bound=0.0`, `sensitivity_by_dep={dep: 1.0}`, `second_order_coeff=0.0`. Proof-irrelevance body edit (`delta_theta=0.0`) renews in place (`renewals_saved += 1`); breaking type/`def`/refutation edit (`delta_theta=2.0`) enqueues into `_pending` prioritized by `eligibility_gain / revalidation_cost` and drains under `budget_ops`. | Verified directly against lines `234–309`: `register`, `propagate_update`, `drain_priority_queue` work verbatim! |
| `Hegel2DHybridEngine.apply_proposal_transaction` (`m13_hybrid_engine.py:237-270`) | Atomically stages `blanket`, `credit` structure, and formal theory edits during `REVISE_SPEC`. On validation failure or exception, rolls back staged structure while retaining `_revoked` quarantines and all paid LLM/Lean costs (`_retain_validation_evidence` semantics). | Direct composition; formal theory state wraps `GlobalTheoryState.transaction()` or dedicated rollback snapshot inside `propose`/`validate`. |
| `M13CreditLedger`, `EconomicEntry`, `Payoff`, `compute_four_world_attribution`, `AssetKey` (`m13_credit.py:18-204`) | Dual accounting of Utility `U`, Realized Cost `C = c_llm N_LLM + c_lean N_lean` (plus separate token tariff `c_tok`), Net Payoff `G = U - C`, asset retention (`ACTIVE / PROVISIONAL / DORMANT / QUARANTINED / RETIRED`), and 4-world attribution ($\phi_H, \phi_V, I(G)$). | Works verbatim (`c_probe` = Lean kernel check tariff, `c_llm` = LLM call tariff). |
| `IndependentTrialLedger`, `MeasurementReceipt` (`m13_contracts.py:137-214`) | Anti-double-counting and cryptographic provenance of every physical Lean kernel invocation and LLM dispatch (distinguishing fresh physical executions from exact cached replays via `replay_ancestry`). | Works verbatim; `_PRIVATE` key filter prevents hidden-oracle leakage into public views. |
| `InvestigationObligation`, `InvestigationStatus`, `RecursiveInvestigationExecutor` (`m13_investigation.py:25-227`) | Typed depth 1–2 metered sub-investigations (`RESOLVED`, `REFUTED`, `UNRESOLVED`, `BUDGET_EXHAUSTED`): Depth-1 theorem verification can spawn Depth-2 deterministic `ConclTag` vacuity audit or sub-lemma refutation probe under bounded reads/cost without refunding spent reads. | Works verbatim (`llm_calls=0` enforced for deterministic kernel sub-investigations). |
| `m13_m2d_journal.py` pattern | Atomic crash-safe `.reserved` / `.json` pre-dispatch journaling + **durable out-of-worktree mirror** to `~/.cache/ha_hegel_b2_bprr_2d_archive/<run_id>/`. | Reimplemented cleanly in `m14_journal.py` with dual-write atomic mirror. |

### 2.2 New `m14_*` Module Layout
1. **`Hegel Machine/src/hegel_machine/cognition/lean/BprrV2.lean`** — Single trusted Lean 4.15 Meta verification kernel helper:
   - `BprrV2.ConclTag (α : Sort u) : Sort u := α` (exact conclusion-boundary marker).
   - `vacuityTagged` (walks outer `forallE`/`letE`/`mdata` strictly up to `ConclTag`, never recursing into `P → False` or `¬P`; returns `unknown_scope` fail-closed if boundary is absent/ambiguous).
   - `#bprrCheckPos <decl>`: inline positive proof soundness verifier (`hasSorry == false`, `hasSyntheticSorry == false`, `collectAxioms ⊆ {propext, Classical.choice, Quot.sound}`, plus exact `#print axioms` cross-check).
   - `#bprrCheckRefute <orig> <cert>`: whole-theorem `¬P` verifier with explicit `isProp` enforcement, `universe_specialized` flag reporting, level-parameter bijection check, and `collectAxioms ⊆ standard`.
   - `#bprrDeps <decl>`: exact Lean Meta declaration inspector emitting structured JSON line:
     `{name, decl_kind, is_prop, level_params, direct_deps, axioms, has_sorry, type_expr_sha256, body_expr_sha256}`
     using `ci.type.getUsedConstants`, `ci.value?.getUsedConstants`, `collectAxioms`, and deterministic canonical serialization of `ci.type` vs `ci.value?`.
2. **`Hegel Machine/src/hegel_machine/cognition/m14_lean_kernel.py`** — Sandboxed `bwrap` Lean 4.15.0 + Mathlib 4.15.0 execution layer (ported and hardened from `feat/bprr-hegel-v1/ha_hegel_b2/{lean_box.py,lean_verifier.py,bprr/scope.py}`):
   - No network, read-only Lean/Mathlib mount, per-call wall-clock timeout and memory cap, explicit `lean_preflight` binary/toolchain hash check.
   - Strict pure-`Prop` vs data-valued `def` classification (`decl_kind`).
   - **Immediate `SoundnessContradictionError` Halt**: If any single declaration ever achieves BOTH `POSITIVE_PROVED` and `WHOLE_THEOREM_REFUTED` under standard axioms, halt immediately and quarantine the run (zero silent swallowing).
   - Exact AST-safe `ConclTag` wrapper injector with mandatory `isDefEq` kernel sanity check against the unmodified declaration (fail-closed to `unknown_scope` if `isDefEq` fails or syntax is unsupported).
3. **`Hegel Machine/src/hegel_machine/cognition/m14_formal_blanket.py`** — Horizontal Axis (Exact Formal Dependency Blanket + Bounded-Op Priority Recertification):
   - Maintains a `FormalTheoryGraph` of versioned Lean declarations (`DeclRecord`), each populated strictly from `#bprrDeps` kernel output (never heuristic regex scraping!).
   - Binds every declaration and certified theorem into `M13DependencyBlanket` + `IncrementalRecertificationIndex`.
   - Implements **Formal Proof-Irrelevance Renewal (Theorem C-Formal)** (Section 3 below) and continuous `verify_blanket_parity_with_full_reverify` auditing against fresh full Lean 4.15 re-elaboration.
4. **`Hegel Machine/src/hegel_machine/cognition/m14_evsi_policy.py`** — Vertical Axis (Bidirectional Probing, `F-v2` Diagnostic Feedback, & Metered EVSI Decision Control):
   - Implements the 5-action decision space (`PROVE`, `REFUTE`, `AUDIT_V`, `REVISE_SPEC`, `ABSTAIN / EARLY_STOP`) on top of `M13CreditLedger` + `IndependentTrialLedger` + `InvestigationObligation`.
   - Implements the **`F-v2` symmetric turn-feedback protocol** fixing `BPRR-v1`'s `runner.py:46-48` blind-retry bug (scrubbed `<= 500`-char Lean refutation error or `"REFUTE_TIMEOUT"` for `01v2` vs neutral `"Refutation diagnostics unavailable"` for `00d`/`00s`).
   - Computes DAG-aware downstream option value $W(v) = u_v + \sum_{w \in \text{Cone}_{\text{live}}(v)} \pi(w) u_w$ and negative-knowledge quarantine propagation (`REFUTED(L) ⇒ quarantine(L) ⇒ immediate pruning of futile downstream proof turns on Cone(L)`).
5. **`Hegel Machine/src/hegel_machine/cognition/m14_spec_revision.py`** — Closed-Loop Atomic Counterexample-Driven Specification/Lemma Revision + 5-Layer Anti-Trivialization Contract (Section 4 below).
6. **`Hegel Machine/src/hegel_machine/cognition/m14_journal.py`** — Pre-dispatch `.reserved`/`.json` durable accounting with atomic dual-write mirroring to `~/.cache/ha_hegel_b2_bprr_2d_archive/<run_id>/`, single-account pinning enforcement, and `gpt-6.3-astra` model-floor verification.

---

## 3. Formal Theorem C: Kernel-Sound Proof-Irrelevance Renewal & Bounded-Op Recertification

To avoid repeating `Hegel-2D-Hybrid`'s M2a/M2d single-query parity trap, we formulate the **exact formal theorem** governing when graph-indexed recertification dominates module-level rebuilds (`lake build` / `F_01_inc_coarse`) and full wipes (`M3`):

### 3.1 Exact State Digest & Kernel-Sound Renewal Rule
For every declaration $d$ in a Lean 4.15 theory library, `#bprrDeps` extracts:
- `decl_kind(d)` $\in \{\texttt{theorem\_prop}, \texttt{def\_data}, \texttt{axiom}, \texttt{inductive\_or\_struct}\}$
- `type_digest(d)` $= \text{SHA256}(\texttt{decl\_kind}(d), \texttt{level\_params}(d), \text{canonical}(\texttt{ci.type}), \text{sorted}(\texttt{collectAxioms}(d)))$
- `body_digest(d)` $= \text{SHA256}(\text{canonical}(\texttt{ci.value?}))$
- `direct_deps(d)` $= (\text{getUsedConstants}(\texttt{ci.type}) \cup \text{getUsedConstants}(\texttt{ci.value?})) \cap \mathcal{D}_{\text{workspace}}$

When an edit updates declaration $d$ from $d^{(t)}$ to $d^{(t+1)}$:
1. **Case 1 — Kernel-Sound `Prop` Proof-Irrelevance Renewal (`delta_theta = 0.0`)**:
   - **Preconditions (ALL required, fail-closed)**:
     - `decl_kind(d) == "theorem_prop"` (Lean `isProp ci.type == true`),
     - $d^{(t+1)}$ passes `#bprrCheckPos` (`hasSorry == false`, `collectAxioms ⊆ {propext, Classical.choice, Quot.sound}`),
     - `type_digest(d^{(t+1)}) == type_digest(d^{(t)})` (identical proposition type, universe parameters, and standard axiom closure).
   - **Meta-Theoretic Soundness Guarantee**: By proof irrelevance of `Prop` in Lean's Calculus of Inductive Constructions (CIC), no downstream declaration $w \in \text{Cone}(d)$ can inspect the proof term `ci.value` of a `theorem : Prop` during definitional equality reduction. Therefore, every currently `CERTIFIED` downstream certificate $w \in \text{Cone}(d)$ remains **100% kernel-valid** with `0` downstream Lean kernel calls (`IncrementalRecertificationIndex.propagate_update(d, delta_theta=0.0, ...)` increments `renewals_saved` and updates `posterior_ids[d]` in place!).
   - **Subtle Edge-Case Check (Zero Cheating)**: What if `d` is a `def` whose type happens to live in `Prop` vs `Type`, or a `theorem` whose *axiom set* grew (e.g., previously axiom-free, now uses `Classical.choice`, or worse, `sorryAx`)?
     - Because `collectAxioms(d)` is hashed into `type_digest(d)` AND `#bprrCheckPos` enforces `axioms ⊆ standard` and `hasSorry == false`, any axiom change or `sorry` **breaks `type_digest` equality** and forces full cone invalidation!
     - Any edit to a `def_data` (reducible or semireducible data definition, whose body CAN be unfolded by downstream `rfl`/`simp`/`decide`/`isDefEq`), `axiom`, or `inductive_or_struct` NEVER qualifies for proof-irrelevance renewal — it ALWAYS triggers Case 2!
2. **Case 2 — Breaking Signature / Data-Def / Axiom Edit (`delta_theta = 2.0 > margin`)**:
   - `IncrementalRecertificationIndex.propagate_update(d, delta_theta=2.0, ...)` transitions every $w \in \text{Cone}(d)$ from `CERTIFIED` to `NEEDS_RECERTIFICATION` (immediately removing stale deployment eligibility — **`0` invalid certified deployments!**) and pushes $w$ onto the priority heap ordered by $\text{priority}(w) = \text{eligibility\_gain}(w) / \text{revalidation\_cost}(w)$ (measured from prior Lean check duration or unit op cost).
   - All declarations $u \notin \text{Cone}(d)$ — **including unrelated theorems residing in the exact same Lean `.lean` file/module as $d$** — remain `CERTIFIED` with `0` Lean re-verifications (strictly beating module-level `F_01_inc_coarse` / `lake build`!).
   - Under bounded Lean verification budget `budget_ops = b`, `drain_priority_queue(revalidator_fn, budget_ops=b)` selectively re-certifies the highest-priority impacted theorems first, leaving unverified lower-priority theorems cleanly quarantined (`NEEDS_RECERTIFICATION`) until budget permits.
3. **Case 3 — Kernel Refutation (`WHOLE_THEOREM_REFUTED` on $d$)**:
   - `M13DependencyBlanket.quarantine(d, previous)` revokes $d$ and immediately invalidates every $w \in \text{Cone}(d)$ (`live_dependents(d) == ∅` after revocation), blocking BOTH stale deployment AND futile downstream LLM proof calls until $d$ is either repaired via atomic `REVISE_SPEC` or replaced by an alternate route.

### 3.2 Parity Verification Invariant
Every M0 control and M1 zero-LLM benchmark run executes `M13DependencyBlanket.verify_blanket_parity_with_full_reverify` against a fresh full Lean 4.15 elaboration of the entire workspace (`selective_certified_set ⊆ full_lean_valid_set`, and at `budget_ops = ∞`, `selective_certified_set == full_lean_valid_set` with `0` discrepancies!).

---

## 4. Closed-Loop Atomic `REVISE_SPEC` & 5-Layer Anti-Trivialization Contract

Counterexample-driven specification revision (`PROVE ↔ REFUTE ↔ REVISE_SPEC`) is the highest-value capability of `BPRR-2D` — and also the **#1 P0 attack surface** if an LLM can trivially "fix" a refuted theorem by weakening its conclusion to `True`, adding a contradictory premise (`False`), or collapsing its domain to a singleton (`E = {0}`).

We therefore enforce a **5-Layer Deterministic Kernel Anti-Trivialization Contract**, directly instantiating `Hegel-2D-Hybrid`'s `ConservativeExtensionCert` (`EXPLAINS_RESIDUAL`, `PRESERVES_SUCCESS_CASES`, `REDUCES_TO_UNDER_SCOPE`, `MODIFIES_BOUNDARY_OF`) inside `Hegel2DHybridEngine.apply_proposal_transaction(propose, validate)`:

### 4.1 Pre-Dispatch Economic & Admission Guards (Zero Paid Discards — Ported from `Hegel-2D-Hybrid` Track B `9dd4abbd9`)
Before spending **any** LLM revision call on a kernel-refuted (or `PREMISE_VACUOUS`) revisable declaration $v$:
1. **Future-Use Guard (`DECLINE_NO_FUTURE_USE`)**: Require `remaining_downstream_use(v) > 0` (active downstream demand or live dependents in `M13DependencyBlanket`). If `0`, decline BEFORE calling the LLM (`0` wasted LLM calls).
2. **Atomic Budget Reservation (`DEFER_REVISION`)**: Require `reserve_admission(min_ops = 1 + k_witnesses + k_downstream_min)` to succeed within remaining `budget_ops` and `explore_budget`. If insufficient, defer BEFORE calling the LLM (`0` paid discards).
3. **EVSI Trigger**: Require $\text{EVSI}_{\text{revise}}(v) = p_{\text{repair}} \cdot W_{\text{unlock}}(v) - (c_{\text{llm}} + c_{\text{lean}} \cdot n_{\text{checks}}) > 0$.

### 4.2 The 5-Layer Validation Gate Inside `apply_proposal_transaction`
A proposed revision $v \to v'$ commits **if and only if** ALL FIVE kernel gates pass inside `validate(engine)`; otherwise the transaction rolls back cleanly (incumbent remains quarantined, all spent LLM/Lean costs remain permanently recorded in `M13CreditLedger` + `IndependentTrialLedger`):

| Layer | Cheat Attack Prevented | Exact Deterministic Lean 4 Kernel Gate | Analogue in `Hegel-2D-Hybrid` |
|---|---|---|---|
| **L1: Immutable Goal Lock & Edit-Class Grammar** | Weakening conclusion to `True` / `x = x`, or mutating frozen downstream goals. | Downstream theorems are `FROZEN_GOAL_CONTRACT`. For premise-repair revisable specs (`ADD_HYPOTHESIS`, `STRENGTHEN_PREMISE`, `DOMAIN_BOUND`), the `ConclTag` inner conclusion expression of $v'$ MUST be syntactically/`isDefEq`-identical to $v$'s original conclusion; only binder/hypothesis prefix edits are permitted. | `REDUCES_TO_UNDER_SCOPE` & typed actions (`KEEP / INVERT_MAP / REFIT`) |
| **L2: Kernel Non-Vacuity (`ConclTag` `V`)** | Injecting `False` or contradictory hypotheses (`H' ⊢ ⊥`) so $v'$ proves vacuously. | `BprrV2.lean` `vacuityTagged` check runs on $v'$; if `Γ' ⊢ ⊥` certifies (or `unknown_scope` triggers), **REJECT**. | Hard admissibility gate |
| **L3: Kernel Proof & Axiom Soundness** | Invalid proofs, `sorry`, `native_decide` / custom axioms, universe collapse. | $v'$ MUST pass `#bprrCheckPos` + `#print axioms ⊆ {propext, Classical.choice, Quot.sound}` + `hasSorry == false` inside `bwrap`. | `EXPLAINS_RESIDUAL` & interval soundness |
| **L4: Held-Out Positive-Instance Witness Preservation ($\mathcal{W}^+$, Zero-Leakage)** | **Singleton domain collapse** (e.g., adding `E = {0}` or `n = 1` so `V` passes yet the mathematical theorem is destroyed!). | Every revisable benchmark spec carries a **private held-out suite** $\mathcal{W}^+ = \{w_1, \dots, w_k\}$ ($k \ge 3$ diverse concrete Mathlib instances, NEVER exposed in the LLM prompt — enforced by `_PRIVATE` filter). Lean kernel verifies $\forall w_i \in \mathcal{W}^+, \vdash H'(w_i)$ (and when a concrete counterexample $w^-$ is registered, verifies $\vdash \neg H'(w^-)$). If ANY $w_i \in \mathcal{W}^+$ is excluded by $H'$, **REJECT**! | `PRESERVES_SUCCESS_CASES` & `MODIFIES_BOUNDARY_OF` |
| **L5: Intrinsic Downstream Usability Gate (Coupled DAGs)** | Weakening a shared lemma $L \to L'$ so $L'$ is provable but useless to downstream theorems. | For shared lemma edits in a multi-theorem DAG, at least the scheduled priority subset of frozen downstream theorems $T_j \in \text{Cone}(L)$ MUST re-certify cleanly against $L'$ in Lean 4.15 (using existing proofs or bounded adapter repair). If $L'$ breaks frozen downstream contracts, **ROLL BACK**! | `M13DependencyBlanket.reverify` & transactional integrity |

*Note on Real-World Generalization Beyond Held-Out $\mathcal{W}^+$*: In a coupled DAG, **L5 is completely zero-oracle** (downstream frozen theorems intrinsically test semantic strength of any revised shared lemma $L'$!). L4 is additionally required for leaf/root specs whose downstream theorems do not tightly constrain the domain. Together, L1–L5 close every known trivialization loophole deterministically inside the Lean kernel.

---

## 5. Phased Milestones, Strong Baselines & Pre-Registered Gates

Following `Hegel-2D-Hybrid`'s discipline, **ZERO live LLM calls are spent until M0 and M1 (0-LLM) pass every soundness, parity, and dominance gate AND pass Tier-1/Tier-2 audit.**

### Milestone M0 — Core `m14_*` + `BprrV2.lean` & Stage 0 Deterministic Soundness Suite (`0` LLM Calls)
- **Deliverables**:
  - `BprrV2.lean`, `m14_lean_kernel.py`, `m14_formal_blanket.py`, `m14_evsi_policy.py`, `m14_spec_revision.py`, `m14_journal.py`.
  - `Hegel Machine/tests/test_m14_stage0_soundness.py`: **16 mandatory real-Lean `bwrap` deterministic falsification controls**:
    1. `ConclTag` negative control #1: `ProofNet-v2` `exercise_6_4_3` (`... → False` consequent) MUST return `NOT_VACUOUS` (fixing `BPRR-v1` bug!).
    2. `ConclTag` negative control #2: Order-12 cyclic group (`¬P` consequent) MUST return `NOT_VACUOUS`.
    3. `ConclTag` positive control: `exercise_2_8_12` / explicit contradictory-hypothesis theorem MUST certify `PREMISE_VACUOUS`.
    4. `ConclTag` fail-closed control: malformed/ambiguous declaration syntax MUST return `unknown_scope` (never false-positive vacuity).
    5. Inline positive `#bprrCheckPos` rejects `sorry`, `admit`, `axiom cheat : False`, and custom axiom transitively imported via helper lemma.
    6. Inline positive `#bprrCheckPos` accepts clean standard-axiom proofs (`propext`, `Classical.choice`, `Quot.sound`) and matches `#print axioms` verbatim.
    7. Whole-theorem `¬P` rejects data-valued `def` (`unsupported_non_prop`), accepts true `¬P` refutation, and accurately sets `universe_specialized: bool`.
    8. `SoundnessContradictionError` hard-halt test: synthetic mock/fault injection where both positive & refutation claim success immediately halts execution.
    9. `#bprrDeps` exact Lean Meta extraction test: accurately separates `theorem_prop` vs `def_data`, recovers transitive constants, and distinguishes proof-body refactor (`type_digest` identical) from signature/`def` edit (`type_digest` changed).
    10. Formal Proof-Irrelevance Renewal test: editing a `theorem_prop` proof body triggers `renewals_saved > 0` with `0` downstream Lean calls AND passes `verify_blanket_parity_with_full_reverify == True`.
    11. Breaking `def_data` / `theorem_prop` type edit test: immediately revokes/marks `NEEDS_RECERTIFICATION` on exact $\text{Cone}(d)$ while keeping unrelated same-module theorems `CERTIFIED`, with `0` invalid certified deployments and `verify_blanket_parity_with_full_reverify == True`.
    12. Quarantine propagation test: refuting shared lemma $L$ revokes all $T \in \text{Cone}(L)$ (`live_dependents == ∅`) and blocks downstream `PROVE` dispatch.
    13. Anti-Trivialization cheat-rejection battery (5 sub-tests): deterministic rejection of *(a)* conclusion weakening to `True` (L1), *(b)* vacuous `False` hypothesis (L2), *(c)* `sorry`/custom axiom (L3), *(d)* singleton collapse `E = {0}` failing held-out $\mathcal{W}^+$ (L4), and *(e)* weak shared lemma breaking downstream theorem (L5), verifying clean rollback + cost retention!
    14. Pre-dispatch guard tests: `remaining_downstream_use == 0` -> `DECLINE_NO_FUTURE_USE` (`0` LLM calls); insufficient `ops` -> `DEFER_REVISION` (`0` paid discards).
    15. Dual-accounting & anti-leakage tests: `IndependentTrialLedger` replay dedup, `M13CreditLedger` 4-world attribution, `_PRIVATE` leak rejection, and atomic out-of-worktree archive mirroring (`~/.cache/ha_hegel_b2_bprr_2d_archive/`).
    16. **Zero-Regression Gate**: All frozen `test_m11_*` (`191/191`) + `test_m13_*` (`211/211`) pass with `pytest -W error`, `git diff` on frozen `m11_*`/`m13_*`/`docs/evidence/m13_m2d_*` is strictly `0` bytes.

### Milestone M1 — Zero-LLM Formal Theorem C Multi-Theorem Dependency Benchmark (`0` LLM Calls)
- **Objective**: Prove Formal Theorem C cleanly on **real Lean 4.15 + Mathlib 4.15 multi-module dependency graphs** BEFORE spending a single LLM token — measuring **BOTH kernel verification `ops` AND actual measured Lean 4 wall-clock seconds**!
- **Benchmark Suite (`m14_theorem_c_benchmark.py`)**:
  - Real Lean 4.15 + Mathlib 4.15 theory libraries at scales $M \in \{16, 32, 64\}$ certified theorems organized into `4–8` thematic modules (*Order/Lattice*, *Group/Homomorphism*, *Metric/Uniform Continuity*, *Ring/Finite Sums*), with overlapping shared definitions/lemmas and true declaration cones extracted strictly by `#bprrDeps`.
  - Multi-seed evolution streams (`12` independent seeds × `3` scales × `5` bounded kernel-op budgets $b \in \{2, 4, 8, 16, \infty\}$) injecting realistic mixes of:
    - *(i)* `Prop` proof-body refactors (same type+axioms),
    - *(ii)* shared `def` / lemma type-signature drifts (subset cone $\text{Cone}(d) \subsetneq \text{Module}(d)$),
    - *(iii)* shared conjectured-lemma kernel refutations (`quarantine`),
    - *(iv)* overlapping simultaneous multi-theorem deployment queries (high-value vs low-value theorems).
- **Strong Baseline Hierarchy (Anti-Strawman Guarantee — Direct Lesson from `Hegel-2D-Hybrid` M2c)**:
  1. `M0_unchecked_stale` — Never re-verifies after edits (measures soundness catastrophe: invalid certified deployments & stale utility loss).
  2. `M3_full_wipe` — Full library rebuild on every edit (measures `0%` unaffected retention & budget exhaustion).
  3. `F_01_inc_coarse` — **Module/file-level incremental invalidation** (exact formal model of standard `lake build` granularity!).
  4. `F_01_inc_decl_fifo` — Declaration-level Lean Meta invalidation (`#bprrDeps`) with FIFO queue, **without** `Prop`-irrelevance renewal or value/cost priority scheduling.
  5. `F_01_inc_decl_priority` — Declaration-level invalidation + value/cost priority scheduling, **without** `Prop`-irrelevance renewal (isolates exact contribution of kernel-sound renewal!).
  6. **`G_11_formal`** — Full `M13DependencyBlanket` + `IncrementalRecertificationIndex` priority queue + kernel-sound `Prop` proof-irrelevance renewal + negative-knowledge quarantine propagation.
- **M1 Exit Gate**:
  - `0` invalid certified deployments across ALL runs (`M0_unchecked_stale` excluded as unsound control); `100%` blanket-vs-full-Lean parity at $b = \infty$ (`72/72` ties in unlimited utility).
  - Strict Pareto dominance of `G_11_formal` over `M3_full_wipe`, `F_01_inc_coarse`, and `F_01_inc_decl_fifo` on **both verification `ops` AND actual measured Lean 4 wall-clock seconds** under bounded $b$, with clean additive separation of declaration-cone granularity (`F_01_inc_decl_fifo vs F_01_inc_coarse`), priority scheduling (`F_01_inc_decl_priority vs F_01_inc_decl_fifo`), and `Prop`-irrelevance renewal (`G_11_formal vs F_01_inc_decl_priority`).

### Milestone M2 — Controlled Live LLM Dev Qualification (`gpt-6.3-astra @ ultra` ONLY, Single Frozen Account)
*Locked until M0 + M1 pass Tier-1 Codex read-only audit (`P0 = 0`) and Tier-2 Web Pro review + `check-scale-safety -> record-scale-audit -> check-pre-experiment`.*

- **Track M2-A — External Vertical Micro-Kernel Validation (`DEV16` Untouched `ProofNet-v2 validation`, `<= 112` Physical Dispatches)**:
  - Uses the already-audited `16` provably untouched clean items from `ProofNet-v2 validation` `ordered[110:]` (`0` overlap with prior `135` items; verified in `01_gate1_incident_and_partial_closure.md §4`; pure-`Prop` vs `def` separated transparently).
  - **Symmetric Shared Turn-1 Prefix Design (`00d / 00s / 01v2` — Directly Addressing `BPRR_R6_Ruling.md`)**:
    - Every problem executes ONE shared Turn-1 LLM prompt allowing either positive proof or `lean-refute` (evaluated identically by inline `#bprrCheckPos` + `#bprrCheckRefute` + `ConclTag` `V`).
    - On Turn 2–4 (only if Turn 1 neither proved nor certified refutation):
      - `00d` (Direct prove-only continuation, no early stop on uncertified refute, receives neutral `"Refutation diagnostics unavailable"`),
      - `00s` (Symmetric early-stop control, identical refutation capability on Turn 1 + matched stopping rule, neutral feedback on Turns 2–4),
      - `01v2` (Full vertical feedback arm: receives scrubbed `<= 500`-char Lean refutation error or `"REFUTE_TIMEOUT"` from Turn $t-1$, fixing `runner.py:46-48`, plus EVSI stopping).
    - Cleanly isolates *(a)* early-stop savings (`00s vs 00d`) from *(b)* multi-turn Lean refutation diagnostic feedback (`01v2 vs 00s`), with forced-continuation counterfactual replays for every EVSI abstention!
- **Track M2-B — Live Coupled-Theory 2D Dev Pilot (`PROVE ↔ REFUTE ↔ REVISE_SPEC` + `M13DependencyBlanket`, `<= 120` Physical Dispatches)**:
  - `8` independent real-Mathlib 4.15 coupled mini-theories (`4–6` interdependent declarations each, modeled directly on real formalization failure classes observed in `ProofNet-v2`: missing boundedness, missing non-emptiness, strict vs weak inequality boundary, wrong algebraic modulus, vacuous hypothesis, plus clean true shared lemmas to measure `0` clean false revisions!).
  - Includes both active-downstream nodes (`remaining_downstream_use > 0`), terminal zero-future-use nodes (`DECLINE_NO_FUTURE_USE`), and tight-ops forks (`DEFER_REVISION`), with private held-out $\mathcal{W}^+$ positive-instance validation suites on every revisable spec.
  - **Four-World & Strong-Control Comparison** (computed with `compute_four_world_attribution`):
    - `F_00_prove_only` (horizontal off, vertical prove-only, no refutation/revision),
    - `H_10_blanket_prove` (horizontal `M13DependencyBlanket` on, vertical prove-only),
    - `F_01_vertical_coarse` (vertical `PROVE/REFUTE/REVISE_SPEC` on, flat module-level coarse rebuild — NO declaration blanket or quarantine pruning),
    - **`G_11_formal`** (full 2D: vertical bidirectional EVSI + atomic 5-layer `REVISE_SPEC` + horizontal `M13DependencyBlanket` quarantine & selective priority recertification).
  - **M2-B Diagnostic Exit Criteria**:
    - `0` hard safety violations (`0` invalid certified deployments, `0` anti-trivialization cheat passes, `0` paid revision discards, `0` clean false revisions, `0` leaks, `0` lost receipts).
    - Strict net payoff & cost advantage of `G_11_formal` over `F_00_prove_only` and `F_01_vertical_coarse`, positive downstream call/kernel savings from shared-lemma quarantine, and verified L1–L5 atomic repairs on broken shared specs!

### Milestone M3 — Pre-Registered Sealed Confirmation (PERMANENT `HOLD`)
- **Explicitly HELD** until M0, M1, M2-A, and M2-B achieve Tier-1 + Tier-2 dual sign-off AND explicit user budget approval.
- Will evaluate on permanently sealed `ProofNet-v2 test` (`N = 186`, pre-registered co-primary gates from `BPRR_R6_Ruling.md`: exact two-sided paired sign test `p <= 0.025` on false-theorem / overall cost efficiency + upper 95% Clopper–Pearson bound `< 5%` on proved-theorem regressions, i.e., `K <= 3/186`) + a fresh sealed coupled-theory confirmation suite (`0` overlap with M2-B).

---

## 6. Inherited Falsified-Route Memory & Forbidden Claims Guardrail

**Abandoned / Falsified Routes (DO NOT REPEAT)**:
1. `M1` lexical cross-task memory and `Human-Static` verbal doctrine trees (falsified in earlier `Hegel` phases).
2. `R` local Mathlib identifier repair on frontier provers (`0` net proved wins `10 vs 00` in `BPRR-v1` Stage A).
3. PutnamBench local `have` subgoal refutation (`Stage B-1` closed at `0/3` expansion gate).
4. Claiming graph indexing beats flat incremental baselines on single-query (`|E| = 0`) or coarse-only workloads (falsified in `Hegel-2D-Hybrid` M2a/M2d).
5. Using `gpt-6.2-astra` / `6.2 Astra` (permanently deprecated under mandatory `6.3 Astra` model floor) or storing live experimental receipts solely inside a gitignored `.worktrees/` path.

**Explicitly Forbidden Paper Claims**:
- Never upgrade the `103` historical `BPRR-v1` Stage A positive proofs to transitive-axiom-certified status (raw JSON ledgers were lost in the 2026-12-14 disk incident; historical Stage A remains exploratory context only).
- Never claim formal kernel refutation automatically localizes fault to natural-language problem vs formalization translation (distinguish formal falsity of Lean declaration from translation fidelity).
- Never claim `G_11_formal` graph advantage on single isolated theorems (`M2-A` isolates the Vertical Axis only; Horizontal Theorem C and 2D interaction are isolated strictly on `M1` and `M2-B`).

---

## 7. Six Concrete Questions Requested from Tier-2 (`6.3 Astra Pro` Max)

Please review this blueprint as a harsh Tier-S referee panel (NeurIPS / ICML / JAIR + Formal Methods / Lean 4 auditor) and respond strictly in **English** with concrete rulings on:

1. **Q1 — Flagship Scope & Paper Cohesion (Option I vs Option II)**:
   - Should we pursue **Option I (Unified 2D Flagship Paper)**: Track M2-A (`ProofNet-v2` external single-theorem vertical validation, $|E|=0$) + M1 (0-LLM Formal Theorem C on real Mathlib multi-module DAGs) + Track M2-B (Live 2D coupled-theory `PROVE ↔ REFUTE ↔ REVISE_SPEC` + `M13DependencyBlanket`), OR **Option II (Tighter Core Focus)** making M0 + M1 + M2-B (multi-theorem theory maintenance & atomic spec revision) the entire paper and dropping/deferring `ProofNet-v2` (or vice versa)? Specifically: does combining `ProofNet-v2` with multi-theorem DAG maintenance strengthen external validity or dilute the core contribution?
2. **Q2 — Hardening the 5-Layer Anti-Trivialization Contract (`REVISE_SPEC`)**:
   - Stress-test Layers L1–L5 adversarially: try to break them! Can a clever LLM still cheat `REVISE_SPEC` (e.g., overfitting to public statement structure, disjunctive/piecewise hacks, weakening a shared lemma just barely enough to pass held-out $\mathcal{W}^+$ while degenerating elsewhere, or exploiting `ConclTag` syntax boundaries)? What exact concrete strengthening (e.g., syntactic simplicity / MDL / edit-distance budget, non-triviality/generality check, or separating `REVISE_SPEC` into a tighter grammar) do you require BEFORE M0 implementation?
3. **Q3 — Formal Theorem C (`Prop` Proof-Irrelevance Renewal & Strong Baselines in M1)**:
   - Check the soundness of our **Formal Proof-Irrelevance Renewal** rule (`decl_kind == "theorem_prop"` & `type_digest` unchanged & `collectAxioms ⊆ standard` & `hasSorry == false` -> `delta_theta = 0.0`, `renewals_saved += 1`). Are there ANY Lean 4.15 edge cases where changing a `theorem : Prop` body CAN break a downstream declaration (e.g., `simp` / `@[simp]` attribute drift, `unfold`, universe-level inference, `instance` synthesis on `Prop` classes like `Nonempty`/`Decidable` wait — `Decidable` is in `Type`, `Nonempty` is in `Prop`, `Fact` is in `Prop`! What about `class` instances in `Prop`, `reducible` attributes, or `macro`/`elab` side effects)?
   - Are our 5 M1 baselines (`M0_unchecked_stale`, `M3_full_wipe`, `F_01_inc_coarse` [module/Lake], `F_01_inc_decl_fifo`, `F_01_inc_decl_priority`) genuinely fair and strong, or is there an even stronger flat baseline (e.g., content-addressed build cache / Lean 4 `olean` interface hashing) we MUST include so Theorem C cannot be accused of attacking a strawman?
4. **Q4 — Vertical EVSI Policy Calibration vs Simpler Stopping Baselines**:
   - In Lean 4 formal verification, does an explicit EVSI stopping / action-selection rule add genuine value over simpler strong baselines (`Fixed-Turn 00d`, `Symmetric Early-Stop 00s`, `Refute-First`, `Always-Revise-If-Future-Use`), or is EVSI estimation from small dev data (`DEV16` / `8` mini-theories) prone to calibration noise? What exact minimal, leak-free EVSI parameterization and ablations do you recommend?
5. **Q5 — Benchmark Authenticity for M1 & M2-B (Avoiding Synthetic Circularity)**:
   - How should we construct the M1 (`M ∈ {16, 32, 64}`) and M2-B (`8` dev + sealed confirmation) multi-theorem Lean 4.15 + Mathlib 4.15 dependency DAGs so referees CANNOT dismiss them as hand-crafted toy DAGs? For instance, should we extract real subgraphs directly from Mathlib 4.15 / Lean repositories (with controlled fault injection / version-drift replays) rather than writing synthetic mini-theories from scratch?
6. **Q6 — Go / Conditional-Go Gate to Start M0 Implementation**:
   - What exact concrete edits to this Blueprint & `workflow/ROADMAP.md` must be locked before we authorize `Codex gpt-6.3-astra @ ultra` to implement Milestone M0 (`BprrV2.lean` + `m14_*` + 16 deterministic Stage 0 controls, `0` LLM calls)?
