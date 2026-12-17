# Hegel-2D-Formal (`BPRR-2D`): Demand-Aware Bidirectional Verification, Dependency-Blanket Recertification, and Semantically Protected Specification Repair on `Hegel-2D-Hybrid`

**Document Role**: Architecture & Experimental Design Blueprint **v2.1** (M-Arch Documentation-Only Patch closing `D01–D06` after Turn-2 Delta Audit `R2_DELTA_AUDIT_GPT63_ASTRA_PRO.md`, **NOT** authorizing production M0 implementation or live LLM dispatches until Tier-2 `GO_M0` release)  
**Canonical Versioned Pair (Committed Jointly on Git)**:
- Blueprint: `Hegel Machine/docs/architecture/M14_BPRR_2D_HYBRID_BLUEPRINT.md` (v2.1)
- Roadmap: `Hegel Machine/docs/architecture/M14_BPRR_2D_ROADMAP.md` (v2.1, mirrored byte-for-byte to local operational hub `workflow/ROADMAP.md`, jointly hashed in `Hegel Machine/docs/architecture/M14_MARCH_MANIFEST.json`)

---

## 0. Immutable Provenance, Toolchain Pins, Frozen Inventory & Release Governance (`A01`)

### 0.1 Git & Historical Provenance
| Artifact | Branch / Tag | Exact Commit SHA | Policy |
|---|---|---|---|
| **Active Development Branch** | `feat/hegel-2d-bprr` | Branched cleanly from `21613ce22` | M-Arch docs only until `GO_M0` |
| **Frozen Parent Framework (`Hegel-2D-Hybrid`)** | `feat/hegel-2d-hybrid` | `21613ce2294f970935871f7c01635fc03a67e299` | **DO NOT MODIFY** (`0` bytes diff) |
| **Frozen Parent Experimental Revision** | `feat/hegel-2d-hybrid` | `9dd4abbd915fa5982e4fbc2d527686329323bbd0` | `code_stage_complete: true`; `Z1–Z3` erratum at `21613ce22` governs all parent citations |
| **Frozen Historical Pilot (`BPRR-v1`)** | `feat/bprr-hegel-v1` | `6c080c9cdf0d48017009ae45392e3b4ac2365520` | **DO NOT MODIFY** (exploratory reference only) |
| **Frozen Sibling Branches** | `exp/hegel-u4-perf-t2400`, `feat/hegel-rht-2d`, `feat/hegel-rht-2d-v3-c1` | `b65fbfdc6`, `bba0193a9`, `ffcf74e79` | **DO NOT MODIFY** |

### 0.2 Pinned Lean, Mathlib, Sandbox & Runtime Toolchain
Because the host default `elan` toolchain is `Lean 4.37.0`, every M14 verification process MUST explicitly bind the pinned `v4.15.0` binaries and preflight-verify all hashes before running a single check:

| Dependency | Exact Pin | Verified SHA-256 / Commit |
|---|---|---|
| **Lean Toolchain** | `leanprover/lean4:v4.15.0` (`Lean 4.15.0`, commit `11651562caae`, Release) | `bin/lean`: `eacf754d25ae86ea076882a34b9444f2485659d9df4266b821443b28ca95a215` |
| **Lake** | `Lake version 5.0.0-1165156` (bundled with `v4.15.0`) | `bin/lake`: `cbc8c15c933308a931dd3cdde188fd705130f4b4db9ef838e70e9d2e28e8a1b1` |
| **Upstream Mathlib `v4.15.0` Root** | `leanprover-community/mathlib4` tag `v4.15.0` (`9837ca9d65d9de6fad1ef4381750ca688774e608`) | `lakefile.lean`: `e6c5a4c24a07942e84a79bcd0734e2e3646530cdec742db6da9a0b283478d3a4`; `lake-manifest.json`: `a5a8845a34c95ee85698f3a1ede584f0c3c3bf7a18252359bcae640f8b493415` |
| **M14 Local Wrapper Project Root (`_m14_lean_env/`, outside Git)** | Inherited pinned Lean `v4.15.0` wrapper specification from `feat/bprr-hegel-v1 @ 6c080c9cd:ha_hegel_b2/lean_preflight.py:13-16` (Lake packages: `batteries, Qq, aesop, proofwidgets, importGraph, LeanSearchClient, plausible, mathlib`) | Wrapper `lean-toolchain`: `leanprover/lean4:v4.15.0`; wrapper `lakefile.toml`: `bb6c5966ef8d9d0c5b2ed277cb7a6e04d5ef801c14ad09e79b395ffcfcbe9b70`; wrapper `lake-manifest.json`: `93264ec89184627fe84fe051fc38f2ecf043feed64851b9bba715caf6213680e`. Upstream Mathlib files and local wrapper files are tracked and preflight-verified separately at G0 host execution! |
| **OS Sandbox** | `bubblewrap 0.6.1` (`/usr/bin/bwrap`, `--unshare-all --die-with-parent --new-session --cap-drop ALL --clearenv --remount-ro /`) | `/usr/bin/bwrap`: `bf6cf3d4456665f5d80c14eb79a76e0ce87b39a0883e614a161658b4ec33492c` |
| **Python / Pytest** | `Python 3.10.12`, `pytest 9.0.3` (WSL2 Ubuntu 22.04 x86_64) | Enforced with `PYTHONPATH=src:scripts` and `-W error` |

### 0.3 Strict Path Allowlist & Frozen-File Integrity Contract
- **Allowed New Paths on `feat/hegel-2d-bprr`**:
  - `Hegel Machine/src/hegel_machine/cognition/m14_*.py`
  - `Hegel Machine/src/hegel_machine/cognition/lean/BprrV2.lean`
  - `Hegel Machine/scripts/m14_*.py`
  - `Hegel Machine/tests/test_m14_*.py`
  - `Hegel Machine/docs/architecture/M14_*`
  - `Hegel Machine/docs/evidence/m14_*`
  - Gitignored local operational hub `workflow/` (never containing unmirrored primary evidence).
- **Frozen Path Inventory (Strictly `0` Bytes Modified, Verified by SHA-256 at G0 & G1)**:
  - All `18` frozen `m11_*.py`, `m12_*.py`, and `m13_*.py` cognition modules (`m11_4_theory_program_bridge.py` `8b2c6e3bb7470a1f`, `m11_benchmark_worlds.py` `3c0801392ed3c98b`, `m11_contracts.py` `eb3517db3e5ca1df`, `m11_dialectical_engine.py` `ca77cf2944611881`, `m11_live_llm_bridge.py` `ad8a93f24ecd3425`, `m11_os_isolation.py` `388e4365fb49f583`, `m11_revision_blanket.py` `20f91ee0e579a4b0`, `m11_theory_state.py` `a27a04c9bf88249f`, `m12_replay_kernel.py` `a87d90c3c7502a8a`, `m12_revision_policy.py` `774a841d94487c22`, `m13_calibration_graph.py` `c0c6122ccb7be4f7`, `m13_contracts.py` `dea016a4c5fa42eb`, `m13_credit.py` `78239e32cfc6f736`, `m13_hybrid_engine.py` `aaf82402a3d51c96`, `m13_investigation.py` `65bae3526060ed1f`, `m13_observation_design.py` `90ec5296d6d9f482`, `m13_policy_fit.py` `667f7330c698b964`, `m13_transport.py` `3539c57ebe62c2a8`), all frozen `tests/test_m11_*`, `tests/test_m12_*`, `tests/test_m13_*`, `tests/test_u4_*`, `tests/test_u5_*`, and all frozen `Hegel Machine/docs/evidence/m13_m2d_*` files.
- **Exact Frozen Test Selections (Mandatory at G0 with `-W error`, Reconciling Every Deselected/Skipped Item)**:
  1. **M2c + M2d Mandatory Selection (`211` tests)**:
     `PYTHONPATH=src:scripts python3 -m pytest -W error -q tests/test_m13_m2c_core_integrity.py tests/test_m13_m2d_qualification.py` (`67 + 144 = 211`, `0` skipped, `0` deselected).
  2. **Complete Frozen M13 Selection (`411` tests across all 10 `tests/test_m13_*.py` files)**:
     `PYTHONPATH=src:scripts python3 -m pytest -W error -q tests/test_m13_*.py` (`0` skipped, `0` deselected).
  3. **Public Frozen V1 Selection (`191` passed, `1` explicitly reconciled archival deselection — per `Hegel Machine/README.md:66-78`)**:
     `PYTHONPATH=src:scripts python3 -m pytest -W error -q tests/test_m11_core_theory_evolution.py tests/test_m11_os_isolation.py tests/test_m12_revision_policy.py tests/test_u4_core_contracts.py tests/test_u4_benchmark_worlds.py tests/test_u5_stage_ab_protocol_and_cpu.py tests/test_u5_stage_c_context_and_regex.py --deselect=tests/test_u5_stage_ab_protocol_and_cpu.py::test_u5_cohort_manifest_reconciles_frozen_live_ledgers` (exact reason for the single deselected test: requires full local pre-Stage-F raw-receipt archive outside Git).
- **Permanent Blind Holdout Seals (`0` Bytes Accessed)**:
  - `ProofNet-v2 test` (`N = 186`), `PutnamBench-lean4 test` (`N = 130`), `Hegel-2D-Hybrid` sealed seeds `201–208` & `301–308`, and future `M3` sealed coupled-theory families.
- **Execution Protocol, Zero-Dispatch Switch & Release Authority**:
  - **Scheme A ONLY**: Neon Harness + `Codex gpt-6.3-astra @ ultra` CLI for implementation & read-only audits; `6.3 Astra Pro` (Web max) for architecture & milestone rulings; ZERO `/swarm` workers of any model; ZERO `gpt-6.2-astra` / `6.2 Astra` usage anywhere.
  - **Hard Zero-Dispatch Switch**: `m14_journal.py` enforces `M14_ALLOW_LIVE_LLM=0` by default; during M0 and M1 any attempt to construct a live LLM client or issue an outbound experiment request raises `LiveDispatchDisabledError` immediately.
  - **Release Authority**:
    - `M-Arch -> M0 (0 live calls)`: Requires explicit Tier-2 `6.3 Astra Pro` (max) `GO_M0` ruling on this committed immutable pair (unlocks M0 ONLY).
    - `M0 -> M1 (0 live calls)`: Requires `G0` pass + Tier-1 Codex read-only audit (`P0 = 0`) + Neon verification.
    - `M1 -> M2-B (live pilot)`: Requires `G1` pass + Tier-1 Codex (`P0 = 0`) + Tier-2 `6.3 Astra Pro` (max) sign-off + scale-safety tri-audit (`check-scale-safety -> record-scale-audit -> check-pre-experiment`) + explicit user budget authorization.
    - `M2-B -> M3 (confirmation)`: Requires a brand-new preregistered M3 protocol + dual sign-off + explicit user budget & unsealing authorization.

---

## 1. Strategic Positioning, Option II Scope & Primary Falsifiable Estimand (`A02`)

### 1.1 Broad Two-Dimensional Research Vision on the `Hegel-2D-Hybrid` Skeleton
`Hegel-2D-Hybrid` (`21613ce22 / 9dd4abbd9`) established a domain-general two-dimensional epistemic framework for maintaining linked *observation, decoding, and decision contracts* under revisable evidence and bounded verification — explicitly characterizing five theoretical and empirical boundaries (`m2d_closure_erratum.md §4`), including comparator sensitivity between graph and flat margin renewal on quadratic control (`46.7%` fewer charged ops vs coarse alongside `4.51×` wall-time overhead and flat-FIFO competitiveness), `164/164` single-diagnostic abstentions (of which `120/164` had no remaining direct visit), `17/17` guarded live revisions (`11` improving suffix utility, `6` tying, `0` degrading; `0/17` passing `exact_reversal_installed`), `0` recorded in-interval disagreements across `66,094` certified deployments, and an LLM proposal break-even tariff of $p^* \approx 0.12866$ against zero-cost quadratic ridge.

**`Hegel-2D-Formal (BPRR-2D)`** fleshes out that exact two-dimensional `Hegel-2D-Hybrid` skeleton in **formal mathematical reasoning over living Lean 4 / Mathlib theorem graphs** — addressing a genuinely broad AI + formal-verification problem rather than a narrow compiler tool:
1. **Bidirectional Knowledge Evolution Over Living Formal Graphs**: Mathematical theories do not only grow monotonically upward from axioms. Positive certified proofs and reusable derivations grow upward from verified definitions and lemmas (`PROVE` / certified support routes), while kernel-certified refutations (`REFUTE ¬P`), premise-vacuity diagnoses (`AUDIT_V`), and route quarantines propagate backward/downward across dependencies — isolating broken routes, preventing futile proof effort, and constraining specification repairs to exclude kernel counterexamples ($\neg H'(w^-)$) without eroding independently specified mathematical domains ($D$).
2. **Executable Alignment with Authoritative Human Formal Knowledge**: Rather than verbal "philosophical doctrine" prompts (falsified in earlier `Human-Static` / `M1` experiments), newly synthesized proofs and specification repairs are aligned directly against an authoritative, pinned human mathematical library (**Mathlib `v4.15.0`** dependency graphs and frozen domain contracts $D$).
3. **Demand-Driven Priced Verification & Repair Economics**: Drawing jointly on `Hegel-2D-Hybrid`'s bounded-verification accounting and priced information-acquisition stopping discipline, downstream mathematical demand over shared dependencies governs *which* obligations to investigate, *when* to abstain/decline before dispatch (when remaining demand is zero, worst-case bounded verification cannot fit in budget, or expected net gain is non-positive), *how* to selectively recertify affected routes under bounded compute without unsafe stale publication, and *when* a semantically protected specification repair restores original frozen downstream obligations.

### 1.2 Option II Adoption & Study Structure
We explicitly adopt **Option II**, concentrating the entire flagship study on **budgeted maintenance of evolving formal theories through dependency-aware verification and semantically protected specification repair**:

| Milestone | Scientific Role | Status in Flagship Paper |
|---|---|---|
| **M0** | Formal soundness, K/S/B separation, semantic acceptance, M14 adapters & transactional restart correctness | Mandatory foundation (`0` LLM calls) |
| **M1** | Deterministic recertification & caching under evolving Mathlib `v4.15.0` dependencies (real Lake + Flat-CAS + indexed/lazy/exact controls) | Core contribution (`0` LLM calls) |
| **M2-B** | Coupled bidirectional investigation, guarded specification repair, and original downstream obligation restoration (5 live arms + zero-LLM enumerator) | Core contribution (feasibility & safety dev pilot) |
| **M2-A** | Single isolated theorem (`|E| = 0`) `ProofNet-v2` bidirectional verification | **DEFERRED & UNLINKED** from main paper confirmation path (optional future appendix/follow-up with separate gates) |
| **M3** | Fresh independent coupled-theory confirmation | **PERMANENT `HOLD`** pending M0–M2-B dual sign-off & new preregistered protocol |

### 1.3 Primary Research Question & Exact Formal Estimand
> **Primary Research Question**: *Can information about downstream mathematical demand over shared dependencies improve the allocation of limited verification and repair resources so that more original, independently specified mathematical obligations are restored on time within budget?*

- **Formal Estimand Definition**:
  - Fix a stream of externally valued queries $\mathcal{Q} = \{q_1, \dots, q_n\}$, each with a unique immutable `query_id`, release time $t_{\mathrm{rel}}(q)$, deadline $t_{\mathrm{ddl}}(q)$, positive reward $v_q > 0$, target contract, verification/proposal budgets, and permissible repair actions.
  - Each `query_id` pays $v_q$ **at most once**, if and only if a current, contract-valid answer is published within its explicit delivery window:
    $$t_{\mathrm{rel}}(q) \le t_{\mathrm{delivery}}(q) \le t_{\mathrm{ddl}}(q).$$
    Recurring service assigns distinct `query_id`s to distinct scheduled occurrences.
  - **Zero Intrinsic Reward for Internal Work**: Proving an unqueried helper lemma, installing a specification repair, or abstaining earns **$0$** direct utility. A refutation earns utility *only* if answering that exact yes/no proposition was an externally declared task. **A proof of a revised/replacement theorem NEVER counts as a proof of its refuted predecessor.**
  - Let $U$ denote total delivered external utility, $C$ the realized primary tariff (`c_llm N_LLM + c_lean N_lean`, with token tariff $C_{\mathrm{tok}}$ and end-to-end wall-clock reported separately), and $G = U - C$.
  - **Primary Decisive Contrast**: Paired $\Delta U$ at a fixed budget (reporting $\Delta G$, $C$, wall-clock, and safety metrics alongside) between **`G_11_formal`** and **`G_11_demand_blind`** (an otherwise identical controller with the exact same safe cache, action set, outcome probabilities $p_a$, repair grammar, mandatory checks, tariffs, worst-case reservation rules, zero-future-use veto, and scheduler, **except that for selection each locally successful eligible repair receives a fixed preregistered constant proxy value $V_{\mathrm{local}} > 0$ independent of downstream fan-out, individual query rewards, deadlines, and demand multiplicity**; actual evaluation scores BOTH controllers under the identical external utility function $U$).
  - **Strict Falsifiability Rule**: If `G_11_demand_blind` ties or beats `G_11_formal`, we **explicitly relinquish** the claim that two-dimensional demand coupling improves investigation/repair decisions (even if both controllers beat full rebuilding); if only systems/caching speed survives in M1, we narrow the paper honestly to the measured systems result.

### 1.4 Novelty Boundaries, Claim Downgrades & Explicit Exclusions
- **Honest Prior-Art Positioning**: Repository-scale proof engineering under real library changes and semantic contracts is studied in *APE-Bench* (Xin et al., ICML 2026); counterexample-guided missing-hypothesis synthesis via theory exploration/subsumption is studied in *DrLA* (2023); vacuity, certified counterexamples, and benchmark specification defects in Lean are documented in *Faults in Our Formal Benchmarking* (2026). Our specific novelty target is **economically accountable allocation of bounded verification and semantically protected repair effort across competing, jointly dependent formal obligations**.
- **Explicitly Removed / Forbidden Claims**:
  - ❌ **NO** claim of "structural LLM indispensability" (tested explicitly against a zero-LLM deterministic guard enumerator `NoLLM_Enum` in M2-B!).
  - ❌ **NO** claim of universal decidability, fixed `10^4×` wall-clock advantage, or guaranteed Theorem C / greedy Pareto dominance (all timing and policy comparisons are empirical hypotheses!).
  - ❌ **NO** claim that 8 M2-B development families establish deployment-level reliability (`0/8` failures yields an exact one-sided 95% upper bound of `31.23%`).
  - ❌ **NO** retroactive upgrade of historical `BPRR-v1` Stage A `103` positive proofs (their gitignored raw JSON receipts were permanently lost in the 2026-12-14 host disk incident; Stage A remains exploratory context only).
  - ❌ **NO** isolated `ProofNet-v2` confirmation claims attached to this study.

---

## 2. Formal Trust Model, State Machine & Trusted Replay Boundary (`A03`)

### 2.1 Four Explicitly Separated Epistemic Objects
Never conflate an unverified conjecture, a refuted candidate, a certified kernel term, and a client dependency route:

1. **`CertifiedArtifact`**: Immutable, content-addressed record binding `(world_id, decl_name, decl_version, decl_kind, expected_type_digest, level_params, dependency_roots, trust_policy_id, checked_term_digest, transitive_axioms)`. Produced **solely** by clean-environment checked kernel replay (`§2.4`).
2. **`CandidateStatement`**: A conjectured or mutated declaration with **zero proof authority**. A refuted or unproved candidate is **NEVER** installed as an `axiom`, `sorry`, or stale original to force a broken DAG to compile.
3. **`ClientRoute`**: An explicit alternative support set linking an externally valued goal $q$ to a specific set of `CertifiedArtifact` versions (or a planned obligation edge retained purely as a work obligation, NEVER as proof evidence). Distinct derivations of the same goal $q$ are distinct `ClientRoute`s so quarantining one broken shared lemma preserves any independent valid route.
4. **`RefutationRecord`**: Immutable record of a kernel-certified proof of $\neg P$ bound to `(world_id, decl_version, target_digest, level_scope, witness_if_any)`. Creating a repaired specification version $v'$ creates a distinct `decl_version`; the `RefutationRecord` on $v$ is preserved permanently and $v'$ NEVER satisfies an obligation asking to prove $v$.

### 2.2 Three-Way Premise Status & Separate Data-Definition Audit
Replace binary `PREMISE_VACUOUS / NOT_VACUOUS` with a **strict three-way kernel status**:
- **`VACUOUS_CERT`**: Clean kernel proof deriving `False` from the manifest-frozen premise prefix (inspected before unfolding `ConclTag`).
- **`INHABITED_CERT`**: **Positive kernel witness** constructively inhabiting the dependent premise telescope (plus designated family-level coverage $\forall a, B(a) \to \exists x, H'(a,x)$ with witnessed $B$ where specified in the task manifest).
- **`UNKNOWN` (Fail-Closed Blocker)**: Any timeout, failed contradiction search without a positive inhabitant witness, unsupported syntax, or ambiguous boundary. Failure to derive `False` NEVER emits `INHABITED_CERT` and NEVER authorizes admission.
- **Data vs Proposition Separation**: Never equate `isProp ci.type` with a `theorem` constructor (`theorem t : P`, `def p : P`, and `def P : Prop` are distinguished explicitly via `ConstantInfo` constructor + `isProp`). A data definition (`def_data`) may receive a telescope inhabitance/vacuity audit, recorded separately from proposition counts and excluded from `¬P` whole-theorem refutation (`unsupported_non_prop`).

### 2.3 Manifest-Frozen `ConclTag` Boundary Governance
Because `True → ConclTag (False → False)` and `True → False → ConclTag False` erase to definitionally equal propositions after unfolding `ConclTag` while having opposite premise inhabitance, whole-expression `isDefEq` cannot certify the boundary. Therefore:
1. The intended premise-prefix vs conclusion boundary is authored **once** in the immutable task manifest (outside proposer control).
2. `BprrV2.lean` inspects the elaborated AST **strictly before unfolding `BprrV2.ConclTag`**, rejecting any duplicate, nested, missing, or forged `ConclTag` tokens (`unknown_scope`, fail-closed).
3. Prefix binders/hypotheses and inner conclusion are transported and checked **separately** for exact match against the frozen manifest target.

### 2.4 Universe Policy, Contradiction Scope & Clean-Environment Trusted Replay
- **Universe Level Policy**: Canonicalize bound variable names while preserving exact universe-level arity, parameter positions, all level instantiations, binder kinds (`explicit / implicit / instance / strictImplicit`), and dependencies. Any `.zero`-level specialization (as in historical `BprrScope.lean:45-89`) is explicitly tagged `level_scope = "specialized_zero"` (sufficient to refute a universally level-polymorphic claim at level 0, NOT a polymorphic negation, and excluded from full-scope polymorphic credit). Reject level merges or silently injected extra assumptions.
- **Same-Target Contradiction Emergency Halt (`SoundnessContradictionError`)**: If a clean checked proof of $P$ and a clean checked proof of $\neg P$ ever coexist at a common universe instance within compatible worlds (same exact proposition type & compatible dependency definitions — never confusing a reused name across distinct mutated definitions!), halt immediately and quarantine the run.
- **Trusted Replay Boundary (No Circular `#print axioms` Reliance)**:
  - In Lean v4.15.0, `#print axioms` directly invokes `collectAxioms` (`Print.lean:155-165`), so matching their outputs checks serialization only.
  - Every accepted artifact (positive proof, refutation, inhabitance witness, domain-equivalence proof, and every client adapter) MUST pass **independent clean-environment checked replay** inside a fresh `bwrap` process (`lean_box` isolation, no network, read-only pinned toolchain + pinned trusted imports, no untrusted proposer commands):
    1. Expected target expressions are constructed by trusted code outside the proposer.
    2. Checked kernel insertion verifies the closed term against exact expected type, universe vector, and pinned imports, with zero open `FVar`s, `MVar`s, or `sorry` (synthetic or non-synthetic).
    3. Transitive axiom closure is verified $\subseteq \{\texttt{propext}, \texttt{Classical.choice}, \texttt{Quot.sound}\}$.
    4. Because Lean v4.15.0 `Environment.replay` (`Replay.lean:152-171`) skips `unsafe` and `partial` constants, our trusted replayer explicitly enumerates and **rejects** any `unsafe`, `partial`, `opaque` escape, foreign `axiom`, `native_decide` / `Lean.ofReduceBool` / `Lean.trustCompiler`, metaprogramming escape, or stale artifact, asserting `100%` replay coverage over all newly added declarations! Printed logs are recorded as diagnostic evidence only, NEVER as proof authority.

---

## 3. K / S / B Promises, Conservative Invalidation, Independent Oracle & M14 Adapters (`A04` & `A06`)

### 3.1 Rejection of Unconditional Proof-Body Renewal & K / S / B Separation
Per Lean v4.15.0 kernel source (`declaration.h:463-484`, `type_checker.cpp:506-545, 652-692, 846-855`, `inductive.h:60-100`, `inductive.cpp:476-571`, `SimpTheorems.lean:129-162`), `constant_info::has_value()` includes `theorem` declarations, kernel delta reduction can unfold theorem bodies, eliminators from `And` into data (`Nat`) lack zero-field K-reduction so algorithmic conversion of a stored proof term can depend on a theorem's body, and `@[simp]`'s `isRflTheorem` directly inspects `info.value`.

**Mandatory Architectural Changes**:
1. **Unconditional `delta_theta = 0` proof-body renewal is DISABLED in M0 and M1.** (The exact `And.rec` Version A vs Version B kernel regression is a mandatory G0 fixture in `§6.1`.)
2. **Three Distinct Formal Promises** are separated cleanly throughout code, manifests, and evaluation:

| Promise | Object & Reference Judgment | Fail-Closed Rule | Benchmark Role |
|---|---|---|---|
| **K · Kernel Artifact Validity** | Exact stored type and closed proof term check under the current clean trusted kernel environment (exact universe vector, imports & standard axioms). | Replay affected terms; invalidate unknown or changed dependencies; a *different* proof found on rebuild NEVER validates a stale stored term. | **Primary M1 bounded-recertification promise** |
| **S · Source Reproducibility** | Unchanged client source code re-elaborates cleanly under current imports & elaborator state to the exact authorized target. | Re-elaborate from first potentially affected command or rebuild module + importers whenever environmental influence is unknown; surviving K-term never implies S. | Reported separately (required for any source-reproducibility claim) |
| **B · Build Product Validity** | Current deployable module/library builds cleanly under pinned Lake toolchain, options, and traces. | Measure real pinned `lake build`; serving an independent K-checked theorem with a self-contained closure is a distinct service (never advertise a broken module as built). | Measured via actual cold & warm Lake in M1 |

### 3.2 Complete Dependency Extraction & Conservative Invalidation Rules
- **Separate Edge & Digest Channels**: `#bprrDeps` (in `BprrV2.lean`) extracts and stores **separately**:
  1. `type_edges` (`Expr.getUsedConstants` / projection-aware fold over `ci.type`),
  2. `value_edges` (covering `def`/`theorem` values, `opaque`, constructors, recursors, projections, generated auxiliary equations, and mutual/inductive blocks grouped as inseparable units),
  3. `env_fingerprint` (pinned external workspace-boundary dependencies, imports, compiler options, `@[simp]`/`isRflTheorem` metadata, typeclass instance tables & priorities including `Nonempty`/`Fact`, `Decidable` data instances, reducibility/`unfold` equations, coercions, notation, macros, elaborators),
  4. separate `type_digest`, `body_digest`, and `env_digest` (a data-body edit can leave `type_digest` unchanged yet STILL invalidates!).
- **Old + Prospective Union & History Sensitivity**: When any edit occurs (including a proof switching from helper `a` to helper `b` without changing type or axioms), compute impact over the **union of old and prospective graphs**, refresh both forward and reverse dependency indexes, invalidate all affected descendants and stale queue entries, and **fall back conservatively** to suffix or module-level re-elaboration whenever an untracked environmental effect (macros, attributes, instance priority changes, imports, deletions, renames) occurs.
- **Safe Reuse Condition**: Reuse an identical artifact ONLY when the complete dependency contract matches verbatim (toolchain, trusted imports, options, trust policy, authorized target, and complete relevant dependency state including body-sensitive inputs). Any future abstract-client (`∀ p : P, Q p`) optimization is strictly deferred outside M0/M1.

### 3.3 Independent Publication Oracle & Epoch Safety Invariant
- **Independent Publication Oracle (`m14_oracle.py`)**:
  - Define $A_b$ strictly over **active published artifacts** (keeping pending and rejected records in a separate audit ledger). At every version transition and budget prefix $b$, freeze the **actual published manifest** $A_b$ (every active emitted certificate ID, target digest, status, scope, version, and active route) BEFORE invoking the oracle.
  - The oracle reconstructs the authorized environment strictly from clean base + edit log (ZERO shared caches, queues, revocation masks, or M13/M14 policy states) and computes the exact reference set $R_K$ (with separate fresh rebuilds for $R_S$ and $R_B$).
  - **Hard Safety & Completeness Conditions**: $A_b \subseteq R_K$ at every budget $b$ (`0` unsafe publications — legitimate finite-budget omissions are permitted under $A_b \subseteq R_K$), and at $b = \infty$ on identical admissible pools, **exact manifest equality** $A_\infty = R_K$ (matching statuses, reasons, targets, scopes, and certificate IDs — not just name sets!).
  - Oracle costs/timings are isolated completely and NEVER fed back into any controller.
- **Epoch Publication Safety Invariant (Replacing Unsound "Formal Theorem C")**:
  - *Invariant*: At every committed epoch $e$, every published active query answer is supported by a route whose entire transitive closure consists of clean-replay accepted artifacts valid in epoch $e$.
  - *Proof Structure (Tested Directly by G0 Fault Injections)*: Induction from clean checked base snapshot; for $e \to e+1$, compute union of old and prospective impact sets, revoke stale eligibility BEFORE exposing any modified declaration, check dependencies in topological order, reject any late validation whose parent epoch moved, retain prior cuts on failed proposals, and publish via one atomic root pointer swap.
- **Conditional Feasible-Set Inclusion Proposition (Replacing "Strict Dominance Theorem C")**:
  - Under independent unit-cost checks with nonnegative weights, identical delivered outputs, and zero extra bookkeeping overhead, if a safe policy retains a strict superset of artifacts retained by a coarse policy, its **optimal** attainable utility is weakly larger at every budget $b$ (by emulating the coarse schedule and skipping redundant checks).
  - **Explicit Greedy Non-Optimality Disclosure**: Greedy priority `eligibility_gain / revalidation_cost` has NO general optimality guarantee under precedence constraints (2-op counterexample: checking prerequisite `A` unlocks `B` worth `100`, while independent `C` and `D` are each worth `60`; crediting `A` with `100` chooses `A, B = 100` whereas `C, D = 120`!). Wall-clock advantage and greedy policy superiority are therefore strictly **empirical hypotheses** tested in M1.

### 3.4 Explicit `m14_*` Adapters Over Frozen `m13_*` & Crash-Safe Publication (`A06`)
Frozen `m11_*`/`m12_*`/`m13_*` remain **0 bytes modified**. Every reproduced integration gap from our pre-M0 audit is closed by an explicit `m14_*` adapter:

| Frozen `m13_*` Behavior (Reproduced Pre-M0) | Explicit `m14_*` Adapter Responsibility |
|---|---|
| `M13DependencyBlanket.quarantine(d)` empties `live_dependents(d)`, erasing demand; internal `verify_blanket_parity_with_full_reverify` can return `True` with `0` verifier calls; merging alternative routes into one obligation revokes valid routes. | **`m14_demand_store.py` & `m14_formal_blanket.py`**: Store immutable external demand & client-use schedules **completely independently** of blanket eligibility so quarantine never destroys repair demand. Register distinct proof routes as distinct route IDs. Use `M13DependencyBlanket` strictly as an internal eligibility index and audit published manifests exclusively via independent `m14_oracle.py`. |
| `IncrementalRecertificationIndex` raises `ValueError: Insufficient robust decision margin` on Boolean `True` revalidation, raises `ValueError: Changed dependencies require fresh registration` on edge churn, and fails `deepcopy` (`cannot pickle 'mappingproxy'`). | **`m14_index_adapter.py`**: Never return scalar booleans to `drain_priority_queue` (always construct full fresh `DecisionMarginCertificate` for unchanged edges). NEVER `deepcopy` a populated index: stage immutable typed records and deterministically reconstruct the index on dependency-set changes, versioning/tombstoning obsolete entries, rejecting outdated queue heads, and metering failed checks. |
| `Hegel2DHybridEngine.apply_proposal_transaction` stages only its own fields, not M14 files, external index, receipts, or Lean state. | **`m14_tx_manager.py`**: Stage immutable M14 state snapshots & validated artifacts separately; switch readers atomically via one authoritative committed root; reject late validation against an obsolete parent epoch; preserve real incumbent cuts while suppressing speculative cuts against unrelated versions; always retain spent costs. |
| `m13_contracts._PRIVATE` blocklist misses unlisted private keys (`private_witnesses`, `message`); `IndependentTrialLedger` accepts an orphan `replay_ancestry`. | **`m14_privacy_ledger.py`**: Enforce a strict **public-field allowlist** on all proposer/policy inputs; enforce `replay_ancestry` existence, acyclicity, immutable content digests, event identity, and physical-call vs independent-unit reconciliation. |
| `M13CreditLedger` substitutes token pricing for call pricing; M2d synchronous `reserve_admission(max_ops=2)` was tailored to 2-op numerical control. | **`m14_admission.py`**: Lock ONE primary tariff (`C = c_llm N_LLM + c_lean N_lean`; report `C_tok` and wall-clock separately). Reserve **worst-case bounded validation work** across every required check & adapter plus call, token, and wall-clock caps BEFORE dispatch. Track 7 mutually exclusive statuses (`DECLINED_PRE_DISPATCH`, `DEFERRED_BUDGET`, `ATTEMPTED`, `REJECTED_WITH_EVIDENCE`, `ADMITTED`, `INSTALLED`, `UNRESOLVED`), enforcing `0` **preventable unvalidated spend** while transparently charging & reporting valid paid mathematical rejections! |

- **Single-Writer Crash-Safe Journaling & Failure-Model Disclosure (`m14_journal.py`)**:
  - Two unsynchronized filesystem writes do NOT create a common commit point. `m14_journal.py` uses a single-writer append-only journal with immutable `event_id`, content SHA-256 digests, `parent_epoch`, and `fsync` on both files and parent directories:
    1. Persist & `fsync` the `.reserved` record + required mirror acknowledgment **before** any external dispatch;
    2. **Every physical attempt, including rejected, failed, and timed-out attempts, MUST durably record its terminal outcome, evidence digest, and realized cost in BOTH journal locations (primary and mirror, `fsync` on files and parent directories) BEFORE finalization**;
    3. For accepted commits, persist & `fsync` the validated artifact bundle + mirror acknowledgment **before** executing one atomic `os.replace` + directory `fsync` on the authoritative committed root manifest (also mirrored atomically with `fsync`).
  - **Surviving-Archive Recovery Rule**: The surviving archive MUST identify the authoritative committed epoch and explicitly distinguish **`COMMITTED`**, **`ABORTED`** (including paid rejections/failures/timeouts), and **`UNRESOLVED`** transactions. On restart, reconcile primary and mirror by sequence & SHA-256 digest; **block fail-closed on any conflict**; **ambiguous completion blocks redispatch until explicit reconciliation** (following `m13_m2d_journal.py:582-611`).
  - **Failure-Model Disclosure**: The same-host mirror (`~/.cache/ha_hegel_b2_bprr_2d_archive/<run_id>/`) protects against **worktree deletion only** — NOT full host-disk failure (no external off-host backup is claimed or authorized here).

---

## 4. Hardened Semantic Acceptance Contract for `REVISE_SPEC` (`A05`)

To defeat the real Mathlib 4.15 counterexample identified in pre-M0 review (`Nat.not_prime_of_dvd_of_ne`: deleting `m ≠ 1` and proposing `m ≠ 1 ∧ n ≠ 0` passed old L1–L5 across all 3 clients while silently dropping `63/216 = 29.17%` of valid pairs with `n = 0` in `{0..64}²`!), we replace the original L1–L5 gate with the following **strict semantic acceptance contract**:

### 4.1 Scope Exclusion (No Vacuous-Premise Strengthening)
- If premises $H$ are inconsistent (`VACUOUS_CERT`), then $H \land g$ remains inconsistent for every guard $g$. Therefore **`PREMISE_VACUOUS` is strictly audit-only** in M14 and NEVER routed into conjunctive strengthening.
- Wrong conclusions, modulus/target-type changes, data definitions, and premise deletions are explicitly routed outside M14's conjunctive missing-premise repair path.
- A repair is labeled **counterexample-driven** ONLY when the proposer actually received a legitimate concrete counterexample witness.

### 4.2 Formal Semantic Acceptance Predicate
Write a faulty conjecture over its trusted frozen telescope $x$ as $P = \forall x, H(x) \to C(x)$, with an independently frozen intended domain $D(x)$ (derived from the clean pre-mutation contract on controlled missing-premise tasks and kept strictly outside the proposer). Conjunctive strengthening permits ONLY $H'(x) = H(x) \land g(x)$.

1. **Controlled Missing-Premise Recovery (Exact-Recovery Credit)** requires Lean-certified:
   $$\forall x,\ H'(x) \leftrightarrow D(x) \qquad\text{AND}\qquad \forall x,\ H'(x) \to C(x)$$
   (discharged by the trusted evaluator via a pre-certified finite guard table or bounded proof procedure; failure to establish equivalence withholds exact-recovery credit!).
2. **Genuinely Underspecified Tasks (Envelope Credit)** require a preregistered admissible envelope $D_{\mathrm{req}}(x) \Rightarrow H'(x) \Rightarrow D_{\mathrm{allow}}(x)$ with $D_{\mathrm{allow}} \Rightarrow H$ (claiming envelope preservation only).
3. **Sampled-Only Fallback (Non-Installable Under Mandatory L4)**: Where neither equivalence nor an admissible envelope is certified, the candidate remains strictly **non-installable** under mandatory L4 (it MUST NOT commit to the live theory graph; report strictly as diagnostic *sampled preservation* and withhold semantic-recovery credit).

### 4.3 Hardened Five-Layer Gate Inside Atomic `m14_tx_manager`
| Layer | Closed Attack Surface | Mandatory Deterministic Enforcement |
|---|---|---|
| **L1 · Trusted Target & Typed Guard Grammar** | Adding conclusion as premise, aliasing it, shadowing variables, mutating implicit instances, shifting `ConclTag`, short circular edits. | Trusted code constructs the exact telescope, frozen boundary, old hypotheses, conclusion, and environment. Proposals select ONLY a typed guard ID and existing-variable arguments from a preregistered domain vocabulary (default `1` atom; any permitted conjunction explicitly enumerated). Ban arbitrary Lean prefixes, fresh binders, helpers, quotation, `cases`, disjunctions, unapproved literals, target predicates, and hidden equivalents behind aliases. Verify elaborated scope after binder transport. MDL/size is tie-breaker ONLY (never proves intent!). |
| **L2 · Positive Non-Vacuity & Family Coverage** | Inconsistent premises where contradiction search times out; one inhabited slice masking an empty family. | Require `INHABITED_CERT` (kernel witness of dependent premise telescope) + designated family-level coverage ($\forall a, B(a) \to \exists x, H'(a,x)$ with witnessed $B$) where declared. `VACUOUS_CERT` and `UNKNOWN` block admission. Contradiction + inhabitant on the same telescope triggers hard halt. |
| **L3 · Clean-Environment Replay & Provenance** | Proving an altered target, level specialization, stale reuse, transitive `sorry`, `unsafe`/`partial`, forged stdout text. | Independent target construction + clean `bwrap` checked replay of final closed terms AND every client adapter under pinned imports, exact type/levels, standard axioms only, zero `unsafe`/`partial`/foreign axioms. |
| **L4 · Domain Relation & One-Shot Private Evaluation** | Missing untested families (`n = 0` loss); adaptive leakage from repeated accept/reject responses. | Certify $\forall x, H'(x) \leftrightarrow D(x)$ (or envelope) + boundary, rare-case, and family-stratified private positive checks + verified negative checks ($H(w^-) \land \neg C(w^-)$ and $\neg H'(w^-)$ for concrete witnesses). **One-Shot Frozen Submission**: proposer locks ONE final candidate from public evidence before private checks execute with ZERO feedback to proposer; if a subsequent live step must observe pass/fail admission, classify that check explicitly as operational admission and hold a separate untouched final evaluation suite! |
| **L5 · Frozen Mandatory Clients & Genuine Use Sites** | Cherry-picking easy clients, bypassing the lemma, or inserting decorative unused references. | Freeze ALL critical downstream clients, original goals, exact use sites, allowed adapter holes (supplying ONLY new premise arguments at fixed call sites), and cost caps BEFORE proposing. Recheck EVERY critical client. Run a disabled-route control and record alternate derivations separately (so unused dependencies get zero credit!). Keep all other affected routes ineligible until recertified. |

---

## 5. Leak-Free Vertical Decision Policy & M2-B Experimental Design (`A09`)

### 5.1 Transparent Zero-Fit Controller (Retaining EVSI as a Secondary Falsifiable Hypothesis)
We demote EVSI from an assumed headline theorem to a secondary falsifiable hypothesis and freeze a **transparent, zero-fit economic controller** for M0 and M2-B:
- For every legal optional action $a$ whose full worst-case bounded resource reservation fits (`m14_admission.py`), score:
  $$S_a = p_a \Delta U_a^+ + (1 - p_a)\Delta U_a^- - \mathbb{E}[C_a], \qquad S_{\mathrm{stop}} = 0,$$
  where $\Delta U_a^+, \Delta U_a^-$ are measured strictly relative to stopping (or best fixed free fallback), $\mathbb{E}[C_a]$ includes contingent follow-up checks, failed attempts, timeouts, and opportunity costs consistently, and **mandatory soundness/safety checks stay strictly outside economic discretion**. (For pure information actions, net EVSI $\mathbb{E}_Y[V(s,Y)] - V(s) - \mathbb{E}[C_a]$ is reported distinctly from state-changing repair heuristics!)
- **Strict Zero-Fit Calibration Policy & Exact Break-Even Formula**:
  - **ZERO parameter fitting on the 8 M2-B theories (or DEV16).**
  - Without disjoint calibration families, use declared heuristic $p_a = 0.5$ with preregistered sensitivity at $p_a \in \{0.25, 0.75\}$ and general break-even probability (for fixed expected cost $\bar{C}_a = \mathbb{E}[C_a]$ whenever $\Delta U_a^+ > \Delta U_a^-$):
    $$p_a^* = \frac{\bar{C}_a - \Delta U_a^-}{\Delta U_a^+ - \Delta U_a^-}$$
    (noting $\bar{C}_a / \Delta U_a^+$ is strictly the special case $\Delta U_a^- = 0$; NEVER selecting the best sensitivity grid point post hoc!).
  - Calibrated probabilities are permitted ONLY if frozen from disjoint public development families via $(s_a + 1)/(n_a + 2)$ (`Beta(1,1)` prior on first opportunities; deterministic solver outcomes NEVER calibrate live LLM probabilities; ZERO online cross-family updates).
- **Executable Specification of `G_11_demand_blind` (Preventing Degenerate Abstention)**:
  - Because internal repairs carry zero direct external utility, simply zeroing out downstream demand would make a demand-blind controller abstain trivially. Therefore, `G_11_demand_blind` uses the exact same legal actions, outcome probabilities $p_a$, tariffs, worst-case reservation rules, mandatory zero-future-use veto (`remaining_demand == 0` -> `DECLINED_PRE_DISPATCH`), and safety constraints as `G_11_formal`, **except that for selection ONLY, each locally successful eligible repair is scored with a fixed preregistered constant proxy value $V_{\mathrm{local}} > 0$** (frozen in the task manifest before execution, e.g., median single-query reward in the stream) completely independent of downstream fan-out, individual query rewards, deadlines, and demand multiplicity (breaking ties by stop if $S_a \le 0$, then cheaper feasible action, then frozen ID order). Both controllers are evaluated strictly under the common external utility function $U$.
- **Exact Marginal Demand Accounting**: Count each pending externally valued `query_id` **at most once**, using ex-ante visible release schedules/deadlines, subtracting obligations already covered by active alternate routes, respecting other blocked prerequisites and remaining post-success verification budget, and recomputing after every resolution. Deterministic tie-breaking: `stop > cheaper feasible action > frozen ID order`.
- **Strict Public Allowlist & Canary-Invariance Audit**: Policy and proposer inputs accept ONLY current public status, remaining budget, prior public diagnostic category, legal local evidence, and declared public demand. Strictly exclude private witnesses, mutation IDs, clean reference answers, oracle status, exact future outcomes, hidden-check durations, file/path hints, original Mathlib theorems/imports, stale `.olean`s, aliases, and answer-bearing downstream proof bodies (rebuild proposer workspace from a clean verified predecessor cut; explicitly separate realistic *source-visible migration* from *blinded hypothesis recovery*).

### 5.2 M2-B Live Coupled-Theory Dev Pilot (`<= 120` Physical Dispatches, Feasibility & Safety Qualification)
- **Dataset Construction (Authentic Extracted Mathlib `v4.15.0` Families)**:
  - `8` disjoint development source families (`4` subject areas × `2` independent families, `4–6` focal declarations each, preserving true support closures).
  - Split strictly by origin, theorem family, shared mutated ancestors, and normalized near-duplicates before tuning; public worked examples (such as `Nat.not_prime_of_dvd_of_ne`) reside in development ONLY.
  - Each family contains: *(a)* a clean unmutated twin (testing `0` clean false revisions, charged to budget if run live), *(b)* a controlled missing-premise mutation with protected frozen downstream clients, and *(c)* **at least one competing-demand fork per informative stream where identical local evidence supports two candidate actions, downstream demand reverses their ranking, and the budget cannot buy both!** Zero-demand and insufficient-reservation controls are verified deterministically in M0/offline suites.
- **Six Mandatory Comparators (`1` Zero-LLM + `5` Live Arms)**:
  1. **`NoLLM_Enum` (`0` LLM calls)**: Deterministic solver enumerating authorized guards in increasing complexity, pruning via public counterexamples, trying standard Lean tactics, and preferring the weakest admissible guard under provable implication (identical public observations, one-shot submission limit, costs, and clients; reports grammar size, viable repair count, and enumeration cost).
  2. **`F_00` (Coarse + Prove-Only)**: Sound coarse verifier + prove-only vertical policy.
  3. **`H_10` (Indexed + Prove-Only)**: Sound indexed verifier + prove-only vertical policy.
  4. **`F_01` (Coarse + Bidirectional/Repair)**: Sound coarse verifier + bidirectional verification & authorized repair.
  5. **`G_11_demand_blind` (Decisive 5th Control)**: Full indexed verifier + identical cache, bidirectional verification, repair grammar, tariffs, safety checks, and scheduler, **with marginal downstream demand removed from investigation/repair decisions**.
  6. **`G_11_formal` (Full 2D Demand-Aware)**: Full indexed verifier + demand-aware bidirectional investigation & repair.
- **Exact Feasible Dispatch Budget (`<= 120` Physical Dispatches)**:
  - `5 live arms × 8 families × <= 3 dispatches/stream-arm = 120` physical dispatches max (`gpt-6.3-astra @ ultra` ONLY, single frozen pre-authorized account), using **deterministic adapters** inside L5 (or counting every LLM adapter request inside the 3-dispatch cap).
  - Explicit transparency disclosure: this `120`-dispatch allocation leaves **zero** live allowance for retries or divergent counterfactual branches; simpler stopping rules (`Fixed-Turn`, `Certificate-Only`, `Refute-First`, `Always-Revise-If-Admissible`, `Simple-Cost-Threshold`) are evaluated strictly on genuinely shared prefixes or deterministic fixtures without claiming unsupported divergent live contrasts. If offline mock preflight shows 3 calls cannot exercise a full repair cycle, the cap/allocation must be revised and re-approved BEFORE live release.
- **Statistical Honesty**: Independent units = `8` independent source families (NEVER clients, seeds of one graph, or replays!). With `0/8` observed failures, the exact one-sided 95% upper failure-rate bound is **`31.23%`** — M2-B establishes **feasibility, safety qualification, and defect exposure**, NOT deployment-level reliability!

*(Deferred Track `M2-A` Note)*: `ProofNet-v2` single-theorem verification (`|E| = 0`) is deferred and unlinked from this paper's confirmation path. If ever reopened via a separate authorized decision, it uses the corrected feasible `16 × (1 + 2 × 3) = 112` design (one shared Turn 1 + two complete 3-turn neutral vs diagnostic tails, scoring stopping rules strictly on identical prefixes, never forcing continuation after a conclusive certificate).

---

## 6. M0 Adversarial Falsification Matrix (`A07`) & M1 Authentic Benchmark Design (`A08`)

### 6.1 Milestone M0 — 10-Family Adversarial G0 Test Matrix (`0` LLM Calls)
Coverage across all 10 adversarial families replaces the earlier 16-item nominal count. All G0 outputs are indexed in one canonical evidence manifest **`Hegel Machine/docs/evidence/m14_g0/evidence_manifest.json`** splitting evidence explicitly into **(1) real Lean 4.15.0 `bwrap` execution**, **(2) Python adapter/economic unit tests**, **(3) crash/restart/fault-injection mocks**, and **(4) frozen regression suites (`211` M2c+M2d + `411` all-M13 + `191` public V1)**, all executed with `M14_ALLOW_LIVE_LLM=0`:

| # | Adversarial Test Family | Mandatory Fixtures, Fault Injections & Expected Verdicts |
|---|---|---|
| **1** | **Scope & Premise Status** | Erased-equal distinct boundaries (`True → ConclTag (False → False)` vs `True → False → ConclTag False`), nested/forged `ConclTag`, `let`/metadata binders, negated consequents (`exercise_6_4_3` & order-12 cyclic group), constructively witnessed domain (`INHABITED_CERT`), contradictory premises (`VACUOUS_CERT`), and timeout (`UNKNOWN`). Only independently proven inhabitance emits `INHABITED_CERT`; `unknown_scope` always fails closed. |
| **2** | **Target & Trust Replay** | Positive and negative closed certificates, `def_data` rejection on `¬P`, universe level renaming vs specialization vs merge, transitive `sorry`, `native_decide`/`ofReduceBool`, foreign `axiom`, `unsafe`/`partial` rejection (explicit `Environment.replay` coverage assertion!), stale same-name original, forged diagnostic text, incompatible target, and same-target contradiction halt (`SoundnessContradictionError`). Only clean replayed artifacts enter K. |
| **3** | **Body & Environment Sensitivity** | Real Lean 4.15.0 execution of the exact **`And.rec` Version A (`⟨True.intro, True.intro⟩`) vs Version B (`fun h => h`)** test on `∀ h : True ∧ True, obs (t h) = 0` (`Eq.refl 0` stored term + fresh elaboration recorded separately!); `@[simp]` `isRflTheorem` bit flip; attribute add/remove; `Nonempty`/`Fact` instance priority swap; reducibility/`unfold`; macro/import change. Zero affected clients served on a type hash alone! |
| **4** | **Dependency Churn** | Proof switching helper `a` → `b` followed by breaking edit to `b` and unrelated edit to `a`; unchanged-type `def_data` body edit; generated auxiliaries & mutual/inductive blocks; deletion/rename; projected & external workspace-boundary dependencies; same-file independent declarations; stale queue head rejection; conservative fallback on unsupported input. |
| **5** | **Independent Oracle Sensitivity** | Compare frozen active-published manifests $A_b$ (pending/rejected stored in a separate audit ledger) against independent clean-base `m14_oracle.py` at `b = 0`, finite `b`, and `b = ∞` (even when internal `M13DependencyBlanket.verify_blanket_parity_with_full_reverify` returns `True`). Exact fault-detection contract: *(i)* **invalid cached positive** -> detected at every budget $b$ at which it is published ($A_b \not\subseteq R_K$); *(ii)* **stale body or target digest** -> detected at every budget $b$ at which it is published ($A_b \not\subseteq R_K$); *(iii)* **masked valid route** -> detected at unlimited drain ($b = \infty$, $A_\infty \neq R_K$; finite-budget omission is legitimate under $A_b \subseteq R_K$); *(iv)* **missing dependency edge** -> detected by independent dependency comparison OR a subsequent breaking edit exposing unsafe reuse. Verify exact manifest equality $A_\infty = R_K$ after unlimited drain. |
| **6** | **Replacement Semantics (Anti-Trivialization)** | Admit exact clean repair on public Mathlib dev case (`Nat.not_prime_of_dvd_of_ne`: adding `m ≠ 1`). Deterministically REJECT: *(i)* zero-dividend loss (`m ≠ 1 ∧ n ≠ 0`), *(ii)* conclusion echo as premise, *(iii)* indirect alias of conclusion, *(iv)* singleton collapse, *(v)* contradictory premises / vacuous strengthening, *(vi)* finite disjunction hack, *(vii)* decorative unused application, *(viii)* last-client failure. Old `RefutationRecord` persists; replacement proof NEVER credits the old refuted goal. |
| **7** | **Demand, Alternate Routes & Budgets** | Quarantine preserves positive external demand so repair remains authorized; `remaining_demand == 0` blocks dispatch (`DECLINED_PRE_DISPATCH`); `1` unit short of worst-case reservation blocks dispatch (`DEFERRED_BUDGET`); alternate independent route survives sibling quarantine; paid mathematical rejection remains charged; **paired demand-reversal test**: with local evidence, eligibility, and resources held fixed, reversing downstream demand changes the `G_11_formal` decision while leaving `G_11_demand_blind` unchanged! |
| **8** | **Privacy Allowlist & Economics** | Reject orphan/cyclic/conflicting `replay_ancestry`; inject secret canaries in values (`private_witnesses`, `message`), error strings, and hidden-check timings -> assert **byte-identical** pre-decision public traces, prompts, actions, and reservations; verify primary call tariff vs token tariff, matched prefixes, contingent costs, deadlines, and 4-world totals. |
| **9** | **Transactions & Crash Recovery** | Inject exceptions & simulated crashes between EVERY durable boundary (pre-reservation, post-reservation pre-dispatch, post-dispatch pre-outcome, pre-mirror, pre-root-swap, last-client validation), **a paid mathematical rejection followed by simulated worktree loss** (asserting surviving mirror records terminal `ABORTED`/`REJECTED_WITH_EVIDENCE` status, evidence digest, realized cost, and authoritative committed epoch), ambiguous external completion, stale parent epoch, duplicate delivery, and missing/full mirror. Assert single readable committed root, retained evidence & costs, zero blind re-dispatch of unresolved attempts, and zero stale eligibility. |
| **10** | **Frozen Integrity & Zero-Dispatch Switch** | Verify exact SHA-256 hashes of all 18 frozen `m11_*`/`m12_*`/`m13_*` files + frozen `docs/evidence/m13_m2d_*` (`0` bytes diff) + host toolchain/Mathlib/wrapper pins; execute pinned `211` M2c+M2d (`-W error`), `411` all-M13 (`-W error`), and `191` public V1 (`-W error`, reconciling `1` deselected test) selections; assert `M14_ALLOW_LIVE_LLM=0` blocks any live client construction or outbound request. |

### 6.2 Milestone M1 — Authentic Multi-Theorem Recertification Benchmark (`0` LLM Calls, `A08`)
- **Three Strictly Separated Populations** (never merged into an unqualified natural failure rate):
  1. **Historical Evolution**: Real parent→child `mathlib4` commits whose both endpoints pin Lean `v4.15.0` and build cleanly — including verified mixed-edit conservative-fallback candidate **Mathlib PR `#20242`** (`8d47a00443ecfd3ed7c1e5540730cd77d7a27956...464a3677e8b6545ffc1d10f0ed1c92e9c0a35f84`, 7 files: `exists_rat_gt` proof change + instance move + import edits, pending confirmed local endpoint builds) plus additional inventoried `v4.15.0` commits selected strictly *before* inspecting gains.
  2. **Interventional Mutations**: Reproducible mutations on real extracted `mathlib4 @ 9837ca9d65d9de6fad1ef4381750ca688774e608` declarations preserving original module boundaries and full ambient closures (never artificially forcing every cone inside one module!).
  3. **Constructed Controls**: Purpose-built single-query, disjoint, dense, no-op, deletion, environment-only, and cache-friendly stress/boundary controls.
- **Sampling Protocol & Corrected Grid Arithmetic**:
  - Pre-register source inventory, inclusion rules, and rejected candidates BEFORE observing method metrics.
  - Define $M \in \{16, 32, 64\}$ as the number of **active theorem queries** and publish full supporting closure sizes separately.
  - `12 independent source streams × 3 scales (M ∈ {16,32,64}) × 5 budgets (b ∈ {2,4,8,16,∞}) = 180` cells per comparator (**`144` finite-budget cells + `36` unlimited-budget cells**; zero-demand streams evaluated separately as cost/safety controls).
- **Complete Mandatory M1 Comparators**:
  - `M0_unchecked_stale` (negative soundness control),
  - `M3_full_wipe` (full rebuild),
  - **`Lake_cold` & `Lake_warm`** (actual pinned Lake `5.0.0-1165156` / Lean `4.15.0` builds on identical module layouts & outputs; plus command-snapshot reuse if any interactive source claim is made),
  - `F_01_inc_coarse` (simulated module-level model),
  - **`Flat-CAS`** (matched content-addressed scan over per-client manifests with **identical** safe reuse rights, current-query-first scheduling, priorities, alternate routes, quarantine, adapters, and budgets — keyed on full toolchain, imports, options, trust policy, target, and body-sensitive dependency state!),
  - `F_01_inc_decl_fifo` & `F_01_inc_decl_priority` (crossed ablations isolating scan vs reverse index, FIFO vs priority, conservative vs justified reuse, quarantine vs no-quarantine),
  - **`Lazy_demand_only`** (demand-only lazy verification testing whether proactive background maintenance helps),
  - **`Exact_small_DAG_ref`** (exact feasible offline scheduler on small DAGs quantifying greedy opportunity loss),
  - **`G_11_formal`** (full indexed controller).
- **Comparator Service Scope Table (Ensuring Apples-to-Apples G1 Evaluation)**:

| Comparator Class | Exact Arms | Applicable G1 Gate |
|---|---|---|
| **Full-grid sound K-service arms** | `M3_full_wipe`, `F_01_inc_coarse`, `Flat-CAS`, `F_01_inc_decl_fifo`, `F_01_inc_decl_priority`, `Lazy_demand_only`, `G_11_formal` | Bounded containment ($A_b \subseteq R_K$) and **`36/36` unlimited-budget manifest parity** ($A_\infty = R_K$) on matched admissible pools. |
| **Unsound negative control** | `M0_unchecked_stale` | Negative diagnostic control only; excluded from sound-arm pass requirements. |
| **B-service build reference** | `Lake_cold`, `Lake_warm` | B-service build correctness and end-to-end timing reference (NOT required to pass K-service equal-service parity unless identical K-service outputs are additionally established). |
| **Exact scheduling reference** | `Exact_small_DAG_ref` | Offline exact scheduling upper reference strictly on its declared supported small-DAG subset. |

- **Exact Measurement & Statistical Inference Contract**:
  - **1 verification op** = 1 attempted declaration check (predeclared weights for inseparable blocks, fixed per-attempt work cap; counts failures, prerequisites, edits, witnesses, adapters, and fallbacks; logs blocked & unstarted jobs separately).
  - **Wall-clock time**: Measured end-to-end from receipt of edit/query to publication (including startup/imports, extraction, hashing, invalidation, solving, checking, and journaling); report warm & cold medians, tail latency (p95), CPU, peak RAM, and preprocessing amortization; balance execution order, threads, timeouts, and cache state; isolate background oracle time completely. Compare utility at fixed ops AND separately at fixed wall-clock deadlines; compare ops & time at matched utility; never compare a single K-term replay against a full B-module build as equivalent products!
  - **Primary Estimator, Normalization & Equal-Service Comparison**: Predeclare normalized delivered value
    $$\widetilde{U}_b = \frac{U_b}{\sum_{q \in \mathcal{Q}} v_q}$$
    and compute the equal-weight mean of $\widetilde{U}_b$ across the 4 finite budgets and 3 nested scales within each genuinely independent source stream, clustering confidence intervals strictly by independent source stream/family (treating budgets & nested scales as repeated observations). Primary equal-service K-comparison evaluates `G_11_formal` against `Flat-CAS` and `Lazy_demand_only` (acknowledging that `G_11_formal` and `Flat-CAS` with identical safe reuse rights and scheduling may legitimately tie in verification op counts while potentially differing in end-to-end wall-clock latency at matched utility). Report ALL strata, ties, failures, and uncertainty intervals.

---

## 7. Authoritative Locked Milestone Gates & Confirmation Policy (`A10`)

The five gate definitions below are the **single authoritative specification** reproduced verbatim in `M14_BPRR_2D_ROADMAP.md` §2 and `workflow/ROADMAP.md` §2:

> - **M-Arch**: Hold all production implementation until `A01–A10` (and delta redlines `D01–D06`) are reconciled in the committed versioned pair (`M14_BPRR_2D_HYBRID_BLUEPRINT.md` + `M14_BPRR_2D_ROADMAP.md` + `M14_MARCH_MANIFEST.json`, mirrored to `workflow/ROADMAP.md`) and an explicit Tier-2 `6.3 Astra Pro` (max) Delta review issues `GO_M0` releasing that pair for **M0 only**.
> - **G0 (M0 Exit Gate — `0` LLM Calls)**: Require all 10 adversarial test families passing with real Lean `4.15.0` checks in the pinned `bwrap` sandbox (indexed in `Hegel Machine/docs/evidence/m14_g0/evidence_manifest.json`), independent `m14_oracle.py` fault-injection sensitivity, frozen-file SHA-256 & test-suite integrity (`211` M2c+M2d `-W error`, `411` all-M13 `-W error`, `191` public V1 `-W error` with `1` reconciled archival deselection) + host toolchain/Mathlib/wrapper preflight verification, zero experimental model dispatches (`M14_ALLOW_LIVE_LLM=0`), zero unresolved Tier-1 Codex `P0` findings, **and explicit Neon verification**. **Unlocks offline M1 ONLY.**
> - **G1 (M1 Exit Gate — `0` LLM Calls)**: Require `0` unsafe publications ($A_b \subseteq R_K$) and `36/36` unlimited-budget manifest parity ($A_\infty = R_K$) across all full-grid sound K-service arms (`M0_unchecked_stale` excluded as negative control; `Lake_cold`/`Lake_warm` audited separately as B-service build references; `Exact_small_DAG_ref` audited on its declared small-DAG subset), complete op/wall-clock/cost accounting, and a prespecified paired primary contrast on $\widetilde{U}_b = U_b / \sum_{q \in \mathcal{Q}} v_q$ (and end-to-end wall-clock at matched utility) against the strongest equal-service K-controls (`Flat-CAS` and `Lazy_demand_only`). **Handling of Adverse / Null Outcomes**: Any **loss, tie, null, or inconclusive outcome** keeps ALL live M2-B work on **HOLD** pending an explicit documented scope ruling (no automatic live spend and no post-hoc substitution of an easier comparator). Unlocking M2-B additionally requires Tier-1 Codex (`P0 = 0`) + Tier-2 `6.3 Astra Pro` (max) dual sign-off, scale-safety tri-audit (`check-scale-safety -> record-scale-audit -> check-pre-experiment`), offline mock preflight confirming 3-call repair feasibility, single pinned account, and explicit user budget approval.
> - **G2 (M2-B Exit Gate — `<= 120` Live Dispatches)**: Report feasibility, safety, all physical attempts (across all 7 statuses), zero-LLM enumerator comparison (`NoLLM_Enum`), 4-world attribution ($I_G, I_U, I_C$), and the decisive `G_11_formal` vs executable `G_11_demand_blind` contrast across all 8 independent source families (explicitly disclosing the `31.23%` exact one-sided 95% upper failure-rate bound on `0/8` failures). Preserve zero tolerance for confirmed invalid certificates, unauthorized edits, preventable unvalidated spending, secret exposure, or lost accounting (recording valid paid mathematical rejections separately). Freeze a brand-new preregistered protocol before any confirmation study.
> - **M3 (Sealed Confirmation — PERMANENT `HOLD`)**: Zero sealed data access under this ruling. A future coupled-theory confirmation requires its own locked protocol (predefining smallest meaningful primary effect, independent family count / power calculation, paired statistic, confidence convention, multiplicity, ties, timeouts, and stopping rule), dual Tier-1/Tier-2 sign-off, and explicit user budget & unsealing authorization. Any separate future isolated `ProofNet-v2` study (`M2-A`) requires an independent decision and explicit eligible-denominator Clopper–Pearson specification (for $N$ eligible baseline-proved propositions, two-sided 95% CP upper `< 5%` allows `K <= 3/186` [`4.641%`; `4/186 = 5.414%`] and requires `>= 173` eligible trials for `3` losses; one-sided allows `4/186` [`4.853%`]; false-theorem subsets must be defined independently of which arm refuted them).
