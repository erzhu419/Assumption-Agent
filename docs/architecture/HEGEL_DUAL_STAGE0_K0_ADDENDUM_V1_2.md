# Hegel-Dual | Stage-0 `K0` Pre-Acquisition Clarification & Batteries `v4.35.0` Catalog Amendment (§1.5, v1.2)

**Date**: 2026-12-21  
**Status**: **PROSPECTIVELY LOCKED PRIOR TO ANY STAGE-0 DATA DOWNLOAD OR EXTERNAL LEAN SOURCE ACQUISITION** (`0` Stage-0 dataset bytes downloaded, `0` external Lean source/archive files downloaded, `0` sealed holdout reads, `$0` / `0` live LLM calls).  
**Parent Revisions & Immutable Bindings**:
- Historical closed M0 v2.2 revision: `feat/hegel-dual-rsi @ 9198ddab2b5d5c98a1258fddf2c2acfc5aaaf5b6` (preserved untouched; signed bundle archived in `workflow/m0_run_9198ddab2_archive/`).
- `docs/architecture/HEGEL_DUAL_STAGE0_PROTOCOL_V1.md` (`SHA-256: 275a2d74cc9d3882aab7058a6e7ce19d753e154c5074a2feddb4782d82b3f98b`, preserved untouched).
- `docs/architecture/HEGEL_DUAL_STAGE0_K0_ADDENDUM_V1_1.md` (`SHA-256: 401830480538ea1890476d74288563b29f7ec0b8395cb8ec546ee8a7eabc5cc9`, preserved untouched).
- Motivated strictly by pre-acquisition public catalog metadata inspection (GitHub git-tree path/size listing at tag `v4.35.0` + HTTP `HEAD` header probes, zero archive downloads) and Tier-1 `K0-1` read-only audit (`P0-01..P0-06`, `P1-01..P1-06`, `P2-01..P2-03`).

---

## §1.5E — Verified `leanprover-community/batteries @ v4.35.0` Arena B Finite Catalog (Supersedes v1.1 §1.5A.2 Module Names Only)

Public GitHub tree metadata for tag `v4.35.0` (`271` `.lean` files; inspected by file path and byte size only, zero theorem source inspected) showed that several v1.1 candidate paths are either barrel re-export stubs (`RBMap.Lemmas`, `AssocList`, `HashMap`) or absent (`404`: `Int.Lemmas`, `Nat.Gcd`, `Rat.Lemmas`, `Ord.Basic`) in Lean `4.35.0`. Before downloading any archive bytes, the finite 5-class catalog (`<= 3` primary `batteries @ v4.35.0` theorem modules + `1` `mathlib4 @ v4.35.0` reserve per class, strict rank order `1 -> 2 -> 3 -> reserve`) is frozen to verified non-stub `v4.35.0` paths:

| Class | Task Domain | Primary #1 (`batteries @ v4.35.0`) | Primary #2 (`batteries @ v4.35.0`) | Primary #3 (`batteries @ v4.35.0`) | Reserve (`mathlib4 @ v4.35.0`) |
|---:|---|---|---|---|---|
| 1 | Sequence indexing & bounds | `Batteries.Data.Vector.Lemmas` | `Batteries.Data.List.Lemmas` | `Batteries.Data.Array.Scan` | `Mathlib.Data.List.GetD` |
| 2 | Associative & tree-container updates/lookup | `Batteries.Data.AssocList.Lemmas` | `Batteries.Recycling.RBTree.Lemmas` | `Batteries.Data.BinaryHeap.Lemmas` | `Mathlib.Data.Finmap` |
| 3 | Natural/integer arithmetic & bitwise reasoning | `Batteries.Data.Nat.Lemmas` | `Batteries.Data.Nat.Bitwise.Lemmas` | `Batteries.Data.Nat.Bisect` | `Mathlib.Data.Int.ModEq` |
| 4 | Fixed-width shifts, bytes & conversions | `Batteries.Data.BitVec.Lemmas` | `Batteries.Data.UInt` | `Batteries.Data.ByteArray` | `Mathlib.Data.ZMod.Defs` |
| 5 | Interval, `Fin` & order reasoning | `Batteries.Data.Fin.Lemmas` | `Batteries.Classes.Order` | `Batteries.Data.Fin.Fold` | `Mathlib.Order.Interval.Finset.Nat` |

### E.1 Prospective Family-Lineage Independence Rule (Distinguishing Shared Infrastructure from Data-Family Lineage)

Every `Batteries.Data.*` module legitimately imports shared tactic/utility infrastructure (`Batteries.Tactic.*`, `Batteries.Util.*`, `Batteries.Logic`, `Batteries.WF`, `Batteries.Control.*`) and Lean core (`Init.*`, `Std.*`). Therefore, two selected Arena B modules $M_i \ne M_j$ satisfy external lineage independence if and only if ALL four objective checks pass:
1. **Zero Mutual Module Import**: $M_i \notin \mathrm{TransitiveImports}(M_j)$ AND $M_j \notin \mathrm{TransitiveImports}(M_i)$ (neither selected candidate module depends on the other).
2. **Disjoint Data-Family Prefix**: Each selected candidate owns a distinct family root (`Vector`, `List`, `Array`, `AssocList`, `RBTree`, `BinaryHeap`, `Nat`, `BitVec`, `UInt`, `ByteArray`, `Fin`, `Order`, or the corresponding `Mathlib` family root).
3. **Zero Cross-Family Theorem Dependency Overlap**: No selected target declaration in $M_i$ appears in the transitive type+value constant closure of any selected target declaration in $M_j$ (and vice versa).
4. **Complete Exposed-M0 & Background-Init Semantic Quarantine**:
   - Load ALL **40** exposed Dev-v2 M0 target declarations from `hegel_dual/data/exposed_dev_v2_m0_streams.json` (pinned `SHA-256`); reject any candidate theorem whose type is definitionally equivalent (`Kernel.isDefEq`) to any of the 40 exposed targets OR whose transitive type+value constant closure uses any of those 40 targets or their definitional aliases.
   - Reject any candidate theorem whose proposition is already definitionally equivalent to an existing theorem in the background `Init`/`Std` import environment (preventing trivial background-solved challenges).

### E.2 Deterministic Compiled-Source-Order Theorem Enumeration (Zero Caller Cherry-Picking)

For each candidate Arena B module $M$, theorem selection is 100% deterministic and non-caller-controlled:
1. Enumerate ALL `theorem` declarations originating strictly in module $M$ (`env.getModuleIdxFor? name == some idx`), sorted canonically by `(line, column, declaration_name)`.
2. Filter objectively by clean Lean `4.35.0` kernel elaboration (allowed trust axioms `propext`, `Classical.choice`, `Quot.sound` only), non-overlap with the 40 exposed M0 targets (type + transitive value closure), non-equivalence to background `Init`/`Std` theorems, and mutual proof independence (greedily accepting in strict compiled source order only declarations whose transitive constant closure contains no previously accepted declaration from $M$ and whose type is not definitionally equivalent to any previously accepted declaration).
3. If fewer than `16` independent theorems remain, reject objectively with `REJ_INSUFFICIENT_GROUPS`. Otherwise admit the **first `min(N_eligible, K_cap)`** declarations in canonical source order (`K_cap = 32`, minimum `16`) and split deterministically into `Cal / D1 / D2 / Eval / Regression` (`2 : 4 : 4 : 4 : 2` proportions) via fixed modular rotation of the source index keyed only by immutable module ID.

### E.3 Reserve `mathlib4` Dependency Staging Rule

If any `mathlib4 @ v4.35.0` reserve candidate is ever reached during fixed-order fallback, its complete transitive package source tree pinned to `mathlib4 @ v4.35.0`'s `lake-manifest.json` (`batteries`, `aesop`, `Qq`, `importGraph`, etc.) must be staged inside the isolated read-only build mount before declaring `REJ_ELAB_FAIL`. Primary `batteries @ v4.35.0` modules require zero third-party packages beyond Lean `4.35.0`.

---

## §1.5F — Acquisition Transport, Source-Specific Split Isolation & Single-Writer Runtime Binding

1. **Distinguishing Download Receipts from Screening Eligibility (`FETCH_OK` vs `ELIG_PASS`)**:
   - Acquisition logging (`workflow/stage0_k0/admission_log.jsonl`) uses `FETCH_OK` for verified raw archive retrieval, `DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL` when an asset exceeds the `1 GiB` local ceiling (whether detected via `HEAD Content-Length` or via live byte-counting during RFC 9110 §9.3.2 chunked streaming without `Content-Length`, such as GitHub `codeload` and UCI static ZIPs, aborting and deleting `.part` immediately upon crossing `max_local_bytes`), and `REJ_UNAVAILABLE` for unreachable / HTTP `403`-gated / retry-exhausted (`max_retries=3`) endpoints (never bypassing anti-bot gates).
   - `ELIG_PASS` is written ONLY by full schema/provenance/isolation screening (`screen_arena_a` / `screen_arena_b`) bound to verified acquisition digests.
2. **Source-Specific Arena A Anti-Leakage & Chronological Split Enforcement**:
   - Canonicalize numeric/string group IDs before counting (`"1"`, `"01"`, `"1.0"` collapse to `"1"`).
   - Require non-null finite numeric primary response values on every `available=True` row.
   - Enforce hierarchical dependency closure: for multi-level sources (`#2 UConn Condition_ID × Cell_ID`, `#7 Beijing Station_Cluster × Year`, `#8 CAMELS-GB Drainage_Region × Water_Year`, `R1 Client_Cluster × Quarter`), no held-out parent entity may span train (`Cal`/`D1`/`D2`) and `Eval`, and all temporal/chronological sources (`#5 Gas Drift`, `#7 Beijing AQ`, `#8 CAMELS-GB v2`, `R1 Electricity`) MUST assign non-overlapping **strictly forward chronological blocks** (`Cal < D1 < D2 < Eval`), NEVER wrap-around modular rotation placing later time blocks into `Cal` and earlier blocks into `Eval`.
3. **Hardened Single-Writer Runtime & Cost-Plan Enforcement (`P0-01..P0-04`, `P1-01`)**:
   - Stage-0 experiment IDs (`stage0:` prefix or `SingleWriterStage0Authority`-owned registries) CANNOT be created, recovered (`recover`), observed, or committed via public `TestAllocationRegistry` / `PairedExecution` without a live, PID-verified `SingleWriterStage0Authority` capability token.
   - Ownership locks bind to a trusted persistent lock root with an append-only per-root tombstone registry (`experiment_tombstones.jsonl`), `O_NOFOLLOW`, and inode verification; unlinked, replaced, or previously retired/crashed experiment IDs fail closed to `HOLD`.
   - Registered `StatisticalTestDescriptor` and `CoherentFinitePopulationDesign` objects are sealed by immutable canonical digests checked before every transition, returning detached snapshots; runtime episodes reserve/charge the frozen `CostPlan.fixed_cost` (`1` unit by default) upfront before statistical observations so runtime probe horizons (`7` probes at budget `16`) match `prospective_crossing_power` identically.
   - Any unexpected transition or parity failure after partial state mutation retires the authority immediately to `HOLD` without publishing asymmetrical Core/Flat writes.
