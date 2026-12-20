# Hegel-Dual | Stage-0 `K0` DAG-Leaf Antichain Arena B Catalog & Kernel-Quarantine Clarification (§1.5, v1.3)

**Date**: 2026-12-21  
**Status**: **PRE-CENSUS & PRE-SCORING PROTOCOL REVISION (`0` census runs, `0` model fits, `0` Stage-0 policy/scoring runs, `0` sealed holdout reads, `$0` / `0` live LLM calls)**  
**Parent Revisions & Immutable Audit Trail**:
- Historical closed M0 v2.2 revision: `feat/hegel-dual-rsi @ 9198ddab2b5d5c98a1258fddf2c2acfc5aaaf5b6` (preserved untouched).
- `docs/architecture/HEGEL_DUAL_STAGE0_PROTOCOL_V1.md` (`SHA-256: 275a2d74...`, preserved untouched).
- `docs/architecture/HEGEL_DUAL_STAGE0_K0_ADDENDUM_V1_1.md` (`SHA-256: 40183048...`, preserved untouched).
- `docs/architecture/HEGEL_DUAL_STAGE0_K0_ADDENDUM_V1_2.md` (`SHA-256: 1458ef8d...`, preserved untouched).
- **Honest `v1.2` Arena B `HOLD` Record**: Archived in `workflow/stage0_k0/k0_2_arena_b_v1_2_hold.json` and `workflow/stage0_k0/admission_log.jsonl`. Under `v1.2`, Classes 1–3 passed on `batteries @ v4.35.0` (`Vector.Lemmas`, `AssocList.Lemmas`, `Nat.Lemmas`), after which Classes 4 and 5 objectively exhausted their rosters (`REJ_EXHAUSTED_ROSTER_HOLD`) purely due to an **import-DAG non-leaf topology collision**: `Vector.Lemmas -> Array.Basic -> UInt -> Classes.Order`, while `Fin.Lemmas`, `Fin.Fold`, and ALL `mathlib4 @ v4.35.0` reserves (`ZMod.Defs`, `Interval.Finset.Nat`) transitively import `Nat.Lemmas`.

---

## §1.5G — Pure DAG-Leaf Antichain Arena B Catalog (`batteries @ v4.35.0`, Zero Cross-Class Import Edges)

Selected strictly by objective module import-DAG topology (`0` cross-class transitive import edges across all 15 primary `batteries @ v4.35.0` candidates; `imported_by_others == []` across classes; `raw_theorems >= 16`; zero prior Lean screening or outcome inspection on the newly added leaf classes `Float.Lemmas`, `UnionFind.Lemmas`, `String.Lemmas`, `RBTree.Lemmas`, `PairingHeap`, `BinomialHeap.Basic`, `List.Perm`, `List.Interleave`, `Fin.Coding`):

| Class | Task Domain | Primary #1 (`batteries @ v4.35.0`) | Primary #2 (`batteries @ v4.35.0`) | Primary #3 (`batteries @ v4.35.0`) | Reserve (`mathlib4 @ v4.35.0`) |
|---:|---|---|---|---|---|
| 1 | Sequence indexing & bounds | `Batteries.Data.Vector.Lemmas` | `Batteries.Data.List.Perm` | `Batteries.Data.List.Interleave` | `Mathlib.Data.List.GetD` |
| 2 | Associative & tree-container updates/lookup | `Batteries.Data.AssocList.Lemmas` | `Batteries.Recycling.RBTree.Lemmas` | `Batteries.Data.PairingHeap` | `Mathlib.Data.Finmap` |
| 3 | Interval, `Fin` & bounded-index reasoning | `Batteries.Data.Fin.Lemmas` | `Batteries.Data.Fin.Fold` | `Batteries.Data.Fin.Coding` | `Mathlib.Order.Interval.Finset.Nat` |
| 4 | Fixed-width floating-point & bit/byte representation | `Batteries.Data.Float.Lemmas` | `Batteries.Data.ByteArray` | `Batteries.Data.BitVec.Lemmas` | `Mathlib.Data.ZMod.Defs` |
| 5 | Disjoint-set equivalence, strings & heap invariants | `Batteries.Data.UnionFind.Lemmas` | `Batteries.Data.String.Lemmas` | `Batteries.Data.BinomialHeap.Basic` | `Mathlib.Data.Int.ModEq` |

---

## §1.5H — Lean `4.35.0` Kernel Elaboration & Sandia Composite Model Key Clarifications

1. **Deterministic Proper-Import Challenge Background**: During automatic compiled-source-order Arena B enumeration (`challenges=None`), the challenge verification environment (`challengeBg`) is derived 100% deterministically from the candidate module `M`'s own compiled direct imports (strictly verifying `(challengeBg.getModuleIdx? M).isNone`, so zero solutions from `M` ever enter `challengeBg`). Any theorem already definitionally solved in `challengeBg` is excluded, and any theorem whose statement depends on a local definition inside `M` (unstatable in `challengeBg`) is skipped rather than aborting unrelated theorems. Caller-controlled `background` remains forbidden.
2. **Exact Core `rfl` Anti-False-Positive Rule in Transitive Semantic-Alias Quarantine**: In Lean `4.35.0`, the exposed M0 targets `Nat.zero_max : ∀ n, max 0 n = n` and `Nat.zero_min : ∀ n, min 0 n = 0` delta-reduce in `Kernel.isDefEq` to `∀ n, n = n` and `∀ n, 0 = 0`, colliding with standard `Init.Data.Nat.Basic` arithmetic identities (`Nat.add_zero`, `Nat.sub_zero`, `Nat.mul_zero`) that are NOT among the 40 exposed M0 targets. Therefore:
   - ALL **40** exposed Dev-v2 M0 target names (`hegel_dual/data/exposed_dev_v2_m0_streams.json`) remain **100% globally banned by name** in every candidate theorem AND its entire transitive type+value constant closure (including `Init`/`Std`);
   - Full `Kernel.isDefEq` semantic-alias quarantine (with `stripLets` + `zeroType` universe normalization) is enforced unconditionally on **(a)** every candidate theorem declaration itself AND **(b)** every non-`Init`/non-`Std` constant in its transitive closure (preventing any spoofed wrapper or alias inside `Batteries`/`Mathlib` while avoiding false conflation of `Init.Data.Nat.Basic` `rfl` lemmas with `Nat.zero_max`/`Nat.zero_min`).
3. **Arena A `#1 Sandia PV-IV-EL` Composite Physical Model Key**: In `AnonDB.csv`, the integer `Model` column (`1..9`) is indexed *per manufacturer (`Make`)* (`33` unique `(Make, Model)` physical module models across `438` physical modules with `0` module-to-model conflicts). Grouping strictly by composite `f"{Make}_{Model}"` prevents conflating unrelated manufacturers' `"Model 1"` while preserving 100% of physical module repeats together.
