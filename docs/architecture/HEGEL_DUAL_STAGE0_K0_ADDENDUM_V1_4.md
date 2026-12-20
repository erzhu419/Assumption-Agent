# Hegel-Dual | Stage-0 `K0` Canonical Maximal 5-Family Antichain in `batteries @ v4.35.0` (§1.5, v1.4)

**Date**: 2026-12-21  
**Status**: **PRE-CENSUS & PRE-SCORING PROTOCOL LOCK (`0` census runs, `0` model fits, `0` Stage-0 policy/scoring runs, `0` sealed holdout reads, `$0` / `0` live LLM calls)**  
**Parent Revisions & Immutable Audit Trail**:
- Historical closed M0 v2.2 revision: `feat/hegel-dual-rsi @ 9198ddab2b5d5c98a1258fddf2c2acfc5aaaf5b6` (preserved untouched).
- `HEGEL_DUAL_STAGE0_PROTOCOL_V1.md` (`275a2d74...`), `V1_1.md` (`40183048...`), `V1_2.md` (`1458ef8d...`), `V1_3.md` (`a7cd7a89...`) — ALL preserved untouched.
- **Full Objective `HOLD` Trail**:
  - `workflow/stage0_k0/k0_2_arena_b_v1_2_hold.json`: Under `v1.2`, Classes 1–3 passed (`Vector.Lemmas`, `AssocList.Lemmas`, `Nat.Lemmas`), then Classes 4 & 5 exhausted due to non-leaf import collisions (`Vector -> UInt -> Order`; `Fin/Mathlib -> Nat.Lemmas`).
  - `workflow/stage0_k0/k0_2_arena_b_v1_3_hold.json`: Under `v1.3`, Classes 1–3 passed (`Vector.Lemmas` 17, `AssocList.Lemmas` 21, `Fin.Lemmas` 19), then Class 4 exhausted because `Float.Lemmas`, `ByteArray`, and `BitVec.Lemmas` each contain `< 16` mutually proof-independent theorems under Lean `4.35.0` strict quarantine, while `Mathlib.Data.ZMod.Defs` transitively imports `Fin.Lemmas`.

---

## §1.5I — Exhaustive Feasibility Finding & Zero-Cherry-Picking Canonical 5-Family Antichain

An exhaustive objective eligibility audit across ALL leaf `Batteries.Data.*` / `Batteries.Recycling.*` modules with `>= 16` raw theorems in `leanprover-community/batteries @ v4.35.0` (`271` `.lean` files total; checking strictly objective Lean `4.35.0` elaboration + 40-target M0 quarantine + `Init` deduplication + mutual proof independence `>= 16`, with **ZERO** proof search, **ZERO** transfer census, and **ZERO** outcome inspection) established that `batteries @ v4.35.0` contains **EXACTLY FIVE (5) pairwise-independent leaf family roots** with `>= 16` independent theorems:

1. `Vector` (`Batteries.Data.Vector.Lemmas`, `17` independent theorems; note `BinaryHeap.Lemmas` with `27` imports `Vector.Lemmas` so at most one of `{Vector, BinaryHeap}` may enter an antichain)
2. `AssocList` (`Batteries.Data.AssocList.Lemmas`, `21` independent theorems)
3. `RBTree` (`Batteries.Recycling.RBTree.Lemmas`, `32` independent theorems)
4. `Fin` (`Batteries.Data.Fin.Lemmas`, `19` independent theorems)
5. `List` (`Batteries.Data.List.Perm`, `24` independent theorems — strictly a leaf module with zero cross-class import edges to `Vector`, `AssocList`, `RBTree`, or `Fin`)

Every other leaf family tested (`Float.Lemmas`, `ByteArray`, `BitVec.Lemmas`, `UnionFind.Lemmas`, `String.Lemmas`, `PairingHeap`, `BinomialHeap.Basic`, `Fin.Coding`) objectively yields `< 16` mutually proof-independent theorems (`REJ_INSUFFICIENT_GROUPS`). Because there are no surplus eligible leaf roots to choose among, selecting these 5 canonical leaf families involves **ZERO cherry-picking** by construction:

| Class | Task Domain | Primary #1 (`batteries @ v4.35.0`) | Primary #2 (`batteries @ v4.35.0`) | Primary #3 (`batteries @ v4.35.0`) | Reserve (`mathlib4 @ v4.35.0`) |
|---:|---|---|---|---|---|
| 1 | Sequence indexing & vector bounds | `Batteries.Data.Vector.Lemmas` | `Batteries.Data.BinaryHeap.Lemmas` | `Batteries.Data.Array.Scan` | `Mathlib.Data.List.GetD` |
| 2 | Associative list lookup & updates | `Batteries.Data.AssocList.Lemmas` | `Batteries.Data.PairingHeap` | `Batteries.Data.BinomialHeap.Basic` | `Mathlib.Data.Finmap` |
| 3 | Balanced red-black tree invariants | `Batteries.Recycling.RBTree.Lemmas` | `Batteries.Recycling.RBTree.WF` | `Batteries.Recycling.RBTree.Alter` | `Mathlib.Data.Int.ModEq` |
| 4 | Bounded-index `Fin` & interval arithmetic | `Batteries.Data.Fin.Lemmas` | `Batteries.Data.Fin.Fold` | `Batteries.Data.Fin.Coding` | `Mathlib.Order.Interval.Finset.Nat` |
| 5 | List permutation & structural equivalences | `Batteries.Data.List.Perm` | `Batteries.Data.List.Interleave` | `Batteries.Data.List.Count` | `Mathlib.Data.ZMod.Defs` |

All 5 Rank-1 primary modules have `0` cross-class transitive module import edges across all 20 ordered pairs, `5` distinct family roots (`Vector`, `AssocList`, `RBTree`, `Fin`, `List`), `100%` external provenance in `batteries @ v4.35.0` (strictly outside CTMR's `Init`/`Std` frame, zero sealed holdout reads), and `113` total independent Lean `4.35.0` theorems (`>= 16` per family). Full transparency on the `v1.2 -> v1.3 -> v1.4` DAG-feasibility progression will be submitted directly to Tier-2 (`6.3 Astra Pro` max) in the `K0` sign-off dossier prior to unlocking `K1–K3`.
