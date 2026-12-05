**`milestone_passed`** for the bounded Round-7 audit of `9810b515…`. The remaining P1 is closed, and I found no additional defects in the audited path.

- **Exact reproduction passed in all six cases.** Across all three `WithPrior` arms and both package orders, `v1` was fitted at epoch 0 and expired before assessment at epoch 1. The newly eligible `v2` did not authorize reuse of the `v1` fit. Every case returned `UNASSESSED` with `relation_scope_expired_at_epoch`, zero revocations, zero valid-prior destructions, and `contract_errors == []`.
- **Positive control passed.** On a later event, all six cases fitted the now-eligible `v2` and recorded the relation as `KEPT`. The fix rejects the stale fit without blocking a valid retry.
- **G0, provenance, and isolation passed.** The requested pytest run passed **23/23**, including all 14 G0 checks. Receipt `398cff53…` identifies `9810b515…`, and the receipt, recomputed manifest, and frozen spec hashes matched. The endpoint diff and commit history since `274730ce…` showed zero edits to sealed U4 or U5. No locked lineages were opened and no files were changed.

`P0_COUNT = 0`  
`P1_COUNT = 0`  
`P2_COUNT = 0`  
`VERDICT = milestone_passed`