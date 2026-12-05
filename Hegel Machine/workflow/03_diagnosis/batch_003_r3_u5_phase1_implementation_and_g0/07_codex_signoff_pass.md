**Overall Tier-1 Confirmation Verdict — `FAIL`**

At clean `HEAD` `a0627c06f493013a915a61615a288bedd254f32f`, both mandatory fault probes passed as specified. The four-file pytest suite passed **140/140**, and the fresh in-memory G0 replay passed **12/12**. One adjacent case in the same positional-attribution contract still produces incorrect receipts on both engines. No repository files changed, and neither performance sweep ran.

**Remaining P0 Findings — None (0 P0)**

**Remaining P1 Findings — 1**

- **P1-2 — A synthesized assessment ID can collide with a supplied row ID.** In the same 12-ID/16-row public batch, I set training row 0’s supplied ID to `batch_d_01_s1#row_15`, the ID synthesized for missing held-out row 15. Both engines updated and issued `assessed_n=2` receipts containing the training row’s ID, with the same digest as the ordinary truncated case. Putting that string on supplied held-out row 11 instead produced `assessed_n=2` receipts with only **one distinct evidence ID**. The generator’s frozen inputs do not exhibit this collision. `u5_adaptive_flat.py:578` · `u5_adaptive_flat.py:541` · `u5_prior_quarantine.py:143`

### Verified checklist

| Check | Result and evidence |
|---|---|
| P0-1 · Decoded guard and parameter faults | **Pass.** `2.5 → 2.5000000000000004` preserved the rounded digest but moved the boundary row to fallback. The authorizer rejected it with zero receipts. Both engines reached verification, abstained, and returned `certified_closure=False`. A cleanly authorized incumbent also lost closure under the fault without minting a receipt. The decoded-parameter regressions passed. `u5_adaptive_flat.py:520` · `u5_adaptive_flat.py:604` · `u5_tree_engine.py:1590` · `tests/test_u5_engines_g0.py:1536` |
| P0-2 · Exact receipt parameters | **Pass.** A receipt for `p=1` rejected both `p=9` and `nextafter(1, 2)`. Neither engine minted a receipt for unassessed `p=4`. `tests/test_u5_foundation_g0.py:759` · `tests/test_u5_engines_g0.py:1536` |
| P0-3 · Neutral package IDs | **Pass.** All 192 worlds had one 64-hex package ID per regime and three IDs total. P2 and P4 shared one. Neutral role permutations and Event-12 positional IDs held. `tests/test_u5_foundation_g0.py:1332` · `u5_benchmark_worlds.py:1065` |
| P0-4 · Gate boundaries | **Pass.** The 32-lineage fixture passed at `115/100` for solves and evaluations and failed at `116/100`. A missing Flat-NoPrior cell and a zero eligible valid-prior denominator failed. `tests/test_u5_foundation_g0.py:1099` · `tests/test_u5_foundation_g0.py:1135` · `tests/test_u5_foundation_g0.py:1162` |
| P1-1 · Huber tails | **Pass.** Signed `1e12` and `1e306` tails matched analytic log mass. The CDF returned `0` and `1` at the respective infinities. `tests/test_u5_foundation_g0.py:446` |
| P1-2 · Positional attribution and donor overlap | **Open.** On both engines, the exact duplicate and truncated probes produced `assessed_n=2`, bound only positions 11 and 15, and excluded fallback positions 3 and 7 and training ID `ev_2_0`. Complete unique IDs bound exactly `{"ev_2_11", "ev_2_15"}`. Donor overlap was blocked before gauge or EB solves. The synthesized-ID collision above remains. `tests/test_u5_engines_g0.py:1367` · `tests/test_u5_engines_g0.py:1668` · `u5_adaptive_flat.py:578` |
| P1-3 · Archive restoration | **Pass.** Both engines restored archived `p=1` in zero solves despite live `p=5` and held-out responses changing to `99`. Exact-key retirement blocked reuse. `tests/test_u5_engines_g0.py:1423` |
| P1-4 · Fragment limit | **Pass.** Six undeclared AST parameter coordinates were accepted and seven were rejected. `tests/test_u5_engines_g0.py:767` |
| P1-5 · Evaluation exhaustion | **Pass.** Each arm made 17 solves and 17 objective calls, scored zero candidates, and abstained with `budget_exhausted=True`. `tests/test_u5_engines_g0.py:1475` |
| P1-6 · Seed isolation | **Pass.** All 48 U5 seeds were disjoint from all 164 sealed U4 seeds, including the 48 nonzero scale-offset seeds. `tests/test_u5_foundation_g0.py:893` · `u5_benchmark_worlds.py:1171` |
| AdaptiveFlat parity | **Pass.** Both engines evaluated the upgraded donor first, skipped fitting the older donor, and updated in eight solves with deployed RMSE `0`. Direct and EB relation retention passed. `tests/test_u5_engines_g0.py:1061` · `tests/test_u5_engines_g0.py:1492` |
| U4 isolation | **Pass.** The diff from `48a8a5bf59c8d9ceeb5abc5b564d621de7e40fe2` listed 23 paths and zero sealed U4 files. Four routing cases used a read-only `tmp_path` stand-in with assertions unchanged. `tests/test_u4_core_contracts.py:1204` |
| G0 receipt integrity | **Pass.** Fresh replay matched the committed JSON except for timestamp and elapsed time. The manifest and all eight module SHA-256s matched. The on-disk receipt and all eight modules were byte-identical to their `HEAD` blobs. `scripts/run_u5_g0_receipts.py:499` · `g0_receipts.json:6` · `g0_receipts.json:137` |