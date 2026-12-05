## Overall Tier-1 Confirmation Verdict — `FAIL`

On clean `HEAD` `c238e75136c68385d7da801fe083783a39df35b3`, both engines rejected the original parameter fault, and the exact scoped-row probe passed. Two adjacent cases still issued incorrect receipts. The four-file regression suite passed **138/138**, and the fresh in-memory G0 replay passed **12/12**. No repository files changed and neither performance sweep ran.

### Remaining P0 Findings

- **P0-1 — A decoded guard change can still issue a receipt and pass closure.** I changed only the decoded threshold from `2.5` to `2.5000000000000004`. That moved the boundary row from the prior to fallback and changed its prediction from `4` to `1`. The stock decoder rejected the assessment. Under the fault, the shared authorizer issued a receipt with RMSE `0`, and `closure_authorized` returned `True` both under the fault and after restoring the stock decoder. Both checks compare a digest that rounds thresholds to eight decimal places, while execution compares the unrounded value. This is a decoder-fault finding, not a stock-codec failure. `u5_prior_quarantine.py:52–69` · `u5_adaptive_flat.py:508–515,567–577` · `u5_shared_proposer.py:2054–2068`

### Remaining P1 Findings

- **Scoped receipt attribution still fails when row IDs are incomplete or nonunique.** With the stock decoder, both engines updated and issued `assessed_n=2` receipts. With complete IDs they named `ev_2_11` and `ev_2_15`. With one held-out ID duplicated from a training row, they instead hashed `ev_2_3`, `ev_2_7`, and `ev_2_11`, including both fallback-only rows. A 16-row public batch supplying only the first 12 IDs produced a receipt naming only `ev_2_0`, a fallback-only training row. The frozen generator supplies complete unique IDs, so this does not invalidate the exact frozen-input probe. `u5_tree_engine.py:100–118` · `u5_shared_proposer.py:2092–2099` · `u5_adaptive_flat.py:523–535,546–549` · `u5_benchmark_worlds.py:1065–1074`

### Verified checklist

`u5_*.py` paths are relative to `src/hegel_machine/u5/`.

| Check | Outcome and evidence |
|---|---|
| **P0-1 — Partial** | Both `WithPrior` engines reached verification with unchanged masks and faulted RMSE `0` for authored `p=4` decoded as `p=1`. Both abstained and issued **zero receipts**. Both also rejected individual `shared_ref` faults in the shared parameter, override, gauge, and residual coefficient, with **zero new receipts**. Closure rejected those parameter faults and guard changes that changed the digest. The same-digest guard case above remains open. The aliased-role `x2` residual regression passed. `u5_adaptive_flat.py:380–468,508–515,552–577,1861–1885` · `u5_tree_engine.py:1794–1818` · `tests/test_u5_engines_g0.py:1264–1360,1532–1558` |
| **P0-2 — Pass** | A receipt for `p=1` rejected both `p=9` and `nextafter(1,2)`. Neither engine minted a receipt for the unassessed `p=4`. `u5_prior_quarantine.py:404–452` · `tests/test_u5_foundation_g0.py:759–804` |
| **P0-3 — Pass** | All **192 worlds** had one 64-hex package ID per regime and **three IDs total**, with P2 and P4 sharing one. Neutral role permutations and Event-12 IDs held. `u5_benchmark_worlds.py:653–674,1065–1074,1129–1151` |
| **P0-4 — Pass** | The 32-lineage fixture passed exactly `115/100` for solves and evaluations. `116/100`, a missing Flat-NoPrior cell, and a zero eligible valid-prior denominator failed. `u5_gate_evaluator.py:218–240,311–341,399–447,462–474` |
| **P1-1 — Pass** | Signed `1e12` and `1e306` tails matched the analytic log mass. The CDF returned `0` and `1` at the respective infinities. `u5_coding_and_eb.py:1103–1128,1184–1211` |
| **P1-2 — Pass** | Both arms blocked held-out donor overlap before any gauge or EB solve. In the exact scoped probe, fallback executed on `ev_1_3` and `ev_1_7`. The receipt reported `assessed_n=2` and its recomputed digest bound **only** `ev_1_11` and `ev_1_15`. Broader provenance still blocked transfer on either fallback-row or ancestor overlap. `u5_adaptive_flat.py:487–535,958–974` · `u5_prior_quarantine.py:72–89,149–165,719–736` · `tests/test_u5_engines_g0.py:1367–1416,1561–1607` |
| **P1-3 — Pass** | Both restored archived `p=1` in **zero solves** despite the live `p=5` replacement and held-out responses changing from `1` to `99`. Exact-key retirement blocked reuse. `tests/test_u5_engines_g0.py:748–764,887–901,1423–1468` |
| **P1-4 — Pass** | Six undeclared AST parameter coordinates were accepted and seven were rejected. `u5_shared_proposer.py:469–479,874–886` · `tests/test_u5_engines_g0.py:767–787` |
| **P1-5 — Pass** | At the one-evaluation cap, each arm made **17 solves and 17 objective calls**, scored zero candidates, and abstained with `budget_exhausted=True`. `u5_coding_and_eb.py:1514–1575` · `tests/test_u5_engines_g0.py:1475–1485` |
| **P1-6 — Pass** | All **48 U5 seeds** were disjoint from all **164 sealed U4 seeds**, including the 48 nonzero scale-offset seeds. `u5_benchmark_worlds.py:1171–1245` · `scripts/u4_benchmark_worlds.py:642–656` |
| **AdaptiveFlat parity — Pass** | Both arms evaluated the upgraded donor first, never fit the older donor, and updated in **eight solves** with deployed RMSE `0`. Upgrade minting, direct and EB `relation_id` retention, and archive restoration regressions passed. `tests/test_u5_engines_g0.py:1015–1115,1423–1468,1488–1529` |
| **U4 isolation — Pass** | The diff from merge-base `48a8a5bf59c8d9ceeb5abc5b564d621de7e40fe2` listed **23 paths and zero sealed U4 files**. Four U4 routing cases used a read-only `tmp_path` stand-in with all assertions unchanged. `tests/test_u4_core_contracts.py:1204–1222` |
| **Receipt integrity — Pass** | The **12/12** replay matched the committed receipt except for timestamp and elapsed time. The manifest SHA-256 and all **eight module SHA-256s** matched. The on-disk receipt and all eight modules were byte-identical to their `HEAD` blobs. `scripts/run_u5_g0_receipts.py:499–554` · `g0_receipts.json:5–6,137–161` |