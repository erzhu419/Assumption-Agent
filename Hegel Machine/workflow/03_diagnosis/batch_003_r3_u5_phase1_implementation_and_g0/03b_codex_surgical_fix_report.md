Neon handoff for `59060ea0d`. Implemented all four P0 fixes, all six P1 fixes, and all three AdaptiveFlat parity fixes. Both engines now score, assess, and predict from the decoded bitstream. Prior deployment and donor reuse require exact registry authority. Flat restores validated archived models, and Tree’s Event 4 propagation regression verifies the public sibling gauge and guard mapping.

**Verification passed.** The required pytest command passed **124 tests** across U5 foundation (27), U5 engines (34), U4 core contracts (48), and U4 benchmark worlds (15). `git diff --check` passed, and `git diff --name-only exp/hegel-u4-perf-t2400` matched **zero sealed U4 files**. No `u5dev` or `u5conf` performance sweeps ran.

The regenerated [g0_receipts.json](/tmp/hegel-u5-phase1-post-audit/g0_receipts.json) records **12/12 G0 checks passing**, with all eight module hashes verified, **164 sealed U4 seeds checked**, and **48 unique U5 lineage digests**. The five-arm smoke recorded **0 violations across 48 noninterference audits**. Tree WithPrior and Flat WithPrior each scored `0.6827`. The smoke recorded zero retroactive propagations and zero false-relation revocations. The targeted propagation regression passed separately. The new receipt is under `/tmp` to honor the whitelist.

**Exact changed files**

```text
scripts/run_u5_g0_receipts.py
src/hegel_machine/u5/u5_adaptive_flat.py
src/hegel_machine/u5/u5_benchmark_worlds.py
src/hegel_machine/u5/u5_coding_and_eb.py
src/hegel_machine/u5/u5_gate_evaluator.py
src/hegel_machine/u5/u5_prior_quarantine.py
src/hegel_machine/u5/u5_shared_proposer.py
src/hegel_machine/u5/u5_tree_engine.py
tests/test_u5_engines_g0.py
tests/test_u5_foundation_g0.py
```