**All 4 remaining P0s and all 5 remaining P1s passed local verification.** The requested suite passed **21/21**, including all 14 G0 checks. A separate in-memory verification reproduced the nine re-audit cases against the repaired code.

The patch is uncommitted on `75ca002a1e06aabd0ad6b8cc78327a6847fcc5a5`. Its executable baseline matches audited commit `92c259cad38344801170f5d1bc697ae02fc2eca3`. The diff contains exactly the eight whitelisted files, with zero sealed U4/U5 or protected workflow changes. Execution used only public G0 and smoke lineages.

### Fixes by finding

| Finding | Change and evidence |
|---|---|
| **P0-6** | Certification now requires the ordered UIDs and canonical float64 data hash of the active consumed block. Issuance spends the token before scoring. New batches and epoch transitions invalidate pending tokens. G0 #6 rejects never-consumed, modified, reshaped, relabeled, stale, and replayed blocks. [Evidence store](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_prior_quarantine.py:336>) · [G0 #6](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/scripts/run_u6_g0_receipts.py:525>) |
| **P0-7** | Both engines compare planned routing and dependency digests before assessment and verify the routed concept exists at prediction time. Tree also checks ancestor existence and origin-receipt identity. Both engines certified the repeated-route fixture at epochs `0, 1, 2`. [Tree](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_tree_engine.py:505>) · [Flat](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_adaptive_flat.py:435>) |
| **P0-8** | Both engines recheck public applicability at the assessment epoch, and the registry enforces it for direct calls. The exact Type-15 reproduction returned `UNASSESSED` with `relation_scope_expired_at_epoch` in both engines. Neither registry revoked the relation or retired its template. [Registry](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_prior_quarantine.py:572>) · [Reproduction](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/scripts/run_u6_g0_receipts.py:651>) |
| **P0-11** | Track A enforces exactly 32 confirmation or 16 explicit development lineages. Track B enforces exactly 16 and returns an explicit verdict. Both reject malformed inputs. Track A validates all four P2/P4 count pairs. All four requested negative fixtures returned `FAIL` in G0 #12 and foundation tests. [Track A](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_gate_evaluator.py:241>) · [Track B](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_gate_evaluator.py:485>) · [Foundation tests](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/tests/test_u6_foundation_g0.py:280>) |
| **P1-3** | The manifest includes numeric high and low boxes, all four guard constants, and the frozen parameter step. Independently mutating numeric `high_box` or `U6_GUARD_STEP` changed its SHA-256. [Manifest](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_manifest.py:961>) · [Mutation checks](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/scripts/run_u6_g0_receipts.py:860>) |
| **P1-4** | G0 #1 mutates latent parameters, probe labels, private prior validity, certificate bounds, and package ID. Both worlds share the public rows, public prior, and active-query oracle. All five arms matched across event telemetry, deployment state, receipt histories, revocations, and concept archives. Independent fault injection confirmed the check catches a leaked retired scope and a changed auxiliary charge. [G0 #1](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/scripts/run_u6_g0_receipts.py:140>) |
| **P1-5** | G0 #8 recursively inspects U5 manifest containers, expands suite seed schedules, calls U5’s canonical `manifest_sha256()`, and hashes the sealed U4 executable world specification. Injected nested-seed and canonical-digest collisions both triggered assertions. [G0 #8](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/scripts/run_u6_g0_receipts.py:821>) |
| **P1-6** | The fit interface accepts `max_ls_override` and retains SciPy’s optimizer message. With `maxls=1`, both real restarts returned `success=False` and `ABNORMAL: `. The fit became `OPT_TRUNCATED` and revocation returned `UNASSESSED`. The budget, iteration-limit, and failed-fit controls also passed. [Fit implementation](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_coding_and_eb.py:847>) · [G0 #11](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/scripts/run_u6_g0_receipts.py:1157>) |
| **P1-7** | G0 #13 asserts the registered-scope counts for every arm. WithPrior arms revoked `2/2` false relations on Track A and `1/1` on Track B, with `0/7` valid priors destroyed on each. NoPrior counts were zero. The original certified `C_low` receipt remained addressable after E06. [Ledger assertions](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/scripts/run_u6_g0_receipts.py:1367>) · [Ancestor check](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/scripts/run_u6_g0_receipts.py:1395>) |

### Verification output

The requested pytest command ran with single-threaded BLAS and cache writes disabled.

```text
collected 21 items

tests/test_u6_foundation_g0.py .......                                   [ 33%]
tests/test_u6_engines_g0.py ..............                               [100%]

============================= 21 passed in 20.18s ==============================
```

The separate targeted verification exited `0` with this output.

```text
P0-6 PASS consumed block matched once; never-consumed, tampered, renamed, stale and replayed blocks rejected
P0-7 PASS {'U6_Tree_NoPrior': [0, 1, 2], 'AdaptiveFlat_NoPrior': [0, 1, 2]}
P0-8 PASS {'U6TreeEngine': 'UNASSESSED', 'AdaptiveFlatEngine': 'UNASSESSED'}
P0-11 PASS A n=33 / A 17 of 16 / B n=17 / B bad vector: FAIL FAIL FAIL FAIL
P1-3 PASS numeric high_box and guard-step mutations changed a61f89cf1fe875ca517d880e44376616fe04eff181dc84a189c92d4a5da1e29a
P1-4 PASS full learner states equal across 5 arms
P1-5 PASS U4 spec and U5 canonical digests distinct; nested U5 seed and canonical digest collisions detected
P1-6 PASS [(False, 'ABNORMAL: '), (False, 'ABNORMAL: ')] OPT_TRUNCATED -> UNASSESSED
P1-7 PASS track_a all 5 arms checked; (prior, revoked, false total, destroyed, valid total) [('NoPrior', 0, 0, 0, 0), ('WithPrior', 2, 2, 0, 7)]
P1-7 PASS track_b all 5 arms checked; (prior, revoked, false total, destroyed, valid total) [('NoPrior', 0, 0, 0, 0), ('WithPrior', 1, 1, 0, 7)]
P1-7 PASS original certified C_low addressable after E06
```

`git diff --check` exited `0` with no output. `git diff --stat` returned:

```text
 Hegel Machine/scripts/run_u6_g0_receipts.py        | 322 +++++++++++++++++----
 .../src/hegel_machine/u6/u6_adaptive_flat.py       |  23 +-
 .../src/hegel_machine/u6/u6_coding_and_eb.py       |  12 +-
 .../src/hegel_machine/u6/u6_gate_evaluator.py      | 215 ++++++++------
 Hegel Machine/src/hegel_machine/u6/u6_manifest.py  |   8 +
 .../src/hegel_machine/u6/u6_prior_quarantine.py    | 109 +++----
 .../src/hegel_machine/u6/u6_tree_engine.py         |  37 ++-
 Hegel Machine/tests/test_u6_foundation_g0.py       |  52 ++++
 8 files changed, 572 insertions(+), 206 deletions(-)
```

The existing receipt still hashes to `b849a6d430b1d9c079501a3d1ea5e6ec735e21d850eccd9e209c9ad7abd88b19`. Exact-pin receipt regeneration and independent read-only sign-off remain with Neon.