01_handoff_u6_phase1_build.md文档u6_g0_receipts.json代码18_codex_zero_p0_report.md文档

Round 6 (`batch_014_u6_phase1_build_and_g0`) — Post-Build Implementation, Directed-Rounding Numerical Backend, 14/14 Pinned G0 Receipts, & Tier-1 Codex `0 P0 / 0 P1 / 0 P2` Audit Review (`GO_U6DEV` Request).

Exact pushed GitHub pins on branch `paper2/hegel-u6-budgeted-aufhebung` (`https://github.com/erzhu419/Assumption-Agent`):
- Executable Code Commit: `5415c73aca04154287ef3a250894b022b5068148` (`src/hegel_machine/u6/`, `scripts/run_u6_g0_receipts.py`, `tests/test_u6_*.py`)
- Pinned 14/14 G0 Receipts Commit: `2e352f7e41f75401dfa5f2b186dad3f94febfaab` (`workflow/02_implementation/u6_g0_receipts.json`, `sha256 = c2faa5525de7f6ce87311bf0a81c9912e3beb2c6516f7e0e5d97891553e82a7d`, `manifest_sha256 = a61f89cf1fe875ca517d880e44376616fe04eff181dc84a189c92d4a5da1e29a`)
- Handoff & Tier-1 Sign-Off Commit: `11ea3038b2bbdaaf438b97ecd546a36a2f1f8054`
- Hard Double Isolation: 0 edits to sealed Paper-1 U4 or sealed Paper-2 U5 (`274730ce7`).
- Strict Seed Discipline: 0 `u6dev` (`30550000+`), 0 `u6conf` (`30650000+`), and 0 `u6real` (`30750000+`) lineages opened; ONLY public G0/smoke/calibration fixtures (`30450000+`) executed.

Attached are: (1) `01_handoff_u6_phase1_build.md` (module summary & Round-5 Section-5 compliance matrix), (2) `u6_g0_receipts.json` (14/14 PASS deterministic receipts), and (3) `18_codex_zero_p0_report.md` (independent Tier-1 Codex `read-only` confirmation `0 P0, 0 P1, 0 P2, verdict: milestone_passed` after monotonic 5-pass convergence from `11 P0 / 7 P1 / 1 P2 -> 0 P0 / 0 P1 / 0 P2`).

Please audit the exact pinned implementation at `5415c73aca04154287ef3a250894b022b5068148` against `U6_FROZEN_SPEC_v5.md` and your 7 Round-5 Section-5 binding code-stage requirements, and return your structured verdict (`VERDICT: GO_U6DEV`, `P0_COUNT: 0`, `P1_COUNT: 0`, `GO_U6DEV: true` authorizing ONLY the 320-run Track-A `u6dev` diagnostic sweep while keeping `u6conf` and `u6real` strictly locked — OR any concrete remaining code/numerical/receipt blocker).

# VERDICT: REVISE_PHASE1_CODE

**P0_COUNT: 0 · P1_COUNT: 2 · GO_U6DEV: false**

I cannot authorize the 320-run u6dev sweep on **5415c73aca04154287ef3a250894b022b5068148**. I found **two concrete P1 implementation-contract defects**, both independently reproduced:

1. **Scoped template retirement expires when the deployment epoch changes, even when the registered scope remains unchanged.**
2. **The main-event scheduler does not implement the frozen allocation and stopping rules.** This has two separately reproduced manifestations: active-query continuation resets phase quotas, and Phase 2 uses an unregistered early-exit condition.

**The directed-rounding numerical backend passes this review.** The remaining work is a bounded implementation correction. I am not recommending another blueprint revision, a new benchmark, or performance tuning.

YAML

`VERDICT: REVISE_PHASE1_CODE
P0_COUNT: 0
P1_COUNT: 2
GO_U6DEV: false

reviewed_code_commit: 5415c73aca04154287ef3a250894b022b5068148
reviewed_receipts_commit: 2e352f7e41f75401dfa5f2b186dad3f94febfaab
reviewed_handoff_commit: 11ea3038b2bbdaaf438b97ecd546a36a2f1f8054
authoritative_spec: U6_FROZEN_SPEC_v5

blocking_findings:
  - U6-R6-P1-01_scoped_retirement_persistence
  - U6-R6-P1-02_frozen_main_event_scheduler

authorize_u6dev_now: false
authorize_u6conf_now: false
authorize_u6real_now: false`

## 1. What I verified independently

### Provenance and isolation

I retrieved the implementation from the exact executable pin and verified the downloaded source, test, script, and specification files against their Git blob hashes. The approved v5 specification matches SHA-256:

纯文本

`9d419b5461cfb6478a734854762e0d42574dcaa8e0c4c20c8035a111aab8ba40`

The attached receipt and the receipt retrieved from 2e352f7e… both match:

纯文本

`c2faa5525de7f6ce87311bf0a81c9912e3beb2c6516f7e0e5d97891553e82a7d`

The manifest recomputed from the retrieved executable code matches:

纯文本

`a61f89cf1fe875ca517d880e44376616fe04eff181dc84a189c92d4a5da1e29a`

The repository comparisons show no executable changes between the stated code pin and the handoff/archive pin, and no changes to sealed U4/U5 paths in the reviewed base-to-handoff comparison. The remote Tier-1 sign-off also matches the attached report. These are authentic artifacts of the stated implementation. [Code-to-handoff comparison](https://github.com/erzhu419/Assumption-Agent/compare/5415c73aca04154287ef3a250894b022b5068148...11ea3038b2bbdaaf438b97ecd546a36a2f1f8054) · [Sealed-base comparison](https://github.com/erzhu419/Assumption-Agent/compare/274730ce783214733a72c61e680ab333718a9f16...11ea3038b2bbdaaf438b97ecd546a36a2f1f8054) · [Pinned receipt](https://github.com/erzhu419/Assumption-Agent/blob/2e352f7e41f75401dfa5f2b186dad3f94febfaab/Hegel%20Machine/workflow/02_implementation/u6_g0_receipts.json)

### Execution checks and their limits

In this audit:

- **All seven foundation pytest tests passed.**
- **Thirteen original G0 check functions passed on replay.**
- For **G0 #10**, I checked the AST restrictions and sanitized learner interface locally and verified repository isolation separately through GitHub comparisons. I did not represent this as a native full-checkout replay of that Git-dependent function.
- The additional reproductions used **handcrafted inputs or already-public G0/smoke seeds only**. No u6dev, u6conf, or u6real performance sweep was executed.
- The audited source files and pinned receipt remained unchanged.

There was one harmless cross-environment difference in the replayed receipt details: the **non-certifying GL16 diagnostic** was 1.1570608916342329, versus pinned 1.157060891634233, a one-ULP difference. The certified enclosure and acceptance decision agreed. Thus I do **not** claim that every non-timing receipt field reproduced bit-for-bit on this host. This does not constitute a numerical blocker. [G0 numerical fixture](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/scripts/run_u6_g0_receipts.py#L1069)

The distinction matters: **the existing tests pass, but they do not cover the two contract failures below.**

---

## 2. U6-R6-P1-01 — Scoped retirement does not survive an epoch change

### Frozen requirement

V5 explicitly requires retirement keyed by:

纯文本

`(template_id, domain_id, scope_guard_digest)`

It separately requires domain_epoch_id to advance when predictor, parameter, routing, dependency, or support bindings change. Therefore, **an epoch increment is not equivalent to a change in registered mathematical scope**. [V5 retirement contract, line 124](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v5.md#L124) · [V5 epoch contract, line 66](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v5.md#L66)

### Actual implementation

u6_prior_quarantine.py implements retirement with the current epoch:

Python

`def is_template_retired(self, template_id, domain_id, epoch_id):
    return (template_id, domain_id, f"epoch_{epoch_id}") \
        in self.retired_template_scopes

def retire_template_scoped(self, template_id, domain_id, epoch_id):
    self.retired_template_scopes.add(
        (template_id, domain_id, f"epoch_{epoch_id}")
    )`

Successful revocation calls this epoch-based retirement. A later epoch therefore makes the retirement lookup miss, even though the same template, domain, and registered scope remain in force. [Retirement lookup/insertion, line 559](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/src/hegel_machine/u6/u6_prior_quarantine.py#L559) · [Revocation call, line 647](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/src/hegel_machine/u6/u6_prior_quarantine.py#L647)

The revoked directed edge remains blocked. However, the proposer enumerates templates independently and admits them through is_template_publicly_applicable. Consequently, the target template can return as an ordinary prior candidate without reopening its edge. [Template enumeration, line 662](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/src/hegel_machine/u6/u6_shared_proposer.py#L662)

### Independent reproduction

A seed-free registry fixture reproduces the defect directly:

Python

`t = PublicPriorTemplateSpec(
    "T", "v1", 8, (0, 1), "D", "high", 0, None
)
r = PublicPriorRelationSpec(
    "r", "T", "T", "D", "high", 0
)
registry = PriorQuarantineRegistry(
    PublicPriorPackage("fixture", (t,), (r,))
)

registry.revoked_relations.add("r")
registry.retire_template_scoped("T", "D", 2)`

Observed behavior:

| Epoch | Registered scope | Template retired | Template applicable | Edge applicable |
| --- | --- | --- | --- | --- |
| 2 | high | True | False | False |
| 3 | high | **False** | **True** | False |

I also reproduced it on the **registered public smoke world, seed 30450000, P3**, in both U6_Tree_WithPrior and AdaptiveFlat_WithPrior:

| Public event | Registered support | Epoch | Template | Observed state |
| --- | --- | --- | --- | --- |
| E05, A1 high | S_high | 1 | G_0 | Retired; inapplicable |
| E06, A1 high | S_high | 2 | G_0 | **Applicable again** |
| E04, B1 abundant | B1 high support | 0 | G_1 | Retired; inapplicable |
| E14, B1 terminal | Same B1 high support | 1 | G_1 | **Applicable again** |

**Evidence boundary:** this smoke reproduction did not actually refit the revived templates; scheduler early exit prevented those fits. I am therefore reporting **loss of retirement persistence and restored eligibility**, not demonstrated utility inflation, extra expenditure, edge revival, or false certification.

### Why this is P1

This violates a precise, binding quarantine rule and can change future candidate eligibility and expenditure. It also separates historical retirement records from current execution eligibility.

It is **not P0** on the evidence observed: the defect does not itself grant donor authority, issue a certificate, or reopen the revoked relation.

### Required closure

Use the frozen stable scope identity for retirement and ledger matching. Preserve retirement across:

- Predictor or parameter changes.
- Routing and dependency changes.
- Repeated sampling and TRAIN-envelope changes within the same registered scope.

A genuinely different domain or registered scope must retain its separately defined applicability. The repair should not turn scoped retirement into a global template ban.

The current G0 scope fixture checks “inactive at epoch 0, active at epoch 1” and the P3 truth denominator. It does not check persistence **after retirement** across subsequent epochs. Add that regression. [Current G0 scope coverage, line 1088](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/scripts/run_u6_g0_receipts.py#L1088)

---

## 3. U6-R6-P1-02 — The main-event scheduler differs from frozen B.4

I count this as **one scheduler-contract P1 with two independently demonstrated manifestations**. Both must be closed.

### A. Active-query continuation resets per-event phase quotas

The frozen scheduler specifies:

- Phase 1: at most **14 solves**, comprising at most **4 active-transfer** and **10 Tier-1** solves.
- Phase 2: at most **6 prior solves**.
- The common event ceiling remains **36 total solves**. [V5 main-event scheduler, line 191](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v5.md#L191)

Both engines can call propose_for_domain twice in a single event: once before an active query and once after receiving the query rows. They retain the global EventBudgetTracker, but the proposer resets its local phase counters on every invocation:

纯文本

`phase1_solves = 0
active_refit_solves = 0
tier1_solves = 0
prior_solves = 0`

The relevant locations are:

| Component | Exact locations |
| --- | --- |
| Phase counter initialization | u6_shared_proposer.py:553, :561, :620, :683 |
| Flat’s two calls within one event | u6_adaptive_flat.py:395, :426 |
| Tree’s two calls within one event | u6_tree_engine.py:450, :482 |

[Proposer phase counters](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/src/hegel_machine/u6/u6_shared_proposer.py#L553) · [Flat active-query continuation](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/src/hegel_machine/u6/u6_adaptive_flat.py#L395) · [Tree active-query continuation](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/src/hegel_machine/u6/u6_tree_engine.py#L450)

#### Independent reproduction

I replayed a single handcrafted six-row scarce event using the real engines and real fitter, with a callback supplying four active-query rows. Instrumentation only logged the actual fits; it did not replace optimizer outputs.

The result also holds with **only one active target relation**, so it does not depend on placing six target relations on one domain.

| Engine | Queries | Total solves | Prior solves | Fresh Tier-1 solves | Reported contract errors |
| --- | --- | --- | --- | --- | --- |
| AdaptiveFlat_WithPrior | 1 | 36 | **12** | **20** | [] |
| U6_Tree_WithPrior | 1 | 36 | **12** | **20** | [] |

The first proposer invocation performs:

纯文本

`10 Tier-1 + 6 prior + 1 Tier-2 = 17 solves`

The continuation performs:

纯文本

`10 Tier-1 + 6 prior + 3 Tier-2 = 19 solves`

The global total remains 36, while the registered phase allocations are exceeded. This explains why a global budget check and contract_errors == [] can both pass.

**Equal total caps do not establish compliance with the prospectively fixed prior share.** The six-solve limit is part of the scientific intervention, particularly for the P3 cost comparison.

### B. Phase-2 early exit substitutes a residual threshold for the registered screening comparison

The frozen Phase-2 rule says to exit once target relations are tested **and remaining priors score below the best baseline**.

The code instead uses:

Python

`if (
    not rels_here
    and not _has_untested_rel()
    and _best_overall_rob() <= 0.28 * U6_TOL
):
    break`

There is no comparison between the remaining prior’s screening score and the baseline’s screening score in that condition. [Frozen rule, line 193](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v5.md#L193) · [Implemented rule, line 688](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/src/hegel_machine/u6/u6_shared_proposer.py#L688)

This is an observable decision change. I independently reproduced it with:

Python

`X = np.random.default_rng(30450100).uniform(-1, 1, (18, 4))
y = 0.06 * X[:, 0] * X[:, 1]`

Supply one applicable bilinear prior, type_id=8, roles=(0,1), no relations, and no active concepts.

| Quantity | Reproduced value |
| --- | --- |
| Fitted constant baseline’s robust error | 0.01008353047500881 |
| Constant baseline screening score | -0.012112717704423848 |
| Remaining bilinear prior screening score | **-0.004000540462627351** |
| Actual prior fits | **0** |
| Actual total solves | **1** |

The prior has the better public screening score, but Phase 2 exits because the constant baseline already clears the absolute residual threshold.

A residual-based stopping policy could be a legitimate alternative design. It is not the policy frozen in v5. Its symmetry across Tree and Flat does not remove that specification mismatch.

### Required closure

Restore the registered event-level scheduler:

1. Carry the phase-allocation state across the entire event, including active-query continuation.
2. Enforce the registered prior, active-transfer, Tier-1, and total Phase-1 quotas across all invocations.
3. Implement the registered Phase-2 screening comparison.
4. Log or assert the phase counts so the two reproduced paths cannot silently return an empty contract-error list.
5. Cover both engine families and the matched-revision arm through the shared scheduling path.

Preserve the common total budgets, decoded decision semantics, closed grammar, and assessment isolation. These fixes require no development-set performance search.

---

## 4. Disposition of the seven Round-5 binding requirements

| Binding requirement | Round-6 finding |
| --- | --- |
| **1. Genuinely outward-enclosing elementary-function backend** | **Closed on this pin.** Directed Decimal arithmetic and explicit remainder constructions replace ordinary libm certification. |
| **2. Enclosure preserved through helper operations** | **Closed.** Exact Fraction conversion, directed interval operations, rational Gram inversion, kink splitting, and convex-corner projection bounds are implemented coherently. |
| **3. Exact/direct squared-threshold comparison** | **Closed.** Acceptance uses exact rational or downward Decimal squared bounds against 0.090601; displayed roots do not decide acceptance. |
| **4. Downward-enclosed reported square root** | **Closed.** The final float is checked using exact rational squaring and stepped downward when necessary. |
| **5. Complete accounting and frozen budget execution** | **Fitter accounting passes; scheduler compliance remains open.** Initializer/endpoint and surrogate charges are present, but event-level phase quotas reset after active queries. |
| **6. Registered-scope preservation in execution and ledgers** | **Open.** Epoch-based retirement does not implement the registered scope key. |
| **7. Exact-pin receipts and post-build audit** | **Artifact provenance verified.** The existing receipts accurately identify the reviewed implementation, but their coverage does not establish closure of findings 01 and 02. New code requires new receipts and a bounded audit. |

### Numerical findings that are now settled

The numerical review included source-level examination and focused execution checks. It reproduced:

- TB5-versus-Duffing exact squared residual
  $$
\frac{233006427225859}{4748703500000000},
$$
  correctly rejected.
- TB5-versus-bilinear exact squared residual
  $$
\frac{299239129}{234375000},
$$
  correctly accepted.
- Rational-pair interval lower enclosure: **0.9751902861736511**.
- All **15 Stage-2 certificates**, with minimum **0.3170869122625916**.
- The negative-binary-tanh and downward-square-root regressions.

The review also exercised 5,397 elementary-function point-enclosure checks against high-precision references under ambient Decimal precisions 6, 28, and 60, with no failures. Those checks support the source-level enclosure analysis; they do not replace it. The implementation’s acceptance path uses the certified bounds rather than raw GL16 diagnostics. [Numerical backend](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/src/hegel_machine/u6/u6_interval_cert.py) · [False-prior constructor](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/src/hegel_machine/u6/u6_benchmark_worlds.py#L149)

**I found no reason to reopen the approved numerical design or require another numerical test campaign.**

## 5. Remaining fairness and authority assessment

Outside the two findings, I found no additional concrete P0/P1 blocker in the reviewed paths:

- Learner-facing prior packages omit private truth labels and false-prior certificate metadata.
- Assessment rows remain separated from fitting and winner selection.
- Consumed assessment blocks bind row identities and data; duplicate issuance is rejected.
- Attempt numbers are assigned before assessment outcomes and persist across epochs.
- Scarce predictions remain uncertified and cannot become donors or incumbent fallbacks.
- Retroactive changes invalidate authorization and produce trial predictions.
- Ordinary Flat retains full main-event budget access.
- Tree and matched revision use the bounded retroactive reservation policy.
- The gate evaluator distinguishes joint IUT success from standalone Holm-adjusted endpoint claims.

These conclusions concern the reviewed code contracts and public verification fixtures. They establish no U6 performance advantage. [Quarantine implementation](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/src/hegel_machine/u6/u6_prior_quarantine.py) · [Gate evaluator](https://github.com/erzhu419/Assumption-Agent/blob/5415c73aca04154287ef3a250894b022b5068148/Hegel%20Machine/src/hegel_machine/u6/u6_gate_evaluator.py)

The observed defects also do **not** establish intentional comparator weakening. The scheduler defect is shared, and the retirement defect occurs in both Tree and Flat. Their significance is that the executable intervention differs from the prospectively registered one.

## 6. Finite exit criteria before GO_U6DEV

I recommend one bounded correction-and-freeze pass with the following completion criteria:

1. **Close scoped retirement persistence.**
Use the stable registered-scope key in retirement, applicability, and ledger matching. Add regressions for same-scope epoch changes and for continued availability on genuinely different scopes.
2. **Close both scheduler manifestations.**
Preserve event-level phase counters through active queries; implement the registered Phase-2 screening stop. Add the demonstrated quota and better-screened-prior cases to the existing G0 coverage.
3. **Re-run public verification on the corrected pin.**
Run the existing tests plus the focused regressions and all 14 named G0 checks. Preserve the prior artifacts. Record the new executable commit, receipt SHA-256, manifest hash, and runtime versions.
4. **Obtain the bounded read-only sign-off.**
Have Tier 1 verify these changed paths, their regressions, and receipt provenance; return the exact pinned closure for Tier-2 review.

This is **REVISE_PHASE1_CODE**, not REVISE_BLUEPRINT. The frozen v5 requirements already specify the behavior needed to close both findings.

Throughout that pass, keep:

- **u6dev unopened** pending the subsequent sign-off.
- **u6conf strictly locked.**
- **u6real strictly locked.**
- Sealed U4 and U5 unchanged.

A subsequent GO_U6DEV can authorize the requested **16 lineages × 4 regimes × 5 arms = 320 Track-A diagnostic runs**. This response does not authorize them.

### Final convergence declaration

YAML

`tier2_review: U6_ROUND6_PHASE1_IMPLEMENTATION_AND_G0

reviewed_code_commit: 5415c73aca04154287ef3a250894b022b5068148
reviewed_receipts_commit: 2e352f7e41f75401dfa5f2b186dad3f94febfaab

severity:
  P0: []
  P1:
    - id: U6-R6-P1-01
      finding: retirement_key_uses_mutable_epoch_instead_of_registered_scope
    - id: U6-R6-P1-02
      finding: frozen_main_event_scheduler_not_preserved
      manifestations:
        - active_query_continuation_resets_phase_quotas
        - phase2_early_exit_replaces_registered_screening_comparison

numerical_backend_review: passed
receipt_provenance_review: passed

new_direction_proposed: false
disagreement_status: substantive_disagreement_with_Tier1_zero_P1_conclusion
goal_achieved: false

verdict: REVISE_PHASE1_CODE
GO_U6DEV: false
u6conf_locked: true
u6real_locked: true`

**The next step is to repair the stable-scope retirement key and restore the frozen event-level scheduler, then re-pin the code and G0 receipts.**
