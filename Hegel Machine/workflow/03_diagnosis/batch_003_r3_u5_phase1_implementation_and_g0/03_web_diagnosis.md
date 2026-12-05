g0_receipts.json代码07_codex_signoff_pass.md文档01_phase1_audit_bundle.md文档

Phase-1 implementation and G0 verification for Hegel Machine U5 (`paper2/hegel-u5-tree-duality`, clean pushed commit `cb25c1419` / handoff `cb5bccd51` on `https://github.com/erzhu419/Assumption-Agent`, 0 sealed U4 files touched vs merge-base `48a8a5bf5`, 140/140 pytest passing, 12/12 G0 receipts passing, 0 P0 remaining from independent Codex `read-only` audit, ZERO `u5dev`/`u5conf` performance sweeps executed yet) are ready for your Post-Build Code & G0 Audit Sign-Off.

The single attached Markdown bundle (`01_phase1_audit_bundle.md`) contains the full `01_handoff.md`, `07_codex_signoff_pass.md` (Appendix A), and full `g0_receipts.json` (Appendix B). Please review and provide:
1. Your explicit verdict (`GO_U5DEV` vs `REVISE_PHASE1_CODE`) with any remaining P0/P1 findings (or `0 P0, 0 P1`).
2. Your concrete anti-cheating ruling on Question 2 in Section 4/5 (`Option A`: run `u5dev` diagnostic first on `cb25c1419` as-is vs `Option B`: symmetric `trial_grounded` / `certified_closure=False` 4-shot predictive deployment for already-verified donors on scarce `n=4 < 16` target domains in both Tree and Flat).
3. Any remaining fairness/confound concerns on `AdaptiveFlat_WithPrior` vs `U5_Tree_WithPrior`.

# Verdict: REVISE_PHASE1_CODE

**I would not release cb25c1419 into the 16-lineage u5dev sweep yet. I found 0 new confirmed P0s and 7 remaining P1 findings.** These are bounded implementation, measurement, and protocol issues that can be resolved before the planned development experiment.

**For Question 2, I choose Option B before u5dev: allow symmetric, explicitly uncertified trial prediction from an eligible verified donor, while keeping target-domain authority separate.** Running Option A first is unnecessary for deciding this issue: the provenance-dependent permission difference is visible in the code.

I reviewed the attached bundle and the pinned implementation, checked the eight module hashes, and independently replayed the existing G0 checks:

- **8/8 module SHA-256 hashes match the supplied receipt.**
- **The serialized manifest and its hash match.**
- **12/12 existing G0 checks pass again**, with the same substantive receipt contents.
- The GitHub comparison confirms **zero modifications to sealed U4 files**.
- The synthesized assessment-ID collision fix is present and addresses the reported collision.
- I did **not** independently rerun the full 140-test pytest suite: pytest is unavailable in this review environment. That result remains supported by your supplied audit trail.
- **This audit ran no u5dev or u5conf performance sweep.** It replayed existing G0 and used small deterministic counterexamples. Audit bundle · Supplied G0 receipt · [Pinned code commit](https://github.com/erzhu419/Assumption-Agent/commit/cb25c1419be150c95966292f9073cc903c3b8dd8)

The G0 PASS and the findings below coexist because the existing fixtures do not cover these particular integration paths.

## 1. Severity register

Here, **P1 means “close before the development sweep,”** including measurement-readiness defects. I am not using P1 to imply a cosmetic issue.

| ID | Finding | Consequence |
| --- | --- | --- |
| **R3-P1-01** | Trial prediction and authority remain coupled to template_id provenance | The prior intervention changes deployment permissions as well as information; Option B requires a complete permission split |
| **R3-P1-02** | Three P1 valid-prior templates are silently rejected by the live proposer | The effective prior catalogue differs from the declared catalogue |
| **R3-P1-03** | Normal quantization paths accidentally trigger the 64-bit scalar escape | Intended identical grid points can receive substantially different MDL penalties |
| **R3-P1-04** | Huber “bin” likelihood uses observation-centered moving intervals | The implemented score is not the declared exact discrete measurement-bin code |
| **R3-P1-05** | Engines pass unweighted Gauss–Newton source precision instead of the declared robust posterior curvature | The implemented empirical prior has a materially different meaning, especially under contamination |
| **R3-P1-06** | expected_n can bypass the fixed confirmation cohort; the real stream-to-gate runner is not yet connected | A small synthetic cohort can receive a formal primary PASS, while real aggregation has not been audited end to end |
| **R3-P1-07** | Resource accounting omits substantial work outside optimizer calls | The ledger does not yet support the promised full compute and elapsed-time accounting |

**No new confirmed P0** means I did not find a new hidden-truth channel, a modification to sealed U4, or another demonstrated P0 on the inspected execution paths. It is not a claim that every possible path has been proven safe.

# 2. Concrete findings that block sign-off

## R3-P1-02 — Half of the valid-prior catalogue is unreachable

The actual P1 package contains six templates. Passing that package through the actual proposer yields this result:

| P1 template | Maximum additive-term AST depth | Live proposal reachable? |
| --- | --- | --- |
| tpl_sat_rational_core | 3 | Yes |
| tpl_sat_tanh_core | 3 | Yes |
| tpl_lin_hinge_qdiag_modifier | 4 | Yes |
| tpl_quad_hinge_modifier | 6 | **No** |
| tpl_local_exc_modifier | 5 | **No** |
| tpl_damped_wave_family | 5 | **No** |

The proposer enforces depth ≤4, then catches U5ProposerProtocolError and silently skips the offending prior instantiation. The modifier-composition path also catches and skips these failures. This was reproduced with the real package builder and real enumerator on synthetic public inputs, without fitting or running a world trajectory. [Prior construction](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_benchmark_worlds.py) · [Live enumeration and limit checking](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_shared_proposer.py)

The existing seven-class representability check builds separate expressions that pass the grammar. It does **not** establish that the actual frozen prior package survives the actual proposer.

**Required repair:** make the three templates representable under the existing common grammar, then test package-to-proposer reachability.

A narrow semantic rewrite can absorb unary negations into signed parameters—for example, rewrite a negative hinge coefficient or threshold using an equivalent signed parameterization. Update bounds, initialization, template versions, and package digests consistently. Keep the common depth limit. There is no need to enlarge the search space or give prior templates a special exemption.

This defect affects both WithPrior architectures. Nevertheless, it changes the treatment being evaluated and can distort the factorial contrasts.

## R3-P1-03 — Floating-point grid representatives incur accidental 64-bit penalties

The full-model scalar encoder uses a short grid code only when the supplied floating-point value equals its own grid representative exactly. Otherwise, it emits the escape code plus 64 IEEE-754 bits.

However, different fitting bounds generate slightly different floats for the same intended mathematical grid point. Guard generation also rounds its representative differently from the encoder. I reproduced:

| Intended value and construction | Actual float | Scalar code length |
| --- | --- | --- |
| Parameter 1.234, quantized using bounds (-5, 5) | 1.234 | **80 bits** |
| Same intended parameter, using the model’s (-20, 20) grid | 1.2340000000000018 | **16 bits** |
| Quantized guard produced as .17 | 0.17 | **76 bits** |
| Encoder’s representative of the same intended guard grid point | 0.1700000000000017 | **12 bits** |

These are actual scalar-encoding results from the frozen code. A normal parameter or guard can therefore pay an extra **64 bits** because of its floating-point construction path. That is large enough to affect model selection. [Quantization and scalar encoding](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_coding_and_eb.py) · [Guard quantization](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_shared_proposer.py)

**The escape code remains prefix-valid.** The defect is inconsistency with the declared fixed-grid scoring contract.

**Required repair:** use one canonical lattice representation throughout fitting outputs, guards, encoding, receipt binding, scoring, and deployment. Integer ticks with one canonical conversion to floating point are a reasonable implementation.

Do **not** repair this with a broad isclose check in the encoder or authorizer. Preserve the ability to detect a deliberate nextafter perturbation. Canonicalize legitimate construction paths before encoding; handle genuinely off-grid values explicitly.

## R3-P1-04 — The Huber data score is not a fixed discrete bin code

The current implementation computes the probability mass over

$$
[y-\Delta_y/2,\;y+\Delta_y/2]
$$

for each raw observation $y$. Thus the interval moves continuously with the observation. The benchmark supplies raw continuous observations, while the normalization test supplies already constructed lattice centers. [Huber likelihood implementation](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_coding_and_eb.py) · [Benchmark observations](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_benchmark_worlds.py) · [Foundation tests](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/tests/test_u5_foundation_g0.py)

For a fixed discrete measurement code, the implementation must first identify the observation’s bin in a **predeclared partition**, then score that bin.

A small reproducible example illustrates the difference. With

$$
\Delta_y=10^{-4},\qquad s=0.024,\qquad \hat y=0,
$$

the observations

$$
y_1=1.000001,\qquad y_2=1.000099
$$

have the same index under the partition $k=\lfloor y/\Delta_y\rfloor$. They should receive the same bin code. The current implementation returns:

纯文本

`logp(y1) = -61.59644601763567
logp(y2) = -61.601938100969
difference = 0.007923401389 bits`

There is a legitimate mathematical interpretation of the current function: dividing its moving-interval mass by $\Delta_y$ gives a normalized continuous convolution density. The problem is the claim that this is an **exact discrete data code**.

**Required repair:** freeze the bin convention, map raw observations to bin indices or canonical centers, and use the existing stable interval integration on those fixed bins. Apply the same convention to the alternative likelihood.

Keep the extreme-tail stability checks and add a same-bin/same-code regression. This does not require changing the experimental thresholds.

## R3-P1-05 — Robust posterior curvature is implemented in one module but lost in the engine integration

The source precision actually stored by the engines comes from:

Python

`estimate_source_precision_sqrt(...)`

That helper has **no observed-response argument**. It computes an unweighted Gauss–Newton matrix of the form

$$
R_C^\top R_C=\frac{J^\top J}{s^2}+\frac{I}{25}.
$$

Meanwhile, the robust posterior-curvature implementation exists in u5_coding_and_eb.py, and empirical-Bayes selection returns posterior_prec_sqrt; the engine wrapper discards that returned matrix and later recomputes the Gauss–Newton approximation. Initial concept minting also uses the latter helper. Tree imports the same helper as Flat. [Engine source-precision construction and EB wrapper](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_adaptive_flat.py) · [Robust posterior-curvature implementation](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_coding_and_eb.py) · [Tree integration](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_tree_engine.py)

The distinction can be enormous. Consider the deterministic unit example

$$
f_\theta(x)=\theta,\quad y=(-10,-10,10,10),\quad s=0.024,
\quad p_0=N(0,25).
$$

At the symmetric MAP $\theta=0$, the Huber-tail data likelihood has zero local curvature. The posterior precision is therefore

$$
H_{\mathrm{post}}=0.04.
$$

The engine helper returns

$$
\frac{4}{0.024^2}+0.04
=6944.484444\ldots,
$$

approximately **173,612 times larger**.

An arbitrary positive-semidefinite metric can still define a proper Gaussian shrinkage prior. But this particular metric is not the declared robust source posterior precision, and its behavior under P4 contamination matters.

**Required repair:** retain and propagate the intended robust posterior curvature, including its provenance and validity/fallback status. Account for parameter transformations when splitting a fitted model into shared shape parameters and local gauges. If the intended object is conditional precision with fixed gauges, name and define it accordingly; do not call it a marginal posterior.

This is an integration repair to an already specified mechanism.

## R3-P1-06 — Fixed-cohort enforcement is currently overridable

The evaluator defaults to the correct confirmation size. However:

Python

`evaluate_u5_gates(
    records,
    suite="confirmation",
    expected_n=8,
    g0_passed=True,
)`

can return:

纯文本

`verdict: PASS
expected_n: 8
is_primary_decision: True
manifest_sha256: cd74a43a...`

This was reproduced using only hand-constructed aggregate records. The existing test suite explicitly permits an eight-lineage PASS through expected_n=8. [Evaluator](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_gate_evaluator.py) · [Cohort tests](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/tests/test_u5_foundation_g0.py)

A small-cohort test interface is useful. Its output must be unmistakably test-only and unable to issue the formal confirmation decision.

There is also a connected readiness gap: in the inspected pinned U5 implementation, the real five-arm smoke does not construct U5LineageScoreRecord and exercise the real aggregation-to-gate pipeline. The G0 gate checks use synthetic records. The real development/confirmation runner and record builder therefore have not yet received the claimed end-to-end audit. [G0 generator](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/scripts/run_u5_g0_receipts.py)

**Required repair:**

- Bind the production entry point to the manifest’s dev=16 and confirmation=32.
- Make sample-size overrides explicitly TEST_ONLY or DIAGNOSTIC_ONLY.
- Connect the actual event stream to a locked record builder.
- Fix event/domain aggregation weights, Event-4 endpoint extraction, G2 denominators, paired identities, hashes, and trace retention in that entry point.

A small wiring fixture is sufficient to verify the connection. No additional performance cohort is needed.

## R3-P1-07 — Full compute accounting is incomplete

optimizer_nfev_total counts optimizer objective calls, and the field called cpu_ms is populated from elapsed time around minimize. Post-fit raw/decoded scoring, numerical Hessian evaluations, source-precision construction, and outer engine work are not fully included in those measurements. [Fitter and curvature accounting](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_coding_and_eb.py) · [Engine helper](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_adaptive_flat.py)

This does **not** establish that the explicitly defined 96 candidate-score cap or 250 optimizer-call cap has been violated. Those are narrower counters. It does establish that the ledger cannot yet substantiate **total algorithm compute** or **total elapsed-time** claims.

**Required repair:** retain the existing cap definitions, add accounting for the omitted evaluation work, and measure complete event/lineage elapsed time without double counting. Keep G3’s preregistered solve/evaluation proxy comparison, but describe it as that proxy comparison rather than a bound on all computation.

# 3. Question 2: choose Option B, with a complete permission split

## My concrete ruling

**Implement and freeze Option B before the development sweep.**

The current code makes template_id consequential to predictive eligibility: a prior-derived target branch requires assessment authority, while a branch without a template ID passes that particular authority check immediately. Both prediction readers subsequently enforce prior authority as well. Therefore, modifying only authorize_prior_candidate would leave the trial path incomplete. [Authorization and Flat prediction](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_adaptive_flat.py) · [Tree prediction](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_tree_engine.py)

The governing rule should be:

> An eligible verified source may support a target-domain predictive hypothesis. Source verification does not itself verify the target-domain hypothesis.

Use distinct capabilities:

| Object/state | May generate an ordinary prediction? | May serve as a verified target donor? | Certified closure? | Protected incumbent privilege? |
| --- | --- | --- | --- | --- |
| Raw registered, unverified external prior | No, through the proposed B bypass | No | No | No |
| New scarce-target hypothesis transferred from an eligible verified source | **Yes, as trial** | **No** | **False** | **No** |
| Target hypothesis subsequently promoted with its own valid assessment and support | Yes | Subject to the frozen scope/receipt rules | Subject to all closure conditions | Subject to the frozen rules |

The implementation contract should contain the following requirements.

### A. Preserve source identity and evidence

Keep the source template/version, source receipt, scope, and transitive provenance. Check that the donor remains eligible and that source evidence does not overlap the target evidence.

Do not erase template_id, relabel a prior-derived model as fresh synthesis, or copy the source receipt into the target’s authority slot.

### B. Give the target prediction permission explicitly

The target may hold a deployed trial prediction while remaining:

纯文本

`state = trial_grounded
certified_closure = false
target_authority = false`

Its fitting, candidate scoring, and any queries must be charged normally in both Tree and Flat.

A stored prediction and a protected incumbent are different capabilities. The ordinary prediction path must not silently invoke the verified-incumbent cache shortcut.

### C. Do not rely on a_C = 0 alone

The registry can resolve historical verified receipts. In the inspected API, setting structural activation to zero does not necessarily make every historical receipt-authority query false.

That path is not currently invoked by the engines, so I am not counting it as an additional live-path P0. It is directly relevant to Option B: **use an explicit target permission state and prevent a trial branch from inheriting usable target authority through an old receipt.** [Registry authority resolution](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_prior_quarantine.py)

### D. Separate dependency tracking from validated relationships

The current Tree installation path creates cross-domain WormholeEdge objects with status="validated". Passing a trial candidate through that path unchanged would grant more than predictive deployment. [Tree installation and propagation](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_tree_engine.py)

A trial dependency link is acceptable for provenance tracking and withdrawal. If you want it to support subsequent **uncertified predictive updates**, define that behavior explicitly, charge it, and record it separately.

Do not:

- count a trial link as a verified target relationship;
- make the trial target a verified donor;
- label trial propagation as certified propagation;
- change the protected-domain set merely to make a desired update escape the noninterference check.

**Option B does not automatically imply a positive certified retroactive-propagation count.** That remains an outcome to measure.

### E. Preserve the sample and assessment requirements

For a three-parameter gauge, four points do not satisfy

$$
n_{\mathrm{support}}\ge k_{\mathrm{free}}+2.
$$

Five points satisfy that necessary support condition, but still do not provide the currently required target assessment receipt. A two-parameter gauge with a genuinely fixed scale is a different, restricted hypothesis.

Do not introduce an improvised four-point holdout or cross-validation rule and call the result certified closure. The proposed fix restores trial prediction; it does not manufacture new target evidence.

### F. Apply the same capability meanings across all relevant arms

Tree and Flat must receive the same trial-deployment rule.

There is also a remaining Prior/NoPrior distinction: verified_non_prior can currently be set from training RMSE alone, whereas prior authority requires held-out receipts. That should not remain hidden behind the common word “verified.” [Flat concept installation](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_adaptive_flat.py) · [Tree concept installation](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_tree_engine.py)

Preserve the strong baseline’s legal predictive and proposal capabilities. Define which states are learned hypotheses and which possess verified authority, then enforce those meanings consistently. Any broader authority-policy amendment must be explicit and frozen before evaluating its benefit.

### Why I do not recommend Option A first

A full development sweep is unnecessary to establish these code-level permission differences. Running it first would add outcome information before choosing the repair.

Preserve the existing smoke result and its provenance. Freeze the bounded correction, then run the planned development cohort once under the revised specification. The already inspected development smoke remains development evidence; it cannot later be described as an independent confirmation result.

# 4. Remaining Tree-versus-Flat fairness and interpretation concerns

## Shared code does not guarantee that a shared defect cancels

Several findings above affect both architectures. Their effects can still depend on state, candidate order, number of shared concepts, scopes, and budget exhaustion.

Consequently, a common scoring or permission defect need not cancel in

$$
\Gamma=(U_{TP}-U_{TN})-(U_{FP}-U_{FN}).
$$

After repair, retain Mode A as a diagnostic of common-candidate behavior and Mode B as the primary comparison. Do not require identical online search trajectories: state-guided search is part of the hypothesis being tested.

## The proposer is a finite mechanism library

The live fresh-proposal path contains hand-written motifs closely corresponding to the benchmark families: saturation, hinge corrections, local exceptions, damped waves, surge, drift, and affine fallback. I did not find a new runtime branch reading hidden family labels or generator cutoffs in that path. [Proposer](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_shared_proposer.py) · [World generator](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_benchmark_worlds.py)

The defensible scope is:

> Continual fitting, transfer, and revision within a declared finite mechanism library.

The present implementation does not establish broad discovery of arbitrary previously unknown symbolic mechanisms. This is a claim boundary; it does not require expanding the benchmark before development.

## An operational assessment receipt is not automatically a statistical risk certificate

Both engines examine training-score-ranked candidates and use the same assessment set until one passes. The eventual choice therefore depends on assessment outcomes. That is validation-based selection.

The current receipt records exact parameters, scope, version, evidence identity, and an operational assessment result. The execution path does not implement the Hoeffding–Kraft comparison against a baseline required by Proposition 1. [Candidate selection and authorization](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_adaptive_flat.py) · [Corresponding Tree selection](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_tree_engine.py)

Accordingly:

- retain the receipt’s provenance and permission meaning;
- do not present it as an implemented distribution-free risk certificate;
- keep theoretical guarantees conditional on the algorithm actually executing their gates.

This wording correction does not require adding a new statistical procedure to the present experiment.

## Noninterference success needs a positive revision fixture

The replayed P2 smoke again has zero retroactive propagations. Its zero noninterference violations establish behavior on that executed trajectory; they do not show that the protected-domain audit survives a substantive prior-derived sibling update.

The revised G0 should include one deterministic positive propagation case with legitimate evidence, alongside a protected unrelated sibling and a failed/uncertified case. This is a mechanism test, not a performance experiment.

## Correct the scarce-shot event descriptions

The actual generator uses an 18-row initial source batch, a five-row A3 batch, and four-row scarce batches at specific roles. The handoff’s list of “Events 2, 3, 6, 8, 9” as four-shot events is inaccurate; public ordering also varies. Use canonical event roles and actual row counts in the runner. [World schedule](https://github.com/erzhu419/Assumption-Agent/blob/cb25c1419be150c95966292f9073cc903c3b8dd8/Hegel%20Machine/src/hegel_machine/u5/u5_benchmark_worlds.py)

# 5. The finite release condition

I would make the next review a **closure check against this list**, rather than another open-ended blueprint review:

1. Implement Option B with explicit prediction/authority separation, including both prediction readers, cache/donor paths, and link installation.
2. Restore the three valid-prior templates’ actual proposer reachability under the unchanged common grammar.
3. Canonicalize parameter and guard grid representations while preserving deliberate one-ULP fault detection.
4. Score fixed observation bins consistently.
5. Connect the intended robust source posterior precision to both engines.
6. Lock production cohort sizes and connect real stream aggregation to the evaluator.
7. Complete resource measurements and distinguish proxy budgets from total compute.

For each item, add only the small regression that demonstrates closure. Then rerun the existing regression/G0 suites, publish the new hashes and commit, and obtain a read-only audit of that exact pin. Preserve the existing seeds, primary endpoints, and G1–G4 thresholds.

One audit-provenance correction is also needed: Appendix A’s actual verdict is **FAIL at a0627c06f with one P1**. I accept that the specific row-ID finding was repaired at cb25c1419; the supplied Appendix A is nevertheless not an independent PASS report on the final pin. The next sign-off should identify the exact revised commit it examined. Codex report

## Final sign-off status

YAML

`verdict: REVISE_PHASE1_CODE
audited_code_commit: cb25c1419be150c95966292f9073cc903c3b8dd8

new_confirmed_P0: 0
remaining_P1: 7

existing_G0_independently_replayed: "12/12 PASS"
module_hashes_verified: "8/8"
full_140_pytest_suite_independently_rerun: false
performance_sweeps_run_by_this_audit: false

question_2_ruling: OPTION_B_BEFORE_U5DEV
u5dev_signoff_at_current_commit: WITHHELD
next_release_condition: >
  Close the bounded implementation and measurement findings,
  freeze the revised code and manifest, and audit that exact pin.`

**The next action should be this finite repair and verification pass. After it closes, proceed to the already planned u5dev diagnostic.**

01_phase1_audit_bundle.md文档打开文件g0_receipts.json代码打开文件07_codex_signoff_pass.md文档打开文件
