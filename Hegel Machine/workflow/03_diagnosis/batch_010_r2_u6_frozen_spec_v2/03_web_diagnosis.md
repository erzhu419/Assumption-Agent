U6_FROZEN_SPEC_v2.md文档ROADMAP(7).md文档

Round 2 (`batch_010_r2_u6_frozen_spec_v2`) — `U6_FROZEN_SPEC_v2` Review & `GO_BUILD` Authorization Request.

We followed your exact 4-appendix closure architecture (`Appendices A, B, C, D`) in `U6_FROZEN_SPEC_v2.md` and synced `workflow/ROADMAP.md` to close ALL 17 Round-1 blueprint findings (`U6-R1-P0-01`, `U6-R1-P1-01..12`, `U6-R1-P2-01..04`) on branch `paper2/hegel-u6-budgeted-aufhebung` (commit `7c36117a3cb34ccdf511f47ebd2345401f9eb19a`, `0` edits to sealed U4 or sealed U5):

- **Appendix A (`P0-01`, `P1-01`, `P1-02`)**: Replaced invalid delta-method RMSE UCB with an exact finite-sample distribution-free Clopper-Pearson in-tolerance coverage certificate ($p_{\text{in}} = P(|Y - f(X)| \le \text{tol}) \ge 0.50$, sequential alpha-spending $\alpha_m = 0.05 / (m(m+1))$ on $n_{\text{val}} = 9$ fresh holdout rows from 27-row abundant batches) PLUS an explicitly labeled empirical trimmed-RMS operational screen (`<= 0.85 * tol`); complete monotonic row lifecycle (`UNSEEN -> TRAIN | FRESH_ASSESS -> SPENT_ASSESS -> ARCHIVED_TRAIN_ONLY`) banning adaptive holdout reuse; non-vacuous coverage floors (`>= 0.65` in P1/P2, `>= 0.45` in P4) and mandatory per-arm/per-regime error tables (`<= 0.03` error rate among issued, `<= 2/32` affected runs per cell).
- **Appendix B (`P1-03`–`P1-09`)**: Retitled Pillar 2 as a prospectively fixed aligned robust MDL penalized-Huber rule (`tau_MDL = 6.644` bits, removed BF >= 100 & Empirical-Bayes claims) with complete Kraft wire codec $L_{\mathrm{pf}}(H \mid I)$; explicit relation null hypothesis, zero-centered 20%-trimmed RMS, `UNASSESSED` status kept in denominator on optimizer/budget failure, domain-scoped retirement; completely frozen exact `23`-type / `179`-skeleton $S_4$-symmetric grammar (zero scale-redundancy in Tier 3, permutation-equivariant moment-signature tie-break, unconditioned truth distribution); frozen 3-phase interleaved scheduler with bounded public-screened prior probes ($\le 6$ solves) and capped accounting across all 4 compute channels (`solve`, `candidate_eval`, `screen_eval`, `auxiliary_eval`), keeping `G3` strictly falsifiable; pure 6-row passive pre-query cold-start scoring (`E02`, `E07`, `0` active queries) with identical $\lambda_0 = 10^{-4}$ ridge and `cold_trial_prediction` authority; acyclic `sublates` DAG with preserved provenance and immediate certificate/digest invalidation; complete capability-matched 5th-arm (`AdaptiveFlat_WithPrior_MatchedRevision`) contract with binding hierarchy claim rule.
- **Appendix C (`P1-10`, `P1-11`)**: Exact 6-row physics representation witness manifest (all 6 are exact Tier-2 members of the shared 179-skeleton grammar with positive-margin safe supports, zero singularity clipping, explicit inhibitor/ambient-temperature limiting scopes, zero secret-parameter scaling); honest framing as separately implemented textbook-derived synthetic correspondence suite (`u6real_physics_suite`, overlap disclosed) with complete 240-run executable protocol frozen simultaneously with Track A.
- **Appendix D (`P1-12` + `P2-01..04`)**: Exact 8-contrast standalone Holm family (explicitly adding `P1_delta_prior_cold_start` and retiring `P2_event4_prior` to diagnostic), inferential scarce-shot bound `LCB_95(P1_delta_arch_scarce_all) > -0.015`, complete run accounting (`640` Track A + `240` Track B), explicit `PASS/FAIL/INCONCLUSIVE` rules, complete 14-check deterministic `G0` manifest, and all 4 P2 wording fixes.

Please verify closure of `U6-R1-P0-01` and `U6-R1-P1-01..12` and return:
1. Your explicit Round-2 blueprint verdict (`VERDICT: GO_BUILD`, `P0_COUNT: 0`, `P1_COUNT: 0`, `GO_BUILD: true` authorizing implementation of `src/hegel_machine/u6/` + `14/14` G0 checks — OR any remaining concrete P0/P1 specification blocker).

# Round 2 verdict: REVISE_BLUEPRINT

纯文本

`VERDICT: REVISE_BLUEPRINT
P0_COUNT: 0
P1_COUNT: 8
GO_BUILD: false`

**The original P0 is closed. Several major Round-1 concerns are also substantially resolved. However, I cannot certify that all specification blockers are closed at 7c36117a3cb34ccdf511f47ebd2345401f9eb19a.** Eight finite P1 corrections remain. They concern concrete contradictions or experiment-defining omissions, not requests for additional performance experiments.

I verified that:

- Both attachments are byte-identical to the pinned GitHub files.
- Relative to Round 1, the changes are confined to the v2 specification, roadmap, and archived Round-1 review documents.
- There are **no U4/U5 source, test, script, or sealed-batch changes** in that comparison.
- No U6 engine or performance experiment was run during this review.

Sources: [pinned v2 specification](https://github.com/erzhu419/Assumption-Agent/blob/7c36117a3cb34ccdf511f47ebd2345401f9eb19a/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v2.md), [Round-1-to-Round-2 comparison](https://github.com/erzhu419/Assumption-Agent/compare/5848c6735b2f25e2e4e214b1222f061e0514c8f5...7c36117a3cb34ccdf511f47ebd2345401f9eb19a).

## 1. What is genuinely closed

### The replacement certificate closes U6-R1-P0-01

Appendix A.1 now certifies a clearly stated quantity:

$$
p_{\mathrm{in}}(f_d,P_d)
=
\Pr_{(X,Y)\sim P_d}\{|Y-f_d(X)|\le \mathrm{tol}\}.
$$

For a predictor fixed before a fresh, conditionally i.i.d. assessment block, the one-sided Clopper–Pearson lower bound is correctly specified. This is an exact binomial construction, rather than the invalid delta-method RMSE bound from v1. [nvlpubs.nist.gov](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2119.pdf?utm_source=chatgpt.com#page=23)

The separate trimmed-RMS screen does **not** invalidate that test. Requiring both conditions can only reduce the occasions on which a certificate is issued. Independence between the two assessment statistics is unnecessary.

With the stated fresh-block conditions and a monotone attempt counter, the alpha allocation supports the per-domain statement

$$
\Pr\!\left(
\exists m:
\text{certificate issued at }m
\text{ while }p_{\mathrm{in},m}<0.50
\right)
\le
\sum_{m\ge1}\frac{0.05}{m(m+1)}
=0.05.
$$

This is a guarantee about the stated attempt sequence. It is not automatically a study-wide bound across every domain, arm, and lineage.

I independently reproduced your operating points:

| Attempt $m$ | $\alpha_m$ | LCB with 9/9 successes | Minimum successes needed at $n=9$ |
| --- | --- | --- | --- |
| 1 | 0.025000 | 0.663733 | 8 |
| 2 | 0.008333 | 0.587462 | 9 |
| 3 | 0.004167 | 0.543916 | 9 |
| 4 | 0.002500 | 0.513904 | 9 |
| 5 | 0.001667 | 0.491266 | Impossible |

The reported 8/9 first-attempt lower bound, 0.517503, is also correct. Under independent Bernoulli contamination at probability 0.12,

$$
\Pr\{\operatorname{Binomial}(9,0.12)\le1\}
=0.704884.
$$

**I will not reopen the original P0 because $p_0=0.50$ is a weaker scientific target.** The weaker target is now explicit, and you correctly disclaim a population-RMSE or sealed-grid guarantee. Whether the additional empirical screen achieves useful operational accuracy remains an experimental question.

### Other substantive repairs deserve credit

The following changes address the corresponding Round-1 concerns:

- Training-only candidate selection and single-use assessment.
- Permanent retirement of spent assessment rows from certification use.
- Removal of the Bayes-factor and Empirical-Bayes overclaims.
- An explicit zero-centered trimmed-RMS statistic.
- UNASSESSED outcomes retained in the revocation denominator.
- Domain/scope-specific retirement rather than global template deletion.
- Prediction-only cold-start authority, with six passive rows and no active queries.
- Separation of the derivation DAG from predictive routing.
- Retention of historical predictors in the matched Flat control.
- Explicit exclusion of revision-matched interaction claims without a sixth arm.
- Honest disclosure that Track B is synthetic and overlaps the common grammar.
- Eight named standalone contrasts and correct 640 + 240 confirmation accounting.

The remaining issues concern the implementation contracts underneath those improvements.

## 2. Round-1 closure matrix

“Partial” below means the central repair is present but a concrete specification dependency remains.

| Round-1 finding | Round-2 assessment | Remaining dependency |
| --- | --- | --- |
| **P0-01: invalid RMSE UCB** | **Closed mathematically** | Preserve the narrowed estimand and correct sampling scope |
| **P1-01: assessment information flow** | Substantially closed | Distribution/epoch binding and renaming-invariant partition |
| **P1-02: certificate coverage and denominators** | Partial | Counting unit and Appendix-A/Appendix-D gate consistency |
| **P1-03: MDL/Bayes-factor semantics** | Partial | Bayesian objection closed; exact codec still incomplete |
| **P1-04: relation null and retirement** | Substantially closed | Reconcile exact-family null with approximate correspondence validity labels |
| **P1-05: grammar/search/equivariance** | Partial | Residual-expansion contradiction, missing supports/score, unresolved invariance |
| **P1-06: scheduler/resource accounting** | Partial | Caps and falsifiable G3 fixed; exact solve/restart and ranking conventions remain |
| **P1-07: cold-start authority/identifiability** | Substantially closed | Nonlinear uniqueness assertion and deterministic optimizer selection |
| **P1-08: ancestor preservation** | Architecture contract substantially closed | Low/high generator must instantiate the intended relationship |
| **P1-09: matched-revision comparator** | Substantially closed | Explicit resource scheduling and hierarchy-claim Boolean |
| **P1-10: physics representation** | Full-law witnesses substantially closed | Finite-scope validity labels and low/high correspondence contract |
| **P1-11: Track-B protocol** | Partial | Full event/generator/prior manifest remains missing |
| **P1-12: statistical/G0 manifest** | Partial | Evaluator contradictions and incomplete outcome predicates |

The eight findings below consolidate these dependencies so that they are not counted repeatedly.

## 3. Remaining P1 findings

### U6-R2-P1-01 — A certificate must bind its observation distribution, not only its predictor

**Locations:** Appendix A.1, L52, L56 and L69; Appendix A.2, L78.

The certified object is the pair

$$
(f_d,P_d).
$$

The receipt currently binds the predictor, parameters, routing, scope, dependencies, and assessment rows. Its persistence rule checks whether the predictor changed. It does not bind the assessment distribution or its temporal/contextual validity.

This matters because U6 intentionally contains low/high support transitions and drift. An unchanged predictor can satisfy $p_{\mathrm{in}}\ge0.50$ under an old observation distribution and violate it under a new one. Keeping the same execution digest does not preserve the probability statement across that change.

There is also a sampling assumption to freeze. “Distribution-free” does not remove the binomial model’s dependence requirements. The fresh block needs to produce conditionally i.i.d. Bernoulli success indicators under the declared distribution. A fixed-count contamination scheme, stratified sample, or trajectory-derived block needs its own justification; it is not automatically covered by the displayed binomial argument.

**Minimal closure**

Add a certificate contract that specifies:

1. The assessment distribution/support/context or epoch to which the receipt applies.
2. Conditional i.i.d. sampling assumptions, including the contamination mechanism.
3. Whether a receipt remains a historical statement only, or authorizes current deployment under a declared stability condition.
4. Invalidation or restricted applicability when that condition changes.
5. A monotone attempt counter across predictor changes within the promised error-budget family.

This can be resolved without exposing private regime labels to the learner. The receipt can bind a public assessment context and state exactly what it does—and does not—certify.

**This is a P1 application contract. It does not revive the invalid-RMSE-UCB P0.**

### U6-R2-P1-02 — The claimed complete wire codec still leaves score-defining choices open

**Location:** Appendix B.1, especially L101–L106.

The Bayesian terminology has been fixed. The remaining issue is that the codec is not yet uniquely specified.

Examples:

- branch_count permits “Elias-gamma / unary-prefix.” Those encodings can have different lengths.
- The guard threshold grid is not defined.
- The fresh-AST tag names an AST from the grammar, but does not specify the type identifier or production payload and its bit cost.
- Most generic parameter supports needed for the stated quantization cost are absent.
- The dictionary snapshot/order defining conditional information $I$, zero/empty cases, and padding conventions remain unspecified.

A fresh sinusoidal model and a fresh tanh model can have the same source tag, role map, and parameter count. Their type must still be encoded.

These are substantive choices because

$$
L_{\mathrm{pf}}=8\,\mathrm{len}(\mathrm{bytes}),
$$

so a one-byte difference is **8 bits**, exceeding the registered revocation threshold of 6.644 bits.

**Minimal closure**

Provide a compact exact codec table or pseudocode fixing:

- One integer scheme.
- Guard marker and grid.
- Fresh model-type/AST encoding.
- Reference dictionaries and canonical ordering.
- Every parameter support and quantization rule.
- Padding and decoding conventions.
- Use of the decoded model for score evaluation and receipts.

A construction-based prefix-freeness argument, supported by round-trip and counterexample tests, is sufficient. There is no need to enumerate every possible model state numerically to “sum Kraft.”

### U6-R2-P1-03 — The exact 179-model catalog conflicts with the permitted search algorithm

**Locations:** Appendix B.3, L130 and L153; Appendix B.4, L174.

The catalog arithmetic is correct:

$$
29+102+48=179.
$$

However, Phase 3 allows adding a screened Tier-1 residual to the best Phase-1 candidate without requiring the result to remain in that catalog.

For example, the permitted operation can produce

$$
(a x_i^2+b x_i+c)+(d\sin(e x_j)+f).
$$

After combining constants, this has **five independent parameters**. It is absent from the listed catalog and exceeds the advertised $k\le4$.

There is also a complexity-definition inconsistency: duffing_plus_lin_pair has four additive terms under ordinary expanded-AST counting, while the specification says additive terms are at most three. A macro-level convention could resolve that, but it must be stated.

Other experiment-defining choices remain deferred:

- Most parameter bounds are said to be “pinned verbatim in u6_manifest.py,” which has not yet been implemented.
- s_screen is described as a correlation/projection score without its formula or nonlinear reference-parameter convention.
- Canonicalization of degeneracies and reference-plus-residual forms is not specified sufficiently to determine the actual searched set.

**Minimal closure**

Choose one of these two interpretations:

- **Exactly 179 candidates:** every residual expansion must canonicalize to an allowed catalog member and satisfy its limits; otherwise it is rejected before fitting.
- **A larger compositional space:** enumerate or define that space and revise the claimed cardinality, limits, codec, and G0 checks.

Then supply the actual parameter-support table and screening/ranking function. A reference to a future manifest does not close a specification-level freeze.

### U6-R2-P1-04 — The exact equivariance contract is still violated by the partition and unresolved ties

**Locations:** Appendix A.2, L75; Appendix B.3, L156; G0 #2 at L272.

There are two concrete problems.

**First, the split depends on the arbitrary domain name.** Hashing (domain_id, evidence_id) generally changes the training/assessment allocation when the domain is renamed. That can change fitted parameters and predictions even though the observations are identical. It contradicts exact domain-renaming equivariance.

**Second, moment signatures and prediction digests do not resolve every symmetry tie.** Suppose the training columns satisfy $x_0=x_1$. The candidates

$$
f_0(x)=x_0,\qquad f_1(x)=x_1
$$

have identical moment signatures and identical training-prediction digests. They can nevertheless disagree on a later input with $x_0\ne x_1$.

Ordering equal digests supplies no additional distinguishing information. A final feature-index fallback would break the promised equivariance.

**Minimal closure**

- Assign row roles using immutable provenance identifiers independent of displayed domain labels.
- Specify the transformation of those identifiers under renaming.
- Define a complete unresolved-orbit policy: retain an affordable whole orbit, use a permitted symmetric prediction rule, or abstain when unresolved models disagree.
- State the public inputs used to compute prediction digests; sealed probes must not become selection inputs.
- Make parameter supports invariant under the coefficient swaps required by each symmetric family.

This is not a demand for a new architecture. It is a finite repair to the exact invariant already promised by G0 #2.

### U6-R2-P1-05 — Weak ridge does not guarantee unique nonlinear fits, and the optimizer budget needs an exact unit

**Locations:** Appendix B.5, L180–L182; Appendix B.4, L162 and L169–L174.

The new cold-start permissions and passive-only measurement are appropriate. The remaining mathematical claim is false:

> “ensuring deterministic unique solutions on 3-to-4-parameter fits”

A positive quadratic penalty does not generally make a nonlinear Huber objective globally convex or its minimizer unique.

The sinusoidal family supplies a simple illustration. On integer-valued training inputs, the parameter transformation

$$
(a,b,c)\mapsto(-a,2\pi-b,c)
$$

preserves predictions. With symmetric amplitude bounds and a frequency midpoint of $\pi$, it also preserves the ridge penalty. Distinct equally good fits can remain and disagree at noninteger inputs. The actual fitting supports need to be supplied, but the general uniqueness guarantee is already invalid.

Deterministic computation does not require a unique mathematical optimum. It requires a complete deterministic selection procedure.

**Minimal closure**

Specify shared:

- Initialization and restart generation.
- Selection among restart results and equal scores.
- Quantization and failure behavior.
- Symmetry-compatible handling of unresolved predictor ambiguity.

Also define whether a “solve” is one L-BFGS-B invocation or a complete template fit containing multiple invocations. The six-solve prior cap, fourteen-solve Phase-1 cap, and total 36-solve cap must use the same unit.

Finally, fix the ordering or reservation rule for retroactive work relative to the main search budget, and clarify whether the four-target cap applies to both Tree and MatchedRevision. “Public recency + highest residual” should be an explicit ordering, not an unspecified combination.

**No global optimizer or proof of parameter identifiability is required.** Reproducible, honestly limited local optimization is sufficient.

### U6-R2-P1-06 — The generator and validity labels do not yet define the correspondence being tested

**Locations:** Appendix B.3, L157; Appendix B.2, L113; Appendix C.1.

There are two related gaps.

#### Track A does not define the low/high coupling

The sampler draws A_low from Tier 1 and A_high from Tier 2/3 with sampled parameters, but does not specify the coupling that makes the former a valid limiting case or local restriction of the latter.

A constant low law followed by an independently parameterized damped oscillator is compatible with the printed sampling description. That can be a legitimate change-point task. It does not automatically instantiate the intended limiting-case Aufhebung relationship.

“Unconditioned on NoPrior failure” does not require low and high mechanisms to be independent of each other.

#### Track B’s finite limiting regions are not automatically tolerance-valid

The six **full-law AST witnesses** are now correctly matched to catalog entries. Their stated true-parameter supports avoid the listed singularities. That is a real closure.

However, the finite low-law regions cannot automatically be labeled valid at tol = 0.12.

For example, within the enzyme table’s declared supports, take

$$
V_{\max}=4,\quad K=0.4,\quad S=0.30,\quad I=0.
$$

Then

$$
v_{\mathrm{full}}=\frac{4(0.30)}{0.4+0.30}=1.714286,
\qquad
v_{\mathrm{low}}=(4/0.4)(0.30)=3,
$$

a discrepancy of **1.285714**.

Similarly, the table permits

$$
T=4,\ V=3.5,\ \theta_1=2,\ \theta_2=0.8,\ \theta_3=0.3,
$$

giving van der Waals pressure 2.938473 versus ideal-gas pressure 2.285714, a discrepancy of **0.652759**.

These calculations do **not** falsify the asymptotic physical identities. They show that the finite declared regions do not establish the accuracy notion used elsewhere.

**Minimal closure**

1. Define the Track-A parent–child sampling map, coefficient relationships, low-region support, and ancestor-return truth—or explicitly classify the transition as temporal replacement.
2. State which low approximations enter valid-prior packages and destruction denominators.
3. Reconcile those labels with B.2’s exact structural-family-membership null.
4. If finite-scope approximations count as valid, define their error criterion and admissible support/parameter combinations.
5. If only exact high-law templates count in those denominators, say so explicitly and evaluate limiting approximations separately.

The necessary repair is a coherent definition of validity, not a wholesale redesign of the six physics examples.

### U6-R2-P1-07 — The advertised executable Track-B protocol is still incomplete

**Location:** Appendix C.2, L223; Appendix D.1 and G0 #13.

The “12-event stream” lists only ten positions when “novel family scarce/abundant” is counted as two:

1. Low-field abundant.
2. Cold-start scarce.
3. Sibling scarce.
4. Protected domain.
5. High-field revision.
6. Second cold start.
7. Novel scarce.
8. Novel abundant.
9. Ancestor return.
10. Terminal check.

The remaining two events, their observations, and their probes are unspecified. Consequently, even the denominator of the stated twelve-event utility cannot yet be implemented uniquely.

The protocol also needs the mapping of four sampled hierarchies to these roles, input distributions within the support boxes, per-event batch sizes, probe supports/counts, and exact valid/outdated/garbage prior construction.

A particularly important detail is query access: Track B’s second cold event is in a different position from Track A’s E07. Disabling queries by Track-A event name alone would not define Track B’s passive-shot experiment.

**Minimal closure**

Add:

- One explicit twelve-row Track-B event table.
- One generator/prior manifest that determines role assignments, shared parameters, observations, probes, and truth labels.
- The exact event referenced by TrackB_P2_sib_arch.
- Explicit cold-event query prohibitions.
- A complete Track-A event table or an exact inheritance declaration identifying every v1 field retained and every field overridden.

Also assign separate public G0/smoke fixture seeds. G0 #13’s end-to-end Track-B smoke must not consume one of the sixteen confirmation lineages, which D.4 correctly protects.

The 240 run arithmetic is correct; the missing elements concern what those runs contain.

### U6-R2-P1-08 — Appendix A and Appendix D do not yet define one deterministic evaluator

**Locations:** Appendix A.3, L84–L91; Appendix B.7, L197; Appendix D.2, L256–L266.

Four compact corrections are needed.

#### A. P3’s certificate-error condition is omitted from the enumerated gates

A.3 requires Tree-WithPrior’s operational error fraction to be at most 0.03 in **every regime, including P3**.

G1 includes P1’s condition, G2 includes P2’s, and G4 includes P4’s. **G3 omits P3’s condition.**

A result with one erroneous certificate among ten P3 Tree-WithPrior certificates has a 10% operational error fraction while affecting only one lineage. It can satisfy the listed G3 and all-cell affected-run limits.

The generic FAIL sentence mentions certification errors, but PASS is defined as all G0–G4 passing. Those definitions can conflict.

**Fix:** add the P3 rate condition to G3, or introduce an explicit common certification-safety conjunct in the final verdict.

#### B. Certificate coverage mixes potential counting units

Eligibility is defined per evaluation probe. “Issued certificates” might mean new receipts or certified prediction opportunities. A cached receipt can authorize multiple later predictions, so the two counts differ.

**Fix:** define coverage and operational error on one common opportunity index, for example

$$
o=(\text{lineage, regime, arm, event, domain, probe}),
$$

and count whether a valid receipt authorizes that opportunity. Report distinct receipt issuances separately.

#### C. The hierarchy claim needs an explicit Boolean

Write the intended rule directly. If all three endpoints are required, use

$$
H_{\mathrm{claim}}
=
[LCB_{\mathrm{P1}}>0]
\land[LCB_{\mathrm{P2}}>0]
\land[LCB_{\mathrm{P2,E05}}>0].
$$

That joint intersection claim does not automatically require Holm across its components. If any selected positive endpoint may authorize the broad claim, specify the corresponding multiplicity procedure instead. State P4’s role separately.

#### D. Negative intervals need a defined outcome

An “LCB” is a point, so it cannot straddle zero. A completely negative interval for a required cold-start or P4 contrast also needs a definite status.

**Fix:** use exact predicates. You may classify all unmet positive-LCB conditions as inconclusive absent other hard failures, or distinguish wholly negative intervals as FAIL. Either prospective convention is defensible; the evaluator must return one answer for every input.

These are specification corrections suitable for the synthetic gate fixtures already planned in G0 #12.

## 4. Nonblocking corrections and boundaries

These should be fixed in the same document pass, but they do not justify additional architectural work.

### “20 types” should be “23 types”

The enumeration and 29 + 102 + 48 arithmetic agree. The occurrences of “20” in the closure table and B.3 heading are stale text. They are not evidence that the listed catalog count is wrong.

### The power statement needs qualification

The U5 standard errors provide a planning reference, not a power guarantee for the new generator, Holm families, or conjunctive gates.

In particular, when a true effect equals a required point-estimate floor, passing that floor alone has approximately 50% probability under a symmetric sampling distribution. “High power to reject zero” and “high probability of passing the full U6 gate” are different quantities.

Retain the fixed sample size if that is the intended resource decision; qualify the power statement accordingly.

### The scarce-shot margin changed substantively

Moving from the earlier −0.005 proposal to a confidence-bound requirement at −0.015 is a legitimate prospective U6 design choice. It is not merely a mathematical restatement of the old margin. Record the rationale.

### Nine-row certification becomes impossible from attempt five

The CP formula is correct, but the operating consequence should be explicit. At $m\ge5$, nine successes out of nine cannot reach p0 = 0.50.

This is acceptable if domains have no more than four assessment attempts, or if later blocks follow a prospectively specified size policy. Do not reset the attempt counter to evade the spending schedule.

Also preserve the distinction between:

- A formally false $p_{\mathrm{in}}\ge0.50$ statement.
- A certified prediction that fails the separate clean-RMSE operational target.

The latter need not imply the former.

## 5. Finite next revision and authorization boundary

This does **not** call for another conceptual redesign. The necessary work is a bounded specification pass:

| Required addition or correction | Findings closed |
| --- | --- |
| Certificate distribution/context contract and attempt lifecycle | R2-P1-01 |
| Exact codec and complete parameter-support table | R2-P1-02 |
| Closed search-space definition and exact screening/ranking rule | R2-P1-03 |
| Label-independent splitting and complete symmetry-tie policy | R2-P1-04 |
| Deterministic optimizer selection, solve accounting, and revision scheduling | R2-P1-05 |
| Parent–child generator and correspondence-validity definitions | R2-P1-06 |
| Explicit event/generator/prior manifests and separate smoke fixtures | R2-P1-07 |
| One Boolean evaluator and claim-decision specification | R2-P1-08 |

**No performance sweep is needed to close these findings.** The current hold is at the specification level. Once these contracts are coherent, implementation and the fourteen G0 checks can proceed without reopening U4 or U5.

YAML

`review: U6_ROUND2_BLUEPRINT_CLOSURE
reviewed_commit: 7c36117a3cb34ccdf511f47ebd2345401f9eb19a

VERDICT: REVISE_BLUEPRINT
P0_COUNT: 0
P1_COUNT: 8
GO_BUILD: false

original_critical_finding:
  U6-R1-P0-01: CLOSED
  reason: >
    The invalid RMSE confidence claim has been replaced by a correct
    one-sided Clopper-Pearson construction for an explicitly narrowed
    in-tolerance probability estimand.

remaining_blockers:
  - U6-R2-P1-01_certificate_distribution_and_epoch_contract
  - U6-R2-P1-02_exact_codec_and_parameter_supports
  - U6-R2-P1-03_catalog_search_space_consistency
  - U6-R2-P1-04_partition_and_prediction_equivariance
  - U6-R2-P1-05_optimizer_selection_and_solve_accounting
  - U6-R2-P1-06_correspondence_generation_and_validity_labels
  - U6-R2-P1-07_complete_experimental_manifests
  - U6-R2-P1-08_deterministic_gates_metrics_and_claim_rules

verified:
  attachments_match_pinned_github_files: true
  reviewed_changes_are_document_only: true
  sealed_u4_source_changes_detected: false
  sealed_u5_source_changes_detected: false

next_action:
  bounded_specification_revision: true
  new_performance_experiment_required: false
  production_implementation_authorized: false
  reopen_u4_or_u5: false
  GO_BUILD_condition: all_eight_remaining_P1_contracts_closed`

**The new certificate and several governance repairs are valid. The remaining reason to withhold GO_BUILD is that v2 still permits materially different search procedures, experiments, and verdicts under the same claimed frozen specification.**
