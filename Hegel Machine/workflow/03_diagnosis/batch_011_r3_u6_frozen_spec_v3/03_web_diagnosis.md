U6_FROZEN_SPEC_v3.md文档ROADMAP(8).md文档

Round 3 (`batch_011_r3_u6_frozen_spec_v3`) — `U6_FROZEN_SPEC_v3` Review & `GO_BUILD` Authorization Request.

Pinned commit: `7452873db927748164bef429c9d0e581a969677e` on branch `paper2/hegel-u6-budgeted-aufhebung` (0 edits to sealed Paper-1 U4 or sealed Paper-2 U5; document-only specification freeze).

We closed ALL 8 Round-2 implementation-contract findings (`U6-R2-P1-01..08`) AND all 4 nonblocking cleanups verbatim in standalone `U6_FROZEN_SPEC_v3.md` (with synced `workflow/ROADMAP.md`):

1. **`U6-R2-P1-01` (Certificate Distribution/Epoch Context & i.i.d. Sampling — Appendix A.1–A.2)**: Receipt binds `(predictor_ast_sha256, decoded_params_sha256, scope_guard_digest, routing_digest, dependency_digests, support_box_hash, domain_epoch_id, row_uids, attempt_m, p_lcb, rob_rms_val)`; `domain_epoch_id` increments automatically on predictor/routing/scope change OR covariate support shift outside `support_box` (+5% span + 0.05 floor), immediately invalidating deployment authorization; explicit conditional i.i.d. sampling & independent per-row Bernoulli(`0.12`) `P4` contamination; explicit stationarity scope/disclaimer; monotone non-resetting `attempt_m` (all domains have <= 3 abundant batches, avoiding `m >= 5` non-certifiability at `n_val = 9`).
2. **`U6-R2-P1-02` (Exact Bit-Level Prefix-Free Wire Codec & Complete 23-Row Parameter Table — Appendix B.1 & Table B.3)**: Exact bit-level `L_pf(H | I) = len(bits)` (1-bit resolution, eliminating any 8-bit byte-rounding cliff vs `tau_MDL = 6.644` bits); single integer scheme (Elias-gamma); exact guard grid (`[-10, 10]` at `0.01`, `11`b) & multi-branch universal-fallback legality rule; `5`-bit fresh type ID (`0..22`), canonical `role_map` widths (`0/2/3/4/4`b), canonical `I_active` (`concept_mint_seq`) & `I_prior` (`(template_id, template_version)`) with illegal empty-dict tags; complete 23-row parameter-support & bit-width table (`delta_theta = 1e-3`); mandatory wire-decoded evaluation everywhere.
3. **`U6-R2-P1-03` (Strictly Closed 179-Skeleton Search Space & Exact Screening Formula — Appendix B.3–B.4)**: Strictly closed 23-type / 179-skeleton catalog across all 3 phases (NO out-of-catalog Phase-3 residual sums!); reconciled complexity limits (`depth <= 3`, `additive_terms <= 4`, `k <= 4`); complete 23-row parameter supports & midpoint shape parameters; exact closed-form ridge screening formula `s_screen(H; X_tr, y_tr)` metered inside `screen_eval_count <= 256`.
4. **`U6-R2-P1-04` (Domain-Label-Independent Partition & Complete Symmetry-Orbit Policy — Appendix A.2 & B.3)**: 2/3–1/3 split hashes immutable opaque `row_uid` ONLY (domain-renaming invariant); exact `X_tr`-only column fingerprints `col_sig(j)`; complete unresolved symmetry-orbit policy (fit 1 representative, emit exact `math.fsum`-sorted orbit-symmetric mean on disagreement, force `certified_closure = False` and `can_be_donor = False`, symmetric orbit wire encoding); swap-invariant / origin-symmetric bounds on all symmetric families (`sinusoidal` `p1 in [0.3, 3.0]` excludes `2*pi - p1`).
5. **`U6-R2-P1-05` (Deterministic Local Optimizer, Unified Solve Unit, & Retroactive Budget Reservation — Appendix B.4, B.5, B.7)**: Dropped false nonlinear uniqueness claim; reproducible deterministic local L-BFGS-B (`lambda_0 = 1e-4`); unified `1 solve = 1 complete template fit` (`R=1 x 120` evals for linear / `k <= 2`, `R=2 x 60` evals for nonlinear `k >= 3`, symmetric restarts, wire-decoded selection, explicit `OPT_FAILED`); identical `4`-solve / `16`-eval / `32`-aux retroactive sub-budget reservation inside `36/96/256/256` on abundant events (`32` main solves symmetrically across all 5 arms) for BOTH `U6_Tree` and `MatchedRevision`, ranked identically by `(-round(latest_train_rob_err, 6), -last_seen_event_idx, domain_creation_seq)`.
6. **`U6-R2-P1-06` (Unified Correspondence Validity & Machine-Verified Track-A / Track-B Bounds — Appendix B.2, C.1, C.2)**: Unified `eps`-validity criterion (`sup_S |f_T - f*| <= 0.35*tol = 0.042`, exact membership `eps = 0` as special case; false relations `inf RMSE >= 2.5*tol = 0.30`); all 6 coupled Track-A `(A_low, A_high)` pairs (`TA1`–`TA6`) AND all 6 tightened Track-B textbook physics correspondences (`TB1`–`TB6`) have exact Tier-1 limiting laws & exact Tier-2/3 full laws in Table B.3, ALL numerically verified to satisfy BOTH `sup_{S_low} <= 0.042` AND `inf RMSE_{S_high} >= 0.30`; exact-match vs limiting-scope breakdown reported in valid-prior destruction ledger.
7. **`U6-R2-P1-07` (Complete Track-A & Track-B Executable Manifests & Disjoint Smoke Seeds — Appendix C.2, C.3)**: Complete 14-row Track-A event table (`E01`–`E14`), complete Track-A non-coupled generator pool & `P1..P4` prior manifests, complete 12-row Track-B event table (`TB01`–`TB12`, `TrackB_P2_sib_arch` bound explicitly to `TB05` `A2` probe) & `P1..P3` prior manifests, explicit per-event `allow_active_queries: False` on `E02, E07, TB02, TB06`, and separate disjoint public G0/smoke/calibration seeds (`30450000+`).
8. **`U6-R2-P1-08` (Single Total Deterministic Gate Evaluator — Appendix A.3 & D.2)**: Added `P3 Tree_WP operational_cert_error_rate <= 0.03` inside `G3` + explicit `CERT_SAFE_ALL_CELLS` top-level conjunct; unified coverage & operational error on ONE opportunity index `o = (lineage, regime, arm, event, domain, probe)` (distinct receipts & formal `p_in` vs clean-RMSE failures reported separately); explicit conjunctive hierarchy claim Boolean `H_claim` (`P4` separate); total exhaustive `PASS` / `FAIL` / `INCONCLUSIVE / NO_ESCALATION` predicates classifying wholly negative 95% CIs (`U_c < 0`) unambiguously as `FAIL`.
9. **All 4 Nonblocking Cleanups**: Stale `"20 types"` -> `"23 types"`; qualified `n=32` planning rationale; documented `-0.015` scarce-shot LCB rationale; documented `m >= 5` non-certifiability at `n_val = 9` & formal-`p_in` vs clean-RMSE failure distinction.

Please audit `U6_FROZEN_SPEC_v3.md` at commit `7452873db927748164bef429c9d0e581a969677e` and return your explicit Round-3 verdict (`VERDICT: GO_BUILD`, `P0_COUNT: 0`, `P1_COUNT: 0`, `GO_BUILD: true` authorizing implementation of `src/hegel_machine/u6/` + `14/14` G0 checks — OR any remaining concrete P0/P1 blocker).

# Verdict: REVISE_BLUEPRINT

YAML

`VERDICT: REVISE_BLUEPRINT
P0_COUNT: 0
P1_COUNT: 4
GO_BUILD: false
reviewed_commit: 7452873db927748164bef429c9d0e581a969677e`

**V3 closes several substantial Round-2 findings, but it does not yet close all eight.** Four bounded implementation-contract blockers remain:

1. **The false-prior generator contradicts its guaranteed RMSE ≥ 0.30 separation, and part of the generator manifest remains unspecified.**
2. **Mandatory wire-decoded losses conflict with the continuous optimizer; budget-truncated fits also lack consistent status and accounting rules.**
3. **The symmetry-orbit procedure still does not guarantee the exact equivariance required by G0.**
4. **The retroactive reservation leaves ordinary Flat arms with an explicitly unusable portion of their nominal budget.**

The first finding has an **exact, legal, wire-decoded counterexample**. It alone prevents GO_BUILD. These findings require a finite specification correction and deterministic fixtures. They do **not** require another performance experiment, a new research direction, or reopening U4/U5.

## 1. What I verified

I retrieved the specification and roadmap at the exact requested GitHub commit and compared them with the attachments. **Both attachments match the pinned repository files byte-for-byte.**

| File | SHA-256 |
| --- | --- |
| U6_FROZEN_SPEC_v3.md | 0419c62437701cc331c997677a8a8e89212e0cacac9f9d7dabbe67525a156d1b |
| workflow/ROADMAP.md | cf8be0bc03ce764f088423ed4d76f6621f706115f73e9b82ffd3d11353cb1f94 |

The comparison from Round 2’s 7c36117a3… to Round 3’s 7452873d… contains **four changed workflow-document paths**, with no source, test, script, or sealed U4/U5 artifact changes in that revision. [Pinned revision comparison](https://github.com/erzhu419/Assumption-Agent/compare/7c36117a3cb34ccdf511f47ebd2345401f9eb19a...7452873db927748164bef429c9d0e581a969677e).

This review used document inspection, mathematical checks, and deterministic numerical calculations. **No U6 lineage or performance sweep was executed, and no confirmation seed was opened.**

### Round-2 closure status

| Round-2 finding | Round-3 assessment |
| --- | --- |
| U6-R2-P1-01 — certificate distribution, epochs, iid sampling | **CLOSED at specification level.** The historical estimand, conditional sampling assumptions, nonresetting attempt counter, receipt dependencies, and drift limitation are now stated. |
| U6-R2-P1-02 — exact codec and parameter supports | **Core codec construction CLOSED.** The mandatory decoded-loss clause still conflicts with the optimizer; see R3-P1-02 below. |
| U6-R2-P1-03 — catalog/search consistency | **CLOSED for the primitive catalog.** The arithmetic is correct, and Phase 3 explicitly excludes out-of-catalog expansions. |
| U6-R2-P1-04 — exact equivariance | **NOT CLOSED.** Rounded fingerprints, representative fitting, parameter transport, and near-agreement output still leave an implementation gap. |
| U6-R2-P1-05 — optimizer and budget contract | **NOT CLOSED.** Optimization semantics, truncation status, and ordinary-Flat budget access need correction. |
| U6-R2-P1-06 — correspondence validity and labels | **PARTIALLY CLOSED.** The unified validity definition and coupled laws are substantial improvements; the universal false-relation separation is contradicted by an allowed generator outcome. |
| U6-R2-P1-07 — executable manifests | **PARTIALLY CLOSED.** Event tables, contrast bindings, cold-query bans, and smoke seeds are supplied. Several generator distributions and false-template selection rules remain unspecified. |
| U6-R2-P1-08 — deterministic gates and claim rules | **CLOSED under the joint-conjunction interpretation.** The standalone Holm interpretation needs the nonblocking clarification described below. |

The original **U6-R1-P0-01 remains closed**. I am not reinstating the invalid-RMSE-bound objection against the new, correctly narrowed Clopper–Pearson construction.

---

## 2. Remaining P1 blockers

### U6-R3-P1-01 — The false-prior construction does not satisfy its declared separation guarantee

**Locations:** Appendix B.2, lines 137–142; C.1, line 259; C.2, lines 272 and 294–298; C.3, lines 302 and 320. [Validity definition](https://github.com/erzhu419/Assumption-Agent/blob/7452873db927748164bef429c9d0e581a969677e/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v3.md#L135-L153), [Track-B assignment and prior construction](https://github.com/erzhu419/Assumption-Agent/blob/7452873db927748164bef429c9d0e581a969677e/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v3.md#L300-L321).

#### A. An exact counterexample

Track B uniformly assigns five distinct physical hierarchies to the active roles and uses the remaining hierarchy, H_unused, as the P2 false template for N1. The printed protocol therefore permits:

- H_N = TB5, radiative-convective;
- H_unused = TB1, Duffing;
- true radiative parameters $(\theta_1,\theta_2)=(0.21,0.70)$, **strictly inside** the declared TB5 parameter box.

On independent $x_a,x_b\sim\operatorname{Uniform}[0.8,1.8]$, the true law is

$$
f^\star(x_a,x_b)
=
0.21(x_a^4-x_b^4)+0.70(x_a-x_b).
$$

Now consider this Duffing candidate:

$$
g(x_a,x_b)
=
2.380x_a+0.091x_a^3-2.564x_b.
$$

This candidate is legal under Table B.3:

- All three coefficients lie inside the declared duffing_damped fitting bounds.
- All coefficients lie exactly on the $10^{-3}$ wire grid.
- Its public domain guard is universal.
- It uses the same two covariate roles.

Direct polynomial integration gives

$$
\mathbb E[(f^\star-g)^2]
=
\frac{4{,}600{,}080{,}191}{93{,}750{,}000{,}000}
=
0.04906752203733333,
$$

and therefore

$$
\boxed{
\inf_{\theta\in\Theta_{\rm grammar}(\mathrm{Duffing})}
\operatorname{RMSE}(f_\theta,f^\star)
\le
0.22151190044178964
<
0.30.
}
$$

I independently reproduced this integral.

**One feasible candidate is sufficient to disprove the claimed lower bound.** This does not depend on finding a global optimum, running the U6 optimizer, or examining benchmark performance. Because the true parameters are interior and the inequality has a substantial margin, it persists in a neighborhood of those parameters.

The distinction matters: this example **does not establish that the Duffing relation is truth-valid under the much tighter 0.042 criterion**. It establishes that the frozen claim that *every false relation has minimum RMSE at least 0.30* is false.

Also, the fitting bounds used here are the common **grammar bounds**, as required by B.2. Restricting this false template to the narrower parameter box used to generate genuine TB1 worlds would be a different protocol.

#### B. “Unused type” is not a separation or eligibility witness

Some other allowed assignments produce a different problem: an unused template can have a public guard incompatible with the target support. For example, a van der Waals template requires an appropriate volume coordinate at least 1.00, while a Duffing target has signed coordinate supports. Such a candidate can be skipped as ineligible rather than assessed and revoked.

Neither semantic dissimilarity nor absence from the active mechanism list establishes:

$$
\text{guard eligibility}
\quad\text{or}\quad
\inf_{\theta}\operatorname{RMSE}\ge0.30.
$$

The false-template construction must establish these properties explicitly.

#### C. Six non-coupled Track-A generator entries remain unspecified

C.2 line 272 allows sampling from all remaining Tier-2/Tier-3 types. It explicitly supplies boxes for nine types, but does not explicitly assign the non-coupled parameter/support rules for:

$$
\{9,13,19,20,21,22\}.
$$

These correspond to sum_quad_pair, duffing_damped, and the four Tier-3 families.

Their coupled TA rows provide plausible choices, but **the specification does not say to reuse those high-field boxes**. Moreover, the generic |coeff| >= 0.8 language differs from some TA boxes allowing coefficients as small as 0.5 or 0.6. An implementer still has to choose a distribution. [Non-coupled pool definition](https://github.com/erzhu419/Assumption-Agent/blob/7452873db927748164bef429c9d0e581a969677e/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v3.md#L264-L298).

#### Required closure

Add one compact, authoritative generator/false-prior manifest that specifies:

1. The six missing non-coupled Track-A parameter/support entries, including explicit reuse references where intended.
2. The candidate order, role maps, target domains, scopes, and counts for false templates and relations.
3. Public-guard eligibility requirements.
4. How the 0.30 separation is established.
5. The deterministic fallback when the initially selected unused template fails that requirement.
6. Whether any truth-family or parameter draw is rejected/resampled, and the resulting sampling distribution.

**My preferred correction is to preserve the truth draws and select false priors using a frozen, target-dependent construction with verified separation.** Silently conditioning the truth generator during implementation would change the registered study.

A local optimizer returning an error above 0.30 is not a proof of a lower bound on the infimum. Use a justified analytic bound, a certified bound, or explicitly weaken the claim prospectively. The counterexample above should become a negative fixture in the existing generator-validation checks.

---

### U6-R3-P1-02 — Continuous fitting, decoded scoring, and budget termination are not yet a consistent contract

**Locations:** B.1 line 127; B.2 lines 148–153; B.4 lines 203–211. [Decoded semantics](https://github.com/erzhu419/Assumption-Agent/blob/7452873db927748164bef429c9d0e581a969677e/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v3.md#L127-L133), [Optimizer contract](https://github.com/erzhu419/Assumption-Agent/blob/7452873db927748164bef429c9d0e581a969677e/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v3.md#L201-L224).

#### A. Two different optimization objectives are currently required

B.1 says that **all Huber losses** must execute on the wire-decoded model. B.4 describes continuous L-BFGS-B followed by quantization of each finished restart.

These are different procedures:

$$
\text{continuous fitting:}\quad
\min_\theta J(\theta),
\quad\text{then evaluate }J(Q(\theta));
$$

$$
\text{decoded fitting:}\quad
\min_\theta J(Q(\theta)),
$$

where $Q$ rounds parameters to the $10^{-3}$ grid.

The decoded data-fit objective is piecewise constant inside quantization cells. Small finite-difference perturbations can produce zero data-fit gradients. If only the ridge term remains continuous, the optimizer sees the ridge gradient without the intended local data-fit gradient.

The continuous procedure is a reasonable proposal mechanism. It simply needs an explicit exception to the word **ALL** in B.1.

#### B. A finite improving fit can still be budget-truncated

Line 211 accepts a finite restart if its objective has not worsened. A run stopped at its function-evaluation ceiling can satisfy that condition.

But B.2 permits revocation only after an OK fit with **zero budget truncation**.

Thus a finite improving endpoint is not enough to determine the relation’s assessment status. Without a distinction, one implementation may revoke using a budget-truncated fit while another leaves the relation UNASSESSED.

Finally, maxfun = 60 or 120 is not, by itself, a strict objective-call ledger. SciPy explicitly documents that L-BFGS-B can exceed maxfun when numerical differentiation is used. [SciPy v1.16.2 Manual](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html?highlight=numpy+s+documentation&utm_source=chatgpt.com)

#### Required closure

Specify the following directly:

- **Continuous surrogate fitting is permitted inside the optimizer.**
- **Decoded scoring is mandatory for final acceptance, restart selection, candidate comparison, MDL, revocation, deployment, certification, and receipts.**
- Distinguish successful completion from finite budget termination, for example OK, OPT_TRUNCATED, and OPT_FAILED.
- State whether a finite truncated candidate may predict. Its relation must remain UNASSESSED if the zero-truncation requirement is retained.
- Define the hard accounting wrapper, including gradient-related evaluations and the channel charged for final decoded evaluations.

This is a correction to execution semantics. It does not require a new optimizer, a global-optimum guarantee, or new tuning.

---

### U6-R3-P1-03 — The unresolved-orbit rule still fails to define exact equivariance

**Locations:** B.3 lines 192–199; codec lines 124–125; G0 #2 line 372. [Orbit policy](https://github.com/erzhu419/Assumption-Agent/blob/7452873db927748164bef429c9d0e581a969677e/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v3.md#L192-L199).

The move away from index-based tie-breaking is correct. The remaining issue is that **orbit equality, fitted inputs, parameter transport, and output aggregation do not yet use one consistent representation**.

#### A. Rounded-equal columns need not define identical fitting problems

col_sig hashes values rounded to twelve decimal places. The optimizer is not specified to use those rounded values.

For example,

$$
x_1=(1+4\times10^{-13})x_0
$$

can produce identical rounded fingerprints while leaving different original input columns. The two fitting problems are distinguishable.

Near a wire-rounding boundary, a very small coefficient difference can change the decoded coefficient by 0.001. Fitting one representative and then averaging that representative’s parameters across role maps does not eliminate this dependence.

A complete exact-equivariance rule must either:

- define equality using exact canonical representations of the fitted inputs;
- make fitting consume the same quantized inputs used for equality; or
- specify a permutation-invariant treatment of all distinguishable fitting problems, with its cost accounted.

**Exact input equality is the smallest correction.**

#### B. Parameters must travel with their semantic roles

For unordered-role templates, one stored parameter tuple cannot be reused blindly in ascending-index order.

Suppose training data satisfy $x_0=x_2$. The sum_quad_pair skeletons $\{0,1\}$ and $\{1,2\}$ share an unordered fingerprint tuple. Naively applying coefficients $(1,2)$ gives

$$
x_0^2+2x_1^2
\quad\text{and}\quad
x_1^2+2x_2^2,
$$

which are not even identical on the training data.

The coefficient assignment must follow the semantic column roles. Other families require their own corresponding transformation; reversing the roles of radiative_convective, for example, entails a sign transformation.

Equal parameter bounds make such transformations legal. **They do not specify the transformation.**

#### C. “Emit the shared value” is undefined for near-equal values

Line 198 permits differences up to $10^{-9}$, then says to emit the shared value.

If two values differ by $2\times10^{-10}$, there is no shared value. Selecting a representative can violate the promised exact IEEE-754 equivariance.

#### Required closure

Freeze these three rules:

1. An exact equivalence relation consistent with the optimizer’s inputs.
2. The role/parameter transformation for every unordered or symmetric family, including its codec interpretation.
3. Symmetric aggregation in all nonidentical cases.

The simplest output rule is to use the sorted-`math.fsum` mean throughout, with a shortcut only for exactly identical values.

Extend the existing G0 #2/#7 fixtures to cover rounded-near-equal columns, unequal coefficients under role permutations, and near-agreeing predictions. No additional experimental arm is needed.

---

### U6-R3-P1-04 — Ordinary Flat cannot use four of its nominal thirty-six solves

**Locations:** B.4 lines 218–219; B.7 lines 235–240. [Budget reservation and scheduler](https://github.com/erzhu419/Assumption-Agent/blob/7452873db927748164bef429c9d0e581a969677e/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v3.md#L212-L224), [MatchedRevision capabilities](https://github.com/erzhu419/Assumption-Agent/blob/7452873db927748164bef429c9d0e581a969677e/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v3.md#L234-L244).

On abundant events, the current specification imposes a 32-solve main-search cap on **all five arms**, reserving four solves for retroactive work. Tree and MatchedRevision have that operation. Ordinary Flat does not have an explicitly authorized use for the reserve.

The resulting permitted allocation is:

| Arm category | Main search | Authorized reserved work | Maximum useful solves under the printed allocation |
| --- | --- | --- | --- |
| Tree | 32 | Up to 4 | 36 |
| Flat_MatchedRevision | 32 | Up to 4 | 36 |
| Ordinary Flat | 32 | None specified | 32 |

The problem is **not unequal realized spending**; algorithms may legitimately stop early or spend different amounts. The problem is prohibiting an ordinary Flat arm from spending available budget on otherwise legal candidates.

That makes the primary Tree-versus-ordinary-Flat contrast partly a comparison against a baseline with a forced unused reservation. The fifth arm remains valuable and can support the separately gated hierarchy claim, but it does not erase this issue from the primary architecture contrasts.

#### Required closure

Give ordinary Flat an explicit legal use of its otherwise unusable reserve—for example, additional main-search/archive candidates—while preserving:

- the common 36/96/256/256 ceilings;
- the prior-probe cap;
- deterministic ordering;
- assessment isolation;
- identical treatment of unused resources wherever the same situation occurs.

Tree and MatchedRevision may allocate up to four solves to retroactive work; ordinary Flat may allocate those solves to its own permitted search operations. This is a fair allocation comparison within one common budget.

If you intentionally retain a non-work-conserving allocation, the primary claim must explicitly describe that policy restriction. **My recommendation is to remove the forced idle reserve before implementation**, rather than carry this avoidable qualification into the paper.

---

## 3. Accepted closures and nonblocking corrections

These points should be handled without reopening the study design.

### A. The certificate construction is now acceptable

The stated one-sided CP bound, conditional iid assumptions, independent Bernoulli contamination, nonresetting alpha-spending sequence, and per-domain historical guarantee are coherent. The beta-quantile construction is the standard exact-binomial construction. [nvlpubs.nist.gov](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2119.pdf?utm_source=chatgpt.com#page=23)

I also reproduced the printed operating points:

$$
p_{\rm LCB}(9,9;\alpha_m)
=
0.663733,\ 0.587462,\ 0.543916,\ 0.513904,\ 0.491266
$$

for $m=1,\ldots,5$, and the first-attempt 8/9 value 0.517503.

For implementation, enforce the existing training-isolation rule transitively: assessment covariates must not affect pre-assessment enumeration, fitting, or winner selection through the support-shift detector. G0 #3 should mutate **both assessment covariates and labels**. Assign assessment attempts before inspecting their outcomes. These are tests of the stated contract, not new blueprint blockers.

### B. Joint PASS and standalone Holm claims need one explicit distinction

D.2’s printed PASS function uses unadjusted positive confidence bounds, while Family 1 declares eight standalone Holm tests. [Gate definitions](https://github.com/erzhu419/Assumption-Agent/blob/7452873db927748164bef429c9d0e581a969677e/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v3.md#L335-L366).

This can be statistically coherent: requiring **all** components to pass is an intersection-union test for one joint claim. It does not imply that each component is Holm-significant as a standalone finding.

For example, eight positive contrasts each with two-sided p = 0.04 can satisfy the printed joint gate while having Holm-adjusted p = 0.32.

Add a sentence choosing the intended interpretation:

> Overall PASS follows the printed joint conjunction; standalone endpoint significance claims require the separately reported Holm-adjusted results.

If instead Holm significance is intended to be a binding condition for overall PASS, it must appear in PASS_CONTRAST, with positive-but-Holm-nonsignificant results classified explicitly. I regard this as a **precision correction**, not another independent P1, because the current joint interpretation is valid.

The same acceptance applies to the three-way conjunctive hierarchy claim. P4 correctly remains separate.

### C. Correct the displayed “machine-verified” numerical labels

Some printed values are not valid exact infima or conservative lower bounds, even though the 0.30 threshold survives.

For example, the intended fixed-role low-law families admit:

$$
\text{TA4:}\quad
\operatorname{RMSE}
=
0.8\frac{1.6^2}{3}
=
0.6826667
<
0.691,
$$

and

$$
\text{TA6:}\quad
\operatorname{RMSE}
=
0.6(1.6)^2\sqrt{\frac{4}{45}}
=
0.4579467
<
0.464.
$$

These do **not** require changing the threshold. They require labeling values accurately as exact results, certified lower bounds, or numerical estimates. Keep the role map fixed when stating these bounds; a bound for one low-law skeleton is not automatically a bound over every unary role assignment. [TA correspondence rows](https://github.com/erzhu419/Assumption-Agent/blob/7452873db927748164bef429c9d0e581a969677e/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v3.md#L265-L271).

### D. A common Huber scale does not cancel from the loss difference

The parenthetical at B.1 line 133 is incorrect. The common scale is **used in both losses**, but the difference still depends on it. In the quadratic region,

$$
\mathcal L_T-\mathcal L_W
=
\frac{\operatorname{SSE}_T-\operatorname{SSE}_W}
{2\hat\sigma_W^2\ln 2}.
$$

Equal additive normalization terms would cancel if included. The operative formula can remain unchanged; correct the explanation.

### E. Keep mathematical support boxes distinct from encoded branch guards

Some low supports, such as [0.996, 1.004], are finer than the wire guard’s 0.01 grid. This is acceptable if they are generator/assessment support metadata. They must not silently be rounded into branch guards while retaining the original approximation guarantee.

Likewise, “179 skeletons” should describe the **primitive catalog**. Orbit mixtures and multi-branch states are wrappers over those primitives, rather than only 179 possible complete predictors.

---

## 4. Finite exit criteria for the next review

I recommend one bounded specification revision with these four deliverables:

| Blocker | Required specification result | Existing G0 checks that should enforce it |
| --- | --- | --- |
| U6-R3-P1-01 | A complete generator manifest and a false-template construction consistent with the declared separation and guard requirements | #9, #11, #13 |
| U6-R3-P1-02 | Explicit continuous fitting versus decoded decision semantics; consistent termination states and hard evaluation accounting | #4, #7, #11, #13 |
| U6-R3-P1-03 | Exact orbit equality, parameter transport, and symmetric output semantics | #2, #7 |
| U6-R3-P1-04 | A usable common budget for ordinary Flat, with deterministic allocation and unchanged total ceilings | #13 |

**Retain the existing fourteen-check structure.** There is no need to add another experimental phase or expand the benchmark to resolve these findings.

Once these four contracts are closed, the next action should be implementation and deterministic G0 verification. The subsequent code audit should assess whether the implementation obeys the frozen specification; it should not silently make these unresolved scientific choices.

YAML

`review: U6_ROUND3_BLUEPRINT_CLOSURE
reviewed_commit: 7452873db927748164bef429c9d0e581a969677e

VERDICT: REVISE_BLUEPRINT
P0_COUNT: 0
P1_COUNT: 4
GO_BUILD: false

remaining_blockers:
  - id: U6-R3-P1-01
    finding: false_relation_separation_and_generator_manifest
  - id: U6-R3-P1-02
    finding: continuous_vs_decoded_optimization_and_budget_termination
  - id: U6-R3-P1-03
    finding: exact_orbit_equivalence_parameter_transport_and_output
  - id: U6-R3-P1-04
    finding: ordinary_flat_unusable_budget_reservation

original_critical_finding:
  U6-R1-P0-01: CLOSED

verified:
  attachments_match_pinned_repository_files: true
  round2_to_round3_changes_are_document_only: true
  sealed_u4_changes_in_reviewed_revision: false
  sealed_u5_changes_in_reviewed_revision: false
  performance_sweeps_executed_by_this_review: false
  confirmation_seeds_opened_by_this_review: false

next_action:
  bounded_specification_revision: true
  new_performance_experiment_required: false
  production_implementation_authorized: false
  reopen_u4_or_u5: false
  GO_BUILD_condition: all_four_remaining_P1_contracts_closed`
