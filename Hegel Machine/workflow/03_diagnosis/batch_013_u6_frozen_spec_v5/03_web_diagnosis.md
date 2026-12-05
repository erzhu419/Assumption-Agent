U6_FROZEN_SPEC_v5.md文档ROADMAP(10).md文档

Round 5 (`batch_013_u6_frozen_spec_v5`) — Final `U6_FROZEN_SPEC_v5` Closure of Sole Remaining Blocker `U6-R4-P1-01` & `GO_BUILD` Request.

Pinned commit: `dc3d2f4242ea2ddf9815d2f4575d3cd12657903b` on branch `paper2/hegel-u6-budgeted-aufhebung` (0 edits to sealed Paper-1 U4 or sealed Paper-2 U5; document-only specification freeze; 0 confirmation seeds opened).

All five deliverables from Round 4 Section 5 closing sole remaining blocker **`U6-R4-P1-01`** (plus all Section-4 implementation notes) are complete in standalone `U6_FROZEN_SPEC_v5.md` and synced `workflow/ROADMAP.md`:

1. **Replaced Unenclosed GL16 with Rigorous Certified Lower Enclosures (`underline_rho_cert >= 0.301` exclusively governs acceptance — Appendix C.2)**:
   - Raw GL16 is strictly demoted to non-certifying diagnostics and NEVER used for false-prior acceptance.
   - **Stage 1 Path 1A (Exact Rational Arithmetic for Polynomial Truths `8, 9, 11, 13, 21`)**: Computes exact rational moments, exact rational `G^{-1}`, and exact rational `rho_exact^2 = c - b^T G^{-1} b` in Python `fractions.Fraction` (zero quadrature error, zero float rounding): `TB5(0.21, 0.70)` vs `Duffing` gives exact rational `233006427225859/4748703500000000` (`underline_rho_cert = 0.22151157 < 0.301` REJECTED) and vs `bilinear` gives `299239129/234375000` (`1.12993523 >= 0.301` ACCEPTED).
   - **Stage 1 Path 1B (Outward-Rounded Kink-Split Cell-Interval Enclosure for Non-Polynomial Truths `10, 12, 14, 15, 16, 17, 18, 19, 20, 22`)**: Exact rational `G^{-1}` wrapped in outward-rounded intervals, axis partition explicitly split at `0.0` (no cell ever crosses an `|x|` kink), exact stationary-point-aware elementary interval ops with `math.nextafter(..., +/-inf)` outward rounding on EVERY op, and exact supremum of convex `b^T G^{-1} b` over all `2^k <= 8` hyperrectangle corners: `underline_rho_cert = sqrt(max(0, nextafter(c_lo - Q_hi, -inf))) <= inf_{theta in R^k} RMSE`.
2. **Complete Continuous-Parameter-Box Stage-2 Uniform Proof Table (`Table C.2b`, ALL 15 Mechanisms `8..22`)**:
   - Proves `underline_rho_uniform(t) >= 0.3128 > 0.301` uniformly over EVERY continuous `theta in Theta_true(t)`: 13 exact closed-form elementary analytic proofs + 2 pure-monotonicity outward-rounded 1D interval proofs for types `16` (`>= 0.4294`, zero unimodality assumption!) and `17` (`>= 0.3128` at `24x64`, `>= 0.3187` at `32x128`). Combined with Pigeonhole availability (`>= 7 - k >= 1` unused 1/2-var universal-guard types), Stage-2 fallback termination is proved universally with zero truth resampling.
3. **Both Mandatory Fixtures in `G0 #9`**:
   - Adds your exact `sum_rational_pair(1.3, 0.5, 1.3, 0.5)` vs `bilinear` fixture verifying (i) raw GL16 (`1.157061 > 1.155876`) is NEVER treated as a lower bound, (ii) outward-rounded interval `underline_rho_cert = 0.975190 <= 1.15587626` at `N=32` (`1.074078` at `N=64`) is strictly below the analytic optimum AND `>= 0.301`, and (iii) acceptance uses `underline_rho_cert` exclusively — alongside the exact-rational `TB5(0.21, 0.70)` vs `Duffing` negative fixture.
4. **Registered High-Support Scope Preserved in Applicability & Truth Ledgers**:
   - Explicitly carries registered scopes (`A1[S_high]`, etc.) into relation applicability, revocation checks, and truth ledgers, stating explicitly that `valid_prior_total = 0` in `P3` refers strictly to the registered garbage-relation scopes.
5. **All Section-4 Implementation Notes Folded Directly Into `v5`**:
   - Initializer `J_fit(H_init_dec)` charged to `candidate_eval_count` (cached when identical to endpoint; `max_candidate_evals = 144 = 36*4` across all 5 arms); exhaustive fail-closed mapping of abnormal non-convergent L-BFGS-B exits (`OPT_TRUNCATED`/`OPT_FAILED`, relation `UNASSESSED`); literal byte-vector confirmation after `col_sig` hash match; `-0.0 -> +0.0` normalization & zero-centered canonical grid decoding `(q_k - N_k/2)/1000.0` for symmetric bounds; accurate budget wording (full common budget accessibility for ordinary Flat; prospectively fixed bounded reservation policy for retroactive-capable arms); Table C.1/C.2 diagnostic labels separated explicitly from certificates.

Please audit `U6_FROZEN_SPEC_v5.md` at commit `dc3d2f4242ea2ddf9815d2f4575d3cd12657903b` and return your explicit Round-5 verdict (`VERDICT: GO_BUILD`, `P0_COUNT: 0`, `P1_COUNT: 0`, `GO_BUILD: true` authorizing implementation of `src/hegel_machine/u6/` + `14/14` G0 checks — OR any remaining concrete blocker).

# Verdict: GO_BUILD

YAML

`VERDICT: GO_BUILD
P0_COUNT: 0
P1_COUNT: 0
GO_BUILD: true
reviewed_commit: dc3d2f4242ea2ddf9815d2f4575d3cd12657903b`

**I accept closure of U6-R4-P1-01 at the specification level. Implementation of src/hegel_machine/u6/ and the fourteen deterministic G0 checks is now authorized. No further blueprint review cycle is required on the findings reviewed here.**

V5 replaces the invalid quadrature-as-certificate step with a mathematically valid construction: exact polynomial moments, interval enclosures for nonpolynomial moments, and a uniform conditional-variance argument for the fallback. The optimizer, symmetry, budget, and scope changes also preserve the previously closed contracts.

**This is blueprint approval and build authorization.** The implemented numerical routines must satisfy the outward-enclosure contract, and the resulting code and G0 receipts still require the planned post-build audits before performance sweeps. In particular, the specification’s phrase *outward-rounded interval* must be implemented literally; an ordinary platform transcendental function followed by one nextafter is not sufficient by itself.

## 1. Exact-pin verification

I retrieved the specification and roadmap at the requested commit. Both match the attachments byte-for-byte.

| File | SHA-256 |
| --- | --- |
| U6_FROZEN_SPEC_v5.md | 9d419b5461cfb6478a734854762e0d42574dcaa8e0c4c20c8035a111aab8ba40 |
| workflow/ROADMAP.md | c8dc1884cff371f15b53fd2cbbc030485715ef4e7a80669168023bdb91ee82b1 |

The comparison from 29dfea9a… to dc3d2f42… contains **five changed workflow-document paths**, with no source, test, script, or sealed U4/U5 artifact modifications in that revision. [Pinned revision comparison](https://github.com/erzhu419/Assumption-Agent/compare/29dfea9a0a146d3b976d44a408f0c9e65dce56d9...dc3d2f4242ea2ddf9815d2f4575d3cd12657903b).

This review used document inspection and deterministic mathematical calculations. **I ran no U6 engine or performance experiment and opened no confirmation seeds.** The review therefore signs off the specification, not an already implemented numerical backend or already executed G0 suite.

## 2. Closure of the five requested deliverables

| Round-4 requirement | Round-5 ruling | Basis |
| --- | --- | --- |
| Replace unenclosed GL16 acceptance with a certified lower enclosure | **CLOSED** | Exact rational polynomial path and interval-enclosed nonpolynomial path now define valid lower-bound methods. |
| Justify Stage-2 separation uniformly over the continuous parameter boxes | **CLOSED** | The fifteen mechanism bounds and the candidate-availability argument jointly establish fallback existence. |
| Include both mandatory counterexample fixtures | **CLOSED** | The original Duffing counterexample and the rational-law GL16 overestimate are explicitly included in G0 #9. |
| Preserve registered high-support scopes | **CLOSED** | Applicability, revocation, and truth ledgers now retain the registered scope; P3’s zero-valid count is explicitly scope-limited. |
| Incorporate the prior implementation notes | **CLOSED** | Initializer charging, unsuccessful optimizer exits, literal byte equality, signed-zero handling, canonical decoding, and accurate budget wording are now specified. |

The prior optimizer, exact-orbit, ordinary-Flat fairness, certificate-lifecycle, and gate-definition findings remain closed. I found no concrete architectural regression that warrants reopening them.

---

## 3. Why the mathematical certificate is now acceptable

### 3.1 The exact rational path checks out

For a polynomial candidate basis $\phi$, the specification computes

$$
G=\mathbb E[\phi\phi^\top],\qquad
b=\mathbb E[\phi f^\star],\qquad
c=\mathbb E[(f^\star)^2],
$$

and then

$$
\rho_{\mathrm{exact}}^2=c-b^\top G^{-1}b.
$$

For the declared polynomial truth families and rationally represented box endpoints and parameters, these calculations can be performed exactly with Fraction. This removes the quadrature error that invalidated v4’s certificate. [Specification, C.2, lines 244–247](https://github.com/erzhu419/Assumption-Agent/blob/dc3d2f4242ea2ddf9815d2f4575d3cd12657903b/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v5.md#L244-L247).

I independently reproduced both stated polynomial fixtures:

| Comparison | Exact squared projection residual | RMSE |
| --- | --- | --- |
| TB5(0.21, 0.70) versus Duffing | $\displaystyle \frac{233006427225859}{4748703500000000}$ | 0.22151157416868675 |
| TB5(0.21, 0.70) versus bilinear | $\displaystyle \frac{299239129}{234375000}$ | 1.1299352269341223 |

Thus the prescribed rejection of the Duffing decoy and acceptance of the bilinear decoy are supported by the exact calculation.

### 3.2 The interval projection construction is mathematically valid

For nonpolynomial truths, v5 now requires

$$
c\in[\underline c,\overline c],
\qquad
b\in\mathcal B,
$$

with outward-enclosed evaluation of the quadratic form.

Because $G^{-1}$ is positive definite,

$$
q(v)=v^\top G^{-1}v
$$

is convex. Its maximum over a hyperrectangle is attained at a corner. Evaluating all $2^k\le8$ corners therefore supplies a valid upper enclosure $\overline Q$, provided the underlying arithmetic encloses the true values.

It follows that

$$
\underline r^2
=
\max(0,\underline c-\overline Q)
$$

is a lower bound on the unconstrained squared projection residual, and hence also on the best squared error achievable by the bounded grammar family:

$$
\underline r^2
\le
\inf_{\theta\in\mathbb R^k}
\|f^\star-f_\theta\|_{L^2}^2
\le
\inf_{\theta\in\Theta_{\mathrm{grammar}}}
\operatorname{RMSE}(f^\star,f_\theta)^2.
$$

The explicit split at absolute-value kinks and the separation of diagnostic GL16 values from acceptance quantities resolve the former method-level defect. [Specification, C.2, lines 248–251](https://github.com/erzhu419/Assumption-Agent/blob/dc3d2f4242ea2ddf9815d2f4575d3cd12657903b/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v5.md#L248-L251).

Interval dependency may make this lower bound conservative. That can send more cases to Stage 2, but it does not invalidate the certificate.

### 3.3 The rational-law counterexample is now used correctly

The original counterexample remains:

$$
\rho_{\mathrm{true}}
=
1.1558762598074115,
\qquad
\widehat\rho_{\mathrm{GL16}}
=
1.1570608916342329.
$$

V5 explicitly prohibits using the second number as a lower bound. The G0 requirement instead checks that the certified enclosure lies below the analytic optimum and that acceptance depends on the enclosure.

That is the correct repair. The eventual implementation need not reproduce one particular conservative interval value if its expression ordering produces a different valid enclosure. It must establish the actual acceptance property:

$$
\boxed{
0.301
\le
\underline\rho_{\mathrm{cert}}
\le
1.1558762598074115
}
$$

for the designated successful fixture, with an auditable enclosure calculation.

---

## 4. The Stage-2 uniform proof and termination argument are closed

### 4.1 The thirteen closed-form rows are conservative

The closed-form calculations in Table C.2b support the registered lower bounds:

| Type | Mechanism | Recomputed bound | Registered conservative bound |
| --- | --- | --- | --- |
| 8 | Bilinear | 0.7706667 | 0.7706 |
| 9 | Sum of quadratics | 0.6476345 | 0.6476 |
| 10 | Product of tanh terms | 0.3983346 | 0.3983 |
| 11 | Radiative-convective | 0.4121675 | 0.4121 |
| 12 | Sum of rational terms | 0.6505640 | 0.6505 |
| 13 | Duffing with damping | 0.4330127 | 0.4330 |
| 14 | van der Waals | 0.5511071 | 0.5511 |
| 15 | Relativistic kinetic energy | 0.7858887 | 0.7858 |
| 18 | Damped oscillator | 0.4648202 | 0.4648 |
| 19 | Rational plus bilinear | 0.6826667 | 0.6826 |
| 20 | Exponentially modulated linear pair | 0.4453696 | 0.4453 |
| 21 | Duffing plus linear pair | 0.5715476 | 0.5715 |
| 22 | Tanh plus bilinear | 0.6826667 | 0.6826 |

These are checks of the mathematical expressions in [Table C.2b](https://github.com/erzhu419/Assumption-Agent/blob/dc3d2f4242ea2ddf9815d2f4575d3cd12657903b/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v5.md#L255-L275), not engine-performance measurements.

Two details are especially relevant:

- For type 13, the Track-A linear and cubic terms can partially cancel, but the independent damping component alone supplies the stated lower bound. The Track-B sign constraints give a stronger bound, so taking the weaker common constant is legitimate.
- For types 19–22, conditioning on the retained active covariate $x_a$ still leaves the specified independent components unexplained. Their conditional-variance bounds therefore apply to the binary fallback, which sees $x_a$ and an inactive covariate. A unary fallback that sees only an inactive covariate cannot do better.

### 4.2 Types 16 and 17 have a constructive monotonicity proof

The two interval rows can be justified without assuming that a variance is monotone or unimodal in its parameter.

A useful implementation identity is

$$
\operatorname{Var}[h(X)]
=
\frac12\mathbb E[(h(X)-h(X'))^2],
$$

where $X'$ is an independent copy of $X$.

Suppose the range of $h$ on cell $i$ is enclosed by $[\ell_i,u_i]$, and the cell has probability $w_i$. Define

$$
d_{ij}
=
\max(0,\ell_i-u_j,\ell_j-u_i).
$$

Then

$$
\operatorname{Var}[h(X)]
\ge
\frac12\sum_{i,j}w_iw_jd_{ij}^2.
$$

This supplies a direct, conservative variance enclosure from monotonic function ranges.

#### Type 16: inhibited Michaelis–Menten

For

$$
h_K(s)=\frac{s}{K+s},
$$

a parameter cell $K\in[K_a,K_b]$ and observation cell $s\in[s_i,s_{i+1}]$ give

$$
h_K(s)
\in
\left[
\frac{s_i}{K_b+s_i},
\frac{s_{i+1}}{K_a+s_{i+1}}
\right].
$$

Using the stated 32 parameter intervals and 64 observation slabs, the pairwise-variance construction has a reference evaluation of approximately

$$
0.4424063559,
$$

which supports the more conservative registered constant 0.4294.

#### Type 17: Arrhenius-logistic

Write

$$
f=p_0A(T)B(N),
$$

with

$$
A(T)=e^{-p_1/(1+T)},
\qquad
B(N)=N(1-p_2N).
$$

Independence gives

$$
\operatorname{Var}(AB)
=
\mathbb E[A^2]\operatorname{Var}(B)
+
(\mathbb E B)^2\operatorname{Var}(A).
$$

Over the declared interval for $p_2$, the required conservative $B$-side quantities occur at $p_2=0.92$:

$$
\mathbb E B=0.2079,
\qquad
\operatorname{Var}(B)=0.003517128.
$$

Monotone cell enclosures for $A$, together with the pairwise-variance formula, give reference evaluations of approximately:

| Partition | Reference lower-bound expression |
| --- | --- |
| 24 parameter cells × 64 observation slabs | 0.3170869123 |
| 32 parameter cells × 128 observation slabs | 0.3214034096 |

These support the more conservative constants 0.3128 and 0.3187, respectively.

I independently reproduced these reference calculations. **The code-stage receipt must evaluate the supporting expressions with genuinely enclosing arithmetic**; ordinary floating-point reference calculations are not themselves the sealed machine certificate.

### 4.3 Availability and separation now establish termination together

Before garbage-template selection $k$, the number of available universal-guard types is at least

$$
13-7-(k-1)=7-k\ge1,
\qquad k\le6.
$$

The previous version had an availability argument without a justified uniform separation calculation. V5 now supplies both:

1. An unused eligible type remains.
2. The prescribed wrong-covariate binding has irreducible error bounded below by the corresponding mechanism bound.
3. The smallest registered bound is 0.3128, above the acceptance threshold 0.301.

That closes the fallback existence argument without truth rejection or additional sampled-lineage evidence.

---

## 5. Binding numerical requirements for implementation and G0

These are **implementation obligations under the now-approved enclosure contract**, not requests for another architecture revision.

### 5.1 Use a numerical backend that actually guarantees enclosure

V5 requires outward-rounded bounds. It does not mandate ordinary math.tanh or math.exp, so a correctly rounded or directed-rounding backend is compatible with the specification.

Do not implement the requirement as an unqualified assumption that

Python

`nextafter(math.some_function(x), direction)`

always encloses the exact result.

CPython’s math functions mostly wrap the platform C library; that fact does not provide a universal directed-rounding guarantee. [Python 3.15.2 documentation](https://docs.python.org/3/library/math.html?utm_source=chatgpt.com)

I reproduced a concrete numerical-helper failure on this host:

Python

`x = 0.074
math.nextafter(math.tanh(x), -math.inf)
# 0.0738652205465518`

That nominal lower endpoint is still **above** the exact $\tanh(x)$, by at least

$$
2.407220099103068\times10^{-19}.
$$

The comparison was established using exact rational Taylor bounds, not an assumption that an arbitrary-precision point estimate was exact.

**Recommended implementation:** use a backend with documented directed rounding for the required elementary functions, or supply a proved error enclosure for each primitive. MPFR explicitly provides correctly rounded operations and directed rounding modes, making it one suitable route. [mpfr.org](https://www.mpfr.org/mpfr-current/mpfr.html?utm_source=chatgpt.com)

This is why I can approve the blueprint while still requiring a numerical code audit: the mathematical interval construction is valid, but an implementation must genuinely conform to it.

### 5.2 Include the final square root in the enclosure contract

Rounding a squared lower bound downward does not automatically make a subsequent ordinary nearest-rounded square root a lower endpoint.

A clean implementation is to make the acceptance decision on squared quantities:

$$
\boxed{
\underline r^2
\ge
\left(\frac{301}{1000}\right)^2
=
\frac{90601}{1000000}.
}
$$

For Path 1A, that comparison can remain entirely rational. For Path 1B, compare the certified lower endpoint against the exact threshold using an appropriate directed comparison. If an RMSE lower endpoint is reported, its square root must also be rounded downward.

This follows the existing requirement that the reported quantity be a lower enclosure. It changes neither the threshold nor the scientific method.

### 5.3 Cover the full calculation, including helpers

G0 #9 and the numerical-helper audit should verify enclosure through:

- parameter and endpoint conversion;
- cell weights and moment accumulation;
- elementary-function ranges and stationary points;
- interval quadratic-form evaluation;
- final subtraction;
- threshold comparison and displayed square root.

For generated floating-point parameters, preserve their exact represented values when constructing rational inputs; do not silently replace them with rounded decimal surrogates.

The existing fourteen-check structure is sufficient. These checks belong inside the numerical foundation of G0 #9 rather than a new experimental phase.

---

## 6. Accounting, scope, and fairness changes are acceptable

### The 144 candidate-evaluation cap is a legitimate prospective change

V5 now accounts for both decoded initializer and endpoint evaluations:

$$
\text{at most }2R
$$

candidate evaluations per fit. With two restarts,

$$
36\times4=144.
$$

The cap applies symmetrically to all five arms, and the retroactive allocation satisfies

$$
128+16=144.
$$

Ordinary Flat retains access to the entire common budget. This resolves the earlier hidden initializer cost without weakening a comparator. It should be recorded as the actual v5 budget definition rather than described as numerically unchanged from v4. [Accounting and allocation contract](https://github.com/erzhu419/Assumption-Agent/blob/dc3d2f4242ea2ddf9815d2f4575d3cd12657903b/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v5.md#L179-L190).

### The unsuccessful optimizer exits are now covered

Finite acceptable endpoints from abnormal or budget-limited exits may compete for prediction, but cannot authorize relation revocation. They remain UNASSESSED for that purpose. This preserves the intended distinction between a usable provisional prediction and completed evidence against a relation.

### The scope correction is explicit

The registered high-support scope now travels through applicability, revocation, and truth accounting. P3’s valid_prior_total = 0 is confined to those registered scopes. That closes the previous ambiguity about a template being false on A1[S_high] while potentially valid on A1[S_low]. [Registered-scope rule](https://github.com/erzhu419/Assumption-Agent/blob/dc3d2f4242ea2ddf9815d2f4575d3cd12657903b/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v5.md#L277-L278).

The literal byte comparisons, canonical symmetric parameter decoding, signed-zero normalization, and revised budget wording also close the remaining routine implementation notes.

---

## 7. Authorized next step

**Proceed with Phase-1 implementation and the fourteen G0 checks.**

The authorized work includes the declared public unit fixtures, smoke lineages, and Tier-1 calibration fixtures needed for G0. The next sign-off should be based on:

- the exact implemented code pin;
- the numerical backend and its rounding contract;
- complete G0 receipts;
- provenance and resource-accounting evidence;
- the independent Tier-1 read-only audit and subsequent Tier-2 code review.

This verdict does not certify that the code already passes G0, and it does not authorize opening either confirmation track. The next substantive review should examine implementation fidelity, rather than restart the closed blueprint debate.

YAML

`review: U6_ROUND5_FINAL_BLUEPRINT_SIGNOFF
reviewed_commit: dc3d2f4242ea2ddf9815d2f4575d3cd12657903b

VERDICT: GO_BUILD
P0_COUNT: 0
P1_COUNT: 0
GO_BUILD: true

closure:
  U6-R4-P1-01: CLOSED_AT_SPECIFICATION_LEVEL
  exact_polynomial_projection_path: CLOSED
  nonpolynomial_interval_projection_method: CLOSED
  uniform_stage2_separation_argument: CLOSED
  pigeonhole_fallback_availability: CLOSED
  mandatory_counterexample_fixtures: CLOSED
  registered_false_relation_scopes: CLOSED
  round4_implementation_notes: CLOSED

remaining_blueprint_blockers: []

authorization:
  implement_src_hegel_machine_u6: true
  implement_and_run_14_g0_checks: true
  use_declared_public_g0_smoke_calibration_fixtures: true
  run_u6dev_performance_sweep_now: false
  open_or_run_u6conf_now: false
  open_or_run_u6real_now: false

binding_code_stage_requirements:
  - genuinely_outward_enclosing_elementary_function_backend
  - enclosure_preserved_through_all_helper_operations
  - exact_or_directed_squared_threshold_comparison
  - downward_enclosed_reported_square_root
  - complete_initializer_endpoint_and_surrogate_accounting
  - registered_scope_preservation_in_execution_and_ledgers
  - exact_pin_g0_receipts_and_post_build_audits

verification_scope:
  attachments_match_pinned_repository_files: true
  reviewed_revision_is_document_only: true
  sealed_u4_changes_in_reviewed_revision: false
  sealed_u5_changes_in_reviewed_revision: false
  production_code_verified_by_this_review: false
  g0_execution_verified_by_this_review: false
  performance_sweeps_executed_by_this_review: false
  confirmation_seeds_opened_by_this_review: false

next_action: IMPLEMENT_PHASE1_AND_RUN_G0
further_blueprint_review_required_on_closed_findings: false`
