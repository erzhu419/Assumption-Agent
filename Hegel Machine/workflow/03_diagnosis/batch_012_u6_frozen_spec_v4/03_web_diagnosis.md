U6_FROZEN_SPEC_v4.md文档ROADMAP(9).md文档

Round 4 (`batch_012_u6_frozen_spec_v4`) — Final `U6_FROZEN_SPEC_v4` Review & `GO_BUILD` Authorization Request.

Pinned commit: `29dfea9a0a146d3b976d44a408f0c9e65dce56d9` on branch `paper2/hegel-u6-budgeted-aufhebung` (0 edits to sealed Paper-1 U4 or sealed Paper-2 U5; document-only specification freeze; 0 confirmation seeds opened).

We closed ALL 4 remaining Round-3 P1 blockers (`U6-R3-P1-01..04`) AND all 5 nonblocking precision notes (`A–E`) verbatim in standalone `U6_FROZEN_SPEC_v4.md` (with synced `workflow/ROADMAP.md`):

1. **`U6-R3-P1-01` (Certified False-Prior Separation, Guard Eligibility, & Complete 15-Row Track-A Generator — Appendix C.2 & C.3)**:
   - Explicit 15-row authoritative Track-A generator table covering ALL Tier-2/Tier-3 types `8..22` (explicitly closing `{9,13,19,20,21,22}` with zero ambiguity); **ZERO truth rejection/resampling**.
   - Deterministic **Two-Stage Certified Universal-Guard False-Prior Constructor** guaranteeing 100% universal-guard eligibility AND exact mathematical lower bound `inf RMSE >= 0.301 > 0.30` (zero local-optimizer heuristics!):
     - **Stage 1 (Same-Covariate Linear-Subspace Certified Pool)**: scans universal-guard linear subspaces `[8: bilinear, 11: radiative_convective, 9: sum_quad_pair, 13: duffing_damped]` on target's `(x_a, x_b)`, accepting the first candidate whose exact unconstrained 16-pt Gauss-Legendre L2 projection residual satisfies `rho_exact >= 0.301`.
     - **Stage 2 (Pigeonhole-Guaranteed Deterministic Wrong-Covariate Fallback)**: scans the 13 universal-guard 1/2-var types `[8,11,9,13,10,12,18,2,3,5,6,7,1]` on pre-permutation inactive / missing-active role bindings, accepting iff exact Law-of-Total-Variance conditional-std `sqrt(E[Var(f* | X_bound)]) >= 0.301` (stress-tested `4,000/4,000` Track-A & Track-B lineages = `100.0%` success; Pigeonhole proof guarantees `>= 6` unused universal-guard types in every lineage).
   - Your exact `TB5(0.21, 0.70)` vs `TB1 Duffing` counterexample (`GL16 rho_exact = 0.221512 < 0.301`, rejected in favor of `bilinear` `rho_exact = 1.129935 >= 0.301`) is codified as a mandatory negative fixture inside `G0 #9`.
2. **`U6-R3-P1-02` (Continuous Surrogate Fitting vs Wire-Decoded Decision Semantics, 3-State Termination, & Hard Accounting — Appendix B.1 & B.4)**:
   - Explicit two-stage boundary: smooth continuous surrogate fitting with **exact analytic gradients `jac=True`** (zero finite-difference calls!) is permitted strictly inside L-BFGS-B, wrapped in a strict `HardEvalBudget` (`<= 120` `(f, g)` evals per solve); ALL final restart selection, winner selection, `L_pf`/MDL, revocation, deployment, certification, and receipts execute strictly on wire-decoded `H_dec`.
   - Explicit 3-state termination contract **`OK` / `OPT_TRUNCATED` / `OPT_FAILED`** (`OPT_TRUNCATED` may predict, NEVER revokes — relation stays `UNASSESSED`) + exact channel charges (`surrogate_fg_eval_count`, `candidate_eval_count <= 96`, `auxiliary_eval_count <= 256`).
3. **`U6-R3-P1-03` (Exact Float64 Orbit Equality, Semantic Role/Parameter Transport, & Sorted-`fsum` Output — Appendix B.1 & B.3)**:
   - Exact IEEE-754 float64 canonical bytes (`-0.0 -> +0.0`, `struct.pack(">d", v)`) for `col_sig(j)` — zero rounding collisions (`x1 = (1 + 4e-13)*x0` stays distinct!).
   - Explicit exact swap-involution table `S_t(theta)` for ALL 9 `2u`/`3a` symmetric families + `1`b `swap_bit` per orbit member + exact IEEE-754 parenthesization guaranteeing zero-ULP swap equality (including `x0 == x2 != x1` `sum_quad_pair` and `radiative_convective` sign flip!).
   - Deleted `1e-9` heuristic: orbit output emits `vals[0]` ONLY when `len(set(vals)) == 1`, else ALWAYS `math.fsum(sorted(vals)) / len(vals)`. All 4 adversarial fixtures added to `G0 #2/#7`.
4. **`U6-R3-P1-04` (Work-Conserving Common 36-Solve Budget for Ordinary Flat — Appendix B.4)**:
   - Removed forced idle reserve completely: ordinary `AdaptiveFlat_NoPrior` & `AdaptiveFlat_WithPrior` can use ALL `36 / 96 / 256 / 256` in main Phases 1–3 on EVERY event; `U6_Tree_*` and `MatchedRevision` reserve `4/16/32` ONLY on abundant events with `>= 1` eligible retroactive target (executed strictly AFTER single-use `FRESH_ASSESS` consumption), otherwise using all `36 / 96 / 256 / 256` in main Phases 1–3.
5. **All 5 Nonblocking Precision Notes (`A–E`)**: `A`: `TRAIN`-only support-shift detector + `G0 #3` mutates BOTH `FRESH_ASSESS` covariates and labels + pre-outcome `attempt_m`; `B`: explicit IUT joint `PASS` vs Family-1 standalone Holm distinction; `C`: exact honest labels for analytic infima (`TA3, TA4, TA6 = 0.6827, 0.6827, 0.4579`), GL16 fixed-role lower bounds, and grid/corner `sup_low`; `D`: corrected B.1 common-`hat_sigma_W` scale explanation; `E`: explicit distinction between generator support boxes vs `0.01`-grid wire branch guards and `179` primitive skeletons vs orbit/multi-branch wire wrappers.

Please verify closure of `U6-R3-P1-01..04` at commit `29dfea9a0a146d3b976d44a408f0c9e65dce56d9` and return your explicit Round-4 verdict (`VERDICT: GO_BUILD`, `P0_COUNT: 0`, `P1_COUNT: 0`, `GO_BUILD: true` authorizing implementation of `src/hegel_machine/u6/` + `14/14` G0 checks — OR any remaining concrete blocker).

# Verdict: REVISE_BLUEPRINT — one remaining blocker

YAML

`VERDICT: REVISE_BLUEPRINT
P0_COUNT: 0
P1_COUNT: 1
GO_BUILD: false
reviewed_commit: 29dfea9a0a146d3b976d44a408f0c9e65dce56d9`

**Three of the four Round-3 blockers are now closed at the specification level. The remaining blocker is confined to the mathematical certification of the false-prior constructor.**

The constructor’s underlying inequalities are correct. The step that treats a **16-point Gauss–Legendre approximation as an exact, certified lower bound** is not. I reproduced an allowed interior-parameter example where the purported lower bound is **strictly greater than the true optimum**.

This requires a bounded correction to the certificate computation and its termination justification. **I am not requesting another architecture redesign, another performance sweep, or changes to the sealed U4/U5 studies.**

## 1. Verification scope and closure matrix

I retrieved both documents at the requested commit and compared them with the attachments. **The attached specification and roadmap match the pinned repository files byte-for-byte.**

| File | SHA-256 |
| --- | --- |
| U6_FROZEN_SPEC_v4.md | 45899f7a780ab2b2ca8f79ec9470346e6bdf2639551bd0c9f758430f591851ac |
| workflow/ROADMAP.md | 0deb3a7e4bfa45f104d4fab739ffffb27f189b19123063d3b3a3406ee58d49b2 |

The comparison from 7452873d… to 29dfea9a… contains **five changed workflow-document paths**, with no source, test, script, or sealed U4/U5 artifact modifications in that revision. [Pinned revision comparison](https://github.com/erzhu419/Assumption-Agent/compare/7452873db927748164bef429c9d0e581a969677e...29dfea9a0a146d3b976d44a408f0c9e65dce56d9).

| Round-3 finding | Round-4 disposition | Reason |
| --- | --- | --- |
| U6-R3-P1-01 — false-prior separation and generator manifest | **PARTIALLY CLOSED; one remaining P1** | The 15-row generator, eligibility, ordering, and package construction are now supplied. The numerical integration used to certify separation is not a valid lower-bound procedure as written. |
| U6-R3-P1-02 — continuous versus decoded optimization and termination | **CLOSED at specification level** | The continuous-fitting exception, decoded downstream decisions, analytic-gradient budget wrapper, and truncated-fit revocation prohibition resolve the original contradictions. |
| U6-R3-P1-03 — exact orbit semantics | **CLOSED at specification level** | Exact input representations, semantic parameter transport, swap bits, appropriate parenthesization, and symmetric output resolve the previous defects. |
| U6-R3-P1-04 — ordinary Flat’s unusable budget reserve | **CLOSED** | Ordinary Flat can now use the full common budget on every event. |

The original **U6-R1-P0-01 remains closed**. There is no renewed objection to the narrowed Clopper–Pearson certificate.

My checks used document inspection and deterministic mathematical calculations. I ran **no U6 engine, lineage, development sweep, or confirmation experiment**. The stated 4,000/4,000 constructor stress test is author-reported evidence here; its raw ledger was not part of the supplied package.

---

## 2. The sole remaining P1: numerical quadrature is being promoted to a mathematical certificate

### U6-R4-P1-01 — Uncertified quadrature in the false-prior lower bound

**Continuation of:** U6-R3-P1-01.

**Exact locations:** Appendix B.2, line 118; Appendix C.2, lines 251–258, particularly Stage 1 at line 253 and Stage 2 at line 256; G0 #9 at line 348. [False-prior constructor](https://github.com/erzhu419/Assumption-Agent/blob/29dfea9a0a146d3b976d44a408f0c9e65dce56d9/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v4.md#L251-L258).

### 2.1 The projection inequality is correct

For a template with bounded grammar parameters, the following is valid:

$$
\inf_{\theta\in\Theta_{\mathrm{grammar}}}
\|f^\star-f_\theta\|_{L^2}
\;\ge\;
\inf_{\theta\in\mathbb R^k}
\|f^\star-f_\theta\|_{L^2}.
$$

Relaxing the parameter constraints gives a lower bound on the best error achievable by the bounded, quantized candidate family. This is a sound way to construct a false-prior separation certificate.

The problem is the next step:

> Compute the exact unconstrained projection residual via 16-point tensor-product Gauss–Legendre quadrature.

That calculation is not generally exact for the registered truth catalog. A 16-node Gauss–Legendre rule has polynomial exactness through degree 31 in one dimension; this does not make it exact for rational, exponential, trigonometric, hyperbolic, or absolute-value expressions. Nor does it automatically give a lower bound for their integrals. The official NumPy documentation states the polynomial exactness condition, and NIST’s quadrature treatment includes an explicit remainder term. [NumPy v2.2 Manual](https://numpy.org/doc/2.2/reference/generated/numpy.polynomial.legendre.leggauss.html?utm_source=chatgpt.com)

The fact that the **candidate** is linear in its parameters does not resolve this. The projection calculation still contains moments involving the nonpolynomial **truth**.

### 2.2 A concrete allowed example disproves the lower-bound claim

Take the registered Track-A type 12, sum_rational_pair, with strictly interior true parameters

$$
(p_0,p_1,p_2,p_3)=(1.3,0.5,1.3,0.5),
$$

on independent

$$
X,Y\sim\operatorname{Uniform}[-2,2].
$$

These values lie inside the generator box at line 237. Define

$$
h(x)=\frac{1.3x}{0.5+|x|},
\qquad
f^\star(X,Y)=h(X)+h(Y).
$$

Consider the Stage-1 bilinear candidate family

$$
g(X,Y)=aXY+c.
$$

Because $h$ is odd and the two inputs are independent and symmetric,

$$
\mathbb E[f^\star]=0,
\qquad
\mathbb E[f^\star XY]=0.
$$

Therefore the exact orthogonal projection onto $\operatorname{span}\{1,XY\}$ is the zero predictor. Zero coefficients are also legal under the bilinear grammar bounds and wire grid. Consequently, the unconstrained and grammar-constrained optima coincide in this example.

For $X\sim\operatorname{Uniform}[-L,L]$,

$$
\mathbb E\!\left[
\left(\frac{AX}{b+|X|}\right)^2
\right]
=
\frac{A^2}{L}
\left[
L+b-\frac{b^2}{b+L}
-2b\log\!\left(\frac{b+L}{b}\right)
\right].
$$

Substituting $A=1.3$, $b=0.5$, and $L=2$ gives

$$
\mathbb E[h(X)^2]
=
0.66802496399318523.
$$

The true optimal RMSE is therefore

$$
\boxed{
\rho_{\mathrm{true}}
=
\sqrt{2\mathbb E[h(X)^2]}
=
1.1558762598074115.
}
$$

The prescribed GL16 calculation gives

$$
\boxed{
\rho_{\mathrm{GL16}}
=
1.1570608916342329.
}
$$

Thus

$$
\boxed{
\rho_{\mathrm{GL16}}
>
\inf_{\theta\in\Theta_{\mathrm{grammar}}}
\operatorname{RMSE}(f^\star,f_\theta).
}
$$

**The reported quantity is not a lower bound.**

The overestimate is approximately

$$
0.0011846318268214.
$$

This exceeds the numerical gap between 0.301 and 0.300, so that gap cannot simply be treated as an unstated universal integration-error allowance.

The conclusion must remain precise: **this example still exceeds the acceptance threshold. It does not demonstrate a below-threshold decoy being accepted.** It demonstrates that the claimed certification procedure lacks the mathematical property on which its universal guarantee depends.

That is sufficient to keep the specification blocker open.

### 2.3 Stage 2 has the same issue

The conditional-variance argument is also correct:

$$
\inf_{g\ \mathrm{measurable\ with\ respect\ to}\ Z}
\mathbb E[(f^\star-g(Z))^2]
=
\mathbb E[\operatorname{Var}(f^\star\mid Z)].
$$

A candidate using only the bound covariates is a member of that measurable-function class. Therefore a certified lower bound on the conditional variance gives a valid lower bound on its attainable MSE.

But **an ordinary GL16 approximation to the conditional variance is not automatically an exact value or a lower enclosure**. The assertion at line 256 that this proves a universal ≥ 0.328 bound needs the same correction.

### 2.4 The pigeonhole argument is useful, but proves only availability

I accept the revised cardinality argument for constructing six distinct garbage templates.

Initially, at most seven of the thirteen pool types are forbidden by active mechanisms and the low-law type. Before selecting garbage template $k$, at most $k-1$ additional types have been consumed. Therefore at least

$$
13-7-(k-1)=7-k
$$

types remain, which is positive for every $k\le6$.

This establishes **that an unused type remains available**.

To establish successful termination, you also need a justified statement that an available fallback binding satisfies the required separation. That is the role of the conditional-variance bound. The availability proof cannot replace that bound.

Likewise, 4,000/4,000 successful sampled constructions support the engineering plausibility of the procedure, but do not establish the universal assertion over the continuous parameter boxes.

---

## 3. The finite correction needed to close this item

**Keep the generator distributions, candidate pools, deterministic ordering, role bindings, six-template package size, and separation threshold. Correct the mathematical certificate used for acceptance.**

### A. Separate the numerical estimate from the certified lower bound

Use distinct quantities:

$$
\widehat\rho_{\mathrm{GL16}}
\quad\text{and}\quad
\underline\rho_{\mathrm{cert}}.
$$

The acceptance rule should be

$$
\boxed{\underline\rho_{\mathrm{cert}}\ge0.301.}
$$

An estimate may help compute or refine a certificate. It must not be renamed a certificate without an error enclosure.

### B. For Stage 1, certify the projection moments

For a linear basis $\phi$, write

$$
G=\mathbb E[\phi\phi^\top],
\qquad
b=\mathbb E[\phi f^\star],
\qquad
c=\mathbb E[(f^\star)^2].
$$

When $G$ is nonsingular, the exact unconstrained residual satisfies

$$
\rho^2=c-b^\top G^{-1}b.
$$

Your four Stage-1 bases are small and polynomial, so their Gram matrices are particularly tractable. The moments involving $f^\star$ require either analytic evaluation or a certified numerical enclosure.

For example, if you have a rigorous lower bound $\underline c$ and an enclosure $b\in\mathcal B$, then a valid residual lower bound is obtained from

$$
\underline\rho^2
=
\max\!\left\{
0,\;
\underline c-
\sup_{b\in\mathcal B} b^\top G^{-1}b
\right\},
$$

with the matrix calculation and floating-point errors controlled consistently.

This is one feasible construction, not a requirement to use that exact implementation. Closed-form integrals or another justified enclosure are equally acceptable.

### C. For Stage 2, justify the bound over the declared parameter boxes

Supply either:

- analytic conservative conditional-variance bounds for the fifteen mechanisms; or
- a deterministic certified procedure whose lower enclosure establishes the required bound throughout the declared parameter boxes.

The table does not need exact infima. **Conservative bounds comfortably above 0.301 are sufficient.**

If an integral contains an absolute-value kink, handle that explicitly—for example, by splitting the integration domain—rather than applying a smooth-function remainder formula across the kink without justification.

A simple alternative for Stage 1 is to retain exact polynomial cases and route nonpolynomial cases to a certified Stage-2 calculation. That would preserve the original polynomial TB5/Duffing negative fixture while avoiding an unsupported general exactness claim.

### D. Add the rational example to the existing G0 #9

The fixture should verify that:

- the raw GL16 value is not treated as a mathematical lower bound;
- the implemented certified lower bound does not exceed the known analytic optimum;
- acceptance is determined by the certified lower bound.

**Increasing the quadrature order, or checking that two orders agree, is not by itself the missing proof.** Such checks can be useful diagnostics, but the claimed bound needs a justified error control.

### E. Preserve the false relation’s registered scope

The P3 construction explicitly generates G_0 for A1[S_high], while A1 is also observed on S_low. Carry that scope through the relation identity, applicability, and truth ledger.

For example, the allowed TA1 parameters $p_0=0,p_1=p_2=1$ give

$$
f^\star=x_a^3+x_b,
\qquad
\sup_{S_{\mathrm{low}}}|f^\star|
\le 0.22^3+0.015
=
0.025648<0.042.
$$

A zero bilinear predictor is truth-valid on that low support, even if the corresponding template is false on the registered high support.

This is consistent with your scoped validity definition. Add the explicit sentence that **valid_prior_total = 0 refers to the registered garbage-relation scopes**, rather than every support ever visited by the same domain. I am treating this as clarification within the same constructor contract, not a second P1.

---

## 4. What is now closed and should proceed to code verification

### Optimizer and accounting: accept the architecture

The continuous-surrogate exception at line 109, analytic-gradient hard wrapper at lines 180–186, and OK / OPT_TRUNCATED revocation distinction at lines 189–190 resolve the previous substantive conflict. [Optimizer contract](https://github.com/erzhu419/Assumption-Agent/blob/29dfea9a0a146d3b976d44a408f0c9e65dce56d9/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v4.md#L178-L202).

Two small implementation requirements belong in the existing G0/code audit:

- **Charge the decoded initializer evaluation.** Acceptance compares against J(H_init_dec), which can require an additional evaluation beyond the decoded endpoint. Cache it where valid, charge its declared channel, and reserve the corresponding budget.
- **Make unsuccessful termination exhaustive.** A finite improving iterate can accompany abnormal line-search termination without convergence or budget exhaustion. Map any remaining unsuccessful status to a fail-closed outcome, with the relation UNASSESSED.

These are bounded implementation completions of the hard-accounting contract. I am **not** counting them as another blueprint blocker.

### Orbit semantics: accept the corrected contract

The exact input-byte representation, nine-family swap table, semantic ordering, per-member swap bits, and symmetric output provide a coherent implementation contract. [Orbit and transport rules](https://github.com/erzhu419/Assumption-Agent/blob/29dfea9a0a146d3b976d44a408f0c9e65dce56d9/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v4.md#L157-L176).

Routine G0 implementation details remain:

- Confirm byte equality after a matching hash if the word “iff” is intended literally.
- Normalize signed-zero outputs if bit-level equality includes the zero sign.
- Decode symmetric parameter grids canonically so coefficient sign swaps do not introduce avoidable rounding differences.

These do not justify another architecture review.

### Ordinary-Flat fairness: accept closure

Line 194 now gives ordinary Flat the full common 36/96/256/256 budget. The earlier forced-idle baseline restriction is removed.

One wording qualification remains: “work-conserving across all five arms” is stronger than the printed reservation policy establishes. A retroactive arm may reserve four solves, use only one retroactive target, and finish with unused budget because main search cannot reopen after assessment. That can disadvantage the retroactive arm; it does not restore the previous comparator handicap.

The accurate description is:

> Ordinary Flat has full budget accessibility; retroactive-capable arms use a prospectively fixed bounded reservation policy.

No new experiment is needed to resolve that wording.

### Precision notes A–E

| Note | Disposition |
| --- | --- |
| **A — assessment isolation** | **Closed.** Training-only support detection and mutation of both assessment covariates and labels are explicit. |
| **B — joint PASS versus standalone Holm** | **Closed.** Line 323 now states the distinction directly. |
| **C — numerical bound labels** | **Partially closed.** Analytic quantities and grid estimates are better distinguished, but the constructor’s GL16 certification claim remains the sole P1. |
| **D — common Huber scale** | **Closed.** The explanation now correctly preserves scale dependence. |
| **E — supports versus guards; primitives versus wrappers** | **Closed.** The required distinctions are explicit. |

---

## 5. Final authorization boundary

**The remaining work is one localized mathematical repair.** I would accept a concise successor specification or authoritative correction that:

1. replaces GL16-as-certificate with a justified lower-enclosure procedure;
2. makes acceptance depend on that lower enclosure;
3. supplies the Stage-2 separation justification needed for guaranteed fallback;
4. adds the rational counterexample to G0 #9;
5. preserves registered high-support scope in the false-relation ledger.

Keep the same fourteen G0 checks. No further benchmark expansion or performance observation is needed for this closure.

YAML

`review: U6_ROUND4_BLUEPRINT_CLOSURE
reviewed_commit: 29dfea9a0a146d3b976d44a408f0c9e65dce56d9

VERDICT: REVISE_BLUEPRINT
P0_COUNT: 0
P1_COUNT: 1
GO_BUILD: false

round3_closure_status:
  U6-R3-P1-01: PARTIALLY_CLOSED_CERTIFIED_INTEGRATION_REMAINS
  U6-R3-P1-02: CLOSED_AT_SPECIFICATION_LEVEL
  U6-R3-P1-03: CLOSED_AT_SPECIFICATION_LEVEL
  U6-R3-P1-04: CLOSED

remaining_blocker:
  id: U6-R4-P1-01
  continuation_of: U6-R3-P1-01
  finding: >
    Unenclosed Gauss-Legendre estimates are treated as exact certified
    projection and conditional-variance lower bounds.
  concrete_counterexample:
    truth_type: sum_rational_pair
    parameters: [1.3, 0.5, 1.3, 0.5]
    support: "Independent Uniform[-2,2] on both active covariates"
    candidate_family: bilinear
    true_optimal_rmse: 1.1558762598074115
    gl16_claimed_lower_bound: 1.1570608916342329
  required_closure: >
    Use analytic or rigorously enclosed lower bounds for acceptance,
    justify the uniform fallback separation, and preserve the registered
    relation scope in applicability and truth ledgers.

verified:
  attachments_match_pinned_repository_files: true
  round3_to_round4_changes_are_document_only: true
  sealed_u4_changes_in_reviewed_revision: false
  sealed_u5_changes_in_reviewed_revision: false
  performance_sweeps_executed_by_this_review: false
  confirmation_seeds_opened_by_this_review: false

next_action:
  bounded_mathematical_specification_correction: true
  new_performance_experiment_required: false
  production_implementation_authorized: false
  reopen_u4_or_u5: false
  GO_BUILD_condition: certified_false_prior_constructor_closed`
