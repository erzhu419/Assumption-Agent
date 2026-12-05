U6_FROZEN_SPEC_v1.md文档ROADMAP(6).md文档

The PI has decided to launch **Hegel Machine U6** as a strictly isolated, prospectively registered follow-up study — leaving BOTH sealed Paper-1 U4 AND sealed Paper-2 U5 (`a10cff195` / `274730ce7` on `paper2/hegel-u5-tree-duality`) 100% untouched.

- **Repo / New Branch**: `https://github.com/erzhu419/Assumption-Agent` (`paper2/hegel-u6-budgeted-aufhebung`, commit `5848c6735`)
- **Zero Code Written Yet**: Following blueprint-first rigor, we want your harshest NeurIPS/ICML/TMLR Area Chair stress-test of `U6_FROZEN_SPEC_v1.md` BEFORE implementing `src/hegel_machine/u6/`.

U6 directly addresses the 5 root causes we diagnosed from sealed U5's locked confirmation traces:
1. **Genuine Budget-Exceeding Compositional Hypothesis Space** ($|\mathcal{H}| \approx 170$ equivariant physical skeletons over 4 covariates vs identical `max_solves_per_event = 36` for ALL arms; `NoPrior` uses strong Tier-1 + fast public screening + greedy residual expansion — ZERO comparator handicapping; `WithPrior` uses a bounded $\le 10$-solve prior-probe share so `P3` adversarial priors stay non-inferior) + **2 genuine cold-start scarce-shot events** (`E02_C1_cold_scarce`, `E07_C2_cold_scarce`) before any abundant source of that mechanism family exists.
2. **Scale-Free Empirical-Bayes / MDL Relation Revocation** (aligned Huber-NLL bit gap $\Delta J_{\text{tr}} \ge \log_2(100) \approx 6.644$ bits at adaptive winner scale $\hat{\sigma}_W$ + holdout corroboration $\Delta \mathcal{L}_{\text{val}} > 1.0$ bit + aligned relative robust ratio $\ge 1.50$) to break U5's `24/32 = 75%` `P2` revocation failure without breaking `R6-P1-02` outlier controls.
3. **Non-Destructive Hegelian Aufhebung Tree** (preserving low-field ancestor $C_{\mathrm{low}}$ as an explicit limiting-case child node under generalized parent $C_{\mathrm{high}}$ to eliminate U5's `-0.05` `E11` loss & `-0.014` scarce-shot deficit) + **5th diagnostic arm `AdaptiveFlat_WithPrior_MatchedRevision`** (flat archive with unstructured retroactive re-checking, addressing your Round 8 critique).
4. **UCB Holdout Certified-Closure Gate** (eliminating U5's `32/512` `E12` terminal false closures by banning blind fast-path promotion unless holdout $\widehat{\text{RMSE}}_{\text{val}} + t_{0.95}\widehat{\text{SE}}_{\text{val}} \le \text{tol}$).
5. **Track B (`u6real`, $n=16$ out-of-generator canonical physics correspondence suite)**: 6 textbook physical-law hierarchies (Hooke->Duffing, Ideal Gas->van der Waals, Newtonian->Relativistic KE, Linear->Michaelis-Menten+inhibition, Newton->Stefan-Boltzmann radiative-convective, Exp->Arrhenius-logistic) evaluated on the exact same frozen engine with zero shared generator with Track A.

Please stress-test `U6_FROZEN_SPEC_v1.md` and return:
1. Explicit **P0 / P1 / P2** blueprint findings (any hidden comparator unfairness, statistical/gate flaws, mathematical bugs in Pillar 2/3, Track B representability/leakage risks, or overclaims) so we can resolve every P0/P1 cleanly in `U6_FROZEN_SPEC_v2` before writing code;
2. Your explicit Round-1 blueprint verdict (`REVISE_BLUEPRINT` with numbered P0/P1 list, or `GO_BUILD` if ready to freeze).

# Round 1 verdict: REVISE_BLUEPRINT

纯文本

`VERDICT: REVISE_BLUEPRINT
P0_COUNT: 1
P1_COUNT: 12
P2_COUNT: 4
GO_BUILD: false`

**U6 is a defensible follow-up study, but U6_FROZEN_SPEC_v1 is not ready for production implementation.** The principal problems are an invalid certification guarantee, incomplete evidence-use contracts, and several experimental comparisons whose outcomes would not yet identify the claims you want to make.

I checked GitHub commit **5848c6735b2f25e2e4e214b1222f061e0514c8f5**. Relative to sealed U5 archive 274730ce7, it changes exactly two documents: the new specification and the roadmap. **No U4/U5 source, tests, scripts, or sealed batch artifacts changed.** Both uploaded documents are byte-identical to their pinned GitHub versions. The isolation claim therefore holds for this commit. [Pinned commit](https://github.com/erzhu419/Assumption-Agent/commit/5848c6735b2f25e2e4e214b1222f061e0514c8f5).

The five high-level answers are:

| Question | Ruling |
| --- | --- |
| Is the larger hypothesis space intrinsically fair and informative? | **Potentially, but cardinality exceeding the solve budget establishes neither fairness nor useful prior headroom.** Freeze the actual search procedure and truth distribution. |
| Is the proposed revocation rule a calibrated Bayes-factor test? | **No.** It can be a reasonable prospectively fixed robust decision rule; the current Bayesian interpretation and preservation guarantees do not follow. |
| Does ancestor retention isolate a genuine hierarchy advantage? | **Not yet.** Historical-model availability must be matched, and the revision-matched Flat comparison must constrain the hierarchy claim. |
| Does the proposed RMSE UCB eliminate false closure? | **No.** The formula fails even for a fixed predictor and independent validation data. |
| Is Track B a registered test of external scientific generality? | **Not yet.** It needs exact representation witnesses, physical scope definitions, a complete evaluation protocol, and narrower independence claims. |

Below, “Spec” refers to the [pinned U6 specification](https://github.com/erzhu419/Assumption-Agent/blob/5848c6735b2f25e2e4e214b1222f061e0514c8f5/Hegel%20Machine/workflow/01_plan/U6_FROZEN_SPEC_v1.md); “Roadmap” refers to the [pinned roadmap](https://github.com/erzhu419/Assumption-Agent/blob/5848c6735b2f25e2e4e214b1222f061e0514c8f5/Hegel%20Machine/workflow/ROADMAP.md).

I use **P0** for an invalid advertised mathematical guarantee; **P1** for a missing or defective specification that can change validity, fairness, or the scientific conclusion; and **P2** for corrections that do not require changing the intended experimental design. These are blueprint findings, not allegations of misconduct or defects in nonexistent U6 code.

## 1. P0: the proposed certification bound is mathematically invalid

### U6-R1-P0-01 — The delta-method RMSE expression is not a finite-sample 95% UCB

**Location:** Spec §4.2, especially the equation at L106.

The proposed expression,

$$
\widehat{\mathrm{RMSE}}
+t_{0.95,n-1}
\frac{\operatorname{sd}(r_i^2)}
{2\max(\widehat{\mathrm{RMSE}},10^{-6})\sqrt n},
$$

is a delta-method approximation with a Student-t multiplier. It does not provide the advertised coverage under the declared small-sample and contamination setting.

A decisive counterexample requires neither adaptive fitting nor model selection. For a fixed predictor, let independent validation residuals satisfy

$$
R=
\begin{cases}
0,&\text{with probability }0.9,\\
4\,\mathrm{tol},&\text{with probability }0.1.
\end{cases}
$$

Its population RMS error is

$$
\sqrt{\mathbb E[R^2]}
=\sqrt{1.6}\,\mathrm{tol}
\approx1.265\,\mathrm{tol}.
$$

With four validation rows, all residuals equal zero with probability

$$
0.9^4=0.6561.
$$

On that event, both the empirical RMSE and its proposed standard error are zero. **The rule certifies a predictor above tolerance with probability at least 65.61%.** At six validation rows, the same event still has probability 53.14%.

The 1e-6 denominator safeguard does not address this failure.

Moreover, the certificate’s target is unspecified: noisy-observation risk, latent clean-response risk, a finite sealed probe grid, and population risk over a domain are different quantities. A valid bound for one does not automatically certify the others.

**Required v2 closure**

Choose explicitly between:

1. **A formal certificate.** Define the risk, target covariate distribution, noise/tail assumptions, scope, executable model version, and error budget; then use a bound valid under those assumptions.
2. **An empirical assessment heuristic.** Retain an approximate score if useful, but remove the formal 95% confidence claim and distinguish its status from mathematically certified closure.

For example, if independent assessment residuals genuinely satisfy a known bound $|R|\le M$, a conservative fixed-model construction can bound mean squared loss first:

$$
U_{\mathrm{MSE}}
=
\overline{R^2}
+
M^2\sqrt{\frac{\log(1/\alpha)}{2n}},
\qquad
\sqrt{U_{\mathrm{MSE}}}\le\mathrm{tol}.
$$

That example illustrates the necessary structure; it is not automatically appropriate for unbounded Gaussian noise or your final benchmark. Clipping residuals would change the estimand and must not be hidden.

Repeated certification additionally needs an explicit simultaneous or sequential validity argument. Time-uniform confidence methods exist, but their assumptions and information flow must match the application. [arxiv.org](https://arxiv.org/abs/1810.08240?utm_source=chatgpt.com)

**Even a valid 95% certificate does not promise zero observed false closures.** Replace “eliminating” with a precisely defined error-control objective.

## 2. Evidence, certification, and revocation blockers

### U6-R1-P1-01 — The assessment partition has no complete information-flow contract

**Location:** Spec §3, L75; §4.2, L104 and L107.

“Deterministic 75%/25% split” and “identical to assessment split” do not establish an independent holdout. The specification does not determine whether assessment labels can influence:

- Public screening or residual expansion.
- Winner selection or parameter fitting.
- The selected winner’s residual scale.
- Later training history.
- Relation revocation followed by model revision.
- Repeated attempts to certify revised models against the same accumulated rows.

The last two are especially consequential. **Assessment feedback can influence model selection even when those labels never enter an optimizer.** Adaptive holdout reuse is a known statistical problem, not something resolved by naming a partition “validation.” [arxiv.org](https://arxiv.org/abs/1506.02629?utm_source=chatgpt.com)

**Required v2 closure:** specify row-level roles and their lifecycle. Candidate generation, fitting, scale estimation, and selection must use permitted training information. Each assessment receipt must bind the exact predictor, parameters, routing, scope, and relevant dependency versions. A changed predictor needs fresh assessment or a valid procedure accounting for the reuse.

A spent assessment block may later become training data, but it cannot continue serving as independent certification evidence for a model influenced by that feedback. A confidence sequence alone does not authorize arbitrary repeated queries to the same reused labels.

### U6-R1-P1-02 — The false-closure gate can pass vacuously and conceal concentrated failures

**Location:** Spec §6, G4 at L155.

A system can set certified_closure=False everywhere, retain its ordinary prediction scores, and obtain zero incorrect closures. The current gate therefore does not establish **useful certification**.

Pooling also creates a misleading interpretation. Five affected runs pass 5/512 < 1%, but those errors could all occur in one 32-run cell:

$$
5/32=15.625\%.
$$

They could also represent 5/128 = 3.906% of one arm’s runs. The pooled threshold does not establish a 1% error rate for Tree-WithPrior.

**Required v2 closure:**

- Define certificate opportunities and eligibility independently of an arm’s decision to abstain.
- Preregister a coverage requirement or an explicit coverage/error objective.
- Report issued certificates, uncertified predictions, abstentions, affected runs, and erroneous certificates.
- Make per-arm and per-regime reporting mandatory; decide prospectively which safety thresholds are binding.
- State explicitly that the 512 denominator covers only the four primary Track-A arms.

Also distinguish an **observed error fraction** from a population guarantee. Even zero errors in 32 independent lineages has a one-sided exact 95% binomial upper bound of approximately **8.94%**. You can retain a demanding observed-count target at $n=32$; you cannot describe it as proving a universal 1% failure probability.

### U6-R1-P1-03 — The robust penalized score is not the claimed Bayes factor

**Location:** Spec §3, particularly L77–L82.

The proposed score may be useful:

$$
\Delta J
=
[\mathcal L_{\mathrm{Huber}}(T_r)+L_{\mathrm{pf}}(T_r)]
-
[\mathcal L_{\mathrm{Huber}}(W)+L_{\mathrm{pf}}(W)].
$$

However, a Bayes factor compares model marginal likelihoods under specified parameter priors; prior model odds are separate. Penalized fitted-model scores do not automatically equal that quantity. [sites.stat.washington.edu](https://sites.stat.washington.edu/courses/stat527/s14/readings/KassRaftery_jasa1995.pdf?utm_source=chatgpt.com)

Applied to your construction, four issues remain:

1. **Huber loss is not Gaussian NLL.** It can define a residual density
  $$
q_{\sigma,\delta}(r)
=\frac{\exp[-\rho_\delta(r/\sigma)]}{\sigma Z_\delta}.
$$
  At a common scale on the same rows, the normalizing terms cancel in the pairwise difference. That cancellation is valid; it is not the principal defect.
2. **The data select the winner, fitted parameters, and scale.** No model evidence integrating those quantities, or equivalent specified predictive construction, is supplied.
3. **The prefix penalty changes the interpretation.** Under suitable assumptions, a likelihood ratio multiplied by model-code weights relates to posterior odds for specified hypotheses. Calling the result a Bayes factor requires additional distinctions.
4. **The code itself is incomplete at specification level.** State whether it encodes parameter precision, guards, references, scale, and conditional information $I$. A Kraft-valid AST code does not by itself settle the full statistical interpretation. MDL has rigorous formulations, but “penalized loss” and “exact Bayesian evidence” are not interchangeable labels. [arxiv.org](https://arxiv.org/abs/1908.08484?utm_source=chatgpt.com)

**Recommended minimal repair:** keep this as a **prospectively fixed, aligned robust MDL decision rule**, with explicit code semantics and empirical false-revocation evaluation. Retaining the numerical threshold 6.644 is permissible as a registered threshold. Remove BF ≥ 100 and any automatic error-rate implication.

If exact Bayesian semantics are central to the contribution, specify the normalized likelihood, parameter/scale priors, relation hypotheses, and evidence calculation before implementation. Merely renaming a residual-scale estimate “Empirical Bayes” does not supply that construction.

### U6-R1-P1-04 — The relation being falsified, residual statistic, and retirement scope are undefined

**Location:** Spec §3, L73, L76 and L84–L88.

“Fit $T_{\mathrm{tgt}}$” does not identify the null hypothesis. A relation may assert shared coefficients, a parameter transformation, a limiting approximation, or only structural similarity.

If the target is freely refitted, the tested model may lose the constraint that made the relation false. Conversely, a poor local optimum or an unidentifiable fit does not establish that a relation is globally invalid.

robust_residual_scale also needs a mathematical definition. A centered MAD can be zero for a predictor with a large constant residual bias. A zero-centered trimmed RMS behaves differently. “20%-trimmed robust scale” leaves this choice unresolved.

**Required v2 closure:** specify:

- The relation’s exact constraints and validity scope.
- Which nuisance parameters may be refitted.
- The residual statistic, trimming, normalization, and zero-scale behavior.
- Treatment of failed optimization and non-identifiability.
- The distinction between retiring an edge in a scope and deleting a reusable template.
- The status of a required candidate that cannot be assessed within budget: **unassessed**, not implicitly accepted or rejected.

A valid low-field relation can lose on high-field data while remaining valid in its original scope. Therefore, valid_prior_destruction <= 5% must remain an empirical target, not a consequence asserted from “valid priors match clean rows.”

## 3. Search-space, budget, and cold-start blockers

### U6-R1-P1-05 — The grammar and effective search problem are not frozen

**Location:** Spec §2.2–§2.3; G0 #14.

The specification alternates among ≈170, ≥160, and ≥150, and describes Tier 2/3 using examples and “etc.” It does not define the counted object or the executable enumeration.

For example, the literal Tier-1 list contains one constant plus seven univariate families over four variables: **29 feature-instantiated forms**. A different equivalence convention may reduce that count, but it must be specified.

More fundamentally,

$$
|\mathcal H|>B
$$

only establishes that exhaustive fitting is unavailable under that cap. It does not establish that strong public screening or greedy expansion cannot find the correct model quickly. A library of 170 models whose correct model is identified by an inexpensive public statistic provides little search advantage to priors.

**Required v2 closure:**

- Freeze productions, depth/term/parameter limits, parameter supports, and canonicalization.
- Distinguish template types, feature-instantiated ASTs, and permutation orbits.
- Specify screening, greedy expansion, ordering, deduplication, and tie handling.
- Define the truth distribution without conditioning on realized NoPrior failure or candidate rank.
- Put G0 #14’s strength check on separate fixed calibration fixtures.

There is also an exact-equivariance edge case: deterministic top-$k$ truncation with a feature-index tie-break violates permutation equivariance on tied columns. Specify whether the invariant concerns predictions or candidate sets, and give a compatible tie/budget rule.

**Increasing difficulty prospectively is legitimate.** The claim to test should be that prior information helps under a defined resource constraint, not that a large raw catalog mathematically guarantees such help.

### U6-R1-P1-06 — The ten-solve quota does not guarantee G3, and resource allocation is underspecified

**Location:** Spec §2.3, L58–L64; §3, L73.

A simple counterexample defeats the claimed guarantee:

- NoPrior’s useful candidate is its 27th uninformed fit.
- WithPrior spends ten fits on garbage priors.
- Only its first 26 uninformed fits remain inside the 36-fit budget.
- The useful candidate is displaced.

If that loses one event’s unit utility, an equally weighted 14-event score loses

$$
1/14\approx0.0714,
$$

far beyond the −0.01 noninferiority margin. Later retirement cannot undo the earlier scored loss.

Equal ceilings also do not bound realized cost ratios when early stopping differs. Conversely, forcing every arm to exhaust 36 solves makes the solve-count ratio largely a design consequence.

**Required v2 closure:** freeze the scheduler, interleaving, early stopping, restart allocation, and relation-probe priority. Resolve “mandatory coverage … subject to budget cap” by specifying overflow behavior and retaining unassessed relations in the appropriate evaluation denominator.

Define computational accounting for screening, closed-form fitting, optimizer evaluations, holdout predictions, and retroactive rechecks. Merely recording unbounded work in auxiliary_eval_count does not establish a common total computational budget.

Finally, specify retirement granularity. Failing on one domain cannot automatically justify permanently skipping a template on every future domain. **G3 must remain a falsifiable outcome of the policy, not a theorem derived from the quota.**

### U6-R1-P1-07 — Cold-start predictive authority and parameter identification are missing

**Location:** Spec §2.3, L63; E02/E07; §4.2.

The new events deliberately remove the previously verified donor. The specification nevertheless invokes the existing quarantine rules without defining how an unverified structural prior may produce a deployed prediction.

The sealed U5 registry distinguishes trial grounding from verified authority; registration or trial grounding does not automatically grant incumbent, donor, or closure authority. That distinction cannot be assumed to resolve the new cold-start case. [Frozen U5 registry](https://github.com/erzhu419/Assumption-Agent/blob/a10cff195830a464a765a4b0b71aeb2a0f438d2d/Hegel%20Machine/src/hegel_machine/u5/u5_prior_quarantine.py).

Parameter identification is a separate problem. Five observations with a 75/25 split leave approximately three or four fitting rows. A deep model with more free parameters can have multiple interpolating fits with different predictions. Structural knowledge alone does not resolve this.

**Required v2 closure:**

- Define a data-fitted, prediction-only route for cold-start candidates.
- Apply identical fitting, rank, regularization, and budget rules to equivalent NoPrior candidates.
- Specify deterministic underdetermined-fit behavior.
- Keep insufficiently assessed predictions uncertified.
- Define what “cold” excludes: a previously learned complete mechanism, while permitting legitimate reuse of shared primitives.

Also resolve active queries. With up to 24 additional query rows per lineage, a “five-shot” event may receive substantially more information. Freeze whether the cold-start endpoint is scored before queries, or report it as **five passive rows plus the actual active-query count**.

## 4. Aufhebung and comparator-identification blockers

### U6-R1-P1-08 — Retention does not guarantee correct selection, validity, or safe graph updates

**Location:** Spec §4.1, particularly L96–L99.

Preserving a useful historical hypothesis is sensible. The claimed automatic selection does not follow.

Under a common MDL score, the low-field model wins only when

$$
\mathcal L(C_{\mathrm{low}})
-\mathcal L(C_{\mathrm{high}})
\le
L(C_{\mathrm{high}})
-L(C_{\mathrm{low}}),
$$

subject to the actual tie rule. Fewer parameters do not guarantee shorter full code length, and shorter code length does not guarantee lower total score.

An empirical quantile box is also a support summary, not a validated region. If observed covariates lie near a diagonal, their coordinate-wise box includes unsupported combinations.

**Required v2 closure:** define eligibility, overlapping-scope arbitration, parameter inheritance, scoring, and assessment. Preserve the ancestor’s original scope and provenance; do not grant it new target-domain validity merely because it remains active.

Specify the graph transition as well: distinguish derivation history from semantic generalization edges, preserve acyclicity, and define execution-digest/certificate invalidation when routing or dependencies change.

The legitimate hypothesis is that retention improves limiting-case performance. “Eliminates the E11 loss” is an untested outcome claim.

### U6-R1-P1-09 — The matched-revision Flat arm must be consequential and capability-matched

**Location:** Spec §5.1, L131; G1/G2.

At present, U6 could pass its primary gates against ordinary Flat while AdaptiveFlat_WithPrior_MatchedRevision matches or beats Tree. That outcome would leave the claimed benefit of hierarchy beyond revision broadcast unresolved.

The fifth arm also lacks an algorithmic contract. “Unstructured rechecking” could describe either a strong comparator or an arbitrarily inefficient one.

**Required v2 closure:**

- Give the matched Flat arm the same historical low/high predictors as unstructured records.
- Match fitting eligibility, scope rules, assessment authority, and revision-work accounting.
- Freeze target ranking, revisit frequency, candidate retention, and budget allocation.
- Preregister a Tree-versus-MatchedRevision contrast and its explicit consequence for the hierarchy claim.

My recommended claim rule is:

> If Tree does not establish an advantage over the specified matched-revision control, U6 may claim superiority over ordinary Flat where supported, but must not claim that hierarchical organization adds value beyond that matched revision procedure.

The fifth arm can remain outside the original four-arm factorial. It cannot be scientifically decorative.

One further boundary: a fifth **WithPrior-only** arm does not identify an architecture-by-prior interaction after revision matching. Such a claim requires the corresponding matched-revision NoPrior arm, or must be explicitly excluded. A sixth arm is unnecessary if you restrict the matched-control question to the WithPrior contrast.

## 5. Track B blockers

### U6-R1-P1-10 — Exact representability and physical correspondence require witnesses

**Location:** Spec §2.1, L40; §2.2; §5.2.

The strongest example is relativistic kinetic energy:

$$
K(v)=mc^2\left[(1-v^2/c^2)^{-1/2}-1\right].
$$

The finite grammar as described does not establish a legal inverse-square-root expression within its bounds. An equivalent construction using unrestricted exp and log might exist, but listing a particular logarithmic skeleton does not define that unrestricted grammar. The Newtonian correspondence is a low-$v/c$ approximation with a restricted regime. [OpenStax](https://openstax.org/books/university-physics-volume-3/pages/5-9-relativistic-energy?utm_source=chatgpt.com)

Other families need equally explicit contracts:

| Family | Required clarification |
| --- | --- |
| Hooke → Duffing | Is the response restoring force, net force, acceleration, or trajectory? Specify damping/forcing and consistent signs. |
| Ideal gas → van der Waals | Supply the exact $RT/(v-b)-a/v^2$ representation, molar-volume convention, and admissible support $v>b$ with a margin. |
| Newtonian → relativistic energy | Supply the legal AST, ( |
| Linear → inhibited Michaelis–Menten | Specify inhibitor-dependent low-substrate slope and its scope. |
| Newton cooling → radiation/convection | Include both $T^4$ and $T_0^4$, and specify heat flux versus temperature derivative. |
| Exponential → Arrhenius-logistic | Choose instantaneous growth rate or time trajectory; these are different regression targets. |

The van der Waals corrections require shifted reciprocal and inverse-square behavior; “van der Waals-like” is not an exact witness. Likewise, the logistic differential equation and its time-domain solution cannot be interchanged. [OpenStax](https://openstax.org/books/university-physics-volume-2/pages/2-1-molecular-model-of-an-ideal-gas?utm_source=chatgpt.com)

Two limiting-case examples show why scope matters.

For competitive inhibition,

$$
v(S,I)=\frac{VS}{K(1+I/K_i)+S},
$$

the small-$S$ slope is

$$
\frac{V}{K(1+I/K_i)}.
$$

An ancestor learned at one inhibitor concentration is not an unchanged valid linear model at arbitrary concentrations. The underlying inhibition formula explicitly contains this dependence. [Biochemistry](https://interactivetextbooks.tudelft.nl/biochemistry/content/Chapter_4_Enzyme_regulation.html?utm_source=chatgpt.com)

For your radiative-convective law, setting $T=T_0+\Delta T$ gives

$$
q=(4aT_0^3+b)\Delta T
+6aT_0^2\Delta T^2
+4aT_0\Delta T^3
+a\Delta T^4.
$$

Thus the linear limiting coefficient depends on $T_0$; retaining an old slope does not establish transfer across changing ambient temperature.

**Required v2 closure:** add a six-row manifest containing exact target, public inputs, parameter supports, legal common AST, numerical-domain predicates, and typed correspondence: **exact restriction, asymptotic approximation, or empirical local model**.

These witnesses must be available to every arm. Protected operators must preserve the physical equation on the declared support; silently inserting absolute values or clipping through singularities changes the law.

### U6-R1-P1-11 — Track B is neither fully registered nor independent in the claimed sense

**Location:** Spec §5.2; Roadmap §3.

Track A already names Duffing, inhibited Michaelis–Menten, radiation, Arrhenius-like modulation, and van der Waals-like constructions. Track B then tests these families.

Separate generator files reduce some shared implementation risks. **They do not establish held-out-family independence or prove scientific generality.**

There are two clean choices:

- **Keep the six families:** call Track B a separately implemented, textbook-derived synthetic correspondence suite, and disclose its structural overlap with grammar design.
- **Require held-out-composition generalization:** define that separation prospectively and prohibit grammar or scheduling changes prompted by its outcomes.

Track B also needs an executable experimental protocol. Specify whether every lineage contains all six families; event order; batch sizes; parameter/noise distributions; probe support; arms; active queries; prior construction; aggregation; multiplicity; and success interpretation.

Freeze dimensionless transformations carefully. Public units/constants and training-only transformations are legitimate. Scaling by undisclosed sampled physical parameters can disclose information the learner was supposed to infer.

**Required v2 closure:** provide an information-access table and complete run/endpoint inventory. State whether Track B is confirmatory or descriptive, and keep its performance results unopened through development. Freeze the engine and both confirmation tracks before observing either track’s confirmation results.

Valid textbook structure in a WithPrior package is an intentional information treatment. It is not “zero formula knowledge,” even when coefficients are withheld.

## 6. Preregistration blocker

### U6-R1-P1-12 — The endpoint families, scoring contract, and G0 inventory are incomplete

**Location:** Spec §6; Roadmap §3.

The specification announces an eight-contrast standalone family, but the listed delta endpoints contain seven:

- G1: prior overall and architecture overall — two.
- G2: prior overall, architecture overall, architecture Event-5 — three.
- G4: prior overall and architecture overall — two.

An eighth may be intended, but it is not named. The former prior-sibling endpoint has disappeared without an explicit disposition.

The scarce-shot criterion also needs interpretation:

$$
\operatorname{mean}(\Delta_{\mathrm{arch,scarce}})\ge-0.005
$$

is a point-estimate rule. It does not establish statistical noninferiority. If “no major scarce-shot regression” is an inferential claim, use an appropriate lower-bound criterion. Separately identify the two cold-start events: averaging them with source-backed transfer and ancestor recovery can conceal failure of the central cold-start hypothesis.

**Required v2 closure:**

1. Enumerate each estimand, comparator, direction, margin, and multiplicity family.
2. Define the utility, 14-event weights, probe aggregation, and scarce/cold subsets, or explicitly inherit an exact pinned definition.
3. Specify revocation/destruction denominators, including unassessed relations.
4. Define PASS, FAIL, and INCONCLUSIVE behavior.
5. List all 14 G0 checks, their fixtures, and acceptance criteria.
6. Define complete run accounting: **512 primary Track-A runs plus 128 fifth-arm runs = 640**, if the fifth arm covers every regime and lineage.
7. State the fifth arm’s and Track B’s inferential roles.
8. Document fixed sample-size rationale using development information only.

The conjunctive primary success rule does not automatically require Holm across every component. The defect is the incomplete hypothesis inventory and claim mapping, not a general requirement to apply Bonferroni everywhere.

## 7. Four P2 corrections

| ID | Location | Correction |
| --- | --- | --- |
| **U6-R1-P2-01** | Spec §1; Roadmap §1 | Replace “isolated the exact causes” and implication arrows with **trace-supported diagnoses or mechanism hypotheses**, except where an actual deterministic code-path fact is established. 17 < 48 does not itself prove why the aggregate prior-effect gate failed. |
| **U6-R1-P2-02** | Spec §3, L86–L87 | Correct the illustrative algebra. Identical predictors imply $\Delta\mathcal L_{\mathrm{val}}=0$ and $s/\max(s,0.15\,\mathrm{tol})\le1$; $\Delta J=0$ additionally requires equal code lengths. The non-revocation conclusion survives. Two residual-scale summaries alone do not determine a >40-bit loss gap or holdout corroboration. |
| **U6-R1-P2-03** | Title, §2.3, §3–§5; Roadmap north star | Convert “preserves G3,” “eliminates,” and “proving generality” into prospective hypotheses. Define the intended meaning of “scale-free.” u6real is a synthetic physics suite unless measured experimental data are added. |
| **U6-R1-P2-04** | Spec §4.1; Roadmap §3 | Reconcile stale event identifiers: U6 high-field revision is E05 and ancestor return is E13. Resolve “Duffing/pendulum” versus Duffing. These must not become divergent evaluator targets. |

No sealed U5 rerun is needed to correct these statements.

## 8. What is worth retaining

Several choices are scientifically sound and should survive revision:

- **Strict separation from sealed U4/U5.**
- Shared proposal, fitting, coding, and resource-accounting machinery.
- Genuine new-domain cold starts as a different information regime from source-backed transfer.
- Comparison of competing predictors on identical rows at a common residual scale.
- Independent corroboration before destructive relation updates.
- Preservation of useful historical predictors.
- Explicit separation of predictive deployment from certified authority.
- A revision-matched Flat control with real consequences for the claim.
- Whole-lineage paired evaluation and an honest possibility of another failed confirmation.

The project does not need another layer of ambitious terminology. It needs precise contracts connecting these choices to observable, falsifiable conclusions.

A defensible U6 thesis would be:

> Under a prospectively fixed compositional search distribution and common computational limits, we test whether structural prior information improves prediction, whether structured historical-model retention improves revision beyond a matched flat procedure, and whether explicitly calibrated assessment reduces erroneous certification at useful coverage.

That thesis allows architectural benefit, prior benefit, revision reliability, and certification quality to have different outcomes.

## 9. Finite closure criteria for U6_FROZEN_SPEC_v2

I recommend resolving the findings through **four specification appendices**, rather than beginning a patch loop:

| Appendix | Required contents | Findings closed |
| --- | --- | --- |
| **A. Evidence and certification contract** | Risk estimand, valid bound or narrowed heuristic status, row lifecycle, model-version receipts, repeated-look policy, certificate coverage/error metrics | P0-01; P1-01, P1-02 |
| **B. Algorithm and fairness contract** | Full code semantics, scoped relation test, grammar, scheduler/accounting, cold-start authority, graph transitions, matched-control algorithm and claim rule | P1-03 through P1-09 |
| **C. Physics and external-evaluation manifest** | Six exact representation witnesses, limiting regimes, information access, Track-A/B overlap, complete Track-B protocol | P1-10, P1-11 |
| **D. Statistical and G0 manifest** | Exact estimands/families, weights, denominators, counts, gate statuses, all 14 deterministic checks, freeze boundaries | P1-12 |

At this stage, closure means that these decisions, mathematical justifications, and test fixtures are specified. **It does not require running U6 performance experiments before coding is authorized.** Implementation and G0 execution follow a successful v2 blueprint review.

YAML

`review: U6_ROUND1_BLUEPRINT_STRESS_TEST
reviewed_commit: 5848c6735b2f25e2e4e214b1222f061e0514c8f5

VERDICT: REVISE_BLUEPRINT
P0_COUNT: 1
P1_COUNT: 12
P2_COUNT: 4

isolation:
  reviewed_commit_is_document_only: true
  sealed_u4_changes_detected: false
  sealed_u5_changes_detected: false

blocking_findings:
  P0:
    - U6-R1-P0-01_invalid_RMSE_confidence_certificate
  P1:
    - U6-R1-P1-01_assessment_information_flow
    - U6-R1-P1-02_certificate_coverage_and_error_denominators
    - U6-R1-P1-03_MDL_and_Bayes_factor_semantics
    - U6-R1-P1-04_relation_null_scale_and_retirement_scope
    - U6-R1-P1-05_grammar_search_and_truth_distribution
    - U6-R1-P1-06_scheduler_opportunity_cost_and_resource_accounting
    - U6-R1-P1-07_cold_start_predictive_authority_and_identifiability
    - U6-R1-P1-08_ancestor_validity_selection_and_graph_transitions
    - U6-R1-P1-09_matched_revision_control_and_claim_rule
    - U6-R1-P1-10_physics_representability_and_correspondence
    - U6-R1-P1-11_Track_B_protocol_and_independence_boundary
    - U6-R1-P1-12_endpoint_families_scoring_and_G0_manifest

next_action:
  revise_specification_to_v2: true
  production_implementation_authorized: false
  performance_sweeps_authorized: false
  reopen_sealed_u4_or_u5: false

scientific_strategy:
  isolated_u6_followup_is_worth_pursuing: true
  guaranteed_joint_superiority_claim_supported: false
  GO_BUILD_condition: all_P0_and_P1_findings_closed_at_specification_level`

**My decision is to continue U6 through a bounded v2 specification revision. The current blueprint should not be implemented as written.**
