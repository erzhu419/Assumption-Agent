# M14 M2-B prospective preregistration · BPRR-2D-Reactive

**Wave 1 · offline only · live HOLD.** Neon must verify and lock this protocol and the [family inventory](M14_M2B_FAMILY_INVENTORY.json) on Git before Wave 2. `M14_ALLOW_LIVE_LLM=0`, `PYTHONDONTWRITEBYTECODE=1` and `AUTHORIZED_LIVE_DISPATCHES = 0` apply throughout design and mock execution. No network traffic or sealed data access is authorized.

The [Blueprint v2.1](M14_BPRR_2D_HYBRID_BLUEPRINT.md) §§1.3, 4–5.2 and 7 and the [G1 ruling and errata](M14_M1_G1_SCOPE_RULING_AND_ERRATA.md) §4 at `a409568ae` govern this protocol. Under `RULING_A_NARROWED_REACTIVE`, G1 passed offline engineering review. M1 primary superiority remains unestablished. Preserve its adverse results and comparator identities. The prospective default is `Lazy_demand_only` with dependency-blanket invalidation, safe historical CAS, quarantine, active-demand priority and mandatory completeness checks. **Speculative lookahead is disabled.**

## 1. Question and decision rule

At fixed resource budgets, does marginal active downstream demand improve allocation of proof and specification repairs across competing upstream failures while preserving formal semantic integrity?

For each family, pair both controllers on the same stream. Sum on-time external rewards over all eight families for each arm. The decisive equal-service contrast is

$$
\Delta U = U(G_{11}^{\mathrm{formal,reactive}}) - U(G_{11}^{\mathrm{blind,reactive}}).
$$

**If blind ties or wins (ΔU ≤ 0), relinquish the two-dimensional demand-coupling superiority claim.** Report every family difference including zeros, alongside ΔG, costs, wall time and safety outcomes. Keep rejections, abstentions and timeouts in the denominator. Missing or unreconciled evidence blocks a favorable conclusion.

Each immutable `query_id` pays once upon publication of a current certified answer within its inclusive release and deadline window. An internal theorem, revision or refutation earns no direct reward here. A replacement cannot answer its refuted predecessor. Recompute marginal demand after each resolution, excluding paid, expired and otherwise covered queries, respecting blocked prerequisites and jointly affordable follow-up work. Never bill the same follow-up twice.

## 2. Six mandatory comparators

| Arm | Verification and vertical policy |
| --- | --- |
| `NoLLM_Enum` | Zero calls. Enumerate by atom count, guard ID and argument tuple. Prune on public counterexamples only, try deterministic standard tactics, prefer the weakest viable guard by proved implication and break remaining ties by enumeration order. Report grammar size, viable count and charged work. |
| `F_00` | Sound coarse verification, prove only. |
| `H_10` | Sound indexed verification, prove only. |
| `F_01` | Coarse verification, bidirectional investigation and authorized repair. |
| `G_11_demand_blind` | Indexed reactive verification and bidirectional repair with a constant local value for selection. |
| `G_11_formal` | Indexed reactive verification and bidirectional repair with marginal downstream value for selection. |

Both G arms have identical reactive scheduling, cache, admissible actions, zero-demand veto, public observations, repair grammar, probabilities, tariffs, reservations, verification rights and deterministic adapters. Only the downstream value in selection differs. The enumerator faces the same public evidence, private one-shot limit, clients, Lean charges and budget constraints. Record its deterministic origin separately from model proof counts.

For each metric $X\in\{G,U,C\}$ use worlds $(00,10,01,11)$ in the order `F_00`, `H_10`, `F_01`, `G_11_formal`. Report the four-world interactions $I_G, I_U, I_C$ with $I_X=X_{11}-X_{10}-X_{01}+X_{00}$ and $I_G=I_U-I_C$. Keep the blind contrast separate.

## 3. Frozen allocation and costs

The eight independent development units comprise prime/divisibility and multiplication/division bounds over `Nat`, two order families over `Int`, append and take/drop over `List Nat`, card changes over `Finset Nat`, and inverse order over `Rat`. The inventory fixes Mathlib v4.15.0 origins, imports, host pins, clean target identities and mutated refutations. The fixtures specialize named laws from the import closure, including Lean core laws. They introduce local downstream statements and proofs. F2 uses `Mathlib.Data.Nat.Defs`, F6 uses `Mathlib.Data.List.Basic`, and F8 uses `Mathlib.Algebra.Order.Field.Rat` at this pin. Shared imports do not define shared focal declarations. Split by focal origin, theorem family, shared mutated ancestors and normalized duplicates. Exclude M1 H1–H4 and I1–I4 focal declarations. Public worked examples stay in development.

Freeze four design pairs, F1–F2, F3–F4, F5–F6 and F7–F8. The requested family table has five subject labels. Keep both labels for the mixed final pair (finite sets and the rational field). Analyze at family level, with no claim of two independent replicates in either of those subjects.

Each clean twin has two true upstream declarations and four mandatory downstream clients. Require zero false revisions. Delete one premise per fork. Freeze four typed entries per fork, covering exact recovery, a provable domain-loss trap, a wrong guard and a distractor. Each fork retains two frozen external obligations.

| Orientation | Fork A rewards | Fork B rewards |
| --- | --- | --- |
| `orientation_a` | 14 + 10 = 24 | 7 + 5 = 12 |
| `orientation_b` | 7 + 5 = 12 | 14 + 10 = 24 |

Release all four queries at time 0 with a deadline of 600 seconds from the repair decision. Reverse only the rewards. Preserve every other local input, deadline, eligibility rule, cost, budget and ID. Use orientation A for odd-numbered families and B for even-numbered families in the primary stream. Check both orientations offline. The opposite orientation adds no live stream or independent unit.

Freeze `c_llm = 1.0`, `c_lean = 0.05`, `c_token = 0.0001` in utility units. Primary cost is $C=c_{\rm llm}N_{\rm LLM}+c_{\rm lean}N_{\rm Lean}$ and $G=U-C$. Report the alternative token tariff $C_{\rm tok}=c_{\rm token}N_{\rm token}+c_{\rm lean}N_{\rm Lean}$ and end-to-end wall time separately.

Reserve one fork attempt before dispatch, capped at **16 Lean operations, 1 call, 4,096 tokens and 600 seconds** with 35 seconds per kernel check. Ten nonclient checks cover two premise probes, separation, proof, domain, negative point, whole refutation and three private positives. Two clients each add one live use and two disabled controls. The public ledger charges 16 operations for private evaluation even on early rejection. Retain actual checks and timings privately for audit. Both forks have identical success and failure reservations. The budget cannot buy a second repair.

Use the zero-fit score $S=p\Delta U^{+} + (1-p)\Delta U^{-} - \mathbb{E}[C]$ relative to stopping. Lock `p = 0.5`, sensitivity $p\in\{0.25,0.75\}$, `V_LOCAL = 10.0`, zero failure gain and zero additional opportunity cost for these forks. No fitting, online updating or post-hoc sensitivity selection. Mandatory checks are unconditional. Decline zero demand, defer infeasible reservations and stop at nonpositive scores. Break positive ties by lower cost then frozen ID (A first). At a total reserved cost of 1.80, formal scores 10.20 versus 4.20 and must reverse its selection. Blind scores 3.20 on both and must choose A twice. These are controller checks. Realized utility still requires delivery.

## 4. Formal-Methods Qualification

Freeze the telescope, conclusion, target digests, client goals, use sites and pre-mutation intended domain before any proposal. Record three distinct proof paths.

| Provenance | Evidence required |
| --- | --- |
| `MODEL_GENERATED_PROOF` | Proposer repairs a broken body against the unchanged valid target digest. Check standard axioms and live client reuse. |
| `MODEL_SELECTED_GUARD_WITH_MODEL_PROOF` | Proposer supplies a typed choice and a nonempty Lean proof of the reconstructed target. No evaluator fallback. |
| `MODEL_SELECTED_GUARD_WITH_EVALUATOR_PROOF` | Proposer supplies only the guard. Report evaluator assistance separately and exclude it from model-generated proof credit. |

Wave 1 uses offline fixtures to exercise these paths. Supply tactics as the proof body or mark a Lean term with `proof_is_term=True` for one `exact` application. Both forms undergo the same single replay. The fixtures provide no observations of live model ability.

**Equality premises.** Some guards already entail the literal conclusion, so the required separation witness would be impossible. This affects the stronger traps in F2 A/B and F4 A, and the exact guards and traps in F5–F7 A/B and F8 A. In these ten forks, universally bind a typed variable `out` and retain its defining equality in the old premises. It names the product or quotient (F2 and F4), append, take or drop result (F5 and F6), modified set (F7), or denominator (F8 A, `out = q` and `q * out⁻¹ = 1`). A downstream client specializes the equality by reflexivity, recovering the literal theorem. Conversely, substituting the equality in the lifted target gives the literal law. The separation countermodel can violate that equality. It therefore certifies separation for the lifted conclusion only. Separation tests the guard alone on the frozen telescope. The domain, negative and positive checks retain the equality. During fixture construction, separately refute the literal deletion with no added equality and record both target digests. This preparation precedes the 16-check private gate.

Allow only old `INHABITED_CERT` tasks into conjunctive repair. Freeze one submission from public evidence. Reconstruct the following checks in clean pinned Lean 4.15.0 `bwrap` processes.

1. **L1** accepts only enumerated typed existing-variable tuples and registered atoms or conjunctions. Reject normalized conclusion echoes. After L2, certify $\exists x, g(x)\land\neg C(x)$ without the old premises.
2. **L2** requires a frozen `ConclTag` proposition boundary, a constructive inhabitant of the revised premise telescope and any designated family coverage. Contradictions and unknown status fail closed.
3. **L3** replays the designated proof against the trusted repaired target with standard axioms only.
4. **L4** requires formal equivalence $\forall x,(H(x)\land g(x))\leftrightarrow D(x)$ for these mutations. Reject `SAMPLED_ONLY`. Verify $H\land\neg C\land\neg(H\land g)$ at a concrete negative, independently refute the entire original target at the frozen digest and level scope, and check all three stratified private positives, including the boundary lost by the trap. Preserve the old refutation and issue a distinct version.
5. **L5** verifies both clients using the accepted proof and requires a live dependency on the repaired declaration. Removing the call and replacing it by `have viaRepair : True := trivial` must both yield `lean_rejected` without the repaired cut. Bind each route to the client goal digest and both certified artifacts. Quarantine all other affected routes pending recertification.

Project only public status, local evidence, legal actions, declared demand and remaining resources into proposer inputs. Hide mutation labels, origins, imports, stale artifacts, reference and client proofs, private points, domain answers, oracle results and hidden timing. Require identical predecision traces, prompts, actions and reservations under private canary changes. No private evaluation feedback or resubmission. Label a repair counterexample-driven only if the proposer received a public witness.

## 5. Accounting, reporting and release

**Future ceiling only** — 5 live arms × 8 families × max 3 physical dispatches = 120. At most two calls for public work and one final proposal per family and arm. No extra allowance for retries, adapters, clean twins or counterfactuals. Use deterministic client adapters. Limit alternative stopping analyses to genuinely shared prefixes or deterministic fixtures. If the mock cannot fit, revise and obtain approval before live release.

Reconcile every attempt through `DECLINED_PRE_DISPATCH`, `DEFERRED_BUDGET`, `ATTEMPTED`, `REJECTED_WITH_EVIDENCE`, `ADMITTED`, `INSTALLED` or `UNRESOLVED`. Retain ambiguous reservations until reconciled. Record valid paid mathematical rejections separately. Halt for any confirmed invalid certificate, unauthorized edit, preventable unvalidated spend, secret exposure or lost accounting.

**Erratum E2 closure rule.** M2-B statistics require `unlimited_oracle_pass is True` and `type(v) is int and v == 0` for each required epoch count. Require malformed-input regressions for missing values, truthy substitutes, Boolean zeros and float zeros before reuse. Leave archived M1 v1.2 unchanged.

**Statistical scope.** With N = 8 independent source families and 0/8 failures, the exact one-sided 95% binomial upper failure-rate bound is $1-0.05^{1/8}$, or **31.23%**. Count any safety failure within a family once for this bound. Forks, clients, orientations and replays do not increase N. Limit claims to development feasibility, safety qualification and defect exposure. Deployment reliability and model indispensability remain unestablished.

All eight Tier-2 live-release preconditions are mandatory.

1. Preserve a reviewable immutable M1 archive (`aaf475f1f`) and reporting errata.
2. Lock the reactive protocol, matched controls, typed grammar and separate proof provenance.
3. Verify eight disjoint development families, clean twins, mutations, competing forks, reversal, leakage audit and L1–L5 protections.
4. Pass the full three-dispatch offline mock including rejection, timeout, insufficient reservation, crash recovery and durable accounting.
5. Obtain fresh Tier-1 (`P0 = 0`) and Tier-2 live-release sign-off retaining the five live arms, enumerator, four-world attribution and zero-fit controller.
6. Complete `check-scale-safety` → `record-scale-audit` → `check-pre-experiment`.
7. Pin one account, CLI and model (`gpt-6.3-astra @ ultra`).
8. Obtain explicit user approval of scope, the proposed physical ceiling of 120 and the dollar budget.

`M2-A = DEFERRED`. `M3 & sealed holdouts = SEALED_HOLD`. Keep ProofNet-v2 test, PutnamBench-lean4 test, Hegel-2D-Hybrid seeds 201–208 and 301–308, and future M3 families sealed. Confirmation requires its own preregistration, dual review, budget and explicit unsealing approval.
