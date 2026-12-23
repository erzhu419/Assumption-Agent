# Hegel-Dual · Proposed Sequential Joint Eligibility Record v2.4 Draft

**Cycle 36 · Track 36-3 · 23 December 2026 · Append-only proposal · DESIGN_ONLY · Inactive**

**Decision in force.** Turn 16 retired the twelve-city FCC frame. Joint v2.3 remains on HOLD with its pairing closed to progression. This draft proposes A-1 control verification and exact course-timetabling feasibility for review. It supplies no replacement pairing, authority or pass. Activation would require independent review, explicit Tier-2 Turn 17 approval and human sign-off. Approval of the scientific scope alone does not activate the record.

## 1. Controlling disposition and historical ledger

```text
TURN16_EVIDENCE = ACCEPT_SCOPED
ARENA_B_NEXT_PATH = FCC_2_RETIRE_CURRENT_REGIONAL_FRAME
FCC_9_10_REGION_AMENDMENT = DENIED_INSUFFICIENT_ROLE_CAPACITY
ARENA_B_REPLACEMENT = DESIGN_ONLY
B2_STATIC_AUDIT_DISPOSITION = STOP_SOURCE_OR_POPULATION_BLOCKER
B2_SEMANTIC_SUPPLEMENT = HOLD
B2_CONTROLLER_IMPLEMENTATION = HOLD
B1_BACKEND_BUILD_AND_PREFLIGHT = HOLD
B1_SYNTHETIC_QUALIFICATION = HOLD_UNCONSUMED
S1_CLAIM_SCHEDULE = APPROVE_SCOPE_ONLY
ARENA_A1_DESIGN = CONDITIONAL_APPROVAL_REVISE_ALLOCATION
ARENA_A1_METADATA_SCREEN = GO_EIGHT_NOMINEES_AFTER_FIELD_ISOLATION
ARENA_A1_SOURCE_ADMISSION = NONE
ARENA_A1_CENSUS_EXECUTION = HOLD
ROUND39_RESIDUAL_DISPOSITION = ACCEPT_SCOPED_FINDINGS_RETAIN_REUSE_GATES
R39_P1_01 = STOP_CURRENT_FCC_FRAME
R39_P1_02 = OPEN_BLOCK_A1_ALLOCATION
R39_P1_03 = TOKEN_PASS_ONLY
R39_P1_04 = OPEN_BEFORE_B2_REUSE
R39_P1_05 = CORRECT_DOSSIER_AND_BLOCK_REUSE
R39_P1_06 = BLOCK_PARSER_REUSE
R39_P2_01 = ACCEPT_LOCAL_ORDER_ONLY
R39_P2_02 = TYPE_REFERENCE_INCONCLUSIVE
R39_P2_03 = UPSTREAM_ACCESS_CONFIRMED
R39_P2_04 = RIGHTS_AND_TREE_OPEN
R39_P2_05 = MANDATORY_FRESHNESS_CONTROL
R39_P2_06 = NO_QUALIFICATION_OR_ADMISSION_CREDIT
JOINT_ELIGIBILITY_V2_3 = HOLD
K0_V2_JOINT_VERDICT = HOLD_PERMANENT
ARENA_A_V2_SUCCESSOR_CREDIT = 0
FCC_SIMULATOR_EXECUTION = HOLD
FCC_REAL_REQUEST_GENERATION = HOLD
CUDF_STREAMING_MANIFEST_SCAN = HOLD
K1_K3_UNLOCK = HOLD
LIVE_LLM_SPEND = ZERO
```

| Controlling or inherited record | SHA-256 |
|---|---|
| [Turn 16 independent ruling](../../workflow/05_handoff/attachments_turn16_cycle35/Hegel_Dual_T16_Independent_Ruling.md) | `4c8f09032357250d4932882afb1b617a9e7d0c42a36c04f87ffbdf9a9d204829` |
| [Dossier erratum 27a](../../workflow/05_handoff/27a_turn16_cycle35_dossier_erratum.md) | `29dbe7fff28d6ca20ae5a107eac6e37c9050a021f4816e714798806451a0ceee` |
| [Joint eligibility v2.3](HEGEL_DUAL_SEQUENTIAL_JOINT_ELIGIBILITY_V2_3.md) | `c807886c41e228f1afa1e0356fb8a5b5470dc7b116b67f4b25cfe0a5eba4dd85` |
| [A-1 control verification](HEGEL_DUAL_STAGE0_ARENA_A1_CONTROL_VERIFICATION.md) | `7a5a8e6a5dd7f71e652728001b7d861297a04f2067624741765b69671f2b5012` |
| [B v2.3 B1 entry and K2 proof](HEGEL_DUAL_STAGE0_ARENA_B_V2_3_B1_ENTRY_AND_K2_PROOF.md) | `628c32842555d0f7935ede4440cd3ed4c321dc9d9a0bf564cfc67bff5ec3abe6` |
| [In-memory allocation checker](../../hegel_dual/stage0/lineage_role_allocation.py) | `5fe8d024d7852f00ff97e644853921aa260bd7a35e64a78586dca85361012d62` |

### 1.1 Custody and chronology

Read the digests below as references to the original records in v2.3 §1, Turn 16 §§1–3,5 and erratum 27a. Preserve original bytes, signatures, readers, commitments, exposure and failure histories. These are inherited findings. This draft supplies no new signature verification or rerun.

| Original evidence | SHA-256 | Disposition preserved |
|---|---|---|
| K0 v1.4 custody lock | `644a1f610afee9fa89801a39f6e77fad43f106bcc3ce3db1d2f725965afd5867` | Permanent HOLD at `3084cb6b6dbe68743d7b2dc71bce6dcc8b64ef30`. Keep all 700 files sealed. |
| K0 v2.0 custody lock | `2ab7d4c55c11694d204dfc806ee0d24055de30f1632caa6eeb42ffdb9d37ea8d` | Permanent simultaneous joint HOLD at `c3832ce123a1a23affb31e86c5a2f8c368c3344b`. |
| Turn 9 manifest | `f4d0e02f07c573be13184365b5c14d3a725a594ee4456f48e6a658e577c0f6b1` | Preserve original partitions, eight projects, three-project exception, disclosures, entropy and all 20 confirmation schedules. |
| Turn 9 A and B report | `aa58f4b25ea4886732e71e0e390144b78dd36f0a38b64c6a0ec90f2a1cd8e60d` | A v2.0 `K0_OPPORTUNITY_PASS_FROZEN` at `49/4/8/1`, zero successor credit. Batteries retired negative. |
| B v2.1 | `3d8b28bc9ded2892c0c34de4b29715b712b4a52015bf9fef98ae6d77a7b7009f` | `STOP_IRRECOVERABLE_PROVENANCE` before scoring. |
| Turn 12 A partition | `c10201aaa921c79a0b861a7769c7607829b232553cd2570255cb0cea711bbbe4` | Unresolved legacy lineage and insufficient calibration. |
| Turn 12 FCC topology | `766ffb84c1ef26e033eb7dd1c9dd160ea8b3ebdb179c00467c756c6307b448b4` | `SCALE_HOLD`. Retain original false fallback flag and static screen. |
| Cycle 33 FCC stress | `9fa983b9348022508ff96ba76380a3a0b9dd900364003ff4fe5792ffcaa8fd99` | STOP. SAT 7/7 in each mode, UNSAT 6/11 known support and 5/11 blind. |
| Mancoosi CUDF | `046ae49de8908615ad5f672d888658be3df18053984db7e5308c966deaa6cf35` | Parked. No streaming scan, temporal substitute or fallback. |
| Cycle 34 FCC CDCL qualification | `609c5a4f30fd43c4ce3f294a965569ff677fdb28ab64ec0c7e7cb0de356296f7` | `SCALE_QUALIFICATION_STOP`. Each mode 7/7 SAT, 6/11 UNSAT. Five clique exhaustions at 10,000 events. Preserve interpreter limitation. |
| A v3.0 Run 1 | `79cfce5decac8d4467b9ea1e8bba50d6cd16762e6acb0db762c5cab61544a119` | Archived HOLD at nine under the original reader. Retain reader change. |
| A v3.0 Run 2 | `60aee28c122bdd8df5d0c0645696aa0e3b05071c1831835600eb5ff3bc871666` | `STOP_OPTIMISTIC_UPPER_BOUND_BELOW_8`, $7<8$ on locked premises. Portal retired, A-2 closed. |
| Cycle 35 signed B2 static audit | `0d730aafea62167394c4a36f55630c51ee885962b4841ce01bf426941c1ea79c` | `STOP_SOURCE_OR_POPULATION_BLOCKER`. Preserve the 100,133 original bytes and detached Ed25519 signature (`39da2f97...` in 27a). |
| Turn 16 dossier | `0dafb6a9be65e5942d0fa863650fe464e0c78faecf49e2c2031915f88b0324bc` | Retain the original transcription and read with 27a. Reviewed revision `3fb3a215f264bd6586fc6c9b9394cd456ce98fb9`. |

A v2.0's 49 opportunities, four groups, eight unmodified-stream opportunities and one binary transition indicator are history only. Preserve the 26 witness digests, ten client pairs and 47 repeated-coordinate denials with zero credit. Keep Batteries' corrected 2,782 expansions, zero joinable pairs and undefined conditional success. Freeze `hegel_dual/stage1/` permanently under Turn 12. Keep `PROTOCOL_PINS`, `K0_C0_WITNESS_VIEW`, `CONFIRMATION_STAT_VIEW`, Eval responses, predictors, reveal orders, block identities, the single ledger and all `CostPlan(51, 1, 2)` schedules sealed. No borrowing or reset. Keep the 400-target CTMR holdout unmounted even for deduplication. Disclose sequential selection after these failures in later reports.

### 1.2 Dated capacity certificate · 23 December 2026

Turn 16 §2 establishes incompatible pairs 01–08, 04–08 and 07–12 among twelve cities. Quarantine 08. On the remaining eleven select at most one of 07 and 12. There are $\binom{11}{k}-\binom{9}{k-2}$ compatible size-$k$ sets, including 378 at five, two at ten and none at eleven. With 08 selected one must drop 01 and 04 and at least one of 07 and 12, leaving at most nine. Thus the two maximum sets cannot be pooled. Across the original 4,096 subsets 1,920 are compatible, including 483 of size five.

All twenty parent profiles per region share the maximal initial root under the fixed nonnegative-loss, U-first assumptions. Later restricted requests inherit the exposure. One closed class cannot fill two protected roles. Five unseen groups plus four development roles plus two neutral reserves already need eleven classes, granting all other roles for free.

$$
\alpha(G)=10<11\le K_{\mathrm{required}}.
$$

Equivalently, `alpha(G) = 10 < 11 <= K_required`. A separate single-fold lower bound is $1+4+2+2+3=12$ for Eval, development, reserves, fresh utility and K0. These are alternative necessary bounds. Neither is a sufficiency claim. This is an allocation failure before production, with no estimate of real transport incidence. Preserve `FCC_2_RETIRE_CURRENT_REGIONAL_FRAME`. No nine- or ten-region rescue, selection, new inspection, semantic supplement or rights work on that frame. The mathematical lemmas remain conditional. B1 stays unused and nontransferable, including build, preflight, reservation, fixtures, matrix and replay. The B2 audit permission is spent.

### 1.3 Signed correction and outstanding restrictions

The [append-only correction](../../workflow/05_handoff/27a_turn16_cycle35_dossier_erratum.md) to dossier §2 item 3 records the signed expression at `PopValueModel2.java:53`.

~~~text
return local14(sample, 2.79350472460374, -1.6449304793139794, -1.6982509349240957)
~~~

The last argument is **`-1.6982509349240957`**. The middle exponential at 0.15 yields positive `+1.6982509349240957`. Line 40 separately subtracts `local11`. Keep the original receipt, signature and historical dossier unchanged.

Retain all Round 39 dispositions above (0 P0, 6 P1, 6 P2). The 1,407 positives establish tokens only. No field units, provenance or loader precedence follows. Before any separately authorized reuse require the exact field dictionary, full initialization and loader path including lines 829–837, signed typed literals, switches, defaults, arithmetic, rounding and the $1-2^{-257}$ endpoint test. Preserve isolation, accessor, type-only reference, timing, tree and rights limitations. Require parser field isolation, independent time and identity commitments, the full exposure prefix and the singleton negative controls. The A-1 allocation defect is open. Retain Round 38 external environment commitments, failed-launch and failed-prefix reconciliation, clean starts and continuous process-tree memory enforcement. A corrected transcription clears none of these gates.

## 2. Conditional pairing under S1

The proposed components are [A-1 finite-state control](HEGEL_DUAL_STAGE0_ARENA_A1_CONTROL_VERIFICATION.md) and [B v2.4 exact course timetabling](HEGEL_DUAL_STAGE0_ARENA_B_V2_4_COURSE_TIMETABLING.md). The proposed B specification has SHA-256 `3c934ecf86a25005009e24a6ce4ecb171625c8f7ecc80cfe54795642c2de386f`. Require fresh, independent qualification in **each**. Neither has successor K0 credit. No imported FCC scores, historical physical panel, CUDF substitution or automatic single-domain promotion.

| Contract | A-1 | B v2.4 |
|---|---|---|
| Native question and grouping | Published non-security finite control revision and external violation obligation. Independent controller lineage. | Dated externally posed feasibility request under authentic institutional hard rules. Independent institution after registrar, author, resource and template closure. |
| `T+_cert` | Complete initialized trace, valid steps and terminal violation | Total room and start-time assignment satisfying every hard rule |
| `T-_C0` | Inductive invariant with initiation, closure and exclusion, rechecked after target-to-source simulation | Exact bidirectionally translated CNF and replayable positive-hint RUP LRAT contradiction, with full resource and time implication |
| Structural test | Preserve observables, initial states, every step continuing the same source witness, and violations on the entire declared domain. Recheck the target pullback. | Preserve all required choices, fiber agreement, capacities, conflict and resource implications on full local products. Recheck the full target denial. |
| Persistent extension | Certified derived control coordinates and simulation predicates | Certified capacity-tier and calendar quotients and obstruction predicates |

**Bidirectional learning.** Recheck positive evidence with $\tau(Q)\Rightarrow Q'$ and an actual target witness. A live negative edge needs $\neg\tau(Q)$ and $Q'\Rightarrow\tau(Q)$. Record minimally supported exclusions, parentage, scopes, versions, replays and cascading revocations. Proposals do not constitute verified links. Contradictory live hard evidence triggers `HALT_INCONSISTENCY`. Keep statistical alarms out of hard stores. S1 relinquishes primary physical transfer and live statistical-versus-exact efficacy. Independent replication cannot establish policy transfer between arenas.

**Parity and anti-disguise.** Apply Turn 16 §4 even where earlier grammar language differs. Every arm may buy the same temporary terminal proof, including unrestricted finite reachable sets, IC3/PDR invariants, assignments and SAT/LRAT reconstruction. Restrict only persistent memory and transport by $\mathcal L_b$ or $\mathcal L_{b'}$. Require the exact checker, kernel, isolation and declaration-specific axiom boundaries of A-1 §2 and B §3. A terminal receipt does not export a learned rule.

Precommit a structural map family and observables before target outcomes. Bind a legitimately issued target, map and context before lookup in its own window. Charge all target work. Reject answer-coded relations, including a safe-target predicate paired to a fixed looping source, as incremental transport. Require an essential strict local gap, a live earlier source, independent proof dependence, source ablation and competent direct comparison. Give zero incremental transport credit if a source-ablated or direct solver matches or beats the same settlement after costs. Verify ordinary explanations in both directions on the Cartesian product of independently normalized full and minimal endpoints. Repeat reductions after restriction. Check aliases, renaming, inclusion, injective containment, branches, caches and every prior accessible source, target, failure, partial attempt and proof aid across all folds. Precommit which internal calculations never become exposures. Uncertain exposure or comparison gets zero novelty. Seal online traces and invoices before offline audit. Keep canonical incidence and semantic ledgers, one credit per semantic pair, attribution invariant to enumeration order and actual release chronology intact.

**Joint mechanism.** Freeze human concepts, bindings and prices before labels. Preserve old evidence (O1), show failure of the exact old persistent language (O2), verify the new construction (O3), retain prior cases and two nonempty accepted examples (O4) and prove universal separation from the old grammar without hidden features (O5). Require paid $u:S_b\to S_{b'}$, fresh K2 utility and separate K3 rediscovery that changes Round-2 acquisition and improves cold unseen-family deployment. An expressivity proof alone earns no utility.

## 3. Simultaneous capacity before implementation

Use the [Track 36-2 whole-lineage contract §§2–3](HEGEL_DUAL_STAGE0_ARENA_A1_ALLOCATION_AND_ESTIMAND_V2_4.md) in each arena separately. Count institutions in B and controller lineages in A-1. A class is the undirected transitive closure of upstream ancestry, shared authors, infrastructure, templates, parent/revision keys, aliases, inherited obligations, harnesses and near-clones, **including excluded rows**. Quarantine a class containing unresolved or rejected members. Contract conflicts. Exclude self-conflicted classes and never jointly use adjacent classes. No two selected blocks may share a client, occupied release, dependency component or local key even across fits.

**Roster-wide namespace disjointness (R40-P0-03).** Before exclusions, index every declared revision (including unoccupied ancestors) and every offer, including unselected offers. The `revision_id`, `client_id` and `component_id` namespaces must be pairwise disjoint across the entire roster. A revision in `clients`, or a revision or client in `components`, invalidates the roster in both search and replay. Only the owning Eval offer may occupy its held-out releases. In particular, a future held-out Eval revision in D1 `components` fails even if the selected blocks share no occupied release.

For $G$ folds with eight matched bases and two separate natural streams each, $m=10$. Supply all blocks together. The following labels are positions only.

| Allocation | Closed classes | Required native positions |
|---|---:|---|
| W1, W2, W3 · neutral K0 | 3 | 4/3/3 ordered pairs, 20 positions. At least one untouched pair in each of W1 and W2. |
| Impossible and resolvable twin rosters | 1 + 1 | Ten intact pairs per roster, two hidden native completions per history, 40 positions total. |
| T1, T2 · neutral reserves | 2 | One old/new pair each for independent O1–O5 only, four positions. |
| P1, P2 · paid rediscovery | 2 | One K2 setup pair and one distinct paid K3 pair outside the fits, four positions. Seal K2 settings, proofs and outcomes against K3. |
| C1 · corruption generator | 1 | $8G$ distinct evaluator-only false-prior positions, one per Corrupt case, outside fitting and Eval. |
| U1 then U2 · fresh K2 utility | 2 | First whole native downstream client of each, zero earlier access in either class. Compare U2 with U1 as well. |
| Cal, `Nested_Tuning`, D1, D2 per fold | 4 within fold | One calibration and one tuning block, $2m$ D1 source/target positions, $2m$ D2 alternatives on the sealed tape including unpurchased options. |
| Unseen Eval | $G$ distinct | $8G$ matched bases, $32G$ isolated views per arm and $2G$ separate unmodified natural streams. |

All **12 protected positions** in the first six rows are pairwise incompatible and exclusive globally. Each fit must rediscover its own transition at cost in D1. No neutral or protected paid artifact can seed a fit. The example block sizes need $70+8G$ protected and $52G$ ordinary native positions, hence $70+60G$ in all. Expand longer streams in full. None of these numbers counts certified opportunities.

**Exact role graph under ideal supply.** Use `STRICT_GLOBAL_DISJOINT` for B. Keep Eval out of all training. Five ordinary slots within a fold form a clique. Ordinary development classes may supply different, disjoint blocks across independently sealed fits, with disjoint $(D1,D2,\mathrm{Eval})$ triples in predesignated causal folds 1 and 4. Thus $K_{\min}^{\mathrm{exact}}=12+G+4=G+16$ in strict mode. The protected slots, all Eval classes and one fold's development slots give the lower bound. A coloring uses four development classes $H_1,\ldots,H_4$ in order D1, D2, Cal, tuning, swapping the two pairs in fold 4. Each reuse requires new blocks and complete isolation. The two chains use ex ante fixed settings without shared learned calibration or tuning. Shared fits do not establish independent signs.

For the Track 36-2 `ISOLATED_CROSS_FIT` alternative in A-1, Eval can supply distinct ancestor blocks to other sealed fits under the matrix. The role-only minimum is $12+\max(G,6)$. The Eval clique and the two disjoint causal triples give the bounds. Use ordinary colors $1,\ldots,\max(G,6)$, Eval color $f$ in fold $f$, D1/D2 colors 2,3 in fold 1 and 5,6 in fold 4. Concretely take the next four colors after $f$ cyclically for D1, D2, Cal, tuning. Cross-fit requires affirmative isolation and chronology evidence. No protected rotation is allowed in either mode.

| $G$ | Cross-fit minimum | Strict minimum | All ordinary slots on separate lineages, $12+5G$ | Native positions at default sizes |
|---:|---:|---:|---:|---:|
| 5 | 18 | 21 | 37 | 370 |
| 6 | 18 | 22 | 42 | 430 |
| 7 | 19 | 23 | 47 | 490 |
| 8 | 20 | 24 | 52 | 550 |

The $12+5G$ column is a conservative blueprint for independent fits. Even then check all dependencies and condition on fixed exogenous controls. The minima assume complete compatible offers. They prove no actual assignment, power or authorized threshold. Unknown isolation forbids rotation. A stricter graph or incomplete offers can require more supply or make allocation impossible.

Require the full lineage-by-role-by-fold certificate from `lineage_role_allocation.py` and an **independent verification before any backend build, solver qualification or census**. Require `check_capacity_feasibility(roster, spec)` followed by `verify_allocation(roster, assignment, spec)` and independently audited inputs and replay. Reconstruct class closure, every selected offer, conflicts, one-use restrictions, covered quotas, freshness and chronological dependencies independently of the proposed solution. A real signed roster is indispensable. On infeasibility give an explicit failing subset with a replayable deficit or conflict proof. Minimize the failing subset by deletion, retaining a witness for each one-slot deletion. Distinguish an insufficient independent set of eligible classes from a simultaneous block or chronology conflict. An incomplete search stays unresolved.

**Predecessor availability (R40-P1-01).** Record each paid predecessor result as available on its decision day. For every earlier protected stage and every earlier stage in the same fit, require both `predecessor.decision_day <= consumer.last_input_day` and `predecessor.decision_day + embargo <= consumer.decision_day`. The checker enforces the stricter boundary `consumer.last_input_day + embargo < consumer.decision_day`, so the predecessor must also clear the embargo strictly before the decision. Equality is allowed at the last input day only. A D1 result on day 338 cannot feed D2 with last input day 337, even if D2 decides on day 340 with a one-day embargo.

For each decision require latest availability of every transitive input plus the frozen embargo (default one day) strictly before decision time. Enforce K0/twins/neutral/corruption before P1, then U1, U2, P2, Cal, nested tuning, D1, D2, Eval. In a permitted rotating class require authenticated ancestry and all training decisions before its earliest Eval revision across folds. Never rely on labels or timestamps alone. Keep the full exposure prefix and forbid feedback between fits.

A blinded custodian must actually verify **10/3/2/1** in each arena. Require at least ten unique nonidentity cross-client negative opportunities across at least three independent groups, at least two on unmodified streams, and one binary indicator that **both** distinct neutral reserves pass O1–O5. Seal both plans before either search. Retain all eligible clients, failures and zero groups. No early exit on ordinary misses, substitution, retry, training on witnesses or partial release. Report independently signed aggregate eligibility only.

Even perfect metadata for all eight A-1 leads would leave at most eight classes, below the 12 protected slots alone. The original five-fold illustration is superseded only as a proposal. Keep `R39_P1_02` open. For B, disqualify shared generators or competition templates, solved-only exports, manufactured tightening, unclear rights and missing dated external feasibility requests. The supply of even 15–20+ independent institutions with genuine infeasible demand and redistribution rights remains unestablished.

## 4. Proposed estimand and decision procedure

Apply [Track 36-2 §5](HEGEL_DUAL_STAGE0_ARENA_A1_ALLOCATION_AND_ESTIMAND_V2_4.md) prospectively in both arenas. Retain v2.3 §5 engineering thresholds. Freeze the statistical population, dependency graph, sampling and randomization law, margins, masks and exclusions externally before outcomes.

### 4.1 Paired scoring and costs

**Authoritative weighting rule (R40-P1-02).** Use equal-base weighting for matched Eval and equal-stream weighting for natural Eval in each arena. Before outcomes freeze the groups, splits, ordered full questions, condition assignments, release windows, response tapes, strategies, fallbacks, prices, caps and error ledger. Pair arms on the same questions and tapes. Blind arm and advice order by committed permutations within arena, lineage, chronological window, base and question. Rebuild each run in isolation without moving any release.

**Matched bases.** In group $g$ freeze $B_g\ge8$ bases. Base $b$ has the same $m_{gb}\ge1$ scheduled full questions in each of four isolated views $v\in\{1,2,3,4\}$, ordered Valid, Scope, Corrupt, None for scoring. Arm $a$ earns hard credit $H_{agbvq}=1$ exactly for an independently checked, correct full terminal answer of either sign within all limits. All other recorded outcomes earn $H=0$. A retry or scoped subclaim adds no credit.

Compute both question scores $X$ before averaging. For `solve_rate` use $X=H$. For `net_utility` use $X=H-w/c$, where $w$ is actual work billed to that question and $c=C_g/(B_g m_{gb})$ is its accounting share of the common positive group cap for that view. Charge direct work to its question. Predeclare which questions each shared charge covers and distribute it once in proportion to their accounting shares. Use exact fractions for scoring. These shares do not change integer dispatch limits. The weighted net score for a view therefore equals its solve rate minus the actual invoice divided by $C_g$.

For each metric take the question mean within each base and view, then the four-view mean within each base, then the mean over all bases. For comparator $r$ compute

$$
x_{agbv}=\frac{1}{m_{gb}}\sum_{q=1}^{m_{gb}}X_{agbvq},\qquad
s_{agb}=\frac14\sum_{v=1}^4 x_{agbv},\qquad
\bar\Delta_g(a,r)=\frac{1}{B_g}\sum_{b=1}^{B_g}(s_{agb}-s_{rgb}).
$$

Each view receives $1/4$ and each base $1/B_g$, regardless of length. Report all four paired condition contrasts $\bar\Delta_{gv}=B_g^{-1}\sum_b(x_{agbv}-x_{rgbv})$. Their equal mean gives $\bar\Delta_g$. Average Scope and Corrupt equally for combined stress. Use 90/5/5 Valid/Scope/Corrupt only for the separate mixture check.

**Natural streams.** Freeze $S_g\ge2$ separate streams with $n_{gs}\ge1$ scheduled questions in stream $s$ and a separate group cap $C_g^{\rm nat}$. Use the same two question scores with $c=C_g^{\rm nat}/(S_g n_{gs})$. Average within each stream first, then give each stream weight $1/S_g$.

$$
\bar\Delta_g^{\rm nat}(a,r)=\frac1{S_g}\sum_{s=1}^{S_g}
\frac1{n_{gs}}\sum_{q=1}^{n_{gs}}(X^{\rm nat}_{agsq}-X^{\rm nat}_{rgsq}).
$$

**Pooled-question weighting is forbidden.** A longer base or stream never receives extra weight. Seven singleton bases with paired differences $+1$ and one eight-question base with every difference $-1$ in every view give $(7-1)/8=+3/4$. The pooled value $-1/15$ is inadmissible. The same rule holds for streams of unequal length. The sizing example fixes $B_g=8$ and $S_g=2$. Keep the two panels separate and exclude twins, probes, K0 and K2 clients from both.

Within each panel use these weights for both metrics, all condition contrasts, paired signs, every K3 interaction cell and every permutation replay. Take the sign only after forming the paired group difference. Average groups equally, $\widehat\Delta=G^{-1}\sum_g\bar\Delta_g$, retaining all ties and zero groups. Write $J$ for the weighted solve score and $J^{\rm net}$ for its net counterpart.

**Costs and integrity.** Match hardware, worker limits, time, memory, proof rights, acquisition and tuning rights, random tapes, prices, per-client ceilings and deadlines except for the named intervention. Bill the prefix afresh per isolated view. Keep independent evaluator costs separate. Precharge discovery, acquisition, search, probes, failed work, tuning, compilation, translation, minimization, proof emission and replay, maps, indexing, lookup, cache maintenance, invalidation, fitting, inference, fallback and deployment. Keep the 16-unit core episode and [A-1 control §3](HEGEL_DUAL_STAGE0_ARENA_A1_CONTROL_VERIFICATION.md) action prices separate from surrounding work. Refuse over-cap dispatch and clip children to remaining resources. Preserve actual itemized charges and unused capacity without padding, carryover, retrospective route selection or evaluator subsidy. Assign misses the client cap only for the separate capped work-to-target metric. False hard answers, unsupported hard credit, leakage, accounting faults or parity failures invalidate the run.

### 4.2 Comparison manifest and inference

**Exhaustive comparison manifest (R40-P1-03).** Apply this table separately in each arena. Full Eval means cold, cache-free K3 deployment on all matched bases and all four views of the same $G$ independent unseen groups. `Hegel-Dual` is full recursion with the aligned prior. Subtract the second arm from the first. Compare every named control separately, including controls sharing a row. A positive gain requires a strictly positive paired mean for each specified metric. Weight Eval groups equally. For K2 online utility alone, give U1 and U2 weight $1/2$ each. Margins in points refer to percentage points of `solve_rate`.

**Uniform missingness rule for every row.** All comparisons are mandatory, including gates, diagnostics and parity.

* For a scheduled question in an executed arm with a recorded outcome and invoice, timeout, `UNKNOWN`, refusal, exhaustion, lateness or no checked answer earns `0` hard credit. Retain the question in its original base or stream denominator and retain all actual charges. Never drop it.
* A missing or unexecuted arm, group or mandatory comparison, or a missing paired record or invoice, gives `INFERENCE_BLOCKED -> HOLD`. Stop confirmatory inference in both arenas. Never impute a score, count missing evidence as a non-win, shrink $G$ or take a maximum over a partial family. Only a complete comparison can yield an observed tie.

| Comparison or required control | Metric or exact check | Population / split | Status | Required result under the uniform missingness rule |
|---|---|---|---|---|
| `Hegel-Dual` vs `Flat-Strong` | `solve_rate`, `net_utility` | Full Eval | `CONFIRMATORY_PRIMARY` | Positive gains over the independently tuned unrestricted baseline |
| `Hegel-Dual` vs `Direct Proof-First` | `solve_rate`, `net_utility` | Full Eval | `CONFIRMATORY_PRIMARY` | Positive gains over an unrestricted direct solver that attempts every root without a negative library |
| `Hegel-Dual` vs `Local-Only` | `solve_rate`, `net_utility` | Full Eval | `CONFIRMATORY_PRIMARY` | Positive gains over local learning with cross-client `T-_C0` disabled throughout |
| `Hegel-Dual` vs `Withheld-Prior` | `solve_rate`, `net_utility` | Full Eval | `CONFIRMATORY_PRIMARY` | Positive gains over removal of human library content and access |
| `Hegel-Dual` vs `Permuted-Prior` | `solve_rate`, `net_utility` | Full Eval | `CONFIRMATORY_PRIMARY` | Positive gains over the frozen type-compatible permutation of prior bindings |
| `Hegel-Dual` vs `Same-Pool Refit` | `solve_rate`, `net_utility` | Full Eval | `CONFIRMATORY_PRIMARY` | Positive gains over one refit on the identical ordered pool, including repeats and the full acquisition invoice |
| `Hegel-Dual` vs `Source-Ablation` | `solve_rate`, `net_utility` | Full Eval | `CONFIRMATORY_PRIMARY` | Positive gains with the actual source versus an empty source at transfer, holding the policy, opportunities and prices fixed |
| `Hegel-Dual` vs `D1-Only` | `solve_rate`, `net_utility` | Full Eval | `ENGINEERING_GATE` | Positive gains over learning without Round 2 |
| Descendant $\widehat\pi_2$ minus predecessor $\widehat\pi_1$ | `solve_rate`, `net_utility` | Full Eval, paired checkpoints | `ENGINEERING_GATE` | Positive gains on both metrics |
| `Hegel-Dual` vs frozen P000, `Open-Loop`, nonadaptive Batch, `Masked-Links` (masked recursion), Positive-Only | `solve_rate`, `net_utility` | Full Eval | `ENGINEERING_GATE` | At least 3 points and positive net gain over each arm. Require the group sign gate for solve versus `Open-Loop` at $z=1$ |
| `Hegel-Dual` vs each of the same five arms | `solve_rate` | Matched Eval, combined stress and each stress view | `ENGINEERING_GATE` | At least 3 points on Scope+Corrupt and no decline on Scope or Corrupt separately |
| `Hegel-Dual` vs frozen full policy | `solve_rate` | Matched 90/5/5 mixture and natural Eval separately | `ENGINEERING_GATE` | At most 2 points loss on each panel |
| `Hegel-Dual` vs `Cache-Only` (equality, exact containment, unrestricted incremental reuse), `Local-CEGIS`, CTMR-style bridge/macro search, Trinity-style `Routing`, Dream-RSI-style `Replay` | `solve_rate`, `net_utility` | Full Eval | `ENGINEERING_GATE` | Positive gains over each control, including each cache variant |
| P000 vs `Local-CEGIS` and CTMR-style search | `solve_rate`, useful reuses | Matched Eval and unmodified streams for reuse evidence | `ENGINEERING_GATE` | At least 5 points and the group sign gate against each, with at least three distinct useful reuses across at least two groups including an unmodified stream |
| `Open-Loop` with vs without checked links | Queries, responses, fits, invoices, deployments, `solve_rate`, `net_utility` | K3 Round 2 and cold Eval in every group | `ENGINEERING_GATE` | Exact invariance under the acquisition mask |
| Recursive vs masked acquisition, controlling for both open settings | Round-2 acquisition shift, paid response, `solve_rate` interaction, paired `net_utility` | K3 D2 and Full Eval | `ENGINEERING_GATE` | All 45 dispatch checks per group, at least two independent strictly positive paid chains and mean solve interaction at least 0.01 |
| Paid enlargement vs fixed-old and failed-sham | `solve_rate`, `net_utility`, fresh applications | K2 online U1 and U2 only | `ENGINEERING_GATE` | At least two fresh applications, at least 3 points and positive net gain against each arm |
| Paid enlargement vs enlarged-from-start | `solve_rate`, `net_utility` | K2 online U1 and U2 only | `ENGINEERING_GATE` | Within 2 points, report paired net |
| Paid enlargement vs paid reconstruction, unrestricted memory and direct solving | `solve_rate`, `net_utility`, purchases and invoices | K2 online U1 and U2 only | `ATTRIBUTION_DIAGNOSTIC` | Record acquisition shifts and paired utility separately from unseen deployment |
| Paired arm contrasts by advice view | `solve_rate`, `net_utility` | Matched Eval, Valid, Scope, Corrupt and None separately | `ATTRIBUTION_DIAGNOSTIC` | Report every condition contrast including ties. The stress gates above still apply |
| P000 Valid and Corrupt vs None, Scope repair | Capped work, `solve_rate`, refutations, quarantines, repairs and replay | Locked 40-case panel and full matched panel separately | `ENGINEERING_GATE` | Pass all advice and integrity thresholds on both panels |
| P000 and `Flat-Exact` twin exercises | `UNKNOWN` and separation counts | Dedicated impossible and resolvable rosters, scripted and blinded dispatch separately | `ENGINEERING_GATE` | 10/10 impossible remain `UNKNOWN` and at least 9/10 resolvable separate in each exercise |
| Transport vs trivial, stale or wrong-scope sources, direct proof and source removal | Verified settlement and actual invoice | Each proposed transport on the same target | `ATTRIBUTION_DIAGNOSTIC` | Require genuine source dependence and withhold incremental credit if direct or ablated cost matches or beats transport |
| Statistical-field mask, equal-cost dummy, paid value withholding, forced common decisions, sham, direct and inverse routine decoders | Dispatch, receipts, charges, `solve_rate`, `net_utility` | Paired K3 acquisition and cold Eval | `ATTRIBUTION_DIAGNOSTIC` | Audit information access, balance orientations and charge both decoders |
| Response substitution, paid erasure and offline auditor changes | Checkpoints, traces, `solve_rate`, `net_utility` | K3 paid chains and sealed deployment replay | `ATTRIBUTION_DIAGNOSTIC` | Verify response dependence and unchanged online behavior under offline adjudication |
| Observed vs 99 stratified link permutations | Rank of mean `solve_rate` interaction | K3 acquisition and Full Eval | `ATTRIBUTION_DIAGNOSTIC` | Rank at most 5 with ties against the observed assignment |
| CoreEngine vs independent `Flat-Exact` | Actions, receipts, invalidations, invoices, outcomes, `solve_rate`, `net_utility` | Every matched execution path under identical grammar and budget | `PARITY_IDENTITY` | Exact tie throughout. Any mismatch invalidates the run |

Only the seven `CONFIRMATORY_PRIMARY` rows contribute elementary tests. All other rows stay outside the maximum. Stress, natural streams, individual advice views, progression, the K3 interaction and its permutations add no hypotheses. Per-target transport attribution cannot replace either primary `Source-Ablation` test.

**Engineering signs and independence.** Where the group sign gate applies, require at least 4/5 strict positives on the first five locked groups and at least $\lceil4G/5\rceil$ on the entire panel (5/6, 6/7 or 7/8). The five-group design is engineering only. For confirmatory inference predeclare $G\in\{6,7,8\}$ independent unseen Eval groups per arena. Target eight independently sampled and fitted groups. Six or seven require explicit pre-data justification. Never add groups after a miss.

Freeze the sampling law, conditioning set, sign orientation, tie rules, margins and multiplicity family before outcomes. Verify lineage, sampling and fit independence, including upstream learned inputs. Shared training, generators, tuning or cross-fit feedback may couple signs. A common frozen fit requires an independently justified conditional sign law. Even $12+5G$ distinct classes alone cannot establish independence. Views, questions, seeds, folds, twins, K2 uses and permutations add zero groups. If dependence remains unresolved, hold confirmatory inference and report only descriptive effects and engineering checks.

**Elementary sign tests.** For each primary comparator and metric, test $H_0\colon\Pr(\bar\Delta_g>0)\le1/2$ under independent identically sampled groups. With independent heterogeneous strata require the bound in every stratum and test only that joint null. Use exact unrounded scores. Count one win per strictly positive group difference. Observed ties and losses are non-wins and stay in $G$. With $k$ wins use the inclusive one-sided tail

$$
p_G(k)=2^{-G}\sum_{j=k}^{G}\binom Gj .
$$

Independent symmetric signs without ties give equality. The tail is conservative under the stated bounds. Use no magnitude ranks, mid-$p$, discarded zeros or randomized ties. Report all paired vectors. Sign tests concern direction only. The numerical mean margins remain mandatory.

| Strict positives | Exact inclusive tail | Decimal |
|---|---:|---:|
| 4/5 | $6/32$ | 0.1875 |
| 5/5 | $1/32$ | 0.03125 |
| 5/6 | $7/64$ | 0.109375 |
| 6/6 | $1/64$ | 0.015625 |
| 6/7 | $8/128$ | 0.0625 |
| 7/7 | $1/128$ | 0.0078125 |
| 7/8 | $9/256$ | 0.03515625 |
| 8/8 | $1/256$ | 0.00390625 |

**Multiplicity and joint decision.** Within each arena take the maximum of exactly 14 elementary p-values (7 comparators × 2 metrics). The intersection-union test uses $p_{\rm arena}=\max_{1\le j\le14}p_j$ against the null that at least one required directional advantage is absent. Apply Holm–Bonferroni across the two arena p-values at familywise $0.05$. Sort ascending, placing A-1 first on an exact tie. Require $p_{(1)}\le0.025$ and then $p_{(2)}\le0.05$. Stop at the first failure. Both rejections and all applicable engineering, integrity, attribution, parity, cost and release gates in each arena are necessary for the joint claim. No pooling, error borrowing, post hoc selection or standalone superiority claims.

Two 5/5 results fail the first Holm step, as do two 7/8 results. Two 6/6 results clear both sign thresholds. A 6/7 fails even the second threshold. Report attainable p-values and prospective power under the actual budget before approval. These calculations confer no efficacy or execution authority.

## 5. Required controls and exits in each arena

### 5.1 Visibility, prior and mechanism

Blind Valid, Scope, Corrupt and None, preserving the native question. Valid advice is proved within its advertised scope. Scope has a true nonempty protected core and a certified failure outside it. Each Corrupt case requires its own independently replayed evaluator-held false-prior certificate. None carries the paid null offer. A scope repair proves admissibility, $D_0\Rightarrow G_{\rm guard}$, nonempty core coverage, a strict narrowing witness when claimed and a fresh scoped positive proof. Preserve all legacy cases. Never weaken the root to settle it.

Freeze panel, human vocabulary, compatible bindings, serialization, prices and prior permutation before labels under A-1 §6 and B §6. Cross these views with aligned, `withheld-prior` and `permuted-prior` at identical offer, template, token and total budget rights. Permute concept priorities by a precommitted fixed-point-free shuffle among semantically different compatible interfaces. Reject singleton strata and type-error cues. Keep null advice null. Require positive solve and after-cost effects over both ablations, with condition-wise contrasts disclosed.

**Control execution.** Section 4.2 fixes the full comparator list and status of each comparison. Lock competent strategies before outcomes. Fund unrestricted invariant discovery, IC3/PDR and bounded trace search with replay in A-1, and CSP/SAT propagation, matching, minimized cores and conflict learning in B. Give refit the identical ordered paid pool with multiplicities and the entire collection invoice. Require independent `Flat-Exact` parity on every path.

For the P000 advice checks, lock the first eight bases in each of the first five groups as the 40-case integrity panel. Apply the same rates separately to all $N=\sum_g B_g$ matched bases. Both panels must pass. These case counts do not change the paired scoring weights.

| Engineering exit | Required result |
|---|---|
| Integrity and twins | Scripted and independently blinded end-to-end paid dispatch separately for P000 and Flat-Exact. Identical authorized twin histories and pre-probe actions. Hide pair index, label, completion and intervention. Each exercise requires 10/10 impossible pairs `UNKNOWN` and at least 9/10 resolvable pairs distinguished within budget. |
| Absolute zeros | No leakage, hidden read, future input, false exclusion, unsupported replay, stale authority, guard violation, unverified hard credit, invalid publication, accounting fault or CoreEngine/Flat-Exact mismatch. |
| P000 Valid vs None | At least 10% less capped work with no completion loss. |
| P000 Corrupt | At least 36/40 exact refutations, no false formal refutation, at most 2/40 unnecessary Valid quarantines and at most 2 percentage points solve loss vs None. Also require at least $\lceil0.9N\rceil$ refutations and at most $\lfloor0.05N\rfloor$ unnecessary quarantines overall. |
| P000 Scope | At least 36/40 and $\lceil0.9N\rceil$ overall independently proved core-covered repairs, 100% regression replay, zero silent weakenings. |
| P000 useful transport | At least 5 percentage points solve gain over each of Local-CEGIS and CTMR-style, group signs per §4.2 and at least three distinct useful reuses across two groups including one unmodified stream. |

### 5.2 K2 utility stays separate

Freeze the paid setup, caps and client deadlines before U1 and U2. Require independently verified O1–O5, preservation, real map use and at least two fresh downstream applications. Check U2 against U1 and the whole intervening history. Give the two first uses equal weight, retain misses and log each changed Round-2 purchase, paid response, checked application and invoice. Charge setup once to the online budget. Report `solve_rate` and `net_utility` for the K2 controls in the manifest, including failed-sham (failed O3 with the old carrier retained). Seal all K2 results, settings, proofs, caches and selection decisions. K2 acquisition changes and utility supply zero final Eval groups. K3 must rediscover the transition on its own paid, independent history.

### 5.3 K3 acquisition and cold deployment

Fix group $g$'s D1 history, initial checkpoint, response tape, decision windows, budget $C=C_g$ and unseen set $U_g$ across interventions. Let $D_2^{m,z}$ contain ordered paid questions and responses for recursive or open schedule $m$ with access $z\in\{0,1\}$ to checked negative links at acquisition only. Let $F_C$ include paid transition and learning. Projection $P$ retains deployable parameters only. Start cold with the same frozen background.

$$
\begin{aligned}
Y_g(m,z)&=J_{U_g}(P F_C(D_1,D_2^{m,z})),\\
I_g&=[Y_g(\mathrm{rec},1)-Y_g(\mathrm{open},1)]-
     [Y_g(\mathrm{rec},0)-Y_g(\mathrm{open},0)],\\
\bar I&=\frac1G\sum_g I_g .
\end{aligned}
$$

Use the full matched weights in every cell. Repeat with $J^{\rm net}$ for paired net effects. The engineering threshold and permutation rank use $\bar I$ for `solve_rate`. Require a paid Round-2 acquisition shift and a verified downstream effect on cold unseen deployment.

1. Mask `checked_neg_link` and direct derivatives, retaining proposals, positive links, menu, verifier and prices. Check timing and indirect leakage. Lock open-loop Round 2 before D1. Execute both settings and require identical substantive queries, responses, fitting, itemized invoices, deployment and scores per group. Record `open_loop_invariance_verified`. Failure stops attribution. Under invariance $I_g$ reduces to **one** recursive full-minus-masked contrast.
2. Cross present, absent, stale, wrong-scope and shuffled links with qualifying D1, nonqualifying D1 and failed-transition histories in full, independent Flat-Exact and masked recursion. Verify all $5\cdot3\cdot3=45$ actual dispatches per group, invoices, evaluator calls and returned values. No extension on negative controls. Halt before dispatch on invalid underlying evidence.
3. In at least two independent positive paid chains per arena capture the earliest differing query and index, paid response, first later read, changed checkpoint and paired unseen delta. Independently replay two admissible values and paid erasure through fitting, invalidation, projection and scoring. Require distinct checkpoints and oracle-matching score vectors for the two values and an altered full outcome on erasure. Verify `replay_verified`, `link_dependence_verified`, `numeric_response_dependence_verified` and `downstream_effect_verified`. Balance orientations and charge both routine decoders. Count only strictly positive chains.
4. Strip identities, training archives, evidence, proofs, links, retrieval indexes, caches, solver state and replay access. Start cold from projected parameters and common frozen background. After `phase2_trace_sealed` all-accept, all-reject and mixed auditors must leave the online behavior unchanged.
5. Before outcomes commit seeds for 99 independent uniform draws from the within-stratum permutation group, allowing identity and repeats. Stratify by arena, group, release window, advice view, typed menu, eligibility, guard, cost and D1 history. Move whole exchangeable link blocks, preserving dependencies, multiplicities and missingness. Hold positions, legal visibility and response tapes fixed. Replay paid recursion with open-loop fixed. Recompute $T=\bar I$ with identical weights for every draw. Use descending rank $r=1+\#\{j:T_j\ge T_{\rm obs}\}$ with ties against the policy and report the tail $r/100$. Require $r\le5$, equivalent to strictly beating at least 95 of 99. Without sufficient movable blocks and conditional exchangeability of observed and randomized assignments, hold attribution. The 99 permutations add zero groups and zero confirmatory hypotheses.
6. Apply the manifest's K3 margins, progression and group sign gates separately. A competent direct solver, cache, static policy or same-pool refit that reproduces the gain after costs defeats the stronger RSI claim. Report narrower findings and all nulls.

## 6. Conjunctive progression gates

Every row is a future requirement. Passing one row only makes its evidence available for the next decision. Require separately signed, dated authority scoped to each live action, with frozen bytes, identities, per-use rights, resources, clock, start and finish commitments and sealed incident records. Unknowns keep the corresponding gate closed.

| Order | Evidence required before advancing |
|---|---|
| 0 · Design return | Submit both drafts, signed eight-row A-1 inventory or documented pre-access stop, role feasibility checks with failure subsets, repaired estimand and independent review. Obtain explicit Turn 17 decision and human signature on the successor before activation. No replacement is effective now. |
| 1 · Metadata only | B needs a separate written Tier-2 screen decision, lawful review basis, fixed resource allowlist, field isolation, blinded provenance and cheap capacity plan under B §2. The sole existing A-1 exception remains exactly Turn 16 §4 for the original eight leads in order after field-isolation checks. It supplies no B access, ninth lead or admission. Preserve every failure, quarantine exposures, sign counts and access logs, distinguish measured access from attested zeros. Stop at nomination. |
| 2 · Rights and supply | Require independent, signed constituent-by-constituent legal, privacy, provenance, acquisition, transformation, execution, retention and redistribution clearance. Authenticate native requests/properties and dated parent histories. Require explicit authority for any further access, exact-byte verification and admission. No archive acquisition follows from metadata. Screen capacity before investment. |
| 3 · Allocation before building | Complete §3 in both arenas on actual authorized rosters, with independent conflict-free replay, client quotas, chronology, full protected uses and documented inferential independence. Require reviewed source admission, independent translation plans and separate build authority. Failure stops before backend work, census or solver qualification. No code or pin authority here. |
| 4 · Stage-0 census | Before any neutral search require independently validated translations, trustworthy checker, isolation and scale evidence for the census path, reviewed engine bridge and explicit census authority. Externally bind both manifests, budgets, full denominators, splits, comparators, controls, masks, prior commitments, neutral generators, strategy, code, environment, proof and pricing contracts **before either search**. Obtain independent signed blinded K0 passes in both arenas. No reuse of historical passes. |
| 5 · Synthetic qualification and integrity | Require a separately authorized successor-specific synthetic protocol and engineering preflight for each domain, pinned environment, independent replay, corruptions rejected, failed-prefix reconciliation, isolation, resource enforcement, parity, scope and twin gates. Use fresh authorized fixtures only. If prerequisite checker qualification is needed for row 4, complete it under separate earlier authority. No synthetic result confers real credit. FCC B1 never transfers. |
| 6 · Release review | Verify all preceding evidence, reserved rosters and prospective K2/K3 utility, causal, budget, power and inference contracts. Require independent Tier-1 `P0=0` on each complete component and joint package, resolution of all applicable blocking findings and explicit written Tier-2 `K1_K3_UNLOCK = GO` for the exact hashes, actions and limits. No real K1–K3 trial to earn this decision. |
| 7 · Human budget and actual exits | After explicit GO require separate signed human compute and, where applicable, live LLM budget authorization before dispatch. Bind caps, operator, expiry and stop policy. Continue zero live spend absent specific authority. Only separately authorized real work can establish §§4–5 in both arenas. |

Let $E_a$ be complete signed component clearance through the pre-release gates, including a valid design, lawful sources, verified allocation, fresh blinded K0, engineering, integrity and identification contracts. Let $X_a$ denote every actual formal, inferential, alignment, utility, causal and deployment exit. Then

$$
\begin{aligned}
\mathrm{MayStart}&=\mathrm{Activated}\land E_{A1}\land E_B\land\mathrm{Tier1Clear}
 \land\mathrm{Tier2ExplicitGO}\land\mathrm{HumanBudgetSigned},\\
\mathrm{JointHeadline}_{S1}&=\mathrm{MayStart}\land X_{A1}\land X_B.
\end{aligned}
$$

An adverse finding, missing evidence or revoked authorization on either side holds the joint claim. Stop affected work, preserve failures and request a prospective amendment before reconsideration. No averaging, historical substitution, reset, silent replacement or automatic retry. **Current result is DESIGN_ONLY. No automatic admission, replacement pairing, B1 release, B2 implementation or execution, census, K1–K3 unlock, compute or LLM spend follows.**
