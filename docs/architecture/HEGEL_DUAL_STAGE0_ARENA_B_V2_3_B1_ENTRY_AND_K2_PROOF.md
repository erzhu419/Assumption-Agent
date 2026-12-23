# Hegel-Dual Stage 0 · Arena B v2.3 · K2 freshness, certified clearing cuts and v2.3-B1 entry

**Cycle 35 · Track 35-2 · 23 December 2026 · Prospective engineering and proof record**

```text
ARENA_B_V2_3_B1_ENTRY_AND_K2_PROOF_STATUS = DESIGN_ONLY
TURN15_EVIDENCE = ACCEPT_SCOPED
ARENA_A_V3_DISPOSITION = RETIRE_CONDITIONAL_STOP_AT_7
ARENA_A_NEXT_PATH = A_1_SECOND_EXACT_ARENA_DESIGN_ONLY
ARENA_B_CYCLE34_DISPOSITION = SCALE_QUALIFICATION_STOP
ARENA_B_NEXT_PATH = B_1_VERSIONED_BUDGET_AND_BACKEND_AMENDMENT
B1_SYNTHETIC_QUALIFICATION = ONE_RUN_AFTER_ENTRY_CHECKS
B2_BD_AMENDMENT = APPROVE_DESIGN_ONLY
B2_PREIMPLEMENTATION_AUDIT = GO_READ_ONLY_SOURCE_POPULATION_RIGHTS
B2_CONTROLLER_IMPLEMENTATION = HOLD
ROUND38_RESIDUAL_DISPOSITION = ACCEPT_STOPS_GATE_REUSE_AND_SUCCESSORS
K0_V2_JOINT_VERDICT = HOLD_PERMANENT
ARENA_A_V2_STATUS = K0_OPPORTUNITY_PASS_FROZEN
ARENA_A_V3_RESPONSE_ACQUISITION = HOLD
FCC_SIMULATOR_EXECUTION = HOLD
FCC_REAL_REQUEST_GENERATION = HOLD
CUDF_STREAMING_MANIFEST_SCAN = HOLD
K1_K3_UNLOCK = HOLD
LIVE_LLM_SPEND = ZERO
B1_ENTRY_STATUS = HOLD
B1_AMENDMENT_VERSION = v2.3-B1
K0_OPPORTUNITY_CREDIT = ZERO
```

## 1. Authority, status and entry dependencies

The [Turn 15 ruling](../../workflow/05_handoff/attachments_turn15_cycle34/Hegel_Dual_T15_Independent_Ruling.md) (T15, lines 7–26, 69–108 and 111–132) governs. The header reproduces all Turn 15 status flags. Every procedure below is a future condition. This record supplies a constructive possibility proof and a clearing rule. It supplies no audit finding, executed test, measured throughput or signed entry decision.

| Record | SHA-256 of exact bytes |
|---|---|
| T15 independent ruling | `75332ee70338c126749ead6565e5e69e1de7f553aa4e1446d2683eafab241fe3` |
| [T15 companion checker](../../workflow/05_handoff/attachments_turn15_cycle34/Hegel_Dual_T15_Receipt_Check.py) | `28f930c543eeccee7125d118e0e4cfe9ef374850b3ac9c5d3033683a7a87ec06` |
| [v2.2 regional specification](HEGEL_DUAL_STAGE0_ARENA_B_V2_2_FCC_REGIONAL.md) | `fb8d57c3263c4ba84cb5909506511d2b32eaf505a018bb2d21c931c13170b6af` |
| [v2.3 BD amendment](HEGEL_DUAL_STAGE0_ARENA_B_V2_3_BD_AMENDMENT.md) (BD) | `944d583cdc3988a607643577169190812cb158e804474ebb6cf9602117cb1a85` |
| [Cycle 34 CDCL STOP](../../workflow/stage0_k0_v22/fcc_cdcl_qualification_receipt.json) | `609c5a4f30fd43c4ce3f294a965569ff677fdb28ab64ec0c7e7cb0de356296f7` |
| [Cycle 33 stress STOP](../../workflow/stage0_k0_v22/fcc_synthetic_scale_stress_receipt.json) | `9fa983b9348022508ff96ba76380a3a0b9dd900364003ff4fe5792ffcaa8fd99` |

**Entry graph.** The three incoming edges are conjunctive. An unknown input keeps the gate closed.

~~~text
lawful audit access -> signed, independently reviewed B2 source/population/rights result (A)
§2 chronology and proof + §3 safeguards -> explicit Tier-2 Turn 16 acceptance (B)
frozen successor and external commitments -> signed independent §4 preflight (C)
A AND B AND C AND unused one-shot authorization -> at most one serial synthetic B1 matrix
B1 pass -> synthetic evidence for separate review only
~~~

- **A** requires affirmative evidence that no incurable FCC blocker remains. Apply T15 §4 and BD §§2–4 to the six named sources and necessary static dependencies at `newmanne/SATFC` revision `13d57ca964a0f255550d654e5c567a5953e4791c`. Require the 2,990-ID bijection, 101,868 entries, 2,575,466 bans, 200,827 separately classified references, ordered exclusions, authenticated column projections, 1,407/1,407 positive integer populations in persons, source precedence, numerical semantics and per-use rights findings. Research scope grants no data rights.
- **B** requires review of the actual proposed exposure and role rules as well as the invented witness. An incurable audit failure or inability of the proposed stream to supply two eligible uses **stops the FCC route before spending B1**. Missing allocation evidence cannot count as a positive finding.
- **C** requires independent signatures over the exact identities, build, controls, resource enforcement and evidence in §4. The historical checker's `--repo` path (lines 179–202) allows interpreter differences in its retrospective comparison. This exception confers no successor entry authority.

BD §8.2 still requires all four gates for either real action. They are accepted B1 evidence, complete inputs/rights/isolation, separately authorized and qualified controller with Tier-1 `P0 = P1 = P2 = 0`, and written Tier-2 release naming each action, hashes, scope, inputs and limits. No gate releases another.

## 2. Blocker 1 · When a downstream application can be fresh

### 2.1 What the evaluator actually compares

Write **K** for [`k2_synthetic.py`](../../hegel_dual/stage1/k2_synthetic.py) and **R** for [`arena_b_v21_repacking.py`](../../hegel_dual/stage0/arena_b_v21_repacking.py). K:239–252 constructs synthetic bridges. K:255–287 defines the comparison and constructs its inputs as follows.

~~~python
def _same_application(left, right):
    forms, env = left
    variants, other = right
    if any(getattr(forms[0], field) == getattr(variants[0], field)
           for field in ("client_id", "trajectory_id", "profile_id", "request_id")):
        return True
    return any(b._isomorphic(a, env, z, other, containment=True) or
               b._isomorphic(z, other, a, env, containment=True)
               for a, z in product(forms, variants))


def _audit_targets(bridges, ledger):
    """Classify sealed applications on a separate evaluator invoice.

    Include every prior exposure, even failed or baseline-covered attempts.
    Neither the support nor the comparison result is available to a client.
    """
    seen, results = [], []
    for bridge in bridges:
        q, env = bridge.target, bridge.env_target
        bridge.prepare_support(ledger.charge)
        ledger.charge("verification", detail=f"{q.client_id} classify competing baselines and strictness")
        strict = bridge.primary_credit and not q.branch_path
        core = b._station_support(q, env, ledger.charge)
        ledger.charge("indexing", detail=f"{q.client_id} compare full and minimal supports")
        forms = b._endpoint_forms(q, env)
        if core is not q:
            forms += b._endpoint_forms(core, env)
        current = (forms, env)
        results.append((strict, strict and not any(_same_application(current, prior) for prior in seen)))
        seen.append(current)
    return tuple(results)
~~~

Each `_same_application` argument contains a tuple of forms and the corresponding environment. `prepare_support` minimizes the **source** (R:1322–1342). The object appended here describes the **target**, including its independently minimized support when different (R:981–1030). The synthetic loop does not preload a separate source history or enumerate all mathematically possible cores. It appends each classified exposure regardless of success, strictness or baseline coverage. Regional use must explicitly include all earlier exposed sources and their supports as well. This is a prospective history requirement, with the predicate unchanged.

Let $N(Q)$ contain the original, exact active-neighbor twin collapse and fixed-point dominance reduction, deduplicated independently per endpoint (R:1033–1078, 1256–1263). The last operation drops a choice when another at the station has a strictly smaller forbidden-neighbor set. Recompute $N$ after restriction. Take the union of $N$ over the full root and the applicable certified minimal supports. Keep the full root even on failure. A SAT root has no UNSAT support. An unresolved required comparison or support audit blocks credit.

**Exact criterion.** Write $A\preceq B$ for R:1182–1209 with `containment=True`. With $L_A(u,v)$ the allowed pairs, the search succeeds exactly when there exist

$$
i:S_A\hookrightarrow S_B,\qquad
j_u:D_B(i(u))\hookrightarrow D_A(u),\qquad
(j_u\times j_v)[L_B(i(u),i(v))]\subseteq L_A(u,v)
\quad (u\ne v).
$$

R:1194–1199 chooses distinct stations and a permutation of $|D_B(i(u))|$ surviving choices of $A$ at each. R:1203–1206 preserves every surviving $A$ ban in $B$, exactly the displayed inclusion by contraposition. Recursion exhausts these finite choices. Thus $F(B)\Rightarrow F(A)$ and even feasibility of the image restriction suffices. Necessary tests are $|S_A|\le |S_B|$, $|D_A(u)|\ge|D_B(i(u))|$ and $|L_A(u,v)|\ge |L_B(i(u),i(v))|$ for each proposed image.

With four distinct corresponding identities, certify incomparability by ruling out **both** injections for **every** pair of forms. Mere absence of an induced isomorphism is insufficient. For example, two two-channel stations with one ban embed in equal domains with that ban and one more, despite unequal ban counts. Narrowing can even erase all bans on an edge. A degree, clique or component argument must survive every admissible narrowing and normalization. §2.4 gives a numerical two-region certificate using widths and allowed-pair counts.

### 2.2 Maximal exposure and the 31/31 collapse

In BD §§3.1 and 5, the regional mask allows only UHF and off-air, $T=\{36\}$, $K_{U,36}=|S|$, $Q_{36}=0$, $c_{s,U}=0$ and $c_{s,A}\ge0$. Let $S^+(R)$ be all stations lawfully able to stay with nonempty $D_{s,U,36}$ under the common fixed background. Retain forced exits in the master ledger. Assume the initial master is feasible, has no inherited cuts or displacement constraints and uses the same participation and conditioning rules. Changing any optional exit to a stay weakly improves the primary cost and strictly improves that station's U-first tie. Hence the unique initial relaxed vector stays everywhere possible.

For each $t=1,\ldots,20$ its first packing root is structurally

$$
Q_0(R)=\big(S^+(R),(D_{s,U,36})_{s\in S^+(R)},E|_{S^+(R)},\text{policy, fixed conditions}\big).
$$

Prices and profile names do not change these coordinates. Subsequent masks and cuts select a staying set $T'\subseteq S^+(R)$. R:127–158 validates the active induced bans and retains the surviving domains. On original forms $Q_0(R)|_{T'}\preceq Q_0(R)$ by identity, regardless of the proof-aid marker on an internal restriction. A genuine external subset has the same structural comparison. Thus every later subset and every initial root of trajectories 2–20 is nonfresh from the first exposure, including after an arm failure. The symmetric predicate needs just **one** containment direction. An exposed empty request would embed vacuously in every later root. It cannot be silently removed from history. A changed band or cap would require new authority.

T15 §4, lines 104–106 and checker lines 143–176 use stations 1–5, domains $\{14,15\}$ and equal-channel bans on the triangle 1,2,3 alone. All subsets have newly assigned request, client, trajectory and profile IDs. Identity proves the checker assertions in both argument orders for $5+10+10+5+1=31$ of 31 nonempty subsets. This checker calls `_endpoint_forms` directly, without a minimization run. Its six-station edgeless control has three choices each. Six cannot inject into five, and the five-node originals cannot cover width three. Against the collapsed singleton domains the triangle still cannot map into an edgeless graph with a valid two-coloring. This explains the negative control even across mixed forms.

### 2.3 The support trap and the strict alternative

Suppose a learned support $M$ is a renamed restriction of $Q_0(R_4)$. Then $M\preceq Q_0(R_4)$ on original forms. **If $M$ is recorded, `_same_application` is true.** This includes a comparison to $Q_0(R_1)$ whose form tuple contains $M$. Full against full alone need not match if the rest of $R_1$ has no image. If $M$ was only a setup source, K:272–285 alone does not guarantee it was in `seen`. The regional ledger must include it. Independently, R:1212–1303 checks competing baselines on the source, its core, the full target and same-size target restrictions, renormalizing the latter. An independently available containment hit defeats primary credit even if another proposed map is strict. No exemption for supersets is proposed.

A strict transport instead allows **total, possibly many-to-one** $p_u:D_B(i(u))\to D_A(u)$ satisfying the same allowed-pair inclusion. Any feasible $y$ on $B$ gives $x_u=p_u(y_{i(u)})$ feasible on $A$. A live `T-_C0` denial of $A$ therefore refutes $B$. Noninjectivity alone proves no novelty. Check every original pair, policy and key, connected support of genuinely preserved bans, target coverage, a missing locally allowed source choice or pair on incident stations and the gap again on the mapped minimal core with all target-twin images (R:1110–1169, 1344–1373). Require independence and `STRICT_PROJECTION_TRANSPORT` (R:1375–1401). Rule out `IDENTICAL_QUERY`, `RENAMED_DUPLICATE`, `SYNTACTIC_INCLUSION`, `ELEMENTARY_CONTAINMENT` and `RENAMED_CONTAINMENT` independently of the proposed map.

Bind the candidate before lookup in its own window. Recheck the source LRAT denial, implication, full target exclusion, contexts, evidence ID, both claim versions and revocation dependencies in both engines (R:611–663, 1456–1491, K:472–502). A prior proof aid cannot become a source client by relabeling. Use a genuine source root with its checked denial and support. K:289–302 also bars branches, marked aids and matches to one-deletion aids by **equality** up to renaming across forms. Seal outcomes and invoices before the separate evaluator checks strictness and freshness. K:505–535 additionally requires the successful projection method. Direct solving, a partial denial, an already settled target or an unfinished audit earns no incremental use.

### 2.4 Five whole regions and two first uses after one transition

**Selection and quarantine.** Apply BD:95–107 and 129–135 before any outcomes. Of 483 historically compatible five-subsets, only 378 exclude unresolved `region_08`. Require membership in those 378 and independently verify every pair $S_i\cap S_j=S_i\cap B_j=S_j\cap B_i=\varnothing$, with $B_i$ the outside partners in either ban direction. Retain other boundary crossings. Keep all conflict edges including excluded vertices. Use the first completable five by exact backtracking in `(selection_rank, region_id)` order and return opaque-ID order. $R_1,\ldots,R_5$ denote positions only. No region is nominated here. No search for favorable graph motifs or replacement after selection.

**Duplicate-closure quarantine.** Close dependencies over `region_id`, all 20 profiles and parent runs, seeds, derived requests, duplicate and near-duplicate copies, aliases and shared ancestry **before** splitting. The twenty $Q_0$ copies form one regional class. Keep each class in one role throughout this chronology. No train/Eval crossing, multiple freshness credit or cross-region merge is admissible. A duplicate path joining two proposed regions, even through an excluded alias, blocks the tuple. Geographic isolation by itself does not prove structural isolation. Symmetric containment is a separate pairwise veto, generally nontransitive. It cannot justify ignoring a dependency or pooling arbitrary chains as one opportunity.

**Chronology for the K2 argument.** Precommit an outer block for each region and order by block, trajectory index 1–20, then actual native issue sequence. Require this order at generation and release. Preserve timestamps and all within-parent events. All arms see the same sequence. Setup may see the frozen roster and permitted metadata alone. Use a single append-only exposure ledger across roles and fold boundaries. For every prior release bind identities and aliases, ancestor component, time, full request and environment, policy, all exposed supports and their forms, attempts, failures, baseline hits and settlement. Include every previously available source and every exposed auxiliary graph, with aids ineligible for credit. Internal truth-table rows (including the empty face of O3) are proof calculations and never issued as applications. Keep generator-private proofs inaccessible. Compare against the entire prefix, then append unconditionally. No reset at transition, intervention or fold changes.

| Order | Whole block in this proof | State at first use |
|---|---|---|
| 1 | $R_1$ earlier development exposure | Log the entire block, including unsuccessful requests. |
| 2 | $R_2$ first reserved family | Replay a separate O1–O5 witness. Retain all exposures. |
| 3 | $R_3$ second reserved family | Certify the source $M$ and freeze $u:S_b\to S_{b'}$ before either evaluation block. |
| 4 | $R_4$ held out | Compare its first whole root with blocks 1–3. Finish logging all 20 profiles and every intervening subset. |
| 5 | $R_5$ held out | Compare its first whole root with blocks 1–4, including all of $R_4$. Retain the rest with no new within-region use. |

**Invented native instance.** Give the blocks integer IDs 101–105, 201–207, 301–303, 401–403 and 501–503 respectively. Assume fresh request and client IDs for each issue, distinct parent, trajectory and profile IDs across parents, no external aliases, no crossing bans, empty background and full participation. Use unique station ancestry within each block and no control or training exposure outside the stated prefix. In each parent take equal positive integer exit costs at all stations, for example $100i+t$ cents in block $i$, trajectory $t$. The argument works for any such common cost. The first three graphs are odd cycles $C_5,C_7,C_3$ on channels 14 and 15 with equal channels forbidden on neighboring vertices. Alternation around an odd cycle is impossible. After any single deletion, alternating along the remaining path is a witness. Thus the full root is the unique minimal obstruction in each. Write $M=C_3$ and identify its two channels with colors 0 and 1.

On the fixed membership face of either reserve $H$ use the [v2.1 §5](HEGEL_DUAL_STAGE0_ARENA_B_V2_1.md) transition (R:715–781, 784–879). O1 embeds every sound old unary/binary item and replays earlier evidence. O2 exhibits the full infeasible vector accepted by the old conjunction. O3 conjoins $\neg\bigwedge_{s\in H}x_s$ and restricts a checked deletion assignment to every accepted face. O4 preserves all committed feasible cases, including two distinct singletons. For O5 every predicate misses some bit since $|H|\ge3$. Deleting that bit leaves its input unchanged, forcing acceptance of all ones. Require the axiom-free constructive proof and the arbitrary-Boolean control, which can already express the prohibition. This is separation on the original bits without auxiliaries. For both downstream uses take the same paid arity-two to arity-three update on $M$ with its own live denial. The other reserve supplies an independent witness, with no pooling of credits.

**A paper refutation for the reused source.** In the exact R:219–228 order for $M$, number the two channels at stations 301, 302 and 303 by $(1,2),(3,4),(5,6)$. Clauses 1–3 are the positive pairs and 4–6 their pairwise exclusions. Clauses 7–12 exclude variable pairs $(1,3),(1,5),(2,4),(2,6),(3,5),(4,6)$ in order. Add clause 13, $(-1)$, with hints $[7,8,2,3,12]$. Assuming 1 forces $-3,-5,4,6$, contradicting 12. Add empty clause 14 with hints $[13,1,9,10,2,3,11]$. These force $-1,2,-4,-6,3,5$ and conflict at 11. This gives a concrete original-CNF RUP witness for the implication argument. Only independent native and Lean replay could turn it into a live receipt.

In the triangle and both held-out blocks name the stations $Y,Z,X$ in ascending ID order. Match each source station to its namesake. Write $D=(14,15,16)$, $D'=(14,15,16,17)$, $I=\{(c,c):c\in D\}$ and $J(U)=\{(c,31-c):c\in U\}$. The table specifies **allowed** pairs in the indicated order. Ban their complements within the endpoint domains and take the inverse relations in reverse order. Color strings give $p$ in increasing channel order.

| Root | Domains of $X,Y,Z$ | Colors of $X,Y,Z$ | $L_{XY}$ | $L_{XZ}$ | $L_{YZ}$ |
|---|---|---|---|---|---|
| $W=Q_0(R_4)$ | $D,D,D$ | `001`, `110`, `001` | $I$ | $\{(16,14),(16,15)\}$ | $I$ |
| $V=Q_0(R_5)$ | $D,D',D'$ | `001`, `0011`, `0011` | $\{(14,17)\}$ | $J(D)$ | $J(D')$ |

All bans have channel difference at most two. The only possible wider pairs, $(14,17)$ and $(17,14)$, are allowed wherever in domain. At each station at least one incident relation is a matching covering every choice there. Distinct choices thus have incomparable allowed-neighbor sets and hence incomparable forbidden-neighbor sets. Neither normalization changes either full graph. Each edge is nonempty, so its first listed or least pair witnesses the corresponding deletion. Every allowed pair projects to opposite colors. All six source bans on the three station pairs have forbidden preimages. The preserved graph is connected and covers every station. The locally allowed source pair $(0,1)$ on $XZ$ is missing for $W$, and $(1,0)$ on $XY$ is missing for $V$. The projection is strict on the actual core. Both roots are infeasible by pullback to $M$ and deletion-minimal. Full and minimal forms coincide. The three-station maps cover the whole target and the source has no smaller refutation to hide a cache hit.

**Complete prefix check.**

1. Every earlier cycle form or restriction has width at most two. No nonempty such form embeds into $W$ or $V$, whose minimum width is three. Conversely a three-station image in either longer cycle is a forest and is feasible. A proper cycle restriction is SAT and stays SAT under twin collapse and dominance reduction by replacing choices with no more restrictive ones. Any restriction of a SAT form is SAT. Hence neither infeasible lift embeds into such an image. Fewer than three stations also fail by size.
2. If $W\preceq M$, both unequal pairs of $M$ must lift on every edge. On $XZ$ the two lifted pairs must use distinct $X$ channels by injectivity. Both allowed pairs of $W$ there use channel 16 at $X$, a contradiction. For $V\preceq M$, the two distinct allowed pairs would have to inject into the single $XY$ pair, also impossible.
3. **Between the two held-out regions**, $W\not\preceq V$ since width three cannot cover width four. For $V\preceq W$ the station map would be bijective. The image of $XY$ would need at least $\min(3,2,3)=2$ allowed pairs pulled back into a set of size one. This proves the reverse rejection under every renaming.
4. Under §3 each initial all-stay candidate in this example yields exactly the full minimal support cut. At the opening price and initial cost solve the unique next optimum exits just the greatest ID. Deletion is feasible. Below the common cost no exit is affordable, so the same all-stay obstruction ends that tick after a newly certified cut. Thus all externally issued roots in all 20 profiles are full roots or one-deletions. For the five blocks the released SAT remainders are paths on four and six stations and pairs of widths two, three and four respectively. There are no empty or singleton releases. The five released full graphs differ by size or widths and so do the five SAT remainders. No full graph equals a remainder since their feasibility differs. These comparisons rule out exact renamed duplicates across blocks. The separate ancestry and near-duplicate audit remains mandatory.
5. Every earlier proper $R_4$ request or one-deletion aid has two stations of width at most three, even after normalization. It cannot inject into $V$, which has only one station that narrow. The reverse fails by station count. This covers the entire intervening block, even failed arm attempts. Any additional earlier exposure in a real ledger must be tested anew.

Consequently `_same_application(current, prior) == False` in both argument orders at both first releases against their complete preceding histories in this example. Each is a possible new strict exclusion using the same transition. Equal IDs, earlier disclosed copies, an unavailable physical translation or a failed live check would defeat that conclusion. This construction requires no weakening of containment. It proves neither the presence of these relations in FCC inputs nor an executed Lean certificate, a runtime bound or a utility gain.

### 2.5 Allocation limits and unchanged gates

The proof allocates **two K2 first uses**, at most one per regional block. Preserve [v2.2 §§2, 6](HEGEL_DUAL_STAGE0_ARENA_B_V2_2_FCC_REGIONAL.md) and the [Stage 1 protocol §3](HEGEL_DUAL_STAGE1_K1_K3_SYNTHETIC_PROTOCOL_V1.md). A later independent blinded census must prove a simultaneous allocation and return only aggregate eligibility.

- Require five leave-one-region-out folds $F_i$ with $R_i$ withheld in $F_i$, and disjoint Cal, D1, D2, nested tuning, corruption generation, Eval and reserved lineages. Withhold future blocks and never rotate a duplicate class into training to fill an Eval shortfall. The table proves only chronological K2 capacity. Five admissible fitted folds remain unproved. Five indivisible classes alone cannot fill even three separate development roles, two reserves and two downstream roles if each requires a distinct class ($7>5$). Require separately authorized disjoint capacity for additional roles or stop. No division of a regional class by seed, role relabeling or implicit change of estimand is allowed.
- Keep **10/3/2/1**. Require at least ten distinct qualifying nonidentity cross-client negative opportunities across at least three regions, including two unmodified opportunities. One binary indicator requires O1–O5 in two distinct reserved regions. Count canonical support pairs and novel settlements once. K0 opportunities and K2 fresh applications have separate tests. The example supplies no K0 count.
- Require at least 40 matched bases, at least eight per region, each under isolated blinded Valid, Scope, Corrupt and None with independent evaluator-held false-prior certificates. Outside those bases require at least ten unmodified natural streams, two ten-pair twin rosters, disjoint reserves and fresh utility clients. The 100 parent slots yield at most five independent regional classes. For scripted and blinded paid dispatch separately require identical authorized histories and pre-probe actions, 10/10 impossible twins UNKNOWN, at least 9/10 resolvable pairs distinguished in budget and zero parity, access, stale-use, false-exclusion or replay violations.
- Keep all failures and zero groups. Require at least two paid fresh uses, at least three percentage points of B solve gain over fixed and sham, positive paired net gains and within two points of enlarged-from-start under matched budgets. Retain unrestricted conflict learning, exact containment caching, Local-CEGIS, CTMR-style, paid dummy probes, Flat-Exact, tuned Flat-Strong, direct proof-first and the full V1 and K3 gates including two independent paid causal chains. No retrospective cheapest route. If caching or competitive static solving explains the gain, the stronger RSI claim stops.

## 3. Blocker 2 · Certified support cuts for the external reference controller

### 3.1 Why full-vector separation fails

In the pressure case of T15:108, each of $n$ stations can stay only on UHF channel 14 or choose off-air. The only ban is $((1,14),(2,14))$. Exit costs are $c_1=c_2=2$ cents and $c_3=\cdots=c_n=1$ cent. With no optional clique strengthening, price 2 admits an exit by station 2, preferred over 1 by the U-first tie. At price 1 the first two exits are masked out, equality keeps all other exits affordable, and the relaxed master has exactly $2^{n-2}$ vectors. Each is infeasible. An exclusion on all $n$ chosen literals forbids just one vector. Certifying infeasibility by that policy alone therefore needs 256 rows at $n=10$ and $2^{68}$ at $n=70$.

### 3.2 Deterministic separation policy

This prospective rule exercises the shorter-row provision of BD §6.2, replacing its full-vector default for the external reference stream. Retain the full-vector control in §3.4. Apply BD §§5–6 verbatim elsewhere.

1. **Freeze the solve.** Bind $\gamma$ to parent, phase, tick or pivot, profile, prices, masks, policy, target $\tau$, fixed background, conditions, domains and bans. Start each solve with no inherited rows. Retain target monotonicity, no optional clique strengthening. Use CPLEX-free SCIP 9.2.0 only for the MIP, one thread throughout including LP, seed zero, fixed node/branch order, no permutations, heuristics, presolve, restarts, internal separators, concurrent search, solution pool or unchecked transforms. Pin and verify build, LP stack, parameters, proof writer and separate checker. Sort rows by family and integer keys, columns by integer `FacID` then option rank, target and channel.
2. **Certify the relaxed optimum.** Minimize exact integer $J$ with loss coefficients for initial clearing and pivots, posted outlay for the clock. Fix its optimum by equality. In ascending integer `FacID` order separately minimize and fix each rank $U,H,L,A=0,1,2,3$. Independently reconstruct rows, require distance to integers at most $10^{-9}$ then exact substitution, optimal status and zero gap. Check the matching lower bound for each stage using rational dual multipliers or a complete binary branch tree. For infeasibility require exact Farkas contradiction or a fully fixed violated row at every necessary leaf. Only primary infeasibility with all cuts justified gives `INFEASIBLE_CERTIFIED`. A failed tie stage after an optimum is an error.
3. **Separate the unique vector.** Capture the complete candidate root in issue order before encoding. Preserve the option vector, context and coordinate digests. For $S_{\rm stay}=\{s:x_{s,U}=1\}$ decide $(S_{\rm stay},D_{\cdot,U,\tau},E|_{S_{\rm stay}})$ with the external deterministic certifier. Search by minimum remaining domain, integer ID ties, ascending channels, full incident propagation and exhaustive backtracking. Invert the CNF table and check every domain, at-least-one clause, pairwise at-most-one clause and active ban both ways. A complete native Lean-checked SAT witness plus the exact master optimum gives `OPTIMAL_CERTIFIED`. A feasible restriction cannot settle a root.
4. **Minimize a denial.** Start $H=S_{\rm stay}$. Visit its original IDs once in strictly ascending integer order. For each $s$, probe $H\setminus\{s\}$ with the same fixed semantics. For SAT retain $s$ and its checked assignment. For UNSAT propose deleting $s$ and continue on the smaller set. On any indeterminate probe stop. Take $M$ to be the resulting set. For immutable background $B$ outside the optional literals test $B\cup H$ throughout, retain $B$ in the theorem and state minimality relative to $B$. A refuted background requires its own certified contextual contradiction.
5. **Verify before publishing any cut.** Require independent Lean 4.35.0 replay of positive-hint LRAT on the exact original CNF of $M$ (with $B$ when present), semantic embedding, `projection_exact`, `root_restricts_to_support` and `root_unsat` with §4 trust checks. If $M$ is the whole root, prove the identity restriction directly. The Cycle 34 checker (§4.1, C:362–367) accepts only proper supports and cannot certify this case unchanged. A deletion may remain provisional in private scratch work until this proof. Each proposed UNSAT remainder contains $M$, so check its restriction to $M$ explicitly to certify every such decision in the same batch. Reject the whole chain on any gap. For each retained $s$, restrict its earlier SAT witness to $M\setminus\{s\}$ and independently replay all obligations. Every proper subset lies inside a feasible one-deletion. This proves inclusion-minimality without a minimum-cardinality claim. The fixed ID scan is specific to clearing. R:715–781 uses canonical graph order for study obstructions.
6. **Append exactly one certified row.** At fixed target, with all conditions invariant over the covered vectors, use
   $$
   \boxed{\displaystyle\sum_{s\in M} x_{s,U}\le |M|-1.}
   $$
   For enabled multiband fixtures minimize over selected transmitting literals $(s,o_s^\star)$. The target-conditional row is $\sum_{s\in M}x_{s,o_s^\star}+y_\tau\le |M|$. Include any further necessary Boolean condition literals in the left side and increase the right side by their number. Require proof that agreement on all row literals forces the same refuted restriction. A channel-specific denial cannot exclude a whole band with a surviving alternative. No unbound condition, stale cut or branch-only proof is admissible.
7. Verify exclusion of the current candidate, append the row and evidence digest, discard temporary objective and rank equalities and restart optimization at the primary stage within the same budget. Duplicate vectors, duplicate ineffective cuts or missing progress stop the tick. No heuristic row, uncertified fallback, full-vector retry after a failed support check or row transfer across ticks, targets, parents or counterfactuals.

**Soundness and coverage.** A feasible extension violating the row would select every station in $M$ with unchanged domains and all induced bans. Restricting its assignment would solve the verified contradiction. Thus no feasible schedule is removed. Conversely every binary vector containing $M$ violates the row. This covers all $2^{n-|M|}$ unrestricted completions at once, intersected with the actual master masks. In the pressure case neither 1 nor 2 can be deleted and all others can. The one row $x_{1,U}+x_{2,U}\le1$ contradicts their two forced stays at price 1. **One cut replaces $2^{68}$ cuts at 70 stations**, followed by a checked master infeasibility decision. At price 2 the row must be proved independently.

All feasible schedules survive every iteration. Therefore the first certified packable optimum is also the lexicographically least optimum of the full problem, and a certified empty relaxation proves infeasibility. Strict progress gives finite termination without resource limits (at most $2^n$ rejected regional vectors or $4^n$ general vectors). Many incomparable obstructions may still be exponential. The coverage result gives no general polynomial or throughput guarantee.

### 3.3 Whole-tick limits and failure policy

These are **proposed controller limits** for review under BD §6.4. Freeze them externally before qualification. They grant no B1 or arm allowance.

| Scope | Master rounds / accepted cuts | Unit events | Aggregate proof bytes | Wall | Aggregate memory |
|---|---:|---:|---:|---:|---:|
| Each initial solve, each diagnostic pivot, each retained clock tick | 128 / 127 | 5,000,000 | 268,435,456 | 600 s | 8 GiB |
| One complete parent including every subsolve | 4,096 / 4,095 | 100,000,000 | 4,294,967,296 | 10,200 s | 8 GiB |

One round includes primary and all successive ties, separation and verification. Reserve a terminal solve within the 128 rounds. Precharge one unit per model build, row or column registration, optimization dispatch, MIP node, LP iteration, rank fixing, cut proposal and insertion, exact row check, dual term, branch split and leaf check, native search node, channel trial, propagated removal, deletion probe, witness replay and serialization record. Include every applicable §4 solver, proof-pass and canonical event at its unit price, counting a given underlying event once per ledger. Count all raw and converted master and packing proof bytes. Externally freeze the implementation-level hook table, rejecting gaps. Include startup, all attempts, model reconstruction, proof construction, independent replay, serialization and termination. Enforce continuous aggregate memory and independent monotonic watchdogs as in §4. Each child draws simultaneously against its scope and every ancestor.

Preserve the unamended native-root envelope of BD §§6.4 and 8.1 across all attempts, including support probes, with 10,000 inclusive debits, 60 s end to end, 30 s per Lean call clipped to the remaining time, 8 GiB and the existing canon bounds. Charge repeated occurrences of the same original obligation in a solve to its existing ledger. No child resets any outer balance. On the first excess, timeout, unverifiable result, missing certificate, nonzero gap, incomplete tie, trace loss or failure of isolation, record **`UNKNOWN -> STOP_TICK`**, zero clearing credit. Stop the parent, retain the failed position and sealed diagnostics, and prohibit advancement, settlement at an earlier tick, payment, retries or replacement. Apply the corresponding stop to initial and pivot failures.

Preserve BD §§5.3–5.4. Initial cost clearing precedes the descending clock. Keep first occurrences of $\lceil(100-k)P_0/100\rceil$ for $k=0,\ldots,100$, opening at maximum lawful move cost. Withdrawals are irreversible. Only certified infeasibility after a certified feasible tick settles its predecessor. A feasible final tick settles itself. An opening inconsistent with initial feasibility is an error. VCG stay counterfactuals remain isolated diagnostics, with no finite pivot on certified counterfactual infeasibility.

### 3.4 Mandatory prospective conformance

- **Retain BD §7 in full.** For $n=4,6,8,10$ independently enumerate all $4^n$ tuples (256, 4,096, 65,536, 1,048,576) including rejects and every allowed native channel product, for each initial solve, stay counterfactual and clock tick. Use its exact Lazy tie, Regional mask, Low band, Unequal bids, Volume, Capacity, Necessary seller, Packing infeasible, Master infeasible and Zero objective cases. No shared solver, feasibility code, privileged support or pruning. Check feasible sets, primary ties, all prefix optima, assignments, pivot payments, clock chronology and terminal decisions. Check every cut against all feasible tuples and the rejected candidate. Retain the separate **full-vector-only** Lazy tie initial solve and require the same terminal result. Require the pair cut where applicable. Channel 15 at station 2 must defeat a recycled pair cut. Retain row permutations and all stale target, condition, ban, primal, rounding, prefix, gap, dual, branch, infeasibility, timeout and solver-error negatives.
- **Two-station pressure.** At $n=10,20,70$ use §3.1 exactly. Require the price-2 optimum to move only station 2 at cost 2, then one newly proved pair cut and certified failure at price 1, settling at 2. Check the respective full-vector counts of 256, 262,144 and $2^{68}$ by free-bit counting, independently enumerating small cases. Never require materializing $2^{68}$ rows. Verify the cut, core, both deletion witnesses and exact infeasibility proof at every size.
- **Overlap pressure.** At each size keep the same channel and add all pair bans within each of $\{1,2,3\}$ and $\{3,4,5\}$, with no other bans. At price 1 with all exits costing one, ascending deletion first leaves $\{4,5\}$. Staying 3 permits no other clique vertex, while exiting 3 permits one from each remaining pair. Require the least optimum to keep 1 and 4 and every outsider, exit 2,3,5 and pay 3. Repeat with station 3 forced to stay, requiring exits 1,2,4,5, then with 3 and 4 forced, requiring certified infeasibility. Independently exhaust the 32 choices on the union and factor the unconstrained outsiders. Reject a crossed context, missing overlap ban, false deletion witness, forged LRAT and each budget overrun.

Pass only on 100% agreement, complete deterministic replay, zero false credit and independent review. An unresolved positive case stops progression. No scale inference follows from the tiny controls or from B1.

### 3.5 Generator-to-arm memory firewall

Give each parent a new isolated process tree, immutable input view, private storage, empty state and no arm, network or shared-cache handles. Only the generation custodian can see the signed master, station linkage, masks, prices, valuations, seeds, solver state, supports, cuts, proofs, assignments, outcomes, timings and audit files. Seal these for independent audit. Destroy working state at parent end. No support, LRAT or derivative index enters any arm cache, training set, prior, feature, hint, retrieval path or `T-_C0` store.

A one-way custodian releases only allowlisted chronological native requests captured **before** conversion, with opaque handles, complete active coordinates, domains, bans, required policy, target and conditions, identically to all arms. Keep native timestamps and ancestry for reconciliation, suppress answer-bearing timing and identifiers. No internal deletion, encoding, branch or diagnostic pivot creates an extra client. Preserve repeats and failures. There is no return path from an arm to clearing.

For fixed released bytes and arm randomness, induction on releases makes arm state a function only of its initial state, those bytes and its own paid observations. Changing a private proof while keeping that stream fixed cannot change memory. The stream itself can reflect prior clearing decisions. This is a boundary on artifact transfer, with no claim of statistical independence from the stream. Test with hidden canaries, substituted private witnesses, denied file/descriptor reads and byte-identical release and arm traces. Require every arm denial to have its own paid live provenance.

## 4. Versioned synthetic qualification entry contract · v2.3-B1

### 4.1 Scope, historical boundary and fixed sequence

This is an **append-only synthetic exception** to v2.2 §5 and BD §§8.1–8.2 under T15 §3. Replace the synthetic backend, enforcement and ceilings for this one successor only. Retain all substantive proof, tariff, chronology, blinding, comparator and release obligations. A future passing receipt may be submitted for the B1 limb of §8.2 under this version only. It cannot pass the historical 10,000-event gate, amend real-study budgets, validate controller throughput or confer K0, novelty, admission or production credit.

Cycle 33 `SAT_ONLY_PASS_UNSAT_FAIL` remains a STOP with 7/7 SAT in both modes and 6/11 replay, 5/11 blind UNSAT. Cycle 34 `SCALE_QUALIFICATION_STOP` remains a STOP with 7/7 and 6/11 in each mode. The checker (117–140, 190–201) separates ten exhausted clique paths from twelve successful one-action denials. Five embeddings share one 207-variable, 6,210-clause support problem. Their short failed prefixes establish neither completed proof size nor timing. The changed backend and ceiling test joint feasibility only.

Write **C** for [`arena_b_v22_cdcl_qualification.py`](../../hegel_dual/stage0/arena_b_v22_cdcl_qualification.py), **S** for [`arena_b_v22_scale_stress.py`](../../hegel_dual/stage0/arena_b_v22_scale_stress.py) and **L** for [`lean435_verifier.py`](../../hegel_dual/adapters/lean435_verifier.py). Freeze the exact S:68–87 matrix, semantic SHA-256 `549b4114f9dc9dc9015d4634d80117154879ce9651cc8e6a40668d337e2a9a39` (C:1065–1077).

~~~text
sat14, path4, sat14_low, sat24, sat32, sat47, sat61, sat70,
clique14_low, clique14, clique32, clique61, clique70,
path6, path8, path9, path12, path12_high
~~~

Preserve C:876–879 and 1161–1185. One serial worker, cold **replay then blind** per cell, 36 independent paths. Replay receives the known support or supplied full assignment. Blind receives only the current native root/environment, fixed public limits and eligible prior verified class digests. Strip fixture labels and answer-bearing identity fields through a committed reversible opaque binding outside the worker. Bind output back to the original root. No planted support, replay assignment, outcome, future cases or learned clauses. No matrix development subset, warm-up, result cache, phase substitution, portfolio or second attempt.

Preserve the graph-only discovery order, paid unsuccessful candidates, greedy trials, neighborhood checks, full fallback, minimization, final one-deletion witnesses and exact blind classification in C:260–348, 382–425. Rebuild and authenticate each CNF against R:219–271. A support denial must be for the actual inherited instance. Replay the entire root with every remaining domain and ban, including boundary bans (S:393–453). SAT requires a checked full native assignment, inverse and forward translation and kernel witness. A search status has no evidentiary force.

### 4.2 One preselected backend and proof language

Select **one standalone C++17 single-threaded two-watch 1-UIP CDCL solver with direct RUP LRAT emission**, designated `b1_cdcl_lrat`. Use this same binary for every CDCL call in discovery, minimization and production. No solver library fallback. This is a build specification. The host has the compiler and verifier tools in §4.5. Solver source, executable and timing evidence remain outstanding. Before preflight freeze the source tree, build directory, driver, compiler components, headers, libraries, target, linker, recipe and environment, reproduce the ELF byte for byte and externally commit both source and ELF SHA-256. The complete compiler invocation is

~~~text
/usr/bin/g++ -O2 -std=c++17 -fno-fast-math -fno-exceptions -DNDEBUG b1_cdcl_lrat.cpp -o b1_cdcl_lrat
~~~

Use checked integer arithmetic and explicit runtime validation even with `NDEBUG`. Use one thread with no helpers, randomness, address-dependent hashing or timing-based choices. Initialize activity to original literal occurrence counts. At each conflict bump each distinct variable in the analyzed clauses once by $2^{16}$, then after each 256th conflict halve all scores rounding down. Use unsigned 64-bit scores, maximum activity first, lowest variable ID on ties, positive phase, no phase saving, restarts or deletions. This fixes an integer VSIDS-style activity policy. Bind all policy constants before outcomes.

Keep original variable and clause order. Install watches on the first two literals, process units by clause ID and the trail FIFO, visit watchers in stable insertion order and move to the first nonfalse remaining literal. Resolve in reverse trail order on needed current-level pivots until the first unique implication point, discharging root implications by their reasons. At level zero resolve to empty. Order the learned literals by descending level then increasing absolute ID. Backjump to the highest remaining nonasserting level (zero for a unit) and propagate the asserting literal. Preserve immutable clause IDs separately from private watch permutations. No preprocessing, inprocessing, clause strengthening, extension variables, internal deletion or assumption-based unconditional denial.

**Proof invariant.** As in C:174–211, record the conflict then each resolution reason. Negating the final resolvent makes its literals false. In reverse resolution order the nonpivot literals of each reason are already false, so it forces its pivot, restoring falsity of the previous resolvent. Finally the conflict clause is false. Emit the reversed chain as ordered positive hints. Independently check this invariant step by step on the original authenticated proof CNF, including prior justified additions only (R:339–365). Reject any nonunit intermediate hint, satisfied hint, nonconflicting final hint, repeated variable within a clause, invalid literal, zero or forward reference. For $m$ inputs use consecutive IDs $m+1,m+2,\ldots$, nonempty hint lists and precisely one final empty clause. Reject RAT, deletions, renumbering, unsupported transformations, extra records, partial streams and altered conversions. No proof-mode assumptions. Retain all charges on interrupted or discarded emissions.

### 4.3 Canonical transport and proof accounting

Only stdin and stdout carry protocol data. Use binary frames `u32be(length) || u8(kind) || payload`, length including kind, $1\ldots 2^{26}$ bytes. Read exactly the stated size. No BOM, padding, text delimiters, unknown kinds, implicit defaults, duplicate fields, truncated frames or trailing bytes. Stderr is sealed diagnostics only. Use big-endian unsigned integers, signed two's-complement literals and raw 32-byte SHA-256 values. Version and freeze the following grammar with byte vectors. All array counts and clause IDs are unsigned 32-bit.

| Kind | Unique payload and order |
|---|---|
| 1 · request | Once per clean solver exec. ASCII `B1V1`, CNF digest, `u8` phase, `u8` proof flag (0 or 1), `u64` next event ordinal after dispatch, remaining events, conflicts, bytes and absolute monotonic deadline in ns (each `u64`), then variable and clause counts, each original clause as count plus ordered `i32` literals, then assumption count and ordered `i32` literals. Hash the count-prefixed CNF fields. Reject zero/out-of-range literals. The adapter separately binds the native identity, phase and original coordinate table. |
| 2 · journal | Ordered contiguous sequence of `u64` first ordinal, `u32` count and that many fixed entries `(u8 phase, u8 operation, u8 pass, u64 proof-byte increment)`. One-based phase and operation codes follow C:33–43, pass 0 for nonproof. No gaps, rewrites or counter overflow. The controller journals its own events using the same encoding. |
| 3 · raw proof | In order, one action per frame. Concatenate `u32 id`, `u32 k`, `i32[k] literals`, `u32 h`, `u32[h] hints`, exactly $12+4k+4h$ bytes. This packed payload is also the canonical in-memory binary record. |
| 4 · terminal | Exactly once on normal completion. `u8` result (1 SAT, 2 UNSAT, 3 refused, 4 invalid), `u64` last paid ordinal, `u8` refused operation, `u8` pass, `u64` attempted proof bytes, `u8` limit bitmask (bits 0–3 for events, conflicts, bytes and time). Set these four fields to zero unless refused. Append `u32` count and that many `i32` signed assignment literals in increasing absolute variable order (all variables for SAT, zero entries otherwise). Require EOF and exit code 0 for SAT or UNSAT, 3 for refusal and 4 for invalid input. A killed worker needs separate external interruption evidence. |

Precharge **every materialization** in the following order per action. Complete passes 1 and 2 as each clause is emitted. Buffer the sealed raw frames and begin adapter conversion only after the solver closes the stream. Pass 1 is the packed in-memory record. Pass 2 is the raw stdout emission, including the five framing bytes per proof record. Pass 3 is the normalized in-memory action sequence in the adapter, each record in the same packed encoding. Pass 4 is the exact dense Lean action array. Pass 5 charges the final mapped `lratProof` action array even when produced by kernel reduction. For passes 4–5 use UTF-8 of R:460–500, `#[`, comma-space separated actions and `]`, no terminal LF. Write `.addRup id #[lits] #[hints]` or `.addEmpty id #[hints]`, decimal integers with minimal digits, ASCII minus only for negative literals, identical comma-space separators within arrays. On pass 5 replace magnitude $v$ by $2^{64}(v-1)+1$ with sign preserved. This is the checked Lean relabeling of both CNF and proof with assignment pullback, preserving IDs and hints. The solver uses the unchanged dense CNF.

For each pass prepay one `proof_record` per action including empty, one `proof_literal` per emitted literal and one `proof_hint` per hint ID. Charge fixed fields, frame overhead, record separators and clause-ID digits to the record. Include array punctuation, assigning the opening boundary to the first record, closing boundary to the last and each record separator to the following record. Attribute decimal digits and signs or binary words to each item, with inter-item separators charged to the following item. Compute lengths by checked integer arithmetic. Precharge the record, literals in order, then hints in order before writing the complete frame. Journal frames may never interrupt a raw frame. Debit bytes and events together. For a kernel-created array preauthorize all exact output units before launch. Keep prefix charges on failure. A new copy, re-encoding or conversion is another charged pass, forbidden unless precommitted. Hash existing buffers in place and retain exact artifacts with raw, normalized, dense and mapped digests. No free reconstruction pass, host-object-size estimate or compression discount.

### 4.4 Monotone budget, independent reconciliation and trust

| Resource per original root per mode | First binding rule |
|---|---|
| 10,000,000 cumulative unit events | Inclusive. Refuse 10,000,001 before execution. |
| 100,000 conflicts | Inclusive subcounter of the same events. Refuse conflict 100,001 without spending an event. |
| 32 MiB = 33,554,432 bytes | Sum all proof representations and conversions across calls. Refuse the first part that would exceed the balance before emitting it. |
| 8 GiB = 8,589,934,592 bytes | Hard aggregate process-tree cgroup limit throughout, zero swap. |
| 60 s entire path | Start before process launch and parsing. Require completion strictly before the monotonic deadline, including checking, serialization and teardown. |
| 30 s per Lean call | Deadline $\min(t_{\rm launch}+30\,{\rm s},t_0+60\,{\rm s})$, including cold import checks under the enclosing verification window. No launch with zero time left. |
| Canonical search | At most 4,096 live alternatives, 4,096 visited nodes and depth 128. Refuse before the first excess push. |

One controller owns a serial ledger over `setup, discovery, minimization, canon, emit, lean`. Retain every BD §8.1 item 4 unit charge and the C:33–88 operation schedule. Charge each actual `fallback`, `storage`, `validation`, `graph`, `candidate`, `probe`, `greedy`, `trial`, `neighborhoods`, `minimize`, `deletion`, `witness_check`, `classification`, `translate` and `verification` dispatch, including adapter checks, lookups, failed attempts and repeats. Original clause installation is inside paid translation and wall time. No simulated DPLL charges.

| Additional unit hooks | Charge before the action |
|---|---|
| `solver_dispatch`, `assumption`, `decision`, `propagation` | Each solver call before launch, each assumption insertion, each decision and each implied literal including root units and asserting literals. No double counting decisions as implications. |
| `conflict`, `learned_clause`, `backjump`, `restart`, `internal_deletion` | Each occurrence, including empty learning, every backtrack or jump regardless of distance and every repeat. Disabled operations must have zero occurrences. |
| `proof_record`, `proof_literal`, `proof_hint` | Each output unit on every §4.3 pass. |
| `refinement_pass`, `canonical_node`, `pruning_witness_proposed`, `pruning_witness_checked` | Each refinement, individualization or search node once, each proposed and each checked pruning witness separately. |

For each subcall give the sole active writer exactly the controller's residual vector. In a nonbypassable, independently reviewed hook, check the live watchdog, time, event, conflict, byte and applicable canon balances **before** mutation. Journal and decrement atomically before the operation. Publish each solver precharge to the controller pipe before acting, with count one for online entries. Never grant speculative batches. A paid event interrupted in progress stays paid. The controller mirrors and checks the stream independently and drains it on termination. A refusal records the proposed next operation, phase, pass, attempted sizes, balances, first binding cause and any simultaneous limits outside the paid prefix. Allow only diagnostic sealing after refusal. Any inconsistency, missing precharge or uncertain interrupted prefix fails closed.

Save the exact ordered first $\min(10\,000,N)$ paid events with counts, digest and phase boundaries, plus event 10,001 and its phase and acceptance or refusal when reached. Explicitly record `END` or the actual earlier stop if unavailable. Continue on the **same** live path at 10,000, with no restart, extra call or reset. The prefix is diagnostic under the successor tariff.

Replace all legacy cap dependencies together, including C:63–88, 742–815, 882–970, 1068–1092 and 1130–1185. Independently reconstruct each deterministic operation and refused frontier from the bound inputs and witnesses, including failed prefixes. Match ordinals, phase counters, proof sizes, digests, solver events, actual launches, monotonic clocks, deadlines, exit statuses, stop phase and terminal reason. Reconcile byte-for-byte with the controller journal. For each failed path, including a trace gap or incomplete comparison, record `UNKNOWN`, zero hard credit and no history insertion. Preserve a failure before kernel launch with no kernel result. Never invent a launch or complete a failed prefix by a second search. Any in-path checking or conversion is paid. A later sealed evidence audit cannot complete a path, supply a missing answer or enlarge a budget.

Check canonical code and minimum label tie against R:915–950. C:428–599 requires incidence-preserving bijections fixing the prefix or proved lexicographic bounds for every pruned subtree. Equal color or degree alone never suffices. Only a completely compared, independently verified in-budget blind UNSAT path may update the sequential set of canonical class digests once. Recompute membership and prior-set cardinality before insertion, verify all deletion witnesses and reconcile history before the next blind path. No insertion from replay, SAT, failed or incomplete classification. Keep this verified-only B1 index distinct from the all-exposures K2 ledger.

Use fresh `bwrap` isolation, Lean 4.35.0 `-j1`, immutable closures, evaluator-owned source and pure kernel reduction. Bind exact source bytes including ordered `#print axioms` lines. Under S:295–306, 444–453 and C:852–873 require exactly `[Classical.choice, Quot.sound, propext]` for each of `Std.Tactic.BVDecide.LRAT.check_sound`, `cnf_unsat`, `semantic_to_cnf`, `repacking_unsat`, `support_unsat` and `root_unsat`. Require `[]` per `projection_exact`, `root_restricts_to_support`, SAT witness and helpers, and O5 `binary`, `unary`, `conjunction`. Preserve R:520–529 dependency ceilings for other bridge declarations. Reject missing or extra diagnostics, changed imports, `sorryAx`, `native_decide`, `Lean.ofReduceBool`, `Lean.trustCompiler` and generated or user axioms. A generic axiom-union check is insufficient.

### 4.5 Mandatory Round 38 remediation

Apply [Round 38](../../workflow/05_handoff/cycle34_prompts/05_round38_tier1_readonly_audit_report.md), especially lines 508–565, and T15:115–130. These are successor requirements. Historical signatures and the Cycle 34 absence of a complete ex-ante interpreter commitment stand.

**R38-P1-01.** An independent launcher must compare actual bytes with an externally signed, timestamped manifest **before any qualification work**. A manifest generated from the machine being evaluated at run time cannot set the expected values. The following pins bind this host and the required FCC closures (L:26–33, R:368–402).

| Artifact | Required SHA-256 |
|---|---|
| `/usr/bin/python3` 3.10.12 | `badbe6a9bedb0a7c3ac0effa50119a7b55c20437fb921c67f871052f5d6467b9` |
| `/usr/bin/g++` GCC 11.4.0 | `c673ac20dcb4bf52bb1a20d0226cec91b8450f652a5496ec169514509552b43b` |
| Lean 4.35.0, commit `eb6cafb7290e8bd5f2937522d8d804f58f02bafc` | `bf8d54e4714cc4b03d3f6bb34c83b7202b87e49c8bfcbff6895c085bb90ceb38` |
| Lake from the same installation | `8ba83c98f76562d03b8dbc33f1057151ba6cbb121679dde76b2260ccc90495e1` |
| `/usr/bin/bwrap` 0.6.1 | `bf6cf3d4456665f5d80c14eb79a76e0ce87b39a0883e614a161658b4ec33492c` |
| `/usr/bin/systemd-run` | `132133b730684e848dac376b16b43316285cb9302c209ed0777569e4e39f809f` |
| `Init` loaded-region digest | `75080ddb445f04a8e53a25146764cf35a32b92a7f71857a9f62235c8cc19462f` |
| `Std.Tactic.BVDecide.LRAT.Checker` loaded-region digest | `c9ac7a725696ce77fcaa09281d36ad7e371f01aa0930e003f6162be4c41bef1d` |

Require separate external hashes for the solver source and compiled ELF, metering hooks, verifier, adapters, controller, model and proof writers, dependencies and dynamic libraries, platform and kernel, environment and flags, sandbox, fixtures, identities and order, controls, prices, deadlines, schema, tests and versioned documents. Bind reviewer and operator keys, approval and precommit chronology. Repin successor documents and tests in that future package only. Any missing pin, environment drift, unsupported setting or mismatch blocks startup.

**R38-P1-02/03.** Retire legacy failed-history and failed-prefix authority. Require negative tests through the successor's semantic verifier, including equivalent mutations of valid successor-format records. A schema or signature rejection alone does not exercise these checks.

- **R38-P1-02** mutant `b552f739953e5c8e9701dfd3c9f4478d8d2d4630a2aae4a943d40c53d440c983` changes blind `path12` to `KERNEL` with zero source bytes, wall and peak RSS, missing source/import commitments, suppressing the class so `path12_high` changes from known/4 to novel/3. Require actual launch, source and import digests, elapsed time, deadline, termination and verified-only history. Reject the forged failure and its downstream rewrite.
- **R38-P1-03** mutant `92caa90402a5a339ad97e226698930531294ad662ed040834a573bba3db8fe07` moves all 4,064 canonical nodes of Cycle 33 blind `path4` into verification while preserving 4,178 total and no Lean launch. Reconstruct each failed operation, ordinal and phase and reject the impossible prefix. Retain the R37-P2-01/02 false-timeout/history and exhausted-prefix regressions as well.

**R38-P2-03.** Replace C:694–699, 765–775 and all inherited `multiprocessing` fork paths with clean executable launches through `subprocess.Popen`, `close_fds=True`, empty `pass_fds`, dedicated standard pipes, minimal allowlisted environment, private empty working directory and cache-free mounts. No inherited Python state, privileged descriptors, replay files, fixture lookup, shared mutable mapping, network or answer-bearing process metadata. The launcher alone holds the roster and signing material. Test with distinctive planted replay-only values in parent memory, environment, open handles, working directory and caches. Prove absence in the child, identical blind input and deterministic substantive traces when the hidden values vary, and rejection of an injected replay field or reachable cache. A leaked input fails entry even if the answer stays unchanged.

**R38-P2-04.** Before request parsing place the complete path tree, including its local controller, adapters, solver, checker, bubblewrap and all descendants, in a fresh kernel cgroup v2 scope. Keep an independent external watchdog alive through teardown. Use the fixed launcher prefix

~~~text
systemd-run --user --scope -p MemoryMax=8589934592 -p MemorySwapMax=0
~~~

The supplied WSL2 capability check reports `rc=0`. Require fresh effective readback of scope identity, membership, ancestor limits, `memory.max=8589934592` and `memory.swap.max=0` before work, continuous enforcement with no migration escape, and evidence through last descendant exit. Record baseline and terminal `memory.events` including `max`, `oom` and `oom_kill`, `memory.current`, peak, sampled tree RSS, process identities, signals, exit codes and watchdog actions before scope removal. Reconcile all deltas. Stop on cap pressure, OOM, escape or inconsistent evidence. Kill and reap the entire scope on timeout or failure. A 5 ms sample or per-process `RLIMIT_AS` (C:602–627, 648–654, 694–739) cannot enforce the aggregate bound. A worker exit alone cannot prove OOM.

### 4.6 Signed invented-fixture preflight and one-run exit

Complete the following on separately committed invented fixtures **before the matrix**. No execution of a matrix cell as a preflight surrogate. Use archived data for the legacy counterfactuals and separate invented analogues through the live successor checker.

1. **Positive multi-step proof.** In clause order take $(x\lor a),(x\lor\neg a),(\neg x\lor y\lor b),(\neg x\lor y\lor\neg b),(\neg y\lor c),(\neg y\lor\neg c)$, variables $(x,a,y,b,c)=(1,2,3,4,5)$. Check action 7 adding $(x)$ with hints $[1,2]$, 8 adding $(y)$ with $[7,3,4]$, and 9 adding empty with $[8,5,6]$. Under $\neg y$, 7 forces $x$, 3 forces $b$ and 4 conflicts. Then 8 forces $y$ and 5,6 conflict. Require adapter and Lean replay, and separately require the selected producer to emit a consumed intermediate clause on an invented native denial such as the triangle in §2.4. Do not prescribe this hand proof as the solver's exact search trace.

   The five-pass test vector has three records, two literals and eight hints. Require $5(3+2+8)=65$ proof debits. The byte counts are 76 packed, 91 framed, 76 normalized, 76 dense and 95 mapped (literal 3 becomes 36893488147419103233), totaling **414 bytes** before any separate materialization.

2. **Corruptions.** Mutate the middle hints to $[7,3,3]$, remove or reorder a necessary hint, forge a forward ID, change a sign, duplicate a variable, alter an intermediate conversion or final mapped literal, introduce RAT, deletion, extra empty or trailing data. Reject every variant with zero credit and no history update. Check verified SAT, false SAT, invalid restriction, stale context, proof truncation, overlong frames, cold launch, isolation, revocation and cache leakage. Exhaustively check small graph code, tie and relabeling parity, forged automorphisms, bounds and incomplete comparison.
3. **Boundary tests.** Independently drive each meter with other limits slack. Check the last authorized action, first refusal, unchanged application state on refusal, exact journal and termination. Include cumulative subcalls, repeated conversions, simultaneous limits, interrupted writes, cross-process failures and no-budget retries.

| Fixture | Required observation |
|---|---|
| Events and conflicts | Permit unit 10,000,000 and conflict 100,000. Independently refuse 10,000,001 and 100,001 before side effects. Exercise every event kind at a boundary and verify the seamless 10,000 prefix. |
| Proof | Reach 33,554,432 aggregate bytes across representations. Refuse byte 33,554,433 and any indivisible item straddling the boundary. Reject undercounted punctuation or an omitted conversion. |
| Canon | Permit 4,096 live, 4,096 visited and depth 128 separately. Reject 4,097, 4,097 and 129, with no class insertion. |
| Lean and path time | With an injected monotonic clock test deadline minus 1 ns, equality and plus 1 ns at 30 s and 60 s. Equality already expires. A Lean launch at path second 45 gets only 15 s. Supplement with real supervised invented timeouts and descendant cleanup. |
| Hard aggregate memory | At the byte-accounting boundary allow 8,589,934,592 and refuse 8,589,934,593. Separately prove kernel readback and multi-process pressure with each child below the ceiling, touching pages through the first excess charged page. Require enforcement, event deltas and reconciled exits. Kernel charging and reclaim are page-based. No claim of an OOM signal on a single extra requested byte. |

4. **Performance evidence.** Native indexed arrays, two watched literals, bounded integer scores and direct reverse-reason hints avoid interpreter dispatch in the CDCL inner loop and separate proof search. With 30 s reserved for kernel work, spending 10M units in the remaining 30 s requires more than 333,333 events/s before other overhead. Preflight the actual instrumented binary and controller on an invented event mix exercising 10M units and 100k conflicts, with a design target of 20 s or less for that mix (500,000 units/s). Record costs of pipes, conversion, independent checking and cold Lean separately and together. Require demonstrable headroom on the invented workload. The 20 s target is an engineering estimate. The binding whole-path ceiling remains 60 s. No throughput or 60 s matrix success is established here.
5. **Preserve all twelve historical negative controls** (S:758–761, C:974–1062). Require altered support domain, missing or fabricated ban, stale root, wrong policy or context, corrupt LRAT, invalid assignment, satisfying restriction, malformed RAT/deletion, fake symmetry, false early timeout, unverified history insertion and `meter_overrun_10001_refused` all rejected. Preserve the last control with a dedicated 10,000-unit test ledger and refuse dispatch before solver start. Apply the 10M boundary separately. Require `REJECTED`, `UNKNOWN` and hard credit zero on every negative. Sign the independent preflight including all new controls, positive witnesses, traces and mismatch tests. A failure holds entry.

**Exit rule.** Once authorized, consume the single attempt on launch. Preserve all scheduled positions, stops, failures, exact witnesses, proofs, phase traces, signatures and refusal evidence. A failing path ends at its failed phase. No substitution, recovery run or replacement. Require **18/18 separately in replay and blind, each 7/7 SAT and 11/11 UNSAT, all 12/12 historical controls rejected, zero false credit on all added controls, complete traces and valid independent certificates**. Any miss is a STOP. **A second STOP permanently closes this qualification route under the current research plan** with no further budget escalation or matrix change. A pass is synthetic engineering evidence only.

## 5. Verification checklist and non-authorization

| Read-only reference | SHA-256 |
|---|---|
| K · `k2_synthetic.py` | `21087c51c5fc330b55da73a36eb3a3847a497f8a5e638556fe7713e06b4c029d` |
| R · `arena_b_v21_repacking.py` | `c30b8b8db1ffda409c888814f7a92e0178a113739a0c4374cb61fedbcf46eb87` |
| C · `arena_b_v22_cdcl_qualification.py` | `0632e84b79561fa41b42ba8d5bb6aa9254547743cb25787d8d2c01ddd2a430b1` |
| S · `arena_b_v22_scale_stress.py` | `5126ede997d0f22755b67b03cf48172203eefb62b3d78a7f064b80ff332e3a29` |
| L · `lean435_verifier.py` | `b7938e7c3aee413689f278469131c33589eb0b59e08d657339d513b3ee066a6d` |
| [Round 38 report](../../workflow/05_handoff/cycle34_prompts/05_round38_tier1_readonly_audit_report.md) | `298572da02ef38c8b9c4278d6a2118d8845b851af0d1ca716906c335b1341102` |
| Cycle 34 detached signature file | `fe6b92d17d055074d4498866f932651efa572adfa31a1d4b423ead6aae69b75f` |
| Cycle 33 detached signature file | `608ffa7b0d16b255c17b8ccb70b365734a7c0baaa1b36420907ee55dbd6a5cf0` |

- [ ] Match §1 authority and receipt bytes, the reference table above, §4.1 matrix and order, §4.5 host, closure and regression pins. Verify detached signatures and independent reviewer authority separately.
- [ ] Require the signed B2 audit, written Turn 16 acceptance of §§2–3, external successor manifest including exact source and ELF digests, independent signed preflight and an unused run authorization. Reject every missing item.
- [ ] Preserve the historical locks, `SCALE_HOLD`, frozen Arena A 49/4/8/1, all confirmation schedules, holdouts, real budgets and `PROTOCOL_PINS`. No reselection, custody reservation, real census or new eligibility follows.

**DESIGN_ONLY. This document authorizes no B1 run, no B2 implementation and no simulator execution.** All remain blocked pending explicit Turn 16 approval and their respective gates. Real request generation requires its own later written release. K1–K3 remains on HOLD and live LLM spend remains zero.
