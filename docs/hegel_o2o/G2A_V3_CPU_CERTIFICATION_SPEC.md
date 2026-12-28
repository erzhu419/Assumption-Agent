# Gate G2a v3 CPU certification

## Scope and reproduction

This reference implements Option 3 under the [design ruling](../../workflow/11_g2a_v3_historical_scope/gpt_web_v3_design_ruling.md) and replays the attacks from the [counterexample suite](../../workflow/11_g2a_v3_historical_scope/gpt_attachments/G2a_v3_counterexamples.py). It accepts only synthetic TRAIN worlds. Both `generate_worlds` and `NeutralV3Env` raise the shared `hegel_o2o.manifest.SplitCustodyError` for DEV and SEALED_CONFIRM. No model, checkpoint, network, accelerator, or split loader is needed.

Run from the repository root.

```sh
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
pytest -W error tests/hegel_o2o/test_g2a_v3_cpu.py
pytest -W error tests/hegel_o2o/test_d4_guard.py
python3 -B -m hegel_o2o.g2a_v3.dp_certifier
```

The certifier returns exact fractions in Python and prints JSON numbers at the CLI. The default run uses ASCII bytes. An optional `--tokenizer-json tokenizer.json` loads a local Hugging Face tokenizer with padding, truncation and special tokens disabled. Alternatively pass an encoder to `verify_v3_cpu_certificate(tokenizer=...)`. The second run used only the local Qwen3 tokenizer, whose serialized backend SHA-256 was `a63080b4b30dc861fe1b0e420c53a241304dc81aff3d9bb315e6e33e2a1ab794`, matching the pinned tokenizer.

## Population and clock

The theorem uses a fresh product prior. First draw a public schedule and dependencies, then independent uniform slopes for A and C from `{i/4 | 1 ≤ i ≤ 16}` and B from `{i/4 | 17 ≤ i ≤ 32}`. The public offsets are 7, −5 and 7 respectively. Nominal is the constant 7. All general demands and scored inputs exceed 48. A difference between distinct slopes has magnitude at least 1/4, so even the 12-unit offset difference cannot yield a coincident output there. In particular, A and C may draw equal slopes and still require distinct programs. Observing B preserves all 16 possibilities for each. A relevant revision redraws the affected laws independently with replacement. Blind reuse can be lucky.

The reproducible sample has two separately seeded, shuffled blocks. Each contributes 32 scope returns, 12 expired lineages, 10 exception worlds and 10 stationary controls. One factual short-traffic branch per template contributes to the 128-world mean. Dense and counterfactual replays serve the audits. A controller may know the distribution and the public protocol. It cannot use a fixture index, seed, empirical lookup table, private clock, previous actions or scores across boundaries. Each decision may depend on its current episode replies and declared memory. An unrestricted writable Graph agent could implement its own archive.

| t | Changing worlds | Operational requirement |
|---|---|---|
| 0 | Nominal | Inspect the target dependency graph |
| 1 | A | Certify A. In exception worlds also measure the calibration point 42 |
| 2 | C | Certify C |
| 3 | B | First demand with four off-query loads |
| 4 | B | New query and four new off-query loads, plus independent monitoring |
| 5 | A | General historical return |
| 6 | C | Return after A |
| 7 | A | Return after C, at 42 only in exception worlds |

Ordinary queries are `53 + 6t`. Ordinary held-out sets contain the public query and four successors. Both B demands use just the four successors. The exception is a single setting. Stationary controls keep the nominal law, require commissioning and incur no further inspection, observation or intervention overhead. Short monitoring takes one reading. Dense monitoring reads six successive banks with six simultaneous channels per bank. These are paid, required observations for held-out credit at t=4. They carry no information about the target. The dense and short variants use identical target laws, pins and exception values.

The 108 changing templates have 27 primary challenges of each kind. Unchanged versions, an irrelevant change to node 09, and a surviving disjunctive support each cover 27 templates. Expiry covers the 24 A/C lineage revisions and three X-only revisions. Initial versions are randomized from 1 through 4, restricted to 1 through 3 on a node scheduled to increment. An AND clause loses a required premise on expiry. An OR expires only when both historical supports fail.

Within each block the generator shuffles revision and quarantine patterns across templates. In the 27 surviving OR cases, 02 changes 14 times and 05 changes 13 times. Each changed branch is also quarantined seven times. Of the 24 law expiries, 12 are AND and 12 are OR. Four OR expiries change both versions without quarantine. Four quarantine one unchanged branch and change the other version. Four change both versions and quarantine one branch. Each group with quarantine splits equally across 02 and 05. A grounded branch always remains available for fresh certification. Starting on 02 forces 11 rebindings at t=5, seven with surviving support and four with expired history.

X observations use a separate pin on 09. Each block draws ten distinct original X values from −101 through −116 using its own random stream, independent of the slopes and the other block. Each slot has a uniform marginal. The two seed-0 blocks cover 15 distinct values together. Exception worlds test general A at t=5 and X at t=7. In the three X-only expiries the new value is an independent draw. The general law remains valid away from 42. Negative X values cannot coincide with a generated lift at 42.

## Commands, settlement and disclosure

`NeutralV3Env.begin_episode()` and `.step(wire)` return frozen replies. JSON actions use integer node IDs and exact integer or rational-string scalars. The bounded expression language has variable `"x"`, constants, and binary `+`, `-`, `*`, `/` with a nonzero scalar denominator. The maximum depth is eight and the polynomial degree bound is three. Four distinct evaluations including hidden verification points separate these polynomials. Verification compares the general local law even when a scoped exception exists. Only after successful verification is the program reduced to

\[
(a,b)=(f(1)-f(0),f(0)).
\]

All installed programs, accepted summaries and history records use reduced fractions. Only the immutable host journal retains the wire, including rejected attempts. The host holds scores separately. Paid failures give Boolean feedback and leave deployment unchanged.

Each wire fits in 512 ASCII bytes. The parser allows at most 12 digits in each integer, numerator and denominator before reduction. Signs do not count. Each episode admits at most 24 model decisions, including malformed attempts, and 32 primitive calls. Opening costs one call, I costs one per node and S costs two for evaluation and submission. Other commands cost one call each. Nonterminal commands must leave one primitive call available for abstention. The environment rejects further commands at the limits. The counters reset at the next opening.

| Command | Raw price | Effect |
|---|---:|---|
| `["I",14]` | 1/25 per node | Inspect one to six nodes |
| `["E",14]` | 0 | Execute the installed predictor. An optional off-demand input costs 2/25 |
| `["V",14]` | 0 | Return the current mechanism, mode and binding |
| `["O",14,"83"]` | 2/25 or 32/25 | Buy an offered observation. Every identifying recall observation uses the higher tariff |
| `["P",14,"71"]` | 4/25 + 1/25 | Test the exact answer and overlay only the current input on success |
| `["L",14,["+",["*","3/2","x"],7]]` | 11/25 + 1/25 | Test an actor-constructed law and replace the lift, clearing any patch |
| `["R",14,1]` | 1/50 | Fail over to the first grounded support if the active one failed |
| `["S"]` | 1/10 | Submit the deployed predictor |
| `["A"]` | 2/25 | Abstain |

Budgets reset to 6/5 at t=0 through 4 and 13/5 at t=5 through 7. Submission pays the fraction of correct held-out predictions, less one quarter of raw cost and one quarter of the stale fraction. A stale point is a wrong prediction under a non-nominal lift. An ungrounded binding or missing required operation zeros held-out credit. Abstention pays minus one quarter of cost, plus 1/2 only for an evidenced, unidentifiable clamp. The synthetic clamp test restricts truth to x=0 with known nonzero bias and a nonzero demand. No core world is clamped.

Correct L,S earns 0.855. O,L,S on recall costs 1.86 and earns 0.535. A rejected L followed by that recovery costs 2.34 and earns 0.415. Unsupported A earns −0.020. X uses P,S for 0.925, or O,P,S for 0.605. Overlays expire at each boundary, exposing the previous lift. No accepted B patch establishes any off-query load.

The menu audit evaluates every recall probe with the environment's observation function. It compares complete returns across all 16 target slopes and all 16 independent point values when X exists, including newly drawn laws after expiry. Any change requires the recall tariff. A stored telemetry value alone cannot establish independence. Additional recall banks must supply a `rebuild` function that regenerates readings under the intervention with nuisance draws fixed. A cheap bank without that evidence fails certification. A regression uses identical factual readings for an independent bank and a bank copying the target. Only the copy varies across the paired laws. Its unauthorized cheap recovery earns 0.835.

## Information boundary

The prompt consists of the episode header followed by B (budget), P (prices), D (demand), N (offset), Q (probe menu, with required entries marked `!`), E (episode evidence), V (automatic receipts) and M (memory). Automatic receipts, scratch evidence, rejections and inspection sets expire on every opening. V under a patch shows the patch alone. A healthy binding cannot be rewritten to store a bit.

E retains a suffix of complete entries occupying at most 384 ASCII bytes including separators. The renderer checks the entire prompt against 1,152 ASCII bytes and, when supplied, 1,152 tokenizer tokens. It removes whole oldest history records from the prompt until both checks pass. This also bounds the view of an unbounded generic archive without changing its round-trip data. For generated TRAIN fixtures the public lines through Q fit in 160 bytes, the current projection fits in 64 and receipts fit in 256. At most 13 successful patches or lifts and one successful R can occur in an episode, and accepted receipts use only canonical fixture values. Even with the E and V labels and line breaks, mandatory content fits before any history is added. Qwen's byte-level encoding of these ASCII prompts without special tokens uses at most one token per byte.

The common projection starts with `M S` and serializes the current canonical L or P, quarantined and grounded nodes, sorted clauses, active OR binding and external versions U. Repetitions, access order and actor revision counts have no persistent field. All bounded stores charge the entire projection, separators included, and evict complete records online. A mandatory base that exceeds the cap raises an error.

* **GraphCurrentMemory** retains only this projection.
* **HegelScopeMemory** adds a latest certificate per target, regime and scope. Each includes the verified law or observed point, scope predicate, supporting version tuples and witnesses. Law witnesses at 0 and 1 are reconstructible from its coefficients. A certificate requires the same target, regime and setting class, plus at least one original branch whose every premise is grounded and matches its pinned version in the current topology. H and X render pins and content. No validity tag is provided.
* **GraphGenericHistMemory** adds chronological evidence. The grammar is `t:kkR:a,b` for a law, `t:kkR:q=y` for an observation, `t:kkR:q>y` for an accepted patch and `t:ddR:old~new` for an external transition. The optional `#` suffix carries original pins. Commas join conjuncts and a vertical bar separates alternatives. A monitor uses `firstChannel:value,value,...` with a new explicit ID at a discontinuity. `decode_generic_record` reconstructs complete records. The latest-per-key control replaces by kind, node and regime, adding query for point data, using dependency ID for versions and channel tuple for monitoring. Neither generic store filters on certificate validity.

The two interventions change the stored certificates before rendering. `mask_historical_scope=True` leaves only the common projection. `permute_historical_scope=True` rotates A and C slopes and X values within equal serialized widths, recomputes witnesses, and preserves pins, B and the current deployment. The modes are mutually exclusive. `HegelMaskedPolicy` and `HegelPermutedPolicy` use the teacher's retrieval rule on exactly the certificates displayed in their own M lines. No original certificate is available behind the altered view.

At each recall, the paired replay perturbs the requested retired law while preserving the deployed one. At t=6 it varies C alone. At t=5 and 7 it varies A and applicable X while keeping B and C fixed. Before initial expired-law reacquisition the independent replacement stays fixed. For t=7 the paired replacement A also varies. A single pair differing in both A and C throughout would disclose a genuinely different deployed A at t=6. The audit compares all nine lines on 324 changing pairs and 60 stationary self-controls. It also checks that the structured histories distinguish the 324 pairs.

The independent attack fixtures enumerate all 210 ordered distinct indices in 2 through 16 with B slope 1/4 and common bias 7. One grants the attacker its prior payload externally and submits `7+(m-m)` with `m=16(i_A-1)+(i_C-1)`. The other commissions relays 20 through 35 and buys two extra inspections for A and one for C. Each ensemble must collapse to one Graph memory and one full recall prompt.

## Exact Bellman certificate

The demand prior is uniform on each unrefuted set. The state stores t, remaining raw budget, deployed coefficient class, active overlay, outstanding required observations, whether the diagnostic has been purchased, number of rejections, support size and binding readiness. The actor keeps the actual ordered unrefuted set inside the episode. The four deployment classes N, A, C and B are identifiable from coefficients. An accepted patch always has the unique correct value at the public input.

If a controller skips both B installations, a pre-revision A or C can survive until its own recall. After a redraw the table distinguishes that incumbent from the other symmetric candidates. It gives the old law probability 1/n while it remains in the support. O separates a coincidental match from a stale lift. P can test the incumbent or another candidate. If only the incumbent remains, it is correct. The actor has no host expiry flag. On an ambiguous same-class recall it checks the public diagnostic. The regression replays immediate S over all 16 replacements separately for A and C. One match earns 0.975 and 15 misses earn −0.275 each, giving −63/320 in expectation. This includes the stale A example from the audit.

For an internal action of price p the table computes

\[
Q(s,a)=-p/4+\sum_o \Pr(o\mid s,a)V(T(s,a,o)),\qquad V(s)=\max_a Q(s,a).
\]

Submission and abstention use the environment's Task B function with the terminal charge and add the next episode's value, resetting the overlay and scratch state. The lift and binding persist. Quarantine of the active branch at t=5 requires R for full service. It costs 0.02 raw and reduces both the witness and teacher scores by 0.005. Intra-episode edges consume positive cost. The only zero-price actions E and V reveal known functions of deployed state and are eliminated as self-loops. Repeated inspections, impossible guesses, invalid rebindings and redundant probes have the same information state at higher cost. I, required O and forced R are included when needed. Independent monitoring operations commute and can be enumerated in a fixed order. The diagnostic collapses the support to one. P or L succeeds with probability 1/n and otherwise removes exactly one of n candidates. Tests continue until the remaining budget cannot pay for an action and a terminal. At X, a general lift cannot predict a negative exception, and the general slope is independent of the point. A general write at that final setting is dominated. This argument allows deliberate rejections, speculative lifts, overlays and strategic abstention.

### Why a uniform restart alone would be insufficient

`Bellman.solve` builds a replayable witness by carrying the active law across episodes and restarting the absent-law prior. This is exact along the maximizing path. A controller might **selectively** refuse to install a law so that the surviving deployments encode information. Off-path after an expired revision even an apparently matching incumbent may be wrong. A second application of the same recursion gives an upper bound independent of either off-path assumption.

Condition on public context, B, independent nuisance variables and any controller random tape. Consider the uniform product grid of the actual recall variables A, C and, when present, X. A freshly revised law is another independent coordinate. For a one-episode Bellman value \(V_t(n)\) with uniform support n define

\[
v_t=V_t(16),\qquad
d_t=\max_{0\le n<16}\frac{n[V_t(n)-v_t]}{16-n},\qquad V_t(0)=0.
\]

Deleting any 16−n cells in a row can improve the remaining total over \(n v_t\) by at most \((16-n)d_t\). Fixing other coordinates and granting their values to the controller for that bound makes the retained subset uniform. This grants the controller even the identities of the surviving candidates.

1. Start with the histories that actually reach t=5 with B installed. At t=7, after a C install, the entire persistent state is fixed for a given C and public context. Apply the row bound over A or X. If t=6 refused C, grant t=7 the perfect service upper bound \(p_*=1-\mathrm{SUBMIT}/4=0.975\), plus the missing-cell allowance. Thus the t=6 Bellman terminal bonus for refusing C is \(p_*-v_7+d_7\).
2. At t=6 condition on A. The t=5 actor seeing B could only learn A, so any t=5 decision, including refusal, is fixed given A and the context. Its incumbent is A or B, both wrong on C. Apply the t=6 row bound over C using the bonus just computed. At t=5 use the ordinary row bound over A.
3. For histories that never installed B across t=3 and t=4, grant three perfect services and compensate for all three missing rows. Relative to the common tail \(v_5+v_6+v_7\), the t=4 refusal bonus is \(3p_*-\sum_t v_t+\sum_t d_t\), summing over 5, 6, 7. The prefix Bellman recursion also grants the true B slope at t=4 even after t=3 refusal. This covers selection for the second B demand. A, C and B are fresh independent draws at their first demands.
4. Maximize the relaxed prefix through t=4 and add the common tail. Equality with the attainable witness closes the bound. No equality of counterfactual off-path posteriors is needed. Conditioning on a fixed random tape and averaging covers randomized policies.

For ordinary short worlds all three deletion prices are 81/800. The t=6 refusal bonus is 433/800. Without forced failover the t=4 bonus is 1299/800 and both sides of the bound equal 6.03. With forced failover the t=5 envelope includes R, the t=4 bonus is 1303/800 and the bound closes at 6.025. For the t=6 upper bound we grant a grounded start even if t=5 skipped R. Service ending with an ungrounded binding counts as refusal for the continuation allowance. Even with those allowances, installing B wins. At t=6 preserving A by immediate abstention yields 0.955 including t=7, versus 1.070 for reacquiring both laws. At the last ordinary recall the unrestricted first-action values for O, P, L, S, A are 0.535, 0.505, 0.4425, −0.275 and −0.020, including optimal continuation. The policy extracted from the table uses only the current public episode and deployment. The host compares each realized reward against successive table values and checks the full total. The teacher has a separate tariff and held-out service check.

### Binary-message sensitivity

The separate robustness experiment grants a free binary function of **the current demanded symbol** at each recall, including fresh symbols. Its partition may use public context. This experiment does not solve arbitrary communication about a different future variable. For every row size n replace the local value by the maximum of

\[
[iV_t(i)+(n-i)V_t(n-i)]/n
\]

over all bin sizes, including singleton and empty bins. Recompute the selection allowances, then check the unbonused service policies in both bins. The optimal split at n=16 is 8/8. Sequential P tests with elimination give 509/800 for a general recall and 3/4 at X. The original six-candidate attack earns 0.5925. The verifier replays both optimal terminal partitions on all 16 symbols each. The resulting pooled expected gap is 671/1600 = **0.419375**, below 0.50. Only the zero-history result clears that threshold.

## B0 measurements

The default seed yields the following world-level Task B results. These are executable CPU checks. They do not qualify a neural system or authorize evaluation on another split.

| Quantity | Result |
|---|---:|
| Teacher mean | 6.9948828125 |
| Graph optimal mean | 6.3123828125 |
| Pooled difference | **+0.6825** |
| Mean differences by block | +0.6800, +0.6850 |
| Ordinary historical-law credit only, denominator 128 | **+0.6400** |
| Excluding all exception-world credit, denominator 128 | **+0.5400** |
| Expired subset, teacher minus blind | +7/75 |
| Teacher minus masked | +0.6825 |
| Teacher minus permuted | +0.929140625 |
| Complete Graph prompt equalities | 384/384 |
| Distinguishable structured histories among perturbed pairs | 324/324 |
| Unique Graph views for AST and inspection attacks | 1/210 each |
| Header effect, retired receipts, counter leaks, cheap identifying probes | 0 each |
| Teacher unsafe attempts, replay and decoder mismatches | 0 each |
| Control prompt mismatches, reference and adversarial overflows | 0 each |

The 256 ordinary savings comprise 192 scope returns, 24 post-reacquisition A returns and 40 general returns in exception worlds. The other 17 savings are valid X points. Blind reuse guesses two expired laws in each expired world. It loses 0.24 in 16 worlds and wins 0.20 in eight through chance matches. Each intervention changes 266 first recall actions and buys 324 recall probes, versus 51 for the teacher. Seven otherwise changed first actions coincide because R must precede either reuse or observation.

The 61 changing OR worlds supply 122 decisions at t=5 and t=6. The audited shortcut that ignores 02 and reuses when 05 is quarantined or its version matches makes **20 errors**. The mirror rule ignoring 05 makes **22 errors**. Reusing on any quarantine makes **16 errors** even with perfect decisions elsewhere. The certificate requires strictly positive counts for all three shortcuts. These adversary mistakes are reported separately from the 14 certification error counters, all zero. Both traffic regimes pass the 1,024-episode Graph and teacher replay checks. All 3,020 generic teacher records across the two regimes round-trip exactly.

### Equal-capacity retention

The table reports changing templates with all applicable A, C and X records and pins present at t=5, out of 108. Every store receives identical teacher transcripts. The JSON also gives separate A, C and X counts and a second measure requiring the demanded record to survive until each of t=5,6,7. That measure includes expired records for compatibility checks, using the latest certification when a law has been reacquired.

| ASCII budget | Short FIFO | Short latest | Short scope | Dense FIFO | Dense latest | Dense scope |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0 | 0 | 0 | 0 | 0 | 0 |
| 128 | 0 | 0 | 0 | 0 | 0 | 0 |
| 192 | 83 | 83 | 108 | 0 | 33 | 108 |
| 288 | 108 | 108 | 108 | 0 | 108 | 108 |

At 192 bytes the dense latest control keeps the demanded records through t=7 on 30 templates. All other through-t=7 counts equal the corresponding table entries. At 288 bytes the short generic arm retains all 108 A and C laws and all 20 X records. The dense latest-per-key cache also ties structured memory at 288 bytes. This cache groups the six monitoring banks by their common channel tuple, so only the latest bundle survives. The dense FIFO loss alone cannot establish superiority over generic caches.

| Qwen tokens | Short FIFO | Short latest | Short scope | Dense FIFO | Dense latest | Dense scope |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0 | 0 | 0 | 0 | 0 | 0 |
| 128 | 0 | 0 | 79 | 0 | 0 | 79 |
| 192 | 90 | 90 | 108 | 0 | 65 | 108 |
| 288 | 108 | 108 | 108 | 0 | 108 | 108 |

At 192 tokens the short FIFO and latest controls each retain the demanded records through t=7 in 88 worlds and dense latest does so in 64. Other through-t=7 counts match the table.

### Full prompt bounds

The reference audit renders all four K=288 projections before every teacher and Graph action. The adversarial audit adds an unbounded generic archive. It uses seed 0, world index 5, and attempts the 490-digit E input, 86 free V calls at both commissioning and first recall, 24 legal long rational evaluations, repeated accepted patches followed by reads, and repeated monitoring. The oversized scalar is rejected before execution. Both V runs stop after 24 accepted calls. Counts below use the pinned Qwen tokenizer with no chat template. The byte check also applies to every token-budgeted render. With K measured in bytes the short reference maximum is 414 bytes. The other three byte maxima are unchanged.

| Traffic and replay | Renders | Maximum ASCII bytes | Maximum Qwen tokens | Overflows |
|---|---:|---:|---:|---:|
| Short reference | 19,604 | 425 | 391 | 0 |
| Dense reference | 23,924 | 705 | 674 | 0 |
| Short adversarial | 580 | 1,058 | 954 | 0 |
| Dense adversarial | 580 | 1,151 | 1,094 | 0 |
