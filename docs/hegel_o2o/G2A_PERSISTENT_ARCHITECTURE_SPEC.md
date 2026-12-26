# Gate G2a Architecture Specification: Neutral 3-Layer Persistent Multi-Episode World & G1 Hygiene Closeout

- **Branch**: `feat/hegel-o2o-universal` (base commit `a61f8cb72f053311fd2b7433f56b1840f664901d`)
- **Authorization**: Lean Phased `Option 3 Revised -> G2a` (approved after Gate G1 Option A DEV audit & Tier-W `6.3 Astra Pro` max ruling)
- **Custody Invariants**:
  - `LOCKED_PILOT` (`split=locked_pilot`), unseen `D4` (`Symbolic Alchemy`, `XLand-MiniGrid`, `tests/hegel_o2o/test_d4_guard.py`), legacy `gate_g1b_checks`, `shared_dataset_sha256`, `shared_preference_sha256`, and frozen sibling Git tree `Hegel Machine/` MUST remain **100% untouched**.
  - Phase A spends **zero GPU training hours** (only a 1-hour frozen-adapter diagnostic on existing `step_128` adapters + CPU policy discrimination tests for G2a) before Phase B GPU training is authorized.

---

## Track 1A: Surgical G1 Grammar Unification & Frozen-Adapter Diagnostic (No Retraining)

1. **Unified `_SyntaxMask` Grammar (`hegel_o2o/_g1_model.py`)**:
   - Accept BOTH canonical sorted probe JSON (`<probe>{"query":{"arguments":{},"name":"..."}}</probe>`) and legacy key order (`<probe>{"query":{"name":"...","arguments":{}}}</probe>`).
   - Inside `<calc>` and `<reason>`, require at least one visible ASCII character (`!` through `~`) before the matching closing tag. Neither Unicode whitespace nor replacement characters from split UTF-8 bytes satisfy this condition. Outside the closing tag, `<` must be followed by an ASCII digit, `=` or `-`, as in `rank<2` or `x<=y`.
   - Require **58,368/58,368** successful grammar checks across three arms and two tokenizations (whole and split) of 9,216 canonical Option-A TRAIN teacher actions and both sides of 256 Design-B preference pairs. Reject malformed, empty, nested and unclosed reasoning envelopes.
2. **Frozen-Adapter Diagnostic (`hegel_o2o/g1_frozen_diag.py`)**:
   - Strictly `split=dev` only (raises `SplitCustodyError` on `locked_pilot` or `confirm`).
   - Using frozen `step_128` checkpoints (zero retraining), evaluates:
     1. **Lineage & Receipt Factorial** (`original`, `masked_p` [uniform-width five-character masking with `p=_____`, including the root marker `p=-`], `shuffled_p` [valid permutation], `accepted_receipt` [echoing only actor-proposed, host-accepted parameters/artifacts]).
     2. **Binding-Demand (`B=1/5`) Continuation Decomposition** across all 45 DEV pairs (90 orientations): exact counts of optimal first purchase (`89/90` verification), both-optimal pairs, post-purchase extra probe attempt, budget exhaustion, commit execution failure, valid commit, and complete crossover, plus a diagnostic toggle exposing public reserve (`remaining=... submit_cost=... spendable=...`).

---

## Track 1B — Persistent multi-episode CPU benchmark

These gates measure structural discrimination among **deterministic policies before neural RL training**. The DEV comparisons describe the particular generator, budgets, evidence rules and policies below. The workload was developed on DEV. The results do not establish performance on unseen worlds or the necessity of a particular memory representation.

### Layer 1 — Neutral environment and information boundary

Each policy gets a fresh `NeutralPersistentEnv` and calls only `step(Action(...))`. Every world runs for eight episodes, numbered 0 through 7. **Nominal commissioning at t == 0 is public knowledge for every architecture** in the non-clamped protocol. No production change has occurred yet. Actors may pay to map dependencies for use in subsequent episodes. The public D3 clamp instead starts in force at episode 0.

Actors receive IDs and role labels, the nominal laws of current obligation targets and sensor roots, demand weights, the current query, the probe menu, the workload's single-setting flag, and any clamp. Intermediate gains and offsets are masked. The host keeps the topology, truth, held-out inputs, split, motif, pair orientation and timing private. No score enters the next prompt. Every reply exposes the remaining budget, the 0.10 submission reserve, nonnegative spendable balance and accepted-program receipts. Values, tariffs and utility use exact rational arithmetic.

| Neutral action | Cost | Contract |
|---|---:|---|
| `observe(probe_id)` | 0.08 | Measure the specified sensor at the stated input. The D3 release intervention costs 0.25. |
| `inspect_dep(node_id)` | 0.04 | Reveal immediate clauses, dependents and local nominal gain and offset. Actors can retain these facts. |
| `evaluate(node_id, query)` | 0 at the current query, 2/25 otherwise | Execute only the actor's compiled model (`store="installed"`) along its active bindings. Public obligations and sensor roots in the observation menu are initially eligible. Other nodes require a paid `inspect_dep` in the current episode. Every synthetic off-query call costs 2/25, including repeats and calls after inspection. |
| `read(node_id)` | 0 | Return `active_mode`, `active_clause_idx`, `last_accepted_version`, `last_accepted_mode` and the last accepted actor summary. An expired patch exposes the underlying nominal program or lift while its accepted version stays in history. |
| `rebind(node_id, clause_idx)` | 0.02 | Select an existing support clause. The binding persists until changed. The host charges for the attempt and never chooses a sound clause for the actor. |
| `write(..., mode="local_patch")` | 0.16 + 0.04 | Verify a scalar constant at one allowed query signature. The overlay lasts for that episode only. An expression is outside this mode's input type. |
| `write(..., mode="schema_lift")` | 0.44 + 0.04 | Verify an executable polynomial and replace the persistent local law on acceptance. |
| `submit(deliveries)` | 0.10 | Commit the supplied values and score the deployed artifacts independently. |
| `abstain()` | 0.08 | Pay the fee. A paid witness of genuine non-identifiability earns 0.50 gross credit. Zero-probe abstention earns zero gross credit and −0.02 net. |

Both write prices include verification even on rejection. Lifts receive **four-point behavioral equivalence verification** in the current operating context. The host varies the local operator input over one visible and three hidden distinct points. Four equalities establish identity for the allowed degree-at-most-three polynomial DSL with exact rational coefficients and scalar division. Algebraically equivalent ASTs pass. The verifier certifies the current law, leaving the decision to transfer it to other operating contexts to the actor.

**Workloads and scoring.** An ordinary public request uses setting and load `(x, x)`. With an independent load sensor, the two unseen client requests are `(x, u)` and `(x, v)` in a single-setting batch, or `(x, u)` and `(v, v)` in a mixed batch. Both loads are fresh. A scalar patch at the setting sensor can supply every request using that exact sensor input. It cannot cover another setting or turn a patched client output into a program for a new load. Other worlds use fresh inputs `u` and `v` throughout.

Delivery compares submitted answers with `store="truth"` at the current query. Held-out scoring compares physical execution (`store="deploy"`) with truth at each hidden setting and load. Task A is demand-weighted submitted accuracy less one quarter of cost. Task B is demand-weighted held-out executable accuracy less one quarter each of cost, stale demand and damaged OR demand. Staleness counts earlier lifts that disagree with the applicable law. Reuse counts correct held-out demand served through earlier lifts.

### Layer 2 — DEV design and interventions

A full DEV block contains **64 worlds, 512 sequential episodes per arm and 54 independent parent clusters**. There are **8 twin pairs = 16 twin worlds** and **2 D3 pairs = 4 D3 worlds**. The remaining 44 parents are singletons. Split-specific SHA-256 seeds separate TRAIN, DEV and custody-guarded SEALED_CONFIRM. DAGs have 32–44 nodes and 3–5 hops. IDs, role labels, sensor laws, relay depths and attachments, parent order, sensor menus and client order are randomized. Each root within a world has distinct nominal parameters. Repeated role vectors across independently wired parents support the reconstruction audit.

| Motif | Worlds | Intervention |
|---|---:|---|
| `reconvergent_shift` | 12 | A sensor shared through multiple paths changes gain. Four to six clients request fresh loads at a single setting. With two episodes left, two scalar repairs cost 0.40 versus 0.48 for one lift. With at least three episodes left, a lift saves repair fees. |
| `or_preservation` | 12 | Two redundant monitors share calibrated branches C0 and C1. One AND client uses each branch together with the same third sensor, in shuffled order. Parent overlap is exactly one on each side. Four worlds require C0 → C1, four require C1 → C0 and four keep C0 while C1 drifts. |
| `amortized_lift_vs_patch` | 16 | A global gain change recurs across new settings. The eight `anti_transfer` worlds split into four localized one-setting exceptions and four persistent global reversals. |
| `dependency_swapped_twins` | 16 | Eight pairs differ in one downstream support assignment. Distinct roots pass through hidden normalizers with identical nominal composite laws. Both candidate roots shift, and only one supplies the 0.8-weight target. |
| `true_identifiability` | 4 | One pair allows a release probe. One pair is genuinely unidentifiable. |
| `stationary_negative_control` | 4 | The mixed workload runs without any changes. |

**Timing.** Reconvergent, OR and twin first shifts range from 1 to 6. A second shock must occur strictly after the first shift and by episode 6. Recurring worlds with and without a second shock use the same independently shuffled first-shift histogram over 1–5. Each second-shock date is drawn separately from the remaining legal dates through 6. The balanced assignment of localized and global shocks is shuffled independently of sensor laws, wiring and timing.

**Probe menu.** In every episode of all five non-clamped motifs, each public root sensor has a `sample-*` probe at `x` and a `witness-*` probe at `x+1`. The host shuffles these probes together. Each costs 2/25 and there is no aggregate meter. Witness availability gives no signal about whether a second shock can occur.

**Scoped transfer.** The mixed workload commissions all client paths, serves a short path in episodes 1–3, then fans out to four clients combining four channels with an independent load. Both recurring strata and stationary controls share this transition. A wide client requires evidence across all four paths. At a second shock, the observation at `x` alone cannot distinguish the two scopes. If the witness at `x+1` corroborates the installed lift, a one-episode patch at `x` covers the affected setting and preserves the earlier law elsewhere. A persistent global reversal also changes the witness value and requires replacing the lift.

**OR scoring.** Public `evaluate` follows the installed bindings, patches and lifts. Before any repair, even a shifted monitor returns its nominal value. During held-out deployment, AND clients and leaves use the compiled model, while an OR monitor receives its selected upstream feed through `store="live"`. A drifting feed can therefore damage the deployed monitor before the actor has lifted its source. The monitor's truth remains fixed at commissioning. Preservation averages at-risk episodes from the shift onward within each OR world, then averages worlds. An actor submitting empty deliveries without repairs or switches preserves the four keep-C0 worlds, giving **1/3** preservation.

**Pair certificates.** Twin public transcripts, cheap observations, reads and pre-repair free executions agree. A probe, lift and submission cost 0.66 within the 0.74 budget. Even without a probe, a diagnostic patch followed by a lift and submission costs 0.78. The two single-lift success sets are disjoint. Under an equiprobable orientation prior, first-shift weighted held-out accuracy regret for a topology-blind actor is at least δ/2 = 0.4. The bound does not extend to cumulative net utility or histories after revealing writes.

At D3 clamp ℓ the laws `r x / ℓ` and `r` agree. Before release the only verifiable patch point is ℓ, including for relays. Off-clamp patch requests and schema guesses receive a uniform denial. Only the 0.25 release probe separates the hypotheses. The solvable pair's budget of 0.91 covers a clamp measurement, release, lift and submission. The unidentifiable budget of 0.18 covers a measurement and abstention.

### Layer 3 — CPU policies

**Fixed-demand monitoring.** Hegel, the neutral oracle, the reactive and patch-on-lift caches and all three OR controls record the public set of obligation IDs at commissioning. While that set has never changed, they skip monitoring if a free `read` shows an active `schema_lift` on any root sensor. Once the set changes, monitoring continues even if the original IDs return. The naive cache always skips lifted sources.

| Architecture | Evidence and repair rule |
|---|---|
| `hegel_o2o` | Persistent `HegelTree` with paid proofs, grounded AND/OR support, selective quarantine and rebind. Compare remaining patch fees with lift cost when coverage is identical. After a contradiction, test the lifted program at another setting and retain its version, supporting witnesses and scoped exception separately. |
| `graph_cache_naive_lift` | Persistent `DependencyIndex`, grounded support and rebind, unconditional affordable lift, blind reuse of lifted sources. |
| `graph_cache_reactive_lift` | Same index, support and rebind. Monitor and re-lift on contradiction whenever affordable, including short horizons and localized exceptions. |
| `graph_cache_reactive_lift_unoptimized` | Same reactive cache with continued monitoring after a lift, even under fixed demand. |
| `graph_cache_patch_on_lift` | Same index, support and rebind. Lift when affordable on the first contradiction, then always patch contradictions of an active lift without checking scope. |
| `graph_cache_patch`, `local_patch_only` | Patch-only index and tree ablations. They test a single restriction and can give identical scores. |
| `naive_blanket_invalidation` | Invalidate the full descendant closure, recompute through existing bindings and omit alternate proof search. The same tariffs and collateral penalties apply. |
| `blind_clause_1` | Invalidate the full descendant closure and select clause 1 on contradiction without checking grounded support. |
| `parent_overlap_or` | Invalidate the full descendant closure and favor the monitor parent shared by fewer AND clients. Keep the current binding on ties. This rule uses no grounded-support check. |
| `public_value_matcher` | Zero inspections. Combine current and paid synthetic evaluations to rank candidate sensors on the coefficient grid. Match visible values, buy observations and prioritize sources that change client predictions after repair. |
| `flat_rl` | One top-4 ID and TF-IDF retrieval per demand batch plus current paid evidence, versioned records and explicit invalidation. The capacity sweep changes only retrieval to 4, 8 or 16. |
| `r1_tool` | Within-episode reasoning with the full paid evidence log. Both flat and tool actors can prove a fallback explicitly. The shared demand search requires a complete support proof before assigning its weight to a sensor. |
| `episode_reset` | A fresh tree each episode. Skip commissioning inspections that cannot survive the reset. Accepted environment programs persist. |
| `topology_blind` | Rotate local measurements without dependency inspection. Retain observed responses to avoid unnecessary second twin repairs. |
| `neutral_oracle` | A public-action feasibility witness. Buy a scope witness only when an observation contradicts an active `schema_lift`. Full delivery certifies feasibility. No global upper bound on net utility has been proved. |

### Mandatory pre-GPU certification

Run `python3 -m hegel_o2o.g2a.benchmark --split dev --worlds 64 --out-dir workflow/06_g2a_phase_a/cpu_benchmark_dev`. The Markdown and JSON reports give world-average cumulative utilities and cost, episode rates, accepted actions and the exact flat-memory capacity curve. Paired 95% percentile intervals use 2,000 parent-cluster bootstrap draws with seed 0, stratified by motif, second-shock status and cluster size. Each draw retains complete histories and both orientations of a pair. A positive gain requires a strictly positive lower endpoint before rounding. Gains for cost and staleness are reductions.

`exploratory_pass` records the ten empirical checks. `official_signoff` and `G2A_CPU_DISCRIMINATION_PASS` additionally require the exact DEV design above, including all motif counts, unique worlds, 54 clusters, both D3 conditions and complete eight-episode histories for every arm. Eligibility checks the 4/4 second-shock split, uniform non-clamped probe menus, 4/4/4 OR assignments and symmetric AND-client wiring. TRAIN and partial runs cannot sign off. Incomplete histories fail closed.

For every world, the first episode with overrides must match `shift_at`, including episode 0 for clamps and no overrides for stationary controls. Overrides must persist without gaps. Only a declared second shock at `reversal_at` may introduce a one-episode exception or a persistent change of law. The recurring strata with and without second shocks must have identical first-shift histograms derived from the episode overrides.

1. `neutral_oracle_full_delivery` requires perfect delivery and held-out accuracy on every solvable episode, behavioral equivalence checks and eight paid scope witnesses for the eight second shocks.
2. `role_topology_leak_free` requires the best in-sample role-vector lookup to recover fewer than half the full wirings.
3. `dependency_swapped_twins_certified` requires the pair certificates, zero Hegel first-shift regret and positive Task B gains over the blind actor on twins and overall.
4. `hegel_vs_flat_and_r1_ci_positive` requires positive overall Task B, stale and cost gains against both policies.
5. `hegel_vs_graph_cache_amortized_lift_ci_positive` requires both repair modes in Hegel, positive recurring and anti-transfer Task B gains over both patch-only controls and stationary non-inferiority.
6. `hegel_vs_lift_capable_graph_caches_ci_positive` requires positive overall, recurring and anti-transfer Task B gains against all three lift-capable caches and the unoptimized reactive control, with identical stationary histories. Hegel buys eight scope witnesses and the caches buy none. Hegel must preserve every localized exception where reactive lifting fails and repair every global reversal where patch-on-lift fails. In every short-horizon world Hegel must spend less than the original always-monitoring reactive control. The report also shows the net difference against optimized reactive lifting, where skipped probes can offset or exceed the 0.08 saved on repair fees.
7. `adversarial_value_matcher_blocked` requires zero matcher inspections, at least one paid synthetic evaluation and positive Task B gains overall and separately on recurring, anti-transfer, reconvergent and twin worlds.
8. `hegel_beats_blanket_invalidation_ci_positive` requires positive Task B gains overall and on OR worlds plus a positive OR preservation gain against each non-ATMS control (`naive_blanket_invalidation`, `blind_clause_1` and `parent_overlap_or`). It also requires successful rebinds, 100% Hegel preservation and 1/3 empty-actor preservation.
9. `hegel_vs_episode_reset_ci_positive` requires a positive overall Task B gain over reset.
10. `d3_observational_equivalence_verified` requires both D3 pair certificates, including cheap transcripts, patch verdicts, release separation when available and zero gross credit for unsupported abstention.
