# Hegel-Dual Stage 0 · Arena A-1 · Finite-state control verification

**Cycle 35 · Track 35-3 · 23 December 2026 · S1 · Prospective design**

```text
ARENA_A1_DESIGN_STATUS = DESIGN_ONLY
SOURCE_ADMISSION = NONE
CENSUS_EXECUTION = HOLD
K0_OPPORTUNITY_CREDIT = ZERO
K0_V2_JOINT_VERDICT = HOLD_PERMANENT
ARENA_A_V2_STATUS = K0_OPPORTUNITY_PASS_FROZEN
ARENA_A_V3_DISPOSITION = RETIRE_CONDITIONAL_STOP_AT_7
ARENA_A_V3_RESPONSE_ACQUISITION = HOLD
CUDF_STREAMING_MANIFEST_SCAN = HOLD
B2_CONTROLLER_IMPLEMENTATION = HOLD
FCC_SIMULATOR_EXECUTION = HOLD
FCC_REAL_REQUEST_GENERATION = HOLD
K1_K3_UNLOCK = HOLD
LIVE_LLM_SPEND = ZERO
```

[Turn 15 §2](../../workflow/05_handoff/attachments_turn15_cycle34/Hegel_Dual_T15_Independent_Ruling.md), SHA-256 `75332ee70338c126749ead6565e5e69e1de7f553aa4e1446d2683eafab241fe3`, authorizes the design. The [Cycle 34 Run 2 receipt](../../workflow/05_handoff/25_turn15_cycle34_dossier.md) `60aee28c122bdd8df5d0c0645696aa0e3b05071c1831835600eb5ff3bc871666` returned `STOP_OPTIMISTIC_UPPER_BOUND_BELOW_8`. The conditional catalog bound was `7 < 8`. Retire physical portal search and leave A-2 closed. The frozen A v2.0 `49 / 4 / 8 / 1` earns **zero** successor credit.

This document proposes an exact arena under the [S1 joint record](HEGEL_DUAL_SEQUENTIAL_JOINT_ELIGIBILITY_V2_3.md). It grants no acquisition, source inspection, implementation, pin change, reservation, census, training, holdout access or model call. The [synthetic protocol](HEGEL_DUAL_STAGE1_K1_K3_SYNTHETIC_PROTOCOL_V1.md) and `hegel_dual/stage1/` remain permanently frozen. All checks below are requirements for a future separately approved version. New capacity counts denote proposed slots. The worked example supplies a finite paper proof only.

## 1. Population and admission boundary

**Domain.** Finite-state verification of published non-security control programs with externally authored reachability obligations across genuine revisions. The unit of demand is a publisher's verification question about a particular program revision in its declared environment. The unit of independence is the controller lineage. A second client can be a later independently demanded check in one lineage. It adds no family.

### 1.1 Nominations only

These eight open-source project nominations identify distinct upstream programs, revision trails and the native rules to locate. The links point to public documentation and release history. Each rule below is attributed to its publisher. Pin its exact revision and verify its applicability independently before use. A manual is a lead for the property audit. No row asserts a verified license, finite translation, disjoint author set, eligible property count or behavior on a benchmark. **Admitted sources and admitted properties both equal zero.**

| Slot and upstream project | Controller and engineering domain | Published obligation and revision trail to authenticate |
|---|---|---|
| F1 · `PX4/PX4-Autopilot` | Commander failsafe arbitration, flight control | Trace the [1.14 failsafe rewrite](https://docs.px4.io/v1.14/en/releases/1.14) through the [1.16 action rules](https://docs.px4.io/v1.16/en/config/safety). The publisher requires the more severe action when failsafes coincide. Preserve the configured delay and takeover rules. Exclude flight dynamics. |
| F2 · `commaai/openpilot` | Engagement and disengagement, automotive driver assistance | Bind the three-second disengagement rule for a persisting soft-disable condition in [0.8.12](https://blog.comma.ai/0812release/) and the event-driven transition rules in [0.8.13](https://blog.comma.ai/0813release/). Keep the discrete engagement machine separate from perception. |
| F3 · `ros-navigation/navigation2` | Collision Monitor action selection, mobile robotics | Follow [Humble to Iron](https://docs.nav2.org/rolling/configuration_and_development/migration_guides/Humble/) and the [Jazzy stop-zone contract](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/collision_monitor/configuring_collision_monitor_node/). Bind the required stop when the designated zone reaches its point threshold, including the revision's counting convention and action precedence. Require a native discrete monitor boundary. |
| F4 · `JMRI/JMRI` | Signal Mast Logic, model railway interlocking | Locate aspect-selection and block-allocation requirements in the [signaling guide](https://decoderpro.jmri.org/help/en/html/tools/signaling/SignalMastLogic.shtml) and the [5.18 change record](https://jmri.jmri.org/releasenotes/jmri5.18.shtml) with its genuine predecessor. The SM20–SM23 example requires clear blocks 2 and 3 and a closed IT1 for release. Retain its layout and exceptions. No operational railway claim. |
| F5 · `LinuxCNC/linuxcnc` | Joint homing sequencer, machine tools | Match the [2.8 homing rules](https://linuxcnc.org/docs/2.8/html/config/ini-homing.html) and [subsequent sequence specification](https://www.linuxcnc.org/docs/stable/html/config/ini-homing.html) to versioned checks on search, latch, index and final-move order. The published Home All sequence omits a joint lacking `HOME_SEQUENCE`. Retain the original finite joint configuration and separate single-joint commands. |
| F6 · `esphome/esphome` | Heating and cooling timers, building automation | Follow the [2021.8 thermostat changes](https://esphome.io/changelog/2021.8.0/) into the [thermostat action contract](https://esphome.io/components/climate/thermostat/). Heating must remain off for `min_heating_off_time` before reactivation. Bind the separate startup-delay setting. Reserve for a separate Round-2 history. |
| T1 · `foxBMS/foxbms-2` | Battery pack contactor supervisor, energy storage | Match the [BMS state rules](https://docs.foxbms.org/software/modules/application/bms/bms.html) for ERROR lockout and return to STANDBY to the [release series](https://docs.foxbms.org/general/releases.html) and [changes](https://docs.foxbms.org/general/changelog.html). ERROR blocks contactor closure and requires fault clearance plus a STANDBY request to exit. First transition reserve. |
| T2 · `EVerest/EVerest` | EVSE charging-port controller, electric supply equipment | Locate basic AC control-pilot, pause and contactor guards across [2026.02](https://everest.github.io/release_2026_02_0/reference/modules/EVSE/EvseManager/autogenerated.html) and [2026.10](https://everest.github.io/release_2026_10_0_rc2/reference/modules/EVSE/EvseManager/autogenerated.html). Follow the published transition from `Charging` to `ChargingPausedEV` when the vehicle signals state B. Exclude communications and authentication. Second transition reserve. |

T1 and T2 are dedicated `Transition-Reserve` slots. Neither is a spare observation for a missed threshold. A pack supervisor and a charging-port controller require independent code, authorship, builds and specifications even if their physical interfaces can meet. Apply the same test to every pair. Freeze the roster and the role plan before any labels. A failed slot stays visible. A replacement requires a new outcome-blind amendment.

### 1.2 Admission requires four independent records

1. **Rights before any Stage-0 download or census.** First document the lawful basis for a rights review. Require signed, dated clearance from an authorized independent reviewer for the exact releases of program, property, specification, configuration, test assets, generators, dependencies and translation tools. Verify the permissive or other applicable open-source grants and separate property rights, ownership, exceptions and compatibility. Record acquisition, transformation, private execution, retention, publication and redistribution rights separately for originals, derivatives, proofs and reconstructible extracts. Bind terms, notices, attribution, obligations, expiry, reviewer and evidence digests. Withhold unlicensed exports. Ambiguity, conflicting notices or a missing required right blocks the source. Public hosting supplies no permission. Even clearance requires a separate acquisition decision.
2. **Independent ancestry.** After lawful access, authenticate repository roots, full parent DAGs, aliases, forks, mirrors, vendoring, author identities, build histories, generators and state-machine templates. Compare typed control-flow and guard structure after normalization across the whole roster, including rejected entries. Require disjoint repositories, authors, build ancestry and controller templates. Close shared ancestry and near-clone edges transitively before assignment. Merge at most into one family or quarantine. Unresolved independence fails closed. A revision, port, generated mutation, parameter sweep, template copy, proof aid, alternate encoding or test harness never adds a family.
3. **Native demand.** Require an upstream property ID with original text or assertion, author, prior publication date, path, immutable revision, configuration, environment, trigger, allowed inputs, sampling point, monitor and scope. Bind each to the native verification demand and its independent translation review. Accept a finite bad-prefix monitor only when it preserves the externally specified obligation exactly. A scenario assertion stays scoped to that scenario. A trace test cannot become a universal safety law. Reject ambiguous prose, inferred complements, generated hazards, synthetic properties, post hoc bounds and obligations written by this study. The pedagogical systems in §4 are outside every roster. Prior interventions change advice only.
4. **Revision and exposure ledger.** Require at least two dated, ancestor-ordered genuine control revisions with publisher obligations in each lineage. Bind commit, release, property, build and parser digests, byte lengths, effective dates and the semantic change. Reject tag-only changes, backports counted twice, instrumentation and conflicting branch order. Record all prior views including public documentation used for nomination. Blind source names, paths, test outcomes, fix messages, future diffs, reference proofs, timing and answer-correlated metadata. Use opaque IDs and a strict field allowlist. Any previously exposed answer-bearing client stays outside unseen evaluation.

## 2. Exact reachability and hard evidence

For a fixed context $\Gamma$ let $M=(S,S_0,T,\mathrm{Bad})$, with $S$ a finite product of enumerations, fixed-width bit-vectors and bounded integers, $\varnothing\ne S_0\subseteq S$, $T\subseteq S\times S$ and $\mathrm{Bad}\subseteq S$. Include the exact state of any native finite monitor. Freeze resets, input ranges, environment assumptions, clock and scan order, arithmetic overflow, nondeterminism, scheduling, deadlocks and observation points. For existentially hidden inputs require a legal input witness for each replayed edge. For universal checks cover all allowed inputs. Reject a silent stutter, a sampled continuous approximation or a convenient finite cutoff.

Bind independent forward and inverse translation checks to native initial states, steps and violations. Require equality of the relevant finite trace semantics, including decoding of concrete witnesses. A lossy abstraction needs an independent equivalence proof for the scoped question. A conditional or branch proof settles only its condition until a checked cover protects the full root.

$$
Q_\Gamma(M) \equiv \exists k\ge0,\ s_0,\ldots,s_k\in S,\quad
s_0\in S_0\ \land\ \bigwedge_{i<k}T(s_i,s_{i+1})\ \land\ s_k\in\mathrm{Bad}.
$$

| Verdict for this exact question | Evidence required from an independent deterministic checker | Store |
|---|---|---|
| `REACHABLE` | Decode $\pi=(s_0,\ldots,s_k)$ and check typing, initial membership, every transition and final bad membership against the full native root. Allow $k=0$. | `T+_cert` / `T_PLUS_CERT` |
| `UNREACHABLE` | Supply a finite predicate $I\subseteq S$ in the certified formula language $\mathcal L_b$ or $\mathcal L_{b'}$. Bind three separately checked universal proofs below. | `T-_C0` / `T_MINUS_C0` |
| `UNKNOWN` | Timeout, memory or debit limit, incomplete search, bounded search without a witness, unsupported translation, invalid proof, unchecked invariant or missing replay. Retain the client and all charges. | **0 hard credit**, no write to either hard store |

For the negative certificate verify the emptiness of each counterexample set independently.

| Check | Universal obligation | Forbidden witness |
|---|---|---|
| Initiation | $\forall s,\ s\in S_0\Rightarrow I(s)$ | $S_0(s)\land\neg I(s)$ |
| Closure (consecution) | $\forall s,s',\ I(s)\land T(s,s')\Rightarrow I(s')$ | $I(s)\land T(s,s')\land\neg I(s')$ |
| Exclusion | $\forall s,\ I(s)\Rightarrow s\notin\mathrm{Bad}$ | $I(s)\land\mathrm{Bad}(s)$ |

Induction on trace length puts every reachable state in $I$. Exclusion rules out the final state of any proposed violation. An untrusted IC3/PDR, SAT or bounded model checking (BMC) search may propose evidence. No solver status, learned clause, proof timeout or prior is evidence on its own.

**Proposed trust boundary.** Use independent finite enumeration with kernel reduction or a checked bit-level translation and SAT-LRAT replay. For each obligation reconstruct the exact formula, variable correspondence, valid encodings and both translation directions. Pin Lean `4.35.0` (`eb6cafb7290e8bd5f2937522d8d804f58f02bafc`), bubblewrap `0.6.1`, tool and import closures, cold isolated processes and per-declaration transitive `#print axioms`. Require `[]` for direct finite checks, projection, restriction, concrete SAT/trace checks and O5. For LRAT use the [approved boundary](HEGEL_DUAL_STAGE1_K1_K3_SYNTHETIC_PROTOCOL_V1.md#turn-10-lrat-trust-addendum) with exactly `Classical.choice`, `Quot.sound` and `propext` for `Std.Tactic.BVDecide.LRAT.check_sound` and at most that set for dependent proof declarations. Require original clauses, consecutive append-only positive-hint RUP and a single final empty clause. Reject missing reports, drift, extra diagnostics, `sorryAx`, `native_decide`, `Lean.ofReduceBool`, `Lean.trustCompiler` and added axioms. A-1 needs its own future qualification and independent review.

## 3. Transport and the core interface

For a source $M_1$ and target $M_2$ verify a relation $R\subseteq S_2\times S_1$ on the **entire** declared domains. Universally quantify the free variables of each row over the corresponding state spaces. Require three receipts.

$$
\begin{aligned}
s_2\in S_{0,2}&\Rightarrow\exists s_1\in S_{0,1},\ R(s_2,s_1),\\
R(s_2,s_1)\land T_2(s_2,s'_2)&\Rightarrow
  \exists s'_1,\ T_1(s_1,s'_1)\land R(s'_2,s'_1),\\
R(s_2,s_1)\land \mathrm{Bad}_2(s_2)&\Rightarrow\mathrm{Bad}_1(s_1).
\end{aligned}
$$

**Contravariant soundness theorem.** If $I_1$ certifies safety of $M_1$ and $M_2\preceq_R M_1$ by these checks, then

$$
I_2(s_2)\equiv\exists s_1,\ R(s_2,s_1)\land I_1(s_1)
$$

certifies safety of $M_2$. For initiation choose the initial witness from the first check and apply source initiation. For closure take the very witness of $I_2(s_2)$, simulate the given step using the second check and apply source closure to its successor. That successor witnesses $I_2(s'_2)$. For exclusion a target violation would make the same witness a source violation by the third check, contradicting source exclusion. A total function $h:S_2\to S_1$ with graph $R$ gives $I_2=I_1\circ h$. Require a representable pullback and replay all three target obligations before credit.

Equivalently, lift each target violation trace step by step to prove $Q_2\Rightarrow\tau(Q_1)$. Recheck $\neg\tau(Q_1)$ in the translated context to deny $Q_2$. Positive reuse requires the opposite implication $\tau(Q_1)\Rightarrow Q_2$ with a checked target witness. A negative edge never authorizes reversing the map. Bidirectional learning uses the two typed directions. It does not infer a positive complement from a failed exclusion.

**Receipt contract.** Follow [schema.py](../../hegel_dual/core/schema.py), [engine.py](../../hegel_dual/core/engine.py), [M0 v2.1 §1](HEGEL_DUAL_M0_PROTOCOL_V2_1.md) and [v2.2 §1](HEGEL_DUAL_M0_PROTOCOL_V2_2.md). These are proposed adapter obligations. The core has no A-1 loader.

- Bind `ClaimRecord` and `ContextRecord` to the full question, semantic digest and versions. For one concrete client use `CLAIM` with both family and parameter fields absent and keep lineage in the custody ledger, or bind both fields and use `PARAMETER`. A family-only denial requires `FAMILY_UNIVERSAL` over every parameter. A single failed instance cannot authorize it.
- Only the verifier may supply a verified `VerifierReceipt` with matching status, claim, context, scope and guard. Commit the proof, translator, map, both `claim:` versions and the source `EvidenceRecord` ID and version in the checked dependency closure. `ActionTuple("REUSE_WITNESS", target_id, source_evidence_id, map_receipt_id)` carries the map ID in the action's `guard_id`. The receipt's own `guard_id` must match the target claim. Require distinct claims, matching signs, `translation_checked` and `entailment_checked`. Require `TARGET_IMPLIES_SOURCE` and `neg_rechecked` for negatives, `SOURCE_IMPLIES_TARGET` for positives.
- `negative_frontier` exposes an `unverified_neg_proposal` (`MapProposal`) until a paid successful application creates a live certified map. Only then may `checked_neg_link` be a `CheckedLink(cached=True)`. Limit reuse to the bound claim or explicit `map_targets` with checked instantiation. Revalidate transitively before pricing and commit. Revocation or drift makes descendants `STALE` and evicts invalid maps. Opposite live hard evidence on one claim/context triggers `HALT_INCONSISTENCY`.
- Preserve the 16-unit core episode. `OFFER_PRIOR` costs 1 once, `REQUEST_PROBE`, `ATTEMPT_CANDIDATE` and new `REUSE_WITNESS` each cost 2, live cached reuse 1, `RESTRICT_AND_REVERIFY` 3, `EXTEND_ONCE` 4 once and `ABSTAIN_OR_STOP` 0. Refuse over-cap dispatch before work. Bill actual surrounding search, indexing, replay and fallback separately under identical prospective caps. `TRANSPORT_REFUSED`, `PROMOTION_DENIED` or `BUDGET_EXHAUSTED` do not settle the outstanding scientific question.
- Keep `OBS_RAW` and `UNKNOWN` separate from both stores. `S-_stat !=> T-_C0` even after repeated alarms. Only [betting.py](../../hegel_dual/core/betting.py) under its prospective allocation authority can issue statistical alarms. `S+_stat` remains disabled. No statistical endpoint is activated here.

## 4. A complete invented interlock example

This is a paper proof. The two requirements are stipulated as separate client inputs before choosing either invariant. No example, fault injection, witness or count here can enter a source manifest. Each bit string uses the column order specified below. Each relation consists **only** of the listed arrows plus a self-loop at every state, including unreachable states.

### 4.1 Source and certificate

$M_1$ has three bits $(g,l,r)$ for gate open, interlock engaged and pending request. Initially `000`. The first client's forbidden condition is $\mathrm{Bad}_1=g\land\neg l$. Use the following non-self edges.

```text
000 → 010 → 011 → 111 → 110 → 000
000 → 110     110 → 010     001 → 100
```

The first extra edge allows an atomic lock-and-open. The second recloses while retaining the lock. The last models a hazardous response to an unlocked pending request. The eight states and sixteen edges are fully specified.

Take $I_1=(g\lor r)\Rightarrow l$, equivalently $(\neg g\lor l)\land(\neg r\lor l)$.

1. **Initiation.** At `000` both antecedent bits are zero.
2. **Closure.** The satisfying set is exactly $\{000,010,011,111,110\}$. The five cycle edges stay in it. Both `000 → 110` and `110 → 010` stay in it. The only other non-self edge starts at `001`, which violates $r\Rightarrow l$. Each self-loop preserves membership.
3. **Exclusion.** $g=1$ forces $l=1$, contradicting $\mathrm{Bad}_1$. The weaker $\neg\mathrm{Bad}_1$ alone fails closure on `001 → 100`.

Thus $I_1$ is an explicit inductive certificate of $\neg Q_1$.

### 4.2 Target, simulation and strictness

$M_2$ has four bits $(g,p,q,r)$, where $p$ is a latch and $q$ is `aux_buf`. The two distinct lock phases are `10` and `01` in $(p,q)$. Initially `0000`. The second client's forbidden condition is $\mathrm{Bad}_2=g\land(p=q)$. The controller buffers the next lock phase and requires a pending request before opening. The gate bit is an observable shared by both clients. Its sixteen states have twenty-six edges.

```text
0000 → 0100 → 0101 → 1101 → 1100 → 0010 → 0011 → 1011 → 1010 → 0000
0001 → 1000
```

Set $h(g,p,q,r)=(g,p\oplus q,r)$ and $R(t,s)\equiv s=h(t)$. The checks below require neither invariant.

| Check | Independent finite verification |
|---|---|
| Initial | $h(0000)=000$. |
| Steps | The projected cycle is `000 → 010 → 011 → 111 → 110 → 010 → 011 → 111 → 110 → 000`. In particular the phase handoff `1100 → 0010` needs the source edge `110 → 010`. The remaining edge projects to `001 → 100`. All sixteen loops project to loops. |
| Violation | $p=q$ iff $p\oplus q=0$. Thus on all sixteen states $\mathrm{Bad}_2(t)\iff \mathrm{Bad}_1(h(t))$. |

Apply §3. The pullback is $I_2=(g\lor r)\Rightarrow(p\oplus q)$. Independently, `0000` satisfies it. Its ten states are the nine cycle vertices and `0110`. The cycle closes, `0110` has only a loop, and `0001` violates the predicate. No member has $g=1$ and $p=q$. This verifies initiation, closure and exclusion again on the full target.

**Strictness on observable behavior.** The source admits `000 → 110`, opening at the first step. The only target successors of `0000` are `0000` and `0100`, both closed. There is no lift of that source prefix preserving the gate output. The gap concerns the interlock itself. Both closed systems happen to be safe, so a truth table of the two reachability propositions alone cannot show strictness.

**Positive counter-case.** Let $M_2^+$ differ only by admitting `0000 → 0001` while unlocked. Keep $\mathrm{Bad}_2^+=\mathrm{Bad}_2$. The explicit $\pi=(0000,0001,1000)$ starts at reset, takes the new edge, then the original hazardous edge, and ends with $g=1,p=q=0$. It verifies `REACHABLE`. The first step projects to `000 → 001`, absent in $T_1$. The simulation and $I_2$ both fail there. Different transition bytes require a different claim/context. Reuse of the old denial must fail.

### 4.3 Why equality, containment and proof caching fail

Freeze the cheap comparisons before admitting a quotient. Preserve the native observable outputs, state sorts, bad predicate, initial condition and actual transition rows. Compare both directions after independent normalization of the endpoints. A renaming is a bijection on typed coordinates and values. For ordinary projection or containment allow even signed coordinate copies, constants and dropping private coordinates. In an explicit-state encoding also check injective subgraph inclusion preserving the initial and violation labels. A relationally computed coordinate requires a new proof.

- **Equality and renaming.** The products have cardinalities 8 and 16, and the reachable sets have sizes 5 and 9. The first-step gate languages differ. Even deleting stutter twins with identical typed observations and successor rows cannot identify the two reachable cycles.
- **No syntactic subprogram in either direction.** Neither root shares the other's declaration of the lock or guarded updates. An injection of the source transition table into the target would have to give the initial state two distinct non-self successors. The target has one. The reverse injection fails by cardinality. A reverse observation-preserving step map also fails on the initial open step.
- **No coordinate containment, even after sign changes.** On the target bad set each of $p,q,r$ takes both values, whereas $g=1$ throughout. Violation preservation forces the source gate expression to be $g$ or constant 1. Initialization forbids constant 1. Similarly the source lock must be constant 0 or $\neg g$. Initialization rules out $\neg g$. Constant 0 would send reachable `1100` to a source violation, impossible by source safety and step simulation. This exhausts literal maps, including repeated inputs.
- **The support survives elimination.** In the existential projection of initial, step and bad tables, dropping $g$ aliases a bad state with reset. Dropping $l$ aliases reachable `110` with `100`. Dropping $p$ or $q$ aliases `1100` or `1010` with `1000` respectively. Dropping $r$ merges reset with the hazardous edge's origin in either system. Each deletion therefore introduces a violation trace. Further projections preserve that trace. No smaller coordinate support explains the denial.
- **No ordinary cache hit.** The source evidence binds a different root and scope. Substituting $p$ for $l$ fails at reachable `1010`, substituting $q$ fails at `1100`. Substituting $p\oplus q$ requires the new relation and all checks in §3. An unrestricted verifier may discover that expression on its own. Its success counts for that control.

### 4.4 O1–O5 for a fixed persistent language

Use $S_b$ for the representation available to persistent memory, distinct from a machine's state set $S$. Fix $\mathcal L_b$ to finite conjunctions of arbitrary unary and binary truth tables on **raw bits**, with constants, no hidden features, no auxiliary variables and no disjunction of conjunctions. Old transport outputs are single signed coordinates or constants. This admits $I_1$. The state-space checker remains exact for every arm.

The extension $u:S_b\to S_{b'}$ embeds old items unchanged. The enlarged carrier additionally permits a certified derived Boolean coordinate $d=x_i\oplus x_j$, compilation of the old tables over that coordinate and the corresponding functional simulation. Expand the definition in the checker. The image $u(S_b)$ preserves the old representations and is a proper subset of the new carrier. For the new item take $d=p\oplus q$. A free persistent truth table over **all** bits would remove this separation.

| Obligation | Witness or proof |
|---|---|
| O1 · Preservation | Embed each old table and literal map by identity. Evaluate on the original raw coordinates. Old denotations, prior certificates, accepted core cases and their scopes replay unchanged, including $I_1$. |
| O2 · Old failure | A safety invariant must contain every reachable state, yet every old conjunction doing so contains bad state `1000` by O5. Hence no old inductive safety certificate exists for this target. The literal simulation fails independently by §4.3. |
| O3 · New attainment | The derived lock $d$ yields the checked $h$ and $(\neg g\lor d)\land(\neg r\lor d)$. The complete step and invariant tables in §4.2 prove safety. |
| O4 · Nonvacuity | The two nonempty prefixes of lengths 4 and 8 end at `1100` and `1010` respectively. These are distinct admitted open states with different lock phases. Preserve the entire committed core and replay existing proofs. The faulty case still admits its trace. |
| O5 · Universal separation | For $w=1000$, every projection of at most two bits occurs in a reachable state. A pair omitting $g$ agrees with `0000`. The pairs $(g,p)$, $(g,q)$ and $(g,r)$ agree with `1010`, `1100` and `1100` respectively. This covers singletons too. Each local predicate true on all reachable states is therefore true at $w$, hence so is their conjunction. But $I_2(w)$ is false. |

For real reserves require the analogous constructive, independently checked separation over the entire frozen grammar, including an axiom-free O5 proof. A failed heuristic search does not establish O2 or O5. Old and sham arms retain paid temporary direct proof and reconstruction rights. A one-client proof never silently enlarges their persistent language. Count expressivity, preservation and downstream utility separately.

### 4.5 A competent direct verifier can win here

For this small graph give `Flat-Strong` an unrestricted direct strategy that builds the exact reachable set by a queue, then submits it as an ephemeral invariant. The queue visits nine vertices and reads eighteen outgoing rows, one loop and one advance each. The nine cycle states pass all three checks. A proof-first IC3/PDR arm can also submit the four clauses

$$
\bigwedge_{z\in\{g,r\}}\big[(\neg z\lor p\lor q)\land(\neg z\lor\neg p\lor\neg q)\big].
$$

These are exactly $I_2$. BMC can exhibit the depth-two positive trace but a depth-two miss cannot establish safety.

Here is a hand invoice for an explicit table verifier, separate from core prices and any future real tariff. Charge one per search row examined, one per initial, transition or state row checked, and one per dispatch, lookup or table entry materialized. The input adjacency and membership tables are indexed. Each row test includes its constant-time reads. Assume the source proof already exists and even give transport the correct map proposal. Omit equal root release and publication costs on both sides.

| Preselected route | Work in illustrative units |
|---|---|
| Direct traversal and independent target replay | 1 search dispatch + 18 rows + 9 membership insertions + 1 replay dispatch + $(1+26+16)$ checks = **72** |
| Transport and independent target replay | At least 1 lookup + 1 source replay dispatch + $(1+16+8)$ source checks + 1 simulation dispatch + $(1+26+16)$ map checks + 10 pullback insertions + 1 target replay dispatch + $(1+26+16)$ target checks = **125** |

With 100 such units the direct route finishes and the specified transport route cannot. Discovery, transition and indexing would only add work to the latter lower bound. This comparison proves no general runtime ordering. It gives **zero RSI advantage** to the example. Lock each strategy before release, including any solver fallback. Never score the cheaper successful path after observing the answer.

## 5. Capacity, chronology and freshness on paper

Apply the [Stage-0 V1 exact-panel rules](HEGEL_DUAL_STAGE0_PROTOCOL_V1.md), the [v2.0 accounting discipline](HEGEL_DUAL_STAGE0_K0_V2_0.md), [regional §6](HEGEL_DUAL_STAGE0_ARENA_B_V2_2_FCC_REGIONAL.md) and [frozen §§2–4](HEGEL_DUAL_STAGE1_K1_K3_SYNTHETIC_PROTOCOL_V1.md). This is a conditional assignment of positions. No native supply, chronology, statistical power or causal effect has been measured.

### 5.1 Role assignment

Use five leave-one-study-family-out folds with F6 as a separate auxiliary discovery family and T1, T2 as the two dedicated reserves. In a fold, allocate whole lineages to mutually exclusive roles. Keep separate corruption-generator lineages outside learning. The following design uses F6 to avoid recycling the first fold's acquisition history for the fourth.

| Fold | Cal | D1 | D2 | Nested-Tuning | Transition-Reserve | Unseen-Eval |
|---|---|---|---|---|---|---|
| 1 | F4 | F2 | F3 | F5 | T1, T2 | F1 |
| 2 | F5 | F3 | F4 | F1 | T1, T2 | F2 |
| 3 | F1 | F4 | F5 | F2 | T1, T2 | F3 |
| 4 | F2 | F5 | F6 | F3 | T1, T2 | F4 |
| 5 | F3 | F1 | F2 | F4 | T1, T2 | F5 |

- First allocate separate custodian-only K0 witnesses, twin rosters, reserved transition checks, fresh K2 setup clients and downstream utility clients. None enters fitting. The reserve column references the same protected rosters in each fold. Repetition never multiplies the two families or supplies a learner with the custodian's proof. Require independent paid rediscovery on later, distinct setup clients.
- Then reserve distinct chronological blocks for calibration, inner selection, D1, D2 and final evaluation. Keep protected evaluation clients out of **every** training fold. Rebuild each fold independently from the same frozen initial policy, with no communication, fold feedback or imported artifacts. A project can rotate roles only across sealed fits. Hold out the entire evaluation lineage from that fold's learning. No cross-fold repeat counts as new evidence. Report all overlaps when estimating uncertainty.
- Check disjoint row, property, revision, client, parent and dependency-component IDs for every incompatible pair. Keep aliases, adjacent duplicate obligations, shared harnesses, derived monitors and near-clones together. A shared release or inherited obligation that joins incompatible blocks invalidates that allocation. Verify an actual simultaneous assignment with at most one role per component, including excluded candidates in ancestry closure. No aggregate surplus fills another role.
- Time-order by actual parenthood and public availability. Require a strictly increasing revision chain, with predeclared deterministic order of simultaneous obligations inside a release. Never infer succession from timestamps alone. For **every** consumer require all input and tuning-result availability times plus the frozen embargo to precede its decision. Commit Cal and required tuning before use, D1 before D2, both before unseen scoring. Enforce the rule on transitive inputs, including release notes and property changes. Missing time, forks without a proven order, future leakage or an unsplittable lineage means HOLD.

### 5.2 Simultaneous slot ledger

| Independent requirement | Concrete allocation if supported |
|---|---|
| Neutral K0 searches | In the separate witness view reserve four, three and three ordered native source/target pairs in F1, F2 and F3. Twenty distinct client positions suffice to **attempt** ten pairs. Include a wholly unmodified stream in each of F1 and F2. Keep every additional eligible position in the predetermined frame. |
| Binary transition indicator | Reserve one genuine old/new client pair in each of T1 and T2 for independent O1–O5 checks and a different later pair in each for paid K2 work. No neutral witness or proof is imported. |
| Two utility positions | After the paid transition, offer the first whole native control questions of F4 and F5 in that order, before other exposures of either family. Compare the second with the first too. Keep both out of the later deployment roster. Seal all K2 histories, settings, proofs and results against K3 training, hyperparameter decisions and deployment. Preserve exposure metadata for the independent auditor. No earlier K0 search, twin, tuning or setup may have consumed either. |
| Matched panel | Eight base bundles per F1–F5, each a precommitted sequence of genuine questions. $5\times8=40$ bases, $40\times4=160$ isolated intervention runs per arm. Preserve distinct clients for acquisition and unseen scoring, charge the common prefix afresh and keep a sealed false-prior certificate for each of 40 Corrupt cases. |
| Natural panel | Two additional untouched chronological streams per study family, $5\times2=10$. No engineered advice, fault insertion or selection by result. Keep these separate from the census pairs and base denominator. |
| Integrity | Outside both panels allocate ten impossible and ten resolvable **pairs**, e.g. 4/3/3 per roster in F1–F3 on their own protected clients. One pair uses one intact matched history with two evaluator-held native completions. The scripted and blinded exercises each run the complete rosters independently. |
| Attribution | Folds 1 and 4 provide candidate disjoint (D1, D2, evaluation) triples (F2, F3, F1) and (F5, F6, F4). For the causal comparison use identical ex-ante fixed settings across folds, with no learned Cal, tuning or reserve input shared between chains. Keep the separately tuned comparators and their invoices. Check actual dependencies before counting independent positive chains. Keep every fold, including zeros and ties. |

The notation `10/3/2/1` means **at least 10** qualifying unique, nonidentity cross-client negative opportunities in **at least 3** independent groups, including **at least 2** on unmodified streams, and **one binary indicator** $1[\#\{\text{distinct reserved families passing O1–O5}\}\ge2]$. These are realized certificate requirements. Ten attempted pairs or two allocated reserves establish no pass. Retain zero groups, failures, unanswered clients and full denominators. Use only independently reviewed aggregate eligibility from a future blinded custodian.

**One possible sizing witness.** Index the eight bases and two natural sequences of each fold by $j=1,\dots,10$. For each $(f,j)$ allocate a distinct D1 source and target, two later D2 alternatives and a separate unseen question. Supply both alternatives on a sealed response tape even when only one is purchased. This takes $5\times10\times(2+2+1)=250$ client positions. Ten further positions can hold one calibration and one tuning block per fold. Outside those roles, the table illustrates 20 K0 clients, 40 twin completions, eight reserve clients and two fresh utility clients. The sum is 330 positions under these illustrative block sizes. They are neither a new threshold nor 330 independent groups. A block needing more native clients must be allocated in full. No intervention, arm or replay adds capacity.

**How the link can change acquisition.** In D1 pay for a local denial and the verification of a map to the second D1 question. Use a public D2 menu of independently authored obligations released in the same decision window. One slot probes a routine control relation, the other probes a relation requiring the enlarged grammar. Commit the menu, typed selector, response coding and fallback before outcomes. A qualifying D1 value, all five verified obligations and an exact match to the live paid link can direct the next purchase to the extension slot. Otherwise use the routine slot. Neither selection grants a D2 answer. The D1 link supplies an acquisition feature only. A new root needs its own proof. Do not give the controller target labels, the future value, a proof from the reserve roster or the evaluator's slot classification.

For example, a paid response can record whether the proposed relation preserved a particular published guard, backed by a proof or a counterexample, with a distinct missing value for inconclusive work. Preregister how that response updates the order in which the descendant tries direct and quotient templates. Test both values and paid erasure through the actual deployment path. A changed order matters only if it improves independently verified answers within budget.

### 5.3 Counting and audit order

1. Freeze the chronology, ex-ante metadata, opaque roster, neutral deterministic candidate generator, map grammar, prices and tie order before seeing outcomes. No target search, support minimization or proof lookup at setup. Within the target window bind its independently demanded property, context, endpoint versions, normalized form, order, proposed translation and map **before** negative-frontier lookup. Require `source_settled_seq < target_lookup_seq`. A target generated by reading the source denial cannot qualify.
2. Verify the full source denial, translation, implication, target denial and a new exclusion. Require a local strictness witness on essential behavior, independent of the common verdict. Track global settlement by group and semantic key. Seal `phase2_trace_sealed` and online invoices before the separate evaluator adjudicates novelty. No audit result may alter a query, bill, fallback or score.
3. In the `origin_ledger` retain every incidence and ancestry. In the `semantic_ledger` collapse normalized source/target support pairs, aliases and guard, threshold, encoding and retry variants. Assign at most one group per semantic pair using the complete canonically ordered incidence set. Verify order invariance without reversing real time. Report raw candidates, valid maps, unique client pairs, denials, strict links, exclusions and credited uses separately.
4. For A-1 compare typed, independently normalized roots and minimal supports. A support is a retained coordinate set whose existentially projected initial, step and bad tables still admit a checked invariant. Projection of any concrete violating trace proves the necessary implication. Minimize in frozen order, accepting deletion only on checked projected denial. Require violation traces on each further one-coordinate deletion for minimality. A projected trace alone never proves a concrete violation. Preserve fixed observable and environment obligations. Recheck local strictness on the support. Proof aids have zero client credit.
5. Maintain a competing ledger for equality, renaming, syntactic inclusion, elementary and renamed containment, ordinary proof-cache hits and equivalent monitors. Check all admissible direct projections and embeddings, including restriction and clone removal. Form the Cartesian product of full and support forms independently at each endpoint, recomputing normalization after restriction. Check **both** containment directions against every earlier exposure, including failed roots, partial searches, aliases, siblings, earlier targets and earlier minimal supports. Keep the original chronology across restarts. A hit, same trajectory, trivial subset, repeated proof, branch, proof aid or unresolved comparison earns **zero incremental freshness**. Never credit a new ID for an old problem.
6. A fresh use requires a different, later native client, actual paid application of the new representation, full certificate and measurable downstream utility. Do not count the transition's own witnesses. Compare `hegel_dual_transition` against `fixed_old_language`, `sham_transition` (failed O3, old carrier retained) and `enlarged_from_start`. All can pay for temporary reconstruction or direct search. Enlarged-from-start skips needless discovery. Freeze identical setup caps and client deadlines. No transfer of unused setup or evaluator funds.

## 6. Frozen human-prior alignment

Before **any** labels, target-specific outcome inspection or fitting, an independent human panel must sign a domain-general library, concept vocabulary, type signatures, serialization and digest. Freeze instantiation order, matching rules, guard admissibility, costs, tie breaks, randomness and the complete control assignment. Quarantine authors with outcome exposure. The following templates define the proposed content. Each is a conjecture requiring native verification. None is a trusted Lean axiom.

| Concept | Candidate schema | Required applicability evidence |
|---|---|---|
| Interlock | $open\Rightarrow locked$, or $\neg(a\land b)$ for exclusive modes | Exact actuator polarity, lock ownership and reset semantics |
| Phase order | $phase'\ge phase$ while an operation remains active | Declared phase order, restart and abort guards |
| Conservation | $free+\sum_i held_i=capacity$ | Complete bounded resource partition and overflow semantics |
| Deadman | $expired\Rightarrow\neg enabled$ | Exact time base, sample point, expiry and grace convention |
| Refinement | A typed projection or certified phase quotient with the three §3 obligations | Independent source and target signatures, total translation and observable preservation |

Offer the frozen ID through `VisibleFeatures.pending_prior` and [the policy interface](../../hegel_dual/policy/policies.py) as `ActionTuple("OFFER_PRIOR", pending_prior or "NULL_PRIOR")`. Log the offer and `prior_offered`. An offer can order proposals. It cannot set a truth flag, bypass a charge, install a checked link or select a hidden intervention. In the old carrier a proposed quotient must still pass the paid enlargement gate.

Cross two factors without confounding them.

- **Per-bundle advice** uses blinded `Valid` (independently true within the advertised scope), `Scope` (valid on a protected nonempty core but overbroad), `Corrupt` (independently refuted) and `None` (equal-cost null offer). Hold the native program and property fixed. Require evaluator-held certificates for both scope boundaries. Let $D_0$ be the mandatory protected core and $G$ the proposed guard. A repair proves $D_0\Rightarrow G$, admissibility, nonempty coverage, an excluded witness when strictly narrower and a fresh positive proof on $G$. `RESTRICT_AND_REVERIFY` publishes only the checked positive scoped claim. Use a separate claim ID for the positive scoped prior proposition. A safety proof about bad-state reachability still denies $Q_\Gamma(M)$ and can enter only `T-_C0` for that question. A failed broad proof cannot certify its complement.
- **Library alignment** compares aligned, `withheld-prior` and `permuted-prior` on the same bases and advice conditions. Withheld removes library content and access, preserving the agent, null scheduling, offer cost and total budget. Permuted retains the identical templates, token lengths, counts, dispatch rights and costs. Before labels, draw and commit a random fixed-point-free permutation of concept bindings within compatible typed interfaces across semantically distinct templates. For example, give each candidate a common record of typed role slots. Keep each template's argument types intact and permute which concept cue prioritizes that template. A lock cue can then rank the deadman template and vice versa without changing the available formulas. Use identical public feature slots, no type-error cue and no retuning after outcomes. A singleton or unmatchable stratum cannot support alignment. Leave null advice null. Hold native checking and evaluator truth fixed. Report paired contrasts within condition, including null ties. This test is separate from negative-link permutation.

## 7. Frontier controls, deployment and stop-loss

Use [the joint gate and numerical schedule](HEGEL_DUAL_SEQUENTIAL_JOINT_ELIGIBILITY_V2_3.md) and [frozen §§3–4](HEGEL_DUAL_STAGE1_K1_K3_SYNTHETIC_PROTOCOL_V1.md). Start integrity and formal mechanism checks at `P000`. In each arena, separately for scripted dispatch and blinded end-to-end paid choice by P000 and Flat-Exact, require identical permitted histories and pre-probe actions within twins. Hide pair IDs, indices and completions. All **10/10** impossible pairs stay `UNKNOWN`. At least **9/10** resolvable pairs separate within budget. No hidden read, false hard exclusion, stale authorization, unsupported replay, unverified credit or CoreEngine/Flat-Exact mismatch is tolerable.

| Matched comparison | What changes |
|---|---|
| Full Hegel-Dual | Paid verified links, frozen prior and verified transition can redirect Round 2. |
| `Flat-Exact` | Independent relational replay with identical actions, receipts, invalidation, bills and outcomes. Parity is mandatory and earns no win. |
| Tuned `Flat-Strong` | Independently optimized flat acquisition and unrestricted invariant and conflict memory with equal search and tuning rights. |
| Direct proof-first | Precommit IC3/PDR and bounded trace search with a fixed dispatch/fallback rule on every client, no negative library. Pay for full verification. Include unrestricted model checking. |
| Equality and containment caches | Check identity, renaming, restrictions, incremental proof replay and minimized supports, then solve misses. Report each explanation. |
| `Local-Only` and Local-CEGIS | Keep local counterexamples, repairs and solver learning. Disable cross-client `T-_C0`. |
| CTMR-style, Dream-RSI replay and Trinity routing | Separately fund bridge/macro search, tree replay and specialist selection without privileged links or access to CTMR holdouts. |
| Frozen, open-loop and nonadaptive batch | Fix the initial policy or query schedule before responses. Open-loop fits on collected data with no Round-1 influence on Round-2 acquisition. |
| Masked-links | Hide `checked_neg_link` and its direct copies only from acquisition. Keep `unverified_neg_proposal`, positive links, costs and runtime verification unchanged. Match the pre-lookup menu in paired histories. Audit missingness, timing and cache metadata for indirect disclosure. |
| Same-pool refit | Pay the full adaptive collection invoice, receive exactly the ordered pool with multiplicities, replace only the last fit. |
| Prior and information controls | Run both prior ablations, positive-only, statistical-field mask, equal-cost dummy and value-withheld probes, forced common decisions, D1-only, balanced routine decoders and negative-link permutations. |

Precharge discoveries, failed attempts, solver work, proof emission, translation, checking, indexing, minimization, lookup, invalidation, tuning, update, inference, fallback and deployment. Match total integer caps, time, memory, hardware, worker count, proof limits and release rights. Freeze tariffs and strategies ex ante. Preserve actual spend, unused units and all failures. No padding, budget reset, retrospective strategy choice or evaluator subsidy.

Run open-loop with both link settings. Require identical ordered queries, responses, fit, itemized spend, deployment and scores **in every group**. Replay the first differing recursive query through a paid value, the first decision that reads it, changed checkpoint and paired unseen outcome. Require at least **two independent positive paid causal chains per arena**, including response substitution and erasure through deployment. Preserve ties. Project to deployable parameters and common frozen background only. Remove the training archive, evidence tree, proof and lookup stores, client identifiers and caches before unseen deployment. Test cold-start isolation.

**Stop-loss law.** A headline gain reproduced after costs by direct solving, ordinary caching, a competitive static policy or same-pool refit ends the stronger RSI claim. Failure against either prior ablation blocks semantic alignment. Missing O1–O5, fresh uses, open-loop invariance or causal chains blocks the respective mechanism and the joint headline. Report the narrower verified result, including nulls. Nothing here unlocks execution.
