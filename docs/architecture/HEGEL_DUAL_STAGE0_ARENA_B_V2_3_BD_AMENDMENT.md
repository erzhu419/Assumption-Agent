# Hegel-Dual Stage 0 · Arena B v2.3 · FCC BD valuation and CPLEX-free clearing amendment

**Cycle 34 · Workstream B2 · 23 December 2026 · Prospective paper specification**

```text
ARENA_B_V2_3_BD_AMENDMENT_STATUS = DESIGN_ONLY
FCC_PUBLIC_BD_AMENDMENT = ADMISSIBLE_IN_PRINCIPLE
FCC_SIMULATOR_EXECUTION = HOLD
FCC_REAL_REQUEST_GENERATION = HOLD
CUDF_STREAMING_MANIFEST_SCAN = HOLD
K0_V2_JOINT_VERDICT = HOLD_PERMANENT
K0_OPPORTUNITY_CREDIT = ZERO
K1_K3_UNLOCK = HOLD
LIVE_LLM_SPEND = ZERO
```

[Turn 13 §3.B](../../workflow/05_handoff/attachments_turn13_real_killscreens_promptonly/Hegel_Dual_T13_Independent_Ruling.md) and [Turn 14 §2](../../workflow/05_handoff/attachments_turn14_cycle33/Hegel_Dual_T14_Independent_Ruling.md) authorize design in parallel with B1. Every imperative below is a condition on future, separately authorized work. This amendment authorizes **no** acquisition, population read, implementation, Java or Gradle use, simulator installation or execution, valuation generation, solver run, real request collection, nomination, census, reservation or release. All tests below are prospective.

## 1. Authority, evidence and estimand

| Binding record | Exact identity |
|---|---|
| Upstream revision | `newmanne/SATFC @ 13d57ca964a0f255550d654e5c567a5953e4791c` |
| [Regional specification v2.2](HEGEL_DUAL_STAGE0_ARENA_B_V2_2_FCC_REGIONAL.md) | SHA-256 `fb8d57c3263c4ba84cb5909506511d2b32eaf505a018bb2d21c931c13170b6af` |
| [Static topology probe](../../hegel_dual/stage0/arena_b_v22_fcc_topology_probe.py) used for paths and policy | SHA-256 `84d4d378e2ea3f2a6067d822aa9c3fda4214baa450190c229d79837db1c301f8` |
| Turn 12 signed historical FCC topology receipt, authenticated in Turn 14 §1 | SHA-256 `766ffb84c1ef26e033eb7dd1c9dd160ea8b3ebdb179c00467c756c6307b448b4` |
| Turn 13 independent ruling | SHA-256 `a026fb01e8dbf5bf79aad338268d1e9dfed5efdb67f69e26430a907f9f4ca9b2` |
| Tier-2 Turn 14 independent ruling | SHA-256 `3d11643531610b9be01f4a24f5f3545c06a4ed0930ad06ce239aaebf20a33af7` |

Preserve `SCALE_HOLD`, the original false fallback flag, **63/66** compatible pairs, independence number `alpha=10`, 483 compatible five-subsets overall and **378 certain compatible five-subsets** excluding uncertain `region_08`. These are static results. Preserve the receipt unchanged. No result here authenticates additional columns, new trajectories, host access or scale suitability.

The estimand is **simulated regional generalization under the BD population-valuation regime**. Compare arms on identical chronological native feasibility requests in each held-out region, generated externally by one common deterministic procedure. Geography and independent parent streams vary. The national tables, valuation law and controller are shared. The five regions do not supply five independent projects. Historical FCC bidder valuations remain unpublished and sealed. No inference to actual bids, participation, auction welfare, historical clearing, live policy effects or a national packing follows.

This proposal sets `-POP-VALUES` on, replaces the rank-based `-VALUES-SEED` rule with §3.2 and replaces the commercial clearing path with §§5–6. It retains the geographic policy, full-participation intent, 20 trajectories per center, native proof obligations, blinding, accounting and subsequent gates of v2.2. The price rule and open controller below define a prospective mechanism. Any claim of equivalence to upstream behavior needs separate evidence.

## 2. Population model and mandatory pre-implementation audit

### 2.1 Source trace and precedence

Turn 13 §3.B supplies the following trace at the pinned revision. Paths in this table are relative to `simulator/src/main/java/ca/ubc/cs/beta/fcc/`.

| Source location | Required interpretation and control |
|---|---|
| `simulator/parameters/SimulatorParameters.java:423-435` | With population mode selected, initialization constructs `PopValueModel2`. Trace the actual factory, arguments, defaults and side effects through to each valuation call. |
| `simulator/station/CSVStationDB.java:44-59` | The station database reads the station record from `station_info.csv`. Trace `FacID` and `Population` through parsing, storage, any conversions and the getter used by the model. |
| `simulator/valuations/PopValueModel2.java:48-74` | The active model samples embedded parametric distributions and multiplies by station population. In schematic units the base product is persons times value per person. Its parameter source is the embedded code, so `popValues.csv` is bypassed. A similarly named file supplies no authority for constants or values. |
| `simulator/utils/SimulatorUtils.java:210-254` | Dispatch checks for an explicit value file before reaching the model path. A supplied file therefore takes precedence even with population mode enabled. Reject the override before dispatch and verify the branch actually taken. |
| `simulator/parameters/SimulatorParameters.java:829-837` | Historical loading can occur independently of the historical participation choice. Make the loader unreachable even at startup with historical participation disabled. |
| `simulator/MultiBandAuctioneer.java:561-578` and `vcg/VCGMip.java:275-280` | Replace the initial clearing call and CPLEX-dependent solve, including downstream calls and fallbacks, with §§5–7. |

This is a ruling-based trace. The permitted evidence does not supply the Java source bytes, numerical distribution constants, population column digest or rights grant. **Audit status is OPEN.** Before implementation approval require a separately authorized, independently signed code-and-input audit. Bind the upstream tree, exact path, Git blob SHA-1, byte length, SHA-256, line range, source expression and consumer of every entry point, helper, dependency, resource and transformation in the transitive input path. Reconcile the probe's warning about removal of unvalued stations at `SimulatorUtils.java:244-275,370-377`. A mismatch, unresolved default or untraced branch means `STOP`.

### 2.2 Byte identity, column identity and station conservation

These are whole-file pins from the probe. No population values were projected by the topology authorization. It allowed only `FacID`, `Country`, `City`, `DMA`, `Eligible` and `Channel`. `Population`, `Call`, `Lat` and `Lon` were sealed.

| Upstream path | Bytes | Git blob SHA-1 | SHA-256 |
|---|---:|---|---|
| `simulator/src/dist/simulator_data/station_info.csv` | 234,166 | `941cb67b12ea5a5b9758e6d3da6676fa1721a018` | `15fac0678d5f7021e2d1c9be98c3307da117f826b438ec3ee9ada84b34578ff1` |
| `simulator/src/dist/simulator_data/interference_data/nov2015/Domain.csv` | 326,806 | `ef8deaeaa397218568004647595028e0e5727be7` | `a27d424585b66fe3941c1dcca41caff41bbe9862ec16202bcb1288470670386c` |
| `simulator/src/dist/simulator_data/interference_data/nov2015/Interference_Paired.csv` | 36,700,958 | `3667ba2ef2d2167104d9ec4be79a5001a24ff1e1` | `6ecd6cf78a56720ae65409e931a7bca7ba5bf9942a610dd564fd3f6057499078` |

The separately authorized audit must demonstrate all of the following before population can enter the model.

1. Authenticate exact bytes, including original line endings. Verify each Git object against the tree and the hash of ASCII `blob`, one space, the decimal byte length, a NUL and the raw bytes. Freeze encoding, BOM policy, CSV dialect, header order, column ordinals, null grammar and parser digest. Reject malformed records, duplicate headers, ambiguous keys and width changes.
2. For **each** consumed population or metadata field bind its parent path and both file hashes, exact header, column ordinal, upstream units, reference vintage, derivation and every consumer. Additionally pin SHA-256 and Git-style blob SHA-1 of a canonical projection per column. Encode the header pair and then all `[FacID, field]` pairs in increasing integer ID order as compact UTF-8 JSON arrays, one LF-terminated array per line, no ASCII escaping of non-ASCII characters. Use original decoded field strings before numerical conversion and retain the raw-file binding. Bind the eligible projection separately. Column digests must be computed under new authority. A file hash cannot stand in for a column digest.
3. Require a **2,990/2,990 exact join** of unique positive integer `FacID` values to unique domain IDs, both set differences empty, with all interference station references accounted for. Reconcile the v2.2 counts of 101,868 domain entries, 2,575,466 distinct undirected in-domain bans and 200,827 separately recorded out-of-domain references. Preserve orientation diagnostics and every one-sided active ban.
4. Reproduce the probe's ordered exclusions for non-mainland DMA, ineligible US station, Canada and no pre-cap UHF domain. Report both disjoint and overlapping counts and ID-set digests. Require **1,407** mainland eligible US stations with a domain intersecting $\{14,\ldots,51\}\setminus\{37\}$ before the cap. Home channel and domain eligibility are separate fields. The 2,990 and 1,407 counts are acceptance targets. Neither establishes population completeness.
5. Require exactly one positive integer **population count in persons** for each of the 1,407, with no scaling to thousands, households or audience weights. Validate a decimal integer token and round-trip it without loss through the audited parser. Any missing row or field, blank, sentinel, NaN, infinity, malformed, fractional, negative, zero or overflowing eligible population means **`STOP`**. Record excluded-row missingness separately. No imputation, clipping, substitution, resampling, reweighting or station deletion.
6. Reconcile immutable ID sets at join, eligibility, each geographic pass, model input, profile output, controller entry and native capture. Record every predeclared set difference and reason. Require exact equality across valuation and controller boundaries for the same footprint, one complete profile per included station and **zero valuation-induced or silent drops**. A lawful off-air choice retains its station record. An empty domain cannot justify deleting a station.

### 2.3 Numerical contract and unresolved source facts

The audit must provide a machine-readable parameter table with exact literals, types, units, operation order, branch predicates, arguments, defaults, source pins and independent reviewer signatures. No numerical placeholder, implicit library default or empirically fitted substitute may pass.

| Component | Evidence and acceptance rule |
|---|---|
| Embedded BD law | Enumerate every distribution family, mixture weight, parameterization, support, dependent or shared factor, transformation, band multiplier and population multiplication. Trace each random variate and every mapped output. Freeze library versions, precision, exceptional cases and deterministic reference vectors for later synthetic conformance. |
| Noise and tails | Specify additive or multiplicative placement, magnitude, correlations, endpoint convention, truncation bounds, rejection and redraw limit, rounding before or after each operation and overflow behavior. Record a source-proved absence explicitly. No additional noise, tail trimming or outcome-based redraws. Exhaustion or nonfinite output stops the parent. |
| Money | Prove the upstream currency, base year if applicable, per-person multiplier and exact conversion to USD, including any thousands or millions factor. Preserve upstream quantization. At the controller boundary convert the final audited amount $v$ in USD once to integer cents $V=\operatorname{roundEven}(100v)$, nearest with ties to even, using the exact rational representation of the final value. For binary outputs bind the bit pattern and decode it exactly. No float-based comparison or further rounding of differences. |
| Commercial status | Authenticate the commercial/non-commercial mapping, definitions, provenance, effective date, source columns, missing codes and effect on all model branches. Require complete unambiguous eligible coverage for every required field. If unused, prove non-use. Never infer status from a call sign, city or population. |
| Participation and volumes | Audit probabilities, offer eligibility, full-participation adjustment, volume formula, normalization, units, band weights, opening prices, cap and target schedule, including every upstream default. Distinguish payment weights from physical spectrum. Reconcile each with the proposed controls in §§5–6. Record every deliberate replacement. Unresolved dependence on private inputs blocks approval. |

The authorized audit must establish the exact numerical model before implementation. Subsequent invented-input conformance tests must reproduce intermediate draws, units, rounding boundaries, metadata branches and failures before execution review. A change of law, conversion, input or commercial classification requires a new commitment and review.

### 2.4 Hard disabling controls

- Allow only the audited population branch. Reject the presence of any explicit value-file argument, `SATFC_VALUE_FILE`, config entry, environment override, inherited descriptor, alternate provider, cached profile import or fallback, including empty or default aliases. Exclude `popValues.csv`, max-CF/stick alternatives and historical files from the input mount and classpath. Disable historical participation and remove the historical loader path.
- Before implementation approval inspect the entire source call graph and AST, including initialization, static constructors and error paths. Before execution approval independently inspect the resulting bytecode and packaged resources. Require no reachable forbidden loader, hidden resource, reflective dispatch, native escape or CPLEX binding. Unresolved dynamic dispatch fails closed.
- Require an external deny-by-default runtime guard from process creation through all descendants. Permit only digest-bound inputs, necessary pinned runtime files and the parent's private output. Block network, unapproved paths, symlink escapes, inherited input handles and classpath/resource aliases. Trace file opens, mappings and resource resolution with independent reconciliation of attempted and successful access. Require **zero historical file opens**, zero attempts, zero overrides and positive evidence of the active model. A missing event, trace gap or forbidden attempt invalidates the run even if blocked.
- Qualify startup with historical participation disabled, poison paths, explicit-file precedence, environment/config injection, a renamed resource and a missing population using invented inputs only. Each forbidden path must fail before valuation. A clean control must demonstrate that no historical loader runs.

## 3. Parent identity, randomness and regional isolation

### 3.1 Geographic and ancestry checks

Retain the v2.2 roster order and opaque IDs `region_01` through `region_12`, one link, `nov2015`, Canada excluded, UHF only, VHF inclusion off and maximum channel 36. Use exact uppercase city equality. State is diagnostic. Reconstruct the pre-cap one-hop footprint and then the one-hop footprint inside it after intersecting domains with channels 14–36. Retain all outside partners in the national comparison. Report planned footprint differences separately from station loss. Quarantine the Portland homonym **`region_08`** throughout. Exclude all empty, uncertain or unresolved candidates. No spelling, state, radius or roster repair.

For each pair of final footprints $S_i,S_j$, let $B_i$ contain all outside stations with an active crossing ban to $S_i$ in either input direction. Require

$$
S_i\cap S_j=S_i\cap B_j=S_j\cap B_i=\varnothing .
$$

Thus all ten pairs in a five-region set must have zero shared stations and zero crossing-interference bans **between the selected regions**. Keep crossings to other territory in the boundary ledger. Recheck against every allowed target and context before release. Require membership in the 378 certain zero-homonym five-subsets. Aggregate counts alone cannot certify a given tuple.

Retain the full conflict graph, including excluded vertices. Add conflicts for shared runs, profiles, seeds, derived requests, copies and other common trajectory ancestry. Group connected dependencies and near-duplicates before splitting. Under separate authority use the first completable five in ascending `(selection_rank, region_id)` order by exact backtracking on admissible prefixes, return IDs in opaque-ID order and freeze before outcomes. If no such five exist, return `STOP_INSUFFICIENT_INDEPENDENT_REGIONS`. A later failed ancestry or separation check stops release without trying a different set. No set is nominated here.

### 3.2 Stream derivation

Freeze one full lowercase 40-hex `experiment_commit_sha` identifying the precommitted experiment source, separately from the upstream SATFC pin. For each eligible region use exactly `trajectory_index` 1 through 20. Replace the v2.2 rank seed. The following functions define the prospective byte contract.

- `E(a,...)` concatenates each argument's four-byte unsigned big-endian byte length followed by its ASCII bytes. Encode nonnegative integers as minimal unsigned decimal strings. Reject invalid IDs, noncanonical encodings and range violations.
- `H` is SHA-256 with raw 32-byte output. `B(key,message)` is keyed BLAKE2b with 32-byte output, standard sequential mode and no added salt or personalization. Use these public deterministic inputs only for reproducibility.
- Use the following domain-separated keys and blocks. `s` is a positive integer `FacID` or the reserved token `parent` for an audited within-parent common factor. `component` names one frozen model operation or band. `j` is a zero-based draw index local to this exact stream, and `r` is its zero-based rejection counter.

```text
Kbase = H(E("hegel-dual/arena-b/v2.3/BD"))
Kp = B(Kbase, E("parent", experiment_commit_sha, region_id, trajectory_index))
Ks = B(Kp, E("stream", purpose, s, component))
R  = uint256_be(B(Ks, E("draw", j, r)))
U  = (2*R + 1) / 2^257
```

Treat `R` as an unsigned big-endian integer. Use the exact open-interval rational $U$ with the frozen distribution transform and numerical rules in §2.3. Register distinct purposes for valuation, noise, participation and any other authorized stochastic mechanism. Preserve audited within-parent correlations explicitly. Deterministic components consume zero draws. Forbid global PRNGs, time seeds, shared state, accidental stream truncation and using another station's rejection count. Record all key commitments, draw indices, transforms and counters. A repeated parent or stream key for distinct identities, counter reuse, unbound stochastic call or incompatible upstream seed interface means `STOP`. No reseeding to avoid an unfavorable result.

Require `sorted(station_id)` in ascending **integer** order for all traversals, then fixed option order and ascending channels. Never rely on HashMap iteration, file order or scheduling. Demand byte-identical substantive replay on invented inputs after row permutation, reversed parent scheduling and isolated replay of one parent. Changing a different parent or adding an unrelated station must leave each unaffected stream's draws unchanged. Record timings separately from deterministic content.

### 3.3 Artifact and request boundary

Give each parent a fresh process, isolated private directory, immutable input view, empty caches and independent counters. No solver state, learned cuts, profile, assignment, history, mutable file, RNG or tuning passes between parents. Separate the generation custodian from study arms. Seal source identifiers, station mappings, draws, profiles, prices, selected options, proofs, paths, solver results, timing, seeds and audit logs. Bind each artifact to parent, sequence, policy, predecessor and content digest. Require independent reconciliation of all parents and failures.

Capture each externally issued native feasibility root in issue order **before** conversion, with original timestamp and sequence, opaque client, parent and profile lineage, complete active stations, exact domains, every active ban, boundary policy, conditioning, target, versions and request digest. Preserve full chronology across arms. Expose only the frozen allowlist. Internal branches, support searches, counterfactual diagnostics and repeated encodings create no extra clients. No selection by answer, cost, transfer, proof length or difficulty. A missing reference decision stops the stream. Keep the failed position, with no replacement or outcome-based restart.

Require five leave-one-region-out folds and disjoint Cal, D1, D2, nested tuning, corruption generation, Eval and reserved uses. Block leakage across time, roles, folds and ancestors. Keep within-trajectory reuse diagnostic. Separate Tier-2 approval of the regional unit of inference remains necessary.

## 4. Rights and redistribution matrix

**All data and code clearances remain open.** For each row separately establish ownership, origin, applicable release and terms, field-level exceptions, permitted acquisition and private computation, transformation, retention, publication, redistribution, attribution and deletion. Public accessibility alone establishes none of these permissions.

| Constituent | Evidence required before use | Release boundary |
|---|---|---|
| November 2015 `Domain.csv` | Trace this exact copy to the FCC release. Verify federal authorship and public-domain scope for the table, any Canadian or other contributed records and SATFC transformations. | Clear raw domains and derived domain subsets independently. |
| November 2015 `Interference_Paired.csv` | Verify FCC federal-work/public-domain provenance for the paired constraints, OET-69 inputs, contractors, contour sources and any third-party or cross-border contributions. Reconcile conversion to channel bans. | Clear pairs, induced graphs, translations and reconstructible excerpts. |
| `station_info.csv` | Establish field-by-field FCC source, vintage, federal-work/public-domain status and joins. Trace population counts to underlying population grids, coverage contours, aggregation and third-party licenses. Include DMA and commercial/non-commercial metadata. | Clear metadata, population projections and derived profiles independently. Keep unrelated sealed fields closed. |
| `newmanne/SATFC` simulator, valuation code and resources | Inspect and hash the exact repository `LICENSE` at the pin before any reuse. Establish its existence, scope, file headers, submodule terms, exceptions and simulator coverage. v2.2 records `satfc/src/dist/license.txt`, 35,147 bytes, GPL-3.0, SHA-256 `8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903`. Verify applicability separately. | Resolve source, modification, linking, notice and distribution obligations. A code license confers no third-party data rights. |
| Open solver, proof tools, runtime and adapters | Pin the full dependency graph, licenses, source offers, compiled components and notices. Review compatibility with the intended packaging. | Clear binaries, modified sources and proof artifacts separately. |
| Commercial CPLEX | **Eliminated** from the proposed build, linkage, service calls, environment, fallback and test oracle. Require dependency, symbol and runtime-load checks. | No CPLEX code, output dependency or license assumption. |
| Generated valuations, requests and receipts | Assess restrictions inherited from every contributing row, including reconstructibility and downstream study access. | Specify permitted audience per artifact. Default to sealed. No automatic public release. |

Require a dated, signed **pre-execution legal/rights clearance receipt** with reviewer identity, authority, evidence hashes, per-use decisions, restrictions, attribution text, retention term and expiry for every constituent. Require prior permission for the audit's own access. A missing license, disputed origin, expired grant or unresolved required use means `STOP`. Record any forbidden redistribution explicitly and enforce it at export. No code reuse or data generation on the strength of the historical topology permission.

## 5. Open clearing model

### 5.1 Frozen inputs and variables

Each solve has one immutable context $\gamma$ binding the parent, native policy, phase, tick or counterfactual, fixed background, available options, costs, target schedule, domains and bans. Freeze the complete valuation profile, metadata and random-stream commitments before the first solve. Keep the same profile for every counterfactual and tick. The reference controller has no access to arm outputs or study memory. Reconstruct the following finite data from the authorized manifest and verify it before solving.

- $S$ is the sorted regional station set. $O=(U,H,L,A)$ means stay in UHF, move to VHF-High, move to VHF-Low, go off-air, with ranks $0,1,2,3$. $B=(U,H,L)$ indexes transmitting bands. The baseline is modeled UHF service. Audit the treatment of every home band. Any station without a justified baseline or lawful option mapping blocks this version.
- $T$ is a finite ordered list of distinct admissible channel caps. The requested cap $\tau\in T$ is fixed before the solve. For this regional version $T=\{36\}$, $\tau=36$. Write $F=\{14,\ldots,51\}\setminus\{37\}$. For cap $t$, $F_U(t)=\{c\in F:c\le t\}$, $F_H=\{7,\ldots,13\}$ and $F_L=\{2,\ldots,6\}$. Use the exact native domain intersected with the corresponding band and authorized conditioning to obtain $D_{s,b,t}$. Off-air has no channel obligation.
- $a_{s,o,t}\in\{0,1\}$ records lawful eligibility, participation, the phase mask and nonempty transmitting domain. A nonparticipant is fixed to $U$ subject to feasibility. A participating station may stay. For the regional design $a_{s,H,t}=a_{s,L,t}=0$ throughout. General multiband options are exercised only on invented fixtures. Enabling them on regional inputs would invalidate the present topology qualification.
- $K_{b,t}\in\{0,\ldots,|S|\}$ is a band occupancy ceiling. $w_s$ is a positive integer exit volume and $Q_t$ a nonnegative integer minimum UHF exit volume. For the regional design use $K_{U,36}=|S|$, $K_{H,36}=K_{L,36}=0$, $w_s=1$ station unit and $Q_{36}=0$. Physical clearing releases exactly the 14 channel indices 38–51. Do not invent a required number of displaced stations from the channel count. Geographical channel reuse is allowed subject to all bans.
- Decision variables are $x_{s,o}\in\{0,1\}$ for every station and option, $y_t\in\{0,1\}$ for the chosen target and $z_c\in\{0,1\}$ for each UHF channel $c\in F$, with $z_c=1$ exactly when released. Participation in an exit is $1-x_{s,U}$. Define the integer released-channel count $m\in[0,|F|]\cap\mathbb Z$.

The master constraints are

$$
\begin{aligned}
\sum_{o\in O}x_{s,o}&=1 &&(s\in S),\\
\sum_{t\in T}y_t&=1,\qquad y_\tau=1,\\
z_c&=\sum_{t\in T:\ c>t} y_t &&(c\in F),\\
m&=\sum_{c\in F}z_c=|F\setminus F_U(\tau)|,\\
x_{s,o}&\le\sum_{t\in T}a_{s,o,t}y_t &&(s\in S,\ o\in O),\\
\sum_{s\in S}x_{s,b}&\le\sum_{t\in T}K_{b,t}y_t &&(b\in B),\\
\sum_{s\in S} w_s(1-x_{s,U})&\ge\sum_{t\in T}Q_ty_t .
\end{aligned}
$$

Apply all fixed background, opt-out and counterfactual equalities as well. No optimizer may relax a target, change geography or omit a station to obtain feasibility. Eliminate $m$ by substitution when a purely binary proof is needed.

### 5.2 Full packing obligation and valid inequalities

For every selected transmitting option require one channel in $D_{s,b,\tau}$ and no active channel-specific ban. Formally there must exist binary $u_{s,c}$ over the permitted transmitting coordinates with

$$
\sum_{c\in D_{s,b,\tau}}u_{s,c}=x_{s,b},\qquad
u_{s,c}+u_{r,d}\le 1
\quad\text{for each active ban }((s,c),(r,d)).
$$

Use the first equality for every $s,b$, interpreting an empty sum as zero. Fixed conditioning and all induced bans apply. Off-air selects no coordinate. These variables define the exact feasibility subproblem. The master may omit them only under the separation procedure in §6. A single national capacity of one station per channel would incorrectly forbid lawful reuse.

Valid static inequalities include $z_c\le z_d$ for $c<d$ in $F$ and the following conditional clique inequality. For distinct stations in a set $P$ of station-option pairs, if every pair of options conflicts for **every** channel pair at target $t$, then

$$
\sum_{(s,b)\in P}x_{s,b}\le 1+(|P|-1)(1-y_t).
$$

Verify the Cartesian domain and ban test for each pair in the bound context. A station edge or one forbidden channel pair is insufficient. Freeze the enabled rows and their order before qualification. Use target monotonicity and no optional clique strengthening in the reference runs so lazy separation can be tested directly.

### 5.3 Cost, initial clearing and VCG

For each station bind its baseline UHF value even if the cap rules out staying. For each eligible option bind integer retained values $V_{s,o}$ in USD cents under §2, with $V_{s,A}=0$. Require $0\le V_{s,o}\le V_{s,U}$ for the proposed loss model. An incompatible model requires review, never clipping. Do not demand a VHF draw for a disabled band. Give disabled variables zero objective coefficient and prove they are fixed to zero. Define $c_{s,o}=V_{s,U}-V_{s,o}$ on the allowed options, hence $c_{s,U}=0$.

For a phase-specific integer coefficient vector $d$ solve

$$
J(d)=\min_{x,y,z,m}\sum_{s\in S}\sum_{o\in O}d_{s,o}x_{s,o}
$$

subject to the master and full packing obligations. For the initial allocation and reverse VCG use $d=c$. This minimizes lost retained value at the fixed target. First certify $J^{\star}=J(c)$ and the unique allocation under §6. A certified infeasible initial problem terminates the target as `INFEASIBLE_CERTIFIED`. Never try another cap.

For VCG, process each selected mover $i$ in increasing ID order. Recompute $J_i^{U}$ on the identical instance with $x_{i,U}=1$, retaining the station and all of its packing obligations. The procurement pivot payment in cents is

$$
p_i^{\mathrm{VCG}}=J_i^{U}-(J^{\star}-c_{i,o_i^{\star}}).
$$

Pay zero to stayers. Check the identity and $p_i^{\mathrm{VCG}}\ge c_{i,o_i^{\star}}$ exactly. A certified infeasible stay counterfactual means no finite pivot payment under this rule. Record the counterfactual as `INFEASIBLE_CERTIFIED` and the payment and VCG settlement as `UNKNOWN`. No artificial cap, station removal or substitution of a clock price. Any unproved required solve invalidates settlement.

### 5.4 Clock and trajectory policy

Use the following predeclared simulated descending clock for the external stream. Initial cost clearing precedes the clock. VCG payments are a separately labeled qualification or diagnostic calculation only, never a source of alternate stream requests. No switching mechanisms after results.

1. Use full participation for every lawfully eligible seller, with participation probability exactly one and historical participation disabled. A structurally ineligible seller has probability zero and remains in the packing. No stochastic participation draws. Raise the opening offer to $P_0=\max(\{0\}\cup\{c_{s,o}:o\ne U\text{ is initially eligible}\})$ cents. Thus all lawful exits are affordable initially. This is the proposed full-participation adjustment.
2. For $k=0,\ldots,100$ form $P_k=\lceil(100-k)P_0/100\rceil$ cents with integer arithmetic, retaining only the first occurrence of each price. Every stay has price zero. Each legal move has the common posted price $P_k$. Preserve stays and intersect the previous exit mask with $c_{s,o}\le P_k$. Equality accepts, withdrawals are irreversible and no re-entry or cross-parent update is allowed.
3. At each retained tick solve the same exact target problem with $d_{s,U}=0$ and $d_{s,o}=P_k$ for available moves. Minimize posted outlay, then use the same lexicographic rule. Seal the full certified decision before decreasing the price. There is no discretionary freezing or seller removal.
4. At the first **certified infeasible** tick settle the preceding certified feasible allocation at its own offers. If the grid ends feasible, settle the last tick. Pay selected movers the settled price and stayers zero. No feasible opening means no settlement. A certified feasible initial allocation followed by infeasibility at the identical opening mask is a consistency failure. An `UNKNOWN` at any required tick blocks settlement, including use of an earlier feasible tick.

This rule, the station-unit convention and the cents interface are prospective design choices. The audit must compare them explicitly with the pinned implementation. They carry no claim of reproducing the historical clock or upstream CPLEX tie decisions.

## 6. Determinism, separation and independent certificates

### 6.1 Pinned search and tie-breaking

Pin **SCIP 9.2.0** as the sole open-source MIP search backend, in a CPLEX-free build. Use `threads=1` for the entire solver and LP stack, one worker, fixed seed zero, stable input order, deterministic branching and node ordering, no variable or constraint permutation, no randomized heuristics, no concurrent search and no solution pool. Disable all primal heuristics, presolve, restarts, internal separators and unverified transformations. Set absolute and relative gap tolerances to zero. Before qualification bind source and build hashes, LP backend and libraries, platform, resolved parameter dump, model writer, proof producer and independent checker. Verify effective settings and reject unsupported switches, coefficient loss or silent defaults. The version is a prospective pin. Its availability and certificate integration remain to be qualified.

Order columns by station ID then option rank, followed by ascending target and channel. Sort rows by family and integer keys. For each current master first certify the minimum integer objective $J$. Fix it by exact equality. For each station in increasing ID order minimize $\sum_o\operatorname{rank}(o)x_{s,o}$ and fix the certified minimum before advancing. The resulting option vector is unique. The target fixes $y,z,m$. No floating perturbation or solver-dependent first incumbent may resolve ties. Choose a channel witness by the fixed reference search order below.

### 6.2 Lazy separation and proof boundary

1. Solve and independently certify the current master including all lexicographic stages. Proven infeasibility of the primary relaxation terminates the full problem only after every retained cut has been justified. Infeasibility of a tie stage after a verified optimum is a consistency error.
2. At the unique candidate construct the exact native packing root, retaining every active coordinate, ban, fixed background and condition. Bind $\gamma$, option vector, target, translation and root digest. Capture the request before SAT conversion. Use v2.2's single-worker reference order of minimum remaining domain, station-ID ties, ascending channels, propagation of every incident ban and exhaustive backtracking. Search is untrusted. Independently invert the coordinate map and verify both directions of the native/CNF translation, including one at-least-one clause per active station, pairwise exclusivity and every ban.
3. For SAT require a complete assignment checked against all full-root obligations in pinned Lean 4.35.0. A restricted witness gives no full-root credit. On success the certified master lower bound and feasible witness establish the exact optimum. Its lexicographic minimum over the relaxation also holds over the feasible subset.
4. For UNSAT require a Lean 4.35.0 `root_unsat` theorem bound to this root, or a separately authorized, independently audited exact oracle with replayable equivalent evidence. The default is Lean. Solver status, a conflict log or a denial on a conditioned branch alone cannot authorize a cut. For a support $I$, prove unchanged domains, induced bans, policy and background, the semantic projection and restriction from every covered full solution, and the support denial. Require independent one-deletion witnesses when claiming minimality. Apply the B1 proof grammar and trust checks in §8.
5. With selected options $o_s^{\star}$ and target $t$, the conditional no-good is

   $$
   \sum_{s\in I}x_{s,o_s^{\star}}+y_t\le |I|.
   $$

   It is valid only if every extension agreeing on these literals in this context restricts to the same refuted instance. For a core cut prove this universal implication, including every necessary conditioning literal. Otherwise use $I=S$ for the exact refuted vector with a verified full-root denial. Keep context fixed. If a condition cannot be bound, issue no cut and return `UNKNOWN`. The reference policy uses the full-vector row by default. A shorter certified row requires a precommitted selection rule. Never transfer a row to another tick, target, parent or counterfactual without a new proof.

6. Require the new row to eliminate the candidate, append its witness and digest, discard temporary objective and lexicographic equalities and repeat from the primary objective. Each accepted cut removes at least one vector from a finite set of at most $4^{|S|}$ at fixed target. Duplicate candidates, loss of progress or an unverified oracle result give `UNKNOWN`. Untrusted search cuts may guide proposals only in isolated scratch search. They cannot enter the certified master, justify pruning, establish a bound or certify packing.

### 6.3 Independent exact replay

The checker must be separate from the solver and model writer. Rebuild all rows from the signed native inputs, independently recompute costs, bounds, masks and cuts, and verify model equality before using any proof. For each solve and tie stage retain the raw status, variable vector, objective, best bound, gap, proof and resource trace.

- **Primal.** Reject nonfinite fields. For each integer variable require $|x-\operatorname{round}(x)|\le 10^{-9}$ (`abs(x - round(x)) <= 1e-9`), then substitute the rounded integer, check its exact domain and recompute every equality, inequality, fixed value, objective and payment in exact integer or `Fraction` arithmetic. Apply the same checks to auxiliary witnesses. Tolerance only admits a candidate for exact replay. Verify the full native witness separately before a clearing decision.
- **Optimality.** Require optimal solver status and reported `mip_gap == 0` for every feasible optimization, with no positive absolute gap. Require an independently checked exact lower bound equal to the exact primal objective. A displayed zero, near equality or floating best bound alone earns no credit. For minimization normalize all original rows, bounds, verified cuts and prefix equalities to $Av\ge b$, writing equalities in both directions. For objective $d^\top v$ and incumbent $C$, a rational dual vector $\lambda\ge0$ with $\lambda^\top A=d^\top$ and $\lambda^\top b\ge C$ proves the required bound. Account for fixed constants on both sides.
- **Integer proof.** If the root relaxation is insufficient, require a finite checked branch tree. Each split on a free binary variable covers both zero and one children with their inherited rows. At every leaf require the rational bound above or a checked contradiction. Verify every node, parent, branch and row with no gaps, cycles, unverified cuts or omitted subtrees. A separately built exact proof is mandatory if the backend supplies no suitable proof. No assumption of native proof export.
- **Infeasibility.** Require infeasible status and an exact contradiction at the root or on **every** leaf. A valid Farkas witness has $\lambda\ge0$, $\lambda^\top A=0$ and $\lambda^\top b>0$. Exact substitution violating an original row at a fully fixed leaf also suffices. An objective bound cannot close an infeasibility leaf. A timeout without a solution cannot prove infeasibility.

### 6.4 Terminal states and accounting

Only `OPTIMAL_CERTIFIED` and `INFEASIBLE_CERTIFIED` may drive the specified transitions. **Any timeout, solver error, nonzero gap, unproved optimality or infeasibility, non-certified incumbent, incomplete tie-break, missing proof, failed replay or resource overrun yields `UNKNOWN` with zero clearing credit.** Preserve the incumbent for sealed diagnostics only. Never advance the clock, award payments, admit a request result or reuse a partial bound from that state.

Externally commit finite wall, memory, search and proof limits for each entire initial solve, pivot, tick and parent before qualification. Include model building, all re-solves, separation, exact proof construction, replay and serialization. A child uses the smaller of its limit and the remaining outer allowance. Preserve §8 limits per original native root across all attempts. No unpriced call, reset, fresh-budget retry or automatic budget increase. An independent watchdog records actual launch, monotonic elapsed time, deadlines, phase debits, peak process-tree memory and reason for termination. Reconcile the sealed trace with all scheduled positions, retaining failures in their denominators.

## 7. Independent tiny-instance equivalence gate

These invented fixtures specify **future** tests. They use fixed integer costs. Exclude BD sampling, real tables, the simulator and CPLEX. For **each** $n\in\{4,6,8,10\}$ take IDs $1,\ldots,n$, target 36, domains $U=\{14\}$, $H=\{7\}$, $L=\{2\}$ for each station and no off-air coordinate. The sole ban is $((1,14),(2,14))$. All participate, all options are enabled, all band ceilings are $n$, all exit weights are one, $Q=0$ and costs in option order are $(0,2,3,4)$ cents. Apply each row's changes independently to this base. In each expected allocation, every unlisted station stays in UHF. Do not constrain those stations in the enumerator.

| Case | Change | Required cost allocation and independent check |
|---|---|---|
| Lazy tie | None | The relaxed all-U vector fails packing. Both first-station and second-station high-VHF moves cost 2. Lexicographic choice is $2\to H$, cost 2, pivot 2. Clock settles at 2 after certified failure at 1. |
| Regional mask | Disable $H,L$ | $2\to A$, cost 4, pivot 4. Clock settles at 4. |
| Low band | Disable $H$ | $2\to L$, cost 3, pivot 3. |
| Unequal bids | Set $c_{1,H}=1$ | $1\to H$, cost 1, pivot 2. A primary gain outranks the station tie-break. |
| Volume | Set $w_1=2$, $Q=2$ | $1\to H$, cost 2. Fixing 1 to stay requires two exits costing 4 total, so the pivot is 4. |
| Capacity | Set $K_U=n-2$, $K_H=1$ | Two exits are required. $2\to H$ and $n\to L$ cost 5 total. |
| Necessary seller | Fix 1 to stay | $2\to H$, cost 2. Its stay counterfactual is infeasible. No finite VCG settlement. |
| Packing infeasible | Fix 1 and 2 to stay | No feasible assignment despite other movable stations. Require a complete infeasibility certificate. |
| Master infeasible | Fix all stations to stay and set $Q=1$ | Contradictory master even before packing. Require a complete infeasibility certificate. |
| Zero objective | Remove the ban | All stay, cost 0. Verify exact zero-gap handling and a feasible final zero-price tick. |

Use independent brute-force enumeration over **all** $4^n$ option tuples per case and subproblem. The $O(4^n)$ assignment counts are respectively 256, 4,096, 65,536 and 1,048,576. Count rejected tuples too. No pruning, solver, shared feasibility routine, master rows, lazy cuts or privileged support IDs in the reference enumerator. Evaluate the stated masks, fixed actions, cap, capacities and exit volume directly. Enumerate the Cartesian product of native channels for each allowed tuple and test every ban independently. Retain the feasible set, exact minimum, all primary ties and the unique least rank vector. Repeat for each VCG stay counterfactual and each clock tick until the specified terminal state. Compare the terminal solution's primary and prefix optima, native witness, objective, price, payment, tick chronology and infeasibility result. Check intermediate relaxed master optima against their own certified rows. They can violate native packing before separation.

Check every proposed inequality and lazy cut against **every** independently feasible tuple in its context. Require the rejected candidate to be excluded. For these fixtures precommit the certified support $I=\{1,2\}$ whenever both stations select channel 14 as their only option within UHF and the ban applies. This includes the packing-infeasible case and necessary-seller counterfactual. Require a fresh §6.2 proof for each context. Run the lazy-tie initial solve a second specified way using only full-vector cuts. Require the same certified terminal result from both variants. Add a control allowing station 2 to use channel 15 as well as 14. Both may then stay and a recycled pair exclusion must fail. Test a stale target, a changed condition and a missing ban. Permute input rows and require identical certified outputs. Inject a fractional primal beyond tolerance, a near-integer violating an exact row after rounding, a wrong prefix, a positive gap, a forged dual, a missing branch, a false infeasibility claim, a timeout with an incumbent and a solver error. Each must be rejected without credit.

**Pass requires 100% agreement** at all four sizes, every case and subproblem, sound cuts, all controls rejected, deterministic replay, complete resource traces and independent review. Any mismatch or unresolved positive case stops larger qualification. Equivalence here is to exact enumeration of this specification. It cannot establish historical fidelity, scale or permission to collect requests.

## 8. Pre-execution gate and preserved holds

### 8.1 B1 is an independent prerequisite

Incorporate Turn 14 §2 rules 1–5 and the FCC regressions in §4 in full. The prior stress receipt `9fa983b9348022508ff96ba76380a3a0b9dd900364003ff4fe5792ffcaa8fd99` reported 7/7 SAT in both modes but only 6/11 known-support and 5/11 blind UNSAT. This evidence does not pass the successor gate.

1. Externally commit source, builds, solver, flags, adapters, tariffs, fixture order, limits, environment, controls and receipt schema before the single serial 18-cell run on unchanged matrix SHA-256 `549b4114f9dc9dc9015d4634d80117154879ce9651cc8e6a40668d337e2a9a39`. Require cold replay and blind paths per cell, no answer cache, privileged blind support, result-based solver choice, budget resets or selective reruns. Only the specified sequential verified-class history is permitted.
2. Treat single-threaded deterministic CDCL as untrusted throughout discovery, minimization and proof production. Retain independent assignment, one-deletion, projection and full-root restriction checks. Require consecutive append-only LRAT IDs, ordered positive RUP hints and one terminal empty clause against the original CNF. Reject unsupported RAT, proof deletions, variable changes, extra records and unchecked preprocessing. Recheck every adapter output. Keep Lean 4.35.0, bubblewrap 0.6.1, the exact LRAT axiom trio `[Classical.choice, Quot.sound, propext]` and axiom-free projection, restriction and O5.
3. Use a shared monotone **10,000 inclusive** debit ledger per root per path, precharged by instrumented hooks with independent control and replayable phase traces. Refuse event 10,001 before execution. Retain existing charges for actual work across all calls, support attempts, classification, minimization, fallback, translation, conversion and verification. No simulated DPLL charges for CDCL and no unmetered preprocessing or inprocessing. Installation of original clauses counts under translation and wall time. Post-run counters alone are diagnostic.
4. Charge one each for dispatch, decision, propagation including root implications, assumption insertion, conflict, learned clause including empty, backtrack or backjump regardless of distance, restart and internal clause deletion, including repeats. Charge one per emitted record including terminal empty, literal and hint ID in each emission or conversion pass. Charge one per canonical refinement, individualization/search node and proposed or checked pruning witness, counting an existing node once.
5. Enforce a 30-second Lean limit clipped to the 60-second whole-path deadline, 8 GiB process-tree ceiling and external watchdog including parsing and descendants. Preserve exact canonical search bounds of 4,096 live alternatives, 4,096 visited nodes and depth 128. Require a checked incidence-preserving automorphism or sound lexicographic bound per pruned subtree, never degree equality alone. Verify code and tie parity by exhaustive small cases and relabelings.
6. Close `R37-P2-01/02` with both regression families. Bind terminal states to actual kernel launch, time, applicable deadline, reason and independently reconciled phase debits. Reject missing evidence, false early timeouts and impossible redistribution. Update history only on verified in-budget success. Timeouts, exhausted budgets, missing traces and incomplete comparisons stay `UNKNOWN` with no history insertion or credit.

Require **7/7 SAT and 11/11 UNSAT in both modes separately**, **12/12 controls rejected** including the seven originals and added malformed-proof, symmetry, timeout, history and metering controls, and zero false credit on all variants. Failure stops at the failed phase with the complete trace preserved. Passing B1 covers only the synthetic structures actually qualified. Require review of any wider size, domain, density, symmetry, support or proof-length range before use.

### 8.2 Conjunctive release decision

Neither `FCC_SIMULATOR_EXECUTION` nor `FCC_REAL_REQUEST_GENERATION` may leave `HOLD` without **all four** independently evidenced prerequisites below.

| Gate | Required evidence |
|---|---|
| 1. B1 | Complete passing metered CDCL/LRAT receipt under §8.1, including both modes, controls and regression closure. |
| 2. Inputs and isolation | Signed pre-implementation `PopValueModel2` code and population-column audit, complete station and metadata reconciliation, §4 rights receipt, resolved numeric and configuration contract, validated disabling controls, stream separation, ancestry and artifact isolation. |
| 3. Controller | Separately authorized implementation, reproducible CPLEX-free build, §7 pass before any larger tests, independent certificate and failure-path checks, qualification over the intended operating range and Tier-1 review with **`P0 = P1 = P2 = 0`**. |
| 4. Tier-2 | Explicit written **Turn 15 or later** authorization naming the exact hashes, permitted inputs, scope, limits and each action released. Permission for one action cannot release the other. No self-authorization by a passing receipt. |

Keep the original `SCALE_HOLD` until separately adjudicated. Preserve v2.2 §§3–6, including identical blinded chronology, full-root protection, independent B-only admission, the separate 10/3/2/1 K0 screen and all integrity, comparator, utility, causal and release gates. No new K0 census, opportunity, novelty, downstream use, custody reservation or K1–K3 unlock follows from this design or its qualification. The permanent joint HOLD and frozen Arena A result stand. **Live LLM spend remains `$0`.**

CUDF stays parked. No streaming manifest or archive scan, temporal substitution or automatic fallback. Reopening requires a separately reviewable provenance index supporting five independent lineages or a newly adjudicated temporal estimand. No competing outcome study or retrospective source selection is authorized.
