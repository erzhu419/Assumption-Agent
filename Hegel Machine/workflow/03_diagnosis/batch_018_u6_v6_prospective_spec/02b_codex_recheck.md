# U6 V6 Rev 2 re-audit

**Verdict: `revise_spec_before_web`.** The revised P3 termination proof holds, and the matched Track-A pool removes the earlier covariate tell for sibling membership. One P0 remains. The shared pool geometry itself can identify the high-field law before release.

Both supplied SHA-256 hashes and HEAD `101b96c6ba77d8e696e9a6bd1e025aeb278d7c52` matched. The U6 engine remains byte-identical to sealed V5. I verified both 320-row raw checkpoints and their hashes, and ran only read-only mathematical and synthetic checks. No files were edited and no registered suite was run. [Rev 2 spec][spec] · [Rev 2 ledger][ledger] · [Strategic exit criteria][review]

## Prior finding closure

| Prior finding | Rev 2 status |
|---|---|
| **P0-1 · Indirect high-law disclosure** | **Partial.** Track-A prior payloads can now be independent of `H_A` when core truth is held fixed. The public covariate prefix still reveals `H_A`. [§§3.1–3.2][release] |
| **P0-2 · Sibling geometry and singleton tells** | **Closed for Track-A pool membership.** Common 4D sampling and the low-load decoy remove those two tells. Track B explicitly retains observable textbook geometry as a secondary boundary condition. [§§3.2–3.3][population] |
| **P0-3 · P3 constructor exhaustion** | **Closed.** At most 9 types are forbidden for an early garbage template and 12 for `G_0`, out of 13 certified fallback types. The earlier exhaustion draw no longer blocks construction. [§3.2.4][p3] |
| **P1-1 · Release and applicability** | **Partial.** Strict domain eligibility, unique relation IDs, and state-preserving ingest are specified. NoPrior ingress and exact relation applicability remain open. [§3.1][release] |
| **P1-2 · Codec and snapshot identity** | **Partial.** Append-only ordering, per-branch identities, and both width-boundary fixtures are specified. Historical dictionary recovery remains open. [§2.3][codec] |
| **P1-3 · Support-shift guarantee** | **Closed.** I verified all ten pool types have universal guards. Across the six source families, the worst per-domain no-shift probability is bounded above by `0.000213`, supporting the stated `≥99.97%` shift rate. Misses are retained and release no longer depends on `epoch == 1`. [§3.2][population] · [Shift predicate][shift] |
| **P1-4 · Candidate budgets** | **Partial.** Cached residuals and explicit truncation fix the headroom claim. A legal budget state still reaches an undefined E2 decision. [§§2.2–2.4][engine] |
| **P1-5 · Selector fairness and ablation** | **Partial.** The shared fallback, finite missing-incumbent error, and frozen-only checks address the earlier asymmetries. Exact parity and comparable metering remain open. [§2.4][selector] |
| **P1-6 · Equivariance and active refit** | **Closed for the reproduced failures.** Two complete screen passes fit within 360, cutoff is by whole orbit, envelope sums use sorted `fsum`, and blanket additions require resolved roles. Failed-refit deduplication and rename-stable query slots are explicit. [§2.2][engine] · [§2.4][selector] · [§5][seeds] |
| **P1-7 · Track-B manifest** | **Partial.** Counts are correct at `27/15` with `11` core events. Pool probe and low-load sampling bindings are incomplete. [§3.3][trackb] |
| **P1-8 · Estimands and ancestor** | **Partial.** `U_rev` is now a policy-path estimand, and the ancestor comparisons are named. The delay diagnostic still conflates timing with information content. [§4.1][endpoints] |
| **P1-9 · Verdict and multiplicity** | **Partial.** The four branches are now mutually exclusive, and the four Holm families and interaction formula are specified. Degenerate numerical inputs still need an executable rule. [§4.3][families] |
| **P1-10 · Safety aggregation** | **Partial.** Cell counts, affected-run limits, G3 ratio-of-totals, and the `9/6` non-regression inequalities are explicit. The B1 comparison needs a common probe matrix. [§4.3][gates] |
| **P1-11 · Sample-size rationale** | **Closed substantively.** Rev 2 attributes the `0.092` SD to the patched ordinary-Flat contrast and treats sample sizes as fixed planning choices. One power qualification remains P2. [§4.2][power] |
| **P1-12 · Seeds and execution freeze** | **Partial.** Purpose separation and rename-stable slots are specified. Event-key uniqueness and immutable recovery rules remain open. [§5][seeds] |
| **P1-13 · Provenance** | **Partial, now P2.** The omitted raw hash, run base, inherited receipts, and prototype limitations are disclosed and verified. Durable archive references remain missing. [Ledger §1][ledger] |
| **P2-1 · V5 comparability wording** | **Closed.** The Early controls are explicitly within V6, and `U_core` is a new event-weighted endpoint. [§3.1][release] · [§4.1][endpoints] |
| **P2-2 · Scale-invariance wording** | **Closed.** The gain is correctly called tolerance-normalized. [§2.4][selector] |

## Remaining and new findings

**P0-1 · Track-A covariates identify `H_A` before release.** Count the Phase-A columns with at least one `|x| > 0.22`. Only `H_A=9` can produce **three** such columns. Its wide active axis and two unused axes each have support `[-1.5,1.5]`. The other five coupled laws can produce at most two. With six rows, this permutation-invariant event occurs with probability about **0.999970** under type 9 and zero under the other five. It uses no labels, priors, or sibling IDs. **Remedy.** Use family-independent public geometry and re-establish the limiting-law guarantees, or scope the claim to prior-payload independence and register geometry as permitted evidence. G0 #15 should check the corresponding full public-prefix claim. [Claim 3][claim] · [Pool sampling][population] · [Catalog boxes][boxes] · [Covariate sampler][sampler]

1. **P1-1 · NoPrior ingress conflicts with the arm table.** Section 3.1 directs the runner to append each world delta without an arm qualifier, while all three NoPrior arms require empty inputs. **Remedy.** Specify empty ingress and registry, dictionary, and link views for every NoPrior event. Freeze version, scope, and endpoint applicability, including whether an expired limiting template can serve as a historical relation source. [Arm table][arms] · [Release contract][release]

2. **P1-2 · A snapshot digest cannot reconstruct the decoder dictionary.** This matters especially for ordinary Flat, which deletes active entries. The new identity check protects E2 under immutable prefixes, but replay still requires the old ordered entries and widths. **Remedy.** Persist a retrievable immutable dictionary keyed by digest, or store sufficient prefix and deletion history. Fixture historical replay after an ordinary-Flat overwrite. [E2 snapshots][codec] · [Flat overwrite path][flat]

3. **P1-3 · E2 has an empty-candidate budget path.** With one candidate eval left and an incumbent cache miss, the selector enters, the incumbent consumes the final eval, and Step A takes `argmin` over no transfer candidates. A failed refit can produce the same empty set. E3 also calls frozen checks unconditional without specifying the continuation behavior at the cap. **Remedy.** Define charge-before-work admission, a no-update result for an empty finite candidate set, and exact stop or skip telemetry when positive capacity is insufficient. [E3 and E2][engine] · [Selector admission][selector]

4. **P1-4 · Selector parity and auxiliary work accounting are overstated.** GraphDisabled spends one lookup unit that MatchedRevision does not. In a 16-target synthetic state with one-eval frozen checks, both can screen 16 targets, but only MatchedRevision can attempt all 16. The registered Track-A maximum of 15 avoids this particular cutoff. Tree also charges one unit for a whole ancestor traversal and blanket union, while Flat pays per screened domain. **Remedy.** Specify the parity test’s starting budget, meter comparable work or limit the claim to registered operation counts, and freeze the shared retro trigger for reused certified donors. Define atomic index updates when a charge fails. [Selector and metering][selector] · [G0 #16][g0] · [Current donor-reuse trigger][trigger]

5. **P1-5 · Track-B `U_all` still depends on unspecified probes.** `TB03A/B` specify batch sizes and flags but no sealed probe bindings. The low-load decoy has an identity but no explicit Phase-A/Phase-B sampling rule. The N1 rows also omit their support and probe bindings. These choices feed G3 and full-stream non-regression. **Remedy.** Complete the event table with sampled support, scored probes, and event weights for each row, including the low-load decoy. [Track-B event table][trackb] · [Full-stream gates][gates]

6. **P1-6 · `Boundary_Delay` changes the information package.** Early receives the low law at event 0 and exact high templates with sibling IDs at Phase B. Delayed receives only A1’s high template at the focal event. The contrast is meaningful as a bundled early-oracle comparison. It cannot identify timing alone. **Remedy.** Rename it and specify the WP or NoP contrast, or hold package content constant. Describe Track B’s public geometry as available to screening and guards, since supplying only positive templates does not establish that the learner ignores geometry. [Track-A release table][release] · [Track-B scope][trackb] · [Boundary contrasts][endpoints]

7. **P1-7 · Protected B1 and source-jump comparisons need shared sealed inputs.** The seed protocol produces different probe matrices for different events. Subtracting the stored E04 and E05 prediction vectors can flag an unchanged, nonconstant B1 predictor. The sibling jump diagnostic has the same pairing issue. **Remedy.** Evaluate both frozen deployments on one sealed matrix per comparison, exclude diagnostic-only probes from scored opportunity counts, and bind valid-prior destruction to the registered ledger denominator. [Endpoint diagnostics][endpoints] · [B1 gate][gates] · [Probe keys][seeds]

8. **P1-8 · The verdict is structurally total, but the numerical input contract is incomplete.** A read-only fixture with 48 identical positive differences returned a finite point CI and `p=0`, alongside diagnostic `t_stat=+inf`. Strict JSON rejects that statistic if emitted unchanged. The same edge occurs at a descriptive margin with zero SE. **Remedy.** Define finite fields required for gating, zero-SE CI and p-value cases, and a JSON-safe representation for diagnostic infinities. Specify the development evaluator’s expected matrix separately from the `2,016/576` confirmation matrices. [Verdict pseudocode][families] · [Current paired summary][paired] · [Strict JSON writer][writer]

9. **P1-9 · Stream keys can alias distinct assessment batches.** N1 and D1 each have scarce and abundant observations on high support. The spec never assigns unique `phase_tag`s, so a literal mapping to `high` can reuse simulator draws across TRAIN and fresh assessment. The shared `truth/core` stream also needs a fixed draw order or separate slot keys to preserve core truth when high-family parameter counts differ. **Remedy.** Freeze unique event-occurrence keys, opaque UIDs independent of sibling class, and query-counter semantics. Bind runtime, seed access, and unchanged-pin resume and abort behavior to the authorization manifest. [Track-A event instances][aevents] · [Typed seed protocol][seeds] · [Current truth draw order][truth] · [Strategic confirmation rules][review]

- **P2-1 · Archival provenance.** Both raw checkpoints matched their ledger hashes. They are excluded by `.git/info/exclude`, rather than `.gitignore`, and a local path plus hash provides verification without a durable replay location. Correct the exclusion attribution and name a retained archive object or mark archival preservation pending. [Ledger §1][ledger]
- **P2-2 · Power wording.** At effect `0.033`, the quoted `80%/60%` powers correspond to SD `0.080`. At SD `0.060`, they are approximately `96%/88%`. The `~50%` at the exact floor describes clearing the point-estimate screen alone. State those qualifications. [§4.2][power]

[spec]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:1>
[claim]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:26>
[arms]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:29>
[engine]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:60>
[codec]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:70>
[selector]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:92>
[release]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:128>
[population]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:146>
[aevents]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:169>
[p3]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:178>
[trackb]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:183>
[endpoints]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:211>
[power]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:220>
[gates]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:228>
[families]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:240>
[seeds]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:265>
[g0]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:293>
[ledger]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_V5_TO_V6_AMENDMENT_LEDGER.md:5>
[review]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/03_diagnosis/batch_016_u6dev_diagnostic_320/03_web_diagnosis.md:473>
[boxes]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_manifest.py:747>
[shift]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_prior_quarantine.py:62>
[sampler]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_benchmark_worlds.py:57>
[truth]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_benchmark_worlds.py:443>
[flat]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_adaptive_flat.py:225>
[trigger]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_tree_engine.py:641>
[paired]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_gate_evaluator.py:40>
[writer]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/scripts/run_u6_sweep.py:635>

```yaml
P0_COUNT: 1
P1_COUNT: 9
P2_COUNT: 2
VERDICT: revise_spec_before_web
```