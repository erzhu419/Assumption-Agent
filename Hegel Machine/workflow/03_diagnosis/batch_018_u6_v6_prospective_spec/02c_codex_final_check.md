**Verdict: `revise_spec_before_web`.** Rev 3 closes the original geometry P0 by making family-specific support geometry permitted public evidence and limiting the zero-disclosure claim to the prior payload. Six P1 specification issues remain.

Both supplied SHA-256 hashes and HEAD `a1749b09f0842691abb8c206784d4cda11a83422` matched. The U6 source remains byte-identical to sealed V5. Both 320-row raw checkpoints matched their ledger hashes. No files were edited and no registered suite was run. [Rev 3 specification][spec] · [Rev 3 ledger][ledger]

### Prior finding closure

| Prior finding | Rev 3 result |
|---|---|
| **P0-1 · Family disclosure through geometry** | **Closed by explicit scope change.** The geometry still carries family information, which Rev 3 now permits. The prior-payload independence claim is separate. [§3.2][population] |
| **P1-1 · Prior ingress and applicability** | **Partial.** NoPrior ingress and historical source pointers are fixed. The P3 retrieval-link rule remains ambiguous. [§3.1][release] |
| **P1-2 · Historical codec replay** | **Closed prospectively.** All six arms retain immutable decoding dictionaries, including after Ordinary Flat overwrites a concept. [§2.3][codec] |
| **P1-3 · E2 budget admission** | **Partial.** The empty-transfer case now returns no-update. The absent-incumbent and skip-versus-stop paths remain unresolved. [§2.3][admit] |
| **P1-4 · Selector parity and metering** | **Partial.** Equal-start ablation parity, donor reuse, and operation-count scope are fixed. Accepted retro transfers still lack an explicit blanket-update rule. [§2.4][selector] |
| **P1-5 · Track-B manifest** | **Prior probe gaps closed.** Pool, decoy, and N1 probes are explicit. Rev 3 leaves two generator choices implicit. [§3.3][trackb] |
| **P1-6 · Early versus Delayed estimand** | **Closed.** The named WP diagnostic explicitly compares bundled Early-Oracle and Delayed treatments. [§4.1][endpoints] |
| **P1-7 · Shared probes and safety aggregation** | **Closed.** B1 and source-jump comparisons use shared sealed matrices. The `5n` destruction denominator reconciles to four valid templates and one valid relation per lineage. [§4.1][endpoints] · [§4.3][gates] |
| **P1-8 · Numerical and verdict contract** | **Partial.** The zero-SE JSON representation and separate development matrix are fixed. Contrast bindings and the descriptive one-sided tail need correction. [§4.3][numeric] |
| **P1-9 · Seed protocol and immutable recovery** | **Partial.** Occurrence keys, per-domain query counters, and resume rules are fixed. Public UIDs still expose the generator index. [§5][seeds] |
| **P2-1 · Raw checkpoint provenance** | **Closed as disclosure.** The ledger identifies `.git/info/exclude` and explicitly records durable archival as pending. [Ledger §1][ledger] |
| **P2-2 · Power wording** | **Closed.** Power is qualified by SD, and the 50% statement applies to the point-estimate screen alone. [§4.2][power] |

### Remaining and new findings

1. **P1 · P3 link eligibility can become regime-wide.** Section 2.4 says links are empty “post-revocation P3,” while §3.1 defines eligibility per relation. Revoking `rel_g1` can leave `rel_g3` active, preserving the N1–C1 link. **Remedy.** Filter each link by its own endpoints, revocation, and scoped retirement. Declare the result empty only when no eligible links remain. [§2.4][selector] · [P3 release table][release]

2. **P1 · E2 still has an undefined path.** With `dep is None`, `inc_cost=0` leads step 86 to read `dep.train_residuals`. Also, “skip/stop” changes selection when the first target needs two evals and a later cached target can use the single eval remaining. **Remedy.** Define the absent-incumbent branch and continue after target-local nonadmission while later targets can still fit the budget. [§2.3][admit]

3. **P1 · Accepted retro transfers can change Tree’s future selector without a registered charge.** Current V5 inserts accepted targets into the donor blanket. Rev 3 meters main-event mutations and leaves this retro mutation implicit. **Remedy.** Explicitly retain and meter the insertion atomically, or remove it and fixture the resulting blanket state at the next donor event. [§2.4][selector] · [V5 retro insertion][tree]

4. **P1 · Track-B generator choices remain implicit.** The P2 release row drops Rev 2’s exact false-template forbidden set. V5’s constructor also forbids the active types and `A_low`, which can change the selected template. The new `A_post` and `A_lim` rows specify `H_A` support without explicitly binding their specimen parameters and roles to A1. **Remedy.** Freeze both choices in the manifest. [§3.3][trackb] · [V5 generator][worlds]

5. **P1 · Confirmatory contrast bindings regressed.** Families 1, 2, and 4 list IDs and floors, but omit explicit arm-by-endpoint bindings. The Track-B verdict call also leaves `F1_required` and `F2_focal` implicit. **Remedy.** Restore the exact condition, arm pair, endpoint, and floor for every contrast, and explicitly bind the Track-B subsets in the verdict evaluator. [§4.3][families]

6. **P1 · Public row UIDs expose the sealed generator index.** The first event’s unkeyed UID can be matched against at most `48 × 27` candidate strings. I reproduced unique lineage recovery with a synthetic namespace. The public seed recipe then derives truth and probe keys from that index. The launch token gates the official harness. **Remedy.** Use an evaluator-held committed root for sealed streams and opaque UIDs, or explicitly define and enforce the trusted-learner boundary at the exact pin. [§5][seeds]

- **P2 · The descriptive one-sided margin test uses the wrong tail at zero SE.** Constant zero differences against a `+0.025` floor produce `p=0` under the printed rule. The upper-tail result is `p=1`. Specify the directional zero-SE rule separately. The headline verdict uses the two-sided test. [§4.3][numeric]
- **P2 · The amendment table still describes Rev 2.** Record the narrowed geometry claim, the recoverable snapshot archive, the revised ablation charge, and the occurrence-key and resume changes in the ledger. [Ledger §2][amendments]

[spec]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:1>
[population]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:145>
[release]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:128>
[codec]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:71>
[admit]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:78>
[selector]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:98>
[trackb]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:169>
[endpoints]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:203>
[power]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:216>
[numeric]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:224>
[gates]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:229>
[families]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:238>
[seeds]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:263>
[ledger]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_V5_TO_V6_AMENDMENT_LEDGER.md:5>
[amendments]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_V5_TO_V6_AMENDMENT_LEDGER.md:14>
[tree]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_tree_engine.py:367>
[worlds]: </home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_benchmark_worlds.py:392>

```yaml
P0_COUNT: 0
P1_COUNT: 6
P2_COUNT: 2
VERDICT: revise_spec_before_web
```