**Rev 5 still needs one seed-provisioning clarification before web review.** HEAD and both supplied SHA-256 hashes matched. No files were edited and no study suite was run.

- **GraphDisabled parity and Ledger A-03 are closed.** The diagnostic skips both retro blanket lookup and accepted-transfer writes and charges. A-03 now distinguishes skipping an absent incumbent from returning no update when the transfer pool is empty. [Spec §2.4](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:123>) · [Ledger A-03](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_V5_TO_V6_AMENDMENT_LEDGER.md:20>)
- **P1 — Confirmation root provisioning remains underspecified.** Rev 5 keys all three stream domains and binds their commitment to freeze and resume. It leaves the confirmation master’s generation and the master-to-subkey derivation unspecified. A predictable master can still produce 256-bit subkeys, and the public commitment lets an observer check guesses offline. Freeze fresh evaluator-held 32-byte CSPRNG masters and an exact domain-separated derivation, or commit directly sampled independent subkeys. Scope the non-recovery claim to secret confirmation roots. [Spec §5](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:285>)

```yaml
P0_COUNT: 0
P1_COUNT: 1
P2_COUNT: 0
VERDICT: revise_spec_before_web
```