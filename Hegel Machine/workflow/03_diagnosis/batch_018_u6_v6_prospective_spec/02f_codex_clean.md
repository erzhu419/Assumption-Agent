**Rev 6 is ready for web review.** HEAD and both supplied SHA-256 hashes matched. The remaining P1 is closed.

Each confirmation namespace now gets a fresh evaluator-only 32-byte CSPRNG master at freeze. The spec defines exact domain-separated HMAC-SHA256 subkeys for `uid`, `obs`, and `sealed`, binds their commitment to freeze and resume, and limits the cryptographic non-recovery claim to secret confirmation roots. A synthetic check confirmed deterministic replay and rejection of a changed root or subkey order. No files were edited and no study suite was run. [Rev 6 §5](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:285>)

```yaml
P0_COUNT: 0
P1_COUNT: 0
P2_COUNT: 0
VERDICT: spec_ready_for_web_review
```