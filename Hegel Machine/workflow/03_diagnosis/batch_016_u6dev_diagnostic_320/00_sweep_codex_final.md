**`milestone_passed`** at `d6cac1b0`. The three prior P1s and the zero-baseline P2 are closed. Two nonblocking edge cases remain. No sweep mode ran and no files were changed.

- **Freeze lock:** Both confirmation modes refuse to run while `APPROVED_GO_U6CONF_FREEZE_TOKEN` is `None`. Once populated, both the supplied token and the live freeze tuple must match it.
- **Resume:** The exclusive lock covers checkpoint loading through final output. An isolated check confirmed that a competing descriptor is refused. Existing duplicates and incorrect integer draw counts are rejected.
- **Tail recovery:** Both a malformed final fragment and a complete final record missing its newline recover cleanly. I verified that the next append produces two separately parseable records.
- **Zero P3 baseline:** Either zero denominator fails the metric check and serializes as JSON `null`.

**Remaining P2s**

1. The draw-count check coerces values with `int()`, so a malformed value such as `4096.5` is accepted as `4096`. `run_u6_sweep.py:538`
2. A valid constant, nonzero contrast produces an infinite `t_stat`. The strict JSON writer then raises instead of publishing the summary. I reproduced this with a constant paired contrast in memory. `run_u6_sweep.py:635`

```text
P0_COUNT=0
P1_COUNT=0
P2_COUNT=2
VERDICT=milestone_passed
```