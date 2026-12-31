# Verdict: `PASS_ZERO_P0`

**V6.1 Tier-L Pass 3 — Final diff-only regression closure**

- **Commit:** `3e8fd8cb0`
- **Branch:** `feat/hazard-contingency-v6-urban`
- **Reviewed range:** `1f287a011..3e8fd8cb0`
- **Findings:** 0 P0, 0 P1, 1 P2 (test coverage only)

Git confirms five changed files, with 127 insertions and 33 deletions. The actual changed preparation test file is `test_v6_contingency_g2_and_adapters.py` instead of the listed `test_v6_layer3_preparation.py`. Review remained confined to the actual diff.

All line numbers below refer to `3e8fd8cb0`.

## 1. Actuator envelope and visible shield

| Invariant | Result | Source lines |
|---|---|---|
| Weak plant retains full-brake fallback | PASS | `actuator_envelope.py:158–178` |
| Visible, road and terminal checks retain full-brake fallback | PASS | `visible_shield.py:294–327,337–346` |
| `u_brake <= 0.05` retains `tail_brake = 1.0` | PASS | `actuator_envelope.py:179–187` |
| `a_stop` retains `tail_brake = 1.0` | PASS | `actuator_envelope.py:179–187` |
| T21-P0-01 footprint-aware classification and lateral-sweep rejection | PASS | `visible_shield.py:330–345,395–405` |
| Unequal delay-bank stacking and rear-horizon coverage | PASS | `actuator_envelope.py:78–95,131–134,172–187` |
| Original unnamed track indices and rejection strings | PASS | `visible_shield.py:330–338` |

### Full-brake isolation

`project(delay)` defaults to `strong_tail_commanded=False`. Road clearance, terminal checks and visible sweeps consume these original full-stop projections.

Only the follower sweep requests `strong_tail_commanded=True`. Lines 344–345 copy exclusively `rear`, `rear_reason` and `rear_lateral_conflict` into the original sweep.

Differential verification against `1f287a011` covered 500 `_verify` calls. Full-stop rollout arrays were byte-identical, and all 884 unchanged-pedal rear comparisons preserved clearance, rejection reason and lateral-conflict flags.

### Unequal bank lengths and moving final samples

**No production rear-horizon under-check was found.**

At `actuator_envelope.py:172–174`, each individual bank has duration

\[
t_{\mathrm{end}} =
h\left(
d+4+
\left\lceil\frac{\max(v_0)}{b_{\mathrm{weak}}h}\right\rceil
+1+
\left\lceil\frac{H_{\mathrm{rear}}}{h}\right\rceil
\right).
\]

Consequently, even the shorter bank covers the requested rear horizon plus at least 0.25 seconds before stacking.

A production-path probe used ego speed 14.5 m/s, brake 0.25, an aligned follower at −7 m moving at 0.5 m/s, and delays `(0, 1)`.

| Measurement | Delay 0 | Delay 1 |
|---|---:|---:|
| Requested rear horizon | 1.40 s | 1.40 s |
| Bank end time | 5.15 s | 5.20 s |
| Final strong-plant speed | 1.91875 m/s | 1.91875 m/s |
| Speed array shape | `(2,6,104)` | `(2,6,105)` |

The stacked speed shape was `(4,6,105)` and acceleration shape was `(4,6,104)`. All values were finite.

The shorter bank does hold a moving final pose for one tick. That padding occurs after the requested rear horizon. Across 270 additional combinations, including 195 unequal bank pairs and 60 moving shorter tails, stacked follower results matched independently integrated projections extended to the common endpoint.

No shape error, indexing error, silent NaN or safety-relevant rejection discrepancy was observed.

### Unnamed track preservation

Mixed-group probes confirmed exact rejection strings, including:

- `rear/1/rear_follower`
- `visible/0/stationary`
- `rear/2/rear_follower`
- `visible/3/stationary`

The original enumeration index survives the partition.

## 2. Preparation value and Path B

| Invariant | Result | `preparation_value.py` lines |
|---|---|---|
| `BRAKE_ONSET_LAG_S = 0.20` | PASS | 25–28 |
| `WAIT_DELAYS = (0.25, 0.50)` | PASS | 28, 34–37 |
| Emergency-only onset lag | PASS | 164–182 |
| Waiting deadline includes onset distance | PASS | 343–345, 366–367 |
| No phantom brake-release credit | PASS | 123–146 |
| Physical-world invariance | PASS | 236–264, 274–279 |
| Multi-locus empty-world nonanticipativity | PASS | 280–295 |
| Information monotonicity | PASS | 296–310, 347–352, 361–374 |

### T21-P0-02 — Brake-release credit

The emergency continuation alone receives the additional onset lag at line 182:

```python
return continue_with(native), continue_with(-b, lag_s=BRAKE_ONSET_LAG_S)
```

The native continuation remains immediate, including when its acceleration happens to equal `-b`.

The waiting deadline correctly includes the additional coast distance at line 345:

```python
stopping = arc[0, -1, ks] + v_wait*BRAKE_ONSET_LAG_S + v_wait**2/(2.*b)
```

The existing first-interval `maximum(previous, first)` protection remains intact at lines 133–136. Previous braking cannot subsidize a newly requested throttle release.

The red-light regression also passed at `test_v6_core_g0_g1.py:618–631`.

### Path B

All three required properties remain intact.

- **Physical-world invariance:** Emergence, entry and exit windows remain independent of reveal timing.
- **Nonanticipativity:** The empty continuation is shared across loci and becomes available only after all final observation ticks.
- **Information monotonicity:** Later information restricts the available switch set. Emergency onset lag applies consistently across those sets, preserving \(J^*(I_{\mathrm{early}})\leq J^*(I_{\mathrm{late}})\).

The corresponding tests passed at `test_v6_contingency_g2_and_adapters.py:389–410,417–486`. An additional two-locus sweep passed all 216 finite early-versus-late comparisons.

## 3. Required local checks

| Check | Result |
|---|---|
| `Turn21_Prelock_Readback.py "Hegel Machine" --require-follower-fix` | **PASS — exit 0** |
| `python3 "Hegel Machine/scripts/hegel_contingency/check_freeze.py"` | **PASS — exit 0** |
| Focused regression pytest selection across both changed test files | **68 passed, 82 deselected** |
| `git diff --check 1f287a011..3e8fd8cb0` | **PASS** |

The readback acceptance gates at `Turn21_Prelock_Readback.py:226–235` passed.

- All four mirrored adjacent-moving side cases rejected the unsafe native command.
- All 12 parked, moving-corner and straight-tailgater controls met expectations.
- All seven evaluator replay comparisons matched.

The freeze checker at `check_freeze.py:34–40` reported:

```text
PASS: parent is an ancestor and only contingency paths differ
```

The readback required temporary-directory access for its built-in diagnostics. No repository files were modified.

## Findings

### P0 — None

No production-reachable blocking regression identified within the specified diff.

### P1 — None

### P2-01 — Missing permanent moving-tail stacking regression

**Location:** `test_v6_core_g0_g1.py:835–861`

The new direct rollout test exercises delay zero, while the existing combined-delay follower fixture reaches rest on both partial-brake projections.

A permanent regression test covering unequal `(0, 1)` banks with a moving shorter tail would preserve the numerical verification performed during this review.

This is a nonblocking coverage improvement. The production behavior passed the targeted probes.

---

**Final Tier-L Pass 3 disposition: `PASS_ZERO_P0`**

The reviewed diff preserves T21-P0-01, T21-P0-02, weak-plant front and stop-line protection, and all three specified Path B invariants. Both mandatory closure checks passed.