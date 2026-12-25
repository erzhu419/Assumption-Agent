# HEGEL-TRACKB-MK2-V3 optical preregistration

**HOLD.** Protocol `HEGEL-TRACKB-MK2-V3-STAGE1` has `authorized=false`,
`permitted_gross=0` and no active allocation. The prospective endpoint is binary
optical qualification per session. The later scientific question is when one
diagnostic recovers its intervention cost. Report measurement accuracy, choice
quality, latency, custody and financial settlement separately.

## 1. Lineage and evidence

Freeze v1 at `34780a1d8898c9e86b739539129ca29c8fc67fbc`. The [Turn 60
archive](TRACKB_TURN60_B2_R2_ARCHIVE.json) has 17,364 bytes and SHA-256
`d61135f228cd093e32cf000541b5c4d12b61dabcf2cc76db3bb6091b783ebbad`.
B1-r2 retains conditioning only. B2-r2 remains **FAILED_SCIENTIFIC_SWEEP /
FROZEN / RECONCILED** with six failures. Preserve both earlier unmatched
attempts, their costs and their statuses. No v1 reopening, rescoring or
transfer of authority. Replay under V3 is development evidence only.

The prior slot carried the label “preceding led_matrix observed, thermal dose
unknown.” Its 885 scheduled seconds say nothing conclusive about illumination
duty, actual release, intervening actions or temperature. Upstream changes are
consistent with differential gain drift. Optical coupling, electronics, timing
and treatment history remain plausible explanations.

The last recorded wallet was 337 after a charge of 120 to 270 and a credit of
67. Pin the latest ordered 20 transaction IDs to SHA-256
`cf5b4d234172512de2e4d2524e165a0e2ade0042d378cc37cecbeb945b993546`.
[Stage 1 constants](../../src/hegel_machine/track_b_v3/spec.py) bind the
session and both transaction IDs, the ruling, verifier and five reused v1
modules. Verify these and all 45 Turn 26 files before access.

The inactive template leaves `approved_transport_commit` empty. An active
grant requires a reviewed 40-character lowercase hexadecimal Git commit ID.
Historical v1, Turn 59 and Turn 60 commits are ineligible. Before provider
construction, verify that HEAD equals this ID with Git replacement objects
disabled. For each of the five V3 files (`__init__.py`, `spec.py`,
`evaluator.py`, `transport.py` and `run_v3_live.py`), require identical
committed and working-tree bytes and a matching `v3_code_sha256` entry.
Historical replay checks the recorded grant and code hashes without requiring
the current HEAD to equal the approved commit.

## 2. Frozen private measurement

Use C3-v2 `pilot_calibration.json` with SHA-256
`d83719566d5dd9c0d937dbd466f3b9abb8bd01d16554715065df4f89690738ae`.
In the 165,821-byte `0001_L2.csv` with SHA-256
`a5e101b849d51245f3a5304825e6e793320c5b5872c88a4f52526d141bf32a02`,
all 68 rows at RGB (0, 0, 255) provide the VIS1 and IR1 medians 10712.5 and
15626.5. Require upstream VIS (1, 3) and IR (2, 3) echoes at both planes.
Keep auxiliary emitters off, IR3 (2, 3), nominal VIS3 (1, 3) and reduced
VIS3 (0, 3). Acquire one frame per scheduled observation with zero discards.

**M2_roll16** starts empty in each session. Push every scheduled illuminated
S1 pair once in validated order, including reduced, diagnostic, restoration,
neutral and censored rows. Exclude blanks. Carry the last 16 pairs across
requests. Compute separate medians $m_V,m_I$ including the current frame,
using all available rows through frame 15 and averaging the central pair for
even counts. No backfill or outcome selection. Freeze the prediction vector
before joining VIS3.

Choose the positive branch exactly when digital angle 2 minus digital angle 1
is at least $2.004950287602298^\circ$. Compute
$u=\mathrm{IR3}\times15626.5/m_I$ and
$\widehat V=f_{\rm branch}(u)\,m_V/10712.5$. Both raw IR3 and $u$ must
lie in the same closed support, $[0,718.2446712001276]$ for positive and
$[3,716.1279864099595]$ for negative. Unsupported inputs fail. Preserve
unresolved loss intervals $[0,1]$ without clipping, extrapolation or rescue.
Co-report descriptive `M1_open16` with fixed opening medians, including
retrospective opening scores, and `raw_v1` with fixed C3 gains.

The reference $V$ is nominal VIS3 under actual illumination. Match reduced
rows to nominal partners by sweep, angle, role and local frame. Use
$e=(\widehat V-V)/719.5$ and $L(V)=\min(1,|1-V/464.7251045496894|)$.
The distinct health reference is 470.5. Require exact schema, finite data,
command echoes, consecutive counters and increasing device times within
requests. On every row at acquisition and replay, compare each motor's
`pol_1` or `pol_2` command echo with its scheduled command to within 0.0001°.
Separately require the absolute difference between each digital encoder and
its scheduled command to be **≤1.5°**, a closed decimal bound recorded as
`thresholds.encoder_consistency_deg` in the custody manifest. The maximum
deviation across archived `lt-aeon-dlpv` sessions was 0.666°. The bound
allows more than 2.2 times that deviation while rejecting an encoder stuck
at a different L1 cell, given the minimum cell spacing of 13.3875°.

All six optical readings must be nonnegative and below $0.95\times65535$.
Lit VIS/IR readings must exceed
(1, 13), (6, 0), (2, 5) by plane. Only crossed L1 geometry permits plane-3
censoring, retaining worst count errors and unresolved losses. Blank VIS3
and IR3 medians must be at most 2 and 5. Opening, return and closing
last-four VIS3 means must be within 5% of health. Keep last-four VIS3, VIS1
and IR1 means within 3% of the original opening.

**Sensitivity alarm.** In each sweep, for each S1 channel, require
$|\bar R/\bar N-1|<0.01$ for each matched 12-frame cell at 0° and ±37.35°.
Apply the same bound to each nominal ±50.7375° mean relative to nominal
center. Record signed differences, acquisition order, first reading, last-four
mean, first minus tail and rolling medians before and after each cell. This
screen alone cannot establish equivalence.

All controllers receive only `PublicInput(arm, prefix_vis_3, diagnostic_vis_3)`,
with an absent diagnostic for alignment. Withhold S1, IR3, both S2 readings,
encoders, polarizers, applied sign, detector modes, currents, counters, times,
context, evaluator outputs, prior arm state and branch metadata. A public S1
ablation requires a new contract and equally informed baselines.

## 3. Stage 1 eligibility and stop rules

Use interactive `lt-aeon-dlpv`, Light Tunnel Mk2, standard 1.1, revision
`181cb9027176ae615ad878ac1578ea156609f927`. Exclude `lt-demo-ch4lu` from
primary calibration, replication, timing and feedback. Each block requires
separate review, explicit operator GO and a fresh grant for one 120-second
booking. Under `explicit_stage1_97_credit_floor_defer_w0`, two 120-credit
ceilings leave $337-240=97$ without refunds. Prohibit purchases, transfers,
reserve use, refund reuse, automatic successors and retries.

Before L1, privately commit the opening direction, the ordered
`paired_context_draw` and one common `calendar_policy`. The draw must specify
distinct, nonempty `l1_stratum` and `l2_stratum` labels, neither `unknown`.
For each block set `target_context_stratum` to its assigned label and take
the first eligible window for that stratum. Bind the L2 grant to the sealed
L1 draw and policy via `l1_paired_context_draw` and
`l1_calendar_policy_sha256`. Preserve the same `qualifying_windows`,
`ambiguous_context_precedence` and `calendar_stop_utc` on both dates.
Commit the independent concealed sign and arm order before L2 access.
Record configuration, start and end or censoring, intervening
uncertainty, idle interval, illumination, ambient and device temperatures,
startup, Zurich date, time bin and encoder approach. Record unknown history
as `unknown`. Apply the sealed ambiguity rule solely to eligibility. Never buy
a warm-up, induce a reload or substitute a window based on results.

Require an unexpired grant before the calendar stop, confirmed limits and
positions, no active session or experiment, and NTP evidence with absolute
offset ≤0.15 s, RTT in (0, 1] s and age in [−5, 900] s. Opening clock skew
allowance is 0–1 s for opening chronology, including at reconciliation.
Apply zero skew to refund and unused-time ceilings. Require each observed
and forecast request wall strictly between 0 and 54 s. Raise STRESS floors
with measured rates. Carry forward completed motor positions and actual
elapsed time, including host work. Reprice only unfinished requests.

At opening, boot, dispatch, watchdog rearm and each continuation, require
the most expensive compatible remaining work, remaining host allowance and
six seconds for cleanup to fit under the gross cap and before session expiry,
grant expiry and the UTC calendar stop. Check both current UTC and the
earliest monotonic deadline projected from available clock anchors. Enforce
the same constraints in sealed replay. Close once when ownership is
established, even after expiry. If an opening reply is lost, require a
unique active session with matching identity, configuration and lifetime,
a matching new charge, a 120-credit wallet drop and zero active experiments
before inferring ownership, regardless of the interruption class. Never
send a blind stop.

Stop on invalid responses, failed mandatory gates, ambiguous clocks or
positions, or missing evidence. Quarantine partial payload bytes in order,
including bytes received inside an interrupted HTTP chunk, up to the capture
limit. A raw capture storage failure fails technical, rehearsal and replay
gates. Preserve cleanup and independent financial reconciliation, and seal
the failed result when storage permits.

### V3-L1

Run the drawn sweep and its reverse in one booking, preserving opposite N/R
orderings. Requests have 93/176 and 91/160 operations/frames, costing
36.162203 and 34.190869 s STRESS. With 1 s host allowance, preopen plus
boot may take at most 42.646928 s. Require both partial screens and the
full day on the same M2 predictions, carrying the first request's final
window into the second. Require all 336 rows, including four blanks.

Require absolute individual and matched individual errors below 0.040.
Require matched means, 24 angular cell means, centered last-four means
including opens and closes, and eight paired role means below 0.010 in
magnitude. At $K=1,12$ require all same-sweep, statewise shared and weighted
worst unshared evaluator-error bounds below 0.010. Require raw checks and
the S1 alarm screen. Equality fails every strict bound. Report 28 cells,
maximum absolute cell, tail, individual and matched biases, contrast-error
envelopes and every component failure by method. A passing raw shadow is
compatible with feasibility. Superiority remains untested.

### V3-L2-LOCK

Require sealed, passing and reconciled L1. Reconstruct its receipt, wallet,
postflight page, close, Zurich date and each method's opening tail from
private evidence. Compare each L2 opening only with the same method's L1
tail. Only `M2_roll16` gates qualification.
Require at least 217 credits before L2. Verify both elapsed time ≥86,400 s
from L1 close and a strictly later `Europe/Zurich` date at preflight, opening
and sealed replay.

| Request | Alignment first | Probe first |
|---|---|---|
| Q0 | Four blanks and 16 nominal open | Same |
| Q1 | Alignment return and prefix | Probe return and prefix |
| Q2 | Aligned service | Diagnostic and restore |
| Q3 | Probe return and prefix | Locked service |
| Q4 | Diagnostic and restore | Alignment return and prefix |
| Q5 | Locked service and final return | Aligned service and final return |

Use one hidden A sign (±451 ticks) throughout. For each request, freeze
`M2_roll16` predictions and screen **every illuminated row**, including
anchors, returns, prefixes, diagnostic, restoration and service. Exclude
only the Q0 blanks. Require supported predictions, no unexpected optical
floor and $|e|<0.040$ on every such row before releasing public input,
committing an action or dispatching the next request. Record individual
failures in the request audit and reproduce the screen during replay.
Before Q1 require the absolute Q0 last-four mean residual and its absolute
difference from the L1 opening tail below
0.010. Each arm begins with 16 neutral frames, an anchor and a scored prefix.
Require absolute return tail below 0.010 before releasing that prefix. The
same request already acquired it. Clearing the rolling window establishes
no physical washout. After the anchored +30.0375° diagnostic and restoration,
release the probe projection, log its decision and commit −332, 0 or +332
ticks before dispatching the anchored 12-delivery service. Retain and execute
valid misclassifications. Preserve the expected state, prediction and
diagnostic correctness in the public and evaluation reports even if a
later request fails. End with 16 neutral frames. Require absolute final
tail and opening-to-final tail change below 0.010. Skip unmatched cross-day
closing comparisons and raw S1 equality tests.

Each of 12 leaves has 103 operations, 38 measurement groups and 101 frames.
Price all three remedies until commitment. Worst STRESS is 55.584 s, leaving
14.416 s at 42 s startup, 2 s host and 6 s cleanup. Host allowance may be
1–2 s. These are forecasts. Report reconstructed IR and measured VIS
$D_{\rm lock}(K)$ plus wall sensitivities for $K=1,\ldots,12$. Require
absolute IR-minus-VIS contrast error below 0.010 at 1 and 12. **Neither
crossover sign gates rehearsal.** Escalation requires technical completion,
passing evaluator gates, correct diagnosis, exact sealed replay and matched
settlement. Two dates support only bracket replication. Context robustness
requires identical payloads on independent days with reversed orders.

**V3-W0 remains deferred.** A further 90 credits would leave 7. A 15%
reserve on 330 gross would require 389 credits. Require independent wind
timing and fixed bursts before considering a step. Keep baseline minus fan-off
≥1 Pa, two steady six-sample windows with gap ≤0.5 Pa and absolute trend
≤1.25 Pa/s, strictly decreasing exhaust, both verified drops ≥0.5 Pa and
mismatch ≤0.5 Pa. Freeze the first bracketed hatch. A 4.5 s cycle permits
93.75 ms on average over 48 intervals. One pulse cannot estimate p95.
Failure closes wind expansion. Success permits only W1/W2 planning.

## 4. Stage 2 scientific roadmap and confirmation gate

Price the device-operational locked comparison first. Define
$J=(\sum L+1.4048947448370854\,s)/16$ with scored prefix, through-restoration
macro when used and service through $K$, timed from device anchors.
$D_{\rm lock}(K)=E[J_{\rm align}-J_{\rm probe}]$ uses both prefixes of the
same paired paths. Separate incremental remote latency and billed occupancy.
Full-request wall sensitivities cannot estimate termination at $K=1$. A
wall-primary trial needs separately terminated paths and symmetric overhead
rules. Adaptive $A(K)$ requires four fresh paths per block crossing both
forced assignments with both endpoints, feedback and $15-K$ later decisions
under a common policy.

Under perfect discrimination, common service cancellation and A+/A−/B weights
1/4, 1/4, 1/2, plan with
$D(K)=[0.2729307021K-\gamma(1.0279405+h)]/16$. Device-only $K^*=5.29$.
An incremental submission of 4.483 s moves $K^*$ to 28.37. At 12 deliveries
only 1.3033 s of extra latency fits the positive prediction. Measure actual
latency components. Prospectively test a physical, out-of-sample $K=7$
falsifier with independently validated one-sided and two-sided diagnostics
(0.8439 versus 1.5630 s). At $K=7$, `TrackB_Turn61_Checks.py` predicts
+0.0291 (+0.029148 to six decimal places) versus −0.0340. Turn 61 prose
cited +0.0292 for the first planning value. Freeze intervals
and a sign test, measure reliability and timing, equalize action opportunities,
use fresh trials and compare against constant savings.

* Simulate 32 (8/8/16) and 48 (12/12/24) independent locked pairs. Balance
  signs, periods, order, context and days. Blind draws through sealing.
  Independently fit costs and freeze likelihood, actions, diagnostics and
  continuation. Keep mistakes in assigned arms and include missingness.
* Validate fault/sham histories, settings, both signs and orders, first
  delivery and endpoints in independent sessions. Vary S1 at common branch
  and supported IR, accounting for probe time and rolling history. Validate
  reachable mistakes and B against independent nominal truth. Retain bounds
  for censored or unmatched outcomes. Material bias stops physical claims.
  Unbounded reference bias limits reporting to proxy effects.
* For a physical crossover require one-sided 95% bounds $U_1+b_1<0$ and
  $L_{12}-b_{12}>0$, including joint uncertainty in simultaneous differential
  bias allowances. Resample whole blocks, bookings or balanced days together
  with both endpoints. Check studentized inference against design-respecting
  randomization. Use fresh bookings if independence is unsupported.
* Independently run ≥10,000 simulations per material alternative and null
  boundary, including both single-null faces and the corner, drift, carryover,
  wrong actions, slow tails, slot loss and day effects. Require joint power
  LCB ≥0.80 and false-positive rate UCB ≤0.055. Publish uncertainty.
* The separate adaptive scenario has 30 blocks, 120 bookings, p95 contingency
  11 at 95% slot success and 15% reserve. Indicative liabilities are 16,343
  or 18,960 credits (`$261.49 / $303.36`) before controllers and wind.
  Reprice locked trials separately and protect their power first.
* Prioritize selector G, matched Bayesian no-extra policy P and competitive
  periodic F, then trigger ablation R and weaker reference C. Separate
  probing value from selector value. Wind needs independent calibration,
  held-out overlap, incremental discrimination over ordinary service,
  distinct remedies, no-change control, 0.55 versus 0.80 excitation, full
  cycle p95 and adequate precision. Predict the regime before test access.
  Center publication on tested predictions, including failures. Avoid general
  priority claims, venue guarantees or adaptive conclusions from locked paths.

## 5. Offline acceptance and status

| Check | Required evidence before review |
|---|---|
| Authority | Separate single-use roots `workflow/03_trackb_v3/v3_l1` and `v3_l2_lock`, empty before intent. Bind code, stack, grants, configuration, draws, calendar, exact plans, wire, frame map, clocks, thresholds and outcomes. Use exclusive POSIX locking, 0700 directories, 0600 files and append-only transitions. |
| Evaluator | Private pinned C3 and B2-r2 replay with unchanged v1 failures. Public disjoint sessions, prefix lengths 1/15/16/17, eviction, carry, resets, blanks, both cell orders, support edges, floors, saturation, strict equalities, invariance to future and VIS3 changes and exact online replay. |
| Blinding | Mutate private fields at fixed public input. Check both sweeps and all 12 leaves, wrong actions, invalid responses, interruption and logged gate, release, commitment and dispatch order. |
| Custody and settlement | Exercise worst-branch limits, POSIX alarms, partial HTTP bytes, no retry, close-once recovery and independent financial failures. Verify matching charge, refund bounded by remaining lifetime, wallet and idle status. Rotate the 20-ID digest only on verified pages. Reconstruct events, CSVs, projections, decisions, predictions, timing and settlement. Reject altered bytes, manifests, transitions and permissions. |
| Portability | Block sockets and login, disable bytecode and treat warnings as errors. Require stock causalchamber 1.0.0, Requests 2.34.2, urllib3 2.7/2.8 and pandas 2.2.3/3.1.2 with reciprocal journal readback. Run public tests in a clean clone without `workflow/`. Only absent private evidence may skip its own checks. |

The default `scripts/track_b_v3/run_v3_live.py` exits HOLD before transport
imports or writes. `--print-grant-template` produces an inactive proposal.
Explicit `--verify-grant-only` and `--verify-bundle` require `--grant`.
Omission exits with usage error 2 before transport imports. Exit 0 from
`--verify-bundle` confirms exact offline reproduction of the sealed bundle.
Read its JSON `passed` field for the scientific outcome, which may be
`true` or `false`. Offline verification confers no authority. Missing evidence,
failed gates or unmatched finance halt progression. No threshold changes,
automatic retries or result-based substitutions. Hardware, funding, reset,
population qualification, P1 and Stage 2 remain on **HOLD**.
