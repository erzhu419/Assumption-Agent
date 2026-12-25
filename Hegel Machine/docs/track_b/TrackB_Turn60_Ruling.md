# Track B · Turn 60 forensic ruling

**ACCEPT the submitted failure record. Close TRACKB-BRIDGE-B255-v1 at B2-r2.**

`FAILED_SCIENTIFIC_SWEEP / FROZEN / RECONCILED`

[Reviewed GitHub commit](https://github.com/erzhu419/Assumption-Agent/commit/beacff2c2152bff266bb3ddc2a53f03cba78fc3c) · `feat/hegel-trackb-prospective` · Session `0eeb4273-d7f9-4c92-aad0-d1ed6a322bdd` · Zurich date 2026-12-24

The executed 120-second amendment retained the frozen scientific screen. Request 0 passed transport and timing validation. The first held-out sweep failed six mandatory comparisons, so the runner stopped before Request 1. The missing −1 sweep precludes a complete day, a full decision objective, a two-day result, or progression. The original B1-r2 empirical conditioning result stands. Both first-attempt failures remain frozen and unmatched.

**Terminal status.** No retry. B3, B4 and P1 stay on HOLD. P0 stays closed. No reset, reference population, washout or controller qualification follows. Current authority remains `authorized=false`, `permitted_gross=0`. The last reported wallet is 337. This review made no ETH or time-service call, created no grant and changed no campaign or repository file.

## 1. What reproduced

I checked all four Turn 60 files and compared the source snapshot against GitHub blob identities. The [B2 transport](https://github.com/erzhu419/Assumption-Agent/blob/beacff2c2152bff266bb3ddc2a53f03cba78fc3c/Hegel%20Machine/src/hegel_machine/track_b/live_b2_transport.py), [frozen evaluator](https://github.com/erzhu419/Assumption-Agent/blob/beacff2c2152bff266bb3ddc2a53f03cba78fc3c/Hegel%20Machine/src/hegel_machine/track_b/bridge_eval.py), schedule, timing, ledger, replay, B1 transport, B2 CLI and both predecessor blobs matched. The verifier checked all 45 Turn-26 file hashes, the B1 and B2 runtime pins, both predecessor files, and the effective Turn-58 reference.

| Check | Result |
|---|---|
| Request 0 | Frozen plan of 93 operations, 23 MSR groups, max 16. Exact CSV of 134,569 bytes, 176 rows × 100 columns. Decimal round trip, schema, command echoes, order, counters, timestamps, blank and health checks passed. |
| Custody | All three transition/marker hashes and seven of eight output hashes recomputed from supplied data. Intent, event order, schema, receipt, manifest, day, public and billing bindings agreed. The eighth hash is the private record commitment. |
| Authorization evidence | Historical grant validated in memory at preflight and booking. Operator GO, dedicated gross exception and empirical waiver agree with the governance record. The waiver is operator evidence. ETH written approval and a fresh pre-SET position measurement cannot be inferred. |
| Clock | NTP offset +0.119 s, RTT 0.2165 s, sample age 22.330 s at booking check. Zero skew allowance and 1 s host allowance. The recorded clock and interruption diagnostics were empty. |
| Timing | Actual preopen 4.293812 s charged as 5 s. Recorded boot 24.092391 s charged at the 27 s floor. Request wall 27.558980 s, host 0.613809 s, close 0.826966 s within 6 s. The timestamp span inside the CSV was 25.697488 s. |
| 120 s replay | Exact digest. One request attempted and received. Margins +10.646928 s before the request and +19.250151 s after it. |
| Frozen 110 s diagnostic | Exact digest. Same sweep failure, margins +0.646928 s and +9.250151 s. This is a timing comparison on the observed trace only. |
| B1-r2 | Re-read the two Turn-52 inputs by pinned hash. All 228 rows reproduced the B1 replay hash and all six conditioning comparisons passed. |
| Replication | Python 3.12.16 with pandas 2.2.3 and 3.1.2, warnings treated as errors and network calls blocked. Rejected modified input files, a modified archive and an incorrect calibration file. |

**Scope of independent reproduction.** The original C3-v2 calibration and 514,435-byte private B2 record were absent from the submitted package. The private SHA-256 agrees across the manifest, receipt, and close event. I could not independently regenerate the original prediction vector from C3-v2, rerun the full private seal, or recover every clock anchor. The operator reports that private readback passed. I did not independently authenticate the provider, underlying operator signature, external session history, or physical state.

For the public replay I took only the recorded prediction at each observed digital-encoder branch and IR count. All repeated keys agreed. There were 49 positive-branch and 46 negative-branch keys, monotone within each branch. The verifier uses them only on these observed inputs. It does not estimate a new calibration from VIS. The frozen code regenerated the complete scored rows, partners, censoring, failures, partial objectives, and both replay hashes exactly, conditional on those predictions. It independently derived the observed timing components and reproduced the receipt's timing digest. The second margin is a replay calculation. No second dispatch took place.

## 2. Scientific finding and corrections

The [frozen screen](https://github.com/erzhu419/Assumption-Agent/blob/beacff2c2152bff266bb3ddc2a53f03cba78fc3c/Hegel%20Machine/src/hegel_machine/track_b/bridge_eval.py#L102-L200) scores the signed residual `(f − V) / 719.5`. For R it selects the matched nominal N outcome at the same role and local index. The group threshold of 0.010 equals 7.195 nominal counts. It is not a 1% relative-gain threshold.

| Centered group | n | Mean residual | Last four | Failed checks |
|---|---:|---:|---:|---|
| Open | 16 | +0.008739 | +0.011511 | Tail |
| R cell | 12 | +0.010107 | +0.011579 | Mean and tail |
| N cell | 12 | +0.010743 | +0.017062 | Mean and tail |
| Close | 4 | +0.014351 | +0.014351 | Tail |

Only labeled angle cells have a mandatory mean check. Open and close have mandatory tail checks. The largest excess came from the N tail, about 12.276 counts against 7.195. Even the narrow R mean excess, about 0.077 count, is real at full precision. The six breaches share measurements and cannot be counted as six independent experimental replications.

- **Rows.** Four blanks passed validation. The 172 illuminated scores comprise 144 service-cell rows, 20 opening/closing rows and eight probe/restore rows. They include 21 censored crossed observations. All 172 passed the individual 0.040 rule. The maximum was 0.031539337 at zero-based row 107.
- **Cells.** The ten nonzero-angle mode cells at eight distinct angles passed, with means from +0.000777 to +0.009091. All 12 angle-cell means and both opening and closing means were positive. The signed row residuals comprised 146 positive, 25 negative and one zero.
- **Matched predictions.** All matched means passed the 0.010 rule. Of 38 individual differences, 37 were below 0.010 in magnitude. R row 93 against N row 107 gave −0.012397794, within the actual individual bound of 0.040.
- **Partial objectives.** Weighted worst errors were 0.000180200 at K=1 and 0.002528785 at K=12. The largest K=12 state error was 0.007546995 for A−. The intended single-sweep B contrast is zero by construction. These differences can attenuate shared prediction error. They cannot waive an absolute screen or certify full `D_lock`.
- **Coverage.** The −1 sweep was never acquired. The day has `complete=false`, `day_digest=null`. The interval from 17:00:18.962Z to 17:01:11.433275Z covers the reported provider start through local close completion.

### What the raw measurements add

The four reported centered mean V/f ratios reproduce. However, the R group at indices 82–93 uses N outcomes at 96–107 about 2.19 seconds later. Its raw VIS mean is 182.000 under a different readout, while its evaluator reference is 452.4167. R and N share the latter outcomes. Treat the nominal opening, N center and closing averages of 0.986428, 0.983269 and 0.977799 as three descriptive summaries. The branch changes from positive to negative after opening, the close contains only four rows, and individual residuals fluctuate. The data do not identify a monotonic physical gain trajectory.

As an **exploratory calibration-independent check**, I compared B1-r2 nominal high-IR rows (IR ≥ 650, n=218) with the B2-r2 nominal opening (n=16). Both use the positive branch. The B1-r2 raw means were 690.3991 IR and 466.2064 VIS. The exact shared IR values cover 55 B1-r2 rows and 10 B2-r2 rows. No prediction or fitted correction enters the calculation.

| Shared IR count | 678 | 679 | 680 | 683 | 685 | 688 | 692 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B2 opening minus B1 mean VIS, counts | −2.80 | −9.67 | −2.00 | −9.73 | −11.75 | −9.53 | −19.90 |

Mean VIS was lower in all seven overlapping bins. The equally weighted mean difference was −9.34 counts. The comparison is descriptive and post hoc. Counts repeat within sessions, encoder angles differ, and B1 samples come from a different command sequence. Neither this check nor the submitted B1 V/f estimate identifies a thermal, time-of-day, positioning, or previous-configuration cause. The reported idle observation is evidence of readiness. Prior led_matrix use provides context. The sessions lack a controlled comparison of prior configurations.

## 3. Financial lineage

| Consumed campaign | Wallet path | Gross | Refund | Net debit | Disposition |
|---|---|---:|---:|---:|---|
| B1 attempt 1 | 484 → 394 → 458 | 90 | 64 | 26 | Failed, frozen, unmatched |
| B1-r2 | 458 → 368 → 416 | 90 | 48 | 42 | Conditioning accepted, matched |
| B2 attempt 1 | 416 → 306 → 390 | 110 | 84 | 26 | Failed, frozen, unmatched |
| B2-r2 | 390 → 270 → 337 | 120 | 67 | 53 | Scientific sweep failure, frozen, reconciled |
| Total | 484 → 337 | 410 | 263 | 147 | No remaining authority |

The 20-ID preflight page matched the earlier B2 attempt’s ordered postflight page. The two new records are the session-specific −120 charge and +67 reconciliation. Newest first, these precede the first 18 old IDs. The accounting total leaves both earlier unmatched decisions unchanged. The records show zero active sessions and experiments at postflight.

The SDK and HTTP stop echoes agree. UTC expiry minus close invocation gives 68.354743 s. The reported multi-clock bound of 68.354620724 s is tighter by 122.276 microseconds. Unused time 67.771 s falls below both, by 0.583620724 s under the tighter bound, and floors to 67. The recorded refund is exact. The incremental cost avoided by halting cannot be inferred without the unobserved completion time. Report **67 credits refunded**.

## 4. Decision and suggested scientific wording

**Choose Path 1.** Preserve the original preregistered scientific thresholds, both failed first attempts, the timing amendment, budget exception and empirical waiver. Archive this as a negative qualification result for the executed protocol. Keep the remaining 337 credits unallocated. Do not replace a measured score, normalize away the observed discrepancy, retrospectively drop a row or claim a successful day.

> In the first held-out B2-r2 sweep, the frozen B255 transfer rule exceeded its prespecified centered mean and tail tolerances despite acceptable individual errors and partial decision contrasts. The online gate stopped acquisition before the reverse sweep. B1-r2 had passed its distinct conditioning screen. The observed discrepancy limits transfer under the tested conditions. Its physical cause and the complete-day decision objective remain unresolved.

Path 2 is worth a new study only if a mechanistic question or a deployable correction warrants independent validation. Preregister a separate identifier, authority, budget and stopping rule. Counterbalance prior configuration and warm-up across independent sessions, standardize encoder approach, record temperature if possible and select a session-level primary endpoint. If an anchor is proposed, specify what the deployed system can observe, charge its cost, lock its transformation before outcome access and evaluate on disjoint held-out rows and sessions. A VIS-based anchor changes the information available to the method. Treat all Turn 60 data as development evidence for any new protocol.

## 5. Archive and read-only reproduction

Retain the exact four attachments, both original predecessors, all historical seals and the operator-private calibration and trace. Store the new terminal archive separately, without modifying any sealed campaign or active authority. Keep this report or the hashes in a separate append-only record. Digests detect changes relative to the retained pins and do not establish independent provider provenance.

| Item | SHA-256 |
|---|---|
| TRACKB_TURN60_B2_R2_ARCHIVE.json, 17,364 bytes, no trailing newline | `d61135f228cd093e32cf000541b5c4d12b61dabcf2cc76db3bb6091b783ebbad` |
| TrackB_Turn60_Verify.py | `54e4825af29946f0d22113eef7d743c199c6ba44f0f86f608a4dfecf9017c49c` |
| Raw Request 0 CSV | `421af936e522fde513f50c22a6dd5e1a7d0ad9519d537c5c35fbeba32b985997` |
| Postflight ordered IDs | `cf5b4d234172512de2e4d2524e165a0e2ade0042d378cc37cecbeb945b993546` |
| Sweep | `f98745a9feacd48cc2c1c9c5bc399f13284713d8c1c0ac26e3337c4fc3719ec7` |
| Effective replay | `bc2544459cee7d07dc8f9e510aceadbf4414c939742ddaf33d3e1b368e50ec88` |
| Frozen diagnostic | `4d8e92014aed04ca444698e8c33f43ffa13dccdad697166b58adabb7f5a28f6f` |

Use the reviewed commit and Track B dependencies. Keep the archive beside the verifier and original attachment names in the evidence directory.

```bash
python -B -W error TrackB_Turn60_Verify.py "/path/to/Hegel Machine" /path/to/turn60
```

Add `--b1-evidence /path/to/turn52` for the pinned B1 bundle and TXT comparison, and `--attempt1 /path/to/b2_attempt1_verification_bundle.json` for the original Turn-55 page. Both options were exercised. To regenerate predictions, add `--calibration /path/to/original/c3_v2/pilot_calibration.json`. For the complete private readback, use `--sealed-campaign` with the original absolute campaign path in the operator's original worktree. The last two modes require local evidence unavailable here. The verifier has no live mode.
