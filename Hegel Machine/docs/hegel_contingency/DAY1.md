# HegelDrive-Contingency 0.1.0 | Two-day implementation contract

**Scope.** This is a reference implementation for offline testing alongside the sealed repository. The base is `516823d672d61e7826fe8b6e9247c83d1c335c98`. The archive has a repository-relative layout. Unpack in a separate directory, inspect it and copy only the four new `hegel_contingency` directories under `src`, `tests`, `scripts` and `docs` into the new branch. None of the files depends on importing or modifying V1.

The code contains no learned model, Bilibili data, CARLA installation, native scenario runner, Track S planner or VAD adapter. All online timing and outcome claims require new observations. This package takes no action on a vehicle or simulator.

## Run the offline checks

Use Python 3.10 or newer with NumPy. The optional media integration test uses FFmpeg and ffprobe. Run from the repository root after copying the four directories.

```bash
cd "Hegel Machine"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=src:scripts
python3 scripts/hegel_contingency/check_freeze.py
python3 -m unittest discover -s tests/hegel_contingency -v
python3 -m hegel_contingency.prefix_audit docs/hegel_contingency/synthetic.jsonl --expect 4 --priority 2
```

In the standalone extraction directory run only the latter two Python commands with the same working directory and environment. The freeze checker needs the real Git history. It checks ancestry and differences in the current commit, index, working tree and nonignored untracked files. A passing diff does not attest to ignored data files, uncommitted edits on other machines, or historical changes already reverted. Keep generated ledgers outside the code checkout. Check the manifest of the actual committed deployment tree before launch.

The synthetic fixture has four rows. Both target rows pass the 2 s grid. Only the longer row passes 3 s and 4 s. Two other records are explicitly unknown or non-event. The test does not estimate real survival.

## Stream 1 | Media and matching

Obtain the host-side pipeline from the run that produced the ledgers. Record actual location, repository revision if present, script hashes, output hashes, calibration versions, time coordinate system, input identities and how the priority queue relates to the deduplicated set. The G1–G3 paths in the plan were unavailable at the supplied GitHub refs. The format below is a **new adapter schema**.

Build a full census with one representative per canonical deduplicated record. Check the raw-to-canonical mapping, connected split groups and priority intersection before enforcing the optional 26,973 and 3,933 assertions. If priority represents alternative edits, run a separate canonicalized priority manifest and report the overlap. Never add the two counts. Count records, events and split components separately. Choose the primary representative by a frozen rule independent of horizon success. Report the best valid alternate edit as a separate upper-yield analysis.

Keep the following identifiers in a private sidecar keyed by `record_id`: original episode, shot, event, split group, camera family, duplicate and repost links, media hash, clock audit source, annotation version, and label confidence. Group all derived windows and alternate edits together. Use one reference event definition per manifest, for example first conflict-zone entry with a separate contact-reference audit.

### Minimal JSON Lines schema

| Field | Meaning |
| --- | --- |
| record_id, priority | Unique nonempty string and explicit Boolean membership |
| label | target, unknown, other, or non_event. Only target enters the event-relative duration test |
| start | First valid presentation time of the continuous shot that includes the event |
| event | Earliest and latest credible event time as a two-element list. Use null for unknown |
| clean_to_event | True only for an adjudicated continuous shot with no missing physical interval, unresolved edit or replay through the event |
| clock | List of contiguous intervals [media start, media end, minimum rate, maximum rate]. Rate is physical seconds per media second. Use null if indeterminate |
| media | Local relative path under the specified media root if extracting PTS |
| pts | Alternative to media. Strictly increasing actual presentation times for eligible video frames, starting no earlier than start |

Use one absolute PTS origin in seconds within a row. Verify alignment if the original source was decoded relative to its first timestamp. The optional ffprobe tool reads presentation time, which alone cannot identify slow motion or editor speed changes. It assumes all frames inside the verified shot are acceptable. Supply a filtered PTS list directly if frame-level content checks remove frames. Group manifest rows by original file for efficient sequential processing. The adapter scans whole files, caches two files, and reports malformed media. Quarantine failed records explicitly rather than dropping their denominator. Run the synthetic example before providing the real normalized ledger.

```bash
# Set these environment variables to verified absolute paths on the media host.
: "${MEDIA_ROOT:?}" "${NORMALIZED_MANIFEST:?}" "${RUN_DIR:?}"
mkdir -p "$RUN_DIR"
python3 -m hegel_contingency.media_pts "$NORMALIZED_MANIFEST" --root "$MEDIA_ROOT" > "$RUN_DIR/pts.jsonl.tmp" &&
  mv "$RUN_DIR/pts.jsonl.tmp" "$RUN_DIR/pts.jsonl" &&
  python3 -m hegel_contingency.prefix_audit "$RUN_DIR/pts.jsonl" --expect 26973 --priority 3933 > "$RUN_DIR/survival.json"
```

Skip the first Python command when validated PTS lists already exist. Use a fresh run directory for every export. An interrupted output is invalid. Retain the raw-to-adapter reconciliation and the code revision with the JSON report.

**Survival rule.** Integrate the lower clock through the earliest event and the upper clock through the latest event from the same clean start. Lead h requires h + 1.5 seconds. Count `duration_only`, `grid_unverified` and `grid_ok` for definite duration. The first lacks PTS data. The second has insufficient timing precision or samples for the strict grid. Count only `grid_ok` for verified grid survival. Other outcomes retain the distinct missingness or censoring reason. No exact rate follows from the E6 rollout counters.

For each of 16 endpoint-inclusive targets h + j/10, j from 15 through 0, require a distinct real frame whose entire lead interval lies in [target, target + 0.08 s]. The 80 ms tolerance is a pilot choice. Report sensitivity to 40 and 60 ms. The selected indices are for retrospective eligibility auditing. Build the predictor from continuous causal arrivals, use an independent grid of opportunities, and attach labels afterward. Never derive student features from the event-relative sampler, shot age or future edit information.

**Candidate controls.** Use `risk_sets.Window` and `pools` after external split construction, future adjudication and predeclared binning. Each case and control must have a valid history and at least h + 0.5 s of adjudicated future for the symmetric matching panel. Require the whole follow-up to be quiet for a control. Near misses and other conflicts are separate. For a common 4 s endpoint use a 4.5 s clean follow-up for everyone. Report guard sensitivity and cases lost through editing. Split roots before matching. Exact strata contain split, source, camera class, era, clock quality, position bins and horizon. Position contains time since preceding cut, time until next cut, and compilation position. Use those solely for balancing and artifact probes. Add broad road, occluder, relative-speed and opportunity context for N2. The candidate pool does not choose controls or fit propensity weights. Pick distinct roots with a fixed method and cap reuse. N2 is nested in N1. Report unmatched cases and effective counts. A single compilation channel cannot establish road prevalence.

## Stream 2 | Simulator integrity

Start independent Track P, S and N adapters, with separate environments where required. For Track S and N provide only legal timestamped packets and route information. Use a separate evaluator process for world and script state. Run disabled-wrapper equivalence through the final applied control, including the controller's next-tick cache. VAD coordinate frame, units, waypoint horizon, command choice and PID memory must be pinned and tested.

`CollisionLog(run_id)` is a callback for an evaluator-only sensor. Attach with `sensor.listen(log)`. Store all raw events. Synchronize pending callbacks and use `log.snapshot()` before finalizing. Persist a separate frame-indexed table of actor identity, poses, velocities, angular velocities, footprint, command and sensor timestamps. Never query current velocity from a delayed callback. Join with the frame preceding contact and a documented post-impact convention. Preserve actor-pair chains until physical separation. Keep official scores independent. The fake tests cannot establish callback completeness.

Require these eight live fixtures before counting rescues.

1. Stationary rear strike and two-pair chain both appear in raw events.
2. B0 and the disabled wrapper reproduce commands, memory and endpoints.
3. Raw suffix and terminal metadata swaps preserve the complete prefix trace.
4. Rear or side substitutions leave the front prior unchanged and alter a binding constraint.
5. Hidden-present and hidden-absent twins agree until real observable divergence.
6. Fixed-onset and native-onset runs log construction, launch, visibility, actuation, clearance, skipped encounters and timeout.
7. Brake pulses elicit measured responses from every assigned follower model.
8. The delayed rear-impact case is rejected and a loose-follower control passes when other constraints hold. Calibrate tracking error separately.

## Stream 3 | Boundary and delay

`boundary.py` supplies broadcasting displacement and inverse speed, a closed interval union, an exact scalar minimum gap through both stops, and a fixed-grid delay comparison. Use these as independent test references. The minimum gap is a hypothetical signed gap without collision response. The initial fixture has +8.555 m at 2 s and −1.81667 m at 4.1 s. No measured collision severity follows from a negative gap. Fit delay, braking slew, footprint sweep and side/rear response envelopes separately. Preserve a forward-only comparison on the identical candidate library and budget.

`delay_frontier(contracts, now, wait, levels)` expects two maps from an immutable causal policy ID to (contract ID, normalized utility). The first must include every second-map entry unchanged. The code enforces library inclusion. The caller must verify policy causality, support, task horizon, fallback and scores. Hold the absolute terminal time and controller library fixed when testing a delay. Learn or select one action per observable history using discovery data, then evaluate that frozen choice on new roots. Never choose a policy separately for each hidden evaluation outcome.

## Stream 4 | Policy and evaluation

`contracts.py` replays timestamped packet digests, compares traces from identical legal histories, detects first applied-command divergence and checks local support. Compute the trace digest from canonical input features, masks, active cells, posterior, command path and next memory. Include signed floating point representations where bitwise equality is claimed. Register separate time bases for sensor age and runtime wall time. The guard accepts prefit whiteners. Estimate on training groups only, regularize and retain separate categorical support. A gray or unsupported result must route through the correct recovery state outside this helper.

`PolicySeal` binds the complete Git revision and component digests. Calculate digests from the actual deployed files or canonical versioned definitions. Pin the simulator, maps, observation set, paired root manifests, scoring code and thresholds in a separate evaluation manifest that references the policy seal. This hash identifies content. It supplies no evidence that a policy passed.

The first divergence is a change in applied control on an otherwise coupled prefix. Failure of coupling before divergence invalidates exposure-only sampling. Run full paired trials until corrected. No exposed cases imply unknown conditional harm. Keep representative confirmation separate from designed stress trials.

## End of Day 2

Start a fresh DEV engineering wave only when all relevant fixtures have valid receipts. The crossed 12-root panel gives 48 trials per arm. Seven original arms give 336 trials. Eleven arms give 528 trials when B4 becomes three arms and B1+ and Bsim are added. Additional arms, tracks, native timing and nominal route panels require additional budget. Pilot results never authorize deployment or release. Keep official Bench2Drive and Halos evaluation inputs sealed.
