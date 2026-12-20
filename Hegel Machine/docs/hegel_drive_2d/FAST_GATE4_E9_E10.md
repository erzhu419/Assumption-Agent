# Fast Gate 4 · E9 NAVSIM and E10 Halos-366

This is a pre-unseal implementation. All development checks use synthetic fixtures.
No terminal result or deployment claim follows from those checks. Run from
`Hegel Machine/`. Keep outputs outside all input trees. The commands below
describe the evaluation jobs for an authorized run.

| Dependency | Required revision |
|---|---|
| NAVSIM | `0a380a9063d7162ec93d0f51e9990ebac585f720` |
| WoTE | `298957c128a91d41a1c6075bd0bb6e7e845e093f` |

Every receipt records both pins. Supply `--navsim-checkout` and
`--wote-checkout` to check and record local Git HEADs. Omitted paths leave
the pins as declarations. Use the same checkout arguments throughout a run.
These checks cover commits only. Use clean checkouts and put the pinned NAVSIM
checkout on the import path for official scoring and comfort. Only load trusted
local metric-cache pickles. Stage outputs are atomically replaced. Publish one
shard per zero-based index and wait for the whole stage before merging.

## E9 inputs and integrity

Use the multi-regime Top-15 A1 output from [Fast Gate 3](FAST_GATE3_E8.md).
`e8_replay_and_policies.json` contains the seed, fold definitions, release
diagnostics, predicates, decisions, fixed expert and digests. E8 discards the
ridge vectors, support guards and complete M_10 cell table. Reading the audit
alone cannot reproduce the policy.

The loader runs the original E8 fit in a private function namespace to retain
the models passed to its frozen evaluator. E8 itself builds all features, folds,
shortlists, ridge fits, certificates, and guards. Only development labels enter
the fit. Navtrain calibration or lockbox **features** supply the parity check.
Only WoTE models and the frozen failure bank reach Track A. The loader checks
the E8 root order, feature and shortlist receipts, parity canary, label digest,
folds, complete audit, guard counts and selection diagnostics. When present,
`e8_selected_trajectories.npz` must match its digest and every selected A1 index
and pose. Without it, supply an independent feature SHA-256 and the unscored
transfer summary. Replay-scored archives require the selected file.

Keep `e8_features.npz`, `e8_shortlist_labels.npz` and both sibling JSON receipts
with the E8 output, or use `--features-dir` and `--shortlist-labels-npz`.
Supply independent `--policy-sha256` and `--features-sha256` values from the
freeze record for strict pinning. The E8 JSON binds label bytes directly and
relies on the sibling receipts for feature provenance. E9 records both digests,
the exact file hash of the E8 JSON, ridge hashes and memory hash.

Use a JSON list of roots or an object containing `roots`. Each row has a unique
`token`, `log_name`, `parent_trip` and `split`. Keep the same rows and order as
the WoTE cache. Set `split` to `navtest` or `navhard_two_stage` for Track A.
If present, `dataset` agrees with the split. Predeclare `stratum` as
`hard` or `nominal`, or set Boolean `hard` and `nominal` fields. Unspecified
two-stage groups default to hard. A mapping takes the now-frame cohort and
parent trip. Missing subsets have null estimates. The cache is the Fast Gate 1
`shard_*/batch_*.npz` layout, including all five WoTE tensors and `top1_index`.
Scoring supports the official metric-cache metadata index or the E8
`<log_name>/unknown/<token>/metric_cache.pkl.gz` layout.

## Track A commands

Set `E8`, `TRAIN_ROOTS`, `POLICY_SHA`, `FEATURE_SHA`, `ROOTS`, `CACHE`,
`METRICS`, `OUT`, and `NUPLAN_MAPS_ROOT` to the appropriate inputs and output.
Use a separate output directory per dataset. Select shard `K` of `M` and
`W` workers. Keep the same shard layout for inference and scoring.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
e9=scripts/run_fast_gate4_e9_navsim.py
frozen=(--policy-json "$E8/e8_replay_and_policies.json" --navtrain-roots-json "$TRAIN_ROOTS"
        --policy-sha256 "$POLICY_SHA" --features-sha256 "$FEATURE_SHA")
common=(--roots-json "$ROOTS" --out-dir "$OUT" --num-shards "$M" --workers "$W")
part=("${common[@]}" --shard-idx "$K")
python3 "$e9" infer-policy-shard "${part[@]}" "${frozen[@]}" --cache-dir "$CACHE"
```

For navtest run the score command on each shard, then merge once.

```bash
python3 "$e9" score-one-stage-shard "${part[@]}" --metric-cache-dir "$METRICS"
python3 "$e9" merge-one-stage "${common[@]}"
```

For navhard_two_stage set `PAIRS` to a JSON export of the official
`reactive_all_mapping` list, optionally wrapped in an object with that key.
An example with two branches is
`[["now","prev",[["n1","p1"],["n2","p2"]]]]`.
Supply complete token coverage. Preserve branch order.

```bash
python3 "$e9" score-two-stage-shard "${part[@]}" --metric-cache-dir "$METRICS" --mappings-json "$PAIRS"
python3 "$e9" merge-two-stage "${common[@]}" --mappings-json "$PAIRS"
```

The inference shard contains 8 × 3 ego-frame poses, indices, routing details,
wall time and a repeat-decision check. Cache loading, verification and the
untimed repeat are outside each arm's `perf_counter_ns` interval. Use one
worker per process for latency measurements without thread contention.
Compressed JSON score shards retain one copy of the simulated states per
distinct trajectory per root. Merges check receipts, token order, inference
hashes and model provenance. The `fast_gate4_e9_one_stage` and
`fast_gate4_e9_two_stage` prefixes each produce a summary JSON, report
Markdown and receipt JSON.

### Scoring conventions

- A is frozen WoTE Top-1. M_00 is SharedShield. D is M_11. ShortlistFixed,
  CalibratedReward, StrongFlat, M_01 and M_10 use the original E8 ranking
  and routing functions. All alternatives have A1 authority.
- EvoAD_Frozen_Matched uses `train_discovery` and `train_bridge` only. Store
  normalized deployable scene vectors for LogReplay A scores below 0.80 with
  a safe improvement of at least 0.05. Both continuation collision flags
  veto a correction. Transfer the winning expert, or the shortlist rank if
  no named expert produces the winner. Use cosine top five with similarity
  at least 0.90 and a majority vote, breaking ties by nearest occurrence.
  Apply the shared repair and fall back to SharedShield on no match.
  Inference never appends failures or updates a policy.
- The [pinned scorer](https://github.com/autonomousvision/navsim/blob/0a380a9063d7162ec93d0f51e9990ebac585f720/navsim/evaluate/pdm_score.py)
  runs at 40 × 0.1 s with the human penalty filter enabled. ORIGINAL uses
  LogReplay and SYNTHETIC uses NavsimIDMTrafficAgents. This Gate 4 traffic
  choice differs from the [upstream two-stage launcher](https://github.com/autonomousvision/navsim/blob/0a380a9063d7162ec93d0f51e9990ebac585f720/navsim/planning/script/run_pdm_score.py#L70-L123),
  which instantiates the reactive configuration twice. The trajectory endpoint
  is transformed from the last submitted pose using the initial rear axle.
- The [one-stage protocol](https://github.com/autonomousvision/navsim/blob/0a380a9063d7162ec93d0f51e9990ebac585f720/navsim/planning/script/run_pdm_score_one_stage.py)
  pairs adjacent times within each log after merging. An unpaired frame drops
  the two-frame comfort weight. Recompute the scalar after human filtering.
- For paired scenes, [SceneAggregator](https://github.com/autonomousvision/navsim/blob/0a380a9063d7162ec93d0f51e9990ebac585f720/navsim/planning/simulation/planner/pdm_planner/scoring/scene_aggregator.py)
  supplies the aligned comfort and branch weights. Each side uses its own
  endpoint and normalized `exp(-distance² / 0.2)` with uniform fallback
  for a near-zero or NaN sum. Multiply stages separately on each side and
  average both products. J_fixed replaces only the two vectors of weights
  with A's. Delta_weight is J_official minus J_fixed. Effective branch count
  is the reciprocal sum of squared normalized weights. Sign disagreements
  ignore ties within 1e-12. Missing or invalid tokens exclude their complete
  groups across arms. The summary retains the reasons and all group scores.
- The point estimate is the equal-unit official mean. Resample whole parent
  trips with all arms paired and normalize by sampled unit count. The default
  is 2,000 draws with seed 20261220. The strongest comparator is selected
  again in each draw. Cluster normal intervals and percentile bootstrap
  intervals are separate. Single-trip intervals are unavailable.
  `I_VH = J(D) - J(M_01) - J(M_10) + J(M_00)`.

| Audit | D against A |
|---|---|
| L1 | Positive mean score gain on hard units |
| L2 | Count every lower nominal score. Report exact ties, observed harms and one-sided Clopper–Pearson 95% upper limit separately. At 0/120 the limit is about 0.0246554 |
| L3 | Veto any new at-fault collision, measured per valid token as NC falling from 1 |
| L4 | Maximum D latency strictly below 5 ms. Report P50, P95, P99, maximum and fraction above 5 ms for every arm |
| L5 | Repeat inference on identical inputs and compare routes, indices and pose bytes |

## Track B on a disjoint navtrain stream

Use `dataset=navtrain` and `split=train_stream` or `navtrain_stream`.
Every token, parent trip and log must be disjoint from the entire E8 manifest.
The manifest order fixes the stream. Use one shard for a single evolving
history. Multiple shards run independent strided streams with separate reports.

```bash
python3 "$e9" run-track-b-dev-stream "${frozen[@]}" --roots-json "$STREAM_ROOTS" \
  --cache-dir "$STREAM_CACHE" --metric-cache-dir "$STREAM_METRICS" --out-dir "$STREAM_OUT" \
  --num-shards 1 --shard-idx 0 --workers "$W" --rounds 3 --capacity 256
```

Each batch commits its decisions before receiving LogReplay feedback. Each arm
is charged the same 15 slate evaluations and one executed-path evaluation per
root. Identical paths share calls. Feedback omits paired comfort. Keep the most
recent corrections up to capacity and update only between rounds. Hegel starts
from D and learns corrections by command, speed bin and frozen predicate cell.
Matched EvoAD ranks retrieved shielded preferences by predicted PDM plus prior
gain. Native PAR applies the nearest terminal correction to A with a smooth
ramp bounded by 2 m longitudinally and 0.6 m laterally, backing off under
kinematic checks. These are local failure-memory comparators. Native PAR
has `A2_PAR_NATIVE` authority. The separate `fast_gate4_e9_track_b` reports
carry no Track A ranking.

## E10 vector replay

Set `HALOS` to the licensed release root and `VECTOR_OUT` to a separate
directory. The evaluator requires the literal Boolean
`eval_only_no_training=true` in `EVAL_ONLY_LICENSE_GUARD.json` before any
scene read. It groups manifest rows by artifact UUID and reads only the two
scene JSON files under `releases/26.12/scenes/<artifact_uuid>/`. Explicit
JSON asset entries with digests are verified. Archive entries serve as
metadata. The evaluator records per-UUID exclusions and never trains, tunes
or writes back.

```bash
e10=scripts/run_fast_gate4_e10_halos.py
vector=(--halos-dir "$HALOS" --out-dir "$VECTOR_OUT" --num-shards "$M" --workers "$W"
        --policy-json "$E8/e8_replay_and_policies.json")
python3 "$e10" eval-halos-shard "${vector[@]}" --shard-idx "$K"
python3 "$e10" merge-halos "${vector[@]}"
```

Run every shard before the merge. Read `fast_gate4_e10_halos_summary.json`,
`fast_gate4_e10_halos_report.md` and `fast_gate4_e10_halos_receipt.json`.
Report all four named arms, overall and per tag. Exact one-sided binomial
limits use evaluated scenes. Tags can overlap.

The protocol is `vectorized_kinematic_replay_eval_non_visual`. This does
not measure end-to-end visual transfer and cannot be compared directly to
CrashTransfer's 3DGS visual rendering figure of 18.4%. Stop at the first
eligible sample at 1.5 s with four seconds remaining, or a causal TTC at most
three seconds from 1 s onward with two seconds remaining. Only elapsed
ego motion and tracked cuboids through this sample enter decisions.

The 15 slots extrapolate logged speed and curvature using seven terminal
speed scales and four lateral offsets at each of two scales. Screen every
0.5 s step over four seconds. VectorBase_ConstVel uses the unshielded unit
scale. VectorSharedShield and HegelDrive2D_Vector share the physical action
shield. LoggedEgo uses original rig poses for scoring. Replay checks oriented
boxes on the common 10 Hz grid and original observation timestamps, truncated
to the available horizon. Clearance is a separating-axis margin. TTC uses
constant velocities. Comfort is the fraction within acceleration limits.

Predicate coverage and action abstention are distinct. A WoTE DSL slot
such as `public.front_gap` can encode `top_nc`. Bind by sensor channel.
Unsupported heads are `UNAVAILABLE_IN_VECTOR_MODE`. A usable scalar alone
does not supply a vector action. E8's string-valued WoTE experts abstain to
the shared shield. An independently frozen vector rule can specify a bank
slot from 0 through 14, for example
`{"predicates":[{"feature":"front_min_ttc","op":"<","threshold":3,"action":0}]}`.
No mapping from WoTE reward heads is estimated on Halos.

## Synthetic verification

```bash
PYTHONPATH=src:scripts python3 -m pytest -W error tests/hegel_drive_2d/
```

The new tests construct E8 archives with the original writer, inject synthetic
NAVSIM scoring and comfort calls, and generate temporary rig and track JSON.
They check prefix invariance, receipts, both scoring pipelines, adaptive
feedback, and Python 3.9 grammar and runtime type checks.

