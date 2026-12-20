# Fast Gate 3 E8 on NAVSIM v2

Run from `Hegel Machine/` in the NAVSIM v2 environment. Set `DATA` to the Fast Gate 1
data root, `OUT` to a shared E8 output directory, and `NUPLAN_MAPS_ROOT` to the map
directory. Use the official NAVSIM v2 checkout on the import path. The WoTE
model has already run. Only load trusted metric-cache pickles.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
runner=scripts/run_fast_gate3_e8_layer15.py
common=(--roots-json "$DATA/splits/roots.json" --out-dir "$OUT")
workers=(--shard-idx "$K" --num-shards "$M" --workers "$W" --metric-cache-dir "$DATA/metric_cache_1600")
```

For each parallel stage use one scheduler task per zero-based shard index
`K` in `[0, M)`, with `W` CPU workers per task. For example, 45 tasks with
6 workers each use 270 cores. Set the variables before constructing the Bash
arrays in each task. Wait for the stage to finish before its merge.
The feature and R/I/F stages may use different shard counts.

1. Run this command on each feature shard.

```bash
python3 "$runner" extract-features-shard "${common[@]}" "${workers[@]}" \
  --cache-dir "$DATA/cache_1600" --kill1-json "$DATA/audit_1600/fast_gate1_headroom_report.json"
```

2. Merge the feature shards and fit once.

```bash
python3 "$runner" merge-features "${common[@]}" --num-shards "$M"
python3 "$runner" fit-and-eval-replay "${common[@]}" \
  --replay-npz "$DATA/audit_1600/replay_pdm_scores_256.npz"
```

3. Run this command on each evaluation shard.

```bash
python3 "$runner" eval-rif-shard "${common[@]}" "${workers[@]}" --maps-root "$NUPLAN_MAPS_ROOT"
```

4. Merge the paired calibration rows once.

```bash
python3 "$runner" merge-e8 "${common[@]}" --num-shards "$M"
```

## Action regimes and evidence

`--action-regime A1`, `A2` or `both` can replace `--kill1-json`. Extraction defaults
to A1. The merge and fit inherit the selected regime. The hybrid Kill-1 verdict
selects both. For A2, each extraction job first seals the prefix features, then
opens fresh caches in an independent label stage. To add A2 after A1 extraction,
run `score-a2-shard` on each original feature shard with the same common and worker
arguments. Repeat the feature merge with `--action-regime both` and fit again.

The Gate 1 archive stores only the scalar PDM score. The A2 label stage scores
each additional proposal with official LogReplay. Its labels are bound to the
exact proposal bytes. The online bank inherits the parent's predicted WoTE
heads for expansions and recomputes motion features. All variants compete
against the original 256 anchors.

Existing merged `e8_features.npz` archives can go straight to
`fit-and-eval-replay` with their original receipts and replay labels. Both
regimes rebuild the candidate bank from `all_trajectory`, `final_rewards`,
`im_rewards`, `sim_rewards` and `ego_status` on every fold. Stored GT channels
supply the oracle and its perturbations. WoTE supplies the predicted PDM
score, headroom in PDM, DAC, NC and safe progress, and mean path distance
to the original Top-1. Expansions inherit predicted PDM and recompute distance.

## Shield and ranking

A always returns the frozen WoTE Top-1 among the original anchors. SharedShield
tries candidates in descending final reward. Every alternative selector uses
the same feasibility check and retains A if it finds no feasible proposal.
The thresholds are NC ≥ 0.90, DAC ≥ 0.50 and TTC ≥ 0.50. At each of the first
three 0.5 s steps the shield measures speed from planar arc length, checks
acceleration from the preceding speed starting with ego speed, and computes
lateral acceleration from wrapped yaw change times speed divided by 0.5 s.
The limits are 50 m/s, −8 to +3 m/s² longitudinally and 3 m/s² laterally.

NAVSIM v2 uses 360° coverage by default. In explicit front-only mode
(`rear_observed=False`, T21), the unknown-rear shield also rejects lateral
deviations over 0.25 m from A or any braking step below −2 m/s². The
fixed shield paragraph in the generated Markdown report describes this
front-only restriction. The NAVSIM replay path uses the surround mode.

Discovery, validation and bridge folds use disjoint parent trips from
`train_discovery`. CalibratedReward fits 14 reward features. StrongFlat
adds motion, head products and interactions with speed and safe-anchor
fraction. Each fit centers features and replay scores within the top 32
original anchors by final reward plus every A2 addition. Each root contributes
its inverse inclusion weight. A deterministic inner holdout of discovery
trips selects the ridge penalty from 1, 10, 100, 1,000 and 10,000 by weighted
centered squared error. One-trip fits use 100. Both rankers then refit on
all discovery roots. Seven additional selectors combine final reward with
predicted progress, safety, proximity to A, terminal speed or predicted PDM.

## Discovery and bridge certification

The conflict graph counts selectors returning the incumbent as A. Each
sensor supplies 15 scalar channels plus speed. Discovery proposes thresholds
at the 15th, 25th, 40th, 50th, 65th, 75th and 85th percentiles, keeping
splits with at least 8% on each side. With at least 25 discovery and 10
validation roots, greedy selection adds up to two distinct channels. Each
must separate conflict edges and raise the HT-weighted validation gain over
A by more than 0.0005. Discovery cells with fewer than 15 roots default to A
during this comparison. Only predicate bits define a cell across commands.
Tiny discovery fixtures use median probes and the graph's greedy coverage rule.

The global discovery winner needs positive validation gain over A before
one bridge test against A. A released rule becomes the guarded parent
(`root@1`). Otherwise A remains the parent. M_01 stops here. B uses GT
predicates and D uses WoTE predicates to refine the parent. Each cell
nominates one discovery winner. A different winner needs at least 15
discovery roots and 5 validation roots, positive validation gain over the
parent, and nonnegative validation gain over A. It receives one bridge test
against the parent on at least 6 matching roots inside active local support.
For fewer than 25 discovery roots the validation screens are omitted and
one discovery and one active bridge root suffice for a child. M_10 uses
the discovery winner directly, without release or guard checks.

Each bridge root must pass the execution check and have even and odd
safe-anchor fractions within 0.15. With at least four parent trips, the
verifier tests the HT-weighted population gain. For trip sums of weighted
gain `G_c` and weight `W_c`, let `W = sum(W_c)`, `m = sum(G_c) / W`
and `n` be the trip count. The clustered standard error is
`sqrt(n / (n - 1) * sum((G_c - m * W_c)^2)) / W`. Release requires
`m - 0.5 * SE > 0` against the parent and nonnegative HT means against
both A and SharedShield. Below four trips each root must match or beat
the parent and both anchors, and the average of the unweighted mean and
minimum parent gain must be positive.

An eligible active child takes precedence. Missing, out-of-support or
ineligible children fall back to the guarded parent. Gray at either level
retains A immediately without repair. The fit freezes all decisions before
evaluating `train_calibration`. Replay labels score each calibration choice
only after selection.

## Outputs

`e8_replay_and_policies.json` describes the folds, predicate checks, decisions,
raw and HT-weighted gains and latencies. Each policy audit distinguishes
cell rejections (`rejected`), the global result (`parent_rejection`) and
combined counts (`total_rejected`). `e8_selected_trajectories.npz` indexes
poses by calibration token, regime and arm. Reuse this frozen pair for a
different R/I/F shard layout. Independent fits remeasure elapsed time.
The final merge checks all token and decision hashes, reference IDM identity,
and official replay parity within 1e-6 before publishing
`fast_gate3_e8_summary.json` and `fast_gate3_e8_report.md`.
