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

The shared selector first filters NC, DAC and TTC at 0.75, 0.75 and 0.5.
The first 1.5 s must pass kinematic limits. The shield treats front and rear
coverage as unknown. Relative lateral deviations within 0.25 m of A count as
tracking error. Larger deviations require rear coverage. A failed selection,
unknown scope or gray guard retains A. The replay bridge requires a positive
gain bound, no losses against A or the shared shield on the supported bridge
roots, and agreement of even and odd safe-anchor fractions within 0.15.

`e8_replay_and_policies.json` describes the folds, predicate checks, decisions,
raw and HT-weighted gains and latencies. `e8_selected_trajectories.npz` indexes
poses by calibration token, regime and arm. Reuse this frozen pair for a
different R/I/F shard layout. Independent fits remeasure elapsed time.
The final merge checks all token and decision hashes, reference IDM identity,
and official replay parity within 1e-6 before publishing
`fast_gate3_e8_summary.json` and `fast_gate3_e8_report.md`.
