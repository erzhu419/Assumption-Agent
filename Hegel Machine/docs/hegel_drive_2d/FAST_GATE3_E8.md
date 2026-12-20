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
Feature, development label and R/I/F stages may use different shard counts.
Keep each stage's count at or below its number of roots.

Use one complete split design per manifest. Each parent trip must belong to
exactly one role.

| Design | Discovery and tuning | Certification | Evaluation |
|---|---|---|---|
| Legacy | Internal discovery and validation folds in `train_discovery` | Disjoint internal bridge fold | `train_calibration` |
| Explicit | All `train_discovery` trips | All `train_bridge` trips | `train_lockbox` |

The explicit design marks a seeded 15% sample of discovery trips for prefix
checks. Its roots enter the discovery pool exactly once. Evaluation roots
never supply training targets, thresholds, validation evidence or bridge tests.

1. Run this command on each feature shard.

```bash
python3 "$runner" extract-features-shard "${common[@]}" "${workers[@]}" \
  --cache-dir "$DATA/cache_1600" --kill1-json "$DATA/audit_1600/fast_gate1_headroom_report.json"
```

2. Merge the feature shards once.

```bash
python3 "$runner" merge-features "${common[@]}" --num-shards "$M"
```

3. Choose one fitting path. For full-bank replay, use the original command.

```bash
python3 "$runner" fit-and-eval-replay "${common[@]}" \
  --replay-npz "$DATA/audit_1600/replay_pdm_scores_256.npz"
```

For multi-regime Top-15, run the following command on **each development
label shard**. The optional `--replay-npz` gives shard zero an external
parity reference. Omit it to repeat independent single-trajectory calls.

```bash
python3 "$runner" score-shortlist-shard "${common[@]}" "${workers[@]}" \
  --features-dir "$OUT" --shortlist-k 15 --dev-only --maps-root "$NUPLAN_MAPS_ROOT" \
  --replay-npz "$DATA/audit_1600/replay_pdm_scores_256.npz"
```

After all label shards finish, merge and fit once.

```bash
python3 "$runner" merge-shortlist-labels "${common[@]}" --num-shards "$M" --dev-only
python3 "$runner" fit-and-eval-replay "${common[@]}" --features-dir "$OUT" \
  --shortlist-k 15 --shortlist-labels-npz "$OUT/e8_shortlist_labels.npz"
```

Use the same `--dev-only` setting for scoring and merging. It excludes the
evaluation split before striding. Without it, scoring includes all roots
and the fit discards evaluation rows from the shortlist archive. Shard zero
checks every shortlisted original anchor on five development roots (or all
available roots in a smaller fixture). The maximum replay error must be
at most 1e-6. The receipt records `parity_ok`, sample size, error and source.

4. Run this command on each evaluation shard for either fitting path.

```bash
python3 "$runner" eval-rif-shard "${common[@]}" "${workers[@]}" --maps-root "$NUPLAN_MAPS_ROOT"
```

5. Merge the paired evaluation rows once.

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
against the permitted original anchors.

The shortlist worker calls official NAVSIM v2 `pdm_score` separately for
each candidate and each traffic mode. Each call has its own progress
denominator. The same poses enter the two continuation forks.
`e8_shortlist_labels.npz` stores tokens, `shortlist_indices`, `replay_scores`,
`idm_scores`, `b0_collision`, `b1_collision`, `b0_q` and `b1_q`. A2 adds a
variable suffix after the original shortlist. `counts` excludes −1 padding
and `poses_sha256` binds each suffix. A1 uses just the original prefix.
The merger verifies shard checksums, token coverage and order, width, parity
and the SHA-256 of `e8_features.json`. Fit verifies the merged receipt and
rebuilds the development shortlists from the frozen predictions.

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
With `--shortlist-k 15`, stable descending ranks of final reward, predicted
NC and predicted EP alternate before any shield checks. Keep each anchor
on its first occurrence, starting with Top-1. Stop at 15 and append every
A2 expansion. All non-base arms use this same set. With replay alone, K
defaults to zero for full-bank selection. With shortlist labels, fit infers
K from the receipt unless an explicit positive value is supplied.

M_00 is SharedShield on a shortlist and A on the full bank. ShortlistFixed
freezes the highest HT-mean zero-parameter shielded expert on discovery.
The defensive experts Brake_dx and Brake_ttc penalize forward displacement
relative to Top-1 and terminal speed respectively. The factorial interaction
is `I_VH = J_D - J_M_01 - J_M_10 + J_M_00`.

The thresholds are NC ≥ 0.90, DAC ≥ 0.50 and TTC ≥ 0.50. At each of the first
three 0.5 s steps the shield measures speed from planar arc length, checks
acceleration from the preceding speed starting with ego speed, and computes
lateral acceleration from wrapped yaw change times speed divided by 0.5 s.
The limits are 50 m/s, −8 to +3 m/s² longitudinally and 3 m/s² laterally.

NAVSIM v2 uses 360° coverage by default. In explicit front-only mode
(`rear_observed=False`, T21), the unknown-rear shield also rejects lateral
deviations over 0.25 m from A or any braking step below −2 m/s².

CalibratedReward fits 14 reward features. StrongFlat
adds motion, head products and interactions with speed and safe-anchor
fraction. Both fits center features and targets within the exact shortlist
or, in full-bank mode, the best 32 original anchors by final reward plus
every A2 addition. Multi-regime fits target `0.5 R + 0.5 I`. Replay-only
fits target R. Each root contributes
its inverse inclusion weight. A deterministic inner holdout of discovery
trips selects the ridge penalty from 1, 10, 100, 1,000 and 10,000 by weighted
centered squared error. One-trip fits use 100. Both rankers then refit on
all discovery roots.

## Discovery and bridge certification

The conflict graph counts selectors returning the incumbent once. Each
sensor supplies 15 scalar channels plus speed. Discovery proposes thresholds
at the 15th, 25th, 40th, 50th, 65th, 75th and 85th percentiles and keeps
splits with at least 8% on each side. Five-fold parent-trip out-of-fold
evaluation compares up to two distinct predicates. Each must separate
conflict edges and improve HT gain over the current policy by more than
0.0004. Cells with fewer than 15 training roots use the global winner in
this comparison. Explicit fixtures below 25 roots use a one-root cell minimum.
With fewer than five discovery trips these tiny fixtures use median probes
and greedy graph coverage, as do the legacy fixtures below 25 roots.

Multi-regime discovery ranks experts by equal-weight replay and IDM gain.
Both gains over A must be at least −0.002. This screen also applies to
out-of-fold predictions. The global proposal needs positive out-of-fold
gain over A. Its bridge test compares it with M_00. A released global rule
becomes the guarded parent (`root@1`). M_01 stops here. B and D refine
the parent with GT and WoTE predicates respectively. M_10 uses D's
discovery winner directly. Active eligible children take precedence.
Out-of-scope children defer to the guarded parent. Gray abstentions and
missing parents return control to M_00.

Each tested bridge root must pass the execution check and have even and
odd safe-anchor fractions within 0.15. Compute the HT ratio of paired
gains on the active subset. For trip sums of weighted gain `G_c` and
weight `W_c`, let `W = sum(W_c)`, `m = sum(G_c) / W` and `n` be the
trip count. The clustered standard error is
`sqrt(n / (n - 1) * sum((G_c - m * W_c)^2)) / W`. The effective trip
count is `W^2 / sum(W_c^2)`. The bridge lower bound is `m - 0.5 * SE`.

For multi-regime release, every row of this table must pass.

| Evidence | Required result |
|---|---|
| Confirmed continuation collisions | Zero new collisions against A in both B0-Intent and B1 |
| Replay and IDM, each separately | Lower bound against parent ≥ −0.001 and mean against A ≥ −0.001 |
| Balanced gain | Lower bound against parent > 0, mean against A > 0 and mean against SharedShield ≥ 0 |
| Support | At least four active trips, except tiny synthetic cohorts |

A synthetic fallback is flagged when discovery has fewer than 25 roots and
the entire bridge cohort has fewer than four trips. With only one trip
it uses zero dispersion for the fixture. Replay-only certification retains
the legacy population test and its stricter per-root checks below four trips.

## Outputs and interpretation

`e8_replay_and_policies.json` records folds, predicate checks, decisions,
latencies and `audit[arm].rule_diagnostics`. The audit distinguishes cell
rejections (`rejected`), the global result (`parent_rejection`) and combined
counts (`total_rejected`). `e8_selected_trajectories.npz` indexes poses by
evaluation token, regime and arm. Reuse the pair with `--policies-dir`
for a different R/I/F shard layout. Independent fits remeasure elapsed time.

With a full `--replay-npz`, fit scores the evaluation choices after selection.
Without it, the selected archive carries NaN placeholders and the JSON
defers replay results. `merge-e8` checks every finite replay reference to
1e-6 and reports the comparison count. No references gives a null maximum
error. It computes replay and IDM summaries from the official shard outcomes
and writes `fast_gate3_e8_summary.json` and `fast_gate3_e8_report.md`.

- **Frozen trees.** B accepts GT and paired low, medium and high noise.
  D accepts deployable inputs. The two sensors assign different quantities
  to the same DSL slots, so the matrix omits incompatible combinations.
  The predicate-free M_01 is invariant across all five inputs. For each
  noise level, a seeded random control replaces exactly as many clean B
  child activations with M_01 as the perturbation removed. The saved masks
  apply unchanged to R and I. Rates compare actions with M_01 and child
  activation with the same tree's clean routing. The D audit records
  whether a child was released. Evaluation reports `UNIDENTIFIED` if
  no D child actually activated.
- **Paired contrast.** For each root compute `(D - A) - 0.7 (B - A)`
  before HT averaging and parent-trip clustering. Each matrix row also
  substitutes its own score for D. The lower endpoint of the 95% normal
  interval is `mean - 1.96 SE`. A pass requires a positive endpoint.
  A single evaluation trip leaves the interval undefined.
- **Response.** R is log replay, I is reactive IDM and F freezes the IDM
  sequence under A. For each metric,
  `Delta_I(pi) = Delta_R(pi) + D_frozen(pi) + D_response(pi)`.
  The base shift `D_environment = F(A) - R(A)` cancels from policy gains.
  Check `root_level_if_diagnostics` across all six metrics before
  interpreting a zero mean response.
- **Continuation.** For both anchors and both forks, `transition_3x3`
  gives raw counts and normalized HT shares with anchor outcomes on rows
  and current outcomes on columns. Collision → Safe is a confirmed rescue.
  Censored → Safe resolves uncertainty. Risk bounds use current minus
  anchor collision probability and allow either value at each censored
  endpoint. Compare these events with `delta_Q_B1 - delta_Q_B0` to
  distinguish changes in composite utility from confirmed rescue.
