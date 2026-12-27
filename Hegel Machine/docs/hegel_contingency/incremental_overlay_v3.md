# Incremental overlay v3

The prospective protocol is `incremental-overlay-v3`. Its canonical SHA-256 is
`ffb7421f3d4f6a38b57ce8e2bcd0fc70a4dac7f870f425b32e9c49c56fd19051`.
The v2 outcome at `693b47ce7c0f3561c8d59f8a45c72bae1812921e` remains
`STOP_NO_WINNER`. No v2 decision authorizes a later stage.

## Fixed design

Each family contributes exactly one root per mechanism, covering
`occ_ped_dart`, `adj_cut_in`, `lead_hard_brake` and `occ_cross_emerg`.
Use exogenous timing throughout. The first two stages cross each root with
`E, N, R, E_R`. Confirmation and certification add `T`.

| Stage | Source | Families | Roots | Regimes | Cells per arm |
|---|---|---:|---:|---:|---:|
| selection_v3 | fresh-selection-v3/1 | 24 | 96 | 4 | 384 |
| replication_sealed | dev_criticality_v1_manifest.json | 12 | 48 | 4 | 192 |
| unopened_confirmation | dev_manifest_v2.json | 12 | 48 | 5 | 240 |
| certification | cert_cohort_n120_unopened_manifest.json | 120 | 480 | 5 | 2,400 |

Use each original container directly. The frozen scenario IDs of Confirmation
are 64–111 and those of replication are 96–143. IDs are local to the container.
The matrix checks complete base and upstream geometry, matched rotations,
widths and roads, signed lane offsets and the physics-derived launch station
before opening CARLA.

## Build and verify Fresh Selection

Use `hegel_contingency.selection_v3.load_exclusion_source_v3(name, path_or_docs)`
for each row below. Supply the resulting four records as `excluded_manifests`.
The selection manifest retains the source documents so a verifier can repeat
the joins and check the exclusion proof without trusting projected coordinates.

| Name | Input | Required membership |
|---|---|---|
| dev_manifest_v2 | dev_manifest_v2.json | 12 Discover, 4 exhausted Selection, 12 unopened Confirmation, 1 reserve |
| dev_criticality_v1 | dev_criticality_v1_manifest.json | 24 DEV Criticality, 12 sealed replication |
| cert_cohort_n120_v1 | cert_cohort_n120_unopened_manifest.json | 120 sealed primary, 11 sealed reserve |
| town11_noncert_bb67939 | [fixtures_f0.json, fixtures_f1.json] | 1 corridor in each file |

The two Town11 fixtures are sealed separately. Their joint digest is
`make_packet_digest(sorted([f0["sha256"], f1["sha256"]]))`. Certification
accepts the original ranked corridors or a reproducible adapter assignment
with `primary_slots` and `reserves`. Use the original file path for production
to retain its exact bytes and independently verify the file pin. Registration
rejects a file pin supplied only by a preloaded adapter, because the adapter
cannot recover the original JSON formatting. Both views keep
all 11 reserves in the proof. Only the 120 registered primary families run.

Each corridor needs at least 26 base samples. DEV-v2 and Town11 require
at least 10 upstream samples, DEV Criticality and certification require 12,
and Fresh Selection requires 15. Rotations and lane widths must align with
each leg of the route. Upstream road IDs must align with upstream samples.

The 131 certification primaries and reserves must share no road IDs with
one another or with any of the 67 DEV, Criticality and Town11 corridors.
Their minimum same-town XY clearance across base and upstream sample pairs
is 10 m. Fresh families must maintain 150 m clearance and share no road IDs
with these 198 corridors or one another. The proof lists primary and reserve
corridor UIDs separately.

Selection uses eight families in each criticality stratum. Geometry covers
4.5 seconds at 16 m/s with 5 m sample spacing.
Rollout prehistory remains 3.5 seconds. The launch check sums 3-D segment
lengths from extended waypoint 9 through base waypoint 9 and subtracts the
matrix launch offset. The required distances of 45.5 m, 52.5 m and 56 m for
S0, S1 and S2 allow 1 mm of map rounding error. This tolerance applies
only to launch distance.

Pass the two official route XMLs and `xodr_by_town` to
`build_fresh_selection_v3_manifest`. The manifest pins the official document
hashes, parsed route identity and `opendrive_sha256_by_town`.
`opendrive_xml_traffic_light_landmarks` converts inertial and line/arc
road-relative signal positions to CARLA XY, reversing the OpenDRIVE Y axis.
Unresolved traffic lights fail verification. Static clearance covers the
segments between samples and must be at least 40 m. Map discovery uses
`discover_fresh_selection_v3_manifest` with the matrix waypoint search.
It hashes and parses the same `to_opendrive()` XML bytes. Supplied pins
must match those bytes. An inventory supplied independently requires map
SHA-256 pins.

Pass both `official_xmls` and `xodr_by_town` again to
`verify_fresh_selection_v3_manifest` for independent XML replay. Without the
XML bytes the verifier checks the registered hashes, recorded geometry and
clearance witnesses. An unlisted town is denied by default. To permit Town11
explicitly, pass `allowed_unlisted_towns=frozenset({"Town11"})` when building
the design. The list is retained under `firewall_policy.allowed_unlisted_towns`.

## Registration

The trust anchor is the pre-registered `turn10-overlay-registration-v3/1`
document. The entry points are exported from `hegel_contingency.overlay_screen`.
The following assignments build the design portion of an existing registration.

```python
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.overlay_screen import build_cross_manifest_exclusion_evidence_v3

proof = build_cross_manifest_exclusion_evidence_v3(fresh)
registration.update(
    source_manifest_digests=proof["source_manifest_digests"],
    stage_specific_manifest_digests=proof["stage_specific_manifest_digests"],
    cert_canonical_sha256=proof["cert_canonical_sha256"],
    sampling_frame_digest=proof["sampling_frame_digest"],
    cross_manifest_exclusion_evidence=proof,
    cross_manifest_exclusion_digest=canonical_digest(proof),
)
```

The four evaluation stages require pairwise-distinct source digests.
Discover and `exhausted_selection_16` share the Confirmation source.
DEV Criticality shares the replication source. The assignment digest covers
the complete partition keyed by original decimal root ID, with family,
corridor, mechanism and any stratum and profile. Each of the seven unique
pins is `compute_stage_manifest_digest_v3(source_sha256, stage, assignment_digest, excluded_root_ids)`.
Only DEV Criticality omits roots 16–19, 52–55 and 72–75. Each stage receipt
records the source as `manifest_sha256` and its projection as `stage_manifest_digest`.

Both DEV reports must identify the active V4.2 policy, tree, support, runtime
and source manifest. The standalone qualifier uses the v2 descriptive
retention contract. Its explicit protocol digest must match the digest in
`qualification` and the qualification pin in the v3 specification. The
registered family lists must equal all 12 Discover families and exactly the
21 DEV Criticality families left after the fixed root exclusions.

Set `HC_LATTICE_BACKEND=c99_lattice_v1` and `HC_REQUIRE_NATIVE_BACKEND=1`.
Keep the prebuilt native cache outside the checkout and set
`fallback_allowed` to false in registration. Use
`native_attestation_v3.compute_runtime_dependency_digest_v3` in the intended
worker environment. The v3 digest also covers `run_v4_online_hegel_loop.py`.
Preflight verifies the existing binary, C sources, compiler and ABI.
Each worker reset, including shared-prefix replay, must return the registered
library version, native backend and full policy seal before the first policy tick.

Register the full executable commit and
`make_packet_digest(source_hashes_at(PROJECT, None))` as the executable digest.
Pin `follower_cohort` explicitly. The CLI default is `continuous_gap_delayed`.
Every `policy_bindings` entry carries `include_lane_geometry: true` alongside
`settings` and `worker_reset`. Geometry is a collector option, so historical
comparator and T1 reset settings still reproduce the original `5664036`
identities. The shard reader checks the actual geometry fields at every tick.

## Signing, adjudication and release

Register only the raw Ed25519 public key in lowercase hex as
`selection_public_key`. Each issuer accepts `signing_key` as a 32-byte seed,
a 64-character hex seed or a cryptography Ed25519 private key. The optional
cryptography backend and the standard-library RFC 8032 implementation produce
identical signatures. Python integer arithmetic is variable-time. Isolate
fallback signing from untrusted tenants. The helper supports Python 3.8
and 3.11. The matrix can launch from 3.8 with a Python 3.10+ policy worker.

1. Run `evaluate_overlay_selection_v3` with common B0, B0_emg and B5 shards
   and both `empty_v3_T1` and `V4.2` tree groups. T1 headroom counts families
   with eligible T1 failures on E. Fewer than two yields
   `INCONCLUSIVE_PARENT_HEADROOM`. Otherwise V4.2 must preserve every safe T1
   episode and verify rescues against both B0_emg and T1 in at least two
   physical families. Failure yields `STOP_NO_WINNER`. Pin the passing
   `selection_lock_v3.selection_lock_digest` independently.
2. Issue signed reports with `evaluate_locked_overlay_replication_v3` and
   `evaluate_locked_overlay_confirmation_v3` in order. Option B retention
   binds both stages and certification. Every report includes its ancestors'
   digests. Each downstream operation verifies every required signature.
3. Issue the signed certificate with `aggregate_overlay_v3`. Call
   `evaluate_incremental_overlay_release_v3` with the registration, lock,
   independent digest, replication report, confirmation report and complete
   certificate. Release replays all four decisions, including joint-95
   statistics and the minimum net gain of 120 certification E episodes.

Each arm records a printable, unpadded attempt UID and 1–310 decisions.
Safe completion requires at least 157 decisions, including 70 prehistory
ticks and 87 further ticks. The last applied frame equals the first decision
frame plus the decision count. Divergence must occur within both arms,
with the relative applied frame one tick after the decision.

The trajectory payload digest covers validated traces, actors, collision and
scene callbacks, metrics and safety. The source digest also binds the attempt,
clocks and every normalized contact callback, including duplicates. The ledger
recomputes that digest and checks `events`, `n_events` and `event_digest`
against the raw callback fields. Each signed receipt includes a sorted list
of exact file SHA-256 values in `shard_evidence_digests`.

For independent verification, pass `stage_shards` to
`evaluate_incremental_overlay_release_v3`. Supply all four stage names.
Each maps policy names to the original JSONL or JSONL.gz path or list of paths.
Selection requires `B0`, `B0_emg`, `B5`, `empty_v3_T1` and `V4.2`.
Later stages omit `empty_v3_T1` and also accept a flat list of mixed-arm files.
Replay checks file hashes and rebuilds all arm records, direct comparisons
and burdens. Omitting `stage_shards` verifies the signed receipts and their
internal consistency without authenticating them against external files.

## Matrix CLI

Use `--incremental-overlay --registration-json REG --protocol-version v3`.
Pass `--official-xmls XML1 XML2` for route replay and optionally
`--xodr-root MAPS` for Fresh Selection XML replay. Use `--manifest-v3` for
Selection, `--manifest-criticality-v1 FILE --allow-sealed-replication`
for replication, `--manifest-v2` with the original DEV file
for Confirmation, and `--manifest-cert-cohort` with the original certification
file and all independent cohort pins for certification.

Post-Selection runs require `--selection-lock-json` and
`--expected-selection-lock-digest`. Add `--replication-report-json` for
Confirmation and certification, and `--confirmation-report-json` for
certification. Supply `--signing-key-file` with a private seed file when
writing a summary. Explicit `--worker-python` runs aggregation in the same
isolated interpreter used for preflight. Selection aggregation uses the
simultaneous five-arm Python API.

The offline example in `tests/hegel_contingency/test_stream_d_overlay_v3.py`
uses generated maps, real manifest builders and 157-tick worker trajectories.
Its keys and policy identities are test fixtures only.
