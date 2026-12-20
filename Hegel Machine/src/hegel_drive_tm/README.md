# Gate 0-TM

This package runs the local discovery screen with the frozen IDM target.
Run the commands from the worktree root on Linux. The only mapped input
is the sealed 35-parent geometry pack. Python 3.9+, NumPy 1.23+, SciPy
1.11+, Shapely 2.0+ and pytest are sufficient.

```bash
export PYTHONPATH="Hegel Machine/src"
pytest -W error "Hegel Machine/tests_tm"
python3 -W error -m hegel_drive_tm.runner --mode canary
python3 -W error -m hegel_drive_tm.runner --mode panel_a
python3 -W error -m hegel_drive_tm.runner --mode panel_b --parents 4 --workers-per-arm 2
python3 -W error -m hegel_drive_tm.runner --mode full --workers-per-arm 16
```

The default canary uses one slot per stratum for one parent. Specifying
`--parents` takes the first requested complete 20-slot allocations.
`--positives` sets the number of synthetic fixtures per stratum in a
partial run. Only the full invocation can clear the combined gate. Its
default allocation requires 64 available physical cores. Specify a smaller
equal pool size before launch if appropriate. Every search has at most
eight draws, 50 ms CPU per draw and 0.5 CPU seconds per block. A late
proposal is ineligible. The replay audit and downstream work are separately
itemized within worker CPU. A timed-out inverse counts as a miss and its CPU
time stays in the mean. A timeout in the adversarial suite leaves the screen
incomplete. Timeout never licenses a subset comparison.

Solver lock v2 uses search seed `20261222` and fixture seed `104729`.
The parent bootstrap retains seed `20261221`. Geometry costs include each
sampled station, including the lookup inside a projection, and the projection
itself. These counts apply to proposal generation, verification and replay.

## Evidence

Each invocation creates a fresh UTC directory under
`Hegel Machine/tests_tm/receipts/`. In that directory, run
`sha256sum --check SHA256SUMS` to verify the files. Creation uses exclusive
opens, read-only files and a read-only final directory. The local hashes
support reproducibility checks. An administrator with write access can
still replace files. Archive externally if independent custody is needed.
The runner stages the report, receipt and checksums together and checks the
reporting and overall deadlines again after sealing, before publishing them.

- `lock.json` records the implementation and input hashes, environment,
  selected donor tokens and stations, parameter domains, policies, cues,
  masks, timing, predicates and budgets before proposals.
- `report.json` includes every attempt, early rejection, certificate,
  requested and achieved terminal coordinates, reference traces, paired
  outcomes, unsupported prefixes, actual costs and sensitivity summaries.
  A null miss distance represents an unavailable score. An undefined
  ratio is also null. Read the corresponding status before aggregating.
- `receipt.md` reports the decision and summary tables. The canary and
  single-panel modes keep the combined decision on HOLD unless an integrity
  check requires STOP.

## Interpretation and assumptions

Mapped blocks are generated stress scenarios. The pack contains local
centerlines and road boundaries. Lane availability and cross-street
support use geometric strip coverage. The inferred curb uses the nearest
clearance clipped to 3–6 m. Polygon repairs retain polygonal components
of GEOS make-valid results. Curvature is measured on the encounter interval,
with a second donor-level test for the curved stratum. Both merges use
a 3.4 m lane offset and require a 4.5 m mapped strip from 20 m behind reset
through 32 m beyond the four-second station. Curve merge requests before
takeover wait until 2 s. The lateral derivative and the local curvature
determine the cruise speed along the centerline. Every draw in the broad
parameter boxes remains subject to swept containment and dynamics checks.

The crossing vehicle follows constant acceleration with stop dwell. A mapped
18 m by 2.1 m intersection core fixes its alignment. To cover the full
approach and runout beyond clipped streets, only the crossing vehicle uses a
3 m wide perpendicular corridor extending 100 m on either side. Pedestrians
use a separate 1.5 m wide crosswalk extending 40 m on either side. The ego,
merge vehicle and follower always use the unbuffered mapped road area.

Reset speeds range from 4.5 to 9 m/s. A fine speed grid for intersections
preserves the surveyed crossing station. The survey checks the actual
feedforward over the first 55 controller ticks. Before search, each nominal
must also pass a full 10 s open-loop replay, including the optional follower.
The first feasible operating point in the fixed geometry-only order is
recorded in the lock. Impossible allocations are rematched. The controllers
play no part in this choice. There is no population prior.

Each parent gets ten followers across twenty blocks. Alternating two or three
per five-block stratum gives 250 followers overall. Both A and R read the
current public tracks and share one tick of actuator delay. The rescue
request releases on the fifth clear tick. A close follower is a visible track
with longitudinal position in [-14, 0) m and lateral magnitude at most 2.2 m.
The nominal safe fraction counts joint A successes over all allocated blocks.

Reference motion composes constant commands exactly. The lane-change heading
uses the derivative of a quintic displacement, sampled at command boundaries.
Pedestrian onset is rounded up to a controller tick. The public predictor
uses continuous linear oriented-box sweeps on tangent segments. The actual
event checker integrates at 10 ms, repeats accepted histories at 5 ms,
and recursively tightens possible contact intervals. A swept road check
uses an enclosing polygon and subdivides near boundaries. Unresolved
intervals cannot certify safety.

The event time and reported states use the upper end of the contact
bracket. Verification bounds state drift over the entire bracket and checks
both time endpoints against the request. A bracket crossing the 2 ms
tolerance is refined to at most 1 µs. Contact features and the normal use
the last separated pose at the lower end. Competing axes trigger a finer
check at 1 ns with a final tie tolerance of 0.1 µm.

The hidden parameters used to plant fixtures remain local to the forward
builder and its error calculation. The recovered upstream history may differ.
All selected roots are stress discoveries. W requires one actual target
collision and joint success by the single rescue policy. B also requires
joint target success on an adjacent feasible probe. C requires a protected
partner with matching coarse observations and a different public predicate.
A positive C gate permits a subsequent action-intersection check only.

