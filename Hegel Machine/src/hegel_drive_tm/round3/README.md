# HegelDrive TM Round 3 Stage 3A

These are DEV falsification experiments on the locked discovery allocation.
A pass here does not establish driving safety. Native PDM qualification and
cross-planner decisions remain open for Stage 3B.

## Execution

Run from `Hegel Machine/` with the four original discovery allowlist files
in the sibling `data_allowlist/` directory and the sealed Gate 0 allocation
available. The entry point runs with one numerical thread per worker. Give
each run a fresh output directory, including after an interrupted job.

```bash
export PYTHONPATH=src:scripts
python3 -B -W error -m pytest tests_tm
python3 -B -W error -m hegel_drive_tm.round3.runner --mode canary --workers 4 --out /tmp/r3-canary
python3 -B -W error -m hegel_drive_tm.round3.runner --mode cohort_check --workers 8 --out /tmp/r3-cohort
(cd /tmp/r3-cohort && sha256sum -c SHA256SUMS)
```

On the compute host use `--mode gate_a_idm` or `--mode gate_b_idm`,
`--workers 24`, and a new shared output path. Preserve the environment in the
lock. Compare upstream adapter parity before substantive cross-planner search.
Run the cheapest remaining falsifier first and stop the flagship on a failed
required gate. Each IDM mode recomputes the same blind B0 prerequisite.
The modes can be run independently and do not read earlier planner labels.

* `canary` uses synthetic fixtures 0/1, 1/1, 2/6 and 3/1, then one donor per
  mechanism on each of the first two mapped parents. It uses replicate zero
  from the full schedule, constructs both history families and runs E3 on
  every positive and on available four-history widened D groups. It also
  repeats synthetic generation with hidden planners. Its PASS concerns
  execution integrity only. The CPU projection assumes ideal scaling, with
  unobserved delayed scans, queueing, I/O and scheduling overhead excluded.
* `cohort_check` samples each complete 1,024-row pool before scanning in
  order. Only the first passing index matters. Scanning stops when all three
  selections are known. Rates use the 400 allocated slots as denominators.
  Overlap means a shared nonmissing anchor. No controller is invoked.
* `gate_a_idm` allocates 500 × 8 × 12 scheduled runs plus 500 each for U
  and fixed F. Exact addressability has its own 400 U requests × 3 solvers.
  The original terminal stays binding only for exact addressability. The
  primary cost ledger includes generation, audit and root/5% simulation.
  Secondary probes are accounted for separately. The per-token masks encode
  successful scales in ascending bit order 2.5%, 5%, 10%, 20%. A null
  sampled TTC means a miss.
* `gate_b_idm` shares a single history record per donor and anchor hash,
  including all selection ties. It checks optimistic support and distinct
  anchor bounds before paying for labels. Widened panels require four
  qualifying histories in locked cell order. The narrow comparison retains
  and scores the original audited grid, with the first four used for the
  paired endpoint. All original margins and individual histories are logged.

## Reproduction and decisions

`lock.json` records source digests, protocol, versions, host, inputs, numerical
settings, allocation and schedule. The stream key is UTF-8
`20261222:purpose:key1:...` with the first eight SHA-256 bytes interpreted
little endian by NumPy PCG64. The shared pool uses
`20261222:round3-anchor-pool:token`. Historical U, F and terminal requests
keep their original stream layout. The bootstrap has a separate fixed PCG64
seed. Parents receive equal weight after replicate and donor averaging.

`anchors.json` contains selected references and complete ordered pool digests.
`generation.json` indexes compressed per-token proposals, exact requests,
certificates, diagnostics, control suffixes and failed attempts. The generation
pool exits before any scoring workers start. Workers read the sealed files,
verify the digest and write separate compressed labels. A proposal hash binds
the proposed physical inputs and selection, including deadline decisions.
The full-record digest also binds timing and floating-point diagnostics.
`report.json`, `receipt.md` and `SHA256SUMS` complete the receipt. All receipt
files are created exclusively and set to mode 0444. A missing final checksum
file means the run did not finish.

Read the report decision even when the process completed normally.
FUTILITY_STOP leaves unmeasured endpoints unknown. No partial panel earns
a statistical pass. C and the legacy attribution are separate decisions.
A zero-yield comparator requires a positive numerator and positive costs.
A measured lane failure, missing authorization, road excursion and physical
violation are separate fields. External-only first contact cannot earn ego W.
Raw diagnostics describe simulated commands. Realized diagnostics include
only events at or before the positive separated lower bracket endpoint.

## Controlled histories and online boundary

`controlled-v1` freezes the exact 100 ms state before contact and the peer's
commands from that tick through tick 99. The public target records nominal
completion where defined. The optimizer gets neither upstream coordinates
nor policy scores. The two shooting intervals share a free state at merge
onset or crossing midpoint. The objective includes the transition to the
fixed suffix. Nearest-tick midpoint ties go earlier. History separation uses
body centers at common ticks.

The `CONTROLLED_LOCK` fields describe the solver and independent checker.

* `pedestrian` requires nondecreasing speed up to 4.5 m/s, acceleration
  between 0 and 4 m/s² and at least 0.1 m/s² at onset. The 1.2 m/s² scale
  weights successive acceleration changes only in the quadratic objective.
* `merge_guard = 1e-5` tightens the solver margins for scaled speed,
  acceleration, curvature, both command rates and the friction circle.
  The `onset` rule applies the same guard to the 0.05 m/s² directed lateral
  acceleration threshold. The checker uses the original physical limits.
* `dynamics` covers the 100 ms exact arcs and independent 5 ms swept replay
  through the end of tick `j`, capped at 5.5 s. This includes the splice
  transition. The checker reconstructs the adjacent lane heading law and
  verifies first contact separately with a 5.5 s search horizon. The full
  suffix stays bound by its hash. Closed-loop branches retain their 10 s
  dynamics and road and lane checks.

The optional `external_policy_fn(observation)` returns a requested
`Control` or acceleration/curvature pair. It receives current causal tracks,
ego state, past observations and executed ego controls, FIFO and activation
speed, public route geometry and fresh per-branch memory. Construct a new
planner in that memory and retain it across replans. Delayed PDM switches
advance shadow state on actual A observations. Exceptions mark an unsupported
branch. Supply the callback to `discovery.score_proposal` on balanced roots
or `controlled_histories.evaluate_histories` for the expanded joint bank.
The standalone fallback remains R_F. No planner receives terminal, suffix,
private actor ID, selector, draw, or cell metadata.

Primary replay uses the three original responses. E3 keeps the four frozen
Phase 1 responses and perturbs the actuator and sensor. A usable switch
requires a common tick, public bit and orientation and identical successful
action choices across both simulators, with no common robust action on
the two histories in either simulator. Task disagreement is distinct from
safety disagreement. The latter has its own intersections.
