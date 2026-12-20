# Phase 1 IDM development experiments

Run from the worktree root with the sealed 35-parent geometry pack and the original Gate 0 lock available. The study reads only the pre-search allocation from that lock. Only the re-audit opens the historical report.

```bash
export PYTHONPATH="Hegel Machine/src"
python3 -B -W error -m hegel_drive_tm.phase1.runner --mode reaudit
python3 -B -W error -m hegel_drive_tm.phase1.runner --mode canary --workers 4
python3 -B -W error -m hegel_drive_tm.phase1.runner --mode phase1d --workers 24
python3 -B -W error -m hegel_drive_tm.phase1.runner --mode phase1c --workers 24
pytest -W error "Hegel Machine/tests_tm"
```

Use Python 3.9 and NumPy 1.23 for exact historical reset and command comparison. In the local NumPy 2.2.6 runtime, trigonometric rounding changes some reconstructed entries by up to 1.07e-14. The strict re-audit reports such differences as mismatches. Python 3.9.20 with NumPy 1.23.5 and Shapely 2.0.0 reproduced the stored arrays exactly. SciPy supplies the bounded least-squares solver.

Every invocation creates a new directory under `Hegel Machine/tests_tm/receipts/`. The program seals `lock.json` before scoring and refuses to publish results if the Python sources or tests change. Check the files by running `sha256sum -c SHA256SUMS` from inside the new directory. A lock without a checksum list denotes an incomplete run. Separate runs should compare the ordered `terminal_requests` arrays in their locks. CPU times and timeouts may vary by host.

## Fixed targets and decisions

- The first four of five donors per parent and mechanism give 400 requests. A keyed uniform forward draw is accepted on its first regular reference contact in the 2.6–5.2 s window. No search arm sees the planting parameters. The canary uses the first slot per mechanism on each of the first four parents.
- Each target has exactly eight grid cells. Empty cells, earlier contacts, residual failures, failed audits and insufficient separation are logged. No scores are used to replace a draw. The committed reference collision is distinct from any subsequent closed-loop outcome.
- Each history receives seven policies under three v3 responses. The safety set contains actions passing every response through 10 s. The task set additionally requires progress or a justified wait. The reported optimal action is a retrospective ranking for analysis. Policies never receive this ranking or the terminal request.
- Pairwise comparisons require feasible, supported, uncensored histories. Targets with fewer than two such histories still count in the multi-history denominator if they had at least two verified histories. The rate of discordant targets, pooled pair rate and mean within-target pair rate (`D_hist_*`) are separate quantities. Common intersections require the entire fiber to be evaluable. The report separates individual infeasibility from conflicts where all histories have a safe action. Triple indices refer to the ordered eligible subset in `valid_indices`.
- For a collision-rescue disagreement, the deadline is the latest delayed switch from A to R_F that still passes all responses on the rescuable history. Other disagreements use the latest successful switch among originally safe interventions on a colliding history. Where both histories require a switch, the earlier deadline controls. Only anonymous predicate differences strictly before that tick and before either observation stream ends count as distinguished. Missing deadlines count as unresolved. Replays scan backwards without assuming monotonic rescue.
- Every decision-discordant target is replayed in E3, with all original histories and four response regimes. The canary replays every target. The primary survival fraction is the proportion of original `W_collision`-discordant targets where that same endpoint still varies. Broader and task-specific survival are also recorded. No original discordant targets means an undefined survival fraction.
- Gate 1D uses the collision-rescue endpoint. GO requires all roadmap bars, including a strictly greater than 5% parent-bootstrap lower bound. Integrity failures stop the study. With complete support, zero primary disagreements or zero surviving primary disagreements also gives STOP. Other shortfalls and partial runs give HOLD. The latter STOP/HOLD distinction is an implementation convention. The study provides no Phase 2 release decision.

## Paired search

Experiment 1A uses the same ordered 400 requests and charges failed searches to CPU cost per verified request. Experiment 1B uses all 500 donors once per arm and schedule. Schedule-independent U and F serve as repeat controls. Balanced rotation operates on requested chart families within each stratum. Counts can differ by one when the number of blocks is indivisible by the number of families. Achieved geometric support is recorded separately.

The first verified proposal ends generation. A failed independent audit cannot be replaced. Discovery evaluates A and R_F at each entered root, then A on both sides of each in-box displacement. Each W requires an A collision and robust R_F success for the named endpoint. Each B requires W and an adjacent robustly successful A. The primary displacement is 5% of the first parameter's box span. The other three displacements are secondary. Results include raw mode outcomes, CPU and call accounting, paired parent bootstrap intervals and Holm comparisons of H against F_chart and F_template. The 10,000 parent resamples use seed 20261221. Schedule repetitions never increase the number of independent parents.

