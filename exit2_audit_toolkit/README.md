# Exit-2 Three-Gate Pre-Experiment Audit Toolkit (`exit2_audit_toolkit`)

Companion reproducible artifact for:
***Can Adaptive Solvers Improve on a Fixed Portfolio? An Audit Before Training***

## Purpose
Before training an adaptive solver selector, meta-learner, or recursive self-improvement (RSI) loop, `exit2_audit_toolkit` tests whether the stated empirical claim can pass three separable, machine-checkable pre-experiment gates:

1. **Gate I — Identifiability (Information vs. Updating)**: Separates adaptive acquisition ($A_1$ vs $A_0$) from chronological replay updating (`Same-Pool Refit`), verifies total-variation bounds & irreversible-deadline escape cases, verifies the sharpened weak-label ceiling (`[1.20803526, 1.20803527]` pp vs `4.987907 pp` latent-regime control), and enumerates mutually exclusive probes (`0.89945` vs `0.93300`).
2. **Gate II — Verifier-Cost Feasibility**: Checks portable weighted set-cover duality proof-support lower bounds $W_{\text{proof}} \ge F + \sum_{x \in X}\lambda_x$ (with tight partition, overlapping, and unbilled-constraint counterexamples), verifies explicit `M-CFG` cap exclusions (`13x192` at `50,191 > 50,000`; `14x192` entry `51,799 > 50,000`), and replays explicit `4-8`-bit `M-FSM` constructive BFS cost controls (`4,619` UNSAT / `3,083` SAT).
3. **Gate III — Joint Economic Frontier & Menu Sensitivity**: Separates best fixed solve and best fixed utility champions, verifies uniform-price ceilings $P < \min(\frac{1}{B}\sum_b t_b, t_{(k)})$, solves the exact dynamic-programming joint frontier over `(extra_solves, positive_blocks)` (verified against exhaustive enumeration), computes deterministic cell-flip distances, sharp rectangular simultaneous interval-uncertainty bounds, and auditable shared-work DAG bounds.

Every audit returns a machine-readable certificate distinguishing:
- `IMPOSSIBLE` (mathematically excluded under stated assumptions, including infeasible joint thresholds where no router in the declared menu meets the required margins),
- `AFFORDABLE_DIRECT_SUBSTITUTE` (closed by an explicit affordable fixed comparator or chronological refit witness),
- `PASSING_WITNESS` (for a single-gate check such as `audit-table`, an explicit hindsight policy witness clearing that gate's margins; for an all-gate control such as `controls.py::positive_passing_witness`, all three gates cleared AND an explicitly enumerated deployable adaptive policy attaining the advertised margins), and
- `INSUFFICIENT_EVIDENCE` (missing bounds or non-degenerate interval uncertainty spanning passing and failing realizations — explicitly distinct from exclusion).

---

## One-Command Offline Clean-Export Execution
Requires **Python 3.10+ standard library ONLY** — zero external packages, zero network access, zero `.git` history, zero local caches, zero private host paths, and zero imports from `hegel_dual/`.

From any unpacked clean export directory containing `exit2_audit_toolkit/` (in Python isolated mode `-I`, which excludes the current working directory from `sys.path`):

```bash
python3 -I -B -W error exit2_audit_toolkit run --out /tmp/exit2_audit_out
```

Or, when `exit2_audit_toolkit` is installed into a clean dependency-free `venv` `site-packages` (or run without `-I`):

```bash
python3 -I -B -W error -m exit2_audit_toolkit run --out /tmp/exit2_audit_out
```

This writes:
- `audit_report.json` — full deterministic JSON report across Gates I–III, the 5 end-to-end controls (including the positive passing witness and inconclusive control), the generic adapter example, exact `20x15` JSSP **trace replay only** (`960` attempts, `586` solved schedules, `374` misses, `168` block records, 3-row menu table, `11` rejected corruptions + `1` accepted legitimate tie control), the Cycle 42 `M-CFG` independent archive verification & separate `mcfg_archive_audit.py` mandatory-operation / repriced-omission / terminal-classification audit, and the assumption-labeled planning appendix (`Q1` live screens excluded).
- `certificates.json` — flat list of all machine-readable `AuditCertificate` objects.
- `deterministic_sha256.json` — canonical SHA-256 hashes of the deterministic outputs. Running the command twice in two separate clean environments produces **byte-identical** `audit_report.json`, `certificates.json`, and `deterministic_sha256.json`.
- `host_metadata.json` — machine-specific runtime metadata (Python version, platform, timestamp, wall time), intentionally isolated from deterministic digests.

---

## Auditing Your Own Reward Table (Zero Hegel Imports)
External researchers can audit any finite-menu solver comparison table via the standalone generic adapter:

```bash
python3 -I -B -W error exit2_audit_toolkit audit-table \
  --input exit2_audit_toolkit/data/examples/generic_reward_table_example.json \
  --out /tmp/my_audit_certificate.json
```

---

## Running the Verification Test Suite
```bash
pytest -q -W error exit2_audit_toolkit/tests/
```

---

## Documentation & Governance
- [DEPENDENCIES.md](DEPENDENCIES.md) — zero-dependency contract, licensing, and distribution rights.
- [docs/PROVENANCE_AND_ERRATA.md](docs/PROVENANCE_AND_ERRATA.md) — frozen upstream commit SHAs (`d0c3b34c1`, `9ca3c900a`, `b93da9be3`) and mandatory append-only errata (`T23-P1-01`, two-commit JSSP sheet log, historical `145/145` as `REPORTED_ONLY`, Turn 22 63-hex typo).
- [docs/LITERATURE_AND_VENUE_MATRIX.md](docs/LITERATURE_AND_VENUE_MATRIX.md) — claim-by-claim public bibliographic comparison matrix and venue fit audit.
- [docs/CLAIMS_TO_EVIDENCE_MAP.md](docs/CLAIMS_TO_EVIDENCE_MAP.md) — exact claim-to-code/certificate traceability map (generated once Track 42-1 frozen execution completes).
