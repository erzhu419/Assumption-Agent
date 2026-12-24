# Provenance Ledger and Append-Only Errata (`exit2_audit_toolkit`)

This document maintains an **append-only, immutable provenance record** connecting the Exit-2 Pre-Experiment Audit Toolkit (`exp/exit2-audit-toolkit`) to the archived historical branches, preserving all mandatory Turn 21–23 errata and scope qualifications without overwriting prior artifacts.

---

## 1. Frozen Upstream Git Revisions (0 Bytes Modified)

| Role | Branch | Exact Git Commit SHA-1 | Status |
|---|---|---|---|
| Archived Q2 negative reference & base branch | `feat/hegel-dual-rsi` | `d0c3b34c191ec8e1b264216b0f13ca98d43e91e0` | Frozen (`PATH_PB_Q2_FROZEN = CLOSED_NEGATIVE_ARCHITECTURAL_BOUNDARY`; 0 bytes edited) |
| Initial JSSP pilot feasibility sheet (pre-implementation) | `exp/vnext-jssp-ceiling-pilot` | `9ca3c900ac5dce106ef94310dc95a7e29523e1d3` | Preserved intact; initial `FEASIBILITY_SHEET_V1.md` SHA-256 `1ee1364a6e70ecde05edad2ee2870d3bc2087b9ca8ce2c62eca3369431c53840` |
| Operative pre-run JSSP pilot freeze (post-audit) | `exp/vnext-jssp-ceiling-pilot` | `b93da9be3e85042895b6222d6cbbefd5f4b7e316` | Frozen (`EXIT1_JSSP_DOMAIN = CLOSED_NEGATIVE_PROSPECTIVE_PILOT`; 8 added files, 0 existing files modified; operative `FEASIBILITY_SHEET_V1.md` SHA-256 `1e7aea13abec313d22190f41b66f80b6582b80e74401d36301adcbdb49d9b6dc`) |
| Isolated Exit-2 artifact branch | `exp/exit2-audit-toolkit` | Branched directly from `d0c3b34c191ec8e1b264216b0f13ca98d43e91e0` | All Cycle 42 code, tests, docs, and data live strictly under `exit2_audit_toolkit/` (`0` existing files touched) |

---

## 2. Mandatory Append-Only Errata (Turn 21 through Turn 23)

### Erratum E-01 (Turn 23 `T23-P1-01` — JSSP Menu Asymmetry Correction)
- **Original misstatement (Turn 23 dossier `50_turn23_jssp_pilot_and_exit2_blueprint_dossier.md`, SHA-256 `faca90d3...`)**: Described removing `shared_incumbent_portfolio` as creating a `+5..+6/96` oracle headroom mirage over the four standalone solvers (`70/96` and `71/96` vs `65/96`).
- **Independent Turn 23 correction (`Hegel_Dual_T23_Independent_Ruling.md`, SHA-256 `c070c705...`, locally verified `exit 0` via `Hegel_Dual_T23_Evidence_Check.py`, SHA-256 `f389d394...`)**: That `+5..+6/96` figure is an **asymmetric `5-vs-4` comparison** that keeps `shared_incumbent_portfolio` inside the hindsight oracle menu while excluding it from the fixed direct comparator menu. On the exact same 960 recorded attempts, the complete three-row menu table is:

| Oracle Menu / Direct Comparator Menu | `C = 2.0 s` Solves | `C = 2.5 s` Solves | Paid Utility Gain (`2.0 s / 2.5 s`, $P_0 = C$) | Positive Blocks (`>= 6` Gate) |
|---|---:|---:|---:|---:|
| **Matched `4 / 4`** (four standalones only) | `68 vs 65` (`+3`) | `68 vs 65` (`+3`) | `-0.013238 / -0.013705` (negative) | `3/12 / 3/12` (fails) |
| **Asymmetric `5 / 4`** (portfolio in oracle only) | `70 vs 65` (`+5`) | `71 vs 65` (`+6`) | `+0.019276 / +0.031353` (sign flips positive) | `5/12 / 5/12` (breadth still fails) |
| **Official matched `5 / 5`** (prespecified contract) | `70 vs 69` (`+1`) | `71 vs 69` (`+2`) | `-0.041245 / -0.028286` (negative) | `2/12 / 2/12` (fails) |

- **Binding publication-safe claim**: *"In a prospective finite-menu scheduling pilot, even perfect hindsight routing fell short of the prespecified margin against a fixed shared-incumbent portfolio. A retrospective restriction of the direct comparator set reversed the sign of paid utility while leaving the breadth test unsatisfied."*

### Erratum E-02 (Turn 23 — Two-Commit JSSP Feasibility Sheet Chronology)
- **Fact**: `hegel_dual/vnext_jssp_pilot/FEASIBILITY_SHEET_V1.md` was first committed at `9ca3c900ac5dce106ef94310dc95a7e29523e1d3` (`1ee1364a...`) on `2026-12-24` and amended in the pre-run audited implementation commit `b93da9be3e85042895b6222d6cbbefd5f4b7e316` (`1e7aea13...`) on `2026-12-24` following the pre-run Codex audit (`47_codex_jssp_prerun_audit_report.md` `7f86539e...`) and fix report (`49_codex_jssp_prerun_fix_report.md` `8a8eab96...`).
- **Exact changelog between `9ca3c900a` and `b93da9be3`**:
  1. Preserved unchanged: panel law (`20x15`, `12` blocks × `8` instances, routing/duration laws, horizon $H = \lfloor(L+R)/2\rfloor$), all five policy families, budgets (`2.0 s`, `2.5 s`, `P_0 = C`), and all six mandatory pass/stop thresholds.
  2. Amended before any frozen pilot root was executed: upgraded `solve_mwkr_dispatch` to active Giffler-Thompson MWKR, changed over-horizon CP-SAT hint conversion to proportional scale-and-clip, added `JE_ARROW_MALLOC_CONF=background_thread:false` + fail-closed `Threads == 1` pre-fork guard against PyArrow `jemalloc_bg_thd`, added strict 2-key schedule checker enforcement, single-process descendant denial, and explicit instance-only disposition wording.
- **Operative rule**: Both commits are preserved untouched in Git history. `b93da9be3` is the operative pre-run contract, with pre-run execution timing explicitly labeled as an operator attestation.

### Erratum E-03 (Turn 22 — Historical `M-CFG` `145/145` Provenance & Dossier 63-Hex Typo)
- **Historical `145/145` (`<= 48,973`) status**: `HISTORICAL_MCFG_145_OF_145 = REPORTED_ONLY`. In Cycle 41 Gate 0, the Tier-1 Codex auditor's in-memory 12-family selector (`41_codex_gate0_v29_adversarial_audit_report.md`, `4b81e7f5...`) was not serialized into the Turn 22 ZIP (`617c5d60...`); independent Turn 22 replay reconstructed `123` typed truth cases across `10` rows (`66` SAT with `6` reused declared IDs across `11` settings and `55/66` table-count undershoots; `57` UNSAT) plus `60` additional distinct problems from two other Gate-0 script entry points (`48 -> 30` ternary + `36` quaternary with `6` overlap).
- **Cycle 42 separation rule**: Cycle 42 Track 42-1 (`exit2_audit_toolkit/mcfg_diagnostics/`) is explicitly labeled a **new, versioned, frozen-before-execution offline diagnostic suite** with explicit `surrogate_new_definition = true` tags on the 16 regular 4-regime SAT and 6 guarded coloring surrogates, archived canonical input & proof bytes, and dual reconciled integer invoices. No Cycle 42 record stands in for a missing Turn 22 receipt.
- **Additional Cycle 42 disclosures (`C42-P1-01`, `C42-P1-05`, `C42-P2-05`)**:
  - *Blind-input preparation boundary (`C42-P1-01`)*: The frozen Track 42-1 dispatcher treats its supplied input as an already validated legal `BlindMCFGTarget`; the two pre-dispatch validation scans in `strip_to_blind_target()` are outside the solver meter. Under a counterfactual convention charging those scans inside the `50,000`-unit cap (`+12,927` units on `mod2-A`, yielding `62,845`), `12` of the `132` credited primary cases would exceed cap. Recorded scores (`132/145`) are preserved untouched, and broader end-to-end affordability claims for unvalidated raw inputs are withheld pending explicit adjudication of the input boundary.
  - *Variant grouping crosswalk (`C42-P2-05`)*: In addition to the `66` planted SAT cases reusing `6` declared IDs across `11` parameter settings, the `22` tight ternary cases (`ternary32` `16` + `ternary48` `6`) reuse `8` declared `instance_id`s across parameterized streams while retaining `22` distinct canonical content digests and `22` ancestry keys. Primary (`132/145`) and separate sensitivity (`59/60`) denominators are always reported separately and never interpreted as independent random samples.
  - *Historical-vs-Cycle-42 causal restraint (`C42-P1-05`)*: Because historical Turn 22 in-memory selector code and per-root receipts are absent (`HISTORICAL_REPORTED_ONLY`), the difference between historically reported `145/145` and Cycle 42's audited `132/145` cannot be attributed solely to accounting changes.
- **Turn 22 dossier transcription typo**: In `42_turn22_cycle41_gate0_dossier.md` (`536c702f...`), the row for `v29_gate0_squeeze_sweep.py` printed a 63-hex string omitting `7` after `...0337f`; the verified 64-hex SHA-256 in the manifest and ZIP is `2a4062a587c9d0337f765c22c638d5e0442099ecf9fb7d3e3ee1dc9fcf261b66`. Both original files are preserved unmodified.

### Erratum E-04 (Turn 21 — `V2.8` Attainability Withdrawal & Round 53 Disposition)
- **Superseded claim**: `V2.8 §2` (line 68) structural attainability inference for frozen `M-CFG` is formally withdrawn by append-only erratum following Turn 21's confirmation of `R53-P0-01` (`7/7` hard Cycle 40 roots solved by source-free target-only public ordering in `18,638` units / `68` symbols vs `Paid-Descendant` `+32,025/800,000 = +0.04003125` direct net advantage on G0 `None`).
- **Round 53 residual ledger**: `10/18` original Round 51 findings (`5` P0 + `5` P1) plus `R52-P2-01` closed; `6` P0 and `4` P1 remain permanently recorded as `PARKED_UNRESOLVED_6_P0_4_P1` on archived `feat/hegel-dual-rsi @ d0c3b34c1`.

---

## 3. Explicit Operator Attestations vs. Cryptographically Replayed Evidence
To prevent overclaiming provenance, every artifact in this toolkit distinguishes what a standalone clean-export replay proves from what remains an operator attestation:
- **Independently replayed in clean export**: All Gate I–III mathematical proofs/counterexamples/frontiers, `M-FSM` 4–8-bit constructive BFS bounds, Cycle 42 Track 42-1 archived `M-CFG` inputs/proofs/dual-invoices/`13x192`/`14x192` exclusions & separate `mcfg_archive_audit.py` mandatory-operation / repriced-omission / terminal-classification checks, JSSP `96` roots / `960` attempts / `586` solved schedules / `168` block records / `3`-row menu table / `11` rejected corruptions + `1` accepted legitimate tie control, and assumption-labeled planning algebra (`29`/arena, `0.8578362673`, `0.7025786510`).
- **Operator-attested host facts (not provable from a static archive alone)**: Original host cleanliness (`DIRTY = 0`) at historical run time, single post-freeze execution count and absence of discarded diagnostic trials for Track 42-1, pre-fork single-thread state and cached native C++ binary on the JSSP host, absolute wall-clock chronology (`835.60 s` total JSSP wall time), non-execution of any unlisted second JSSP run outside the target output directory, and `\$0` live LLM spend.
