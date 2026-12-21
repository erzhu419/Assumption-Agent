# Revision & Audit Convergence Log — HegelDrive-2D (CoRL Manuscript)

- **Branch / Worktree**: `feat/hegel-drive-2d` (`.worktrees/hegel-drive-2d/Hegel Machine/paper/hegel_drive_2d/`)
- **Frozen Code & Data Baseline**: `cc215e0a09a38be6f018ac09091abaa2812b2016` (`FROZEN_POLICY_V3_SHA256 = 18bc0b845fca281890ee8db7b4bdc0cf9c07adbf11244222cf7c1c9e056decbc`; `0` bytes diff in `Hegel Machine/src/hegel_machine/`, `Hegel Machine/src/hegel_drive_2d/`, and all sibling `paper/` directories).
- **Final Layout & Hygiene**: Exact **8.00-page main body** (Pages 1–8 through Section 7 Conclusion; Pages 9–10 References with 23/23 verified entries; Pages 11–20 Appendices A–E), **6 pure-vector PDFs**, **12 auto-generated `booktabs` tables**, `0` LaTeX warnings, `0` Overfull `\hbox`, `HYGIENE_HITS = 0`, clean anonymous `pdfinfo`.

---

## Round 1 (`main_round1.pdf`) — Initial Full Build + Dual Audit
- **Codex Read-Only Zero-Context Audit (`gpt-6.3-astra @ ultra`)**: Reproduced all 10 tables, all `navtest` CIs to `1e-16`, `5.31x / p=1.31e-4`, `44/44` LOTO, unloaded latency, and `21/21` citations; surfaced **21 P0 + 16 P1 + 3 P2** framing/sign/attribution issues.
- **Visual QA (`flash` subagent, all 19 pages)**: `0 P0`, `1 P1` (Table 6 vs. Fig. 4 case numbering mismatch), `2 P2`s.

## Round 2 (`main_round2.pdf`) — Full Remediation + External Dual-Web Reviews
- Closed all 21 Codex Round-1 P0s and Visual QA P1s (NAVSIM v1 one-stage LogReplay EPDMS scope, reversed GTRS-Dense LogReplay collision sign `1 rescue / 0 harms`, Track B 13 baseline collisions & full-stream denominator, exact serialized thresholds, `B` as privileged reference tree not upper bound, `J_fixed` `A`-reference weights, auto-generated `tab_app_forensics_9`, `1–4 s` ghosts, citation upgrades, and explicit Option-1 EvoAD FAE fair-scope disclosures).
- **ChatGPT Web `6.3 Astra Pro Max` (Blind 3-Referee + Kill-Argument)** and **Gemini Web `Neon 高` (Modes A1 + A2 + A3 on 150-DPI PDF)**: Converged on 5 surgical zero-compute upgrades (explicit $D - M_{10} = +0.2866 (M_{00}) + +0.0291 (D-M_{00})$ fallback decomposition, exact $B_0/B_1$ & scaled-$L_2$ $\mathcal{G}_b(q)$ equations, WoTE bridge criterion ablation `tab_app_bridge_ablation`, trip-clustered rescue enrichment, comparator formulations, selective prediction & SPIBB citations, notation collision cleanup `C1–C5` / `Lvl 1–2` / `T_GT`, and appendix float barriers).

## Round 3 (`main_round3.pdf` / final `main.pdf`) — Final Convergence & Polish
- Built all 6 vector PDFs + 12 auto-generated `booktabs` tables (`verify_stage2_assets.py` PASS), added `geifman2017selective` and `laroche2019spibb` (23/23 verified citations), and fixed single-column `align*` (`0` Overfull `\hbox`).
- **Round-3 Visual QA (`flash`, all 20 pages)**: `0 P0`, `1 P1` (3-line title orphan word `Planners`) — resolved via `\Large` balanced 2-line title and `[htbp]` table placement on Appendices B & E.
- **Round-3 Codex Read-Only Final Audit (`gpt-6.3-astra @ ultra`)**: Verified all 12 tables byte-for-byte, all 23 citations, fallback decomposition, continuation parameters, guard counts, forensics, anonymization, and empty scoped Git diffs; caught `1 P0` (rounded threshold in App. A) and `5 P1 / 4 P2` technical precision items (distinguishing exact any-rescue-per-trip `4.88x, p=4.18e-4` from single-event Bernoulli `5.84x, p=1.55e-4`, Synthetic Lab $\mathcal{A}_2$ & $M_{00}$, GTRS-Dense 4-stream shortlist & 18 features, conflict-graph $\varepsilon$-optimal wording, offline 241-memory plurality vs. streaming empty FIFO, stateless $\mathcal{G}_b$ online call, and v2 ePDM label) — **all resolved cleanly in final `main.pdf`**.

> **Pre-Submission Double-Blind Naming Note for Author**: Gemini Web Reviewer 3 noted that the name `HegelDrive-2D` paired with third-person citation `[21] Zhang et al., The Hegel Machine` could create an implicit double-blind link. The manuscript retains `HegelDrive-2D` with strictly third-person framing and anonymized internal color macros (`PrimaryNavy`), leaving the final choice (keep `HegelDrive-2D` vs. neutral review alias) to the author prior to OpenReview upload.
