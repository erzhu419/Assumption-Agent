# Community Distribution Profile & Anchor Calibration (`HegelDrive-2D`)

> **Target Tier**: `tier_s` (Primary template: **CoRL 2026**, 8-page main body + unlimited References & Appendix; cleanly portable to **TMLR** 22–30p single-column or **IEEE T-ITS** 14p double-column once venue is finalized).
> **Anchor Rule**: Use anchors strictly for community structure, experimental norms, figure density, and canonical terminology—NEVER copy prose, claims, or equations, and NEVER pass this file into Track B zero-context Codex auditors.

---

## 1. Multi-Source Anchor Set (2 `Expert` + 6 `Offline Data` across 4 Sub-Categories)

### Sub-Category A — End-to-End / Vocabulary Planners & Post-Hoc Trajectory Refinement
1. **`[Expert-1]` Li et al. (ICCV 2025) — *WoTE: World-Model-Based Trajectory Evaluation for End-to-End Autonomous Driving*** (frozen primary planner backbone; establishes NAVSIM evaluation conventions, 256-anchor vocabulary scoring, subscore breakdowns, and qualitative BEV comparisons).
2. **`[Offline-1]` Dauner et al. (CoRL 2023) — *Parting with Misconceptions about Learning-based Vehicle Motion Planning (PDM)*** (CoRL classic demonstrating that careful, simple, transparent rule/scoring mechanisms + honest failure analysis beat complex black-box claims; gold standard for CoRL empirical-finding papers).
3. **`[Offline-2]` Liao et al. (CVPR 2025) — *DiffusionDrive: Truncated Diffusion Model for End-to-End Autonomous Driving*** & **Li et al. (2024) — *Hydra-MDP*** (multi-head vocabulary scoring & generative trajectory refinement benchmarks on NAVSIM).
4. **`[Offline-3]` Yang et al. (arXiv:2610.23886) — *EvoAD: Evolving Autonomous Driving with Post-Hoc Experience Memory*** (closest direct post-hoc refinement comparator: retrieves past failure memory to modify frozen planner outputs at test time; motivates our matched Track A/B post-hoc baselines).

### Sub-Category B — Closed-Loop & Reactive Autonomous Driving Benchmarks / Safety Testing
5. **`[Expert-2]` Dauner et al. (NeurIPS 2024 / NAVSIM v2 2025) — *NAVSIM: Data-Driven Non-Reactive Autonomous Vehicle Simulation and Benchmarking* & *Pseudo-Simulation for Autonomous Driving*** (defines EPDMS, LogReplay vs. reactive IDM traffic, one-stage `navtest`, two-stage `navhard_two_stage`, and trip/scenario aggregation conventions).
6. **`[Offline-4]` Feng et al. (Nature 2023 / Nat. Comms. 2021, 2026) — *Dense Reinforcement Learning for Safety Validation of Autonomous Vehicles (D2RL / NADE)*** & **CrashTransfer (arXiv:2612.03058)** (safety-critical boundary testing, rare-event evaluation, and real-crash scenario transfer).

### Sub-Category C — Runtime Safety Filters, Shielding & Selective Certification
7. **`[Offline-5]` Zhang & Fisac (RSS 2021) / *COSTER* (arXiv:2609.06433) / *CAST: Certify, Then Select* (2026)** (separating action-level safety filters from decision-level certification; runtime latency reporting; explicit treatment of residual failures vs. formal guarantees).

### Sub-Category D — Sibling Parent Framework (Explicit Non-Overlap Boundary)
8. **`[Offline-6]` Zhang et al. (arXiv:2612.13350) — *The Hegel Machine: Epistemic Recursive Self-Improvement Across Living Theory Graphs and Certified Decision Contracts*** (establishes abstract horizontal/vertical epistemology in symbolic scientific discovery; our paper instantiates empirical release certification for frozen driving planners with completely new driving-specific mechanics, multi-regime traffic verification, and empirical findings).

---

## 2. Canonical Community Backbone (CoRL / TMLR Robotics & Planning Norms)

- **Main Body Flow (CoRL 8-page target, or ~20p expanded TMLR)**:
  1. **Abstract (~180–220 words)**: Problem (post-hoc refinements to frozen planners often hurt despite action shields) → Method (orthogonal discovery + independent multi-regime empirical release certification) → Protocol (5-seed synthetic lab + blind NAVSIM v2 `navtest`/`navhard` + Track B online + independent second-backbone DEV check) → **2–3 memorable headline numbers** (`95.5%` fewer severe collisions `44 -> 2`, `+0.316 pt` over uncertified discovery across `44/44` trips, `5.31×` rescue enrichment `p = 1.31e-4`, `< 1 ms` median latency).
  2. **§1 Introduction (~1.2p)**: Sharp opening hook (why local refinements break frozen planners even behind safety shields) → conceptual Figure 1 overview on p. 1–2 → 3–4 falsifiable contributions → concise paper roadmap.
  3. **§2 Related Work (~0.7p)**: Synthesized by theme (post-hoc planner refinement, reactive driving evaluation, action shields vs. empirical certification)—NEVER paper-by-paper dumps.
  4. **§3 Problem Formulation & HegelDrive-2D (~2.0p)**: Clean mathematical problem setup (`A1` shared candidate authority, shared action safety shield, prefix-invariant state predicates) → two-axis architecture (vertical conflict-driven rule discovery $\perp$ horizontal multi-regime empirical certification across `R`, `I`, `B0/B1`, trip-clustered release margin, and runtime support guard) → concise Algorithm 1 (high-level pseudocode, zero Python class names!).
  5. **§4 Experimental Setup & Evaluation Hierarchy (~0.8p)**: Three-layer progression (Layer 1 controlled 5-seed lab → Layer 1.5 blind `navtest`/`navhard` & `GTRS-Dense` DEV replication → Layer 2 streaming Track B + Halos-366 / Bilibili boundary studies) with explicit split hygiene and matched baselines.
  6. **§5 Main Results (~2.4p)**:
     - §5.1 Controlled 2×2 Orthogonal Synergy (Layer 1, 5 seeds, Fig. 2)
     - §5.2 Blind `navtest` Certification vs. Uncertified Harm & Equal-Edit Enrichment (Table 1 + Fig. 3a–b)
     - §5.3 Synthetic Two-Stage Shift (`navhard`) & Real-BEV 3-Axis Forensic Audit (Fig. 3c + Fig. 5!)
     - §5.4 Online Streaming Adaptation with Held-Out Release Screening (Track B + B3a, Table 2 + Fig. 4)
  7. **§6 Scope Boundaries, Second-Backbone Qualification & Limitations (~0.9p)**: Unloaded runtime latency (`P50 = 0.85 ms`, `P95 = 1.90 ms`), DEV tail-threshold sensitivity (`B3b`), `GTRS-Dense` DEV conservative abstention (`0/3` released; `21` uncertified IDM collisions avoided), cross-domain abstention (`Halos-366`), observational censoring (`Bilibili 0/109`, `E6-TABS`), and honest Limitations (empirical vs. formal certification; single primary planner on terminal test sets; `2` residual collisions).
  8. **§7 Conclusion (~0.25p)**.
  9. **References + Structured Appendices (A–G, ~16–22 pages)**: Complete method/shield equations, full 5-seed Layer 1 & phase-diagram tables, complete E8 lockbox (9k) & B3b 2×2 factorial tables, complete `navtest` / `navhard` subscore & LOTO tables, full 20-case real-BEV forensic catalog & latency breakdown, complete Track B & Equal-Edit tables, and full `GTRS-Dense` DEV qualification + Halos-366 + Bilibili/TABS audit tables.

---

## 3. Common-Support Gap Checklist (Community Norms vs. Our Evidence)

| Common Community Expectation | Status | Our Sealed Raw Evidence |
| :--- | :---: | :--- |
| Intuitive Figure 1 system/mechanism overview | **To build (Stage 2)** | Clean vector SVG→PDF showing Frozen Planner + Shared Action Shield + Vertical Discovery $\perp$ Horizontal Multi-Regime Certification + `44 -> 2` collision filter. |
| Multi-seed variance / trip-clustered 95% CIs | **Covered** | Layer 1: 5 seeds (`42..46`) mean ± SD; `navtest`/`navhard`: 2,000-draw trip-clustered bootstrap + 44/44 LOTO; Track B / B3a / Equal-Edit / GTRS: 10,000-draw trip-clustered bootstrap. |
| Equal-power / equal-budget baselines (`A1` shared authority) | **Covered** | All 9 `navtest`/`navhard` arms share identical Top-15 shortlist & shield; Equal-Edit matched controls (`Uniform Thinning`, `Predicted-Benefit Ranking`, `Native-Score Ranking`) explicitly evaluate selectivity beyond conservatism. |
| Runtime / deployment latency overhead | **Covered (B2)** | Unloaded single-core CPU `P50 = 0.85 ms, P95 = 1.90 ms, Max = 4.50 ms` (`0.0% > 5 ms`), alongside transparent contended-node telemetry. |
| Qualitative real-scene failure & rescue analysis | **Covered (B1)** | 20 real-BEV cases with drivable polygons, centerlines, dynamic actors, official PDM ego trajectories, and 3-axis 100% non-overlapping predicted-head separation (Fig. 5). |
| Hyperparameter / threshold sensitivity ablation | **Covered (B3b)** | DEV-only 2×2 quantile/support factorial (`Q_00..Q_11`) + Panel A 1D `nc_headroom` sweep proving why naive tail expansion overfits discovery and gets vetoed by the bridge. |
| Cross-backbone / cross-domain generalization check | **Covered (Honest)** | Pure-camera `GTRS-Dense` (`8,192` vocab, `9,000` DEV roots, `100%` 40-step parity) triggers pre-registered DEV stop-loss (`0/3` releases, conservative abstention avoiding `21` uncertified IDM collisions); `Halos-366` shows `100%` safe fallback abstention. |
| Explicit Limitations section (CoRL mandatory!) | **Covered** | Dedicated Limitations subsection disclosing empirical vs. formal certification, 2 residual `navtest` collisions, `navhard` weight sensitivity & `lidar=0`, Track B trip overlap, and single primary terminal backbone. |

---

## 4. Out-of-Distribution (OOD) Forbidden Zone (Strictly Banned in Manuscript Prose & Appendices)

None of the 8 anchor papers contain the following artifacts—they are **strictly banned** from `main.tex`, `sections/*.tex`, captions, and Appendix prose:
- Internal filenames, scripts, or Python identifiers (`bridge_e8.py`, `posthoc_forensics_hpc.py`, `run_b3a.py`, `e8._deploy`, `KnowledgeGuard.assess`, `route["child"]`).
- Internal development milestones, version tags, or branch/commit jargon (`Fast Gate 1/2/3/4`, `E8 v2/v3`, `P0_C_G`, `P1-1..P1-7`, `B1/B2/B3a/B3b`, `feat/hegel-drive-2d`, `cc215e0a0`, `18bc0b84...` SHA-256 hash dumps).
- Defensive audit-report boilerplate (`"to prevent overclaiming we strictly disclose..."`, `"strictly audited under frozen ledger"`, `"we do not claim X"` as meta-instructions).
- AI writing clichés (`delve`, `pivotal`, `tapestry`, `landscape`, `underscores`, `testament`, `nuanced`, `paramount`, `meticulous`, `seamlessly`, `holistic`, `game-changing`, `"It is worth noting that"`).
- Confusing wording prohibited by the strategic review:
  - NEVER imply *"formal"* or *"distribution-free"* safety certification — always define **empirical release certification** prominently at first use.
  - NEVER call the `0.5 SE` bridge subtraction a `95% CI` — call it an **empirical release margin**.
  - NEVER call `M_10` *"unshielded"* — name it **Discovery + Shared Action Shield** (it shares the exact same action shield as `D`!).
  - NEVER call `E8` IDM transfer `71.8%` — raw value `71.74297%` rounds to **`71.7%`**.
  - NEVER claim `navhard` synthetic frames use LiDAR or that Track B is trip-disjoint from lockbox (`Track B` is **token-disjoint** from all development and lockbox samples and **trip-disjoint** from development trips, while sharing the 66 held-out parent trips with the development lockbox).
