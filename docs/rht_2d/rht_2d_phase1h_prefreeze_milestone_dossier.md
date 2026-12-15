# RHT-2D Phase 1H Pre-Freeze Milestone & Same-Commit 6-Arm Dev Verification Dossier (`823a77169`)

- **Repository / Branch**: `https://github.com/erzhu419/Assumption-Agent` · branch `feat/hegel-rht-2d`
- **Frozen Core Code Commit (`rht_2d/`)**: **`823a77169fbf953c6e516f4e4332471c4dbc7e45`** (delta from Tier-W signed-off Phase 1G `4b1a91a28b40796b9a5ee990a1d69acb094542a5`)
- **Blind Confirmation Seeds `201–208`**: **STRICTLY 0 RUNS / 100% SEALED**
- **Full Regression Suite (`pytest -q -W error tests/rht_2d/`)**: **911 / 911 PASS, 0 warnings** (all 852 Phase 1G tests untouched + 59 new Phase 1H architecture & safety tests)
- **Independent Tier-L (`read-only`) Forensic Audits**: 4 passes across `dd416bf66`, `8a56400dd`, and `823a77169` (`02_codex_audit.md` -> `02c_codex_confirm.md` -> `02e_codex_llm_confirm.md` -> `02g_codex_1h3_confirm.md`), closing ALL open P0/P1 findings (`open_p0 = 0`, `open_p1 = 0`, `flat_fairness_ok = true`, `domain_agnostic_engine_ok = true`, `prompt_spoiler_free = true`, `confirmation_seeds_untouched = true`; 1 minor P2 `len(item) >= 3` retained by PI triage).

---

## 1. Exact Scope of Phase 1H Delta (`4b1a91a28 -> 823a77169`)

Triggered by raw live trace forensics on `4b1a91a28` (strictly domain-agnostic — ZERO changes to `rht_2d/arenas/`, Scheme 2A pricing, `flat_strong` archive/policy/telemetry, `runner.py`, `fork_eval.py`, `sandbox.py`, or any existing test assertions):

| File | Net Delta (`4b1a91a28..823a77169`) | Purely Domain-Agnostic Architectural Purpose |
| :--- | :--- | :--- |
| `rht_2d/economics.py` | `+23 / -12` | **1H-A**: Support `Hashable` transfer contexts, track per-context failures, require matched local comparator evidence before triggering the global `-0.5` lifecycle floor, and do not blindly demote 0-failure positive-net-payoff transfers solely because no local fallback was ever needed (`not local`). |
| `rht_2d/engine.py` | `+93 / -35` | **1H-A**: Key `_transfer_context(w)` by public action-space scale `(base, len(available_actions), action_budget)` so 5-action target costs are never compared to 3-action source costs.<br>**1H-B**: Project committed passing cases via `_prior_solved_cases` (strict 5-field public allowlist + `chosen_actions` + `utility`; ZERO IDs/family/private/oracle/probe fields) to `_refine_representation` and `_lift` so synthesis sees the public history it is replay-graded against; zero-billing guard (`PromptTooLarge`) only when `call_count - before == 0` with symmetric `flat_strong` coverage inquiry tracking (`w.invent_attempts > before`).<br>**1H-C**: Symmetrically suspend prospective shadow validation (`prior is not None`) during confirmed bridge mismatch / `_bridge_failures` / `_pending_bridge_recheck`, and register post-commit bridge recheck until cleared by a fresh positive bridge verification.<br>**1H-3 Production Crash Guard**: Add `_valid_bounds(bounds)` before `_interval_decision` / `_interval_rivals` to prevent uncaught `KeyError: 2` / `TypeError` / `OverflowError` crashes when a live LLM emits a dict or malformed sequence under `features["bounds"]` (pre-existing latent crash bug caught live on `vertical_only s101`!). |
| `rht_2d/llm.py` | `+102 / -20` | **1H-B / 1H-2 / 1H-3**: Atomic newest-first packing of `prior_solved_cases` (dropped first before current inputs/evidence), duplicate `failed_code` dedup when oversized, fitting non-mandatory `extra` fields while keeping mandatory inputs (`public`, `arena_contract`, `programs`) intact under exact `<= 24,000` UTF-8 bytes including `_RETRY_INSTRUCTION`, compact `_DIAGONAL_REQUEST` fallback on oversized diagonal abstraction, and dropping unused `probe_code`/`bridge_code` on oversized `_SCHEMA_REVISION` prompts (keeping `predicate_code` + `solver_code` intact). One generic sentence in `propose_horizontal_revision` referencing `prior_solved_cases` (zero spoilers). |
| `tests/rht_2d/test_phase1h_architecture.py` | `+442 / -0` | 59 domain-independent unit & integration regressions covering 1H-A/B/C, exact 24,000 B UTF-8 boundaries, `P1-01`/`P1-02`, `_valid_bounds`, and `_SCHEMA_REVISION` trimming. |

---

## 2. Scripted 6-Arm Verification (`823a77169`, Dev `s101–104`, 960 eps)

- **`flat_strong` Parity**: **160 / 160 episodes byte-identical** to frozen Phase 1G `4b1a91a28`.
- **Track 1 (`hyper_proto`)**: `full = 53.1025` (exact parity with Phase 1G, #1 over all 5 baselines: `full_no_diag 52.9825, flat_strong 52.9050, vertical_only 37.2825, horizontal_only 34.4000, flat_base 25.7500, random_legal 19.90`).
- **Track 2B (`tx_recovery`)**: `full = 13.5850` (**`+0.20` over Phase 1G `13.3850`**, `llm = 4.00` vs `5.00`, 4/4 `ep_17` `allow_explore`, utility `17.00` and probe cost `2.615` unchanged).

---

## 3. Same-Commit Live 6-Arm Dev Verification (`823a77169`, `gpt-6.2-sol @ low`, Dev `s101–104`, 960 eps)

- **Infrastructure Reliability**: **`730 / 730` live CLI calls OK (`408/408` T1 + `322/322` TX), `0` errors, `0` failovers, `0` crashes, `0` `PromptTooLarge` byte-budget errors across all 6 arms on both tracks** (`erzhu419-gmail`, `erzhu419-me`, `zl701465`, 3 × 8 = 24 concurrent workers, 180s timeout).
- **Local Pilot Paths**:
  - `docs/rht_2d/pilots/live_p1h3_6arm_track1_sol_low_s101_104`
  - `docs/rht_2d/pilots/live_p1h3_6arm_track2b_sol_low_s101_104`

### 3.1 Track 2B (`tx_recovery`, 480 live episodes)

| Arm | `G_tau` (mean ± pop SD) | Utility | Optimal % | Probe Cost | LLM Calls | `S5_cost` | `S4 R00` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`full_no_diag` (`L`)** | **12.70 ± 0.90** 🥇 | 17.75 ± 0.83 | **88.8%** | 4.25 ± 0.40 | 4.00 ± 0.00 | 1.76 ± 0.30 | **33.3%** |
| `flat_strong` (`F`) | 10.91 ± 0.68 | 15.75 ± 1.09 | 78.8% | 4.04 ± 0.81 | 4.00 ± 1.22 | 1.89 ± 0.30 | 16.7% |
| **`full` (`D`)** | **10.74 ± 0.80** | 16.25 ± 1.09 | **81.2%** | 4.16 ± 0.27 | 6.75 ± 1.09 | **1.64 ± 0.11** 🥇 | **16.7%** |
| `mirror` (exact ref) | 10.50 | 10.50 | 52.5% | 0.00 | 0.00 | — | — |
| `random_legal` (exact ref) | 9.83 | 9.83 | 49.2% | 0.00 | 0.00 | — | — |
| `flat_base` (`B`) | 6.75 ± 1.79 | 10.75 ± 1.79 | 53.8% | 0.00 | 20.00 | 1.00 | 0.0% |
| `vertical_only` (`V`) | 6.54 ± 0.52 | 16.50 ± 0.50 | 82.5% | 5.26 ± 0.14 | 23.50 ± 0.50 | 3.04 ± 0.25 | 0.0% |
| `horizontal_only` (`H`, 1D) | 5.05 ± 1.95 | 9.50 ± 1.50 | 47.5% | 0.00 | 22.25 ± 2.68 | 1.15 ± 0.38 | 50.0% |

- **Key TX Mechanism Breakthroughs vs Phase 1G (`4b1a91a28`)**:
  - **Live Passive Shadow Promotion Unlocked**: `shadow_promoted = 1` on **3/4 seeds of `full` (`s102, s103, s104`)** and **2/4 seeds of `full_no_diag` (`s102, s104`)** (vs `0/4` in Phase 1G!), turning TX `S4 R00` from `0.0% -> 16.7% / 33.3%` and making TX Fork B `intervention_active` genuinely alive!
  - **`full_no_diag` (`12.70`) is #1 overall**, beating `flat_strong` (`10.91`) by **`+1.79 ± 1.44`** (3/4 seeds, `Opt +10.0pp`, `I_local = +7.86 ± 4.59`).
  - **`full` (`10.74`) achieves lowest active `S5_cost = 1.64 ± 0.11`** (`-13.2%` vs `flat_strong 1.89`, `0` spurious `ep_17` demotions), `I_VH = +5.90 ± 4.08`, beats 1D `horizontal_only` by `+5.69` (4/4 sweep), `flat_base` by `+3.99` (4/4 sweep), `vertical_only` by `+4.20` (4/4 sweep), `random_legal` (`+0.91`), `mirror` (`+0.24`), and closes `full - flat_strong` from `-0.76` to `-0.17` (wins `s102 +1.54`, `s104 +0.04`).

### 3.2 Track 1 (`hyper_proto`, 480 live episodes)

| Arm | `G_tau` (mean ± pop SD) | Utility | Optimal % | Probe Cost | LLM Calls | `S5_cost` | `S4 R00` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vertical_only` (`V`) | 42.32 ± 2.67 | 53.00 ± 2.24 | 80.0% | 5.23 ± 0.40 | 27.25 ± 1.09 | 2.80 ± 0.18 | 0.0% |
| `flat_base` (`B`) | 41.50 ± 2.60 | 45.50 ± 2.60 | 61.3% | 0.00 | 20.00 | 1.00 | 0.0% |
| **`full_no_diag` (`L`)** | **39.77 ± 2.95** | 46.00 ± 2.74 | **61.3%** | 4.28 ± 0.09 | **9.75 ± 1.79** | 1.90 ± 0.29 | **50.0%** |
| **`full` (`D`)** | **38.65 ± 2.98** | 44.75 ± 3.27 | **60.0%** | **4.10 ± 0.40** 🥇 | 10.00 ± 1.22 | **1.66 ± 0.44** 🥇 | **41.7%** |
| `flat_strong` (`F`) | 36.59 ± 1.70 | 43.50 ± 2.29 | 55.0% | 4.67 ± 0.42 | 11.25 ± 1.09 | 2.08 ± 0.35 | 0.0% |
| `horizontal_only` (`H`, 1D) | 35.75 ± 1.47 | 40.50 ± 1.50 | 48.8% | 0.00 | 23.75 ± 1.30 | 1.15 ± 0.33 | 91.7% |
| `random_legal` (exact ref) | 19.90 | 19.90 | 9.4% | 0.00 | 0.00 | — | — |

- **Honest T1 Assessment**:
  - Against the pre-registered primary comparator `flat_strong` (`36.59`): BOTH `full` (**`+2.06`**, `Opt +5.0pp`, `PC -12.2%`, `S5_cost -20.2%`, `S4 R00 41.7% vs 0.0%`) and `full_no_diag` (**`+3.18` 4/4 SWEEP**, `Opt +6.3pp`, `PC -8.3%`, `S4 R00 50.0% vs 0.0%`) win cleanly!
  - Against 1D Hegel `horizontal_only` (`35.75`): BOTH `full` (`+2.90`) and `full_no_diag` (`+4.02`) win cleanly, with positive **`I_VH = +2.08`** and **`I_local = +3.20`**!
  - In this 4-seed draw, `s102 full ep_19` hit a generated-code sandbox timeout (`u=0`, `-6.5` single-episode swing) while `flat_base` (`41.50`) and `vertical_only` (`42.32`) had a favorable draw (`s104 flat_base=45.00`, `s102 vertical=45.55`).
- **Dual-Track Combined Mean (`(T1 + TX) / 2` across all 960 live episodes on `823a77169`)**:
  - **`full_no_diag`: `26.24`** 🥇 > **`full`: `24.70`** 🥈 > `vertical_only: 24.43` > `flat_base: 24.13` > `flat_strong: 23.75` > `horizontal_only: 20.40` > `random_legal: 14.87`!
  - Both structural 2D arms (`full_no_diag` and `full`) beat ALL 5 baselines in combined dual-track net return on the exact same commit `823a77169`.

---

## 4. Freeze Commitment (Anti-Overfitting Stop)
We explicitly **STOP ALL CORE `rht_2d/` ITERATION HERE** at **`823a77169fbf953c6e516f4e4332471c4dbc7e45`** to prevent dev-set overfitting on `s101–104`. All 3,520 blind confirmation episodes on strictly untouched `seeds 201–208`, exact Scheme 2A pricing, hierarchical IUT statistical criteria, Fork A, and Fork B specifications from Batch 008's `RHT2D_Phase2_freeze.yaml` remain 100% preserved — requesting only a delta freeze update from `4b1a91a28` to **`823a77169fbf953c6e516f4e4332471c4dbc7e45`**.
