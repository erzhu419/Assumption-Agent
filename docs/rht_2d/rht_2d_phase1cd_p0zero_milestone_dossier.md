# RHT-2D Phase 1C + 1D Clean `P0 = 0` Milestone Dossier & Forensic Root-Cause Package

> **Repository**: `https://github.com/erzhu419/Assumption-Agent`
> **Branch**: `feat/hegel-rht-2d`
> **Verified Code Commit**: `269d6164fdf544f0dd6a578a34fa5f3fe15efc64` (followed by this documentation-only dossier commit; `0` code lines changed since `269d6164f`)
> **Test Suite**: `438/438 pytest passed` (`0` failures, `0` warnings), `720/720` scripted episodes invariant across all 3 arenas (`hyper_proto`, `stateful_service`, `tx_recovery`), `3,582/3,582` receipt source hashes verified, zero-spoiler live prompt SHA-256 unchanged (`8,473` chars).
> **Dev / Confirmation Isolation**: **100% preserved** — all experiments below use **Dev seeds only** (`42, 43, 101–104`). Frozen confirmation seeds **`201–208`** remain completely untouched.

---

## 1. Executive Summary: From `GO_PHASE_1C` to Clean `P0 = 0` Verified Baseline

Since your first Phase 1 review (`GO_PHASE_1C`, `RHT2D_Phase1_Review.md`), we executed **Phase 1C**, **Phase 1D**, an independent read-only Tier-L full-repo forensic audit (`Codex gpt-6.3-astra @ ultra`), **two surgical P0-clear cycles** (closing all `7/7` P0s and `7/7` P1s -> `Open P0 = 0, Open P1 = 0`), and a **fresh 480-episode clean `P0 = 0` dev verification** across TWO genuinely heterogeneous arenas (`hyper_proto` and `tx_recovery`, `gpt-6-luna @ low`, `seeds 101–104`, `397/397` CLI calls with `0` errors, full per-arm `provenance.json`).

### What Changed & Was Verified (`cda70e230` -> `269d6164f`)
1. **Phase 1C (`befe62c3f`, +20 tests -> `277/277`) — Tri-State Artifact Health & Semantic Binding**:
   - Implemented `rht_2d/health.py` (`ArtifactHealthRegistry`) decoupling `(E_v, A_v, V_v)` execution health from epistemic validity; added `CalCertificate`, `DecisionProof`, `ArtifactIncident`, `EvidenceRef`, host-issued calibration checks, semantically bound four-way withdrawals (`ProofProjection.verify_withdrawal()`), silent same-scope bridge drift recheck, and same-episode paired advantage $D_\tau^{\mathrm{pair}}$ plus `I_local / I_U / I_cost_savings / C_S5 / R0 / R00`.
   - Closed all 5 counterexamples from your `RHT2D_review_checks.py`.
   - **Live 160-ep before/after check (`s42–43`)**: V6's stuck `Track 2 s43 full_no_diag` jumped from `U=24.0, Opt=35%, G=6.30` -> **`U=48.0, Opt=65%, G=29.10 (+22.80)`**; Track 2 `gpt-6.2-sol @ low` converged to **`U=48.50 ± 0.50, Opt=62.5% ± 2.5%, G=29.30 ± 0.20`** (74× tighter std, `R0=83.3%, R00=33.3%`).
2. **Phase 1D (`f7e5ecc07`, `c15a7a7b3`, `7053a2c82`, +86 tests -> `363/363`) — Non-Isomorphic Track 2B + `ArenaSemantics` + `flat_strong` + Same-Snapshot Fork**:
   - Built `rht_2d/arenas/tx_recovery.py` (668 lines, 70 tests): ordered **non-commutative** $\mathbb{Z}_p$ transaction recovery (`ABC ≠ BAC` with identical action multisets — verified non-isomorphic to unordered set-threshold Track 1), exact belief-tree $\kappa_{\rm phys}(\delta) = 3c(1-2\delta)$ (`0.4500/0.3600/0.2250/0.0000`, $+\infty$ at $\delta=0.30$), exact 1-bit $I(Y;X)=I(Y;H)=0, I(Y;H,X)=1.0$, cold/warm vs erased checkpoint boundary, nested undo-parity $d=(-1)^{n_{\mathrm{undo}}}$ conservative lift, silent FIFO->LIFO bridge drift, S5 affine coordinate remap, and commutative negative control.
   - Added `ArenaSemantics` (`arenas/base.py`) preserving ordered probe observations, added equal-tool 6th arm **`flat_strong`** (`Flat ReAct + Archive + Active Probing`), and built `rht_2d/fork_eval.py` (same-snapshot $\kappa_{\mathrm{reg}}$ fork & 2×2 diagonal fork proving 100% of scripted diagonal gain `+1.15` on `hyper_proto` and `+0.20` on `tx_recovery` comes purely from template content, `0.0` from law priority).
3. **Batch-001 Tier-L Forensic Audit + Full P0-Clear (`eb8b3c40f` -> `269d6164f`, +75 regression tests -> `438/438`, `0` warnings)**:
   - Independent read-only `Codex gpt-6.3-astra @ ultra` audited 520 raw live rows & 3,450 receipt hashes (`cheating_found=false`, `leakage_found=false`, `54` real core mechanism activations) and surfaced 7 P0s + 7 P1s (all fairness/guard/semantics bugs: Flat archive health bypass, predicate health bypass, over-broad withdrawal receipts, `CalCertificate` forgery via bridge history, asymmetric erased-TX freeze, Flat repair budget asymmetry, runaway probe loop cap, Flat negative bridge reuse, `provenance.json` logging).
   - Two surgical Codex `gpt-6.3-astra @ ultra` cycles closed **ALL 7 P0s + 7 P1s** (`02c_codex_final_confirm.md`: `Open P0 = 0`, `Open P1 = 0`; one synthetic conditional-probe erased-TX subcase where all 3 arms symmetrically froze `[]` and scored `+1.0` was formally triaged to P2).

---

## 2. Clean `P0 = 0` (`269d6164f`) 480-Episode Dev Results vs Pre-Fix (`7053a2c82`)

All runs below use **`gpt-6-luna @ low`**, dev **`seeds 101–104`**, **20 episodes/run** (`4 seeds × 3 arms × 20 eps = 240 eps` per track, **480 episodes total**, `397/397` live CLI calls with `0` errors, `24/24` per-arm `provenance.json` logs verified).

### 2.1 Track 1 (`hyper_proto`, `seeds 101–104`, 240 eps)

| Arm | Version | Utility $U$ | Optimal% | Probe Cost $PC$ | LLM Calls | Net Gain $G_\tau$ | $C_{S5}$ | $R_0$ | $R_{00}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `flat_strong` | Pre-fix (`7053a2c82`) | `36.00 ± 0.71` | `45.0% ± 3.5%` | `14.21 ± 3.93` | `17.00 ± 3.08` | `18.39 ± 3.47` | `4.56 ± 0.61` | `75.0%` | `16.7%` |
| `full_no_diag` | Pre-fix (`7053a2c82`) | `41.00 ± 2.92` | `45.0% ± 10.6%` | `21.49 ± 1.55` | `25.75 ± 3.56` | `14.36 ± 4.17` | `7.89 ± 2.08` | `41.7%` | `0.0%` |
| `full` | Pre-fix (`7053a2c82`) | `39.25 ± 6.61` | `43.8% ± 13.9%` | `21.23 ± 3.86` | `24.25 ± 2.86` | `13.18 ± 6.04` | `6.56 ± 2.08` | `33.3%` | `8.3%` |
| **`flat_strong`** | **Clean `P0=0` (`269d6164f`)** | `40.00 ± 3.39` | `45.0% ± 3.5%` | `15.65 ± 4.10` | `18.00 ± 0.71` | **`20.75 ± 4.01`** | `6.10 ± 1.27` | `75.0%` | `16.7%` |
| **`full_no_diag`** | **Clean `P0=0` (`269d6164f`)** | `38.50 ± 4.97` | **`48.8% ± 16.7%`** | **`15.69 ± 4.87`** | `20.75 ± 4.82` | `18.66 ± 5.42` | **`5.79 ± 1.13`** | `75.0%` | `0.0%` |
| **`full`** | **Clean `P0=0` (`269d6164f`)** | `38.00 ± 4.69` | `43.8% ± 14.7%` | `16.84 ± 6.21` | `23.50 ± 3.77` | `16.46 ± 6.90` | **`5.76 ± 1.69`** | `25.0%` | `0.0%` |

- **Key Progress on Track 1**: Probe cost excess of `full_no_diag` vs `flat_strong` dropped from **`+7.28` -> `+0.04`** (`15.69` vs `15.65`); LLM excess dropped from **`+8.75` -> `+2.75`**; `R0` jumped from **`41.7%` -> `75.0%`**; `C_S5` flipped BELOW `flat_strong` (`5.79` & `5.76` vs `6.10`); `full_no_diag` Optimal% beat `flat_strong` (`48.8%` vs `45.0%`); $\Delta_{\mathrm{org,local}}$ halved from `-4.03` -> `-2.09 ± 6.24`.
- **Per-Seed Breakdown (Clean `P0=0` Track 1)** — exposing the **sole outlier `seed_102`**:

| Seed | `flat_strong` ($U / \text{Opt} / PC / \text{LLM} / G$) | `full_no_diag` ($U / \text{Opt} / PC / \text{LLM} / G$) | `full` ($U / \text{Opt} / PC / \text{LLM} / G$) | $\Delta_{\mathrm{org,local}}$ | $\Delta_{\mathrm{org,full}}$ |
|---|---|---|---|---:|---:|
| `seed_101` | `39 / 45% / 10.40 / 18 / 25.00` | `42 / 55% / 11.45 / 19 / 26.75` | `40 / 45% / 13.65 / 22 / 21.95` | **`+1.75`** | `-3.05` |
| **`seed_102` (outlier)** | `42 / 50% / 14.20 / 18 / 24.20` | **`30 / 20% / 11.65 / 29 / 12.55`** | **`30 / 20% / 15.20 / 30 / 8.80`** | **`-11.65`** | **`-15.40`** |
| `seed_103` | `35 / 40% / 16.25 / 17 / 15.35` | `40 / 60% / 16.20 / 18 / 20.20` | `42 / 60% / 27.30 / 21 / 10.50` | **`+4.85`** | `-4.85` |
| `seed_104` | `44 / 45% / 21.75 / 19 / 18.45` | `42 / 60% / 23.45 / 17 / 15.15` | **`40 / 50% / 11.20 / 21 / 24.60`** | `-3.30` | **`+6.15`** |

*(Outside `seed_102`, `full_no_diag` beat `flat_strong` on Optimal% in **3/3** seeds — `55%/60%/60%` vs `45%/40%/45%` — and won $G_\tau$ on `s101` & `s103`; on `s104`, `full`'s diagonal transfer on `ep_15–16` crushed `flat_strong` by **`+6.15`** and `full_no_diag` by **`+9.45`**!)*

---

### 2.2 Track 2B (`tx_recovery`, `seeds 101–104`, 240 eps)

| Arm | Version | Utility $U$ | Optimal% | Probe Cost $PC$ | LLM Calls | Net Gain $G_\tau$ | $C_{S5}$ | $R_0$ | $R_{00}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `flat_strong` | Pre-fix (`7053a2c82`) | `17.00 ± 0.71` | `85.0% ± 3.5%` | `22.11 ± 1.91` | `6.75 ± 0.83` | `-6.46 ± 2.33` | `8.85 ± 1.67` | `100.0%` | `0.0%` |
| `full_no_diag` | Pre-fix (`7053a2c82`) | `15.75 ± 1.64` | `78.8% ± 8.2%` | `20.86 ± 1.09` | `10.50 ± 2.29` | `-7.21 ± 2.45` | `8.81 ± 1.05` | `100.0%` | `8.3%` |
| `full` | Pre-fix (`7053a2c82`) | `15.75 ± 1.79` | `78.8% ± 8.9%` | `20.44 ± 3.18` | `11.25 ± 3.83` | `-6.94 ± 3.78` | `8.21 ± 2.78` | `58.3%` | `0.0%` |
| **`flat_strong`** | **Clean `P0=0` (`269d6164f`)** | **`16.75 ± 1.09`** | **`83.8% ± 5.4%`** | `22.16 ± 1.89` | `6.75 ± 2.59` | `-6.76 ± 2.89` | `8.90 ± 1.76` | `100.0%` | `0.0%` |
| **`full_no_diag`** | **Clean `P0=0` (`269d6164f`)** | `14.25 ± 1.92` | `71.3% ± 9.6%` | **`18.03 ± 2.30`** | `13.00 ± 4.74` | **`-6.38 ± 2.50`** | `8.86 ± 0.92` | `75.0%` | **`33.3%`** |
| **`full`** | **Clean `P0=0` (`269d6164f`)** | `12.50 ± 2.29` | `62.5% ± 11.5%` | **`16.51 ± 1.67`** | `17.25 ± 4.32` | `-7.46 ± 1.54` | **`7.18 ± 0.45`** | `41.7%` | `16.7%` |

- **Key Progress on Track 2B**:
  - `full_no_diag` flipped **POSITIVE on $\Delta_{\mathrm{org,local}} = +0.39 \pm 3.72$** (from `-0.75`), cut probe cost by **`-4.14`** vs `flat_strong`, and achieved **`R00 = 33.3%`** (`66.7%` zero-LLM + zero-probe optimal recovery on `s101` & `s104`, vs **`0.0%`** on `flat_strong`!).
  - `full` cut probe cost by **`-5.65`** vs `flat_strong` and beat **BOTH** `flat_strong` (`8.90`) and `full_no_diag` (`8.86`) on **$C_{S5}$ in 4/4 seeds (`7.18 ± 0.45`: `7.65, 6.50, 7.50, 7.05` vs `10.85, 6.70, 10.40, 7.65`)**!
- **Per-Seed Breakdown (Clean `P0=0` Track 2B)**:

| Seed | `flat_strong` ($U / \text{Opt} / PC / \text{LLM} / G / C_{S5} / R_{00}$) | `full_no_diag` ($U / \text{Opt} / PC / \text{LLM} / G / C_{S5} / R_{00}$) | `full` ($U / \text{Opt} / PC / \text{LLM} / G / C_{S5} / R_{00}$) | $\Delta_{\mathrm{org,local}}$ | $\Delta_{\mathrm{org,full}}$ |
|---|---|---|---|---:|---:|
| `seed_101` | `15 / 75% / 22.75 / 11 / -9.95 / 10.85 / 0%` | **`15 / 75% / 16.85 / 12 / -4.25 / 10.15 / 67%`** | `10 / 50% / 14.55 / 21 / -8.75 / 7.65 / 67%` | **`+5.70`** | **`+1.20`** |
| `seed_102` | `18 / 90% / 20.30 / 4 / -3.10 / 6.70 / 0%` | `16 / 80% / 22.00 / 9 / -7.80 / 7.85 / 0%` | `16 / 80% / 18.85 / 10 / -4.85 / 6.50 / 0%` | `-4.70` | `-1.75` |
| **`seed_103`** | `17 / 85% / 25.00 / 6 / -9.20 / 10.40 / 0%` | **`11 / 55% / 16.55 / 21 / -9.75 / 8.15 / 0%`** | **`11 / 55% / 15.40 / 20 / -8.40 / 7.50 / 0%`** | `-0.55` | **`+0.80`** |
| `seed_104` | `17 / 85% / 20.60 / 6 / -4.80 / 7.65 / 0%` | **`15 / 75% / 16.70 / 10 / -3.70 / 9.30 / 67%`** | `13 / 65% / 17.25 / 18 / -7.85 / 7.05 / 0%` | **`+1.10`** | `-3.05` |

---

## 3. Forensic Root-Cause Analysis of the 4 Remaining Bottlenecks (Raw Trace + Line-Level Evidence)

Instead of guessing from aggregate means, we inspected all `480` raw traces and `provenance.json` program digests (`269d6164f`) and isolated **four concrete, structural, domain-general bottlenecks**:

### Bottleneck A — Premature Single-Episode `representation_refinement` Destroys Working Probed Laws (`rht_2d/engine.py:2035–2061`)
- **What actually happened in the traces**:
  - In `tx_recovery` (binary `0/1` utility, where a random/heuristic passive guess has a **50% chance** of passing a single episode!), `_refine_representation()` fires immediately after a **paid success** — even on **`ep_00`** when `history = []` (`replayed_prior_count == 0`)!
  - Exact counts across the 480 clean episodes:
    - Track 2B `full_no_diag`: `representation_refinement` fired **6 times** — `[('s101','ep_06', prior=0), ('s103','ep_00', prior=0), ('s103','ep_05', prior=1), ('s103','ep_06', prior=0), ('s104','ep_05', prior=4), ('s104','ep_06', prior=0)]`.
    - Track 2B `full`: fired **5 times** — **4 of 5** with `prior=0` (`s101 ep_06`, `s102 ep_00`, `s103 ep_01`, `s103 ep_08`), 1 with `prior=2`.
  - When `_refine_representation()` succeeds on that **single** episode (`[case]` with `probes = {}`, `engine.py:2030, 2049, 2057`), `_install_lift()` **promotes the lucky passive guess to replace the working probed law AND increments `rep_version += 1`**, invalidating earlier laws!
  - **Direct Consequence (`TX s103`)**: Look at `TX s103 ep_07, ep_12, ep_13, ep_14`: `full_no_diag` and `full` dispatched `('decision', 'registered_law', 'law:27/37/43', 'passive', 'none')`, paid `0.45` for bridge verification, **skipped probing entirely**, and guessed `U=0.0/1.0` repeatedly! Across Track 2B, `passive_decision_fail` hit **`16`** (`full_no_diag`) and **`14`** (`full`) vs only **`5`** on `flat_strong` — explaining the entire Optimal% drop (`71.3%/62.5%` vs `83.8%`)!

### Bottleneck B — `proposed_trial` Churn Loop + Probe-Blame Blindspot (`rht_2d/engine.py:1355–1388`, Sole Cause of `T1 s102` Outlier Collapse!)
- **What actually happened on `T1 seed_102`**:
  - `T1 seed_102` alone accounts for **`-11.65`** of `full_no_diag`'s `-2.09` mean $\Delta_{\mathrm{org,local}}$ (`Opt=20%, LLM=29` vs `flat_strong Opt=50%, LLM=18`).
  - Raw trace anatomy (`seed_102/full_no_diag/trace.jsonl`):
    - On `ep_00`, `law:3` ran a 1-sample probe (`PC=0.60 = 0.35 bridge + 0.25 one probe`), faithfully returned `probe_results["best_actions"]` (`U=1.0/2.0`, `passed=False`).
    - RHT diagnosed `{'classification': 'mechanism_failure', 'posterior': {'law:3': 1.0, 'bridge:1': 0.1, 'predicate:0': 0.1}}` (`diag:other` fired **52 times** on `full_no_diag`, **56 times** on `full`!) -> called `propose_horizontal_revision` to edit `solve()`.
    - **Crucial Bug in Credit/Diagnosis**: Editing `solve()` CANNOT fix an under-exploring `probe()` that never sampled the optimal batch! So `propose_horizontal_revision` failed replay (`minimal_repair=[]`, `revision=None`), **`law:3` was NEVER registered**, AND **`w.method.probe` was NEVER blamed or upgraded via `invent_probe_and_predicate`**!
    - On `ep_01, ep_02, ep_05, ep_06, ep_07, ep_08, ep_14, ep_19`, the engine had **no matching registered law**, fell into `source_slot="proposed_trial"` (`engine.py:1362`), called `propose_hypotheses_and_inquiries` + `propose_horizontal_revision` (**2 LLM calls/episode** = 29–30 total!), reused the same weak `PC=0.60` probe, and repeated!
    - Quantified across all 80 Track 1 episodes per arm: **`proposed_trial_fail = 18` (`full_no_diag`, 9 on `s102`) and `25` (`full`) vs `0` (`flat_strong`)**! Notice `flat_strong` kept its working archive solver and called `invent_probe_and_predicate` when probe evidence fell short (`ep_03, ep_07, ep_13`)!

### Bottleneck C — Zero Live `cal_certified` (`0 / 480`) Despite Active Calibration Attempts (`rht_2d/engine.py:878–971`)
- Across all `480` clean `P0 = 0` episodes, `cal_claimed = 0`, `cal_certified = 0`, `cal_reused = 0`, `cal_helped = 0` — even though `inquiry_calibrate` actively ran on Track 1 (`ep_01, 05, 06, 12, 13, 16`) and read all 3 diagnostic channels (`ch_0, ch_1, ch_2`)!
- Inspecting the actual `calibration` payloads in the raw traces reveals why:
  - `'host_certified': False, 'status': 'WAITING', 'hypothesis': 'Insufficient validated distinct controls to select a channel decoding rule.'`
  - Every calibration probe only read the **single** current episode's channels (`1` control), whereas the host `CalCertificate` (correctly hardened against forgery in Phase 1C/P0-4) requires **$\ge 2$ distinct validated controls with distinct winners**. Because accumulated cross-episode validated channel readings are not systematically fed into the host certification window when `calibrate` runs on a second distinct visible episode, `CalCertificate` stays permanently stuck in `WAITING`/`DORMANT` (`0/480`) on live runs (even though scripted calibration passes unit tests)!

### Bottleneck D — Track 2B Absolute $G_\tau < 0$ & `full` Diagonal Probe Variance (`T1 s103` vs `T1 s104` / `TX C_S5`)
- On `tx_recovery`, `max_possible_utility = 1.0` per episode (`U_max = 20.0`), while bridge sentinel checks alone cost `0.45` and probing costs `0.45–2.75` (`PC = 16.5–22.2`). Thus **any arm whose cheap `gpt-6-luna @ low` LLM defaults to per-episode probing instead of discovering the exact passive undo-parity rule gets negative total $G_\tau$ (`-6.38` to `-7.46`)** — even when `full_no_diag` beats `flat_strong` (`+0.39`, `R00=33.3% vs 0%`) and `full` wins `C_S5` in **4/4 seeds (`7.18` vs `8.90/8.86`)**.
- Meanwhile, on Track 1, `full` showed both huge upside (`s104`: diagonal transfer on `ep_15–16` gave `PC=0.35/0.00, LLM=0`, winning **`+6.15`** vs `flat_strong` & **`+9.45`** vs `full_no_diag`) AND downside (`s103`: heavy initial `PC=2.35/1.15` probe persisted across episodes -> `PC=27.30` vs `16.20`, costing `-9.70` vs `full_no_diag`!). Also `limiting_case` fired `0` times in the 480 clean episodes (vs `4` times pre-fix) because Bottleneck A/B prevented stable conservative lifts from forming on `s104`.

---

## 4. Candidate Domain-General Solutions (Seeking Your Critique & Selection)

We propose **three orthogonal, 100% domain-general, zero-cheating architectural improvements** (symmetric where applicable so `flat_strong` is NEVER artificially weakened):

### Option 1 — Evidence-Thresholded & Shadow-Safe `representation_refinement` (Fixes Bottleneck A)
- Require **`len(history) >= 2` (or `>= 3` total distinct validated episodes including current, with ≥2 distinct winning actions)** before `_refine_representation()` is allowed to replace a working probed law — AND keep the working probed law as a **fallback / conservative guard** (or only bump `rep_version` once the passive candidate passes multi-episode distinct-winner replay, NEVER on `replayed_prior_count == 0`!).
- **Predicted impact**: Eliminates the 50/50 binary luck trap on `tx_recovery` (saving ~10/16 passive failures on `full_no_diag` & `full`, lifting `TX Opt%` back to `~85%` while *keeping* the `R00=33–67%` savings when a genuinely validated passive law IS discovered!).

### Option 2 — Explicit Probe-Underexploration Diagnosis + Bounded Probe Upgrade + Non-Destructive Law Retention (Fixes Bottleneck B)
- In `_diagnose()` / 2D Markov blanket localization: distinguish **Solver Failure** (*probe observations contained a higher-utility feasible action that `solve()` failed to select, OR solver failed replay on observed data*) from **Inquiry / Probe Under-Coverage** (*`solve()` returned the best observed action in `probe_results`, yet production `utility < max_possible_utility` / sub-optimal, and probe spent `< budget` or tried `< max_trials`*).
- When **Probe Under-Coverage** is diagnosed (i.e., the epistemic bottleneck is vertical/investigative rather than horizontal/law-fitting!):
  1. Do **NOT** burn an LLM call on `propose_horizontal_revision` to rewrite `solve()`, and do **NOT** discard a valid argmax `solve()` into `proposed_trial` churn;
  2. Instead, route credit/blame cleanly to **`probe` (`w.method.probe`)** and invoke `invent_probe_and_predicate` (upgrading the investigative protocol within the exact same symmetric trial cap!), matching the vertical axis of RHT-2D!
- **Predicted impact**: Directly kills the `T1 s102` 29-LLM-call churn loop (`proposed_trial_fail: 18 -> ~0`), slashes RHT's remaining LLM call excess (`20.75 -> ~14–16`), and makes the vertical axis do real investigative work when cheap models under-probe.

### Option 3 — Cross-Episode Host Calibration Accumulator & Protocol Cost Accounting (Fixes Bottleneck C & D)
- **For Bottleneck C (`cal_certified = 0/480`)**: Allow the host-side `CalCertificate` verifier to accumulate **host-verified** `(channel_readings, validated_visible_decision)` pairs across episodes within the same `(family_tag, protocol_version, bridge_scope)` (still strictly rejecting zero-read, identical-signal, passive-copy, and bridge-history-copy forgeries!). Once $\ge 2$ distinct host-verified visible controls exist across episodes, the agent's calibration decoder can genuinely earn `cal_certified = True` and unlock `cal_reused` on later hidden episodes!
- **For Bottleneck D (`TX` reward/cost calibration vs model strength)**: Keep Track 2B's physics & $\kappa_{\rm phys}$ untouched, OR test whether **(i)** stronger-model direction check (`gpt-6.2-sol @ low/medium` or `gpt-6.3-astra @ low`) naturally discovers the exact passive undo-parity rule on `tx_recovery` (turning `G_tau` strongly positive!), AND **(ii)** probe-cost-aware diagonal selection / initial probe cost cap prevents `full` from locking into a `PC=2.35` heavy probe like `T1 s103`.

---

## 5. Questions for Your Deep Review (`6.3 Astra Pro @ max`)

Please review the pushed repository (`feat/hegel-rht-2d`, code verified at `269d6164f`) and the raw numbers/traces above, and provide **constructive, concrete, non-defensive guidance** on:

1. **Audit of Our 4 Forensic Diagnoses (`A–D`)**: Do our 4 root causes fully explain the `269d6164f` 480-ep results (including `T1 s102`, `TX s103`, `cal_certified=0`, and `TX G_tau < 0`), or did we miss a 5th deeper structural cause in `rht_2d/engine.py` / `rht_2d/arenas/tx_recovery.py`?
2. **Design & Trade-Offs of ≥2 Concrete Breakthrough Solutions**: Evaluate Options 1, 2, and 3 above (and propose any sharper domain-general alternative you see!). Specifically:
   - How do we make **Option 1** (`representation_refinement` multi-episode distinct-winner gate) and **Option 2** (Solver-vs-Probe blame split in 2D Markov blanket diagnosis) mathematically clean, 100% domain-agnostic (zero Track 1 / Track 2B hardcoding), and fair to `flat_strong`?
   - For **Option 3**, what is the cleanest forgery-proof design for cross-episode host `CalCertificate` accumulation so vertical calibration genuinely activates on live runs?
   - On `tx_recovery`, should we keep `U_max = 1.0` per episode as-is (expecting positive `G_tau` only when passive law learning succeeds, especially on stronger models), or is the `bridge_cost = 0.45` / `probe_cost` ratio mis-scaled relative to `U_max = 1.0`?
3. **Phase 2 Frozen Confirmation Matrix Sign-Off (`seeds 201–208`)**: Once we implement the selected architectural fix(es), pass Tier-L `Codex gpt-6.3-astra @ ultra` audit (`P0 = 0`) and dev verification (`seeds 101–104`), what exact frozen confirmation matrix on untouched **`seeds 201–208`** (tracks, arms, model tiers, same-snapshot fork metrics) is both **scientifically decisive** for a top venue AND **compute-efficient**?
4. **Standard Dual-Model Convergence Declaration**: Please close with explicit `P0 / P1 / P2` list (if any remain on `269d6164f`), `new_direction_proposed`, `disagreement_status`, `goal_achieved`, and `verdict`.
