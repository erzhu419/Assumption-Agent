# Gate G2a Phase A Certification Report (G1 Frozen Diagnostics + G2a CPU Structural Proof)

- **Repository**: `Assumption-Agent` (branch `feat/hegel-o2o-universal`)
- **Prior Audited Option A Baseline**: `a96a1ff46257ba3d71cfec16cc6b4262110b518e` (code) -> `a61f8cb72f053311fd2b7433f56b1840f664901d` (DEV audit)
- **Phase A Audited Code Checkpoint**: `16d0735f70ec6ca0dd4f15c4037ab1f35aa2256b`
- **Custody & Integrity**:
  - `LOCKED_PILOT`: **0 runs** (untouched).
  - Unseen `D4`: **sealed** (`tests/hegel_o2o/test_d4_guard.py` 7/7 PASS; `d4_custody_stub.py` untouched).
  - `G2a SEALED_CONFIRM`: **0 runs** (enforced by `SplitCustodyError` in `hegel_o2o/g2a/generator.py`).
  - Protected files (`g1_report.py`, `g1_env.py`, `_g1_option_a.py`, `manifest.py`, `d4_custody_stub.py`, `test_d4_guard.py`) and sibling frozen tree `Hegel Machine/`: **100% byte-identical** to `a61f8cb72`.
  - Option A frozen training digests unchanged: `shared_dataset_sha256 = 3ae2f1ecd3f3476213f4331ccf10366cf211182e18e0f0ed91883176fa1b2697`, `shared_preference_sha256 = c2df9b1e32ab432384be9a8e2b1b1359572c13e613a0c50fa51355493e9bbd93`.
  - Live local test suite: **119/119** targeted Phase A tests PASS (`43` G2a + `69` G1 grammar/diag + `7` D4 guard) and **1,180+ passed, 1 skipped, 0 failed** across `tests/hegel_o2o/`.

---

## Part I — Track 1A: Unified G1 `_SyntaxMask` & Zero-Retraining `node007` Frozen `step_128` Diagnostics

### 1. Real `Qwen3-4B` Grammar Certification (`qwen_grammar_cert.json`)
The unified `_SyntaxMask` in `hegel_o2o/_g1_model.py` was hardened against sorted/unsorted `<probe>` JSON key ordering, comparison operators (`<2`, `<=3`, `<-1`), premature EOS before `done`, post-`<` markup injection (`< probe/>`, `<\xa0probe/>`), and ByteLevel split-UTF-8 whitespace empty reasoning envelopes (`<calc>\xa0</calc>`, `<calc>\u2003</calc>` via printable-ASCII `nonempty` gating).

Verified on the **pinned `Qwen3-4B` tokenizer** (`snapshot_sha256 = dadfa946b81c...`, `tokenizer_sha256 = a63080b4b30d...`) on `node007` (Slurm job `21328`, `COMPLETED 0:0`, `0` stderr):

| Check | Result |
|---|---:|
| `hegel_o2o` teacher sequences accepted | **9,728 / 9,728 (100.0%, 0 rejected)** |
| `flat_memory` teacher sequences accepted | **9,728 / 9,728 (100.0%, 0 rejected)** |
| `standard_r1` teacher sequences accepted | **9,728 / 9,728 (100.0%, 0 rejected)** |
| Synthetic cross-tokenization inclusion (3 arms x 2 tokenizers) | **58,368 / 58,368 (100.0%)** |
| Real Qwen3-4B ByteLevel adversarial checks (`split_nbsp_empty`, `split_u2003_empty`, `post_lt_nbsp_markup`, `post_lt_space_markup`) | **4 / 4 BLOCKED** |
| Premature EOS admissions before `done` (Audit #4 probe) | **0 / 198,485** |

### 2. Frozen `step_128` Adapter Diagnostics on `node007` (Slurm Job `21328`, 4x RTX 2080 Ti FP16, `batch_size=16`, Zero Retraining)
All three Option A `step_128` adapters were SHA-256-pinned before evaluation (`hegel_o2o = dad2d4f1a288...`, `standard_r1 = b595f296b016...`, `flat_memory = 0dafc0329da6...` with `flat_memory_bank = 9a28bac7dfea...`). Full reports are archived under `docs/hegel_o2o/g1_frozen_diag_reports/`.

| Run (DEV N=256, greedy) | Condition | Utility | Delivery | Coverage | Harm | Δ Utility vs Original [95% CI] | Overflows / Truncations |
|---|---|---:|---:|---:|---:|---:|---:|
| `hegel_raw` (`syntax=False`) | `original` | **0.5970** | 81.26% | 92.58% | 1.17% | — | 0 / 0 |
| `hegel_raw` (`syntax=False`) | `masked_p` (uniform `p=_____`) | 0.4988 | 70.40% | 81.64% | 1.95% | **-0.0982 [-0.1413, -0.0573]** | 0 / 0 |
| `hegel_raw` (`syntax=False`) | `shuffled_p` (0 self-loops, multiset=1.0) | 0.5794 | 79.43% | 91.02% | 1.56% | **-0.0176 [-0.0351, -0.0027]** | 0 / 0 |
| `hegel_raw` (`syntax=False`) | `accepted_receipt` (untrained cue) | 0.4264 | 66.72% | 76.17% | 0.39% | -0.1706 [-0.2285, -0.1217] | 0 / 0 |
| `hegel_syntax_v2` (`syntax=True`) | `original` | **0.5970** | 81.26% | 92.58% | 1.17% | **+0.0103 vs Option A published syntax-only (`0.5867`); exact parity with `hegel_raw`** | 0 / 0 |
| `hegel_syntax_v2` (`syntax=True`) | `accepted_receipt` (untrained cue) | 0.4210 | 66.72% | 76.17% | 0.39% | -0.1760 [-0.2339, -0.1267] | 0 / 0 |
| `stdr1_raw` (`syntax=False`) | `original` | **0.6047** | 82.93% | 94.92% | 0.78% | — | 0 / 0 |
| `stdr1_raw` (`syntax=False`) | `accepted_receipt` (untrained cue) | 0.4720 | 69.79% | 80.86% | 2.73% | -0.1327 [-0.1749, -0.0916] | 0 / 0 |
| `flat_raw` (`syntax=False`) | `original` | **0.5860** | 78.50% | 84.77% | 0.78% | — | 0 / 0 |
| `flat_raw` (`syntax=False`) | `accepted_receipt` (untrained cue) | 0.5559 | 75.03% | 81.25% | 0.78% | -0.0302 [-0.0503, -0.0122] | 0 / 0 |

#### Binding-Demand Continuation Decomposition (`B = 1/5`, 45 pairs / 90 orientations)
| Arm | `original` 1st-Probe Optimal | `original` Extra Probe at `spendable=0` | `original` Complete Crossover Pairs | `reserve_cue` Complete Crossover Pairs |
|---|---:|---:|---:|---:|
| `hegel_raw` / `hegel_syntax_v2` | **89 / 90** (44/45 pairs) | 61 / 90 | 7 / 45 | 1 / 45 (`extra_probe=82/90`) |
| `stdr1_raw` | **89 / 90** (44/45 pairs) | 55 / 90 | 9 / 45 | 1 / 45 (`extra_probe=82/90`) |
| `flat_raw` | **88 / 90** (43/45 pairs) | 21 / 90 | 28 / 45 | 20 / 45 (`extra_probe=30/90`) |

#### Three Key Empirical Takeaways from Track 1A
1. **Grammar-constraint parity restored**: Replacing the legacy `_SyntaxMask` brought frozen `hegel_o2o` syntax-constrained DEV utility to **`0.5970`** (improving over Option A's published legacy syntax-only score `0.5867` by `+0.0103` and achieving exact 4-decimal parity with unconstrained `hegel_raw = 0.5970`, while fixing the `37.39%` sorted-key `<probe>` and `rank<2` teacher rejections) with **zero retraining**.
2. **Direct neural proof of G1 star degeneracy vs multi-hop parent-field sensitivity**: Under constrained multiset-preserving `shuffled_p` (`0` self-loops, `27.96%` of `5,126` visible frontier edges changed; `492/867` frontiers are unchangeable pure stars, `720/867` star-degenerate):
   - On **D1** and **D2** (pure star frontiers), `shuffled_p` changed utility by **`0.0000`** on every regime (`D1: 0.6951 -> 0.6951`, `D2: 0.6385 -> 0.6385`), and `masked_p` slightly *improved* D2 (`0.6385 -> 0.6668`).
   - On **D3** (the only non-star multi-hop domain in G1), `shuffled_p` caused a clear drop (`D3: 0.4569 -> 0.4040`, driven by `D3/sensor_shift: -0.1930`, `D3/stationary: -0.0667`, `D3/mechanism: -0.0541`), and `masked_p` dropped `D3/sensor_shift` by `-0.2643`.
   - **Caveat & Implication**: Because `shuffled_p` forbids self-loops but permits longer directed cycles (`66/85` initial D3 pages contain cycles vs `0/85` originals), the D3 drop reflects genuine neural sensitivity to parent-field corruption (potentially including cyclic-graph inconsistency). Clean semantic topology testing is therefore carried out via G2a's valid acyclic Dependency-Swapped Twins, confirming empirically why single-episode star-dominated G1 (`stdr1 0.6047 > hegel 0.5970 > flat 0.5860`) must give way to **Gate G2a**.
3. **Post-hoc zero-shot prompt cues fail on frozen adapters**: Appending untrained `accepted_receipt` or `reserve_cue` lines caused OOD degradation across all 3 frozen adapters (`-0.0302` to `-0.1760`; crossover drops across all arms). Versioned receipts and explicit `spendable` reserve accounting must therefore be **native environment prompt fields from step 0** of Phase B G2a training (already native in `NeutralPersistentEnv.Reply`).

---

## Part II — Track 1B: Hardened Gate G2a Persistent Multi-Episode World & CPU Structural Proof

Built under `hegel_o2o/g2a/` per `docs/hegel_o2o/G2A_PERSISTENT_ARCHITECTURE_SPEC.md`, implementing the 3-layer separation:
- **Layer 1 (`env.py`, `types.py`)**: 100% neutral execution, identical action space & executable tariffs across all arms (`INSPECT=1/25 [0.04]`, `PROBE=2/25 [0.08]`, `synthetic_evaluate=2/25 [0.08]`, `PATCH+VERIFY=4/25+1/25 [0.20]`, `LIFT+VERIFY=11/25+1/25 [0.48]`, `REBIND=1/50 [0.02]`, `SUBMIT=1/10 [0.10]`, `ABSTAIN=2/25 [0.08]`, `INTERVENTION=1/4 [0.25]`), behavioral-equivalence polynomial DSL verification (degree <= 3 across 4 separating points — zero AST-name bias), strict separation of `store="installed"` (used by `evaluate()`, never peeks at hidden `"live"` drift) vs `store="deploy"` (used only in `_score()` for held-out physical execution), and paid synthetic off-query `evaluate()` (`2/25`).
- **Layer 2 (`generator.py`)**: Randomized 32–44 node, 3–5 hop AND/OR persistent DAGs (`H = 8` episodes/world, 64 worlds / 54 parent clusters per block):
  - `role_reconstruction_rate = 15/64` (`<= 0.35`, leak-free).
  - 8 certified Dependency-Swapped Twin pairs (`blind regret = 2/5`, `Hegel regret = 0`, exact 100% pre-shift public parity).
  - 12 balanced OR preservation worlds (`4` rebind C0->C1, `4` rebind C1->C0, `4` keep C0; symmetric `(1,1)` AND-client wiring eliminating parent-overlap leakage).
  - 16 recurring amortized lift-vs-patch worlds including 8 balanced second shocks (`4` localized one-setting exceptions + `4` persistent global reversals, matched first-shift timing histograms verified against effective non-nominal overrides).
  - Uniform `sample-*` + `witness-*` probe menus across all 5 non-clamped motifs (0 motif menu leakage).
  - 2 clamped D3 observational-equivalence pairs (1 solvable via paid intervention, 1 unidentifiable requiring evidence-backed abstention).
- **Layer 3 (`architectures.py`, `policies.py`, `benchmark.py`)**: Competing persistent epistemic architectures evaluated over 2,000 stratified parent-cluster bootstrap draws (seed 0).

### Official CPU Structural Discrimination Results (`docs/hegel_o2o/g2a_cpu_reports/g2a_cpu_benchmark_report.md`)

**Both DEV Block 0 (Worlds 1–64) and DEV Block 1 (Worlds 65–128) pass 10/10 acceptance gates with `official_signoff = True`.**

| Architecture | DEV Block 0 Task B | DEV Block 1 Task B | Block 0 Gain (Hegel − Arm) [95% CI] | Block 0 Anti-Transfer | Block 0 OR Pres. |
|---|---:|---:|---:|---:|---:|
| **`hegel_o2o`** | **7.2623** | **7.2654** | — | **7.1362** | **1.0000** |
| `neutral_oracle` | 7.2623 | 7.2654 | 0.0000 (exact 1,024/1,024 parity) | 7.1362 | 1.0000 |
| `graph_cache_reactive_lift` (opt.) | 7.2232 | 7.2254 | **+0.0391 [+0.0080, +0.0695]** | 6.8188 | 1.0000 |
| `graph_cache_patch_on_lift` (opt.) | 7.1690 | 7.1513 | **+0.0933 [+0.0341, +0.1720]** | 6.3850 | 1.0000 |
| `graph_cache_reactive_lift_unoptimized` | 7.1426 | 7.1423 | **+0.1197 [+0.0870, +0.1509]** | 6.8188 | 1.0000 |
| `graph_cache_naive_lift` | 7.0204 | 6.9838 | **+0.2419 [+0.1386, +0.3758]** | 5.4312 | 1.0000 |
| `naive_blanket_invalidation` | 6.9120 | 6.9151 | **+0.3503 [+0.1654, +0.5256]** | 7.1362 | 0.3333 |
| `parent_overlap_or` | 6.9120 | 6.9151 | **+0.3503 [+0.1654, +0.5256]** | 7.1362 | 0.3333 |
| `blind_clause_1` | 6.9009 | 6.9627 | **+0.3613 [+0.1761, +0.5272]** | 7.1362 | 0.3333 |
| `public_value_matcher` | 6.4363 | 6.3799 | **+0.8259 [+0.6229, +1.0207]** | 6.5362 | 0.3333 |
| `topology_blind` | 6.3760 | — | **+0.8862 [+0.6786, +1.0785]** | 6.4512 | 0.3333 |
| `flat_rl` (`top_k=4`; `k8=6.78, k16=7.17`) | 5.8120 | 5.8425 | **+1.4503 [+1.1302, +1.7645]** | 4.5775 | 1.0000 |
| `graph_cache_patch` / `local_patch_only` | 5.2298 | — | **+2.0324 [+1.5786, +2.4898]** | 4.6638 | 1.0000 |
| `r1_tool` / `episode_reset` | 4.8096 | 4.8059 | **+2.4527 [+2.0399, +2.8552]** | 4.6900 | 1.0000 |

- **Additional Out-of-Sample Adversarial Controls Verified by Tier-1 Codex Audits #4–#5**:
  - TRAIN-fitted zero-inspection public-value actor: `6.3963` (Block 0, Hegel gain `+0.7866 [+0.5773, +0.9884]`) / `6.4230` (Block 1, Hegel gain `+0.7605 [+0.5198, +1.0109]`).
  - `blind_clause_0` and `always_toggle` OR controls: strictly beaten on both blocks (`+0.1654` to `+0.2240` overall, strictly positive 95% CIs).
  - Stationary negative control (`4` worlds): exact tie (`7.3300`) across Hegel, oracle, all lift/patch caches, and OR controls (`0` spurious lift overhead).

### Summary of 5 Independent Tier-1 Codex (`gpt-6.3-astra @ ultra`) Read-Only Audits & Transparent Caveats
Five adversarial read-only audits (`workflow/06_g2a_phase_a/{03,06,08,10,12}_*_report.md`) verified `219,835` neutral actions, `16,384` episode scores, exact byte-for-byte report reproduction, and closed every protocol/environment/grammar flaw (free intermediate eval, auto-OR, EOS mask, ByteLevel split-UTF-8 whitespace, OR live-monitor `"live"` oracle leak, asymmetric AND-client wiring, motif-specific `witness-*` menu leakage, nominal no-op override certification). Two architectural caveats are disclosed transparently rather than hidden:
1. **CPU Commissioning-Cost vs Epistemic-Discipline Boundary (Audit #5)**: Audit #5 showed that a reactive cache using motif-specific lazy commissioning on 5-obligation worlds (`short_client`) saves `~317` commissioning `inspect_dep` calls (`7.3102 / 7.3135`) while still losing on `anti_transfer` (`492/496` vs `496/496` solvable accuracy). Crucially, Audit #5 independently verified that under **matched lazy commissioning**, `Optimized Hegel (7.3502 / 7.3541)` strictly beats `Optimized reactive cache (7.3102 / 7.3135)` by **`+0.0400 [+0.0080, +0.0717]`** (Block 0) and **`+0.0406 [+0.0083, +0.0730]`** (Block 1). Rather than hardcoding increasingly brittle motif-specific commissioning hacks into CPU reference actors, we lock the clean CPU structural baseline here and delegate learned inspection/monitoring efficiency to Phase B neural RL under identical neutral tariffs.
2. **Post-Repair Monitor Diffing (Audit #4)**: After paying legitimately to inspect and repair a drifted sensor, a blanket-invalidation actor can call `evaluate(or_monitor)` before and after the repair to detect which monitor's installed prediction changed and toggle it without computing explicit ATMS grounded support. Thus CPU OR preservation cleanly separates Hegel from blind/overlap/non-rebind controls; Phase B neural RL tests whether persistent ATMS support tracking yields cleaner learned multi-episode policies under token and turn budgets.

---

## Part III — Phase B Proposal: Neural G2a Training on `node007` (4x RTX 2080 Ti FP16)

Pending Tier-W sign-off, Phase B trains `Qwen3-4B-Instruct` (4-bit NF4 base + FP16 LoRA adapters, matching our verified Option A memory/compute envelope on `node007`) directly on `hegel_o2o/g2a/` (`split="train"` -> `split="dev"` 64 worlds; `LOCKED_PILOT`, `G2a SEALED_CONFIRM`, and unseen `D4` remain 100% sealed):

1. **Neutral Neural Action Protocol (`g2a_v1`, under unified `_SyntaxMask`)**:
   - Every turn prompt natively exposes: `episode t/8`, `query x`, `remaining`, `submit_cost`, **`spendable`**, public `obligations`, `probes`, and **`recent accepted receipts`** (eliminating Track 1A's OOD cue failure from step 0).
   - Identical neutral JSON/XML wire actions across ALL neural arms (`inspect_dep`, `observe`, `evaluate`, `read`, `write[local_patch|schema_lift]`, `rebind`, `submit`, `abstain`) plus arm-specific persistent external memory blocks (`HegelTree` summary vs `FlatBank(k=4)` retrieval vs `DependencyIndex` cache vs episodic `R1` scratchpad).
2. **Matched 4-Arm Neural Comparison + Controls (Equal Data, Equal Optimizer, Equal Token/Turn Caps)**:
   - **`hegel_o2o`**: Persistent `HegelTree` (ATMS grounded support + scoped `Aufhebung` lift/exception + quarantine/rebind views).
   - **`graph_cache_reactive`**: Persistent `DependencyIndex` (full DAG topology cache, no scoped exception / ATMS lift discipline) — directly isolating graph caching vs Hegel's epistemic discipline in neural RL!
   - **`flat_rl`**: Persistent `FlatBank(k=4)` key-value retrieval memory (same neutral tools, no graph index).
   - **`r1_tool`**: Episodic chain-of-thought + neutral tools (no cross-episode structured store).
   - **Matched Shared Trajectory Curriculum (SFT -> RLOO)**: Shared teacher decision bank built from neutral `hegel_o2o` / `neutral_oracle` trajectories on `G2a TRAIN` rendered per arm's native memory view (plus balanced contrastive preference pairs on twin disambiguation, localized exception vs global reversal, and OR rebind), followed by matched RLOO on `G2a TRAIN` Task B net utility.
   - **2x2 Representation-vs-Policy Crossover on DEV**: Cross-evaluate trained `hegel_o2o` and `flat_rl` / `graph_cache_reactive` weights on swapped memory views + frozen zero-shot controls to isolate policy learning from representation scaffolding.
3. **Compute Gate (Zero Waste)**:
   - **Step B0 (15-min Canary)**: 4-GPU FP16 throughput, VRAM, prompt-token-length (`0` overflows), and sampling-replay logprob parity canary on `node007` BEFORE full training.
   - **Step B1 (Matched Training & DEV-64 Audit)**: Full matched SFT + RLOO across the 4 neural arms on `G2a TRAIN` -> blind DEV-64 evaluation (both DEV Block 0 and DEV Block 1 for out-of-block robustness!).
   - **Step B2 (Hold Gate)**: Only after G2a DEV passes all neural discrimination gates and clears Tier-1 Codex + Tier-W audit do we request explicit user authorization to unseal `G2a SEALED_CONFIRM` or unseen `D4`.
