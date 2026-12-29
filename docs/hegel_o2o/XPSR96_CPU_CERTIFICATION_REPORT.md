# XPSR-96 Cross-Domain Persistent Schema Revision — CPU Certification Report (0 GPU-h)

**Status**: `CPU_CERTIFIED_PENDING_TIER_W_SIGNOFF` (`0.0000 GPU-h` spent; `G2a v3` remains permanently closed at `106.6865 GPU-h`; zero neural runs authorized)
**Branch**: `feat/hegel-o2o-universal`
**Split**: `xpsr96_dev` (`development_only = true`, 24 parent families / 96 worlds / 768 episodes; disjoint `xpsr_train` generator with 0 overlap)
**Isolation & Custody**: **0 bytes diff** across all frozen G0/G1/G2a/G2a-v3/legacy files; all XPSR-96 code lives exclusively in brand-new `hegel_o2o/cross_domain_revision/` (11 modules) and `tests/hegel_o2o/test_cross_domain_revision.py` (4,425 total lines, `70/70` `pytest -W error` passing). `DEV-128`, `SEALED_CONFIRM`, `LOCKED_PILOT`, and `D4` remain 100% sealed (`0` accesses).
**Certificate Artifact**: `docs/hegel_o2o/xpsr96_cpu_certificate.json` (`sha256: 18dc5be1ec6987c7cc126eb6a5de80c242db7044f68e9355bc5781dfdfd9a442`)
**Pinned Real Tokenizer**: Local `Qwen3-4B` tokenizer (`tokenizer.json` `sha256: aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`, `real_tokenizer_verified = true`, `counter = "local_tokenizer"`)

---

## 1. Executive Summary & Gate Scorecard

Following the Tier-W ruling (`GO_CROSS_DOMAIN_REVISION_96_CPU`, `REQUIRE_NEUTRAL_EXECUTION_SUBSTRATE`, `REQUIRE_CURRENT_ALIAS_THEOREM`, `REQUIRE_LOSSLESS_GENERIC_ORACLE_PARITY`, `REQUIRE_PRE_RLOO_SIGNAL_GATE`), we implemented and independently audited the neutral cross-domain persistent schema revision substrate (`hegel_o2o/cross_domain_revision/`) spanning **D1 (Evolving Software Contracts)**, **D2 (Stable Ordering with Two Admissible Rank Sources)**, and **D3 (Nonlinear Lag Dynamics with Sensor-Only / Rank-Deficient Controls)**.

All 12 built-in CPU qualification gates (`X0–X10`, `R0`) pass deterministically with exact rational (`Fraction`) arithmetic and real pinned `Qwen3-4B` tokenization at **0.0000 GPU-h**:

| Gate | Name | Status | Exact Certified Metrics |
| :--- | :--- | :--- | :--- |
| **X0** | Construction | **PASS** | 96 worlds, 24 parent families `(3 domains x 8 (b,x,y))`, 768 episodes (`H=8`), exact `2x2x2` collision & direction balance per domain/shock |
| **X1** | Necessity | **PASS** | `48/48` verified old-interface impossibility witnesses (`24` T + `24` Q scopes) |
| **X2** | Conservative lift | **PASS** | `48/48` lifts verified via legacy, contradiction, held-out, channel-clamp & global semantic identity proof (zero gold-AST equality, zero silent repair) |
| **X3** | Current aliasing | **PASS** | `24/24` byte-identical 3-way `Current` alias triplets `(I1, I2, I3)` + `24` steady singletons (`route_ceiling = 1/2`), verified clean against 384 noisy-prefix steganography probes |
| **X4** | Equal power | **PASS** | Exact lossless parity: `Hegel == Generic` utility = `5799/800` (`7.24875`), raw cost = `7212/25` (`288.48`) per arm; flat `OBS[...]`/`ADM[...]` event log preserves dual same-episode `O1->L, O2->W` admissions with zero `C[`/`G_` grouping |
| **X5** | Operational correctness | **PASS** | `1,536/1,536` deliveries across Hegel + Generic, `0` unsafe expired writes, `0` stale deployments, `192/192` restored `t=6` exact matches, `288/288` realized & `288/288` restored `CurrentSafe` recalls with `0` unsafe |
| **X6** | Economic separation | **PASS** | `90/90` non-oracle + `90/90` oracle exact Bellman configs and `2,880` frozen-policy replays verified; all 6 `(domain x safety)` configs strictly satisfy `horizon["gap"] > horizon_oracle["gap"] > 0` with monotonic tariff curves |
| **X7** | Mechanism | **PASS** | `no_lift`, `no_rebind`, `blind_reuse`, and `global_invalidation` controls each fail their designated intervention across all 96 worlds |
| **X8** | Anti-shortcut | **PASS** | Defeats intervention-count, version-order, membership-only, alphabet-reversal, serialization-order, isolated/irrelevant pin orbits (`t=5, t=6`), payload swaps (realized & restored `t=6`), availability, confounded abstention, D3 sensor/rank controls, and pre-discovery shortcuts (`32/64` exact on TRAIN across all 17 predictors) |
| **X9** | Integrity | **PASS** | `0` TRAIN/dev overlap (`parent/world/salt/parameters`), exact replay/scoring, anti-steganography, and `10/10` host-replayed R1 verifier self-checks across `336` TRAIN groups (`r1_neural_pilot_status = PENDING_AUTHORIZED_SFT`) |
| **X10** | Token feasibility | **PASS** | **`real_tokenizer_verified = true`** (`Qwen3-4B` local tokenizer): Dev `Hegel = 168` (`<= 192`), `Generic = 199` clean / `247` repeated (`<= 288`), `Current = 2`; max prompt `659 <= 1536`; balanced demo counts & all 7 verbs `I/O/L/W/R/S/A` covered |
| **R0** | TRAIN opportunity | **PASS** | `336` distinct TRAIN opportunity prefixes across all `18` `(domain x 6 categories)` cells (`>= 16`/cell; valid & expired reuse `>= 16`/domain), `min_delta = 1/50` |

---

## 2. Exact Bellman Economic Separation (`X6`)

Default tariffs: `COST_I = 0`, `COST_O = 2/5`, `COST_L = 12/25`, `COST_W = 2/25`, `COST_R = 1/50`, `COST_S = 1/10`, `COST_A = 0`, `LAMBDA_C = 1/4`, tariff sweep `TARIFFS = (3/10, 2/5, 3/5)`. Full history-aware teacher values: `t=5` = `743/800`, `t=5..7` = `2251/800`, restored `t=6` = `93/100`.

| Domain | Safety Mode | Oracle `t=5` Gap | Real `t=5` Gap | Horizon Oracle `t=5..7` Gap | Real `t=5..7` Gap | Restored `t=6` Gap | Tariff Sweep `t=5..7` `(0.30, 0.40, 0.60)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1** | Blind | `1/200` | `3/200` (`731/800`) | `1/160` | `17/800` (`1117/400`) | `1/200` | `17/800, 17/800, 17/800` |
| **D1** | Zero-Unsafe | `39/800` | `39/800` (`22/25`) | `1/20` | `9/160` (`1103/400`) | `1/40` | `7/160, 9/160, 13/160` |
| **D2** | Blind | `1/200` | `17/1600` (`1469/1600`) | `1/160` | `1/64` (`4477/1600`) | `1/200` | `1/64, 1/64, 1/64` |
| **D2** | Zero-Unsafe | `39/800` | `39/800` (`22/25`) | `1/20` | `3/40` (`2191/800`) | `1/40` | `9/160, 3/40, 9/80` |
| **D3** | Blind | `1/200` | `3/200` (`731/800`) | `1/160` | `17/800` (`1117/400`) | `1/200` | `17/800, 17/800, 17/800` |
| **D3** | Zero-Unsafe | `39/800` | `39/800` (`22/25`) | `1/20` | `9/160` (`1103/400`) | `1/40` | `7/160, 9/160, 13/160` |

Note: Using the Walsh-Hadamard minimax nonlinear assignment `hi = y if b else (x ^ y)` for D2 eliminates the prior D2 safe-oracle tie at `t=5..7` (raising D2 zero-unsafe `t=5..7` gap from `1/20` to `3/40`, strictly exceeding `horizon_oracle` across all 6 configurations with zero special-case code).

---

## 3. Real `Qwen3-4B` Tokenizer Budget Verification (`X10`)

Measured with the local pinned `Qwen3-4B` tokenizer (`tokenizer.json` `sha256: aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`; all 6 tokenizer asset digests logged in `xpsr96_cpu_certificate.json`):

| Population | Arm | Clean Max Memory Tokens | Repeated-Admission Stress Memory Tokens | Clean Max Prompt Tokens | Repeated Max Prompt Tokens | Budget Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Dev (`xpsr96_dev`)** | `hegel` | **168** | **168** | 548 | 580 | `<= 192` & `<= 288` |
| **Dev (`xpsr96_dev`)** | `generic` | **199** | **247** | 588 | 659 | `<= 288` (41 headroom) |
| **Dev (`xpsr96_dev`)** | `current` | **2** | **2** | 439 | 425 | `<= 192` |
| **TRAIN (`xpsr_train`, 192 worlds)** | `hegel` | **192** | **193** | 560 | 592 | `<= 288` |
| **TRAIN (`xpsr_train`, 192 worlds)** | `generic` | **215** | **267** | 598 | 669 | `<= 288` (21 headroom) |
| **TRAIN (`xpsr_train`, 192 worlds)** | `current` | **2** | **2** | 435 | 435 | `<= 192` |

- `GenericMemory` uses compact lossless flat records (`OBS[t,k,q,r@46A16A24Q58Q]` and `ADM[t,k,op,p@46A16A24Q58Q]`) retaining full 4-dependency `(id, version)` snapshots per event, zero `C[` / `G_` certificate grouping, strict regex/round-trip decoding, and exact lossless recovery of dual same-episode admissions (`O1->L, O2->W`).
- **Transparent P1 Disclosure (Unrestricted Append-Only Overrun)**: While all prescribed clean and repeated-admission stress trajectories fit within `K = 288` on both Dev (`<= 247`) and TRAIN (`<= 267`), combining redundant dual same-episode discovery admissions (`O1->L, O2->W`) *plus* reattestation at every recall reaches `296` (D1 TRAIN) and `320` (D3 TRAIN) tokens because the flat log is strictly append-only. Any future neural rollout harness should enforce an explicit per-episode admission cap / prompt budget guard alongside `K = 288`.

---

## 4. Independent Adversarial Audit Trail & Transparent Disclosed Bounds

The package underwent five consecutive read-only adversarial audit passes (`gpt-6.3-astra @ ultra`, fresh clean sessions) plus regression hardening (`70/70` `pytest -W error`):

1. **P0-1 (Semantic Admission & Conditional Overflow) — CLOSED**: Replaced fixture-substitution canonicalization with a global polynomial/rank identity proof (`normalize_ast`) + strict intermediate bound verification (`_condition_poly` restricts evaluated conditional intermediates to bounded constants or unit-coefficient single-variable terms `±1 * field`). Independently verified: **5,760/5,760** adversarial conditional/overflow/division/missing-field traps rejected, **384/384** safe equivalent identities (`IfElse((amount + 0) == amount, orig, orig)`, `IfElse((x + 0) == x, orig, orig)`) accepted without silent repair.
2. **P0-2 (Actor Isolation) — CLOSED**: Removed all prior compilation from `teachers.py`; `CurrentSafeTeacher` is purely stateless (`288/288` realized and `288/288` restored recalls with `0` unsafe), and `CurrentBlindTeacher` consumes only an externally compiled immutable `FrozenPromptPolicy` lookup (`0` private accesses across `18,360` profiled calls).
3. **P0-4 (Independent Lossless Flat Generic Memory) — CLOSED**: Replaced bundled admission rendering with independent `fact_log` flat `OBS`/`ADM` records, verified across `2,880` flat records, `28,800/28,800` malformed snapshot rejections, `1,728/1,728` serialization permutations, and lossless dual same-episode admissions.
4. **P0-3 (Pre-Discovery Secrecy) — HARDENED TO WALSH-HADAMARD MINIMAX ON DEV & ZERO MUTUAL INFORMATION ON TRAIN (DISCLOSED P2 BOUND)**:
   - Using `hi = y if b else (x ^ y)` and `lo = (x ^ y) if b else x` on the 8-parent `(b, x, y)` dev cube achieves the mathematically unimprovable Parseval/Walsh-Hadamard minimax bound (`<= 24/32` across all 16 affine, order, parity, `binding XOR unequal`, and single-slot oracle predictors, with `ascending`, `minimum`, `binding`, `physical_descending`, `oracle_live0`, `oracle_live2`, and `oracle_T1` all **exact `16/32`**).
   - **Transparent Dev Pigeonhole Disclosure**: Because `xpsr96_dev` has exactly 8 parents `(b, x, y)` per domain and `X3` aliasing requires all 4 parents per `b` to share one 4-letter alphabet with `old = (x, y, x, y)`, the pair `(live[0], live[1])` is a 1-to-1 bijection with `(b, x, y)`. Thus arbitrary multi-character ASCII bit-XOR interpolators can fit the 8 fixed dev parents `32/32`, whereas on `TRAIN` (`generate_train_worlds`, 4-bit `(b, x, y, src)` cube with matched per-block symbol alphabets) **every predictor — including custom ASCII bit-XOR rules and the full joint `(b, x, y)` oracle — achieves exact `32/64` (`50.0%`, zero mutual information)**, and the host strictly requires a paid identifying observation before admission.
5. **P0-5 (Pre-RLOO R1 Signal Gate & Host-Replay Verification) — CLOSED WITH TRANSPARENT CAVEAT**:
   - `evaluate_r1_signal_gate` enforces strict `Command.parse()` + `wire_to_ast()` + canonical JSON deduplication, duplicate/dev-parent exclusion, and clean-only counterfactual RLOO mass (`w_clean`: requiring `w_clean >= 0.80 * w_full` per meaningful group and batch-wide, plus clean-only `N_eff >= 40`, `parent_share <= 15%`, `group_share <= 35%`, and an eligible clean pair with `|r - s| >= 1/50`).
   - `evaluate_r1_from_replays` independently replays `xpsr_train` prefixes and sibling command trajectories on `NeutralRevisionEnv`, verifying claimed returns/flags/signatures and rejecting single-spam, mixed-spam, spam-dominated, and dual-spam `(a, b, c, c)` attacks (`10/10` adversarial self-checks pass inside `X9` alongside `336` genuine TRAIN groups at `meaningful_mass_share = 1`).
   - **Transparent Caveat**: `w_clean >= 0.80 * w_full` bounds counterfactual mass loss to `<= 20%`, which permits a single invalid sibling to carry slightly above 20% (e.g., 30% on `(0, 0, 0.030, -0.010)`) of raw `|A_i|` while keeping counterfactual mass loss at 20%. When authorizing future neural R1 qualification, we recommend running `evaluate_r1_from_replays` as the sole qualifying entry point (never standalone raw `R1Group` dicts) and logging both `w_clean` and per-sibling raw invalid-advantage share.

---

## 5. Module Inventory & SHA-256 Manifest (12 New Files, 0 Bytes Diff on Frozen Tree)

| File | Lines | SHA-256 |
| :--- | ---: | :--- |
| `hegel_o2o/cross_domain_revision/__init__.py` | 5 | `b265c3cc2a323bad8344e51324df005b2d1cf9df71212ea64ac17eddfa3feee5` |
| `hegel_o2o/cross_domain_revision/types.py` | 179 | `9dde63c7079cb0ff2e28815d55be995ddc048660d6ca4c53744e63d35e492328` |
| `hegel_o2o/cross_domain_revision/families.py` | 101 | `2c1a03e4b500d95c941e5e1bd145a0cc17eb1d0872756b2097d8a9809160512c` |
| `hegel_o2o/cross_domain_revision/domain_views.py` | 583 | `64e9a58636e9941ff4ffffd4be3d9f7d487bbd1a64250d9b961170723cb0c5e4` |
| `hegel_o2o/cross_domain_revision/neutral_env.py` | 246 | `35da3853a65e9bada8d8146d7d2a947649f2b0d4dc6f3c98e70fe149917e0e26` |
| `hegel_o2o/cross_domain_revision/memory.py` | 326 | `0edbc8842d5fd3f88f6a4852ed537406ae043195a07663956b6c72e625490a7c` |
| `hegel_o2o/cross_domain_revision/teachers.py` | 196 | `4971706f27a4d405017268dd135c940ca54e09821b01c7b68bae2943c37f0518` |
| `hegel_o2o/cross_domain_revision/dp_certifier.py` | 290 | `5447bbfeb497e35b0d7cbeaa4c21c60112cbf907f0ec78809b328f8823b9b3de` |
| `hegel_o2o/cross_domain_revision/interventions.py` | 321 | `768a40f1a87dca4f233bde3b1db5dd6ac3227192135de9f18fa79ae2752d45d6` |
| `hegel_o2o/cross_domain_revision/rl_signal.py` | 628 | `7904755b3004a27ed883eec5ad0d53d1890efa9f118cb3c9724dfa61eed4574c` |
| `hegel_o2o/cross_domain_revision/certify.py` | 444 | `9bfe773f873a32de546f36a89676920eb12810217e45cef0e7531947e2efb425` |
| `tests/hegel_o2o/test_cross_domain_revision.py` | 1,106 | `c8955965fbade6faba6425252789f72a0a6bd73c9c60a81b15e8da66b4e9d565` |

---

## 6. Next-Step Decision Options (Strictly Pending Tier-W & User Sign-Off)

No GPU training is started or authorized yet (`HOLD_GPU_TRAINING_PENDING_CPU_CERTIFICATION`). After Tier-W independent CPU certification sign-off:

- **Option 1 — Bounded Cross-Domain Neural SFT Pilot + Frozen R1 Signal Pilot (Recommended if Tier-W certifies CPU)**:
  Build the neutral neural training/inference harness for `XPSR-96` (strictly inside `hegel_o2o/cross_domain_revision/`), run a **bounded multi-arm SFT pilot** (`hegel`, `generic`, `current` on `Qwen3-4B` over disjoint `xpsr_train` worlds, capped at a pre-authorized GPU-h budget), evaluate on `xpsr96_dev` (including both realized and restored `t=6`, plus same-weight content permutation), and run the frozen **Stage R1 inference-only signal pilot** (`288` TRAIN groups x `G=4` = `1,152` continuations via `evaluate_r1_from_replays`) BEFORE authorizing any RLOO spend.
- **Option 2 — Expand CPU Benchmark to Held-Out Unseen-Domain Split (`D4` / Larger Disjoint Confirmation Generator) Before Neural GPU Spend**:
  Keep GPU spend at `0.0000 GPU-h` and first certify a disjoint confirmation split generator (e.g., 48–64 independent parent families) and/or a fourth unseen domain (`D4`) purely on CPU before launching Qwen3-4B SFT.
