# Gate G2a Phase B — Frozen Neural Protocol, Training & Evaluation Specification (`g2a_v1`)

- **Authorization**: Tier-W `6.3 Astra Pro` (max) ruling `GO_PHASE_B_G2A_NEURAL · HOLD_LOCKED_PILOT · HOLD_SEALED_CONFIRM · HOLD_D4` on pushed Phase A baseline `d2a8fa391` -> `7bda7bace` (user-approved).
- **Primary Scientific Question**: Can persistent epistemic organization (`HegelTree`: versioned support clauses, grounded/quarantined sets, corroborating off-query witnesses, scoped exceptions, preserved generalizations) enable a 4B LLM (`Qwen3-4B-Instruct-2507` NF4 + FP16 LoRA) to learn more reliable, economical, and transferable multi-episode revision policies than equally capable rivals operating through conventional memory architectures under identical neutral tariffs and supervision budgets?
- **Custody Seals (Strict, Unchanged)**:
  - `LOCKED_PILOT` (`0` runs), `G2a SEALED_CONFIRM` (`0` runs), and unseen `D4` (`test_d4_guard.py` 7/7 PASS) remain **100% sealed** through Phase B DEV evaluation.
  - Zero edits to protected G1 files (`g1_report.py`, `g1_env.py`, `_g1_option_a.py`, `manifest.py`, `d4_custody_stub.py`, `test_d4_guard.py`, `Hegel Machine/`) and zero edits to certified Phase A CPU modules (`hegel_o2o/g2a/{types,env,generator,architectures,policies,benchmark}.py`).

---

## 1. Compact Neutral Neural Protocol (`g2a_v1`)

### 1.1 Prompt Budget & Executable Tariffs (P0-01)
- **Token envelope**: max **1,152 prompt tokens** + max **384 generated tokens** = **1,536 total tokens** (typical prompt `350–600` tokens, typical action `8–24` tokens).
- **Hard episode limits**: max **32 primitive environment calls** and max **24 model decisions** per episode, plus a separately logged repeated-action guard (`max_consecutive_repeats = 3`). Zero truncations on all valid teacher demonstrations.
- **Executable tariffs** (generated directly from `hegel_o2o/g2a/types.py`, displayed in integer hundredths):
  - `I=4` (`INSPECT = 1/25`), `O=8` (`PROBE = 2/25`), `X=8` (synthetic off-query `evaluate = 2/25`), `P=20` (`PATCH + VERIFY = 4/25 + 1/25`), `L=48` (`LIFT + VERIFY = 11/25 + 1/25`), `R=2` (`REBIND = 1/50`), `S=10` (`SUBMIT = 1/10`), `A=8` (`ABSTAIN = 2/25`), D3 release `=25` (`INTERVENTION = 1/4`).

### 1.2 Common Public Serialization
Every prompt exposes ONLY legal public state from `Reply` + current episode history (NEVER motif, hidden shift date, world ID, pair ID, orientation, truth execution, future obligations, or latent scope):
- Header: `t=<t+1>/8 x=<query> single=<0|1>` (plus `clamp=<ell>` when clamped).
- Budget line: `B=<rem_c> sub=<sub_c> free=<spend_c> abst=<abst_c>` (both submission reserve and abstention affordability visible).
- Tariff line (auto-rendered from `types.py`): `P I4 O8 X8 P20 L48 R2 S10 A8`.
- Obligations `D <nid>:<weight> ...`, public visible nodes `N <nid>:<scale>,<offset> ...`, public probe menu `Q <idx>=<nid>@<q>[*<cost_c>] ...` (in deterministic public index order `0..k-1`).
- Current-episode evidence `E ...` & recent accepted receipts `V ...` (public host receipts + current-episode reads/observations/evaluations).

### 1.3 Four Fair Neural Arms & Memory Renderers (P0-04)
All four arms share the exact same action grammar, tariffs, verifier, prompt ceiling (`1,152`), and persistent memory token budget (`<= 288` tokens). **ZERO decision-leakage tokens** (`recommended=*`, `global_reversal=*`, `best_clause=*`) are ever emitted.

| Arm | Block Header | Persistent Memory Semantics |
|---|---|---|
| `hegel_o2o` | `M H` | Persistent versioned support clauses, active clause `a=<idx>`, active programs `L(a,b)` / `P(...)`, corroborating off-query witness settings `W[...]`, scoped exception records, grounded `G[...]` and quarantined `Q[...]` sets. |
| `graph_cache` | `M G` | Persistent paid DAG edges, active clause `a=<idx>`, ordinary version records, grounded `G[...]` and quarantined `Q[...]` sets. **Full paid scope-witness access (no artificial CPU witness ban!).** |
| `flat_rl` | `M F` | **Token-matched adaptive key-value retrieval up to `k=16` records** (exact-ID retrieval for already-purchased records relevant to current obligations/probes + recency tie-breaking, filling up to the exact `288`-token ceiling; **no** automatic DAG traversal or support propagation). |
| `r1_tool` | `M R` | Current-episode scratchpad and paid observations only (no private cross-episode store; retains full legitimate access to public environmental version `read` / `["V", ...]` receipts, explicitly instrumented). |

### 1.4 Compact JSON-Array Action Dialect & Macro Guard (P0-02, P0-05)
Every model turn emits a single compact JSON array validated incrementally by `_G2aSyntaxMask` (exact token-level FSM blocking malformed syntax and premature EOS before closing `]`):
- `["I", <id>, ...]` — 1 to 6 explicit integer node IDs (`nXX` -> `XX`), expanded to individual billed `inspect_dep` actions.
- `["O", <probe_idx>]` — `observe` public probe index `<probe_idx>`.
- `["E", <id>]` — free current-query `evaluate`; `["E", <id>, "<q>"]` — paid synthetic off-query `evaluate`.
- `["V", <id>, ...]` — 1 to 8 explicit integer node IDs, expanded to individual `read` actions.
- `["P", <id>, "<val>"]` — `write(..., mode="local_patch", program_spec=F(val), scope=current_point)`.
- `["L", <id>, "<a>", "<b>"]` — affine shorthand compiled via `affine(F(a), F(b))` into exact AST and verified by `NeutralPersistentEnv`; OR `["L", <id>, <poly_expr>]` for full degree `<= 3` polynomial DSL.
- `["R", <id>, <clause_idx>]` — `rebind` OR node `<id>` to clause `<clause_idx>`.
- `["S"]` — **common neutral submission macro**: calls `evaluate(ob.node_id, ep.query)` for every public obligation, then `submit(answers)`; OR `["S", {"<id>": "<val>", ...}]` for explicit complete literal delivery (incomplete delivery dicts are **rejected at the protocol boundary**!).
- `["A"]` — `abstain`.

Macro expansion NEVER discovers unselected ancestors, never selects clauses, never buys probes/witnesses, never infers repair coefficients, and never touches hidden deployment state.

---

## 2. Offline TRAIN World Bank & Arm-Observable Teachers (P0-03)

- **TRAIN Worlds**: `512` worlds (`8` balanced generator blocks `block=0..7`, `432` parent clusters: `96` reconvergent, `96` OR, `128` amortized lift [32 localized + 32 global second shocks], `128` twins, `32` D3 clamped, `32` stationary).
- **Disjoint TRAIN Diagnostic Block**: `block=8` (`64` worlds) for implementation debugging & checkpoint monitoring; official `DEV Block 0` (`block=0`) and `DEV Block 1` (`block=1`) remain untouched until frozen final evaluation.
- **Arm-Observable Teachers (Zero Conflicting Supervision)**:
  - Each arm generates its own teacher trajectories strictly through its own `G2aNeuralSession` + native memory block + legal public actions:
    - `hegel_o2o` & `graph_cache`: full continuation-optimal public policy (accounting for total downstream monitoring + deployment cost, not just repair-fee inequality `2*0.20 < 0.48`, and using paid scope witnesses for localized vs global second shocks!).
    - `flat_rl`: operates strictly through `StrongFlatBank(k=16)` (re-inspecting evicted nodes when missing from recalled memory).
    - `r1_tool`: operates strictly through episodic `M R` (legitimate per-episode tracing or paid environmental version-marker recovery on twin worlds — NEVER peeking at hidden orientation!).
  - **Mandatory Serialized-Prefix Consistency Audit (`verify_prefix_consistency`)**: Every arm's SFT dataset MUST pass 0 conflicting action labels on identical rendered prompt prefixes!
- **Decision-Balanced SFT Bank**: Exactly **2,048 rows/arm** across 6 categories:
  1. Commissioning, dependency tracing & twin disambiguation: `448`
  2. Evidence acquisition & stopping: `320`
  3. First diagnosis & program construction: `320`
  4. Localized exception vs persistent global reversal: `384`
  5. OR preservation & selective rebind: `288`
  6. Terminal delivery, reserve & D3 abstention: `288`
- **2×2 Crossover Anti-OOD Exposure**: For `hegel_o2o` and `graph_cache` ONLY, `10%` of public-information-compatible SFT rows (205 rows) are rendered with the alternate view (`M G` for Hegel, `M H` for Graph) while `90%` stay native, preventing OOD prompt shock during `2×2` evaluation.
- **Design-B Preference Bank**: Exactly **128 pairs/arm** (`32` localized exception, `32` global reversal, `24` OR rebind vs blanket, `16` twin evidence vs blind repair, `16` continuation-optimal lift vs patch, `8` D3 abstention/reserve).

---

## 3. Compact 4-Arm Training Recipe & World-Aware RLOO (P0-06, P0-07)

- **Backbone & Init**: Pinned `Qwen3-4B-Instruct-2507` NF4 + FP16 LoRA (`r=16, alpha=32, dropout=0`), identical fresh base init across all 4 arms (do NOT initialize from different G1 RL adapters).
- **Stage 1 — Compact SFT + Design-B** (~6 GPU-hours / ~1h30m wall on 4× RTX 2080 Ti):
  - `64` updates, `eff_batch = 32` (`1` epoch over `2,048` rows), `lr = 1e-4`, `4` warmup updates, cosine schedule, grad clip `1.0`, FP16 + synchronized `GradScaler`, Design-B weight `0.25`, `beta_dpo = 0.1`.
- **Stage 2 — World-Aware RLOO** (~12 GPU-hours / ~3h wall on 4× RTX 2080 Ti):
  - `16` updates/arm × `4` groups/update × `4` isolated siblings/group = `64` groups/arm:
    - **`16` full `H=8` persistent world groups** (complete cross-episode neural rollouts).
    - **`48` critical decision-prefix groups** (cloned from exact paid env + native memory state, sampled neutrally to end of current episode, then completed over remaining episodes `t+1..7` by a fixed public continuation policy; logged distinctly from full-world groups).
  - **Credit Assignment ($\gamma = 1$, ZERO artificial reward shaping)**:
    - External episode utility $J_t^B = A_t^{\mathrm{held}} - \frac{1}{4}C_t - \frac{1}{4}S_t - \frac{1}{4}D_t$, remaining return $G_i(t) = \sum_{u=t}^7 J_{i,u}^B$.
    - Leave-one-out sibling advantage $A_i(t) = G_i(t) - \frac{1}{G-1}\sum_{j\neq i} G_j(t)$ (episode-aligned independent baselines on full-world groups).
    - Detached reverse-cumulative KL suffix extending across episode boundaries whenever persistent state changes (`kl_coef = 0.01`, `lr = 5e-6`, fixed length norm `384`, `5%` normalized SFT anchor on critical TRAIN decisions, frozen arm-specific SFT reference).
    - **Grammar-Conditioned Logprob Parity**: Sampled-policy, replay-policy, and frozen-reference logprobs ALL computed under the exact same `_G2aSyntaxMask`-masked softmax distribution!
  - Checkpoints saved at steps `0` (SFT), `8`, `16`.

---

## 4. B0 15-Minute Canary Gate (P0-08 — Mandatory Before Production Launch)

| Check | Criterion |
|---|---|
| Real `Qwen3-4B` teacher inclusion across all 4 arms | **100%** (0 rejected) |
| Valid teacher prompt overflow & truncation | **0** |
| Budget, version & grammar-masked logprob replay mismatches | **0** (`max_abs_diff < 1e-2` FP16) |
| Cross-sibling memory / env leakage | **0** |
| Peak NVML VRAM per RTX 2080 Ti | **<= 9.50 GiB/card** |
| Synchronized FP16 overflow recovery & checkpoint/next-step parity | **PASS** |
| Aggregate RLOO throughput | **>= 0.261 sampled eps/s** (or scale down to 8 RLOO updates / 32 groups if slower) |
| Aggregate DEV eval throughput | **>= 0.569 eps/s** |

---

## 5. Frozen Neural DEV-128 Acceptance Criteria (DEV Block 0 + Block 1, Gates B1–B4)

Evaluated once on frozen checkpoints across **DEV Block 0 (64 worlds) + DEV Block 1 (64 worlds)** (`128` worlds / `108` parent clusters, `10,000` stratified paired bootstrap draws, seed 0), covering all 4 primary arms (`hegel_o2o`, `graph_cache`, `flat_rl`, `r1_tool`) + `2×2` Hegel↔Graph crossover (`J_HH, J_HG, J_GH, J_GG`) + SFT-vs-RLOO internalization check:

- **Gate B1 (Engineering & Comparator Validity)**: All 4,096 primary episodes complete; `0` scorer/budget/custody/replay mismatches; `0` teacher exclusions/overflows; `>= 99%` syntactically valid commands/arm; `>= 95%` valid terminal completion/arm; all rival teachers pass prefix consistency; `0` incomplete literal submissions accepted.
- **Gate B2 (Absolute Neural Competence — each DEV block separately for Hegel)**: Mean Task B `>= 6.60`, Mean Task A `>= 6.40`, solvable held-out `>= 90%`, solvable delivery `>= 90%`, stale `<= 2%`, stationary Task B `>= 7.00`, execution failures `<= 2%`.
- **Gate B3 (Mechanism Capability — each block)**: Twins `>= 7/8` pairs (mean regret `<= 0.10`), OR preservation `>= 11/12` (`>= 3/4` per assignment), localized exceptions `>= 3/4`, global reversals `>= 3/4`, combined second shocks `>= 7/8`, D3 solvable `2/2`, D3 unidentifiable `2/2` evidence-backed abstention (`0` unsupported off-clamp), verified reuse `>= 0.20`, stationary spurious lifts `= 0`.
- **Gate B4 (Architectural Discrimination — pooled 128 worlds / 108 clusters, 10,000 draws)**:
  - `Hegel - strong Flat(k<=16)`: positive point estimate on BOTH blocks, pooled 95% LCB `> 0`.
  - `Hegel - R1`: positive point estimate on BOTH blocks, pooled 95% LCB `> 0`.
  - `Hegel - adaptive Graph`: pooled 95% LCB `> -0.08` (noninferiority -> `GO_REQUEST_SEALED_CONFIRM_BOUNDED_THESIS`), OR pooled 95% LCB `> 0` + positive anti-transfer / representation interaction (`\Delta_M`, `\Delta_\theta`, `\Delta_{int}`) -> **`GO_REQUEST_SEALED_CONFIRM_FULL_THESIS`**.
  - Positive pooled LCB vs episode-reset, scope-blind, and blanket-invalidation controls; no material stationary excess cost.
