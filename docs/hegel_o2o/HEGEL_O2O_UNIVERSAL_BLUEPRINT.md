# Universal Hegel Machine (`Hegel-O2O`): Learning When Knowledge Must Change via Offline-to-Online Verified Assumption Revision (Route A Blueprint v1.1)

> **Document Status**: Locked Pre-Execution Architecture & Experimental Blueprint (**v1.1** — Upgraded post Tier-2 `6.3 Astra Pro` Max review `batch_001_blueprint_v1_review` + 14/14 verified exact design oracles `Hegel_O2O_G0_Oracles.py`)  
> **Working Title**: *Learning When Knowledge Must Change: Offline-to-Online Universal Hegel Machine via Verified Assumption Revision*  
> **Target Publication Positioning**: Paradigm-level ML / AI-for-Science Flagship (NeurIPS / ICML / Nature Machine Intelligence / Science-track progression)  
> **Language & Model Floor Policy**: All downstream implementation, audits, and reviews in English; zero `gpt-6.2-astra` / `6.2 Astra` usage anywhere; Scheme A (`Neon Harness + Codex gpt-6.3-astra @ ultra` + `scheduler` cluster dispatch).

---

## 1. Repository Provenance, Frozen Siblings & Reusable Assets (Anchor 1)

- **GitHub Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/hegel-o2o-universal` (branched cleanly from `feat/hegel-2d-hybrid @ 60ccfe5b4ed5f7c991e60fafd3db139d23230287`; Blueprint v1.0 SHA `b7811e479f26c9446d3ac3f75344ac0839941909`)
- **Strict Sibling Isolation (`0` bytes diff enforced across all prior branches & papers)**:
  1. **Frozen V1 Paper (`exp/hegel-u4-perf-t2400 @ b65fbfdc6`)**: Passive horizontal Living Theory Graph monograph (`Hegel Machine/paper/hegel_u4_arxiv/`).
  2. **Frozen Unified 2D Paper 1 (`feat/hegel-2d-hybrid @ 60ccfe5b4`, experimental freeze `9dd4abbd9`)**: 61-page Tier-S arXiv / JMLR–JAIR monograph (`Hegel Machine/paper/hegel_unified_2d/main.pdf`, SHA-256 `0a565f0a...`) unifying Horizontal Theory Sublation (`m11_*`) and Vertical Contract Maintenance (`m13_*`) with **frozen LLM weights** across symbolic physics & linear sensor calibration benchmarks.
  3. **Archived Negative-Result Branch (`feat/hegel-rht-2d @ bba0193a9` / `feat/hegel-rht-2d-v3-c1 @ ffcf74e79`)**: From-scratch 2D Recursive Hegel Tree (`rht_2d/`) on synthetic protocol/transaction environments; 3,520-episode blind confirmation passed `0` pre-registered claims against strong flat retrieval (`flat_strong`); V3-C1/C1b ON/OFF reuse gates returned `NO-GO`. Permanently archived as negative-result memory.
  4. **Active Parallel Frozen-LLM Sibling Branches (DO NOT MODIFY — Strictly Non-Overlapping)**:
     - `feat/hegel-2d-bprr` (`67bc52bc2`): Frozen-LLM Lean `v4.15.0` / Mathlib coupled-theorem maintenance (`m14_*`).
     - `feat/hegel-dq-science` (`a600f0f02`) & `feat/hegel-trackb-prospective` (`8630f69e7`): Frozen-controller active physical-lab experimentation (PyBaMM / ETH Causal Chamber).
     - `feat/hegel-dual-rsi` (`acb12c1f4`): Frozen-LLM three-store (`T+_cert / T-_C0 / S-_stat`) asymmetric transport policy search across Arena A + Arena B.
- **Why `Hegel-O2O` (`feat/hegel-o2o-universal`) Is Fundamentally Distinct from Every Sibling Branch**:
  - Every prior branch freezes LLM weights and operates within narrow domain-specific carriers.
  - **`Hegel-O2O` (Route A)** co-designs a domain-agnostic **ATMS Support-Aware Offline-to-Online Hegel Tree** with **Model-Weight Internalization** (Dialectical SFT + Design B Counterfactual-Fork Supervision + Design A Constrained RLOO RLVR), training a compact reasoning model to solve **decision-relevant active revision** ($\bigcap_{w\in\mathcal{B}(h)} F_w(h,b)\neq\varnothing$) across heterogeneous executable domains and strictly sealed unseen domains.
- **Reusable Core Conceptual Primitives & New Module Isolation**:
  - Draws conceptually from `m11_revision_blanket.py`, `m11_theory_state.py`, `m11_contracts.py`, `m13_contracts.py`, `m13_credit.py`, but all new production code lives strictly under `hegel_o2o/` and `tests/hegel_o2o/` with `0` bytes modified inside `Hegel Machine/`.

---

## 2. Original Conception, Evolution Arc & Sharpened Scientific Thesis (Anchor 2)

Recovered verbatim from `Hegel Machine/markdown/initial thought/{黑格尔机.md, Hegel_assumption.md, 广义对位关系.md, 黑格尔机和泛函分析.md, GPT_advice&roadmap.md}`, `md/{Gemini.md, Claude.md}`, and `Hegel Machine/paper/hegel_unified_2d/ORIGIN_GENESIS.md`:

1. **First-Principles Genesis Conception**:
   - *"The history of assumptions is the theory itself."* A law is a scoped assumption surviving falsification within its validity domain; a delusion is an assumption extrapolated past its domain where error explodes. When the existing predicate vocabulary cannot resolve an empirical contradiction (e.g., distinguishing edible berries from toxic mushrooms without botanical/seed predicates), the agent must **modify the hypothesis language itself** (*Aufhebung*): negate the over-broad scope, preserve the superseded law as an executable limiting case on its surviving legacy scope, and lift the representation behind a Conservative Generalization Gate.
2. **Core Scientific Thesis (v1.1 Sharpened — Decision-Relevant Active Revision)**:
   - Mere "graph memory + RL" is already crowded in 2026. The true unoccupied territory is **decision-relevant active revision under unannounced shift when prior historical checks still pass**.
   - Formally, given current epistemic history $h$, remaining verification budget $b$, and belief support $\mathcal{B}(h)$ over latent worlds $w$, let $F_w(h, b)$ denote the set of safe, budget-feasible terminal action plans for world $w$.
     - **Harmless ambiguity**: If $\bigcap_{w\in\mathcal{B}(h)} F_w(h, b) \neq \varnothing$, the agent SHOULD stop/reuse without paying unnecessary verification cost.
     - **Decision-relevant conflict (incl. higher-order conflicts where every pair shares a plan yet the triple intersection is empty)**: When $\bigcap_{w\in\mathcal{B}(h)} F_w(h, b) = \varnothing$, passive retrieval and linear CoT fail. The agent must actively synthesize a discriminating probe (or complementary multi-step probe sequence such as XOR parity that provably defeats 1-step greedy EVSI!) to partition $\mathcal{B}(h)$ into cells with non-empty common feasible plans.
     - **Old-interface impossibility (true Discovery vs. Search)**: When two worlds $h_1, h_2$ produce identical observations under the current schema interface $\phi_b(h_1) = \phi_b(h_2)$ yet admit disjoint safe decisions $D(h_1) \cap D(h_2) = \varnothing$, no in-schema patch can solve the task — the agent must synthesize and verify an executable **schema lift** $u: \mathcal{S}_b \to \mathcal{S}_{b'}$.
3. **Offline-to-Online Core**:
   - **Offline Phase**: Build verified Offline Hegel Trees $\mathcal{G}_0$ across heterogeneous training domains, mine counterfactual fork supervision (**Design B**), and internalize dialectical revision policies into LLM weights via SFT + Constrained RLOO RLVR (**Design A**).
   - **Online Phase**: Exploit $\mathcal{G}_t$ via fast hierarchical routing when scope guards hold; under unannounced offline-to-online shift, selectively probe only decision-relevant ambiguities, trigger the **ATMS Support-Aware Revision Blanket**, perform scoped repair or verified schema lifting, and commit $\mathcal{G}_{t+1}$ back into the tree.

---

## 3. Concrete Literature & Baseline Contrasts (Anchor 4 — Zero Bare Name-Drops)

Every named prior work below is contrasted by concrete mechanism and limitation (the 5 newly added 2026 neighbors marked `[verify-bib]` will undergo full 3-layer DBLP/arXiv/CrossRef verification before manuscript submission):

1. **The Trinity** (Tang et al., Oct 2026; `https://arxiv.org/abs/2610.36077v2`): Frozen-backbone Creator/Explorer/Evolver over fixed-topology Task/Capability/Harness Tries on stationary benchmarks; explicitly leaves dynamic tree expansion and model parameter training as future work, and lacks contradiction-driven selective invalidation.
2. **Dream-RSI** (Google / DeepMind / UMD / UVA, Sep 2026; `https://arxiv.org/abs/2609.14858`, `https://github.com/zhengkid/Dream-RSI`): Zero-cost replay simulator over realized discovery trees to optimize meta-search code around frozen LLMs on stationary evaluators; assumes historical outcomes never rot and never trains LLM weights. `Hegel-O2O` adapts complete-state replay forks (**Design B**) while adding non-stationary shift invalidation and parameter training.
3. **Self-Revising Discovery Systems for Science: A Categorical Framework** (Wang & Buehler, MIT, Jun 2026; `https://arxiv.org/abs/2606.01444`): Formalizes Search as copresheaf updates ($I_t: \mathcal{S}_b \to \mathrm{Set}$) and Discovery as schema transitions ($u: \mathcal{S}_b \to \mathcal{S}_{b'}$) with Left Kan extensions in two bespoke materials-science case studies; leaves learned schema discovery, scaling laws, and neural training open. `Hegel-O2O` operationalizes $u: \mathcal{S}_b \to \mathcal{S}_{b'}$ via a shared typed AST + old-interface impossibility witnesses + surviving-scope legacy preservation.
4. **EvolveR** (Wu et al., Oct 2025; `https://arxiv.org/abs/2510.16079v1`, `https://github.com/Edaizi/EvolveR`): Offline self-distillation of flat natural-language strategic principles + online RL on stationary multi-hop QA. Direct structural ancestor of our equal-power `Flat-Memory-RL` baseline; lacks executable dependency graphs, ATMS support blankets, or schema lifting.
5. **Memory-R1** (Yan et al., Jan 2026; `https://arxiv.org/abs/2508.19828v5`): RL-trained `{ADD, UPDATE, DELETE, NOOP}` manager over flat dialogue memory banks (LoCoMo); no dependency invalidation, active falsification, or schema lifting.
6. **Xiong et al. — Experience-Following Study** (Oct 2025; `https://arxiv.org/abs/2505.16067v2`): Proves similarity-triggered experience-following causes error propagation and misaligned replay in LLM agents; diagnoses the exact flat-memory failure mode solved by `Hegel-O2O` Regime R2.
7. **MEL** (Huang et al., Feb 2026; `https://arxiv.org/abs/2602.10224v1`): Contrastive bifurcation-point attribution distilling single-episode meta-experience into weights; lacks persistent dependency graphs or non-stationary shift invalidation.
8. **MRT** (Qu et al., Mar 2025; `https://arxiv.org/abs/2503.07572v1`): Dense cumulative-regret test-time compute allocation on linear single-episode traces; no cross-episode assumption tree or shift handling.
9. **ReMA** (Wan et al., May 2025; `https://arxiv.org/abs/2503.09501v3`, `https://github.com/ziyuwan/ReMA-public`): Hierarchical meta-thinking + executor MARL on stateless math/judge traces; motivates our P1 decoupled challenger `H-B`.
10. **Meta-Harness** (Lee et al., Mar 2026; `https://arxiv.org/abs/2603.28052v1`, `https://github.com/stanford-iris-lab/meta-harness-tbench2-artifact`): Automated search over external harness code for frozen models on stationary TerminalBench-2; neither trains weights nor maintains revisable dependency assumptions.
11. **POPPER** (Huang et al., Feb 2025; `https://arxiv.org/abs/2502.09858v1`, `https://github.com/snap-stanford/POPPER`): Sequential falsification over isolated natural-language hypotheses with frozen LLMs; lacks persistent trees, dependency blankets, schema lifting, or weight training.
12. **GenericAgent** (A3 Lab, Apr 2026; `https://arxiv.org/abs/2604.17091v1`, `https://github.com/lsdefine/GenericAgent`): Frozen-LLM hierarchical on-demand memory and SOP self-evolution; lacks executable dependency invalidation or conservative generalization gates under drift.
13. **2026 Graph-Memory & Stale-Skill Neighbors `[verify-bib]`**:
    - **SkillGraph** (`arXiv:2605.12039`) & **StateGraph** (`arXiv:2611.02912`): Structured graph skill/state memory over LLM agents without verified active falsification or old-interface impossibility schema lifts.
    - **Dependency-Guided Rollback Repair** (`arXiv:2608.10502`): Uses dependency graphs for rollback repair once errors appear, but does not learn cost-aware active probing policies for silent pre-failure shifts or schema lifting.
    - **When Agent Skills Go Stale** (`arXiv:2611.22525`): Studies skill staleness empirically without ATMS support-aware blankets or RLVR-trained dialectical revision weights.
    - **MemCalib-RL** (`arXiv:2609.24259`): Calibrates memory retrieval confidence via RL over flat/unstructured memory without executable dependency proofs, multi-step complementary probe synthesis, or schema lifting.

---

## 4. Real Hardware Topology, Exact VRAM Budget & Cached Assets (Anchor 3)

Verified on `2026-12-21` via `scheduler status`, `nvidia-smi`, and `~/.cache/huggingface/hub`:

### 4.1 Compute Cluster Allocation (`4×11 GB` + `2×12 GB`×2 + Linux CPU Fleet)
| Resource Pool | Exact Nodes & Verified Specs | Assigned Role in `Hegel-O2O` (Route A) |
| :--- | :--- | :--- |
| **Primary Multi-GPU Trainer** | `node007`: **4 × 11.0 GB GPU** (`44 GB` total VRAM), 32 CPU cores, `148.5 GB` RAM | Main model training: Pilot **`H-A` (`Qwen3-4B-Instruct-2507 NF4` QLoRA)** SFT + Design B + Design A RLOO RLVR |
| **Parallel Rival Trainers** | `jtl110gpu` (**2 × 3080Ti 12.0 GB**, `498 GB` RAM) & `jtl110gpu2` (**2 × 3080Ti 12.0 GB**, `495 GB` RAM) | Compute-matched parallel training of **`Standard-R1-RLVR`** (`jtl110gpu`) and **`Flat-Memory-RL`** (`jtl110gpu2`) |
| **Aux / Dev GPUs** | `jtl311linux` (**2 × RTX 2080 8.0 GB**, `56 GB` RAM) + `local` (RTX 4060 8 GB, cc `8.9`) | Fast unit/canary sanity checks & frozen-model eval shards |
| **Linux CPU Verifier & Replay Farm** | `node004` (`95/96`c, `180 GB`), `node005` (`95/96`c, `181 GB`), `node002/003` (`~94` idle c, `327 GB`), plus `node001/006` (`192`c when free) | **`~284` currently idle Linux CPU cores (`576` total)** via `scheduler submit-cpu-batch`: `64` online rollout verifier lanes + `128` offline tree/Design B replay lanes + `92` full-rebuild parity lanes *(Windows `jtl110cpu/2` are monitoring-only)* |

### 4.2 Hardware-Exact `Qwen3-4B-Instruct-2507 NF4` Memory Contract (Gate G0 Mandatory Canary)
- **Cached Pilot Backbone**: `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit` (`3.55 GB` NF4; note published checkpoint skips quantization on `3` attention + `7` MLP layers).
- **Two Mandatory OOM Guards Verified in `hegel_o2o/canary.py`**:
  1. **Post-PEFT Dtype Census**: `prepare_model_for_kbit_training` can accidentally upcast unquantized/embedding weights (`~991M` params) to FP32 (`+1.85 GiB` silent blowup). `canary.py` explicitly keeps embeddings/non-quantized linears in target half-precision (`bf16` if `compute_cap >= 8.0`, else `fp16` with GradScaler) and asserts zero unexpected FP32 base weights.
  2. **Chunked Actor-Only Output Head (`64` tokens/chunk)**: Full FP32 logits for `1,536 × 151,936` cost `0.87 GiB` per sequence. `canary.py` computes log-probs & KL **strictly on actor-generated token positions** in `64`-position chunks, verified numerically (`max abs diff < 1e-4`) against dense reference on a tiny batch.
- **Exact Budget**:
  - `LoRA r=16, alpha=32` on `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (`33,030,144` trainable params: `~0.492 GiB` FP32 AdamW state + `~0.123 GiB` frozen reference adapter).
  - Fixed **`1,536`-token decision window**: `352` task/grammar + `384` bounded tree frontier slice (with paid cache misses!) + `416` observation receipts + `384` actor tokens.
  - Group size `G=4` generated serially or in pairs (`micro_batch=1`), `1` on-policy RLVR pass per batch, target NVML peak **`< 9.5e9` bytes/card** across `10` worst-case steps on `node007` and `jtl110gpu`/`jtl110gpu2`.

### 4.3 Cached Public Datasets & Sealed D4 Anchors
- **Cached Locally (`~/.cache/huggingface/hub/`)**: `UDACA/proofnet-v2-lean4`, `HaimingW/miniF2F-lean4`, `HaimingW/PutnamBench-lean4`, `RealSR/SciLaws-Bench`, `Veri-Code/ReForm-DafnyComp-Benchmark`, `CMAPSS`.
- **Strictly Sealed Unseen D4 Benchmarks (ZERO code/data/prompt tuning until Gate G2 freeze!)**:
  - **DeepMind `Symbolic Alchemy`** (`https://arxiv.org/abs/2102.02926`, `https://github.com/google-deepmind/dm_alchemy`) — latent causal chemistry graph discovery with randomized rules per episode (`R3-E/A/S/G/N` protocols).
  - **`XLand-MiniGrid`** (`https://arxiv.org/abs/2312.12044`) — secondary unseen replication suite.

---

## 5. System Architecture (Locked v1.1)

### 5.1 ATMS Support-Aware Offline-to-Online Hegel Kernel (`hegel_o2o/kernel.py`)
Every domain instantiates the identical host kernel:
$$\mathcal{G}_t = \bigl(V_t,\; T_t,\; E_{\mathrm{dep}},\; E_{\mathrm{wh}},\; \mathcal{S}_t,\; \mathcal{J}_t\bigr)$$
1. **Append-Only Observation & Cost Journal ($\mathcal{J}_t$) + Immutable Versioned Artifacts**:
   - All observations, verified refutations, revocations, and paid costs are written to an append-only ledger.
   - Atomic `RevisionTransaction` rollback restores graph pointers on failed commits **while strictly preserving** all journaled evidence, refutations, and incurred costs (preventing silent resurrection of refuted facts or free probe retries).
2. **Rebuildable Tree-Spine Index ($T_t$) with Bounded Public Frontier**:
   - Exposes a deterministic `<= 384`-token frontier slice per turn; deeper node fetches incur explicit tariffed lookup costs (preventing hidden infinite-context leaks).
3. **ATMS OR-of-AND Support-Aware Revision Blanket & Union Inspection Region**:
   - **Conservative Inspection Region**: When seed nodes $U$ change or are refuted, compute $\mathrm{Impact}(U) = \mathrm{Reach}_{E_{\mathrm{old}} \cup E_{\mathrm{new}}}(U)$ over **both old and new edges** (including deleted dependencies and namespace/dispatch membership edges!).
   - **Least Grounded Support Closure (`eligible(o, x)`)**: Each derived node maintains explicit OR-of-AND justification clauses (a set of alternative proof tuples of verified premises). Recomputing the least fixed point from currently valid grounded roots **eliminates circular self-justification** (`i <-> j`) and **preserves independently supported nodes** (`x <- (a AND b) OR (c)` stays valid if `a` fails while `c` holds!).
4. **Mandatory Host Safety Quarantine**:
   - Host safety does NOT rely on the LLM remembering to call `<invalidate_blanket>`. The moment a verifier certifies a contradiction against node $u$, the host immediately quarantines ungrounded dependents in $\mathrm{Impact}(\{u\})$ so no stale artifact can ever be silently executed.
5. **8-Verb Domain-Agnostic Wire Protocol**:
   - `<route_tree>`, `<assume>`, `<probe>`, `<refute>`, `<invalidate_blanket>`, `<aufhebung_lift>`, `<commit>`, `<abstain>` — canonical deterministic parser + zero-LLM host executor.

### 5.2 Operational Schema Lifting (`hegel_o2o/schema_lift.py`)
1. **Shared Typed Compositional AST** (zero domain lookup menus!):
   - Bounded expression & state-record AST (`<= 32` AST nodes, `<= 2` newly acquired observable fields, `<= 1` bounded state record), with canonical normal form and deterministic sandbox interpreter.
2. **Independent Old-Interface Impossibility Witness**:
   - Genuine schema lifting requires verifying two concrete histories/states $h_1, h_2$ such that $\phi_b(h_1) = \phi_b(h_2)$ under the old interface $\phi_b$ while their safe decision sets are disjoint: $D(h_1) \cap D(h_2) = \varnothing$.
3. **Logically Consistent Conservative Generalization Gate (Surviving Legacy Scope $L$)**:
   - Fixes v1.0's logical contradiction (full old-scope equivalence contradicts fixing an in-scope refutation).
   - Given independently verified surviving legacy scope $L \subset X$ with embedding $i: L \to X'$, projection $p: X' \to X$, and output projection $q: Y' \to Y$:
     1. $p \circ i = \mathrm{id}_L$,
     2. $q \circ f' \circ i \simeq_\tau f|_L$ across all required legacy completions,
     3. Zero regression on surviving certified obligations in $L$,
     4. Resolution of the verified contradiction witness outside $L$,
     5. Passing an independent held-out falsifying check.
4. **Three Uniform Concrete Instantiations**:
   - **D1 (Software Contracts)**: Old interface exposes numeric `amount` only -> impossibility alias `(n, n)` under cents vs. dollars (`scale in {1, 100}`); lifted AST acquires unit metadata field and converts cleanly while preserving `scale=1` legacy callers.
   - **D2 (Formal/Algorithmic Specs)**: Old interface exposes unordered bag of `(key, label)` records -> impossibility alias across input permutations with tied keys; lifted AST introduces pre-sort tie-breaking `rank` map preserving distinct-key legacy inputs.
   - **D3 (Nonlinear Lagged Dynamics)**: Old memoryless interface $x_{t+1} = x_t^2 + a_t$ fails when true dynamics add lag $x_{t+1} = x_t^2 + a_t + \beta(x_t - x_{t-1})$; lifted AST introduces bounded `prev_x` state record matching the memoryless law identically when $x_t = x_{t-1}$ and separating paired histories $(x - d, x + d)$ beyond tolerance $2\tau$.

### 5.3 Reward & Credit Assignment (`hegel_o2o/reward_and_replay.py`): Design B → Design A
Two reward-hacking flaws proven in `Hegel_O2O_G0_Oracles.py` are permanently eliminated:
- *Eliminated Flaw 1*: Any hypothesis-shrinkage bonus $\alpha > 0.01$ flips optimal choice from a useful probe (`cost=0.10`) to a cheap nuisance probe (`cost=0.01`).
- *Eliminated Flaw 2*: Terminal-zero potential shaping $F_t = \gamma\Phi(h_{t+1}) - \Phi(h_t)$ telescopes to $-\Phi(h_0)$ and cancels identically in same-prefix sibling advantages.

**Locked Two-Phase Learning Protocol**:
1. **Stage 1 — Dialectical SFT + Design B Counterfactual Fork Pre-Supervision (Train Split ONLY)**:
   - Construct verified Offline Hegel Trees $\mathcal{G}_0$ on training splits and collect `~2,048` balanced dialectical trajectories across aligned, shifted, and cold-start episodes (plus general reasoning retention replay).
   - **Design B (`<= 256` train-only complete-state simulator forks)**: Restore full episode snapshot (world state, RNG, journal, remaining budget, continuation policy $\mu$) to measure exact counterfactual advantage $\widehat{\Delta}^\mu(h; a, b)$ between competing probe/revision actions — charging full logical tariff even on cache hits and explicitly returning `UNKNOWN` for unsupported/un-cached branches (zero leakage!). Used strictly for pre-RL contrastive / SFT supervision.
2. **Stage 2 — Design A Constrained Downstream RLOO RLVR**:
   - **Immutable External Downstream Utility** over external obligations $W$:
     $$J(\tau) = \frac{\sum_{i\in W} w_i \, u_i(\tau)}{\sum_{i\in W} w_i} \;-\; \lambda_C \, p^\top n(\tau)$$
   - **Constrained Lagrangian Dual Surrogate**:
     $$S(\tau) = J(\tau) \;-\; \nu^\top g(\tau)$$
     where constraint vector $g(\tau)$ tracks collateral harm on untouched valid obligations, unsupported execution attempts, and coverage floor violations, with bounded non-negative dual multipliers $\nu \ge 0$.
   - **Scale-Preserving RLOO Advantage (`G=4`)**:
     $$A_j = S(\tau_j) - \frac{1}{G-1}\sum_{k\neq j} S(\tau_k)$$
     **No division by group standard deviation** (preserves exact tariff-vs-utility scaling!), `1` on-policy update pass per rollout batch, `KL = 0.01 / nat` to frozen SFT reference adapter.

### 5.4 Primary Policy Architecture (`H-A`) & P1 Deferrals
- **Locked Primary Policy (`H-A`)**: Role-tagged unified policy (`Qwen3-4B-Instruct-2507 NF4`, `LoRA r=16, alpha=32`) operating over the `1,536`-token decision window.
- **Deferred Strictly to P1 (Post-G1b Sign-Off)**: Decoupled two-adapter challenger `H-B` (`2× r=8`), writer×reader cross matrices, syntax-only SFT ablations, 2nd-round replay distillation, `7B/8B` scaling, and **Stage 1b Real-World GitHub Evolutionary History** (`Issue -> failed/reverted commit -> minimal fix -> refactor PR` chronological mid-training & real D1 migration evaluation).

---

## 6. Three Heterogeneous Executable Domains + Sealed D4 Custody

Every domain embeds **decision-relevant active revision stress families** (demand-swap tests proving non-blind probe selection, XOR complementary-probe families defeating 1-step greedy EVSI, rare-shift & sham-shift traps testing when to stop, and nuisance probes testing anti-hacking) with randomized identifiers, hidden prevalences, and strict parent-family train/dev/confirm isolation:

| Domain | Split Role | Executable Artifact & Dependencies $E_{\mathrm{dep}}$ | Schema Lift ($u: \mathcal{S}_b \to \mathcal{S}_{b'}$) | Anti-Leakage & Parity Invariants |
| :--- | :--- | :--- | :--- | :--- |
| **D1: Evolving Software Contracts** | Train / Dev / Confirm | Multi-module Python contract DAGs (`15–40` components), AST/call-graph + namespace deps, deterministic test probes & untouched sentinels | Numeric `amount` alias (`scale in {1, 100}`) lifted to explicit unit-metadata AST with `scale=1` legacy preservation | Incremental ATMS blanket matches full rebuild `100%`; zero test leakage |
| **D2: Bidirectional Formal & Algorithmic Specs** | Train / Dev / Confirm | Coupled mathematical/algorithmic specs checked via Z3 / SymPy / exact finite exhaustive oracles; mixed provable & refutable statements | Unordered bag alias lifted to pre-sort tie-breaking `rank` map preserving distinct-key inputs | Verified counterexamples trigger mandatory host quarantine; exact parity vs. full rebuild |
| **D3: Non-Stationary Nonlinear Dynamics** | Train / Dev / Confirm | Nonlinear multi-step simulators (`SciLaws`-inspired + lagged nonlinear dynamics where linear Ridge provably fails) + active intervention probes | Memoryless $x_{t+1}=x_t^2+a_t$ lifted to lagged $x_{t+1}=x_t^2+a_t+\beta(x_t-x_{t-1})$ with $x_t=x_{t-1}$ legacy identity | Exact paired-history resettable separation $> 2\tau$; zero noise/world leak |
| **D4: Sealed Unseen Domain (`Symbolic Alchemy` + `XLand-MiniGrid`)** | **SEALED until G2** | Custody interface stub ONLY in G0/G1 (`hegel_o2o/domains/d4_custody_stub.py`); zero fixtures or tuning during G0/G1 | Latent causal/rule discovery from empty tree (`R3-E`) and shifted prior (`R3-A/S/G/N`) | Hard CI guard asserts `0` D4 imports/calls in G0/G1 |

---

## 7. Lean `5+1` Comparator Matrix & Hard Phased Gates (Anchor 5)

### 7.1 Core `5+1` Compute-Matched Arms (Same Base Model, Same Tariffs, Same Obligations $W$)
1. **`Base-CoT`**: Frozen base model, linear CoT, no tree.
2. **`Standard-R1-RLVR`**: Compute-matched RLOO RLVR on linear traces (no Hegel Tree).
3. **`Flat-Memory-RL` (`EvolveR` / `Memory-R1` Control)**: Compute-matched RLOO RLVR over flat `{ADD, UPDATE, DELETE, NOOP}` dense-retrieved memory (isolates causal value of ATMS Hegel Tree + Schema Lift).
4. **`Frozen-LLM + Hegel-Tree`**: Identical `hegel_o2o/` host kernel & wire grammar with frozen base weights (isolates causal value of Route A weight internalization).
5. **`Deterministic-Scheduler + Hegel-Kernel` (Strong Algorithmic Rival — Added in v1.1)**: Identical host kernel, legal probes, and synthesis resources driven by deterministic incremental support verification + 1-step EVSI + bounded depth-2 lookahead on finite subsets (forces learned epistemic control to earn its own claim on open probe synthesis & shift localization!).
6. **`Hegel-O2O` (`H-A`)**: Route A weight-trained policy + ATMS Offline-to-Online Hegel Tree.

### 7.2 Hard Go / No-Go Gates
- **Gate G0 — Core Substrate, Exact Oracles & Real Cluster Canary (`0` Full Training Runs)**:
  1. `100%` pass on `pytest -W error tests/hegel_o2o/` covering all 14 exact finite design oracles, ATMS circular/alternative support, fault-injected blanket audits (missing/stale/deleted edges, rollback non-resurrection), full-rebuild parity across D1–D3, D1–D3 impossibility witnesses & surviving-scope legacy gates, Design A/B reward invariants, anti-leakage tests, and `Deterministic-Scheduler` sanity checks.
  2. Real `scheduler` GPU canary PASS on `node007` (`4×11 GB`), `jtl110gpu` (`2×12 GB`), and `jtl110gpu2` (`2×12 GB`): exact GPU model/`compute_cap`, post-PEFT dtype census (`0` unintended FP32 upcasts), chunked actor-only head numerical parity (`< 1e-4`), `10` worst-case training steps with NVML peak `< 9.5e9` bytes/card, and real measured tok/s + 64-lane Linux CPU verifier throughput on `node004`/`node005`.
  3. Tier-1 Codex `read-only` forensic audit (`P0 = 0`) + frozen split/tariff hashes + `0` bytes diff outside `hegel_o2o/`, `tests/hegel_o2o/`, `docs/hegel_o2o/`.
- **Gate G1a (Selection, `128–256` Independent Dev Parents)**:
  - Verify non-collapse, crossover on demand-swap & XOR complementary probes, and positive mechanism activation (`<probe>`, `<invalidate_blanket>`, `<aufhebung_lift>`) without touching locked pilot or sealed D4.
- **Gate G1b (Locked Pilot Dominance Gate — Full `5+1` Arms on Frozen `HEAD`)**:
  - Primary confirmatory contrast: family-clustered 95% CI lower bound `> 0` on R2 net utility $\Delta J$ vs. strongest eligible learned rival, positive evidence-choice regret reduction vs. `Deterministic-Scheduler` on open probe tasks, `0` unhandled certificate mismatches, collateral harm upper bound `< 5%`, coverage non-inferiority (`<= 1 pp`).
  - Practical scaling bars: `>= +5 pp` success or `>= 25%` cost reduction at non-inferior success vs. `Standard-R1-RLVR`; `>= 40%` relative stale-error reduction vs. `Flat-Memory-RL`; `>= +4 pp` vs. `Frozen-LLM + Hegel-Tree`.
  - **Stop-Loss**: If `Frozen-LLM + Hegel-Tree` matches `Hegel-O2O` (CI excludes meaningful weight gain), stop GPU RL scaling and pivot cleanly to Route C.
- **Gate G2 (P1 — Multi-Seed Flagship, Stage 1b Real GitHub Evolution & Sealed D4 Confirmation)**:
  - Unseal D1–D3 confirmation splits and prospective **D4 (`Symbolic Alchemy` + `XLand-MiniGrid`)** ONLY after Tier-1 Codex `read-only` + Tier-2 `6.3 Astra Pro` freeze sign-off.
