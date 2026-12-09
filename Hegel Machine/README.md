# The Hegel Machine

**Epistemic Recursive Self-Improvement Where the History of Assumptions Is the Theory Itself**

**Yifan Zhang**$^{1}$, **Liang Zheng**$^{1}$, **Haoming Li**$^{2}$, **Qifan Zhang**$^{3}$  
$^{1}$Central South University · $^{2}$Shanghai Jiao Tong University · $^{3}$Monash University Malaysia  
Emails: `erzhu419@gmail.com`, `zhengliang@csu.edu.cn`, `lihaoming@sjtu.edu.cn`, `zhangqifan0419@gmail.com`  
Repository: [github.com/erzhu419/Assumption-Agent](https://github.com/erzhu419/Assumption-Agent) (directory `Hegel Machine/`) · Preprint (December 2026): [`paper/hegel_u4_arxiv/main.pdf`](paper/hegel_u4_arxiv/main.pdf) · LaTeX Source: [`paper/hegel_u4_arxiv/main.tex`](paper/hegel_u4_arxiv/main.tex)

---

## Why Use the Hegel Machine?

Science neither discards refuted theories to keep only the latest winner nor replays raw laboratory logs before every calculation. When an anomaly breaks an equation, scientists narrow its scope of validity, preserve the older law where it still holds as a fast limiting case, and lift shared structure into a broader abstraction.

Continual LLM agents instead sit at two brittle extremes:
- **Appending raw history (*Bare Prefix*)** inflates prompt cost linearly with time and degrades sharply under non-stationary regime shifts (especially on weaker reasoning tiers).
- **Storing flat memories (*Flat Archive*, *Self-Refine*, associative passage graphs)** avoids raw context blowup in short settings, but lacks an **executable causal genealogy** linking shared abstractions, archived limiting cases, and localized verification blankets—making it harder to upgrade a shared mathematical abstraction across coupled domains without collateral forgetting or to reuse an earlier equation at zero LLM calls when its regime re-emerges.

The **Hegel Machine** operationalizes **epistemic recursive self-improvement (epistemic RSI)** over executable equations: rather than rewriting its own source code, the engine compiles past assumptions into a living, versioned, executable theory graph $\mathcal{H}_t$ (**Tree-as-a-Hypothesis**, coupling genealogical edges with cross-domain links), paired with a lightweight contextual revision policy $\pi_t$. On structural anomalies, the engine performs operational Hegelian ***Aufhebung* (sublation)**:
1. **Negate over-broad scope** without erasing causal history;
2. **Preserve** superseded empirical fits as low-weight, zero-call executable limiting cases;
3. **Elevate** recurring cross-domain invariants into versioned **Concept Contracts** linked by typed, category-theory-inspired **Generalized Wormholes** (affine input/output lenses with non-transitive Lipschitz error bounds), screened by **pure-likelihood Schur identifiability** and verified locally over a **fault-audited Dynamic Revision Blanket**.

---

## Key Empirical Results and Honest Boundaries (474 Live Runs + Scaling Ladder)

All online methods share the same canonical regularized nonlinear least-squares solver, active-query budget, and OS-level proposer isolation (note that *Flat Archive* can additionally carry a local Gauss–Newton Schur precision update into its live/calibration fits, documented in Appendix D).

| Evaluation Suite (Paper Reference) | Headline Verified Result (Comparator Stated Explicitly) | Scope & Honest Boundary |
|---|---|---|
| **Controlled Frontier Suites** (Table 2, Table 3, Figs. 1b, 5, 6; `GPT-6.2-Astra ultra` $N{=}16$, `GPT-6.2-Sol high` $N{=}24$) | Beats *Bare Prefix* on all four reasoning tiers ($+10.48$ to $+19.49$ pp, $p \le 0.0042$) at lower token cost. Against structured ***Flat Archive***, raises `Sol` online utility by **$+3.58$ pp** ($p=0.00390$, $17/24$ wins; `Astra` $+1.59$ pp, $p=0.0833$, $10/16$ wins), beats two-pass *Self-Refine* on `Sol` ($+3.66$ pp, $p=9.63\times 10^{-4}$), cuts frontier LLM calls **$-43.0\%$ to $-45.0\%$** ($269$ vs. $472$ on `Sol`; $170$ vs. $309$ on `Astra`) via **51.9%–54.2%** gate-verified zero-call closure, lowers composite Family B degradation **$4.3\times$** vs. *Flat Archive* ($0.0076$ vs. $0.0326$; local-only arms score $0.0058$–$0.0059$ by never sharing across domains), and raises 4-shot valid-prior utility by **$+13.5$ to $+26.9$ pp** ($0.1371$ vs. $0.0017$ on `Sol`, $0.2932$ vs. $0.0246$ on `Astra`). | Controlled suites match the symbolic grammar's inductive biases. On sparse 3–4 pt online adversarial episodes, *Flat Archive* scores higher; separately, in frozen-state nested calibration, *Hegel* reaches $0.9815 > 0.9230$ on adversarial $n{=}16$ (`Astra`), while **trailing *Flat Archive* on valid-prior $n{=}16$ by $-32.33$ pp on `Sol`** ($0.4697$ vs. $0.7930$) and **$-5.53$ pp on `Terra`** ($0.8321$ vs. $0.8874$; Table 10). |
| **Paired $2\times 2$ Factorial Ablation** (Table 4, Fig. 7; `GPT-6.2-Sol high`, $N{=}24$) | Enabling the combined **living-graph package $\mathcal{H}_t$** over graph-free *Local + Policy* (`11` vs. `01`) raises online utility by **$+24.16$ pp** ($24/24$ wins, $p = 1.19 \times 10^{-7}$). | Toggles the entire living-graph package rather than sub-ablating genealogy alone; outer revision policy $\pi_t$ (`11` vs. `10`) is **statistically inconclusive** ($+1.44$ pp, $95\%$ CI $[-0.52, +3.44]$ pp, $p=0.169$; interaction $I_U=+0.0082$, $p=0.178$). |
| **Four-Tier Cross-Model Scaling** (Table 5, Fig. 8; matched Worlds 1–16, $N{=}16$) | Consistent *Bare Prefix* gains and lower API-weighted token cost than *Flat Archive* across all four tiers ($0.720\times$–$0.974\times$); gate-verified zero-call closure climbs $7.6\% \to 28.6\% \to 50.0\% \to 54.2\%$. | Tiers ran sequentially across **four codebase revisions** (`Astra -> Sol -> Luna -> Terra`, Appendix C); none of the four matched 16-world Hegel–Archive signed-rank $p$-values falls below $0.05$ (`Sol` $N{=}24$ reaches $p=0.00390$). |
| **Zero-LLM Scaling Stress Test** (Section 5.5, Fig. 9; 8 → 256 episodes, 8 → 64 domains) | Across presets `(8, 24, 96, 256)` episodes, estimated prefix grows $25.9\times$ ($3.9\mathrm{k} \to 100.1\mathrm{k}$ tokens) while the zero-LLM blanket reverification ratio moves **`83.3% -> 84.5% -> 72.5% -> 64.0%`**; logged candidate fits grow $66 \to 1{,}005$ and obligation/probe checks grow $167 \to 63{,}517$. (Separately, live frontier $T{=}24$ Hegel runs average `23.6%–27.6%`, with $0$ failures across $311$ scheduled full-ledger parity audits over $2{,}459$ blanket-logged revisions across all 144 instrumented controlled streams.) | Deterministic zero-LLM grammar fallback (not a live LLM run); varies horizon and domain count jointly. |
| **Short External Real-World Validation** (Section 5.7, Table 6, Fig. 11; 32 live runs on `Sol`, passive / no oracle: **TU Delft Yacht, NASA Airfoil, 12-site NOAA $\mathrm{CO}_2$, NIST StRD**) | On TU Delft Yachts, cuts unseen high-Froude wave-drag RMSE in **$\log(1{+}R_r)$** by **$3.3\times$** vs. *Flat Archive* (**`0.158` vs. `0.520`**; variant 1: `0.119` vs. `0.568`). Across all **8 streams** (scoring 2 failed Airfoil $v{=}1$ probes at $0 \Rightarrow 0.8534$), *Hegel* averages **`0.9347`** terminal utility (`+2.43 pp` vs. *Local Only* $p=0.195$, `+0.80 pp` vs. *Flat Archive* $p=0.461$, **`-0.38 pp` vs. *Bare Prefix*** $0.9385$, $p=0.195$). On the separate **clean-case $N{=}7$** subset (excluding Airfoil $v{=}1$), *Hegel* averages `0.9463` (`+3.71 pp` vs. *Local Only*, $p=0.0469$; `+2.12 pp` vs. *Flat Archive*; `+0.89 pp` vs. *Bare Prefix*) with `32.5%` zero-call closure vs. `22.5%` *Flat Archive* (`54.8%` *Bare Prefix*). | 1/32 unmodified run (NASA Airfoil $v{=}1$, Hegel) logged 3 singular $\log(1{+}\xi)$ domain errors on $1/12$ configs (not rerun under frozen-protocol stopping rule); $N{=}7$ analysis conditions on clean Hegel completion over correlated split pairs. |
| **Long-Horizon Multi-Family Replication** (Section 5.8, Tables 7, 11, 12, Fig. 12; **58 frozen runs** on `Sol` & `Terra`: 48 primary paired long runs $T{=}48$–$56$ + 2 long upgrade diagnostics + 8 short coverage runs; **NOAA 4-Gas, simulated NASA C-MAPSS FD003 Fleet, Multi-Physics**) | **0/58** runtime or verification errors; **100%** validated-obligation retention across **1,456 instrumented episodes in 34 streams** (608 primary Hegel + 608 primary Local Only + 184 auxiliary updated Hegel + 56 earlier unbounded control); **140** multi-arity bindings and upgrades across all 58 runs including **35** literal version bumps (`106` / `27` in primary Hegel); lowest aggregate API-weighted token cost at $w_{\mathrm{out}}{=}4$ (**$-13.6\%$ to $-20.4\%$** on `Sol`, **$-13.1\%$ to $-52.9\%$** on `Terra`) and **$-65\%$** peak prompt vs. unbudgeted *Flat Archive* (`Sol` aggregate cost advantage holds over $w_{\mathrm{out}} \in [1.78, 6.00]$). | System-level comparison (`6,500`-token soft digest target vs. unbudgeted archive serialization; wall time rose $+35.2\%$ in the 2-run upgrade diagnostic where arity also changed). On `Sol`, *Hegel* leads *Bare Prefix* online (`0.9542` vs. `0.9457`) but trails terminally (`0.9203` vs. `0.9454`) and retrospectively (`0.7050` vs. `0.8653`); trails *Flat Archive* on `Terra` accuracy (`-1.50 pp`) and *Local Only* on retrospective utility on both backbones; posts the lowest median pooled $R^2$ and worst misses up to **$55.92\tau$**, exposing **unguarded high-regime extrapolation tails**. |

---

## Architecture Map for Developers and AI Agents (Paper $\leftrightarrow$ Code)

> **Note on repository layout:** This repository retains earlier research generations under `src/hegel_machine/` (`phase2b_*`, `phase3_*`) and archived October 2026 logs under `docs/HISTORY_README_202610.md`. The published manuscript (`paper/hegel_u4_arxiv/main.pdf`, frozen long-campaign engine commit `9d739bdaf`) corresponds strictly to the modules below.

| Paper Section / Formal Object | Implementation File | What It Implements |
|---|---|---|
| **§3.1 Living Theory Graph $\mathcal{H}_t$, Concept Contracts, Deduplicated MAP (Eqs. 1–2), Unique-Measurement `L_NLL` (Eq. 5)** | `src/hegel_machine/cognition/m11_theory_state.py` | Versioned theory graph $(V_t, E_t, \mathcal{C}_t, \mathcal{W}_t, \mathcal{D}_t)$, archived limiting cases, immutable obligation ledger, `unique_measurement_indices`, and `unique_evidence_nll_bits`. |
| **§3.1 Typed Contracts & Verification Invariants** | `src/hegel_machine/cognition/m11_contracts.py` | Public vs. private payload separation, zero-leakage canaries, conservative-extension certificates, and typed schema contracts. |
| **§3.1–3.2 Generalized Wormholes (Eqs. 3–4), Bit-Calibrated MDL (Eq. 5, Table 13), Pure-Likelihood Schur Screen (Eq. 6, Prop. 1), Algorithm 1** | `src/hegel_machine/cognition/m11_dialectical_engine.py` | Core *Aufhebung* revision engine (`Local Refit`, `Ancestor Reweight`, `Local Split`, `Concept Lift`, `Retrospective Relift`, `Collapse`), canonical regularized nonlinear least-squares fitter, Schur identifiability gate, bit-calibrated MDL scorer, and $k$-ary deferred concept adoption. |
| **§3.3 Dynamic Revision Blanket (Eqs. 7–8, Prop. 2)** | `src/hegel_machine/cognition/m11_revision_blanket.py` | Nested blanket construction $B_{\mathrm{edit}} \subseteq B_{\mathrm{verify}} \subseteq B_{\mathrm{inspect}}$, exact-decoupling verification, Lipschitz inspection pruning, and 5-mode fault-injection audit (`audit_blanket_with_fault_injection`). |
| **§3.4 Contextual Revision Policy $\pi_t$ (Eq. 9)** | `src/hegel_machine/cognition/m12_revision_policy.py` | Feature extraction $\psi_t$, $L_2$-anchored logistic IRLS / ridge / log-link quasi-Poisson IRLS heads (`_fit_anchored_logistic_irls`, `_fit_anchored_ridge`, `_fit_anchored_quasi_poisson`), delayed cross-domain credit, and `update_policy_from_generation_trajectories`. |
| **§3.4 / §4.3 OS-Isolated Proposer Bridge & Bounded-Prefix Curation** | `src/hegel_machine/cognition/m11_os_isolation.py`<br>`src/hegel_machine/cognition/m11_live_llm_bridge.py` | Namespace-isolated external LLM proposal calls, `6,500`-token soft neighborhood digest curation, exact per-call API token accounting, and JSON proposal validation. |
| **§4.1 Controlled Benchmark Worlds ($M{=}20$, 7 Families, 15 Modes)** | `scripts/u4_benchmark_worlds.py` | Deterministic zero-leakage world generator, anonymized domain IDs, slot-keyed noise, selective propagation probes, and nested few-shot calibration. |
| **§4.2 Equal-Power Baselines (*Flat Archive*, *Self-Refine*, *Bare Prefix*, *Offline Batch*)** | `scripts/u4_external_baselines.py`<br>`scripts/u4_transport.py` | Shared canonical solver wrappers, baseline harnesses, and transport utilities. |
| **§5.7–5.8 External Physical & Simulated Archive Benchmarks** | `scripts/external_real_science_worlds.py`<br>`scripts/external_real_science_long_worlds.py` | Deterministic passive streaming loaders for TU Delft Yacht, NASA Airfoil, NOAA GML Atmospheric Trace Gases, NIST StRD, and NASA C-MAPSS FD003 (exposing strictly causal elapsed `cycle / 100` to predictors). |

---

## Quickstart: Zero-Cost Offline Verification & Reproduction

All commands below run **100% locally with zero LLM API calls** from the `Hegel Machine/` directory.

### 1. Run the Automated Contract-Verification Test Suite (191 Public Offline Tests, ~35s)
```bash
PYTHONPATH=src:scripts python3 -m pytest -q \
  tests/test_m11_core_theory_evolution.py \
  tests/test_m11_os_isolation.py \
  tests/test_m12_revision_policy.py \
  tests/test_u4_core_contracts.py \
  tests/test_u4_benchmark_worlds.py \
  tests/test_u5_stage_ab_protocol_and_cpu.py \
  tests/test_u5_stage_c_context_and_regex.py \
  --deselect=tests/test_u5_stage_ab_protocol_and_cpu.py::test_u5_cohort_manifest_reconciles_frozen_live_ledgers
```
This public command passes `191 passed, 1 deselected`, verifying living-graph evolution, optimizer parity, zero private-label leakage, domain-ID permutation invariance, pure-likelihood Schur screening, blanket fault-injection parity, OS isolation, $\pi_t$ updates, bounded-prefix curation, and singular-primitive domain checks.
- **Host prerequisite for OS-isolation tests (POSIX/Linux/WSL):** The engine uses POSIX `fcntl` locking (tested on Linux/WSL). Within the 191-test command above, `tests/test_m11_os_isolation.py` (10 tests) and two Stage C integration tests require Linux `bwrap` (bubblewrap) and a `codex` executable (set `HEGEL_CODEX_REAL_BIN` if not at `/usr/local/bin/codex-real`). On a Linux/POSIX host without `bwrap`, omit `tests/test_m11_os_isolation.py`, retain the archival deselection, and add `--deselect=tests/test_u5_stage_c_context_and_regex.py::test_r4_bwrap_fixed_guest_sandbox_dir_kernel_preflight_and_cli_paths` and `--deselect=tests/test_u5_stage_c_context_and_regex.py::test_r4_p1_01_host_router_sees_host_sandbox_while_guest_bwrap_sees_fixed_work` to run the **179-test non-`bwrap` offline suite** (`179 passed, 3 deselected`).
- **Archival raw-receipt checksum reconciliation (`1` deselected test):** `tests/test_u5_stage_ab_protocol_and_cpu.py::test_u5_cohort_manifest_reconciles_frozen_live_ledgers` rebuilds the pre-Stage-F 144-stream cohort manifest against full local `SHA256SUMS.txt` and per-run episode receipts not bundled in the lightweight Git summary-ledger release; run it without `--deselect` when the full raw-receipt archive is mounted locally.
- **Longer deterministic replay suites:** `tests/test_u4_external_baselines.py`, `tests/test_external_real_science_contracts.py`, and `tests/test_external_real_science_long_contracts.py`.

### 2. Verify a Headline Paper Table Directly from Frozen JSON Evidence (Example: Table 2 `Sol` $N{=}24$)
```bash
python3 -c '
import json, numpy as np
d = json.load(open("docs/evidence/u4_conf_stage1_gpt62_sol_high_n16_20261203_v3/u4_summary.json"))
for arm in ("11_U4_FullHegel", "Strong_Online_MemoryArchive", "Online_PrefixFullHistory"):
    ss = [s for s in d["streams"] if s["arm"] == arm]
    u = np.mean([s["online_utility_mean"] for s in ss])
    calls = sum(s["call_ledger"]["call_count"] for s in ss)
    tok_m = sum(s["call_ledger"]["scope1_v2_known_tenths"] for s in ss) / 1e7
    print(f"{arm:30s} n={len(ss)} online={u:.4f} calls={calls} tok={tok_m:.2f}M")
'
```

### 3. Regenerate All 12 Pure-Vector Paper Figures from Sealed Evidence
```bash
PYTHONPATH=src:scripts python3 paper/hegel_u4_arxiv/scripts/build_theory_figures_v2.py
PYTHONPATH=src:scripts python3 paper/hegel_u4_arxiv/scripts/build_theory_svgs.py
PYTHONPATH=src:scripts python3 paper/hegel_u4_arxiv/scripts/build_empirical_figures.py
PYTHONPATH=src:scripts python3 paper/hegel_u4_arxiv/scripts/build_real_science_figure.py
PYTHONPATH=src:scripts python3 paper/hegel_u4_arxiv/scripts/build_long_horizon_real_science_figure.py
```

### 4. Rebuild the Paper PDF
```bash
cd paper/hegel_u4_arxiv
latexmk -pdf -g -interaction=nonstopmode main.tex
```

### 5. Live Benchmark Entry Points (Requires External LLM Provider Credentials)
- **Controlled suites (Tables 2, 3, 5; Figs. 5, 6, 8, 10):** `PYTHONPATH=src:scripts python3 scripts/run_u4_empowered_dialectical_benchmark.py --help`
- **Paired $2\times 2$ ablation + *Self-Refine* (Tables 2–4; Fig. 7):** `PYTHONPATH=src:scripts python3 scripts/run_u4_stage2_paired_ablation.py --help`
- **Short external validation (Table 6; Fig. 11):** `PYTHONPATH=src:scripts python3 scripts/run_external_real_science_benchmark.py --help`
- **Long-horizon external replication (Tables 7, 11; Fig. 12):** `PYTHONPATH=src:scripts python3 scripts/run_external_real_science_long_benchmark.py --help`

---

## Sealed Machine-Readable Provenance Index (474 Live Runs + Zero-LLM Scaling)

Primary tables and figures in Sections 5.1–5.8 and Appendices B–C are backed by the frozen JSON ledgers under `docs/evidence/` below (controlled tiers ran sequentially across four revisions `Astra -> Sol -> Luna -> Terra`, Appendix C; the 58-run long-horizon real-world campaign ran on single frozen commit `9d739bdaf`):

| Paper Tables / Figures | Suite & Cohort Scope | Frozen Evidence Path |
|---|---|---|
| Table 2 (Panel A), Table 3 (Right), Table 5, Figs. 1b, 5, 6b–c, 8, 10 | Flagship Controlled (`GPT-6.2-Astra ultra`, $N{=}16$, 64 runs; Fig. 10 = World 16) | `docs/evidence/u4_conf_stage1_gpt62_astra_ultra_n16_20261203_v2/u4_summary.json` |
| Table 2 (Panel B), Table 3 (Left), Table 5, Table 10, Figs. 5, 6a, 8 | Primary Controlled (`GPT-6.2-Sol high`, $N{=}24$, 96 runs; Table 5 uses Worlds 1–16) | `docs/evidence/u4_conf_stage1_gpt62_sol_high_n16_20261203_v3/u4_summary.json` |
| Table 2 (Sol *Self-Refine*), Table 3 (ablation arms), Table 4, Fig. 7 | Paired $2\times 2$ Ablation + *Self-Refine* (`Sol high`, $N{=}24$, 96 runs) | `docs/evidence/u4_conf_stage2_gpt62_sol_high_n24_20261203/u4_summary.json` |
| Table 5, Table 10, Fig. 8 | Cross-Tier (`GPT-6-Luna high`, $N{=}16$, 64 runs) | `docs/evidence/u4_conf_stage1_gpt6_luna_high_n16_20261204_v2/u4_summary.json` |
| Table 5, Table 10, Fig. 8 | Cross-Tier (`GPT-6.1-Terra high`, $N{=}16$, 64 runs) | `docs/evidence/u4_conf_stage1_gpt61_terra_high_n16_20261204_v5/u4_summary.json` |
| Section 5.5, Fig. 9 | Zero-LLM Scaling Stress Test (`8, 24, 96, 256` episodes; 8–64 domains) | `docs/evidence/u4_zero_token_scale_and_causal_20261203/u4_scale_diagnostics.json` |
| Section 5.7, Table 6, Fig. 11 | Short External Validation (`Sol high`, 32 runs: Yacht, Airfoil, NOAA CO₂, NIST StRD) | `docs/evidence/u5_external_real_science_gpt62sol_high_20261205_v2/real_science_benchmark_summary.json` |
| Section 5.8, Tables 7, 11, 12, Fig. 12 | Frozen 58-Run Long-Horizon Campaign (`Sol` & `Terra`, engine commit `9d739bdaf`) | `docs/evidence/u5_stage_f4_v1_replication_9d739bdaf/STAGE_F_COMBINED_58RUN_AUDIT_BUNDLE.json` |
| Appendix B, Table 9 | Earlier Multi-Effort Robustness Study (`u3_3_*`, $N{=}8$ per setting) | `docs/evidence/u3_3_*/u3_*_summary.json` |
| Appendix C | Pre-Stage-F 144-Stream Real-Science Cohort Reconciliation Manifest (incl. the 32-run short validation) | `docs/evidence/u5_real_science_cohort_manifest.json` |

> **Permanent release pin and historical controlled-tier checkouts:** The permanent arXiv preprint release package (manuscript, 12 pure-vector figures, 6 portable scripts, `README.md`, and the sealed summary JSON ledgers above) is pinned at immutable Git tag [`arxiv-v1`](https://github.com/erzhu419/Assumption-Agent/tree/arxiv-v1) on branch `exp/hegel-u4-perf-t2400`. Both `arxiv-v1` and the frozen 58-run real-world campaign commit `9d739bdaf2d7` carry the identical `Hegel Machine/src/` Git tree (`03b1d817824741735cd7e78df02892b7efd5e213`, zero engine edits thereafter). For the four sequential controlled-tier campaigns (Appendix C), the historical Git checkouts below reproduce each tier's recorded `protocol.source_code_digest` over the digest-covered executable files (establishing executable-source matches; unrelated non-digest files can differ from launch `HEAD`):
>
> | Controlled Tier | Digest-Matching Git Checkout | Recorded `source_code_digest` Prefix |
> |---|---|---|
> | `GPT-6.2-Astra (ultra)` | `b5b00728a47a` | `411424b0f2cd` |
> | `GPT-6.2-Sol (high)` | `42a1b3401ced` (Stage 1), `9e7b0898be7e` (Stage 2 launcher) | `39465cabf7d3` |
> | `GPT-6-Luna (high)` | `6417170d160d` | `b86671b8bbf8` |
> | `GPT-6.1-Terra (high)` | `985b70327f20` | `35e04464ffde` |

---

## Citation

```bibtex
@misc{zhang2026hegelmachine,
  title  = {The Hegel Machine: Epistemic Recursive Self-Improvement Where the History of Assumptions Is the Theory Itself},
  author = {Zhang, Yifan and Zheng, Liang and Li, Haoming and Zhang, Qifan},
  year   = {2026},
  note   = {Preprint and companion repository},
  url    = {https://github.com/erzhu419/Assumption-Agent}
}
```

---

## Historical Development Archive

Earlier exploration logs (v0.1–v0.181 and the October 2026 v6 development phase) are preserved untouched for auditability in [`docs/HISTORY_README_202610.md`](docs/HISTORY_README_202610.md) and [`docs/HISTORY_AGENTS_202610.md`](docs/HISTORY_AGENTS_202610.md).
