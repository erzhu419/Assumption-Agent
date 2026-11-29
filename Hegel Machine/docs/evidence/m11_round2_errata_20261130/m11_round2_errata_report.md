# Hegel Machine M11 & M12 — Deterministic Round 2 Audit Errata (`R3-09`)

> **Audit Provenance**: Every Round 2 number in this errata is computed deterministically from the sealed Round 2 artifacts (`SHA256SUMS.txt` verified intact before and after reading; `0` sealed files modified).

## 1. `M11.3A` Live GPT Dev (`m11_3a_live_gpt_dev_20261129`) — Cost & Attempt Reconciliation

- **Logical Calls vs Subprocess Attempts**: `93` logical calls, `94` CLI subprocess attempts, `1` unknown-usage failed attempt (`call_seq = 3`, `call_uuid = 2f7fe570a60548a8babf9928f4a73d48`, `arm = FullHegel`, `evidence_id = ep_d5_obs_01`, `attempt_count = 2`).

### 1A. Primary `6` Dev Worlds Only (`dev_suite_cost_ledger`)

| Arm | Logical Calls | Prompt Tokens | Cached | Completion | `Scope-1 v2` Cost Units | Novel OOD Pass | `AcquireObservation` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Live_FullHegel` | `28` | `471,502` | `237,312` | `41,094` | **`422,290 + u`** | `1.000` | `1` |
| `Live_WormholeDAG` | `25` | `425,604` | `158,208` | `37,463` | **`433,064`** | `0.611` | `0` |
| `Live_IndependentSymbolic` | `26` | `441,846` | `263,680` | `45,743` | **`387,498`** | `0.611` | `0` |
| **Pooled `6`-World Dev Total** | **`79`** | — | — | — | **`1,242,852 + u`** | — | — |

### 1B. Full Run Including `D2` Donor Controls (`total_arm_cost_ledger_with_controls`)

| Arm | Total Calls | Control-Only Calls | Total Tokens | `Scope-1 v2` Cost Units (`with_controls`) |
| --- | :---: | :---: | :---: | :---: |
| `Live_FullHegel` | `34` | `6` | `616,559` | **`529,495 + u`** |
| `Live_WormholeDAG` | `29` | `4` | `532,947` | **`488,145`** |
| `Live_IndependentSymbolic` | `30` | `4` | `557,664` | **`455,381`** |
| **Pooled Total (`with_controls`)** | **`93`** | — | — | **`1,473,021 + u`** |

- **Methodological Notes & Round 3 Closures**:
  - `D2` `AcquireObservation` asymmetry (`1` call in `Live_FullHegel` vs `0` in baselines): closed in Round 3 `M11.3B` by locking symmetric `B_query = 0` across all arms.
  - Round 2 `Live_WormholeDAG` `scope_guard` edit block: closed in Round 3 `M11.3B` via `Live_Strong_WormholeDAG` (allowing pairwise transfer + domain guard/role adaptation without `domain='*'` promotion).

## 2. `M11.4B` Live Theory-Program Loop (`m11_4b_live_theory_program_20261129`)

- **Canonical Regime Classification**: `Regime_II_OS_Isolated_Live_GPT_Dev_N8` (`N = 8` dev worlds, `16` isolated LLM calls, `144` `bwrap --unshare-net` Python subprocess executions, `Scope-1 v2 = 329,306`).
- **Mechanism & Guard Diversity**: Observed `t0_ir_kind = ['diagonal_calibration']` -> `t1_ir_kind = ['coupled_rank1_calibration']` with initial guard `|c| <= 0.05` vs `P3` `[0.65, 1.35]` (primarily scope-extension + rank-1 lift). Expanded in Round 3 `M11.4B` to `N = 32` (`4x8` multi-mechanism + true in-scope refutation + negative controls).
- **Legacy Raw Transcript Disclosure**: `full_raw_prompt_response_persisted_in_round2 = False` (`request_sha256` & `response_sha256` present on all `16` calls; preserved honestly with zero retroactive fabrication).
- **Terminology & Gate Split**: Complexity metric renamed `complexity_surrogate`; `C01/C02/C05` classified as `design_invariants`, `C03/C04/C06` as `tested_assertions`, and `G01` as `os_isolation_execution_receipts`.

## 3. `M12.2` Learned Revision Policy (`m12_2_learned_revision_policy_20261129`)

- **`Learned vs Random_Order_Budgeted` Statistical Precision**:
  - `explain_obligation_calls`: mean delta **`-1.7500`**, 95% CI `[-6.1667, +2.1667]`, Wilcoxon `p = 0.58984375` (**non-significant** in Round 2).
  - `candidate_eval_calls` & `rejected_candidate_work_calls`: mean delta **`-1.4167`** (`9W/0L/3T`), sign-test & Wilcoxon `p = 0.00390625` (**statistically significant**).
- **Training Cost & Replay Kernel Errata**:
  - Offline training wall time: **`51.00 s`** (`51001.68 ms`), now amortized explicitly via `C_amortized(n) = C_online + C_train / n`.
  - Replay index overwrites: `424` steps -> `342` unique keys (`42` `post_sha`-divergent collisions between exhaustive and single-action steps; closed in Round 3 `R3-04` with `0` conflicts).
  - Unseen-world replay check: `0` hits had vacuous `zero_drift_verified = True`; renamed in Round 3 `P1-07` to `evaluate_logged_support_transition_consistency` (`0` hits -> `drift_status = 'not_evaluated'`, `zero_drift_verified = None`).
  - Budget & hash naming: `top_k=2` -> `guided_family_budget = 2 (with fail-safe fallback)`; `canonical_weights_sha256 = b8e5d8f69c3ef4b83477f014486e45ea14fa043a654b4106e8a3d40571f2e3c7` vs `weights_file_bytes_sha256 = e39b862b6ce26a57a02e8f73a72ad3b9f25ad259967d6e042cd0fbbc473c7ea2`.

## 4. Environment Reproducibility Disclosure (`R3-05`)

- **Author WSL Environment**: `98/98` Round 2 pytest tests passed with `/home/erzhu419/.local/bin/codex-real` and Node runtime present.
- **Clean Audit Environment Without `codex-real`**: `90/98` passed (`8` live-wrapper preflight tests failed on hardcoded binary path). Closed in Round 3 `R3-05` via environment-variable binary/runtime resolution (`HEGEL_CODEX_REAL_BIN`, `HEGEL_BWRAP_BIN`, `HEGEL_CODEX_RUNTIME_RO_DIRS`) and hermetic unit tests.
