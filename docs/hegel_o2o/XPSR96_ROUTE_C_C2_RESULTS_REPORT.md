# XPSR-96 Route C — Matched 4-Cell Comparative `C2` (`xpsr96_route_c_c2_v1`) Execution Results & Forensic Report

- **Protocol**: `xpsr96_route_c_c2_v1`
- **Active Branch**: `feat/hegel-o2o-universal`
- **Execution Release Commit**: `dfab26c808387c165c29dadb1b48153c0195b6cf` (base Tier-W certified release `657608fbb61f05d2e8336a58f9cca083a526fed7` + audited `world_size in (2, 4)` equivalence patch, `96/96` remote `pytest -W error`, `P0=0`)
- **Published CPU Certificate**: `docs/hegel_o2o/xpsr96_route_c_c2_cpu_certificate.json` (on-disk SHA-256 `ed245c4306f608bd14cf0afc2afbc98e92a3f34c919855d2cadd0011fb201b9c`, `17/17` implementation module hashes verified across all 4 active cell ledgers)
- **Hardware Execution Profile**: All 4 final active cells (`H`, `G`, `C`, `H_minus`) executed on ONE uniform `2 × RTX 3080 Ti 12 GB` host (`FP16`, `world_size = 2`, mathematically equivalent to 4-rank 32-row full-batch updates; maximum recorded NVML peak across the 12 retained active stage readings `6.782 GB <= 9.50 GB` [diagnostic receipts omit NVML peak fields while retaining the online `<= 9.50 GB` runner ceiling check]; `0` AMP overflow skips across all `4 × 384 = 1,536` updates)
- **Reconciled Campaign GPU-Hours**:
  - Previously settled Route B+C carry-in: **`26.789676 GPU-h`**
  - Active 4-cell settled (`H + G + C + H_minus`): **`10.744031 GPU-h`**
  - Transparently archived pre-checkpoint infrastructure incidents (3 `H` events, `0` checkpoints saved / `0` evaluations run): **`1.520900 GPU-h`**
  - **Grand Total `C2` Settled**: **`12.264931 GPU-h`** (**`0.945393 GPU-h` below even the original `13.210324 GPU-h` remaining allowance**; **`2.735069 GPU-h` below the user-authorized `15.0000 GPU-h` C2 ceiling**)
  - **All Known Pre-Reservation Validation**: `19.780666 s` across 16 active stages + `1.884596 s` across 2 archived `H` canaries = **`21.665262 s` (`0.012036 GPU-h`)** -> **`12.276967 GPU-h`** C2 incl. all known validation / **`39.066643 GPU-h`** cumulative Route B+C *(see Section 2.3 for the `~124.96 s` launch-to-finish startup/shutdown residual disclosure)*
  - **Grand Cumulative Route B+C Settled**: **`39.054607 / 41.8000 GPU-h`** (below BOTH the original `40.0000 GPU-h` and amended `41.8000 GPU-h` ceilings)
- **Custody, Integrity & Evidence Boundaries**: `dev_openings = 0`, `rloo_updates = 0`, `0` protocol/replay/integrity/host-intervention errors across all 4 cells (`2,304` closed-loop execution episodes + `512` Paid D2 stress turns + `15,616` diagnostic predictions); **`DEV-128`, `SEALED_CONFIRM`, `LOCKED_PILOT`, `CONFIRMATION_PROTOCOL_SPEC`, `xpsr96_dev`, and `D4` remain 100% sealed (`0` runs)**. *(Disclosure: `G`'s `diag-eval` logged a post-result asynchronous NCCL `ALLGATHER` teardown exception after publishing its final JSON and exiting `0`, with `0` artifact or replay discrepancies; checkpoint `.pt` weight binaries and `.hex` receipt keys remain archived on the execution host while all ledgers, canonical digests, artifact hashes, consumption markers, and full trajectories were independently verified locally.)*

---

## 1. Executive Summary & Preserved Official Gate Rulings

All four matched comparative cells completed all four stages (`canary -> train -> diag_eval -> exec_eval`, comparative policy without `--require-g1-pass`) with zero silent retries and full ledger authentication. Each active cell ledger strictly obeyed its unchanged Tier-W per-cell caps (`H` active `2.874011 <= 3.99`), while summing all three pre-checkpoint `H` infrastructure incidents alongside active `H` totals `4.394910 GPU-h` (`+0.404910` above `H`'s individual `3.99` cap; campaign total `12.264931 <= 15.0000 GPU-h` — see Section 2.2 for transparent accounting ratification):

| Cell | Interface & CHECK | Active Settled GPU-h (Cap) | `C2-G1` (Diag) | `C2-G2` Overall | `C2-G2` Std Exec | `C2-G2` Reord Exec | `C2-G2` Paid D2 | `C2-G2` Recovery | Max Recorded NVML |
|---|---|---:|:---:|:---:|:---:|:---:|:---:|:---:|---:|
| **`H`** | `hegel` + 9-field CHECK | **`2.874011`** (`3.99`) | **`PASS`** | **`FAIL`** | **`PASS`** | **`FAIL`** | **`PASS`** | **`PASS`** | `6.693 GB` |
| **`G`** | `generic` + 9-field CHECK | **`3.227918`** (`4.10`) | **`FAIL`** | **`FAIL`** | **`FAIL`** | **`FAIL`** | **`PASS`** | **`PASS`** | `6.782 GB` |
| **`C`** | `current` + stateless CHECK `?` | **`2.261834`** (`3.46`) | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** | `6.416 GB` |
| **`H_minus`** | `hegel` NO-CHECK (bare JSON) | **`2.380268`** (`3.45`) | **`FAIL`** | **`FAIL`** | **`FAIL`** | **`FAIL`** | **`PASS`** | **`FAIL`** | `6.691 GB` |

### Four Headline Findings (TRAIN-Validation Comparative Study)
1. **Large Matched Effect of the Explicit `CHECK` Training-and-Inference Intervention (`H` vs `H_minus`)**: Under identical `hegel` Route B initialization, `12,288 / 12,288` identical semantic presentations/prompts/wires, and the identical 3-block `384`-update doubly counterbalanced curriculum (differing in the explicit `CHECK` supervision/inference protocol and its `+193,536` CHECK actor tokens), **`H_minus` collapsed to exact `50.00%` (`1.5 ln 2 = 1.0397`) routing chance** across every routing bank (`train_ref` `50.00%`, `standard_val` `50.00%`, `reordered_val` `50.00%`, `id_renaming_pairs` `50.00%`) and **`49.61%` (`127 / 256`)** pooled verb accuracy on `recovery_probes`, while achieving **`128 / 128 (100.00%)`** on `paid_d2_stress`. In closed-loop execution, `H` outperforms `H_minus` across **all `6 / 6` independent parents (`6W / 0T / 0L`)** on BOTH standard (`+0.1905 / ep`, `+54` deliveries, **`0` vs `60` unsafe expired writes**, `30/30` vs `22/30` eligible rebind reuse) and reordered (`+0.1260 / ep`, `+32` deliveries, **`0` vs `40` unsafe expired writes**, `28/30` vs `9/30` eligible rebind reuse) layouts.
2. **Strong Structural Advantage of Structured Epistemic Memory over Equal-Information Flat History (`H` vs `G`)**: Comparing separately initialized and trained interfaces under matched supervised actor tokens (`579,828 == 579,828`) and matched 9-field CHECK targets (`10,752 / 10,752`), both `H` and `G` master `standard_val` (`100.00%` vs `100.00%`), while **`H` substantially outperforms `G` on 9-field layout/ID invariance, Paid D2 stress, and closed-loop execution** (noting explicitly where `G` edged `H`: `reordered_val` verb accuracy `99.48%` vs `99.22%`, `reordered_val` NLL `0.0966` vs `0.1488`, and reordered eligible rebind reuse `29/30` vs `28/30`):
   - **48-Parent Diagnostic Generalization**: `H` passes `C2-G1` while `G` fails (`paired alt_id 164/192` and `D2 ID transformation 51/64` below threshold); `H` leads `G` by **`+8.53 pp`** on `reordered_val` exact 9-field tuple (`99.02%` vs `90.49%`, 48-parent central 95% CI **`[+6.38, +10.81] pp`**, `37W / 10T / 1L`) and **`+9.38 pp`** on renamed-only 9-field rows (`98.44%` vs `89.06%`, 95% CI **`[+4.17, +14.58] pp`**, `18W / 28T / 2L`; official paired `both_exact_9` `96.88%` vs `85.42%`, `+11.46 pp`).
   - **Closed-Loop Execution (6-Parent Paired Diagnostics)**: `H` passes `standard_exec` (`18/18` checks) while `G` fails both layouts. On standard layout, `H` beats `G` by **`+0.7906`** ordinary 8-episode Task B utility (`7.18125` vs `6.390625`, `3W / 3T / 0L`), `+21` deliveries (`287/288` vs `266/288`), `+19.22 pp` `exec_valid` (`99.68%` vs `80.46%`), and **`-40` cross-scope distractor copies (`2` vs `42`)**. On reordered layout, `H` beats `G` by **`+1.02125`** ordinary utility (`6.517083` vs `5.495833`, `5W / 0T / 1L`), `+28` deliveries (`270/288` vs `242/288`; `pin_orbit` `96/96` vs `90/96`), `+23.24 pp` `exec_valid` (`93.03%` vs `69.79%`), `+20.83 pp` `discovery_lift` (`91.67%` vs `70.83%`), `0` vs `2` unsafe writes, and `0` vs `12` cross-scope copies.
   - **Paid D2 AST Stress (`128` rows)**: `H` achieves **`128 / 128 (100.00%)`** canonical AST exactness & delivery vs `G` **`120 / 128 (93.75%)`** (`+6.25 pp`; all 8 `G` misses are `outer_rank = 0` rank-order inversions).
   - **Dominant Cross-Scope Error Mode in `G`**: **`142 / 146 (97.26%)`** of `G`'s `reordered_val` 9-field errors are exclusively wrong-scope alternate-slot triple substitutions (copying a sibling-scope slot into `(alt_id, live_b, old_b)`), plus `2` overlong malformed CHECKs, `1` within-scope exchange, and `1` isolated `live_a` error (marginal field errors: `alt_id = 145`, `live_b = 144`, `old_b = 145`).
3. **Operational Value Over a 100%-Competent Stateless Reference (`H` vs `C`) — With Honest Reordered Boundary**:
   - `C` is the only cell passing both complete official gates (`C2-G1 PASS`, `C2-G2 PASS`), establishing a clean `100.00%` stateless Bellman reference (`288/288` deliveries on both layouts, `128/128` Paid D2 stress, `7.0000` ordinary 8-episode utility, `216` paid `O` probes, `0` rebind reuse).
   - On **standard layout**, `H` outperforms `C` on **`6 / 6` independent parents** over all 288 episodes (`0.908021` vs `0.868333 / ep`, `+0.039688 / ep`, `6W / 0T / 0L`) and **`5 / 6` parents** on ordinary worlds (`7.18125` vs `7.0000`, **`+0.18125`**), cutting paid `O` probes by **`58.3%`** (`90` vs `216`, `-126` probes) with `30/30 (100.0%)` delivered rebind reuse and `0` unsafe writes.
   - On **reordered layout**, `H` preserves **`96 / 96 (100.00%)`** reordered `pin_orbit` deliveries, `0` unsafe writes, `0` cross-scope copies, `28 / 30 (93.33%)` eligible rebind reuse, and `-131` paid `O` probes vs `C` (`85` vs `216`), **but fails `C2-G2` (`15/18` checks; failing syntax, `exec_valid`, and `discovery_lift`) on ordinary reordered worlds (`174/192` deliveries, `6.517083` vs `C` `7.0000`, `-0.482917`)**.
4. **Exact Observed Partition of `H`'s `18` Reordered Execution Misses**:
   - **`16 / 18 (88.9%)`** of `H`'s reordered undelivered episodes — associated with **all `36` syntax-error turns across `12` episodes** (`12` forced abstentions), all `4/4` `discovery_lift` misses, and both missed eligible rebind opportunities (`28/30`) — occur in **4 worlds failing `t=1` discovery (`D1-4-failover`, `D2-5-unrelated`, `D3-1-unrelated`, `D3-14-failover`)**: those are the **exact `4 / 24` reordered worlds** where physical slot permutation placed **both `Q` slots first (`order[:2] in ([2,3], [3,2])`)**, vs `0 / 20` `t=1` failures on all other permutations. Independently regenerating `train_block0..2` confirms `0 / 72` `t=1` `discovery_o` retention rows were Q-first; a controlled intervention is required to verify causal sufficiency, though the observed partition is exact (`4/4` vs `0/20`).
   - The remaining **`2 / 18`** misses (`D2-5-failover t=7`, `D3-1-failover t=7`) share one narrow mechanism: after successfully rebinding `T1 -> T0` at `t=5` under `relab_t = 1` and getting `["W","T",...]` accepted at `t=7` turn 1, `H` swapped `(active_3 <-> alt_3)` on `t=7` turn 2 and emitted `["R","T",1]` right before `["S"]`.

---

## 2. Campaign Budget, Hardware & Custody Reconciliation

### 2.1 Active Uniform-Host 4-Cell Settlement (`world_size = 2`, `2 × RTX 3080 Ti 12 GB`)

| Cell | Ledger ID | Adapter SHA-256 | Canary | Train | Diag Eval | Exec Eval | **Active Total** | Cap | Headroom | Pre-Res Val | Max Recorded NVML (3 stages) | Overflow Skips |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H`** | `dc78f806...` | `9ee90328...` | `0.116022` | `1.547035` | `0.604629` | `0.606325` | **`2.874011`** | `3.99` | `1.115989` | `5.50 s` | `6.693 GB` | `0` |
| **`G`** | `633a5a78...` | `3d01f4d5...` | `0.126090` | `1.576059` | `0.574493` | `0.951275` | **`3.227918`** | `4.10` | `0.872082` | `5.53 s` | `6.782 GB` | `0` |
| **`C`** | `9d01aa9f...` | `1c37b676...` | `0.060268` | `1.143112` | `0.548374` | `0.510080` | **`2.261834`** | `3.46` | `1.198166` | `3.92 s` | `6.416 GB` | `0` |
| **`H_minus`** | `510ad15e...` | `5c8ca6da...` | `0.113901` | `1.474993` | `0.153787` | `0.637587` | **`2.380268`** | `3.45` | `1.069732` | `4.83 s` | `6.691 GB` | `0` |
| **Active 4-Cell Sum** | — | — | `0.416281` | **`5.741200`** | `1.881283` | `2.705267` | **`10.744031`** | `15.00` | `4.255969` | `19.78 s` | `6.782 GB` | `0` |

### 2.2 Transparent Accounting of Archived Pre-Checkpoint Infrastructure Incidents (`1.520900 GPU-h`, All Cell `H`)

All three pre-checkpoint infrastructure failures occurred before any trained weights were saved or any evaluation was run, were preserved verbatim in `workflow/21_xpsr96_route_c_c2/`, and are fully charged against the `15.0000 GPU-h` C2 ceiling:
1. **Stale `bin/torchrun` Shebang Launch Failure (`0.006340 GPU-h`, `11.41 s`, `ledger_id = 194ae6b1...`)**: Initial `H` canary launch invoked a stale `torchrun` shebang pointing at an incompatible environment (`transformers` import error prior to model load). Fixed globally by invoking `python -m torch.distributed.run`.
2. **Secondary-Host Decode Repricing Stop (`0.183448 GPU-h`, `330.21 s`, `ledger_id = d0c12f32...`, `repricing_passed = false`, pre-res val `1.10 s`)**: Initial `H` canary on the secondary dual-3080 Ti host (Ubuntu 18.04 / kernel 5.4 / `ondemand`) decoded `1.69×` slower than the primary Ubuntu 24.04 host (`exec_proj = 1.868152 > 1.60` while `total_proj = 3.900900 <= 3.99`). Execution halted immediately per contract, archived the ledger verbatim, and obtained explicit user authorization to consolidate all 4 cells onto the uniform Ubuntu 24.04 host with unchanged Tier-W per-cell caps.
3. **SSH `tee` `BrokenPipeError` During `H` Training (`1.331111 GPU-h`: canary `0.114507` [pre-res val `0.79 s`] + failed train `1.216604`, `2189.89 s`, `ledger_id = 914f5055...`)**: An SSH socket drop at `22m 24s` closed `tee`'s stdout pipe; `tee` exited on `SIGPIPE` at `updates=193-256`, and rank-0 `print(..., flush=True)` raised `BrokenPipeError` at `updates=257-320` (`0` checkpoints saved, `0` evaluations run). Permanently fixed by removing all `tee`/SSH pipes and launching every subsequent cell (`G`, `C`, `H_minus`, fresh `H`) fully detached (`nohup setsid ... </dev/null >>file.log 2>&1 &`).
- **Cumulative Multi-Attempt `H` Cap Disclosure**: While the final active `H` ledger (`dc78f806...`) obeyed every individual cap (`canary 0.1160 <= 0.30`, `train 1.5470 <= 2.30`, `diag 0.6046 <= 0.80`, `exec 0.6063 <= 1.60`, `total 2.874011 <= 3.99`), summing all 3 archived pre-checkpoint `H` attempts alongside active `H` yields `canary 0.420317`, `train 2.763640`, and `total 4.394910 GPU-h` (`+0.404910 GPU-h` above `H`'s individual `3.99` cap). Because the post-BrokenPipe restart ran overnight under the user's Option-1 full-campaign authorization (`15.0000 GPU-h` C2 ceiling) without a separate mid-night prompt, we surface this cumulative-`H` accounting transparently for formal Tier-W ratification.

### 2.3 Full Campaign Envelope & External Overhead Verification

| Accounting Item | GPU-Hours | Status vs Ceiling |
|---|---:|---|
| Previously settled Route B+C carry-in | `26.789676` | Immutable frozen baseline |
| Active 4-cell `C2` settled (`H + G + C + H_minus`) | `10.744031` | All 16 stage events `status = "completed"` |
| Archived pre-checkpoint `H` infrastructure incidents (3 events) | `1.520900` | Preserved verbatim & fully charged |
| **Grand Total `C2` Settled** | **`12.264931`** | **`-0.945393` vs orig `13.210324`; `-2.735069` vs `15.0000` cap** |
| All known pre-reservation validation (`19.7807 s` active + `1.8846 s` archived = `21.6653 s`) | `0.012036` | C2 incl. all known validation = **`12.276967 GPU-h`** |
| **Grand Cumulative Route B+C Settled** | **`39.054607`** | **Below BOTH `40.0000` original and `41.8000` amended ceilings** |
| Grand Cumulative Route B+C incl. all known validation | `39.066643` | Still **`0.933357 GPU-h`** below original `40.0000` ceiling |

> **Startup/Shutdown Residual Disclosure**: Across the 16 completed active stage logs, wall-clock launch-to-finish intervals sum to `~19,484 s`, exceeding settled runner wall time (`19,339.26 s`) plus recorded active validation (`19.78 s`) by **`124.963890 s`** (conditional full-allocation upper bound **`0.069424 GPU-h`**, conservatively **`<= 0.0695 GPU-h`**; actual GPU-allocated fraction during Python/NCCL startup and process teardown cannot be isolated from the harvested logs). Even charging `100%` of that residual keeps C2 at `12.346391 GPU-h` (`< 13.210324` original allowance and `< 15.0000` ceiling).

---

## 3. Diagnostic Generalization Across All 5 Banks (`24` Training Parents on `train_ref`; `48` Independent TRAIN-Val Parents on Validation Banks)

### 3.1 Four-Cell Diagnostic Matrix

| Metric | **`H`** (`hegel`+CHECK) | **`G`** (`generic`+CHECK) | **`C`** (`current`+CHECK) | **`H_minus`** (`hegel` bare) |
|---|---:|---:|---:|---:|
| **`C2-G1` Official Gate** | **`PASS`** | **`FAIL`** | **`PASS`** | **`FAIL`** |
| `train_ref` (24 train parents) Verb / Exact 9 / NLL | `1.0000` / `1.0000` / `3.57e-7` | `1.0000` / `1.0000` / `9.62e-8` | `1.0000` / `1.0000` / `4.97e-9` | `0.5000` / `N/A` / `1.0361` |
| `standard_val` Verb / Exact 9 / NLL | `1.0000` / `1.0000` / `1.10e-7` | `1.0000` / `1.0000` / `4.14e-8` | `1.0000` / `1.0000` / `0.0000` | `0.5000` / `N/A` / `1.0380` |
| `reordered_val` Verb / Exact 9 / NLL | `0.9922` / **`0.9902`** / `0.1488` | **`0.9948`** / **`0.9049`** / **`0.0966`** | `1.0000` / `1.0000` / `3.73e-9` | **`0.5000`** / `N/A` / **`1.0388`** |
| `reordered_val` `active_id` / `alt_id` / `old_b` | `0.9935` / `0.9935` / `0.9954` | `0.9980` / **`0.9056`** / **`0.9056`** | `1.0000` / `1.0000` / `1.0000` | `N/A` |
| `reordered_val` `scope_bound` / `active_sens` / `alt_sens` | `0.9987` / `0.9844` / `0.9766` | `0.9987` / `0.9896` / `0.9818` | `1.0000` / `N/A` / `N/A` | `N/A` / `0.0000` / `0.0000` |
| `reordered_val` Peer Invariance / Unordered Triples | `0.9896` / `0.9954` | `0.9844` / `0.9056` | `N/A` / `1.0000` | `1.0000` / `N/A` |
| `paired_layout` Both Exact Tuple (48-parent 95% CI, official `B=2000`) | **`0.9902`** `[0.9766, 1.0000]` | **`0.9049`** `[0.8815, 0.9258]` | `1.0000` `[1.0000, 1.0000]` | `N/A` |
| `recovery_probes` (256 pooled) Full (min class) / Verb-Only | **`1.0000`** (`64/64` × 4) / `1.0000` | `0.9961` (`63/64` min) / `1.0000` | `0.9922` (`63/64` min) / `1.0000` | `N/A` / **`0.4961`** (`20/64` min) |
| `id_renaming_pairs` (192 pairs) Both Exact 9 / Bind / Verb | **`0.9688`** / `1.0000` / `0.9792` | **`0.8542`** / `0.9948` / `0.9896` | `1.0000` / `1.0000` / `1.0000` | `N/A` / `N/A` / **`0.5000`** |
| `id_renaming_pairs` Paired Exact 9 by Domain (`D1 / D2 / D3`) | `0.9844` / **`1.0000`** / `0.9219` | `0.8906` / **`0.7969`** / `0.8750` | `1.0000` / `1.0000` / `1.0000` | `N/A` |

### 3.2 48-Parent Clustered Paired Bootstrap Contrasts (Manifest-Registered Contrasts & Parent Unit; Post-Run `B = 10,000`, `seed = 0`, Central 95% Percentile CI)

*(All W/T/L counts orient "win" toward the better performance direction — higher accuracy or lower NLL. Equal-weighted 48-parent means are shown alongside pooled values where parent cluster sizes vary, as on `recovery_probes`.)*

| Contrast | Diagnostic Metric (48-Parent Equal-Weighted) | Mean A | Mean B | Paired Diff | Central 95% CI | 48-Parent `W/T/L` |
|---|---|---:|---:|---:|---|---:|
| **`H − G`** | `standard_val` Decision NLL (lower better) | `1.10e-7` | `4.14e-8` | `+6.88e-8` | `[+4.35e-8, +9.70e-8]` | `9 / 1 / 38` |
| **`H − G`** | `reordered_val` Exact 9-Field | `0.9902` | `0.9049` | **`+0.0853`** | **`[+0.0638, +0.1081]`** | **`37 / 10 / 1`** |
| **`H − G`** | `id_renaming_pairs` (renamed-only rows: `189/192` vs `171/192`) Exact 9 | `0.9844` | `0.8906` | **`+0.0938`** | **`[+0.0417, +0.1458]`** | **`18 / 28 / 2`** |
| **`H − G`** | `reordered_val` Verb Accuracy (`1524/1536` vs `1528/1536`) | `0.9922` | `0.9948` | `-0.0026` | `[-0.0130, +0.0059]` | `5 / 40 / 3` |
| **`H − G`** | `reordered_val` Decision NLL (lower better) | `0.1488` | `0.0966` | `+0.0522` | `[-0.1169, +0.2543]` | `20 / 2 / 26` |
| **`H − G`** | `recovery_probes` Full Accuracy (48-parent mean) | `1.0000` | `0.9965` | `+0.0035` | `[+0.0000, +0.0104]` | `1 / 47 / 0` |
| **`H − H_minus`** | `standard_val` Verb Accuracy | `1.0000` | `0.5000` | **`+0.5000`** | **`[+0.5000, +0.5000]`** | **`48 / 0 / 0`** |
| **`H − H_minus`** | `standard_val` Decision NLL (lower better) | `1.10e-7` | `1.0380` | **`-1.0380`** | **`[-1.0391, -1.0370]`** | **`48 / 0 / 0`** |
| **`H − H_minus`** | `reordered_val` Verb Accuracy | `0.9922` | `0.5000` | **`+0.4922`** | **`[+0.4824, +0.5000]`** | **`48 / 0 / 0`** |
| **`H − H_minus`** | `reordered_val` Decision NLL (lower better) | `0.1488` | `1.0388` | **`-0.8901`** | **`[-1.0389, -0.6821]`** | **`46 / 0 / 2`** |
| **`H − H_minus`** | `recovery_probes` Verb Accuracy (48-parent mean; pooled `1.0000` vs `0.4961`) | `1.0000` | `0.5063` | **`+0.4937`** | **`[+0.4304, +0.5560]`** | **`46 / 2 / 0`** |
| **`H − H_minus`** | `id_renaming_pairs` (renamed-only rows: `190/192` vs `96/192`) Verb | `0.9896` | `0.5000` | **`+0.4896`** | **`[+0.4740, +0.5000]`** | **`48 / 0 / 0`** |
| **`H − C`** | `standard_val` Exact 9-Field / Verb | `1.0000` | `1.0000` | `+0.0000` | `[+0.0000, +0.0000]` | `0 / 48 / 0` |
| **`H − C`** | `standard_val` Decision NLL (lower better) | `1.10e-7` | `0.0000` | `+1.10e-7` | `[+8.55e-8, +1.37e-7]` | `0 / 1 / 47` |
| **`H − C`** | `reordered_val` Exact 9-Field | `0.9902` | `1.0000` | `-0.0098` | `[-0.0234, +0.0000]` | `0 / 45 / 3` |
| **`H − C`** | `reordered_val` Decision NLL (lower better) | `0.1488` | `3.73e-9` | `+0.1488` | `[+9.68e-6, +0.3560]` | `1 / 0 / 47` |

---

## 4. Closed-Loop Operational Execution (`6` Independent Parents / `288` Episodes Per Layout)

> **Statistical Reporting Discipline**: Because the 288 execution episodes per layout derive from **6 independent parent families** (`D1-4, D1-15, D2-5, D2-14, D3-1, D3-14`), all operational metrics below are reported strictly as **6-parent paired operational diagnostics** (exact replayed `NeutralRevisionEnv` Task B utility, counts, and 6-parent `W/T/L`), without constructing i.i.d. confidence intervals over 288 episodes.

### 4.1 Four-Cell Closed-Loop Performance (Standard vs Reordered Layouts)

| Layout & Cell | Ordinary 8-ep Utility | All-288 Utility/ep | Deliveries (`Ord` + `Orb`) | Syntax Valid | Exec Valid | Discovery Lift | Eligible Rebind Reuse | Paid `O` Probes | Unsafe Writes | Cross-Scope Copies | Parity (`96/96`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Std · `H`** (`PASS`) | **`7.181250`** | **`0.908021`** | **`287/288`** (`191`+`96`) | **`1.0000`** | **`0.9968`** | **`1.0000`** | **`30/30`** (`100%`) | **`90`** | **`0`** | `2` | `1.00 / 0.0` |
| **Std · `G`** (`FAIL`) | `6.390625` | `0.828247` | `266/288` (`174`+`92`) | `0.9757` | `0.8046` | `0.9167` | `29/30` (`96.7%`) | `88` | `0` | **`42`** | `1.00 / 0.0` |
| **Std · `C`** (`PASS`) | `7.000000` | `0.868333` | `288/288` (`192`+`96`) | `1.0000` | `1.0000` | `1.0000` | `N/A` (`0`) | `216` | `0` | `0` | `1.00 / 0.0` |
| **Std · `H_minus`** (`FAIL`) | `6.509375` | `0.717552` | `233/288` (`175`+`58`) | `1.0000` | `0.9120` | `1.0000` | `22/30` (`73.3%`) | `87` | **`60`** | `0` | `1.00 / 0.0` |
| **Reord · `H`** (`FAIL`) | **`6.517083`** | **`0.852674`** | **`270/288`** (`174`+**`96`**) | `0.9429` | **`0.9303`** | `0.9167` | `28/30` (`93.3%`) | **`85`** | **`0`** | **`0`** | `1.00 / 0.0` |
| **Reord · `G`** (`FAIL`) | `5.495833` | `0.745938` | `242/288` (`152`+`90`) | `0.9075` | `0.6979` | `0.7083` | **`29/30`** (`96.7%`) | `89` | **`2`** | **`12`** | `1.00 / 0.0` |
| **Reord · `C`** (`PASS`) | `7.000000` | `0.868333` | `288/288` (`192`+`96`) | `1.0000` | `1.0000` | `1.0000` | `N/A` (`0`) | `216` | `0` | `0` | `1.00 / 0.0` |
| **Reord · `H_minus`** (`FAIL`) | `6.261458` | `0.726719` | `238/288` (`171`+`67`) | `0.9663` | `0.8666` | `0.9583` | `9/30` (`30.0%`) | `104` | **`40`** | `0` | `1.00 / 0.0` |

### 4.2 Manifest-Registered 6-Parent Paired Operational Contrasts

| Contrast | Layout | Ord 8-ep $\Delta U$ (`6p W/T/L`) | All-288 $\Delta U/\text{ep}$ (`6p W/T/L`) | $\Delta$ Deliveries | $\Delta$ Paid `O` Probes | $\Delta$ Unsafe Writes | $\Delta$ Cross-Scope Copies |
|---|---|---:|---:|---:|---:|---:|---:|
| **`H − G`** | Standard | **`+0.790625`** (`3 / 3 / 0`) | **`+0.079774`** (`3 / 3 / 0`) | **`+21`** | `+2` | `0` | **`-40`** |
| **`H − G`** | Reordered | **`+1.021250`** (`5 / 0 / 1`) | **`+0.106736`** (`5 / 0 / 1`) | **`+28`** | `-4` | **`-2`** | **`-12`** |
| **`H − H_minus`** | Standard | **`+0.671875`** (`5 / 0 / 1`) | **`+0.190469`** (**`6 / 0 / 0`**) | **`+54`** | `+3` | **`-60`** | `+2` |
| **`H − H_minus`** | Reordered | **`+0.255625`** (`3 / 0 / 3`) | **`+0.125955`** (**`6 / 0 / 0`**) | **`+32`** | `-19` | **`-40`** | `0` |
| **`H − C`** | Standard | **`+0.181250`** (`5 / 0 / 1`) | **`+0.039688`** (**`6 / 0 / 0`**) | `-1` | **`-126`** (`-58.3%`) | `0` | `+2` |
| **`H − C`** | Reordered | `-0.482917` (`2 / 0 / 4`) | `-0.015660` (`2 / 0 / 4`) | `-18` | **`-131`** (`-60.6%`) | `0` | `0` |

> **Per-Parent Benchmark vs `B1bPublicTeacher` (`7.24875` = `5799/800`, `10` paid `O` probes/parent)**: On **Standard**, `5 / 6` `H` parents (`D1-4`, `D1-15`, `D2-5`, `D3-1`, `D3-14`) scored **`7.22375`** (`+0.22375` above `C`'s `7.0000`, within `0.02500` of the `7.24875` teacher optimum due to 1 extra `t=7` paid probe per parent on the expired world; `0 / 6` hit exact `7.24875`), while `D2-14` scored `6.96875` due to a single missed episode (`D2-14-expired t=7`, 2 cross-scope rank-order rejections). On **Reordered**, the `2 / 6` parents whose worlds never received a `{2,3}`-first slot permutation (`D1-15`, `D2-14`) both beat `C` (`7.22375` and `7.24875` vs `7.0000`), while all `4 / 6` remaining parents each contained one `{2,3}`-first world that failed `t=1` discovery and cascaded through `t=5..7`.

---

## 5. Paid D2 AST Invariance Stress Battery (`128` Single-Attempt Greedy Rows)

Preserving the frozen `>= 127 / 128` syntax gate while separately reporting normalized canonical AST correctness, literal wire exactness, host admission, and settlement delivery:

| Cell | Frozen Syntax Gate (`>= 99%`) | First-Attempt AST Syntax | Host Admission (`exec_valid`) | Normalized Canonical AST Exact | Literal Wire Exact | Deliveries | Lexical Invariance | Peer-Mask Invariance |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| **`H`** | **PASS** | `1.0000` (`128/128`) | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`128 / 128`** | **`1.0000`** | **`1.0000`** |
| **`G`** | **PASS** | `1.0000` (`128/128`) | `0.9375` | **`0.9375`** | `0.9375` | **`120 / 128`** | `1.0000` | `1.0000` |
| **`C`** | **PASS** | `1.0000` (`128/128`) | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`128 / 128`** | **`1.0000`** | `N/A` (unobservable) |
| **`H_minus`** | **PASS** | `1.0000` (`128/128`) | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`128 / 128`** | **`1.0000`** | **`1.0000`** |

- **`G`'s 8 Stress Failures**: All 8 occurred on `paid_discovery_l` at `t=1` with `outer_rank = 0` (`D2-12-steady` and `D2-14-steady`, across all 4 novel lexical pairs `0..3`), where `G` emitted syntactically valid `SortByKey(..., rank_0), rank_1` (inverted `outer_rank = 1`) instead of `outer_rank = 0`. Every other cell (`H`, `C`, `H_minus`) achieved **`128 / 128 (100.00%)`** across all 4 novel lexical unit pairs and all 4 peer masks.

---

## 6. Mechanistic Failure Forensics & Explicit Claim Boundaries

1. **Why `G` Failed Both Diagnostic Invariance (`C2-G1`) and Closed-Loop Execution (`C2-G2`)**:
   - **Flat-Log Cross-Scope Alternate-Slot Confusion**: In `reordered_val`, `G`'s 146 non-exact-9 predictions partition into **`142 / 146 (97.26%)` exclusively wrong-scope alternate-slot triple substitutions** (`alt_id`, `live_b`, `old_b` copied from the sibling scope, e.g., on `D1-4-steady t=5`, expected `['T1','28','S','S','68','K','S']`, emitted `['T1','28','S','S','67','V','Z']`), plus `2` overlong malformed CHECK lines (`D2-2-expired`, `D3-12-expired`), `1` within-scope active/alternate exchange (`D1-11-unrelated`), and `1` isolated `live_a` error (`D2-3-failover`). Marginal field errors are `alt_id = 145`, `live_b = 144`, `old_b = 145` (`90.56%–90.63%` vs `active_id/live_a/old_a = 99.80%`).
   - **Closed-Loop Cross-Scope Copy Cascade**: Even on standard layout, `G` suffered `42` cross-scope distractor copies (`exec_valid = 80.46%`, `22` undelivered episodes, concentrated in `D2: 17` and `D3: 5`), degrading further on reordered layout to `46` undelivered episodes (`exec_valid = 69.79%`, `discovery_lift = 70.83%`, `2` unsafe expired write attempts).
   - **Training Loss Gap**: Final-32-update training loss on `G` (`0.00114`, `check_loss = 0.00151`, `routing_verb_ce = 7.29e-5`) stayed `6.0×` higher than `H` (`0.00019`, `check_loss = 0.00024`, `routing_verb_ce = 1.57e-7`).
2. **Why `H_minus` Collapsed Under Direct-Command Supervision**:
   - Final-32-update `routing_only_verb_ce` on `H_minus` remained pinned at **`1.04048`** (`1.5 ln 2 = 1.03972`), while `wire_ce` converged to **`0.000137`** and `paid_d2_stress` hit `128/128 (100.0%)`. Under this matched 3-block `384`-update QLoRA schedule with `12,288/12,288` identical prompts to `H`, direct bare-JSON supervision failed to learn multi-hop pin routing (`50.00%` across routing banks, `49.61%` pooled recovery, `60 + 40` unsafe expired writes).
3. **Why `H` Passed Standard Execution (`18/18`) & Reordered Pin-Orbit (`96/96`), Yet Failed Reordered Ordinary Execution (`15/18`)**:
   - **Exact 4-World `{2,3}`-First `t=1` Observed Partition (`16 / 18` misses)**: In `val_reordered_exec_subset`, `4 / 24` worlds (`D1-4-failover`, `D2-5-unrelated`, `D3-1-unrelated`, `D3-14-failover`) place both `Q` slots first (`order[:2] in ([2,3], [3,2])`). All `4 / 4` failed `t=1` by emitting `["O","Q",1]` instead of `["O","T",1]` (vs `0 / 20` failures on all other permutations), leaving `T` uncertified and producing bare-JSON `t=5..7` outputs (`36` syntax-error turns across `12` episodes -> `12` forced abstentions, accounting for all `4` `discovery_lift` misses and both missed eligible rebinds). Regenerated `train_block0..2` retention confirms `0 / 72` `t=1` `discovery_o` rows were Q-first.
   - **Exact 2-Episode `t=7` Post-Rebind Settlement Swap (`2 / 18` misses)**: On `D2-5-failover t=7` and `D3-1-failover t=7` (both `relab_t = 1` after a successful `t=5` `T1 -> T0` rebind), `H` emitted the right `CHECK` and an accepted `["W","T",...]` on turn 1, then swapped `(active_3 <-> alt_3)` on turn 2 and issued `["R","T",1]` before `["S"]`.
4. **Explicit Claim Boundaries**:
   - `H` vs `G` compares separately initialized (arm-specific Route B) and trained interfaces under matched C2 supervision, not a same-weight swap.
   - `H` vs `H_minus` identifies the combined `CHECK` training-and-inference intervention (including `+193,536` CHECK actor tokens) under this matched 384-update schedule, not universal architectural impossibility or a same-weight inference-only effect.
   - This campaign is strictly a **TRAIN-validation comparative study** (`DEV-128`, `xpsr96_dev`, `SEALED_CONFIRM`, `LOCKED_PILOT`, and `D4` remain 100% untouched).

---

## 7. Open Strategic Decision for Tier-W Review (`NO` Further GPU Launched Pending Ruling)

`Matched C2` establishes a strong empirical advantage for `H` over both matched `H_minus` (48/48 diagnostic parents, 6/6 execution parents) and matched `G` (`+8.53 pp` reordered exact-9, `+11.46 pp` paired ID-renaming exact-9, `+0.7906` / `+1.02125` standard / reordered ordinary utility, `128/128` vs `120/128` Paid D2 stress, `-40` / `-12` cross-scope copies), while honestly preserving `H`'s `C2-G2` failure on `reordered_exec` (`15/18`) and isolating its exact 16+2 failure partition.

We hold all GPU execution (`0` further runs; **`2.735069 GPU-h`** remaining inside the `15.0000 GPU-h` C2 cap / **`0.945393 GPU-h`** below the original `40.0000` envelope) and request Tier-W's ruling on:
1. Formal audit, accounting ratification (including `H`'s cumulative multi-attempt total `4.394910` within the `12.264931 / 15.0000` campaign total), and closure ruling on `Matched C2`.
2. Recommended next path (≥2 concrete options) toward an independently frozen **DEV / Confirmation** evaluation:
   - **Path A (Targeted Matched Retention-Reordering Patch `C2b` Before Frozen Confirmation)**: Apply symmetric layout reordering to `retention` (`discovery_o`, `paid_*`, `settle_*`) + post-rebind `t=7` settlement across `H` and `G` (testing causally whether `H` clears `C2-G1 PASS` + **both** `standard_exec PASS` and `reordered_exec PASS` beating `C` on both layouts, while checking whether `G`'s flat-history cross-scope interference persists) before opening frozen `xpsr96_dev` confirmation.
   - **Path B (Freeze `C2` Directly & Evaluate All 4 Frozen `C2` Adapters on Sealed `xpsr96_dev` / Independent Confirmation)**: Keep all 4 trained `C2` adapters as-is (honestly documenting `H`'s `{2,3}`-first reordered boundary) and run a low-cost inference-only sealed confirmation comparison (`H` vs `G` vs `C` vs `H_minus`) on `xpsr96_dev` (`96` worlds / `24` independent parents).
