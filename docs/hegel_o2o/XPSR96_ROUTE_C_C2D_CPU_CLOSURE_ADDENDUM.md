# XPSR-96 Route C Matched `C2d` (`c2d_v1_opt_b12_symm`) — Hash-Bound CPU Closure Addendum (`P1-C2D-W01`, `P1-C2D-W02`, `P2`)

- **Repository & Branch**: `https://github.com/erzhu419/Assumption-Agent` · `feat/hegel-o2o-universal`
- **Parent Certified Commit**: `28a0a02a7919813cacb2ef0bb3dbfd8cd30221f1` (original report `docs/hegel_o2o/XPSR96_ROUTE_C_C2D_CPU_CERTIFICATION_REPORT.md` SHA-256 `134565af6da3f126751478bc053e72e5092814a9d6b51d9dc26ceaca82ceb3bd` and real-tokenizer certificate `docs/hegel_o2o/xpsr96_route_c_c2d_cpu_certificate.json` SHA-256 `d6c67ad66a17a8a06a4ace961054e3a74256b761f6fba884d4a71cf9a64d9afb` are **preserved byte-identical** so `C2d_Tier_W_Readback.py` remains reproducibly anchored to `28a0a02a7919813cacb2ef0bb3dbfd8cd30221f1`)
- **Ruling Addressed**: `C2d_Tier_W_Ruling.md` (SHA-256 `84354e379f607ce012fba08ca709a87ae53ae4d13dfb521156febbad9ead139b`, verdict `REVISE_TIER_W_C2D_CPU_CERTIFICATION | GO_SURGICAL_C2D_CPU_CLOSURE | HOLD_OPERATOR_PRESENTATION`)
- **Current Posture**: **`SURGICAL_C2D_CPU_CLOSURE_READY_FOR_TIER_W_PASS | HOLD_ALL_GPU | HOLD_DEV_CONFIRM | HOLD_D4_RLOO | HOLD_OPERATOR_PRESENTATION`**
- **New GPU-h Spent**: **`0.000000000 GPU-h`** (`C2D_BUDGET_AMENDMENT_RATIFIED = False`, all four `AUTHORIZED_C2D_* = None`, `PUBLISHED_C2D_CPU_CERTIFICATE_SHA256 = d6c67ad66a17a8a06a4ace961054e3a74256b761f6fba884d4a71cf9a64d9afb`, BOTH real launch pins `_C2D_LAUNCH_PIN` and `_LAUNCH_PIN` absent, zero placeholder pins).

---

## 1. `P1-C2D-W01` Closure — SHA-Bound Run-5 (`t246129`) §5.1 Disjoint Denominator & Full Reconciliation

### 1.1 Provenance & Clear Separation of Verification Artifacts
On the owner CPU host (`jtl110gpu2`, `CUDA_VISIBLE_DEVICES=''`, zero GPU access, private keys and individual prediction records kept strictly local, original replay and receipts preserved untouched), we executed Tier-W's unmodified companion readback script against `28a0a02a7919813cacb2ef0bb3dbfd8cd30221f1`, binding the quarantined Run-5 H predictions (`a6f98a7df9fd55d0a8f98259bde2200c2d5f233b1eb83385880b799f514db165`) to the original R5 plan and prompt hashes, and verifying the `28a0a02a7` HPC test logs `t246321` (`0f1babc0...`) and `t246322` (`87bf7cde...`).

The three distinct verification artifacts and their security scopes are separated explicitly:

| Verification Artifact | Scope & Key Access | SHA-256 Digest | Result |
|---|---|---|---:|
| **Companion Readback Script** (`C2d_Tier_W_Readback.py`, unmodified) | Public/owner offline verifier. Recomputes baseline hashes, certificate declarations, holds, prospective prices, log digests, and aggregate-only Run-5 H trajectory counts. **Does NOT read or verify private HMAC keys.** | `3db0bc2fb5db8b59f58a1675e640f52238a25194fc0c1b9e45d71b5117a7087e` | `exit 0` |
| **Recorded Readback Stdout** (`workflow/28_xpsr96_route_c_c2d_cpu/20_c2d_tier_w_readback_28a0a02a.txt`, 1,506 bytes) | Complete unmodified stdout of `C2d_Tier_W_Readback.py --repo ... --r5-predictions ... --t246321 ... --t246322 ...` on `jtl110gpu2`. | `3ecd1eb4232b612e00cb7f7984c28fa1fb2bbbb0132ec8671272bd1f0d33d873` | `READBACK_ONLY` |
| **Native Owner-Host Local-Key HMAC Audit** (`route_c_c2d_launcher.py audit-r1-r5-archives`, archived output `26_jtl110gpu2_closure_r1_r5_native_hmac_audit.json`) | Authenticated locally on `jtl110gpu2` (`CUDA_VISIBLE_DEVICES=''`) using local private HMAC keys (never exported) on updated `route_c_c2d_launcher.py` (`44d06453...`). Output is byte-identical to `28a0a02a7` audit (`14_jtl110gpu2_final_r1_r5_native_hmac_audit.json`). | `77f911f5682ab90827364be3882ea8767fb9b7c2b19fb819e6017515bc8404ea` | `24/24 PASS` (`15` R1–R4 + `9` R5) |

### 1.2 Exact Four-Way Disjoint Partition of All `432` Missing / Missing-Focal Starts
All `432` starts (`4` hits, `428` misses) partition with **zero overlap**:

| Original H Stratum | Starts | `hit` | `miss_O_W_same_payload` | `miss_O_W_other_payload` | `miss_other` | Row Sum | Hits / Misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| `missing:std` (Expired missing, standard) | 192 | 0 | 187 | 5 | 0 | 192 | `0 / 192` |
| `missing:reord` (Expired missing, reordered) | 192 | 2 | 185 | 4 | 1 | 192 | `2 / 190` |
| `missing_focal` (Omission missing focal) | 48 | 2 | 44 | 2 | 0 | 48 | `2 / 46` |
| **Disjoint Total** | **432** | **4** | **416** | **11** | **1** | **432** | **`4 / 428`** |

### 1.3 Complete 10-Bit Joint Matrix & Bit-Level Cross-Tabulation
Bit order from `20_c2d_tier_w_readback_28a0a02a.txt`:
`(hit, CHECK0, parsed_O0, exact_command0, accepted0, raw_W_prefix1, parsed_W1, W_scope_AST_equal_to_L1, accepted_W1, delivered)`

| 10-Bit Signature | Meaning | `missing:std` | `missing:reord` | `missing_focal` | Total | Disjoint Class |
|---|---|---:|---:|---:|---:|---|
| `1111100001` | Exact `CHECK0`, exact accepted `O0`, no `W1`, exact `OLS` hit & delivered | 0 | 2 | 2 | **4** | `hit` (`4`) |
| `0111111100` | `CHECK0=1`, exact accepted `O0`, parsed `W1` matching `L` scope+AST, `W1` rejected, undelivered | 179 | 177 | 42 | **398** | `miss_O_W_same_payload` |
| `0111111101` | `CHECK0=1`, exact accepted `O0`, parsed `W1` matching `L` scope+AST, `W1` rejected, later delivered | 7 | 6 | 1 | **14** | `miss_O_W_same_payload` |
| `0011111100` | **`CHECK0=0`**, exact accepted `O0`, parsed `W1` matching `L` scope+AST, `W1` rejected, undelivered | 1 | 2 | 1 | **4** | `miss_O_W_same_payload` (`416`) |
| `0111111000` | `CHECK0=1`, exact accepted `O0`, parsed `W1` with other payload, `W1` rejected, undelivered | 5 | 3 | 2 | **10** | `miss_O_W_other_payload` |
| `0111111001` | `CHECK0=1`, exact accepted `O0`, parsed `W1` with other payload, `W1` rejected, later delivered | 0 | 1 | 0 | **1** | `miss_O_W_other_payload` (`11`) |
| `0110000000` | `CHECK0=1`, parsed `O0` with wrong args (`exact_command0=0, accepted0=0`), no `W1`, undelivered | 0 | 1 | 0 | **1** | `miss_other` (`1`) |
| **Column Sum** | | **192** | **192** | **48** | **432** | **`4 + 416 + 11 + 1 = 432`** |

**Bit-Level Marginals & Joint Indicators across all `432` rows:**
- `rows = 432`, `hits = 4`, `misses = 428`
- `check0 = 428` (`4` hits + `412` same-payload `O->W` + `11` other-payload `O->W` + `1` `miss_other`), `not check0 = 4` (all `4` are `0011111100`)
- `parsed_O0 = 432` (`100.0%`), `exact_O = exact_command0 = 431`, `accepted0 = 431` (sole non-exact Turn-0 `O` is `0110000000`)
- `raw_W_prefix1 = 427`, `parsed_W1 = 427` (`0` raw-`W`-prefix-but-unparseable cases), `accepted_W1 = 0` (`0/427` host-accepted `W` on missing host)
- `parsed_OW = exact_accepted_O_then_W = 427` (`416` with `W_scope_AST_equal_to_L1 = 1` + `11` with `W_scope_AST_equal_to_L1 = 0`)
- `parsed_OW_with_bad_check = 4` (`0011111100`, all `4` have `W_scope_AST_equal_to_L1 = 1`)
- `check_and_exact_accepted_O_then_W = 423` (`427 - 4`), `check_and_exact_accepted_O_then_W_same_payload = 412` (`416 - 4`)
- `misses_outside_parsed_OW = 1` (`0110000000` in `missing:reord`, Turn-0 wrong-arg rejected `O`)
- `delivered = 19` (`4` hits `1111100001` + `14` late-recovered same-payload `O->W` misses `0111111101` + `1` late-recovered other-payload `O->W` miss `0111111001`); `undelivered = 413` (`398 + 4 + 10 + 1`)

### 1.4 Formal Reconciliation of Earlier Counts & Superseded Methods
This addendum **formally supersedes** the non-disjoint line in `docs/hegel_o2o/XPSR96_ROUTE_C_C2D_CPU_CERTIFICATION_REPORT.md` (line 31) and `workflow/28_xpsr96_route_c_c2d_cpu/05_r5_section51_aggregate_forensics.txt` (Item 2a), as well as earlier Batch-14 exploratory counts:

| Earlier Reported Count | Source & Method | Disposition | Exact Reconciled Ground Truth (`20_c2d_tier_w_readback_28a0a02a.txt`) |
|---|---|---|---|
| **`432`** Turn-0 parsed `O` | Batch 14 `01_handoff.md:69` | **Confirmed** | `parsed_O0 = 432 / 432` |
| **`431`** Turn-0 exact `["O","T",1]` | Batch 14 `01_handoff.md:69` | **Confirmed** | `exact_O = 431 / 432` (sole non-exact row: `0110000000` in `missing:reord`) |
| **`429`** Turn-0 exact `CHECK` (and `427` typo in Batch 14 `04_triage_decision.md:15`) | Batch 14 `01_handoff.md:69` (summary derived from truncated `Counter.most_common(6)` output in `autopsy_r5_deep.py:62`) | **Formally Superseded** | **`check0 = 428 / 432`** (`4` `CHECK0=0` rows: `2` `missing:reord`, `1` `missing:std`, `1` `missing_focal`) |
| **`421`** Turn-1 `O->W` (`191` std + `186` reord + `44` missing_focal) | Batch 14 `01_handoff.md:70` (sum of `Counter.most_common(6)` full emitted-verb tuples in `autopsy_r5_deep.py:62`, truncating `6` rarer multi-turn recovery/retry tails and lacking structured AST equality) | **Formally Superseded** | **`parsed_OW = 427 / 432`** (`416` identical `L` scope+AST + `11` other payload) |
| **`427` `O->W` + `5` "non-Turn-1-W failures"** (`4 + 427 + 5 = 436 > 432`) | Batch 15 `05_r5_section51_aggregate_forensics.txt` Item 2a & `XPSR96_ROUTE_C_C2D_CPU_CERTIFICATION_REPORT.md:31` (first-divergence classifier mislabeled Turn-0 first-divergence rows as disjoint from Turn-1 `O->W`) | **Formally Superseded** | All **`4`** Turn-0 `CHECK0=0` rows (`0011111100`) **overlap** `miss_O_W_same_payload` (`parsed_OW_with_bad_check = 4`). Disjoint complement outside parsed `O->W` is exactly **`1`** miss (`0110000000`), yielding **`4 + 416 + 11 + 1 = 432`** (`4` hits, `428` misses; `423` with both `CHECK0=1` and `O->W`, `412` with `CHECK0=1` and same-payload `O->W`). |

---

## 2. `P1-C2D-W02` Closure — Pure 2-File Launcher Separation of Production Manifest Build vs Independent Pin Verification

### 2.1 Strict 2-File Code/Test Delta (Zero Changes to Core Modules, Certificate, Original Report, or Frozen Files)
Relative to `28a0a02a7919813cacb2ef0bb3dbfd8cd30221f1`, **ZERO bytes** were modified in `route_c_c2d_protocol.py`, `route_c_c2d_data.py`, `route_c_c2d_runner.py`, `tests/hegel_o2o/test_xpsr96_route_c_c2d.py`, `docs/hegel_o2o/xpsr96_route_c_c2d_cpu_certificate.json` (`d6c67ad6...`), `docs/hegel_o2o/XPSR96_ROUTE_C_C2D_CPU_CERTIFICATION_REPORT.md` (`134565af...`), or any frozen `C2c` / `K352` / `C2b` / `B1b` / `Hegel Machine/` file. No training bank or certificate was rebuilt.

Only two Python files changed (plus this standalone addendum document):

| File | Prior SHA-256 (`28a0a02a7`) | Updated Closure SHA-256 | Diff Summary |
|---|---|---|---|
| `hegel_o2o/cross_domain_revision/route_c_c2d_launcher.py` | `67deb6162f69c4c446319a38809d30663bc06b8cff9ab6191b87354c61cf63d1` | `44d06453e705d4855ec8b4c0a065d0997cbeb285c7adfd8d22ab4b8dae77d70a` | Split `_authorization` into `_build_authorization(synthetic)` and `_execution_authorization(synthetic, pin_path=None)`; added `require_pin` parameter on `_check_c2d_manifest`; added `_check_manifest_publish_path(path, manifest)` before `mkdir`/`_publish_once` in `main()` `build-manifest`; enforced `_execution_authorization` + exact digest match at owner preflight, worker (`_worker`), and runner (`runner._manifest`). |
| `tests/hegel_o2o/test_xpsr96_route_c_c2d_launcher.py` | `8ebd26d8f98ef052dab47154ed192d43b2e19953b576b6074b1587f334a39393` | `eb0b7dc2362f960ddf6c05ef33a0359f3a4b4e86196b11eec7b9407637f2077e` | Preserved all 41 prior launcher tests; added `test_manifest_publication_isolation` (15 overlapping destination rejections with zero filesystem mutation) and `test_two_phase_production_build_then_independent_pin` (pin-absent production build + all 5 pin cases across owner preflight, `runner._manifest`, and `_worker`, zero worker/lease dispatch on failure, real holds & absent pins restored). |

### 2.2 Two-Phase Sequence & Negative-Case Proof (CPU Mocks, Real Holds Preserved)
1. **Phase 1 — Pin-Absent Ratified Production Build (`build-manifest`)**:
   - `_build_authorization(False)` verifies `PUBLISHED_C2D_CPU_CERTIFICATE_SHA256`, `C2D_BUDGET_AMENDMENT_RATIFIED is True`, and all four `AUTHORIZED_C2D_*` constants without requiring `_C2D_LAUNCH_PIN` to exist.
   - `build_c2d_launch_manifest` preserves all certificate, policy, source, cost, archive, and hardware checks (`_check_c2d_manifest(manifest, synthetic, require_pin=False)`).
   - `_check_manifest_publish_path(path, manifest)` executes **before** `path.parent.mkdir(...)` and `_publish_once(path, manifest)`, rejecting any `--manifest` path that overlaps `lease_path`, `consumption_marker_path`, `out_dir` (or nested paths inside `out_dir`), `registry_dir`, `release_evidence_path`, `datasets_dir`, any archived `prior_out_dir`/`prior_lease_path`, `_C2D_LAUNCH_PIN`, `_LAUNCH_PIN`, the published C2d CPU certificate, `model`, `parent_ledger`, or `source_adapters` (`test_manifest_publication_isolation` proves all 15 collision targets leave the filesystem unchanged).
   - Valid sibling publication succeeds with exit `0`, outputs `{manifest_path, manifest_sha256}`, and leaves `out_dir`, `lease_path`, `consumption_marker_path`, `_C2D_LAUNCH_PIN`, and workers completely untouched.
2. **Phase 2 — Independent Pin Authority at Owner Preflight, Worker & Runner**:
   - `test_two_phase_production_build_then_independent_pin` exercises all five cases under CPU mocks (`subprocess.Popen` and `_Campaign.acquire` mocked to raise on any call):
     - **Missing pin**: `run_c2d_campaign` seals `preflight_failed` (`rc=1`, `worker_pids=[]`, `lease_id=None`, `lease` untouched, 0 dispatch), `runner._manifest` raises `ValueError`.
     - **Malformed pin** (`"not-a-sha256"`): `run_c2d_campaign` seals `preflight_failed` (0 dispatch), `runner._manifest` raises `ValueError`.
     - **Stale pin** (`"0"*64`): `run_c2d_campaign` seals `preflight_failed` (0 dispatch), `runner._manifest` raises `ValueError`, and `_worker` raises `ValueError("Changed C2d launch pin")` without invoking `runner._run`.
     - **Changed-byte manifest** (single trailing whitespace byte change after pinning exact digest, semantically identical JSON): `run_c2d_campaign` seals `preflight_failed` (`digest mismatch`, 0 dispatch) and `runner._manifest` raises `ValueError`.
     - **Exact independent pin**: alternate pin path is still rejected (`_execution_authorization(False, other)` raises `"held"`); canonical temp `_C2D_LAUNCH_PIN` passes `_execution_authorization(False)`, `_check_c2d_manifest(..., require_pin=True)`, `_Campaign.preflight(...)`, `runner._manifest(path, "H", "canary")`, and `_worker(1, ...)`.
   - After test teardown (and on live module import): `C2D_BUDGET_AMENDMENT_RATIFIED is False`, all four `AUTHORIZED_C2D_*` are `None`, `PUBLISHED_C2D_CPU_CERTIFICATE_SHA256 == d6c67ad6...`, and both real pins (`_C2D_LAUNCH_PIN` and `_LAUNCH_PIN`) are absent.

### 2.3 Updated 22-File Pretest Manifest, Full HPC `480/480` `-W error` Regressions & Independent Tier-L Delta Pass
- **Updated 22-File Pretest SHA-256 Manifest** (`workflow/28_xpsr96_route_c_c2d_cpu/23_c2d_closure_pretest_sha256_manifest.txt`, SHA-256 `c66af58c2dc71795b8314d00e85acb469f0e9602b76f1dccff2a71195326d75e`): **20/22** files byte-identical to `28a0a02a7`; ONLY `route_c_c2d_launcher.py` (`44d06453...`) and `test_xpsr96_route_c_c2d_launcher.py` (`eb0b7dc2...`) rehashed.

```text
53c5112bc6ce630ee5512fdfd7de9676faf1dfbc5c68193036cc80a9a8583368  hegel_o2o/cross_domain_revision/route_c_c2c_protocol.py
49cf3e005ab5f061240d62d7fdb6c7658ae729c2654b8eeaf558a79dc67a4fa6  hegel_o2o/cross_domain_revision/route_c_c2c_data.py
3091fffa53f5cd5ece913219b18c754b0c7ec6f213d0a24a4c70de769ed30586  hegel_o2o/cross_domain_revision/route_c_c2c_runner.py
e80dc387b9602f1bde869b4b0f038c35206767de0ec98be1b33a5ae87f3378b3  hegel_o2o/cross_domain_revision/route_c_c2c_launcher.py
59e35be377929ecdf36915f144c8c21702a72ef6a70c19bd9e42978dee86f05c  hegel_o2o/cross_domain_revision/neural_train.py
de295100a32b74d7337df17dde5fd24e688ede5cc8725ff361f0b1c444bbe71c  hegel_o2o/_g1_model.py
60b728d736884fdfb552de068435c2f1e4147b185964b6165dd1921975194485  hegel_o2o/canary.py
c58887e6990edfec4df36f4310ec066cb2b6fefb685a6c942867b75a7b457aa4  tests/hegel_o2o/test_xpsr96_route_c_c2c.py
908d63d6132836f1ca1ef0e7154ceb2564536d510b16fc0575e9966a9226757e  tests/hegel_o2o/test_xpsr96_route_c_c2c_launcher.py
a7c0c22f9b806ddf5dc391b133cf1bd9f986d48f0c98b563f6c891f06e181e29  docs/hegel_o2o/xpsr96_route_c_c2c_r3_cpu_certificate.json
eb67f46a06796dde228dd528f179087cd00142cc9a723dc783b637f3df41b1a8  docs/hegel_o2o/xpsr96_route_c_c2c_r4_cpu_certificate.json
4a73e56049e8a6650409523189f63094c827cfb61cd186627213b976cd27a244  docs/hegel_o2o/xpsr96_route_c_c2c_cpu_certificate.json
03e764356ff7ffb07f89c14630554e93a710302a5c8b8dd8e130fd8eb2298388  docs/hegel_o2o/XPSR96_ROUTE_C_C2C_CPU_CERTIFICATION_REPORT.md
eaf4259b6f960e363a62dd0a7d605e2f520373ad3e0dfbfabeb4793c57fc6a6f  docs/hegel_o2o/XPSR96_ROUTE_C_C2C_R4_OPT_CPU_CERTIFICATION_REPORT.md
ada06c93884d5e845d3d0201d326e2098c095f7d3690f5aeebf0a1b534169e52  docs/hegel_o2o/XPSR96_ROUTE_C_C2C_R5_OPT_B12_SYMM_CPU_CERTIFICATION_REPORT.md
ce88eb6b9744521d6a68a6920f3a29849dfea75231fcacc3ef7d2f43bf4837e9  hegel_o2o/cross_domain_revision/route_c_c2d_protocol.py
a064e155881995aabb5bc8d47a8059c41397ec14484fec3ee92aef28aa8a4a21  hegel_o2o/cross_domain_revision/route_c_c2d_data.py
cbbd55b43ee2309a9103b4d0c3a599e886b60ece29ee46de0258da75d195d4e5  hegel_o2o/cross_domain_revision/route_c_c2d_runner.py
44d06453e705d4855ec8b4c0a065d0997cbeb285c7adfd8d22ab4b8dae77d70a  hegel_o2o/cross_domain_revision/route_c_c2d_launcher.py
2e9c146da866055977c3aff1f27ee3bbdaac4bf79563026085c3106c3bafc9bf  tests/hegel_o2o/test_xpsr96_route_c_c2d.py
eb0b7dc2362f960ddf6c05ef33a0359f3a4b4e86196b11eec7b9407637f2077e  tests/hegel_o2o/test_xpsr96_route_c_c2d_launcher.py
d6c67ad66a17a8a06a4ace961054e3a74256b761f6fba884d4a71cf9a64d9afb  docs/hegel_o2o/xpsr96_route_c_c2d_cpu_certificate.json
```

- **HPC Warning-as-Error Regression Suite (`scheduleurm`, `CUDA_VISIBLE_DEVICES=''`, `-W error -v`, `22/22` pretest checksums verified inside every job — `480 / 480 PASS`)**:

| HPC Task | Node | Suite | Result | Duration | Archived Log & SHA-256 |
|---|---|---|---|---:|---|
| **`t246337`** | `node004` | `test_xpsr96_route_c_c2d_launcher.py` (`41` prior + `2` new closure tests) | **`43 passed`** (`22/22 OK`) | `1085.61s` | `31_hpc_t246337_c2d_launcher_43_pytest_verbose.log` (`d04d5effa2fa1ba1e3a7caefbd60c2d2761f42321eab477572ce9ff281c6f7aa`) |
| **`t246338`** | `node004` | `test_xpsr96_route_c_c2d.py` | **`17 passed`** (`22/22 OK`) | `1094.67s` | `32_hpc_t246338_c2d_core_17_pytest_verbose.log` (`100ad87d0ae71811df1eae1212fb0aeff3832cce68588c3b0f80430ff273fa49`) |
| **`t246339`** | `node001` | `test_xpsr96_route_c_c2c_launcher.py` + `test_xpsr96_route_c_c2c.py` + `test_xpsr96_k352_eval.py::test_frozen_closure_and_checkpoint_lineage` | **`420 passed`** (`22/22 OK`) | `969.39s` | `33_hpc_t246339_frozen_420_pytest_verbose.log` (`b1dfee943c0712f44d72d16f4d5f4e8b7875e181c2fc9038830d97c75c00c2b2`) |

- **Independent Bounded Tier-L Delta Review (Read-Only Codex `gpt-6.3-astra @ ultra`)**:
  - Pass 1 (`25_codex_tier_l_delta_audit_report.md`, SHA-256 `7af185b515bdbb9715c412789fe78c221f4e0a6c393a710d15b6cf98252f5cc6`): confirmed `P1-C2D-W01` arithmetic, `0` P0s, and two-phase authorization separation, and caught a real CLI destination-overlap P1 where `build-manifest` did not reject `--manifest` colliding with `lease_path` or `consumption_marker_path` before `mkdir`/`_publish_once`.
  - Pass 2 (`30_codex_tier_l_delta_pass2_report.md`, SHA-256 `bf4ccd74db15efa777c333977b1cd2b08d1dcc261c1dda3739ec1c6838c04308`): verified `_check_manifest_publish_path`, all 15 destination-overlap tests, negative worker stale-pin rejection, 2-file diff boundary, frozen immutability, and held constants -> **`VERDICT: PASS` (`P0_ISSUES: NONE`, `P1_ISSUES: NONE`)**.

---

## 3. `P2` Disclosure — Coverage Boundaries & Causal Attribution Limits

We formally adopt and disclose Tier-W's `P2` interpretive boundaries for `C2d` without silently editing the certified fresh 4,160-row screen:
1. **Fresh Hidden Screen Structural Limits**: While all registered rank marginals pass, inside the certified 4,160-row fresh hidden screen (`route_c_c2d_data.py:311–447`):
   - All `8` reordered D2 omission starts per branch are `T`-leading (`3 TQTQ`, `3 TQQT`, `2 TTQQ`); `QQTT` omission starts are not represented in that bank.
   - All `128` D2 routing controls use source order `0` (`64` per scope); both-direction D2 routing is not covered by that bank.
   - Expiry rank correlates with `Q` relabelling within strata.
2. **Scoped Claim Only**: Broader fit coverage does **not** establish full joint hidden coverage. We retain the registered interpretation strictly as **held-out transformations of the known 192 authenticated TRAIN parents** (`exposed_dev_informed = True`, `held_out_transformations = True`, `unseen_parent_claim = False`). Any future claim requiring both-direction D2 routing or `QQTT` omission recovery would require prospective screen rebalancing and recertification prior to observation.
3. **Joint Schedule + Data Intervention**: Because `C2d` changes both the training schedule (`528 -> 600` optimizer updates) and training data (`+2,304` rows/arm), any subsequent performance gain over Run-5 `C2c` represents a joint intervention effect and cannot isolate data vs. schedule as a single causal factor.

---

## 4. Acknowledgement of Tier-W §4 Conditional Cost Advice (Unratified — Strictly Held)

We record Tier-W's §4 conditional prospective cost verification strictly as **unratified planning guidance** reserved for a separate human operator decision gate **only after** Tier-W issues full CPU closure (`PASS_TIER_W_C2D_CPU_CERTIFICATION | LIFT_HOLD_OPERATOR_PRESENTATION`):
- Archived planning carry-in balances remain distinct from posted balances: planning **`9.232004837`** combined / **`63.454584031`** cumulative vs. posted **`9.229129511`** combined / **`63.451708705`** cumulative.
- Tier-W's preferred conditional envelope (`15.0000 GPU-h` gross: `H 0.25 / 3.95 / 3.20 = 7.40`, `G 0.25 / 4.13 / 3.10 = 7.48`, single `130 s` release/clock reserve, `stop_after_seconds = 26,870 s` with `86.000 s` slack above summed caps, `27,000 s` two-GPU hard wall, `70 s` cancellation timeout inside controller, amended ceilings `24.232004837` combined / `78.454584031` cumulative = `+9.332004837` / `+9.304584031` over `14.90` / `69.15`) is **NOT** ratified here.
- All production constants remain held (`C2D_BUDGET_AMENDMENT_RATIFIED = False`, `AUTHORIZED_C2D_* = None`), both real launch pins remain absent, and **no GPU execution, operator authorization request, G audit, DEV/confirm/D4/RLOO work, or archive modification** is executed or implied by this addendum.
