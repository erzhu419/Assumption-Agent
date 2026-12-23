# Arena B v2.6 · B-CFG paper roster and dual-arena feasibility

**Cycle 38 · Track 38-4 · Turn 18 §§4–6 · Paper design only**

**VERDICT = REASONED_PRE_SCREEN_HOLD_FEASIBILITY_UNESTABLISHED**

**Zero live queries. Zero authenticated nominees. `verified_supply_A1 = 0` and `verified_supply_B = 0`. Zero B screen authority. Both one-shot screens remain on HOLD.**

At $G=13,d=4$, each arena can lose only three of its 32 slots. Even a hypothetical 90% survival rate per slot gives just **36.0%** for both frames to clear the count. Chronology, role matching and the scientific decision still have to succeed. Preserve the frames and spend neither screen.

## 1. Authority and scope

| Immutable local record | SHA-256 |
|---|---|
| [Turn 18 independent ruling](../../workflow/05_handoff/attachments_turn18_cycle37/Hegel_Dual_T18_Independent_Ruling.md) | `0557dacc39d28d0e2d04ba3596957408b7acd9c0da0cf4e7d102de80f3b9b3c3` |
| [Arena B v2.5 domain comparison](HEGEL_DUAL_STAGE0_ARENA_B_V2_5_DOMAIN_COMPARISON.md) | `de161840f6296d771f65818046548fb56d1b49faac031cd98ea88a80d40a3dac` |
| [Arena B v2.4 B-CT reserve](HEGEL_DUAL_STAGE0_ARENA_B_V2_4_COURSE_TIMETABLING.md) | `3c934ecf86a25005009e24a6ce4ecb171625c8f7ecc80cfe54795642c2de386f` |
| [Arena A-1 v2.5 fixed N01..N32](HEGEL_DUAL_STAGE0_ARENA_A1_V2_5_EXPANSION_AND_POWER.md) | `e17596f16dc62c08caab538e3bb1680a07754ad8bec695575ba651dcf3f37526` |

Turn 18 supersedes the conditional A-1 exception. No nominee lookup, benchmark download, source or license-document inspection, live validation, real allocation replay, census, solver work, admission or spend occurred here. B-CT remains in reserve under all four v2.5 clarifications. Its yield relative to B-CFG is unmeasured. Neither a fallback nor a pairing change is authorized.

## 2. Frozen B-CFG paper frame

The [offline declaration](../../hegel_dual/stage0/arena_b_cfg_paper_roster.py) fixes `B_CFG_PROSPECTIVE_32_NOMINEES` in this order. IDs are local labels. **Every attribute is UNVERIFIED_PRE_SCREEN**, including slug spelling, openness, control, ancestry, tooling, releases, dates, rights and possible overlaps. Each stream is a search hypothesis with **UNKNOWN_PRE_SCREEN** provenance. No request or issuer is authenticated.

The ordered roster has SHA-256 `63b0e43f76ef3e97cee5d674ff28a87b3d3da10c9a60c4e77eeefd673d2a94ba` as a compact JSON array with sorted object keys, ASCII escaping and no trailing newline.

For each proposed open, non-security model, retain only a bounded declarative fragment at an immutable release. Ask whether one static assignment satisfies all typed native hard rules and the exact dated target, feature and version pins. Freeze external facts, defaults and visibility semantics. Exclude dynamic probes, ambiguous scripts and unbounded domains. Preserve the v2.5 witness and full-root denial checks. A successful build or a failure log cannot establish a label.

A qualifying issuer must have posed the request independently before outcomes, with original issue and availability times and complete coverage including unsuccessful requests. Require at least two genuinely changed, dated, ancestor-ordered revisions. `INDEPENDENT_ISSUER_HYPOTHESIS` proposes a separate issuer. B26's `SAME_PUBLISHER_VERSIONED_STREAM_UNVERIFIED` requires evidence of independent demand even within that publisher. A list of outputs chosen by the model author would fail. Exclude issue mining, synthetic negative requests, toggle fuzzing, outcome-selected variants, solved-only exports and all security/CVE cases.

| slot | nominee_id | repo_slug | config_grammar_hypothesis | model_owner_claim | demand_stream_origin_claim | demand_provenance_status | cross_arena_and_within_b_overlap_notes | declared_pre_screen_status |
|---|---|---|---|---|---|---|---|---|
| B01 | LINUX | torvalds/linux | Kconfig architecture, bus and storage driver dependencies | Linux kernel maintainers | INDEPENDENT_ISSUER_HYPOTHESIS — Debian kernel team dated architecture and flavour requirements | UNKNOWN_PRE_SCREEN | Trace Kconfig parsers to B02–B04/B29/B30 and kernel profiles to N25/F5. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B02 | ZEPHYR | zephyrproject-rtos/zephyr | Kconfig SoC, peripheral and scheduler selections | Zephyr Project | INDEPENDENT_ISSUER_HYPOTHESIS — Nordic Semiconductor dated nRF Connect SDK board and radio profiles | UNKNOWN_PRE_SCREEN | Check Linux Foundation control, B01/B04 Kconfig, STM32 and Zephyr ports against N07/N10/N17/N20/N28/N32/T1. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B03 | U_BOOT | u-boot/u-boot | Kconfig board, SPL, boot medium and device tree constraints | U-Boot maintainers | INDEPENDENT_ISSUER_HYPOTHESIS — Toradex dated module revision and BSP boot device matrix | UNKNOWN_PRE_SCREEN | Trace B01/B02 board trees, NuttX boot ports and STM32 firmware to N05/N08/N31/F1. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B04 | RIOT | RIOT-OS/RIOT | Board feature tables and finite module requirements | RIOT project | INDEPENDENT_ISSUER_HYPOTHESIS — FIT IoT-LAB dated sensor node revision and radio deployment profiles | UNKNOWN_PRE_SCREEN | Compare B02/B03 board files and FreeRTOS, STM32 or ESP layers with N07/N08/N23/N24/N26/N32/F6. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B05 | FREEBSD | freebsd/freebsd-src | Kernel device sets and src.conf build feature implications | FreeBSD Project | INDEPENDENT_ISSUER_HYPOTHESIS — GhostBSD dated desktop image target and driver requirements | UNKNOWN_PRE_SCREEN | Check B01 driver imports, B17 compiler presets and N25/F5 host kernel templates. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B06 | NEXTPNR | YosysHQ/nextpnr | CMake FPGA family, chip database and backend selections | YosysHQ | INDEPENDENT_ISSUER_HYPOTHESIS — F4PGA dated toolchain target and device family manifests | UNKNOWN_PRE_SCREEN | Trace B28 FPGA generators, B17 CMake modules and N16/N31/F1 board descriptions. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B07 | POSTGRESQL | postgres/postgres | Meson extension, compression and language binding options | PostgreSQL Global Development Group | INDEPENDENT_ISSUER_HYPOTHESIS — Fedora database maintainers' dated server subpackage and ABI profiles | UNKNOWN_PRE_SCREEN | Check B22/B29 Meson templates, B19 bindings and N13/N22/T2 database packaging. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B08 | MARIADB | MariaDB/server | CMake storage engine, plugin and compression dependencies | MariaDB Foundation | INDEPENDENT_ISSUER_HYPOTHESIS — openSUSE database team dated engine and plugin package requirements | UNKNOWN_PRE_SCREEN | Trace B09 engine imports, B10 CMake macros and N13/N22/T2 integration recipes. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B09 | ROCKSDB | facebook/rocksdb | CMake allocator, codec and CPU dispatch combinations | Meta RocksDB team | INDEPENDENT_ISSUER_HYPOTHESIS — Ceph dated storage daemon architecture and compression requirements | UNKNOWN_PRE_SCREEN | Compare B08/B32 codec dependencies, B10 CMake probes and N22/T2 storage templates. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B10 | DUCKDB | duckdb/duckdb | CMake linked extension, filesystem and platform option graph | DuckDB Foundation | INDEPENDENT_ISSUER_HYPOTHESIS — conda-forge DuckDB feedstock dated extension and platform pins | UNKNOWN_PRE_SCREEN | Trace B32 columnar adapters, B19 package generators and N15/F3 binary recipes. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B11 | HDF5 | HDFGroup/hdf5 | CMake parallel I/O, thread mode, filter and binding constraints | The HDF Group | INDEPENDENT_ISSUER_HYPOTHESIS — Unidata dated netCDF-C parallel I/O and filter requirements | UNKNOWN_PRE_SCREEN | Compare B13/B15 MPI macros, B32 filter libraries and N31/F1 telemetry schemas. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B12 | OPENBLAS | OpenMathLib/OpenBLAS | Build tables for CPU dispatch, threading and integer ABI | OpenMathLib maintainers | INDEPENDENT_ISSUER_HYPOTHESIS — Julia BinaryBuilder dated BLAS target and integer width manifests | UNKNOWN_PRE_SCREEN | Check B15/B25 BLAS selectors and N15/N16/F3 linear algebra build recipes. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B13 | OPEN_MPI | open-mpi/ompi | Autoconf transport, process manager and accelerator options | Open MPI community | INDEPENDENT_ISSUER_HYPOTHESIS — OpenHPC dated cluster transport and compiler stack matrix | UNKNOWN_PRE_SCREEN | Trace B11/B16 MPI profiles, B19 Autoconf macros and N13/N31/F5 host toolchains. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B14 | KOKKOS | kokkos/kokkos | CMake execution spaces, accelerator architectures and memory modes | Kokkos project | INDEPENDENT_ISSUER_HYPOTHESIS — LAMMPS dated accelerator package and device backend requirements | UNKNOWN_PRE_SCREEN | Check B15/B16 GPU presets, B17 compiler flags and N15/N16/F3 compute templates. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B15 | DEAL_II | dealii/dealii | CMake finite element solver, MPI and mesh dependency tables | deal.II project | INDEPENDENT_ISSUER_HYPOTHESIS — ASPECT dated distributed mesh and solver integration profiles | UNKNOWN_PRE_SCREEN | Compare B11–B14 math dependencies and N15/N16/F3 CMake package templates. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B16 | GROMACS | gromacs/gromacs | CMake FFT library, SIMD, precision and offload constraints | GROMACS project | INDEPENDENT_ISSUER_HYPOTHESIS — EasyBuild dated molecular dynamics toolchain and GPU specifications | UNKNOWN_PRE_SCREEN | Check B13/B14 accelerator recipes, B12 SIMD tables and N15/F3 compiler presets. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B17 | LLVM | llvm/llvm-project | CMake target, runtime and compiler subproject dependencies | LLVM project | INDEPENDENT_ISSUER_HYPOTHESIS — Android NDK team dated host and target triple matrices | UNKNOWN_PRE_SCREEN | Trace B05/B18 compiler ancestry, B06 CMake generators and N05/N10/N17/N31/F1 cross builds. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B18 | RUST | rust-lang/rust | Bootstrap TOML host, target, standard library and LLVM pins | Rust Project | INDEPENDENT_ISSUER_HYPOTHESIS — Gentoo Rust team dated target ABI and system LLVM profiles | UNKNOWN_PRE_SCREEN | Trace B17 backend inheritance, B05 targets and N10/N17/N32/T1 embedded ABI templates. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B19 | CPYTHON | python/cpython | Autoconf extension, threading and interpreter build options | Python Software Foundation | INDEPENDENT_ISSUER_HYPOTHESIS — Homebrew dated interpreter platform and extension requirements | UNKNOWN_PRE_SCREEN | Check B07/B10/B25 bindings, B13 Autoconf macros and N02/N09/N17/F5 runtime ancestry. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B20 | NODE_JS | nodejs/node | GYP target CPU, V8, ICU and shared library conditions | OpenJS Foundation | INDEPENDENT_ISSUER_HYPOTHESIS — Electron dated runtime ABI, V8 and internationalization pins | UNKNOWN_PRE_SCREEN | Check B02 foundation affiliations, B19 build generators and N19/N22/F6 UI toolchains. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B21 | FFMPEG | FFmpeg/FFmpeg | Configure tables for codec, muxer, filter and hardware dependencies | FFmpeg project | INDEPENDENT_ISSUER_HYPOTHESIS — mpv dated playback codec and hardware interface requirements | UNKNOWN_PRE_SCREEN | Trace B22/B24/B25 codec imports and N04/N15/F2 camera backend templates. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B22 | GSTREAMER | GStreamer/gstreamer | Meson plugin group, codec and display backend options | GStreamer project | INDEPENDENT_ISSUER_HYPOTHESIS — WebKitGTK dated multimedia plugin and display profiles | UNKNOWN_PRE_SCREEN | Check B07/B29 Meson ancestry, B21 codecs and N04/N15/F3 capture adapters. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B23 | SDL | libsdl-org/SDL | CMake audio, window system and input driver combinations | SDL project | INDEPENDENT_ISSUER_HYPOTHESIS — Valve dated Steam Runtime display and input target specifications | UNKNOWN_PRE_SCREEN | Compare B26/B29 display layers, B22 audio plugins and N16/N17/F4 input harnesses. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B24 | BLENDER | blender/blender | CMake renderer, device backend and image format dependencies | Blender Foundation | INDEPENDENT_ISSUER_HYPOTHESIS — Flathub Blender maintainers' dated runtime and GPU extension manifests | UNKNOWN_PRE_SCREEN | Trace B21 codec trees, B25/B27 CMake modules and N04/N15/F3 rendering assets. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B25 | OPENCV | opencv/opencv | CMake vision module, capture and acceleration dependencies | OpenCV project | INDEPENDENT_ISSUER_HYPOTHESIS — ROS vision_opencv maintainers' dated image bridge and platform requirements | UNKNOWN_PRE_SCREEN | Check B21/B22 capture code, B12 math libraries and ROS generators with N04/N15/N16/F3. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B26 | GODOT | godotengine/godot | SCons platform, rendering driver and module option tables | Godot Foundation | SAME_PUBLISHER_VERSIONED_STREAM_UNVERIFIED — Godot release team dated export template target and renderer matrix | UNKNOWN_PRE_SCREEN | Compare B23/B24 display layers, B30 SCons scripts and N16/N17/F4 simulator assets. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B27 | FREECAD | FreeCAD/FreeCAD | CMake workbench, geometry kernel and binding version constraints | FreeCAD project | INDEPENDENT_ISSUER_HYPOTHESIS — Nixpkgs CAD maintainers' dated geometry kernel and toolkit profiles | UNKNOWN_PRE_SCREEN | Trace B19/B24 bindings, B25 CMake modules and N01/N03/N30/F5 toolpath templates. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B28 | VTR | verilog-to-routing/vtr-verilog-to-routing | FPGA architecture XML block modes, pin and switch compatibility | Verilog-to-Routing project | INDEPENDENT_ISSUER_HYPOTHESIS — OpenFPGA dated fabric revision and routing architecture requirements | UNKNOWN_PRE_SCREEN | Trace B06 device database generators and N16/N28/N31/T1 board pin maps. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B29 | QEMU | qemu/qemu | Meson and Kconfig target, machine and device selections | QEMU project | INDEPENDENT_ISSUER_HYPOTHESIS — libvirt dated guest machine and device compatibility specifications | UNKNOWN_PRE_SCREEN | Check B01/B02 Kconfig, B22 Meson and N05/N07/N31/F1 RTOS emulation boards. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B30 | GEM5 | gem5/gem5 | Kconfig ISA, cache coherence protocol and CPU model options | gem5 project | INDEPENDENT_ISSUER_HYPOTHESIS — SST simulator team dated processor and memory interface profiles | UNKNOWN_PRE_SCREEN | Check B29 ISA models, B01 Kconfig, B26 SCons and N05/N31/F1 simulated targets. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B31 | BULLET | bulletphysics/bullet3 | CMake physics precision, compute backend and binding options | Bullet Physics project | INDEPENDENT_ISSUER_HYPOTHESIS — Gazebo physics maintainers' dated engine ABI and precision requirements | UNKNOWN_PRE_SCREEN | Trace B24/B26 physics adapters and N15/N16/F3 simulation harnesses and CMake exports. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |
| B32 | ARROW | apache/arrow | CMake dataset, filesystem, format and compression feature graph | Apache Software Foundation | INDEPENDENT_ISSUER_HYPOTHESIS — pandas maintainers' dated columnar interchange and Parquet feature requirements | UNKNOWN_PRE_SCREEN | Check B09/B10 storage imports, B19 bindings and Apache or Eclipse templates with N14/N22/T2. Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry. | UNVERIFIED_PRE_SCREEN |

## 3. Cross-arena ancestry and publisher audit

The case-folded literal audit covers **72 rows**. B01..B32 and N01..N32 each contribute 32 rows. F1..F6 and T1..T2 are archived exclusions, never extra supply or protected role offers. Comparing all rows within each field gives **0 slug collisions, 0 owner collisions, 0 nominee-ID collisions and 0 steward collisions**. The steward comparison includes 64 proposed stewards and eight archived owner strings as proxies because the archive supplies no separate steward field. `verified_real_independence_count = 0`.

The following are **UNVERIFIED_PRE_SCREEN** collapse risks. Apply each check to both the model and the request chain, including indirect connections through excluded rows.

| Potential common ancestor | Check before admitting separate classes |
|---|---|
| Kernel, firmware and board families | Compare B01–B04/B29/B30 Kconfig parsers, board trees and generated defaults. Trace possible NuttX, Zephyr, FreeRTOS, STM32 and ESP inheritance through N05/N07/N08/N10/N17/N20/N23/N24/N26/N28/N31/N32 and F1/F6/T1. Check B05 kernel imports and B06/B28 device generators too. |
| Build and packaging tools | Compare CMake modules across B06/B08–B11/B14–B17/B23–B25/B27/B31/B32, Meson generators across B07/B22/B29, GNU Autoconf macros across B13/B19 and inherited toolchains across B17/B18. Trace templates, compiler presets and common distribution recipes to N13–N16/N31 and F3/F5/T2. |
| Control, adapters and requests | Check corporate parents and Eclipse, Linux Foundation, Apache and GNU affiliations across both lists. Compare B02/B20/B32 with N14/N22/T2. Trace B25/B31 ROS or simulation issuers through N15/N16/F3, vehicle or camera inputs to F2, and B23/B26 input harnesses to N29/F4. Check whether nominally distinct issuers inherit one published profile. |

Shared syntax or umbrella labels alone leave the edge unresolved. A paper warning cannot reject a lead. Different strings cannot clear it. Check every slug for mirrors, forks and upstream control. Under v2.5 §5, close substantiated control, alias, parent, dependency, near-clone, generator, harness and inherited obligation edges transitively through **all** rows. Count at most one class per component. Quarantine components touching unresolved or excluded members from evidenced supply. Contract incompatibilities separately, remove self-conflicts and prohibit selecting neighbors together. Preserve cross-arena conflicts and do not pool supplies.

## 4. Two-dimensional capacity and stopping rule

Retain `STRICT_GLOBAL_DISJOINT` with 12 protected classes per arena. These cover three W classes, two separate twins, two neutral reserves, two paid rediscoveries, evaluator-only C1 and two fresh first uses. Require $G$ held-out Eval classes and $d\ge4$ distinct development classes. $G=8$ is the retained Holm reference, $G=11$ a sensitivity and $G=13$ the proposed full-family design.

**Class capacity** requires $K_{\min}=12+G+d$ per arena. **Position and release capacity** additionally requires $70+8G+42G+10G=70+60G$ native positions, including $8G$ C1 positions. Calibration, tuning, D1 and D2 consume at least $(1+1+2+1)G=5G$ distinct development release uses. Even balance requires a busiest class with at least $\lceil5G/d\rceil$ uses. At $d=4$, two 20-position and two one-position blocks per fold force a peak of at least $G+19\lceil G/2\rceil$ positions.

Each row uses a 32-slot frame per arena. $U$ is the optimistic class ceiling before evidence and $L$ the evidenced lower bound. Both-arena rows add the separate requirements and budgets. Spare slots cannot move between arenas. Uses per class and peak positions are maxima, so they stay per class. A dash leaves the peak unspecified outside $d=4$. Negative losses denote a deficit.

| G | d | Arena | Classes | Losses | Native | C1 | Dev uses | Uses/class | Peak | U | L |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 4 | A-1 | 24 | 8 | 550 | 64 | 40 | 10 | 84 | 32 | 0 |
| 8 | 4 | B-CFG | 24 | 8 | 550 | 64 | 40 | 10 | 84 | 32 | 0 |
| 8 | 4 | Both | 48 | 16 | 1,100 | 128 | 80 | 10 | 84 | 64 | 0 |
| 8 | 6 | A-1 | 26 | 6 | 550 | 64 | 40 | 7 | — | 32 | 0 |
| 8 | 6 | B-CFG | 26 | 6 | 550 | 64 | 40 | 7 | — | 32 | 0 |
| 8 | 6 | Both | 52 | 12 | 1,100 | 128 | 80 | 7 | — | 64 | 0 |
| 8 | 8 | A-1 | 28 | 4 | 550 | 64 | 40 | 5 | — | 32 | 0 |
| 8 | 8 | B-CFG | 28 | 4 | 550 | 64 | 40 | 5 | — | 32 | 0 |
| 8 | 8 | Both | 56 | 8 | 1,100 | 128 | 80 | 5 | — | 64 | 0 |
| 11 | 4 | A-1 | 27 | 5 | 730 | 88 | 55 | 14 | 125 | 32 | 0 |
| 11 | 4 | B-CFG | 27 | 5 | 730 | 88 | 55 | 14 | 125 | 32 | 0 |
| 11 | 4 | Both | 54 | 10 | 1,460 | 176 | 110 | 14 | 125 | 64 | 0 |
| 11 | 6 | A-1 | 29 | 3 | 730 | 88 | 55 | 10 | — | 32 | 0 |
| 11 | 6 | B-CFG | 29 | 3 | 730 | 88 | 55 | 10 | — | 32 | 0 |
| 11 | 6 | Both | 58 | 6 | 1,460 | 176 | 110 | 10 | — | 64 | 0 |
| 11 | 8 | A-1 | 31 | 1 | 730 | 88 | 55 | 7 | — | 32 | 0 |
| 11 | 8 | B-CFG | 31 | 1 | 730 | 88 | 55 | 7 | — | 32 | 0 |
| 11 | 8 | Both | 62 | 2 | 1,460 | 176 | 110 | 7 | — | 64 | 0 |
| 13 | 4 | A-1 | 29 | 3 | 850 | 104 | 65 | 17 | 146 | 32 | 0 |
| 13 | 4 | B-CFG | 29 | 3 | 850 | 104 | 65 | 17 | 146 | 32 | 0 |
| 13 | 4 | Both | 58 | 6 | 1,700 | 208 | 130 | 17 | 146 | 64 | 0 |
| 13 | 6 | A-1 | 31 | 1 | 850 | 104 | 65 | 11 | — | 32 | 0 |
| 13 | 6 | B-CFG | 31 | 1 | 850 | 104 | 65 | 11 | — | 32 | 0 |
| 13 | 6 | Both | 62 | 2 | 1,700 | 208 | 130 | 11 | — | 64 | 0 |
| 13 | 8 | A-1 | 33 | -1 | 850 | 104 | 65 | 9 | — | 32 | 0 |
| 13 | 8 | B-CFG | 33 | -1 | 850 | 104 | 65 | 9 | — | 32 | 0 |
| 13 | 8 | Both | 66 | -2 | 1,700 | 208 | 130 | 9 | — | 64 | 0 |

At $G=13,d=4$ the two frames must supply at least **58 classes and 1,700 native positions**. Moving to six development classes lowers the balanced release burden from 17 to 11 per class while leaving just one loss per arena. At $d=8$, $33 > 32$ makes this design impossible on each frozen frame.

One common ancestor could exhaust the G13 budget. If five slots in one arena were proved to form one class, even perfect survival elsewhere would leave at most $27+1=28$ classes. That would stop the four-class development plan. No such merger has been verified.

**Stop immediately in either arena if `optimistic_class_bound < 12 + G + d` or if even optimistic simultaneous role matching, including chronology, is proved impossible.** Recompute before access and after each new fact. Give unknown and unvisited slots every possibility consistent with known exclusions, merges and conflicts when bounding $U$. Include only fully resolved, mutually compatible witnesses in $L$. Record a replayable deficit or impossible role subset. Equality clears only the count test. An incomplete search leaves the decision unresolved. A failed frame cannot establish domain-wide impossibility.

Require one joint dated assignment of every reserve, position, unpurchased alternative and first use. Enforce disjoint clients, components and releases, frozen availability and embargoes. Compare prior history and scheduled exposure with the entire protected class, including aliases, ancestors and dormant Eval offers. Require independent allocation and chronological replay before any positive certificate.

### Pagination is diagnostic triage only

`TRIAGE_ONLY_CANNOT_CERTIFY_SUPPLY_OR_UPPER_BOUND`

- At $G=8,d=4$, $40/4=10$ release uses per development class. One page gives at most **8 < 10**, hence at most 32 observations for 40 uses.
- At $G=13$, even a perfect frame leaves only $32-12-13=7$ possible development classes. Giving every observed release a usable place still yields **7 × 8 = 56 < 65**. The four-class plan would show at most 32.

Both have `certifiable = False`. A cap limits observations. Additional releases may exist, and even a full page proves neither eligible uses nor chronology. A short, failed or capped listing cannot establish a supply upper bound or justify a shortage stop. The two v2.5 JSON routes and quotas remain placeholders. No expanded pagination, retry or new access follows.

## 5. Attrition before either screen

Let $q$ be an assumed common probability that a slot survives initial exclusions as a distinct class. Assume independent slots and independent arenas **only for this sensitivity**. At $d=4$ the exact per-arena and two-arena count probabilities are

$$
p_K(q)=\Pr[\mathrm{Bin}(32,q)\ge K]=\sum_{j=K}^{32}\binom{32}{j}q^j(1-q)^{32-j},
\qquad P(\text{both clear})=p_K(q)^2.
$$

Use $K=24,27,29$ for $G=8,11,13$ respectively. The table uses rational inputs, squares before rounding and reports percentages to six decimal places. These are design sensitivities. Correlated ancestry, unequal survival and cross-arena conflicts can change them.

| q | G8 each | G8 both | G11 each | G11 both | G13 each | G13 both |
|---|---|---|---|---|---|---|
| 0.95 | 99.998089% | 99.996178% | 99.540025% | 99.082167% | 92.619451% | 85.783627% |
| 0.90 | 99.670462% | 99.342010% | 90.560133% | 82.011376% | 60.030590% | 36.036718% |
| 0.85 | 95.870200% | 91.910953% | 65.436782% | 42.819724% | 27.208708% | 7.403138% |
| 0.80 | 82.539531% | 68.127742% | 36.019103% | 12.973758% | 9.309309% | 0.866632% |
| 0.75 | 59.351165% | 35.225608% | 15.300310% | 2.340995% | 2.516147% | 0.063310% |

**Three losses per arena are the limit at G = 13.** At $q=0.90$ the chances are **60.0% per arena and 36.0% across both**. At $q=0.85$ they fall to **27.2% per arena and 7.4% across both**. The preliminary 23.8% and 5.7% figures are inconsistent with the specified tail. Summing zero through three losses at loss probability 0.15 gives $0.2720870772$ per arena before squaring.

These counts precede simultaneous chronological and role matching, scarcity of native incompatible requests and per-asset grant gaps. The [historical A-1 diagnostic, §3](../../workflow/05_handoff/29_turn17_cycle36_dossier.md) recorded **0/8 immediate clearances and 4/8 single-SPDX** results. All eight HOLDs remain sealed without retry. A single SPDX identifier cannot clear individual assets. This small, differently screened frame supplies no estimate of $q$ for either new roster.

Under these assumptions the G13 count probability across both frames first crosses 80% between $q=0.94324$ and $0.94325$. Even at $q=0.95$, an unconditional 80% complete-decision target would require at least $0.80/0.85783627\approx93.26\%$ conditional success on **all remaining gates together**. No such survival or conditional success rate has been established.

The [companion statistical amendment v2.6, §4](HEGEL_DUAL_STAGE0_STATISTICAL_AMENDMENT_V2_6_DRAFT.md) illustrates the gap. Keep $q=0.95$, grant perfect matching and independently assume a 0.95 net strict-win probability in every group and contrast. Requiring at least 10 of 13 wins on all 28 independent contrasts gives a combined probability of **78.63%** from $p_{29}(q)^2\Pr[\mathrm{Bin}(13,0.95)\ge10]^{28}$. Two independent 95% additional gates and a 1% study-wide blocking risk reduce this to **70.26%**. Both fall short even under those favorable assumptions.

## 6. Pre-screen decision and conditions for reconsideration

**Hold both screens.** The first unsatisfied condition is a defensible path from the frozen frames to simultaneous supply. Neither frame has any authenticated class. Before spending either one-shot opportunity, require a written resolution of all three questions.

1. **Can the frames absorb realistic attrition?** Defend a pre-data G13 scenario for each 32-slot ceiling, including common causes of loss, legal exclusions, release depth, matching and cost. If it fails, decide on a separately approved larger preregistered paper frame or a separately authorized descriptive feasibility study **before any live access**. Adding leads after observing losses would condition the sampling frame on results and defeat the one-shot commitment. No backfill, substitution, post-screen expansion or automatic switch to G11, G8 or B-CT.
2. **Where is native incompatible demand?** Require independent, signed, source-bound and outcome-blind coverage evidence for original dated requests, including retained incompatible ones, with the model controller and request issuer authenticated separately. Build rules alone establish no demand. Record unresolved provenance as unknown. No bodies or labels enter metadata triage. Actual incompatibility requires later, separately cleared exact replay. Require per-asset grants covering models, requests, dependencies, derivatives, proofs and redistribution.
3. **Can the whole decision reach 80%?** Require the companion `V2_6` statistical amendment to defend joint complete-decision power **>= 80% across all gates** with an explicit stochastic target, sensitivities and breakpoints. Include weakest-comparator effects, ties, dependence, cost reversals, missingness, attrition, engineering, causal, parity and integrity gates. The proposed S-B single joint claim requires seven comparators × two metrics × two arenas. Turn 18's illustrative 91.67% sign-only result falls to 74.25% with two independent 90% gates. Keep G8 Holm until explicit ratification. The G11 narrower sensitivity cannot establish the full claim.

Even resolution of these questions grants no access. Require fresh written Tier-2 review of the exact revision, independent Tier-1 clearance with zero applicable blockers, signed human scope and contemporaneous review basis, independently witnessed pre-access commitment, qualified custody, bounded quota and timing, global identity failure handling and replay. Preserve every exclusion and miss. The terminal block below reproduces all 59 Turn 18 assignments verbatim.

## Machine-readable Turn 18 status

```text
TURN18_REVIEWED_HEAD = cfa02ca498cbc85b437b6d4774263c244789d287
TURN18_VERDICT = ACCEPT_SCOPED_EVIDENCE_BLOCK_LIVE_RELEASE
CYCLE38_SCOPE = OFFLINE_REPAIRS_AND_PAPER_DESIGN_ONLY
TRACK37_1 = PARTIAL_SYNTHETIC_PASS_FIX_REQUIRED
R42_P0_01 = CLOSED_SYNTHETIC_DECLARED_K2
T17_IDENTITY_AND_OWNERSHIP = PARTIAL_REOPEN_DORMANT_EVAL_HISTORY
T18_P0_01 = OPEN_DORMANT_EVAL_PRIOR_EXPOSURE
ALLOCATION_ORACLE = INDEPENDENT_IMPLEMENTATION_SHARED_OMISSION
REAL_ROSTER_REPLAY = HOLD
R39_P1_02 = OPEN_REAL_ALLOCATION
TRACK37_2 = HOLD_REDESIGN_REQUIRED
R43_P0_01 = OPEN_OPTION_A_GLOBAL_IDENTITY_STOP
R43_P1_01 = CLOSED_NAMED_PAGINATION_CONTROLS
R43_P1_02 = CLOSED_RECORDED_FINISH_CUTOFF
R43_P1_03 = CLOSED_COMMITTED_GUARDS
R44_P1_01 = CLOSED_BOUNDED_OBSERVATION_WINDOW
T18_P1_01 = OPEN_AFFIRMATIVE_REPOSITORY_FIELDS
T18_P1_02 = OPEN_RELEASE_SNAPSHOT_CONSISTENCY
TRACK37_3 = ACCEPT_PAPER_ONLY
POWER_GRID = VERIFIED_336_OF_336
STATISTICAL_REMEDY = S_B_G13_FULL_FAMILY_SINGLE_JOINT_IUT_DESIGN_ONLY
PRIMARY_CONTRASTS_PER_ARENA = 14
SIGNED_RANK_SUBSTITUTION = DENIED_FOR_SIGN_NULL
S_A_G11_FOUR_NET = PAPER_SENSITIVITY_ONLY
CURRENT_BASELINE = G8_HOLM_RETAIN_PENDING_VERSIONED_AMENDMENT
JOINT_POWER_TARGET = AT_LEAST_0_80_ALL_GATES
POWER_AFFORDABILITY = UNESTABLISHED_HOLD
A1_N01_N32 = ACCEPT_FROZEN_PAPER_FRAME_ONLY
A1_PROTECTED_CLASSES = KEEP_12
ALLOCATION_MODE = STRICT_GLOBAL_DISJOINT
A1_NEW_METADATA_SCREEN = HOLD_FRESH_REVIEW_REQUIRED
TRACK37_4 = ACCEPT_DESIGN_ONLY
B_CFG_WORKED_EXAMPLE = ACCEPT_SPECIFIED_GRAMMAR_ZERO_UTILITY_CREDIT
B_CT_CLARIFICATIONS = ACCEPT_FOUR_RESERVE
ARENA_B_NEXT_PATH = GO_B_CFG_32_SLOT_PAPER_ROSTER_ONLY
STRICT_CLASS_FLOOR_G8_D4 = 24
STRICT_CLASS_FLOOR_G13_D4 = 29
ARENA_B_SUPPLY_SCREEN = HOLD
R40_P0_01_02 = RETIRED_PARSER_REUSE_PROHIBITED
R40_P1_04 = LOCAL_ORDER_ONLY
R40_P1_05 = CONTEMPORANEOUS_BASIS_UNVERIFIED
R40_P2_01 = BOTH_DIGESTS_RETAINED
R40_P2_02 = EMBEDDED_KEY_AND_ATTESTATIONS_ONLY
R40_P2_03 = DIAGNOSTIC_ONLY_EIGHT_HOLD_NO_RETRY
ERRATUM_27A = PRESERVED
FCC_CURRENT_REGIONAL_FRAME = RETIRED
B1_SYNTHETIC_QUALIFICATION = HOLD_UNCONSUMED
B2_CONTROLLER_IMPLEMENTATION = HOLD
CUDF_STREAMING_MANIFEST_SCAN = HOLD
ARENA_A1_SOURCE_ADMISSION = NONE
ARENA_A1_CENSUS_EXECUTION = HOLD
SUCCESSOR_K0_EXECUTION = HOLD
SJER_V2_4 = DESIGN_ONLY_HOLD
CONFIRMATORY_INFERENCE = HOLD
JOINT_ELIGIBILITY = HOLD
K0_V2_JOINT_VERDICT = HOLD_PERMANENT
ARENA_A_V2_SUCCESSOR_CREDIT = 0
K1_K3_UNLOCK = HOLD
LIVE_LLM_SPEND = ZERO
```
