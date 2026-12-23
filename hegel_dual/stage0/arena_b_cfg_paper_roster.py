"""Turn 18 paper hypotheses and strict two-arena sizing. No acquisition or admission."""

import json
from dataclasses import asdict, dataclass

from .prospective_power_analysis import A1_PROSPECTIVE_32_NOMINEES


@dataclass(frozen=True, slots=True)
class BCfgPaperNominee:
    """All attributes, including the spelling of the slug, are hypotheses."""

    slot: str
    nominee_id: str
    repo_slug: str
    config_grammar_hypothesis: str
    model_owner_claim: str
    demand_stream_origin_claim: str
    demand_provenance_status: str
    cross_arena_and_within_b_overlap_notes: str
    declared_pre_screen_status: str = "UNVERIFIED_PRE_SCREEN"


def _paper_row(
    slot: str, nominee_id: str, repo_slug: str, grammar: str, steward: str,
    dated_stream: str, risk: str, *, same_publisher: bool = False,
) -> BCfgPaperNominee:
    origin = ("SAME_PUBLISHER_VERSIONED_STREAM_UNVERIFIED" if same_publisher
              else "INDEPENDENT_ISSUER_HYPOTHESIS")
    return BCfgPaperNominee(
        slot, nominee_id, repo_slug, grammar, steward, f"{origin} — {dated_stream}",
        "UNKNOWN_PRE_SCREEN",
        f"{risk} Check B01..B32, N01..N32, F1..F6, T1..T2 for common publishers, "
        "generators, templates, inherited builds and firmware/RTOS/kernel/Kconfig ancestry.",
    )


# Each grammar denotes only finite declarative rules at a fixed release and target.
# The risk notes propose checks for collapse. No edge has been established here.
B_CFG_PROSPECTIVE_32_NOMINEES = (
    _paper_row(
        "B01", "LINUX", "torvalds/linux",
        "Kconfig architecture, bus and storage driver dependencies", "Linux kernel maintainers",
        "Debian kernel team dated architecture and flavour requirements",
        "Trace Kconfig parsers to B02–B04/B29/B30 and kernel profiles to N25/F5.",
    ),
    _paper_row(
        "B02", "ZEPHYR", "zephyrproject-rtos/zephyr",
        "Kconfig SoC, peripheral and scheduler selections", "Zephyr Project",
        "Nordic Semiconductor dated nRF Connect SDK board and radio profiles",
        "Check Linux Foundation control, B01/B04 Kconfig, STM32 and Zephyr ports "
        "against N07/N10/N17/N20/N28/N32/T1.",
    ),
    _paper_row(
        "B03", "U_BOOT", "u-boot/u-boot",
        "Kconfig board, SPL, boot medium and device tree constraints", "U-Boot maintainers",
        "Toradex dated module revision and BSP boot device matrix",
        "Trace B01/B02 board trees, NuttX boot ports and STM32 firmware to N05/N08/N31/F1.",
    ),
    _paper_row(
        "B04", "RIOT", "RIOT-OS/RIOT",
        "Board feature tables and finite module requirements", "RIOT project",
        "FIT IoT-LAB dated sensor node revision and radio deployment profiles",
        "Compare B02/B03 board files and FreeRTOS, STM32 or ESP layers with "
        "N07/N08/N23/N24/N26/N32/F6.",
    ),
    _paper_row(
        "B05", "FREEBSD", "freebsd/freebsd-src",
        "Kernel device sets and src.conf build feature implications", "FreeBSD Project",
        "GhostBSD dated desktop image target and driver requirements",
        "Check B01 driver imports, B17 compiler presets and N25/F5 host kernel templates.",
    ),
    _paper_row(
        "B06", "NEXTPNR", "YosysHQ/nextpnr",
        "CMake FPGA family, chip database and backend selections", "YosysHQ",
        "F4PGA dated toolchain target and device family manifests",
        "Trace B28 FPGA generators, B17 CMake modules and N16/N31/F1 board descriptions.",
    ),
    _paper_row(
        "B07", "POSTGRESQL", "postgres/postgres",
        "Meson extension, compression and language binding options",
        "PostgreSQL Global Development Group",
        "Fedora database maintainers' dated server subpackage and ABI profiles",
        "Check B22/B29 Meson templates, B19 bindings and N13/N22/T2 database packaging.",
    ),
    _paper_row(
        "B08", "MARIADB", "MariaDB/server",
        "CMake storage engine, plugin and compression dependencies", "MariaDB Foundation",
        "openSUSE database team dated engine and plugin package requirements",
        "Trace B09 engine imports, B10 CMake macros and N13/N22/T2 integration recipes.",
    ),
    _paper_row(
        "B09", "ROCKSDB", "facebook/rocksdb",
        "CMake allocator, codec and CPU dispatch combinations", "Meta RocksDB team",
        "Ceph dated storage daemon architecture and compression requirements",
        "Compare B08/B32 codec dependencies, B10 CMake probes and N22/T2 storage templates.",
    ),
    _paper_row(
        "B10", "DUCKDB", "duckdb/duckdb",
        "CMake linked extension, filesystem and platform option graph", "DuckDB Foundation",
        "conda-forge DuckDB feedstock dated extension and platform pins",
        "Trace B32 columnar adapters, B19 package generators and N15/F3 binary recipes.",
    ),
    _paper_row(
        "B11", "HDF5", "HDFGroup/hdf5",
        "CMake parallel I/O, thread mode, filter and binding constraints", "The HDF Group",
        "Unidata dated netCDF-C parallel I/O and filter requirements",
        "Compare B13/B15 MPI macros, B32 filter libraries and N31/F1 telemetry schemas.",
    ),
    _paper_row(
        "B12", "OPENBLAS", "OpenMathLib/OpenBLAS",
        "Build tables for CPU dispatch, threading and integer ABI", "OpenMathLib maintainers",
        "Julia BinaryBuilder dated BLAS target and integer width manifests",
        "Check B15/B25 BLAS selectors and N15/N16/F3 linear algebra build recipes.",
    ),
    _paper_row(
        "B13", "OPEN_MPI", "open-mpi/ompi",
        "Autoconf transport, process manager and accelerator options", "Open MPI community",
        "OpenHPC dated cluster transport and compiler stack matrix",
        "Trace B11/B16 MPI profiles, B19 Autoconf macros and N13/N31/F5 host toolchains.",
    ),
    _paper_row(
        "B14", "KOKKOS", "kokkos/kokkos",
        "CMake execution spaces, accelerator architectures and memory modes", "Kokkos project",
        "LAMMPS dated accelerator package and device backend requirements",
        "Check B15/B16 GPU presets, B17 compiler flags and N15/N16/F3 compute templates.",
    ),
    _paper_row(
        "B15", "DEAL_II", "dealii/dealii",
        "CMake finite element solver, MPI and mesh dependency tables", "deal.II project",
        "ASPECT dated distributed mesh and solver integration profiles",
        "Compare B11–B14 math dependencies and N15/N16/F3 CMake package templates.",
    ),
    _paper_row(
        "B16", "GROMACS", "gromacs/gromacs",
        "CMake FFT library, SIMD, precision and offload constraints", "GROMACS project",
        "EasyBuild dated molecular dynamics toolchain and GPU specifications",
        "Check B13/B14 accelerator recipes, B12 SIMD tables and N15/F3 compiler presets.",
    ),
    _paper_row(
        "B17", "LLVM", "llvm/llvm-project",
        "CMake target, runtime and compiler subproject dependencies", "LLVM project",
        "Android NDK team dated host and target triple matrices",
        "Trace B05/B18 compiler ancestry, B06 CMake generators and "
        "N05/N10/N17/N31/F1 cross builds.",
    ),
    _paper_row(
        "B18", "RUST", "rust-lang/rust",
        "Bootstrap TOML host, target, standard library and LLVM pins", "Rust Project",
        "Gentoo Rust team dated target ABI and system LLVM profiles",
        "Trace B17 backend inheritance, B05 targets and N10/N17/N32/T1 embedded ABI templates.",
    ),
    _paper_row(
        "B19", "CPYTHON", "python/cpython",
        "Autoconf extension, threading and interpreter build options", "Python Software Foundation",
        "Homebrew dated interpreter platform and extension requirements",
        "Check B07/B10/B25 bindings, B13 Autoconf macros and N02/N09/N17/F5 runtime ancestry.",
    ),
    _paper_row(
        "B20", "NODE_JS", "nodejs/node",
        "GYP target CPU, V8, ICU and shared library conditions", "OpenJS Foundation",
        "Electron dated runtime ABI, V8 and internationalization pins",
        "Check B02 foundation affiliations, B19 build generators and N19/N22/F6 UI toolchains.",
    ),
    _paper_row(
        "B21", "FFMPEG", "FFmpeg/FFmpeg",
        "Configure tables for codec, muxer, filter and hardware dependencies", "FFmpeg project",
        "mpv dated playback codec and hardware interface requirements",
        "Trace B22/B24/B25 codec imports and N04/N15/F2 camera backend templates.",
    ),
    _paper_row(
        "B22", "GSTREAMER", "GStreamer/gstreamer",
        "Meson plugin group, codec and display backend options", "GStreamer project",
        "WebKitGTK dated multimedia plugin and display profiles",
        "Check B07/B29 Meson ancestry, B21 codecs and N04/N15/F3 capture adapters.",
    ),
    _paper_row(
        "B23", "SDL", "libsdl-org/SDL",
        "CMake audio, window system and input driver combinations", "SDL project",
        "Valve dated Steam Runtime display and input target specifications",
        "Compare B26/B29 display layers, B22 audio plugins and N16/N17/F4 input harnesses.",
    ),
    _paper_row(
        "B24", "BLENDER", "blender/blender",
        "CMake renderer, device backend and image format dependencies", "Blender Foundation",
        "Flathub Blender maintainers' dated runtime and GPU extension manifests",
        "Trace B21 codec trees, B25/B27 CMake modules and N04/N15/F3 rendering assets.",
    ),
    _paper_row(
        "B25", "OPENCV", "opencv/opencv",
        "CMake vision module, capture and acceleration dependencies", "OpenCV project",
        "ROS vision_opencv maintainers' dated image bridge and platform requirements",
        "Check B21/B22 capture code, B12 math libraries and ROS generators with N04/N15/N16/F3.",
    ),
    _paper_row(
        "B26", "GODOT", "godotengine/godot",
        "SCons platform, rendering driver and module option tables", "Godot Foundation",
        "Godot release team dated export template target and renderer matrix",
        "Compare B23/B24 display layers, B30 SCons scripts and N16/N17/F4 simulator assets.",
        same_publisher=True,
    ),
    _paper_row(
        "B27", "FREECAD", "FreeCAD/FreeCAD",
        "CMake workbench, geometry kernel and binding version constraints", "FreeCAD project",
        "Nixpkgs CAD maintainers' dated geometry kernel and toolkit profiles",
        "Trace B19/B24 bindings, B25 CMake modules and N01/N03/N30/F5 toolpath templates.",
    ),
    _paper_row(
        "B28", "VTR", "verilog-to-routing/vtr-verilog-to-routing",
        "FPGA architecture XML block modes, pin and switch compatibility",
        "Verilog-to-Routing project",
        "OpenFPGA dated fabric revision and routing architecture requirements",
        "Trace B06 device database generators and N16/N28/N31/T1 board pin maps.",
    ),
    _paper_row(
        "B29", "QEMU", "qemu/qemu",
        "Meson and Kconfig target, machine and device selections", "QEMU project",
        "libvirt dated guest machine and device compatibility specifications",
        "Check B01/B02 Kconfig, B22 Meson and N05/N07/N31/F1 RTOS emulation boards.",
    ),
    _paper_row(
        "B30", "GEM5", "gem5/gem5",
        "Kconfig ISA, cache coherence protocol and CPU model options", "gem5 project",
        "SST simulator team dated processor and memory interface profiles",
        "Check B29 ISA models, B01 Kconfig, B26 SCons and N05/N31/F1 simulated targets.",
    ),
    _paper_row(
        "B31", "BULLET", "bulletphysics/bullet3",
        "CMake physics precision, compute backend and binding options", "Bullet Physics project",
        "Gazebo physics maintainers' dated engine ABI and precision requirements",
        "Trace B24/B26 physics adapters and N15/N16/F3 simulation harnesses and CMake exports.",
    ),
    _paper_row(
        "B32", "ARROW", "apache/arrow",
        "CMake dataset, filesystem, format and compression feature graph",
        "Apache Software Foundation",
        "pandas maintainers' dated columnar interchange and Parquet feature requirements",
        "Check B09/B10 storage imports, B19 bindings and Apache or Eclipse templates "
        "with N14/N22/T2.",
    ),
)


# F1–F6 then T1–T2. Tests bind these exclusions to both custodian sets so the
# paper module need not load the transport or its dependencies.
_ARCHIVED_A1 = (
    ("PX4_AUTOPILOT", "PX4/PX4-Autopilot"),
    ("OPENPILOT", "commaai/openpilot"),
    ("NAVIGATION2", "ros-navigation/navigation2"),
    ("JMRI", "JMRI/JMRI"),
    ("LINUXCNC", "LinuxCNC/linuxcnc"),
    ("ESPHOME", "esphome/esphome"),
    ("FOXBMS_2", "foxBMS/foxbms-2"),
    ("EVEREST", "EVerest/EVerest"),
)


@dataclass(frozen=True, slots=True)
class LiteralAudit:
    rows_compared: int
    archived_owner_proxies: int
    slug_collisions: int
    owner_collisions: int
    nominee_id_collisions: int
    steward_collisions: int
    verified_real_independence_count: int = 0


def cross_arena_literal_audit() -> LiteralAudit:
    """Count repeat literals after case folding, both within and across frames.

    The archive names no separate steward. Only its owner strings can be
    compared as proxies. No string test can authenticate any independence.
    """
    a, b = A1_PROSPECTIVE_32_NOMINEES, B_CFG_PROSPECTIVE_32_NOMINEES
    ids = [row.nominee_id for row in (*a, *b)]
    slugs = [row.repo_slug for row in (*a, *b)]
    stewards = [row.independent_org_claim for row in a] + [row.model_owner_claim for row in b]
    for nominee_id, slug in _ARCHIVED_A1:
        ids.append(nominee_id)
        slugs.append(slug)
        stewards.append(slug.partition("/")[0])

    def repeats(values: list[str]) -> int:
        return len(values) - len({value.casefold() for value in values})

    return LiteralAudit(
        rows_compared=len(ids),
        archived_owner_proxies=len(_ARCHIVED_A1),
        slug_collisions=repeats(slugs),
        owner_collisions=repeats([slug.partition("/")[0] for slug in slugs]),
        nominee_id_collisions=repeats(ids),
        steward_collisions=repeats(stewards),
    )


def _canonical_roster(rows: tuple[BCfgPaperNominee, ...]) -> bytes:
    return json.dumps(
        [asdict(row) for row in rows], sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("ascii")


def b_cfg_roster_schema_roundtrip() -> tuple[BCfgPaperNominee, ...]:
    """Reconstruct the ordered frozen rows from compact, key-sorted JSON in memory."""
    payload = _canonical_roster(B_CFG_PROSPECTIVE_32_NOMINEES)
    return tuple(BCfgPaperNominee(**fields) for fields in json.loads(payload))


@dataclass(frozen=True, slots=True)
class StrictCapacityFloor:
    min_classes_per_arena: int
    min_classes_both_arenas: int
    losses_allowed_per_arena: int
    native_positions_per_arena: int
    c1_positions_per_arena: int
    dev_releases_min_per_arena: int
    dev_releases_per_class_balanced: int
    peak_dev_positions_d4: int | None

    def optimistic_stop_triggered(self, optimistic_class_bound: int) -> bool:
        """Count stop only. An impossible simultaneous role match also stops the frame."""
        if type(optimistic_class_bound) is not int or optimistic_class_bound < 0:
            raise ValueError("expected a nonnegative integer class bound")
        return optimistic_class_bound < self.min_classes_per_arena


def _check_counts(G: int, d: int, protected: int, frame_slots: int) -> None:
    if any(type(n) is not int or n < 1 for n in (G, d, frame_slots)):
        raise ValueError("expected positive integer counts")
    if type(protected) is not int or protected < 12:
        raise ValueError("Turn 18 requires at least 12 protected classes")
    if d < 4:
        raise ValueError("each fold needs four distinct development classes")


def strict_capacity_floor(
    G: int, d: int = 4, *, protected: int = 12, frame_slots: int = 32,
) -> StrictCapacityFloor:
    """Conditional counts at the default block sizes. Negative slack is a deficit."""
    _check_counts(G, d, protected, frame_slots)
    minimum = protected + G + d
    return StrictCapacityFloor(
        min_classes_per_arena=minimum,
        min_classes_both_arenas=2 * minimum,
        losses_allowed_per_arena=frame_slots - minimum,
        native_positions_per_arena=70 + 60 * G,
        c1_positions_per_arena=8 * G,
        dev_releases_min_per_arena=5 * G,
        dev_releases_per_class_balanced=(5 * G + d - 1) // d,
        peak_dev_positions_d4=G + 19 * ((G + 1) // 2) if d == 4 else None,
    )


@dataclass(frozen=True, slots=True)
class PaginationTriage:
    max_dev_classes: int
    dev_classes_observable: int
    releases_per_page: int
    dev_releases_per_class_balanced: int | None
    max_observed_release_uses: int
    dev_releases_min_per_arena: int
    certifiable: bool = False
    status: str = "TRIAGE_ONLY_CANNOT_CERTIFY_SUPPLY_OR_UPPER_BOUND"


def pagination_triage_coverage(
    G: int, *, frame_slots: int = 32, protected: int = 12, releases_per_page: int = 8,
    d: int | None = None,
) -> PaginationTriage:
    """One page per observable class, using every spare slot if d is omitted.

    Give every visible release one distinct eligible use for this optimistic
    diagnostic. Keep the requested plan's demand even if it exceeds the frame.
    The page limits observations even when actual supply is larger.
    """
    _check_counts(G, 4 if d is None else d, protected, frame_slots)
    if type(releases_per_page) is not int or releases_per_page < 1:
        raise ValueError("expected a positive integer page size")
    available = max(0, frame_slots - protected - G)
    planned = available if d is None else d
    observable = min(planned, available)
    required = 5 * G
    return PaginationTriage(
        max_dev_classes=available,
        dev_classes_observable=observable,
        releases_per_page=releases_per_page,
        dev_releases_per_class_balanced=(
            (required + planned - 1) // planned if planned else None
        ),
        max_observed_release_uses=observable * releases_per_page,
        dev_releases_min_per_arena=required,
    )
