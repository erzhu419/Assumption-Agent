"""Prospective K0 catalog and fixed-order selection (§1.5A, v1.1)."""

import fcntl
import json
import os
import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path


class AdmissionCode(str, Enum):
    ELIG_PASS = "ELIG_PASS"
    REJ_LICENSE = "REJ_LICENSE"
    REJ_UNAVAILABLE = "REJ_UNAVAILABLE"
    REJ_HASH_MISMATCH = "REJ_HASH_MISMATCH"
    REJ_NON_MEASURED = "REJ_NON_MEASURED"
    REJ_SCHEMA_MISSING = "REJ_SCHEMA_MISSING"
    REJ_INSUFFICIENT_GROUPS = "REJ_INSUFFICIENT_GROUPS"
    REJ_EMPTY_REGION = "REJ_EMPTY_REGION"
    REJ_DEPENDENCY_OVERLAP = "REJ_DEPENDENCY_OVERLAP"
    REJ_ELAB_FAIL = "REJ_ELAB_FAIL"
    REJ_CHALLENGE_TYPE_MISMATCH = "REJ_CHALLENGE_TYPE_MISMATCH"
    REJ_EXHAUSTED_ROSTER_HOLD = "REJ_EXHAUSTED_ROSTER_HOLD"


# A local storage limit pauses acquisition. It cannot disqualify a source.
DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL = "DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL"


def _code(value: str) -> AdmissionCode | str:
    if value == DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL:
        return DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL
    return AdmissionCode(value)


@dataclass(frozen=True, slots=True)
class AdmissionRecord:
    source: str
    url: str
    tag: str
    sha256: str | None
    bytes: int | None
    code: AdmissionCode | str
    timestamp: str
    detail: str


@dataclass(frozen=True, slots=True)
class AppendOnlyAdmissionLog:
    """Each attempt is a durable single JSON line, including failed fetches."""

    path: Path = Path("workflow/stage0_k0/admission_log.jsonl")

    def append(self, source: str, url: str, sha256: str | None, byte_count: int | None,
               code: AdmissionCode | str, *, tag: str = "", detail: str = "") -> AdmissionRecord:
        code = _code(code)
        if not source.strip() or not url.strip():
            raise ValueError("source and URL required")
        if sha256 is not None and not re.fullmatch("[0-9a-f]{64}", sha256):
            raise ValueError("invalid SHA-256")
        if byte_count is not None and (type(byte_count) is not int or byte_count < 0):
            raise ValueError("invalid byte count")
        if code == AdmissionCode.ELIG_PASS and (sha256 is None or byte_count is None):
            raise ValueError("eligible sources require a digest and byte count")
        if code == DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL and byte_count is None:
            raise ValueError("deferred assets require a byte count")
        path = Path(self.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as log:
            fcntl.flock(log, fcntl.LOCK_EX)
            row = AdmissionRecord(source, url, tag, sha256, byte_count, code,
                                  datetime.now(timezone.utc).isoformat(), detail)
            log.write(json.dumps(asdict(row), ensure_ascii=False, sort_keys=True) + "\n")
            log.flush()
            os.fsync(log.fileno())
        return row


@dataclass(frozen=True, slots=True)
class ArenaASource:
    rank: str
    name: str
    version: str
    license: str
    primary_response: str
    grouping_key: str
    challenge_regime: str
    mandatory_exclusions: tuple[str, ...]
    field_aliases: tuple[tuple[str, tuple[str, ...]], ...]


PERMANENT_EXCLUSIONS = (
    "TU Delft Yacht", "NASA Airfoil", "NASA C-MAPSS FD003", "SciLaws-Real Type II",
)

# Aliases describe required fields after unpacking, joining component files and
# reshaping any wide tables. Each role is resolved in tuple order, never by fit.
ARENA_A_PRIMARY = (
    ArenaASource(
        "1", "Sandia PV-IV-EL", "OpenEI / DOE latest release, AnonDB.csv + IV Data.zip ONLY",
        "CC BY", "Measured forward-sweep current I (A) at voltage V (V)",
        "Module Model ID (Model → Module_Model → Brand if model absent), keeping all repeats "
        "of a physical module together",
        "High-voltage knee (V > 0.75 * V_max_cal_median)",
        ("EL Data.zip images", "All full-curve summaries (Isc, Voc, Pmp, Imp, Vmp, FF)"),
        (("model", ("Model", "Module_Model", "Brand")),
         ("module_id", ("Module_ID", "Module", "Serial_Number")),
         ("voltage", ("V", "Voltage", "Voltage_V")),
         ("current", ("I", "Current", "Current_A"))),
    ),
    ArenaASource(
        "2", "UConn–ISU–ILCC Battery Aging",
        "Digital Commons @ UConn v1, CyclingParameters.csv + rpt_data.zip RPT capacity tests",
        "CC BY 4.0", "Measured remaining discharge capacity Q_rem (Ah)",
        "Operating condition ID (Condition_ID, 11 conditions) × Cell ID "
        "(hold out operating conditions, keep all cycles of a cell together)",
        "Late aging (cycle_index > median_cal_cycle)",
        ("Future capacity tests", "realized EOL cycle", "full-life degradation summaries"),
        (("condition_id", ("Condition_ID", "ConditionID", "Operating_Condition_ID")),
         ("cell_id", ("Cell_ID", "CellID", "Cell")),
         ("cycle_index", ("cycle_index", "CycleIndex", "Cycle")),
         ("q_rem", ("Q_rem", "Discharge_Capacity_Ah", "Discharge_Capacity"))),
    ),
    ArenaASource(
        "3", "UCI Concrete Compressive Strength", "UCI ID 165", "CC BY 4.0",
        "Compressive strength (MPa)",
        "Deterministic recipe cluster of the 7 ingredient columns (exact <= 1e-6 mixes merged "
        "first, then deterministic Ward clustering into K = 24 recipe clusters)",
        "Late curing age (age_days > 28)",
        ("Any split placing the same mix recipe across train and eval at different ages",),
        (("cement", ("Cement", "Cement (component 1)(kg in a m^3 mixture)")),
         ("slag", ("Blast_Furnace_Slag", "Slag", "Blast Furnace Slag (component 2)(kg in a m^3 mixture)")),
         ("fly_ash", ("Fly_Ash", "FlyAsh", "Fly Ash (component 3)(kg in a m^3 mixture)")),
         ("water", ("Water", "Water (component 4)(kg in a m^3 mixture)")),
         ("superplasticizer", ("Superplasticizer", "Superplasticizer (component 5)(kg in a m^3 mixture)")),
         ("coarse_aggregate", ("Coarse_Aggregate", "Coarse Aggregate (component 6)(kg in a m^3 mixture)")),
         ("fine_aggregate", ("Fine_Aggregate", "Fine Aggregate (component 7)(kg in a m^3 mixture)")),
         ("age_days", ("Age_days", "Age", "Age (day)")),
         ("strength", ("Compressive_Strength", "Strength", "Concrete compressive strength(MPa, megapascals)"))),
    ),
    ArenaASource(
        "4", "UCI Hydraulic Systems", "UCI ID 447", "CC BY 4.0",
        "Late-cycle measured temperature TS1 (°C) (mean over seconds 50..59, resolved strictly over pressure)",
        "Complete component-state tuple (cooler, valve, pump_leak, accumulator) + non-overlapping cycle runs",
        "Degraded fault states (cooler < 100 ∨ valve < 100 ∨ pump_leak > 0 ∨ accumulator < 130)",
        ("Seconds 20..59 of all channels", "virtual efficiency (CE, CP, SE)", "overlapping windows"),
        (("cooler", ("cooler", "Cooler_Condition")), ("valve", ("valve", "Valve_Condition")),
         ("pump_leak", ("pump_leak", "Internal_Pump_Leakage")),
         ("accumulator", ("accumulator", "Hydraulic_Accumulator")),
         ("ts1", ("TS1", "TS_1"))),
    ),
    ArenaASource(
        "5", "UCI Gas Sensor Array Drift", "UCI ID 270", "CC BY 4.0",
        "Steady-state resistance response S1_f1 (feature index 1 of Sensor #1, resolved strictly to Sensor #1)",
        "Chronological drift batch (Batch 1..10)",
        "Temporal drift (Batch >= 7) (resolved strictly to drift over dose)",
        ("All other Sensor-1 derived features (S1_f2..S1_f8)", "later-batch calibration transforms"),
        (("batch", ("Batch", "Batch_ID")), ("s1_f1", ("S1_f1", "Sensor_1_Feature_1", "1"))),
    ),
    ArenaASource(
        "6", "UCI Fan Accelerometer", "UCI ID 846", "CC BY 4.0",
        "Windowed RMS vibration magnitude √(mean(x²+y²+z²)) per complete (wconfid, pctid) record",
        "Complete (wconfid, pctid) configuration–speed record",
        "High fan speed (pctid >= 75)",
        ("Splitting windows from the same (wconfid, pctid) record", "single-fan scope (no cross-device claim)"),
        (("wconfid", ("wconfid", "wconf_id")), ("pctid", ("pctid", "pct_id")),
         ("x", ("x", "acc_x")), ("y", ("y", "acc_y")), ("z", ("z", "acc_z"))),
    ),
    ArenaASource(
        "7", "UCI Beijing Multi-Site Air Quality", "UCI ID 501", "CC BY 4.0",
        "24-hour-ahead PM2.5 (μg/m³) at t+24h from causal lagged history [t-23h..t]",
        "Station cluster (3 deterministic 4-station clusters ordered lexicographically) × "
        "non-overlapping forward calendar year blocks",
        "Winter haze season (month in {11, 12, 1, 2})",
        ("Contemporaneous PM10/SO2/NO2/CO/O3", "future weather", "cross-station imputation"),
        (("station", ("Station", "Station_ID")), ("year", ("Year",)), ("month", ("Month",)),
         ("day", ("Day",)), ("hour", ("Hour",)), ("pm2_5", ("PM2.5", "PM25"))),
    ),
    ArenaASource(
        "8", "CAMELS-GB v2",
        "EIDC DOI 10.5285/9a46d428-958f-4ac1-86eb-94eee70c0955, daily hydrometeorological CSVs "
        "+ static landscape attributes ONLY", "OGL",
        "Observed daily specific river discharge discharge_spec (mm/day) at t+1d from causal lagged history",
        "Hydrometric drainage region / nested basin cluster (keeping nested catchments together) × "
        "forward hydrological water-year blocks (Oct–Sep)",
        "Wet / high-flow season (month in {11, 12, 1, 2, 3})",
        ("Modeled discharge (simulated_*)", "full-period target-derived hydrology signatures "
         "(q_mean, q95, baseflow_index)"),
        (("catchment_id", ("Catchment_ID", "Gauge_ID")), ("date", ("Date", "Timestamp")),
         ("region", ("Hydrometric_Drainage_Region", "Drainage_Region", "Nested_Basin_Cluster")),
         ("discharge_spec", ("discharge_spec", "Discharge_Spec_mm_day"))),
    ),
)

ARENA_A_RESERVES = (
    ArenaASource(
        "R1", "UCI ElectricityLoadDiagrams", "UCI ID 321", "CC BY 4.0",
        "Next-day peak load (kW) at t+1d",
        "Held-out client ID clusters (16 deterministic clusters) × non-overlapping forward quarter blocks",
        "Peak-demand season (month in {6, 7, 8, 12, 1, 2})",
        ("Pre-activation zero periods", "DST transition days"),
        (("client_id", ("Client_ID", "Client")), ("timestamp", ("Timestamp", "Date_Time", "Datetime")),
         ("load", ("Load_kW", "Load"))),
    ),
    ArenaASource(
        "R2", "UCI UJIIndoorLoc", "UCI ID 310", "CC BY 4.0",
        "Observed RSSI (dBm) of highest-coverage active WAP per building",
        "Complete (BUILDINGID, FLOOR, SPACEID, PHONEID) cell", "Upper floors (FLOOR >= 3)",
        ("Non-detection sentinel +100 (removed prior to modeling, never treated as physical RSSI)",),
        (("building_id", ("BUILDINGID", "Building_ID")), ("floor", ("FLOOR",)),
         ("space_id", ("SPACEID", "Space_ID")), ("phone_id", ("PHONEID", "Phone_ID")),
         ("wap", ("WAP", "WAP_ID")), ("rssi", ("RSSI", "RSSI_dBm"))),
    ),
)
ARENA_A_SOURCES = ARENA_A_PRIMARY + ARENA_A_RESERVES


BATTERIES_REPO = "leanprover-community/batteries"
MATHLIB_REPO = "leanprover-community/mathlib4"
LEAN_VERSION = "4.35.0"
LEAN_TAG = "v" + LEAN_VERSION
LEAN_COMMIT = "eb6cafb7290e8bd5f2937522d8d804f58f02bafc"
BWRAP_VERSION = "0.6.1"
PRIMARY_CANDIDATE_LIMIT = 3


@dataclass(frozen=True, slots=True)
class ArenaBCandidate:
    class_rank: int
    rank: int
    module: str
    repository: str
    tag: str = LEAN_TAG
    license: str = "Apache-2.0"


@dataclass(frozen=True, slots=True)
class ArenaBClass:
    rank: int
    name: str
    primary_modules: tuple[str, ...]
    reserve_module: str

    @property
    def candidates(self) -> tuple[ArenaBCandidate, ...]:
        if len(self.primary_modules) != PRIMARY_CANDIDATE_LIMIT:
            raise ValueError("wrong primary candidate count")
        primary = tuple(ArenaBCandidate(self.rank, i, path, BATTERIES_REPO)
                        for i, path in enumerate(self.primary_modules, 1))
        reserve = ArenaBCandidate(self.rank, 4, self.reserve_module, MATHLIB_REPO)
        return tuple(sorted((*primary, reserve), key=lambda c: (c.rank, c.module)))


ARENA_B_CLASSES = (
    ArenaBClass(1, "Sequence indexing & bounds",
                ("Batteries.Data.Array.Lemmas", "Batteries.Data.Vector.Lemmas", "Batteries.Data.List.Lemmas"),
                "Mathlib.Data.List.GetD"),
    ArenaBClass(2, "Finite-map updates & lookup",
                ("Batteries.Data.RBMap.Lemmas", "Batteries.Data.AssocList", "Batteries.Data.HashMap"),
                "Mathlib.Data.Finmap"),
    ArenaBClass(3, "Integer division & remainder",
                ("Batteries.Data.Int.Lemmas", "Batteries.Data.Nat.Gcd", "Batteries.Data.Rat.Lemmas"),
                "Mathlib.Data.Int.ModEq"),
    ArenaBClass(4, "Fixed-width shifts & conversions",
                ("Batteries.Data.BitVec.Lemmas", "Batteries.Data.UInt", "Batteries.Data.ByteArray"),
                "Mathlib.Data.ZMod.Defs"),
    ArenaBClass(5, "Interval & order reasoning",
                ("Batteries.Data.Fin.Lemmas", "Batteries.Data.Range.Lemmas", "Batteries.Data.Ord.Basic"),
                "Mathlib.Order.Interval.Finset.Nat"),
)


@dataclass(frozen=True, slots=True)
class RosterDecision:
    code: AdmissionCode | str
    selected: tuple[ArenaASource | ArenaBCandidate, ...]
    attempts: tuple[tuple[ArenaASource | ArenaBCandidate, AdmissionCode | str], ...]

    @property
    def status(self) -> str:
        return "PASS" if self.code == AdmissionCode.ELIG_PASS else "HOLD"


def select_arena_a(screen: Callable[[ArenaASource], AdmissionCode | str]) -> RosterDecision:
    """The screener logs each attempt. Stop at eight or at the first deferral."""
    selected, attempts = [], []
    for source in ARENA_A_SOURCES:
        code = _code(screen(source))
        attempts.append((source, code))
        if code in (DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL, AdmissionCode.REJ_EXHAUSTED_ROSTER_HOLD):
            return RosterDecision(code, tuple(selected), tuple(attempts))
        if code == AdmissionCode.ELIG_PASS:
            selected.append(source)
            if len(selected) == len(ARENA_A_PRIMARY):
                return RosterDecision(code, tuple(selected), tuple(attempts))
    return RosterDecision(AdmissionCode.REJ_EXHAUSTED_ROSTER_HOLD, tuple(selected), tuple(attempts))


def select_arena_b(
    screen: Callable[[ArenaBCandidate, frozenset[str]], tuple[AdmissionCode | str, Iterable[str]]],
) -> RosterDecision:
    """Take the first independent external module closure per class.

    The screener receives all previously claimed modules for its admission log.
    A module and its external imports consume their lineage together.
    """
    selected, attempts = [], []
    claimed = frozenset()
    for family in ARENA_B_CLASSES:
        for candidate in family.candidates:
            result, imports = screen(candidate, claimed)
            code = _code(result)
            lineage = frozenset((candidate.module, *imports))
            if code == AdmissionCode.ELIG_PASS and claimed.intersection(lineage):
                code = AdmissionCode.REJ_DEPENDENCY_OVERLAP
            attempts.append((candidate, code))
            if code in (DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL, AdmissionCode.REJ_EXHAUSTED_ROSTER_HOLD):
                return RosterDecision(code, tuple(selected), tuple(attempts))
            if code == AdmissionCode.ELIG_PASS:
                selected.append(candidate)
                claimed |= lineage
                break
        else:
            return RosterDecision(AdmissionCode.REJ_EXHAUSTED_ROSTER_HOLD, tuple(selected), tuple(attempts))
    return RosterDecision(AdmissionCode.ELIG_PASS, tuple(selected), tuple(attempts))
