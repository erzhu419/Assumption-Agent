"""Offline decoder and release checks for PTB LiBforSecUse V2 and METAS v1.3.

This implements the MCOS v3 FileWrapper subset used by LCT_Data.mat. SciPy
handles Level-5 tags, compression and ordinary arrays. Object IDs resolve via
the workspace directory, independent of the order of top-level variables.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from struct import unpack_from

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.io.matlab._mio5 import MatFile5Reader

_KEY = ["LCT_ID", "Cell_ID", "nCycle", "SOC"]
_TARGETS = ["Qcap_mAh", "SOH"]
_SCHEMA = {
    "metadata": [
        "LCT_ID",
        "Institution",
        "T_cycle_degC",
        "T_EIS_degC",
        "SOC_cycle_high",
        "DOD_cycle",
        "I_cycle_A",
    ],
    "exps": [*_KEY, "nFreqExp_EIS", "nFreqExp_NFRA", *_TARGETS],
    "data_EIS": [*_KEY, "nFreqExp_EIS", *_TARGETS, "freq_Hz", "Zreal_ohm", "Zimag_ohm"],
    "data_NFRA": [*_KEY, "nFreqExp_NFRA", *_TARGETS, "freq_Hz", "Y2_volt", "Y3_volt"],
}
_GRID = 10.0 ** (np.arange(-20, 41) / 10)
_Z_COLUMNS = [f"Z_{part}@10^{i / 10:.1f}_Hz" for i in range(-20, 41) for part in ("real", "imag")]


def _require(ok, message):
    if not ok:
        raise ValueError(f"LiBforSecUse: {message}")


def _opaque_value(obj, expected):
    # SciPy versions use different names for the opaque record fields.
    system, name, payload = tuple(obj.flat[0])[-3:]
    _require(
        system in ("MCOS", b"MCOS") and name in (expected, expected.encode()),
        f"expected MCOS {expected}",
    )
    return payload


def _workspace(workspace):
    stream = BytesIO(workspace.tobytes())
    _require(stream.read(8) == b"\x00\x01IM\0\0\0\0", "invalid little-endian workspace")
    reader = MatFile5Reader(stream, byte_order="<")
    reader.initialize_read()
    header, end = reader.read_var_header()
    wrapper = reader.read_var_array(header)["MCOS"].item()
    _require(stream.tell() == end, "workspace length mismatch")
    return _opaque_value(wrapper, "FileWrapper__").ravel()


def _property_sets(raw, names, values):
    # Each record holds a field count and triples (name, storage type, slot).
    # Name and object indices are one-based, value slots are zero-based.
    fields = np.frombuffer(raw, dtype="<u4")
    groups = [{}]  # null object
    pos = 2
    while pos < len(fields):
        size = int(fields[pos])
        end = pos + 1 + 3 * size
        _require(size > 0 and end <= len(fields), "malformed property set")
        group = {}
        for name, kind, slot in fields[pos + 1 : end].reshape(-1, 3):
            _require(
                kind == 1 and 0 < name < len(names) and slot < len(values),
                "invalid property reference",
            )
            group[names[name]] = values[slot]
        _require(len(group) == size, "duplicate property")
        groups.append(group)
        pos = end + end % 2  # eight-byte alignment
    return groups


def _string_column(packed, rows):
    # V2 only contains fixed-width ASCII identifiers stored as UTF-16LE
    # units after a uint64 shape header and one length per string.
    words = packed.ravel()
    _require(
        words.dtype == np.uint64 and tuple(words[:4]) == (1, 2, rows, 1),
        "unexpected MATLAB string shape",
    )
    width = int(words[4])
    _require(width > 0 and np.all(words[4 : 4 + rows] == width), "unexpected ID width")
    payload = words[4 + rows :].view("<u2")
    units = payload[: rows * width]
    _require(
        units.size == rows * width and np.all((units > 0) & (units < 128)),
        "truncated or non-ASCII identifier",
    )
    return units.astype("<u4").view(f"<U{width}")


def _decode(mat):
    cells = _workspace(mat["__function_workspace__"])
    directory = cells[0].tobytes()
    version, count, *offsets = unpack_from("<10I", directory)
    sections = offsets[:6]
    _require(
        version == 3 and sections == sorted(sections) and sections[-1] == len(directory),
        "unsupported MCOS directory",
    )
    names = [""] + directory[40 : sections[0]].decode("ascii").rstrip("\0").split("\0")
    _require(len(names) == count + 1, "bad MCOS name table")
    classes, strings, objects, tables, _ = [directory[a:b] for a, b in zip(sections, sections[1:])]
    classes = np.frombuffer(classes, dtype="<u4").reshape(-1, 4)
    objects = np.frombuffer(objects, dtype="<u4").reshape(-1, 6)
    # Two reserved cells precede the property values, two class metadata
    # cells follow. Strings use the saved-object section, tables the normal one.
    strings = _property_sets(strings, names, cells[2:-2])
    tables = _property_sets(tables, names, cells[2:-2])

    def resolve(ref, kind):
        ref = ref.ravel()
        _require(
            ref.size == 6 and tuple(ref[:4]) == (0xDD000000, 2, 1, 1),
            f"invalid scalar {kind} reference",
        )
        oid, cid = ref[4:]
        _require(
            0 < oid < len(objects)
            and 0 < cid < len(classes)
            and objects[oid, 0] == cid
            and names[classes[cid, 1]] == kind,
            f"unresolved {kind} object",
        )
        saved, normal = objects[oid, 3:5]
        return strings[saved] if kind == "string" else tables[normal]

    frames = {}
    for name, schema in _SCHEMA.items():
        table = resolve(_opaque_value(mat[name], "table"), "table")
        rows = int(table["nrows"].item())
        labels = [label.item() for label in table["varnames"].ravel()]
        data = table["data"].ravel()
        _require(
            labels == schema
            and table["ndims"].item() == 2
            and table["nvars"].item() == len(data) == len(labels),
            f"bad {name} schema",
        )
        columns = {}
        for label, column in zip(labels, data, strict=True):
            if label in {"Cell_ID", "LCT_ID", "Institution"}:
                column = _string_column(resolve(column, "string")["any"], rows)
            else:
                _require(
                    column.shape == (rows, 1) and np.isfinite(column).all(),
                    f"invalid {name}.{label}",
                )
                column = column.ravel()
                if label in {"nCycle", "SOC", "nFreqExp_EIS", "nFreqExp_NFRA"}:
                    _require(np.all(column == np.floor(column)), f"nonintegral {label}")
                    column = column.astype(np.int64)
            columns[label] = column
        frames[name] = pd.DataFrame(columns)
    return frames


def _check_frequencies(ex, data, kind, size):
    # V2 stores frequency rows in exps order. Check every row, including
    # repeated labels, frequency order and exact declared block lengths.
    field = f"nFreqExp_{kind}"
    n = ex[field].to_numpy()
    _require(len(data) == size == n.sum() and np.all(n >= 0), f"bad {kind} row count")
    parent = np.repeat(np.arange(len(ex)), n)
    for column in [*_KEY, field, "SOH"]:
        _require(
            np.array_equal(data[column].to_numpy(), ex[column].to_numpy()[parent]),
            f"{kind}.{column} disagrees with exps",
        )
    f = data.freq_Hz.to_numpy()
    _require(
        np.all(f > 0) and np.all((np.diff(parent) != 0) | (np.diff(f) > 0)),
        f"unordered or duplicate {kind} frequencies",
    )
    return parent, data.Qcap_mAh.to_numpy() - ex.Qcap_mAh.to_numpy()[parent]


def _check_external_sites(meta, ex, eis, parent):
    """Verify the two PTB institutions absent from METAS against the raw measurements."""
    site = ex.LCT_ID.map(meta.set_index("LCT_ID").Institution)
    fifth, sixth = site.eq("Institution 5"), site.eq("Institution 6")
    clean = ~(fifth | sixth)
    for number, mask in ((5, fifth), (6, sixth)):
        _require(
            mask.equals(ex.Cell_ID.str.startswith(f"Inst{number}-"))
            and ex.loc[mask, "Cell_ID"].nunique() == 4,
            f"Institution {number} metadata disagrees with PTB cell identifiers or count",
        )

    # Capacity is repeated across SOCs. Compare one cycle-zero value per cell.
    def cycle_zero(mask):
        return ex.loc[mask & ex.nCycle.eq(0)].drop_duplicates("Cell_ID").Qcap_mAh

    q5, q6, reference = cycle_zero(fifth), cycle_zero(sixth), cycle_zero(clean)
    _require(len(q5) == 4 and q5.eq(-1).all(), "Institution 5 must lack cycle-zero capacity")
    _require(
        len(q6) == 4 and q6.gt(0).all() and len(reference) == 26 and reference.gt(0).all(),
        "missing cycle-zero capacity for Institution 6 or reference cells",
    )
    capacity_shift = q6.median() - reference.median()
    _require(
        capacity_shift < 0,
        "Institution 6 must have lower median cycle-zero capacity than Institutions 1-4",
    )

    # Each ordered spectrum must bracket 2 kHz. Check the direction of the
    # inductive shift directly from native knots, independently of the model grid.
    f, z = eis.freq_Hz.to_numpy(), eis.Zimag_ohm.to_numpy()
    left = np.flatnonzero((f[:-1] < 2000) & (f[1:] >= 2000))
    _require(
        np.array_equal(parent[left], np.arange(len(ex)))
        and np.array_equal(parent[left], parent[left + 1]),
        "missing 2 kHz EIS bracket",
    )
    weight = np.log(2000 / f[left]) / np.log(f[left + 1] / f[left])
    reactance = z[left] + weight * (z[left + 1] - z[left])
    shift = np.median(reactance[fifth]) - np.median(reactance[clean])
    _require(shift > 0, "Institution 5 must have a positive median 2 kHz reactance shift")

    # Hardware names come from PTB V2 Table 1. The MAT file only stores institution IDs.
    return {
        "hardware_source": "PTB V2 Table 1",
        "Institution 5": {
            "cycling_hardware": "BaSyTec XCTS",
            "EIS_hardware": "Gamry Ref 3000",
            "cells": len(q5),
            "cycle_zero_capacity_missing": True,
            "log_linear_2kHz_imag_shift_vs_1_to_4_ohm": float(shift),
        },
        "Institution 6": {
            "cycling_hardware": "BioLogic VMP3",
            "EIS_hardware": "BioLogic VMP3",
            "cells": len(q6),
            "cycle_zero_capacity_shift_vs_1_to_4_mAh": float(capacity_shift),
        },
    }


def _check_raw(tables):
    meta, ex = tables["metadata"], tables["exps"]
    counts = {
        "LCTs": len(meta),
        "cells": ex.Cell_ID.nunique(),
        "institutions": meta.Institution.nunique(),
        "capacity": int((ex.Qcap_mAh > 0).sum()),
        "EIS": int((ex.nFreqExp_EIS > 0).sum()),
        "NFRA": int((ex.nFreqExp_NFRA > 0).sum()),
    }
    _require(
        counts
        == {"LCTs": 13, "cells": 34, "institutions": 6, "capacity": 5422, "EIS": 5479, "NFRA": 986},
        f"PTB counts disagree: {counts}",
    )
    _require(
        set(meta.Institution) == {f"Institution {i}" for i in range(1, 7)}
        and meta.LCT_ID.is_unique
        and set(meta.LCT_ID) == set(ex.LCT_ID)
        and ex.groupby("Cell_ID").LCT_ID.nunique().eq(1).all(),
        "invalid LCT mapping",
    )
    measured = ex.Qcap_mAh > 0
    _require(
        len(ex) == 5479
        and not ex.duplicated(_KEY).any()
        and ex.loc[~measured, _TARGETS].eq(-1).all().all()
        and ex.loc[measured, "SOH"].gt(0).all()
        and ex.groupby(["Cell_ID", "nCycle"])[_TARGETS].nunique().eq(1).all().all(),
        "inconsistent experimental conditions or missing-capacity sentinels",
    )
    valid = ex[measured].sort_values("nCycle")
    initial = valid.groupby("Cell_ID").Qcap_mAh.first()
    deviation = (valid.SOH - valid.Qcap_mAh / valid.Cell_ID.map(initial)).abs()
    affected = valid.loc[deviation >= 1e-4, "Cell_ID"].value_counts().to_dict()
    _require(affected == {"Inst2-06": 119, "Inst2-07": 114}, "unexpected SOH discrepancy")

    eis_parent, eis_delta = _check_frequencies(ex, tables["data_EIS"], "EIS", 317152)
    _require(not np.any(eis_delta), "EIS capacity disagrees with exps")
    external = _check_external_sites(meta, ex, tables["data_EIS"], eis_parent)

    # In the original NFRA table two cells use Q_initial * SOH. Preserve both
    # representations and expose their disagreement with the exps/EIS labels.
    nfra = tables["data_NFRA"]
    parent, delta = _check_frequencies(ex, nfra, "NFRA", 26586)
    different = delta != 0
    cells = nfra.loc[different, "Cell_ID"].value_counts().to_dict()
    spectra = np.unique(parent[different]).size
    _require(
        cells == {"Inst2-06": 4288, "Inst2-07": 4315}
        and spectra == 319
        and np.allclose(
            nfra.Qcap_mAh[different],
            (nfra.SOH * nfra.Cell_ID.map(initial))[different],
            rtol=0,
            atol=1e-9,
        ),
        "unexpected NFRA capacity discrepancy",
    )
    return {
        **counts,
        "external_sites": external,
        "table_rows": {k: len(v) for k, v in tables.items()},
        "measured_cell_cycles": len(valid.drop_duplicates(["Cell_ID", "nCycle"])),
        "missing_capacity_rows": int((~measured).sum()),
        "SOH_vs_Q_over_first_measured_Q": {
            "rows_at_least_1e-4_by_cell": affected,
            "max_abs_diff": float(deviation.max()),
        },
        "NFRA_vs_exps_Qcap_mAh": {
            "frequency_rows_by_cell": cells,
            "spectra": spectra,
            "max_abs_diff": float(np.abs(delta).max()),
            "note": "Affected NFRA values equal first measured capacity times reported SOH. "
            "Raw values are preserved. EIS agrees with exps on every row.",
        },
    }


def load_libforsecuse_raw(mat_path, cache_dir=None) -> dict[str, pd.DataFrame]:
    """Decode all four PTB tables. Optional CSV export occurs only after validation."""
    tables = _decode(loadmat(mat_path, appendmat=False))
    _check_raw(tables)
    if cache_dir is not None:
        directory = Path(cache_dir)
        directory.mkdir(parents=True, exist_ok=True)
        for name, data in tables.items():
            data.to_csv(directory / f"{name}.csv.gz", index=False)
    return tables


def load_metas_csv(path) -> pd.DataFrame:
    """Read the wide METAS table. Missing spline endpoints remain missing."""
    metas = pd.read_csv(path)
    _require(list(metas.columns[12:]) == _Z_COLUMNS, "unexpected METAS grid or column order")
    return metas


def verify_metas(tables, metas: pd.DataFrame) -> dict:
    """Check all METAS keys and compare complex spectra without extrapolation.

    Sites 3 and 4 have no exact grid coincidences. In addition to direct
    comparisons at identical Hz, independently interpolate raw Z linearly in
    log frequency and check the median discrepancy *for each spectrum*.
    """
    raw_checks = _check_raw(tables)
    ex, eis = tables["exps"], tables["data_EIS"]
    matched = pd.MultiIndex.from_frame(metas[_KEY])
    rows = pd.MultiIndex.from_frame(ex[_KEY]).get_indexer(matched)
    _require(
        len(rows) == 4297
        and matched.is_unique
        and (rows >= 0).all()
        and metas.Cell_ID.nunique() == 26,
        "missing or duplicate METAS key",
    )
    by_site = metas.Institution.value_counts().to_dict()
    _require(
        by_site
        == {
            "Institution 1": 2297,
            "Institution 2": 1217,
            "Institution 3": 607,
            "Institution 4": 176,
        },
        "bad METAS coverage",
    )
    meta = tables["metadata"].set_index("LCT_ID").loc[metas.LCT_ID]
    clean = ex.LCT_ID.isin(meta.index) & ex.Qcap_mAh.gt(0)
    unpaired = clean.to_numpy(copy=True)
    unpaired[rows] = False
    _require(clean.iloc[rows].all() and unpaired.sum() == 3, "unexpected unmatched METAS keys")
    for field in ("Institution", "T_cycle_degC", "SOC_cycle_high", "DOD_cycle"):
        _require(np.array_equal(meta[field], metas[field]), f"METAS {field} mismatch")
    _require(
        np.array_equal(ex.nFreqExp_EIS.to_numpy()[rows], metas.nFreqExp_EIS),
        "METAS spectrum length mismatch",
    )
    diffs = {}
    for field in _TARGETS:
        maximum = float(np.abs(ex[field].to_numpy()[rows] - metas[field].to_numpy()).max())
        _require(maximum < 1e-4, f"METAS {field} max discrepancy {maximum}")
        diffs[f"max_abs_{field}_diff"] = maximum

    z = eis.Zreal_ohm.to_numpy() + 1j * eis.Zimag_ohm.to_numpy()
    hz = eis.freq_Hz.to_numpy()
    offsets = np.r_[0, np.cumsum(ex.nFreqExp_EIS.to_numpy())]
    values = metas[_Z_COLUMNS].to_numpy(dtype=float).reshape(len(rows), len(_GRID), 2)
    reference = values[:, :, 0] + 1j * values[:, :, 1]
    projected = np.empty_like(reference)
    exact = np.empty(reference.shape, dtype=bool)
    log_grid = np.log10(_GRID)
    for i, row in enumerate(rows):
        block = slice(offsets[row], offsets[row + 1])
        f = hz[block]
        exact[i] = np.isin(_GRID, f)
        projected[i] = np.interp(log_grid, np.log10(f), z[block], left=np.nan, right=np.nan)
    common = np.isfinite(projected)
    _require(
        not np.isinf(values).any()
        and np.isnan(values).sum() == 2 * 677
        and np.array_equal(np.isnan(values[:, :, 0]), np.isnan(values[:, :, 1]))
        and np.isfinite(reference[common]).all()
        and np.all(common.sum(axis=1) > 0)
        and common.sum() == 261397,
        "unexpected METAS missingness inside native support",
    )
    errors = projected - reference
    _require(
        exact.sum() == 11579 and np.abs(errors[exact]).max() < 1e-4,
        "direct METAS comparison failed at identical frequencies",
    )
    medians = np.nanmedian(np.abs(errors), axis=1)
    _require(np.all(medians < 1e-4), f"METAS median complex error up to {medians.max()} ohm")

    def summary(mask):
        d = errors[mask][common[mask]]
        knots = errors[mask][exact[mask]]
        return {
            "frequency_pairs": int(d.size),
            "exact_frequency_pairs": int(knots.size),
            "median_abs_exact_Zreal_ohm_diff": (
                float(np.median(np.abs(knots.real))) if knots.size else None
            ),
            "median_abs_exact_Zimag_ohm_diff": (
                float(np.median(np.abs(knots.imag))) if knots.size else None
            ),
            "median_abs_Zreal_ohm_diff": float(np.median(np.abs(d.real))),
            "median_abs_Zimag_ohm_diff": float(np.median(np.abs(d.imag))),
            "max_row_median_complex_diff_ohm": float(medians[mask].max()),
            "max_complex_diff_ohm": float(np.abs(d).max()),
        }

    return {
        "raw_checks": raw_checks,
        "matched_rows": len(rows),
        "matched_cells": metas.Cell_ID.nunique(),
        "matched_by_institution": by_site,
        "measured_sites_1_to_4_absent_from_metas": ex.loc[unpaired, _KEY].to_dict("records"),
        **diffs,
        "comparison": "Direct at identical Hz, otherwise linear interpolation of raw Z "
        "in log10(Hz) across the shared support of each trace.",
        "missing_metas_pairs": int(np.isnan(reference).sum()),
        "finite_metas_pairs_outside_native_support": int((~common & np.isfinite(reference)).sum()),
        "max_exact_complex_diff_ohm": float(np.abs(errors[exact]).max()),
        **summary(slice(None)),
        "by_institution": {
            site: summary(metas.Institution.eq(site).to_numpy()) for site in sorted(by_site)
        },
    }
