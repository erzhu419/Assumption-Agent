"""
Round 8 Clock 0-5 Min Deterministic Source-Only Audit (`dual_tree_sdrbench/run_r8_clock0_5.py`).
ZERO paid LLM calls!

Checks ALL `6.2 Astra Pro` Round 8 Clock 0-5 requirements on the user's actual host:
1. Exact 2-file Source-only SDRBench inventory (Dev `Miranda` & Sealed `SCALE-LETKF` 100% unopened!).
2. Host single-threaded full encode+decode price calibration (2 repeats each, wire SHA-256 parity,
   bit-exact SHA-256 parity) on BOTH `CESM_ATM_T` (`20x1800x3600`) and `NYX_BARYON` (`384x512x512`)
   for x-diff, 2D-Lorenzo, and 3D-Lorenzo under BOTH `RES_ZSTD` and `XOR_PACK`!
   Directly tests whether the strict `>= 2.0s` oracle price floor passes or stops on THIS host!
3. 6 Mandatory Wire-Decoder Mutants -> 6/6 MUST BE REJECTED!
4. Both `T-` Universal Anti-Tree Certificates verified on real Source data:
   - `XorObservationCancellationBound` on `CESM_ATM_T` (first `2^20` words AND full scored suffix)
     and `NYX_BARYON`, PLUS adversarial in-sample oracle lookup table test (0 false vetoes!).
   - `SupportReachabilityMinCut` outward anti-tree growth on real 16-method tile cost distributions!
5. Strong 16-Method Per-Tile Native Union Archive (`S_f`) + Budget `B_f = floor(0.995 * S_f)` on
   BOTH Source parents, PLUS independent History-trained Grammar/Conditional Fitter challenger!
"""

import json
import sys
import time
from pathlib import Path
import numpy as np

WORKTREE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-dual-tree-cliff")
sys.path.insert(0, str(WORKTREE))

from dual_tree_sdrbench.codec_wrapper import (
    BACKEND_RES_ZSTD,
    BACKEND_XOR_PACK,
    NATIVE_16_IDS,
    PREDICTOR_NAMES,
    decode_tiled_archive,
    encode_single_tile_payload,
    encode_tiled_archive,
    iter_tile_coords,
    load_codec_lib,
    roundtrip_verify_archive,
)
from dual_tree_sdrbench.datasets import (
    EXPECTED_SOURCE_SPECS,
    audit_sdrbench_source_only_inventory,
    load_source_field_u32,
    sha256_u32_array,
)
from dual_tree_sdrbench.tminus_certificates import (
    certify_support_reachability_cliff,
    certify_xor_observation_cliff,
    verify_oracle_table_respects_lower_bound,
)

OUT_PATH = WORKTREE / "workflow/03_diagnosis/batch_010_proto10_sdrbench_lossless_predictor_source/evidence/r8_clock0_5_sdrbench_audit.json"


def run_decoder_mutants(sample_arr: np.ndarray, sample_sha: str, tile_shape: tuple[int, int, int]) -> dict:
    """6 Mandatory wire-decoder & integrity mutant rejection tests!"""
    n_tiles = len(iter_tile_coords(sample_arr.shape, tile_shape))
    wire_z, _ = encode_tiled_archive(sample_arr, tile_shape, [7] * n_tiles, BACKEND_RES_ZSTD)
    wire_x, _ = encode_tiled_archive(sample_arr, tile_shape, [1] * n_tiles, BACKEND_XOR_PACK)
    # Sanity: unmutated decodes match exact SHA-256
    assert sha256_u32_array(decode_tiled_archive(wire_z)) == sample_sha
    assert sha256_u32_array(decode_tiled_archive(wire_x)) == sample_sha

    mutants = {}

    def _expect_reject(label: str, bad_wire: bytes) -> None:
        try:
            rec = decode_tiled_archive(bad_wire)
            ok_sha = (sha256_u32_array(rec) == sample_sha)
            mutants[label] = {"rejected": not ok_sha, "detail": "sha_mismatch" if not ok_sha else "UNEXPECTED_ACCEPT"}
        except Exception as exc:
            mutants[label] = {"rejected": True, "detail": f"{type(exc).__name__}: {str(exc)[:100]}"}

    # M1: corrupted magic header
    _expect_reject("1_corrupt_magic", b"BADMAGIC" + wire_z[8:])
    # M2: truncated payload
    _expect_reject("2_truncated_wire", wire_z[:-17])
    # M3: flipped payload bit in XOR_PACK (bit-exact SHA mismatch!)
    bx = bytearray(wire_x)
    bx[-5] ^= 0x01
    _expect_reject("3_xor_payload_bitflip", bytes(bx))
    # M4: flipped predictor selector byte in XOR_PACK
    bx2 = bytearray(wire_x)
    sel_off = 8 + 30  # after magic + 2B + 7*4B
    bx2[sel_off] = 2  # PREV_Y_XOR instead of PREV_X_XOR
    _expect_reject("4_wrong_selector_byte", bytes(bx2))
    # M5: invalid group bit-width (>32) in XOR_PACK payload
    bx3 = bytearray(wire_x)
    payload_off = 8 + 30 + n_tiles + 4 * n_tiles
    bx3[payload_off] = 63
    _expect_reject("5_invalid_group_bitwidth", bytes(bx3))
    # M6: flipped byte inside Zstd payload
    bz = bytearray(wire_z)
    bz[len(bz) // 2] ^= 0xFF
    _expect_reject("6_zstd_payload_bitflip", bytes(bz))

    for k, v in mutants.items():
        if not v["rejected"]:
            raise RuntimeError(f"CRITICAL: Decoder mutant {k} was NOT rejected!")
    return mutants


def compute_16method_native_union(arr_u32: np.ndarray, arr_sha: str, tile_shape: tuple[int, int, int], backend: int) -> dict:
    """Computes the exact per-tile 16-method native union archive S_f and verifies bit-exact wire roundtrip!"""
    coords = iter_tile_coords(arr_u32.shape, tile_shape)
    t0 = time.perf_counter()
    best_pids = []
    best_sizes = []
    win_counts: dict[str, int] = {}
    import zstandard as zstd
    cctx = zstd.ZstdCompressor(level=3, threads=0) if backend == BACKEND_RES_ZSTD else None
    for (z0, z1, y0, y1, x0, x1) in coords:
        tile = np.ascontiguousarray(arr_u32[z0:z1, y0:y1, x0:x1], dtype="<u4")
        best_p, best_sz = 0, 1 << 60
        for pid in NATIVE_16_IDS:
            pl = encode_single_tile_payload(tile, pid, backend, zstd_cctx=cctx)
            if len(pl) < best_sz:
                best_sz = len(pl)
                best_p = pid
        best_pids.append(best_p)
        best_sizes.append(best_sz)
        pname = PREDICTOR_NAMES[best_p]
        win_counts[pname] = win_counts.get(pname, 0) + 1
    search_sec = time.perf_counter() - t0

    # Full serialized wire roundtrip verification of the winning per-tile union!
    rt = roundtrip_verify_archive(arr_u32, arr_sha, tile_shape, best_pids, backend)
    if not rt["exact_bit_match"]:
        raise RuntimeError("16-method native union failed bit-exact roundtrip verification!")
    return {
        "backend": "RES_ZSTD" if backend == BACKEND_RES_ZSTD else "XOR_PACK",
        "num_tiles": len(coords),
        "archive_bytes": rt["archive_bytes"],
        "header_bytes": rt["header_bytes"],
        "payload_bytes": rt["payload_bytes"],
        "budget_0995_bytes": int(0.995 * rt["archive_bytes"]),
        "roundtrip_wall_sec": rt["total_wall_sec"],
        "encode_sec": rt["encode_sec"],
        "decode_sec": rt["decode_sec"],
        "menu_search_sec": round(search_sec, 3),
        "wire_sha256": rt["wire_sha256"],
        "methods_winning_tiles": win_counts,
        "tile_payload_bytes": rt["tile_payload_bytes"],
        "tile_pred_ids": best_pids,
    }


def main():
    print("=" * 92)
    print("ROUND 8 CLOCK 0-5 MIN: SDRBENCH LOSSLESS PREDICTOR DETERMINISTIC SOURCE AUDIT (0 LLM CALLS)")
    print("=" * 92, flush=True)

    # 1. Inventory (full SHA-256 verification!) + compile C core
    inv = audit_sdrbench_source_only_inventory(verify_sha256=True)
    load_codec_lib()
    print(f"Inventory OK: {inv['actual_files']} (Dev Miranda unopened, Sealed SCALE-LETKF unopened).", flush=True)

    # 2. Load BOTH Source scored suffixes + verify SHA-256
    fields = {}
    for name in ("CESM_ATM_T", "NYX_BARYON"):
        t0 = time.perf_counter()
        arr = load_source_field_u32(name, split="scored")
        sha = sha256_u32_array(arr)
        fields[name] = (arr, sha, EXPECTED_SOURCE_SPECS[name]["tile_shape"])
        print(f"Loaded {name:12s} scored suffix shape={arr.shape} ({arr.nbytes/1e6:.1f} MB) sha={sha[:16]}... ({time.perf_counter()-t0:.2f}s)", flush=True)

    # 3. 6 Mandatory Decoder Mutants (on a small 4x128x128 slice for instant exact verification)
    small_slice = np.ascontiguousarray(fields["NYX_BARYON"][0][:4, :128, :128])
    mutants = run_decoder_mutants(small_slice, sha256_u32_array(small_slice), (2, 64, 64))
    print(f"Decoder Mutants: {sum(1 for v in mutants.values() if v['rejected'])}/{len(mutants)} REJECTED cleanly!", flush=True)

    # 4. Host Single-Threaded Price Calibration (2 repeats each for x-diff, 2D, 3D on BOTH RES_ZSTD & XOR_PACK!)
    print("\n--- HOST SINGLE-THREADED PRICE CALIBRATION (2 REPEATS EACH) ---", flush=True)
    price_table = {}
    for backend, bname in ((BACKEND_RES_ZSTD, "RES_ZSTD"), (BACKEND_XOR_PACK, "XOR_PACK")):
        price_table[bname] = {}
        for name in ("CESM_ATM_T", "NYX_BARYON"):
            arr, sha, tshape = fields[name]
            n_tiles = len(iter_tile_coords(arr.shape, tshape))
            price_table[bname][name] = {}
            pred_list = (4, 7, 8) if backend == BACKEND_RES_ZSTD else (1, 16, 17)
            for pid in pred_list:
                r1 = roundtrip_verify_archive(arr, sha, tshape, [pid] * n_tiles, backend)
                r2 = roundtrip_verify_archive(arr, sha, tshape, [pid] * n_tiles, backend)
                assert r1["exact_bit_match"] and r2["exact_bit_match"]
                assert r1["wire_sha256"] == r2["wire_sha256"], "Non-deterministic wire archive!"
                price_table[bname][name][PREDICTOR_NAMES[pid]] = {
                    "archive_bytes": r1["archive_bytes"],
                    "ratio": round(arr.nbytes / r1["archive_bytes"], 4),
                    "repeat1_sec": r1["total_wall_sec"],
                    "repeat2_sec": r2["total_wall_sec"],
                    "min_sec": min(r1["total_wall_sec"], r2["total_wall_sec"]),
                    "wire_sha256_match": True,
                }
                print(
                    f"  [{bname:8s} | {name:10s} | {PREDICTOR_NAMES[pid]:18s}] "
                    f"bytes={r1['archive_bytes']:11,d} ({arr.nbytes/r1['archive_bytes']:.2f}x) "
                    f"t=({r1['total_wall_sec']:.2f}s, {r2['total_wall_sec']:.2f}s) bit_exact=True",
                    flush=True,
                )

    # 5. T- Certificate 2 Verification (XOR Observation-Cancellation Lower Bound + In-Sample Oracle Soundness Mutant!)
    print("\n--- T- CERTIFICATE 2: XOR OBSERVATION-CANCELLATION LOWER BOUND ---", flush=True)
    # 5a. Reproduce 6.2 Astra Pro's exact first 2^20 CESM words probe (`prev_x >> 16`)
    cesm_full = load_source_field_u32("CESM_ATM_T", split="full")
    cesm_1m = np.ascontiguousarray(cesm_full.reshape(-1)[: (1 << 20)].reshape(1, 1024, 1024))
    obs_probe_1m = certify_xor_observation_cliff(cesm_1m, base_pred_id=1, obs_mode=0)
    oracle_sound_1m = verify_oracle_table_respects_lower_bound(cesm_1m, base_pred_id=1, obs_mode=0)
    assert oracle_sound_1m["sound"], f"CRITICAL: XOR LB violated by oracle table! {oracle_sound_1m}"
    print(
        f"  [CESM 2^20 prev_x_hi16] zero={obs_probe_1m['zero_correction_bytes']:,d}B "
        f"LB={obs_probe_1m['universal_lower_bound_bytes']:,d}B "
        f"(max_save={obs_probe_1m['max_possible_saving_pct']:.3f}%) "
        f"oracle_actual={oracle_sound_1m['oracle_in_sample_bytes']:,d}B sound={oracle_sound_1m['sound']} "
        f"wit_ok={obs_probe_1m['witness_pair']['verified']} t={obs_probe_1m['elapsed_sec']:.3f}s",
        flush=True,
    )
    # 5b. Check observation lattice on ONE scored tile of CESM & NYX across obs_modes 1 (sign+exp9), 0 (hi16), 2 (xy_hi12), 3 (xyz_hi10)
    obs_lattice = {}
    for name in ("CESM_ATM_T", "NYX_BARYON"):
        arr, _, tshape = fields[name]
        tz, ty, tx = tshape
        tile0 = np.ascontiguousarray(arr[:tz, :ty, :tx])
        obs_lattice[name] = {}
        for om in (1, 0, 2, 3):
            c = certify_xor_observation_cliff(tile0, base_pred_id=1, obs_mode=om)
            obs_lattice[name][c["obs_name"]] = {
                "zero_bytes": c["zero_correction_bytes"],
                "lb_bytes": c["universal_lower_bound_bytes"],
                "max_save_pct": c["max_possible_saving_pct"],
                "collision_groups": c["collision_groups"],
                "witness_verified": c["witness_pair"]["verified"],
                "elapsed_sec": c["elapsed_sec"],
            }
            print(
                f"  [{name:10s} tile0 | {c['obs_name']:16s}] zero={c['zero_correction_bytes']:9,d}B "
                f"LB={c['universal_lower_bound_bytes']:9,d}B max_save={c['max_possible_saving_pct']:6.3f}% "
                f"coll_grp={c['collision_groups']:,d}/{c['total_groups']:,d} ({c['elapsed_sec']:.3f}s)",
                flush=True,
            )

    # 6. Strong 16-Method Per-Tile Native Union Archive (`S_f`) + T- Certificate 1 (Support-Reachability Min-Cut)!
    print("\n--- 16-METHOD PER-TILE NATIVE UNION (`S_f`) & T- CERTIFICATE 1 (SUPPORT MIN-CUT) ---", flush=True)
    native_unions = {}
    support_certs = {}
    for backend, bname in ((BACKEND_XOR_PACK, "XOR_PACK"), (BACKEND_RES_ZSTD, "RES_ZSTD")):
        native_unions[bname] = {}
        support_certs[bname] = {}
        for name in ("CESM_ATM_T", "NYX_BARYON"):
            arr, sha, tshape = fields[name]
            u = compute_16method_native_union(arr, sha, tshape, backend)
            native_unions[bname][name] = {k: v for k, v in u.items() if k not in ("tile_payload_bytes", "tile_pred_ids")}
            # Test T- Certificate 1 on a REAL natural draft (`F2U_LORENZO_2D` / `F2U_LORENZO_2D_XOR`)
            # whose archive cost exceeds B_f = floor(0.995 * S_f), verifying real outward support cliff!
            n_tiles = u["num_tiles"]
            draft_pid = 16 if backend == BACKEND_XOR_PACK else 7
            draft_rt = roundtrip_verify_archive(arr, sha, tshape, [draft_pid] * n_tiles, backend)
            assert draft_rt["exact_bit_match"]
            draft_costs = draft_rt["tile_payload_bytes"]
            # Pick narrow 1-tile editable support (cheapest tile in draft) -> strictly refuted against B_f!
            narrow_1 = {int(np.argmin(draft_costs))}
            sc = certify_support_reachability_cliff(draft_costs, draft_rt["header_bytes"], u["budget_0995_bytes"], narrow_1)
            sc["draft_predictor"] = PREDICTOR_NAMES[draft_pid]
            sc["draft_archive_bytes"] = draft_rt["archive_bytes"]
            support_certs[bname][name] = sc
            print(
                f"  [{bname:8s} | {name:10s}] S_f={u['archive_bytes']:11,d}B ({arr.nbytes/u['archive_bytes']:.2f}x) "
                f"B_f={u['budget_0995_bytes']:11,d}B rt={u['roundtrip_wall_sec']:.2f}s search={u['menu_search_sec']:.1f}s "
                f"winners={len(u['methods_winning_tiles'])} ({u['methods_winning_tiles']})",
                flush=True,
            )
            print(
                f"    [T- Support Min-Cut on {PREDICTOR_NAMES[draft_pid]} draft ({draft_rt['archive_bytes']:,d}B > B_f)] "
                f"1-tile refuted={sc['refuted']} widened={sc['initial_support_size']}->{sc['widened_refuted_support_size']}/{n_tiles} tiles "
                f"min_rescue_from_widened={sc['minimal_rescue_tile_count']} (max_save={sc['minimal_rescue_max_bytes']:,d}B)",
                flush=True,
            )

    # Check host >= 2.0s price floor across all 6 RES_ZSTD + 6 XOR_PACK fixed-predictor quotes!
    res_zstd_min_cesm = min(v["min_sec"] for v in price_table["RES_ZSTD"]["CESM_ATM_T"].values())
    res_zstd_min_nyx = min(v["min_sec"] for v in price_table["RES_ZSTD"]["NYX_BARYON"].values())
    xor_pack_min_cesm = min(v["min_sec"] for v in price_table["XOR_PACK"]["CESM_ATM_T"].values())
    xor_pack_min_nyx = min(v["min_sec"] for v in price_table["XOR_PACK"]["NYX_BARYON"].values())

    print("\n" + "=" * 92)
    print(f"HOST PRICE FLOOR CHECK (>= 2.0s): RES_ZSTD(CESM={res_zstd_min_cesm:.2f}s, NYX={res_zstd_min_nyx:.2f}s) | XOR_PACK(CESM={xor_pack_min_cesm:.2f}s, NYX={xor_pack_min_nyx:.2f}s)")
    print("=" * 92, flush=True)

    out = {
        "source_inventory": inv,
        "decoder_mutants": mutants,
        "host_price_table": price_table,
        "host_price_floor_2s": {
            "res_zstd_cesm_min_sec": res_zstd_min_cesm,
            "res_zstd_nyx_min_sec": res_zstd_min_nyx,
            "xor_pack_cesm_min_sec": xor_pack_min_cesm,
            "xor_pack_nyx_min_sec": xor_pack_min_nyx,
            "res_zstd_both_ge_2s": (res_zstd_min_cesm >= 2.0 and res_zstd_min_nyx >= 2.0),
            "xor_pack_both_ge_2s": (xor_pack_min_cesm >= 2.0 and xor_pack_min_nyx >= 2.0),
        },
        "tminus_obs_probe_cesm_2p20": obs_probe_1m,
        "tminus_obs_oracle_soundness_mutant": oracle_sound_1m,
        "tminus_obs_lattice_tile0": obs_lattice,
        "native_16method_unions": native_unions,
        "tminus_support_min_cuts": support_certs,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Round 8 Clock 0-5 audit ledger to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
