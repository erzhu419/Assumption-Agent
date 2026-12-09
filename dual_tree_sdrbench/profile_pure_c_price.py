"""Whole-volume single-threaded C-core host price calibration (no per-tile Python slicing; Zstd uses threads=0 synchronous single-threaded mode and allocates one Python bytes buffer for compressed/decompressed output)."""

import ctypes
import json
import time
from pathlib import Path
import numpy as np
import zstandard as zstd

from dual_tree_sdrbench.codec_wrapper import load_codec_lib
from dual_tree_sdrbench.datasets import load_source_field_u32

WORKTREE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-dual-tree-cliff")
OUT_PATH = WORKTREE / "workflow/03_diagnosis/batch_010_proto10_sdrbench_lossless_predictor_source/evidence/r8_clock0_5_pure_c_price.json"


def main():
    lib = load_codec_lib()
    print("=" * 96)
    print("WHOLE-VOLUME SINGLE-THREADED C-CORE HOST PRICE AUDIT (threads=0, 2 REPEATS EACH, BIT-EXACT)")
    print("=" * 96, flush=True)
    report = {"XOR_PACK": {}, "RES_ZSTD": {}}
    for name in ("CESM_ATM_T", "NYX_BARYON"):
        report["XOR_PACK"][name] = {}
        report["RES_ZSTD"][name] = {}
        arr = load_source_field_u32(name, "scored")
        Z, Y, X = arr.shape
        n = arr.size
        res = np.empty(n, dtype="<u4")
        dst = np.empty(n, dtype="<u4")
        max_len = ((n + 15) // 16) + 4 * n + 16
        out = np.empty(max_len, dtype=np.uint8)
        shuf = np.empty(4 * n, dtype=np.uint8)
        cctx = zstd.ZstdCompressor(level=3, threads=0)
        dctx = zstd.ZstdDecompressor()

        for pid, pname in ((1, "PREV_X_XOR"), (16, "LOR2D_XOR"), (17, "LOR3D_XOR")):
            times = []
            for rep in range(2):
                t0 = time.perf_counter()
                lib.encode_tile_residuals(
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    Z, Y, X, pid, 1,
                )
                t1 = time.perf_counter()
                w = lib.xor_pack_encode(
                    res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    n,
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    16,
                )
                t2 = time.perf_counter()
                c = lib.xor_pack_decode(
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    w,
                    res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    n,
                    16,
                )
                t3 = time.perf_counter()
                lib.decode_tile_residuals(
                    res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    Z, Y, X, pid, 1,
                )
                t4 = time.perf_counter()
                assert c == w and np.array_equal(arr.ravel(), dst)
                times.append((t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0))
            p, pk, up, dc, tot = times[1]
            report["XOR_PACK"][name][pname] = {
                "archive_bytes": int(w),
                "ratio": round(arr.nbytes / int(w), 4),
                "rep1_sec": round(times[0][4], 4),
                "rep2_warm_sec": round(tot, 4),
                "breakdown_rep2": {"pred_sec": round(p, 4), "pack_sec": round(pk, 4), "unpack_sec": round(up, 4), "dec_sec": round(dc, 4)},
                "exact_bit_match": True,
                "ge_2s_warm": tot >= 2.0,
            }
            print(
                f"  WHOLE-VOL XOR_PACK | {name:10s} | {pname:10s} | "
                f"rep1={times[0][4]:.3f}s rep2={tot:.3f}s (pred={p:.3f} pack={pk:.3f} unpack={up:.3f} dec={dc:.3f}) | "
                f"bytes={w:11,d} ({arr.nbytes/w:.2f}x)",
                flush=True,
            )

        for pid, pname in ((4, "F2U_DIFF_X"), (7, "LOR2D"), (8, "LOR3D")):
            times = []
            for rep in range(2):
                t0 = time.perf_counter()
                lib.encode_tile_residuals(
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    Z, Y, X, pid, 0,
                )
                t1 = time.perf_counter()
                lib.byte_shuffle_u32(
                    res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    shuf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    n,
                )
                comp = cctx.compress(memoryview(shuf))
                t2 = time.perf_counter()
                raw = dctx.decompress(comp, max_output_size=4 * n)
                buf = np.frombuffer(raw, dtype=np.uint8)
                lib.byte_unshuffle_u32(
                    buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    n,
                )
                t3 = time.perf_counter()
                lib.decode_tile_residuals(
                    res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    Z, Y, X, pid, 0,
                )
                t4 = time.perf_counter()
                assert np.array_equal(arr.ravel(), dst)
                times.append((t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0))
            p, zc, zd, dc, tot = times[1]
            report["RES_ZSTD"][name][pname] = {
                "archive_bytes": len(comp),
                "ratio": round(arr.nbytes / len(comp), 4),
                "rep1_sec": round(times[0][4], 4),
                "rep2_warm_sec": round(tot, 4),
                "breakdown_rep2": {"pred_sec": round(p, 4), "shuf_zstd_sec": round(zc, 4), "unzstd_unshuf_sec": round(zd, 4), "dec_sec": round(dc, 4)},
                "exact_bit_match": True,
                "ge_2s_warm": tot >= 2.0,
            }
            print(
                f"  WHOLE-VOL RES_ZSTD | {name:10s} | {pname:10s} | "
                f"rep1={times[0][4]:.3f}s rep2={tot:.3f}s (pred={p:.3f} shuf+z={zc:.3f} unz+un={zd:.3f} dec={dc:.3f}) | "
                f"bytes={len(comp):11,d} ({arr.nbytes/len(comp):.2f}x)",
                flush=True,
            )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved pure-C price ledger to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
