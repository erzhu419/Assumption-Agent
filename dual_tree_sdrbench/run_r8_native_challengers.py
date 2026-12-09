"""
Round 8 Clock 0-5 Native Challengers Benchmark (`dual_tree_sdrbench/run_r8_native_challengers.py`).
ZERO paid LLM calls!

Evaluates ALL four required Clock 0-5 native challengers on BOTH Source scored suffixes
(`CESM_ATM_T` & `NYX_BARYON`) against the 16-method Per-Tile Native Union `S_f` and target
`B_f = floor(0.995 * S_f)` (using the exact same tile partition AND bit-exact SHA-256 verification!):

1. External Industry Lossless Float Compressors (`fpzip` precision=0, `zfp` MODE_REVERSIBLE).
2. Ordinary Native Grammar Search (14 causal 3D predictors outside the 16-method menu:
   Paeth, Damped 2D/3D Lorenzo, Cubic X3, Quadratic XY, Gradient-Adaptive 2D/3D, Clamped 3D,
   and exact IEEE-754 float32 arithmetic Lorenzo/Linear/Avg predictors) — single-method AND
   per-tile union augmented with the grammar!
3. History-Trained 10-Tap Fixed-Point Linear Stencil (Global OLS + 4-Context Gradient-Conditioned OLS),
   fitted STRICTLY on History planes (`CESM z < 6`, `NYX z < 128`) and evaluated bit-exactly on
   Scored suffix with quantized weights serialized into the wire header!
4. Pure-C Zero-Copy Single-Threaded Host Price Audit (recorded directly in the unified Clock 0-5 JSON!).
"""

import ctypes
import hashlib
import json
import struct
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import zstandard as zstd

WORKTREE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-dual-tree-cliff")
sys.path.insert(0, str(WORKTREE))

from dual_tree_sdrbench.codec_wrapper import (
    BACKEND_RES_ZSTD,
    BACKEND_XOR_PACK,
    DEFAULT_GROUP_SIZE,
    WIRE_MAGIC,
    iter_tile_coords,
    load_codec_lib,
)
from dual_tree_sdrbench.datasets import (
    EXPECTED_SOURCE_SPECS,
    load_source_field_u32,
    sha256_u32_array,
)

CHAL_SRC = WORKTREE / "dual_tree_sdrbench/challenger_core.c"
CHAL_SO = WORKTREE / "dual_tree_sdrbench/libchallenger_core.so"
BASE_AUDIT_PATH = WORKTREE / "workflow/03_diagnosis/batch_010_proto10_sdrbench_lossless_predictor_source/evidence/r8_clock0_5_sdrbench_audit.json"
OUT_PATH = WORKTREE / "workflow/03_diagnosis/batch_010_proto10_sdrbench_lossless_predictor_source/evidence/r8_clock0_5_native_challengers.json"

GRAMMAR_NAMES = {
    100: "F2U_PAETH_2D",
    101: "F2U_DAMPED_LOR2D",
    102: "F2U_DAMPED_LOR3D",
    103: "F2U_CUBIC_X3",
    104: "F2U_DAMPED_LIN_X2",
    105: "F2U_QUAD_XY",
    106: "F2U_GRAD_ADAPT_2D",
    107: "F2U_GRAD_ADAPT_3D",
    108: "F2U_CLAMP_LOR3D",
    109: "F2U_DAMPED_3D_LIN2",
    110: "F32_LORENZO_2D",
    111: "F32_LORENZO_3D",
    112: "F32_LINEAR_X2",
    113: "F32_AVG_XYZ",
}


def load_challenger_lib() -> ctypes.CDLL:
    if (not CHAL_SO.exists()) or (CHAL_SRC.stat().st_mtime > CHAL_SO.stat().st_mtime):
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-Wall", "-Wextra", str(CHAL_SRC), "-o", str(CHAL_SO), "-lm"],
            check=True,
        )
    lib = ctypes.CDLL(str(CHAL_SO))
    u32p = ctypes.POINTER(ctypes.c_uint32)
    i32p = ctypes.POINTER(ctypes.c_int32)
    i64p = ctypes.POINTER(ctypes.c_int64)
    lib.encode_tile_grammar.argtypes = [u32p, u32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.encode_tile_grammar.restype = None
    lib.decode_tile_grammar.argtypes = [u32p, u32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.decode_tile_grammar.restype = None
    lib.encode_tile_cond_linear.argtypes = [u32p, u32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p, i64p, ctypes.c_int, ctypes.c_int]
    lib.encode_tile_cond_linear.restype = None
    lib.decode_tile_cond_linear.argtypes = [u32p, u32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p, i64p, ctypes.c_int, ctypes.c_int]
    lib.decode_tile_cond_linear.restype = None
    return lib


def f2u_np(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32, copy=False)
    sign = (x >> np.uint32(31)).astype(np.int32)
    mask = ((-sign).astype(np.uint32)) | np.uint32(0x80000000)
    return np.bitwise_xor(x, mask)


def pack_residuals(codec_lib: ctypes.CDLL, res: np.ndarray, backend: int, cctx=None) -> bytes:
    n = res.size
    if backend == BACKEND_XOR_PACK:
        max_len = ((n + DEFAULT_GROUP_SIZE - 1) // DEFAULT_GROUP_SIZE) + 4 * n + 16
        out = np.empty(max_len, dtype=np.uint8)
        w = codec_lib.xor_pack_encode(
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            DEFAULT_GROUP_SIZE,
        )
        return bytes(memoryview(out)[:w])
    else:
        shuf = np.empty(4 * n, dtype=np.uint8)
        codec_lib.byte_shuffle_u32(
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            shuf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n,
        )
        return (cctx or zstd.ZstdCompressor(level=3, threads=1)).compress(memoryview(shuf))


def unpack_residuals(codec_lib: ctypes.CDLL, payload: bytes, n: int, backend: int, dctx=None) -> np.ndarray:
    res = np.empty(n, dtype="<u4")
    if backend == BACKEND_XOR_PACK:
        buf = np.frombuffer(payload, dtype=np.uint8)
        c = codec_lib.xor_pack_decode(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            buf.size,
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n,
            DEFAULT_GROUP_SIZE,
        )
        if c != buf.size:
            raise ValueError("XOR_PACK decode failure")
    else:
        raw = (dctx or zstd.ZstdDecompressor()).decompress(payload, max_output_size=4 * n)
        if len(raw) != 4 * n:
            raise ValueError("RES_ZSTD decode length mismatch")
        buf = np.frombuffer(raw, dtype=np.uint8)
        codec_lib.byte_unshuffle_u32(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n,
        )
    return res


def fit_history_cond_linear(hist_u32: np.ndarray, n_ctx: int = 1, max_samples: int = 600_000) -> tuple[np.ndarray, np.ndarray]:
    """
    Fits exact Ridge-regularized 10-tap causal stencil weights STRICTLY on the History split
    (`hist_u32`, z < history_z_end) and quantizes to portable Q10 int32 weights!
    """
    Z, Y, X = hist_u32.shape
    # Sample interior points (z >= 2, y >= 2, x >= 2) uniformly across History!
    rng = np.random.default_rng(20261209)
    zs = rng.integers(2, Z, size=max_samples)
    ys = rng.integers(2, Y, size=max_samples)
    xs = rng.integers(2, X, size=max_samples)

    cur = f2u_np(hist_u32[zs, ys, xs]).astype(np.float64)
    fw  = f2u_np(hist_u32[zs, ys, xs - 1]).astype(np.float64)
    fn  = f2u_np(hist_u32[zs, ys - 1, xs]).astype(np.float64)
    fnw = f2u_np(hist_u32[zs, ys - 1, xs - 1]).astype(np.float64)
    fu  = f2u_np(hist_u32[zs - 1, ys, xs]).astype(np.float64)
    fuw = f2u_np(hist_u32[zs - 1, ys, xs - 1]).astype(np.float64)
    fun = f2u_np(hist_u32[zs - 1, ys - 1, xs]).astype(np.float64)
    funw = f2u_np(hist_u32[zs - 1, ys - 1, xs - 1]).astype(np.float64)
    fw2 = f2u_np(hist_u32[zs, ys, xs - 2]).astype(np.float64)
    fn2 = f2u_np(hist_u32[zs, ys - 2, xs]).astype(np.float64)
    fu2 = f2u_np(hist_u32[zs - 2, ys, xs]).astype(np.float64)

    target = cur - fw
    feats = np.stack([
        fn - fw, fnw - fw, fu - fw, fuw - fw, fun - fw, funw - fw,
        fw2 - fw, fn2 - fw, fu2 - fw,
    ], axis=1)

    grad = np.abs(fn - fnw) + np.abs(fw - fnw)
    if n_ctx > 1:
        qs = [100.0 * k / n_ctx for k in range(1, n_ctx)]
        thresh = np.percentile(grad, qs).astype(np.int64)
    else:
        thresh = np.zeros(1, dtype=np.int64)

    weights = np.zeros((n_ctx, 10), dtype=np.int32)
    for c in range(n_ctx):
        if n_ctx == 1:
            mask = np.ones(max_samples, dtype=bool)
        else:
            lo = -1 if c == 0 else thresh[c - 1]
            hi = (1 << 62) if c == n_ctx - 1 else thresh[c]
            mask = (grad >= lo) & (grad < hi)
        Xc = feats[mask]
        yc = target[mask]
        # Clip extreme 0.1% outliers in L2 fit so exponent jumps don't distort smooth-region OLS!
        med_scale = np.percentile(np.abs(yc), 98.0) + 1.0
        keep = np.abs(yc) <= 4.0 * med_scale
        if keep.sum() >= 1000:
            Xc, yc = Xc[keep], yc[keep]
        # Ridge regression with tiny scale-invariant damping
        xtx = Xc.T @ Xc
        ridge = 1e-4 * (np.trace(xtx) / 9.0 + 1.0) * np.eye(9)
        w = np.linalg.solve(xtx + ridge, Xc.T @ yc)
        # Clip weights to [-2.0, 2.0] and quantize to Q10 int32; bias = 0 for clean symmetry
        w_q10 = np.clip(np.round(w * 1024.0), -2048, 2048).astype(np.int32)
        weights[c, :9] = w_q10
        weights[c, 9] = 0
    return np.ascontiguousarray(weights, dtype=np.int32), np.ascontiguousarray(thresh, dtype=np.int64)


def eval_cond_linear_tiled(
    codec_lib: ctypes.CDLL,
    chal_lib: ctypes.CDLL,
    arr_u32: np.ndarray,
    arr_sha: str,
    tile_shape: tuple[int, int, int],
    weights: np.ndarray,
    thresh: np.ndarray,
    backend: int,
) -> dict:
    """Bit-exact tiled encode + independent decode + SHA-256 verification of History-fitted linear stencil!"""
    coords = iter_tile_coords(arr_u32.shape, tile_shape)
    n_ctx = int(weights.shape[0])
    force_xor = 1 if backend == BACKEND_XOR_PACK else 0
    cctx = zstd.ZstdCompressor(level=3, threads=1) if backend == BACKEND_RES_ZSTD else None
    dctx = zstd.ZstdDecompressor() if backend == BACKEND_RES_ZSTD else None

    t0 = time.perf_counter()
    payloads = []
    lengths = []
    for (z0, z1, y0, y1, x0, x1) in coords:
        tile = np.ascontiguousarray(arr_u32[z0:z1, y0:y1, x0:x1], dtype="<u4")
        nz, ny, nx = tile.shape
        res = np.empty(tile.size, dtype="<u4")
        chal_lib.encode_tile_cond_linear(
            tile.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            nz, ny, nx,
            weights.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            thresh.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            n_ctx, force_xor,
        )
        pl = pack_residuals(codec_lib, res, backend, cctx=cctx)
        payloads.append(pl)
        lengths.append(len(pl))

    # Full serialized self-contained wire buffer INCLUDING quantized weights & thresholds!
    Z, Y, X = arr_u32.shape
    tz, ty, tx = tile_shape
    model_blob = struct.pack("<II", n_ctx, len(thresh)) + weights.tobytes() + thresh.tobytes()
    header = (
        WIRE_MAGIC
        + struct.pack("<BBIIIIIII", backend, DEFAULT_GROUP_SIZE, Z, Y, X, tz, ty, tx, len(coords))
        + struct.pack("<I", len(model_blob))
        + model_blob
        + struct.pack(f"<{len(lengths)}I", *lengths)
    )
    wire_bytes = header + b"".join(payloads)
    total_bytes = len(wire_bytes)
    t_enc = time.perf_counter() - t0

    # Completely independent wire-only bit-exact decode (ZERO shared encoder state!)
    t1 = time.perf_counter()
    pos = len(WIRE_MAGIC)
    assert wire_bytes[:pos] == WIRE_MAGIC
    b_dec, gs_dec, Zd, Yd, Xd, tzd, tyd, txd, nt_dec = struct.unpack_from("<BBIIIIIII", wire_bytes, pos)
    pos += struct.calcsize("<BBIIIIIII")
    (m_len,) = struct.unpack_from("<I", wire_bytes, pos)
    pos += 4
    m_blob = wire_bytes[pos : pos + m_len]
    pos += m_len
    n_ctx_d, n_th_d = struct.unpack_from("<II", m_blob, 0)
    w_end = 8 + n_ctx_d * 10 * 4
    w_dec = np.ascontiguousarray(np.frombuffer(m_blob[8:w_end], dtype=np.int32).reshape(n_ctx_d, 10))
    th_dec = np.ascontiguousarray(np.frombuffer(m_blob[w_end : w_end + n_th_d * 8], dtype=np.int64))
    lens_dec = list(struct.unpack_from(f"<{nt_dec}I", wire_bytes, pos))
    pos += 4 * nt_dec
    assert pos + sum(lens_dec) == len(wire_bytes)
    coords_dec = iter_tile_coords((Zd, Yd, Xd), (tzd, tyd, txd))
    fx_dec = 1 if b_dec == BACKEND_XOR_PACK else 0
    rec = np.empty((Zd, Yd, Xd), dtype="<u4")
    for (z0, z1, y0, y1, x0, x1), plen in zip(coords_dec, lens_dec):
        pl = wire_bytes[pos : pos + plen]
        pos += plen
        nz, ny, nx = z1 - z0, y1 - y0, x1 - x0
        res = unpack_residuals(codec_lib, pl, nz * ny * nx, b_dec, dctx=dctx)
        dst = np.empty((nz, ny, nx), dtype="<u4")
        chal_lib.decode_tile_cond_linear(
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            nz, ny, nx,
            w_dec.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            th_dec.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            n_ctx_d, fx_dec,
        )
        rec[z0:z1, y0:y1, x0:x1] = dst
    t_dec = time.perf_counter() - t1
    rec_sha = sha256_u32_array(rec)
    if rec_sha != arr_sha:
        raise RuntimeError("History-fitted linear stencil FAILED bit-exact SHA-256 verification!")
    return {
        "archive_bytes": total_bytes,
        "model_header_bytes": len(model_blob),
        "exact_bit_match": True,
        "encode_sec": round(t_enc, 3),
        "decode_sec": round(t_dec, 3),
        "total_wall_sec": round(t_enc + t_dec, 3),
        "tile_payload_bytes": lengths,
        "weights_q10": weights.tolist(),
        "thresh": thresh.tolist(),
    }


def eval_grammar_challenger(
    codec_lib: ctypes.CDLL,
    chal_lib: ctypes.CDLL,
    arr_u32: np.ndarray,
    arr_sha: str,
    tile_shape: tuple[int, int, int],
    backend: int,
) -> dict:
    """Evaluates all 14 grammar predictors outside the 16-method menu + verifies bit-exact decode of best!"""
    coords = iter_tile_coords(arr_u32.shape, tile_shape)
    force_xor = 1 if backend == BACKEND_XOR_PACK else 0
    cctx = zstd.ZstdCompressor(level=3, threads=1) if backend == BACKEND_RES_ZSTD else None
    dctx = zstd.ZstdDecompressor() if backend == BACKEND_RES_ZSTD else None
    hdr_bytes = len(WIRE_MAGIC) + 30 + len(coords) + 4 * len(coords)

    per_gid_bytes = {}
    best_per_tile_bytes = [1 << 60] * len(coords)
    best_per_tile_gid = [100] * len(coords)
    best_per_tile_payloads = [b""] * len(coords)

    for gid, gname in GRAMMAR_NAMES.items():
        tot = hdr_bytes
        for ti, (z0, z1, y0, y1, x0, x1) in enumerate(coords):
            tile = np.ascontiguousarray(arr_u32[z0:z1, y0:y1, x0:x1], dtype="<u4")
            nz, ny, nx = tile.shape
            res = np.empty(tile.size, dtype="<u4")
            chal_lib.encode_tile_grammar(
                tile.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                nz, ny, nx, gid, force_xor,
            )
            pl = pack_residuals(codec_lib, res, backend, cctx=cctx)
            tot += len(pl)
            if len(pl) < best_per_tile_bytes[ti]:
                best_per_tile_bytes[ti] = len(pl)
                best_per_tile_gid[ti] = gid
                best_per_tile_payloads[ti] = pl
        per_gid_bytes[gname] = tot

    # Verify bit-exact decode of the best per-tile grammar union!
    rec = np.empty_like(arr_u32)
    for ti, (z0, z1, y0, y1, x0, x1) in enumerate(coords):
        nz, ny, nx = z1 - z0, y1 - y0, x1 - x0
        res = unpack_residuals(codec_lib, best_per_tile_payloads[ti], nz * ny * nx, backend, dctx=dctx)
        dst = np.empty((nz, ny, nx), dtype="<u4")
        chal_lib.decode_tile_grammar(
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            nz, ny, nx, best_per_tile_gid[ti], force_xor,
        )
        rec[z0:z1, y0:y1, x0:x1] = dst
    if sha256_u32_array(rec) != arr_sha:
        raise RuntimeError("Grammar challenger union FAILED bit-exact SHA-256 verification!")

    best_single_name = min(per_gid_bytes, key=per_gid_bytes.get)
    win_counts: dict[str, int] = {}
    for g in best_per_tile_gid:
        gn = GRAMMAR_NAMES[g]
        win_counts[gn] = win_counts.get(gn, 0) + 1
    return {
        "best_single_name": best_single_name,
        "best_single_bytes": per_gid_bytes[best_single_name],
        "per_tile_grammar_union_bytes": hdr_bytes + sum(best_per_tile_bytes),
        "exact_bit_match": True,
        "grammar_winners": win_counts,
        "all_single_bytes": per_gid_bytes,
    }


def benchmark_external_compressors(arr_u32: np.ndarray, arr_sha: str) -> dict:
    """Benchmarks industry lossless float32 compressors: `fpzip` (precision=0) & `zfp` (MODE_REVERSIBLE)!"""
    import fpzip
    import imagecodecs

    arr_f32 = np.array(arr_u32.view(np.float32), dtype=np.float32, copy=True, order="C")
    out = {}

    # 1. FPZIP lossless (precision=0)
    t0 = time.perf_counter()
    c_fp = fpzip.compress(arr_f32, precision=0, order="C")
    t1 = time.perf_counter()
    d_fp = fpzip.decompress(c_fp, order="C")
    t2 = time.perf_counter()
    # fpzip returns (1, Z, Y, X) or (Z, Y, X)
    d_fp = np.ascontiguousarray(d_fp.reshape(arr_f32.shape))
    sha_fp = sha256_u32_array(d_fp.view(np.uint32))
    out["fpzip_lossless"] = {
        "archive_bytes": len(c_fp),
        "ratio": round(arr_u32.nbytes / len(c_fp), 4),
        "encode_sec": round(t1 - t0, 4),
        "decode_sec": round(t2 - t1, 4),
        "total_wall_sec": round(t2 - t0, 4),
        "exact_bit_match": (sha_fp == arr_sha),
    }

    # 2. ZFP reversible lossless (`imagecodecs.zfp_encode`, single-threaded `numthreads=1`)
    t0 = time.perf_counter()
    c_zfp = imagecodecs.zfp_encode(arr_f32, mode=imagecodecs.ZFP.MODE.REVERSIBLE, numthreads=1)
    t1 = time.perf_counter()
    d_zfp = imagecodecs.zfp_decode(c_zfp, numthreads=1)
    t2 = time.perf_counter()
    d_zfp = np.ascontiguousarray(d_zfp.reshape(arr_f32.shape))
    sha_zfp = sha256_u32_array(d_zfp.view(np.uint32))
    out["zfp_reversible"] = {
        "archive_bytes": len(c_zfp),
        "ratio": round(arr_u32.nbytes / len(c_zfp), 4),
        "encode_sec": round(t1 - t0, 4),
        "decode_sec": round(t2 - t1, 4),
        "total_wall_sec": round(t2 - t0, 4),
        "exact_bit_match": (sha_zfp == arr_sha),
    }
    return out


def main():
    print("=" * 96)
    print("ROUND 8 CLOCK 0-5 NATIVE CHALLENGERS: FPZIP + ZFP + GRAMMAR SEARCH + HISTORY-OLS (0 LLM CALLS)")
    print("=" * 96, flush=True)

    codec_lib = load_codec_lib()
    chal_lib = load_challenger_lib()
    base_audit = json.loads(BASE_AUDIT_PATH.read_text(encoding="utf-8"))

    results = {}
    for name in ("CESM_ATM_T", "NYX_BARYON"):
        print(f"\n>>> FIELD: {name}", flush=True)
        hist = load_source_field_u32(name, "history")
        scored = load_source_field_u32(name, "scored")
        scored_sha = sha256_u32_array(scored)
        tshape = EXPECTED_SOURCE_SPECS[name]["tile_shape"]

        # 1. External industry lossless compressors (FPZIP & ZFP reversible)
        ext = benchmark_external_compressors(scored, scored_sha)
        for cname, cv in ext.items():
            print(
                f"  [EXTERNAL | {cname:15s}] bytes={cv['archive_bytes']:11,d} ({cv['ratio']:.2f}x) "
                f"t={cv['total_wall_sec']:.3f}s (enc={cv['encode_sec']:.3f} dec={cv['decode_sec']:.3f}) "
                f"bit_exact={cv['exact_bit_match']}",
                flush=True,
            )

        # 2. Fit Global OLS (1-ctx) & Conditional 4-Context OLS strictly on History!
        t_fit = time.perf_counter()
        w1, th1 = fit_history_cond_linear(hist, n_ctx=1)
        w4, th4 = fit_history_cond_linear(hist, n_ctx=4)
        fit_sec = round(time.perf_counter() - t_fit, 3)
        print(f"  [History OLS Fit] 1-ctx w={w1[0, :9].tolist()} ({fit_sec}s)", flush=True)

        field_res = {"external_compressors": ext, "history_fit_sec": fit_sec, "backends": {}}
        for backend, bname in ((BACKEND_XOR_PACK, "XOR_PACK"), (BACKEND_RES_ZSTD, "RES_ZSTD")):
            u_info = base_audit["native_16method_unions"][bname][name]
            Sf = u_info["archive_bytes"]
            Bf = u_info["budget_0995_bytes"]

            gram = eval_grammar_challenger(codec_lib, chal_lib, scored, scored_sha, tshape, backend)
            ols1 = eval_cond_linear_tiled(codec_lib, chal_lib, scored, scored_sha, tshape, w1, th1, backend)
            ols4 = eval_cond_linear_tiled(codec_lib, chal_lib, scored, scored_sha, tshape, w4, th4, backend)

            best_chal_bytes = min(
                gram["best_single_bytes"],
                gram["per_tile_grammar_union_bytes"],
                ols1["archive_bytes"],
                ols4["archive_bytes"],
            )
            native_saturated = best_chal_bytes <= Bf
            pct_vs_Sf = round(100.0 * (best_chal_bytes - Sf) / Sf, 3)

            print(
                f"  [{bname:8s}] S_f={Sf:11,d}B B_f={Bf:11,d}B | "
                f"GramBest({gram['best_single_name']})={gram['best_single_bytes']:11,d}B "
                f"GramUnion={gram['per_tile_grammar_union_bytes']:11,d}B | "
                f"HistOLS1={ols1['archive_bytes']:11,d}B HistOLS4={ols4['archive_bytes']:11,d}B | "
                f"vs_Sf={pct_vs_Sf:+.3f}% SOLVES_Bf={native_saturated}",
                flush=True,
            )

            field_res["backends"][bname] = {
                "S_f_16method_union_bytes": Sf,
                "B_f_0995_bytes": Bf,
                "grammar_challenger": gram,
                "history_ols_1ctx": {k: v for k, v in ols1.items() if k != "tile_payload_bytes"},
                "history_ols_4ctx": {k: v for k, v in ols4.items() if k != "tile_payload_bytes"},
                "best_challenger_bytes": best_chal_bytes,
                "delta_vs_Sf_pct": pct_vs_Sf,
                "native_challenger_solves_Bf": native_saturated,
            }
        results[name] = field_res

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Round 8 Clock 0-5 Native Challengers ledger to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
