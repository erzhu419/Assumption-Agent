"""
Round 8 Clock 0-5 Native Challengers Benchmark (`dual_tree_sdrbench/run_r8_native_challengers.py`).
ZERO paid LLM calls!

Evaluates ALL required Clock 0-5 native challengers on BOTH Source scored suffixes
(`CESM_ATM_T` & `NYX_BARYON`) against the 16-method Per-Tile Native Union `S_f` and target
`B_f = floor(0.995 * S_f)`, using completely independent wire-only decoding and bit-exact SHA-256 verification:

1. External Industry Lossless Float Compressors (`fpzip` precision=0, `zfp` MODE.REVERSIBLE):
   - Evaluated BOTH on the whole scored parent AND on the EXACT same per-tile partition as `S_f`
     (with full self-contained wire framing header and independent per-tile wire decoding!).
2. Ordinary Native Grammar Search (14 causal 3D predictors outside the 16-method menu):
   - Evaluates best single grammar predictor, grammar-only per-tile union, AND the augmented
     (16-native + 14-grammar = 30-method) per-tile union — each serialized to a self-contained
     wire buffer and independently decoded with zero shared encoder state!
3. History-Trained 10-Tap Fixed-Point Linear Stencil (Global 1-ctx OLS + 4-ctx Gradient-Conditioned OLS),
   fitted STRICTLY on History planes (`CESM z < 6`, `NYX z < 128`) and evaluated bit-exactly on
   Scored suffix via a self-contained little-endian wire archive (weights & thresholds in wire header)!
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
    NATIVE_16_IDS,
    PREDICTOR_NAMES,
    WIRE_MAGIC,
    encode_single_tile_payload,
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

GRAMMAR_WIRE_MAGIC = b"DTSB08GR"
EXT_TILE_WIRE_MAGIC = b"DTSB08EX"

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

ALL_AUGMENTED_NAMES = {**{k: PREDICTOR_NAMES[k] for k in NATIVE_16_IDS}, **GRAMMAR_NAMES}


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


def pack_residuals(
    codec_lib: ctypes.CDLL,
    res: np.ndarray,
    backend: int,
    group_size: int = DEFAULT_GROUP_SIZE,
    cctx=None,
) -> bytes:
    if group_size <= 0 or group_size > 255:
        raise ValueError(f"Invalid group_size: {group_size}")
    n = res.size
    if backend == BACKEND_XOR_PACK:
        max_len = ((n + group_size - 1) // group_size) + 4 * n + 16
        out = np.empty(max_len, dtype=np.uint8)
        w = codec_lib.xor_pack_encode(
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(group_size),
        )
        if w == ctypes.c_size_t(-1).value:
            raise ValueError("XOR_PACK encode failure")
        return bytes(memoryview(out)[:w])
    elif backend == BACKEND_RES_ZSTD:
        shuf = np.empty(4 * n, dtype=np.uint8)
        codec_lib.byte_shuffle_u32(
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            shuf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n,
        )
        return (cctx or zstd.ZstdCompressor(level=3, threads=0)).compress(memoryview(shuf))
    raise ValueError(f"Unknown backend: {backend}")


def unpack_residuals(
    codec_lib: ctypes.CDLL,
    payload: bytes,
    n: int,
    backend: int,
    group_size: int = DEFAULT_GROUP_SIZE,
    dctx=None,
) -> np.ndarray:
    if group_size <= 0 or group_size > 255:
        raise ValueError(f"Invalid group_size: {group_size}")
    res = np.empty(n, dtype="<u4")
    if backend == BACKEND_XOR_PACK:
        buf = np.frombuffer(payload, dtype=np.uint8)
        c = codec_lib.xor_pack_decode(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            buf.size,
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n,
            int(group_size),
        )
        if c == ctypes.c_size_t(-1).value or c != buf.size:
            raise ValueError(f"XOR_PACK decode failure: consumed={c}, len={buf.size}")
    elif backend == BACKEND_RES_ZSTD:
        d = dctx or zstd.ZstdDecompressor()
        dobj = d.decompressobj()
        raw = dobj.decompress(payload)
        if not dobj.eof or dobj.unused_data:
            raise ValueError("RES_ZSTD incomplete frame or trailing bytes")
        if len(raw) != 4 * n:
            raise ValueError(f"RES_ZSTD decode length mismatch: {len(raw)} != {4 * n}")
        buf = np.frombuffer(raw, dtype=np.uint8)
        codec_lib.byte_unshuffle_u32(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n,
        )
    else:
        raise ValueError(f"Unknown backend: {backend}")
    return res


def validate_cond_linear_model(weights: np.ndarray, thresh: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Validates shape, threshold count, and safe Q10 bounds [-8192, 8192] BEFORE narrowing to int32."""
    w_raw = np.asarray(weights)
    th_raw = np.asarray(thresh)
    if not np.issubdtype(w_raw.dtype, np.integer):
        raise ValueError(f"weights must be an integer array, got dtype={w_raw.dtype}")
    if not np.issubdtype(th_raw.dtype, np.integer):
        raise ValueError(f"thresh must be an integer array, got dtype={th_raw.dtype}")
    if w_raw.ndim != 2 or w_raw.shape[0] < 1 or w_raw.shape[1] != 10:
        raise ValueError(f"weights must have shape (n_ctx >= 1, 10), got {w_raw.shape}")
    n_ctx = int(w_raw.shape[0])
    min_th = max(1, n_ctx - 1)
    if th_raw.ndim != 1 or th_raw.shape[0] < min_th:
        raise ValueError(f"thresh must be 1D with at least {min_th} entries for n_ctx={n_ctx}, got {th_raw.shape}")
    # Direct comparison avoids np.abs(INT32_MIN) overflow AND catches out-of-range int64 values like 2**32!
    if bool(np.any(w_raw < -8192)) or bool(np.any(w_raw > 8192)):
        raise ValueError(f"weights exceed safe Q10 bound [-8192, 8192]: min={w_raw.min()}, max={w_raw.max()}")
    w = np.ascontiguousarray(w_raw, dtype=np.int32)
    th = np.ascontiguousarray(th_raw, dtype=np.int64)
    return w, th, n_ctx


def fit_history_cond_linear(hist_u32: np.ndarray, n_ctx: int = 1, max_samples: int = 600_000) -> tuple[np.ndarray, np.ndarray]:
    """
    Fits Ridge-regularized 10-tap causal stencil weights STRICTLY on the History split
    (`hist_u32`, z < history_z_end) and quantizes to portable Q10 int32 weights.
    Handles constant/degenerate History slices gracefully (zero weights for empty buckets).
    """
    if n_ctx < 1:
        raise ValueError(f"n_ctx must be >= 1, got {n_ctx}")
    Z, Y, X = hist_u32.shape
    if Z <= 2 or Y <= 2 or X <= 2:
        raise ValueError(f"History volume too small for 2-step stencil: {hist_u32.shape}")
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
        if Xc.shape[0] < 16:
            weights[c, :] = 0
            continue
        med_scale = np.percentile(np.abs(yc), 98.0) + 1.0
        keep = np.abs(yc) <= 4.0 * med_scale
        if keep.sum() >= 1000:
            Xc, yc = Xc[keep], yc[keep]
        xtx = Xc.T @ Xc
        ridge = 1e-4 * (np.trace(xtx) / 9.0 + 1.0) * np.eye(9)
        w = np.linalg.solve(xtx + ridge, Xc.T @ yc)
        w_q10 = np.clip(np.round(w * 1024.0), -2048, 2048).astype(np.int32)
        weights[c, :9] = w_q10
        weights[c, 9] = 0
    return np.ascontiguousarray(weights, dtype=np.int32), np.ascontiguousarray(thresh, dtype=np.int64)


def decode_cond_linear_wire(codec_lib: ctypes.CDLL, chal_lib: ctypes.CDLL, wire_bytes: bytes) -> np.ndarray:
    """Completely independent wire-only decoder for History-fitted conditional linear archives."""
    min_hdr = len(WIRE_MAGIC) + struct.calcsize("<BBIIIIIII") + 4
    if len(wire_bytes) < min_hdr or wire_bytes[: len(WIRE_MAGIC)] != WIRE_MAGIC:
        raise ValueError("Invalid or truncated OLS wire header")
    pos = len(WIRE_MAGIC)
    b_dec, gs_dec, Zd, Yd, Xd, tzd, tyd, txd, nt_dec = struct.unpack_from("<BBIIIIIII", wire_bytes, pos)
    pos += struct.calcsize("<BBIIIIIII")
    if gs_dec <= 0 or gs_dec > 255:
        raise ValueError(f"Invalid group_size in OLS wire header: {gs_dec}")
    coords_dec = iter_tile_coords((Zd, Yd, Xd), (tzd, tyd, txd))
    if nt_dec != len(coords_dec):
        raise ValueError(f"Tile count mismatch in OLS wire header: {nt_dec} != {len(coords_dec)}")
    (m_len,) = struct.unpack_from("<I", wire_bytes, pos)
    pos += 4
    if pos + m_len + 4 * nt_dec > len(wire_bytes) or m_len < 8:
        raise ValueError("Truncated or malformed OLS model blob in wire header")
    m_blob = wire_bytes[pos : pos + m_len]
    pos += m_len
    n_ctx_d, n_th_d = struct.unpack_from("<II", m_blob, 0)
    expected_mlen = 8 + n_ctx_d * 10 * 4 + n_th_d * 8
    if n_ctx_d < 1 or m_len != expected_mlen:
        raise ValueError(f"OLS model blob length mismatch: got {m_len}, expected {expected_mlen}")
    w_end = 8 + n_ctx_d * 10 * 4
    w_dec = np.ascontiguousarray(np.frombuffer(m_blob[8:w_end], dtype="<i4").astype(np.int32).reshape(n_ctx_d, 10))
    th_dec = np.ascontiguousarray(np.frombuffer(m_blob[w_end:expected_mlen], dtype="<i8").astype(np.int64))
    w_dec, th_dec, n_ctx_d = validate_cond_linear_model(w_dec, th_dec)

    lens_dec = list(struct.unpack_from(f"<{nt_dec}I", wire_bytes, pos))
    pos += 4 * nt_dec
    if pos + sum(lens_dec) != len(wire_bytes):
        raise ValueError(f"OLS wire archive byte length mismatch: expected {pos + sum(lens_dec)}, got {len(wire_bytes)}")

    dctx = zstd.ZstdDecompressor() if b_dec == BACKEND_RES_ZSTD else None
    fx_dec = 1 if b_dec == BACKEND_XOR_PACK else 0
    rec = np.empty((Zd, Yd, Xd), dtype="<u4")
    for (z0, z1, y0, y1, x0, x1), plen in zip(coords_dec, lens_dec):
        pl = wire_bytes[pos : pos + plen]
        pos += plen
        nz, ny, nx = z1 - z0, y1 - y0, x1 - x0
        res = unpack_residuals(codec_lib, pl, nz * ny * nx, b_dec, group_size=gs_dec, dctx=dctx)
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
    return rec


def eval_cond_linear_tiled(
    codec_lib: ctypes.CDLL,
    chal_lib: ctypes.CDLL,
    arr_u32: np.ndarray,
    arr_sha: str,
    tile_shape: tuple[int, int, int],
    weights: np.ndarray,
    thresh: np.ndarray,
    backend: int,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> dict:
    """Bit-exact tiled wire encode + independent wire-only decode + SHA-256 verification!"""
    w, th, n_ctx = validate_cond_linear_model(weights, thresh)
    if group_size <= 0 or group_size > 255:
        raise ValueError(f"Invalid group_size: {group_size}")
    coords = iter_tile_coords(arr_u32.shape, tile_shape)
    force_xor = 1 if backend == BACKEND_XOR_PACK else 0
    cctx = zstd.ZstdCompressor(level=3, threads=0) if backend == BACKEND_RES_ZSTD else None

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
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            th.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            n_ctx, force_xor,
        )
        pl = pack_residuals(codec_lib, res, backend, group_size=group_size, cctx=cctx)
        payloads.append(pl)
        lengths.append(len(pl))

    Z, Y, X = arr_u32.shape
    tz, ty, tx = tile_shape
    # Explicit little-endian serialization for full cross-architecture wire portability!
    model_blob = struct.pack("<II", n_ctx, len(th)) + w.astype("<i4").tobytes() + th.astype("<i8").tobytes()
    header = (
        WIRE_MAGIC
        + struct.pack("<BBIIIIIII", backend, group_size, Z, Y, X, tz, ty, tx, len(coords))
        + struct.pack("<I", len(model_blob))
        + model_blob
        + struct.pack(f"<{len(lengths)}I", *lengths)
    )
    wire_bytes = header + b"".join(payloads)
    t_enc = time.perf_counter() - t0

    t1 = time.perf_counter()
    rec = decode_cond_linear_wire(codec_lib, chal_lib, wire_bytes)
    t_dec = time.perf_counter() - t1
    rec_sha = sha256_u32_array(rec)
    if rec_sha != arr_sha:
        raise RuntimeError("History-fitted linear stencil FAILED bit-exact SHA-256 verification!")
    return {
        "archive_bytes": len(wire_bytes),
        "model_header_bytes": len(model_blob),
        "wire_sha256": hashlib.sha256(wire_bytes).hexdigest(),
        "exact_bit_match": True,
        "encode_sec": round(t_enc, 3),
        "decode_sec": round(t_dec, 3),
        "total_wall_sec": round(t_enc + t_dec, 3),
        "weights_q10": w.tolist(),
        "thresh": th.tolist(),
    }


def serialize_augmented_grammar_wire(
    shape: tuple[int, int, int],
    tile_shape: tuple[int, int, int],
    backend: int,
    tile_pred_ids: list[int],
    payloads: list[bytes],
    group_size: int = DEFAULT_GROUP_SIZE,
) -> bytes:
    """Serializes any per-tile combination of 16 native (0..15) + 14 grammar (100..113) predictors."""
    if group_size <= 0 or group_size > 255:
        raise ValueError(f"group_size must be in [1, 255], got {group_size}")
    Z, Y, X = shape
    tz, ty, tx = tile_shape
    n_tiles = len(payloads)
    lengths = [len(p) for p in payloads]
    header = (
        GRAMMAR_WIRE_MAGIC
        + struct.pack("<BBIIIIIII", backend, group_size, Z, Y, X, tz, ty, tx, n_tiles)
        + bytes(int(p) & 0xFF for p in tile_pred_ids)
        + struct.pack(f"<{n_tiles}I", *lengths)
    )
    return header + b"".join(payloads)


def decode_augmented_grammar_wire(codec_lib: ctypes.CDLL, chal_lib: ctypes.CDLL, wire_bytes: bytes) -> np.ndarray:
    """Completely independent wire-only decoder for augmented (native + grammar) archives."""
    min_hdr = len(GRAMMAR_WIRE_MAGIC) + struct.calcsize("<BBIIIIIII")
    if len(wire_bytes) < min_hdr or wire_bytes[: len(GRAMMAR_WIRE_MAGIC)] != GRAMMAR_WIRE_MAGIC:
        raise ValueError("Invalid or truncated grammar wire archive header")
    pos = len(GRAMMAR_WIRE_MAGIC)
    backend, gs, Z, Y, X, tz, ty, tx, n_tiles = struct.unpack_from("<BBIIIIIII", wire_bytes, pos)
    pos += struct.calcsize("<BBIIIIIII")
    if gs <= 0 or gs > 255:
        raise ValueError(f"Invalid group_size in grammar wire archive: {gs}")
    coords = iter_tile_coords((Z, Y, X), (tz, ty, tx))
    if n_tiles != len(coords):
        raise ValueError(f"Tile count mismatch: {n_tiles} != {len(coords)}")
    if pos + n_tiles + 4 * n_tiles > len(wire_bytes):
        raise ValueError("Truncated selector or length table in grammar wire archive")
    pred_ids = list(wire_bytes[pos : pos + n_tiles])
    pos += n_tiles
    lengths = list(struct.unpack_from(f"<{n_tiles}I", wire_bytes, pos))
    pos += 4 * n_tiles
    if pos + sum(lengths) != len(wire_bytes):
        raise ValueError(f"Grammar wire archive length mismatch: expected {pos + sum(lengths)}, got {len(wire_bytes)}")

    dctx = zstd.ZstdDecompressor() if backend == BACKEND_RES_ZSTD else None
    force_xor = 1 if backend == BACKEND_XOR_PACK else 0
    rec = np.empty((Z, Y, X), dtype="<u4")
    for (z0, z1, y0, y1, x0, x1), pid, plen in zip(coords, pred_ids, lengths):
        pl = wire_bytes[pos : pos + plen]
        pos += plen
        nz, ny, nx = z1 - z0, y1 - y0, x1 - x0
        res = unpack_residuals(codec_lib, pl, nz * ny * nx, backend, group_size=gs, dctx=dctx)
        dst = np.empty((nz, ny, nx), dtype="<u4")
        if pid in GRAMMAR_NAMES:
            chal_lib.decode_tile_grammar(
                res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                nz, ny, nx, int(pid), force_xor,
            )
        elif pid in NATIVE_16_IDS:
            codec_lib.decode_tile_residuals(
                res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                nz, ny, nx, int(pid), force_xor,
            )
        else:
            raise ValueError(f"Unknown predictor ID in grammar wire archive: {pid}")
        rec[z0:z1, y0:y1, x0:x1] = dst
    return rec


def eval_grammar_challenger(
    codec_lib: ctypes.CDLL,
    chal_lib: ctypes.CDLL,
    arr_u32: np.ndarray,
    arr_sha: str,
    tile_shape: tuple[int, int, int],
    backend: int,
) -> dict:
    """
    Evaluates all 14 grammar predictors outside the 16-method menu AND computes:
      1. Best single grammar predictor (serialized & independently wire-decoded!),
      2. Grammar-only per-tile union (serialized & independently wire-decoded!),
      3. Augmented (16 native menu + 14 grammar) per-tile union (serialized & independently wire-decoded!).
    """
    coords = iter_tile_coords(arr_u32.shape, tile_shape)
    n_tiles = len(coords)
    force_xor = 1 if backend == BACKEND_XOR_PACK else 0
    cctx = zstd.ZstdCompressor(level=3, threads=0) if backend == BACKEND_RES_ZSTD else None

    # Precompute 16-native best per tile for the augmented (16 + 14) union!
    aug_best_bytes = [1 << 60] * n_tiles
    aug_best_pid = [0] * n_tiles
    aug_best_payloads = [b""] * n_tiles
    for ti, (z0, z1, y0, y1, x0, x1) in enumerate(coords):
        tile = np.ascontiguousarray(arr_u32[z0:z1, y0:y1, x0:x1], dtype="<u4")
        for pid in NATIVE_16_IDS:
            pl = encode_single_tile_payload(tile, pid, backend, zstd_cctx=cctx)
            if len(pl) < aug_best_bytes[ti]:
                aug_best_bytes[ti] = len(pl)
                aug_best_pid[ti] = pid
                aug_best_payloads[ti] = pl

    per_gid_bytes = {}
    per_gid_payloads: dict[int, list[bytes]] = {}
    gram_best_bytes = [1 << 60] * n_tiles
    gram_best_gid = [100] * n_tiles
    gram_best_payloads = [b""] * n_tiles

    for gid, gname in GRAMMAR_NAMES.items():
        pls = []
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
            pls.append(pl)
            if len(pl) < gram_best_bytes[ti]:
                gram_best_bytes[ti] = len(pl)
                gram_best_gid[ti] = gid
                gram_best_payloads[ti] = pl
            if len(pl) < aug_best_bytes[ti]:
                aug_best_bytes[ti] = len(pl)
                aug_best_pid[ti] = gid
                aug_best_payloads[ti] = pl
        wire_single = serialize_augmented_grammar_wire(arr_u32.shape, tile_shape, backend, [gid] * n_tiles, pls)
        per_gid_bytes[gname] = len(wire_single)
        per_gid_payloads[gid] = pls

    # Independent wire-only verification of ALL THREE winning archives:
    # (a) best single grammar predictor
    best_single_name = min(per_gid_bytes, key=per_gid_bytes.get)
    best_single_gid = next(g for g, n in GRAMMAR_NAMES.items() if n == best_single_name)
    wire_best_single = serialize_augmented_grammar_wire(
        arr_u32.shape, tile_shape, backend, [best_single_gid] * n_tiles, per_gid_payloads[best_single_gid]
    )
    if sha256_u32_array(decode_augmented_grammar_wire(codec_lib, chal_lib, wire_best_single)) != arr_sha:
        raise RuntimeError(f"Best single grammar predictor {best_single_name} failed independent wire decode!")

    # (b) grammar-only per-tile union
    wire_gram_union = serialize_augmented_grammar_wire(
        arr_u32.shape, tile_shape, backend, gram_best_gid, gram_best_payloads
    )
    if sha256_u32_array(decode_augmented_grammar_wire(codec_lib, chal_lib, wire_gram_union)) != arr_sha:
        raise RuntimeError("Grammar-only per-tile union failed independent wire decode!")

    # (c) augmented 16-native + 14-grammar per-tile union
    wire_aug_union = serialize_augmented_grammar_wire(
        arr_u32.shape, tile_shape, backend, aug_best_pid, aug_best_payloads
    )
    if sha256_u32_array(decode_augmented_grammar_wire(codec_lib, chal_lib, wire_aug_union)) != arr_sha:
        raise RuntimeError("Augmented (16-native + 14-grammar) union failed independent wire decode!")

    gram_win_counts: dict[str, int] = {}
    for g in gram_best_gid:
        gn = GRAMMAR_NAMES[g]
        gram_win_counts[gn] = gram_win_counts.get(gn, 0) + 1
    aug_win_counts: dict[str, int] = {}
    for p in aug_best_pid:
        pn = ALL_AUGMENTED_NAMES[p]
        aug_win_counts[pn] = aug_win_counts.get(pn, 0) + 1

    return {
        "best_single_name": best_single_name,
        "best_single_bytes": len(wire_best_single),
        "best_single_wire_sha256": hashlib.sha256(wire_best_single).hexdigest(),
        "per_tile_grammar_union_bytes": len(wire_gram_union),
        "grammar_union_wire_sha256": hashlib.sha256(wire_gram_union).hexdigest(),
        "augmented_16plus14_union_bytes": len(wire_aug_union),
        "augmented_union_wire_sha256": hashlib.sha256(wire_aug_union).hexdigest(),
        "exact_bit_match": True,
        "grammar_winners": gram_win_counts,
        "augmented_winners": aug_win_counts,
        "all_single_bytes": per_gid_bytes,
    }


def _roundtrip_tiled_external(arr_f32: np.ndarray, arr_sha: str, tile_shape: tuple[int, int, int], codec_id: int) -> dict:
    """
    Runs `fpzip` (codec_id=1) or `zfp` reversible (codec_id=2) on the EXACT SAME per-tile partition
    as `S_f`, packing a self-contained wire archive and decoding independently per tile!
    """
    import fpzip
    import imagecodecs

    coords = iter_tile_coords(arr_f32.shape, tile_shape)
    t0 = time.perf_counter()
    payloads = []
    lengths = []
    for (z0, z1, y0, y1, x0, x1) in coords:
        tile = np.array(arr_f32[z0:z1, y0:y1, x0:x1], dtype=np.float32, copy=True, order="C")
        if codec_id == 1:
            pl = fpzip.compress(tile, precision=0, order="C")
        else:
            pl = imagecodecs.zfp_encode(tile, mode=imagecodecs.ZFP.MODE.REVERSIBLE, numthreads=1)
        payloads.append(pl)
        lengths.append(len(pl))
    Z, Y, X = arr_f32.shape
    tz, ty, tx = tile_shape
    header = (
        EXT_TILE_WIRE_MAGIC
        + struct.pack("<BIIIIIII", codec_id, Z, Y, X, tz, ty, tx, len(coords))
        + struct.pack(f"<{len(lengths)}I", *lengths)
    )
    wire = header + b"".join(payloads)
    t_enc = time.perf_counter() - t0

    # Independent wire-only per-tile decode!
    t1 = time.perf_counter()
    pos = len(EXT_TILE_WIRE_MAGIC)
    assert wire[:pos] == EXT_TILE_WIRE_MAGIC
    cid_d, Zd, Yd, Xd, tzd, tyd, txd, nt_d = struct.unpack_from("<BIIIIIII", wire, pos)
    pos += struct.calcsize("<BIIIIIII")
    coords_d = iter_tile_coords((Zd, Yd, Xd), (tzd, tyd, txd))
    assert nt_d == len(coords_d)
    lens_d = list(struct.unpack_from(f"<{nt_d}I", wire, pos))
    pos += 4 * nt_d
    assert pos + sum(lens_d) == len(wire)
    rec = np.empty((Zd, Yd, Xd), dtype=np.float32)
    for (z0, z1, y0, y1, x0, x1), plen in zip(coords_d, lens_d):
        pl = wire[pos : pos + plen]
        pos += plen
        if cid_d == 1:
            dtile = fpzip.decompress(pl, order="C").reshape(z1 - z0, y1 - y0, x1 - x0)
        else:
            dtile = imagecodecs.zfp_decode(pl, numthreads=1).reshape(z1 - z0, y1 - y0, x1 - x0)
        rec[z0:z1, y0:y1, x0:x1] = dtile
    t_dec = time.perf_counter() - t1
    rec_sha = sha256_u32_array(np.ascontiguousarray(rec).view(np.uint32))
    return {
        "archive_bytes": len(wire),
        "ratio": round(arr_f32.nbytes / len(wire), 4),
        "encode_sec": round(t_enc, 4),
        "decode_sec": round(t_dec, 4),
        "total_wall_sec": round(t_enc + t_dec, 4),
        "wire_sha256": hashlib.sha256(wire).hexdigest(),
        "exact_bit_match": (rec_sha == arr_sha),
    }


def benchmark_external_compressors(arr_u32: np.ndarray, arr_sha: str, tile_shape: tuple[int, int, int]) -> dict:
    """Benchmarks `fpzip` (precision=0) & `zfp` (MODE.REVERSIBLE) BOTH whole-parent AND same-tiled!"""
    import fpzip
    import imagecodecs

    arr_f32 = np.array(arr_u32.view(np.float32), dtype=np.float32, copy=True, order="C")
    out = {}

    # 1. FPZIP whole-parent & same-tiled
    t0 = time.perf_counter()
    c_fp = fpzip.compress(arr_f32, precision=0, order="C")
    t1 = time.perf_counter()
    d_fp = np.ascontiguousarray(fpzip.decompress(c_fp, order="C").reshape(arr_f32.shape))
    t2 = time.perf_counter()
    out["fpzip_lossless_whole_parent"] = {
        "archive_bytes": len(c_fp),
        "ratio": round(arr_u32.nbytes / len(c_fp), 4),
        "encode_sec": round(t1 - t0, 4),
        "decode_sec": round(t2 - t1, 4),
        "total_wall_sec": round(t2 - t0, 4),
        "exact_bit_match": (sha256_u32_array(d_fp.view(np.uint32)) == arr_sha),
    }
    out["fpzip_lossless_same_tiled"] = _roundtrip_tiled_external(arr_f32, arr_sha, tile_shape, codec_id=1)

    # 2. ZFP reversible whole-parent & same-tiled
    t0 = time.perf_counter()
    c_zfp = imagecodecs.zfp_encode(arr_f32, mode=imagecodecs.ZFP.MODE.REVERSIBLE, numthreads=1)
    t1 = time.perf_counter()
    d_zfp = np.ascontiguousarray(imagecodecs.zfp_decode(c_zfp, numthreads=1).reshape(arr_f32.shape))
    t2 = time.perf_counter()
    out["zfp_reversible_whole_parent"] = {
        "archive_bytes": len(c_zfp),
        "ratio": round(arr_u32.nbytes / len(c_zfp), 4),
        "encode_sec": round(t1 - t0, 4),
        "decode_sec": round(t2 - t1, 4),
        "total_wall_sec": round(t2 - t0, 4),
        "exact_bit_match": (sha256_u32_array(d_zfp.view(np.uint32)) == arr_sha),
    }
    out["zfp_reversible_same_tiled"] = _roundtrip_tiled_external(arr_f32, arr_sha, tile_shape, codec_id=2)
    return out


def main():
    print("=" * 96)
    print("ROUND 8 CLOCK 0-5 NATIVE CHALLENGERS: FPZIP + ZFP (WHOLE & TILED) + GRAMMAR + HISTORY-OLS")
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

        ext = benchmark_external_compressors(scored, scored_sha, tshape)
        for cname, cv in ext.items():
            print(
                f"  [EXTERNAL | {cname:28s}] bytes={cv['archive_bytes']:11,d} ({cv['ratio']:.2f}x) "
                f"t={cv['total_wall_sec']:.3f}s bit_exact={cv['exact_bit_match']}",
                flush=True,
            )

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
                gram["augmented_16plus14_union_bytes"],
                ols1["archive_bytes"],
                ols4["archive_bytes"],
            )
            native_saturated = best_chal_bytes <= Bf
            pct_vs_Sf = round(100.0 * (best_chal_bytes - Sf) / Sf, 3)

            print(
                f"  [{bname:8s}] S_f={Sf:11,d}B B_f={Bf:11,d}B | "
                f"GramBest({gram['best_single_name']})={gram['best_single_bytes']:11,d}B "
                f"GramUnion={gram['per_tile_grammar_union_bytes']:11,d}B "
                f"Aug16+14={gram['augmented_16plus14_union_bytes']:11,d}B | "
                f"HistOLS1={ols1['archive_bytes']:11,d}B HistOLS4={ols4['archive_bytes']:11,d}B | "
                f"vs_Sf={pct_vs_Sf:+.3f}% SOLVES_Bf={native_saturated}",
                flush=True,
            )

            field_res["backends"][bname] = {
                "S_f_16method_union_bytes": Sf,
                "B_f_0995_bytes": Bf,
                "grammar_challenger": gram,
                "history_ols_1ctx": ols1,
                "history_ols_4ctx": ols4,
                "best_challenger_bytes": best_chal_bytes,
                "delta_vs_Sf_pct": pct_vs_Sf,
                "native_challenger_solves_Bf": native_saturated,
            }
        results[name] = field_res

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Round 8 Clock 0-5 Native Challengers ledger to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
