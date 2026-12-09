"""
Round 8 Python Wrapper for Compiled C Bit-Exact Lossless Codec (`codec_core.c`) + Independent Wire Decoder.

Supports two clean backends:
  - `XOR_PACK`: Fixed-width group bit-packing (G=16 words/group, 1B width header) over XOR residuals
    (exact 1-to-1 mathematical match with `T-` Certificate 2 XOR-Cancellation Lower Bound!).
  - `RES_ZSTD`: Byte-plane shuffled reversible residuals + single-threaded Zstandard level 3.

Every archive is serialized into a single self-contained wire byte buffer `[header | selectors |
tile_lengths | tile_payloads]`, and the independent decoder reconstructs the full 3D uint32 array
strictly from `wire_bytes` (ZERO access to original data!) and checks bit-exact SHA-256 parity!
"""

import ctypes
import hashlib
import struct
import subprocess
import time
from pathlib import Path
import numpy as np
import zstandard as zstd

PKG_DIR = Path(__file__).resolve().parent
C_SRC = PKG_DIR / "codec_core.c"
SO_PATH = PKG_DIR / "libcodec_core.so"

WIRE_MAGIC = b"DTSB08\x00\x01"
BACKEND_XOR_PACK = 1
BACKEND_RES_ZSTD = 2
DEFAULT_GROUP_SIZE = 16

PREDICTOR_NAMES = {
    0: "RAW_ZERO",
    1: "PREV_X_XOR",
    2: "PREV_Y_XOR",
    3: "PREV_Z_XOR",
    4: "F2U_DIFF_X",
    5: "F2U_DIFF_Y",
    6: "F2U_DIFF_Z",
    7: "F2U_LORENZO_2D",
    8: "F2U_LORENZO_3D",
    9: "F2U_LINEAR_X2",
    10: "F2U_AVG_XY",
    11: "F2U_AVG_XYZ",
    12: "F2U_MEDIAN_2D",
    13: "RAW_EXP_CARRY_X",
    14: "RAW_DFCM_HASH12",
    15: "F2U_CLAMP_LOR2D",
    16: "F2U_LORENZO_2D_XOR",
    17: "F2U_LORENZO_3D_XOR",
    18: "F2U_MEDIAN_2D_XOR",
    19: "F2U_LINEAR_X2_XOR",
}

NATIVE_16_IDS = list(range(16))

OBS_MODE_NAMES = {
    0: "prev_x_hi16",
    1: "prev_x_sign_exp9",
    2: "xy_hi12_pair",
    3: "xyz_hi10_triple",
    4: "prev_x_full32",
}

_LIB = None


def load_codec_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if (not SO_PATH.exists()) or (C_SRC.stat().st_mtime > SO_PATH.stat().st_mtime):
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-Wall", str(C_SRC), "-o", str(SO_PATH)],
            check=True,
        )
    lib = ctypes.CDLL(str(SO_PATH))
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    u64p = ctypes.POINTER(ctypes.c_uint64)

    lib.encode_tile_residuals.argtypes = [u32p, u32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.encode_tile_residuals.restype = None

    lib.decode_tile_residuals.argtypes = [u32p, u32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.decode_tile_residuals.restype = None

    lib.byte_shuffle_u32.argtypes = [u32p, u8p, ctypes.c_size_t]
    lib.byte_shuffle_u32.restype = None

    lib.byte_unshuffle_u32.argtypes = [u8p, u32p, ctypes.c_size_t]
    lib.byte_unshuffle_u32.restype = None

    lib.xor_pack_encode.argtypes = [u32p, ctypes.c_size_t, u8p, ctypes.c_int]
    lib.xor_pack_encode.restype = ctypes.c_size_t

    lib.xor_pack_decode.argtypes = [u8p, ctypes.c_size_t, u32p, ctypes.c_size_t, ctypes.c_int]
    lib.xor_pack_decode.restype = ctypes.c_size_t

    lib.xor_obs_cancellation_lower_bound.argtypes = [u32p, u64p, ctypes.c_size_t, ctypes.c_int, u64p, u64p, u64p, u32p]
    lib.xor_obs_cancellation_lower_bound.restype = ctypes.c_uint64

    lib.extract_tile_obs.argtypes = [u32p, u64p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.extract_tile_obs.restype = None

    _LIB = lib
    return lib


def iter_tile_coords(shape: tuple[int, int, int], tile_shape: tuple[int, int, int]) -> list[tuple[int, int, int, int, int, int]]:
    Z, Y, X = shape
    tz, ty, tx = tile_shape
    coords = []
    for z0 in range(0, Z, tz):
        z1 = min(Z, z0 + tz)
        for y0 in range(0, Y, ty):
            y1 = min(Y, y0 + ty)
            for x0 in range(0, X, tx):
                x1 = min(X, x0 + tx)
                coords.append((z0, z1, y0, y1, x0, x1))
    return coords


def encode_single_tile_payload(
    tile_u32: np.ndarray,
    pred_id: int,
    backend: int,
    group_size: int = DEFAULT_GROUP_SIZE,
    zstd_cctx: zstd.ZstdCompressor | None = None,
) -> bytes:
    """Encodes ONE contiguous 3D uint32 tile into its raw compressed payload bytes."""
    if group_size <= 0 or group_size > 255:
        raise ValueError(f"group_size must be in [1, 255], got {group_size}")
    if int(pred_id) not in PREDICTOR_NAMES:
        raise ValueError(f"Unknown predictor ID: {pred_id}")
    lib = load_codec_lib()
    t = np.ascontiguousarray(tile_u32, dtype="<u4")
    nz, ny, nx = t.shape
    n = t.size
    res = np.empty(n, dtype="<u4")
    force_xor = 1 if backend == BACKEND_XOR_PACK else 0
    lib.encode_tile_residuals(
        t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        nz, ny, nx, int(pred_id), force_xor,
    )
    if backend == BACKEND_XOR_PACK:
        # Worst-case buffer: ceil(n/G) header bytes + 4*n payload bytes
        max_len = ((n + group_size - 1) // group_size) + 4 * n + 16
        out = np.empty(max_len, dtype=np.uint8)
        written = lib.xor_pack_encode(
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(group_size),
        )
        if written == ctypes.c_size_t(-1).value:
            raise ValueError(f"XOR_PACK encode failed for group_size={group_size}")
        return bytes(memoryview(out)[:written])
    elif backend == BACKEND_RES_ZSTD:
        shuf = np.empty(4 * n, dtype=np.uint8)
        lib.byte_shuffle_u32(
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            shuf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n,
        )
        cctx = zstd_cctx or zstd.ZstdCompressor(level=3, threads=0)
        return cctx.compress(memoryview(shuf))
    raise ValueError(f"Unknown backend: {backend}")


def decode_single_tile_payload(
    payload: bytes,
    shape: tuple[int, int, int],
    pred_id: int,
    backend: int,
    group_size: int = DEFAULT_GROUP_SIZE,
    zstd_dctx: zstd.ZstdDecompressor | None = None,
) -> np.ndarray:
    """Independent decoder for ONE 3D tile strictly from its compressed payload bytes."""
    if group_size <= 0 or group_size > 255:
        raise ValueError(f"group_size must be in [1, 255], got {group_size}")
    if int(pred_id) not in PREDICTOR_NAMES:
        raise ValueError(f"Unknown predictor ID in wire archive: {pred_id}")
    lib = load_codec_lib()
    nz, ny, nx = shape
    n = nz * ny * nx
    res = np.empty(n, dtype="<u4")
    if backend == BACKEND_XOR_PACK:
        buf = np.frombuffer(payload, dtype=np.uint8)
        consumed = lib.xor_pack_decode(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            buf.size,
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n,
            int(group_size),
        )
        if consumed == (ctypes.c_size_t(-1).value) or consumed != buf.size:
            raise ValueError(f"XOR_PACK wire decode failure: consumed={consumed}, payload_len={buf.size}")
    elif backend == BACKEND_RES_ZSTD:
        dctx = zstd_dctx or zstd.ZstdDecompressor()
        dobj = dctx.decompressobj()
        raw = dobj.decompress(payload)
        if not dobj.eof or dobj.unused_data:
            raise ValueError(f"RES_ZSTD frame incomplete or trailing bytes detected: eof={dobj.eof}, trailing={len(dobj.unused_data)}")
        if len(raw) != 4 * n:
            raise ValueError(f"RES_ZSTD decompressed length mismatch: {len(raw)} != {4 * n}")
        buf = np.frombuffer(raw, dtype=np.uint8)
        lib.byte_unshuffle_u32(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n,
        )
    else:
        raise ValueError(f"Unknown backend: {backend}")

    dst = np.empty(shape, dtype="<u4")
    force_xor = 1 if backend == BACKEND_XOR_PACK else 0
    lib.decode_tile_residuals(
        res.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        nz, ny, nx, int(pred_id), force_xor,
    )
    return dst


def encode_tiled_archive(
    arr_u32: np.ndarray,
    tile_shape: tuple[int, int, int],
    tile_pred_ids: list[int],
    backend: int,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> tuple[bytes, list[int]]:
    """
    Encodes full 3D array into a complete self-contained wire archive:
      [8B magic | 1B backend | 1B group_size | 6x4B shape+tile_shape | 4B num_tiles |
       num_tiles x 1B pred_ids | num_tiles x 4B payload_lengths | concatenated payloads]
    Returns `(wire_bytes, per_tile_payload_lengths)`.
    """
    coords = iter_tile_coords(arr_u32.shape, tile_shape)
    if len(tile_pred_ids) != len(coords):
        raise ValueError(f"Expected {len(coords)} tile pred_ids, got {len(tile_pred_ids)}")
    cctx = zstd.ZstdCompressor(level=3, threads=0) if backend == BACKEND_RES_ZSTD else None

    payloads: list[bytes] = []
    lengths: list[int] = []
    for (z0, z1, y0, y1, x0, x1), pid in zip(coords, tile_pred_ids):
        tile = np.ascontiguousarray(arr_u32[z0:z1, y0:y1, x0:x1], dtype="<u4")
        pl = encode_single_tile_payload(tile, pid, backend, group_size=group_size, zstd_cctx=cctx)
        payloads.append(pl)
        lengths.append(len(pl))

    Z, Y, X = arr_u32.shape
    tz, ty, tx = tile_shape
    header = (
        WIRE_MAGIC
        + struct.pack("<BBIIIIIII", backend, group_size, Z, Y, X, tz, ty, tx, len(coords))
        + bytes(int(p) & 0xFF for p in tile_pred_ids)
        + struct.pack(f"<{len(lengths)}I", *lengths)
    )
    return header + b"".join(payloads), lengths


def decode_tiled_archive(wire_bytes: bytes) -> np.ndarray:
    """
    COMPLETELY INDEPENDENT WIRE DECODER:
    Reconstructs the full 3D uint32 array strictly from `wire_bytes` with zero access to original data!
    """
    min_hdr = len(WIRE_MAGIC) + struct.calcsize("<BBIIIIIII")
    if len(wire_bytes) < min_hdr or wire_bytes[:len(WIRE_MAGIC)] != WIRE_MAGIC:
        raise ValueError("Invalid or truncated wire archive header / magic!")
    pos = len(WIRE_MAGIC)
    backend, group_size, Z, Y, X, tz, ty, tx, n_tiles = struct.unpack_from("<BBIIIIIII", wire_bytes, pos)
    pos += struct.calcsize("<BBIIIIIII")
    coords = iter_tile_coords((Z, Y, X), (tz, ty, tx))
    if n_tiles != len(coords):
        raise ValueError(f"Tile count mismatch in header: {n_tiles} != {len(coords)}")
    if pos + n_tiles + 4 * n_tiles > len(wire_bytes):
        raise ValueError("Truncated selector or length table in wire archive!")
    pred_ids = list(wire_bytes[pos : pos + n_tiles])
    pos += n_tiles
    lengths = list(struct.unpack_from(f"<{n_tiles}I", wire_bytes, pos))
    pos += 4 * n_tiles
    if pos + sum(lengths) != len(wire_bytes):
        raise ValueError(f"Wire archive byte length mismatch: expected {pos + sum(lengths)}, got {len(wire_bytes)}")

    dctx = zstd.ZstdDecompressor() if backend == BACKEND_RES_ZSTD else None
    out = np.empty((Z, Y, X), dtype="<u4")
    for (z0, z1, y0, y1, x0, x1), pid, plen in zip(coords, pred_ids, lengths):
        pl = wire_bytes[pos : pos + plen]
        pos += plen
        tile = decode_single_tile_payload(pl, (z1 - z0, y1 - y0, x1 - x0), pid, backend, group_size=group_size, zstd_dctx=dctx)
        out[z0:z1, y0:y1, x0:x1] = tile
    return out


def roundtrip_verify_archive(
    arr_u32: np.ndarray,
    expected_sha256: str,
    tile_shape: tuple[int, int, int],
    tile_pred_ids: list[int],
    backend: int,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> dict:
    """Runs complete single-threaded encode + independent decode + bit-exact SHA-256 verification!"""
    t0 = time.perf_counter()
    wire, lengths = encode_tiled_archive(arr_u32, tile_shape, tile_pred_ids, backend, group_size=group_size)
    t_enc = time.perf_counter() - t0

    t1 = time.perf_counter()
    rec = decode_tiled_archive(wire)
    t_dec = time.perf_counter() - t1

    rec_sha = hashlib.sha256(rec.view(np.uint8)).hexdigest()
    exact_match = (rec_sha == expected_sha256)
    wire_sha = hashlib.sha256(wire).hexdigest()
    return {
        "exact_bit_match": exact_match,
        "archive_bytes": len(wire),
        "header_bytes": len(wire) - sum(lengths),
        "payload_bytes": sum(lengths),
        "encode_sec": round(t_enc, 4),
        "decode_sec": round(t_dec, 4),
        "total_wall_sec": round(t_enc + t_dec, 4),
        "wire_sha256": wire_sha,
        "reconstructed_sha256": rec_sha,
        "tile_payload_bytes": lengths,
    }
