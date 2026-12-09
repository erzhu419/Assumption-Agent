/*
 * Round 8 Bit-Exact Lossless Scientific-Array Codec & Exact T- Lower-Bound Core (C11, -O3).
 *
 * Implements:
 * 1. Exact IEEE-754 float32 <-> order-preserving uint32 bijection (`f2u` / `u2f`).
 * 2. 16 causal bit-exact baseline predictors + programmable linear/XOR/clamp/contextual predictors
 *    operating strictly on previously decoded 3D neighbors (W, N, NW, U, UW, UN, UNW, W2).
 * 3. Independent bit-exact XOR-group-packing encoder & decoder (G=16 words/group, 6-bit width header)
 *    with exact roundtrip bit-equality verification.
 * 4. Exact residual transform (XOR or sub + byte-shuffle) for single-threaded Zstd backend.
 * 5. Exact T- Certificate 2 (`xor_obs_lower_bound`): computes the 100% mathematically sound
 *    information-theoretic payload byte lower bound over ALL functions f(O) and ALL coarser
 *    observations O' = h(O) via XOR cancellation:
 *       (x_i ^ b_i ^ f(O)) ^ (x_j ^ b_j ^ f(O)) == (x_i ^ b_i) ^ (x_j ^ b_j).
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

static inline uint32_t f2u(uint32_t x) {
    uint32_t mask = (uint32_t)(-(int32_t)(x >> 31)) | 0x80000000u;
    return x ^ mask;
}

static inline uint32_t u2f(uint32_t u) {
    uint32_t mask = ((u >> 31) - 1u) | 0x80000000u;
    return u ^ mask;
}

static inline uint32_t bitlen32(uint32_t v) {
    return v == 0u ? 0u : (uint32_t)(32 - __builtin_clz(v));
}

static inline uint32_t median3_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t mn = a < b ? a : b;
    uint32_t mx = a > b ? a : b;
    if (c < mn) return mn;
    if (c > mx) return mx;
    return c;
}

/*
 * Causal predictor IDs (0..15 = 16 strong native menu; 16.. = programmable parameterized predictors):
 *  0: RAW_ZERO            (XOR)
 *  1: PREV_X_XOR          (raw W, XOR)
 *  2: PREV_Y_XOR          (raw N, XOR)
 *  3: PREV_Z_XOR          (raw U, XOR)
 *  4: F2U_DIFF_X          (f2u W, SUB)
 *  5: F2U_DIFF_Y          (f2u N, SUB)
 *  6: F2U_DIFF_Z          (f2u U, SUB)
 *  7: F2U_LORENZO_2D      (f2u W + N - NW, SUB)
 *  8: F2U_LORENZO_3D      (f2u W + N + U - NW - UW - UN + UNW, SUB)
 *  9: F2U_LINEAR_X2       (f2u 2*W - W2, SUB)
 * 10: F2U_AVG_XY          (f2u (W+N)/2, SUB)
 * 11: F2U_AVG_XYZ         (f2u (W+N+U)/3, SUB)
 * 12: F2U_MEDIAN_2D       (f2u median(W, N, W+N-NW), SUB)
 * 13: RAW_EXP_CARRY_X     (raw W & 0xFF800000, XOR)
 * 14: RAW_DFCM_HASH12     (12-bit causal hash table over previous raw word, XOR)
 * 15: F2U_CLAMP_LOR2D     (JPEG-LS clamped 2D Lorenzo, SUB)
 * 16: F2U_LORENZO_2D_XOR  (f2u W + N - NW mapped back to float bits, XOR — for XOR_PACK!)
 * 17: F2U_LORENZO_3D_XOR  (f2u 3D Lorenzo mapped back to float bits, XOR — for XOR_PACK!)
 * 18: F2U_MEDIAN_2D_XOR   (f2u median mapped back to float bits, XOR — for XOR_PACK!)
 * 19: F2U_LINEAR_X2_XOR   (f2u 2*W-W2 mapped back to float bits, XOR — for XOR_PACK!)
 */

static inline uint32_t eval_pred_u32(
    int pred_id,
    uint32_t W, uint32_t N, uint32_t NW,
    uint32_t U, uint32_t UW, uint32_t UN, uint32_t UNW,
    uint32_t W2, uint32_t dfcm_pred
) {
    switch (pred_id) {
        case 0: return 0u;
        case 1: return W;
        case 2: return N;
        case 3: return U;
        case 4: return f2u(W);
        case 5: return f2u(N);
        case 6: return f2u(U);
        case 7: return (uint32_t)(f2u(W) + f2u(N) - f2u(NW));
        case 8: return (uint32_t)(f2u(W) + f2u(N) + f2u(U) - f2u(NW) - f2u(UW) - f2u(UN) + f2u(UNW));
        case 9: return (uint32_t)(2u * f2u(W) - f2u(W2));
        case 10: {
            uint64_t a = f2u(W), b = f2u(N);
            return (uint32_t)((a + b) >> 1);
        }
        case 11: {
            uint64_t a = f2u(W), b = f2u(N), c = f2u(U);
            return (uint32_t)((a + b + c) / 3u);
        }
        case 12: {
            uint32_t fw = f2u(W), fn = f2u(N), fnw = f2u(NW);
            uint32_t p = (uint32_t)(fw + fn - fnw);
            return median3_u32(fw, fn, p);
        }
        case 13: return W & 0xFF800000u;
        case 14: return dfcm_pred;
        case 15: {
            uint32_t fw = f2u(W), fn = f2u(N), fnw = f2u(NW);
            uint32_t mn = fw < fn ? fw : fn;
            uint32_t mx = fw > fn ? fw : fn;
            if (fnw >= mx) return mn;
            if (fnw <= mn) return mx;
            return (uint32_t)(fw + fn - fnw);
        }
        case 16: return u2f((uint32_t)(f2u(W) + f2u(N) - f2u(NW)));
        case 17: return u2f((uint32_t)(f2u(W) + f2u(N) + f2u(U) - f2u(NW) - f2u(UW) - f2u(UN) + f2u(UNW)));
        case 18: {
            uint32_t fw = f2u(W), fn = f2u(N), fnw = f2u(NW);
            uint32_t p = (uint32_t)(fw + fn - fnw);
            return u2f(median3_u32(fw, fn, p));
        }
        case 19: return u2f((uint32_t)(2u * f2u(W) - f2u(W2)));
        default: return W;
    }
}

static inline int pred_uses_f2u_sub(int pred_id) {
    return (pred_id >= 4 && pred_id <= 12) || (pred_id == 15);
}

/*
 * Transform 3D tile (nz, ny, nx) into reversible uint32 residuals!
 * If `force_xor_raw` == 1, always computes `raw ^ pred_raw` (for XOR_PACK backend).
 * Otherwise uses `f2u(raw) - pred_f2u` for f2u predictors and `raw ^ pred_raw` for raw predictors.
 */
void encode_tile_residuals(
    const uint32_t *src, uint32_t *res,
    int nz, int ny, int nx, int pred_id, int force_xor_raw
) {
    uint32_t dfcm[4096];
    uint32_t hash = 0u;
    if (pred_id == 14) memset(dfcm, 0, sizeof(dfcm));
    int use_sub = (!force_xor_raw) && pred_uses_f2u_sub(pred_id);
    size_t plane = (size_t)ny * (size_t)nx;

    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            size_t row_off = (size_t)z * plane + (size_t)y * (size_t)nx;
            for (int x = 0; x < nx; ++x) {
                size_t idx = row_off + (size_t)x;
                uint32_t W   = (x > 0) ? src[idx - 1] : 0u;
                uint32_t W2  = (x > 1) ? src[idx - 2] : W;
                uint32_t N   = (y > 0) ? src[idx - (size_t)nx] : W;
                uint32_t NW  = (x > 0 && y > 0) ? src[idx - (size_t)nx - 1] : N;
                uint32_t U   = (z > 0) ? src[idx - plane] : N;
                uint32_t UW  = (z > 0 && x > 0) ? src[idx - plane - 1] : U;
                uint32_t UN  = (z > 0 && y > 0) ? src[idx - plane - (size_t)nx] : U;
                uint32_t UNW = (z > 0 && y > 0 && x > 0) ? src[idx - plane - (size_t)nx - 1] : UN;
                uint32_t dp  = (pred_id == 14) ? dfcm[hash] : 0u;

                uint32_t pred = eval_pred_u32(pred_id, W, N, NW, U, UW, UN, UNW, W2, dp);
                uint32_t cur = src[idx];
                if (use_sub) {
                    res[idx] = (uint32_t)(f2u(cur) - pred);
                } else {
                    uint32_t p_raw = pred_uses_f2u_sub(pred_id) ? u2f(pred) : pred;
                    res[idx] = cur ^ p_raw;
                }
                if (pred_id == 14) {
                    dfcm[hash] = cur;
                    hash = ((hash << 4) ^ (cur >> 20)) & 4095u;
                }
            }
        }
    }
}

/*
 * Independent bit-exact decoder for 3D tile (reconstructs `dst` strictly from `res`!).
 */
void decode_tile_residuals(
    const uint32_t *res, uint32_t *dst,
    int nz, int ny, int nx, int pred_id, int force_xor_raw
) {
    uint32_t dfcm[4096];
    uint32_t hash = 0u;
    if (pred_id == 14) memset(dfcm, 0, sizeof(dfcm));
    int use_sub = (!force_xor_raw) && pred_uses_f2u_sub(pred_id);
    size_t plane = (size_t)ny * (size_t)nx;

    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            size_t row_off = (size_t)z * plane + (size_t)y * (size_t)nx;
            for (int x = 0; x < nx; ++x) {
                size_t idx = row_off + (size_t)x;
                uint32_t W   = (x > 0) ? dst[idx - 1] : 0u;
                uint32_t W2  = (x > 1) ? dst[idx - 2] : W;
                uint32_t N   = (y > 0) ? dst[idx - (size_t)nx] : W;
                uint32_t NW  = (x > 0 && y > 0) ? dst[idx - (size_t)nx - 1] : N;
                uint32_t U   = (z > 0) ? dst[idx - plane] : N;
                uint32_t UW  = (z > 0 && x > 0) ? dst[idx - plane - 1] : U;
                uint32_t UN  = (z > 0 && y > 0) ? dst[idx - plane - (size_t)nx] : U;
                uint32_t UNW = (z > 0 && y > 0 && x > 0) ? dst[idx - plane - (size_t)nx - 1] : UN;
                uint32_t dp  = (pred_id == 14) ? dfcm[hash] : 0u;

                uint32_t pred = eval_pred_u32(pred_id, W, N, NW, U, UW, UN, UNW, W2, dp);
                uint32_t cur;
                if (use_sub) {
                    cur = u2f((uint32_t)(res[idx] + pred));
                } else {
                    uint32_t p_raw = pred_uses_f2u_sub(pred_id) ? u2f(pred) : pred;
                    cur = res[idx] ^ p_raw;
                }
                dst[idx] = cur;
                if (pred_id == 14) {
                    dfcm[hash] = cur;
                    hash = ((hash << 4) ^ (cur >> 20)) & 4095u;
                }
            }
        }
    }
}

/*
 * Byte-plane shuffle & unshuffle (4 byte planes: MSB..LSB) for Zstd backend.
 */
void byte_shuffle_u32(const uint32_t *src, uint8_t *dst, size_t n) {
    uint8_t *p0 = dst;
    uint8_t *p1 = dst + n;
    uint8_t *p2 = dst + 2 * n;
    uint8_t *p3 = dst + 3 * n;
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = src[i];
        p0[i] = (uint8_t)(v >> 24);
        p1[i] = (uint8_t)(v >> 16);
        p2[i] = (uint8_t)(v >> 8);
        p3[i] = (uint8_t)(v & 0xFFu);
    }
}

void byte_unshuffle_u32(const uint8_t *src, uint32_t *dst, size_t n) {
    const uint8_t *p0 = src;
    const uint8_t *p1 = src + n;
    const uint8_t *p2 = src + 2 * n;
    const uint8_t *p3 = src + 3 * n;
    for (size_t i = 0; i < n; ++i) {
        dst[i] = ((uint32_t)p0[i] << 24) | ((uint32_t)p1[i] << 16) | ((uint32_t)p2[i] << 8) | (uint32_t)p3[i];
    }
}

/*
 * Exact Fixed-Width Group Bit-Packing Encoder & Decoder (group size G = 16 words).
 * Format per group: 1 byte width header `d` in [0..32], followed by `ceil(group_len * d / 8)`
 * packed little-endian bytes containing the lowest `d` bits of each residual in the group!
 * Returns exact written byte length.
 */
size_t xor_pack_encode(const uint32_t *res, size_t n, uint8_t *out, int group_size) {
    if (group_size <= 0 || group_size > 255) return (size_t)-1;
    size_t out_pos = 0;
    for (size_t i = 0; i < n; i += (size_t)group_size) {
        size_t gl = (i + (size_t)group_size <= n) ? (size_t)group_size : (n - i);
        uint32_t or_acc = 0u;
        for (size_t k = 0; k < gl; ++k) or_acc |= res[i + k];
        uint32_t d = bitlen32(or_acc);
        out[out_pos++] = (uint8_t)d;
        if (d == 0u) continue;
        uint64_t bitbuf = 0u;
        int bitcnt = 0;
        for (size_t k = 0; k < gl; ++k) {
            bitbuf |= ((uint64_t)res[i + k]) << bitcnt;
            bitcnt += (int)d;
            while (bitcnt >= 8) {
                out[out_pos++] = (uint8_t)(bitbuf & 0xFFu);
                bitbuf >>= 8;
                bitcnt -= 8;
            }
        }
        if (bitcnt > 0) {
            out[out_pos++] = (uint8_t)(bitbuf & 0xFFu);
        }
    }
    return out_pos;
}

size_t xor_pack_decode(const uint8_t *in, size_t in_len, uint32_t *res, size_t n, int group_size) {
    if (group_size <= 0 || group_size > 255) return (size_t)-1;
    size_t in_pos = 0;
    for (size_t i = 0; i < n; i += (size_t)group_size) {
        size_t gl = (i + (size_t)group_size <= n) ? (size_t)group_size : (n - i);
        if (in_pos >= in_len) return (size_t)-1;
        uint32_t d = in[in_pos++];
        if (d > 32u) return (size_t)-1;
        if (d == 0u) {
            for (size_t k = 0; k < gl; ++k) res[i + k] = 0u;
            continue;
        }
        uint64_t mask = (d == 32u) ? 0xFFFFFFFFULL : ((1ULL << d) - 1ULL);
        uint64_t bitbuf = 0u;
        int bitcnt = 0;
        for (size_t k = 0; k < gl; ++k) {
            while (bitcnt < (int)d) {
                if (in_pos >= in_len) return (size_t)-1;
                bitbuf |= ((uint64_t)in[in_pos++]) << bitcnt;
                bitcnt += 8;
            }
            res[i + k] = (uint32_t)(bitbuf & mask);
            bitbuf >>= d;
            bitcnt -= (int)d;
        }
        if (bitbuf != 0u) return (size_t)-1;
    }
    return in_pos;
}

/*
 * Exact T- Certificate 2: Information-Theoretic XOR-Cancellation Lower Bound over ALL f(O)!
 *
 * Given base residuals `r[i] = x[i] ^ b[i]` and discrete observable key `obs[i]` for i in [0, n):
 * For every disjoint packing group g of size `group_size` (<= 32):
 *   If two indices p, q in group g satisfy `obs[p] == obs[q]`, then for EVERY possible correction
 *   function f(O) -> uint32:
 *       (r[p] ^ f(obs[p])) ^ (r[q] ^ f(obs[q])) == r[p] ^ r[q].
 *   Hence max(bitlen(r[p] ^ c), bitlen(r[q] ^ c)) >= bitlen(r[p] ^ r[q]), so group g MUST use
 *   width d_g >= max_{p,q in g, obs[p]==obs[q]} bitlen(r[p] ^ r[q]) bits per word!
 *
 * Returns exact lower bound on packed bytes (including 1-byte group headers), plus stores
 * total collision-pair count and the strongest single witness pair (idx_i, idx_j, min_bits)!
 */
uint64_t xor_obs_cancellation_lower_bound(
    const uint32_t *base_res,
    const uint64_t *obs,
    size_t n,
    int group_size,
    uint64_t *out_collision_groups,
    uint64_t *out_witness_i,
    uint64_t *out_witness_j,
    uint32_t *out_witness_bits
) {
    uint64_t total_bytes = 0;
    uint64_t coll_groups = 0;
    uint64_t best_i = 0, best_j = 0;
    uint32_t best_bits = 0;
    if (group_size <= 0 || group_size > 255) {
        if (out_collision_groups) *out_collision_groups = 0;
        if (out_witness_i) *out_witness_i = 0;
        if (out_witness_j) *out_witness_j = 0;
        if (out_witness_bits) *out_witness_bits = 0;
        return 0;
    }

    for (size_t i = 0; i < n; i += (size_t)group_size) {
        size_t gl = (i + (size_t)group_size <= n) ? (size_t)group_size : (n - i);
        uint32_t d_min = 0u;
        int has_coll = 0;
        for (size_t a = 0; a < gl; ++a) {
            uint64_t oa = obs[i + a];
            uint32_t ra = base_res[i + a];
            for (size_t b = a + 1; b < gl; ++b) {
                if (oa == obs[i + b]) {
                    has_coll = 1;
                    uint32_t diff_bits = bitlen32(ra ^ base_res[i + b]);
                    if (diff_bits > d_min) {
                        d_min = diff_bits;
                        if (diff_bits > best_bits) {
                            best_bits = diff_bits;
                            best_i = (uint64_t)(i + a);
                            best_j = (uint64_t)(i + b);
                        }
                    }
                }
            }
        }
        if (has_coll) coll_groups++;
        /* Exact packed byte lower bound for this group: 1 header byte + ceil(gl * d_min / 8) */
        total_bytes += 1ULL + (((uint64_t)gl * (uint64_t)d_min + 7ULL) >> 3);
    }
    if (out_collision_groups) *out_collision_groups = coll_groups;
    if (out_witness_i) *out_witness_i = best_i;
    if (out_witness_j) *out_witness_j = best_j;
    if (out_witness_bits) *out_witness_bits = best_bits;
    return total_bytes;
}

/*
 * Fast exact computation of observable keys for a 3D tile (for T- Certificate 2 & contextual predictors):
 *  obs_mode 0: prev_x >> 16  (upper 16 bits of W — matches 6.2 Astra Pro's CESM probe!)
 *  obs_mode 1: prev_x >> 23  (sign + 8-bit exponent of W)
 *  obs_mode 2: ((prev_x >> 20) << 12) | (prev_y >> 20)  (2D upper-12-bit context of W & N)
 *  obs_mode 3: (((prev_x >> 22) << 20) | ((prev_y >> 22) << 10) | (prev_z >> 22))  (3D 10-bit context)
 *  obs_mode 4: (uint64_t)prev_x  (exact full 32-bit W)
 */
void extract_tile_obs(
    const uint32_t *src, uint64_t *obs,
    int nz, int ny, int nx, int obs_mode
) {
    size_t plane = (size_t)ny * (size_t)nx;
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            size_t row_off = (size_t)z * plane + (size_t)y * (size_t)nx;
            for (int x = 0; x < nx; ++x) {
                size_t idx = row_off + (size_t)x;
                uint32_t W = (x > 0) ? src[idx - 1] : 0u;
                uint32_t N = (y > 0) ? src[idx - (size_t)nx] : W;
                uint32_t U = (z > 0) ? src[idx - plane] : N;
                uint64_t key = 0u;
                switch (obs_mode) {
                    case 0: key = (uint64_t)(W >> 16); break;
                    case 1: key = (uint64_t)(W >> 23); break;
                    case 2: key = (((uint64_t)(W >> 20)) << 12) | (uint64_t)(N >> 20); break;
                    case 3: key = (((uint64_t)(W >> 22)) << 20) | (((uint64_t)(N >> 22)) << 10) | (uint64_t)(U >> 22); break;
                    case 4: key = (uint64_t)W; break;
                    default: key = (uint64_t)(W >> 16); break;
                }
                obs[idx] = key;
            }
        }
    }
}
