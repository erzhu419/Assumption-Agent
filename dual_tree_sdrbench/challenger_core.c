/*
 * Round 8 Native Challenger Predictors (C11, -O3) — strictly OUTSIDE the 16-method native menu!
 *
 * Implements:
 * 1. Ordinary Native Grammar Search predictors (IDs 100..113):
 *    - IEEE-754 exact float32 causal predictors (F32_LORENZO_2D, F32_LORENZO_3D, F32_LINEAR_X2, F32_AVG_XYZ)
 *    - Paeth, Gradient-Adaptive (GAP/MED-3D), Damped 2D/3D Lorenzo, Cubic X3, Quadratic XY
 * 2. History-Trained 10-Tap Fixed-Point Linear Stencil Predictor (exact portable int64 >> 10):
 *    - Supports BOTH global 10-tap weights AND 4-context gradient-conditioned 10-tap weights!
 *    - Weights are quantized integers serialized in the wire header (independent decoder needs ZERO history!).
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

static inline float u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline int64_t abs64(int64_t v) { return v < 0 ? -v : v; }

/* Portable exact floor division by 1024 (avoids implementation-defined negative right shift!) */
static inline int64_t floor_div_1024(int64_t v) {
    if (v >= 0) return v / 1024;
    return -(((-v) + 1023) / 1024);
}

static inline uint32_t eval_grammar_pred(
    int gid,
    uint32_t W, uint32_t N, uint32_t NW,
    uint32_t U, uint32_t UW, uint32_t UN, uint32_t UNW,
    uint32_t W2, uint32_t W3, uint32_t N2, uint32_t U2,
    int *out_is_f2u
) {
    *out_is_f2u = 1;
    int64_t fw = (int64_t)f2u(W), fn = (int64_t)f2u(N), fnw = (int64_t)f2u(NW);
    int64_t fu = (int64_t)f2u(U), fuw = (int64_t)f2u(UW), fun = (int64_t)f2u(UN), funw = (int64_t)f2u(UNW);
    int64_t fw2 = (int64_t)f2u(W2), fw3 = (int64_t)f2u(W3), fn2 = (int64_t)f2u(N2), fu2 = (int64_t)f2u(U2);

    switch (gid) {
        case 100: { /* F2U_PAETH_2D */
            int64_t p = fw + fn - fnw;
            int64_t dw = abs64(p - fw), dn = abs64(p - fn), dnw = abs64(p - fnw);
            if (dw <= dn && dw <= dnw) return (uint32_t)fw;
            if (dn <= dnw) return (uint32_t)fn;
            return (uint32_t)fnw;
        }
        case 101: { /* F2U_DAMPED_LOR2D: (7W + 7N - 6NW) / 8 */
            return (uint32_t)((7 * fw + 7 * fn - 6 * fnw + 4) >> 3);
        }
        case 102: { /* F2U_DAMPED_LOR3D: (6W + 6N + 6U - 4NW - 4UW - 4UN + 2UNW) / 8 */
            return (uint32_t)((6 * fw + 6 * fn + 6 * fu - 4 * fnw - 4 * fuw - 4 * fun + 2 * funw + 4) >> 3);
        }
        case 103: { /* F2U_CUBIC_X3: 3W - 3W2 + W3 */
            return (uint32_t)(3 * fw - 3 * fw2 + fw3);
        }
        case 104: { /* F2U_DAMPED_LIN_X2: (5W - W2) / 4 */
            return (uint32_t)((5 * fw - fw2 + 2) >> 2);
        }
        case 105: { /* F2U_QUAD_XY: (6W - 2W2 + 6N - 2N2 - 4NW) / 4 -> wait: W + N - NW + (W - W2)/4 + (N - N2)/4 */
            return (uint32_t)((5 * fw - fw2 + 5 * fn - fn2 - 4 * fnw + 2) >> 2);
        }
        case 106: { /* F2U_GRAD_ADAPT_2D: weight W vs N inversely to local ortho gradient */
            int64_t gx = abs64(fn - fnw);
            int64_t gy = abs64(fw - fnw);
            if (gx > 2 * gy) return (uint32_t)fn;
            if (gy > 2 * gx) return (uint32_t)fw;
            return (uint32_t)((fw + fn + 1) >> 1);
        }
        case 107: { /* F2U_GRAD_ADAPT_3D: pick min-gradient plane among XY, XZ, YZ */
            int64_t g_xy = abs64(fw - fnw) + abs64(fn - fnw);
            int64_t g_xz = abs64(fw - fuw) + abs64(fu - fuw);
            int64_t g_yz = abs64(fn - fun) + abs64(fu - fun);
            if (g_xy <= g_xz && g_xy <= g_yz) return (uint32_t)(fw + fn - fnw);
            if (g_xz <= g_yz) return (uint32_t)(fw + fu - fuw);
            return (uint32_t)(fn + fu - fun);
        }
        case 108: { /* F2U_CLAMP_LOR3D: clamp 3D Lorenzo into [min(W,N,U), max(W,N,U)] */
            int64_t p = fw + fn + fu - fnw - fuw - fun + funw;
            int64_t mn = fw < fn ? fw : fn;
            if (fu < mn) mn = fu;
            int64_t mx = fw > fn ? fw : fn;
            if (fu > mx) mx = fu;
            if (p < mn) p = mn;
            if (p > mx) p = mx;
            return (uint32_t)p;
        }
        case 109: { /* F2U_DAMPED_3D_LINEAR2: (W + N + U)/3 + (W - W2 + N - N2 + U - U2)/6 */
            return (uint32_t)((3 * fw + 3 * fn + 3 * fu - fw2 - fn2 - fu2 + 3) / 6);
        }
        case 110: { /* F32_LORENZO_2D (exact IEEE-754 float32 arithmetic!) */
            *out_is_f2u = 0;
            float p = (u32_to_f32(W) + u32_to_f32(N)) - u32_to_f32(NW);
            return f32_to_u32(p);
        }
        case 111: { /* F32_LORENZO_3D (exact IEEE-754 float32 arithmetic!) */
            *out_is_f2u = 0;
            float p = ((u32_to_f32(W) + u32_to_f32(N) + u32_to_f32(U))
                       - (u32_to_f32(NW) + u32_to_f32(UW) + u32_to_f32(UN)))
                      + u32_to_f32(UNW);
            return f32_to_u32(p);
        }
        case 112: { /* F32_LINEAR_X2 (exact IEEE-754 float32 arithmetic: 2*W - W2) */
            *out_is_f2u = 0;
            float p = 2.0f * u32_to_f32(W) - u32_to_f32(W2);
            return f32_to_u32(p);
        }
        case 113: { /* F32_AVG_XYZ */
            *out_is_f2u = 0;
            float p = (u32_to_f32(W) + u32_to_f32(N) + u32_to_f32(U)) * (1.0f / 3.0f);
            return f32_to_u32(p);
        }
        default:
            return (uint32_t)fw;
    }
}

void encode_tile_grammar(
    const uint32_t *src, uint32_t *res,
    int nz, int ny, int nx, int gid, int force_xor_raw
) {
    size_t plane = (size_t)ny * (size_t)nx;
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            size_t row_off = (size_t)z * plane + (size_t)y * (size_t)nx;
            for (int x = 0; x < nx; ++x) {
                size_t idx = row_off + (size_t)x;
                uint32_t W   = (x > 0) ? src[idx - 1] : 0u;
                uint32_t W2  = (x > 1) ? src[idx - 2] : W;
                uint32_t W3  = (x > 2) ? src[idx - 3] : W2;
                uint32_t N   = (y > 0) ? src[idx - (size_t)nx] : W;
                uint32_t N2  = (y > 1) ? src[idx - 2 * (size_t)nx] : N;
                uint32_t NW  = (x > 0 && y > 0) ? src[idx - (size_t)nx - 1] : N;
                uint32_t U   = (z > 0) ? src[idx - plane] : N;
                uint32_t U2  = (z > 1) ? src[idx - 2 * plane] : U;
                uint32_t UW  = (z > 0 && x > 0) ? src[idx - plane - 1] : U;
                uint32_t UN  = (z > 0 && y > 0) ? src[idx - plane - (size_t)nx] : U;
                uint32_t UNW = (z > 0 && y > 0 && x > 0) ? src[idx - plane - (size_t)nx - 1] : UN;
                int is_f2u = 1;
                uint32_t pred = eval_grammar_pred(gid, W, N, NW, U, UW, UN, UNW, W2, W3, N2, U2, &is_f2u);
                uint32_t cur = src[idx];
                if (!force_xor_raw) {
                    uint32_t p_f2u = is_f2u ? pred : f2u(pred);
                    res[idx] = (uint32_t)(f2u(cur) - p_f2u);
                } else {
                    uint32_t p_raw = is_f2u ? u2f(pred) : pred;
                    res[idx] = cur ^ p_raw;
                }
            }
        }
    }
}

void decode_tile_grammar(
    const uint32_t *res, uint32_t *dst,
    int nz, int ny, int nx, int gid, int force_xor_raw
) {
    size_t plane = (size_t)ny * (size_t)nx;
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            size_t row_off = (size_t)z * plane + (size_t)y * (size_t)nx;
            for (int x = 0; x < nx; ++x) {
                size_t idx = row_off + (size_t)x;
                uint32_t W   = (x > 0) ? dst[idx - 1] : 0u;
                uint32_t W2  = (x > 1) ? dst[idx - 2] : W;
                uint32_t W3  = (x > 2) ? dst[idx - 3] : W2;
                uint32_t N   = (y > 0) ? dst[idx - (size_t)nx] : W;
                uint32_t N2  = (y > 1) ? dst[idx - 2 * (size_t)nx] : N;
                uint32_t NW  = (x > 0 && y > 0) ? dst[idx - (size_t)nx - 1] : N;
                uint32_t U   = (z > 0) ? dst[idx - plane] : N;
                uint32_t U2  = (z > 1) ? dst[idx - 2 * plane] : U;
                uint32_t UW  = (z > 0 && x > 0) ? dst[idx - plane - 1] : U;
                uint32_t UN  = (z > 0 && y > 0) ? dst[idx - plane - (size_t)nx] : U;
                uint32_t UNW = (z > 0 && y > 0 && x > 0) ? dst[idx - plane - (size_t)nx - 1] : UN;
                int is_f2u = 1;
                uint32_t pred = eval_grammar_pred(gid, W, N, NW, U, UW, UN, UNW, W2, W3, N2, U2, &is_f2u);
                uint32_t cur;
                if (!force_xor_raw) {
                    uint32_t p_f2u = is_f2u ? pred : f2u(pred);
                    cur = u2f((uint32_t)(res[idx] + p_f2u));
                } else {
                    uint32_t p_raw = is_f2u ? u2f(pred) : pred;
                    cur = res[idx] ^ p_raw;
                }
                dst[idx] = cur;
            }
        }
    }
}

/*
 * Context-Conditioned 10-Tap Fixed-Point Linear Stencil in f2u difference space:
 *   pred_f2u = f2u(W) + (sum_{k=0..9} w[ctx][k] * (f2u(nb_k) - f2u(W)) + bias[ctx] + 512) >> 10
 * where nb_0..9 = (N-W, NW-W, U-W, UW-W, UN-W, UNW-W, W2-W, N2-W, U2-W, 0) [9 diffs + intercept]!
 * Using differences relative to f2u(W) guarantees EXACT unit DC gain and avoids int64 overflow!
 * If n_ctx == 1, global OLS stencil; if n_ctx == 4, bucketed by log2(|f2u(N)-f2u(NW)| + |f2u(W)-f2u(NW)|) thresholds!
 */
static inline int select_grad_ctx(int64_t fw, int64_t fn, int64_t fnw, int n_ctx, const int64_t *thresh) {
    if (n_ctx <= 1) return 0;
    int64_t g = abs64(fn - fnw) + abs64(fw - fnw);
    int c = 0;
    while (c + 1 < n_ctx && g >= thresh[c]) c++;
    return c;
}

static inline int64_t clamp_q10_w(int32_t w) {
    if (w > 8192) return 8192;
    if (w < -8192) return -8192;
    return (int64_t)w;
}

void encode_tile_cond_linear(
    const uint32_t *src, uint32_t *res,
    int nz, int ny, int nx,
    const int32_t *weights_10, /* n_ctx * 10 (9 diff weights in Q10 + 1 bias in Q10) */
    const int64_t *thresh,     /* n_ctx - 1 thresholds */
    int n_ctx, int force_xor_raw
) {
    if (n_ctx < 1) return;
    size_t plane = (size_t)ny * (size_t)nx;
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            size_t row_off = (size_t)z * plane + (size_t)y * (size_t)nx;
            for (int x = 0; x < nx; ++x) {
                size_t idx = row_off + (size_t)x;
                uint32_t W   = (x > 0) ? src[idx - 1] : 0u;
                uint32_t W2  = (x > 1) ? src[idx - 2] : W;
                uint32_t N   = (y > 0) ? src[idx - (size_t)nx] : W;
                uint32_t N2  = (y > 1) ? src[idx - 2 * (size_t)nx] : N;
                uint32_t NW  = (x > 0 && y > 0) ? src[idx - (size_t)nx - 1] : N;
                uint32_t U   = (z > 0) ? src[idx - plane] : N;
                uint32_t U2  = (z > 1) ? src[idx - 2 * plane] : U;
                uint32_t UW  = (z > 0 && x > 0) ? src[idx - plane - 1] : U;
                uint32_t UN  = (z > 0 && y > 0) ? src[idx - plane - (size_t)nx] : U;
                uint32_t UNW = (z > 0 && y > 0 && x > 0) ? src[idx - plane - (size_t)nx - 1] : UN;

                int64_t fw = (int64_t)f2u(W), fn = (int64_t)f2u(N), fnw = (int64_t)f2u(NW);
                int ctx = select_grad_ctx(fw, fn, fnw, n_ctx, thresh);
                const int32_t *w = weights_10 + (size_t)ctx * 10;
                int64_t acc = clamp_q10_w(w[9])
                    + clamp_q10_w(w[0]) * (fn - fw)
                    + clamp_q10_w(w[1]) * (fnw - fw)
                    + clamp_q10_w(w[2]) * ((int64_t)f2u(U) - fw)
                    + clamp_q10_w(w[3]) * ((int64_t)f2u(UW) - fw)
                    + clamp_q10_w(w[4]) * ((int64_t)f2u(UN) - fw)
                    + clamp_q10_w(w[5]) * ((int64_t)f2u(UNW) - fw)
                    + clamp_q10_w(w[6]) * ((int64_t)f2u(W2) - fw)
                    + clamp_q10_w(w[7]) * ((int64_t)f2u(N2) - fw)
                    + clamp_q10_w(w[8]) * ((int64_t)f2u(U2) - fw);
                uint32_t p_f2u = (uint32_t)(fw + floor_div_1024(acc + 512));
                uint32_t cur = src[idx];
                if (!force_xor_raw) {
                    res[idx] = (uint32_t)(f2u(cur) - p_f2u);
                } else {
                    res[idx] = cur ^ u2f(p_f2u);
                }
            }
        }
    }
}

void decode_tile_cond_linear(
    const uint32_t *res, uint32_t *dst,
    int nz, int ny, int nx,
    const int32_t *weights_10,
    const int64_t *thresh,
    int n_ctx, int force_xor_raw
) {
    if (n_ctx < 1) return;
    size_t plane = (size_t)ny * (size_t)nx;
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            size_t row_off = (size_t)z * plane + (size_t)y * (size_t)nx;
            for (int x = 0; x < nx; ++x) {
                size_t idx = row_off + (size_t)x;
                uint32_t W   = (x > 0) ? dst[idx - 1] : 0u;
                uint32_t W2  = (x > 1) ? dst[idx - 2] : W;
                uint32_t N   = (y > 0) ? dst[idx - (size_t)nx] : W;
                uint32_t N2  = (y > 1) ? dst[idx - 2 * (size_t)nx] : N;
                uint32_t NW  = (x > 0 && y > 0) ? dst[idx - (size_t)nx - 1] : N;
                uint32_t U   = (z > 0) ? dst[idx - plane] : N;
                uint32_t U2  = (z > 1) ? dst[idx - 2 * plane] : U;
                uint32_t UW  = (z > 0 && x > 0) ? dst[idx - plane - 1] : U;
                uint32_t UN  = (z > 0 && y > 0) ? dst[idx - plane - (size_t)nx] : U;
                uint32_t UNW = (z > 0 && y > 0 && x > 0) ? dst[idx - plane - (size_t)nx - 1] : UN;

                int64_t fw = (int64_t)f2u(W), fn = (int64_t)f2u(N), fnw = (int64_t)f2u(NW);
                int ctx = select_grad_ctx(fw, fn, fnw, n_ctx, thresh);
                const int32_t *w = weights_10 + (size_t)ctx * 10;
                int64_t acc = clamp_q10_w(w[9])
                    + clamp_q10_w(w[0]) * (fn - fw)
                    + clamp_q10_w(w[1]) * (fnw - fw)
                    + clamp_q10_w(w[2]) * ((int64_t)f2u(U) - fw)
                    + clamp_q10_w(w[3]) * ((int64_t)f2u(UW) - fw)
                    + clamp_q10_w(w[4]) * ((int64_t)f2u(UN) - fw)
                    + clamp_q10_w(w[5]) * ((int64_t)f2u(UNW) - fw)
                    + clamp_q10_w(w[6]) * ((int64_t)f2u(W2) - fw)
                    + clamp_q10_w(w[7]) * ((int64_t)f2u(N2) - fw)
                    + clamp_q10_w(w[8]) * ((int64_t)f2u(U2) - fw);
                uint32_t p_f2u = (uint32_t)(fw + floor_div_1024(acc + 512));
                if (!force_xor_raw) {
                    dst[idx] = u2f((uint32_t)(res[idx] + p_f2u));
                } else {
                    dst[idx] = res[idx] ^ u2f(p_f2u);
                }
            }
        }
    }
}
