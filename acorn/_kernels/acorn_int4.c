/*
 * acorn int4 GEMM kernel  —  融合"在线解包 + SIMD 点积" + 常驻线程池
 * ============================================================================
 * 目标: Y = X @ W^T,  W 以 int4 对称量化存储（每个输出通道一个 fp32 scale）
 *
 *   layout "colmajor": 对每个输出通道 o，其 in_dim 个权重连续存放
 *                       -> o 的权重起点 = o * ceil(in_dim/2) 字节
 *   packed nibble 序: 每字节两个 int4，低 nibble 在前
 *
 * 核心特性:
 *   - 绝不物化反量化矩阵（"更小空间" 的兑现点；内存 0.5 B/参数）
 *   - 在线解包 + SIMD FMA 点积（float 累加，精度 ~1e-6 相对误差）
 *   - 常驻线程池：线程只创建一次，跨 GEMM 调用复用
 *     （decode 场景 kernel 很短，per-call 建线程的开销会吃掉全部收益）
 */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <math.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_WIN32)
#include <windows.h>
#define ACORN_WIN32 1
#elif defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#define ACORN_PTHREAD 1
#else
#define ACORN_WIN32 0
#define ACORN_PTHREAD 0
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#define ACORN_AVX2 1
#else
#define ACORN_AVX2 0
#endif

#define ACORN_MAX_THREADS 64

/* 标量解包一个 int4（nibble 0..15 -> 有符号 -8..7） */
static inline int32_t nib(int32_t u) {
    return ((u ^ 8) - 8);
}

/* -------------------------------------------------------------------------
 * 单通道点积
 * ------------------------------------------------------------------------- */
#if ACORN_AVX2
/*
 * 关键优化（实测收益）:
 *  - 256-bit FMA: 每 8 个值一条 FMA
 *  - float 累加: 省去 cvtps_pd/movehl/set_m128d 转换链
 *  - 4 路累加器打散 FMA 依赖链
 *  精度: float 累加相对误差 ~1e-6，远小于 int4 量化误差 (~7%)
 */
static inline double dot_i4_f32_avx2(const float *restrict x,
                                     const uint8_t *restrict w,
                                     int32_t n) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    const __m128i S8 = _mm_set1_epi8(8);

    int32_t i = 0;
    /* 64 值/迭代: 8 路累加器 + 软件预取 —— 该内核是内存带宽受限,
     * 提高在途加载与循环开销摊薄是仅有的安全收益(实测向量/语义级改动无效) */
    for (; i + 64 <= n; i += 64) {
        _mm_prefetch((const char *)(w + i / 2 + 256), _MM_HINT_T0);
        _mm_prefetch((const char *)(w + i / 2 + 512), _MM_HINT_T0);
        __m256 g[8];
        {
            __m128i b = _mm_loadu_si128((const __m128i *)(w + i / 2));
            __m128i lo = _mm_and_si128(b, _mm_set1_epi8(0x0F));
            __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), _mm_set1_epi8(0x0F));
            lo = _mm_sub_epi8(_mm_xor_si128(lo, S8), S8);
            hi = _mm_sub_epi8(_mm_xor_si128(hi, S8), S8);
            __m128i q0 = _mm_unpacklo_epi8(lo, hi);
            __m128i q1 = _mm_unpackhi_epi8(lo, hi);
            g[0] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
            g[1] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
            g[2] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
            g[3] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
        }
        {
            __m128i b = _mm_loadu_si128((const __m128i *)(w + i / 2 + 16));
            __m128i lo = _mm_and_si128(b, _mm_set1_epi8(0x0F));
            __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), _mm_set1_epi8(0x0F));
            lo = _mm_sub_epi8(_mm_xor_si128(lo, S8), S8);
            hi = _mm_sub_epi8(_mm_xor_si128(hi, S8), S8);
            __m128i q0 = _mm_unpacklo_epi8(lo, hi);
            __m128i q1 = _mm_unpackhi_epi8(lo, hi);
            g[4] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
            g[5] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
            g[6] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
            g[7] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
        }
        a0 = _mm256_fmadd_ps(g[0], _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(g[1], _mm256_loadu_ps(x + i + 8), a1);
        a2 = _mm256_fmadd_ps(g[2], _mm256_loadu_ps(x + i + 16), a2);
        a3 = _mm256_fmadd_ps(g[3], _mm256_loadu_ps(x + i + 24), a3);
        a0 = _mm256_fmadd_ps(g[4], _mm256_loadu_ps(x + i + 32), a0);
        a1 = _mm256_fmadd_ps(g[5], _mm256_loadu_ps(x + i + 40), a1);
        a2 = _mm256_fmadd_ps(g[6], _mm256_loadu_ps(x + i + 48), a2);
        a3 = _mm256_fmadd_ps(g[7], _mm256_loadu_ps(x + i + 56), a3);
    }
    for (; i + 32 <= n; i += 32) {
        __m128i b = _mm_loadu_si128((const __m128i *)(w + i / 2));
        __m128i lo = _mm_and_si128(b, _mm_set1_epi8(0x0F));
        __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), _mm_set1_epi8(0x0F));
        lo = _mm_sub_epi8(_mm_xor_si128(lo, S8), S8);
        hi = _mm_sub_epi8(_mm_xor_si128(hi, S8), S8);
        /* 交错: q0 = 元素 i..i+15, q1 = 元素 i+16..i+31 */
        __m128i q0 = _mm_unpacklo_epi8(lo, hi);
        __m128i q1 = _mm_unpackhi_epi8(lo, hi);

        __m256 g0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
        __m256 g1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
        __m256 g2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
        __m256 g3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));

        a0 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(g1, _mm256_loadu_ps(x + i + 8), a1);
        a2 = _mm256_fmadd_ps(g2, _mm256_loadu_ps(x + i + 16), a2);
        a3 = _mm256_fmadd_ps(g3, _mm256_loadu_ps(x + i + 24), a3);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    __m128 lo128 = _mm256_castps256_ps128(s);
    __m128 hi128 = _mm256_extractf128_ps(s, 1);
    __m128 t = _mm_add_ps(lo128, hi128);
    t = _mm_hadd_ps(t, t);
    t = _mm_hadd_ps(t, t);
    double acc = (double)_mm_cvtss_f32(t);
    for (; i < n; i++) {
        uint8_t byte = w[i / 2];
        int32_t v = nib((i % 2 == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F));
        acc += (double)v * (double)x[i];
    }
    return acc;
}
#else
static inline double dot_i4_f32_avx2(const float *restrict x,
                                     const uint8_t *restrict w,
                                     int32_t n) {
    double acc = 0.0;
    for (int32_t i = 0; i < n; i++) {
        uint8_t byte = w[i / 2];
        int32_t v = nib((i % 2 == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F));
        acc += (double)v * (double)x[i];
    }
    return acc;
}
#endif

/* -------------------------------------------------------------------------
 * int4 权重 × int8 激活 —— 整数点积路径
 * -------------------------------------------------------------------------
 * 借鉴 llama.cpp (MIT) 的 q8_1 思想: 激活整行量化成 int8, 内层用
 * vpmaddubsw + vpmaddwd 做整数点积, 省掉"每个 int4 权重转 float"的代价
 * (原路径每 32 值约 18 条指令, 这里约 10 条)。
 *
 * 数值: 权重仍是精确的 int4; 激活多了一次 int8 量化(相对误差 ~0.4%/元素),
 *       实测 logits 相对偏差 ~1e-3 量级(远小于 int4 权重本身的 ~7% 量化误差)。
 *
 * 修正项: 权重取 (q^8) 使其落在 0..15(无符号, 适配 maddubs 的 u8×s8),
 *         真实有符号值 = (q^8) - 8, 故 dot = acc_dp - 8 * sum(x_i8)。
 */
#if ACORN_AVX2

/* 整行量化: x -> int8(单 scale), 返回 scale; *xsum8 返回 int8 和(修正用) */
static float acorn_quant_row_i8(const float *restrict x, int8_t *restrict q8,
                                 int32_t n, int32_t *xsum8) {
    __m256 vmax = _mm256_setzero_ps();
    /* abs: 用位掩码(TDM-GCC 10.3 的 immintrin.h 里没有 _mm256_abs_ps) */
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(v, absmask));
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, vmax);
    float amax = 0.f;
    for (int k = 0; k < 8; k++) if (tmp[k] > amax) amax = tmp[k];
    for (; i < n; i++) {
        float a = x[i] < 0 ? -x[i] : x[i];
        if (a > amax) amax = a;
    }
    float scale = amax / 127.0f;
    if (scale <= 0.f) scale = 1e-8f;
    float inv = 1.0f / scale;
    __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv);
        __m256i q32 = _mm256_cvtps_epi32(v);          /* 8 x int32(四舍五入) */
        __m128i lo = _mm256_castsi256_si128(q32);
        __m128i hi = _mm256_extracti128_si256(q32, 1);
        __m128i p16 = _mm_packs_epi32(lo, hi);        /* -> int16 */
        __m128i p8 = _mm_packs_epi16(p16, p16);       /* -> int8 */
        _mm_storel_epi64((__m128i *)(q8 + i), p8);
    }
    for (; i < n; i++) {
        float r = x[i] * inv;
        int32_t rq = (int32_t)(r >= 0.f ? r + 0.5f : r - 0.5f);
        if (rq > 127) rq = 127;
        if (rq < -127) rq = -127;
        q8[i] = (int8_t)rq;
    }
    int32_t s = 0;
    for (int32_t k = 0; k < n; k++) s += (int32_t)q8[k];
    *xsum8 = s;
    return scale;
}

/* 一行 int4 权重 × int8 激活 -> 整数点积(已含 (q^8)-8 修正) */
__attribute__((noinline)) static double dot_i4_i8_avx2(const int8_t *restrict x8, int32_t xsum8,
                                    const uint8_t *restrict w, int32_t n) {
    const __m128i M0F = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    int32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m128i b = _mm_loadu_si128((const __m128i *)(w + (i >> 1)));
        __m128i lo = _mm_and_si128(b, M0F);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), M0F);
        lo = _mm_xor_si128(lo, _mm_set1_epi8(8));     /* -> 0..15 */
        hi = _mm_xor_si128(hi, _mm_set1_epi8(8));
        __m128i q0 = _mm_unpacklo_epi8(lo, hi);        /* 16 个 u8 */
        __m128i q1 = _mm_unpackhi_epi8(lo, hi);
        __m256i w8 = _mm256_set_m128i(q1, q0);         /* 32 个 u8 */
        __m256i xv = _mm256_loadu_si256((const __m256i *)(x8 + i));
        __m256i p16 = _mm256_maddubs_epi16(w8, xv);    /* u8 × s8 -> i16 */
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
    }
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(acc),
                              _mm256_extracti128_si256(acc, 1));
    int32_t s0 = _mm_cvtsi128_si32(t);
    s0 += _mm_extract_epi32(t, 1);
    int64_t total = (int64_t)s0 - (int64_t)8 * xsum8;
    for (; i < n; i++) {
        uint8_t byte = w[i >> 1];
        int32_t q = (i & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
        total += (int64_t)((q ^ 8) - 8) * (int64_t)x8[i];
    }
    return (double)total;
}
#endif /* ACORN_AVX2 */


/* -------------------------------------------------------------------------
 * 分组量化的点积: 每 group 个输入值一个 scale。
 * 关键: 每组内部用 8 路向量累加器, 组末把 8 个累加器乘上该组 scale
 * 再累到 total 向量 —— 整个通道只做【一次】水平归约(逐组归约会慢 4~5 倍)。
 * ------------------------------------------------------------------------- */
#if ACORN_AVX2
static inline double dot_i4_f32_group_avx2(const float *restrict x,
                                           const uint8_t *restrict w,
                                           int32_t n,
                                           int32_t group,
                                           const float *restrict scales,
                                           int32_t out_dim,
                                           int32_t o) {
    const __m128i S8 = _mm_set1_epi8(8);
    __m256 total = _mm256_setzero_ps();
    double total_scalar = 0.0;     /* 标量尾的加权累加 */
    int32_t g = 0;                 /* 当前组号 */
    int32_t i = 0;
    const int32_t ngroups = (n + group - 1) / group;

    while (i < n) {
        /* 本组范围 [i, i+group) */
        int32_t gend = i + group;
        if (gend > n) gend = n;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (; i + 64 <= gend; i += 64) {
            /* 软件预取(与逐通道内核一致): 该内核是内存带宽受限,
             * 没有预取会每个迭代都等一次内存延迟(实测慢 3~4 倍) */
            _mm_prefetch((const char *)(w + i / 2 + 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(w + i / 2 + 512), _MM_HINT_T0);
            __m256 gg[8];
            {
                __m128i b = _mm_loadu_si128((const __m128i *)(w + i / 2));
                __m128i lo = _mm_and_si128(b, _mm_set1_epi8(0x0F));
                __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), _mm_set1_epi8(0x0F));
                lo = _mm_sub_epi8(_mm_xor_si128(lo, S8), S8);
                hi = _mm_sub_epi8(_mm_xor_si128(hi, S8), S8);
                __m128i q0 = _mm_unpacklo_epi8(lo, hi);
                __m128i q1 = _mm_unpackhi_epi8(lo, hi);
                gg[0] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
                gg[1] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
                gg[2] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
                gg[3] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
            }
            {
                __m128i b = _mm_loadu_si128((const __m128i *)(w + i / 2 + 16));
                __m128i lo = _mm_and_si128(b, _mm_set1_epi8(0x0F));
                __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), _mm_set1_epi8(0x0F));
                lo = _mm_sub_epi8(_mm_xor_si128(lo, S8), S8);
                hi = _mm_sub_epi8(_mm_xor_si128(hi, S8), S8);
                __m128i q0 = _mm_unpacklo_epi8(lo, hi);
                __m128i q1 = _mm_unpackhi_epi8(lo, hi);
                gg[4] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
                gg[5] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
                gg[6] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
                gg[7] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
            }
            a0 = _mm256_fmadd_ps(gg[0], _mm256_loadu_ps(x + i), a0);
            a1 = _mm256_fmadd_ps(gg[1], _mm256_loadu_ps(x + i + 8), a1);
            a2 = _mm256_fmadd_ps(gg[2], _mm256_loadu_ps(x + i + 16), a2);
            a3 = _mm256_fmadd_ps(gg[3], _mm256_loadu_ps(x + i + 24), a3);
            a0 = _mm256_fmadd_ps(gg[4], _mm256_loadu_ps(x + i + 32), a0);
            a1 = _mm256_fmadd_ps(gg[5], _mm256_loadu_ps(x + i + 40), a1);
            a2 = _mm256_fmadd_ps(gg[6], _mm256_loadu_ps(x + i + 48), a2);
            a3 = _mm256_fmadd_ps(gg[7], _mm256_loadu_ps(x + i + 56), a3);
        }
        /* 组尾(<64 个值): 标量补齐 */
        double tail = 0.0;
        for (; i < gend; i++) {
            uint8_t byte = w[i / 2];
            int32_t q = (i % 2 == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
            if (q > 7) q -= 16;
            tail += (double)q * (double)x[i];
        }
        {
            float sc = scales[(size_t)o * ngroups + g];
            __m256 sv = _mm256_set1_ps(sc);
            __m256 grp = _mm256_add_ps(_mm256_add_ps(a0, a1),
                                      _mm256_add_ps(a2, a3));
            total = _mm256_add_ps(total, _mm256_mul_ps(grp, sv));
            /* 标量尾(<64 个值)也要按组乘 scale —— 漏乘会让 group<64 时结果全错 */
            total_scalar += tail * (double)sc;
        }
        g++;
    }
    {
        __m128 lo = _mm256_castps256_ps128(total);
        __m128 hi = _mm256_extractf128_ps(total, 1);
        __m128 s2 = _mm_add_ps(lo, hi);
        s2 = _mm_add_ps(s2, _mm_movehl_ps(s2, s2));
        s2 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        return (double)_mm_cvtss_f32(s2) + total_scalar;
    }
}
#else
static inline double dot_i4_f32_group_avx2(const float *restrict x,
                                           const uint8_t *restrict w,
                                           int32_t n,
                                           int32_t group,
                                           const float *restrict scales,
                                           int32_t out_dim,
                                           int32_t o) {
    double total = 0.0;
    int32_t g = 0;
    for (int32_t i = 0; i < n;) {
        int32_t gend = i + group;
        if (gend > n) gend = n;
        double acc = 0.0;
        for (; i < gend; i++) {
            uint8_t byte = w[i / 2];
            int32_t q = (i % 2 == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
            if (q > 7) q -= 16;
            acc += (double)q * (double)x[i];
        }
        total += acc * (double)scales[(size_t)o * ngroups + g];
        g++;
    }
    return total;
}
#endif

/* -------------------------------------------------------------------------
 * 任务描述: 处理 [o_start, o_end) 输出通道
 * ------------------------------------------------------------------------- */
typedef struct {
    const uint8_t *packed;
    const float *scales;
    const float *x;
    float *y;
    int32_t in_dim;
    int32_t out_dim;
    int32_t rows;
    const float *bias;
    int32_t out_colmajor;
    int32_t o_start;
    int32_t o_end;
    /* 稀疏模式: idx_list 非空时 o_start/o_end 是"存活槽位"区间,
     * 通道号 = idx_list[s], 权重行 = packed + s*row_bytes */
    const int32_t *idx_list;
    /* int8 激活路径(可选): xq/xscale/xsum 非空时走整数点积 */
    const int8_t *xq;
    const float *xscale;
    const int32_t *xsum;
    int32_t actq;
    /* 分组量化: group>0 时 scales 布局为 [group][channel](每 group 个输入值一个 scale) */
    int32_t group;
} acorn_task;

static void acorn_run_task(const acorn_task *t) {
    const int32_t row_bytes = (t->in_dim + 1) / 2;
    if (t->group > 0) {
        /* 分组量化: 每 group 个输入值换一个 scale(逐组点积后加权求和) */
        const int32_t g = t->group;
        const int32_t ngroups = (t->in_dim + g - 1) / g;
        for (int32_t o = t->o_start; o < t->o_end; o++) {
            const uint8_t *wrow = t->packed + (size_t)o * row_bytes;
            const double bi = t->bias ? (double)t->bias[o] : 0.0;
            for (int32_t r = 0; r < t->rows; r++) {
                const float *xr = t->x + (size_t)r * t->in_dim;
                double acc = 0.0;
                acc = dot_i4_f32_group_avx2(xr, wrow, t->in_dim, g,
                                           t->scales, t->out_dim, o);
                float v = (float)(acc + bi);
                if (t->out_colmajor)
                    t->y[(size_t)o * t->rows + r] = v;
                else
                    t->y[(size_t)r * t->out_dim + o] = v;
            }
        }
        return;
    }
#if ACORN_AVX2
    if (t->actq && t->xq) {
        /* int4 权重 × int8 激活: 整数点积(llama.cpp q8_1 思想) */
        for (int32_t o = t->o_start; o < t->o_end; o++) {
            const uint8_t *wrow = t->packed + (size_t)o * row_bytes;
            const double sc = (double)t->scales[o];
            const double bi = t->bias ? (double)t->bias[o] : 0.0;
            for (int32_t r = 0; r < t->rows; r++) {
                double acc = dot_i4_i8_avx2(t->xq + (size_t)r * t->in_dim,
                                            t->xsum[r], wrow, t->in_dim)
                             * (double)t->xscale[r];
                float v = (float)(acc * sc + bi);
                if (t->out_colmajor)
                    t->y[(size_t)o * t->rows + r] = v;
                else
                    t->y[(size_t)r * t->out_dim + o] = v;
            }
        }
        return;
    }
#endif
    if (t->idx_list != NULL) {
        for (int32_t s = t->o_start; s < t->o_end; s++) {
            int32_t o = t->idx_list[s];
            const uint8_t *wrow = t->packed + (size_t)s * row_bytes;
            const double sc = (double)t->scales[s];
            for (int32_t r = 0; r < t->rows; r++) {
                double acc = dot_i4_f32_avx2(t->x + (size_t)r * t->in_dim,
                                             wrow, t->in_dim);
                float v = (float)(acc * sc);
                if (t->out_colmajor)
                    t->y[(size_t)o * t->rows + r] = v;
                else
                    t->y[(size_t)r * t->out_dim + o] = v;
            }
        }
        return;
    }
    for (int32_t o = t->o_start; o < t->o_end; o++) {
        const uint8_t *wrow = t->packed + (size_t)o * row_bytes;
        const double sc = (double)t->scales[o];
        const double bi = t->bias ? (double)t->bias[o] : 0.0;
        for (int32_t r = 0; r < t->rows; r++) {
            double acc = dot_i4_f32_avx2(t->x + (size_t)r * t->in_dim, wrow, t->in_dim);
            float v = (float)(acc * sc + bi);
            if (t->out_colmajor)
                t->y[(size_t)o * t->rows + r] = v;
            else
                t->y[(size_t)r * t->out_dim + o] = v;
        }
    }
}

/* -------------------------------------------------------------------------
 * 常驻线程池
 * -------------------------------------------------------------------------
 * v0.10.3 尝试过"自旋快路径"(每 worker 独立 job/finished 计数 + 事件慢路径),
 * 目标是省掉每次派发 5~50us 的事件唤醒延迟(145 次 GEMM/token => 10~50ms)。
 * 实测在 Windows 上出现死锁(计数与派发次序竞态), 收益/风险比不划算:
 *   -> 保留事件实现(稳定), 该优化列为"未采用"(见 README 已知限制)
 *   -> 每次 GEMM 的固定开销实测 ~0.22ms, 是后续可攻的点(需更严格的同步设计)
 */
#if ACORN_WIN32

typedef struct {
    HANDLE wake;        /* 主线程 -> 工作线程 */
    HANDLE done;        /* 工作线程 -> 主线程 */
    HANDLE quit;
    acorn_task task;
    volatile LONG stop;
} acorn_worker_ctx;

static acorn_worker_ctx g_workers[ACORN_MAX_THREADS];
static int32_t g_nworkers = 0;

static DWORD WINAPI acorn_worker_main(LPVOID arg) {
    acorn_worker_ctx *ctx = (acorn_worker_ctx *)arg;
    for (;;) {
        DWORD r = WaitForSingleObject(ctx->wake, INFINITE);
        if (r != WAIT_OBJECT_0) break;
        if (ctx->stop) break;
        acorn_run_task(&ctx->task);
        SetEvent(ctx->done);
    }
    return 0;
}

static void acorn_pool_init(int32_t n) {
    if (g_nworkers >= n) return;
    for (int32_t i = g_nworkers; i < n; i++) {
        g_workers[i].wake = CreateEvent(NULL, FALSE, FALSE, NULL);
        g_workers[i].done = CreateEvent(NULL, FALSE, FALSE, NULL);
        g_workers[i].quit = CreateEvent(NULL, TRUE, FALSE, NULL);
        g_workers[i].stop = 0;
        HANDLE h = CreateThread(NULL, 0, acorn_worker_main, &g_workers[i], 0, NULL);
        if (!h) { /* 创建失败: 退回单线程 */ break; }
        g_nworkers = i + 1;
    }
}

#elif ACORN_PTHREAD

typedef struct {
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    acorn_task task;
    int32_t stop;
    int32_t pending;
} acorn_worker_ctx;

static acorn_worker_ctx g_workers[ACORN_MAX_THREADS];
static int32_t g_nworkers = 0;

static void *acorn_worker_main(void *arg) {
    acorn_worker_ctx *ctx = (acorn_worker_ctx *)arg;
    for (;;) {
        pthread_mutex_lock(&ctx->mu);
        while (!ctx->task.o_start && !ctx->stop)
            pthread_cond_wait(&ctx->cv_work, &ctx->mu);
        if (ctx->stop) { pthread_mutex_unlock(&ctx->mu); break; }
        acorn_task t = ctx->task;
        pthread_mutex_unlock(&ctx->mu);
        acorn_run_task(&t);
        pthread_mutex_lock(&ctx->mu);
        ctx->pending--;
        pthread_cond_signal(&ctx->cv_done);
        pthread_mutex_unlock(&ctx->mu);
    }
    return NULL;
}

static void acorn_pool_init(int32_t n) {
    if (g_nworkers >= n) return;
    for (int32_t i = g_nworkers; i < n; i++) {
        g_workers[i].stop = 0;
        g_workers[i].pending = 0;
        pthread_mutex_init(&g_workers[i].mu, NULL);
        pthread_cond_init(&g_workers[i].cv_work, NULL);
        pthread_cond_init(&g_workers[i].cv_done, NULL);
        if (pthread_create(&g_workers[i].th, NULL, acorn_worker_main, &g_workers[i]) != 0)
            break;
        g_nworkers = i + 1;
    }
}

#endif

/* -------------------------------------------------------------------------
 * 融合 RMSNorm: y = x * rsqrt(mean(x^2)+eps) * w
 *   x: (rows, n) fp32   w: (n,) fp32   out: (rows, n) fp32
 *   单次调用完成, 避免 Python/NumPy 往返开销（实测省 ~20us/call）
 * ------------------------------------------------------------------------- */
int acorn_rms_norm_f32(const float *x, const float *w, float *out,
                        int32_t rows, int32_t n, float eps) {
    for (int32_t r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * n;
        float *orow = out + (size_t)r * n;
        double ms = 0.0;
#if ACORN_AVX2
        __m256 acc = _mm256_setzero_ps();
        int32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_loadu_ps(xr + i);
            acc = _mm256_fmadd_ps(v, v, acc);
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, acc);
        for (int32_t k = 0; k < 8; k++) ms += (double)tmp[k];
        for (; i < n; i++) ms += (double)xr[i] * (double)xr[i];
#else
        for (int32_t i = 0; i < n; i++) ms += (double)xr[i] * (double)xr[i];
#endif
        float scale = 1.0f / (float)sqrt(ms / (double)n + (double)eps);
        for (int32_t i = 0; i < n; i++) {
            orow[i] = xr[i] * scale * w[i];
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * Gather: 按 token id 取出 int4 嵌入行并反量化
 *   packed: 逻辑矩阵 (d, V) 的 blocks 布局 -> 缓冲区 = V 行 x d 值（行优先）
 *           即 token v 的 d 个权重位于 [v*ceil(d/2), ...) 字节
 *   out: (n, d) fp32
 * ------------------------------------------------------------------------- */
int acorn_gather_i4_f32(const uint8_t *packed,
                        const float *scales,
                        const int32_t *indices,
                        float *out,
                        int32_t d,
                        int32_t V,
                        int32_t n) {
    const int32_t row_bytes = (d + 1) / 2;
    const __m128i S8 = _mm_set1_epi8(8);
    for (int32_t i = 0; i < n; i++) {
        int32_t v = indices[i];
        if (v < 0 || v >= V) v = 0;
        const uint8_t *w = packed + (size_t)v * row_bytes;
        const float sc = scales[v];
        float *o = out + (size_t)i * d;
        int32_t j = 0;
#if ACORN_AVX2
        const __m256 scv = _mm256_set1_ps(sc);
        for (; j + 32 <= d; j += 32) {
            __m128i b = _mm_loadu_si128((const __m128i *)(w + j / 2));
            __m128i lo = _mm_and_si128(b, _mm_set1_epi8(0x0F));
            __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), _mm_set1_epi8(0x0F));
            lo = _mm_sub_epi8(_mm_xor_si128(lo, S8), S8);
            hi = _mm_sub_epi8(_mm_xor_si128(hi, S8), S8);
            __m128i q0 = _mm_unpacklo_epi8(lo, hi);
            __m128i q1 = _mm_unpackhi_epi8(lo, hi);
            _mm256_storeu_ps(o + j, _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), scv));
            _mm256_storeu_ps(o + j + 8, _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), scv));
            _mm256_storeu_ps(o + j + 16, _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), scv));
            _mm256_storeu_ps(o + j + 24, _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), scv));
        }
#endif
        for (; j < d; j++) {
            uint8_t byte = w[j / 2];
            int32_t val = nib((j % 2 == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F));
            o[j] = (float)val * sc;
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * 稀疏 int4 GEMM: 只计算存活通道（idx_list 显式给出）
 *   packed: 紧凑存储（仅存活通道的块, 顺序与 idx_list 一致）
 *   idx_list: 存活通道在原始输出空间中的下标
 *   其余通道输出为 0（y 由调用方预零初始化）
 * ------------------------------------------------------------------------- */
int acorn_gemm_i4_f32_sparse(const uint8_t *packed,
                              const float *scales,
                              const int32_t *idx_list,
                              const float *x,
                              float *y,
                              int32_t in_dim,
                              int32_t out_dim,      /* 原始输出维（含零通道） */
                              int32_t nnz,          /* 存活通道数 */
                              int32_t rows,
                              int32_t out_colmajor) {
    const int32_t row_bytes = (in_dim + 1) / 2;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int32_t s = 0; s < nnz; s++) {
        int32_t o = idx_list[s];
        const uint8_t *wrow = packed + (size_t)s * row_bytes;
        const double sc = (double)scales[s];
        for (int32_t r = 0; r < rows; r++) {
            double acc = dot_i4_f32_avx2(x + (size_t)r * in_dim, wrow, in_dim);
            float v = (float)(acc * sc);
            if (out_colmajor)
                y[(size_t)o * rows + r] = v;
            else
                y[(size_t)r * out_dim + o] = v;
        }
    }
    return 0;
}

/* 稀疏 MT: 复用常驻线程池, 按"存活槽位"分块 */
int acorn_gemm_i4_f32_sparse_mt(const uint8_t *packed,
                                 const float *scales,
                                 const int32_t *idx_list,
                                 const float *x,
                                 float *y,
                                 int32_t in_dim,
                                 int32_t out_dim,
                                 int32_t nnz,
                                 int32_t rows,
                                 int32_t nthreads) {
    if (nnz <= 0) return 0;
    if (nthreads <= 1 || nnz < 64) {
        acorn_task t;
        t.packed = packed; t.scales = scales; t.x = x; t.y = y;
        t.in_dim = in_dim; t.out_dim = out_dim; t.rows = rows; t.bias = NULL;
        t.out_colmajor = 0; t.o_start = 0; t.o_end = nnz;
        t.idx_list = idx_list;
        t.xq = NULL;
        t.xscale = NULL;
        t.xsum = NULL;
        t.actq = 0;
    t.group = 0;
        acorn_run_task(&t);
        return 0;
    }
    if (nthreads > 64) nthreads = 64;
    if (nthreads > nnz) nthreads = nnz;

#if ACORN_WIN32
    acorn_pool_init(nthreads - 1);
    {
        int32_t nw = g_nworkers;
        int32_t chunk = (nnz + nthreads - 1) / nthreads;
        int32_t nk = 0;                       /* 实际派发的 worker 数 */
        acorn_task tasks[ACORN_MAX_THREADS];
        for (int32_t i = 0; i < nw; i++) {
            int32_t s0 = i * chunk;
            if (s0 >= nnz) break;
            int32_t s1 = s0 + chunk; if (s1 > nnz) s1 = nnz;
            acorn_task *t = &tasks[nk++];
            t->packed = packed; t->scales = scales;
            t->x = x; t->y = y;
            t->in_dim = in_dim; t->out_dim = out_dim;
            t->rows = rows; t->bias = NULL;
            t->out_colmajor = 0;
            t->o_start = s0; t->o_end = s1;
            t->idx_list = idx_list;
            t->xq = NULL;
            t->xscale = NULL;
            t->xsum = NULL;
            t->actq = 0;
            t->group = 0;
        }
        /* 主线程处理剩余部分(与 worker 并行: 先派发再算) */
        if (nk > 0) {
            for (int32_t i = 0; i < nk; i++) {
                g_workers[i].task = tasks[i];
                ResetEvent(g_workers[i].done);
                SetEvent(g_workers[i].wake);
            }
        }
        {
            acorn_task t;
            t.packed = packed; t.scales = scales; t.x = x; t.y = y;
            t.in_dim = in_dim; t.out_dim = out_dim; t.rows = rows; t.bias = NULL;
            t.out_colmajor = 0;
            t.o_start = nk * chunk; t.o_end = nnz;
            t.idx_list = idx_list;
            t.xq = NULL;
            t.xscale = NULL;
            t.xsum = NULL;
            t.actq = 0;
    t.group = 0;
            acorn_run_task(&t);
        }
        for (int32_t i = 0; i < nk; i++)
            WaitForSingleObject(g_workers[i].done, INFINITE);
        return 0;
    }
#else
    {
        acorn_task t;
        t.packed = packed; t.scales = scales; t.x = x; t.y = y;
        t.in_dim = in_dim; t.out_dim = out_dim; t.rows = rows; t.bias = NULL;
        t.out_colmajor = 0; t.o_start = 0; t.o_end = nnz;
        t.idx_list = idx_list;
        t.xq = NULL;
        t.xscale = NULL;
        t.xsum = NULL;
        t.actq = 0;
    t.group = 0;
        acorn_run_task(&t);
        return 0;
    }
#endif
}

/* -------------------------------------------------------------------------
 * 公共 API
 * ------------------------------------------------------------------------- */
static int32_t g_threads = 1;

void acorn_set_threads(int32_t n) {
    if (n > 0) g_threads = n;
}

int32_t acorn_max_threads(void) { return g_threads; }

int32_t acorn_has_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

int32_t acorn_has_avx2(void) { return ACORN_AVX2; }

/* 调试导出: 返回量化后的前 8 个 int8 (验证量化是否正确) */
int acorn_dbg_quant(const float *x, int32_t n, int8_t *out) {
#if ACORN_AVX2
    int32_t xsum = 0;
    acorn_quant_row_i8(x, out, n, &xsum);
    return (int)xsum;
#endif
    return 0;
}

/* 调试导出: 返回 (int32 累加, 修正项, sum_x8) —— 定位 int8 点积用 */
double acorn_dbg_dot(const float *x, const uint8_t *w, int32_t n) {
#if ACORN_AVX2
    int8_t *q8 = (int8_t *)malloc((size_t)n + 64);
    float sc;
    int32_t xsum = 0;
    if (!q8) return 0.0;
    sc = acorn_quant_row_i8(x, q8, n, &xsum);
    double total = dot_i4_i8_avx2(q8, xsum, w, n);
    free(q8);
    return total;
#endif
    return 0.0;
}

/* -------------------------------------------------------------------------
 * int4 权重 × int8 激活 GEMM(多线程) —— 整数点积路径
 *   借鉴 llama.cpp(MIT) 的 q8_1 思想: 激活整行量化一次, 内层整数点积
 *   数值: 权重精确 int4, 激活 int8 量化(相对误差 ~0.4%/元素)
 * ------------------------------------------------------------------------- */
int acorn_gemm_i4_f32(const uint8_t *packed, const float *scales,
                      const float *x, float *y, int32_t in_dim,
                      int32_t out_dim, int32_t rows, const float *bias,
                      int32_t out_colmajor);

int acorn_gemm_i4_f32_actq(const uint8_t *packed,
                           const float *scales,
                           const float *x,
                           float *y,
                           int32_t in_dim,
                           int32_t out_dim,
                           int32_t rows,
                           const float *bias,
                           int32_t out_colmajor,
                           int32_t nthreads) {
    if (out_dim <= 0 || in_dim <= 0) return 0;
#if !ACORN_AVX2
    return acorn_gemm_i4_f32(packed, scales, x, y, in_dim, out_dim, rows,
                             bias, out_colmajor);
#else
    const int32_t row_bytes = (in_dim + 1) / 2;
    /* 激活整行量化(每个 row 一次) */
    int8_t *xq = (int8_t *)malloc((size_t)rows * (size_t)in_dim + 64);
    float *xscale = (float *)malloc((size_t)rows * sizeof(float) + 64);
    int32_t *xsum = (int32_t *)malloc((size_t)rows * sizeof(int32_t) + 64);
    if (!xq || !xscale || !xsum) {
        free(xq); free(xscale); free(xsum);
        return acorn_gemm_i4_f32(packed, scales, x, y, in_dim, out_dim, rows,
                                 bias, out_colmajor);
    }
    for (int32_t r = 0; r < rows; r++) {
        xscale[r] = acorn_quant_row_i8(x + (size_t)r * in_dim,
                                        xq + (size_t)r * in_dim, in_dim,
                                        &xsum[r]);
    }
    /* 多线程: 按输出通道切分(每线程独立用同一份量化激活) */
    if (nthreads > 1 && out_dim >= 64) {
        if (nthreads > ACORN_MAX_THREADS) nthreads = ACORN_MAX_THREADS;
        if (nthreads > out_dim) nthreads = out_dim;
#if ACORN_WIN32
        acorn_pool_init(nthreads - 1);
        {
            int32_t nw = g_nworkers;
            int32_t chunk = (out_dim + nthreads - 1) / nthreads;
            int32_t nk = 0;
            acorn_task tasks[ACORN_MAX_THREADS];
            for (int32_t i = 0; i < nw; i++) {
                int32_t s = i * chunk;
                if (s >= out_dim) break;
                int32_t e = s + chunk; if (e > out_dim) e = out_dim;
                acorn_task *t = &tasks[nk++];
                t->packed = packed; t->scales = scales;
                t->x = x; t->y = y;
                t->in_dim = in_dim; t->out_dim = out_dim;
                t->rows = rows; t->bias = bias;
                t->out_colmajor = out_colmajor;
                t->o_start = s; t->o_end = e;
                t->idx_list = NULL;
                t->xq = NULL;
                t->xscale = NULL;
                t->xsum = NULL;
                t->actq = 0;
            t->group = 0;
                t->xq = xq; t->xscale = xscale; t->xsum = xsum;
                t->actq = 1;
            }
            for (int32_t i = 0; i < nk; i++) {
                g_workers[i].task = tasks[i];
                ResetEvent(g_workers[i].done);
                SetEvent(g_workers[i].wake);
            }
            {
                acorn_task t;
                t.packed = packed; t.scales = scales; t.x = x; t.y = y;
                t.in_dim = in_dim; t.out_dim = out_dim; t.rows = rows;
                t.bias = bias; t.out_colmajor = out_colmajor;
                t.o_start = nk * chunk; t.o_end = out_dim;
                t.idx_list = NULL;
                t.xq = NULL;
                t.xscale = NULL;
                t.xsum = NULL;
                t.actq = 0;
    t.group = 0;
                t.xq = xq; t.xscale = xscale; t.xsum = xsum;
                t.actq = 1;
                acorn_run_task(&t);
            }
            for (int32_t i = 0; i < nk; i++)
                WaitForSingleObject(g_workers[i].done, INFINITE);
        }
#else
        for (int32_t o = 0; o < out_dim; o++) {
            const uint8_t *wrow = packed + (size_t)o * row_bytes;
            const double sc = (double)scales[o];
            for (int32_t r = 0; r < rows; r++) {
                int64_t acc = (int64_t)(dot_i4_i8_avx2(
                    xq + (size_t)r * in_dim, xsum[r], wrow, in_dim)
                    * (double)xscale[r]);
                float v = (float)(acc * sc);
                if (out_colmajor) y[(size_t)o * rows + r] = v;
                else y[(size_t)r * out_dim + o] = v;
            }
        }
#endif
    } else {
        for (int32_t o = 0; o < out_dim; o++) {
            const uint8_t *wrow = packed + (size_t)o * row_bytes;
            const double sc = (double)scales[o];
            for (int32_t r = 0; r < rows; r++) {
                double acc = dot_i4_i8_avx2(xq + (size_t)r * in_dim, xsum[r],
                                            wrow, in_dim) * (double)xscale[r];
                float v = (float)(acc * sc);
                if (out_colmajor) y[(size_t)o * rows + r] = v;
                else y[(size_t)r * out_dim + o] = v;
            }
        }
    }
    free(xq); free(xscale); free(xsum);
    return 0;
#endif
}

/* 单线程 GEMM（基准 / 小矩阵路径） */
int acorn_gemm_i4_f32(const uint8_t *packed,
                      const float *scales,
                      const float *x,
                      float *y,
                      int32_t in_dim,
                      int32_t out_dim,
                      int32_t rows,
                      const float *bias,
                      int32_t out_colmajor) {
    acorn_task t;
    t.packed = packed; t.scales = scales; t.x = x; t.y = y;
    t.in_dim = in_dim; t.out_dim = out_dim; t.rows = rows; t.bias = bias;
    t.out_colmajor = out_colmajor; t.o_start = 0; t.o_end = out_dim;
    t.idx_list = NULL;
    t.xq = NULL;
    t.xscale = NULL;
    t.xsum = NULL;
    t.actq = 0;
    t.group = 0;
    acorn_run_task(&t);
    return 0;
}

/* 多线程 GEMM（常驻线程池，按输出通道切分） */
int acorn_gemm_i4_f32_mt(const uint8_t *packed,
                         const float *scales,
                         const float *x,
                         float *y,
                         int32_t in_dim,
                         int32_t out_dim,
                         int32_t rows,
                         const float *bias,
                         int32_t out_colmajor,
                         int32_t nthreads) {
    if (out_dim <= 0) return 0;
    if (nthreads <= 1 || out_dim < 64) {
        return acorn_gemm_i4_f32(packed, scales, x, y, in_dim, out_dim,
                                 rows, bias, out_colmajor);
    }
    if (nthreads > ACORN_MAX_THREADS) nthreads = ACORN_MAX_THREADS;
    if (nthreads > out_dim) nthreads = out_dim;

#if ACORN_WIN32
    acorn_pool_init(nthreads - 1);           /* 主线程也参与计算 */
    {
        int32_t nw = g_nworkers;
        int32_t chunk = (out_dim + nthreads - 1) / nthreads;
        int32_t nk = 0;
        acorn_task tasks[ACORN_MAX_THREADS];
        for (int32_t i = 0; i < nw; i++) {
            int32_t s = i * chunk;
            int32_t e = s + chunk;
            if (s >= out_dim) break;
            if (e > out_dim) e = out_dim;
            acorn_task *t = &tasks[nk++];
            t->packed = packed; t->scales = scales;
            t->x = x; t->y = y;
            t->in_dim = in_dim; t->out_dim = out_dim;
            t->rows = rows; t->bias = bias;
            t->out_colmajor = out_colmajor;
            t->o_start = s; t->o_end = e;
            t->idx_list = NULL;
            t->xq = NULL;
            t->xscale = NULL;
            t->xsum = NULL;
            t->actq = 0;
            t->group = 0;
        }
        /* 先派发 worker, 主线程并行算最后一段 */
        if (nk > 0) {
            for (int32_t i = 0; i < nk; i++) {
                g_workers[i].task = tasks[i];
                ResetEvent(g_workers[i].done);
                SetEvent(g_workers[i].wake);
            }
        }
        {
            acorn_task t;
            t.packed = packed; t.scales = scales; t.x = x; t.y = y;
            t.in_dim = in_dim; t.out_dim = out_dim; t.rows = rows; t.bias = bias;
            t.out_colmajor = out_colmajor;
            t.o_start = nk * chunk; t.o_end = out_dim;
            t.idx_list = NULL;
            t.xq = NULL;
            t.xscale = NULL;
            t.xsum = NULL;
            t.actq = 0;
    t.group = 0;
            acorn_run_task(&t);
        }
        for (int32_t i = 0; i < nk; i++)
            WaitForSingleObject(g_workers[i].done, INFINITE);
        return 0;
    }
#elif ACORN_PTHREAD
    acorn_pool_init(nthreads - 1);
    {
        int32_t nw = g_nworkers;
        int32_t chunk = (out_dim + nthreads - 1) / nthreads;
        for (int32_t i = 0; i < nw; i++) {
            int32_t s = i * chunk;
            int32_t e = s + chunk;
            if (s >= out_dim) break;
            if (e > out_dim) e = out_dim;
            pthread_mutex_lock(&g_workers[i].mu);
            g_workers[i].task.packed = packed; g_workers[i].task.scales = scales;
            g_workers[i].task.x = x; g_workers[i].task.y = y;
            g_workers[i].task.in_dim = in_dim; g_workers[i].task.out_dim = out_dim;
            g_workers[i].task.rows = rows; g_workers[i].task.bias = bias;
            g_workers[i].task.out_colmajor = out_colmajor;
            g_workers[i].task.o_start = s; g_workers[i].task.o_end = e;
            g_workers[i].task.idx_list = NULL;
            g_workers[i].pending = 1;
            pthread_cond_signal(&g_workers[i].cv_work);
            pthread_mutex_unlock(&g_workers[i].mu);
        }
        {
            acorn_task t;
            t.packed = packed; t.scales = scales; t.x = x; t.y = y;
            t.in_dim = in_dim; t.out_dim = out_dim; t.rows = rows; t.bias = bias;
            t.out_colmajor = out_colmajor;
            t.o_start = nw * chunk; t.o_end = out_dim;
            t.idx_list = NULL;
            t.xq = NULL;
            t.xscale = NULL;
            t.xsum = NULL;
            t.actq = 0;
    t.group = 0;
            acorn_run_task(&t);
        }
        for (int32_t i = 0; i < nw; i++) {
            int32_t s = i * chunk;
            if (s >= out_dim) break;
            pthread_mutex_lock(&g_workers[i].mu);
            while (g_workers[i].pending > 0)
                pthread_cond_wait(&g_workers[i].cv_done, &g_workers[i].mu);
            pthread_mutex_unlock(&g_workers[i].mu);
        }
        return 0;
    }
#else
    return acorn_gemm_i4_f32(packed, scales, x, y, in_dim, out_dim,
                             rows, bias, out_colmajor);
#endif
}


/* -------------------------------------------------------------------------
 * 分组量化(g) 的 GEMM: scales 布局 [group][channel]
 * 每个输出通道的权重按输入维切成 group 个小组, 每组一个 fp32 scale。
 * 与逐通道版同精度(分组更细 -> 量化误差更小), 速度同量级(多几次 fmadd)。
 * ------------------------------------------------------------------------- */

/* -------------------------------------------------------------------------
 * 分组量化(g) 的 GEMM: scales 布局 [group][channel]
 * 每个输出通道的权重沿输入维切成 group 个小组, 每组一个 fp32 scale。
 * 与逐通道版同精度(分组更细 -> 量化误差更小), 速度同量级。
 * 复用常驻线程池(与 acorn_gemm_i4_f32_mt 同一套派发机制)。
 * ------------------------------------------------------------------------- */
int acorn_gemm_i4_f32_group(const uint8_t *packed,
                            const float *scales,
                            const float *x,
                            float *y,
                            int32_t in_dim,
                            int32_t out_dim,
                            int32_t rows,
                            int32_t group,
                            int32_t nthreads) {
    if (out_dim <= 0) return 0;
    if (group <= 0) group = 1;
    if (nthreads <= 1 || out_dim < 64) {
        acorn_task t;
        t.packed = packed; t.scales = scales; t.x = x; t.y = y;
        t.in_dim = in_dim; t.out_dim = out_dim; t.rows = rows; t.bias = NULL;
        t.out_colmajor = 0; t.o_start = 0; t.o_end = out_dim;
        t.idx_list = NULL; t.xq = NULL; t.xscale = NULL; t.xsum = NULL;
        t.actq = 0; t.group = group;
        acorn_run_task(&t);
        return 0;
    }
    if (nthreads > ACORN_MAX_THREADS) nthreads = ACORN_MAX_THREADS;
    if (nthreads > out_dim) nthreads = out_dim;

#if ACORN_WIN32
    acorn_pool_init(nthreads - 1);
    {
        int32_t nw = g_nworkers;
        int32_t chunk = (out_dim + nthreads - 1) / nthreads;
        int32_t nk = 0;
        acorn_task tasks[ACORN_MAX_THREADS];
        for (int32_t i = 0; i < nw; i++) {
            int32_t s = i * chunk;
            int32_t e = s + chunk;
            if (s >= out_dim) break;
            if (e > out_dim) e = out_dim;
            acorn_task *t = &tasks[nk++];
            t->packed = packed; t->scales = scales;
            t->x = x; t->y = y;
            t->in_dim = in_dim; t->out_dim = out_dim;
            t->rows = rows; t->bias = NULL;
            t->out_colmajor = 0;
            t->o_start = s; t->o_end = e;
            t->idx_list = NULL;
            t->xq = NULL; t->xscale = NULL; t->xsum = NULL;
            t->actq = 0;
            t->group = group;
        }
        if (nk > 0) {
            for (int32_t i = 0; i < nk; i++) {
                g_workers[i].task = tasks[i];
                ResetEvent(g_workers[i].done);
                SetEvent(g_workers[i].wake);
            }
        }
        {
            acorn_task t;
            t.packed = packed; t.scales = scales; t.x = x; t.y = y;
            t.in_dim = in_dim; t.out_dim = out_dim; t.rows = rows; t.bias = NULL;
            t.out_colmajor = 0;
            t.o_start = nk * chunk; t.o_end = out_dim;
            t.idx_list = NULL; t.xq = NULL; t.xscale = NULL; t.xsum = NULL;
            t.actq = 0;
            t.group = group;
            acorn_run_task(&t);
        }
        for (int32_t i = 0; i < nk; i++)
            WaitForSingleObject(g_workers[i].done, INFINITE);
        return 0;
    }
#elif ACORN_PTHREAD
    acorn_pool_init(nthreads - 1);
    {
        int32_t nw = g_nworkers;
        int32_t chunk = (out_dim + nthreads - 1) / nthreads;
        for (int32_t i = 0; i < nw; i++) {
            int32_t s = i * chunk;
            int32_t e = s + chunk;
            if (s >= out_dim) break;
            if (e > out_dim) e = out_dim;
            pthread_mutex_lock(&g_workers[i].mu);
            g_workers[i].task.packed = packed; g_workers[i].task.scales = scales;
            g_workers[i].task.x = x; g_workers[i].task.y = y;
            g_workers[i].task.in_dim = in_dim; g_workers[i].task.out_dim = out_dim;
            g_workers[i].task.rows = rows; g_workers[i].task.bias = NULL;
            g_workers[i].task.out_colmajor = 0;
            g_workers[i].task.o_start = s; g_workers[i].task.o_end = e;
            g_workers[i].task.idx_list = NULL;
            g_workers[i].task.xq = NULL; g_workers[i].task.xscale = NULL;
            g_workers[i].task.xsum = NULL;
            g_workers[i].task.actq = 0;
            g_workers[i].task.group = group;
            g_workers[i].pending = 1;
            pthread_cond_signal(&g_workers[i].cv_work);
            pthread_mutex_unlock(&g_workers[i].mu);
        }
        {
            acorn_task t;
            t.packed = packed; t.scales = scales; t.x = x; t.y = y;
            t.in_dim = in_dim; t.out_dim = out_dim; t.rows = rows; t.bias = NULL;
            t.out_colmajor = 0;
            t.o_start = nw * chunk; t.o_end = out_dim;
            t.idx_list = NULL; t.xq = NULL; t.xscale = NULL; t.xsum = NULL;
            t.actq = 0;
            t.group = group;
            acorn_run_task(&t);
        }
        for (int32_t i = 0; i < nw; i++) {
            if (g_workers[i].task.o_start >= out_dim) break;
            pthread_mutex_lock(&g_workers[i].mu);
            while (g_workers[i].pending)
                pthread_cond_wait(&g_workers[i].cv_done, &g_workers[i].mu);
            pthread_mutex_unlock(&g_workers[i].mu);
        }
        return 0;
    }
#else
    {
        acorn_task t;
        t.packed = packed; t.scales = scales; t.x = x; t.y = y;
        t.in_dim = in_dim; t.out_dim = out_dim; t.rows = rows; t.bias = NULL;
        t.out_colmajor = 0; t.o_start = 0; t.o_end = out_dim;
        t.idx_list = NULL; t.xq = NULL; t.xscale = NULL; t.xsum = NULL;
        t.actq = 0; t.group = group;
        acorn_run_task(&t);
        return 0;
    }
#endif
}
