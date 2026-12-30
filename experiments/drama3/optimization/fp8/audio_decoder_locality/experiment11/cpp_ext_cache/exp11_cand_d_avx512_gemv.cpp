
#include <immintrin.h>
#include <omp.h>
#include <cstdint>
#include <cstring>

static inline __m512 bf16x16_to_fp32(const uint16_t* p) {
    __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    __m512i i = _mm512_cvtepu16_epi32(u);
    return _mm512_castsi512_ps(_mm512_slli_epi32(i, 16));
}

static inline uint16_t fp32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t abs_u = u & 0x7FFFFFFFU;
    if (abs_u > 0x7F800000U) {
        return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    uint32_t rounding_bias = 0x00007FFFU + ((u >> 16) & 1U);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

extern "C" void bf16_gemv_avx512_c(
    const uint16_t* xp,
    const uint16_t* wp,
    uint16_t* yp,
    int64_t K,
    int64_t N
) {
    alignas(64) float xf[8192];
    for (int64_t k = 0; k < K; k += 16) {
        _mm512_storeu_ps(xf + k, bf16x16_to_fp32(xp + k));
    }

    #pragma omp parallel for schedule(static)
    for (int64_t n4 = 0; n4 < N; n4 += 4) {
        const uint16_t* r0 = wp + (n4 + 0) * K;
        const uint16_t* r1 = wp + (n4 + 1) * K;
        const uint16_t* r2 = wp + (n4 + 2) * K;
        const uint16_t* r3 = wp + (n4 + 3) * K;
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();
        for (int64_t k = 0; k < K; k += 16) {
            __m512 xv = _mm512_loadu_ps(xf + k);
            a0 = _mm512_fmadd_ps(xv, bf16x16_to_fp32(r0 + k), a0);
            a1 = _mm512_fmadd_ps(xv, bf16x16_to_fp32(r1 + k), a1);
            a2 = _mm512_fmadd_ps(xv, bf16x16_to_fp32(r2 + k), a2);
            a3 = _mm512_fmadd_ps(xv, bf16x16_to_fp32(r3 + k), a3);
        }
        yp[n4 + 0] = fp32_to_bf16_rne(_mm512_reduce_add_ps(a0));
        yp[n4 + 1] = fp32_to_bf16_rne(_mm512_reduce_add_ps(a1));
        yp[n4 + 2] = fp32_to_bf16_rne(_mm512_reduce_add_ps(a2));
        yp[n4 + 3] = fp32_to_bf16_rne(_mm512_reduce_add_ps(a3));
    }
}
