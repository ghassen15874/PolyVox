#include <torch/extension.h>

#include <torch/extension.h>
#include <immintrin.h>
#include <omp.h>

static inline __m512 bf16x16_to_fp32(const uint16_t* p) {
    __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    __m512i i = _mm512_cvtepu16_epi32(u);
    return _mm512_castsi512_ps(_mm512_slli_epi32(i, 16));
}

torch::Tensor bf16_gemv_avx512(torch::Tensor x, torch::Tensor w) {
    TORCH_CHECK(x.dim() == 2 && x.size(0) == 1 && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(w.dim() == 2 && w.is_contiguous() && w.scalar_type() == torch::kBFloat16);
    const int64_t K = x.size(1);
    const int64_t N = w.size(0);
    TORCH_CHECK(w.size(1) == K && (K % 16 == 0) && (N % 4 == 0) && K <= 8192);

    auto y = torch::empty({1, N}, x.options());
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x.data_ptr<c10::BFloat16>());
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(w.data_ptr<c10::BFloat16>());
    c10::BFloat16* yp = y.data_ptr<c10::BFloat16>();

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
        yp[n4 + 0] = c10::BFloat16(_mm512_reduce_add_ps(a0));
        yp[n4 + 1] = c10::BFloat16(_mm512_reduce_add_ps(a1));
        yp[n4 + 2] = c10::BFloat16(_mm512_reduce_add_ps(a2));
        yp[n4 + 3] = c10::BFloat16(_mm512_reduce_add_ps(a3));
    }
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("bf16_gemv_avx512", torch::wrap_pybind_function(bf16_gemv_avx512), "bf16_gemv_avx512");
}