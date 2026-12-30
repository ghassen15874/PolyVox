// Experiment 13 read-only hardware memory-bandwidth probe (C++ / OpenMP / AVX-512F).
// Measures pure DRAM read-only bandwidth (zero stores) vs read+write copy bandwidth,
// and streams over arbitrary scattered weight buffers (e.g., all 87 BF16 linear weights).

#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>

extern "C" {

double bench_avx512_readonly_contig(const uint8_t* ptr, size_t nbytes, int threads, int iters) {
    omp_set_num_threads(threads);
    const size_t nvecs = nbytes / 64;
    volatile uint64_t sink = 0;

    // Warm one pass first? Caller decides warmup vs cold.
    double t0 = omp_get_wtime();
    for (int it = 0; it < iters; ++it) {
        uint64_t total_acc = 0;
        #pragma omp parallel reduction(+:total_acc)
        {
            int tid = omp_get_thread_num();
            int nthr = omp_get_num_threads();
            size_t start = (nvecs * (size_t)tid) / (size_t)nthr;
            size_t end = (nvecs * (size_t)(tid + 1)) / (size_t)nthr;
            const __m512i* p = reinterpret_cast<const __m512i*>(ptr) + start;
            size_t count = end - start;

            __m512i a0 = _mm512_setzero_si512();
            __m512i a1 = _mm512_setzero_si512();
            __m512i a2 = _mm512_setzero_si512();
            __m512i a3 = _mm512_setzero_si512();
            __m512i a4 = _mm512_setzero_si512();
            __m512i a5 = _mm512_setzero_si512();
            __m512i a6 = _mm512_setzero_si512();
            __m512i a7 = _mm512_setzero_si512();

            size_t i = 0;
            for (; i + 8 <= count; i += 8) {
                a0 = _mm512_add_epi64(a0, _mm512_loadu_si512(p + i + 0));
                a1 = _mm512_add_epi64(a1, _mm512_loadu_si512(p + i + 1));
                a2 = _mm512_add_epi64(a2, _mm512_loadu_si512(p + i + 2));
                a3 = _mm512_add_epi64(a3, _mm512_loadu_si512(p + i + 3));
                a4 = _mm512_add_epi64(a4, _mm512_loadu_si512(p + i + 4));
                a5 = _mm512_add_epi64(a5, _mm512_loadu_si512(p + i + 5));
                a6 = _mm512_add_epi64(a6, _mm512_loadu_si512(p + i + 6));
                a7 = _mm512_add_epi64(a7, _mm512_loadu_si512(p + i + 7));
            }
            for (; i < count; ++i) {
                a0 = _mm512_add_epi64(a0, _mm512_loadu_si512(p + i));
            }
            __m512i s0 = _mm512_add_epi64(_mm512_add_epi64(a0, a1), _mm512_add_epi64(a2, a3));
            __m512i s1 = _mm512_add_epi64(_mm512_add_epi64(a4, a5), _mm512_add_epi64(a6, a7));
            __m512i s = _mm512_add_epi64(s0, s1);
            alignas(64) uint64_t tmp[8];
            _mm512_store_si512(tmp, s);
            uint64_t local_sum = 0;
            for (int k = 0; k < 8; ++k) local_sum += tmp[k];
            total_acc += local_sum;
        }
        sink ^= total_acc;
    }
    double t1 = omp_get_wtime();
    (void)sink;
    return t1 - t0;
}

double bench_avx512_readonly_chunks(const uint64_t* ptrs, const uint64_t* sizes, int nchunks, int threads, int iters) {
    omp_set_num_threads(threads);
    volatile uint64_t sink = 0;

    double t0 = omp_get_wtime();
    for (int it = 0; it < iters; ++it) {
        uint64_t total_acc = 0;
        for (int c = 0; c < nchunks; ++c) {
            const uint8_t* ptr = reinterpret_cast<const uint8_t*>(ptrs[c]);
            size_t nvecs = (size_t)(sizes[c] / 64);
            #pragma omp parallel reduction(+:total_acc)
            {
                int tid = omp_get_thread_num();
                int nthr = omp_get_num_threads();
                size_t start = (nvecs * (size_t)tid) / (size_t)nthr;
                size_t end = (nvecs * (size_t)(tid + 1)) / (size_t)nthr;
                const __m512i* p = reinterpret_cast<const __m512i*>(ptr) + start;
                size_t count = end - start;

                __m512i a0 = _mm512_setzero_si512();
                __m512i a1 = _mm512_setzero_si512();
                __m512i a2 = _mm512_setzero_si512();
                __m512i a3 = _mm512_setzero_si512();
                __m512i a4 = _mm512_setzero_si512();
                __m512i a5 = _mm512_setzero_si512();
                __m512i a6 = _mm512_setzero_si512();
                __m512i a7 = _mm512_setzero_si512();

                size_t i = 0;
                for (; i + 8 <= count; i += 8) {
                    a0 = _mm512_add_epi64(a0, _mm512_loadu_si512(p + i + 0));
                    a1 = _mm512_add_epi64(a1, _mm512_loadu_si512(p + i + 1));
                    a2 = _mm512_add_epi64(a2, _mm512_loadu_si512(p + i + 2));
                    a3 = _mm512_add_epi64(a3, _mm512_loadu_si512(p + i + 3));
                    a4 = _mm512_add_epi64(a4, _mm512_loadu_si512(p + i + 4));
                    a5 = _mm512_add_epi64(a5, _mm512_loadu_si512(p + i + 5));
                    a6 = _mm512_add_epi64(a6, _mm512_loadu_si512(p + i + 6));
                    a7 = _mm512_add_epi64(a7, _mm512_loadu_si512(p + i + 7));
                }
                for (; i < count; ++i) {
                    a0 = _mm512_add_epi64(a0, _mm512_loadu_si512(p + i));
                }
                __m512i s0 = _mm512_add_epi64(_mm512_add_epi64(a0, a1), _mm512_add_epi64(a2, a3));
                __m512i s1 = _mm512_add_epi64(_mm512_add_epi64(a4, a5), _mm512_add_epi64(a6, a7));
                __m512i s = _mm512_add_epi64(s0, s1);
                alignas(64) uint64_t tmp[8];
                _mm512_store_si512(tmp, s);
                uint64_t local_sum = 0;
                for (int k = 0; k < 8; ++k) local_sum += tmp[k];
                total_acc += local_sum;
            }
        }
        sink ^= total_acc;
    }
    double t1 = omp_get_wtime();
    (void)sink;
    return t1 - t0;
}

double bench_avx512_copy_contig(uint8_t* dst, const uint8_t* src, size_t nbytes, int threads, int iters) {
    omp_set_num_threads(threads);
    const size_t nvecs = nbytes / 64;
    double t0 = omp_get_wtime();
    for (int it = 0; it < iters; ++it) {
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            int nthr = omp_get_num_threads();
            size_t start = (nvecs * (size_t)tid) / (size_t)nthr;
            size_t end = (nvecs * (size_t)(tid + 1)) / (size_t)nthr;
            const __m512i* sp = reinterpret_cast<const __m512i*>(src) + start;
            __m512i* dp = reinterpret_cast<__m512i*>(dst) + start;
            size_t count = end - start;
            for (size_t i = 0; i < count; ++i) {
                __m512i v = _mm512_loadu_si512(sp + i);
                _mm512_storeu_si512(dp + i, v);
            }
        }
    }
    double t1 = omp_get_wtime();
    return t1 - t0;
}

double bench_avx512_stream_copy_contig(uint8_t* dst, const uint8_t* src, size_t nbytes, int threads, int iters) {
    omp_set_num_threads(threads);
    const size_t nvecs = nbytes / 64;
    double t0 = omp_get_wtime();
    for (int it = 0; it < iters; ++it) {
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            int nthr = omp_get_num_threads();
            size_t start = (nvecs * (size_t)tid) / (size_t)nthr;
            size_t end = (nvecs * (size_t)(tid + 1)) / (size_t)nthr;
            const __m512i* sp = reinterpret_cast<const __m512i*>(src) + start;
            __m512i* dp = reinterpret_cast<__m512i*>(dst) + start;
            size_t count = end - start;
            // Align dp up to 64B if caller passed 64B-aligned pointer
            for (size_t i = 0; i < count; ++i) {
                __m512i v = _mm512_loadu_si512(sp + i);
                _mm512_stream_si512(dp + i, v);
            }
        }
        _mm_sfence();
    }
    double t1 = omp_get_wtime();
    return t1 - t0;
}

}  // extern "C"
