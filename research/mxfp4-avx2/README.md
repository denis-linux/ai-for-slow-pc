# MXFP4 AVX2 experiment

Target: LL4nc33/llama-tq, turboquant commit 753953406. Intel Xeon E5-2697 v4 (Broadwell).
CPU profiling during GPT-OSS-20B LoRA: dequantize_row_mxfp4 accounted for 48.81% of sampled cycles.
Single-core microbenchmark against original shared library: 3.275x small working set, 2.097x at 4.53 MiB, 1.466x at 145 MiB. All bitwise comparison tests passed (256 scale bytes and 256 packed byte patterns, plus random arrays). End-to-end training speedup not yet measured.

## Integration

In ggml/src/ggml-quants.c add the following helper before dequantize_row_mxfp4:

```c
#if defined(__AVX2__)
#include <immintrin.h>
static inline void mxfp4_store8(__m128i q, __m256 d, float *y) {
    _mm256_storeu_ps(y, _mm256_mul_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), d));
}
#endif
```

Inside dequantize_row_mxfp4, after the assertion, insert this fast path, retaining the original scalar fallback:

```c
#if defined(__AVX2__)
    const __m128i lut = _mm_loadu_si128((const __m128i *) kvalues_mxfp4);
    const __m128i mask = _mm_set1_epi8(15);
    for (int64_t i = 0; i < k / QK_MXFP4; ++i) {
        const __m128i p = _mm_loadu_si128((const __m128i *) x[i].qs);
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(p, mask));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(p, 4), mask));
        const __m256 d = _mm256_set1_ps(GGML_E8M0_TO_FP32_HALF(x[i].e));
        float *out = y + i * QK_MXFP4;
        mxfp4_store8(lo, d, out);
        mxfp4_store8(_mm_srli_si128(lo, 8), d, out + 8);
        mxfp4_store8(hi, d, out + 16);
        mxfp4_store8(_mm_srli_si128(hi, 8), d, out + 24);
    }
    return;
#endif
```

Compile the translation unit for AVX2 (e.g. -march=broadwell for a dedicated local build). Do not enable AVX2 globally for portable binaries; upstream integration should use appropriate CPU dispatch. Integrated build and training validation remain pending.
