#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/llama-mxfp4-upstream}"
mkdir -p "$ROOT"
cd "$ROOT"
if [[ ! -d upstream/.git ]]; then git clone https://github.com/ggml-org/llama.cpp.git upstream; fi
cd upstream
BASE=$(git rev-parse HEAD)
git diff --quiet && git diff --cached --quiet || { echo "Existing source modifications; use a fresh directory"; exit 1; }
git show -s --format=%H > "$ROOT/base.txt"
cmake -S . -B "$ROOT/base-build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build "$ROOT/base-build" -j "${JOBS:-8}" --target test-quantize-fns
"$ROOT/base-build/bin/test-quantize-fns" | tee "$ROOT/base-test.log"
git worktree add --detach "$ROOT/patched" "$BASE"
cd "$ROOT/patched"
python3 - <<'PY'
from pathlib import Path
p=Path("ggml/src/ggml-quants.c")
s=p.read_text()
needle="void dequantize_row_mxfp4("
assert s.count(needle)==1
pos=s.index(needle)
helper="""#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
__attribute__((target("avx2")))
static inline void mxfp4_store8_avx2(__m128i q, __m256 d, float *y) {
    _mm256_storeu_ps(y, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), d));
}
__attribute__((target("avx2")))
static void dequantize_row_mxfp4_avx2(const block_mxfp4 *x, float *y, int64_t k) {
    const __m128i lut = _mm_loadu_si128((const __m128i *) kvalues_mxfp4);
    const __m128i mask = _mm_set1_epi8(15);
    for (int64_t i = 0; i < k / QK_MXFP4; ++i) {
        const __m128i p = _mm_loadu_si128((const __m128i *) x[i].qs);
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(p, mask));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(p, 4), mask));
        const __m256 d = _mm256_set1_ps(GGML_E8M0_TO_FP32_HALF(x[i].e));
        float *out = y + i * QK_MXFP4;
        mxfp4_store8_avx2(lo, d, out);
        mxfp4_store8_avx2(_mm_srli_si128(lo, 8), d, out + 8);
        mxfp4_store8_avx2(hi, d, out + 16);
        mxfp4_store8_avx2(_mm_srli_si128(hi, 8), d, out + 24);
    }
}
#endif

"""
s=s[:pos]+helper+s[pos:]
pos=s.index(needle)
anchor="assert(k % qk == 0);"
i=s.index(anchor,pos)+len(anchor)
s=s[:i]+"""
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    if (__builtin_cpu_supports("avx2")) {
        dequantize_row_mxfp4_avx2(x, y, k);
        return;
    }
#endif
"""+s[i:]
p.write_text(s)
PY
git diff > "$ROOT/mxfp4-avx2.patch"
cmake -S . -B "$ROOT/patched-build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build "$ROOT/patched-build" -j "${JOBS:-8}" --target test-quantize-fns
"$ROOT/patched-build/bin/test-quantize-fns" | tee "$ROOT/patched-test.log"
# Compare exported functions directly, on identical packed input.
python3 - "$ROOT" <<'PY'
import ctypes as C, pathlib, sys, random, time, statistics
root=pathlib.Path(sys.argv[1])
libs=[]
for name in ("base-build","patched-build"):
    p=next(iter((root/name).rglob("libggml-base.so")),None)
    if p is None: raise SystemExit("Shared libggml-base.so not found")
    lib=C.CDLL(str(p)); f=lib.dequantize_row_mxfp4
    f.argtypes=[C.c_void_p,C.c_void_p,C.c_int64]; f.restype=None
    libs.append((lib,f))
a,b=[x[1] for x in libs]
rng=random.Random(42)
def check(raw):
    n=len(raw)//17*32
    x=C.create_string_buffer(raw); y=(C.c_float*n)(); z=(C.c_float*n)()
    a(x,y,n); b(x,z,n)
    assert bytes(y)==bytes(z), "Bitwise mismatch"
# Exhaustive scale and packed-byte combinations, plus randomized blocks.
check(b"".join(bytes([e])+bytes([q])*16 for e in range(256) for q in range(256)))
check(rng.randbytes(17*8192))
print("BITWISE PASS",flush=True)
for blocks in (256,32768,1048576):
    n=blocks*32; raw=bytearray(rng.randbytes(17*blocks))
    for j in range(0,len(raw),17): raw[j]=127
    x=C.create_string_buffer(bytes(raw)); y=(C.c_float*n)()
    reps=max(1,1048576//blocks)
    times=[[],[]]
    for f in (a,b): f(x,y,n)
    for trial in range(7):
        for i in ([0,1] if trial%2==0 else [1,0]):
            f=(a,b)[i]; t=time.perf_counter()
            for _ in range(reps): f(x,y,n)
            times[i].append((time.perf_counter()-t)/reps)
    t0,t1=map(statistics.median,times)
    print(f"blocks={blocks} baseline={t0*1000:.6f}ms optimized={t1*1000:.6f}ms speedup={t0/t1:.3f}x",flush=True)
PY
echo "Patch: $ROOT/mxfp4-avx2.patch"
