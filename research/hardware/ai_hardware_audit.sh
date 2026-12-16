#!/usr/bin/env bash
set -euo pipefail
host="${1:?user@host required}"
dest="${2:-$HOME/Downloads}"
mkdir -p "$dest"
report="$dest/ai_hardware_audit_$(date +%F_%H-%M-%S).txt"
ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 "$host" 'bash -s' <<'REMOTE' 2>&1 | tee "$report"
export LC_ALL=C
section(){ printf '\n===== %s =====\n' "$*"; }
run(){ printf '$ '; printf '%q ' "$@"; printf '\n'; "$@"; printf '[exit=%s]\n' "$?"; }
section CPU
run lscpu
run lscpu -C
for leaf in 0 1 4 7 0xd 0xb; do run cpuid -1 -r -l "$leaf" -s 0; done
run cpuid -1 -r -l 7 -s 1
run cpuid -1 -r -l 0xb -s 1
run cat /proc/cmdline
run bash -c 'grep -m1 "^flags" /proc/cpuinfo'
run bash -c 'ls /sys/fs/resctrl/info /sys/bus/event_source/devices'
run bash -c 'grep -H . /sys/devices/system/cpu/intel_pstate/{status,no_turbo,max_perf_pct} 2>/dev/null'
run bash -c 'ldconfig -p | grep -Ei "blas|dnnl|cublas|cusparse|cudnn|nvoptix"'
section GPU
run nvidia-smi -L
run nvidia-smi -q
run nvidia-smi --query-gpu=name,pci.device_id,pci.sub_device_id,compute_cap,memory.total,clocks.max.sm,clocks.max.memory --format=csv
run bash -c 'lspci -nn | grep -i nvidia'
run nvcc --version
run bash -c 'ls /dev/nvidia*'
section CUDA_DRIVER_ATTRIBUTES
run python3 - <<'PY'
import ctypes as c
try:
 d=c.CDLL('libcuda.so.1')
 if d.cuInit(0): raise RuntimeError('cuInit failed')
 n=c.c_int(); d.cuDeviceGetCount(c.byref(n))
 attrs={16:'SM count',10:'warp size',13:'clock kHz',36:'memory clock kHz',37:'memory bus bits',38:'L2 bytes',39:'max threads/SM',40:'async engines',75:'CC major',76:'CC minor',81:'shared memory/SM',82:'registers/SM',83:'managed memory',89:'concurrent managed access',95:'cooperative launch',115:'memory pools supported'}
 for i in range(n.value):
  dev=c.c_int(); d.cuDeviceGet(c.byref(dev),i)
  print('GPU',i)
  for a,name in attrs.items():
   v=c.c_int(); rc=d.cuDeviceGetAttribute(c.byref(v),a,dev)
   print(name, v.value if rc==0 else 'unavailable rc='+str(rc))
except Exception as e: print('CUDA probe failed:',e)
PY
section CPU_FUNCTIONAL_BENCH
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if command -v gcc >/dev/null; then
cat > "$tmp/probe.c" <<'C'
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(void){
 const int n=10000000; double t; uint64_t x=1234567, sum=0;
 __builtin_cpu_init();
 if(__builtin_cpu_supports("bmi2")){
 t=now();for(int i=0;i<n;i++){x=_pext_u64(x+0x123456789ULL,0x5555555555555555ULL);sum+=x;}
 printf("BMI2 PEXT dependency chain: %.3f ns/op checksum %llu\n",(now()-t)*1e9/n,(unsigned long long)sum);}
 if(__builtin_cpu_supports("popcnt")){
 t=now();for(int i=0;i<n;i++){x=x*6364136223846793005ULL+1;sum+=_mm_popcnt_u64(x);}
 printf("POPCNT with input generation: %.3f ns/op checksum %llu\n",(now()-t)*1e9/n,(unsigned long long)sum);}
 if(__builtin_cpu_supports("fma") && __builtin_cpu_supports("avx2")){
 __m256 a=_mm256_set1_ps(1),b=_mm256_set1_ps(2),c=_mm256_set1_ps(3),d=_mm256_set1_ps(4),k=_mm256_set1_ps(0.99999f),q=_mm256_set1_ps(0.001f);
 t=now();for(int i=0;i<n;i++){a=_mm256_fmadd_ps(a,k,q);b=_mm256_fmadd_ps(b,k,q);c=_mm256_fmadd_ps(c,k,q);d=_mm256_fmadd_ps(d,k,q);}
 double dt=now()-t;float out[8];_mm256_storeu_ps(out,_mm256_add_ps(_mm256_add_ps(a,b),_mm256_add_ps(c,d)));
 printf("AVX2 FMA 4 independent chains: %.2f GFLOP/s checksum %f\n",64.0*n/dt/1e9,out[0]);}
 if(__builtin_cpu_supports("f16c")){unsigned short h=_cvtss_sh(1.25f,0);printf("F16C roundtrip: %f\n",_cvtsh_ss(h));}
 return 0;}
C
run gcc -O3 -march=broadwell "$tmp/probe.c" -o "$tmp/probe"
if [ -x "$tmp/probe" ]; then run taskset -c 0 "$tmp/probe"; fi
fi
section GPU_GEMM
run python3 - <<'PY'
try:
 import torch,time
 if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
 print('torch',torch.__version__, 'device',torch.cuda.get_device_properties(0))
 free,total=torch.cuda.mem_get_info()
 print('free bytes',free)
 if free<512*1024**2: raise RuntimeError('insufficient free VRAM; stop local LLM and rerun')
 for name,dtype,tf32 in [('FP32',torch.float32,False),('TF32',torch.float32,True),('FP16',torch.float16,False),('BF16',torch.bfloat16,False)]:
  try:
   torch.backends.cuda.matmul.allow_tf32=tf32
   n=2048
   a=torch.randn((n,n),device='cuda',dtype=dtype); b=torch.randn_like(a)
   ref=a[:32].double()@b[:,:32].double()
   for _ in range(5): z=a@b
   torch.cuda.synchronize(); t=time.perf_counter()
   for _ in range(30): z=a@b
   torch.cuda.synchronize(); dt=(time.perf_counter()-t)/30
   err=(z[:32,:32].double()-ref).norm()/ref.norm()
   print(name,'TFLOP/s',2*n**3/dt/1e12,'relative error',err.item())
   del a,b,z,ref
  except Exception as e: print(name,'FAILED',e)
except Exception as e: print('SKIPPED PyTorch GEMM:',e)
PY
section EXISTING_LLAMA
run bash -c 'pgrep -a llama-server; pgrep -a llama-cli; true'
run bash -c 'for root in "$HOME/xeon-ai" /mnt/fast/xeon-ai "$HOME/llama.cpp"; do [ -d "$root" ] || continue; find "$root" -maxdepth 5 -name CMakeCache.txt -print -exec grep -E "^(GGML_(AVX|AVX2|FMA|F16C|CUDA|NATIVE|BLAS|CPU)|CMAKE_CUDA_ARCHITECTURES)" {} \; ; done'
section LIMITATIONS
echo 'Enumeration does not expose physically fused-off blocks. GEMM timings do not prove specific Tensor Core instructions were issued. INT4/INT8, sparsity, RT and texture kernels require dedicated benchmarks. No firmware or register writes.'
echo 'END OF REPORT'
REMOTE
echo "Saved: $report"
