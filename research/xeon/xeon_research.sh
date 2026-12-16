#!/usr/bin/env bash
set -euo pipefail
HOST="${1:?Usage: bash xeon_research.sh user@host [output-dir]}"
DEST="${2:-$HOME/Downloads}"
mkdir -p "$DEST"
REPORT="$DEST/xeon_research_$(date +%Y-%m-%d_%H-%M-%S).txt"
set +e
ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 "$HOST" 'bash -s' 2>&1 <<'REMOTE' | tee "$REPORT"
export LC_ALL=C
section() { printf '\n========== %s ==========\n' "$1"; }
run() { printf '\n$'; printf ' %q' "$@"; printf '\n'; "$@"; rc=$?; printf '[exit=%s]\n' "$rc"; return 0; }
root() { if [ "$(id -u)" = 0 ]; then "$@"; else sudo -n "$@"; fi; }
section '01 SYSTEM / CPU / OS'
run date -Is
run hostname
run uname -a
run uptime
run lscpu
run nproc
run nproc --all
run cat /proc/cmdline
run grep -E '^(Cpus_allowed_list|Mems_allowed_list)' /proc/self/status
run cat /proc/self/cgroup
run cat /sys/fs/cgroup/cpu.max
run cat /sys/fs/cgroup/cpuset.cpus.effective
section '02 CPU ONLINE / PRESENT / POSSIBLE'
for f in possible present online offline kernel_max; do run cat "/sys/devices/system/cpu/$f"; done
run lscpu -e=CPU,CORE,SOCKET,NODE,ONLINE
run grep -E '^(processor|physical id|core id|apicid|initial apicid|microcode)' /proc/cpuinfo
section '03 BIOS / SMBIOS / MEMORY'
run root dmidecode -t 0
run root dmidecode -t 4
run root dmidecode -t 17
run free -h
run lscpu -C
section '04 CPUID'
run cpuid -1 -l 0xb
run cpuid -1 -l 0x4
section '05 MSR READ ONLY'
if [ ! -e /dev/cpu/0/msr ]; then run root modprobe msr; fi
for reg in 0x35 0x1ad 0x1a0 0x610 0x606; do run root rdmsr -p 0 "$reg"; done
run root rdmsr -p 0 -f 31:16 -d 0x35
run root rdmsr -p 0 -f 15:0 -d 0x35
section '06 UNCORE / PCI / CACHE'
run ls /sys/bus/event_source/devices/
run bash -c 'find /sys/bus/event_source/devices/ -maxdepth 1 -name "uncore_cbox_*" | tee /dev/stderr | wc -l'
run bash -c 'perf list 2>&1 | grep -i uncore'
run lspci -nn
run lspci -vv
section '07 FREQUENCY / THERMAL / POWER'
run bash -c 'for f in /sys/devices/system/cpu/intel_pstate/{status,no_turbo,min_perf_pct,max_perf_pct} /sys/devices/system/cpu/cpu0/cpufreq/{scaling_driver,scaling_governor,scaling_min_freq,scaling_max_freq,cpuinfo_max_freq}; do if [ -r "$f" ]; then printf "%s: " "$f"; cat "$f"; fi; done'
run sensors
run root turbostat --quiet --interval 1 --num_iterations 2
section '08 SCALING BENCHMARK'
if command -v stress-ng >/dev/null 2>&1; then
  for n in 1 4 8 12 18 24 36; do
    [ "$n" -le "$(nproc)" ] || continue
    echo "===== THREADS: $n ====="
    if command -v turbostat >/dev/null 2>&1 && root true 2>/dev/null; then
      run root turbostat --quiet --interval 1 -- stress-ng --cpu "$n" --cpu-method matrixprod --timeout 15s --metrics-brief
    else
      run stress-ng --cpu "$n" --cpu-method matrixprod --timeout 15s --metrics-brief
    fi
  done
else
  echo 'SKIPPED: stress-ng not installed'
fi
section '09 FINAL NOTES'
echo 'Expected SKU: Xeon E5-2697 v4, 18 cores / 36 threads, 45 MiB L3.'
echo 'Full HCC design: up to 24 cores. CPUID/MSR/PMU cannot prove physical presence, health or reversibility of fused-off blocks.'
echo 'Missing tools / denied sudo / unsupported registers are not evidence of hidden resources.'
echo 'Benchmark is a screening test, not a controlled throughput comparison.'
echo 'END OF REPORT'
REMOTE
status=("${PIPESTATUS[@]}")
set -e
if [ "${status[0]}" -ne 0 ] || [ "${status[1]}" -ne 0 ]; then
  echo "SSH or file write failed. Partial report: $REPORT" >&2
  exit 1
fi
echo "Saved locally: $REPORT"
