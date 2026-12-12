#!/usr/bin/env bash
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
export BENCH_RUN="$HOME/ai-ide/runs/$(date -u +%Y%m%dT%H%M%S)-$$"
mkdir -p "$BENCH_RUN"
python3 -u "$SRC/benchmark.py" | tee "$BENCH_RUN/run.log"
echo "Local results: $BENCH_RUN"
if [[ "${PUBLISH:-1}" == 1 ]]; then
  bash "$SRC/publish.sh" "$BENCH_RUN"
fi
