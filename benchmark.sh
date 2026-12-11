#!/usr/bin/env bash
set -Eeuo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROFILE="${1:-xeon-rtx3050-gpt-oss20b}"
source "$DIR/profiles/$PROFILE.env"
ROOT="${AI_ROOT:-/mnt/fast/xeon-ai}"
MODEL_FILE="${MODEL_FILE:-}"
if [[ -z "$MODEL_FILE" ]]; then
  echo "Benchmark requires local MODEL_FILE=/absolute/path/to/model.gguf" >&2
  echo "Example: MODEL_FILE=/mnt/fast/models/gpt-oss-20b.gguf bash benchmark.sh $PROFILE" >&2
  exit 2
fi
[[ -f "$MODEL_FILE" ]] || { echo "Missing: $MODEL_FILE" >&2; exit 1; }
BIN="$ROOT/src/llama.cpp/${LLAMA_BUILD:-build-hybrid}/bin/llama-bench"
[[ -x "$BIN" ]] || { echo "Build llama-bench first: bash install.sh" >&2; exit 1; }
mkdir -p "$ROOT/logs"
ARGS=(-m "$MODEL_FILE" -ngl "${GPU_LAYERS:-0}" -t "${THREADS:-12}" -p 512 -n 128 -r 3)
if [[ "${LLAMA_BUILD:-build-hybrid}" == build-hybrid ]]; then
  ARGS+=(--n-cpu-moe "${CPU_MOE:-10}")
fi
"$BIN" "${ARGS[@]}" | tee "$ROOT/logs/bench-${PROFILE}.log"
