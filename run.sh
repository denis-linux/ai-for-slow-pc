#!/usr/bin/env bash
# Usage: bash run.sh [profile] [additional llama-cli arguments...]
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROFILE="${1:-xeon-rtx3050-gpt-oss20b}"
shift || true
PROFILE_PATH="$SCRIPT_DIR/profiles/$PROFILE.env"
[[ -f "$PROFILE_PATH" ]] || { echo "Unknown profile: $PROFILE" >&2; exit 2; }
# Profiles in this repository are trusted shell configuration.
source "$PROFILE_PATH"
# Optional global and per-model overrides are provided through environment variables.

ROOT="${AI_ROOT:-/mnt/fast/xeon-ai}"
BUILD="${LLAMA_BUILD:-build-hybrid}"
BIN="$ROOT/src/llama.cpp/$BUILD/bin/llama-cli"
[[ -x "$BIN" ]] || { echo "Missing binary: $BIN. Run install.sh first." >&2; exit 1; }

THREADS="${THREADS:-12}"
THREADS_BATCH="${THREADS_BATCH:-36}"
CPU_MOE="${CPU_MOE:-10}"
CTX="${CTX:-8192}"
PREDICT="${PREDICT:-4096}"
MODEL_ID="${MODEL_ID:-ggml-org/gpt-oss-20b-GGUF}"
MODEL_FILE="${MODEL_FILE:-}"
GPU_LAYERS="${GPU_LAYERS:-99}"

args=(-ngl "$GPU_LAYERS" -t "$THREADS" -tb "$THREADS_BATCH" -c "$CTX" -n "$PREDICT")
if [[ -n "$MODEL_FILE" ]]; then
  [[ -f "$MODEL_FILE" ]] || { echo "Model file not found: $MODEL_FILE" >&2; exit 1; }
  args+=(-m "$MODEL_FILE")
else
  args+=(-hf "$MODEL_ID")
fi
if [[ "$BUILD" == build-hybrid ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
  args+=(--n-cpu-moe "$CPU_MOE" -b "${BATCH:-512}" -ub "${UBATCH:-256}")
else
  export CUDA_VISIBLE_DEVICES=""
fi

if [[ -n "${REASONING_EFFORT:-}" ]]; then
  case "$REASONING_EFFORT" in low|medium|high) ;; *) echo "Invalid REASONING_EFFORT" >&2; exit 2;; esac
  args+=(--chat-template-kwargs "{\"reasoning_effort\":\"$REASONING_EFFORT\"}")
fi
echo "Reasoning effort: ${REASONING_EFFORT:-model default}"

echo "Profile: $PROFILE | build: $BUILD | threads: $THREADS | batch threads: $THREADS_BATCH | ctx: $CTX"
echo "Model: ${MODEL_FILE:-$MODEL_ID}"
if [[ "$BUILD" == build-hybrid ]]; then echo "MoE CPU layers: $CPU_MOE | GPU layers: $GPU_LAYERS"; fi
exec "$BIN" "${args[@]}" "$@"
