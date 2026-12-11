#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="${AI_ROOT:-/mnt/fast/xeon-ai}"
PORT="${GPT_PORT:-8089}"
BIN="$ROOT/src/llama.cpp/build-hybrid/bin/llama-server"
mkdir -p "$ROOT/logs"
exec 9>"$ROOT/logs/gpt-$PORT.lock"
flock 9
health() { curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; }
health && exit 0
if [[ "$PORT" == 8089 ]] && command -v systemctl >/dev/null && systemctl is-enabled --quiet gpt-oss.service 2>/dev/null; then
  echo "Waiting for managed GPT-OSS service..." >&2
  for ((i=0;i<180;i++)); do
    health && exit 0
    sleep 2
  done
  echo "Managed service unavailable: inspect systemctl status gpt-oss.service" >&2
  exit 1
fi
PIDFILE="$ROOT/logs/gpt-$PORT.pid"
if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  PID=$(cat "$PIDFILE")
else
  [[ -x "$BIN" ]] || { echo "Run install.sh first: $BIN" >&2; exit 1; }
  MODEL="${MODEL_FILE:-}"
  if [[ -z "$MODEL" ]]; then
    MODEL=$(find "${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--ggml-org--gpt-oss-20b-GGUF/blobs" -type f ! -name '*.downloadInProgress' ! -name '*.incomplete' -size +10G -print -quit 2>/dev/null || true)
  fi
  args=(-hf ggml-org/gpt-oss-20b-GGUF)
  if [[ -n "$MODEL" ]]; then
    [[ -f "$MODEL" ]] || { echo "Missing model: $MODEL" >&2; exit 1; }
    args=(-m "$MODEL")
  fi
  extra=()
  if [[ -n "${KV_CACHE_TYPE:-}" ]]; then
    extra+=(--flash-attn on --cache-type-k "$KV_CACHE_TYPE" --cache-type-v "$KV_CACHE_TYPE")
  fi
  nohup "$BIN" "${args[@]}" -ngl 99 --n-cpu-moe "${CPU_MOE:-10}" -t "${THREADS:-12}" -tb "${THREADS_BATCH:-36}" -c "${CTX:-8192}" -b "${BATCH:-512}" -ub "${UBATCH:-256}" "${extra[@]}" --parallel 1 --host 127.0.0.1 --port "$PORT" >"$ROOT/logs/gpt-server.log" 2>&1 </dev/null 9>&- &
  PID=$!
  echo "$PID" > "$PIDFILE"
fi
echo "Waiting for GPT-OSS-20B (PID $PID)..." >&2
for ((i=0;i<${GPT_START_TIMEOUT:-1800};i+=2)); do
  health && exit 0
  kill -0 "$PID" 2>/dev/null || { tail -40 "$ROOT/logs/gpt-server.log" >&2; exit 1; }
  sleep 2
done
echo "Startup timeout; inspect $ROOT/logs/gpt-server.log" >&2
exit 1
