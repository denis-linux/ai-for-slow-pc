#!/usr/bin/env bash
set -Eeuo pipefail
# Separate port preserves the original 8089 server configuration.
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export GPT_PORT="${LONG_GPT_PORT:-8091}"
export CTX="${CTX:-32768}"
export CPU_MOE="${CPU_MOE:-14}"
export BATCH="${BATCH:-256}"
export UBATCH="${UBATCH:-128}"
export TOKENS="${TOKENS:-8192}"
export EFFORT="${EFFORT:-medium}"
export THINK="${THINK:-0}"
# Avoid simultaneous GPU allocation with the original server.
if curl -fsS --max-time 2 http://127.0.0.1:8089/health >/dev/null 2>&1; then
  echo "Original GPT server is running on 8089. Stop it before using the long-context profile." >&2
  exit 1
fi
if [[ "${1:-}" == research ]]; then
  shift
  exec python3 "$DIR/../research/agent_research.py" "$@"
fi
exec python3 "$DIR/gpt.py" "$@"
