#!/usr/bin/env bash
# Run an M5 experiment then upload its diagnostic report, even when the experiment fails.
set -euo pipefail
MODE="${1:-causal}"
case "$MODE" in causal|logic) ;; *) echo "Use causal or logic"; exit 2;; esac
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -z "${M5_GITHUB_TOKEN:-}" ]; then
  printf "GitHub fine-grained PAT for private ai-research-lab (Contents read/write): " > /dev/tty
  IFS= read -r -s M5_GITHUB_TOKEN < /dev/tty
  printf "\n" > /dev/tty
  export M5_GITHUB_TOKEN
fi
if [ -z "${M5_GITHUB_TOKEN:-}" ]; then echo "Missing token"; exit 1; fi

STATUS=0
bash "$DIR/run.sh" "$MODE" || STATUS=$?

echo "=== UPLOAD REPORT (SUCCESS OR FAILURE) ==="
bash "$DIR/upload.sh" "$MODE" || echo "Report upload failed; rerun upload.sh after fixing authentication."
unset M5_GITHUB_TOKEN

exit "$STATUS"
