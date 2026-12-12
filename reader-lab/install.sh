#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="$HOME/reader-lab"
mkdir -p "$DEST"
install -m 644 "$HERE/benchmark.py" "$DEST/benchmark.py"
python3 -m py_compile "$DEST/benchmark.py"
curl -fsS --max-time 10 http://127.0.0.1:8089/health
printf '\nInstalled: %s\nRun: python3 -u %s/benchmark.py --trials 5\n' "$DEST" "$DEST"
