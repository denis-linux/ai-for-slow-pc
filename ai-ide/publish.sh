#!/usr/bin/env bash
set -euo pipefail
RUN="$(realpath "$1")"
test -f "$RUN/report.md"
test -f "$RUN/results.json"
export GIT_TERMINAL_PROMPT=0
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
git clone --depth 1 --branch main https://github.com/denis-linux/ai-for-slow-pc.git "$TMP/repo"
cd "$TMP/repo"
DEST="ai-ide-results/$(basename "$RUN")"
mkdir -p "$DEST"
cp "$RUN/report.md" "$RUN/results.json" "$DEST/"
git add -- "$DEST"
git -c user.name="AI IDE Lab" -c user.email="ai-ide-lab@users.noreply.github.com" commit -m "Publish AI-IDE benchmark $(basename "$RUN")"
git push origin HEAD:main
echo "Published: https://github.com/denis-linux/ai-for-slow-pc/tree/main/$DEST"
