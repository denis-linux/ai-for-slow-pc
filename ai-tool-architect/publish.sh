#!/usr/bin/env bash
set -euo pipefail
REPORT="$(realpath "$1")"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
export GIT_TERMINAL_PROMPT=0
git clone --depth 1 --branch main https://github.com/denis-linux/ai-for-slow-pc.git "$TMP/repo"
cd "$TMP/repo"
DEST="ai-tool-architect-results/$(basename "$(dirname "$REPORT")").json"
mkdir -p "$(dirname "$DEST")"
cp "$REPORT" "$DEST"
git add -- "$DEST"
git -c user.name="AI Tool Architect" -c user.email="ai-tool-architect@users.noreply.github.com" commit -m "Publish synthetic tool experiment"
git push origin HEAD:main
