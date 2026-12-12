#!/usr/bin/env bash
set -euo pipefail
sudo apt-get update
sudo apt-get install -y clang clangd clang-tidy clang-format gcc bubblewrap python3 util-linux git curl
curl -fsS http://127.0.0.1:8089/health
echo
echo "Run: bash ai-ide/run.sh"
