#!/usr/bin/env bash
set -euo pipefail
sudo apt-get install -y poppler-utils python3
curl -fsS http://127.0.0.1:8089/health
python3 -m py_compile "$(dirname "$0")/reader.py" "$(dirname "$0")/test.py"
