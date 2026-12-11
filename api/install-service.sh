#!/usr/bin/env bash
set -Eeuo pipefail
[[ $(id -u) != 0 ]] || { echo "Run as your normal user, not root"; exit 1; }
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(realpath "${AI_ROOT:-/mnt/fast/xeon-ai}")"
BIN="$ROOT/src/llama.cpp/build-hybrid/bin/llama-server"
MODEL="${MODEL_FILE:-}"
if [[ -z "$MODEL" ]]; then
  MODEL=$(find "${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--ggml-org--gpt-oss-20b-GGUF/blobs" -type f -size +10G ! -name '*.incomplete' ! -name '*.downloadInProgress' -print -quit 2>/dev/null || true)
fi
[[ -x "$BIN" && -f "$MODEL" ]] || { echo "Missing binary or local model; set MODEL_FILE explicitly"; exit 1; }
MODEL="$(realpath "$MODEL")"
[[ $(head -c 4 "$MODEL") == GGUF ]] || { echo "Not a GGUF file"; exit 1; }
for p in "$ROOT" "$MODEL" "$HOME"; do
  [[ "$p" =~ ^/[a-zA-Z0-9_./-]+$ ]] || { echo "Unsupported path: $p"; exit 1; }
done
bash "$DIR/install.sh"
sudo -v
sudo systemctl stop gpt-oss.service 2>/dev/null || true
if pgrep -x llama-server >/dev/null; then
  echo "Stop existing llama-server and any agents that restart it, then rerun."
  pgrep -a -x llama-server
  exit 1
fi
sudo tee /etc/systemd/system/gpt-oss.service >/dev/null <<EOF
[Unit]
Description=Local GPT-OSS-20B inference
After=local-fs.target
RequiresMountsFor=$ROOT $MODEL
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
Type=simple
User=$(id -un)
WorkingDirectory=$ROOT
Environment=HOME=$HOME
Environment=CUDA_VISIBLE_DEVICES=0
ExecStart=$BIN -m $MODEL --alias gpt-oss-20b -ngl 99 --n-cpu-moe 10 -t 12 -tb 36 -c 8192 -b 512 -ub 256 --parallel 1 --jinja --chat-template-kwargs '{"reasoning_effort":"low"}' --host 127.0.0.1 --port 8089
Restart=on-failure
RestartSec=10
TimeoutStopSec=30
NoNewPrivileges=true

[Install]
WantedBy=multi-user.target
EOF
sudo systemd-analyze verify /etc/systemd/system/gpt-oss.service
sudo systemctl daemon-reload
sudo systemctl enable --now gpt-oss.service
for ((i=0;i<180;i++)); do
  if curl -fsS --max-time 2 http://127.0.0.1:8089/health >/dev/null 2>&1; then
    systemctl is-enabled gpt-oss.service
    systemctl is-active gpt-oss.service
    curl -fsS http://127.0.0.1:8089/v1/models
    echo
    EFFORT=low THINK=0 "$HOME/bin/gpt" "Reply briefly: READY"
    exit 0
  fi
  sleep 2
done
sudo journalctl -u gpt-oss.service -n 40 --no-pager
exit 1
