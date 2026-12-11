#!/usr/bin/env bash
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="$HOME/research-lab"
mkdir -p "$DEST/reports"
python3 -m py_compile "$SRC/research.py"
sudo systemctl stop research-lab.service 2>/dev/null || true
install -m 755 "$SRC/research.py" "$DEST/research.py"
sudo tee /etc/systemd/system/research-lab.service >/dev/null <<EOF
[Unit]
Description=Autonomous Scientific Research Laboratory
After=network-online.target gpt-oss.service
Wants=network-online.target

[Service]
Type=simple
User=$(id -un)
WorkingDirectory=$DEST
Environment=RESEARCH_HOME=$DEST
EnvironmentFile=-$DEST/research.env
ExecStart=/usr/bin/python3 -u $DEST/research.py
Restart=always
RestartSec=30
Nice=10
NoNewPrivileges=true

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now research-lab.service
sudo systemctl status research-lab.service --no-pager
