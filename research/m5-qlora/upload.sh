#!/usr/bin/env bash
# Upload only synthetic experiment reports to the user's PUBLIC GitHub repository.
set -euo pipefail

MODE="${1:-causal}"
case "$MODE" in causal|logic) ;; *) echo "Usage: bash upload.sh causal|logic [run-directory]"; exit 2 ;; esac

if [ "${2:-}" ]; then
  RUN="$2"
else
  RUN="$(ls -dt "$HOME"/m5-research-"$MODE"-* 2>/dev/null | head -n 1 || true)"
fi

if [ -z "$RUN" ] || [ ! -d "$RUN" ]; then
  echo "No experiment directory found. Pass an explicit path as second argument."
  exit 1
fi

if [ ! -e "$RUN/baseline.log" ] && [ ! -e "$RUN/training.log" ] && [ ! -e "$RUN/comparison.txt" ]; then
  echo "No diagnostic or benchmark logs found in $RUN"
  exit 1
fi

if [ "$(uname -s)" != "Darwin" ]; then
  echo "This helper targets macOS."
  exit 1
fi

REPO="denis-linux/ai-for-slow-pc"
BRANCH="m5-results-$MODE"
REMOTE="https://github.com/$REPO.git"
RUN_ID="$(basename "$RUN")"
WORK="$(mktemp -d)"
ASKPASS="$WORK/askpass.sh"
trap 'unset M5_GITHUB_TOKEN GIT_ASKPASS GIT_TERMINAL_PROMPT; rm -rf "$WORK"' EXIT

cat > "$ASKPASS" <<'ASK'
#!/bin/sh
case "$1" in
  *Username*) printf '%s\n' denis-linux ;;
  *Password*) printf '%s\n' "$M5_GITHUB_TOKEN" ;;
  *) exit 1 ;;
esac
ASK
chmod 700 "$ASKPASS"

if [ -z "${M5_GITHUB_TOKEN:-}" ]; then
  printf "GitHub fine-grained PAT (public repo ai-for-slow-pc, Contents read/write): " > /dev/tty
  IFS= read -r -s M5_GITHUB_TOKEN < /dev/tty
  printf "\n" > /dev/tty
fi

if [ -z "$M5_GITHUB_TOKEN" ]; then echo "Missing token"; exit 1; fi

export M5_GITHUB_TOKEN
export GIT_ASKPASS="$ASKPASS"
export GIT_TERMINAL_PROMPT=0

echo "=== AUTHENTICATE + CLONE PUBLIC REPO ==="
if git -c credential.helper= ls-remote --exit-code --heads "$REMOTE" "refs/heads/$BRANCH" >/dev/null 2>&1; then
  git -c credential.helper= clone --quiet --depth=1 --branch "$BRANCH" "$REMOTE" "$WORK/repo"
else
  git -c credential.helper= clone --quiet --depth=1 "$REMOTE" "$WORK/repo"
  git -C "$WORK/repo" switch -q -c "$BRANCH"
fi

DEST="$WORK/repo/research/m5-qlora/results/$MODE/$RUN_ID"
mkdir -p "$DEST"

# Explicit allowlist: never upload adapters, checkpoints, data, environment dumps or source credentials.
export M5_RUN_SOURCE="$RUN" M5_RUN_DEST="$DEST" M5_MODE="$MODE"
python3 - <<'PY'
from pathlib import Path
import os, re, json
src=Path(os.environ["M5_RUN_SOURCE"])
dst=Path(os.environ["M5_RUN_DEST"])
allow=["baseline-summary.json","trained-summary.json"]
patterns=[
    (re.compile(r'(?i)Bearer\s+\S+'), 'Bearer <REDACTED>'),
    (re.compile(r'(?:github_pat_|ghp_|gho_|ghu_|ghs_|ghr_|hf_)[A-Za-z0-9_]{12,}'), '<REDACTED_TOKEN>'),
    (re.compile(r'(?i)(access_token|api_key|password|token)\s*[:=]\s*["\']?[^\s,"\']+'), '<REDACTED_SECRET>'),
    (re.compile(r'/Users/[^/\s]+'), '<HOME>'),
    (re.compile(r'/home/[^/\s]+'), '<HOME>'),
]
copied=[]
# Publish only numeric summaries and a fixed diagnostic classification, not raw logs.
status="unknown"
for name in ("baseline.log","training.log","trained.log"):
    f=src/name
    if f.is_file():
        s=f.read_text(errors="replace")
        if "429 Too Many Requests" in s or "HTTP Error 429" in s: status="huggingface_rate_limit"
        elif "Traceback" in s and status=="unknown": status="python_error"
for name in allow:
    f=src/name
    if not f.is_file(): continue
    obj=json.loads(f.read_text())
    safe={k:v for k,v in obj.items() if k in ("correct","total","invalid","seconds","accuracy") and type(v) in (int,float)}
    (dst/name).write_text(json.dumps(safe,indent=2)+"\n")
    copied.append(name)
(dst/"upload-status.json").write_text(json.dumps({
    "experiment":os.environ["M5_MODE"],
    "run_id":src.name,
    "files":copied,
    "diagnostic":status,
    "baseline_result_present":(src/"baseline-summary.json").is_file(),
    "trained_result_present":(src/"trained-summary.json").is_file(),
},indent=2)+"\n")
print("REPORT FILES:",", ".join(copied) or "only status")
PY

echo "=== COMMIT + PUSH REPORT ==="
git -C "$WORK/repo" config user.name "M5 Experiment Reporter"
git -C "$WORK/repo" config user.email "m5-reporter@users.noreply.github.com"
git -C "$WORK/repo" add -- "research/m5-qlora/results/$MODE/$RUN_ID"
if git -C "$WORK/repo" diff --cached --quiet; then
  echo "Reports already match public repository."
else
  git -C "$WORK/repo" commit -q -m "m5: upload $MODE diagnostics $RUN_ID"
  git -C "$WORK/repo" -c credential.helper= push -q -u origin "$BRANCH"
fi

echo "SUCCESS: https://github.com/$REPO/tree/$BRANCH/research/m5-qlora/results/$MODE/$RUN_ID"
echo "The token was used only in memory and will not be written to Git config or shell history."
