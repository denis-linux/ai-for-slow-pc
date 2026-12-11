#!/usr/bin/env bash
set -Eeuo pipefail
export PATH="$HOME/.local/node22/bin:$HOME/.opencode/bin:$HOME/.local/bin:$HOME/bin:$PATH"
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${AI_ROOT:-/mnt/fast/xeon-ai}"
PORT="${GPT_PORT:-8089}"
PROXY="${GPT_PROXY_DIR:-$(dirname "$ROOT")/gpt-oss-opencode}"
command -v gpt-start >/dev/null || { echo "Install stage 1 API first: bash api/install.sh" >&2; exit 1; }
if ! command -v opencode >/dev/null; then
  tmp=$(mktemp)
  curl -fsSL https://opencode.ai/install -o "$tmp"
  bash "$tmp"
  rm -f "$tmp"
fi
if ! node -e 'const [a,b]=process.versions.node.split(".").map(Number); process.exit(a>22 || (a===22 && b>=18)?0:1)' 2>/dev/null; then
  tmp=$(mktemp -d)
  curl -fsSL https://nodejs.org/dist/latest-v22.x/SHASUMS256.txt -o "$tmp/SHASUMS256.txt"
  case "$(uname -m)" in x86_64) arch=x64;; aarch64) arch=arm64;; *) echo "Unsupported architecture"; exit 1;; esac
  file=$(awk -v a="$arch" '$2 ~ ("-linux-" a "\\.tar\\.xz$") {print $2; exit}' "$tmp/SHASUMS256.txt")
  test -n "$file"
  curl -fsSL "https://nodejs.org/dist/latest-v22.x/$file" -o "$tmp/$file"
  (cd "$tmp"; grep -F "  $file" SHASUMS256.txt | sha256sum -c -)
  mkdir -p "$HOME/.local/node22"
  tar -xJf "$tmp/$file" --strip-components=1 -C "$HOME/.local/node22"
  rm -rf "$tmp"
fi
if [[ ! -d "$PROXY/.git" ]]; then
  git clone https://github.com/KarazhovAndrii/gpt-oss-opencode.git "$PROXY"
fi
# Reuse existing model; never start a download from this installer.
if ! curl -fsS --max-time 5 "http://127.0.0.1:$PORT/health" >/dev/null; then
  MODEL_FILE="${MODEL_FILE:-$(find "${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--ggml-org--gpt-oss-20b-GGUF/blobs" -type f ! -name '*.downloadInProgress' ! -name '*.incomplete' -size +10G -print -quit 2>/dev/null || true)}"
  [[ -f "$MODEL_FILE" ]] || { echo "Existing model not found; set MODEL_FILE." >&2; exit 1; }
  AI_ROOT="$ROOT" GPT_PORT="$PORT" MODEL_FILE="$MODEL_FILE" gpt-start
fi
readarray -t info < <(curl -fsS "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; m=json.load(sys.stdin)["data"][0]; print(m["id"]); print(m.get("meta",{}).get("n_ctx",8192))')
[[ ${#info[@]} -eq 2 ]]
key=$(mktemp)
trap 'rm -f "$key"' EXIT
printf '%s\n' local > "$key"
(cd "$PROXY"; npm run setup -- --url "http://127.0.0.1:$PORT/v1" --model "${info[0]}" --context "${info[1]}" --key-file "$key" --yes)
if [[ "${AGENT_AUTONOMOUS:-0}" == 1 ]]; then
  python3 - <<'PY'
import json, shutil
from pathlib import Path
p = Path.home() / ".config/opencode/opencode.json"
c = json.loads(p.read_text())
shutil.copy2(p, str(p) + ".before-autonomous")
c["permission"] = {"*": "allow"}
p.write_text(json.dumps(c, indent=2) + "\n")
print("Autonomous permissions enabled: all user-accessible tools allowed.")
PY
fi
mkdir -p "$HOME/bin"
{
  printf '#!/usr/bin/env bash\nset -Eeuo pipefail\n'
  printf 'export AI_ROOT=%q GPT_PORT=%q\n' "$ROOT" "$PORT"
  printf '%s\n' 'export PATH="$HOME/.local/node22/bin:$HOME/.opencode/bin:$HOME/.local/bin:$HOME/bin:$PATH"'
  printf 'exec python3 %q "$@"\n' "$DIR/run.py"
} > "$HOME/bin/gpt-agent"
chmod +x "$HOME/bin/gpt-agent"
grep -qxF 'export PATH="$HOME/bin:$PATH"' "$HOME/.bashrc" || echo 'export PATH="$HOME/bin:$PATH"' >> "$HOME/.bashrc"
echo 'Installed: gpt-agent "task" (one-shot, any working directory)'
