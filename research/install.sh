#!/usr/bin/env bash
set -Eeuo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$HOME/bin"
printf '#!/usr/bin/env bash\nexec python3 %q "$@"\n' "$DIR/paper_search.py" > "$HOME/bin/paper-search"
chmod +x "$HOME/bin/paper-search"
grep -qxF 'export PATH="$HOME/bin:$PATH"' "$HOME/.bashrc" || printf '%s\n' 'export PATH="$HOME/bin:$PATH"' >> "$HOME/.bashrc"
echo 'Installed paper-search. Use: paper-search "CPU LLM inference optimization"'
printf '#!/usr/bin/env bash\nexec python3 %q "$@"\n' "$DIR/agent_research.py" > "$HOME/bin/agent-research"
chmod +x "$HOME/bin/agent-research"
echo 'Installed agent-research'
