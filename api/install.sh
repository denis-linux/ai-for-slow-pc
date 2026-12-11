#!/usr/bin/env bash
set -Eeuo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$HOME/bin"
# Install wrappers that follow repository updates.
printf '#!/usr/bin/env bash\nexec python3 %q "$@"\n' "$DIR/gpt.py" > "$HOME/bin/gpt"
printf '#!/usr/bin/env bash\nexec bash %q "$@"\n' "$DIR/start.sh" > "$HOME/bin/gpt-start"
chmod +x "$HOME/bin/gpt" "$HOME/bin/gpt-start"
grep -qxF 'export PATH="$HOME/bin:$PATH"' "$HOME/.bashrc" || echo 'export PATH="$HOME/bin:$PATH"' >> "$HOME/.bashrc"
echo 'Installed. Run: export PATH="$HOME/bin:$PATH"'
echo 'Then: gpt "Hello"'
