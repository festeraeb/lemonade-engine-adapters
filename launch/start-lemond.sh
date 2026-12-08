#!/bin/sh
# Starts the launch fork's lemond on 127.0.0.1:13305 with the three engines on its PATH.
# LEMONADE_LAUNCH_PORT changes the port. State lives in ~/.local/share/lemonade-launch (not your normal Lemonade folders). Stop any other lemond first.
set -eu
ROOT=$(cd "$(dirname "$0")" && pwd)
DATA=${LEMONADE_LAUNCH_HOME:-$HOME/.local/share/lemonade-launch}
mkdir -p "$DATA/cache" "$DATA/config"
# one loaded model per engine at the same time (the default is one in total)
[ -f "$DATA/config/config.json" ] || printf '{\n  "max_loaded_models": 3\n}\n' > "$DATA/config/config.json"
export PATH="$ROOT/bin:$ROOT/engines/lemonade-burn/bin:$ROOT/engines/nauti-strata/bin:$PATH"
exec "$ROOT/bin/lemond" --host 127.0.0.1 --port "${LEMONADE_LAUNCH_PORT:-13305}" --no-broadcast "$DATA/cache" "$DATA/config"
