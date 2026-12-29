#!/bin/sh
# Checks this machine for the launch bundle and sets up the Python environment Nauti-Strata's server needs.
# Writes only inside this folder. Run once after unpacking.
set -eu
ROOT=$(cd "$(dirname "$0")" && pwd)
ok=1

glibc=$(ldd --version 2>/dev/null | sed -n '1s/.* //p')
echo "glibc: ${glibc:-unknown} (needs 2.39 or newer: Ubuntu 24.04, Debian 13, Fedora 40+)"
case "$glibc" in 2.3[0-8]|2.[0-2]*|"") echo "  -> too old or unknown; lemonade-burn-server will not start"; ok=0 ;; esac

missing=$(ldd "$ROOT/bin/lemond" 2>/dev/null | sed -n 's/^\s*\(.*\) => not found.*/\1/p' || true)
if [ -n "$missing" ]; then
  echo "lemond is missing libraries: $missing"
  echo "  Ubuntu/Debian: sudo apt install libcurl4t64 libbrotli1 libzstd1 libdrm2 libdrm-amdgpu1 libssl3t64"
  ok=0
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | sed 's/^/GPU /'
else
  echo "no nvidia-smi: lemonade-burn (CPU, ternary) works; the CUDA backends need an NVIDIA card and driver"
fi

if command -v python3 >/dev/null 2>&1 && python3 -c 'import venv' 2>/dev/null; then
  if [ ! -x "$ROOT/engines/nauti-strata/venv/bin/python" ]; then
    echo "creating the Python environment for Nauti-Strata (needs internet: numpy, jinja2, regex, pillow, ...)"
    python3 -m venv "$ROOT/engines/nauti-strata/venv"
    "$ROOT/engines/nauti-strata/venv/bin/pip" install -q -r "$ROOT/engines/nauti-strata/terminal/requirements.txt"
  fi
  echo "Python environment: ok"
else
  echo "python3 with venv not found (Ubuntu: sudo apt install python3-venv); the nautistrata backend needs it"
  ok=0
fi

chmod +x "$ROOT"/bin/lemond "$ROOT"/bin/lemonade "$ROOT"/engines/*/bin/* "$ROOT"/start-lemond.sh 2>/dev/null || true
[ "$ok" = 1 ] && echo "ready: ./start-lemond.sh" || echo "fix the lines above, then run ./install.sh again"
