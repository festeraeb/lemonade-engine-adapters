#!/bin/sh
# make-bundle.sh LEMONADE_BUILD_DIR LB_TARGET_RELEASE_DIR NAUTI_BUILD_DIR NAUTI_SRC_TREE NVRTC_LIB_DIR CUDA12_LIBS OUT_DIR
# Assembles the Linux x86_64 launch bundle. Builds nothing: the binaries come from the arguments.
set -eu
LB=$1; LBT=$2; NB=$3; NS=$4; NVRTC=$5; C12=$6; OUT=$7
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/bin" "$OUT/engines/lemonade-burn/bin" "$OUT/engines/nauti-strata/bin" "$OUT/engines/nauti-strata/cuda12-libs"
cp "$LB/lemond" "$LB/lemonade" "$OUT/bin/"; cp -a "$LB/resources" "$OUT/bin/resources"
cp "$LBT/lemonade-burn-server" "$OUT/engines/lemonade-burn/bin/"
[ -f "$LBT/lb-convert" ] && cp "$LBT/lb-convert" "$OUT/engines/lemonade-burn/bin/"
cp -a "$NVRTC" "$OUT/engines/lemonade-burn/lib"; cp -a "$(dirname "$NVRTC")/cuda-path" "$OUT/engines/lemonade-burn/cuda-path"
cp "$NB/strata-poly" "$OUT/engines/nauti-strata/bin/"
cp "$NS/tools/lemonade/nautistrata-serve" "$OUT/engines/nauti-strata/bin/"
mkdir -p "$OUT/engines/nauti-strata/terminal"
for d in serve tools data strata_cli strata_control; do cp -a "$NS/terminal/$d" "$OUT/engines/nauti-strata/terminal/$d"; done
cp "$NS/terminal/requirements.txt" "$NS/terminal/strata.py" "$NS/terminal/polystrata.py" "$OUT/engines/nauti-strata/terminal/"
find "$OUT/engines/nauti-strata/terminal" \( -name __pycache__ -o -name 'test_*.py' \) -prune -exec rm -rf {} + 2>/dev/null || true
for f in libcudart.so.12.8.90 libcublas.so.12.8.5.5 libcublasLt.so.12.8.5.5; do cp "$C12/$f" "$OUT/engines/nauti-strata/cuda12-libs/$f"; done
( cd "$OUT/engines/nauti-strata/cuda12-libs" && ln -sf libcudart.so.12.8.90 libcudart.so.12 && ln -sf libcublas.so.12.8.5.5 libcublas.so.12 && ln -sf libcublasLt.so.12.8.5.5 libcublasLt.so.12 )
strip "$OUT/engines/lemonade-burn/bin/"* "$OUT/engines/nauti-strata/bin/strata-poly" 2>/dev/null || true
cp "$HERE/install.sh" "$HERE/start-lemond.sh" "$OUT/"
echo bundle at "$OUT"
