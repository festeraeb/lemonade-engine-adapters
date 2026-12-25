#!/bin/bash
# p4-ok: puts the built engines, their descriptions and the helper into one Debian package; builds no engine
# usage: build-deb.sh BURN_QWEN4_DIR BURN_MOE_DIR STRATA_DIR LLAMA_BIN_DIR CUDA12_LIBS OUT_DIR VERSION
set -euo pipefail
B4=$1 BM=$2 ST=$3 LL=$4 CU=$5 OUT=$6 V=$7; H=$(cd "$(dirname "$0")" && pwd)
R=$OUT/root; P=$R/opt/lemonade-p100; E=$P/engines; [ ! -e "$R" ] || { echo "$R exists already"; exit 1; }
mkdir -p "$E"/{burn,burn-moe,nauti-strata,llama-p100/bin} "$P/cuda12-libs" "$R/usr/bin" "$R/usr/lib/systemd/system/lemond.service.d" "$R/usr/share/doc/lemonade-engines-p100" "$R/DEBIAN"
# Burn: the server only (no check programs), its compiler library and its small table
for d in burn:$B4 burn-moe:$BM; do n=${d%%:*}; s=${d#*:}; mkdir -p "$E/$n/bin"; cp "$s/bin/lemonade-burn-server" "$E/$n/bin/"; cp -a "$s/lib" "$s/cuda-path" "$E/$n/"; done
cp "$B4"/*.lbq4prf "$E/burn/"
[ -f "$BM/bin/lb-convert" ] && cp "$BM/bin/lb-convert" "$E/burn-moe/bin/"
# one copy of the CUDA 12 runtime for Strata and llama.cpp
for f in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do cp "$(readlink -f "$CU/$f")" "$P/cuda12-libs/$f"; done
cp -a "$ST/bin" "$ST/terminal" "$E/nauti-strata/"
for n in nauti-strata llama-p100; do ln -s ../../cuda12-libs "$E/$n/cuda12-libs"; done
cp -a "$LL"/llama-server "$LL"/llama-bench "$LL"/*.so* "$E/llama-p100/bin/"
find "$E/nauti-strata/terminal" \( -name __pycache__ -o -name 'test_*.py' \) -prune -exec rm -r {} +
find "$E" -type f \( -name '*.so*' -o -perm -100 \) -exec sh -c 'head -c4 "$1" | grep -q ELF && strip --strip-unneeded "$1" 2>/dev/null || true' _ {} \;
# our build folders are named inside two programs (source paths of messages): same length, neutral text
python3 - "$E" <<'PY'
import os, re, sys
pat = re.compile(rb"/(?:mnt/fast|data/builds|codebase|home)/[^\x00-\x20\"']*")
for d, _, fs in os.walk(sys.argv[1]):
    for f in fs:
        p = os.path.join(d, f)
        if os.path.islink(p): continue
        b = open(p, "rb").read()
        if b[:4] != b"\x7fELF" or not pat.search(b): continue
        def neutral(m):
            t = m.group(0); tail = b"/" + t.rsplit(b"/", 1)[-1]; n = len(t) - len(tail)
            return b"/src" + b"/" * (n - 4) + tail if n >= 4 else b"/" * len(t)
        n = pat.sub(neutral, b); assert len(n) == len(b)
        with open(p, "r+b") as o: o.write(n)
        print("paths made neutral:", os.path.relpath(p, sys.argv[1]))
PY
cp -r "$H/adapters" "$H/families.json" "$P/"; install -m755 "$H/lemonade-p100" "$R/usr/bin/"; install -m644 "$H/lemond-p100.conf" "$R/usr/lib/systemd/system/lemond.service.d/p100.conf"
cp -r "$H/README.md" "$H/copyright" "$H/licences" "$H/Dockerfile" "$R/usr/share/doc/lemonade-engines-p100/"
install -m755 "$H"/debian/post* "$R/DEBIAN/"
cat > "$R/DEBIAN/control" <<C
Package: lemonade-engines-p100
Version: $V
Architecture: amd64
Maintainer: festeraeb <festeraeb@users.noreply.github.com>
Section: utils
Priority: optional
Installed-Size: $(du -sk "$R/opt" | cut -f1)
Depends: lemonade-server (>= 2026.52), python3 (>= 3.11), python3-numpy, python3-jinja2, python3-regex, python3-yaml, python3-tqdm, python3-requests, python3-pil, python3-psutil, python3-truststore, libc6 (>= 2.39), libstdc++6, libgomp1
Recommends: nvidia-smi
Description: Engines for Lemonade on NVIDIA Tesla P100 cards
 lemonade-burn, Nauti-Strata and llama.cpp with the P100 patches, each with a
 description that Lemonade's adapter reads, for one card or two in a machine.
 Needs an NVIDIA driver from 550 to 580. Model files are not included.
C
( cd "$R" && find opt usr -type f -print0 | sort -z | xargs -0 md5sum > DEBIAN/md5sums )
find "$R" -type d -exec chmod 755 {} +
dpkg-deb --root-owner-group -Zzstd -z9 --threads-max=8 -b "$R" "$OUT/lemonade-engines-p100_${V}_amd64.deb"
echo ENGINES DEB DONE
