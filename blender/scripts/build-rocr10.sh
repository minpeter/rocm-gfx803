#!/usr/bin/env bash
# Build ROCR-Runtime (libhsa-runtime64) for the Schaka/rocm-gfx803 ROCm 10.1 rootfs with gfx8 image support restored.
#
# ROCm 7+ deleted addrlib's r800 backend (SI/CI/VI address library) from ROCr's image extension. On gfx803 the image
# manager then cannot create its address library, every image dimension query fails with OUT_OF_RESOURCES, and the
# fork's CLR turns image support off ("Image extension queries failed"): Cycles cannot create textures. This script
# rebuilds the fork's exact ROCr (same rocm-systems commit, same gfx803 patches, in the same order) plus the r800
# backend copied back from ROCm 6.4.4, and installs it to $PREFIX (the rootfs's own /opt/rocm is left untouched).
# Use it by putting $PREFIX/lib first on LD_LIBRARY_PATH inside scripts/rocm10-chroot.
#
# Usage: scripts/build-rocr10.sh            (work dir ~/rocr-build, prefix ~/rocm10/rocr-gfx803)
set -euo pipefail
here="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
W="${WORK:-$HOME/rocr-build}"
PREFIX="${PREFIX:-$HOME/rocm10/rocr-gfx803}"
ROCM_SYSTEMS_REF=7da43026e4f2ef7600433c38c820732f7a205d22   # io.rocm.gfx803.pins of the rootfs image
FORK_REV=8fdcf7b1305d0cfc6fc8c1fc7b1bfb5f73494e78           # io.rocm.gfx803.source-rev of the rootfs image
FORK_PATCHES="hsa-agent-rejects-legacy-doorbell opencl-gfx8-hardcoded-rejection sdma-doorbell-missing-sfence
  va-reuse-defer va-reuse-defer-mapping va-reuse-defer-noremap pinned-release-system-scope
  graph-replay-batch-chunk-deadlock d2h-staged-copy d2h-null-dsthost aql-ring-queue-full-workaround
  gfx803-tc-invalidate-acquire-mem"                          # order from the fork's scripts/build/rocr-clr.sh

mkdir -p "$W" && cd "$W"
rm -rf src10 src6 fork
git clone -q --filter=blob:none --no-checkout https://github.com/ROCm/rocm-systems.git src10
git -C src10 sparse-checkout set --cone projects/rocr-runtime projects/clr
git -C src10 checkout -q "$ROCM_SYSTEMS_REF"
git clone -q --filter=blob:none --no-checkout https://github.com/ROCm/ROCR-Runtime.git src6
git -C src6 sparse-checkout set --cone runtime/hsa-runtime/image/addrlib/src/r800
git -C src6 checkout -q rocm-6.4.4
git clone -q --filter=blob:none https://github.com/Schaka/rocm-gfx803 fork
git -C fork checkout -q "$FORK_REV"

for p in $FORK_PATCHES; do
  sh "fork/patches/rocm-systems/$p.sh" "$W/src10"
done

R=src10/projects/rocr-runtime/runtime/hsa-runtime
cp -r src6/runtime/hsa-runtime/image/addrlib/src/r800 "$R/image/addrlib/src/r800"
python3 - "$R" <<'EOF'
import sys
from pathlib import Path
r = Path(sys.argv[1])
def edit(path, old, new):
    p = r / path
    s = p.read_text()
    assert s.count(old) == 1, (path, old)
    p.write_text(s.replace(old, new))
edit('image/addrlib/src/core/addrlib.h', 'Lib* Gfx9HwlInit (const Client* pClient);',
     'Lib* SiHwlInit   (const Client* pClient);\nLib* CiHwlInit   (const Client* pClient);\n'
     'Lib* Gfx9HwlInit (const Client* pClient);')
edit('image/addrlib/src/core/addrlib.cpp', '            case CIASICIDGFXENGINE_ARCTICISLAND:',
     '''            case CIASICIDGFXENGINE_SOUTHERNISLAND:  // gfx803: r800 backend restored
                switch (pCreateIn->chipFamily)
                {
                    case FAMILY_SI:
                        pLib = SiHwlInit(&client);
                        break;
                    case FAMILY_VI:
                    case FAMILY_CZ: // VI based fusion
                    case FAMILY_CI:
                    case FAMILY_KV: // CI based fusion
                        pLib = CiHwlInit(&client);
                        break;
                    default:
                        ADDR_ASSERT_ALWAYS();
                        break;
                }
                break;
            case CIASICIDGFXENGINE_ARCTICISLAND:''')
edit('CMakeLists.txt', '                   image/addrlib/src/gfx9/gfx9addrlib.cpp',
     '                   image/addrlib/src/r800/ciaddrlib.cpp\n'
     '                   image/addrlib/src/r800/egbaddrlib.cpp\n'
     '                   image/addrlib/src/r800/siaddrlib.cpp\n'
     '                   image/addrlib/src/gfx9/gfx9addrlib.cpp')
print('r800 addrlib restored')
EOF

# Build inside the 10.1 rootfs: its clang builds the image blit kernels (gfx803 is in their target list) and the
# result must link against the rootfs's glibc.
"$here/scripts/rocm10-chroot" bash -euc "
  cd '$W/src10/projects/rocr-runtime'
  rm -rf build
  cmake -S . -B build -G Ninja -DCMAKE_INSTALL_PREFIX='$PREFIX' -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ >/dev/null
  cmake --build build -j\$(nproc)
  cmake --install build >/dev/null
"
ls -la "$PREFIX/lib/"libhsa-runtime64.so*
