#!/usr/bin/env bash
# Give the ROCm 7.14 rootfs (headless builder image, no gnupg so apt cannot verify archives) the GL loader libraries
# that pymeshlab and open3d dlopen at import: copy libGL/libEGL (glvnd) and their dependency closure from the ROCm 10.1
# rootfs, which is the same Ubuntu 26.04 base. Only loaders are needed: nothing renders through GL here.
#   scripts/rootfs-gl.sh       (needs sudo)
set -euo pipefail
src="$HOME/rocm10/rootfs" dst="$HOME/rocm7/rootfs"
libs=$(sudo chroot "$src" sh -c 'for l in /usr/lib/x86_64-linux-gnu/libGL.so.1 /usr/lib/x86_64-linux-gnu/libEGL.so.1; do echo $l; ldd $l | awk "\$3 ~ /^\\// {print \$3}"; done' | sort -u)
for lib in $libs; do
  real=$(sudo chroot "$src" readlink -f "$lib")
  [ -e "$dst$lib" ] && continue
  sudo cp -a "$src$real" "$dst$real"; [ "$real" = "$lib" ] || sudo ln -sf "$(basename "$real")" "$dst$lib"
  echo "copied $lib"
done
