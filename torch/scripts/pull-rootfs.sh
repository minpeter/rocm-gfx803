#!/usr/bin/env bash
# Unpack a Schaka/rocm-gfx803 image into ~/rocm<v>/rootfs without docker (../../rocm/oci_pull.py: segmented, resumable).
# Usage: scripts/pull-rootfs.sh <6|7|10>     6: ROCm 6.4.4, 7: ROCm 7.14, 10: ROCm 10.1 (each 6-9 GB download)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
OCI_PULL="${OCI_PULL:-$SCRIPT_DIR/../../rocm/oci_pull.py}"
case $1 in 6) tag=latest-gfx803-rocm6.4.4 ;; 7) tag=rocm7.14-gfx803 ;; 10) tag=latest-gfx803 ;; *) exit 2 ;; esac
python3 "$OCI_PULL" schaka/rocm-migraphx-ort-torch-builder "$tag" "$HOME/rocm$1/rootfs"
rm -rf "$HOME/rocm$1/rootfs.layers"
