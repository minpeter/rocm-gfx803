#!/usr/bin/env bash
# GPU queue 3: TripoSG (HIP diso flash decoder), then Hunyuan3D-2.1 shape, on the ROCm 7.14 rootfs.
TORCH_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)" && cd "$TORCH_DIR" || exit 1
O=work/out; N="microwave toilet fridge"
step() { echo "=== $(date +%T) $*"; }
step triposg
scripts/rocm-chroot 7 .venv7/bin/python scripts/run_triposg.py $O $N 2>&1 | grep -vi warn | tail -20
step hunyuan-shape
scripts/rocm-chroot 7 .venv7/bin/python scripts/run_hunyuan.py shape $O $N 2>&1 | grep -vi warn | tail -30
step QUEUE_DONE
