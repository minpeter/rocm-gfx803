#!/usr/bin/env bash
# GPU queue 5: Hunyuan3D-2.1 shape with a 64 MB attention-score budget (the DiT leaves ~1.5 GB of VRAM).
TORCH_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)" && cd "$TORCH_DIR" || exit 1
O=work/out; N="microwave toilet fridge"
step() { echo "=== $(date +%T) $*"; }
while pgrep -f gpu-queue-4.sh >/dev/null; do sleep 10; done
step hunyuan-shape
scripts/rocm-chroot 7 env GFX803_SDPA_BUDGET_MB=64 .venv7/bin/python scripts/run_hunyuan.py shape $O $N 2>&1 | grep -viE "warn|qt plugin|cannot load library|^$|using moe" | tail -30
step QUEUE_DONE
