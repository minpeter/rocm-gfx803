#!/usr/bin/env bash
# GPU queue 2: TRELLIS.2 at --res 512 (the 1024 cascade's HR flow ran 572 s/step on the RX 570), then TripoSG.
TORCH_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)" && cd "$TORCH_DIR" || exit 1
O=work/out; N="microwave toilet fridge"
step() { echo "=== $(date +%T) $*"; }
step trellis-vulkan-512
python3 scripts/run_trellis.py vulkan $O $N -- --res 512
step trellis-hip-512
python3 scripts/run_trellis.py hip $O $N -- --res 512
step triposg
scripts/rocm-chroot 7 .venv7/bin/python scripts/run_triposg.py $O $N 2>&1 | grep -vi warn | tail -20
step QUEUE_DONE
