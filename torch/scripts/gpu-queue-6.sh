#!/usr/bin/env bash
# GPU queue 6: TripoSG again (max-pool dilation patch), after queue 5.
cd ~/torch-gfx803
O=work/out; N="microwave toilet fridge"
step() { echo "=== $(date +%T) $*"; }
while pgrep -f gpu-queue-5.sh >/dev/null; do sleep 10; done
step triposg
scripts/rocm-chroot 7 .venv7/bin/python scripts/run_triposg.py $O $N 2>&1 | grep -vi warn | tail -20
step QUEUE_DONE
