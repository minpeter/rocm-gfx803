#!/usr/bin/env bash
# Sequential GPU queue on llm-lab (one GPU job at a time so timings are clean).
TORCH_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)" && cd "$TORCH_DIR" || exit 1
O=work/out; N="microwave toilet fridge"
R10="scripts/rocm-chroot 10 env PYTHONPATH=$PWD:$PWD/third_party/idol-sdk:$PWD/third_party/TripoSR"
step() { echo "=== $(date +%T) $*"; }
step splat2mesh
for n in $N; do $R10 .venv/bin/python scripts/splat2mesh.py $O/$n/splat.ply $O/$n 2>&1 | grep -v Warning | tail -3; done
step verify
for v in 6 7 10; do scripts/rocm-chroot $v python tests/verify_torch.py > work/verify/rocm$v.json 2> work/verify/rocm$v.err; echo "rocm$v exit $?"; done
step trellis-vulkan
python3 scripts/run_trellis.py vulkan $O $N
step trellis-hip
python3 scripts/run_trellis.py hip $O $N
step triposg
scripts/rocm-chroot 7 .venv7/bin/python scripts/run_triposg.py $O $N 2>&1 | grep -vi warn | tail -20
step QUEUE_DONE
