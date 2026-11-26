#!/usr/bin/env bash
cd ~/torch-gfx803 || exit 1
until grep -q SF3D_CPU_EXIT work/out-rx570am/cpu_sf3d/logs/sf3d_cpu.log 2>/dev/null; do sleep 30; done
O=work/out-rx570am/cpu_triposr; mkdir -p $O/character $O/microwave $O/logs
cp -p work/out-rx570am/character/input.png $O/character/input.png
cp -p work/out/microwave/input.png $O/microwave/input.png
scripts/rocm-chroot 10 env HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 DEVICE=cpu OMP_NUM_THREADS=6 \
  PYTHONPATH="$PWD:$PWD/third_party/TripoSR" nice -n 19 .venv/bin/python3 scripts/run_triposr.py $O character microwave \
  > $O/logs/triposr_cpu.log 2>&1
echo "TRIPOSR_CPU_EXIT=$?" >> $O/logs/triposr_cpu.log
