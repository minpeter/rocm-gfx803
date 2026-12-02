#!/usr/bin/env bash
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am/cpu_sf3d; mkdir -p $O/character $O/logs
cp -p work/out-rx570am/character/input.png $O/character/input.png
scripts/rocm-chroot 10 env HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 DEVICE=cpu nice -n 19 .venv-sf3d/bin/python3 scripts/run_sf3d.py $O character > $O/logs/sf3d_cpu.log 2>&1
echo "SF3D_CPU_EXIT=$?" >> $O/logs/sf3d_cpu.log
