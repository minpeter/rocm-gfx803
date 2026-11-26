#!/usr/bin/env bash
# lane rx570-all-models, after chain4: the Hunyuan fridge CPU fp32 control on llm-lab's CPU (GPU hidden), same reduced
# settings and CPU-seeded noise as the GPU control in work/out-rx570am/hyfridge-gpu. Needs ~21 GB RAM at load, so it waits
# for the whole GPU queue (and every other venv python) to finish. Runs as python3 so GPU gates do not count it.
cd ~/torch-gfx803 || exit 1
while pgrep -f '^bash work/out-rx570am/chain[1-5].sh' > /dev/null || pgrep -f '^bash scripts/gpu-queue-7.sh' > /dev/null || \
      pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null; do sleep 30; done
O=work/out-rx570am/hyfridge-cpu; mkdir -p $O/fridge $O/logs
cp -p work/out/fridge/input.png $O/fridge/input.png
echo "=== $(date -u +%T) hunyuan-cpu start (fridge) mem_avail_mb=$(free -m | awk '/Mem:/{print $7}')" >> $O/logs/queue7.log
scripts/rocm-chroot 10 env HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 DEVICE=cpu OMP_NUM_THREADS=12 HUNYUAN_STEPS=20 \
  HUNYUAN_OCTREE=192 nice -n 10 .venv7/bin/python3 scripts/run_hunyuan.py shape $O fridge > $O/logs/hunyuan-cpu.log 2>&1
echo "=== $(date -u +%T) hunyuan-cpu done rc=$?" >> $O/logs/queue7.log
echo "CHAIN6_DONE $(date -u +%T)" >> work/out-rx570am/logs/queue7.log
