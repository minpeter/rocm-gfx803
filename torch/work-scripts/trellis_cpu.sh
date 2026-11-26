#!/usr/bin/env bash
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am/cpu_trellis; mkdir -p $O/character $O/logs
cp -p work/out-rx570am/character/input.png $O/character/input.png
start=$(date +%s)
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json nice -n 19 ./third_party/trellis-vulkan/trellis-cli \
  $O/character/input.png $O/character/trellis_cpu.glb --models weights/trellis2-gguf/q4 --seed 42 -v --res 512 \
  --backend CPU -t 12 > $O/logs/trellis_cpu.log 2>&1
rc=$?
echo "TRELLIS_CPU_EXIT=$rc seconds=$(( $(date +%s) - start ))" >> $O/logs/trellis_cpu.log
