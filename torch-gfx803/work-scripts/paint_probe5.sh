#!/usr/bin/env bash
# lane rx570-all-models: ONE same-pipeline HIP-runtime logging run (lead-approved): paint-probe5's command and memory
# history, plus the installed HIP 7.16 runtime log scoped to this subprocess: AMD_LOG_LEVEL=4,
# AMD_LOG_MASK=655758 = 0xA018E (CMD|WAIT|AQL|KERN|COPY|MEM|TS; no API, no raw AQL bytes, no copy2), written through a FIFO
# to a capped reader (6 GiB kept, the rest drained and counted). It runs after the fixture batch (queue order), then
# flock + idle gate + fresh health gate; deadline 1800 s; no retries.
cd ~/torch-gfx803 || exit 1
until grep -q -E 'fixtures-hier done|STOP' work/out-rx570am/fixtures-hier/logs/queue7.log 2>/dev/null && ! pgrep -f '^bash work/out-rx570am/fixtures_hier\.sh' > /dev/null; do sleep 60; done
O=work/out-rx570am/paint-probe5; mkdir -p $O/character $O/logs
cp -p work/out-rx570am/character/hunyuan_shape.glb work/out-rx570am/character/input.png $O/character/
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
# Health gate after the 18:23 GPU fault: a fresh process, repeated-call GPU-vs-CPU checks (bakeoff/sgemm_check.py), no model.
timeout -k 30 600 scripts/rocm-chroot 10 .venv/bin/python bakeoff/sgemm_check.py > $O/logs/health_gate.log 2>&1
if [ "$(grep -c '"ok": true' $O/logs/health_gate.log)" -lt 7 ] || grep -q '"ok": false' $O/logs/health_gate.log; then
  echo "=== $(date -u +%T) paint-probe5 NOT run: health gate failed (see logs/health_gate.log)" >> $O/logs/queue7.log; exit 1
fi
echo "=== $(date -u +%T) health gate ok ($(grep -c '"ok": true' $O/logs/health_gate.log)/7)" >> $O/logs/queue7.log
echo "=== $(date -u +%T) paint-probe5 start (character) vram=$(cat $b/mem_info_vram_used)" >> $O/logs/queue7.log
{ md5sum bakeoff/paint_boundary_run.py scripts/run_hunyuan.py third_party/Hunyuan3D-2.1/hy3dpaint/DifferentiableRenderer/MeshRender.py; echo "PYTORCH_HIP_ALLOC_CONF=${PYTORCH_HIP_ALLOC_CONF:-<unset>} AMD_SERIALIZE_KERNEL=${AMD_SERIALIZE_KERNEL:-<unset>}"; } > $O/logs/config.txt
START=$(date '+%Y-%m-%d %H:%M:%S')
F=$PWD/$O/logs/hip_runtime.fifo; rm -f $F; mkfifo $F
python3 work/out-rx570am/capped_reader.py $F $O/logs/hip_runtime.log 6442450944 &
reader=$!
timeout -k 60 1800 scripts/rocm-chroot 10 env PBR_MEMORY_HISTORY=200000 AMD_LOG_LEVEL=4 AMD_LOG_MASK=655758 AMD_LOG_LEVEL_FILE=$F .venv7/bin/python bakeoff/paint_boundary_run.py $O character > $O/logs/paint-probe5.log 2>&1
rc=$?
kill -0 $reader 2>/dev/null && { exec 8> $F; exec 8>&-; }   # unblock a reader still waiting for a writer
wait $reader
journalctl -k -o short-monotonic --since "$START" --no-pager 2>/dev/null | grep -E 'amdgpu' | grep -i -E 'fault|VM_CONTEXT|at page' > $O/logs/kernel_faults_monotonic.txt
journalctl -k --since "$START" --no-pager 2>/dev/null | grep -E 'amdgpu' | grep -i -E 'fault|VM_CONTEXT|at page' > $O/logs/kernel_faults.txt
echo "=== $(date -u +%T) paint-probe5 done rc=$rc vram=$(cat $b/mem_info_vram_used)" >> $O/logs/queue7.log
exit 0
