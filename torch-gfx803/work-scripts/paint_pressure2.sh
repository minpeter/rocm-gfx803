#!/usr/bin/env bash
# lane rx570-all-models: ONE order-matched model-free case (bakeoff/paint_render_check.py gpu, PRC_PRESSURE_BEFORE_VIEW=2,
# PRC_TAG=pressure-ordered): load_mesh + views 0-1, the verified OOM-retry release, then views 2-5 unchanged; no
# serialization, after the normal post-fault health gate. No retries. The earlier case (gpu-pressure.json) is kept.
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am; L=$O/paint-pressure2; mkdir -p $L
log() { echo "=== $(date -u +%T) $*" >> $L/queue7.log; }
{ echo "repro $(md5sum bakeoff/paint_render_check.py)"; echo "runner $(md5sum scripts/run_hunyuan.py)"; echo "mesh $(md5sum $O/character/prc/mesh.npz)"; echo "PYTORCH_HIP_ALLOC_CONF=${PYTORCH_HIP_ALLOC_CONF:-<unset>} PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-<unset>}"; grep -n 'empty_cache' scripts/run_hunyuan.py | head -2; } > $L/config.txt
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
timeout -k 30 600 scripts/rocm-chroot 10 .venv/bin/python bakeoff/sgemm_check.py > $L/health_gate.log 2>&1
if [ "$(grep -c '"ok": true' $L/health_gate.log)" -lt 7 ] || grep -q '"ok": false' $L/health_gate.log; then log "STOP: health gate failed"; exit 1; fi
log "health gate ok ($(grep -c '"ok": true' $L/health_gate.log)/7)"
log "pressure-ordered start vram=$(cat $b/mem_info_vram_used)"
timeout -k 30 900 scripts/rocm-chroot 10 env PRC_TAG=pressure-ordered PRC_PRESSURE_BEFORE_VIEW=2 .venv7/bin/python bakeoff/paint_render_check.py gpu $O character > $L/pressure-ordered.log 2>&1
log "pressure-ordered done rc=$? vram=$(cat $b/mem_info_vram_used)"
